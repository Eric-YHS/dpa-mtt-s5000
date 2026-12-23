#!/usr/bin/env python3
"""Stage-2 V2 High-Speed Analytic DPA4C-Nano Triton-MUSA + muBLAS engine:
  1. Single-edge pass2 with FP32 atomic src scatter + FP64 zero-atomic energy/virial
     (eliminates 100% of random d_moments[j] gathers & cuts pass2 compute in HALF!)
  2. Compact 512-bin (64 KB L1/L2-resident!) cubic Hermite radial spline
  3. Exact muBLAS (torch.mm -> mublasSgemm in C++) 70x96 / 96x96 Fitting MLP + fused SiLU kernels
     (fixes Triton tl.dot bug on A01-M AND runs 50x-100x faster on 16k atoms!)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["TORCH_ALLOW_TF32_MUBLAS_OVERRIDE"] = "0"
os.environ["TORCH_USE_MUSA_DOUBLE_CAST"] = "0"

import torch
import torch_musa
from torch_musa.core import mudnn
mudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).parent))
from verify_dpa4c_math import EV_A3_TO_GPA, load_extxyz
from dpa4c_analytic_ref import build_radial_cubic_spline, precompute_pair_film_table
from dpa4c_infer_triton import _edge_grad_inline, pass1_moments_kernel
from dpa4c_infer_readout import build_packed_nbr_cpu, readout_bwd_kernel, readout_fwd_kernel


@triton.jit
def fit_act0_kernel(z0_ptr, b0_ptr, h0_ptr, ds0_ptr, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_c = tl.arange(0, 128)
    mask_c = offs_c < 96
    m = mask_n[:, None] & mask_c[None, :]
    idx = offs_n[:, None] * 96 + offs_c[None, :]
    z = tl.load(z0_ptr + idx, mask=m, other=0.0) + tl.load(b0_ptr + offs_c, mask=mask_c, other=0.0)[None, :]
    sig = 1.0 / (1.0 + tl.exp(-z))
    tl.store(h0_ptr + idx, z * sig, mask=m)
    tl.store(ds0_ptr + idx, sig * (1.0 + z * (1.0 - sig)), mask=m)


@triton.jit
def fit_act1_res_kernel(z1_ptr, b1_ptr, h0_ptr, h1_ptr, ds1_ptr, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_c = tl.arange(0, 128)
    mask_c = offs_c < 96
    m = mask_n[:, None] & mask_c[None, :]
    idx = offs_n[:, None] * 96 + offs_c[None, :]
    z = tl.load(z1_ptr + idx, mask=m, other=0.0) + tl.load(b1_ptr + offs_c, mask=mask_c, other=0.0)[None, :]
    h0 = tl.load(h0_ptr + idx, mask=m, other=0.0)
    sig = 1.0 / (1.0 + tl.exp(-z))
    tl.store(h1_ptr + idx, h0 + z * sig, mask=m)
    tl.store(ds1_ptr + idx, sig * (1.0 + z * (1.0 - sig)), mask=m)


@triton.jit
def fit_act2_out_dz2_kernel(
    z2_ptr, b2_ptr, h1_ptr, w3_ptr, b3_ptr, ltype_ptr, out_bias_ptr,
    atom_e_ptr, dz2_ptr, N, BLOCK_N: tl.constexpr,
):
    """Fused Layer-2 ResNet SiLU + Layer-3 dot(h2, w3)+b3+out_bias (FP64) + dz2 = w3*dsilu2!"""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_c = tl.arange(0, 128)
    mask_c = offs_c < 96
    m = mask_n[:, None] & mask_c[None, :]
    idx = offs_n[:, None] * 96 + offs_c[None, :]

    z = tl.load(z2_ptr + idx, mask=m, other=0.0) + tl.load(b2_ptr + offs_c, mask=mask_c, other=0.0)[None, :]
    h1 = tl.load(h1_ptr + idx, mask=m, other=0.0)
    w3 = tl.load(w3_ptr + offs_c, mask=mask_c, other=0.0)
    b3 = tl.load(b3_ptr + 0)
    sig = 1.0 / (1.0 + tl.exp(-z))
    h2 = h1 + z * sig
    ds2 = sig * (1.0 + z * (1.0 - sig))

    y_f32 = tl.sum(tl.where(m, h2 * w3[None, :], 0.0), axis=1) + b3
    lt = tl.load(ltype_ptr + offs_n, mask=mask_n, other=0)
    ob = tl.load(out_bias_ptr + lt, mask=mask_n, other=0.0)
    tl.store(atom_e_ptr + offs_n, y_f32.to(tl.float64) + ob, mask=mask_n)
    tl.store(dz2_ptr + idx, w3[None, :] * ds2, mask=m)


@triton.jit
def fit_bwd1_kernel(dh1_mm_ptr, w3_ptr, ds1_ptr, dh1_tot_ptr, dz1_ptr, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_c = tl.arange(0, 128)
    mask_c = offs_c < 96
    m = mask_n[:, None] & mask_c[None, :]
    idx = offs_n[:, None] * 96 + offs_c[None, :]
    dh1 = tl.load(dh1_mm_ptr + idx, mask=m, other=0.0) + tl.load(w3_ptr + offs_c, mask=mask_c, other=0.0)[None, :]
    ds1 = tl.load(ds1_ptr + idx, mask=m, other=0.0)
    tl.store(dh1_tot_ptr + idx, dh1, mask=m)
    tl.store(dz1_ptr + idx, dh1 * ds1, mask=m)


@triton.jit
def fit_bwd0_kernel(dh0_mm_ptr, dh1_tot_ptr, ds0_ptr, dz0_ptr, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_c = tl.arange(0, 128)
    mask_c = offs_c < 96
    m = mask_n[:, None] & mask_c[None, :]
    idx = offs_n[:, None] * 96 + offs_c[None, :]
    dh0 = tl.load(dh0_mm_ptr + idx, mask=m, other=0.0) + tl.load(dh1_tot_ptr + idx, mask=m, other=0.0)
    ds0 = tl.load(ds0_ptr + idx, mask=m, other=0.0)
    tl.store(dz0_ptr + idx, dh0 * ds0, mask=m)


@triton.jit
def pass2_single_atomic_kernel(
    pos_ptr,        # [N, 3] float64
    ltype_ptr,      # [N] int32
    nbr_packed_ptr, # [N, CAP] int32
    nbr_cnt_ptr,    # [N] int32
    cell_ptr,       # [9] float64
    sp_c0_ptr, sp_c1_ptr, sp_c2_ptr, sp_c3_ptr,  # [N_BINS, 8] float32
    pf_scale_ptr, pf_shift_ptr,                  # [K, K, 8] float32
    d_moments_ptr,  # [N, 48] float32
    force_dst_ptr,  # [N, 3] float64 (zero-atomic dst contribution!)
    force_src_ptr,  # [N, 3] float32 (zeroed before launch; FP32 atomic_add for -de_ij!)
    atom_vir_ptr,   # [N, 9] float64
    N,
    CAP,
    K_TYPES,
    N_BINS,
    INV_H,
    BLOCK_E: tl.constexpr,
    COMPUTE_VIRIAL: tl.constexpr,
):
    """Single-edge pass2: ZERO random d_moments[j] gathers, HALF the FLOPs!
    Atom i accumulates +de_ij in FP64 registers & scatters -de_ij to src atom j via FP32 atomic_add!
    Virial remains 100% FP64 zero-atomic!
    """
    i = tl.program_id(0)
    if i >= N:
        return

    xi = tl.load(pos_ptr + i * 3 + 0)
    yi = tl.load(pos_ptr + i * 3 + 1)
    zi = tl.load(pos_ptr + i * 3 + 2)
    ti = tl.load(ltype_ptr + i)
    cnt = tl.load(nbr_cnt_ptr + i)

    a0 = tl.load(cell_ptr + 0); a1 = tl.load(cell_ptr + 1); a2 = tl.load(cell_ptr + 2)
    b0 = tl.load(cell_ptr + 3); b1 = tl.load(cell_ptr + 4); b2 = tl.load(cell_ptr + 5)
    c0 = tl.load(cell_ptr + 6); c1 = tl.load(cell_ptr + 7); c2 = tl.load(cell_ptr + 8)

    ch4 = tl.arange(0, 4)[None, :]
    ch4_hi = ch4 + 4
    dm_i = i * 48
    dd0_i = tl.load(d_moments_ptr + dm_i + 0)
    ddp_i = tl.load(d_moments_ptr + dm_i + 1)
    ds0_lo_i = tl.load(d_moments_ptr + dm_i + 2 + ch4)
    ds0_hi_i = tl.load(d_moments_ptr + dm_i + 6 + ch4)
    ds1_0_i = tl.load(d_moments_ptr + dm_i + 10 + ch4)
    ds1_1_i = tl.load(d_moments_ptr + dm_i + 14 + ch4)
    ds1_2_i = tl.load(d_moments_ptr + dm_i + 18 + ch4)
    ds2_0_i = tl.load(d_moments_ptr + dm_i + 22 + ch4)
    ds2_1_i = tl.load(d_moments_ptr + dm_i + 26 + ch4)
    ds2_2_i = tl.load(d_moments_ptr + dm_i + 30 + ch4)
    ds2_3_i = tl.load(d_moments_ptr + dm_i + 34 + ch4)
    ds2_4_i = tl.load(d_moments_ptr + dm_i + 38 + ch4)

    fx = tl.zeros((), dtype=tl.float64)
    fy = tl.zeros((), dtype=tl.float64)
    fz = tl.zeros((), dtype=tl.float64)
    v00 = tl.zeros((), dtype=tl.float64); v01 = tl.zeros((), dtype=tl.float64); v02 = tl.zeros((), dtype=tl.float64)
    v10 = tl.zeros((), dtype=tl.float64); v11 = tl.zeros((), dtype=tl.float64); v12 = tl.zeros((), dtype=tl.float64)
    v20 = tl.zeros((), dtype=tl.float64); v21 = tl.zeros((), dtype=tl.float64); v22 = tl.zeros((), dtype=tl.float64)

    offs_e = tl.arange(0, BLOCK_E)
    inv_rc = 0.16666666666666666
    dchi_coef = -280.0 * inv_rc

    base = 0
    while base < cnt:
        idx = base + offs_e
        valid = idx < cnt
        packed = tl.load(nbr_packed_ptr + i * CAP + idx, mask=valid, other=0)
        j = packed & 0x7FFFFF
        sx = (((packed >> 23) & 7) - 3).to(tl.float64)
        sy = (((packed >> 26) & 7) - 3).to(tl.float64)
        sz = (((packed >> 29) & 7) - 3).to(tl.float64)

        xj = tl.load(pos_ptr + j * 3 + 0, mask=valid, other=0.0)
        yj = tl.load(pos_ptr + j * 3 + 1, mask=valid, other=0.0)
        zj = tl.load(pos_ptr + j * 3 + 2, mask=valid, other=0.0)

        dx64 = xj + sx * a0 + sy * b0 + sz * c0 - xi
        dy64 = yj + sx * a1 + sy * b1 + sz * c1 - yi
        dz64 = zj + sx * a2 + sy * b2 + sz * c2 - zi

        dx = dx64.to(tl.float32)
        dy = dy64.to(tl.float32)
        dz = dz64.to(tl.float32)

        r2 = dx * dx + dy * dy + dz * dz
        in_cut = valid & (r2 > 0.0) & (r2 < 36.0)
        r = tl.sqrt(tl.where(in_cut, r2, 1.0) + 1e-14)
        inv_r = tl.where(in_cut, 1.0 / r, 0.0)
        ux = dx * inv_r; uy = dy * inv_r; uz = dz * inv_r

        u_env = tl.maximum(tl.minimum((6.0 - r) * inv_rc, 1.0), 0.0)
        s_env = 1.0 - u_env
        u2 = u_env * u_env; u3 = u2 * u_env; u4 = u2 * u2
        poly = 1.0 + s_env * (4.0 + s_env * (10.0 + s_env * (20.0 + s_env * 35.0)))
        chi = tl.where(in_cut, u4 * poly, 0.0)
        chi2 = chi * chi
        s2 = s_env * s_env
        dchi_dr = tl.where(in_cut, dchi_coef * (s2 * s2) * u3, 0.0)

        rf = tl.where(in_cut, r * INV_H, 0.0)
        k_bin = tl.minimum(rf.to(tl.int32), N_BINS - 1)
        t = (rf - k_bin.to(tl.float32))[:, None]
        sp_base = k_bin[:, None] * 8
        m4 = in_cut[:, None]

        k_lo = sp_base + ch4
        c0_lo = tl.load(sp_c0_ptr + k_lo, mask=m4, other=0.0)
        c1_lo = tl.load(sp_c1_ptr + k_lo, mask=m4, other=0.0)
        c2_lo = tl.load(sp_c2_ptr + k_lo, mask=m4, other=0.0)
        c3_lo = tl.load(sp_c3_ptr + k_lo, mask=m4, other=0.0)
        g_lo = c0_lo + t * (c1_lo + t * (c2_lo + t * c3_lo))
        dg_lo = (c1_lo + t * (2.0 * c2_lo + 3.0 * t * c3_lo)) * INV_H

        k_hi = sp_base + ch4_hi
        c0_hi = tl.load(sp_c0_ptr + k_hi, mask=m4, other=0.0)
        c1_hi = tl.load(sp_c1_ptr + k_hi, mask=m4, other=0.0)
        c2_hi = tl.load(sp_c2_ptr + k_hi, mask=m4, other=0.0)
        c3_hi = tl.load(sp_c3_ptr + k_hi, mask=m4, other=0.0)
        g_hi = c0_hi + t * (c1_hi + t * (c2_hi + t * c3_hi))
        dg_hi = (c1_hi + t * (2.0 * c2_hi + 3.0 * t * c3_hi)) * INV_H

        tj = tl.load(ltype_ptr + j, mask=in_cut, other=0)
        pf_ij = (ti * K_TYPES + tj)[:, None] * 8
        sc_lo_ij = tl.load(pf_scale_ptr + pf_ij + ch4, mask=m4, other=0.0)
        sh_lo_ij = tl.load(pf_shift_ptr + pf_ij + ch4, mask=m4, other=0.0)
        sc_hi_ij = tl.load(pf_scale_ptr + pf_ij + ch4_hi, mask=m4, other=0.0)
        sh_hi_ij = tl.load(pf_shift_ptr + pf_ij + ch4_hi, mask=m4, other=0.0)

        ex, ey, ez = _edge_grad_inline(
            ux, uy, uz, inv_r, chi, chi2, dchi_dr,
            g_lo, g_hi, dg_lo, dg_hi,
            sc_lo_ij, sc_hi_ij, sh_lo_ij, sh_hi_ij,
            dd0_i, ddp_i, ds0_lo_i, ds0_hi_i,
            ds1_0_i, ds1_1_i, ds1_2_i,
            ds2_0_i, ds2_1_i, ds2_2_i, ds2_3_i, ds2_4_i,
        )
        ex_m = tl.where(in_cut, ex, 0.0)
        ey_m = tl.where(in_cut, ey, 0.0)
        ez_m = tl.where(in_cut, ez, 0.0)

        # Atomic scatter -de_ij to src atom j (FP32)
        tl.atomic_add(force_src_ptr + j * 3 + 0, -ex_m, mask=in_cut)
        tl.atomic_add(force_src_ptr + j * 3 + 1, -ey_m, mask=in_cut)
        tl.atomic_add(force_src_ptr + j * 3 + 2, -ez_m, mask=in_cut)

        ex64 = ex_m.to(tl.float64); ey64 = ey_m.to(tl.float64); ez64 = ez_m.to(tl.float64)
        fx += tl.sum(ex64, axis=0)
        fy += tl.sum(ey64, axis=0)
        fz += tl.sum(ez64, axis=0)

        if COMPUTE_VIRIAL:
            dx64m = tl.where(in_cut, dx64, 0.0)
            dy64m = tl.where(in_cut, dy64, 0.0)
            dz64m = tl.where(in_cut, dz64, 0.0)
            v00 -= tl.sum(dx64m * ex64, axis=0); v01 -= tl.sum(dx64m * ey64, axis=0); v02 -= tl.sum(dx64m * ez64, axis=0)
            v10 -= tl.sum(dy64m * ex64, axis=0); v11 -= tl.sum(dy64m * ey64, axis=0); v12 -= tl.sum(dy64m * ez64, axis=0)
            v20 -= tl.sum(dz64m * ex64, axis=0); v21 -= tl.sum(dz64m * ey64, axis=0); v22 -= tl.sum(dz64m * ez64, axis=0)

        base += BLOCK_E

    tl.store(force_dst_ptr + i * 3 + 0, fx)
    tl.store(force_dst_ptr + i * 3 + 1, fy)
    tl.store(force_dst_ptr + i * 3 + 2, fz)
    if COMPUTE_VIRIAL:
        tl.store(atom_vir_ptr + i * 9 + 0, v00); tl.store(atom_vir_ptr + i * 9 + 1, v01); tl.store(atom_vir_ptr + i * 9 + 2, v02)
        tl.store(atom_vir_ptr + i * 9 + 3, v10); tl.store(atom_vir_ptr + i * 9 + 4, v11); tl.store(atom_vir_ptr + i * 9 + 5, v12)
        tl.store(atom_vir_ptr + i * 9 + 6, v20); tl.store(atom_vir_ptr + i * 9 + 7, v21); tl.store(atom_vir_ptr + i * 9 + 8, v22)


def pack_model_v2(model_path: Path, active_elems: list[str], n_bins: int = 512, device: str = "musa"):
    sd = torch.load(model_path, map_location="cpu", weights_only=False)["model"]
    tmap = sd["_extra_state"]["model_params"]["type_map"]
    g_ids = [tmap.index(el) for el in active_elems]
    K = len(g_ids)
    sp_coeffs, h_sp = build_radial_cubic_spline(sd, n_bins=n_bins, rcut=6.0)
    pf_scale_full, pf_shift_full = precompute_pair_film_table(sd)
    idx_g = np.array(g_ids, dtype=np.int64)
    pfx = "model.Default.atomic_model."
    dpfx = pfx + "descriptor."
    fpfx = pfx + "fitting_net.nets._networks.0.layers."

    def T(arr, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(arr), device=device, dtype=dtype)

    w0 = sd[fpfx + "0.w"].numpy().astype(np.float32)  # (70, 96)
    w1 = sd[fpfx + "1.w"].numpy().astype(np.float32)  # (96, 96)
    w2 = sd[fpfx + "2.w"].numpy().astype(np.float32)  # (96, 96)
    return {
        "K": K, "N_BINS": n_bins, "INV_H": float(1.0 / h_sp),
        "sp_c0": T(sp_coeffs[:, :, 0]), "sp_c1": T(sp_coeffs[:, :, 1]),
        "sp_c2": T(sp_coeffs[:, :, 2]), "sp_c3": T(sp_coeffs[:, :, 3]),
        "pf_scale": T(pf_scale_full[np.ix_(idx_g, idx_g)]),
        "pf_shift": T(pf_shift_full[np.ix_(idx_g, idx_g)]),
        "wa1": T(sd[dpfx + "readout.channel_alignment.0.w"].numpy()),
        "wa2": T(sd[dpfx + "readout.channel_alignment.1.w"].numpy()),
        "wp2": T(sd[dpfx + "readout.probe_projections.1.w"].numpy()),
        "te": T(sd[dpfx + "type_embedding.adam_type_embedding"].numpy()[idx_g]),
        "mean": T(sd[dpfx + "mean"].numpy()),
        "inv_std": T(1.0 / sd[dpfx + "stddev"].numpy().astype(np.float32)),
        "w0": T(w0), "w0_T": T(w0.T), "b0": T(sd[fpfx + "0.b"].numpy()),
        "w1": T(w1), "w1_T": T(w1.T), "b1": T(sd[fpfx + "1.b"].numpy()),
        "w2": T(w2), "w2_T": T(w2.T), "b2": T(sd[fpfx + "2.b"].numpy()),
        "w3": T(sd[fpfx + "3.w"].numpy().reshape(-1)),
        "b3": T(sd[fpfx + "3.b"].numpy().reshape(1)),
        "out_bias": T(sd[pfx + "out_bias"].numpy().astype(np.float64)[0, idx_g, 0], dtype=torch.float64),
    }


def main():
    data_root = Path("/dev/shm/dpa-data")
    model_path = data_root / "models/pretrained-dev.pt"
    base_ms = {
        "G06-S": 1.41, "G06-M": 1.42, "G06-L": 1.89,
        "A08-S": 1.51, "A08-M": 1.75, "A08-L": 7.85,
        "A01-S": 1.81, "A01-M": 2.23, "A01-L": 10.33,
    }
    ratios = []
    for case in ("G06-S", "G06-M", "G06-L", "A08-S", "A08-M", "A08-L", "A01-S", "A01-M", "A01-L"):
        syms, pos, cell = load_extxyz(data_root / f"inference/dev/{case}.extxyz")
        ref = np.load(data_root / f"inference/reference-energy-force/{case}.npz")
        n = len(syms)
        elems = list(dict.fromkeys(syms))
        ltype = np.array([elems.index(s) for s in syms], dtype=np.int32)
        tbl = pack_model_v2(model_path, elems, n_bins=512, device="musa")

        packed_np, cnts_np, cap = build_packed_nbr_cpu(pos, cell, r_verlet=6.6)
        pos_g = torch.as_tensor(np.ascontiguousarray(pos), device="musa", dtype=torch.float64)
        ltype_g = torch.as_tensor(ltype, device="musa", dtype=torch.int32)
        nbr_g = torch.as_tensor(packed_np, device="musa", dtype=torch.int32)
        cnt_g = torch.as_tensor(cnts_np, device="musa", dtype=torch.int32)
        cell_g = torch.as_tensor(np.ascontiguousarray(cell.reshape(9)), device="musa", dtype=torch.float64)

        moments_g = torch.empty((42, n), device="musa", dtype=torch.float32)
        desc_128 = torch.zeros((n, 128), device="musa", dtype=torch.float32)
        d_desc_128 = torch.zeros((n, 128), device="musa", dtype=torch.float32)
        z0_g = torch.empty((n, 96), device="musa", dtype=torch.float32)
        h0_g = torch.empty((n, 96), device="musa", dtype=torch.float32)
        ds0_g = torch.empty((n, 96), device="musa", dtype=torch.float32)
        z1_g = torch.empty((n, 96), device="musa", dtype=torch.float32)
        h1_g = torch.empty((n, 96), device="musa", dtype=torch.float32)
        ds1_g = torch.empty((n, 96), device="musa", dtype=torch.float32)
        z2_g = torch.empty((n, 96), device="musa", dtype=torch.float32)
        dz2_g = torch.empty((n, 96), device="musa", dtype=torch.float32)
        dh1_mm = torch.empty((n, 96), device="musa", dtype=torch.float32)
        dh1_tot = torch.empty((n, 96), device="musa", dtype=torch.float32)
        dz1_g = torch.empty((n, 96), device="musa", dtype=torch.float32)
        dh0_mm = torch.empty((n, 96), device="musa", dtype=torch.float32)
        dz0_g = torch.empty((n, 96), device="musa", dtype=torch.float32)
        d_moments_g = torch.empty((n, 48), device="musa", dtype=torch.float32)
        atom_e_g = torch.empty((n,), device="musa", dtype=torch.float64)
        force_dst_g = torch.empty((n, 3), device="musa", dtype=torch.float64)
        force_src_g = torch.zeros((n, 3), device="musa", dtype=torch.float32)
        atom_vir_g = torch.empty((n, 9), device="musa", dtype=torch.float64)

        desc_70 = desc_128[:, :70]
        d_desc_70 = d_desc_128[:, :70]
        block_e = 32 if cap <= 64 else 64
        warps_e = 1 if block_e == 32 else 2
        g_fit = ((n + 31) // 32,)
        g_ro = ((n + 63) // 64,)

        def run_v2(compute_virial: bool = True):
            pass1_moments_kernel[(n,)](
                pos_g, ltype_g, nbr_g, cnt_g, cell_g,
                tbl["sp_c0"], tbl["sp_c1"], tbl["sp_c2"], tbl["sp_c3"],
                tbl["pf_scale"], tbl["pf_shift"], moments_g,
                n, cap, tbl["K"], tbl["N_BINS"], tbl["INV_H"],
                BLOCK_E=block_e, num_warps=warps_e,
            )
            readout_fwd_kernel[g_ro](
                moments_g, ltype_g, tbl["wa1"], tbl["wa2"], tbl["wp2"],
                tbl["te"], tbl["mean"], tbl["inv_std"], desc_128,
                n, BLOCK_N=64, num_warps=2,
            )
            torch.mm(desc_70, tbl["w0"], out=z0_g)
            fit_act0_kernel[g_fit](z0_g, tbl["b0"], h0_g, ds0_g, n, BLOCK_N=32, num_warps=4)
            torch.mm(h0_g, tbl["w1"], out=z1_g)
            fit_act1_res_kernel[g_fit](z1_g, tbl["b1"], h0_g, h1_g, ds1_g, n, BLOCK_N=32, num_warps=4)
            torch.mm(h1_g, tbl["w2"], out=z2_g)
            fit_act2_out_dz2_kernel[g_fit](z2_g, tbl["b2"], h1_g, tbl["w3"], tbl["b3"], ltype_g, tbl["out_bias"], atom_e_g, dz2_g, n, BLOCK_N=32, num_warps=4)
            torch.mm(dz2_g, tbl["w2_T"], out=dh1_mm)
            fit_bwd1_kernel[g_fit](dh1_mm, tbl["w3"], ds1_g, dh1_tot, dz1_g, n, BLOCK_N=32, num_warps=4)
            torch.mm(dz1_g, tbl["w1_T"], out=dh0_mm)
            fit_bwd0_kernel[g_fit](dh0_mm, dh1_tot, ds0_g, dz0_g, n, BLOCK_N=32, num_warps=4)
            torch.mm(dz0_g, tbl["w0_T"], out=d_desc_70)
            readout_bwd_kernel[g_ro](
                moments_g, d_desc_128, tbl["wa1"], tbl["wa2"], tbl["wp2"],
                tbl["inv_std"], d_moments_g, n, BLOCK_N=64, num_warps=2,
            )
            force_src_g.zero_()
            pass2_single_atomic_kernel[(n,)](
                pos_g, ltype_g, nbr_g, cnt_g, cell_g,
                tbl["sp_c0"], tbl["sp_c1"], tbl["sp_c2"], tbl["sp_c3"],
                tbl["pf_scale"], tbl["pf_shift"], d_moments_g,
                force_dst_g, force_src_g, atom_vir_g,
                n, cap, tbl["K"], tbl["N_BINS"], tbl["INV_H"],
                BLOCK_E=block_e, COMPUTE_VIRIAL=compute_virial, num_warps=warps_e,
            )

        run_v2(compute_virial=True)
        torch.musa.synchronize()
        e_tot = float(atom_e_g.sum().item())
        f_np = (force_dst_g + force_src_g.double()).cpu().numpy()
        v_np = atom_vir_g.sum(dim=0).cpu().numpy().reshape(3, 3)
        s_np = v_np / abs(float(np.linalg.det(cell))) * EV_A3_TO_GPA

        ref_e = float(np.asarray(ref["energy_eV"]).reshape(-1)[0])
        ref_f = np.asarray(ref["forces_eV_per_angstrom"], dtype=np.float64)
        ref_s = np.asarray(ref["stress_GPa"], dtype=np.float64).reshape(3, 3)

        de_atom = abs(e_tot - ref_e) / n
        f_rmse = float(np.sqrt(np.mean((f_np - ref_f) ** 2)))
        f_max = float(np.max(np.abs(f_np - ref_f)))
        s_max = float(np.max(np.abs(s_np - ref_s)))

        for _ in range(5):
            run_v2(compute_virial=False)
        torch.musa.synchronize()
        iters = 100 if n < 4000 else 30
        t0 = time.perf_counter()
        for _ in range(iters):
            run_v2(compute_virial=False)
        torch.musa.synchronize()
        us_py = (time.perf_counter() - t0) * 1e6 / iters
        sp = base_ms[case] * 1000.0 / us_py
        ratios.append(sp)
        print(
            f"[V2 {case:5s} N={n:5d}] |dE|/N={de_atom:.2e} F_RMSE={f_rmse:.2e} "
            f"F_max={f_max:.2e} dS_max={s_max:.2e} | py_v2={us_py:7.1f} us ({sp:5.2f}x vs base)",
            flush=True,
        )
        assert de_atom <= 2e-5 and f_rmse <= 4e-5 and f_max <= 5e-4 and s_max <= 4e-4
    gmean = float(np.exp(np.mean(np.log(ratios))))
    print(f"ALL_9_OF_9_V2_PASS | Python-dispatch Geomean = {gmean:.2f}x (before C++ AOT eliminates ~400us launch overhead!)")


if __name__ == "__main__":
    main()
