#!/usr/bin/env python3
"""Consolidated Stage-2 DPA4C-Nano AOT Triton-MUSA Kernels (MTT S5000):
  - pass1_warp_l1_kernel (S regime: N <= 864, 1-warp-per-atom, 32 KB L1 cubic spline)
  - pass1_2d_l1_kernel   (M/L regime: N > 864, 2D sub-warp [BLOCK_N, BLOCK_E], 32 KB L1 spline)
  - readout_fwd_kernel   (from dpa4c_infer_readout)
  - fit_act0_kernel, fit_act1_res_kernel, fit_act2_out_dz2_kernel, fit_bwd1_kernel, fit_bwd0_kernel
  - readout_bwd_aos_kernel (writes [N, 48] AoS for pass2_warp_sym)
  - readout_bwd_soa_kernel (writes [42, N] SoA directly for pass2_2d_write, ZERO transpose!)
  - pass2_warp_sym_l1_kernel (S regime: ZERO atomics, ZERO rev-gather, optional FP64 virial)
  - pass2_2d_l1_write_kernel (M/L regime: ZERO atomics, packed [N, CAP, 4] float4 edge_f store)
  - gather_rev_packed_2d_kernel (1-cache-line packed float4 reverse-edge force gather)
  - build_rev_idx_edge_kernel (1-thread-per-edge parallel reverse-index builder)
  - fp64_reduce_1_kernel / fp64_reduce_9_kernel (deterministic FP64 energy & virial sums)
"""
from __future__ import annotations

import triton
import triton.language as tl

from dpa4c_infer_readout import _align4, _align4_T, _b222_B, _b222_T
from dpa4c_md_kernels import (
    apply_vscale_only_kernel,
    build_nbr_cell_kernel,
    build_nbr_direct_kernel,
    nh_chain_update_gpu_kernel,
    nh_scale_vel_and_step1_kernel,
    verlet_step1_kernel,
    verlet_step2_ke_kernel,
    wrap_and_bin_kernel,
)


@triton.jit
def pass1_warp_l1_kernel(
    pos_x, pos_y, pos_z,         # [N] float64 if USE_F64_COORDS else float32 centered
    ltype_ptr,                   # [N] int32
    nbr_aos_ptr,                 # [N, CAP] int32 AoS
    nbr_cnt_ptr,                 # [N] int32
    cell_ptr,                    # [9] float64 if USE_F64_COORDS else float32
    sp_c0, sp_c1, sp_c2, sp_c3,  # [N_BINS, 8] float32 (32 KB L1!)
    pf_scale, pf_shift,          # [K*K, 8] float32
    moments_ptr,                 # [42, N] float32 SoA
    N, CAP, K_TYPES, N_BINS, INV_H,
    BLOCK_E: tl.constexpr,
    USE_F64_COORDS: tl.constexpr,
):
    i = tl.program_id(0)
    if i >= N:
        return
    xi = tl.load(pos_x + i); yi = tl.load(pos_y + i); zi = tl.load(pos_z + i)
    ti = tl.load(ltype_ptr + i)
    cnt = tl.load(nbr_cnt_ptr + i)

    a0 = tl.load(cell_ptr + 0); a1 = tl.load(cell_ptr + 1); a2 = tl.load(cell_ptr + 2)
    b0 = tl.load(cell_ptr + 3); b1 = tl.load(cell_ptr + 4); b2 = tl.load(cell_ptr + 5)
    c0 = tl.load(cell_ptr + 6); c1 = tl.load(cell_ptr + 7); c2 = tl.load(cell_ptr + 8)

    d0 = tl.zeros((BLOCK_E,), dtype=tl.float32); dp = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s0_0 = tl.zeros((BLOCK_E,), dtype=tl.float32); s0_1 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s0_2 = tl.zeros((BLOCK_E,), dtype=tl.float32); s0_3 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s0_4 = tl.zeros((BLOCK_E,), dtype=tl.float32); s0_5 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s0_6 = tl.zeros((BLOCK_E,), dtype=tl.float32); s0_7 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s1_00 = tl.zeros((BLOCK_E,), dtype=tl.float32); s1_01 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s1_02 = tl.zeros((BLOCK_E,), dtype=tl.float32); s1_03 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s1_10 = tl.zeros((BLOCK_E,), dtype=tl.float32); s1_11 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s1_12 = tl.zeros((BLOCK_E,), dtype=tl.float32); s1_13 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s1_20 = tl.zeros((BLOCK_E,), dtype=tl.float32); s1_21 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s1_22 = tl.zeros((BLOCK_E,), dtype=tl.float32); s1_23 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s2_00 = tl.zeros((BLOCK_E,), dtype=tl.float32); s2_01 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s2_02 = tl.zeros((BLOCK_E,), dtype=tl.float32); s2_03 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s2_10 = tl.zeros((BLOCK_E,), dtype=tl.float32); s2_11 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s2_12 = tl.zeros((BLOCK_E,), dtype=tl.float32); s2_13 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s2_20 = tl.zeros((BLOCK_E,), dtype=tl.float32); s2_21 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s2_22 = tl.zeros((BLOCK_E,), dtype=tl.float32); s2_23 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s2_30 = tl.zeros((BLOCK_E,), dtype=tl.float32); s2_31 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s2_32 = tl.zeros((BLOCK_E,), dtype=tl.float32); s2_33 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s2_40 = tl.zeros((BLOCK_E,), dtype=tl.float32); s2_41 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    s2_42 = tl.zeros((BLOCK_E,), dtype=tl.float32); s2_43 = tl.zeros((BLOCK_E,), dtype=tl.float32)

    s3 = 1.7320508075688772; inv_rc = 0.16666666666666666
    offs_e = tl.arange(0, BLOCK_E); row = i * CAP
    k0 = 0
    while k0 < cnt:
        ke = k0 + offs_e
        valid = ke < cnt
        packed = tl.load(nbr_aos_ptr + row + ke, mask=valid, other=0)
        j = packed & 0x7FFFFF
        if USE_F64_COORDS:
            sx = (((packed >> 23) & 7) - 3).to(tl.float64)
            sy = (((packed >> 26) & 7) - 3).to(tl.float64)
            sz = (((packed >> 29) & 7) - 3).to(tl.float64)
            dx = (tl.load(pos_x + j, mask=valid, other=0.0) + sx * a0 + sy * b0 + sz * c0 - xi).to(tl.float32)
            dy = (tl.load(pos_y + j, mask=valid, other=0.0) + sx * a1 + sy * b1 + sz * c1 - yi).to(tl.float32)
            dz = (tl.load(pos_z + j, mask=valid, other=0.0) + sx * a2 + sy * b2 + sz * c2 - zi).to(tl.float32)
        else:
            sx = (((packed >> 23) & 7) - 3).to(tl.float32)
            sy = (((packed >> 26) & 7) - 3).to(tl.float32)
            sz = (((packed >> 29) & 7) - 3).to(tl.float32)
            dx = tl.load(pos_x + j, mask=valid, other=0.0) + sx * a0 + sy * b0 + sz * c0 - xi
            dy = tl.load(pos_y + j, mask=valid, other=0.0) + sx * a1 + sy * b1 + sz * c1 - yi
            dz = tl.load(pos_z + j, mask=valid, other=0.0) + sx * a2 + sy * b2 + sz * c2 - zi

        r2 = dx * dx + dy * dy + dz * dz
        in_cut = valid & (r2 > 0.0) & (r2 < 36.0)
        r = tl.sqrt(tl.where(in_cut, r2, 1.0) + 1e-14)
        inv_r = tl.where(in_cut, 1.0 / r, 0.0)
        ux = dx * inv_r; uy = dy * inv_r; uz = dz * inv_r

        u_env = tl.maximum(tl.minimum((6.0 - r) * inv_rc, 1.0), 0.0)
        s_env = 1.0 - u_env; u2 = u_env * u_env
        chi = tl.where(in_cut, (u2 * u2) * (1.0 + s_env * (4.0 + s_env * (10.0 + s_env * (20.0 + s_env * 35.0)))), 0.0)
        chi2 = chi * chi
        d0 += chi2; dp += chi2 * chi2

        rf = tl.where(in_cut, r * INV_H, 0.0)
        k_bin = tl.minimum(rf.to(tl.int32), N_BINS - 1)
        t = rf - k_bin.to(tl.float32)
        tj = tl.load(ltype_ptr + j, mask=in_cut, other=0)
        sb = k_bin * 8; pb = (ti * K_TYPES + tj) * 8

        un2 = ux * ux + uy * uy + uz * uz
        b2_0 = s3 * ux * uy; b2_1 = s3 * uy * uz; b2_2 = 0.5 * (3.0 * uz * uz - un2)
        b2_3 = s3 * ux * uz; b2_4 = 0.5 * s3 * (ux * ux - uy * uy)

        g = tl.load(sp_c0+sb+0, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+0, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+0, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+0, mask=in_cut, other=0.0)))
        p = (g * tl.load(pf_scale+pb+0, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+0, mask=in_cut, other=0.0)) * chi
        s0_0 += p; pc = p * chi; s1_00 += ux*pc; s1_10 += uy*pc; s1_20 += uz*pc; s2_00 += b2_0*pc; s2_10 += b2_1*pc; s2_20 += b2_2*pc; s2_30 += b2_3*pc; s2_40 += b2_4*pc
        g = tl.load(sp_c0+sb+1, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+1, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+1, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+1, mask=in_cut, other=0.0)))
        p = (g * tl.load(pf_scale+pb+1, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+1, mask=in_cut, other=0.0)) * chi
        s0_1 += p; pc = p * chi; s1_01 += ux*pc; s1_11 += uy*pc; s1_21 += uz*pc; s2_01 += b2_0*pc; s2_11 += b2_1*pc; s2_21 += b2_2*pc; s2_31 += b2_3*pc; s2_41 += b2_4*pc
        g = tl.load(sp_c0+sb+2, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+2, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+2, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+2, mask=in_cut, other=0.0)))
        p = (g * tl.load(pf_scale+pb+2, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+2, mask=in_cut, other=0.0)) * chi
        s0_2 += p; pc = p * chi; s1_02 += ux*pc; s1_12 += uy*pc; s1_22 += uz*pc; s2_02 += b2_0*pc; s2_12 += b2_1*pc; s2_22 += b2_2*pc; s2_32 += b2_3*pc; s2_42 += b2_4*pc
        g = tl.load(sp_c0+sb+3, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+3, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+3, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+3, mask=in_cut, other=0.0)))
        p = (g * tl.load(pf_scale+pb+3, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+3, mask=in_cut, other=0.0)) * chi
        s0_3 += p; pc = p * chi; s1_03 += ux*pc; s1_13 += uy*pc; s1_23 += uz*pc; s2_03 += b2_0*pc; s2_13 += b2_1*pc; s2_23 += b2_2*pc; s2_33 += b2_3*pc; s2_43 += b2_4*pc

        g = tl.load(sp_c0+sb+4, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+4, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+4, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+4, mask=in_cut, other=0.0)))
        s0_4 += (g * tl.load(pf_scale+pb+4, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+4, mask=in_cut, other=0.0)) * chi
        g = tl.load(sp_c0+sb+5, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+5, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+5, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+5, mask=in_cut, other=0.0)))
        s0_5 += (g * tl.load(pf_scale+pb+5, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+5, mask=in_cut, other=0.0)) * chi
        g = tl.load(sp_c0+sb+6, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+6, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+6, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+6, mask=in_cut, other=0.0)))
        s0_6 += (g * tl.load(pf_scale+pb+6, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+6, mask=in_cut, other=0.0)) * chi
        g = tl.load(sp_c0+sb+7, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+7, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+7, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+7, mask=in_cut, other=0.0)))
        s0_7 += (g * tl.load(pf_scale+pb+7, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+7, mask=in_cut, other=0.0)) * chi
        k0 += BLOCK_E

    tl.store(moments_ptr + 0*N + i, tl.sum(d0, axis=0)); tl.store(moments_ptr + 1*N + i, tl.sum(dp, axis=0))
    tl.store(moments_ptr + 2*N + i, tl.sum(s0_0, axis=0)); tl.store(moments_ptr + 3*N + i, tl.sum(s0_1, axis=0))
    tl.store(moments_ptr + 4*N + i, tl.sum(s0_2, axis=0)); tl.store(moments_ptr + 5*N + i, tl.sum(s0_3, axis=0))
    tl.store(moments_ptr + 6*N + i, tl.sum(s0_4, axis=0)); tl.store(moments_ptr + 7*N + i, tl.sum(s0_5, axis=0))
    tl.store(moments_ptr + 8*N + i, tl.sum(s0_6, axis=0)); tl.store(moments_ptr + 9*N + i, tl.sum(s0_7, axis=0))
    tl.store(moments_ptr + 10*N + i, tl.sum(s1_00, axis=0)); tl.store(moments_ptr + 11*N + i, tl.sum(s1_01, axis=0))
    tl.store(moments_ptr + 12*N + i, tl.sum(s1_02, axis=0)); tl.store(moments_ptr + 13*N + i, tl.sum(s1_03, axis=0))
    tl.store(moments_ptr + 14*N + i, tl.sum(s1_10, axis=0)); tl.store(moments_ptr + 15*N + i, tl.sum(s1_11, axis=0))
    tl.store(moments_ptr + 16*N + i, tl.sum(s1_12, axis=0)); tl.store(moments_ptr + 17*N + i, tl.sum(s1_13, axis=0))
    tl.store(moments_ptr + 18*N + i, tl.sum(s1_20, axis=0)); tl.store(moments_ptr + 19*N + i, tl.sum(s1_21, axis=0))
    tl.store(moments_ptr + 20*N + i, tl.sum(s1_22, axis=0)); tl.store(moments_ptr + 21*N + i, tl.sum(s1_23, axis=0))
    tl.store(moments_ptr + 22*N + i, tl.sum(s2_00, axis=0)); tl.store(moments_ptr + 23*N + i, tl.sum(s2_01, axis=0))
    tl.store(moments_ptr + 24*N + i, tl.sum(s2_02, axis=0)); tl.store(moments_ptr + 25*N + i, tl.sum(s2_03, axis=0))
    tl.store(moments_ptr + 26*N + i, tl.sum(s2_10, axis=0)); tl.store(moments_ptr + 27*N + i, tl.sum(s2_11, axis=0))
    tl.store(moments_ptr + 28*N + i, tl.sum(s2_12, axis=0)); tl.store(moments_ptr + 29*N + i, tl.sum(s2_13, axis=0))
    tl.store(moments_ptr + 30*N + i, tl.sum(s2_20, axis=0)); tl.store(moments_ptr + 31*N + i, tl.sum(s2_21, axis=0))
    tl.store(moments_ptr + 32*N + i, tl.sum(s2_22, axis=0)); tl.store(moments_ptr + 33*N + i, tl.sum(s2_23, axis=0))
    tl.store(moments_ptr + 34*N + i, tl.sum(s2_30, axis=0)); tl.store(moments_ptr + 35*N + i, tl.sum(s2_31, axis=0))
    tl.store(moments_ptr + 36*N + i, tl.sum(s2_32, axis=0)); tl.store(moments_ptr + 37*N + i, tl.sum(s2_33, axis=0))
    tl.store(moments_ptr + 38*N + i, tl.sum(s2_40, axis=0)); tl.store(moments_ptr + 39*N + i, tl.sum(s2_41, axis=0))
    tl.store(moments_ptr + 40*N + i, tl.sum(s2_42, axis=0)); tl.store(moments_ptr + 41*N + i, tl.sum(s2_43, axis=0))


@triton.jit
def pass1_2d_l1_kernel(
    pos_x, pos_y, pos_z,
    ltype_ptr, nbr_aos_ptr, nbr_cnt_ptr, cell_ptr,
    sp_c0, sp_c1, sp_c2, sp_c3, pf_scale, pf_shift,
    moments_ptr,
    N, CAP, K_TYPES, N_BINS, INV_H,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
    USE_F64_COORDS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_e = tl.arange(0, BLOCK_E)

    xi = tl.load(pos_x + offs_n, mask=mask_n, other=0.0)[:, None]
    yi = tl.load(pos_y + offs_n, mask=mask_n, other=0.0)[:, None]
    zi = tl.load(pos_z + offs_n, mask=mask_n, other=0.0)[:, None]
    ti = tl.load(ltype_ptr + offs_n, mask=mask_n, other=0)[:, None]
    cnt = tl.load(nbr_cnt_ptr + offs_n, mask=mask_n, other=0)
    max_cnt = tl.max(cnt, axis=0)
    cnt2 = cnt[:, None]

    a0 = tl.load(cell_ptr + 0); a1 = tl.load(cell_ptr + 1); a2 = tl.load(cell_ptr + 2)
    b0 = tl.load(cell_ptr + 3); b1 = tl.load(cell_ptr + 4); b2 = tl.load(cell_ptr + 5)
    c0 = tl.load(cell_ptr + 6); c1 = tl.load(cell_ptr + 7); c2 = tl.load(cell_ptr + 8)

    d0 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); dp = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s0_0 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s0_1 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s0_2 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s0_3 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s0_4 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s0_5 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s0_6 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s0_7 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s1_00 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s1_01 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s1_02 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s1_03 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s1_10 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s1_11 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s1_12 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s1_13 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s1_20 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s1_21 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s1_22 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s1_23 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s2_00 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s2_01 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s2_02 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s2_03 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s2_10 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s2_11 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s2_12 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s2_13 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s2_20 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s2_21 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s2_22 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s2_23 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s2_30 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s2_31 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s2_32 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s2_33 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s2_40 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s2_41 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    s2_42 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); s2_43 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)

    s3 = 1.7320508075688772; inv_rc = 0.16666666666666666
    row_base = offs_n[:, None] * CAP
    k0 = 0
    while k0 < max_cnt:
        ke = k0 + offs_e[None, :]
        valid = mask_n[:, None] & (ke < cnt2)
        packed = tl.load(nbr_aos_ptr + row_base + ke, mask=valid, other=0)
        j = packed & 0x7FFFFF
        if USE_F64_COORDS:
            sx = (((packed >> 23) & 7) - 3).to(tl.float64)
            sy = (((packed >> 26) & 7) - 3).to(tl.float64)
            sz = (((packed >> 29) & 7) - 3).to(tl.float64)
            dx = (tl.load(pos_x + j, mask=valid, other=0.0) + sx * a0 + sy * b0 + sz * c0 - xi).to(tl.float32)
            dy = (tl.load(pos_y + j, mask=valid, other=0.0) + sx * a1 + sy * b1 + sz * c1 - yi).to(tl.float32)
            dz = (tl.load(pos_z + j, mask=valid, other=0.0) + sx * a2 + sy * b2 + sz * c2 - zi).to(tl.float32)
        else:
            sx = (((packed >> 23) & 7) - 3).to(tl.float32)
            sy = (((packed >> 26) & 7) - 3).to(tl.float32)
            sz = (((packed >> 29) & 7) - 3).to(tl.float32)
            dx = tl.load(pos_x + j, mask=valid, other=0.0) + sx * a0 + sy * b0 + sz * c0 - xi
            dy = tl.load(pos_y + j, mask=valid, other=0.0) + sx * a1 + sy * b1 + sz * c1 - yi
            dz = tl.load(pos_z + j, mask=valid, other=0.0) + sx * a2 + sy * b2 + sz * c2 - zi

        r2 = dx * dx + dy * dy + dz * dz
        in_cut = valid & (r2 > 0.0) & (r2 < 36.0)
        r = tl.sqrt(tl.where(in_cut, r2, 1.0) + 1e-14)
        inv_r = tl.where(in_cut, 1.0 / r, 0.0)
        ux = dx * inv_r; uy = dy * inv_r; uz = dz * inv_r

        u_env = tl.maximum(tl.minimum((6.0 - r) * inv_rc, 1.0), 0.0)
        s_env = 1.0 - u_env; u2 = u_env * u_env
        chi = tl.where(in_cut, (u2 * u2) * (1.0 + s_env * (4.0 + s_env * (10.0 + s_env * (20.0 + s_env * 35.0)))), 0.0)
        chi2 = chi * chi
        d0 += chi2; dp += chi2 * chi2

        rf = tl.where(in_cut, r * INV_H, 0.0)
        k_bin = tl.minimum(rf.to(tl.int32), N_BINS - 1)
        t = rf - k_bin.to(tl.float32)
        tj = tl.load(ltype_ptr + j, mask=in_cut, other=0)
        sb = k_bin * 8; pb = (ti * K_TYPES + tj) * 8

        un2 = ux * ux + uy * uy + uz * uz
        b2_0 = s3 * ux * uy; b2_1 = s3 * uy * uz; b2_2 = 0.5 * (3.0 * uz * uz - un2)
        b2_3 = s3 * ux * uz; b2_4 = 0.5 * s3 * (ux * ux - uy * uy)

        g = tl.load(sp_c0+sb+0, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+0, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+0, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+0, mask=in_cut, other=0.0)))
        p = (g * tl.load(pf_scale+pb+0, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+0, mask=in_cut, other=0.0)) * chi
        s0_0 += p; pc = p * chi; s1_00 += ux*pc; s1_10 += uy*pc; s1_20 += uz*pc; s2_00 += b2_0*pc; s2_10 += b2_1*pc; s2_20 += b2_2*pc; s2_30 += b2_3*pc; s2_40 += b2_4*pc
        g = tl.load(sp_c0+sb+1, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+1, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+1, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+1, mask=in_cut, other=0.0)))
        p = (g * tl.load(pf_scale+pb+1, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+1, mask=in_cut, other=0.0)) * chi
        s0_1 += p; pc = p * chi; s1_01 += ux*pc; s1_11 += uy*pc; s1_21 += uz*pc; s2_01 += b2_0*pc; s2_11 += b2_1*pc; s2_21 += b2_2*pc; s2_31 += b2_3*pc; s2_41 += b2_4*pc
        g = tl.load(sp_c0+sb+2, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+2, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+2, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+2, mask=in_cut, other=0.0)))
        p = (g * tl.load(pf_scale+pb+2, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+2, mask=in_cut, other=0.0)) * chi
        s0_2 += p; pc = p * chi; s1_02 += ux*pc; s1_12 += uy*pc; s1_22 += uz*pc; s2_02 += b2_0*pc; s2_12 += b2_1*pc; s2_22 += b2_2*pc; s2_32 += b2_3*pc; s2_42 += b2_4*pc
        g = tl.load(sp_c0+sb+3, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+3, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+3, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+3, mask=in_cut, other=0.0)))
        p = (g * tl.load(pf_scale+pb+3, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+3, mask=in_cut, other=0.0)) * chi
        s0_3 += p; pc = p * chi; s1_03 += ux*pc; s1_13 += uy*pc; s1_23 += uz*pc; s2_03 += b2_0*pc; s2_13 += b2_1*pc; s2_23 += b2_2*pc; s2_33 += b2_3*pc; s2_43 += b2_4*pc

        g = tl.load(sp_c0+sb+4, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+4, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+4, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+4, mask=in_cut, other=0.0)))
        s0_4 += (g * tl.load(pf_scale+pb+4, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+4, mask=in_cut, other=0.0)) * chi
        g = tl.load(sp_c0+sb+5, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+5, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+5, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+5, mask=in_cut, other=0.0)))
        s0_5 += (g * tl.load(pf_scale+pb+5, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+5, mask=in_cut, other=0.0)) * chi
        g = tl.load(sp_c0+sb+6, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+6, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+6, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+6, mask=in_cut, other=0.0)))
        s0_6 += (g * tl.load(pf_scale+pb+6, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+6, mask=in_cut, other=0.0)) * chi
        g = tl.load(sp_c0+sb+7, mask=in_cut, other=0.0) + t*(tl.load(sp_c1+sb+7, mask=in_cut, other=0.0) + t*(tl.load(sp_c2+sb+7, mask=in_cut, other=0.0) + t*tl.load(sp_c3+sb+7, mask=in_cut, other=0.0)))
        s0_7 += (g * tl.load(pf_scale+pb+7, mask=in_cut, other=0.0) + tl.load(pf_shift+pb+7, mask=in_cut, other=0.0)) * chi
        k0 += BLOCK_E

    tl.store(moments_ptr + 0*N + offs_n, tl.sum(d0, axis=1), mask=mask_n); tl.store(moments_ptr + 1*N + offs_n, tl.sum(dp, axis=1), mask=mask_n)
    tl.store(moments_ptr + 2*N + offs_n, tl.sum(s0_0, axis=1), mask=mask_n); tl.store(moments_ptr + 3*N + offs_n, tl.sum(s0_1, axis=1), mask=mask_n)
    tl.store(moments_ptr + 4*N + offs_n, tl.sum(s0_2, axis=1), mask=mask_n); tl.store(moments_ptr + 5*N + offs_n, tl.sum(s0_3, axis=1), mask=mask_n)
    tl.store(moments_ptr + 6*N + offs_n, tl.sum(s0_4, axis=1), mask=mask_n); tl.store(moments_ptr + 7*N + offs_n, tl.sum(s0_5, axis=1), mask=mask_n)
    tl.store(moments_ptr + 8*N + offs_n, tl.sum(s0_6, axis=1), mask=mask_n); tl.store(moments_ptr + 9*N + offs_n, tl.sum(s0_7, axis=1), mask=mask_n)
    tl.store(moments_ptr + 10*N + offs_n, tl.sum(s1_00, axis=1), mask=mask_n); tl.store(moments_ptr + 11*N + offs_n, tl.sum(s1_01, axis=1), mask=mask_n)
    tl.store(moments_ptr + 12*N + offs_n, tl.sum(s1_02, axis=1), mask=mask_n); tl.store(moments_ptr + 13*N + offs_n, tl.sum(s1_03, axis=1), mask=mask_n)
    tl.store(moments_ptr + 14*N + offs_n, tl.sum(s1_10, axis=1), mask=mask_n); tl.store(moments_ptr + 15*N + offs_n, tl.sum(s1_11, axis=1), mask=mask_n)
    tl.store(moments_ptr + 16*N + offs_n, tl.sum(s1_12, axis=1), mask=mask_n); tl.store(moments_ptr + 17*N + offs_n, tl.sum(s1_13, axis=1), mask=mask_n)
    tl.store(moments_ptr + 18*N + offs_n, tl.sum(s1_20, axis=1), mask=mask_n); tl.store(moments_ptr + 19*N + offs_n, tl.sum(s1_21, axis=1), mask=mask_n)
    tl.store(moments_ptr + 20*N + offs_n, tl.sum(s1_22, axis=1), mask=mask_n); tl.store(moments_ptr + 21*N + offs_n, tl.sum(s1_23, axis=1), mask=mask_n)
    tl.store(moments_ptr + 22*N + offs_n, tl.sum(s2_00, axis=1), mask=mask_n); tl.store(moments_ptr + 23*N + offs_n, tl.sum(s2_01, axis=1), mask=mask_n)
    tl.store(moments_ptr + 24*N + offs_n, tl.sum(s2_02, axis=1), mask=mask_n); tl.store(moments_ptr + 25*N + offs_n, tl.sum(s2_03, axis=1), mask=mask_n)
    tl.store(moments_ptr + 26*N + offs_n, tl.sum(s2_10, axis=1), mask=mask_n); tl.store(moments_ptr + 27*N + offs_n, tl.sum(s2_11, axis=1), mask=mask_n)
    tl.store(moments_ptr + 28*N + offs_n, tl.sum(s2_12, axis=1), mask=mask_n); tl.store(moments_ptr + 29*N + offs_n, tl.sum(s2_13, axis=1), mask=mask_n)
    tl.store(moments_ptr + 30*N + offs_n, tl.sum(s2_20, axis=1), mask=mask_n); tl.store(moments_ptr + 31*N + offs_n, tl.sum(s2_21, axis=1), mask=mask_n)
    tl.store(moments_ptr + 32*N + offs_n, tl.sum(s2_22, axis=1), mask=mask_n); tl.store(moments_ptr + 33*N + offs_n, tl.sum(s2_23, axis=1), mask=mask_n)
    tl.store(moments_ptr + 34*N + offs_n, tl.sum(s2_30, axis=1), mask=mask_n); tl.store(moments_ptr + 35*N + offs_n, tl.sum(s2_31, axis=1), mask=mask_n)
    tl.store(moments_ptr + 36*N + offs_n, tl.sum(s2_32, axis=1), mask=mask_n); tl.store(moments_ptr + 37*N + offs_n, tl.sum(s2_33, axis=1), mask=mask_n)
    tl.store(moments_ptr + 38*N + offs_n, tl.sum(s2_40, axis=1), mask=mask_n); tl.store(moments_ptr + 39*N + offs_n, tl.sum(s2_41, axis=1), mask=mask_n)
    tl.store(moments_ptr + 40*N + offs_n, tl.sum(s2_42, axis=1), mask=mask_n); tl.store(moments_ptr + 41*N + offs_n, tl.sum(s2_43, axis=1), mask=mask_n)


@triton.jit
def readout_bwd_soa_kernel(
    moments_ptr,    # [42, N] float32 SoA
    d_desc_ptr,     # [N, 128] float32
    wa1_ptr, wa2_ptr, wp2_ptr, inv_std_ptr,
    dm_soa_ptr,     # [42, N] float32 SoA (ZERO transpose!)
    N,
    BLOCK_N: tl.constexpr,
):
    """Exact readout backward writing directly to SoA [42, N] (eliminates AoS->SoA transpose!)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N

    d0 = tl.load(moments_ptr + 0 * N + offs, mask=mask, other=0.0)
    dp = tl.load(moments_ptr + 1 * N + offs, mask=mask, other=0.0)
    div0 = tl.sqrt(d0 + 0.25); divp = tl.sqrt(dp + 0.25)
    inv0 = 1.0 / div0; invp = 1.0 / divp

    base_d = offs * 128
    s2 = 1.4142135623730951
    inv_s2 = 0.7071067811865475; inv_s6 = 0.40824829046386307
    inv_neg_s5 = -0.4472135954999579; inv_neg_s5_s2 = inv_neg_s5 * s2

    d_div0 = tl.load(d_desc_ptr + base_d + 60, mask=mask, other=0.0) * tl.load(inv_std_ptr + 60)
    d_divp = tl.load(d_desc_ptr + base_d + 61, mask=mask, other=0.0) * tl.load(inv_std_ptr + 61)

    for c in tl.static_range(0, 8):
        s0c = tl.load(moments_ptr + (2 + c) * N + offs, mask=mask, other=0.0)
        dx0c = tl.load(d_desc_ptr + base_d + c, mask=mask, other=0.0) * tl.load(inv_std_ptr + c)
        tl.store(dm_soa_ptr + (2 + c) * N + offs, dx0c * inv0, mask=mask)
        d_div0 -= dx0c * s0c * (inv0 * inv0)

    x1_00 = tl.load(moments_ptr + 10*N + offs, mask=mask, other=0.0)*invp; x1_01 = tl.load(moments_ptr + 11*N + offs, mask=mask, other=0.0)*invp
    x1_02 = tl.load(moments_ptr + 12*N + offs, mask=mask, other=0.0)*invp; x1_03 = tl.load(moments_ptr + 13*N + offs, mask=mask, other=0.0)*invp
    x1_10 = tl.load(moments_ptr + 14*N + offs, mask=mask, other=0.0)*invp; x1_11 = tl.load(moments_ptr + 15*N + offs, mask=mask, other=0.0)*invp
    x1_12 = tl.load(moments_ptr + 16*N + offs, mask=mask, other=0.0)*invp; x1_13 = tl.load(moments_ptr + 17*N + offs, mask=mask, other=0.0)*invp
    x1_20 = tl.load(moments_ptr + 18*N + offs, mask=mask, other=0.0)*invp; x1_21 = tl.load(moments_ptr + 19*N + offs, mask=mask, other=0.0)*invp
    x1_22 = tl.load(moments_ptr + 20*N + offs, mask=mask, other=0.0)*invp; x1_23 = tl.load(moments_ptr + 21*N + offs, mask=mask, other=0.0)*invp
    a1_00, a1_01, a1_02, a1_03 = _align4(x1_00, x1_01, x1_02, x1_03, wa1_ptr)
    a1_10, a1_11, a1_12, a1_13 = _align4(x1_10, x1_11, x1_12, x1_13, wa1_ptr)
    a1_20, a1_21, a1_22, a1_23 = _align4(x1_20, x1_21, x1_22, x1_23, wa1_ptr)

    x2_00 = tl.load(moments_ptr + 22*N + offs, mask=mask, other=0.0)*invp; x2_01 = tl.load(moments_ptr + 23*N + offs, mask=mask, other=0.0)*invp
    x2_02 = tl.load(moments_ptr + 24*N + offs, mask=mask, other=0.0)*invp; x2_03 = tl.load(moments_ptr + 25*N + offs, mask=mask, other=0.0)*invp
    x2_10 = tl.load(moments_ptr + 26*N + offs, mask=mask, other=0.0)*invp; x2_11 = tl.load(moments_ptr + 27*N + offs, mask=mask, other=0.0)*invp
    x2_12 = tl.load(moments_ptr + 28*N + offs, mask=mask, other=0.0)*invp; x2_13 = tl.load(moments_ptr + 29*N + offs, mask=mask, other=0.0)*invp
    x2_20 = tl.load(moments_ptr + 30*N + offs, mask=mask, other=0.0)*invp; x2_21 = tl.load(moments_ptr + 31*N + offs, mask=mask, other=0.0)*invp
    x2_22 = tl.load(moments_ptr + 32*N + offs, mask=mask, other=0.0)*invp; x2_23 = tl.load(moments_ptr + 33*N + offs, mask=mask, other=0.0)*invp
    x2_30 = tl.load(moments_ptr + 34*N + offs, mask=mask, other=0.0)*invp; x2_31 = tl.load(moments_ptr + 35*N + offs, mask=mask, other=0.0)*invp
    x2_32 = tl.load(moments_ptr + 36*N + offs, mask=mask, other=0.0)*invp; x2_33 = tl.load(moments_ptr + 37*N + offs, mask=mask, other=0.0)*invp
    x2_40 = tl.load(moments_ptr + 38*N + offs, mask=mask, other=0.0)*invp; x2_41 = tl.load(moments_ptr + 39*N + offs, mask=mask, other=0.0)*invp
    x2_42 = tl.load(moments_ptr + 40*N + offs, mask=mask, other=0.0)*invp; x2_43 = tl.load(moments_ptr + 41*N + offs, mask=mask, other=0.0)*invp
    a2_00, a2_01, a2_02, a2_03 = _align4(x2_00, x2_01, x2_02, x2_03, wa2_ptr)
    a2_10, a2_11, a2_12, a2_13 = _align4(x2_10, x2_11, x2_12, x2_13, wa2_ptr)
    a2_20, a2_21, a2_22, a2_23 = _align4(x2_20, x2_21, x2_22, x2_23, wa2_ptr)
    a2_30, a2_31, a2_32, a2_33 = _align4(x2_30, x2_31, x2_32, x2_33, wa2_ptr)
    a2_40, a2_41, a2_42, a2_43 = _align4(x2_40, x2_41, x2_42, x2_43, wa2_ptr)

    wp00 = tl.load(wp2_ptr+0); wp01 = tl.load(wp2_ptr+1); wp10 = tl.load(wp2_ptr+2); wp11 = tl.load(wp2_ptr+3)
    wp20 = tl.load(wp2_ptr+4); wp21 = tl.load(wp2_ptr+5); wp30 = tl.load(wp2_ptr+6); wp31 = tl.load(wp2_ptr+7)
    p0 = a2_00*wp00+a2_01*wp10+a2_02*wp20+a2_03*wp30; p1 = a2_10*wp00+a2_11*wp10+a2_12*wp20+a2_13*wp30
    p2 = a2_20*wp00+a2_21*wp10+a2_22*wp20+a2_23*wp30; p3 = a2_30*wp00+a2_31*wp10+a2_32*wp20+a2_33*wp30; p4 = a2_40*wp00+a2_41*wp10+a2_42*wp20+a2_43*wp30
    q0 = a2_00*wp01+a2_01*wp11+a2_02*wp21+a2_03*wp31; q1 = a2_10*wp01+a2_11*wp11+a2_12*wp21+a2_13*wp31
    q2 = a2_20*wp01+a2_21*wp11+a2_22*wp21+a2_23*wp31; q3 = a2_30*wp01+a2_31*wp11+a2_32*wp21+a2_33*wp31; q4 = a2_40*wp01+a2_41*wp11+a2_42*wp21+a2_43*wp31

    # g1
    g00 = 2.0*tl.load(d_desc_ptr+base_d+8,mask=mask,other=0.0)*tl.load(inv_std_ptr+8); g01 = s2*tl.load(d_desc_ptr+base_d+9,mask=mask,other=0.0)*tl.load(inv_std_ptr+9)
    g02 = s2*tl.load(d_desc_ptr+base_d+10,mask=mask,other=0.0)*tl.load(inv_std_ptr+10); g03 = s2*tl.load(d_desc_ptr+base_d+11,mask=mask,other=0.0)*tl.load(inv_std_ptr+11)
    g11 = 2.0*tl.load(d_desc_ptr+base_d+12,mask=mask,other=0.0)*tl.load(inv_std_ptr+12); g12 = s2*tl.load(d_desc_ptr+base_d+13,mask=mask,other=0.0)*tl.load(inv_std_ptr+13)
    g13 = s2*tl.load(d_desc_ptr+base_d+14,mask=mask,other=0.0)*tl.load(inv_std_ptr+14); g22 = 2.0*tl.load(d_desc_ptr+base_d+15,mask=mask,other=0.0)*tl.load(inv_std_ptr+15)
    g23 = s2*tl.load(d_desc_ptr+base_d+16,mask=mask,other=0.0)*tl.load(inv_std_ptr+16); g33 = 2.0*tl.load(d_desc_ptr+base_d+17,mask=mask,other=0.0)*tl.load(inv_std_ptr+17)
    da1_00=a1_00*g00+a1_01*g01+a1_02*g02+a1_03*g03; da1_01=a1_00*g01+a1_01*g11+a1_02*g12+a1_03*g13; da1_02=a1_00*g02+a1_01*g12+a1_02*g22+a1_03*g23; da1_03=a1_00*g03+a1_01*g13+a1_02*g23+a1_03*g33
    da1_10=a1_10*g00+a1_11*g01+a1_12*g02+a1_13*g03; da1_11=a1_10*g01+a1_11*g11+a1_12*g12+a1_13*g13; da1_12=a1_10*g02+a1_11*g12+a1_12*g22+a1_13*g23; da1_13=a1_10*g03+a1_11*g13+a1_12*g23+a1_13*g33
    da1_20=a1_20*g00+a1_21*g01+a1_22*g02+a1_23*g03; da1_21=a1_20*g01+a1_21*g11+a1_22*g12+a1_23*g13; da1_22=a1_20*g02+a1_21*g12+a1_22*g22+a1_23*g23; da1_23=a1_20*g03+a1_21*g13+a1_22*g23+a1_23*g33

    # g2
    g00=2.0*tl.load(d_desc_ptr+base_d+18,mask=mask,other=0.0)*tl.load(inv_std_ptr+18); g01=s2*tl.load(d_desc_ptr+base_d+19,mask=mask,other=0.0)*tl.load(inv_std_ptr+19)
    g02=s2*tl.load(d_desc_ptr+base_d+20,mask=mask,other=0.0)*tl.load(inv_std_ptr+20); g03=s2*tl.load(d_desc_ptr+base_d+21,mask=mask,other=0.0)*tl.load(inv_std_ptr+21)
    g11=2.0*tl.load(d_desc_ptr+base_d+22,mask=mask,other=0.0)*tl.load(inv_std_ptr+22); g12=s2*tl.load(d_desc_ptr+base_d+23,mask=mask,other=0.0)*tl.load(inv_std_ptr+23)
    g13=s2*tl.load(d_desc_ptr+base_d+24,mask=mask,other=0.0)*tl.load(inv_std_ptr+24); g22=2.0*tl.load(d_desc_ptr+base_d+25,mask=mask,other=0.0)*tl.load(inv_std_ptr+25)
    g23=s2*tl.load(d_desc_ptr+base_d+26,mask=mask,other=0.0)*tl.load(inv_std_ptr+26); g33=2.0*tl.load(d_desc_ptr+base_d+27,mask=mask,other=0.0)*tl.load(inv_std_ptr+27)
    da2_00=a2_00*g00+a2_01*g01+a2_02*g02+a2_03*g03; da2_01=a2_00*g01+a2_01*g11+a2_02*g12+a2_03*g13; da2_02=a2_00*g02+a2_01*g12+a2_02*g22+a2_03*g23; da2_03=a2_00*g03+a2_01*g13+a2_02*g23+a2_03*g33
    da2_10=a2_10*g00+a2_11*g01+a2_12*g02+a2_13*g03; da2_11=a2_10*g01+a2_11*g11+a2_12*g12+a2_13*g13; da2_12=a2_10*g02+a2_11*g12+a2_12*g22+a2_13*g23; da2_13=a2_10*g03+a2_11*g13+a2_12*g23+a2_13*g33
    da2_20=a2_20*g00+a2_21*g01+a2_22*g02+a2_23*g03; da2_21=a2_20*g01+a2_21*g11+a2_22*g12+a2_23*g13; da2_22=a2_20*g02+a2_21*g12+a2_22*g22+a2_23*g23; da2_23=a2_20*g03+a2_21*g13+a2_22*g23+a2_23*g33
    da2_30=a2_30*g00+a2_31*g01+a2_32*g02+a2_33*g03; da2_31=a2_30*g01+a2_31*g11+a2_32*g12+a2_33*g13; da2_32=a2_30*g02+a2_31*g12+a2_32*g22+a2_33*g23; da2_33=a2_30*g03+a2_31*g13+a2_32*g23+a2_33*g33
    da2_40=a2_40*g00+a2_41*g01+a2_42*g02+a2_43*g03; da2_41=a2_40*g01+a2_41*g11+a2_42*g12+a2_43*g13; da2_42=a2_40*g02+a2_41*g12+a2_42*g22+a2_43*g23; da2_43=a2_40*g03+a2_41*g13+a2_42*g23+a2_43*g33

    # b112 + quartic probe b=0 (p)
    Q00=-p2*inv_s6+p4*inv_s2; Q11=-p2*inv_s6-p4*inv_s2; Q22=2.0*p2*inv_s6; Q01=p0*inv_s2; Q12=p1*inv_s2; Q02=p3*inv_s2
    qv0x=Q00*a1_00+Q01*a1_10+Q02*a1_20; qv0y=Q01*a1_00+Q11*a1_10+Q12*a1_20; qv0z=Q02*a1_00+Q12*a1_10+Q22*a1_20
    qv1x=Q00*a1_01+Q01*a1_11+Q02*a1_21; qv1y=Q01*a1_01+Q11*a1_11+Q12*a1_21; qv1z=Q02*a1_01+Q12*a1_11+Q22*a1_21
    qv2x=Q00*a1_02+Q01*a1_12+Q02*a1_22; qv2y=Q01*a1_02+Q11*a1_12+Q12*a1_22; qv2z=Q02*a1_02+Q12*a1_12+Q22*a1_22
    qv3x=Q00*a1_03+Q01*a1_13+Q02*a1_23; qv3y=Q01*a1_03+Q11*a1_13+Q12*a1_23; qv3z=Q02*a1_03+Q12*a1_13+Q22*a1_23
    c00=inv_neg_s5*tl.load(d_desc_ptr+base_d+28,mask=mask,other=0.0)*tl.load(inv_std_ptr+28); c01=inv_neg_s5_s2*tl.load(d_desc_ptr+base_d+30,mask=mask,other=0.0)*tl.load(inv_std_ptr+30)
    c02=inv_neg_s5_s2*tl.load(d_desc_ptr+base_d+32,mask=mask,other=0.0)*tl.load(inv_std_ptr+32); c03=inv_neg_s5_s2*tl.load(d_desc_ptr+base_d+34,mask=mask,other=0.0)*tl.load(inv_std_ptr+34)
    c11=inv_neg_s5*tl.load(d_desc_ptr+base_d+36,mask=mask,other=0.0)*tl.load(inv_std_ptr+36); c12=inv_neg_s5_s2*tl.load(d_desc_ptr+base_d+38,mask=mask,other=0.0)*tl.load(inv_std_ptr+38)
    c13=inv_neg_s5_s2*tl.load(d_desc_ptr+base_d+40,mask=mask,other=0.0)*tl.load(inv_std_ptr+40); c22=inv_neg_s5*tl.load(d_desc_ptr+base_d+42,mask=mask,other=0.0)*tl.load(inv_std_ptr+42)
    c23=inv_neg_s5_s2*tl.load(d_desc_ptr+base_d+44,mask=mask,other=0.0)*tl.load(inv_std_ptr+44); c33=inv_neg_s5*tl.load(d_desc_ptr+base_d+46,mask=mask,other=0.0)*tl.load(inv_std_ptr+46)
    dq0=2.0*tl.load(d_desc_ptr+base_d+52,mask=mask,other=0.0)*tl.load(inv_std_ptr+52); dq1=2.0*tl.load(d_desc_ptr+base_d+53,mask=mask,other=0.0)*tl.load(inv_std_ptr+53)
    dq2=2.0*tl.load(d_desc_ptr+base_d+54,mask=mask,other=0.0)*tl.load(inv_std_ptr+54); dq3=2.0*tl.load(d_desc_ptr+base_d+55,mask=mask,other=0.0)*tl.load(inv_std_ptr+55)
    t0x=2.0*c00*a1_00+c01*a1_01+c02*a1_02+c03*a1_03+dq0*qv0x; t0y=2.0*c00*a1_10+c01*a1_11+c02*a1_12+c03*a1_13+dq0*qv0y; t0z=2.0*c00*a1_20+c01*a1_21+c02*a1_22+c03*a1_23+dq0*qv0z
    t1x=c01*a1_00+2.0*c11*a1_01+c12*a1_02+c13*a1_03+dq1*qv1x; t1y=c01*a1_10+2.0*c11*a1_11+c12*a1_12+c13*a1_13+dq1*qv1y; t1z=c01*a1_20+2.0*c11*a1_21+c12*a1_22+c13*a1_23+dq1*qv1z
    t2x=c02*a1_00+c12*a1_01+2.0*c22*a1_02+c23*a1_03+dq2*qv2x; t2y=c02*a1_10+c12*a1_11+2.0*c22*a1_12+c23*a1_13+dq2*qv2y; t2z=c02*a1_20+c12*a1_21+2.0*c22*a1_22+c23*a1_23+dq2*qv2z
    t3x=c03*a1_00+c13*a1_01+c23*a1_02+2.0*c33*a1_03+dq3*qv3x; t3y=c03*a1_10+c13*a1_11+c23*a1_12+2.0*c33*a1_13+dq3*qv3y; t3z=c03*a1_20+c13*a1_21+c23*a1_22+2.0*c33*a1_23+dq3*qv3z
    da1_00+=Q00*t0x+Q01*t0y+Q02*t0z; da1_10+=Q01*t0x+Q11*t0y+Q12*t0z; da1_20+=Q02*t0x+Q12*t0y+Q22*t0z
    da1_01+=Q00*t1x+Q01*t1y+Q02*t1z; da1_11+=Q01*t1x+Q11*t1y+Q12*t1z; da1_21+=Q02*t1x+Q12*t1y+Q22*t1z
    da1_02+=Q00*t2x+Q01*t2y+Q02*t2z; da1_12+=Q01*t2x+Q11*t2y+Q12*t2z; da1_22+=Q02*t2x+Q12*t2y+Q22*t2z
    da1_03+=Q00*t3x+Q01*t3y+Q02*t3z; da1_13+=Q01*t3x+Q11*t3y+Q12*t3z; da1_23+=Q02*t3x+Q12*t3y+Q22*t3z
    dQ00=c00*a1_00*a1_00+c01*a1_00*a1_01+c02*a1_00*a1_02+c03*a1_00*a1_03+c11*a1_01*a1_01+c12*a1_01*a1_02+c13*a1_01*a1_03+c22*a1_02*a1_02+c23*a1_02*a1_03+c33*a1_03*a1_03+dq0*qv0x*a1_00+dq1*qv1x*a1_01+dq2*qv2x*a1_02+dq3*qv3x*a1_03
    dQ11=c00*a1_10*a1_10+c01*a1_10*a1_11+c02*a1_10*a1_12+c03*a1_10*a1_13+c11*a1_11*a1_11+c12*a1_11*a1_12+c13*a1_11*a1_13+c22*a1_12*a1_12+c23*a1_12*a1_13+c33*a1_13*a1_13+dq0*qv0y*a1_10+dq1*qv1y*a1_11+dq2*qv2y*a1_12+dq3*qv3y*a1_13
    dQ22=c00*a1_20*a1_20+c01*a1_20*a1_21+c02*a1_20*a1_22+c03*a1_20*a1_23+c11*a1_21*a1_21+c12*a1_21*a1_22+c13*a1_21*a1_23+c22*a1_22*a1_22+c23*a1_22*a1_23+c33*a1_23*a1_23+dq0*qv0z*a1_20+dq1*qv1z*a1_21+dq2*qv2z*a1_22+dq3*qv3z*a1_23
    dQ01=2.0*(c00*a1_00*a1_10+c11*a1_01*a1_11+c22*a1_02*a1_12+c33*a1_03*a1_13)+c01*(a1_00*a1_11+a1_01*a1_10)+c02*(a1_00*a1_12+a1_02*a1_10)+c03*(a1_00*a1_13+a1_03*a1_10)+c12*(a1_01*a1_12+a1_02*a1_11)+c13*(a1_01*a1_13+a1_03*a1_11)+c23*(a1_02*a1_13+a1_03*a1_12)+dq0*(qv0x*a1_10+qv0y*a1_00)+dq1*(qv1x*a1_11+qv1y*a1_01)+dq2*(qv2x*a1_12+qv2y*a1_02)+dq3*(qv3x*a1_13+qv3y*a1_03)
    dQ12=2.0*(c00*a1_10*a1_20+c11*a1_11*a1_21+c22*a1_12*a1_22+c33*a1_13*a1_23)+c01*(a1_10*a1_21+a1_11*a1_20)+c02*(a1_10*a1_22+a1_12*a1_20)+c03*(a1_10*a1_23+a1_13*a1_20)+c12*(a1_11*a1_22+a1_12*a1_21)+c13*(a1_11*a1_23+a1_13*a1_21)+c23*(a1_12*a1_23+a1_13*a1_22)+dq0*(qv0y*a1_20+qv0z*a1_10)+dq1*(qv1y*a1_21+qv1z*a1_11)+dq2*(qv2y*a1_22+qv2z*a1_12)+dq3*(qv3y*a1_23+qv3z*a1_13)
    dQ02=2.0*(c00*a1_00*a1_20+c11*a1_01*a1_21+c22*a1_02*a1_22+c33*a1_03*a1_23)+c01*(a1_00*a1_21+a1_01*a1_20)+c02*(a1_00*a1_22+a1_02*a1_20)+c03*(a1_00*a1_23+a1_03*a1_20)+c12*(a1_01*a1_22+a1_02*a1_21)+c13*(a1_01*a1_23+a1_03*a1_21)+c23*(a1_02*a1_23+a1_03*a1_22)+dq0*(qv0x*a1_20+qv0z*a1_00)+dq1*(qv1x*a1_21+qv1z*a1_01)+dq2*(qv2x*a1_22+qv2z*a1_02)+dq3*(qv3x*a1_23+qv3z*a1_03)
    dp0=dQ01*inv_s2; dp1=dQ12*inv_s2; dp2=(-dQ00-dQ11+2.0*dQ22)*inv_s6; dp3=dQ02*inv_s2; dp4=(dQ00-dQ11)*inv_s2

    # b112 + quartic probe b=1 (q)
    Q00=-q2*inv_s6+q4*inv_s2; Q11=-q2*inv_s6-q4*inv_s2; Q22=2.0*q2*inv_s6; Q01=q0*inv_s2; Q12=q1*inv_s2; Q02=q3*inv_s2
    qv0x=Q00*a1_00+Q01*a1_10+Q02*a1_20; qv0y=Q01*a1_00+Q11*a1_10+Q12*a1_20; qv0z=Q02*a1_00+Q12*a1_10+Q22*a1_20
    qv1x=Q00*a1_01+Q01*a1_11+Q02*a1_21; qv1y=Q01*a1_01+Q11*a1_11+Q12*a1_21; qv1z=Q02*a1_01+Q12*a1_11+Q22*a1_21
    qv2x=Q00*a1_02+Q01*a1_12+Q02*a1_22; qv2y=Q01*a1_02+Q11*a1_12+Q12*a1_22; qv2z=Q02*a1_02+Q12*a1_12+Q22*a1_22
    qv3x=Q00*a1_03+Q01*a1_13+Q02*a1_23; qv3y=Q01*a1_03+Q11*a1_13+Q12*a1_23; qv3z=Q02*a1_03+Q12*a1_13+Q22*a1_23
    c00=inv_neg_s5*tl.load(d_desc_ptr+base_d+29,mask=mask,other=0.0)*tl.load(inv_std_ptr+29); c01=inv_neg_s5_s2*tl.load(d_desc_ptr+base_d+31,mask=mask,other=0.0)*tl.load(inv_std_ptr+31)
    c02=inv_neg_s5_s2*tl.load(d_desc_ptr+base_d+33,mask=mask,other=0.0)*tl.load(inv_std_ptr+33); c03=inv_neg_s5_s2*tl.load(d_desc_ptr+base_d+35,mask=mask,other=0.0)*tl.load(inv_std_ptr+35)
    c11=inv_neg_s5*tl.load(d_desc_ptr+base_d+37,mask=mask,other=0.0)*tl.load(inv_std_ptr+37); c12=inv_neg_s5_s2*tl.load(d_desc_ptr+base_d+39,mask=mask,other=0.0)*tl.load(inv_std_ptr+39)
    c13=inv_neg_s5_s2*tl.load(d_desc_ptr+base_d+41,mask=mask,other=0.0)*tl.load(inv_std_ptr+41); c22=inv_neg_s5*tl.load(d_desc_ptr+base_d+43,mask=mask,other=0.0)*tl.load(inv_std_ptr+43)
    c23=inv_neg_s5_s2*tl.load(d_desc_ptr+base_d+45,mask=mask,other=0.0)*tl.load(inv_std_ptr+45); c33=inv_neg_s5*tl.load(d_desc_ptr+base_d+47,mask=mask,other=0.0)*tl.load(inv_std_ptr+47)
    dq0=2.0*tl.load(d_desc_ptr+base_d+56,mask=mask,other=0.0)*tl.load(inv_std_ptr+56); dq1=2.0*tl.load(d_desc_ptr+base_d+57,mask=mask,other=0.0)*tl.load(inv_std_ptr+57)
    dq2=2.0*tl.load(d_desc_ptr+base_d+58,mask=mask,other=0.0)*tl.load(inv_std_ptr+58); dq3=2.0*tl.load(d_desc_ptr+base_d+59,mask=mask,other=0.0)*tl.load(inv_std_ptr+59)
    t0x=2.0*c00*a1_00+c01*a1_01+c02*a1_02+c03*a1_03+dq0*qv0x; t0y=2.0*c00*a1_10+c01*a1_11+c02*a1_12+c03*a1_13+dq0*qv0y; t0z=2.0*c00*a1_20+c01*a1_21+c02*a1_22+c03*a1_23+dq0*qv0z
    t1x=c01*a1_00+2.0*c11*a1_01+c12*a1_02+c13*a1_03+dq1*qv1x; t1y=c01*a1_10+2.0*c11*a1_11+c12*a1_12+c13*a1_13+dq1*qv1y; t1z=c01*a1_20+2.0*c11*a1_21+c12*a1_22+c13*a1_23+dq1*qv1z
    t2x=c02*a1_00+c12*a1_01+2.0*c22*a1_02+c23*a1_03+dq2*qv2x; t2y=c02*a1_10+c12*a1_11+2.0*c22*a1_12+c23*a1_13+dq2*qv2y; t2z=c02*a1_20+c12*a1_21+2.0*c22*a1_22+c23*a1_23+dq2*qv2z
    t3x=c03*a1_00+c13*a1_01+c23*a1_02+2.0*c33*a1_03+dq3*qv3x; t3y=c03*a1_10+c13*a1_11+c23*a1_12+2.0*c33*a1_13+dq3*qv3y; t3z=c03*a1_20+c13*a1_21+c23*a1_22+2.0*c33*a1_23+dq3*qv3z
    da1_00+=Q00*t0x+Q01*t0y+Q02*t0z; da1_10+=Q01*t0x+Q11*t0y+Q12*t0z; da1_20+=Q02*t0x+Q12*t0y+Q22*t0z
    da1_01+=Q00*t1x+Q01*t1y+Q02*t1z; da1_11+=Q01*t1x+Q11*t1y+Q12*t1z; da1_21+=Q02*t1x+Q12*t1y+Q22*t1z
    da1_02+=Q00*t2x+Q01*t2y+Q02*t2z; da1_12+=Q01*t2x+Q11*t2y+Q12*t2z; da1_22+=Q02*t2x+Q12*t2y+Q22*t2z
    da1_03+=Q00*t3x+Q01*t3y+Q02*t3z; da1_13+=Q01*t3x+Q11*t3y+Q12*t3z; da1_23+=Q02*t3x+Q12*t3y+Q22*t3z
    dQ00=c00*a1_00*a1_00+c01*a1_00*a1_01+c02*a1_00*a1_02+c03*a1_00*a1_03+c11*a1_01*a1_01+c12*a1_01*a1_02+c13*a1_01*a1_03+c22*a1_02*a1_02+c23*a1_02*a1_03+c33*a1_03*a1_03+dq0*qv0x*a1_00+dq1*qv1x*a1_01+dq2*qv2x*a1_02+dq3*qv3x*a1_03
    dQ11=c00*a1_10*a1_10+c01*a1_10*a1_11+c02*a1_10*a1_12+c03*a1_10*a1_13+c11*a1_11*a1_11+c12*a1_11*a1_12+c13*a1_11*a1_13+c22*a1_12*a1_12+c23*a1_12*a1_13+c33*a1_13*a1_13+dq0*qv0y*a1_10+dq1*qv1y*a1_11+dq2*qv2y*a1_12+dq3*qv3y*a1_13
    dQ22=c00*a1_20*a1_20+c01*a1_20*a1_21+c02*a1_20*a1_22+c03*a1_20*a1_23+c11*a1_21*a1_21+c12*a1_21*a1_22+c13*a1_21*a1_23+c22*a1_22*a1_22+c23*a1_22*a1_23+c33*a1_23*a1_23+dq0*qv0z*a1_20+dq1*qv1z*a1_21+dq2*qv2z*a1_22+dq3*qv3z*a1_23
    dQ01=2.0*(c00*a1_00*a1_10+c11*a1_01*a1_11+c22*a1_02*a1_12+c33*a1_03*a1_13)+c01*(a1_00*a1_11+a1_01*a1_10)+c02*(a1_00*a1_12+a1_02*a1_10)+c03*(a1_00*a1_13+a1_03*a1_10)+c12*(a1_01*a1_12+a1_02*a1_11)+c13*(a1_01*a1_13+a1_03*a1_11)+c23*(a1_02*a1_13+a1_03*a1_12)+dq0*(qv0x*a1_10+qv0y*a1_00)+dq1*(qv1x*a1_11+qv1y*a1_01)+dq2*(qv2x*a1_12+qv2y*a1_02)+dq3*(qv3x*a1_13+qv3y*a1_03)
    dQ12=2.0*(c00*a1_10*a1_20+c11*a1_11*a1_21+c22*a1_12*a1_22+c33*a1_13*a1_23)+c01*(a1_10*a1_21+a1_11*a1_20)+c02*(a1_10*a1_22+a1_12*a1_20)+c03*(a1_10*a1_23+a1_13*a1_20)+c12*(a1_11*a1_22+a1_12*a1_21)+c13*(a1_11*a1_23+a1_13*a1_21)+c23*(a1_12*a1_23+a1_13*a1_22)+dq0*(qv0y*a1_20+qv0z*a1_10)+dq1*(qv1y*a1_21+qv1z*a1_11)+dq2*(qv2y*a1_22+qv2z*a1_12)+dq3*(qv3y*a1_23+qv3z*a1_13)
    dQ02=2.0*(c00*a1_00*a1_20+c11*a1_01*a1_21+c22*a1_02*a1_22+c33*a1_03*a1_23)+c01*(a1_00*a1_21+a1_01*a1_20)+c02*(a1_00*a1_22+a1_02*a1_20)+c03*(a1_00*a1_23+a1_03*a1_20)+c12*(a1_01*a1_22+a1_02*a1_21)+c13*(a1_01*a1_23+a1_03*a1_21)+c23*(a1_02*a1_23+a1_03*a1_22)+dq0*(qv0x*a1_20+qv0z*a1_00)+dq1*(qv1x*a1_21+qv1z*a1_01)+dq2*(qv2x*a1_22+qv2z*a1_02)+dq3*(qv3x*a1_23+qv3z*a1_03)
    dq0_=dQ01*inv_s2; dq1_=dQ12*inv_s2; dq2_=(-dQ00-dQ11+2.0*dQ22)*inv_s6; dq3_=dQ02*inv_s2; dq4_=(dQ00-dQ11)*inv_s2

    # b222
    s3 = 1.7320508075688772
    db0 = tl.load(d_desc_ptr+base_d+48,mask=mask,other=0.0)*tl.load(inv_std_ptr+48)
    db1 = s3*tl.load(d_desc_ptr+base_d+49,mask=mask,other=0.0)*tl.load(inv_std_ptr+49)
    db2 = s3*tl.load(d_desc_ptr+base_d+50,mask=mask,other=0.0)*tl.load(inv_std_ptr+50)
    db3 = tl.load(d_desc_ptr+base_d+51,mask=mask,other=0.0)*tl.load(inv_std_ptr+51)
    pp0,pp1,pp2,pp3,pp4 = _b222_B(p0,p1,p2,p3,p4, p0,p1,p2,p3,p4)
    pq0,pq1,pq2,pq3,pq4 = _b222_B(p0,p1,p2,p3,p4, q0,q1,q2,q3,q4)
    qq0,qq1,qq2,qq3,qq4 = _b222_B(q0,q1,q2,q3,q4, q0,q1,q2,q3,q4)
    dp0+=3.0*db0*pp0+2.0*db1*pq0+db2*qq0; dp1+=3.0*db0*pp1+2.0*db1*pq1+db2*qq1; dp2+=3.0*db0*pp2+2.0*db1*pq2+db2*qq2; dp3+=3.0*db0*pp3+2.0*db1*pq3+db2*qq3; dp4+=3.0*db0*pp4+2.0*db1*pq4+db2*qq4
    dq0_+=db1*pp0+2.0*db2*pq0+3.0*db3*qq0; dq1_+=db1*pp1+2.0*db2*pq1+3.0*db3*qq1; dq2_+=db1*pp2+2.0*db2*pq2+3.0*db3*qq2; dq3_+=db1*pp3+2.0*db2*pq3+3.0*db3*qq3; dq4_+=db1*pp4+2.0*db2*pq4+3.0*db3*qq4

    da2_00+=dp0*wp00+dq0_*wp01; da2_01+=dp0*wp10+dq0_*wp11; da2_02+=dp0*wp20+dq0_*wp21; da2_03+=dp0*wp30+dq0_*wp31
    da2_10+=dp1*wp00+dq1_*wp01; da2_11+=dp1*wp10+dq1_*wp11; da2_12+=dp1*wp20+dq1_*wp21; da2_13+=dp1*wp30+dq1_*wp31
    da2_20+=dp2*wp00+dq2_*wp01; da2_21+=dp2*wp10+dq2_*wp11; da2_22+=dp2*wp20+dq2_*wp21; da2_23+=dp2*wp30+dq2_*wp31
    da2_30+=dp3*wp00+dq3_*wp01; da2_31+=dp3*wp10+dq3_*wp11; da2_32+=dp3*wp20+dq3_*wp21; da2_33+=dp3*wp30+dq3_*wp31
    da2_40+=dp4*wp00+dq4_*wp01; da2_41+=dp4*wp10+dq4_*wp11; da2_42+=dp4*wp20+dq4_*wp21; da2_43+=dp4*wp30+dq4_*wp31

    dx1_00,dx1_01,dx1_02,dx1_03 = _align4_T(da1_00,da1_01,da1_02,da1_03, wa1_ptr)
    dx1_10,dx1_11,dx1_12,dx1_13 = _align4_T(da1_10,da1_11,da1_12,da1_13, wa1_ptr)
    dx1_20,dx1_21,dx1_22,dx1_23 = _align4_T(da1_20,da1_21,da1_22,da1_23, wa1_ptr)
    r00,r01,r02,r03 = _align4_T(da2_00,da2_01,da2_02,da2_03, wa2_ptr)
    r10,r11,r12,r13 = _align4_T(da2_10,da2_11,da2_12,da2_13, wa2_ptr)
    r20,r21,r22,r23 = _align4_T(da2_20,da2_21,da2_22,da2_23, wa2_ptr)
    r30,r31,r32,r33 = _align4_T(da2_30,da2_31,da2_32,da2_33, wa2_ptr)
    r40,r41,r42,r43 = _align4_T(da2_40,da2_41,da2_42,da2_43, wa2_ptr)

    dot_p = (
        dx1_00*x1_00+dx1_01*x1_01+dx1_02*x1_02+dx1_03*x1_03
        + dx1_10*x1_10+dx1_11*x1_11+dx1_12*x1_12+dx1_13*x1_13
        + dx1_20*x1_20+dx1_21*x1_21+dx1_22*x1_22+dx1_23*x1_23
        + r00*x2_00+r01*x2_01+r02*x2_02+r03*x2_03
        + r10*x2_10+r11*x2_11+r12*x2_12+r13*x2_13
        + r20*x2_20+r21*x2_21+r22*x2_22+r23*x2_23
        + r30*x2_30+r31*x2_31+r32*x2_32+r33*x2_33
        + r40*x2_40+r41*x2_41+r42*x2_42+r43*x2_43
    )
    d_divp -= dot_p * invp
    tl.store(dm_soa_ptr + 0*N + offs, d_div0 * (0.5 * inv0), mask=mask)
    tl.store(dm_soa_ptr + 1*N + offs, d_divp * (0.5 * invp), mask=mask)
    tl.store(dm_soa_ptr + 10*N + offs, dx1_00*invp, mask=mask); tl.store(dm_soa_ptr + 11*N + offs, dx1_01*invp, mask=mask)
    tl.store(dm_soa_ptr + 12*N + offs, dx1_02*invp, mask=mask); tl.store(dm_soa_ptr + 13*N + offs, dx1_03*invp, mask=mask)
    tl.store(dm_soa_ptr + 14*N + offs, dx1_10*invp, mask=mask); tl.store(dm_soa_ptr + 15*N + offs, dx1_11*invp, mask=mask)
    tl.store(dm_soa_ptr + 16*N + offs, dx1_12*invp, mask=mask); tl.store(dm_soa_ptr + 17*N + offs, dx1_13*invp, mask=mask)
    tl.store(dm_soa_ptr + 18*N + offs, dx1_20*invp, mask=mask); tl.store(dm_soa_ptr + 19*N + offs, dx1_21*invp, mask=mask)
    tl.store(dm_soa_ptr + 20*N + offs, dx1_22*invp, mask=mask); tl.store(dm_soa_ptr + 21*N + offs, dx1_23*invp, mask=mask)
    tl.store(dm_soa_ptr + 22*N + offs, r00*invp, mask=mask); tl.store(dm_soa_ptr + 23*N + offs, r01*invp, mask=mask)
    tl.store(dm_soa_ptr + 24*N + offs, r02*invp, mask=mask); tl.store(dm_soa_ptr + 25*N + offs, r03*invp, mask=mask)
    tl.store(dm_soa_ptr + 26*N + offs, r10*invp, mask=mask); tl.store(dm_soa_ptr + 27*N + offs, r11*invp, mask=mask)
    tl.store(dm_soa_ptr + 28*N + offs, r12*invp, mask=mask); tl.store(dm_soa_ptr + 29*N + offs, r13*invp, mask=mask)
    tl.store(dm_soa_ptr + 30*N + offs, r20*invp, mask=mask); tl.store(dm_soa_ptr + 31*N + offs, r21*invp, mask=mask)
    tl.store(dm_soa_ptr + 32*N + offs, r22*invp, mask=mask); tl.store(dm_soa_ptr + 33*N + offs, r23*invp, mask=mask)
    tl.store(dm_soa_ptr + 34*N + offs, r30*invp, mask=mask); tl.store(dm_soa_ptr + 35*N + offs, r31*invp, mask=mask)
    tl.store(dm_soa_ptr + 36*N + offs, r32*invp, mask=mask); tl.store(dm_soa_ptr + 37*N + offs, r33*invp, mask=mask)
    tl.store(dm_soa_ptr + 38*N + offs, r40*invp, mask=mask); tl.store(dm_soa_ptr + 39*N + offs, r41*invp, mask=mask)
    tl.store(dm_soa_ptr + 40*N + offs, r42*invp, mask=mask); tl.store(dm_soa_ptr + 41*N + offs, r43*invp, mask=mask)


@triton.jit
def pass2_warp_sym_l1_kernel(
    pos_x, pos_y, pos_z, ltype_ptr, nbr_aos_ptr, nbr_cnt_ptr, cell_ptr,
    sp_c0, sp_c1, sp_c2, sp_c3, pf_scale, pf_shift, dm_aos_ptr,
    force_ptr, atom_vir_ptr,
    N, CAP, K_TYPES, N_BINS, INV_H,
    BLOCK_E: tl.constexpr,
    USE_F64_COORDS: tl.constexpr,
    COMPUTE_VIRIAL: tl.constexpr,
):
    i = tl.program_id(0)
    if i >= N:
        return
    xi = tl.load(pos_x + i); yi = tl.load(pos_y + i); zi = tl.load(pos_z + i)
    ti = tl.load(ltype_ptr + i); cnt = tl.load(nbr_cnt_ptr + i)
    a0 = tl.load(cell_ptr + 0); a1 = tl.load(cell_ptr + 1); a2 = tl.load(cell_ptr + 2)
    b0 = tl.load(cell_ptr + 3); b1 = tl.load(cell_ptr + 4); b2 = tl.load(cell_ptr + 5)
    c0 = tl.load(cell_ptr + 6); c1 = tl.load(cell_ptr + 7); c2 = tl.load(cell_ptr + 8)

    ib = i * 48
    dd0 = tl.load(dm_aos_ptr + ib + 0); ddp = tl.load(dm_aos_ptr + ib + 1)
    ds0_0 = tl.load(dm_aos_ptr + ib + 2); ds0_1 = tl.load(dm_aos_ptr + ib + 3); ds0_2 = tl.load(dm_aos_ptr + ib + 4); ds0_3 = tl.load(dm_aos_ptr + ib + 5)
    ds0_4 = tl.load(dm_aos_ptr + ib + 6); ds0_5 = tl.load(dm_aos_ptr + ib + 7); ds0_6 = tl.load(dm_aos_ptr + ib + 8); ds0_7 = tl.load(dm_aos_ptr + ib + 9)
    ds1_00 = tl.load(dm_aos_ptr + ib + 10); ds1_01 = tl.load(dm_aos_ptr + ib + 11); ds1_02 = tl.load(dm_aos_ptr + ib + 12); ds1_03 = tl.load(dm_aos_ptr + ib + 13)
    ds1_10 = tl.load(dm_aos_ptr + ib + 14); ds1_11 = tl.load(dm_aos_ptr + ib + 15); ds1_12 = tl.load(dm_aos_ptr + ib + 16); ds1_13 = tl.load(dm_aos_ptr + ib + 17)
    ds1_20 = tl.load(dm_aos_ptr + ib + 18); ds1_21 = tl.load(dm_aos_ptr + ib + 19); ds1_22 = tl.load(dm_aos_ptr + ib + 20); ds1_23 = tl.load(dm_aos_ptr + ib + 21)
    ds2_00 = tl.load(dm_aos_ptr + ib + 22); ds2_01 = tl.load(dm_aos_ptr + ib + 23); ds2_02 = tl.load(dm_aos_ptr + ib + 24); ds2_03 = tl.load(dm_aos_ptr + ib + 25)
    ds2_10 = tl.load(dm_aos_ptr + ib + 26); ds2_11 = tl.load(dm_aos_ptr + ib + 27); ds2_12 = tl.load(dm_aos_ptr + ib + 28); ds2_13 = tl.load(dm_aos_ptr + ib + 29)
    ds2_20 = tl.load(dm_aos_ptr + ib + 30); ds2_21 = tl.load(dm_aos_ptr + ib + 31); ds2_22 = tl.load(dm_aos_ptr + ib + 32); ds2_23 = tl.load(dm_aos_ptr + ib + 33)
    ds2_30 = tl.load(dm_aos_ptr + ib + 34); ds2_31 = tl.load(dm_aos_ptr + ib + 35); ds2_32 = tl.load(dm_aos_ptr + ib + 36); ds2_33 = tl.load(dm_aos_ptr + ib + 37)
    ds2_40 = tl.load(dm_aos_ptr + ib + 38); ds2_41 = tl.load(dm_aos_ptr + ib + 39); ds2_42 = tl.load(dm_aos_ptr + ib + 40); ds2_43 = tl.load(dm_aos_ptr + ib + 41)

    fx = tl.zeros((BLOCK_E,), dtype=tl.float64); fy = tl.zeros((BLOCK_E,), dtype=tl.float64); fz = tl.zeros((BLOCK_E,), dtype=tl.float64)
    v00 = tl.zeros((BLOCK_E,), dtype=tl.float64); v01 = tl.zeros((BLOCK_E,), dtype=tl.float64); v02 = tl.zeros((BLOCK_E,), dtype=tl.float64)
    v10 = tl.zeros((BLOCK_E,), dtype=tl.float64); v11 = tl.zeros((BLOCK_E,), dtype=tl.float64); v12 = tl.zeros((BLOCK_E,), dtype=tl.float64)
    v20 = tl.zeros((BLOCK_E,), dtype=tl.float64); v21 = tl.zeros((BLOCK_E,), dtype=tl.float64); v22 = tl.zeros((BLOCK_E,), dtype=tl.float64)

    s3 = 1.7320508075688772; inv_rc = 0.16666666666666666; dchi_coef = -280.0 * inv_rc
    offs_e = tl.arange(0, BLOCK_E); row = i * CAP
    k0 = 0
    while k0 < cnt:
        ke = k0 + offs_e
        valid = ke < cnt
        packed = tl.load(nbr_aos_ptr + row + ke, mask=valid, other=0)
        j = packed & 0x7FFFFF
        if USE_F64_COORDS:
            sx = (((packed >> 23) & 7) - 3).to(tl.float64); sy = (((packed >> 26) & 7) - 3).to(tl.float64); sz = (((packed >> 29) & 7) - 3).to(tl.float64)
            dx64 = tl.load(pos_x + j, mask=valid, other=0.0) + sx * a0 + sy * b0 + sz * c0 - xi
            dy64 = tl.load(pos_y + j, mask=valid, other=0.0) + sx * a1 + sy * b1 + sz * c1 - yi
            dz64 = tl.load(pos_z + j, mask=valid, other=0.0) + sx * a2 + sy * b2 + sz * c2 - zi
            dx = dx64.to(tl.float32); dy = dy64.to(tl.float32); dz = dz64.to(tl.float32)
        else:
            sx = (((packed >> 23) & 7) - 3).to(tl.float32); sy = (((packed >> 26) & 7) - 3).to(tl.float32); sz = (((packed >> 29) & 7) - 3).to(tl.float32)
            dx = tl.load(pos_x + j, mask=valid, other=0.0) + sx * a0 + sy * b0 + sz * c0 - xi
            dy = tl.load(pos_y + j, mask=valid, other=0.0) + sx * a1 + sy * b1 + sz * c1 - yi
            dz = tl.load(pos_z + j, mask=valid, other=0.0) + sx * a2 + sy * b2 + sz * c2 - zi
            dx64 = dx.to(tl.float64); dy64 = dy.to(tl.float64); dz64 = dz.to(tl.float64)

        r2 = dx * dx + dy * dy + dz * dz
        in_cut = valid & (r2 > 0.0) & (r2 < 36.0)
        r = tl.sqrt(tl.where(in_cut, r2, 1.0) + 1e-14)
        inv_r = tl.where(in_cut, 1.0 / r, 0.0)
        ux = dx * inv_r; uy = dy * inv_r; uz = dz * inv_r
        u_env = tl.maximum(tl.minimum((6.0 - r) * inv_rc, 1.0), 0.0)
        s_env = 1.0 - u_env; u2 = u_env * u_env; u3 = u2 * u_env
        chi = tl.where(in_cut, (u2 * u2) * (1.0 + s_env * (4.0 + s_env * (10.0 + s_env * (20.0 + s_env * 35.0)))), 0.0)
        chi2 = chi * chi; s2 = s_env * s_env
        dchi_dr = tl.where(in_cut, dchi_coef * (s2 * s2) * u3, 0.0)

        rf = tl.where(in_cut, r * INV_H, 0.0); k_bin = tl.minimum(rf.to(tl.int32), N_BINS - 1); t = rf - k_bin.to(tl.float32)
        tj = tl.load(ltype_ptr + j, mask=in_cut, other=0)
        sb = k_bin * 8; pb_ij = (ti * K_TYPES + tj) * 8; pb_ji = (tj * K_TYPES + ti) * 8; jb = j * 48

        un2 = ux * ux + uy * uy + uz * uz
        b2_0 = s3 * ux * uy; b2_1 = s3 * uy * uz; b2_2 = 0.5 * (3.0 * uz * uz - un2)
        b2_3 = s3 * ux * uz; b2_4 = 0.5 * s3 * (ux * ux - uy * uy)

        dE_dchi = 2.0 * chi * (dd0 + tl.load(dm_aos_ptr + jb + 0, mask=in_cut, other=0.0)) + 4.0 * chi * chi2 * (ddp + tl.load(dm_aos_ptr + jb + 1, mask=in_cut, other=0.0))
        dE_dr_phi = tl.zeros((BLOCK_E,), dtype=tl.float32)
        db1_0 = tl.zeros((BLOCK_E,), dtype=tl.float32); db1_1 = tl.zeros((BLOCK_E,), dtype=tl.float32); db1_2 = tl.zeros((BLOCK_E,), dtype=tl.float32)
        db2_0 = tl.zeros((BLOCK_E,), dtype=tl.float32); db2_1 = tl.zeros((BLOCK_E,), dtype=tl.float32); db2_2 = tl.zeros((BLOCK_E,), dtype=tl.float32)
        db2_3 = tl.zeros((BLOCK_E,), dtype=tl.float32); db2_4 = tl.zeros((BLOCK_E,), dtype=tl.float32)

        # ch 0
        c0v=tl.load(sp_c0+sb+0,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+0,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+0,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+0,mask=in_cut,other=0.0)
        gv=c0v+t*(c1v+t*(c2v+t*c3v)); dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H
        sc=tl.load(pf_scale+pb_ij+0,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb_ij+0,mask=in_cut,other=0.0)
        raw=gv*sc+sh; pi=raw*chi; dpi=dg*sc*chi+raw*dchi_dr; pci=pi*chi
        da=ux*ds1_00+uy*ds1_10+uz*ds1_20+b2_0*ds2_00+b2_1*ds2_10+b2_2*ds2_20+b2_3*ds2_30+b2_4*ds2_40
        dE_dchi+=pi*da; dE_dr_phi+=(ds0_0+chi*da)*dpi; db1_0+=pci*ds1_00; db1_1+=pci*ds1_10; db1_2+=pci*ds1_20; db2_0+=pci*ds2_00; db2_1+=pci*ds2_10; db2_2+=pci*ds2_20; db2_3+=pci*ds2_30; db2_4+=pci*ds2_40
        scj=tl.load(pf_scale+pb_ji+0,mask=in_cut,other=0.0); shj=tl.load(pf_shift+pb_ji+0,mask=in_cut,other=0.0)
        rawj=gv*scj+shj; pj=rawj*chi; dpj=dg*scj*chi+rawj*dchi_dr; pcj=pj*chi
        js0=tl.load(dm_aos_ptr+jb+2,mask=in_cut,other=0.0); j10=-tl.load(dm_aos_ptr+jb+10,mask=in_cut,other=0.0); j11=-tl.load(dm_aos_ptr+jb+14,mask=in_cut,other=0.0); j12=-tl.load(dm_aos_ptr+jb+18,mask=in_cut,other=0.0)
        j20=tl.load(dm_aos_ptr+jb+22,mask=in_cut,other=0.0); j21=tl.load(dm_aos_ptr+jb+26,mask=in_cut,other=0.0); j22=tl.load(dm_aos_ptr+jb+30,mask=in_cut,other=0.0); j23=tl.load(dm_aos_ptr+jb+34,mask=in_cut,other=0.0); j24=tl.load(dm_aos_ptr+jb+38,mask=in_cut,other=0.0)
        daj=ux*j10+uy*j11+uz*j12+b2_0*j20+b2_1*j21+b2_2*j22+b2_3*j23+b2_4*j24; dE_dchi+=pj*daj; dE_dr_phi+=(js0+chi*daj)*dpj; db1_0+=pcj*j10; db1_1+=pcj*j11; db1_2+=pcj*j12; db2_0+=pcj*j20; db2_1+=pcj*j21; db2_2+=pcj*j22; db2_3+=pcj*j23; db2_4+=pcj*j24
        # ch 1
        c0v=tl.load(sp_c0+sb+1,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+1,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+1,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+1,mask=in_cut,other=0.0)
        gv=c0v+t*(c1v+t*(c2v+t*c3v)); dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H
        sc=tl.load(pf_scale+pb_ij+1,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb_ij+1,mask=in_cut,other=0.0)
        raw=gv*sc+sh; pi=raw*chi; dpi=dg*sc*chi+raw*dchi_dr; pci=pi*chi
        da=ux*ds1_01+uy*ds1_11+uz*ds1_21+b2_0*ds2_01+b2_1*ds2_11+b2_2*ds2_21+b2_3*ds2_31+b2_4*ds2_41
        dE_dchi+=pi*da; dE_dr_phi+=(ds0_1+chi*da)*dpi; db1_0+=pci*ds1_01; db1_1+=pci*ds1_11; db1_2+=pci*ds1_21; db2_0+=pci*ds2_01; db2_1+=pci*ds2_11; db2_2+=pci*ds2_21; db2_3+=pci*ds2_31; db2_4+=pci*ds2_41
        scj=tl.load(pf_scale+pb_ji+1,mask=in_cut,other=0.0); shj=tl.load(pf_shift+pb_ji+1,mask=in_cut,other=0.0)
        rawj=gv*scj+shj; pj=rawj*chi; dpj=dg*scj*chi+rawj*dchi_dr; pcj=pj*chi
        js0=tl.load(dm_aos_ptr+jb+3,mask=in_cut,other=0.0); j10=-tl.load(dm_aos_ptr+jb+11,mask=in_cut,other=0.0); j11=-tl.load(dm_aos_ptr+jb+15,mask=in_cut,other=0.0); j12=-tl.load(dm_aos_ptr+jb+19,mask=in_cut,other=0.0)
        j20=tl.load(dm_aos_ptr+jb+23,mask=in_cut,other=0.0); j21=tl.load(dm_aos_ptr+jb+27,mask=in_cut,other=0.0); j22=tl.load(dm_aos_ptr+jb+31,mask=in_cut,other=0.0); j23=tl.load(dm_aos_ptr+jb+35,mask=in_cut,other=0.0); j24=tl.load(dm_aos_ptr+jb+39,mask=in_cut,other=0.0)
        daj=ux*j10+uy*j11+uz*j12+b2_0*j20+b2_1*j21+b2_2*j22+b2_3*j23+b2_4*j24; dE_dchi+=pj*daj; dE_dr_phi+=(js0+chi*daj)*dpj; db1_0+=pcj*j10; db1_1+=pcj*j11; db1_2+=pcj*j12; db2_0+=pcj*j20; db2_1+=pcj*j21; db2_2+=pcj*j22; db2_3+=pcj*j23; db2_4+=pcj*j24
        # ch 2
        c0v=tl.load(sp_c0+sb+2,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+2,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+2,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+2,mask=in_cut,other=0.0)
        gv=c0v+t*(c1v+t*(c2v+t*c3v)); dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H
        sc=tl.load(pf_scale+pb_ij+2,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb_ij+2,mask=in_cut,other=0.0)
        raw=gv*sc+sh; pi=raw*chi; dpi=dg*sc*chi+raw*dchi_dr; pci=pi*chi
        da=ux*ds1_02+uy*ds1_12+uz*ds1_22+b2_0*ds2_02+b2_1*ds2_12+b2_2*ds2_22+b2_3*ds2_32+b2_4*ds2_42
        dE_dchi+=pi*da; dE_dr_phi+=(ds0_2+chi*da)*dpi; db1_0+=pci*ds1_02; db1_1+=pci*ds1_12; db1_2+=pci*ds1_22; db2_0+=pci*ds2_02; db2_1+=pci*ds2_12; db2_2+=pci*ds2_22; db2_3+=pci*ds2_32; db2_4+=pci*ds2_42
        scj=tl.load(pf_scale+pb_ji+2,mask=in_cut,other=0.0); shj=tl.load(pf_shift+pb_ji+2,mask=in_cut,other=0.0)
        rawj=gv*scj+shj; pj=rawj*chi; dpj=dg*scj*chi+rawj*dchi_dr; pcj=pj*chi
        js0=tl.load(dm_aos_ptr+jb+4,mask=in_cut,other=0.0); j10=-tl.load(dm_aos_ptr+jb+12,mask=in_cut,other=0.0); j11=-tl.load(dm_aos_ptr+jb+16,mask=in_cut,other=0.0); j12=-tl.load(dm_aos_ptr+jb+20,mask=in_cut,other=0.0)
        j20=tl.load(dm_aos_ptr+jb+24,mask=in_cut,other=0.0); j21=tl.load(dm_aos_ptr+jb+28,mask=in_cut,other=0.0); j22=tl.load(dm_aos_ptr+jb+32,mask=in_cut,other=0.0); j23=tl.load(dm_aos_ptr+jb+36,mask=in_cut,other=0.0); j24=tl.load(dm_aos_ptr+jb+40,mask=in_cut,other=0.0)
        daj=ux*j10+uy*j11+uz*j12+b2_0*j20+b2_1*j21+b2_2*j22+b2_3*j23+b2_4*j24; dE_dchi+=pj*daj; dE_dr_phi+=(js0+chi*daj)*dpj; db1_0+=pcj*j10; db1_1+=pcj*j11; db1_2+=pcj*j12; db2_0+=pcj*j20; db2_1+=pcj*j21; db2_2+=pcj*j22; db2_3+=pcj*j23; db2_4+=pcj*j24
        # ch 3
        c0v=tl.load(sp_c0+sb+3,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+3,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+3,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+3,mask=in_cut,other=0.0)
        gv=c0v+t*(c1v+t*(c2v+t*c3v)); dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H
        sc=tl.load(pf_scale+pb_ij+3,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb_ij+3,mask=in_cut,other=0.0)
        raw=gv*sc+sh; pi=raw*chi; dpi=dg*sc*chi+raw*dchi_dr; pci=pi*chi
        da=ux*ds1_03+uy*ds1_13+uz*ds1_23+b2_0*ds2_03+b2_1*ds2_13+b2_2*ds2_23+b2_3*ds2_33+b2_4*ds2_43
        dE_dchi+=pi*da; dE_dr_phi+=(ds0_3+chi*da)*dpi; db1_0+=pci*ds1_03; db1_1+=pci*ds1_13; db1_2+=pci*ds1_23; db2_0+=pci*ds2_03; db2_1+=pci*ds2_13; db2_2+=pci*ds2_23; db2_3+=pci*ds2_33; db2_4+=pci*ds2_43
        scj=tl.load(pf_scale+pb_ji+3,mask=in_cut,other=0.0); shj=tl.load(pf_shift+pb_ji+3,mask=in_cut,other=0.0)
        rawj=gv*scj+shj; pj=rawj*chi; dpj=dg*scj*chi+rawj*dchi_dr; pcj=pj*chi
        js0=tl.load(dm_aos_ptr+jb+5,mask=in_cut,other=0.0); j10=-tl.load(dm_aos_ptr+jb+13,mask=in_cut,other=0.0); j11=-tl.load(dm_aos_ptr+jb+17,mask=in_cut,other=0.0); j12=-tl.load(dm_aos_ptr+jb+21,mask=in_cut,other=0.0)
        j20=tl.load(dm_aos_ptr+jb+25,mask=in_cut,other=0.0); j21=tl.load(dm_aos_ptr+jb+29,mask=in_cut,other=0.0); j22=tl.load(dm_aos_ptr+jb+33,mask=in_cut,other=0.0); j23=tl.load(dm_aos_ptr+jb+37,mask=in_cut,other=0.0); j24=tl.load(dm_aos_ptr+jb+41,mask=in_cut,other=0.0)
        daj=ux*j10+uy*j11+uz*j12+b2_0*j20+b2_1*j21+b2_2*j22+b2_3*j23+b2_4*j24; dE_dchi+=pj*daj; dE_dr_phi+=(js0+chi*daj)*dpj; db1_0+=pcj*j10; db1_1+=pcj*j11; db1_2+=pcj*j12; db2_0+=pcj*j20; db2_1+=pcj*j21; db2_2+=pcj*j22; db2_3+=pcj*j23; db2_4+=pcj*j24
        # ch 4..7
        c0v=tl.load(sp_c0+sb+4,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+4,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+4,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+4,mask=in_cut,other=0.0)
        gv=c0v+t*(c1v+t*(c2v+t*c3v)); dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H
        sc=tl.load(pf_scale+pb_ij+4,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb_ij+4,mask=in_cut,other=0.0); dE_dr_phi+=ds0_4*(dg*sc*chi+(gv*sc+sh)*dchi_dr)
        scj=tl.load(pf_scale+pb_ji+4,mask=in_cut,other=0.0); shj=tl.load(pf_shift+pb_ji+4,mask=in_cut,other=0.0); dE_dr_phi+=tl.load(dm_aos_ptr+jb+6,mask=in_cut,other=0.0)*(dg*scj*chi+(gv*scj+shj)*dchi_dr)
        c0v=tl.load(sp_c0+sb+5,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+5,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+5,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+5,mask=in_cut,other=0.0)
        gv=c0v+t*(c1v+t*(c2v+t*c3v)); dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H
        sc=tl.load(pf_scale+pb_ij+5,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb_ij+5,mask=in_cut,other=0.0); dE_dr_phi+=ds0_5*(dg*sc*chi+(gv*sc+sh)*dchi_dr)
        scj=tl.load(pf_scale+pb_ji+5,mask=in_cut,other=0.0); shj=tl.load(pf_shift+pb_ji+5,mask=in_cut,other=0.0); dE_dr_phi+=tl.load(dm_aos_ptr+jb+7,mask=in_cut,other=0.0)*(dg*scj*chi+(gv*scj+shj)*dchi_dr)
        c0v=tl.load(sp_c0+sb+6,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+6,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+6,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+6,mask=in_cut,other=0.0)
        gv=c0v+t*(c1v+t*(c2v+t*c3v)); dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H
        sc=tl.load(pf_scale+pb_ij+6,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb_ij+6,mask=in_cut,other=0.0); dE_dr_phi+=ds0_6*(dg*sc*chi+(gv*sc+sh)*dchi_dr)
        scj=tl.load(pf_scale+pb_ji+6,mask=in_cut,other=0.0); shj=tl.load(pf_shift+pb_ji+6,mask=in_cut,other=0.0); dE_dr_phi+=tl.load(dm_aos_ptr+jb+8,mask=in_cut,other=0.0)*(dg*scj*chi+(gv*scj+shj)*dchi_dr)
        c0v=tl.load(sp_c0+sb+7,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+7,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+7,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+7,mask=in_cut,other=0.0)
        gv=c0v+t*(c1v+t*(c2v+t*c3v)); dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H
        sc=tl.load(pf_scale+pb_ij+7,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb_ij+7,mask=in_cut,other=0.0); dE_dr_phi+=ds0_7*(dg*sc*chi+(gv*sc+sh)*dchi_dr)
        scj=tl.load(pf_scale+pb_ji+7,mask=in_cut,other=0.0); shj=tl.load(pf_shift+pb_ji+7,mask=in_cut,other=0.0); dE_dr_phi+=tl.load(dm_aos_ptr+jb+9,mask=in_cut,other=0.0)*(dg*scj*chi+(gv*scj+shj)*dchi_dr)

        dE_dr_tot = dE_dchi * dchi_dr + dE_dr_phi
        g_ux = db1_0 + s3*(db2_0*uy + db2_3*uz + db2_4*ux) - db2_2*ux
        g_uy = db1_1 + s3*(db2_0*ux + db2_1*uz - db2_4*uy) - db2_2*uy
        g_uz = db1_2 + s3*(db2_1*uy + db2_3*ux) + 2.0*db2_2*uz
        scale_u = dE_dr_tot - (g_ux*ux + g_uy*uy + g_uz*uz)*inv_r
        ex64 = tl.where(in_cut, scale_u*ux + g_ux*inv_r, 0.0).to(tl.float64)
        ey64 = tl.where(in_cut, scale_u*uy + g_uy*inv_r, 0.0).to(tl.float64)
        ez64 = tl.where(in_cut, scale_u*uz + g_uz*inv_r, 0.0).to(tl.float64)
        fx += ex64; fy += ey64; fz += ez64
        if COMPUTE_VIRIAL:
            dx64m = tl.where(in_cut, dx64, 0.0); dy64m = tl.where(in_cut, dy64, 0.0); dz64m = tl.where(in_cut, dz64, 0.0)
            v00 -= 0.5*dx64m*ex64; v01 -= 0.5*dx64m*ey64; v02 -= 0.5*dx64m*ez64
            v10 -= 0.5*dy64m*ex64; v11 -= 0.5*dy64m*ey64; v12 -= 0.5*dy64m*ez64
            v20 -= 0.5*dz64m*ex64; v21 -= 0.5*dz64m*ey64; v22 -= 0.5*dz64m*ez64
        k0 += BLOCK_E

    tl.store(force_ptr + i*3 + 0, tl.sum(fx, axis=0))
    tl.store(force_ptr + i*3 + 1, tl.sum(fy, axis=0))
    tl.store(force_ptr + i*3 + 2, tl.sum(fz, axis=0))
    if COMPUTE_VIRIAL:
        tl.store(atom_vir_ptr + i*9 + 0, tl.sum(v00, axis=0)); tl.store(atom_vir_ptr + i*9 + 1, tl.sum(v01, axis=0)); tl.store(atom_vir_ptr + i*9 + 2, tl.sum(v02, axis=0))
        tl.store(atom_vir_ptr + i*9 + 3, tl.sum(v10, axis=0)); tl.store(atom_vir_ptr + i*9 + 4, tl.sum(v11, axis=0)); tl.store(atom_vir_ptr + i*9 + 5, tl.sum(v12, axis=0))
        tl.store(atom_vir_ptr + i*9 + 6, tl.sum(v20, axis=0)); tl.store(atom_vir_ptr + i*9 + 7, tl.sum(v21, axis=0)); tl.store(atom_vir_ptr + i*9 + 8, tl.sum(v22, axis=0))


@triton.jit
def pass2_2d_l1_write_packed_kernel(
    pos_x, pos_y, pos_z, ltype_ptr, nbr_aos_ptr, nbr_cnt_ptr, cell_ptr,
    sp_c0, sp_c1, sp_c2, sp_c3, pf_scale, pf_shift, dm_soa_ptr,
    force_dst_ptr,   # [N, 3] float64
    edge_f4_ptr,     # [N * CAP * 4] float32 (interleaved ex, ey, ez, 0 -> 1 cache line/edge!)
    atom_vir_ptr,    # [N, 9] float64 (only used if COMPUTE_VIRIAL)
    N, CAP, K_TYPES, N_BINS, INV_H,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
    USE_F64_COORDS: tl.constexpr,
    COMPUTE_VIRIAL: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_e = tl.arange(0, BLOCK_E)

    xi = tl.load(pos_x + offs_n, mask=mask_n, other=0.0)[:, None]
    yi = tl.load(pos_y + offs_n, mask=mask_n, other=0.0)[:, None]
    zi = tl.load(pos_z + offs_n, mask=mask_n, other=0.0)[:, None]
    ti = tl.load(ltype_ptr + offs_n, mask=mask_n, other=0)[:, None]
    cnt = tl.load(nbr_cnt_ptr + offs_n, mask=mask_n, other=0)
    max_cnt = tl.max(cnt, axis=0); cnt2 = cnt[:, None]

    a0 = tl.load(cell_ptr + 0); a1 = tl.load(cell_ptr + 1); a2 = tl.load(cell_ptr + 2)
    b0 = tl.load(cell_ptr + 3); b1 = tl.load(cell_ptr + 4); b2 = tl.load(cell_ptr + 5)
    c0 = tl.load(cell_ptr + 6); c1 = tl.load(cell_ptr + 7); c2 = tl.load(cell_ptr + 8)

    dd0 = tl.load(dm_soa_ptr + 0*N + offs_n, mask=mask_n, other=0.0)[:, None]; ddp = tl.load(dm_soa_ptr + 1*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds0_0 = tl.load(dm_soa_ptr + 2*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds0_1 = tl.load(dm_soa_ptr + 3*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds0_2 = tl.load(dm_soa_ptr + 4*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds0_3 = tl.load(dm_soa_ptr + 5*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds0_4 = tl.load(dm_soa_ptr + 6*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds0_5 = tl.load(dm_soa_ptr + 7*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds0_6 = tl.load(dm_soa_ptr + 8*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds0_7 = tl.load(dm_soa_ptr + 9*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds1_00 = tl.load(dm_soa_ptr + 10*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds1_01 = tl.load(dm_soa_ptr + 11*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds1_02 = tl.load(dm_soa_ptr + 12*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds1_03 = tl.load(dm_soa_ptr + 13*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds1_10 = tl.load(dm_soa_ptr + 14*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds1_11 = tl.load(dm_soa_ptr + 15*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds1_12 = tl.load(dm_soa_ptr + 16*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds1_13 = tl.load(dm_soa_ptr + 17*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds1_20 = tl.load(dm_soa_ptr + 18*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds1_21 = tl.load(dm_soa_ptr + 19*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds1_22 = tl.load(dm_soa_ptr + 20*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds1_23 = tl.load(dm_soa_ptr + 21*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds2_00 = tl.load(dm_soa_ptr + 22*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds2_01 = tl.load(dm_soa_ptr + 23*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds2_02 = tl.load(dm_soa_ptr + 24*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds2_03 = tl.load(dm_soa_ptr + 25*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds2_10 = tl.load(dm_soa_ptr + 26*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds2_11 = tl.load(dm_soa_ptr + 27*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds2_12 = tl.load(dm_soa_ptr + 28*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds2_13 = tl.load(dm_soa_ptr + 29*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds2_20 = tl.load(dm_soa_ptr + 30*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds2_21 = tl.load(dm_soa_ptr + 31*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds2_22 = tl.load(dm_soa_ptr + 32*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds2_23 = tl.load(dm_soa_ptr + 33*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds2_30 = tl.load(dm_soa_ptr + 34*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds2_31 = tl.load(dm_soa_ptr + 35*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds2_32 = tl.load(dm_soa_ptr + 36*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds2_33 = tl.load(dm_soa_ptr + 37*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds2_40 = tl.load(dm_soa_ptr + 38*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds2_41 = tl.load(dm_soa_ptr + 39*N + offs_n, mask=mask_n, other=0.0)[:, None]
    ds2_42 = tl.load(dm_soa_ptr + 40*N + offs_n, mask=mask_n, other=0.0)[:, None]; ds2_43 = tl.load(dm_soa_ptr + 41*N + offs_n, mask=mask_n, other=0.0)[:, None]

    fx = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); fy = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32); fz = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    v00 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float64); v01 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float64); v02 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float64)
    v10 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float64); v11 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float64); v12 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float64)
    v20 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float64); v21 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float64); v22 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float64)

    s3 = 1.7320508075688772; inv_rc = 0.16666666666666666; dchi_coef = -280.0 * inv_rc
    row_base = offs_n[:, None] * CAP
    k0 = 0
    while k0 < max_cnt:
        ke = k0 + offs_e[None, :]
        valid = mask_n[:, None] & (ke < cnt2)
        idx = row_base + ke
        packed = tl.load(nbr_aos_ptr + idx, mask=valid, other=0)
        j = packed & 0x7FFFFF
        if USE_F64_COORDS:
            sx = (((packed >> 23) & 7) - 3).to(tl.float64); sy = (((packed >> 26) & 7) - 3).to(tl.float64); sz = (((packed >> 29) & 7) - 3).to(tl.float64)
            dx64 = tl.load(pos_x + j, mask=valid, other=0.0) + sx * a0 + sy * b0 + sz * c0 - xi
            dy64 = tl.load(pos_y + j, mask=valid, other=0.0) + sx * a1 + sy * b1 + sz * c1 - yi
            dz64 = tl.load(pos_z + j, mask=valid, other=0.0) + sx * a2 + sy * b2 + sz * c2 - zi
            dx = dx64.to(tl.float32); dy = dy64.to(tl.float32); dz = dz64.to(tl.float32)
        else:
            sx = (((packed >> 23) & 7) - 3).to(tl.float32); sy = (((packed >> 26) & 7) - 3).to(tl.float32); sz = (((packed >> 29) & 7) - 3).to(tl.float32)
            dx = tl.load(pos_x + j, mask=valid, other=0.0) + sx * a0 + sy * b0 + sz * c0 - xi
            dy = tl.load(pos_y + j, mask=valid, other=0.0) + sx * a1 + sy * b1 + sz * c1 - yi
            dz = tl.load(pos_z + j, mask=valid, other=0.0) + sx * a2 + sy * b2 + sz * c2 - zi
            dx64 = dx.to(tl.float64); dy64 = dy.to(tl.float64); dz64 = dz.to(tl.float64)

        r2 = dx * dx + dy * dy + dz * dz
        in_cut = valid & (r2 > 0.0) & (r2 < 36.0)
        r = tl.sqrt(tl.where(in_cut, r2, 1.0) + 1e-14)
        inv_r = tl.where(in_cut, 1.0 / r, 0.0)
        ux = dx * inv_r; uy = dy * inv_r; uz = dz * inv_r

        u_env = tl.maximum(tl.minimum((6.0 - r) * inv_rc, 1.0), 0.0)
        s_env = 1.0 - u_env; u2 = u_env * u_env; u3 = u2 * u_env
        chi = tl.where(in_cut, (u2 * u2) * (1.0 + s_env * (4.0 + s_env * (10.0 + s_env * (20.0 + s_env * 35.0)))), 0.0)
        chi2 = chi * chi; s2 = s_env * s_env
        dchi_dr = tl.where(in_cut, dchi_coef * (s2 * s2) * u3, 0.0)

        rf = tl.where(in_cut, r * INV_H, 0.0); k_bin = tl.minimum(rf.to(tl.int32), N_BINS - 1); t = rf - k_bin.to(tl.float32)
        tj = tl.load(ltype_ptr + j, mask=in_cut, other=0)
        sb = k_bin * 8; pb = (ti * K_TYPES + tj) * 8

        un2 = ux * ux + uy * uy + uz * uz
        b2_0 = s3 * ux * uy; b2_1 = s3 * uy * uz; b2_2 = 0.5 * (3.0 * uz * uz - un2)
        b2_3 = s3 * ux * uz; b2_4 = 0.5 * s3 * (ux * ux - uy * uy)

        dE_dchi = 2.0 * chi * dd0 + 4.0 * chi * chi2 * ddp
        dE_dr_phi = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)

        c0v=tl.load(sp_c0+sb+0,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+0,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+0,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+0,mask=in_cut,other=0.0)
        sc=tl.load(pf_scale+pb+0,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb+0,mask=in_cut,other=0.0)
        raw=(c0v+t*(c1v+t*(c2v+t*c3v)))*sc+sh; dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H; p0=raw*chi; dp0=dg*sc*chi+raw*dchi_dr
        da0=ux*ds1_00+uy*ds1_10+uz*ds1_20+b2_0*ds2_00+b2_1*ds2_10+b2_2*ds2_20+b2_3*ds2_30+b2_4*ds2_40; dE_dchi+=p0*da0; dE_dr_phi+=(ds0_0+chi*da0)*dp0; pc0=p0*chi
        c0v=tl.load(sp_c0+sb+1,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+1,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+1,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+1,mask=in_cut,other=0.0)
        sc=tl.load(pf_scale+pb+1,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb+1,mask=in_cut,other=0.0)
        raw=(c0v+t*(c1v+t*(c2v+t*c3v)))*sc+sh; dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H; p1=raw*chi; dp1=dg*sc*chi+raw*dchi_dr
        da1=ux*ds1_01+uy*ds1_11+uz*ds1_21+b2_0*ds2_01+b2_1*ds2_11+b2_2*ds2_21+b2_3*ds2_31+b2_4*ds2_41; dE_dchi+=p1*da1; dE_dr_phi+=(ds0_1+chi*da1)*dp1; pc1=p1*chi
        c0v=tl.load(sp_c0+sb+2,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+2,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+2,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+2,mask=in_cut,other=0.0)
        sc=tl.load(pf_scale+pb+2,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb+2,mask=in_cut,other=0.0)
        raw=(c0v+t*(c1v+t*(c2v+t*c3v)))*sc+sh; dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H; p2=raw*chi; dp2=dg*sc*chi+raw*dchi_dr
        da2=ux*ds1_02+uy*ds1_12+uz*ds1_22+b2_0*ds2_02+b2_1*ds2_12+b2_2*ds2_22+b2_3*ds2_32+b2_4*ds2_42; dE_dchi+=p2*da2; dE_dr_phi+=(ds0_2+chi*da2)*dp2; pc2=p2*chi
        c0v=tl.load(sp_c0+sb+3,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+3,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+3,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+3,mask=in_cut,other=0.0)
        sc=tl.load(pf_scale+pb+3,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb+3,mask=in_cut,other=0.0)
        raw=(c0v+t*(c1v+t*(c2v+t*c3v)))*sc+sh; dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H; p3=raw*chi; dp3=dg*sc*chi+raw*dchi_dr
        da3=ux*ds1_03+uy*ds1_13+uz*ds1_23+b2_0*ds2_03+b2_1*ds2_13+b2_2*ds2_23+b2_3*ds2_33+b2_4*ds2_43; dE_dchi+=p3*da3; dE_dr_phi+=(ds0_3+chi*da3)*dp3; pc3=p3*chi
        c0v=tl.load(sp_c0+sb+4,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+4,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+4,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+4,mask=in_cut,other=0.0)
        sc=tl.load(pf_scale+pb+4,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb+4,mask=in_cut,other=0.0)
        raw=(c0v+t*(c1v+t*(c2v+t*c3v)))*sc+sh; dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H; dE_dr_phi+=ds0_4*(dg*sc*chi+raw*dchi_dr)
        c0v=tl.load(sp_c0+sb+5,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+5,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+5,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+5,mask=in_cut,other=0.0)
        sc=tl.load(pf_scale+pb+5,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb+5,mask=in_cut,other=0.0)
        raw=(c0v+t*(c1v+t*(c2v+t*c3v)))*sc+sh; dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H; dE_dr_phi+=ds0_5*(dg*sc*chi+raw*dchi_dr)
        c0v=tl.load(sp_c0+sb+6,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+6,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+6,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+6,mask=in_cut,other=0.0)
        sc=tl.load(pf_scale+pb+6,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb+6,mask=in_cut,other=0.0)
        raw=(c0v+t*(c1v+t*(c2v+t*c3v)))*sc+sh; dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H; dE_dr_phi+=ds0_6*(dg*sc*chi+raw*dchi_dr)
        c0v=tl.load(sp_c0+sb+7,mask=in_cut,other=0.0); c1v=tl.load(sp_c1+sb+7,mask=in_cut,other=0.0); c2v=tl.load(sp_c2+sb+7,mask=in_cut,other=0.0); c3v=tl.load(sp_c3+sb+7,mask=in_cut,other=0.0)
        sc=tl.load(pf_scale+pb+7,mask=in_cut,other=0.0); sh=tl.load(pf_shift+pb+7,mask=in_cut,other=0.0)
        raw=(c0v+t*(c1v+t*(c2v+t*c3v)))*sc+sh; dg=(c1v+t*(2.0*c2v+3.0*t*c3v))*INV_H; dE_dr_phi+=ds0_7*(dg*sc*chi+raw*dchi_dr)

        dE_dr = dE_dchi * dchi_dr + dE_dr_phi
        db1_0=pc0*ds1_00+pc1*ds1_01+pc2*ds1_02+pc3*ds1_03; db1_1=pc0*ds1_10+pc1*ds1_11+pc2*ds1_12+pc3*ds1_13; db1_2=pc0*ds1_20+pc1*ds1_21+pc2*ds1_22+pc3*ds1_23
        db2_0=pc0*ds2_00+pc1*ds2_01+pc2*ds2_02+pc3*ds2_03; db2_1=pc0*ds2_10+pc1*ds2_11+pc2*ds2_12+pc3*ds2_13; db2_2=pc0*ds2_20+pc1*ds2_21+pc2*ds2_22+pc3*ds2_23
        db2_3=pc0*ds2_30+pc1*ds2_31+pc2*ds2_32+pc3*ds2_33; db2_4=pc0*ds2_40+pc1*ds2_41+pc2*ds2_42+pc3*ds2_43
        g_ux = db1_0 + s3*(db2_0*uy + db2_3*uz + db2_4*ux) - db2_2*ux
        g_uy = db1_1 + s3*(db2_0*ux + db2_1*uz - db2_4*uy) - db2_2*uy
        g_uz = db1_2 + s3*(db2_1*uy + db2_3*ux) + 2.0*db2_2*uz
        scale_u = dE_dr - (g_ux*ux + g_uy*uy + g_uz*uz)*inv_r
        ex = tl.where(in_cut, scale_u*ux + g_ux*inv_r, 0.0)
        ey = tl.where(in_cut, scale_u*uy + g_uy*inv_r, 0.0)
        ez = tl.where(in_cut, scale_u*uz + g_uz*inv_r, 0.0)
        fx += ex; fy += ey; fz += ez
        idx4 = idx * 4
        tl.store(edge_f4_ptr + idx4 + 0, ex, mask=valid)
        tl.store(edge_f4_ptr + idx4 + 1, ey, mask=valid)
        tl.store(edge_f4_ptr + idx4 + 2, ez, mask=valid)
        if COMPUTE_VIRIAL:
            dx64m = tl.where(in_cut, dx64, 0.0); dy64m = tl.where(in_cut, dy64, 0.0); dz64m = tl.where(in_cut, dz64, 0.0)
            ex64 = ex.to(tl.float64); ey64 = ey.to(tl.float64); ez64 = ez.to(tl.float64)
            v00 -= dx64m*ex64; v01 -= dx64m*ey64; v02 -= dx64m*ez64
            v10 -= dy64m*ex64; v11 -= dy64m*ey64; v12 -= dy64m*ez64
            v20 -= dz64m*ex64; v21 -= dz64m*ey64; v22 -= dz64m*ez64
        k0 += BLOCK_E

    tl.store(force_dst_ptr + offs_n*3 + 0, tl.sum(fx, axis=1).to(tl.float64), mask=mask_n)
    tl.store(force_dst_ptr + offs_n*3 + 1, tl.sum(fy, axis=1).to(tl.float64), mask=mask_n)
    tl.store(force_dst_ptr + offs_n*3 + 2, tl.sum(fz, axis=1).to(tl.float64), mask=mask_n)
    if COMPUTE_VIRIAL:
        tl.store(atom_vir_ptr + offs_n*9 + 0, tl.sum(v00, axis=1), mask=mask_n); tl.store(atom_vir_ptr + offs_n*9 + 1, tl.sum(v01, axis=1), mask=mask_n); tl.store(atom_vir_ptr + offs_n*9 + 2, tl.sum(v02, axis=1), mask=mask_n)
        tl.store(atom_vir_ptr + offs_n*9 + 3, tl.sum(v10, axis=1), mask=mask_n); tl.store(atom_vir_ptr + offs_n*9 + 4, tl.sum(v11, axis=1), mask=mask_n); tl.store(atom_vir_ptr + offs_n*9 + 5, tl.sum(v12, axis=1), mask=mask_n)
        tl.store(atom_vir_ptr + offs_n*9 + 6, tl.sum(v20, axis=1), mask=mask_n); tl.store(atom_vir_ptr + offs_n*9 + 7, tl.sum(v21, axis=1), mask=mask_n); tl.store(atom_vir_ptr + offs_n*9 + 8, tl.sum(v22, axis=1), mask=mask_n)


@triton.jit
def gather_rev_packed_2d_kernel(
    rev_idx_aos,    # [N, CAP] int32 (flat edge index (j*CAP + kp)*4 !)
    nbr_cnt_ptr,
    edge_f4_ptr,    # [N * CAP * 4] float32 (1 cache line holds ex, ey, ez!)
    force_ptr,      # [N, 3] float64 (in/out)
    N, CAP,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_e = tl.arange(0, BLOCK_E)
    cnt = tl.load(nbr_cnt_ptr + offs_n, mask=mask_n, other=0)
    max_cnt = tl.max(cnt, axis=0); cnt2 = cnt[:, None]
    row_base = offs_n[:, None] * CAP
    sfx = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    sfy = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    sfz = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    k0 = 0
    while k0 < max_cnt:
        ke = k0 + offs_e[None, :]
        valid = mask_n[:, None] & (ke < cnt2)
        rev4 = tl.load(rev_idx_aos + row_base + ke, mask=valid, other=0)
        sfx += tl.load(edge_f4_ptr + rev4 + 0, mask=valid, other=0.0)
        sfy += tl.load(edge_f4_ptr + rev4 + 1, mask=valid, other=0.0)
        sfz += tl.load(edge_f4_ptr + rev4 + 2, mask=valid, other=0.0)
        k0 += BLOCK_E
    tl.store(force_ptr + offs_n*3 + 0, tl.load(force_ptr + offs_n*3 + 0, mask=mask_n, other=0.0) - tl.sum(sfx, axis=1).to(tl.float64), mask=mask_n)
    tl.store(force_ptr + offs_n*3 + 1, tl.load(force_ptr + offs_n*3 + 1, mask=mask_n, other=0.0) - tl.sum(sfy, axis=1).to(tl.float64), mask=mask_n)
    tl.store(force_ptr + offs_n*3 + 2, tl.load(force_ptr + offs_n*3 + 2, mask=mask_n, other=0.0) - tl.sum(sfz, axis=1).to(tl.float64), mask=mask_n)


@triton.jit
def build_rev_idx_edge_kernel(
    nbr_aos_ptr,    # [N, CAP] int32 AoS
    nbr_cnt_ptr,    # [N] int32
    rev_idx_aos,    # [N, CAP] int32 AoS (out: (j*CAP + kp)*4)
    N, CAP,
    BLOCK_E: tl.constexpr,
):
    """1-thread-per-edge parallel reverse-index builder: grid=(N, ceil(CAP/BLOCK_E))!"""
    i = tl.program_id(0)
    bk = tl.program_id(1)
    if i >= N:
        return
    cnt_i = tl.load(nbr_cnt_ptr + i)
    ke = bk * BLOCK_E + tl.arange(0, BLOCK_E)
    valid = ke < cnt_i
    if tl.sum(valid.to(tl.int32), axis=0) == 0:
        return
    packed = tl.load(nbr_aos_ptr + i * CAP + ke, mask=valid, other=0)
    j = packed & 0x7FFFFF
    sx = ((packed >> 23) & 7) - 3; sy = ((packed >> 26) & 7) - 3; sz = ((packed >> 29) & 7) - 3
    target = i | ((-sx + 3) << 23) | ((-sy + 3) << 26) | ((-sz + 3) << 29)
    cnt_j = tl.load(nbr_cnt_ptr + j, mask=valid, other=0)
    max_cj = tl.max(cnt_j, axis=0)
    found = tl.zeros((BLOCK_E,), dtype=tl.int32)
    j_row = j * CAP
    kp = 0
    while kp < max_cj:
        vj = valid & (kp < cnt_j)
        pj = tl.load(nbr_aos_ptr + j_row + kp, mask=vj, other=-1)
        found = tl.where(vj & (pj == target), (j_row + kp) * 4, found)
        kp += 1
    tl.store(rev_idx_aos + i * CAP + ke, found, mask=valid)


@triton.jit
def fp64_sum_stage1_kernel(in_ptr, blk_ptr, N, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    val = tl.load(in_ptr + offs * STRIDE + c, mask=mask, other=0.0)
    tl.store(blk_ptr + c * tl.num_programs(0) + pid, tl.sum(val, axis=0))


@triton.jit
def fp64_sum_stage2_kernel(blk_ptr, out_ptr, n_blks, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_blks
    val = tl.load(blk_ptr + c * n_blks + offs, mask=mask, other=0.0)
    tl.store(out_ptr + c, tl.sum(val, axis=0))
