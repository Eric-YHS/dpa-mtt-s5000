#!/usr/bin/env python3
"""Verify standalone explicit DPA4C-Nano forward + analytic force + FP64 virial math
against the official inference/reference-energy-force/*.npz files (ZERO DeepMD deps!).

This serves as the exact golden mathematical reference for our custom MUSA/Triton kernels.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

EV_A3_TO_GPA = 160.2176634


def load_extxyz(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    n = int(lines[0].strip())
    hdr = lines[1]
    import re
    m = re.search(r'Lattice="([^"]+)"', hdr)
    cell = np.array([float(x) for x in m.group(1).split()], dtype=np.float64).reshape(3, 3)
    syms, pos = [], []
    for ln in lines[2 : 2 + n]:
        p = ln.split()
        syms.append(p[0])
        pos.append([float(p[1]), float(p[2]), float(p[3])])
    return syms, np.array(pos, dtype=np.float64), cell


def build_edges_periodic(pos: np.ndarray, cell: np.ndarray, rcut: float = 6.0):
    """Exact periodic neighbor list supporting arbitrary triclinic cells."""
    n = pos.shape[0]
    inv_c = np.linalg.inv(cell)
    # Determine needed periodic image range along each lattice vector via reciprocal widths
    # Perpendicular width h_k = 1 / ||inv_c[:, k]||
    widths = 1.0 / np.linalg.norm(inv_c, axis=0)
    n_rep = np.ceil(rcut / widths).astype(int) + 1
    frac = pos @ inv_c
    frac -= np.floor(frac)
    pos_w = frac @ cell

    # Brute-force over lattice shifts (only used for S-scale CPU verification)
    src_l, dst_l, vec_l = [], [], []
    cut2 = rcut * rcut
    for ix in range(-n_rep[0], n_rep[0] + 1):
        for iy in range(-n_rep[1], n_rep[1] + 1):
            for iz in range(-n_rep[2], n_rep[2] + 1):
                shift = ix * cell[0] + iy * cell[1] + iz * cell[2]
                # dr[i, j] = r_j + shift - r_i (vector from dst i to src j)
                dr = pos_w[None, :, :] + shift[None, None, :] - pos_w[:, None, :]
                r2 = np.sum(dr * dr, axis=-1)
                if ix == 0 and iy == 0 and iz == 0:
                    np.fill_diagonal(r2, 1e9)
                ii, jj = np.where((r2 > 0.0) & (r2 <= cut2))
                if ii.size:
                    dst_l.append(ii)
                    src_l.append(jj)
                    vec_l.append(dr[ii, jj])
    dst = np.concatenate(dst_l).astype(np.int64)
    src = np.concatenate(src_l).astype(np.int64)
    vec = np.concatenate(vec_l, axis=0).astype(np.float64)
    return src, dst, vec


def swiglu(x: torch.Tensor) -> torch.Tensor:
    nc = x.shape[-1] // 2
    g, v = x[..., :nc], x[..., nc:]
    return F.silu(g) * v


def eval_explicit_dpa4c(sd: dict, atype: np.ndarray, src: np.ndarray, dst: np.ndarray, edge_vec_np: np.ndarray):
    """Exact explicit DPA4C-Nano equations (float32 compute, float64 energy/virial sum)."""
    n = len(atype)
    atype_t = torch.as_tensor(atype, dtype=torch.long)
    src_t = torch.as_tensor(src, dtype=torch.long)
    dst_t = torch.as_tensor(dst, dtype=torch.long)
    # Keep edge_vec in float64 for autograd to verify exact virial/forces
    edge_vec_64 = torch.tensor(edge_vec_np, dtype=torch.float64, requires_grad=True)
    edge_vec = edge_vec_64.to(torch.float32)

    pfx = "model.Default.atomic_model."
    dpfx = pfx + "descriptor."
    fpfx = pfx + "fitting_net.nets._networks.0.layers."

    # 1. Precomputed type embedding & pair FiLM (exact!)
    type_emb = sd[dpfx + "type_embedding.adam_type_embedding"].float()  # (119, 8)
    # Check active types only (in inference this is tiny: 4-9 pairs!)
    t_center = type_emb[atype_t[dst_t]]  # (E, 8)
    t_neigh = type_emb[atype_t[src_t]]   # (E, 8)
    pair_in = torch.cat([t_center, t_neigh], dim=-1)  # (E, 16)
    pf_w0 = sd[dpfx + "pair_film.network.layers.0.w"].float()  # (16, 96)
    pf_w1 = sd[dpfx + "pair_film.network.layers.1.w"].float()  # (48, 16)
    pf_logits = (swiglu(pair_in @ pf_w0) @ pf_w1) * 0.1
    scale = 1.0 + torch.tanh(pf_logits[:, :8])
    shift = t_center + t_neigh + torch.tanh(pf_logits[:, 8:16])

    # 2. Regularized distance & direction
    eps = 1.0e-7
    r2 = torch.sum(edge_vec * edge_vec, dim=-1, keepdim=True)
    r = torch.sqrt(r2 + eps * eps)
    u_dir = edge_vec / r  # (E, 3)

    # 3. C^3 cutoff envelope p=5
    u = torch.clamp((6.0 - r) / 6.0, min=0.0, max=1.0)
    s = 1.0 - u
    chi = (u ** 4) * (1.0 + s * (4.0 + s * (10.0 + s * (20.0 + s * 35.0))))  # (E, 1)

    # 4. Bessel radial basis (16) + SwiGLU radial MLP (16 -> 48 -> 24 -> 8)
    freqs = sd[dpfx + "radial_basis.adam_freqs"].float()  # (1, 16)
    x_rad = r * freqs  # (E, 16)
    safe_x = torch.where(x_rad == 0.0, torch.ones_like(x_rad), x_rad)
    rbf = freqs * torch.where(x_rad == 0.0, torch.ones_like(x_rad), torch.sin(safe_x) / safe_x)
    re_w0 = sd[dpfx + "radial_embedding.layers.0.w"].float()  # (16, 48)
    re_w1 = sd[dpfx + "radial_embedding.layers.1.w"].float()  # (24, 8)
    g_rad = swiglu(rbf @ re_w0) @ re_w1  # (E, 8)

    phi = (g_rad * scale + shift) * chi  # (E, 8)

    # 5. Real Cartesian harmonics l=1 (3) and l=2 (5)
    ux, uy, uz = u_dir[:, 0], u_dir[:, 1], u_dir[:, 2]
    un2 = ux * ux + uy * uy + uz * uz
    s3 = math.sqrt(3.0)
    b1 = torch.stack([ux, uy, uz], dim=-1)  # (E, 3)
    b2 = torch.stack(
        [
            s3 * ux * uy,
            s3 * uy * uz,
            0.5 * (3.0 * uz * uz - un2),
            s3 * ux * uz,
            0.5 * s3 * (ux * ux - uy * uy),
        ],
        dim=-1,
    )  # (E, 5)

    # 6. Aggregate 42-float moments per center atom (dst_t)
    chi1 = chi[:, 0]
    chi2 = chi1 * chi1
    chi4 = chi2 * chi2
    d0 = torch.zeros(n, dtype=torch.float32).index_add_(0, dst_t, chi2)
    dp = torch.zeros(n, dtype=torch.float32).index_add_(0, dst_t, chi4)
    s0 = torch.zeros(n, 8, dtype=torch.float32).index_add_(0, dst_t, phi)
    # l=1: (E, 3, 4) -> (N, 3, 4)
    p4_chi = phi[:, :4] * chi1[:, None]  # (E, 4)
    s1 = torch.zeros(n, 3, 4, dtype=torch.float32).index_add_(0, dst_t, b1[:, :, None] * p4_chi[:, None, :])
    s2 = torch.zeros(n, 5, 4, dtype=torch.float32).index_add_(0, dst_t, b2[:, :, None] * p4_chi[:, None, :])

    div0 = torch.sqrt(d0 + 0.25)  # (N,)
    divp = torch.sqrt(dp + 0.25)  # (N,)
    x0 = s0 / div0[:, None]       # (N, 8)
    x1 = s1 / divp[:, None, None] # (N, 3, 4)
    x2 = s2 / divp[:, None, None] # (N, 5, 4)

    # 7. Readout (42 -> 60 geometric invariants + 2 divisors + 8 type_emb = 70)
    wa1 = sd[dpfx + "readout.channel_alignment.0.w"].float()  # (4, 4)
    wa2 = sd[dpfx + "readout.channel_alignment.1.w"].float()  # (4, 4)
    a1 = x1 + x1 @ wa1  # resnet=True!
    a2 = x2 + x2 @ wa2  # resnet=True!

    # Upper triangular Grams (10 + 10)
    gram_idx = sd[dpfx + "readout.gram_index"].long()
    gram_sc = sd[dpfx + "readout.gram_scale"].float()
    g1_full = torch.bmm(a1.transpose(1, 2), a1).reshape(n, 16)
    g2_full = torch.bmm(a2.transpose(1, 2), a2).reshape(n, 16)
    g1 = g1_full[:, gram_idx[:10]] * gram_sc[:10]
    g2 = g2_full[:, gram_idx[10:20]] * gram_sc[10:20]

    # Probes: l=1 identity (rank 4), l=2 proj (4 -> 2)
    wp2 = sd[dpfx + "readout.probe_projections.1.w"].float()  # (4, 2)
    p1 = a1  # (N, 3, 4)
    p2 = a2 @ wp2  # (N, 5, 2)

    # 112 bispectrum + quartic (closed form)
    inv_s2 = 1.0 / math.sqrt(2.0)
    inv_s6 = 1.0 / math.sqrt(6.0)
    p2t = p2.transpose(1, 2)  # (N, 2, 5)
    q0, q1, q2, q3, q4 = p2t[..., 0], p2t[..., 1], p2t[..., 2], p2t[..., 3], p2t[..., 4]
    qxy, qyz, qxz = q0 * inv_s2, q1 * inv_s2, q3 * inv_s2
    qxx = -q2 * inv_s6 + q4 * inv_s2
    qyy = -q2 * inv_s6 - q4 * inv_s2
    qzz = 2.0 * q2 * inv_s6
    Q = torch.stack(
        [
            torch.stack([qxx, qxy, qxz], dim=-1),
            torch.stack([qxy, qyy, qyz], dim=-1),
            torch.stack([qxz, qyz, qzz], dim=-1),
        ],
        dim=-2,
    )  # (N, 2, 3, 3)
    V = p1.transpose(1, 2)  # (N, 4, 3)
    # Q_b v_a -> (N, 2, 4, 3)
    Qv = torch.einsum("nbij,naj->nbai", Q, V)
    # 112 full: -1/sqrt(5) * v_{a1} . (Q_b v_{a2}) -> order (a1, a2, b) -> (N, 4*4*2=32)
    b112_full = torch.einsum("nai,nbci->nacb", V, Qv).reshape(n, 32) * (-1.0 / math.sqrt(5.0))
    quartic = torch.sum(Qv * Qv, dim=-1).reshape(n, 8)

    # 222 bispectrum using bispectrum_coupling[45:170] reshaped to (5, 5, 5)
    c222 = sd[dpfx + "readout.bispectrum_coupling"][45:170].float().reshape(5, 5, 5)
    b222_full = torch.einsum("ijk,nia,njb,nkc->nabc", c222, p2, p2, p2).reshape(n, 8)

    p_idx = sd[dpfx + "readout.probe_index"].long()
    p_sc = sd[dpfx + "readout.probe_scale"].float()
    b112 = b112_full[:, p_idx[:20]] * p_sc[:20]
    b222 = b222_full[:, p_idx[20:24]] * p_sc[20:24]

    raw_desc = torch.cat(
        [x0, g1, g2, b112, b222, quartic, div0[:, None], divp[:, None], type_emb[atype_t]],
        dim=-1,
    )  # (N, 70)
    desc_mean = sd[dpfx + "mean"].float()
    desc_std = sd[dpfx + "stddev"].float()
    desc = (raw_desc - desc_mean) / desc_std  # (N, 70)

    # 8. Fitting network: 70 -> 96 -> 96 -> 96 -> 1 (SiLU, check resnet skip on layers 1, 2!)
    h = F.silu(desc @ sd[fpfx + "0.w"].float() + sd[fpfx + "0.b"].float())
    h = h + F.silu(h @ sd[fpfx + "1.w"].float() + sd[fpfx + "1.b"].float())
    h = h + F.silu(h @ sd[fpfx + "2.w"].float() + sd[fpfx + "2.b"].float())
    y = h @ sd[fpfx + "3.w"].float() + sd[fpfx + "3.b"].float()  # (N, 1)

    out_bias = sd[pfx + "out_bias"].double()[0, atype_t, 0]
    atom_e = y[:, 0].double() + out_bias
    tot_e = torch.sum(atom_e)

    # Autograd wrt edge_vec_64 -> exact edge forces & virial!
    (de_dvec,) = torch.autograd.grad(tot_e, edge_vec_64)
    # edge_vec = r_src - r_dst -> F_dst = +sum dE/dvec, F_src = -sum dE/dvec
    forces = torch.zeros(n, 3, dtype=torch.float64)
    forces.index_add_(0, dst_t, de_dvec)
    forces.index_add_(0, src_t, -de_dvec)
    # Virial W_{ab} = -sum_e vec_{e,a} * (dE/dvec)_{e,b}
    virial = -torch.einsum("ea,eb->ab", edge_vec_64.detach(), de_dvec.detach())
    return float(tot_e.item()), forces.numpy(), virial.numpy()


def main():
    root = Path(r"e:\Competition\dpa-mtt-s5000\dpa-data")
    sd = torch.load(root / "models/pretrained-dev.pt", map_location="cpu", weights_only=False)["model"]
    tmap = sd["_extra_state"]["model_params"]["type_map"]

    for case in ("G06-S", "A08-S", "A01-S"):
        syms, pos, cell = load_extxyz(root / f"inference/dev/{case}.extxyz")
        ref = np.load(root / f"inference/reference-energy-force/{case}.npz")
        atype = np.array([tmap.index(s) for s in syms], dtype=np.int64)
        src, dst, vec = build_edges_periodic(pos, cell, 6.0)
        e, f, v = eval_explicit_dpa4c(sd, atype, src, dst, vec)
        vol = abs(float(np.linalg.det(cell)))
        stress = v / vol * EV_A3_TO_GPA

        ref_e = float(np.asarray(ref["energy_eV"]).reshape(-1)[0])
        ref_f = np.asarray(ref["forces_eV_per_angstrom"], dtype=np.float64)
        ref_s = np.asarray(ref["stress_GPa"], dtype=np.float64).reshape(3, 3)

        de_atom = abs(e - ref_e) / len(syms)
        f_rmse = float(np.sqrt(np.mean((f - ref_f) ** 2)))
        f_max = float(np.max(np.abs(f - ref_f)))
        s_max = float(np.max(np.abs(stress - ref_s)))
        print(
            f"[{case}] N={len(syms)} E={len(src)} | "
            f"|dE|/N={de_atom:.3e} (<=2e-5) | F_RMSE={f_rmse:.3e} (<=4e-5) | "
            f"F_max={f_max:.3e} (<=5e-4) | dS_max={s_max:.3e} (<=4e-4)"
        )


if __name__ == "__main__":
    main()
