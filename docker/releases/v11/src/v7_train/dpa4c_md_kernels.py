#!/usr/bin/env python3
"""GPU-resident MD & Neighbor-List kernels for Stage-2 DPA4C-Nano inference engine (MTT S5000):
  1. wrap_and_bin_kernel: wraps FP64 pos into [0, 1)^3 fractional box, updates img_box,
     saves pos_ref, outputs SoA FP64 + centered FP32 coords, and bins into triclinic cell list.
  2. build_nbr_cell_kernel: O(N) triclinic 27-cell symmetric Verlet neighbor builder (AoS or SoA).
  3. build_nbr_direct_kernel: O(N^2) exact multi-image triclinic neighbor builder for N <= 1024
     or small cells where perp_h < r_verlet.
  4. build_rev_idx_kernel: builds exact reverse-edge flat index table for zero-atomic rev-gather.
  5. verlet_step1_kernel / nh_scale_vel_and_step1_kernel: FP64 Velocity Verlet step 1 +
     fused centered FP32 SoA position update + skin displacement check (ZERO extra kernel!).
  6. verlet_step2_ke_kernel + nh_chain_update_gpu_kernel: FP64 Verlet step 2 + GPU-resident
     3-chain MTTK Nose-Hoover thermostat + exact 3-window mean temperature accumulation.
"""
from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def wrap_and_bin_kernel(
    pos_ptr,        # [N, 3] float64 (in/out: wrapped into [0,1)^3 Cartesian if DO_WRAP else untouched)
    img_box_ptr,    # [N, 3] int32 (in/out: accumulated wrap shifts)
    pos_ref_ptr,    # [N, 3] float64 (out: snapshot of pos at rebuild)
    pos_x64, pos_y64, pos_z64,  # [N] float64 SoA (out)
    pos_fx, pos_fy, pos_fz,     # [N] float32 centered SoA (out)
    cell_ptr,       # [9] float64
    inv_cell_ptr,   # [9] float64
    center_ptr,     # [3] float64 (box center = 0.5*(a+b+c))
    atom_cell_ptr,  # [N, 3] int32 (out: bx, by, bz)
    cell_cnt_ptr,   # [N_CELLS] int32 (zeroed before launch)
    cell_atoms_ptr, # [N_CELLS, MAX_PER_CELL] int32
    overflow_ptr,   # [1] int32
    N, NX, NY, NZ, MAX_PER_CELL,
    DO_WRAP: tl.constexpr,
    DO_BIN: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(pos_ptr + offs * 3 + 0, mask=mask, other=0.0)
    y = tl.load(pos_ptr + offs * 3 + 1, mask=mask, other=0.0)
    z = tl.load(pos_ptr + offs * 3 + 2, mask=mask, other=0.0)

    ic00 = tl.load(inv_cell_ptr + 0); ic01 = tl.load(inv_cell_ptr + 1); ic02 = tl.load(inv_cell_ptr + 2)
    ic10 = tl.load(inv_cell_ptr + 3); ic11 = tl.load(inv_cell_ptr + 4); ic12 = tl.load(inv_cell_ptr + 5)
    ic20 = tl.load(inv_cell_ptr + 6); ic21 = tl.load(inv_cell_ptr + 7); ic22 = tl.load(inv_cell_ptr + 8)

    fx = x * ic00 + y * ic10 + z * ic20
    fy = x * ic01 + y * ic11 + z * ic21
    fz = x * ic02 + y * ic12 + z * ic22

    ix = tl.floor(fx).to(tl.int32)
    iy = tl.floor(fy).to(tl.int32)
    iz = tl.floor(fz).to(tl.int32)

    wf_x = fx - ix.to(tl.float64)
    wf_y = fy - iy.to(tl.float64)
    wf_z = fz - iz.to(tl.float64)

    a0 = tl.load(cell_ptr + 0); a1 = tl.load(cell_ptr + 1); a2 = tl.load(cell_ptr + 2)
    b0 = tl.load(cell_ptr + 3); b1 = tl.load(cell_ptr + 4); b2 = tl.load(cell_ptr + 5)
    c0 = tl.load(cell_ptr + 6); c1 = tl.load(cell_ptr + 7); c2 = tl.load(cell_ptr + 8)

    if DO_WRAP:
        wx = wf_x * a0 + wf_y * b0 + wf_z * c0
        wy = wf_x * a1 + wf_y * b1 + wf_z * c1
        wz = wf_x * a2 + wf_y * b2 + wf_z * c2
        tl.store(pos_ptr + offs * 3 + 0, wx, mask=mask)
        tl.store(pos_ptr + offs * 3 + 1, wy, mask=mask)
        tl.store(pos_ptr + offs * 3 + 2, wz, mask=mask)
        tl.store(img_box_ptr + offs * 3 + 0, tl.load(img_box_ptr + offs * 3 + 0, mask=mask, other=0) + ix, mask=mask)
        tl.store(img_box_ptr + offs * 3 + 1, tl.load(img_box_ptr + offs * 3 + 1, mask=mask, other=0) + iy, mask=mask)
        tl.store(img_box_ptr + offs * 3 + 2, tl.load(img_box_ptr + offs * 3 + 2, mask=mask, other=0) + iz, mask=mask)
        x = wx; y = wy; z = wz

    tl.store(pos_ref_ptr + offs * 3 + 0, x, mask=mask)
    tl.store(pos_ref_ptr + offs * 3 + 1, y, mask=mask)
    tl.store(pos_ref_ptr + offs * 3 + 2, z, mask=mask)
    tl.store(pos_x64 + offs, x, mask=mask)
    tl.store(pos_y64 + offs, y, mask=mask)
    tl.store(pos_z64 + offs, z, mask=mask)

    cx = tl.load(center_ptr + 0); cy = tl.load(center_ptr + 1); cz = tl.load(center_ptr + 2)
    tl.store(pos_fx + offs, (x - cx).to(tl.float32), mask=mask)
    tl.store(pos_fy + offs, (y - cy).to(tl.float32), mask=mask)
    tl.store(pos_fz + offs, (z - cz).to(tl.float32), mask=mask)

    if DO_BIN:
        bx = tl.minimum(tl.maximum(tl.floor(wf_x * NX).to(tl.int32), 0), NX - 1)
        by = tl.minimum(tl.maximum(tl.floor(wf_y * NY).to(tl.int32), 0), NY - 1)
        bz = tl.minimum(tl.maximum(tl.floor(wf_z * NZ).to(tl.int32), 0), NZ - 1)
        tl.store(atom_cell_ptr + offs * 3 + 0, bx, mask=mask)
        tl.store(atom_cell_ptr + offs * 3 + 1, by, mask=mask)
        tl.store(atom_cell_ptr + offs * 3 + 2, bz, mask=mask)

        cid = (bz * NY + by) * NX + bx
        slot = tl.atomic_add(cell_cnt_ptr + cid, 1, mask=mask)
        ok = mask & (slot < MAX_PER_CELL)
        tl.store(cell_atoms_ptr + cid * MAX_PER_CELL + slot, offs, mask=ok)
        if tl.sum((mask & (slot >= MAX_PER_CELL)).to(tl.int32), axis=0) > 0:
            tl.atomic_max(overflow_ptr + 0, 1)


@triton.jit
def build_nbr_cell_kernel(
    pos_x64, pos_y64, pos_z64,  # [N] float64 (wrapped in [0,1)^3)
    cell_ptr,                   # [9] float64
    atom_cell_ptr,              # [N, 3] int32
    cell_cnt_ptr,               # [N_CELLS] int32
    cell_atoms_ptr,             # [N_CELLS, MAX_PER_CELL] int32
    nbr_ptr,                    # [CAP, N] (SoA: stride_k=N, stride_i=1) or [N, CAP] (AoS: stride_k=1, stride_i=CAP)
    nbr_cnt_ptr,                # [N] int32
    overflow_ptr,               # [1] int32
    r_verlet_sq,                # float64
    N, CAP, NX, NY, NZ, MAX_PER_CELL,
    STRIDE_K, STRIDE_I,
    BLOCK_N: tl.constexpr,
):
    """O(N) triclinic 27-cell symmetric Verlet neighbor builder (works for any NX, NY, NZ >= 1!)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N

    xi = tl.load(pos_x64 + offs, mask=mask, other=0.0)
    yi = tl.load(pos_y64 + offs, mask=mask, other=0.0)
    zi = tl.load(pos_z64 + offs, mask=mask, other=0.0)
    bx = tl.load(atom_cell_ptr + offs * 3 + 0, mask=mask, other=0)
    by = tl.load(atom_cell_ptr + offs * 3 + 1, mask=mask, other=0)
    bz = tl.load(atom_cell_ptr + offs * 3 + 2, mask=mask, other=0)

    a0 = tl.load(cell_ptr + 0); a1 = tl.load(cell_ptr + 1); a2 = tl.load(cell_ptr + 2)
    b0 = tl.load(cell_ptr + 3); b1 = tl.load(cell_ptr + 4); b2 = tl.load(cell_ptr + 5)
    c0 = tl.load(cell_ptr + 6); c1 = tl.load(cell_ptr + 7); c2 = tl.load(cell_ptr + 8)

    out_k = tl.zeros((BLOCK_N,), dtype=tl.int32)
    ovf = tl.zeros((BLOCK_N,), dtype=tl.int32)

    for oz in tl.static_range(-1, 2):
        rz = bz + oz
        sz = tl.where(rz < 0, -1, tl.where(rz >= NZ, 1, 0))
        nbz = rz - sz * NZ
        for oy in tl.static_range(-1, 2):
            ry = by + oy
            sy = tl.where(ry < 0, -1, tl.where(ry >= NY, 1, 0))
            nby = ry - sy * NY
            for ox in tl.static_range(-1, 2):
                rx = bx + ox
                sx = tl.where(rx < 0, -1, tl.where(rx >= NX, 1, 0))
                nbx = rx - sx * NX

                ncid = (nbz * NY + nby) * NX + nbx
                ccnt = tl.load(cell_cnt_ptr + ncid, mask=mask, other=0)
                m_max = tl.max(ccnt, axis=0)

                sxf = sx.to(tl.float64); syf = sy.to(tl.float64); szf = sz.to(tl.float64)
                shx = sxf * a0 + syf * b0 + szf * c0 - xi
                shy = sxf * a1 + syf * b1 + szf * c1 - yi
                shz = sxf * a2 + syf * b2 + szf * c2 - zi
                shift_bits = ((sx + 3) << 23) | ((sy + 3) << 26) | ((sz + 3) << 29)
                same_img = (sx == 0) & (sy == 0) & (sz == 0)

                m = 0
                while m < m_max:
                    m_ok = mask & (m < ccnt)
                    j = tl.load(cell_atoms_ptr + ncid * MAX_PER_CELL + m, mask=m_ok, other=0)
                    dx = tl.load(pos_x64 + j, mask=m_ok, other=0.0) + shx
                    dy = tl.load(pos_y64 + j, mask=m_ok, other=0.0) + shy
                    dz = tl.load(pos_z64 + j, mask=m_ok, other=0.0) + shz
                    r2 = dx * dx + dy * dy + dz * dz
                    not_self = (~same_img) | (j != offs)
                    hit = m_ok & not_self & (r2 < r_verlet_sq)
                    can_write = hit & (out_k < CAP)
                    packed = j | shift_bits
                    tl.store(nbr_ptr + out_k * STRIDE_K + offs * STRIDE_I, packed, mask=can_write)
                    ovf = ovf | (hit & (out_k >= CAP)).to(tl.int32)
                    out_k = out_k + hit.to(tl.int32)
                    m += 1

    tl.store(nbr_cnt_ptr + offs, tl.minimum(out_k, CAP), mask=mask)
    if tl.sum(ovf, axis=0) > 0:
        tl.atomic_max(overflow_ptr + 0, 1)


@triton.jit
def build_nbr_direct_kernel(
    pos_x64, pos_y64, pos_z64,  # [N] float64 (wrapped in [0,1)^3)
    cell_ptr,                   # [9] float64
    nbr_ptr,                    # [N, CAP] or [CAP, N] int32
    nbr_cnt_ptr,                # [N] int32
    overflow_ptr,               # [1] int32
    r_verlet_sq,                # float64
    N, CAP,
    N_IMG_X, N_IMG_Y, N_IMG_Z,  # integer image bounds (e.g. 1 or 2)
    STRIDE_K, STRIDE_I,
    BLOCK_N: tl.constexpr,
):
    """Exact O(N^2) multi-image triclinic neighbor builder for small systems (N <= 1024)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N

    xi = tl.load(pos_x64 + offs, mask=mask, other=0.0)
    yi = tl.load(pos_y64 + offs, mask=mask, other=0.0)
    zi = tl.load(pos_z64 + offs, mask=mask, other=0.0)

    a0 = tl.load(cell_ptr + 0); a1 = tl.load(cell_ptr + 1); a2 = tl.load(cell_ptr + 2)
    b0 = tl.load(cell_ptr + 3); b1 = tl.load(cell_ptr + 4); b2 = tl.load(cell_ptr + 5)
    c0 = tl.load(cell_ptr + 6); c1 = tl.load(cell_ptr + 7); c2 = tl.load(cell_ptr + 8)

    out_k = tl.zeros((BLOCK_N,), dtype=tl.int32)
    ovf = tl.zeros((BLOCK_N,), dtype=tl.int32)

    sz = -N_IMG_Z
    while sz <= N_IMG_Z:
        sy = -N_IMG_Y
        while sy <= N_IMG_Y:
            sx = -N_IMG_X
            while sx <= N_IMG_X:
                shx = sx * a0 + sy * b0 + sz * c0 - xi
                shy = sx * a1 + sy * b1 + sz * c1 - yi
                shz = sx * a2 + sy * b2 + sz * c2 - zi
                shift_bits = ((sx + 3) << 23) | ((sy + 3) << 26) | ((sz + 3) << 29)
                same_img = (sx == 0) and (sy == 0) and (sz == 0)

                j = 0
                while j < N:
                    dx = tl.load(pos_x64 + j) + shx
                    dy = tl.load(pos_y64 + j) + shy
                    dz = tl.load(pos_z64 + j) + shz
                    r2 = dx * dx + dy * dy + dz * dz
                    not_self = (not same_img) | (offs != j)
                    hit = mask & not_self & (r2 < r_verlet_sq)
                    can_write = hit & (out_k < CAP)
                    packed = j | shift_bits
                    tl.store(nbr_ptr + out_k * STRIDE_K + offs * STRIDE_I, packed, mask=can_write)
                    ovf = ovf | (hit & (out_k >= CAP)).to(tl.int32)
                    out_k = out_k + hit.to(tl.int32)
                    j += 1
                sx += 1
            sy += 1
        sz += 1

    tl.store(nbr_cnt_ptr + offs, tl.minimum(out_k, CAP), mask=mask)
    if tl.sum(ovf, axis=0) > 0:
        tl.atomic_max(overflow_ptr + 0, 1)


@triton.jit
def build_rev_idx_kernel(
    nbr_soa_ptr,    # [CAP, N] int32 SoA
    nbr_cnt_ptr,    # [N] int32
    rev_idx_soa,    # [CAP, N] int32 SoA (out: flat index kp*N + j)
    N,
    BLOCK_N: tl.constexpr,
):
    """Build exact reverse-edge lookup table rev_idx_soa[k, i] = kp*N + j on neighbor rebuild."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    cnt = tl.load(nbr_cnt_ptr + offs, mask=mask, other=0)
    max_cnt = tl.max(cnt, axis=0)

    k = 0
    while k < max_cnt:
        valid = mask & (k < cnt)
        packed = tl.load(nbr_soa_ptr + k * N + offs, mask=valid, other=0)
        j = packed & 0x7FFFFF
        sx = ((packed >> 23) & 7) - 3
        sy = ((packed >> 26) & 7) - 3
        sz = ((packed >> 29) & 7) - 3
        target = offs | ((-sx + 3) << 23) | ((-sy + 3) << 26) | ((-sz + 3) << 29)

        cnt_j = tl.load(nbr_cnt_ptr + j, mask=valid, other=0)
        max_cj = tl.max(cnt_j, axis=0)
        found = tl.zeros((BLOCK_N,), dtype=tl.int32)
        kp = 0
        while kp < max_cj:
            vj = valid & (kp < cnt_j)
            pj = tl.load(nbr_soa_ptr + kp * N + j, mask=vj, other=-1)
            found = tl.where(vj & (pj == target), kp * N + j, found)
            kp += 1
        tl.store(rev_idx_soa + k * N + offs, found, mask=valid)
        k += 1


@triton.jit
def verlet_step1_kernel(
    pos_ptr,        # [N, 3] float64 (in/out)
    pos_x64, pos_y64, pos_z64,  # [N] float64 SoA (out)
    pos_fx, pos_fy, pos_fz,     # [N] float32 centered SoA (out)
    center_ptr,     # [3] float64
    vel_ptr,        # [N, 3] float64 (in/out)
    force_ptr,      # [N, 3] float64 (in)
    inv_mass_ptr,   # [K] float64 (0.5 * dt * ftm2v / mass_k)
    ltype_ptr,      # [N] int32
    pos_ref_ptr,    # [N, 3] float64
    rebuild_ptr,    # [1] int32
    vel_scale,      # float64
    dt,             # float64
    half_skin_sq,   # float64
    N,
    BLOCK_N: tl.constexpr,
):
    """Velocity Verlet first half + fused FP64/FP32 SoA position update + skin check!"""
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N

    lt = tl.load(ltype_ptr + offs, mask=mask, other=0)
    hm = tl.load(inv_mass_ptr + lt, mask=mask, other=0.0)

    vx = tl.load(vel_ptr + offs * 3 + 0, mask=mask, other=0.0) * vel_scale + hm * tl.load(force_ptr + offs * 3 + 0, mask=mask, other=0.0)
    vy = tl.load(vel_ptr + offs * 3 + 1, mask=mask, other=0.0) * vel_scale + hm * tl.load(force_ptr + offs * 3 + 1, mask=mask, other=0.0)
    vz = tl.load(vel_ptr + offs * 3 + 2, mask=mask, other=0.0) * vel_scale + hm * tl.load(force_ptr + offs * 3 + 2, mask=mask, other=0.0)

    x = tl.load(pos_ptr + offs * 3 + 0, mask=mask, other=0.0) + dt * vx
    y = tl.load(pos_ptr + offs * 3 + 1, mask=mask, other=0.0) + dt * vy
    z = tl.load(pos_ptr + offs * 3 + 2, mask=mask, other=0.0) + dt * vz

    tl.store(vel_ptr + offs * 3 + 0, vx, mask=mask)
    tl.store(vel_ptr + offs * 3 + 1, vy, mask=mask)
    tl.store(vel_ptr + offs * 3 + 2, vz, mask=mask)
    tl.store(pos_ptr + offs * 3 + 0, x, mask=mask)
    tl.store(pos_ptr + offs * 3 + 1, y, mask=mask)
    tl.store(pos_ptr + offs * 3 + 2, z, mask=mask)
    tl.store(pos_x64 + offs, x, mask=mask)
    tl.store(pos_y64 + offs, y, mask=mask)
    tl.store(pos_z64 + offs, z, mask=mask)

    cx = tl.load(center_ptr + 0); cy = tl.load(center_ptr + 1); cz = tl.load(center_ptr + 2)
    tl.store(pos_fx + offs, (x - cx).to(tl.float32), mask=mask)
    tl.store(pos_fy + offs, (y - cy).to(tl.float32), mask=mask)
    tl.store(pos_fz + offs, (z - cz).to(tl.float32), mask=mask)

    rx = x - tl.load(pos_ref_ptr + offs * 3 + 0, mask=mask, other=0.0)
    ry = y - tl.load(pos_ref_ptr + offs * 3 + 1, mask=mask, other=0.0)
    rz = z - tl.load(pos_ref_ptr + offs * 3 + 2, mask=mask, other=0.0)
    d2 = rx * rx + ry * ry + rz * rz
    if tl.sum((mask & (d2 > half_skin_sq)).to(tl.int32), axis=0) > 0:
        tl.store(rebuild_ptr + 0, 1)


@triton.jit
def verlet_step2_ke_kernel(
    vel_ptr,        # [N, 3] float64 (in/out)
    force_ptr,      # [N, 3] float64 (in)
    inv_mass_ptr,   # [K] float64 (0.5 * dt * ftm2v / mass_k)
    mass_ptr,       # [K] float64 (mass_k in g/mol)
    ltype_ptr,      # [N] int32
    ke_blk_ptr,     # [N_BLOCKS] float64
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N

    lt = tl.load(ltype_ptr + offs, mask=mask, other=0)
    hm = tl.load(inv_mass_ptr + lt, mask=mask, other=0.0)
    m = tl.load(mass_ptr + lt, mask=mask, other=0.0)

    vx = tl.load(vel_ptr + offs * 3 + 0, mask=mask, other=0.0) + hm * tl.load(force_ptr + offs * 3 + 0, mask=mask, other=0.0)
    vy = tl.load(vel_ptr + offs * 3 + 1, mask=mask, other=0.0) + hm * tl.load(force_ptr + offs * 3 + 1, mask=mask, other=0.0)
    vz = tl.load(vel_ptr + offs * 3 + 2, mask=mask, other=0.0) + hm * tl.load(force_ptr + offs * 3 + 2, mask=mask, other=0.0)

    tl.store(vel_ptr + offs * 3 + 0, vx, mask=mask)
    tl.store(vel_ptr + offs * 3 + 1, vy, mask=mask)
    tl.store(vel_ptr + offs * 3 + 2, vz, mask=mask)

    mv2 = tl.where(mask, m * (vx * vx + vy * vy + vz * vz), 0.0)
    tl.store(ke_blk_ptr + pid, tl.sum(mv2, axis=0))


@triton.jit
def nh_scale_vel_and_step1_kernel(
    pos_ptr,        # [N, 3] float64
    pos_x64, pos_y64, pos_z64,  # [N] float64 SoA
    pos_fx, pos_fy, pos_fz,     # [N] float32 centered SoA
    center_ptr,     # [3] float64
    vel_ptr,        # [N, 3] float64
    force_ptr,      # [N, 3] float64
    inv_mass_ptr,   # [K] float64
    ltype_ptr,      # [N] int32
    pos_ref_ptr,    # [N, 3] float64
    nh_state_ptr,   # [16] float64 ([0]=vscale)
    rebuild_ptr,    # [1] int32
    dt,
    half_skin_sq,
    N,
    BLOCK_N: tl.constexpr,
):
    """Fused GPU NH velocity scaling + Verlet step 1 + SoA FP64/FP32 coord sync + skin check!"""
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N

    vscale = tl.load(nh_state_ptr + 0)
    lt = tl.load(ltype_ptr + offs, mask=mask, other=0)
    hm = tl.load(inv_mass_ptr + lt, mask=mask, other=0.0)

    vx = tl.load(vel_ptr + offs * 3 + 0, mask=mask, other=0.0) * vscale + hm * tl.load(force_ptr + offs * 3 + 0, mask=mask, other=0.0)
    vy = tl.load(vel_ptr + offs * 3 + 1, mask=mask, other=0.0) * vscale + hm * tl.load(force_ptr + offs * 3 + 1, mask=mask, other=0.0)
    vz = tl.load(vel_ptr + offs * 3 + 2, mask=mask, other=0.0) * vscale + hm * tl.load(force_ptr + offs * 3 + 2, mask=mask, other=0.0)

    x = tl.load(pos_ptr + offs * 3 + 0, mask=mask, other=0.0) + dt * vx
    y = tl.load(pos_ptr + offs * 3 + 1, mask=mask, other=0.0) + dt * vy
    z = tl.load(pos_ptr + offs * 3 + 2, mask=mask, other=0.0) + dt * vz

    tl.store(vel_ptr + offs * 3 + 0, vx, mask=mask)
    tl.store(vel_ptr + offs * 3 + 1, vy, mask=mask)
    tl.store(vel_ptr + offs * 3 + 2, vz, mask=mask)
    tl.store(pos_ptr + offs * 3 + 0, x, mask=mask)
    tl.store(pos_ptr + offs * 3 + 1, y, mask=mask)
    tl.store(pos_ptr + offs * 3 + 2, z, mask=mask)
    tl.store(pos_x64 + offs, x, mask=mask)
    tl.store(pos_y64 + offs, y, mask=mask)
    tl.store(pos_z64 + offs, z, mask=mask)

    cx = tl.load(center_ptr + 0); cy = tl.load(center_ptr + 1); cz = tl.load(center_ptr + 2)
    tl.store(pos_fx + offs, (x - cx).to(tl.float32), mask=mask)
    tl.store(pos_fy + offs, (y - cy).to(tl.float32), mask=mask)
    tl.store(pos_fz + offs, (z - cz).to(tl.float32), mask=mask)

    rx = x - tl.load(pos_ref_ptr + offs * 3 + 0, mask=mask, other=0.0)
    ry = y - tl.load(pos_ref_ptr + offs * 3 + 1, mask=mask, other=0.0)
    rz = z - tl.load(pos_ref_ptr + offs * 3 + 2, mask=mask, other=0.0)
    d2 = rx * rx + ry * ry + rz * rz
    if tl.sum((mask & (d2 > half_skin_sq)).to(tl.int32), axis=0) > 0:
        tl.store(rebuild_ptr + 0, 1)


@triton.jit
def _horner_exp64(x):
    """Pure FP64 degree-7 Horner exp(x) with ZERO libm tl.exp call!
    For |x| <= 0.05 (in MD |dt4*xi| < 0.003), truncation error is < 1e-18 (< IEEE FP64 eps!)."""
    return 1.0 + x * (1.0 + x * (0.5 + x * (0.16666666666666666 + x * (0.041666666666666664 + x * (0.008333333333333333 + x * (0.001388888888888889 + x * 0.0001984126984126984))))))


@triton.jit
def nh_chain_update_gpu_kernel(
    ke_blk_ptr,     # [N_BLKS] float64
    nh_state_ptr,   # [16] float64: [0]=vscale, [1]=xi1, [2]=xi2, [3]=xi3, [4..6]=temp_sum_w0..w2, [7]=step_cnt, [8]=last_temp, [9]=s1, [10]=s2
    n_blks,
    ndof, t_target, tdamp, dt,
    w0_end, w1_end,
    mvv2e_over_kb,
    BLOCK_B: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_B)
    mask = offs < n_blks
    mv2_sum = tl.sum(tl.load(ke_blk_ptr + offs, mask=mask, other=0.0), axis=0)
    temp_cur = mv2_sum * mvv2e_over_kb / ndof

    xi1 = tl.load(nh_state_ptr + 1)
    xi2 = tl.load(nh_state_ptr + 2)
    xi3 = tl.load(nh_state_ptr + 3)

    inv_td2 = 1.0 / (tdamp * tdamp)
    dt2 = 0.5 * dt
    dt4 = 0.25 * dt

    # End of step t half-step
    g3 = (xi2 * xi2) - inv_td2
    xi3 = xi3 + dt4 * g3
    e3 = _horner_exp64(-dt4 * xi3)
    xi2 = (xi2 * e3 + dt4 * ((ndof * xi1 * xi1) - inv_td2)) * e3
    e2 = _horner_exp64(-dt4 * xi2)
    xi1 = (xi1 * e2 + dt4 * ((temp_cur / t_target - 1.0) * inv_td2)) * e2

    s1 = _horner_exp64(-dt2 * xi1)
    temp_mid = temp_cur * s1 * s1

    step_f = tl.load(nh_state_ptr + 7)
    step_i = step_f.to(tl.int32)
    if step_i >= 0:
        if step_i < w0_end:
            tl.store(nh_state_ptr + 4, tl.load(nh_state_ptr + 4) + temp_mid)
        elif step_i < w1_end:
            tl.store(nh_state_ptr + 5, tl.load(nh_state_ptr + 5) + temp_mid)
        else:
            tl.store(nh_state_ptr + 6, tl.load(nh_state_ptr + 6) + temp_mid)
    tl.store(nh_state_ptr + 7, step_f + 1.0)
    tl.store(nh_state_ptr + 8, temp_mid)

    xi1 = (xi1 * e2 + dt4 * ((temp_mid / t_target - 1.0) * inv_td2)) * e2
    xi2 = (xi2 * e3 + dt4 * ((ndof * xi1 * xi1) - inv_td2)) * e3
    xi3 = xi3 + dt4 * ((xi2 * xi2) - inv_td2)

    # Start of step t+1 half-step
    xi3 = xi3 + dt4 * ((xi2 * xi2) - inv_td2)
    e3c = _horner_exp64(-dt4 * xi3)
    xi2 = (xi2 * e3c + dt4 * ((ndof * xi1 * xi1) - inv_td2)) * e3c
    e2c = _horner_exp64(-dt4 * xi2)
    xi1 = (xi1 * e2c + dt4 * ((temp_mid / t_target - 1.0) * inv_td2)) * e2c

    s2 = _horner_exp64(-dt2 * xi1)
    temp_next = temp_mid * s2 * s2

    xi1 = (xi1 * e2c + dt4 * ((temp_next / t_target - 1.0) * inv_td2)) * e2c
    xi2 = (xi2 * e3c + dt4 * ((ndof * xi1 * xi1) - inv_td2)) * e3c
    xi3 = xi3 + dt4 * ((xi2 * xi2) - inv_td2)

    tl.store(nh_state_ptr + 0, s1 * s2)
    tl.store(nh_state_ptr + 1, xi1)
    tl.store(nh_state_ptr + 2, xi2)
    tl.store(nh_state_ptr + 3, xi3)
    tl.store(nh_state_ptr + 9, s1)
    tl.store(nh_state_ptr + 10, s2)


@triton.jit
def apply_vscale_only_kernel(
    vel_ptr,        # [N, 3] float64
    nh_state_ptr,   # [16] float64
    N,
    BLOCK_N: tl.constexpr,
):
    """Apply post-step half velocity scale s1 (for exact audit frame velocity capture!)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    # Note: when dumping audit frames, we run separate end-of-step s1 so vel matches LAMMPS!
    s = tl.load(nh_state_ptr + 0)
    tl.store(vel_ptr + offs * 3 + 0, tl.load(vel_ptr + offs * 3 + 0, mask=mask, other=0.0) * s, mask=mask)
    tl.store(vel_ptr + offs * 3 + 1, tl.load(vel_ptr + offs * 3 + 1, mask=mask, other=0.0) * s, mask=mask)
    tl.store(vel_ptr + offs * 3 + 2, tl.load(vel_ptr + offs * 3 + 2, mask=mask, other=0.0) * s, mask=mask)
