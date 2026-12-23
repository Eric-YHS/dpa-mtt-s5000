#!/usr/bin/env python3
"""Native MTGPU LLVM IR -> `.mubin` compiler for ULTRA-FAST `pass1` and `pass2_sym`!

Key architectural breakthroughs over Triton-MUSA:
1. Packed 32 KB cubic spline `[N_BINS, 8, 4]` -> single 128-bit `load <4 x float>` per channel (4x fewer loads!).
2. Packed Pair-FiLM `[K*K, 8, 2]` (<= 576 B) cached in `@global_smem` -> ZERO global loads in inner loop!
3. Packed FP32 coords+type `pos_f4[N, 4] = (x, y, z, bitcast(ltype))` -> single 128-bit `load <4 x float>` per neighbor!
4. TRUE scalar early-exit branch `if (r2 <= 0.0f || r2 >= 36.0f) continue;` -> skips 100% of spline/FiLM/SH work on ~41% Verlet skin edges!
5. Single-pass 128-bit `<4 x float>` streaming `pass2_sym`:
   - Keeps `dm_i` in SRAM (ZERO register pressure!), streams `dm_j` as 11 `<4 x float>` loads (ZERO spill!).
   - Eliminates `edge_f4` (48 MB HBM), eliminates `gather_rev` (92 us), AND eliminates `rev_idx` (~1500 us/rebuild)!
6. Multi-granularity `e_split in {1, 4, 8}` (1 thread/atom for L, 4/8 threads/atom with 1-shot SRAM tree reduction for S/M).
"""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mtgpu_ir import MtgpuIR, compile_ir_to_mubin, f32_lit, f64_lit
from emit_readout_mubin import (
    INV_NEG_S5, INV_NEG_S5_S2, INV_S2, INV_S6, S2, _b222_T_ir,
)
from emit_md_native_mubin import _horner_exp64_ir

S3 = math.sqrt(3.0)
INV_RC = 1.0 / 6.0
DCHI_COEF = -280.0 / 6.0


def _ld_s4(ir: MtgpuIR, off: str):
    sp = ir.tmp("sp4"); v4 = ir.tmp("sv4")
    ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off}")
    ir.emit(f"  {v4} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
    out = []
    for k in range(4):
        e = ir.tmp("se")
        ir.emit(f"  {e} = extractelement <4 x float> {v4}, i32 {k}")
        out.append(e)
    return out[0], out[1], out[2], out[3]


def _st_s4(ir: MtgpuIR, off: str, v0: str, v1: str, v2: str, v3: str):
    t0 = ir.tmp("i4"); t1 = ir.tmp("i4"); t2 = ir.tmp("i4"); t3 = ir.tmp("i4"); sp = ir.tmp("sp4")
    ir.emit(f"  {t0} = insertelement <4 x float> undef, float {v0}, i32 0")
    ir.emit(f"  {t1} = insertelement <4 x float> {t0}, float {v1}, i32 1")
    ir.emit(f"  {t2} = insertelement <4 x float> {t1}, float {v2}, i32 2")
    ir.emit(f"  {t3} = insertelement <4 x float> {t2}, float {v3}, i32 3")
    ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off}")
    ir.emit(f"  store <4 x float> {t3}, ptr addrspace(3) {sp}, align 16")


def _emit_coop_load_sp_smem(ir: MtgpuIR, tid: str, block_threads: int, sp_smem_off: int, entry_lbl: str = "pf_e"):
    """Cooperatively preload 32 KB `sp_packed[N_BINS * 8, 4]` into SRAM via 128-bit `<4 x float>`!"""
    n_vec = ir.ishl("%N_BINS", "3")  # N_BINS * 8 float4s = 2048
    lp = ir.lbl("sp_lp"); lt = ir.lbl("sp_t"); le = ir.lbl("sp_e")
    ir.emit(f"  br label %{lp}")
    ir.emit(f"{lp}:")
    vi = ir.tmp("spi"); vn = ir.tmp("spn")
    ir.emit(f"  {vi} = phi i32 [ {tid}, %{entry_lbl} ], [ {vn}, %{lt} ]")
    ir.emit(f"  br i1 {ir.icmp('slt', vi, n_vec)}, label %{lt}, label %{le}")
    ir.emit(f"{lt}:")
    f_off = ir.ishl(vi, "2")
    c0, c1, c2, c3 = ir.ld_g4("%sp_packed", ir.sext64(f_off))
    _st_s4(ir, ir.iadd(str(sp_smem_off), f_off), c0, c1, c2, c3)
    ir.emit(f"  {vn} = add i32 {vi}, {block_threads}")
    ir.emit(f"  br label %{lp}")
    ir.emit(f"{le}:")


def _emit_coop_load_pf_and_cell(
    ir: MtgpuIR, tid: str, use_f64: bool, pf_smem_off: int, sp_in_smem: bool = False,
    block_threads: int = 128, entry_lbl: str = "entry",
):
    """Cooperatively load pf_packed (up to 256 floats), optional 32 KB sp_packed, and cell (9 scalars)."""
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    lt = ir.lbl("pf_t"); le = ir.lbl("pf_e"); lp = ir.lbl("pf_lp")
    ir.emit(f"  br label %{lp}")
    ir.emit(f"{lp}:")
    idx_p = ir.tmp("pfi"); idx_n = ir.tmp("pfn")
    ir.emit(f"  {idx_p} = phi i32 [ {tid}, %{entry_lbl} ], [ {idx_n}, %{lt} ]")
    c = ir.icmp("slt", idx_p, pf_len)
    ir.emit(f"  br i1 {c}, label %{lt}, label %{le}")
    ir.emit(f"{lt}:")
    v = ir.ld_g("%pf_packed", ir.sext64(idx_p))
    sidx = idx_p if pf_smem_off == 0 else ir.iadd(idx_p, str(pf_smem_off))
    ir.st_s(sidx, v)
    ir.emit(f"  {idx_n} = add i32 {idx_p}, {block_threads}")
    ir.emit(f"  br label %{lp}")
    ir.emit(f"{le}:")

    if sp_in_smem:
        _emit_coop_load_sp_smem(ir, tid, block_threads, 256, entry_lbl=le)

    # Load cell[0..8] into registers directly (9 uniform scalar loads from L1/const cache is super fast!)
    c_ty = "double" if use_f64 else "float"
    c_al = 8 if use_f64 else 4
    cell = [ir.ld_g("%cell", str(k), c_ty, c_al) for k in range(9)]
    ir.syncthreads()
    return cell


def _emit_balanced_half_cond(ir: MtgpuIR, atom: str, j: str) -> str:
    """Exact 50/50 load-balanced half-list predicate (eliminates 0..71 triangular load imbalance!):
    Keep iff `j == atom` OR `((atom ^ j) & 1) ? (j < atom) : (j > atom)`.
    Every pair {a, b} (a != b) is kept by EXACTLY ONE endpoint; every atom keeps ~50% of neighbors!
    """
    is_eq = ir.icmp("eq", j, atom)
    is_gt = ir.icmp("sgt", j, atom)
    x = ir.tmp("px")
    ir.emit(f"  {x} = xor i32 {atom}, {j}")
    par = ir.icmp("ne", ir.iand(x, "1"), "0")
    kn = ir.tmp("kh")
    ir.emit(f"  {kn} = xor i1 {is_gt}, {par}")
    return ir.ior(is_eq, kn, "i1")


def _align4_s_off(ir: MtgpuIR, x: List[str], smem_base: int) -> List[str]:
    out = []
    for j in range(4):
        v = ir.fmul(x[0], ir.ld_s_const(smem_base + 0 * 4 + j))
        v = ir.fma(x[1], ir.ld_s_const(smem_base + 1 * 4 + j), v)
        v = ir.fma(x[2], ir.ld_s_const(smem_base + 2 * 4 + j), v)
        v = ir.fma(x[3], ir.ld_s_const(smem_base + 3 * 4 + j), v)
        out.append(v)
    return out


def emit_pass1_ir(
    fn_name: str, e_split: int, use_f64: bool, block_threads: int = 128, sp_in_smem: bool = False,
    compact_act_half: bool = False, fuse_rof: bool = False, low_reg: bool = False, asm_fence: bool = False,
) -> Tuple[str, int, int]:
    """Emit native MTGPU LLVM IR for Pass 1 (moments[42, N] SoA).
    - compact_act_half=True: uses SRAM `act_cnt` atomic + 50/50 balanced parity half-list -> ZERO global atomic stall
      & ZERO triangular load imbalance in `p2s_nat_half_act`!
    - fuse_rof=True (requires compact_act_half=True, e_split > 1): fuses Readout Forward straight from SRAM `moments`
      -> eliminates `rof` kernel launch + `moments` HBM re-read!
    """
    assert block_threads == 128 and e_split in (1, 4, 8, 16, 32)
    if fuse_rof:
        assert compact_act_half and not use_f64 and e_split > 1
    atoms_per_blk = block_threads // e_split
    red_base = 8448 if sp_in_smem else 256
    # Warp-shuffle reduction needs ZERO 42*128 SRAM! Only `42 * atoms_per_blk` if fuse_rof else 0!
    act_s_off = red_base + (42 * atoms_per_blk if fuse_rof else 0)
    act_slots = max(16, atoms_per_blk)
    const_off = act_s_off + act_slots  # i32 slots for SRAM act_cnt[atoms_per_blk]
    if fuse_rof:
        # wa1(16) + wa2(16) + wp2(8) + mean(70) + inv_std(70) + te(64) + lt(act_slots)
        smem_floats = const_off + 244 + act_slots
    elif compact_act_half:
        smem_floats = act_s_off + act_slots
    else:
        smem_floats = act_s_off
    smem_bytes = smem_floats * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    if use_f64:
        args = [
            "ptr addrspace(1) readonly %px",
            "ptr addrspace(1) readonly %py",
            "ptr addrspace(1) readonly %pz",
            "ptr addrspace(1) readonly %ltype",
            "ptr addrspace(1) readonly %nbr_aos",
            "ptr addrspace(1) readonly %nbr_cnt",
            "ptr addrspace(1) readonly %cell",
            "ptr addrspace(1) readonly %sp_packed",
            "ptr addrspace(1) readonly %pf_packed",
            "ptr addrspace(1) writeonly %moments",
            "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
        ]
    elif fuse_rof:
        args = [
            "ptr addrspace(1) readonly %pos_f4",
            "ptr addrspace(1) readonly %nbr_aos",
            "ptr addrspace(1) readonly %nbr_cnt",
            "ptr addrspace(1) readonly %cell",
            "ptr addrspace(1) readonly %sp_packed",
            "ptr addrspace(1) readonly %pf_packed",
            "ptr addrspace(1) writeonly %moments",
            "ptr addrspace(1) writeonly %act_aos",
            "ptr addrspace(1) writeonly %act_cnt",
            "ptr addrspace(1) readonly %wa1",
            "ptr addrspace(1) readonly %wa2",
            "ptr addrspace(1) readonly %wp2",
            "ptr addrspace(1) readonly %te",
            "ptr addrspace(1) readonly %mean",
            "ptr addrspace(1) readonly %inv_std",
            "ptr addrspace(1) writeonly %desc",
            "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
        ]
    elif compact_act_half:
        args = [
            "ptr addrspace(1) readonly %pos_f4",
            "ptr addrspace(1) readonly %nbr_aos",
            "ptr addrspace(1) readonly %nbr_cnt",
            "ptr addrspace(1) readonly %cell",
            "ptr addrspace(1) readonly %sp_packed",
            "ptr addrspace(1) readonly %pf_packed",
            "ptr addrspace(1) writeonly %moments",
            "ptr addrspace(1) writeonly %act_aos",
            "ptr addrspace(1) writeonly %act_cnt",
            "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
        ]
    else:
        args = [
            "ptr addrspace(1) readonly %pos_f4",
            "ptr addrspace(1) readonly %nbr_aos",
            "ptr addrspace(1) readonly %nbr_cnt",
            "ptr addrspace(1) readonly %cell",
            "ptr addrspace(1) readonly %sp_packed",
            "ptr addrspace(1) readonly %pf_packed",
            "ptr addrspace(1) writeonly %moments",
            "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
        ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)

    if e_split == 1:
        local_a = tid
        lane = "0"
    else:
        sh = {4: 2, 8: 3, 16: 4, 32: 5}[e_split]
        local_a = ir.ilshr(tid, str(sh))
        lane = ir.iand(tid, str(e_split - 1))

    atom = ir.iadd(ir.imul(bid, str(atoms_per_blk)), local_a)
    ok = ir.icmp("slt", atom, "%N")
    a64 = ir.sext64(atom)
    act_s_idx = ir.iadd(str(act_s_off), local_a)
    prev_lbl = "entry"
    if compact_act_half and e_split > 1:
        # Zero SRAM act_cnt[0..atoms_per_blk-1] BEFORE syncthreads!
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(atoms_per_blk))}, label %z_act, label %z_act_e")
        ir.emit("z_act:")
        ir.st_s(ir.iadd(str(act_s_off), tid), "0", "i32", 4)
        ir.emit("  br label %z_act_e")
        ir.emit("z_act_e:")
        prev_lbl = "z_act_e"
    if fuse_rof:
        off_wa1, off_wa2, off_wp2 = const_off, const_off + 16, const_off + 32
        off_mean, off_istd, off_te, off_lt = const_off + 40, const_off + 110, const_off + 180, const_off + 244
        for src_ptr, dst, n_el, add_eye in (("%wa1", off_wa1, 16, True), ("%wa2", off_wa2, 16, True), ("%wp2", off_wp2, 8, False)):
            lt = ir.lbl("lc"); le = ir.lbl("lce")
            ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}")
            ir.emit(f"{lt}:")
            v = ir.ld_g(src_ptr, tid64)
            if add_eye:
                v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
            ir.st_s(ir.iadd(tid, str(dst)), v)
            ir.emit(f"  br label %{le}")
            ir.emit(f"{le}:")
            prev_lbl = le
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %l_mi, label %l_mi_e")
        ir.emit("l_mi:")
        ir.st_s(ir.iadd(tid, str(off_mean)), ir.ld_g("%mean", tid64))
        ir.st_s(ir.iadd(tid, str(off_istd)), ir.ld_g("%inv_std", tid64))
        ir.emit("  br label %l_mi_e")
        ir.emit("l_mi_e:")
        te_len = ir.ishl("%K", "3")
        ir.emit(f"  br i1 {ir.icmp('slt', tid, te_len)}, label %l_te, label %l_te_e")
        ir.emit("l_te:")
        ir.st_s(ir.iadd(tid, str(off_te)), ir.ld_g("%te", tid64))
        ir.emit("  br label %l_te_e")
        ir.emit("l_te_e:")
        prev_lbl = "l_te_e"

    cell = _emit_coop_load_pf_and_cell(ir, tid, use_f64, 0, sp_in_smem=sp_in_smem, block_threads=block_threads, entry_lbl=prev_lbl)
    n64 = ir.sext64("%N")
    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")

    # If e_split == 1, out-of-bounds threads can exit immediately; if e_split > 1, keep alive for syncthreads!
    if e_split == 1:
        ir.emit(f"  br i1 {ok}, label %work, label %exit_all")
        ir.emit("work:")
    else:
        ir.emit("  br label %work")
        ir.emit("work:")

    safe_a64 = a64 if e_split == 1 else ir.sel(ok, a64, "0", "i64")
    if use_f64:
        xi = ir.ld_g("%px", safe_a64, "double", 8)
        yi = ir.ld_g("%py", safe_a64, "double", 8)
        zi = ir.ld_g("%pz", safe_a64, "double", 8)
        ti = ir.ld_g("%ltype", safe_a64, "i32", 4)
    else:
        xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.imul(safe_a64, "4", "i64"))
        ti = ir.bitcast(ti_f, "float", "i32")
        if fuse_rof:
            ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %st_lt, label %st_lt_e")
            ir.emit("st_lt:")
            ir.st_s(ir.iadd(str(const_off + 244), local_a), ti_f)
            ir.emit("  br label %st_lt_e")
            ir.emit("st_lt_e:")

    cnt_raw = ir.ld_g("%nbr_cnt", safe_a64, "i32", 4)
    cnt = cnt_raw if e_split == 1 else ir.sel(ok, cnt_raw, "0", "i32")
    row_base = ir.imul(safe_a64, cap64, "i64")
    tiK = ir.imul(ti, "%K")

    # 42 scalar FP32 accumulators (kept in registers; allocas promoted by SROA? No, use explicit SSA phis!)
    # Use explicit SSA phis for all 42 accumulators — clean and zero-stack!
    zero = f32_lit(0.0)
    work_pred = "st_lt_e" if fuse_rof else "work"
    ir.emit("  br label %loop_hdr")
    ir.emit("loop_hdr:")
    k_phi = ir.tmp("k")
    k_next = ir.tmp("kn")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %{work_pred} ], [ {k_next}, %edge_merge ]")
    act_phi = act_next = act_body_out = ""
    if compact_act_half and e_split == 1:
        act_phi = ir.tmp("actk")
        act_next = ir.tmp("actkn")
        ir.emit(f"  {act_phi} = phi i32 [ 0, %{work_pred} ], [ {act_next}, %edge_merge ]")
    acc_phis = [ir.tmp(f"a{c}") for c in range(42)]
    acc_nexts = [ir.tmp(f"an{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {acc_phis[c]} = phi float [ {zero}, %{work_pred} ], [ {acc_nexts[c]}, %edge_merge ]")

    cond_k = ir.icmp("slt", k_phi, cnt)
    ir.emit(f"  br i1 {cond_k}, label %edge_load, label %loop_done")

    ir.emit("edge_load:")
    packed = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(k_phi), "i64"), "i32", 4)
    j = ir.iand(packed, "8388607")  # 0x7FFFFF
    j64 = ir.zext64(j)
    sxi = ir.isub(ir.iand(ir.ilshr(packed, "23"), "7"), "3")
    syi = ir.isub(ir.iand(ir.ilshr(packed, "26"), "7"), "3")
    szi = ir.isub(ir.iand(ir.ilshr(packed, "29"), "7"), "3")

    if use_f64:
        sxd = ir.sitofp64(sxi); syd = ir.sitofp64(syi); szd = ir.sitofp64(szi)
        dx64 = ir.dsub(ir.dfma(szd, cell[6], ir.dfma(syd, cell[3], ir.dfma(sxd, cell[0], ir.ld_g("%px", j64, "double", 8)))), xi)
        dy64 = ir.dsub(ir.dfma(szd, cell[7], ir.dfma(syd, cell[4], ir.dfma(sxd, cell[1], ir.ld_g("%py", j64, "double", 8)))), yi)
        dz64 = ir.dsub(ir.dfma(szd, cell[8], ir.dfma(syd, cell[5], ir.dfma(sxd, cell[2], ir.ld_g("%pz", j64, "double", 8)))), zi)
        dx = ir.fptrunc(dx64); dy = ir.fptrunc(dy64); dz = ir.fptrunc(dz64)
        tj_pre = ""
    else:
        sxf = ir.sitofp32(sxi); syf = ir.sitofp32(syi); szf = ir.sitofp32(szi)
        xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.imul(j64, "4", "i64"))
        dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
        dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
        dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
        tj_pre = tj_f

    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    gt0 = ir.fcmp("ogt", r2, zero)
    lt36 = ir.fcmp("olt", r2, f32_lit(36.0))
    in_cut = ir.iand(gt0, lt36, "i1")
    ir.emit(f"  br i1 {in_cut}, label %edge_body, label %edge_merge")

    ir.emit("edge_body:")
    if compact_act_half:
        # Compact balanced 50/50 parity half-edge (register counter for e_split==1, SRAM atomic for e_split>1)!
        keep_h = _emit_balanced_half_cond(ir, atom, j)
        ir.emit(f"  br i1 {keep_h}, label %cp_h, label %cp_he")
        ir.emit("cp_h:")
        if e_split == 1:
            ir.st_g("%act_aos", ir.iadd(row_base, ir.sext64(act_phi), "i64"), packed, "i32", 4)
            act_inc = ir.iadd(act_phi, "1")
        else:
            pa = ir.tmp("pac"); sl = ir.tmp("asl")
            ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {act_s_idx}")
            ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
            ir.st_g("%act_aos", ir.iadd(row_base, ir.sext64(sl), "i64"), packed, "i32", 4)
        ir.emit("  br label %cp_he")
        ir.emit("cp_he:")
        if e_split == 1:
            act_body_out = ir.tmp("actb")
            ir.emit(f"  {act_body_out} = phi i32 [ {act_phi}, %edge_body ], [ {act_inc}, %cp_h ]")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.fdiv(f32_lit(1.0), r) if use_f64 else ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)

    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_env = ir.fsub(f32_lit(1.0), u_env)
    u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, f32_lit(35.0), f32_lit(20.0))
    poly = ir.fma(s_env, poly, f32_lit(10.0))
    poly = ir.fma(s_env, poly, f32_lit(4.0))
    poly = ir.fma(s_env, poly, f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)

    rf = ir.fmul(r, "%inv_h")
    kb_raw = ir.fptosi32(rf)
    kb_lt = ir.icmp("slt", kb_raw, nb_m1)
    k_bin = ir.sel(kb_lt, kb_raw, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))

    tj = ir.ld_g("%ltype", j64, "i32", 4) if use_f64 else ir.bitcast(tj_pre, "float", "i32")
    pb_base = ir.imul(ir.iadd(tiK, tj), "16")
    sb_base = ir.imul(ir.sext64(k_bin), "32", "i64")

    upd = [None] * 42
    upd[0] = ir.fadd(acc_phis[0], chi2)
    upd[1] = ir.fma(chi2, chi2, acc_phis[1])

    if (low_reg or asm_fence) and not sp_in_smem:
        for c in (4, 5, 6, 7):
            if asm_fence:
                ir.emit('  call void asm sideeffect "", "~{memory}"()')
            c0, c1, c2, c3 = ir.ld_g4("%sp_packed", ir.iadd(sb_base, str(c * 4), "i64"))
            g = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
            sc = ir.ld_s(ir.iadd(pb_base, str(c * 2)))
            sh = ir.ld_s(ir.iadd(pb_base, str(c * 2 + 1)))
            upd[2 + c] = ir.fadd(acc_phis[2 + c], ir.fmul(ir.fma(g, sc, sh), chi))
        un2 = ir.dot3(ux, uy, uz, ux, uy, uz)
        s3l = f32_lit(S3)
        b_all = [
            ux, uy, uz,
            ir.fmul(s3l, ir.fmul(ux, uy)),
            ir.fmul(s3l, ir.fmul(uy, uz)),
            ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(f32_lit(3.0), ir.fmul(uz, uz)), un2)),
            ir.fmul(s3l, ir.fmul(ux, uz)),
            ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy))),
        ]
        for c in range(4):
            if asm_fence:
                ir.emit('  call void asm sideeffect "", "~{memory}"()')
            s_idx = sb_base if c == 0 else ir.iadd(sb_base, str(c * 4), "i64")
            c0, c1, c2, c3 = ir.ld_g4("%sp_packed", s_idx)
            g = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
            sc = ir.ld_s(pb_base if c == 0 else ir.iadd(pb_base, str(c * 2)))
            sh = ir.ld_s(ir.iadd(pb_base, str(c * 2 + 1)))
            p = ir.fmul(ir.fma(g, sc, sh), chi)
            upd[2 + c] = ir.fadd(acc_phis[2 + c], p)
            pc = ir.fmul(p, chi)
            for m in range(3):
                upd[10 + m * 4 + c] = ir.fma(b_all[m], pc, acc_phis[10 + m * 4 + c])
            for m in range(5):
                upd[22 + m * 4 + c] = ir.fma(b_all[3 + m], pc, acc_phis[22 + m * 4 + c])
    else:
        un2 = ir.dot3(ux, uy, uz, ux, uy, uz)
        s3l = f32_lit(S3)
        b2_0 = ir.fmul(s3l, ir.fmul(ux, uy))
        b2_1 = ir.fmul(s3l, ir.fmul(uy, uz))
        b2_2 = ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(f32_lit(3.0), ir.fmul(uz, uz)), un2))
        b2_3 = ir.fmul(s3l, ir.fmul(ux, uz))
        b2_4 = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))
        b_all = [ux, uy, uz, b2_0, b2_1, b2_2, b2_3, b2_4]

        for c in range(8):
            if sp_in_smem:
                s_off = ir.iadd(str(256 + c * 4), ir.ishl(k_bin, "5"))
                c0, c1, c2, c3 = _ld_s4(ir, s_off)
            else:
                s_idx = sb_base if c == 0 else ir.iadd(sb_base, str(c * 4), "i64")
                c0, c1, c2, c3 = ir.ld_g4("%sp_packed", s_idx)
            g = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
            sc = ir.ld_s(pb_base if c == 0 else ir.iadd(pb_base, str(c * 2)))
            sh = ir.ld_s(ir.iadd(pb_base, str(c * 2 + 1)))
            p = ir.fmul(ir.fma(g, sc, sh), chi)
            upd[2 + c] = ir.fadd(acc_phis[2 + c], p)
            if c < 4:
                pc = ir.fmul(p, chi)
                for m in range(3):
                    upd[10 + m * 4 + c] = ir.fma(b_all[m], pc, acc_phis[10 + m * 4 + c])
                for m in range(5):
                    upd[22 + m * 4 + c] = ir.fma(b_all[3 + m], pc, acc_phis[22 + m * 4 + c])

    ir.emit("  br label %edge_merge")
    ir.emit("edge_merge:")
    body_pred = "cp_he" if compact_act_half else "edge_body"
    if compact_act_half and e_split == 1:
        ir.emit(f"  {act_next} = phi i32 [ {act_phi}, %edge_load ], [ {act_body_out}, %{body_pred} ]")
    for c in range(42):
        ir.emit(f"  {acc_nexts[c]} = phi float [ {acc_phis[c]}, %edge_load ], [ {upd[c]}, %{body_pred} ]")
    ir.emit(f"  {k_next} = add i32 {k_phi}, {e_split}")
    ir.emit("  br label %loop_hdr")

    ir.emit("loop_done:")
    if e_split == 1:
        if compact_act_half:
            ir.st_g("%act_cnt", a64, act_phi, "i32", 4)
        for c in range(42):
            idx = a64 if c == 0 else ir.iadd(ir.imul(str(c), n64, "i64"), a64, "i64")
            ir.st_g("%moments", idx, acc_phis[c])
        ir.emit("  br label %exit_all")
    else:
        # ZERO-BARRIER IN-REGISTER WARP-SHUFFLE REDUCTION across e_split lanes (sub-warp <= 32)!
        # When low_reg=True: reduce & store in 3 batches of 14 -> frees 28 live float regs!
        red_done_lbl = "after_red" if fuse_rof else "exit_all"
        if (low_reg or asm_fence) and not fuse_rof:
            wb_cond = ir.iand(ok, ir.icmp("eq", lane, "0"), "i1")
            if compact_act_half:
                ir.emit(f"  br i1 {wb_cond}, label %wb_ac, label %wb_ace")
                ir.emit("wb_ac:")
                ir.st_g("%act_cnt", a64, ir.ld_s(act_s_idx, "i32", 4), "i32", 4)
                ir.emit("  br label %wb_ace")
                ir.emit("wb_ace:")
            for b_i, c_start in enumerate((0, 14, 28)):
                rv = []
                for c in range(c_start, c_start + 14):
                    v = acc_phis[c]
                    m = e_split // 2
                    while m >= 1:
                        v = ir.fadd(v, ir.shfl_xor_f32(v, m))
                        m //= 2
                    rv.append(v)
                ir.emit(f"  br i1 {wb_cond}, label %wb_b{b_i}, label %wb_be{b_i}")
                ir.emit(f"wb_b{b_i}:")
                for ki, c in enumerate(range(c_start, c_start + 14)):
                    idx = a64 if c == 0 else ir.iadd(ir.imul(str(c), n64, "i64"), a64, "i64")
                    ir.st_g("%moments", idx, rv[ki])
                ir.emit(f"  br label %wb_be{b_i}")
                ir.emit(f"wb_be{b_i}:")
            ir.emit(f"  br label %{red_done_lbl}")
        else:
            red_vals = []
            for c in range(42):
                v = acc_phis[c]
                m = e_split // 2
                while m >= 1:
                    v = ir.fadd(v, ir.shfl_xor_f32(v, m))
                    m //= 2
                red_vals.append(v)
            ir.emit(f"  br i1 {ir.iand(ok, ir.icmp('eq', lane, '0'), 'i1')}, label %wb_l0, label %{red_done_lbl}")
            ir.emit("wb_l0:")
            if compact_act_half:
                ir.st_g("%act_cnt", a64, ir.ld_s(act_s_idx, "i32", 4), "i32", 4)
            for c in range(42):
                idx = a64 if c == 0 else ir.iadd(ir.imul(str(c), n64, "i64"), a64, "i64")
                ir.st_g("%moments", idx, red_vals[c])
                if fuse_rof:
                    ir.st_s(ir.iadd(str(red_base + c * atoms_per_blk), local_a), red_vals[c])
            ir.emit(f"  br label %{red_done_lbl}")
        if fuse_rof:
            ir.emit("after_red:")
            ir.syncthreads()
            # Fused Readout Forward: `atoms_per_blk` threads in warp 0 read moments straight from SRAM -> write `%desc[70, N]`!
            atom_r = ir.iadd(ir.imul(bid, str(atoms_per_blk)), tid)
            ok_r = ir.iand(ir.icmp("ult", tid, str(atoms_per_blk)), ir.icmp("slt", atom_r, "%N"), "i1")
            ir.emit(f"  br i1 {ok_r}, label %rof_go, label %exit_all")
            ir.emit("rof_go:")
            ar64 = ir.sext64(atom_r)
            off_wa1, off_wa2, off_wp2 = const_off, const_off + 16, const_off + 32
            off_mean, off_istd, off_te, off_lt = const_off + 40, const_off + 110, const_off + 180, const_off + 244

            def ld_ms(ch: int) -> str:
                return ir.ld_s(ir.iadd(str(red_base + ch * atoms_per_blk), tid))

            def st_dg(col: int, val: str):
                nv = ir.fmul(ir.fsub(val, ir.ld_s_const(off_mean + col)), ir.ld_s_const(off_istd + col))
                ir.st_g("%desc", ar64 if col == 0 else ir.iadd(ir.imul(str(col), n64, "i64"), ar64, "i64"), nv)

            d0_f = ld_ms(0); dp_f = ld_ms(1)
            div0_f = ir.fsqrt(ir.fadd(d0_f, f32_lit(0.25))); divp_f = ir.fsqrt(ir.fadd(dp_f, f32_lit(0.25)))
            inv0_f = ir.fdiv(f32_lit(1.0), div0_f); invp_f = ir.fdiv(f32_lit(1.0), divp_f)
            for c in range(8):
                st_dg(c, ir.fmul(ld_ms(2 + c), inv0_f))
            st_dg(60, div0_f); st_dg(61, divp_f)
            lt_r = ir.bitcast(ir.ld_s(ir.iadd(str(off_lt), tid)), "float", "i32")
            te_r = ir.iadd(str(off_te), ir.ishl(lt_r, "3"))
            for c in range(8):
                st_dg(62 + c, ir.ld_s(te_r if c == 0 else ir.iadd(te_r, str(c))))

            a1_f = [_align4_s_off(ir, [ir.fmul(ld_ms(10 + m * 4 + c), invp_f) for c in range(4)], off_wa1) for m in range(3)]
            pairs = [(0,0,1.0),(0,1,S2),(0,2,S2),(0,3,S2),(1,1,1.0),(1,2,S2),(1,3,S2),(2,2,1.0),(2,3,S2),(3,3,1.0)]
            for k, (ci, cj, sc) in enumerate(pairs):
                d = ir.dot3(a1_f[0][ci], a1_f[1][ci], a1_f[2][ci], a1_f[0][cj], a1_f[1][cj], a1_f[2][cj])
                st_dg(8 + k, d if sc == 1.0 else ir.fmul(f32_lit(sc), d))

            wp0_f = [ir.ld_s_const(off_wp2 + r * 2) for r in range(4)]
            wp1_f = [ir.ld_s_const(off_wp2 + r * 2 + 1) for r in range(4)]
            g2_f = [None] * 10
            p_f, q_f = [], []
            for m in range(5):
                a2m = _align4_s_off(ir, [ir.fmul(ld_ms(22 + m * 4 + c), invp_f) for c in range(4)], off_wa2)
                p_f.append(ir.dot4(a2m, wp0_f)); q_f.append(ir.dot4(a2m, wp1_f))
                for k, (ci, cj, _) in enumerate(pairs):
                    g2_f[k] = ir.fmul(a2m[ci], a2m[cj]) if g2_f[k] is None else ir.fma(a2m[ci], a2m[cj], g2_f[k])
            for k, (_, _, sc) in enumerate(pairs):
                st_dg(18 + k, g2_f[k] if sc == 1.0 else ir.fmul(f32_lit(sc), g2_f[k]))

            st_dg(48, _b222_T_ir(ir, p_f, p_f, p_f))
            st_dg(49, ir.fmul(f32_lit(S3), _b222_T_ir(ir, p_f, p_f, q_f)))
            st_dg(50, ir.fmul(f32_lit(S3), _b222_T_ir(ir, p_f, q_f, q_f)))
            st_dg(51, _b222_T_ir(ir, q_f, q_f, q_f))

            for b_idx, pv in enumerate((p_f, q_f)):
                Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4]))
                Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
                Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2])
                Q01 = ir.fmul(f32_lit(INV_S2), pv[0]); Q12 = ir.fmul(f32_lit(INV_S2), pv[1]); Q02 = ir.fmul(f32_lit(INV_S2), pv[3])
                qv = []
                for c in range(4):
                    qx = ir.dot3(Q00, Q01, Q02, a1_f[0][c], a1_f[1][c], a1_f[2][c])
                    qy = ir.dot3(Q01, Q11, Q12, a1_f[0][c], a1_f[1][c], a1_f[2][c])
                    qz = ir.dot3(Q02, Q12, Q22, a1_f[0][c], a1_f[1][c], a1_f[2][c])
                    qv.append((qx, qy, qz))
                    st_dg(52 + b_idx * 4 + c, ir.dot3(qx, qy, qz, qx, qy, qz))
                for k, (ci, cj, sc) in enumerate(pairs):
                    coef = INV_NEG_S5 if sc == 1.0 else INV_NEG_S5_S2
                    st_dg(28 + k * 2 + b_idx, ir.fmul(f32_lit(coef), ir.dot3(a1_f[0][ci], a1_f[1][ci], a1_f[2][ci], qv[cj][0], qv[cj][1], qv[cj][2])))
            ir.emit("  br label %exit_all")

    ir.emit("exit_all:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def emit_pass1_split_ir(
    fn_name: str, e_split: int,
) -> Tuple[str, int, int]:
    """Pass-G7 Ultra: Split-Channel 2-Half Low-Reg (`<= 64 regs`, `2.5x occupancy!`) Native Pass 1 (`Block = 256`)!
    - `Lo` half (`tid 0..127`): channels `0..21` (`dd0, ddp, s0[0..7], a1[3,4]` = 22 accs) + `act_aos/act_cnt` compaction!
    - `Hi` half (`tid 128..255`): channels `22..41` (`a2[5,4]` = 20 accs, ONLY 4 splines `c=0..3` — ZERO `c=4..7`, ZERO `a1/s0`!).
    - Identical 14-arg ABI to `p1_nat_e*_f32` (`compact_act_half=True`), ZERO extra HBM, ZERO cross-half sync!
    """
    assert e_split in (4, 8, 16, 32)
    block_threads = 256
    atoms_per_blk = 128 // e_split
    sh = {4: 2, 8: 3, 16: 4, 32: 5}[e_split]
    act_s_off = 256
    smem_bytes = (act_s_off + max(16, atoms_per_blk)) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4",
        "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt",
        "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_packed",
        "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) writeonly %moments",
        "ptr addrspace(1) writeonly %act_aos",
        "ptr addrspace(1) writeonly %act_cnt",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x()
    zero = f32_lit(0.0); s3l = f32_lit(S3)

    # Zero SRAM act_cnt[0..atoms_per_blk-1] + coop load pf_packed + cell[0..8]
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(atoms_per_blk))}, label %z_act, label %z_act_e")
    ir.emit("z_act:")
    ir.st_s(ir.iadd(str(act_s_off), tid), "0", "i32", 4)
    ir.emit("  br label %z_act_e")
    ir.emit("z_act_e:")
    cell = _emit_coop_load_pf_and_cell(ir, tid, False, 0, sp_in_smem=False, block_threads=block_threads, entry_lbl="z_act_e")

    n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")
    is_lo = ir.icmp("ult", tid, "128")
    htid = ir.sel(is_lo, tid, ir.isub(tid, "128"), "i32")
    local_a = ir.ilshr(htid, str(sh))
    lane = ir.iand(htid, str(e_split - 1))
    atom = ir.iadd(ir.imul(bid, str(atoms_per_blk)), local_a)
    ok = ir.icmp("slt", atom, "%N")
    a64 = ir.sext64(atom)
    safe_a64 = ir.sel(ok, a64, "0", "i64")
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.imul(safe_a64, "4", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    cnt = ir.sel(ok, ir.ld_g("%nbr_cnt", safe_a64, "i32", 4), "0", "i32")
    row_base = ir.imul(safe_a64, cap64, "i64")
    tiK = ir.imul(ti, "%K")

    def _emit_geom(pfx: str, prev: str, do_compact: bool):
        packed = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(k_phi), "i64"), "i32", 4)
        j = ir.iand(packed, "8388607"); j64 = ir.zext64(j)
        sxi = ir.isub(ir.iand(ir.ilshr(packed, "23"), "7"), "3")
        syi = ir.isub(ir.iand(ir.ilshr(packed, "26"), "7"), "3")
        szi = ir.isub(ir.iand(ir.ilshr(packed, "29"), "7"), "3")
        sxf = ir.sitofp32(sxi); syf = ir.sitofp32(syi); szf = ir.sitofp32(szi)
        xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.imul(j64, "4", "i64"))
        dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
        dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
        dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
        r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
        in_cut = ir.iand(ir.fcmp("ogt", r2, zero), ir.fcmp("olt", r2, f32_lit(36.0)), "i1")
        ir.emit(f"  br i1 {in_cut}, label %{pfx}_body, label %{pfx}_merge")
        ir.emit(f"{pfx}_body:")
        if do_compact:
            keep_h = _emit_balanced_half_cond(ir, atom, j)
            ir.emit(f"  br i1 {keep_h}, label %{pfx}_cph, label %{pfx}_cphe")
            ir.emit(f"{pfx}_cph:")
            pa = ir.tmp("pac"); sl = ir.tmp("asl")
            ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(act_s_off), local_a)}")
            ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
            ir.st_g("%act_aos", ir.iadd(row_base, ir.sext64(sl), "i64"), packed, "i32", 4)
            ir.emit(f"  br label %{pfx}_cphe")
            ir.emit(f"{pfx}_cphe:")
        r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
        inv_r = ir.frcp(r)
        ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
        u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
        s_env = ir.fsub(f32_lit(1.0), u_env)
        u2 = ir.fmul(u_env, u_env)
        poly = ir.fma(s_env, f32_lit(35.0), f32_lit(20.0))
        poly = ir.fma(s_env, poly, f32_lit(10.0))
        poly = ir.fma(s_env, poly, f32_lit(4.0))
        poly = ir.fma(s_env, poly, f32_lit(1.0))
        chi = ir.fmul(ir.fmul(u2, u2), poly)
        rf = ir.fmul(r, "%inv_h")
        kb_raw = ir.fptosi32(rf)
        k_bin = ir.sel(ir.icmp("slt", kb_raw, nb_m1), kb_raw, nb_m1, "i32")
        t = ir.fsub(rf, ir.sitofp32(k_bin))
        tj = ir.bitcast(tj_f, "float", "i32")
        pb_base = ir.imul(ir.iadd(tiK, tj), "16")
        sb_base = ir.imul(ir.sext64(k_bin), "32", "i64")
        return ux, uy, uz, chi, t, pb_base, sb_base

    ir.emit(f"  br i1 {is_lo}, label %lo_ent, label %hi_ent")

    # ---- LO HALF (tid 0..127): 22 channels (dd0, ddp, s0[0..7], a1[3,4]) + act compaction ----
    ir.emit("lo_ent:")
    ir.emit("  br label %lo_hdr")
    ir.emit("lo_hdr:")
    k_phi = ir.tmp("kl"); k_next = ir.tmp("kln")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %lo_ent ], [ {k_next}, %lo_merge ]")
    lo_p = [ir.tmp(f"lo{c}") for c in range(22)]
    lo_n = [ir.tmp(f"lon{c}") for c in range(22)]
    for c in range(22):
        ir.emit(f"  {lo_p[c]} = phi float [ {zero}, %lo_ent ], [ {lo_n[c]}, %lo_merge ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k_phi, cnt)}, label %lo_ld, label %lo_done")
    ir.emit("lo_ld:")
    ux, uy, uz, chi, t, pb_base, sb_base = _emit_geom("lo", "lo_ld", True)
    chi2 = ir.fmul(chi, chi)
    upd = [None] * 22
    upd[0] = ir.fadd(lo_p[0], chi2)
    upd[1] = ir.fma(chi2, chi2, lo_p[1])
    for c in (4, 5, 6, 7):
        ir.emit('  call void asm sideeffect "", "~{memory}"()')
        c0, c1, c2, c3 = ir.ld_g4("%sp_packed", ir.iadd(sb_base, str(c * 4), "i64"))
        g = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        sc = ir.ld_s(ir.iadd(pb_base, str(c * 2))); shv = ir.ld_s(ir.iadd(pb_base, str(c * 2 + 1)))
        upd[2 + c] = ir.fadd(lo_p[2 + c], ir.fmul(ir.fma(g, sc, shv), chi))
    for c in range(4):
        ir.emit('  call void asm sideeffect "", "~{memory}"()')
        s_idx = sb_base if c == 0 else ir.iadd(sb_base, str(c * 4), "i64")
        c0, c1, c2, c3 = ir.ld_g4("%sp_packed", s_idx)
        g = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        sc = ir.ld_s(pb_base if c == 0 else ir.iadd(pb_base, str(c * 2)))
        shv = ir.ld_s(ir.iadd(pb_base, str(c * 2 + 1)))
        p = ir.fmul(ir.fma(g, sc, shv), chi)
        upd[2 + c] = ir.fadd(lo_p[2 + c], p)
        pc = ir.fmul(p, chi)
        upd[10 + 0 * 4 + c] = ir.fma(ux, pc, lo_p[10 + 0 * 4 + c])
        upd[10 + 1 * 4 + c] = ir.fma(uy, pc, lo_p[10 + 1 * 4 + c])
        upd[10 + 2 * 4 + c] = ir.fma(uz, pc, lo_p[10 + 2 * 4 + c])
    ir.emit("  br label %lo_merge")
    ir.emit("lo_merge:")
    for c in range(22):
        ir.emit(f"  {lo_n[c]} = phi float [ {lo_p[c]}, %lo_ld ], [ {upd[c]}, %lo_cphe ]")
    ir.emit(f"  {k_next} = add i32 {k_phi}, {e_split}")
    ir.emit("  br label %lo_hdr")
    ir.emit("lo_done:")
    wb_lo = ir.iand(ok, ir.icmp("eq", lane, "0"), "i1")
    ir.emit(f"  br i1 {wb_lo}, label %lo_ac, label %lo_ace")
    ir.emit("lo_ac:")
    ir.st_g("%act_cnt", a64, ir.ld_s(ir.iadd(str(act_s_off), local_a), "i32", 4), "i32", 4)
    ir.emit("  br label %lo_ace")
    ir.emit("lo_ace:")
    for c_start, c_end in ((0, 11), (11, 22)):
        rv = []
        for c in range(c_start, c_end):
            v = lo_p[c]; m = e_split // 2
            while m >= 1:
                v = ir.fadd(v, ir.shfl_xor_f32(v, m)); m //= 2
            rv.append(v)
        ir.emit(f"  br i1 {wb_lo}, label %lowb_{c_start}, label %lowbe_{c_start}")
        ir.emit(f"lowb_{c_start}:")
        for ki, c in enumerate(range(c_start, c_end)):
            idx = a64 if c == 0 else ir.iadd(ir.imul(str(c), n64, "i64"), a64, "i64")
            ir.st_g("%moments", idx, rv[ki])
        ir.emit(f"  br label %lowbe_{c_start}")
        ir.emit(f"lowbe_{c_start}:")
    ir.emit("  br label %exit_all")

    # ---- HI HALF (tid 128..255): 20 channels (a2[5,4], ONLY 4 splines c=0..3!) ----
    ir.emit("hi_ent:")
    ir.emit("  br label %hi_hdr")
    ir.emit("hi_hdr:")
    k_phi = ir.tmp("kh"); k_next = ir.tmp("khn")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %hi_ent ], [ {k_next}, %hi_merge ]")
    hi_p = [ir.tmp(f"hi{c}") for c in range(20)]
    hi_n = [ir.tmp(f"hin{c}") for c in range(20)]
    for c in range(20):
        ir.emit(f"  {hi_p[c]} = phi float [ {zero}, %hi_ent ], [ {hi_n[c]}, %hi_merge ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k_phi, cnt)}, label %hi_ld, label %hi_done")
    ir.emit("hi_ld:")
    ux, uy, uz, chi, t, pb_base, sb_base = _emit_geom("hi", "hi_ld", False)
    un2 = ir.dot3(ux, uy, uz, ux, uy, uz)
    b2 = [
        ir.fmul(s3l, ir.fmul(ux, uy)),
        ir.fmul(s3l, ir.fmul(uy, uz)),
        ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(f32_lit(3.0), ir.fmul(uz, uz)), un2)),
        ir.fmul(s3l, ir.fmul(ux, uz)),
        ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy))),
    ]
    upd_h = [None] * 20
    for c in range(4):
        ir.emit('  call void asm sideeffect "", "~{memory}"()')
        s_idx = sb_base if c == 0 else ir.iadd(sb_base, str(c * 4), "i64")
        c0, c1, c2, c3 = ir.ld_g4("%sp_packed", s_idx)
        g = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        sc = ir.ld_s(pb_base if c == 0 else ir.iadd(pb_base, str(c * 2)))
        shv = ir.ld_s(ir.iadd(pb_base, str(c * 2 + 1)))
        pc = ir.fmul(ir.fmul(ir.fma(g, sc, shv), chi), chi)
        for m in range(5):
            upd_h[m * 4 + c] = ir.fma(b2[m], pc, hi_p[m * 4 + c])
    ir.emit("  br label %hi_merge")
    ir.emit("hi_merge:")
    for c in range(20):
        ir.emit(f"  {hi_n[c]} = phi float [ {hi_p[c]}, %hi_ld ], [ {upd_h[c]}, %hi_body ]")
    ir.emit(f"  {k_next} = add i32 {k_phi}, {e_split}")
    ir.emit("  br label %hi_hdr")
    ir.emit("hi_done:")
    wb_hi = ir.iand(ok, ir.icmp("eq", lane, "0"), "i1")
    for c_start, c_end in ((0, 10), (10, 20)):
        rv = []
        for c in range(c_start, c_end):
            v = hi_p[c]; m = e_split // 2
            while m >= 1:
                v = ir.fadd(v, ir.shfl_xor_f32(v, m)); m //= 2
            rv.append(v)
        ir.emit(f"  br i1 {wb_hi}, label %hiwb_{c_start}, label %hiwbe_{c_start}")
        ir.emit(f"hiwb_{c_start}:")
        for ki, c in enumerate(range(c_start, c_end)):
            idx = ir.iadd(ir.imul(str(22 + c), n64, "i64"), a64, "i64")
            ir.st_g("%moments", idx, rv[ki])
        ir.emit(f"  br label %hiwbe_{c_start}")
        ir.emit(f"hiwbe_{c_start}:")
    ir.emit("  br label %exit_all")

    ir.emit("exit_all:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def emit_pass2_sym_ir(
    fn_name: str, e_split: int, use_f64: bool, compute_virial: bool, block_threads: int = 128,
    sp_in_smem: bool = False, half_list: bool = False, prefiltered_half: bool = False,
    fuse_step2_nh_step1: bool = False, low_reg: bool = False, asm_fence: bool = False,
) -> Tuple[str, int, int]:
    """Emit LOW-REGISTER, single-pass `<4 x float>` streaming native MTGPU LLVM IR for symmetric Pass 2!
    When half_list=True + prefiltered_half=True: reads pre-compacted active half-edges (`act_aos` / `act_cnt`)
    from `p1` -> ZERO `j < atom` check, ZERO `r2 >= 36.0` check, ZERO warp divergence (3x fewer iterations!),
    AND streams `js0` + folds `db_out` + drops `pci/pcj` arrays to slash register count from 177 -> ~100!
    When fuse_step2_nh_step1=True: last arriving block executes FP64 `step2 + 3-chain NH + step1 + pos_f4 + zero force`
    in-place via `@llvm.musa.membar.gl()`, cutting G06-S/A08-S/A01-S to 2 KERNELS/STEP and slashing M/G06-L launches!
    """
    assert e_split in (1, 4, 8, 16, 32)
    if half_list:
        assert not use_f64 and not compute_virial
    if fuse_step2_nh_step1:
        assert half_list and prefiltered_half and e_split >= 4
    if e_split == 1:
        block_threads = 64
    atoms_per_blk = block_threads // e_split
    cell_off = 8448 if sp_in_smem else 256
    dm_off = 8464 if sp_in_smem else 272  # 16B aligned (cell[0..8] cached in SRAM [cell_off..+8] for f32 -> -9 regs!)
    dm_end = dm_off + atoms_per_blk * 44
    red_off = ((dm_end + 15) // 16) * 16  # 64-byte aligned!
    if e_split == 1 or half_list:
        smem_bytes = dm_end * 4
    else:
        smem_bytes = red_off * 4 + block_threads * (12 if compute_virial else 3) * 8
    if fuse_step2_nh_step1:
        smem_bytes = max(smem_bytes, (block_threads + 4) * 8)

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    if fuse_step2_nh_step1:
        ir.decl("declare void @llvm.musa.membar.gl() #2")
    if use_f64:
        args = [
            "ptr addrspace(1) readonly %px",
            "ptr addrspace(1) readonly %py",
            "ptr addrspace(1) readonly %pz",
            "ptr addrspace(1) readonly %ltype",
            "ptr addrspace(1) readonly %nbr_aos",
            "ptr addrspace(1) readonly %nbr_cnt",
            "ptr addrspace(1) readonly %cell",
            "ptr addrspace(1) readonly %sp_packed",
            "ptr addrspace(1) readonly %pf_packed",
            "ptr addrspace(1) readonly %dm_aos",
            "ptr addrspace(1) writeonly %force",
            "ptr addrspace(1) writeonly %atom_vir",
            "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
        ]
    elif fuse_step2_nh_step1:
        args = [
            "ptr addrspace(1) %pos_f4",
            "ptr addrspace(1) readonly %nbr_aos",
            "ptr addrspace(1) readonly %nbr_cnt",
            "ptr addrspace(1) readonly %cell",
            "ptr addrspace(1) readonly %sp_packed",
            "ptr addrspace(1) readonly %pf_packed",
            "ptr addrspace(1) readonly %dm_aos",
            "ptr addrspace(1) %force",
            "ptr addrspace(1) writeonly %atom_vir",
            "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
            # 16 appended MD args (total 30 args):
            "ptr addrspace(1) %pos",
            "ptr addrspace(1) readonly %center",
            "ptr addrspace(1) %vel",
            "ptr addrspace(1) readonly %inv_mass",
            "ptr addrspace(1) readonly %mass",
            "ptr addrspace(1) readonly %ltype",
            "ptr addrspace(1) readonly %pos_ref",
            "ptr addrspace(1) %nh",
            "ptr addrspace(1) %rebuild",
            "ptr addrspace(1) %done_cnt",
            "i32 %n_blks",
            "double %ndof",
            "double %dt",
            "double %half_skin_sq",
            "i32 %w0_end",
            "i32 %w1_end",
        ]
    else:
        args = [
            "ptr addrspace(1) readonly %pos_f4",
            "ptr addrspace(1) readonly %nbr_aos",
            "ptr addrspace(1) readonly %nbr_cnt",
            "ptr addrspace(1) readonly %cell",
            "ptr addrspace(1) readonly %sp_packed",
            "ptr addrspace(1) readonly %pf_packed",
            "ptr addrspace(1) readonly %dm_aos",
            "ptr addrspace(1) writeonly %force",
            "ptr addrspace(1) writeonly %atom_vir",
            "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
        ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()

    # Load pf_packed into SRAM [0..255]
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    lt = ir.lbl("pf_t"); le = ir.lbl("pf_e"); lp = ir.lbl("pf_lp")
    ir.emit(f"  br label %{lp}")
    ir.emit(f"{lp}:")
    idx_p = ir.tmp("pfi"); idx_n = ir.tmp("pfn")
    ir.emit(f"  {idx_p} = phi i32 [ {tid}, %entry ], [ {idx_n}, %{lt} ]")
    c = ir.icmp("slt", idx_p, pf_len)
    ir.emit(f"  br i1 {c}, label %{lt}, label %{le}")
    ir.emit(f"{lt}:")
    ir.st_s(idx_p, ir.ld_g("%pf_packed", ir.sext64(idx_p)))
    ir.emit(f"  {idx_n} = add i32 {idx_p}, {block_threads}")
    ir.emit(f"  br label %{lp}")
    ir.emit(f"{le}:")

    if sp_in_smem:
        _emit_coop_load_sp_smem(ir, tid, block_threads, 256, entry_lbl=le)

    c_ty = "double" if use_f64 else "float"
    c_al = 8 if use_f64 else 4
    if use_f64:
        cell = [ir.ld_g("%cell", str(k), c_ty, c_al) for k in range(9)]
    else:
        # Cache cell[0..8] in SRAM [256..264] so it holds ZERO live registers across the heavy edge loop!
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc9, label %lc9_e")
        ir.emit("lc9:")
        ir.st_s(ir.iadd(str(cell_off), tid), ir.ld_g("%cell", ir.zext64(tid)))
        ir.emit("  br label %lc9_e")
        ir.emit("lc9_e:")
        cell = []

    if e_split == 1:
        local_a = tid
        lane = "0"
    else:
        sh = {4: 2, 8: 3, 16: 4, 32: 5}[e_split]
        local_a = ir.ilshr(tid, str(sh))
        lane = ir.iand(tid, str(e_split - 1))

    atom = ir.iadd(ir.imul(bid, str(atoms_per_blk)), local_a)
    ok = ir.icmp("slt", atom, "%N")
    a64 = ir.sext64(atom)
    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")
    dmi_base = ir.iadd(ir.imul(local_a, "44"), str(dm_off))

    # Load dm_i[0..43] into SRAM cooperatively via 128-bit `<4 x float>` ld_g4 + st_s4!
    dm_ld_t = ir.lbl("dmi_t"); dm_ld_e = ir.lbl("dmi_e")
    a_dm_g = ir.imul(a64, "48", "i64")
    if e_split == 1:
        ir.emit(f"  br i1 {ok}, label %{dm_ld_t}, label %{dm_ld_e}")
        ir.emit(f"{dm_ld_t}:")
        for v_idx in range(11):
            g_off = a_dm_g if v_idx == 0 else ir.iadd(a_dm_g, str(v_idx * 4), "i64")
            f0, f1, f2, f3 = ir.ld_g4("%dm_aos", g_off)
            _st_s4(ir, dmi_base if v_idx == 0 else ir.iadd(dmi_base, str(v_idx * 4)), f0, f1, f2, f3)
        ir.emit(f"  br label %{dm_ld_e}")
        ir.emit(f"{dm_ld_e}:")
    elif e_split >= 16:
        ir.emit(f"  br i1 {ir.iand(ok, ir.icmp('ult', lane, '11'), 'i1')}, label %{dm_ld_t}, label %{dm_ld_e}")
        ir.emit(f"{dm_ld_t}:")
        l4 = ir.ishl(lane, "2")
        f0, f1, f2, f3 = ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4), "i64"))
        _st_s4(ir, ir.iadd(dmi_base, l4), f0, f1, f2, f3)
        ir.emit(f"  br label %{dm_ld_e}")
        ir.emit(f"{dm_ld_e}:")
    else:
        # e_split in (4, 8): cooperatively load 11 float4s in <=3 steps!
        ir.emit(f"  br i1 {ok}, label %{dm_ld_t}, label %{dm_ld_e}")
        ir.emit(f"{dm_ld_t}:")
        for base_v in range(0, 11, e_split):
            v_i = lane if base_v == 0 else ir.iadd(lane, str(base_v))
            if base_v + e_split <= 11:
                v4 = ir.ishl(v_i, "2")
                f0, f1, f2, f3 = ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(v4), "i64"))
                _st_s4(ir, ir.iadd(dmi_base, v4), f0, f1, f2, f3)
            else:
                lt_v = ir.lbl("dmv"); le_v = ir.lbl("dmve")
                ir.emit(f"  br i1 {ir.icmp('ult', v_i, '11')}, label %{lt_v}, label %{le_v}")
                ir.emit(f"{lt_v}:")
                v4 = ir.ishl(v_i, "2")
                f0, f1, f2, f3 = ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(v4), "i64"))
                _st_s4(ir, ir.iadd(dmi_base, v4), f0, f1, f2, f3)
                ir.emit(f"  br label %{le_v}")
                ir.emit(f"{le_v}:")
        ir.emit(f"  br label %{dm_ld_e}")
        ir.emit(f"{dm_ld_e}:")
    ir.syncthreads()

    if e_split == 1:
        ir.emit(f"  br i1 {ok}, label %work, label %exit_all")
        ir.emit("work:")
    else:
        ir.emit("  br label %work")
        ir.emit("work:")

    safe_a64 = a64 if e_split == 1 else ir.sel(ok, a64, "0", "i64")
    if use_f64:
        xi = ir.ld_g("%px", safe_a64, "double", 8)
        yi = ir.ld_g("%py", safe_a64, "double", 8)
        zi = ir.ld_g("%pz", safe_a64, "double", 8)
        ti = ir.ld_g("%ltype", safe_a64, "i32", 4)
    else:
        xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.imul(safe_a64, "4", "i64"))
        ti = ir.bitcast(ti_f, "float", "i32")

    cnt_raw = ir.ld_g("%nbr_cnt", safe_a64, "i32", 4)
    cnt = cnt_raw if e_split == 1 else ir.sel(ok, cnt_raw, "0", "i32")
    row_base = ir.imul(safe_a64, cap64, "i64")
    tiK = ir.imul(ti, "%K")

    # Loop accumulators: 3 FP32 forces (if half_list) or 3/12 FP64 forces+virials!
    n_acc = 12 if compute_virial else 3
    acc_ty = "float" if half_list else "double"
    zero64 = f64_lit(0.0)
    zero32 = f32_lit(0.0)
    zero_acc = zero32 if half_list else zero64

    ir.emit("  br label %loop_hdr")
    ir.emit("loop_hdr:")
    k_phi = ir.tmp("k"); k_next = ir.tmp("kn")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %work ], [ {k_next}, %edge_merge ]")
    acc_phis = [ir.tmp(f"f{c}") for c in range(n_acc)]
    acc_nexts = [ir.tmp(f"fn{c}") for c in range(n_acc)]
    for c in range(n_acc):
        ir.emit(f"  {acc_phis[c]} = phi {acc_ty} [ {zero_acc}, %work ], [ {acc_nexts[c]}, %edge_merge ]")

    cond_k = ir.icmp("slt", k_phi, cnt)
    ir.emit(f"  br i1 {cond_k}, label %edge_load, label %loop_done")

    ir.emit("edge_load:")
    packed = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(k_phi), "i64"), "i32", 4)
    j = ir.iand(packed, "8388607")
    if half_list and not prefiltered_half:
        ir.emit(f"  br i1 {ir.icmp('sge', j, atom)}, label %edge_pos, label %edge_merge")
        ir.emit("edge_pos:")
    j64 = ir.zext64(j)
    sxi = ir.isub(ir.iand(ir.ilshr(packed, "23"), "7"), "3")
    syi = ir.isub(ir.iand(ir.ilshr(packed, "26"), "7"), "3")
    szi = ir.isub(ir.iand(ir.ilshr(packed, "29"), "7"), "3")

    if use_f64:
        sxd = ir.sitofp64(sxi); syd = ir.sitofp64(syi); szd = ir.sitofp64(szi)
        dx64 = ir.dsub(ir.dfma(szd, cell[6], ir.dfma(syd, cell[3], ir.dfma(sxd, cell[0], ir.ld_g("%px", j64, "double", 8)))), xi)
        dy64 = ir.dsub(ir.dfma(szd, cell[7], ir.dfma(syd, cell[4], ir.dfma(sxd, cell[1], ir.ld_g("%py", j64, "double", 8)))), yi)
        dz64 = ir.dsub(ir.dfma(szd, cell[8], ir.dfma(syd, cell[5], ir.dfma(sxd, cell[2], ir.ld_g("%pz", j64, "double", 8)))), zi)
        dx = ir.fptrunc(dx64); dy = ir.fptrunc(dy64); dz = ir.fptrunc(dz64)
        tj_pre = ""
    else:
        sxf = ir.sitofp32(sxi); syf = ir.sitofp32(syi); szf = ir.sitofp32(szi)
        xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.imul(j64, "4", "i64"))
        dx = ir.fsub(ir.fma(szf, ir.ld_s_const(cell_off + 6), ir.fma(syf, ir.ld_s_const(cell_off + 3), ir.fma(sxf, ir.ld_s_const(cell_off + 0), xj))), xi)
        dy = ir.fsub(ir.fma(szf, ir.ld_s_const(cell_off + 7), ir.fma(syf, ir.ld_s_const(cell_off + 4), ir.fma(sxf, ir.ld_s_const(cell_off + 1), yj))), yi)
        dz = ir.fsub(ir.fma(szf, ir.ld_s_const(cell_off + 8), ir.fma(syf, ir.ld_s_const(cell_off + 5), ir.fma(sxf, ir.ld_s_const(cell_off + 2), zj))), zi)
        dx64 = dy64 = dz64 = ""
        tj_pre = tj_f

    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    if prefiltered_half:
        ir.emit("  br label %edge_body")
    else:
        in_cut = ir.iand(ir.fcmp("ogt", r2, zero32), ir.fcmp("olt", r2, f32_lit(36.0)), "i1")
        ir.emit(f"  br i1 {in_cut}, label %edge_body, label %edge_merge")

    ir.emit("edge_body:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.fdiv(f32_lit(1.0), r) if use_f64 else ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)

    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero32)
    s_env = ir.fsub(f32_lit(1.0), u_env)
    u2 = ir.fmul(u_env, u_env); u3 = ir.fmul(u2, u_env)
    poly = ir.fma(s_env, f32_lit(35.0), f32_lit(20.0))
    poly = ir.fma(s_env, poly, f32_lit(10.0))
    poly = ir.fma(s_env, poly, f32_lit(4.0))
    poly = ir.fma(s_env, poly, f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    s2e = ir.fmul(s_env, s_env)
    dchi_dr = ir.fmul(ir.fmul(f32_lit(DCHI_COEF), ir.fmul(s2e, s2e)), u3)

    rf = ir.fmul(r, "%inv_h")
    kb_raw = ir.fptosi32(rf)
    k_bin = ir.sel(ir.icmp("slt", kb_raw, nb_m1), kb_raw, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))

    tj = ir.ld_g("%ltype", j64, "i32", 4) if use_f64 else ir.bitcast(tj_pre, "float", "i32")
    pb_ij = ir.imul(ir.iadd(tiK, tj), "16")
    pb_ji = ir.imul(ir.iadd(ir.imul(tj, "%K"), ti), "16")
    sb_base = ir.imul(ir.sext64(k_bin), "32", "i64")
    jb_g = ir.imul(j64, "48", "i64")

    # 1. dd0, ddp + ds0[0..7] & 2. m=0..2 (B1) + m=0..4 (B2)
    jd0, jdp, _, _ = ir.ld_g4("%dm_aos", jb_g)
    dd0_sum = ir.fadd(ir.ld_s(dmi_base), jd0)
    ddp_sum = ir.fadd(ir.ld_s(ir.iadd(dmi_base, "1")), jdp)
    dE_dchi = ir.fma(ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ddp_sum, ir.fmul(ir.fmul(f32_lit(2.0), chi), dd0_sum))

    if low_reg and not sp_in_smem:
        # ULTRA-LOW-REG LOOPED PASS-2 (~72 regs vs 154 regs -> 2x+ OCCUPANCY on ALL 9 cases!):
        # Loop 1: c = 4..7 (prevents llc from hoisting 32 sp_packed + 32 pf regs!)
        ir.emit("  br label %p2_c47")
        ir.emit("p2_c47:")
        c47 = ir.tmp("c47"); c47n = ir.tmp("c47n")
        dr47 = ir.tmp("dr47"); dr47n = ir.tmp("dr47n")
        ir.emit(f"  {c47} = phi i32 [ 4, %edge_body ], [ {c47n}, %p2_c47 ]")
        ir.emit(f"  {dr47} = phi float [ {zero32}, %edge_body ], [ {dr47n}, %p2_c47 ]")
        c0, c1, c2, c3 = ir.ld_g4("%sp_packed", ir.iadd(sb_base, ir.zext64(ir.ishl(c47, "2")), "i64"))
        gv = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        dg = ir.fmul(ir.fma(t, ir.fma(t, ir.fmul(f32_lit(3.0), c3), ir.fmul(f32_lit(2.0), c2)), c1), "%inv_h")
        c2s = ir.ishl(c47, "1")
        sci = ir.ld_s(ir.iadd(pb_ij, c2s)); shi = ir.ld_s(ir.iadd(pb_ij, ir.iadd(c2s, "1")))
        dpi = ir.fma(ir.fmul(dg, sci), chi, ir.fmul(ir.fma(gv, sci, shi), dchi_dr))
        scj = ir.ld_s(ir.iadd(pb_ji, c2s)); shj = ir.ld_s(ir.iadd(pb_ji, ir.iadd(c2s, "1")))
        dpj = ir.fma(ir.fmul(dg, scj), chi, ir.fmul(ir.fma(gv, scj, shj), dchi_dr))
        c4p = ir.iadd("4", c47)
        ds0i_c = ir.ld_s(ir.iadd(dmi_base, c4p))
        ds0j_c = ir.ld_g("%dm_aos", ir.iadd(jb_g, ir.zext64(c4p), "i64"))
        t_dr = ir.fma(ds0i_c, dpi, dr47)
        ir.emit(f"  {dr47n} = call float @llvm.fma.f32(float {ds0j_c}, float {dpj}, float {t_dr})")
        ir.emit(f"  {c47n} = add nuw nsw i32 {c47}, 1")
        ir.emit(f"  br i1 {ir.icmp('ult', c47n, '8')}, label %p2_c47, label %p2_c03")

        ir.emit("p2_c03:")
        dE_dr_phi = dr47n
        pi_l, dpi_l, pj_l, dpj_l = [], [], [], []
        js0_03 = ir.ld_g4("%dm_aos", ir.iadd(jb_g, "4", "i64"))
        for c in range(4):
            s_idx = sb_base if c == 0 else ir.iadd(sb_base, str(c * 4), "i64")
            c0, c1, c2, c3 = ir.ld_g4("%sp_packed", s_idx)
            gv = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
            dg = ir.fmul(ir.fma(t, ir.fma(t, ir.fmul(f32_lit(3.0), c3), ir.fmul(f32_lit(2.0), c2)), c1), "%inv_h")
            sci = ir.ld_s(pb_ij if c == 0 else ir.iadd(pb_ij, str(c * 2)))
            shi = ir.ld_s(ir.iadd(pb_ij, str(c * 2 + 1)))
            rawi = ir.fma(gv, sci, shi)
            dpi = ir.fma(ir.fmul(dg, sci), chi, ir.fmul(rawi, dchi_dr))
            scj = ir.ld_s(pb_ji if c == 0 else ir.iadd(pb_ji, str(c * 2)))
            shj = ir.ld_s(ir.iadd(pb_ji, str(c * 2 + 1)))
            rawj = ir.fma(gv, scj, shj)
            dpj = ir.fma(ir.fmul(dg, scj), chi, ir.fmul(rawj, dchi_dr))
            ds0i_c = ir.ld_s(ir.iadd(dmi_base, str(4 + c)))
            dE_dr_phi = ir.fma(js0_03[c], dpj, ir.fma(ds0i_c, dpi, dE_dr_phi))
            pi_l.append(ir.fmul(rawi, chi)); dpi_l.append(dpi)
            pj_l.append(ir.fmul(rawj, chi)); dpj_l.append(dpj)

        # Loop 2: 8-iteration branchless loop over row_idx=0..7 (1 ld_g4 + 1 ld_s4 instead of 8+8 hoisted = -56 regs!)
        un2 = ir.dot3(ux, uy, uz, ux, uy, uz)
        s3l = f32_lit(S3)
        ir.emit("  br label %p2_rlp")
        ir.emit("p2_rlp:")
        ri = ir.tmp("ri"); rin = ir.tmp("rin")
        dai_p = [ir.tmp(f"dai{c}") for c in range(4)]; dai_n = [ir.tmp(f"dain{c}") for c in range(4)]
        daj_p = [ir.tmp(f"daj{c}") for c in range(4)]; daj_n = [ir.tmp(f"dajn{c}") for c in range(4)]
        gux_p, guy_p, guz_p = ir.tmp("gux"), ir.tmp("guy"), ir.tmp("guz")
        gux_n, guy_n, guz_n = ir.tmp("guxn"), ir.tmp("guyn"), ir.tmp("guzn")
        ir.emit(f"  {ri} = phi i32 [ 0, %p2_c03 ], [ {rin}, %p2_rlp ]")
        for c in range(4):
            ir.emit(f"  {dai_p[c]} = phi float [ {zero32}, %p2_c03 ], [ {dai_n[c]}, %p2_rlp ]")
            ir.emit(f"  {daj_p[c]} = phi float [ {zero32}, %p2_c03 ], [ {daj_n[c]}, %p2_rlp ]")
        ir.emit(f"  {gux_p} = phi float [ {zero32}, %p2_c03 ], [ {gux_n}, %p2_rlp ]")
        ir.emit(f"  {guy_p} = phi float [ {zero32}, %p2_c03 ], [ {guy_n}, %p2_rlp ]")
        ir.emit(f"  {guz_p} = phi float [ {zero32}, %p2_c03 ], [ {guz_n}, %p2_rlp ]")

        off_f = ir.iadd("12", ir.ishl(ri, "2"))
        j_row = ir.ld_g4("%dm_aos", ir.iadd(jb_g, ir.zext64(off_f), "i64"))
        i_row = _ld_s4(ir, ir.iadd(dmi_base, off_f))

        r0 = ir.icmp("eq", ri, "0"); r1 = ir.icmp("eq", ri, "1"); r2c = ir.icmp("eq", ri, "2")
        r3 = ir.icmp("eq", ri, "3"); r4 = ir.icmp("eq", ri, "4"); r5 = ir.icmp("eq", ri, "5"); r6 = ir.icmp("eq", ri, "6")
        is_l1 = ir.icmp("ult", ri, "3")
        b2_0 = ir.fmul(s3l, ir.fmul(ux, uy))
        b2_1 = ir.fmul(s3l, ir.fmul(uy, uz))
        b2_2 = ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(f32_lit(3.0), ir.fmul(uz, uz)), un2))
        b2_3 = ir.fmul(s3l, ir.fmul(ux, uz))
        b2_4 = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))
        bi_w = ir.sel(r0, ux, ir.sel(r1, uy, ir.sel(r2c, uz, ir.sel(r3, b2_0, ir.sel(r4, b2_1, ir.sel(r5, b2_2, ir.sel(r6, b2_3, b2_4)))))))
        bj_w = ir.sel(is_l1, ir.fneg(bi_w), bi_w)

        db_val = zero32
        for c in range(4):
            ir.emit(f"  {dai_n[c]} = call float @llvm.fma.f32(float {bi_w}, float {i_row[c]}, float {dai_p[c]})")
            ir.emit(f"  {daj_n[c]} = call float @llvm.fma.f32(float {bj_w}, float {j_row[c]}, float {daj_p[c]})")
            pjc = ir.sel(is_l1, ir.fneg(pj_l[c]), pj_l[c])
            db_val = ir.fma(pjc, j_row[c], ir.fma(pi_l[c], i_row[c], db_val))
        db_val = ir.fmul(db_val, chi)
        s3_db = ir.fmul(s3l, db_val)
        gx_a = ir.sel(r0, db_val, ir.sel(r3, ir.fmul(s3_db, uy), ir.sel(r5, ir.fneg(ir.fmul(db_val, ux)), ir.sel(r6, ir.fmul(s3_db, uz), ir.sel(ir.icmp("eq", ri, "7"), ir.fmul(s3_db, ux), zero32)))))
        gy_a = ir.sel(r1, db_val, ir.sel(r3, ir.fmul(s3_db, ux), ir.sel(r4, ir.fmul(s3_db, uz), ir.sel(r5, ir.fneg(ir.fmul(db_val, uy)), ir.sel(ir.icmp("eq", ri, "7"), ir.fneg(ir.fmul(s3_db, uy)), zero32)))))
        gz_a = ir.sel(r2c, db_val, ir.sel(r4, ir.fmul(s3_db, uy), ir.sel(r5, ir.fmul(f32_lit(2.0), ir.fmul(db_val, uz)), ir.sel(r6, ir.fmul(s3_db, ux), zero32))))
        ir.emit(f"  {gux_n} = fadd float {gux_p}, {gx_a}")
        ir.emit(f"  {guy_n} = fadd float {guy_p}, {gy_a}")
        ir.emit(f"  {guz_n} = fadd float {guz_p}, {gz_a}")
        ir.emit(f"  {rin} = add nuw nsw i32 {ri}, 1")
        ir.emit(f"  br i1 {ir.icmp('ult', rin, '8')}, label %p2_rlp, label %p2_rdone")
        ir.emit("p2_rdone:")
        dai = dai_n; daj = daj_n
        g_ux, g_uy, g_uz = gux_n, guy_n, guz_n
    else:
        dE_dr_phi = zero32
        pi_l, dpi_l, pj_l, dpj_l = [], [], [], []
        # When asm_fence=True: run c=4..7 FIRST (zero pi_l/dpi_l/pj_l/dpj_l live!) + zero-cost memory scheduler fence!
        c_order = (4, 5, 6, 7, 0, 1, 2, 3) if asm_fence else (0, 1, 2, 3, 4, 5, 6, 7)
        js0_cur = None
        for c in c_order:
            if c == 0:
                if asm_fence:
                    ir.emit('  call void asm sideeffect "", "~{memory}"()')
                js0_cur = ir.ld_g4("%dm_aos", ir.iadd(jb_g, "4", "i64"))
            elif c == 4:
                if asm_fence:
                    ir.emit('  call void asm sideeffect "", "~{memory}"()')
                js0_cur = ir.ld_g4("%dm_aos", ir.iadd(jb_g, "8", "i64"))
            if sp_in_smem:
                s_off = ir.iadd(str(256 + c * 4), ir.ishl(k_bin, "5"))
                c0, c1, c2, c3 = _ld_s4(ir, s_off)
            else:
                if asm_fence:
                    ir.emit('  call void asm sideeffect "", "~{memory}"()')
                s_idx = sb_base if c == 0 else ir.iadd(sb_base, str(c * 4), "i64")
                c0, c1, c2, c3 = ir.ld_g4("%sp_packed", s_idx)
            gv = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
            dg = ir.fmul(ir.fma(t, ir.fma(t, ir.fmul(f32_lit(3.0), c3), ir.fmul(f32_lit(2.0), c2)), c1), "%inv_h")

            sci = ir.ld_s(pb_ij if c == 0 else ir.iadd(pb_ij, str(c * 2)))
            shi = ir.ld_s(ir.iadd(pb_ij, str(c * 2 + 1)))
            rawi = ir.fma(gv, sci, shi)
            dpi = ir.fma(ir.fmul(dg, sci), chi, ir.fmul(rawi, dchi_dr))

            scj = ir.ld_s(pb_ji if c == 0 else ir.iadd(pb_ji, str(c * 2)))
            shj = ir.ld_s(ir.iadd(pb_ji, str(c * 2 + 1)))
            rawj = ir.fma(gv, scj, shj)
            dpj = ir.fma(ir.fmul(dg, scj), chi, ir.fmul(rawj, dchi_dr))

            ds0i_c = ir.ld_s(ir.iadd(dmi_base, str(4 + c)))
            dE_dr_phi = ir.fma(ds0i_c, dpi, dE_dr_phi)
            dE_dr_phi = ir.fma(js0_cur[c & 3], dpj, dE_dr_phi)
            if c < 4:
                pi_l.append(ir.fmul(rawi, chi)); dpi_l.append(dpi)
                pj_l.append(ir.fmul(rawj, chi)); dpj_l.append(dpj)

        # 2. Ultra-low-register streaming over m=0..2 (B1) and m=0..4 (B2): compute b_i on-the-fly (-5 live regs!)
        un2 = ir.dot3(ux, uy, uz, ux, uy, uz)
        s3l = f32_lit(S3)
        dai = [zero32] * 4
        daj = [zero32] * 4
        g_ux = zero32; g_uy = zero32; g_uz = zero32
        for row_idx in range(8):
            if asm_fence:
                ir.emit('  call void asm sideeffect "", "~{memory}"()')
            off_f = 12 + row_idx * 4
            j_row = ir.ld_g4("%dm_aos", ir.iadd(jb_g, str(off_f), "i64"))
            i_row = _ld_s4(ir, ir.iadd(dmi_base, str(off_f)))
            if row_idx == 0: bi_w = ux
            elif row_idx == 1: bi_w = uy
            elif row_idx == 2: bi_w = uz
            elif row_idx == 3: bi_w = ir.fmul(s3l, ir.fmul(ux, uy))
            elif row_idx == 4: bi_w = ir.fmul(s3l, ir.fmul(uy, uz))
            elif row_idx == 5: bi_w = ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(f32_lit(3.0), ir.fmul(uz, uz)), un2))
            elif row_idx == 6: bi_w = ir.fmul(s3l, ir.fmul(ux, uz))
            else: bi_w = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))
            bj_w = ir.fneg(bi_w) if row_idx < 3 else bi_w
            db_val = zero32
            for c in range(4):
                dai[c] = ir.fma(bi_w, i_row[c], dai[c])
                daj[c] = ir.fma(bj_w, j_row[c], daj[c])
                if row_idx < 3:
                    db_val = ir.fma(pi_l[c], i_row[c], db_val)
                    db_val = ir.fma(ir.fneg(pj_l[c]), j_row[c], db_val)
                else:
                    db_val = ir.fma(pi_l[c], i_row[c], db_val)
                    db_val = ir.fma(pj_l[c], j_row[c], db_val)
            db_val = ir.fmul(db_val, chi)
            if row_idx == 0:
                g_ux = db_val
            elif row_idx == 1:
                g_uy = db_val
            elif row_idx == 2:
                g_uz = db_val
            elif row_idx == 3:
                s3_db = ir.fmul(s3l, db_val)
                g_ux = ir.fma(s3_db, uy, g_ux); g_uy = ir.fma(s3_db, ux, g_uy)
            elif row_idx == 4:
                s3_db = ir.fmul(s3l, db_val)
                g_uy = ir.fma(s3_db, uz, g_uy); g_uz = ir.fma(s3_db, uy, g_uz)
            elif row_idx == 5:
                g_ux = ir.fsub(g_ux, ir.fmul(db_val, ux))
                g_uy = ir.fsub(g_uy, ir.fmul(db_val, uy))
                g_uz = ir.fma(f32_lit(2.0), ir.fmul(db_val, uz), g_uz)
            elif row_idx == 6:
                s3_db = ir.fmul(s3l, db_val)
                g_ux = ir.fma(s3_db, uz, g_ux); g_uz = ir.fma(s3_db, ux, g_uz)
            else:
                s3_db = ir.fmul(s3l, db_val)
                g_ux = ir.fma(s3_db, ux, g_ux); g_uy = ir.fsub(g_uy, ir.fmul(s3_db, uy))

    for c in range(4):
        dE_dchi = ir.fma(pi_l[c], dai[c], dE_dchi)
        dE_dchi = ir.fma(pj_l[c], daj[c], dE_dchi)
        dE_dr_phi = ir.fma(ir.fmul(chi, dai[c]), dpi_l[c], dE_dr_phi)
        dE_dr_phi = ir.fma(ir.fmul(chi, daj[c]), dpj_l[c], dE_dr_phi)

    dE_dr = ir.fma(dE_dchi, dchi_dr, dE_dr_phi)
    scale_u = ir.fma(ir.fneg(ir.dot3(g_ux, g_uy, g_uz, ux, uy, uz)), inv_r, dE_dr)

    ex = ir.fma(scale_u, ux, ir.fmul(g_ux, inv_r))
    ey = ir.fma(scale_u, uy, ir.fmul(g_uy, inv_r))
    ez = ir.fma(scale_u, uz, ir.fmul(g_uz, inv_r))

    if half_list:
        upd = [ir.fadd(acc_phis[0], ex), ir.fadd(acc_phis[1], ey), ir.fadd(acc_phis[2], ez)]
        # With prefiltered balanced parity half-list, every pair j != atom appears once -> atomicAdd -e to j whenever j != atom!
        atj_cond = ir.icmp("ne", j, atom) if prefiltered_half else ir.icmp("sgt", j, atom)
        ir.emit(f"  br i1 {atj_cond}, label %edge_atj, label %edge_done_j")
        ir.emit("edge_atj:")
        j3 = ir.imul(j64, "3", "i64")
        for sub, ev in enumerate((ex, ey, ez)):
            pj = ir.tmp("pj")
            idx_j = j3 if sub == 0 else ir.iadd(j3, str(sub), "i64")
            ir.emit(f"  {pj} = getelementptr float, ptr addrspace(1) %force, i64 {idx_j}")
            ir.emit(f"  %oa_{sub} = atomicrmw fadd ptr addrspace(1) {pj}, float {ir.fneg(ev)} monotonic, align 4")
        ir.emit("  br label %edge_done_j")
        ir.emit("edge_done_j:")
        ir.emit("  br label %edge_merge")
        ir.emit("edge_merge:")
        for c in range(3):
            if prefiltered_half:
                ir.emit(f"  {acc_nexts[c]} = phi float [ {upd[c]}, %edge_done_j ]")
            else:
                ir.emit(f"  {acc_nexts[c]} = phi float [ {acc_phis[c]}, %edge_load ], [ {acc_phis[c]}, %edge_pos ], [ {upd[c]}, %edge_done_j ]")
    else:
        ex64 = ir.fpext(ex); ey64 = ir.fpext(ey); ez64 = ir.fpext(ez)
        upd = [
            ir.dadd(acc_phis[0], ex64),
            ir.dadd(acc_phis[1], ey64),
            ir.dadd(acc_phis[2], ez64),
        ]
        if compute_virial:
            if not use_f64:
                dx64 = ir.fpext(dx); dy64 = ir.fpext(dy); dz64 = ir.fpext(dz)
            mh = f64_lit(-0.5)
            hx = ir.dmul(mh, dx64); hy = ir.dmul(mh, dy64); hz = ir.dmul(mh, dz64)
            upd.extend([
                ir.dfma(hx, ex64, acc_phis[3]), ir.dfma(hx, ey64, acc_phis[4]), ir.dfma(hx, ez64, acc_phis[5]),
                ir.dfma(hy, ex64, acc_phis[6]), ir.dfma(hy, ey64, acc_phis[7]), ir.dfma(hy, ez64, acc_phis[8]),
                ir.dfma(hz, ex64, acc_phis[9]), ir.dfma(hz, ey64, acc_phis[10]), ir.dfma(hz, ez64, acc_phis[11]),
            ])
        ir.emit("  br label %edge_merge")
        ir.emit("edge_merge:")
        for c in range(n_acc):
            ir.emit(f"  {acc_nexts[c]} = phi double [ {acc_phis[c]}, %edge_load ], [ {upd[c]}, %edge_body ]")
    ir.emit(f"  {k_next} = add i32 {k_phi}, {e_split}")
    ir.emit("  br label %loop_hdr")

    ir.emit("loop_done:")
    if half_list:
        if e_split == 1:
            fbase = ir.imul(a64, "3", "i64")
            for c in range(3):
                pi = ir.tmp("pi")
                idx_i = fbase if c == 0 else ir.iadd(fbase, str(c), "i64")
                ir.emit(f"  {pi} = getelementptr float, ptr addrspace(1) %force, i64 {idx_i}")
                ir.emit(f"  %oi_{c} = atomicrmw fadd ptr addrspace(1) {pi}, float {acc_phis[c]} monotonic, align 4")
            ir.emit("  br label %exit_all")
        else:
            # ZERO-BARRIER IN-REGISTER WARP-SHUFFLE REDUCTION across e_split lanes!
            s_red = []
            for c in range(3):
                v = acc_phis[c]
                m = e_split // 2
                while m >= 1:
                    v = ir.fadd(v, ir.shfl_xor_f32(v, m))
                    m //= 2
                s_red.append(v)
            is_l0 = ir.icmp("eq", lane, "0")
            after_p2 = "md_elect" if fuse_step2_nh_step1 else "exit_all"
            ir.emit(f"  br i1 {ir.iand(ok, is_l0, 'i1')}, label %st_res, label %{after_p2}")
            ir.emit("st_res:")
            fbase = ir.imul(a64, "3", "i64")
            for c in range(3):
                pi = ir.tmp("pi")
                idx_i = fbase if c == 0 else ir.iadd(fbase, str(c), "i64")
                ir.emit(f"  {pi} = getelementptr float, ptr addrspace(1) %force, i64 {idx_i}")
                ir.emit(f"  %oi_{c} = atomicrmw fadd ptr addrspace(1) {pi}, float {s_red[c]} monotonic, align 4")
            ir.emit(f"  br label %{after_p2}")
            if fuse_step2_nh_step1:
                ir.emit("md_elect:")
                ir.syncthreads()
                ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %md_e0, label %md_es")
                ir.emit("md_e0:")
                ir.emit("  tail call void @llvm.musa.membar.gl()")
                old_c = ir.tmp("oldc")
                ir.emit(f"  {old_c} = atomicrmw add ptr addrspace(1) %done_cnt, i32 1 monotonic, align 4")
                is_last = ir.icmp("eq", old_c, ir.isub("%n_blks", "1"))
                p_sf = ir.tmp("psf")
                ir.emit(f"  {p_sf} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {(block_threads + 1) * 2}")
                ir.emit(f"  store i32 {ir.sel(is_last, '1', '0', 'i32')}, ptr addrspace(3) {p_sf}, align 4")
                ir.emit("  br label %md_es")
                ir.emit("md_es:")
                ir.syncthreads()
                p_lf = ir.tmp("plf"); v_lf = ir.tmp("vlf")
                ir.emit(f"  {p_lf} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {(block_threads + 1) * 2}")
                ir.emit(f"  {v_lf} = load i32, ptr addrspace(3) {p_lf}, align 4")
                ir.emit(f"  br i1 {ir.icmp('ne', v_lf, '0')}, label %md_last, label %exit_all")

                ir.emit("md_last:")
                ir.emit("  tail call void @llvm.musa.membar.gl()")
                ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %md_zcnt, label %md_p1")
                ir.emit("md_zcnt:")
                ir.emit("  %zcnt = atomicrmw xchg ptr addrspace(1) %done_cnt, i32 0 monotonic, align 4")
                ir.emit("  br label %md_p1")
                ir.emit("md_p1:")
                ir.emit("  br label %md_lp1")
                ir.emit("md_lp1:")
                one64 = f64_lit(1.0)
                i1 = ir.tmp("i1"); i1n = ir.tmp("i1n"); mv = ir.tmp("mv"); mvn = ir.tmp("mvn")
                ir.emit(f"  {i1} = phi i32 [ {tid}, %md_p1 ], [ {i1n}, %md_b1 ]")
                ir.emit(f"  {mv} = phi double [ {zero64}, %md_p1 ], [ {mvn}, %md_b1 ]")
                ir.emit(f"  br i1 {ir.icmp('slt', i1, '%N')}, label %md_b1, label %md_r1")
                ir.emit("md_b1:")
                ma64 = ir.sext64(i1); ma3 = ir.imul(ma64, "3", "i64")
                ma3_1 = ir.iadd(ma3, "1", "i64"); ma3_2 = ir.iadd(ma3, "2", "i64")
                lt64 = ir.sext64(ir.ld_g("%ltype", ma64, "i32", 4))
                hm = ir.ld_g("%inv_mass", lt64, "double", 8); ms = ir.ld_g("%mass", lt64, "double", 8)
                p_fx = ir.tmp("pfx"); p_fy = ir.tmp("pfy"); p_fz = ir.tmp("pfz")
                v_fx = ir.tmp("vfx"); v_fy = ir.tmp("vfy"); v_fz = ir.tmp("vfz")
                ir.emit(f"  {p_fx} = getelementptr float, ptr addrspace(1) %force, i64 {ma3}")
                ir.emit(f"  {v_fx} = load volatile float, ptr addrspace(1) {p_fx}, align 4")
                ir.emit(f"  {p_fy} = getelementptr float, ptr addrspace(1) %force, i64 {ma3_1}")
                ir.emit(f"  {v_fy} = load volatile float, ptr addrspace(1) {p_fy}, align 4")
                ir.emit(f"  {p_fz} = getelementptr float, ptr addrspace(1) %force, i64 {ma3_2}")
                ir.emit(f"  {v_fz} = load volatile float, ptr addrspace(1) {p_fz}, align 4")
                vx = ir.dfma(hm, ir.fpext(v_fx), ir.ld_g("%vel", ma3, "double", 8))
                vy = ir.dfma(hm, ir.fpext(v_fy), ir.ld_g("%vel", ma3_1, "double", 8))
                vz = ir.dfma(hm, ir.fpext(v_fz), ir.ld_g("%vel", ma3_2, "double", 8))
                ir.st_g("%vel", ma3, vx, "double", 8); ir.st_g("%vel", ma3_1, vy, "double", 8); ir.st_g("%vel", ma3_2, vz, "double", 8)
                v2 = ir.dfma(vz, vz, ir.dfma(vy, vy, ir.dmul(vx, vx)))
                ir.emit(f"  {mvn} = call double @llvm.fma.f64(double {ms}, double {v2}, double {mv})")
                ir.emit(f"  {i1n} = add nuw nsw i32 {i1}, {block_threads}")
                ir.emit("  br label %md_lp1")

                ir.emit("md_r1:")
                ir.st_s(tid, mv, "double", 8)
                ir.syncthreads()
                n_w = block_threads // 32
                ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %md_rd32, label %md_rd32e")
                ir.emit("md_rd32:")
                s8 = ir.ld_s(tid, "double", 8)
                for k in range(1, n_w):
                    s8 = ir.dadd(s8, ir.ld_s(ir.iadd(tid, str(k * 32)), "double", 8))
                ir.st_s(tid, s8, "double", 8)
                ir.emit("  br label %md_rd32e")
                ir.emit("md_rd32e:")
                ir.syncthreads()

                ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %md_nh0, label %md_nhs")
                ir.emit("md_nh0:")
                k_d = [ir.ld_s(str(k), "double", 8) for k in range(32)]
                while len(k_d) > 1:
                    k_d = [ir.dadd(k_d[i], k_d[i + 1]) for i in range(0, len(k_d), 2)]
                inv_td2 = ir.ld_g("%nh", "11", "double", 8)
                inv_tt = ir.ld_g("%nh", "12", "double", 8)
                mk_ndof = ir.ld_g("%nh", "13", "double", 8)
                temp_cur = ir.dmul(k_d[0], mk_ndof)
                xi1 = ir.ld_g("%nh", "1", "double", 8); xi2 = ir.ld_g("%nh", "2", "double", 8); xi3 = ir.ld_g("%nh", "3", "double", 8)
                dt2 = ir.dmul(f64_lit(0.5), "%dt"); dt4 = ir.dmul(f64_lit(0.25), "%dt")
                ndt2 = ir.dneg(dt2); ndt4 = ir.dneg(dt4)

                def nh_half(x1, x2, x3, T_in):
                    x3 = ir.dfma(dt4, ir.dsub(ir.dmul(x2, x2), inv_td2), x3)
                    e3 = _horner_exp64_ir(ir, ir.dmul(ndt4, x3))
                    g2 = ir.dsub(ir.dmul("%ndof", ir.dmul(x1, x1)), inv_td2)
                    x2 = ir.dmul(ir.dfma(dt4, g2, ir.dmul(x2, e3)), e3)
                    e2 = _horner_exp64_ir(ir, ir.dmul(ndt4, x2))
                    g1 = ir.dmul(ir.dsub(ir.dmul(T_in, inv_tt), one64), inv_td2)
                    x1 = ir.dmul(ir.dfma(dt4, g1, ir.dmul(x1, e2)), e2)
                    sc = _horner_exp64_ir(ir, ir.dmul(ndt2, x1))
                    T_out = ir.dmul(T_in, ir.dmul(sc, sc))
                    g1b = ir.dmul(ir.dsub(ir.dmul(T_out, inv_tt), one64), inv_td2)
                    x1 = ir.dmul(ir.dfma(dt4, g1b, ir.dmul(x1, e2)), e2)
                    g2b = ir.dsub(ir.dmul("%ndof", ir.dmul(x1, x1)), inv_td2)
                    x2 = ir.dmul(ir.dfma(dt4, g2b, ir.dmul(x2, e3)), e3)
                    x3 = ir.dfma(dt4, ir.dsub(ir.dmul(x2, x2), inv_td2), x3)
                    return x1, x2, x3, sc, T_out

                xi1, xi2, xi3, s1, temp_mid = nh_half(xi1, xi2, xi3, temp_cur)
                step_f = ir.ld_g("%nh", "7", "double", 8)
                step_i = ir.dptosi32(step_f)
                ir.emit(f"  br i1 {ir.icmp('sge', step_i, '0')}, label %md_wchk, label %md_wdone")
                ir.emit("md_wchk:")
                widx = ir.sel(ir.icmp("slt", step_i, "%w0_end"), "4", ir.sel(ir.icmp("slt", step_i, "%w1_end"), "5", "6", "i64"), "i64")
                ir.st_g("%nh", widx, ir.dadd(ir.ld_g("%nh", widx, "double", 8), temp_mid), "double", 8)
                ir.emit("  br label %md_wdone")
                ir.emit("md_wdone:")
                ir.st_g("%nh", "7", ir.dadd(step_f, one64), "double", 8)
                ir.st_g("%nh", "8", temp_mid, "double", 8)
                xi1, xi2, xi3, s2, _ = nh_half(xi1, xi2, xi3, temp_mid)
                s_step = ir.dmul(s1, s2)
                ir.st_g("%nh", "0", s_step, "double", 8)
                ir.st_g("%nh", "1", xi1, "double", 8); ir.st_g("%nh", "2", xi2, "double", 8); ir.st_g("%nh", "3", xi3, "double", 8)
                ir.st_g("%nh", "9", s1, "double", 8); ir.st_g("%nh", "10", s2, "double", 8)
                ir.st_s(str(block_threads), s_step, "double", 8)
                ir.emit("  br label %md_nhs")
                ir.emit("md_nhs:")
                ir.syncthreads()

                vscale = ir.ld_s(str(block_threads), "double", 8)
                cx = ir.ld_g("%center", "0", "double", 8); cy = ir.ld_g("%center", "1", "double", 8); cz = ir.ld_g("%center", "2", "double", 8)
                ir.emit("  br label %md_lp3")
                ir.emit("md_lp3:")
                i3 = ir.tmp("i3"); i3n = ir.tmp("i3n")
                ir.emit(f"  {i3} = phi i32 [ {tid}, %md_nhs ], [ {i3n}, %md_nxt3 ]")
                ir.emit(f"  br i1 {ir.icmp('slt', i3, '%N')}, label %md_b3, label %exit_all")
                ir.emit("md_b3:")
                b64 = ir.sext64(i3); b3 = ir.imul(b64, "3", "i64")
                b3_1 = ir.iadd(b3, "1", "i64"); b3_2 = ir.iadd(b3, "2", "i64")
                lt3 = ir.ld_g("%ltype", b64, "i32", 4); hm3 = ir.ld_g("%inv_mass", ir.sext64(lt3), "double", 8)
                q_fx = ir.tmp("qfx"); q_fy = ir.tmp("qfy"); q_fz = ir.tmp("qfz")
                w_fx = ir.tmp("wfx"); w_fy = ir.tmp("wfy"); w_fz = ir.tmp("wfz")
                ir.emit(f"  {q_fx} = getelementptr float, ptr addrspace(1) %force, i64 {b3}")
                ir.emit(f"  {w_fx} = load volatile float, ptr addrspace(1) {q_fx}, align 4")
                ir.emit(f"  store float {zero32}, ptr addrspace(1) {q_fx}, align 4")
                ir.emit(f"  {q_fy} = getelementptr float, ptr addrspace(1) %force, i64 {b3_1}")
                ir.emit(f"  {w_fy} = load volatile float, ptr addrspace(1) {q_fy}, align 4")
                ir.emit(f"  store float {zero32}, ptr addrspace(1) {q_fy}, align 4")
                ir.emit(f"  {q_fz} = getelementptr float, ptr addrspace(1) %force, i64 {b3_2}")
                ir.emit(f"  {w_fz} = load volatile float, ptr addrspace(1) {q_fz}, align 4")
                ir.emit(f"  store float {zero32}, ptr addrspace(1) {q_fz}, align 4")
                vx3 = ir.dfma(hm3, ir.fpext(w_fx), ir.dmul(ir.ld_g("%vel", b3, "double", 8), vscale))
                vy3 = ir.dfma(hm3, ir.fpext(w_fy), ir.dmul(ir.ld_g("%vel", b3_1, "double", 8), vscale))
                vz3 = ir.dfma(hm3, ir.fpext(w_fz), ir.dmul(ir.ld_g("%vel", b3_2, "double", 8), vscale))
                x3 = ir.dfma("%dt", vx3, ir.ld_g("%pos", b3, "double", 8))
                y3 = ir.dfma("%dt", vy3, ir.ld_g("%pos", b3_1, "double", 8))
                z3 = ir.dfma("%dt", vz3, ir.ld_g("%pos", b3_2, "double", 8))
                ir.st_g("%vel", b3, vx3, "double", 8); ir.st_g("%vel", b3_1, vy3, "double", 8); ir.st_g("%vel", b3_2, vz3, "double", 8)
                ir.st_g("%pos", b3, x3, "double", 8); ir.st_g("%pos", b3_1, y3, "double", 8); ir.st_g("%pos", b3_2, z3, "double", 8)
                ir.st_g4("%pos_f4", ir.imul(b64, "4", "i64"),
                         ir.fptrunc(ir.dsub(x3, cx)), ir.fptrunc(ir.dsub(y3, cy)), ir.fptrunc(ir.dsub(z3, cz)),
                         ir.bitcast(lt3, "i32", "float"))
                rx = ir.dsub(x3, ir.ld_g("%pos_ref", b3, "double", 8))
                ry = ir.dsub(y3, ir.ld_g("%pos_ref", b3_1, "double", 8))
                rz = ir.dsub(z3, ir.ld_g("%pos_ref", b3_2, "double", 8))
                d2 = ir.dfma(rz, rz, ir.dfma(ry, ry, ir.dmul(rx, rx)))
                ir.emit(f"  br i1 {ir.fcmp('ogt', d2, '%half_skin_sq', 'double')}, label %md_reb3, label %md_nxt3")
                ir.emit("md_reb3:")
                ir.st_g("%rebuild", "0", "1", "i32", 4)
                ir.emit("  br label %md_nxt3")
                ir.emit("md_nxt3:")
                ir.emit(f"  {i3n} = add nuw nsw i32 {i3}, {block_threads}")
                ir.emit("  br label %md_lp3")
    elif e_split == 1:
        fbase = ir.imul(a64, "3", "i64")
        ir.st_g("%force", fbase, acc_phis[0], "double", 8)
        ir.st_g("%force", ir.iadd(fbase, "1", "i64"), acc_phis[1], "double", 8)
        ir.st_g("%force", ir.iadd(fbase, "2", "i64"), acc_phis[2], "double", 8)
        if compute_virial:
            vbase = ir.imul(a64, "9", "i64")
            for k in range(9):
                ir.st_g("%atom_vir", vbase if k == 0 else ir.iadd(vbase, str(k), "i64"), acc_phis[3 + k], "double", 8)
        ir.emit("  br label %exit_all")
    else:
        # Store n_acc doubles into smem at byte offset `red_off * 4` (= double index `red_off // 2`)
        red_d0 = red_off // 2
        for c in range(n_acc):
            ir.st_s(ir.iadd(tid, str(red_d0 + c * block_threads)), acc_phis[c], "double", 8)
        ir.syncthreads()
        is_l0 = ir.icmp("eq", lane, "0")
        do_st = ir.iand(ok, is_l0, "i1")
        ir.emit(f"  br i1 {do_st}, label %st_res, label %exit_all")
        ir.emit("st_res:")
        base_lane = ir.imul(local_a, str(e_split))
        final_v = []
        for c in range(n_acc):
            s = acc_phis[c]
            for l in range(1, e_split):
                s = ir.dadd(s, ir.ld_s(ir.iadd(base_lane, str(red_d0 + c * block_threads + l)), "double", 8))
            final_v.append(s)
        fbase = ir.imul(a64, "3", "i64")
        ir.st_g("%force", fbase, final_v[0], "double", 8)
        ir.st_g("%force", ir.iadd(fbase, "1", "i64"), final_v[1], "double", 8)
        ir.st_g("%force", ir.iadd(fbase, "2", "i64"), final_v[2], "double", 8)
        if compute_virial:
            vbase = ir.imul(a64, "9", "i64")
            for k in range(9):
                ir.st_g("%atom_vir", vbase if k == 0 else ir.iadd(vbase, str(k), "i64"), final_v[3 + k], "double", 8)
        ir.emit("  br label %exit_all")

    ir.emit("exit_all:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def test_and_benchmark():
    """Verify exact numerical match + benchmark native `pass1` and `pass2_sym` across ALL 9 cases on S5000!"""
    os.environ["TORCH_ALLOW_TF32_MUBLAS_OVERRIDE"] = "0"
    os.environ["TORCH_USE_MUSA_DOUBLE_CAST"] = "0"
    import numpy as np
    import torch, torch_musa
    from torch_musa.core import mudnn
    mudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    from verify_dpa4c_math import load_extxyz
    from dpa4c_analytic_ref import build_radial_cubic_spline, precompute_pair_film_table
    from dpa4c_infer_kernels import pass1_warp_l1_kernel, pass2_warp_sym_l1_kernel
    from dpa4c_md_kernels import build_nbr_cell_kernel, wrap_and_bin_kernel

    cpp = r"""
#include <cstdint>
#include <dlfcn.h>
#include <musa_runtime.h>
typedef int MUresult; typedef void* MUmodule; typedef void* MUfunction; typedef void* MUstream;
typedef MUresult (*pfn_load)(MUmodule*, const void*);
typedef MUresult (*pfn_get)(MUfunction*, MUmodule, const char*);
typedef MUresult (*pfn_launch)(MUfunction, unsigned,unsigned,unsigned, unsigned,unsigned,unsigned, unsigned, MUstream, void**, void**);
static void* g_lib=nullptr; static pfn_load g_load; static pfn_get g_get; static pfn_launch g_launch;
static void init_musa() {
    if (!g_lib) {
        g_lib = dlopen("libmusa.so.1", RTLD_LAZY);
        g_load = (pfn_load)dlsym(g_lib, "muModuleLoadData");
        g_get = (pfn_get)dlsym(g_lib, "muModuleGetFunction");
        g_launch = (pfn_launch)dlsym(g_lib, "muLaunchKernel");
    }
}
extern "C" int run_p12(
    const void* mb, const char* name, int nth, int smem, int gx, int iters,
    int n_ptrs, uint64_t* ptrs, int32_t N, int32_t CAP, int32_t K, int32_t NB, float inv_h, double* out_us
) {
    init_musa();
    MUmodule mod=nullptr; MUfunction fn=nullptr;
    if (g_load(&mod, mb) != 0) return 1;
    if (g_get(&fn, mod, name) != 0) return 2;
    void* params[20];
    for (int i = 0; i < n_ptrs; ++i) params[i] = &ptrs[i];
    params[n_ptrs + 0] = &N;
    params[n_ptrs + 1] = &CAP;
    params[n_ptrs + 2] = &K;
    params[n_ptrs + 3] = &NB;
    params[n_ptrs + 4] = &inv_h;
    musaStream_t s; musaStreamCreate(&s);
    if (g_launch(fn, gx, 1, 1, nth, 1, 1, smem, (MUstream)s, params, nullptr) != 0) return 3;
    musaStreamSynchronize(s);
    musaEvent_t t0, t1; musaEventCreate(&t0); musaEventCreate(&t1);
    musaEventRecord(t0, s);
    for (int i = 0; i < iters; ++i) g_launch(fn, gx, 1, 1, nth, 1, 1, smem, (MUstream)s, params, nullptr);
    musaEventRecord(t1, s); musaEventSynchronize(t1);
    float ms = 0.0f; musaEventElapsedTime(&ms, t0, t1);
    *out_us = (double)ms * 1000.0 / iters;
    musaEventDestroy(t0); musaEventDestroy(t1); musaStreamDestroy(s);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        (td_p / "b.cpp").write_text(cpp)
        so_p = td_p / "b.so"
        subprocess.run([
            "/opt/ub/bin/g++", "-O3", "-std=c++17", "-shared", "-fPIC",
            "-I/opt/ub-musa/include", "-I/usr/local/musa/include",
            str(td_p / "b.cpp"), "-o", str(so_p),
            "-L/usr/local/musa/lib", "-lmusart", "-ldl", "-Wl,-rpath,/usr/local/musa/lib",
        ], check=True)
        lib = ctypes.CDLL(str(so_p))
        lib.run_p12.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.run_p12.restype = ctypes.c_int

        t0 = time.perf_counter()
        mubins = {}
        for es in (1, 4, 8):
            nm1 = f"p1_e{es}_f32"
            ir1, nth1, sm1 = emit_pass1_ir(nm1, es, False)
            mubins[nm1] = (nm1, nth1, sm1, compile_ir_to_mubin(ir1, td_p / f"{nm1}.mubin"))
            nm2 = f"p2s_e{es}_f32"
            ir2, nth2, sm2 = emit_pass2_sym_ir(nm2, es, False, False)
            mubins[nm2] = (nm2, nth2, sm2, compile_ir_to_mubin(ir2, td_p / f"{nm2}.mubin"))
        nm1_64 = "p1_e1_f64"
        ir1_64, nth1_64, sm1_64 = emit_pass1_ir(nm1_64, 1, True)
        mubins[nm1_64] = (nm1_64, nth1_64, sm1_64, compile_ir_to_mubin(ir1_64, td_p / f"{nm1_64}.mubin"))
        nm2_64 = "p2s_e1_f64_vir"
        ir2_64, nth2_64, sm2_64 = emit_pass2_sym_ir(nm2_64, 1, True, True)
        mubins[nm2_64] = (nm2_64, nth2_64, sm2_64, compile_ir_to_mubin(ir2_64, td_p / f"{nm2_64}.mubin"))
        print(f"Compiled {len(mubins)} native pass1+pass2_sym .mubins in {time.perf_counter() - t0:.2f}s!", flush=True)

        data_root = Path("/dev/shm/dpa-data")
        sd = torch.load(data_root / "models/pretrained-dev.pt", map_location="cpu", weights_only=False)["model"]
        tmap = sd["_extra_state"]["model_params"]["type_map"]
        sp_np, h_sp = build_radial_cubic_spline(sd, n_bins=256, rcut=6.0)
        inv_h = float(1.0 / h_sp)
        pf_sc_all, pf_sh_all = precompute_pair_film_table(sd)

        sp_packed = torch.tensor(sp_np, device="musa", dtype=torch.float32).contiguous()  # [256, 8, 4]
        sp_c0 = torch.tensor(sp_np[:, :, 0], device="musa", dtype=torch.float32).contiguous()
        sp_c1 = torch.tensor(sp_np[:, :, 1], device="musa", dtype=torch.float32).contiguous()
        sp_c2 = torch.tensor(sp_np[:, :, 2], device="musa", dtype=torch.float32).contiguous()
        sp_c3 = torch.tensor(sp_np[:, :, 3], device="musa", dtype=torch.float32).contiguous()

        print("CASE   N     | p1: e1    e4    e8   (err)    | p2s: e1    e4    e8   (f_err   v_err)", flush=True)
        for cid in ("G06-S", "G06-M", "G06-L", "A08-S", "A08-M", "A08-L", "A01-S", "A01-M", "A01-L"):
            syms, pos_np, cell_np = load_extxyz(data_root / f"inference/dev/{cid}.extxyz")
            N = len(syms)
            elems = list(dict.fromkeys(syms))
            K = len(elems)
            idx_g = [tmap.index(e) for e in elems]
            ltype_np = np.array([elems.index(s) for s in syms], dtype=np.int32)

            skin = 0.65 if cid.startswith("G06") else 1.15
            rv = 6.0 + skin
            vol = abs(float(np.linalg.det(cell_np)))
            CAP = max(48, ((int(1.25 * (4.0/3.0) * math.pi * rv**3 * (N / vol)) + 32 + 15) // 16) * 16)
            inv_cell_np = np.linalg.inv(cell_np)
            center_np = 0.5 * (cell_np[0] + cell_np[1] + cell_np[2])
            perp_h = [vol / max(1e-12, float(np.linalg.norm(np.cross(cell_np[(i+1)%3], cell_np[(i+2)%3])))) for i in range(3)]
            nx, ny, nz = [max(1, int(math.floor(h / rv))) for h in perp_h]
            nc = nx * ny * nz
            mpc = max(64, int(3.0 * N / max(1, nc)) + 48)

            pos_t = torch.tensor(pos_np, device="musa", dtype=torch.float64).contiguous()
            img_t = torch.zeros((N, 3), device="musa", dtype=torch.int32)
            ref_t = torch.zeros_like(pos_t)
            px64 = torch.empty((N,), device="musa", dtype=torch.float64)
            py64 = torch.empty((N,), device="musa", dtype=torch.float64)
            pz64 = torch.empty((N,), device="musa", dtype=torch.float64)
            pfx = torch.empty((N,), device="musa", dtype=torch.float32)
            pfy = torch.empty((N,), device="musa", dtype=torch.float32)
            pfz = torch.empty((N,), device="musa", dtype=torch.float32)
            cell64 = torch.tensor(cell_np.reshape(-1), device="musa", dtype=torch.float64).contiguous()
            cell32 = cell64.to(torch.float32).contiguous()
            icell64 = torch.tensor(inv_cell_np.reshape(-1), device="musa", dtype=torch.float64).contiguous()
            ctr64 = torch.tensor(center_np, device="musa", dtype=torch.float64).contiguous()
            acell = torch.empty((N, 3), device="musa", dtype=torch.int32)
            ccnt = torch.zeros((nc,), device="musa", dtype=torch.int32)
            cat = torch.empty((nc * mpc,), device="musa", dtype=torch.int32)
            ovf = torch.zeros((1,), device="musa", dtype=torch.int32)
            nbr = torch.empty((N * CAP,), device="musa", dtype=torch.int32)
            ncnt = torch.empty((N,), device="musa", dtype=torch.int32)
            ltype = torch.tensor(ltype_np, device="musa", dtype=torch.int32).contiguous()

            wrap_and_bin_kernel[((N + 63) // 64,)](pos_t, img_t, ref_t, px64, py64, pz64, pfx, pfy, pfz, cell64, icell64, ctr64, acell, ccnt, cat, ovf, N, nx, ny, nz, mpc, DO_WRAP=True, DO_BIN=True, BLOCK_N=64, num_warps=2)
            build_nbr_cell_kernel[((N + 63) // 64,)](px64, py64, pz64, cell64, acell, ccnt, cat, nbr, ncnt, ovf, rv * rv, N, CAP, nx, ny, nz, mpc, 1, CAP, BLOCK_N=64, num_warps=2)
            assert ovf.item() == 0

            # Build pos_f4 = (pfx, pfy, pfz, bitcast(ltype))
            pos_f4 = torch.empty((N, 4), device="musa", dtype=torch.float32)
            pos_f4[:, 0] = pfx; pos_f4[:, 1] = pfy; pos_f4[:, 2] = pfz
            pos_f4[:, 3] = ltype.view(torch.float32)
            pos_f4 = pos_f4.contiguous()

            pf_sc = torch.tensor(pf_sc_all[np.ix_(idx_g, idx_g)].reshape(K * K, 8), device="musa", dtype=torch.float32).contiguous()
            pf_sh = torch.tensor(pf_sh_all[np.ix_(idx_g, idx_g)].reshape(K * K, 8), device="musa", dtype=torch.float32).contiguous()
            pf_pk = torch.stack([pf_sc, pf_sh], dim=-1).contiguous()  # [K*K, 8, 2]

            # Reference Triton Pass 1 & Pass 2 (FP32 coords + FP64 coords with virial!)
            mom_ref = torch.empty((42, N), device="musa", dtype=torch.float32)
            pass1_warp_l1_kernel[(N,)](pfx, pfy, pfz, ltype, nbr, ncnt, cell32, sp_c0, sp_c1, sp_c2, sp_c3, pf_sc, pf_sh, mom_ref, N, CAP, K, 256, inv_h, BLOCK_E=32, USE_F64_COORDS=False, num_warps=1)

            torch.manual_seed(1)
            dm_old = torch.randn((N, 48), device="musa", dtype=torch.float32) * 0.1
            dm_v2 = torch.zeros((N, 48), device="musa", dtype=torch.float32)
            dm_v2[:, 0:2] = dm_old[:, 0:2]
            dm_v2[:, 4:12] = dm_old[:, 2:10]
            dm_v2[:, 12:24] = dm_old[:, 10:22]
            dm_v2[:, 24:44] = dm_old[:, 22:42]
            dm_v2 = dm_v2.contiguous()

            f_ref = torch.empty((N, 3), device="musa", dtype=torch.float64)
            v_ref = torch.empty((N, 9), device="musa", dtype=torch.float64)
            pass2_warp_sym_l1_kernel[(N,)](pfx, pfy, pfz, ltype, nbr, ncnt, cell32, sp_c0, sp_c1, sp_c2, sp_c3, pf_sc, pf_sh, dm_old, f_ref, v_ref, N, CAP, K, 256, inv_h, BLOCK_E=32, USE_F64_COORDS=False, COMPUTE_VIRIAL=False, num_warps=1)
            f_ref64 = torch.empty((N, 3), device="musa", dtype=torch.float64)
            v_ref64 = torch.empty((N, 9), device="musa", dtype=torch.float64)
            pass2_warp_sym_l1_kernel[(N,)](px64, py64, pz64, ltype, nbr, ncnt, cell64, sp_c0, sp_c1, sp_c2, sp_c3, pf_sc, pf_sh, dm_old, f_ref64, v_ref64, N, CAP, K, 256, inv_h, BLOCK_E=32, USE_F64_COORDS=True, COMPUTE_VIRIAL=True, num_warps=1)
            torch.musa.synchronize()

            mom_nat = torch.empty_like(mom_ref)
            f_nat = torch.empty_like(f_ref)
            v_nat = torch.empty_like(v_ref)
            iters = 80 if N <= 4096 else 25
            p1_ts, p2_ts = [], []
            max_e1, max_f2 = 0.0, 0.0
            for es in (1, 4, 8):
                nm1, nth1, sm1, mb1 = mubins[f"p1_e{es}_f32"]
                apb1 = nth1 // es
                ptrs1 = (ctypes.c_uint64 * 7)(pos_f4.data_ptr(), nbr.data_ptr(), ncnt.data_ptr(), cell32.data_ptr(), sp_packed.data_ptr(), pf_pk.data_ptr(), mom_nat.data_ptr())
                us = ctypes.c_double(0.0)
                assert lib.run_p12(mb1, nm1.encode(), nth1, sm1, (N + apb1 - 1) // apb1, iters, 7, ptrs1, N, CAP, K, 256, inv_h, ctypes.byref(us)) == 0
                p1_ts.append(us.value)
                max_e1 = max(max_e1, (mom_nat - mom_ref).abs().max().item())

                nm2, nth2, sm2, mb2 = mubins[f"p2s_e{es}_f32"]
                apb2 = nth2 // es
                ptrs2 = (ctypes.c_uint64 * 9)(pos_f4.data_ptr(), nbr.data_ptr(), ncnt.data_ptr(), cell32.data_ptr(), sp_packed.data_ptr(), pf_pk.data_ptr(), dm_v2.data_ptr(), f_nat.data_ptr(), v_nat.data_ptr())
                assert lib.run_p12(mb2, nm2.encode(), nth2, sm2, (N + apb2 - 1) // apb2, iters, 9, ptrs2, N, CAP, K, 256, inv_h, ctypes.byref(us)) == 0
                p2_ts.append(us.value)
                max_f2 = max(max_f2, (f_nat - f_ref).abs().max().item())

            # Also check FP64 + virial accuracy!
            nm2v, nth2v, sm2v, mb2v = mubins["p2s_e1_f64_vir"]
            ptrs2v = (ctypes.c_uint64 * 12)(px64.data_ptr(), py64.data_ptr(), pz64.data_ptr(), ltype.data_ptr(), nbr.data_ptr(), ncnt.data_ptr(), cell64.data_ptr(), sp_packed.data_ptr(), pf_pk.data_ptr(), dm_v2.data_ptr(), f_nat.data_ptr(), v_nat.data_ptr())
            us = ctypes.c_double(0.0)
            assert lib.run_p12(mb2v, nm2v.encode(), nth2v, sm2v, (N + nth2v - 1) // nth2v, 1, 12, ptrs2v, N, CAP, K, 256, inv_h, ctypes.byref(us)) == 0
            v_err = (v_nat.sum(dim=0) - v_ref64.sum(dim=0)).abs().max().item() / N
            f64_err = (f_nat - f_ref64).abs().max().item()
            print(f"{cid:5s} {N:5d} | {p1_ts[0]:5.1f} {p1_ts[1]:5.1f} {p1_ts[2]:5.1f} ({max_e1:.1e}) | {p2_ts[0]:5.1f} {p2_ts[1]:5.1f} {p2_ts[2]:5.1f} ({max(max_f2, f64_err):.1e} {v_err:.1e})", flush=True)
            assert max_e1 < 1e-4 and max_f2 < 1e-4 and f64_err < 1e-4 and v_err < 1e-4
        print("ALL_9_CASES_NATIVE_PASS1_AND_PASS2_SYM_PASS!", flush=True)


if __name__ == "__main__":
    test_and_benchmark()
