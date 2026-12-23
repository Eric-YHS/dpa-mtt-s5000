#!/usr/bin/env python3
"""Zero-Barrier In-Warp-Shuffle Readout Backward (`_emit_roba4t_shfl`) + 2-in-1 Fused `fit_rob_*` Kernels!

Breakthroughs:
1. `_emit_roba4t_shfl`: 4 threads/atom (`c_i = tid & 3`, ALWAYS inside the same 32-lane warp!)
   - ZERO `syncthreads()` barriers (down from 7!)
   - ZERO `ab[48]` SRAM scratch (down from 12 KB!)
   - Caches `xm2` and `a2m` across Phases 1..6 (kills redundant `moments[22..41]` loads & `wa2` matmuls!)
   - 100% warp-convergent shuffles (`ir.shfl_sum4` + `ir.shfl_idx_f32`).
2. `fit_rob_ks16_m4` (28 KB SMEM, 384 thr): for `A01-S (576)`!
3. `fit_rob_ks4_m16` (31 KB SMEM, 384 thr): for `G06-M (864)`, `A01-M (1944)`, `A08-M (2048)`!
4. `fit_rob_ks2_m16` (18.5 KB SMEM, 192 thr): for `G06-L (3456)`, `A08-L (16384)`, `A01-L (15552)`!
5. `roba_shfl_nat` (512 B SMEM, 128 thr): ultra-fast zero-barrier standalone fallback!
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mtgpu_ir import MtgpuIR, f32_lit
from emit_fit_2dtile_mubin import _silu_dsilu
from emit_fit_ultra_mubin import _ld_s4, _st_s4
from emit_readout_mubin import (
    INV_NEG_S5, INV_NEG_S5_S2, INV_S2, INV_S6, S2, S3,
    _b222_B_ir, _b222_T_ir,
)


def _align4_s(ir: MtgpuIR, x: List[str], smem_base: int) -> List[str]:
    out = []
    for j in range(4):
        v = ir.fmul(x[0], ir.ld_s_const(smem_base + 0 * 4 + j))
        v = ir.fma(x[1], ir.ld_s_const(smem_base + 1 * 4 + j), v)
        v = ir.fma(x[2], ir.ld_s_const(smem_base + 2 * 4 + j), v)
        v = ir.fma(x[3], ir.ld_s_const(smem_base + 3 * 4 + j), v)
        out.append(v)
    return out


def _align4_T_s(ir: MtgpuIR, d: List[str], smem_base: int) -> List[str]:
    out = []
    for i in range(4):
        v = ir.fmul(d[0], ir.ld_s_const(smem_base + i * 4 + 0))
        v = ir.fma(d[1], ir.ld_s_const(smem_base + i * 4 + 1), v)
        v = ir.fma(d[2], ir.ld_s_const(smem_base + i * 4 + 2), v)
        v = ir.fma(d[3], ir.ld_s_const(smem_base + i * 4 + 3), v)
        out.append(v)
    return out


def emit_rof4t_shfl(
    ir: MtgpuIR,
    tid: str,
    base_n: str,
    n64: str,
    M: int,
    off_wa1: int,
    off_wa2: int,
    off_wp2: int,
    off_mean: int,
    off_istd: int,
    off_te: int,
    off_bufa: int,
    moments_in_sram: bool = False,
    off_mom: int = 0,
    ltype_in_sram: bool = False,
    off_lt: int = 0,
    desc_in_global: bool = False,
    cache_off: int = -1,
    done_lbl: str = "rof_e",
):
    """ZERO-BARRIER 4-threads-per-atom Warp-Shuffle Readout Forward!
    - Enters with `tid < max(32, 4*M)` (exact full warps -> 100% warp-convergent shuffles!).
    - Parallelizes x0, te, a1, g1, a2/p/q/g2, b222(4-way zero-div!), quartic & b112 across 4 lanes/atom!
    - When `cache_off >= 0` (M=4 inside `p1_rof_fit_rob_m4`), caches 64 floats/atom (inv0, invp, p, q, a1, xm2/4, a2m/4)
      into SRAM `[cache_off + la*64 ..]` so Stage 4 `emit_roba4t_shfl` skips 100% of forward recomputation!
    """
    assert M in (4, 8, 16, 32)
    zero = f32_lit(0.0)
    sh_m = {4: "2", 8: "3", 16: "4", 32: "5"}[M]
    n_enter = max(32, 4 * M)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_enter))}, label %rfs_go, label %{done_lbl}")
    ir.emit("rfs_go:")

    la_f = ir.ilshr(tid, "2")
    c_i = ir.iand(tid, "3")
    grp_base = ir.iand(tid, "28")
    atom_f = ir.iadd(base_n, la_f)
    in_m = ir.icmp("ult", tid, str(4 * M))
    ok_f = ir.iand(in_m, ir.icmp("slt", atom_f, "%N"), "i1")
    can_st = ok_f if desc_in_global else in_m
    safe_atom = ir.sel(ok_f, atom_f, "0", "i32")
    a64_f = ir.sext64(safe_atom)
    la_s = ir.sel(in_m, la_f, "0", "i32")

    is_c0 = ir.icmp("eq", c_i, "0")
    is_c1 = ir.icmp("eq", c_i, "1")
    is_c2 = ir.icmp("eq", c_i, "2")

    def bcast4(val: str, k: int) -> str:
        return ir.shfl_idx_f32(val, grp_base if k == 0 else ir.iadd(grp_base, str(k)))

    def sel4_i32(v0: int, v1: int, v2: int, v3: int) -> str:
        return ir.sel(is_c0, str(v0), ir.sel(is_c1, str(v1), ir.sel(is_c2, str(v2), str(v3), "i32"), "i32"), "i32")

    def sel4_f32(v0: str, v1: str, v2: str, v3: str) -> str:
        return ir.sel(is_c0, v0, ir.sel(is_c1, v1, ir.sel(is_c2, v2, v3)))

    def ld_mf(ch: int) -> str:
        if moments_in_sram:
            return ir.ld_s(ir.iadd(str(off_mom + ch * M), la_s))
        return ir.ld_g("%moments", a64_f if ch == 0 else ir.iadd(ir.imul(str(ch), n64, "i64"), a64_f, "i64"))

    def ld_mf_dyn(ch_i: str) -> str:
        if moments_in_sram:
            return ir.ld_s(ir.iadd(str(off_mom), ir.iadd(ir.ishl(ch_i, sh_m), la_s)))
        return ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_i), n64, "i64"), a64_f, "i64"))

    def st_df_raw(col: int, val: str, guard: str):
        lt = ir.lbl("sd"); le = ir.lbl("sde")
        ir.emit(f"  br i1 {guard}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        nv = ir.fmul(ir.fsub(val, ir.ld_s_const(off_mean + col)), ir.ld_s_const(off_istd + col))
        if desc_in_global:
            ir.st_g("%desc", a64_f if col == 0 else ir.iadd(ir.imul(str(col), n64, "i64"), a64_f, "i64"), nv)
        else:
            ir.st_s(ir.iadd(str(off_bufa + col * M), la_s), nv)
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")

    def st_df_dyn_raw(col_i: str, val: str, guard: str):
        lt = ir.lbl("sdd"); le = ir.lbl("sdde")
        ir.emit(f"  br i1 {guard}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        nv = ir.fmul(ir.fsub(val, ir.ld_s(ir.iadd(str(off_mean), col_i))), ir.ld_s(ir.iadd(str(off_istd), col_i)))
        if desc_in_global:
            ir.st_g("%desc", ir.iadd(ir.imul(ir.zext64(col_i), n64, "i64"), a64_f, "i64"), nv)
        else:
            ir.st_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(col_i, sh_m), la_s)), nv)
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")

    # 1. inv0, invp, x0[0..7], div0(60), divp(61), te[62..69] (and zero 70..71 if SRAM!)
    d0_f = ld_mf(0); dp_f = ld_mf(1)
    div0_f = ir.fsqrt(ir.fadd(d0_f, f32_lit(0.25))); divp_f = ir.fsqrt(ir.fadd(dp_f, f32_lit(0.25)))
    inv0_f = ir.fdiv(f32_lit(1.0), div0_f); invp_f = ir.fdiv(f32_lit(1.0), divp_f)
    cb = ir.iadd(str(cache_off), ir.ishl(la_s, "6")) if cache_off >= 0 else ""
    if cache_off >= 0:
        ir.emit(f"  br i1 {ir.iand(in_m, is_c0, 'i1')}, label %rfs_c0, label %rfs_c0e")
        ir.emit("rfs_c0:")
        ir.st_s(cb, inv0_f); ir.st_s(ir.iadd(cb, "1"), invp_f)
        ir.emit("  br label %rfs_c0e")
        ir.emit("rfs_c0e:")
    st_df_dyn_raw(c_i, ir.fmul(ld_mf_dyn(ir.iadd("2", c_i)), inv0_f), can_st)
    st_df_dyn_raw(ir.iadd("4", c_i), ir.fmul(ld_mf_dyn(ir.iadd("6", c_i)), inv0_f), can_st)
    st_df_raw(60, div0_f, ir.iand(can_st, is_c0, "i1"))
    st_df_raw(61, divp_f, ir.iand(can_st, is_c1, "i1"))
    if not desc_in_global:
        ir.emit(f"  br i1 {ir.iand(can_st, ir.icmp('uge', c_i, '2'), 'i1')}, label %rfs_z70, label %rfs_z70e")
        ir.emit("rfs_z70:")
        ir.st_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(ir.iadd("68", c_i), sh_m), la_s)), zero)
        ir.emit("  br label %rfs_z70e")
        ir.emit("rfs_z70e:")

    if ltype_in_sram:
        lt_f = ir.bitcast(ir.ld_s(ir.iadd(str(off_lt), la_s)), "float", "i32")
    else:
        lt_f = ir.ld_g("%ltype", a64_f, "i32", 4)
    te_b = ir.ishl(lt_f, "3")
    if off_te >= 0:
        t0 = ir.ld_s(ir.iadd(str(off_te), ir.iadd(te_b, c_i)))
        t1 = ir.ld_s(ir.iadd(str(off_te + 4), ir.iadd(te_b, c_i)))
    else:
        te_b64 = ir.zext64(te_b); ci64 = ir.zext64(c_i)
        t0 = ir.ld_g("%te", ir.iadd(te_b64, ci64, "i64"))
        t1 = ir.ld_g("%te", ir.iadd(te_b64, ir.iadd("4", ci64, "i64"), "i64"))
    st_df_dyn_raw(ir.iadd("62", c_i), t0, can_st)
    st_df_dyn_raw(ir.iadd("66", c_i), t1, can_st)

    # 2. l=2 FIRST (a2, p, q, g2, b222) BEFORE a1 exists -> slashes peak live regs from 85 -> <= 64!
    wp0_f = [ir.ld_s_const(off_wp2 + r * 2) for r in range(4)]
    wp1_f = [ir.ld_s_const(off_wp2 + r * 2 + 1) for r in range(4)]
    m2_b = ir.iadd("22", ir.ishl(c_i, "2"))
    xm2 = [ir.fmul(ld_mf_dyn(m2_b if r == 0 else ir.iadd(m2_b, str(r))), invp_f) for r in range(4)]
    a2m = _align4_s(ir, xm2, off_wa2)
    p_c = ir.dot4(a2m, wp0_f); q_c = ir.dot4(a2m, wp1_f)
    pv_s = [bcast4(p_c, k) for k in range(4)]
    qv_s = [bcast4(q_c, k) for k in range(4)]
    if cache_off >= 0:
        ir.emit(f"  br i1 {in_m}, label %rfs_c2, label %rfs_c2e")
        ir.emit("rfs_c2:")
        ir.st_s(ir.iadd(cb, ir.iadd("2", c_i)), p_c)
        ir.st_s(ir.iadd(cb, ir.iadd("7", c_i)), q_c)
        _st_s4(ir, ir.iadd(cb, ir.iadd("24", ir.ishl(c_i, "2"))), *xm2)
        _st_s4(ir, ir.iadd(cb, ir.iadd("44", ir.ishl(c_i, "2"))), *a2m)
        ir.emit("  br label %rfs_c2e")
        ir.emit("rfs_c2e:")
    xm4 = [ir.fmul(ld_mf(38 + r), invp_f) for r in range(4)]
    a2_4 = _align4_s(ir, xm4, off_wa2)
    pv_s.append(ir.dot4(a2_4, wp0_f)); qv_s.append(ir.dot4(a2_4, wp1_f))
    if cache_off >= 0:
        ir.emit(f"  br i1 {ir.iand(in_m, is_c0, 'i1')}, label %rfs_c4, label %rfs_c4e")
        ir.emit("rfs_c4:")
        ir.st_s(ir.iadd(cb, "6"), pv_s[4]); ir.st_s(ir.iadd(cb, "11"), qv_s[4])
        _st_s4(ir, ir.iadd(cb, "40"), *xm4)
        _st_s4(ir, ir.iadd(cb, "60"), *a2_4)
        ir.emit("  br label %rfs_c4e")
        ir.emit("rfs_c4e:")

    # Stream g2 in 3 mini-batches (4, 4, 2) -> never holds 10 g2_vals live!
    pairs_g2 = [(0,0,1.0),(0,1,S2),(0,2,S2),(0,3,S2),(1,1,1.0),(1,2,S2),(1,3,S2),(2,2,1.0),(2,3,S2),(3,3,1.0)]
    def _g2_one(ci: int, cj: int, sc: float) -> str:
        pt = ir.fadd(ir.fmul(a2m[ci], a2m[cj]), ir.sel(is_c0, ir.fmul(a2_4[ci], a2_4[cj]), zero))
        sm = ir.shfl_sum4(pt)
        return sm if sc == 1.0 else ir.fmul(f32_lit(sc), sm)
    g2_b0 = [_g2_one(*pairs_g2[k]) for k in range(0, 4)]
    st_df_dyn_raw(ir.iadd("18", c_i), sel4_f32(*g2_b0), can_st)
    g2_b1 = [_g2_one(*pairs_g2[k]) for k in range(4, 8)]
    st_df_dyn_raw(ir.iadd("22", c_i), sel4_f32(*g2_b1), can_st)
    g2_b2 = [_g2_one(*pairs_g2[k]) for k in range(8, 10)]
    st_df_dyn_raw(ir.iadd("26", c_i), ir.sel(is_c0, g2_b2[0], g2_b2[1]), ir.iand(can_st, ir.icmp("ult", c_i, "2"), "i1"))

    # 3. b222[48..51]: 4-way ZERO-DIVERGENCE parallel (a2m/a2_4/wp0/wp1 all DEAD!)
    ub = [sel4_f32(pv_s[m], pv_s[m], pv_s[m], qv_s[m]) for m in range(5)]
    vb = [sel4_f32(pv_s[m], pv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    wb = [sel4_f32(pv_s[m], qv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    sc_b = sel4_f32(f32_lit(1.0), f32_lit(S3), f32_lit(S3), f32_lit(1.0))
    st_df_dyn_raw(ir.iadd("48", c_i), ir.fmul(sc_b, _b222_T_ir(ir, ub, vb, wb)), can_st)
    # When cache_off >= 0, pv_s/qv_s are ALREADY in SRAM[cb+2..11] -> let them DIE before a1!

    # 4. l=1 (a1, g1) + b112[28..47] + quartic[52..59]
    w1_col = [ir.ld_s(ir.iadd(str(off_wa1 + r * 4), c_i)) for r in range(4)]
    a1_my = []
    for m in range(3):
        xm1 = [ir.fmul(ld_mf(10 + m * 4 + r), invp_f) for r in range(4)]
        a1_my.append(ir.dot4(xm1, w1_col))
    if cache_off >= 0:
        ir.emit(f"  br i1 {in_m}, label %rfs_c1, label %rfs_c1e")
        ir.emit("rfs_c1:")
        for m in range(3):
            ir.st_s(ir.iadd(cb, ir.iadd(str(12 + m * 4), c_i)), a1_my[m])
        ir.emit("  br label %rfs_c1e")
        ir.emit("rfs_c1e:")
    a1_s = [[bcast4(a1_my[m], j) for j in range(4)] for m in range(3)]
    ax, ay, az = a1_my[0], a1_my[1], a1_my[2]

    g1_0 = ir.dot3(a1_s[0][0], a1_s[1][0], a1_s[2][0], ax, ay, az)
    g1_0 = ir.sel(is_c0, g1_0, ir.fmul(f32_lit(S2), g1_0))
    st_df_dyn_raw(ir.iadd("8", c_i), g1_0, can_st)
    g1_1 = ir.dot3(
        sel4_f32(a1_s[0][1], a1_s[0][1], a1_s[0][1], a1_s[0][2]),
        sel4_f32(a1_s[1][1], a1_s[1][1], a1_s[1][1], a1_s[1][2]),
        sel4_f32(a1_s[2][1], a1_s[2][1], a1_s[2][1], a1_s[2][2]),
        sel4_f32(a1_s[0][1], a1_s[0][2], a1_s[0][3], a1_s[0][2]),
        sel4_f32(a1_s[1][1], a1_s[1][2], a1_s[1][3], a1_s[1][2]),
        sel4_f32(a1_s[2][1], a1_s[2][2], a1_s[2][3], a1_s[2][2]),
    )
    sc1 = sel4_f32(f32_lit(1.0), f32_lit(S2), f32_lit(S2), f32_lit(1.0))
    st_df_dyn_raw(ir.iadd("12", c_i), ir.fmul(sc1, g1_1), can_st)
    g1_2 = ir.dot3(
        ir.sel(is_c0, a1_s[0][2], a1_s[0][3]),
        ir.sel(is_c0, a1_s[1][2], a1_s[1][3]),
        ir.sel(is_c0, a1_s[2][2], a1_s[2][3]),
        a1_s[0][3], a1_s[1][3], a1_s[2][3],
    )
    st_df_dyn_raw(ir.iadd("16", c_i), ir.sel(is_c0, ir.fmul(f32_lit(S2), g1_2), g1_2), ir.iand(can_st, ir.icmp("ult", c_i, "2"), "i1"))

    for b_idx in (0, 1):
        if cache_off >= 0:
            p_base_c = 2 if b_idx == 0 else 7
            pv = [ir.ld_s(ir.iadd(cb, str(p_base_c + k))) for k in range(5)]
        else:
            pv = pv_s if b_idx == 0 else qv_s
        Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4]))
        Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
        Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2])
        Q01 = ir.fmul(f32_lit(INV_S2), pv[0]); Q12 = ir.fmul(f32_lit(INV_S2), pv[1]); Q02 = ir.fmul(f32_lit(INV_S2), pv[3])
        qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
        st_df_dyn_raw(ir.iadd(str(52 + b_idx * 4), c_i), ir.dot3(qx, qy, qz, qx, qy, qz), can_st)
        c0_v = ir.dot3(a1_s[0][0], a1_s[1][0], a1_s[2][0], qx, qy, qz)
        st_df_dyn_raw(ir.iadd(str(28 + b_idx), ir.ishl(c_i, "1")),
                      ir.fmul(ir.sel(is_c0, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2)), c0_v), can_st)
        # Stream coordinate broadcasts (1 coord at a time -> avoids 12 simultaneous qxs/qys/qzs regs!)
        qx1, qx2, qx3 = bcast4(qx, 1), bcast4(qx, 2), bcast4(qx, 3)
        q1x = sel4_f32(qx1, qx2, qx3, qx2)
        qy1, qy2, qy3 = bcast4(qy, 1), bcast4(qy, 2), bcast4(qy, 3)
        q1y = sel4_f32(qy1, qy2, qy3, qy2)
        qz1, qz2, qz3 = bcast4(qz, 1), bcast4(qz, 2), bcast4(qz, 3)
        q1z = sel4_f32(qz1, qz2, qz3, qz2)
        c1_v = ir.dot3(
            sel4_f32(a1_s[0][1], a1_s[0][1], a1_s[0][1], a1_s[0][2]),
            sel4_f32(a1_s[1][1], a1_s[1][1], a1_s[1][1], a1_s[1][2]),
            sel4_f32(a1_s[2][1], a1_s[2][1], a1_s[2][1], a1_s[2][2]),
            q1x, q1y, q1z,
        )
        sc_q1 = sel4_f32(f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5))
        st_df_dyn_raw(ir.iadd(str(36 + b_idx), ir.ishl(c_i, "1")), ir.fmul(sc_q1, c1_v), can_st)
        c2_v = ir.dot3(
            ir.sel(is_c0, a1_s[0][2], a1_s[0][3]),
            ir.sel(is_c0, a1_s[1][2], a1_s[1][3]),
            ir.sel(is_c0, a1_s[2][2], a1_s[2][3]),
            qx3, qy3, qz3,
        )
        st_df_dyn_raw(ir.iadd(str(44 + b_idx), ir.ishl(c_i, "1")),
                      ir.fmul(ir.sel(is_c0, f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5)), c2_v),
                      ir.iand(can_st, ir.icmp("ult", c_i, "2"), "i1"))

    ir.emit(f"  br label %{done_lbl}")
    ir.emit(f"{done_lbl}:")


def emit_roba4t_shfl(
    ir: MtgpuIR,
    tid: str,
    base_n: str,
    n64: str,
    M: int,
    off_wa1: int,
    off_wa2: int,
    off_wp2: int,
    off_istd: int,
    off_bufa: int,
    moments_in_sram: bool = False,
    off_mom: int = 0,
    ddesc_in_global: bool = False,
    done_lbl: str = "done",
    cached_rof_off: int = -1,
    tmp_sram_off: int = -1,
):
    """LOW-REGISTER (<=64 regs!) ZERO-BARRIER 4-threads-per-atom Readout Backward via warp shuffles!
    Strict non-overlapping live ranges:
      Phase 1: s0 & dm0_val -> store dm_out[4..11] (inv0 dies!)
      Phase 2: G1 + probes + dx1 -> store dm_out[12..23] (a1_s, da1, w1_row all DIE before b222/G2!)
      Phase 3: streamed b222 backward (pp -> pq -> qq one at a time!) -> dpm, dqm, dp4, dq4 (pv/qv/dp_probes DIE!)
      Phase 4: load xm2/a2m -> dx2(m=0..3) -> store dm_out[24..39] -> load xm4/a2_4 -> dx2(m=4) -> store dm_out[40..43, 0..3]!
    """
    assert M in (4, 8, 16, 32)
    zero = f32_lit(0.0)
    sh_m = {4: "2", 8: "3", 16: "4", 32: "5"}[M]
    n_enter = max(32, 4 * M)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_enter))}, label %rbs_go, label %{done_lbl}")
    ir.emit("rbs_go:")

    la_b = ir.ilshr(tid, "2")
    c_i = ir.iand(tid, "3")
    grp_base = ir.iand(tid, "28")
    atom_b = ir.iadd(base_n, la_b)
    ok_b = ir.iand(ir.icmp("ult", tid, str(4 * M)), ir.icmp("slt", atom_b, "%N"), "i1")
    safe_atom = ir.sel(ok_b, atom_b, "0", "i32")
    a64_b = ir.sext64(safe_atom)
    aos_b = ir.imul(a64_b, "48", "i64")
    la_s = ir.sel(ir.icmp("ult", tid, str(4 * M)), la_b, "0", "i32")

    is_c0 = ir.icmp("eq", c_i, "0")
    is_c1 = ir.icmp("eq", c_i, "1")
    is_c2 = ir.icmp("eq", c_i, "2")

    def bcast4(val: str, k: int) -> str:
        return ir.shfl_idx_f32(val, grp_base if k == 0 else ir.iadd(grp_base, str(k)))

    def sel4_i32(v0: int, v1: int, v2: int, v3: int) -> str:
        return ir.sel(is_c0, str(v0), ir.sel(is_c1, str(v1), ir.sel(is_c2, str(v2), str(v3), "i32"), "i32"), "i32")

    def sel4_f32(v0: str, v1: str, v2: str, v3: str) -> str:
        return ir.sel(is_c0, v0, ir.sel(is_c1, v1, ir.sel(is_c2, v2, v3)))

    def ld_mb(ch: int) -> str:
        if moments_in_sram:
            return ir.ld_s(ir.iadd(str(off_mom + ch * M), la_s))
        return ir.ld_g("%moments", a64_b if ch == 0 else ir.iadd(ir.imul(str(ch), n64, "i64"), a64_b, "i64"))

    def ld_mb_dyn(ch_i: str) -> str:
        if moments_in_sram:
            return ir.ld_s(ir.iadd(str(off_mom), ir.iadd(ir.ishl(ch_i, sh_m), la_s)))
        return ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_i), n64, "i64"), a64_b, "i64"))

    def ld_ddb(col: int) -> str:
        if ddesc_in_global:
            raw = ir.ld_g("%d_desc", a64_b if col == 0 else ir.iadd(ir.imul(str(col), n64, "i64"), a64_b, "i64"))
        else:
            raw = ir.ld_s(ir.iadd(str(off_bufa + col * M), la_s))
        return ir.fmul(raw, ir.ld_s_const(off_istd + col))

    def ld_ddb_dyn(col_i: str) -> str:
        if ddesc_in_global:
            raw = ir.ld_g("%d_desc", ir.iadd(ir.imul(ir.zext64(col_i), n64, "i64"), a64_b, "i64"))
        else:
            raw = ir.ld_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(col_i, sh_m), la_s)))
        return ir.fmul(raw, ir.ld_s(ir.iadd(str(off_istd), col_i)))

    # 1. Phase 1: inv0, invp + s0 & dm0_val -> store dm_out[4..11] (inv0 immediately DIES!)
    cb_r = ir.iadd(str(cached_rof_off), ir.ishl(la_s, "6")) if cached_rof_off >= 0 else ""
    tb_r = ir.iadd(str(tmp_sram_off), ir.imul(la_s, "40")) if tmp_sram_off >= 0 else ""
    if cached_rof_off >= 0:
        inv0_b = ir.ld_s(cb_r); invp_b = ir.ld_s(ir.iadd(cb_r, "1"))
    else:
        d0_b = ld_mb(0); dp_b = ld_mb(1)
        inv0_b = ir.fdiv(f32_lit(1.0), ir.fsqrt(ir.fadd(d0_b, f32_lit(0.25))))
        invp_b = ir.fdiv(f32_lit(1.0), ir.fsqrt(ir.fadd(dp_b, f32_lit(0.25))))
    inv0_sq = ir.fmul(inv0_b, inv0_b)

    s0_a = ld_mb_dyn(ir.iadd("2", c_i)); dx0_a = ld_ddb_dyn(c_i)
    s0_b = ld_mb_dyn(ir.iadd("6", c_i)); dx0_b = ld_ddb_dyn(ir.iadd("4", c_i))
    ds0_a_v = ir.fmul(dx0_a, inv0_b)
    ds0_b_v = ir.fmul(dx0_b, inv0_b)
    d0_part = ir.fmul(ir.fneg(ir.fma(dx0_b, s0_b, ir.fmul(dx0_a, s0_a))), inv0_sq)
    d0_sum = ir.shfl_sum4(d0_part)
    dm0_val = ir.fmul(ir.fadd(ld_ddb(60), d0_sum), ir.fmul(f32_lit(0.5), inv0_b))

    ir.emit(f"  br i1 {ok_b}, label %rbs_st0, label %rbs_st0e")
    ir.emit("rbs_st0:")
    ir.st_g("%dm_out", ir.iadd(aos_b, ir.zext64(ir.iadd("4", c_i)), "i64"), ds0_a_v)
    ir.st_g("%dm_out", ir.iadd(aos_b, ir.zext64(ir.iadd("8", c_i)), "i64"), ds0_b_v)
    ir.emit("  br label %rbs_st0e")
    ir.emit("rbs_st0e:")

    # 2. Phase 2: ULTRA-LOW-REG (<= 60 regs!) G1 + Probes 0 & 1 (stream pv & qv from SRAM, collapse dp/dq to 4 scalars!)
    if cached_rof_off >= 0:
        pv_s = qv_s = None
        a1_s = [[ir.ld_s(ir.iadd(cb_r, str(12 + m * 4 + j))) for j in range(4)] for m in range(3)]
        ax = ir.ld_s(ir.iadd(cb_r, ir.iadd("12", c_i)))
        ay = ir.ld_s(ir.iadd(cb_r, ir.iadd("16", c_i)))
        az = ir.ld_s(ir.iadd(cb_r, ir.iadd("20", c_i)))
    else:
        wp0_t = [ir.ld_s_const(off_wp2 + r * 2) for r in range(4)]
        wp1_t = [ir.ld_s_const(off_wp2 + r * 2 + 1) for r in range(4)]
        m2_b = ir.iadd("22", ir.ishl(c_i, "2"))
        xm2_t = [ir.fmul(ld_mb_dyn(m2_b if k == 0 else ir.iadd(m2_b, str(k))), invp_b) for k in range(4)]
        a2m_t = _align4_s(ir, xm2_t, off_wa2)
        p_c = ir.dot4(a2m_t, wp0_t); q_c = ir.dot4(a2m_t, wp1_t)
        pv_s = [bcast4(p_c, k) for k in range(4)]
        qv_s = [bcast4(q_c, k) for k in range(4)]
        if tmp_sram_off >= 0:
            _st_s4(ir, ir.iadd(tb_r, ir.ishl(c_i, "2")), *xm2_t)
            _st_s4(ir, ir.iadd(tb_r, ir.iadd("20", ir.ishl(c_i, "2"))), *a2m_t)
        xm4_t = [ir.fmul(ld_mb(38 + k), invp_b) for k in range(4)]
        a2_4_t = _align4_s(ir, xm4_t, off_wa2)
        pv_s.append(ir.dot4(a2_4_t, wp0_t))
        qv_s.append(ir.dot4(a2_4_t, wp1_t))
        if tmp_sram_off >= 0:
            ir.emit(f"  br i1 {is_c0}, label %rbs_tc4, label %rbs_tc4e")
            ir.emit("rbs_tc4:")
            _st_s4(ir, ir.iadd(tb_r, "16"), *xm4_t)
            _st_s4(ir, ir.iadd(tb_r, "36"), *a2_4_t)
            ir.emit("  br label %rbs_tc4e")
            ir.emit("rbs_tc4e:")
        # xm2_t, a2m_t, xm4_t, a2_4_t, wp0_t, wp1_t (24 regs!) ALL DIE HERE!

        w1_col = [ir.ld_s(ir.iadd(str(off_wa1 + r * 4), c_i)) for r in range(4)]
        a1_my = []
        for m in range(3):
            xm1 = [ir.fmul(ld_mb(10 + m * 4 + r), invp_b) for r in range(4)]
            a1_my.append(ir.dot4(xm1, w1_col))
        a1_s = [[bcast4(a1_my[m], j) for j in range(4)] for m in range(3)]
        ax, ay, az = a1_my[0], a1_my[1], a1_my[2]

    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))

    def load_sym_row(off0: int, diag_sc: str, off_sc: str, step: int = 1) -> List[str]:
        row = []
        for col in range(4):
            ks_t = tri_cols[col]
            col_idx = sel4_i32(off0 + ks_t[0] * step, off0 + ks_t[1] * step, off0 + ks_t[2] * step, off0 + ks_t[3] * step)
            sc = sel4_f32(
                diag_sc if col == 0 else off_sc, diag_sc if col == 1 else off_sc,
                diag_sc if col == 2 else off_sc, diag_sc if col == 3 else off_sc,
            )
            row.append(ir.fmul(sc, ld_ddb_dyn(col_idx)))
        return row

    def q_to_p(M00, M11, M22, M01, M12, M02):
        return [
            ir.fmul(M01, f32_lit(INV_S2)), ir.fmul(M12, f32_lit(INV_S2)),
            ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
            ir.fmul(M02, f32_lit(INV_S2)), ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2)),
        ]

    # G1 + probes 0 & 1 -> da1_c[0..2] + IMMEDIATELY collapsed (dpm, dp4, dqm, dq4) (4 regs vs 20!)
    S1_r = load_sym_row(8, f32_lit(2.0), f32_lit(S2), 1)
    da1_c = [ir.dot4(a1_s[m], S1_r) for m in range(3)]
    dpm = dp4 = dqm = dq4 = zero
    for b_idx in (0, 1):
        if cached_rof_off >= 0:
            pb0 = 2 if b_idx == 0 else 7
            pv = [ir.ld_s(ir.iadd(cb_r, str(pb0 + k))) for k in range(5)]
        else:
            pv = pv_s if b_idx == 0 else qv_s
        Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4]))
        Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
        Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2])
        Q01 = ir.fmul(f32_lit(INV_S2), pv[0]); Q12 = ir.fmul(f32_lit(INV_S2), pv[1]); Q02 = ir.fmul(f32_lit(INV_S2), pv[3])
        qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
        Cm_r = load_sym_row(28 + b_idx, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2)
        dqc = ir.fmul(f32_lit(2.0), ld_ddb_dyn(ir.iadd(str(52 + b_idx * 4), c_i)))
        cx = ir.dot4(Cm_r, a1_s[0]); cy = ir.dot4(Cm_r, a1_s[1]); cz = ir.dot4(Cm_r, a1_s[2])
        tx = ir.fma(dqc, qx, cx); ty = ir.fma(dqc, qy, cy); tz = ir.fma(dqc, qz, cz)
        da1_c[0] = ir.fadd(da1_c[0], ir.dot3(Q00, Q01, Q02, tx, ty, tz))
        da1_c[1] = ir.fadd(da1_c[1], ir.dot3(Q01, Q11, Q12, tx, ty, tz))
        da1_c[2] = ir.fadd(da1_c[2], ir.dot3(Q02, Q12, Q22, tx, ty, tz))
        ux = ir.fma(f32_lit(0.5), cx, ir.fmul(dqc, qx))
        uy = ir.fma(f32_lit(0.5), cy, ir.fmul(dqc, qy))
        uz = ir.fma(f32_lit(0.5), cz, ir.fmul(dqc, qz))
        dqs = [
            ir.fmul(ux, ax), ir.fmul(uy, ay), ir.fmul(uz, az),
            ir.fma(ux, ay, ir.fmul(uy, ax)), ir.fma(uy, az, ir.fmul(uz, ay)), ir.fma(ux, az, ir.fmul(uz, ax)),
        ]
        q_red = [ir.shfl_sum4(dqs[k]) for k in range(6)]
        dp_b = q_to_p(*q_red)
        if b_idx == 0:
            dpm = sel4_f32(dp_b[0], dp_b[1], dp_b[2], dp_b[3]); dp4 = dp_b[4]
        else:
            dqm = sel4_f32(dp_b[0], dp_b[1], dp_b[2], dp_b[3]); dq4 = dp_b[4]
    # a1_s[12], ax, ay, az, pv/qv ALL DIE HERE!

    # dx1 -> stream 1 component m at a time (only 4 bcast regs instead of 12!) -> store dm_out[12..23] + dot_p_c!
    w1_row = [ir.ld_s(ir.iadd(str(off_wa1), ir.iadd(ir.ishl(c_i, "2"), str(j)))) for j in range(4)]
    dx1_vals = []
    dot_p_c = zero
    for m in range(3):
        da1_m = [bcast4(da1_c[m], j) for j in range(4)]
        dx1_mc = ir.dot4(da1_m, w1_row)
        dx1_vals.append(ir.fmul(dx1_mc, invp_b))
        dot_p_c = ir.fma(dx1_mc, ir.fmul(ld_mb_dyn(ir.iadd(str(10 + m * 4), c_i)), invp_b), dot_p_c)
    ir.emit(f"  br i1 {ok_b}, label %rbs_st1, label %rbs_st1e")
    ir.emit("rbs_st1:")
    for m in range(3):
        ir.st_g("%dm_out", ir.iadd(aos_b, ir.zext64(ir.iadd(str(12 + m * 4), c_i)), "i64"), dx1_vals[m])
    ir.emit("  br label %rbs_st1e")
    ir.emit("rbs_st1e:")
    # da1_c, w1_row, dx1_vals ALL DIE HERE!

    # 3. Phase 3: Ultra-Low-Reg Streamed b222 backward (accumulates directly into 4 scalars dpm/dp4/dqm/dq4!)
    pv_b3 = [ir.ld_s(ir.iadd(cb_r, str(2 + k))) for k in range(5)] if cached_rof_off >= 0 else pv_s
    db0 = ld_ddb(48); db1 = ir.fmul(f32_lit(S3), ld_ddb(49))
    pp = _b222_B_ir(ir, pv_b3, pv_b3)
    pp_m = sel4_f32(pp[0], pp[1], pp[2], pp[3])
    dpm = ir.fma(ir.fmul(f32_lit(3.0), db0), pp_m, dpm)
    dp4 = ir.fma(ir.fmul(f32_lit(3.0), db0), pp[4], dp4)
    dqm = ir.fma(db1, pp_m, dqm)
    dq4 = ir.fma(db1, pp[4], dq4)

    qv_b3 = [ir.ld_s(ir.iadd(cb_r, str(7 + k))) for k in range(5)] if cached_rof_off >= 0 else qv_s
    db2 = ir.fmul(f32_lit(S3), ld_ddb(50))
    pq = _b222_B_ir(ir, pv_b3, qv_b3)
    pq_m = sel4_f32(pq[0], pq[1], pq[2], pq[3])
    dpm = ir.fma(ir.fmul(f32_lit(2.0), db1), pq_m, dpm)
    dp4 = ir.fma(ir.fmul(f32_lit(2.0), db1), pq[4], dp4)
    dqm = ir.fma(ir.fmul(f32_lit(2.0), db2), pq_m, dqm)
    dq4 = ir.fma(ir.fmul(f32_lit(2.0), db2), pq[4], dq4)

    db3 = ld_ddb(51)
    qq = _b222_B_ir(ir, qv_b3, qv_b3)
    qq_m = sel4_f32(qq[0], qq[1], qq[2], qq[3])
    dpm = ir.fma(db2, qq_m, dpm)
    dp4 = ir.fma(db2, qq[4], dp4)
    dqm = ir.fma(ir.fmul(f32_lit(3.0), db3), qq_m, dqm)
    dq4 = ir.fma(ir.fmul(f32_lit(3.0), db3), qq[4], dq4)
    # pv_b3, qv_b3, db0..3, pp/pq/qq ALL DIE! Only (dpm, dp4, dqm, dq4) = 4 regs survive!

    # 4. Phase 4: Streamed G2 row-by-row (ZERO 10-reg G2 array!) -> m=0..3 -> store -> m=4 -> store!
    wp0_b = [ir.ld_s_const(off_wp2 + r * 2) for r in range(4)]
    wp1_b = [ir.ld_s_const(off_wp2 + r * 2 + 1) for r in range(4)]
    g2_cols = ((18, 19, 20, 21), (19, 22, 23, 24), (20, 23, 25, 26), (21, 24, 26, 27))

    def _g2_dot_row(vec4: List[str], row_k: int) -> str:
        cols_k = g2_cols[row_k]
        acc_g = ir.fmul(vec4[0], ir.fmul(f32_lit(2.0 if row_k == 0 else S2), ld_ddb(cols_k[0])))
        for j in range(1, 4):
            acc_g = ir.fma(vec4[j], ir.fmul(f32_lit(2.0 if row_k == j else S2), ld_ddb(cols_k[j])), acc_g)
        return acc_g

    if cached_rof_off >= 0:
        xm2 = list(_ld_s4(ir, ir.iadd(cb_r, ir.iadd("24", ir.ishl(c_i, "2")))))
        a2m = list(_ld_s4(ir, ir.iadd(cb_r, ir.iadd("44", ir.ishl(c_i, "2")))))
    elif tmp_sram_off >= 0:
        xm2 = list(_ld_s4(ir, ir.iadd(tb_r, ir.ishl(c_i, "2"))))
        a2m = list(_ld_s4(ir, ir.iadd(tb_r, ir.iadd("20", ir.ishl(c_i, "2")))))
    else:
        m2_b = ir.iadd("22", ir.ishl(c_i, "2"))
        xm2 = [ir.fmul(ld_mb_dyn(m2_b if k == 0 else ir.iadd(m2_b, str(k))), invp_b) for k in range(4)]
        a2m = _align4_s(ir, xm2, off_wa2)

    da2_m = [ir.fma(dqm, wp1_b[k], ir.fma(dpm, wp0_b[k], _g2_dot_row(a2m, k))) for k in range(4)]
    dx2_m = _align4_T_s(ir, da2_m, off_wa2)
    dp_tot = dot_p_c
    for k in range(4):
        dp_tot = ir.fma(dx2_m[k], xm2[k], dp_tot)
    ir.emit(f"  br i1 {ok_b}, label %rbs_st2, label %rbs_st2e")
    ir.emit("rbs_st2:")
    ir.st_g4("%dm_out", ir.iadd(aos_b, ir.zext64(ir.iadd("24", ir.ishl(c_i, "2"))), "i64"), *[ir.fmul(dx2_m[k], invp_b) for k in range(4)])
    ir.emit("  br label %rbs_st2e")
    ir.emit("rbs_st2e:")
    # xm2, a2m, da2_m, dx2_m, dpm, dqm ALL DIE BEFORE m=4!

    if cached_rof_off >= 0:
        xm4 = list(_ld_s4(ir, ir.iadd(cb_r, "40")))
        a2_4 = list(_ld_s4(ir, ir.iadd(cb_r, "60")))
    elif tmp_sram_off >= 0:
        xm4 = list(_ld_s4(ir, ir.iadd(tb_r, "16")))
        a2_4 = list(_ld_s4(ir, ir.iadd(tb_r, "36")))
    else:
        xm4 = [ir.fmul(ld_mb(38 + k), invp_b) for k in range(4)]
        a2_4 = _align4_s(ir, xm4, off_wa2)
    da2_4 = [ir.fma(dq4, wp1_b[k], ir.fma(dp4, wp0_b[k], _g2_dot_row(a2_4, k))) for k in range(4)]
    dx2_4 = _align4_T_s(ir, da2_4, off_wa2)
    dp_m4 = zero
    for k in range(4):
        dp_m4 = ir.fma(dx2_4[k], xm4[k], dp_m4)
    dp_lane = ir.fadd(dp_tot, ir.sel(is_c0, dp_m4, zero))
    dp_sum = ir.shfl_sum4(dp_lane)
    dm1_v = ir.fmul(ir.fma(ir.fneg(dp_sum), invp_b, ld_ddb(61)), ir.fmul(f32_lit(0.5), invp_b))

    ir.emit(f"  br i1 {ir.iand(ok_b, is_c0, 'i1')}, label %rbs_st4, label %{done_lbl}")
    ir.emit("rbs_st4:")
    ir.st_g4("%dm_out", ir.iadd(aos_b, "40", "i64"), *[ir.fmul(dx2_4[k], invp_b) for k in range(4)])
    ir.st_g4("%dm_out", aos_b, dm0_val, dm1_v, zero, zero)
    ir.emit(f"  br label %{done_lbl}")
    ir.emit(f"{done_lbl}:")


def _emit_load_rob_consts(ir: MtgpuIR, tid: str, tid64: str, off_wa1: int, off_wa2: int, off_wp2: int, off_istd: int):
    for src_ptr, dst, n_el, add_eye in (("%wa1", off_wa1, 16, True), ("%wa2", off_wa2, 16, True), ("%wp2", off_wp2, 8, False)):
        lt = ir.lbl("rc"); le = ir.lbl("rce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v)
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
    lt_i = ir.lbl("ri"); le_i = ir.lbl("rie")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %{lt_i}, label %{le_i}")
    ir.emit(f"{lt_i}:")
    ir.st_s(ir.iadd(tid, str(off_istd)), ir.ld_g("%inv_std", tid64))
    ir.emit(f"  br label %{le_i}")
    ir.emit(f"{le_i}:")


_FIT_ROB_ARGS = [
    "ptr addrspace(1) readonly %desc",
    "ptr addrspace(1) readonly %moments",
    "ptr addrspace(1) readonly %wa1",
    "ptr addrspace(1) readonly %wa2",
    "ptr addrspace(1) readonly %wp2",
    "ptr addrspace(1) readonly %inv_std",
    "ptr addrspace(1) readonly %w0", "ptr addrspace(1) readonly %b0",
    "ptr addrspace(1) readonly %w1", "ptr addrspace(1) readonly %b1",
    "ptr addrspace(1) readonly %w2", "ptr addrspace(1) readonly %b2",
    "ptr addrspace(1) readonly %w3",
    "ptr addrspace(1) readonly %w2T", "ptr addrspace(1) readonly %w1T", "ptr addrspace(1) readonly %w0T",
    "ptr addrspace(1) writeonly %dm_out",
    "i32 %N",
]


def emit_fit_rob_ks16_m4_ir(fn_name: str = "fit_rob_ks16_m4") -> Tuple[str, int, int]:
    """2-in-1 Zero-Barrier `fit_ks16_v4_m4 + roba_shfl` (28,160 B SMEM, 384 thr, ZERO d_desc HBM!) for A01-S (576)."""
    STRIDE_BUF = 384
    OFF_BUFA, OFF_BUFB, OFF_RED = 0, STRIDE_BUF, 2 * STRIDE_BUF
    OFF_C = 18 * STRIDE_BUF  # 6912
    OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD = OFF_C, OFF_C + 16, OFF_C + 32, OFF_C + 40
    SMEM_BYTES = (OFF_C + 128) * 4  # 28,160 B

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _FIT_ROB_ARGS, maxntidx=384)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, "2"); n64 = ir.sext64("%N")

    _emit_load_rob_consts(ir, tid, tid64, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD)

    ks = ir.tmp("ks"); cg = ir.tmp("cg")
    ir.emit(f"  {ks} = udiv i32 {tid}, 24")
    ir.emit(f"  {cg} = urem i32 {tid}, 24")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0)
    k_start = ir.imul(ks, "6")
    red_slice_base = ir.iadd(str(OFF_RED), ir.iadd(ir.imul(ks, str(STRIDE_BUF)), ir.ishl(c0, "2")))
    ch_r = ir.ilshr(tid, "2"); m_r = ir.iand(tid, "3"); ch_r64 = ir.zext64(ch_r)
    atom_r = ir.iadd(base_n, m_r); ok_r = ir.icmp("slt", atom_r, "%N")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '288')}, label %ld_d, label %ld_d_e")
    ir.emit("ld_d:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', ch_r, '70'), ok_r, 'i1')}, label %ld_t, label %ld_f")
    ir.emit("ld_t:")
    dv = ir.ld_g("%desc", ir.iadd(ir.imul(ch_r64, n64, "i64"), ir.sext64(atom_r), "i64"))
    ir.emit("  br label %ld_m")
    ir.emit("ld_f:")
    ir.emit("  br label %ld_m")
    ir.emit("ld_m:")
    dval = ir.tmp("dv"); ir.emit(f"  {dval} = phi float [ {dv}, %ld_t ], [ {zero}, %ld_f ]")
    ir.st_s(tid, dval)
    ir.emit("  br label %ld_d_e")
    ir.emit("ld_d_e:")
    ir.syncthreads()

    b0_r = ir.ld_g("%b0", ch_r64); b1_r = ir.ld_g("%b1", ch_r64)
    b2_r = ir.ld_g("%b2", ch_r64); w3_r = ir.ld_g("%w3", ch_r64)

    def matmul_ks16(tag: str, w_arg: str, K: int, src_buf: int, init_r: str) -> str:
        n_act = K // 6; sb = src_buf * STRIDE_BUF
        if n_act < 16:
            ir.emit(f"  br i1 {ir.icmp('ult', ks, str(n_act))}, label %{tag}_go, label %{tag}_sync")
            ir.emit(f"{tag}_go:")
        wvs = [ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(k_start if u == 0 else ir.iadd(k_start, str(u))), "96", "i64"), c0_64, "i64")) for u in range(6)]
        acc = [[zero]*4 for _ in range(4)]
        for u in range(6):
            ku = k_start if u == 0 else ir.iadd(k_start, str(u))
            s_off = ir.ishl(ku, "2")
            if sb != 0: s_off = ir.iadd(s_off, str(sb))
            xm = _ld_s4(ir, s_off); wu = wvs[u]
            for j in range(4):
                for m in range(4):
                    acc[j][m] = ir.fmul(wu[j], xm[m]) if u == 0 else ir.fma(wu[j], xm[m], acc[j][m])
        for j in range(4):
            _st_s4(ir, red_slice_base if j == 0 else ir.iadd(red_slice_base, str(j*4)), *acc[j])
        if n_act < 16:
            ir.emit(f"  br label %{tag}_sync"); ir.emit(f"{tag}_sync:")
        ir.syncthreads()
        cur = [ir.ld_s(ir.iadd(tid, str(OFF_RED + k_s * STRIDE_BUF))) for k_s in range(n_act)]
        while len(cur) > 1:
            cur = [ir.fadd(cur[i], cur[i+1]) if i + 1 < len(cur) else cur[i] for i in range(0, len(cur), 2)]
        return cur[0] if init_r == zero else ir.fadd(init_r, cur[0])

    z0 = matmul_ks16("l0", "%w0", 72, 0, b0_r); h0, ds0 = _silu_dsilu(ir, z0)
    ir.st_s(ir.iadd(tid, str(STRIDE_BUF)), h0); ir.syncthreads()
    z1 = matmul_ks16("l1", "%w1", 96, 1, b1_r); s1, ds1 = _silu_dsilu(ir, z1)
    ir.st_s(tid, ir.fadd(h0, s1)); ir.syncthreads()
    z2 = matmul_ks16("l2", "%w2", 96, 0, b2_r); _, ds2 = _silu_dsilu(ir, z2)
    ir.st_s(ir.iadd(tid, str(STRIDE_BUF)), ir.fmul(w3_r, ds2)); ir.syncthreads()
    dh1 = matmul_ks16("b2", "%w2T", 96, 1, w3_r)
    ir.st_s(tid, ir.fmul(dh1, ds1)); ir.syncthreads()
    dh0 = matmul_ks16("b1", "%w1T", 96, 0, dh1)
    ir.st_s(ir.iadd(tid, str(STRIDE_BUF)), ir.fmul(dh0, ds0)); ir.syncthreads()
    dd = matmul_ks16("b0", "%w0T", 96, 1, zero)
    ir.st_s(tid, dd); ir.syncthreads()

    emit_roba4t_shfl(ir, tid, base_n, n64, 4, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, False, 0, False, "done")
    ir.end_kernel()
    return ir.finish(), 384, SMEM_BYTES


def emit_fit_rob_ks4_m16_ir(fn_name: str = "fit_rob_ks4_m16") -> Tuple[str, int, int]:
    """2-in-1 Zero-Barrier `fit_ks4_m16 + roba_shfl` (31,232 B SMEM < 32 KB, 384 thr!) for G06-M, A01-M, A08-M."""
    STRIDE_BUF = 1536
    OFF_BUFA = 0
    OFF_C = 5 * STRIDE_BUF  # 7680
    OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD = OFF_C, OFF_C + 16, OFF_C + 32, OFF_C + 40
    SMEM_BYTES = (OFF_C + 128) * 4  # 31,232 B

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _FIT_ROB_ARGS, maxntidx=384)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, "4"); n64 = ir.sext64("%N")

    _emit_load_rob_consts(ir, tid, tid64, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD)

    ks = ir.tmp("ks"); rem = ir.tmp("rem"); mg = ir.tmp("mg"); cg = ir.tmp("cg")
    ir.emit(f"  {ks} = udiv i32 {tid}, 96")
    ir.emit(f"  {rem} = urem i32 {tid}, 96")
    ir.emit(f"  {mg} = udiv i32 {rem}, 24")
    ir.emit(f"  {cg} = urem i32 {rem}, 24")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0); m0 = ir.ishl(mg, "2")
    is_ks0 = ir.icmp("eq", ks, "0")
    red_k_base = ir.imul(ir.iadd(ks, "1"), str(STRIDE_BUF))

    ch_r = ir.ilshr(tid, "2"); mg_r = ir.iand(tid, "3"); ch_r64 = ir.zext64(ch_r)
    m_r0 = ir.ishl(mg_r, "2"); rm_off = ir.iadd(ir.ishl(ch_r, "4"), m_r0)
    a_ok_r = [ir.icmp("slt", ir.iadd(base_n, ir.iadd(m_r0, str(m))), "%N") for m in range(4)]

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '288')}, label %ld_d, label %ld_d_e")
    ir.emit("ld_d:")
    ch_lt70 = ir.icmp("ult", ch_r, "70")
    d_row = ir.iadd(ir.imul(ch_r64, n64, "i64"), ir.sext64(ir.iadd(base_n, m_r0)), "i64")
    dvs = []
    for m in range(4):
        ir.emit(f"  br i1 {ir.iand(ch_lt70, a_ok_r[m], 'i1')}, label %ldt_{m}, label %ldf_{m}")
        ir.emit(f"ldt_{m}:"); dv = ir.ld_g("%desc", d_row if m == 0 else ir.iadd(d_row, str(m), "i64")); ir.emit(f"  br label %lde_{m}")
        ir.emit(f"ldf_{m}:"); ir.emit(f"  br label %lde_{m}")
        ir.emit(f"lde_{m}:"); v = ir.tmp("dv"); ir.emit(f"  {v} = phi float [ {dv}, %ldt_{m} ], [ {zero}, %ldf_{m} ]"); dvs.append(v)
    _st_s4(ir, rm_off, *dvs)
    ir.emit("  br label %ld_d_e")
    ir.emit("ld_d_e:")
    ir.syncthreads()

    b0_r = ir.ld_g("%b0", ch_r64); b1_r = ir.ld_g("%b1", ch_r64)
    b2_r = ir.ld_g("%b2", ch_r64); w3_r = ir.ld_g("%w3", ch_r64)

    def matmul_ks4(tag: str, w_arg: str, K: int, src_buf: int, dst_buf: int, init_4: List[str]) -> List[str]:
        chunk_k = K // 4; unroll = 6
        sb = src_buf * STRIDE_BUF; db = dst_buf * STRIDE_BUF
        k_start = ir.imul(ks, str(chunk_k)); k_end = ir.iadd(k_start, str(chunk_k))
        ir.emit(f"  br label %{tag}_pre"); ir.emit(f"{tag}_pre:"); ir.emit(f"  br label %{tag}_lp"); ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ {k_start}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4): ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        kus, wvs = [], []
        for u in range(unroll):
            ku = kp if u == 0 else ir.iadd(kp, str(u)); kus.append(ku)
            wvs.append(ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64")))
        cur = [list(r) for r in ap]
        for u in range(unroll):
            s_off = ir.iadd(ir.ishl(kus[u], "4"), m0)
            if sb != 0: s_off = ir.iadd(s_off, str(sb))
            xm = _ld_s4(ir, s_off); wu = wvs[u]
            nxt = [[None]*4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an[j][m] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_st")
        ir.emit(f"{tag}_st:")
        slb = ir.sel(is_ks0, str(db), red_k_base, "i32")
        for j in range(4):
            cj = c0 if j == 0 else ir.iadd(c0, str(j))
            _st_s4(ir, ir.iadd(slb, ir.iadd(ir.ishl(cj, "4"), m0)), *an[j])
        ir.syncthreads()
        p0 = _ld_s4(ir, rm_off if db == 0 else ir.iadd(rm_off, str(db)))
        p1 = _ld_s4(ir, ir.iadd(rm_off, str(2 * STRIDE_BUF)))
        p2 = _ld_s4(ir, ir.iadd(rm_off, str(3 * STRIDE_BUF)))
        p3 = _ld_s4(ir, ir.iadd(rm_off, str(4 * STRIDE_BUF)))
        out4 = []
        for m in range(4):
            sm = ir.fadd(ir.fadd(p0[m], p1[m]), ir.fadd(p2[m], p3[m]))
            out4.append(sm if init_4[m] == zero else ir.fadd(init_4[m], sm))
        return out4

    z0 = matmul_ks4("l0", "%w0", 72, 0, 1, [b0_r]*4)
    h0, ds0 = [], []
    for m in range(4): s, ds = _silu_dsilu(ir, z0[m]); h0.append(s); ds0.append(ds)
    _st_s4(ir, ir.iadd(rm_off, str(STRIDE_BUF)), *h0); ir.syncthreads()
    z1 = matmul_ks4("l1", "%w1", 96, 1, 0, [b1_r]*4)
    h1, ds1 = [], []
    for m in range(4): s, ds = _silu_dsilu(ir, z1[m]); h1.append(ir.fadd(h0[m], s)); ds1.append(ds)
    _st_s4(ir, rm_off, *h1); ir.syncthreads()
    z2 = matmul_ks4("l2", "%w2", 96, 0, 1, [b2_r]*4)
    dz2 = [ir.fmul(w3_r, _silu_dsilu(ir, z2[m])[1]) for m in range(4)]
    _st_s4(ir, ir.iadd(rm_off, str(STRIDE_BUF)), *dz2); ir.syncthreads()
    dh1 = matmul_ks4("b2", "%w2T", 96, 1, 0, [w3_r]*4)
    _st_s4(ir, rm_off, *[ir.fmul(dh1[m], ds1[m]) for m in range(4)]); ir.syncthreads()
    dh0 = matmul_ks4("b1", "%w1T", 96, 0, 1, dh1)
    _st_s4(ir, ir.iadd(rm_off, str(STRIDE_BUF)), *[ir.fmul(dh0[m], ds0[m]) for m in range(4)]); ir.syncthreads()
    dd = matmul_ks4("b0", "%w0T", 96, 1, 0, [zero]*4)
    _st_s4(ir, rm_off, *dd); ir.syncthreads()

    emit_roba4t_shfl(ir, tid, base_n, n64, 16, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, False, 0, False, "done")
    ir.end_kernel()
    return ir.finish(), 384, SMEM_BYTES


def emit_fit_rob_ks2_m16_ir(fn_name: str = "fit_rob_ks2_m16") -> Tuple[str, int, int]:
    """2-in-1 Zero-Barrier `fit_ks2_m16_u6 + roba_shfl` (**18,944 B SMEM**, 192 thr!) for G06-L, A08-L, A01-L."""
    STRIDE_BUF = 1536
    OFF_BUFA = 0
    OFF_C = 3 * STRIDE_BUF  # 4608
    OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD = OFF_C, OFF_C + 16, OFF_C + 32, OFF_C + 40
    SMEM_BYTES = (OFF_C + 128) * 4  # 18,944 B

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _FIT_ROB_ARGS, maxntidx=192)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, "4"); n64 = ir.sext64("%N")

    _emit_load_rob_consts(ir, tid, tid64, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD)

    ks = ir.tmp("ks"); rem = ir.tmp("rem"); mg = ir.tmp("mg"); cg = ir.tmp("cg")
    ir.emit(f"  {ks} = udiv i32 {tid}, 96")
    ir.emit(f"  {rem} = urem i32 {tid}, 96")
    ir.emit(f"  {mg} = udiv i32 {rem}, 24")
    ir.emit(f"  {cg} = urem i32 {rem}, 24")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0); m0 = ir.ishl(mg, "2")
    is_ks0 = ir.icmp("eq", ks, "0")

    ch_r = ir.ilshr(tid, "1"); half = ir.iand(tid, "1"); ch_r64 = ir.zext64(ch_r)
    m_r0 = ir.ishl(half, "3")
    rm_off0 = ir.iadd(ir.ishl(ch_r, "4"), m_r0)
    rm_off1 = ir.iadd(rm_off0, "4")
    a_ok = [ir.icmp("slt", ir.iadd(base_n, ir.iadd(m_r0, str(m))), "%N") for m in range(8)]

    ir.emit(f"  br i1 {ir.icmp('ult', ch_r, '72')}, label %ld_d, label %ld_d_e")
    ir.emit("ld_d:")
    ch_lt70 = ir.icmp("ult", ch_r, "70")
    d_row = ir.iadd(ir.imul(ch_r64, n64, "i64"), ir.sext64(ir.iadd(base_n, m_r0)), "i64")
    dvs = []
    for m in range(8):
        ir.emit(f"  br i1 {ir.iand(ch_lt70, a_ok[m], 'i1')}, label %ldt_{m}, label %ldf_{m}")
        ir.emit(f"ldt_{m}:"); dv = ir.ld_g("%desc", d_row if m == 0 else ir.iadd(d_row, str(m), "i64")); ir.emit(f"  br label %lde_{m}")
        ir.emit(f"ldf_{m}:"); ir.emit(f"  br label %lde_{m}")
        ir.emit(f"lde_{m}:"); v = ir.tmp("dv"); ir.emit(f"  {v} = phi float [ {dv}, %ldt_{m} ], [ {zero}, %ldf_{m} ]"); dvs.append(v)
    _st_s4(ir, rm_off0, *dvs[:4]); _st_s4(ir, rm_off1, *dvs[4:])
    ir.emit("  br label %ld_d_e")
    ir.emit("ld_d_e:")
    ir.syncthreads()

    b0_r = ir.ld_g("%b0", ch_r64); b1_r = ir.ld_g("%b1", ch_r64)
    b2_r = ir.ld_g("%b2", ch_r64); w3_r = ir.ld_g("%w3", ch_r64)

    def matmul_ks2(tag: str, w_arg: str, K: int, src_buf: int, dst_buf: int, init_8: List[str]) -> List[str]:
        chunk_k = K // 2; u_step = 6
        sb = src_buf * STRIDE_BUF; db = dst_buf * STRIDE_BUF
        k_start = ir.imul(ks, str(chunk_k)); k_end = ir.iadd(k_start, str(chunk_k))
        ir.emit(f"  br label %{tag}_pre"); ir.emit(f"{tag}_pre:"); ir.emit(f"  br label %{tag}_lp"); ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ {k_start}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4): ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        kus, wvs = [], []
        for u in range(u_step):
            ku = kp if u == 0 else ir.iadd(kp, str(u)); kus.append(ku)
            wvs.append(ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64")))
        cur = [list(r) for r in ap]
        for u in range(u_step):
            s_off = ir.iadd(ir.ishl(kus[u], "4"), m0)
            if sb != 0: s_off = ir.iadd(s_off, str(sb))
            xm = _ld_s4(ir, s_off); wu = wvs[u]
            nxt = [[None]*4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an[j][m] if u == u_step - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {u_step}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_st")
        ir.emit(f"{tag}_st:")
        slb = ir.sel(is_ks0, str(db), str(2 * STRIDE_BUF), "i32")
        for j in range(4):
            cj = c0 if j == 0 else ir.iadd(c0, str(j))
            _st_s4(ir, ir.iadd(slb, ir.iadd(ir.ishl(cj, "4"), m0)), *an[j])
        ir.syncthreads()
        p0a = _ld_s4(ir, rm_off0 if db == 0 else ir.iadd(rm_off0, str(db)))
        p1a = _ld_s4(ir, ir.iadd(rm_off0, str(2 * STRIDE_BUF)))
        p0b = _ld_s4(ir, rm_off1 if db == 0 else ir.iadd(rm_off1, str(db)))
        p1b = _ld_s4(ir, ir.iadd(rm_off1, str(2 * STRIDE_BUF)))
        out8 = []
        for m in range(4):
            sm = ir.fadd(p0a[m], p1a[m]); out8.append(sm if init_8[m] == zero else ir.fadd(init_8[m], sm))
        for m in range(4):
            sm = ir.fadd(p0b[m], p1b[m]); out8.append(sm if init_8[4+m] == zero else ir.fadd(init_8[4+m], sm))
        return out8

    z0 = matmul_ks2("l0", "%w0", 72, 0, 1, [b0_r]*8)
    h0, ds0 = [], []
    for m in range(8): s, ds = _silu_dsilu(ir, z0[m]); h0.append(s); ds0.append(ds)
    _st_s4(ir, ir.iadd(rm_off0, str(STRIDE_BUF)), *h0[:4]); _st_s4(ir, ir.iadd(rm_off1, str(STRIDE_BUF)), *h0[4:]); ir.syncthreads()
    z1 = matmul_ks2("l1", "%w1", 96, 1, 0, [b1_r]*8)
    h1, ds1 = [], []
    for m in range(8): s, ds = _silu_dsilu(ir, z1[m]); h1.append(ir.fadd(h0[m], s)); ds1.append(ds)
    _st_s4(ir, rm_off0, *h1[:4]); _st_s4(ir, rm_off1, *h1[4:]); ir.syncthreads()
    z2 = matmul_ks2("l2", "%w2", 96, 0, 1, [b2_r]*8)
    dz2 = [ir.fmul(w3_r, _silu_dsilu(ir, z2[m])[1]) for m in range(8)]
    _st_s4(ir, ir.iadd(rm_off0, str(STRIDE_BUF)), *dz2[:4]); _st_s4(ir, ir.iadd(rm_off1, str(STRIDE_BUF)), *dz2[4:]); ir.syncthreads()
    dh1 = matmul_ks2("b2", "%w2T", 96, 1, 0, [w3_r]*8)
    dz1 = [ir.fmul(dh1[m], ds1[m]) for m in range(8)]
    _st_s4(ir, rm_off0, *dz1[:4]); _st_s4(ir, rm_off1, *dz1[4:]); ir.syncthreads()
    dh0 = matmul_ks2("b1", "%w1T", 96, 0, 1, dh1)
    dz0 = [ir.fmul(dh0[m], ds0[m]) for m in range(8)]
    _st_s4(ir, ir.iadd(rm_off0, str(STRIDE_BUF)), *dz0[:4]); _st_s4(ir, ir.iadd(rm_off1, str(STRIDE_BUF)), *dz0[4:]); ir.syncthreads()
    dd = matmul_ks2("b0", "%w0T", 96, 1, 0, [zero]*8)
    _st_s4(ir, rm_off0, *dd[:4]); _st_s4(ir, rm_off1, *dd[4:]); ir.syncthreads()

    emit_roba4t_shfl(ir, tid, base_n, n64, 16, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, False, 0, False, "done")
    ir.end_kernel()
    return ir.finish(), 192, SMEM_BYTES


def emit_fit_rob_ks_shfl_ir(fn_name: str, M: int = 8, K_SPLIT: int = 4, unroll: int = 6) -> Tuple[str, int, int]:
    """2-in-1 Ultra-Low-SMEM 6-Barrier Warp-Shuffle `fit_ks_shfl + roba_shfl` (ZERO d_desc HBM, ZERO roba launch!):
    - `fit_rob_ks4_shfl_m8`  (M=8,  KS=4, 192 thr,  6,656 B SMEM): for A01-M (1944) & A08-M (2048)!
    - `fit_rob_ks2_shfl_m16` (M=16, KS=2, 192 thr, 12,800 B SMEM): for G06-L (3456)!
    Args (18): identical `_FIT_ROB_ARGS`.
    """
    assert M in (8, 16) and K_SPLIT in (2, 4)
    n_mg = M // 4
    n_pairs = n_mg * 24
    n_threads = n_pairs * K_SPLIT  # 192
    sh_m = {8: "3", 16: "4"}[M]
    sh_ks = {2: "1", 4: "2"}[K_SPLIT]
    stride_buf = 96 * M
    OFF_BUFA = 0
    OFF_C = 2 * stride_buf
    OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD = OFF_C, OFF_C + 16, OFF_C + 32, OFF_C + 40
    smem_bytes = (OFF_C + 128) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _FIT_ROB_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N")

    _emit_load_rob_consts(ir, tid, tid64, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD)

    ks = ir.iand(tid, str(K_SPLIT - 1))
    pair_id = ir.ilshr(tid, sh_ks)
    mg = ir.tmp("mg"); cg = ir.tmp("cg")
    ir.emit(f"  {mg} = udiv i32 {pair_id}, 24")
    ir.emit(f"  {cg} = urem i32 {pair_id}, 24")
    xor0 = "1"; xor1 = "2"
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0)
    m0 = ir.ishl(mg, "2")

    tot_d = 72 * M
    n_it_d = (tot_d + n_threads - 1) // n_threads
    for it in range(n_it_d):
        lin = tid if it == 0 else ir.iadd(tid, str(it * n_threads))
        in_d = ir.icmp("ult", lin, str(tot_d)) if (it + 1) * n_threads > tot_d else None
        rr = ir.ilshr(lin, sh_m); mm = ir.iand(lin, str(M - 1))
        am = ir.iadd(base_n, mm)
        lt = f"ldt_{it}"; lf = f"ldf_{it}"; le = f"lde_{it}"
        cond = ir.iand(ir.icmp("ult", rr, "70"), ir.icmp("slt", am, "%N"), "i1")
        if in_d is not None:
            cond = ir.iand(in_d, cond, "i1")
        ir.emit(f"  br i1 {cond}, label %{lt}, label %{lf}")
        ir.emit(f"{lt}:")
        dv = ir.ld_g("%desc", ir.iadd(ir.imul(ir.zext64(rr), n64, "i64"), ir.sext64(am), "i64"))
        ir.emit(f"  br label %{le}")
        ir.emit(f"{lf}:")
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
        val = ir.tmp("dv")
        ir.emit(f"  {val} = phi float [ {dv}, %{lt} ], [ {zero}, %{lf} ]")
        if in_d is not None:
            ls = f"lds_{it}"; lse = f"ldse_{it}"
            ir.emit(f"  br i1 {in_d}, label %{ls}, label %{lse}")
            ir.emit(f"{ls}:")
            ir.st_s(lin, val)
            ir.emit(f"  br label %{lse}")
            ir.emit(f"{lse}:")
        else:
            ir.st_s(lin, val)
    ir.syncthreads()

    if K_SPLIT == 2:
        my_c0 = ir.iadd(c0, ir.ishl(ks, "1"))
        my_cs = [my_c0, ir.iadd(my_c0, "1")]
    else:
        my_cs = [ir.iadd(c0, ks)]

    b0_my = [ir.ld_g("%b0", ir.zext64(c)) for c in my_cs]
    b1_my = [ir.ld_g("%b1", ir.zext64(c)) for c in my_cs]
    b2_my = [ir.ld_g("%b2", ir.zext64(c)) for c in my_cs]
    w3_my = [ir.ld_g("%w3", ir.zext64(c)) for c in my_cs]

    def st_my_buf(dst_buf: int, vals):
        bb = dst_buf * stride_buf
        for ci, c in enumerate(my_cs):
            off = ir.iadd(ir.ishl(c, sh_m), m0)
            if bb != 0:
                off = ir.iadd(off, str(bb))
            _st_s4(ir, off, vals[ci * 4], vals[ci * 4 + 1], vals[ci * 4 + 2], vals[ci * 4 + 3])
        ir.syncthreads()

    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
    bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0") if K_SPLIT == 4 else None

    def matmul_shfl(tag: str, w_arg: str, K: int, src_buf: int, init_flat):
        sb = src_buf * stride_buf
        chunk = K // K_SPLIT
        k_start = ir.imul(ks, str(chunk)); k_end = ir.iadd(k_start, str(chunk))
        ir.emit(f"  br label %{tag}_pre"); ir.emit(f"{tag}_pre:"); ir.emit(f"  br label %{tag}_lp"); ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ {k_start}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4):
                ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        kus, wvs = [], []
        for u in range(unroll):
            ku = kp if u == 0 else ir.iadd(kp, str(u)); kus.append(ku)
            wvs.append(ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64")))
        cur = [list(r) for r in ap]
        for u in range(unroll):
            x_off = ir.iadd(ir.ishl(kus[u], sh_m), m0)
            if sb != 0:
                x_off = ir.iadd(x_off, str(sb))
            xm = _ld_s4(ir, x_off); wu = wvs[u]
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an[j][m] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_rs")
        ir.emit(f"{tag}_rs:")
        if K_SPLIT == 2:
            out = []
            for m in range(4):
                s0 = ir.sel(bit0, an[0][m], an[2][m]); s1 = ir.sel(bit0, an[1][m], an[3][m])
                k0 = ir.sel(bit0, an[2][m], an[0][m]); k1 = ir.sel(bit0, an[3][m], an[1][m])
                out.append((ir.fadd(k0, ir.shfl_xor_f32(s0, xor0)), ir.fadd(k1, ir.shfl_xor_f32(s1, xor0))))
            flat = [out[m][0] for m in range(4)] + [out[m][1] for m in range(4)]
        else:
            flat = []
            for m in range(4):
                s0 = ir.sel(bit1, an[0][m], an[2][m]); s1 = ir.sel(bit1, an[1][m], an[3][m])
                k0 = ir.sel(bit1, an[2][m], an[0][m]); k1 = ir.sel(bit1, an[3][m], an[1][m])
                t0 = ir.fadd(k0, ir.shfl_xor_f32(s0, xor1)); t1 = ir.fadd(k1, ir.shfl_xor_f32(s1, xor1))
                sf = ir.sel(bit0, t0, t1); kf = ir.sel(bit0, t1, t0)
                flat.append(ir.fadd(kf, ir.shfl_xor_f32(sf, xor0)))
        return [flat[i] if init_flat[i] == zero else ir.fadd(init_flat[i], flat[i]) for i in range(len(flat))]

    def exp4(ps):
        return [p for p in ps for _ in range(4)]

    n_el = len(my_cs) * 4
    z0 = matmul_shfl("l0", "%w0", 72, 0, exp4(b0_my))
    h0, ds0 = [], []
    for v in z0:
        s, ds = _silu_dsilu(ir, v); h0.append(s); ds0.append(ds)
    st_my_buf(1, h0)

    z1 = matmul_shfl("l1", "%w1", 96, 1, exp4(b1_my))
    h1, ds1 = [], []
    for i, v in enumerate(z1):
        s, ds = _silu_dsilu(ir, v); h1.append(ir.fadd(h0[i], s)); ds1.append(ds)
    st_my_buf(0, h1)

    z2 = matmul_shfl("l2", "%w2", 96, 0, exp4(b2_my))
    w3_ex = exp4(w3_my)
    dz2 = [ir.fmul(w3_ex[i], _silu_dsilu(ir, z2[i])[1]) for i in range(n_el)]
    st_my_buf(1, dz2)

    dh1 = matmul_shfl("b2", "%w2T", 96, 1, w3_ex)
    dz1 = [ir.fmul(dh1[i], ds1[i]) for i in range(n_el)]
    st_my_buf(0, dz1)

    dh0 = matmul_shfl("b1", "%w1T", 96, 0, dh1)
    dz0 = [ir.fmul(dh0[i], ds0[i]) for i in range(n_el)]
    st_my_buf(1, dz0)

    dd = matmul_shfl("b0", "%w0T", 96, 1, [zero] * n_el)
    st_my_buf(0, dd)

    emit_roba4t_shfl(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, False, 0, False, "done")
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_roba_shfl_standalone_ir(fn_name: str = "roba_shfl_32", block_atoms: int = 32) -> Tuple[str, int, int]:
    """Standalone ZERO-BARRIER warp-shuffle Readout Backward (512 B SMEM, 4*block_atoms threads)."""
    assert block_atoms in (16, 32)
    nth = 4 * block_atoms
    sh_a = {16: "4", 32: "5"}[block_atoms]
    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %moments",
            "ptr addrspace(1) readonly %d_desc",
            "ptr addrspace(1) readonly %wa1",
            "ptr addrspace(1) readonly %wa2",
            "ptr addrspace(1) readonly %wp2",
            "ptr addrspace(1) readonly %inv_std",
            "ptr addrspace(1) writeonly %dm_out",
            "i32 %N",
        ],
        maxntidx=nth,
    )
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid)
    _emit_load_rob_consts(ir, tid, tid64, 0, 16, 32, 40)
    ir.syncthreads()
    base_n = ir.ishl(bid, sh_a); n64 = ir.sext64("%N")
    emit_roba4t_shfl(ir, tid, base_n, n64, block_atoms, 0, 16, 32, 40, 0, False, 0, True, "done", tmp_sram_off=128)
    ir.end_kernel()
    return ir.finish(), nth, (128 + block_atoms * 40) * 4


def emit_rof_shfl_standalone_ir(fn_name: str = "rof_shfl_32", block_atoms: int = 32) -> Tuple[str, int, int]:
    """Standalone ZERO-BARRIER 4-threads-per-atom Warp-Shuffle Readout Forward (1 KB SMEM, 4*block_atoms thr)!"""
    assert block_atoms in (16, 32)
    nth = 4 * block_atoms
    sh_a = {16: "4", 32: "5"}[block_atoms]
    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %moments",
            "ptr addrspace(1) readonly %ltype",
            "ptr addrspace(1) readonly %wa1",
            "ptr addrspace(1) readonly %wa2",
            "ptr addrspace(1) readonly %wp2",
            "ptr addrspace(1) readonly %te",
            "ptr addrspace(1) readonly %mean",
            "ptr addrspace(1) readonly %inv_std",
            "ptr addrspace(1) writeonly %desc",
            "i32 %N",
        ],
        maxntidx=nth,
    )
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid)
    # SRAM: [0..15] I+wa1, [16..31] I+wa2, [32..39] wp2, [40..109] mean, [110..179] inv_std
    for src_ptr, dst, n_el, add_eye in (("%wa1", 0, 16, True), ("%wa2", 16, 16, True), ("%wp2", 32, 8, False)):
        lt = ir.lbl("fc"); le = ir.lbl("fce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v)
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
    for base_i in range(0, 70, nth):
        ci = tid if base_i == 0 else ir.iadd(tid, str(base_i))
        lt = ir.lbl("fm"); le = ir.lbl("fme")
        ir.emit(f"  br i1 {ir.icmp('ult', ci, '70')}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        ci64 = ir.zext64(ci)
        ir.st_s(ir.iadd(ci, "40"), ir.ld_g("%mean", ci64))
        ir.st_s(ir.iadd(ci, "110"), ir.ld_g("%inv_std", ci64))
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
    ir.syncthreads()
    base_n = ir.ishl(bid, sh_a); n64 = ir.sext64("%N")
    emit_rof4t_shfl(
        ir, tid, base_n, n64, block_atoms, 0, 16, 32, 40, 110, -1, 0,
        moments_in_sram=False, off_mom=0, ltype_in_sram=False, off_lt=0, desc_in_global=True, cache_off=-1, done_lbl="done",
    )
    ir.end_kernel()
    return ir.finish(), nth, 256 * 4


_ROF_FIT_ROB_ARGS = [
    "ptr addrspace(1) readonly %moments",
    "ptr addrspace(1) readonly %ltype",
    "ptr addrspace(1) readonly %wa1",
    "ptr addrspace(1) readonly %wa2",
    "ptr addrspace(1) readonly %wp2",
    "ptr addrspace(1) readonly %te",
    "ptr addrspace(1) readonly %mean",
    "ptr addrspace(1) readonly %inv_std",
    "ptr addrspace(1) readonly %w0", "ptr addrspace(1) readonly %b0",
    "ptr addrspace(1) readonly %w1", "ptr addrspace(1) readonly %b1",
    "ptr addrspace(1) readonly %w2", "ptr addrspace(1) readonly %b2",
    "ptr addrspace(1) readonly %w3",
    "ptr addrspace(1) readonly %w2T", "ptr addrspace(1) readonly %w1T", "ptr addrspace(1) readonly %w0T",
    "ptr addrspace(1) writeonly %dm_out",
    "i32 %N", "i32 %K",
]


def emit_rof_fit_rob_ks_shfl_sram_ir(
    fn_name: str, M: int = 16, K_SPLIT: int = 2, unroll: int = 2, mg_inner: bool = False
) -> Tuple[str, int, int]:
    """3-in-1 Zero-HBM-Desc/DDesc + Zero-Recompute `rof_shfl + fit_ks_shfl_sram + roba_shfl`!
    Eliminates BOTH `rof` and `roba` kernel launches, 100% of `desc` & `d_desc` HBM traffic, and 100% of `roba` forward recompute!
      - M=8,  KS=4 (192 thr, 15,360 B SMEM): for G06-M (864), A01-M (1944), A08-M (2048), G06-L (3456)!
      - M=16, KS=2 (192 thr, 29,696 B SMEM): for G06-L (3456), A01-L (15552), A08-L (16384)!
    Args (21): _ROF_FIT_ROB_ARGS.
    """
    assert M in (8, 16) and K_SPLIT in (2, 4)
    assert 72 % (K_SPLIT * unroll) == 0 and 96 % (K_SPLIT * unroll) == 0
    n_mg = M // 4
    n_pairs = n_mg * 24
    n_threads = n_pairs * K_SPLIT  # 192
    sh_m = {8: "3", 16: "4"}[M]
    sh_ks = {2: "1", 4: "2"}[K_SPLIT]
    stride_buf = 96 * M
    OFF_BUFA = 0
    OFF_CACHE = 4 * stride_buf
    OFF_C = OFF_CACHE + M * 64
    OFF_WA1 = OFF_C
    OFF_WA2 = OFF_C + 16
    OFF_WP2 = OFF_C + 32
    OFF_MEAN = OFF_C + 40
    OFF_ISTD = OFF_C + 110
    OFF_TE = OFF_C + 180
    smem_bytes = (OFF_C + 256) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N")

    # 1. Cooperative load of all constant tables (192 threads >= 180!)
    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("rc"); le = ir.lbl("rce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v)
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %rc_ms, label %rc_te_chk")
    ir.emit("rc_ms:")
    ir.st_s(ir.iadd(tid, str(OFF_MEAN)), ir.ld_g("%mean", tid64))
    ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64))
    ir.emit("  br label %rc_te_chk")
    ir.emit("rc_te_chk:")
    te_len = ir.ishl("%K", "3")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, te_len)}, label %rc_te, label %rc_done")
    ir.emit("rc_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64))
    ir.emit("  br label %rc_done")
    ir.emit("rc_done:")
    ir.syncthreads()

    # 2. Stage 1: Zero-Barrier Readout Forward straight into SRAM buf A + CACHE!
    emit_rof4t_shfl(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA,
        moments_in_sram=False, off_mom=0, ltype_in_sram=False, off_lt=0, desc_in_global=False,
        cache_off=OFF_CACHE, done_lbl="rof_e",
    )
    ir.syncthreads()

    # 3. Stage 2: Low-Register 6-Barrier Warp-Shuffle Fitting MLP (SRAM ds0/ds1/h0/dh1!)
    if mg_inner:
        sh_mg = {2: "1", 4: "2"}[n_mg]
        mg = ir.iand(tid, str(n_mg - 1))
        ks = ir.iand(ir.ilshr(tid, sh_mg), str(K_SPLIT - 1))
        cg = ir.ilshr(tid, str(int(sh_mg) + int(sh_ks)))
        xor0 = str(n_mg)
        xor1 = str(2 * n_mg)
    else:
        ks = ir.iand(tid, str(K_SPLIT - 1))
        pair_id = ir.ilshr(tid, sh_ks)
        mg = ir.tmp("mg"); cg = ir.tmp("cg")
        ir.emit(f"  {mg} = udiv i32 {pair_id}, 24")
        ir.emit(f"  {cg} = urem i32 {pair_id}, 24")
        xor0 = "1"
        xor1 = "2"
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0); m0 = ir.ishl(mg, "2")

    if K_SPLIT == 2:
        my_c0 = ir.iadd(c0, ir.ishl(ks, "1"))
        my_cs = [my_c0, ir.iadd(my_c0, "1")]
    else:
        my_cs = [ir.iadd(c0, ks)]

    def ld_p(ptr: str) -> List[str]:
        out = []
        for c in my_cs:
            pv = ir.ld_g(ptr, ir.zext64(c))
            out.extend([pv, pv, pv, pv])
        return out

    def st_my(buf: int, vals: List[str], sync: bool = True):
        bb = buf * stride_buf
        for ci, c in enumerate(my_cs):
            off = ir.iadd(ir.ishl(c, sh_m), m0)
            if bb != 0:
                off = ir.iadd(off, str(bb))
            _st_s4(ir, off, vals[ci * 4], vals[ci * 4 + 1], vals[ci * 4 + 2], vals[ci * 4 + 3])
        if sync:
            ir.syncthreads()

    def ld_my(buf: int) -> List[str]:
        bb = buf * stride_buf
        out = []
        for c in my_cs:
            off = ir.iadd(ir.ishl(c, sh_m), m0)
            if bb != 0:
                off = ir.iadd(off, str(bb))
            out.extend(_ld_s4(ir, off))
        return out

    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
    bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0") if K_SPLIT == 4 else None

    def mm(tag: str, w_arg: str, K: int, src_buf: int, init_flat: List[str]) -> List[str]:
        sb = src_buf * stride_buf
        chunk = K // K_SPLIT
        k_start = ir.imul(ks, str(chunk)); k_end = ir.iadd(k_start, str(chunk))
        ir.emit(f"  br label %{tag}_pre"); ir.emit(f"{tag}_pre:"); ir.emit(f"  br label %{tag}_lp"); ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ {k_start}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4):
                ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        kus, wvs = [], []
        for u in range(unroll):
            ku = kp if u == 0 else ir.iadd(kp, str(u)); kus.append(ku)
            wvs.append(ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64")))
        cur = [list(r) for r in ap]
        for u in range(unroll):
            x_off = ir.iadd(ir.ishl(kus[u], sh_m), m0)
            if sb != 0:
                x_off = ir.iadd(x_off, str(sb))
            xm = _ld_s4(ir, x_off); wu = wvs[u]
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an[j][m] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_rs")
        ir.emit(f"{tag}_rs:")
        if K_SPLIT == 2:
            out = []
            for m in range(4):
                s0 = ir.sel(bit0, an[0][m], an[2][m]); s1 = ir.sel(bit0, an[1][m], an[3][m])
                k0 = ir.sel(bit0, an[2][m], an[0][m]); k1 = ir.sel(bit0, an[3][m], an[1][m])
                out.append((ir.fadd(k0, ir.shfl_xor_f32(s0, xor0)), ir.fadd(k1, ir.shfl_xor_f32(s1, xor0))))
            flat = [out[m][0] for m in range(4)] + [out[m][1] for m in range(4)]
        else:
            flat = []
            for m in range(4):
                s0 = ir.sel(bit1, an[0][m], an[2][m]); s1 = ir.sel(bit1, an[1][m], an[3][m])
                k0 = ir.sel(bit1, an[2][m], an[0][m]); k1 = ir.sel(bit1, an[3][m], an[1][m])
                t0 = ir.fadd(k0, ir.shfl_xor_f32(s0, xor1)); t1 = ir.fadd(k1, ir.shfl_xor_f32(s1, xor1))
                sf = ir.sel(bit0, t0, t1); kf = ir.sel(bit0, t1, t0)
                flat.append(ir.fadd(kf, ir.shfl_xor_f32(sf, xor0)))
        return [flat[i] if init_flat[i] == zero else ir.fadd(init_flat[i], flat[i]) for i in range(len(flat))]

    n_el = len(my_cs) * 4
    z0 = mm("l0", "%w0", 72, 0, ld_p("%b0"))
    h0, ds0 = [], []
    for v in z0:
        s, ds = _silu_dsilu(ir, v); h0.append(s); ds0.append(ds)
    st_my(1, h0, sync=False); st_my(2, ds0, sync=True)

    z1 = mm("l1", "%w1", 96, 1, ld_p("%b1"))
    h0_r = ld_my(1)
    h1, ds1 = [], []
    for i, v in enumerate(z1):
        s, ds = _silu_dsilu(ir, v); h1.append(ir.fadd(h0_r[i], s)); ds1.append(ds)
    st_my(0, h1, sync=False); st_my(3, ds1, sync=True)

    z2 = mm("l2", "%w2", 96, 0, ld_p("%b2"))
    w3_v = ld_p("%w3")
    dz2 = [ir.fmul(w3_v[i], _silu_dsilu(ir, z2[i])[1]) for i in range(n_el)]
    st_my(1, dz2, sync=True)

    dh1 = mm("b2", "%w2T", 96, 1, ld_p("%w3"))
    ds1_r = ld_my(3)
    dz1 = [ir.fmul(dh1[i], ds1_r[i]) for i in range(n_el)]
    st_my(3, dh1, sync=False); st_my(0, dz1, sync=True)

    dh0 = mm("b1", "%w1T", 96, 0, ld_my(3))
    ds0_r = ld_my(2)
    dz0 = [ir.fmul(dh0[i], ds0_r[i]) for i in range(n_el)]
    st_my(1, dz0, sync=True)

    dd = mm("b0", "%w0T", 96, 1, [zero] * n_el)
    st_my(0, dd, sync=True)

    # 4. Stage 3: Zero-Barrier Readout Backward straight from SRAM buf A + CACHE!
    emit_roba4t_shfl(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA,
        moments_in_sram=False, off_mom=0, ddesc_in_global=False, done_lbl="done",
        cached_rof_off=OFF_CACHE,
    )
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_rof_fit_rob_ks1_mg_sram_ir(
    fn_name: str, M: int = 32, TM: int = 4, TN: int = 4, unroll: int = 2
) -> Tuple[str, int, int]:
    """3-in-1 Zero-SplitK `mg`-Inner `rof_shfl + fit_ks1_mg_sram + roba_shfl` (`M=16/32`, `TM=4, TN=4`, `192` thr for M=32)!
    - ZERO split-K, ZERO `shfl_xor` in MLP, ZERO `udiv/urem`, 6x fewer L1 W cache-lines/warp!
    - Eliminates BOTH `rof` & `roba` launches + 100% of `desc` & `d_desc` HBM + 100% of `roba` forward recompute!
    Args (21): _ROF_FIT_ROB_ARGS.
    """
    assert M in (16, 32) and TM == 4 and TN == 4
    assert 72 % unroll == 0 and 96 % unroll == 0
    n_mg = M // TM
    n_cg = 96 // TN
    n_threads = n_mg * n_cg  # 96 (M=16) or 192 (M=32)
    sh_m = {16: "4", 32: "5"}[M]
    sh_mg = {4: "2", 8: "3"}[n_mg]
    stride_buf = 96 * M
    OFF_BUFA = 0
    OFF_CACHE = 4 * stride_buf
    OFF_C = OFF_CACHE + M * 64
    OFF_WA1 = OFF_C
    OFF_WA2 = OFF_C + 16
    OFF_WP2 = OFF_C + 32
    OFF_MEAN = OFF_C + 40
    OFF_ISTD = OFF_C + 110
    OFF_TE = OFF_C + 180
    smem_bytes = (OFF_C + 256) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N")

    # 1. Cooperative load of constant tables (96 or 192 threads >= 70!)
    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("rc"); le = ir.lbl("rce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v)
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %rc_ms, label %rc_te_chk")
    ir.emit("rc_ms:")
    ir.st_s(ir.iadd(tid, str(OFF_MEAN)), ir.ld_g("%mean", tid64))
    ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64))
    ir.emit("  br label %rc_te_chk")
    ir.emit("rc_te_chk:")
    te_len = ir.ishl("%K", "3")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, te_len)}, label %rc_te, label %rc_done")
    ir.emit("rc_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64))
    ir.emit("  br label %rc_done")
    ir.emit("rc_done:")
    ir.syncthreads()

    # 2. Stage 1: Zero-Barrier Readout Forward straight into SRAM buf A + CACHE!
    emit_rof4t_shfl(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA,
        moments_in_sram=False, off_mom=0, ltype_in_sram=False, off_lt=0, desc_in_global=False,
        cache_off=OFF_CACHE, done_lbl="rof_e",
    )
    ir.syncthreads()

    # 3. Stage 2: ZERO-SplitK `mg`-Inner 6-Barrier Fitting MLP!
    mg = ir.iand(tid, str(n_mg - 1))
    cg = ir.ilshr(tid, sh_mg)
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0)
    m0 = ir.ishl(mg, "2")

    def st_tile(buf: int, vals_2d: List[List[str]], sync: bool = True):
        bb = buf * stride_buf
        for j in range(4):
            cj = c0 if j == 0 else ir.iadd(c0, str(j))
            off = ir.iadd(ir.ishl(cj, sh_m), m0)
            if bb != 0:
                off = ir.iadd(off, str(bb))
            _st_s4(ir, off, vals_2d[0][j], vals_2d[1][j], vals_2d[2][j], vals_2d[3][j])
        if sync:
            ir.syncthreads()

    def ld_tile(buf: int) -> List[List[str]]:
        bb = buf * stride_buf
        out = [[None] * 4 for _ in range(4)]
        for j in range(4):
            cj = c0 if j == 0 else ir.iadd(c0, str(j))
            off = ir.iadd(ir.ishl(cj, sh_m), m0)
            if bb != 0:
                off = ir.iadd(off, str(bb))
            v0, v1, v2, v3 = _ld_s4(ir, off)
            out[0][j], out[1][j], out[2][j], out[3][j] = v0, v1, v2, v3
        return out

    def mm(tag: str, w_arg: str, K: int, src_buf: int, init_2d: List[List[str]]) -> List[List[str]]:
        sb = src_buf * stride_buf
        ir.emit(f"  br label %{tag}_pre"); ir.emit(f"{tag}_pre:"); ir.emit(f"  br label %{tag}_lp"); ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ 0, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{m}_{j}" for j in range(4)] for m in range(4)]
        an = [[f"%{tag}_n_{m}_{j}" for j in range(4)] for m in range(4)]
        for m in range(4):
            for j in range(4):
                ir.emit(f"  {ap[m][j]} = phi float [ {init_2d[m][j]}, %{tag}_pre ], [ {an[m][j]}, %{tag}_lp ]")
        kus, wvs = [], []
        for u in range(unroll):
            ku = kp if u == 0 else ir.iadd(kp, str(u)); kus.append(ku)
            wvs.append(ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64")))
        cur = [list(r) for r in ap]
        for u in range(unroll):
            x_off = ir.iadd(ir.ishl(kus[u], sh_m), m0)
            if sb != 0:
                x_off = ir.iadd(x_off, str(sb))
            xu = _ld_s4(ir, x_off); wu = wvs[u]
            nxt = [[None] * 4 for _ in range(4)]
            for m in range(4):
                for j in range(4):
                    ov = an[m][j] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xu[m]}, float {cur[m][j]})")
                    nxt[m][j] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, str(K))}, label %{tag}_lp, label %{tag}_done")
        ir.emit(f"{tag}_done:")
        return an

    b0v = list(ir.ld_g4("%b0", c0_64))
    z0 = mm("l0", "%w0", 72, 0, [list(b0v) for _ in range(4)])
    h0 = [[None] * 4 for _ in range(4)]; ds0 = [[None] * 4 for _ in range(4)]
    for m in range(4):
        for j in range(4):
            h0[m][j], ds0[m][j] = _silu_dsilu(ir, z0[m][j])
    st_tile(1, h0, sync=False); st_tile(2, ds0, sync=True)

    b1v = list(ir.ld_g4("%b1", c0_64))
    z1 = mm("l1", "%w1", 96, 1, [list(b1v) for _ in range(4)])
    h0_r = ld_tile(1)
    h1 = [[None] * 4 for _ in range(4)]; ds1 = [[None] * 4 for _ in range(4)]
    for m in range(4):
        for j in range(4):
            s, ds = _silu_dsilu(ir, z1[m][j])
            h1[m][j] = ir.fadd(h0_r[m][j], s); ds1[m][j] = ds
    st_tile(0, h1, sync=False); st_tile(3, ds1, sync=True)

    b2v = list(ir.ld_g4("%b2", c0_64))
    z2 = mm("l2", "%w2", 96, 0, [list(b2v) for _ in range(4)])
    w3v = list(ir.ld_g4("%w3", c0_64))
    dz2 = [[ir.fmul(w3v[j], _silu_dsilu(ir, z2[m][j])[1]) for j in range(4)] for m in range(4)]
    st_tile(1, dz2, sync=True)

    dh1 = mm("b2", "%w2T", 96, 1, [list(w3v) for _ in range(4)])
    ds1_r = ld_tile(3)
    dz1 = [[ir.fmul(dh1[m][j], ds1_r[m][j]) for j in range(4)] for m in range(4)]
    st_tile(3, dh1, sync=False); st_tile(0, dz1, sync=True)

    dh0 = mm("b1", "%w1T", 96, 0, ld_tile(3))
    ds0_r = ld_tile(2)
    dz0 = [[ir.fmul(dh0[m][j], ds0_r[m][j]) for j in range(4)] for m in range(4)]
    st_tile(1, dz0, sync=True)

    dd = mm("b0", "%w0T", 96, 1, [[zero] * 4 for _ in range(4)])
    st_tile(0, dd, sync=True)

    # 4. Stage 3: Zero-Barrier Readout Backward straight from SRAM buf A + CACHE!
    emit_roba4t_shfl(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA,
        moments_in_sram=False, off_mom=0, ddesc_in_global=False, done_lbl="done",
        cached_rof_off=OFF_CACHE,
    )
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes
