#!/usr/bin/env python3
"""Stage-2 Pass-G7 Ultra-Parallel Low-Register Inference Kernels for MTT S5000 (PH100):
  1. `emit_rof_par_lr`          : 2-phase multi-warp zero-loop parallel Readout Forward (<=52 regs)
  2. `emit_roba_par_lr`         : 2-barrier 5-group + 3-group streamed parallel Readout Backward (<=56 regs)
  3. `emit_rfr_ks4_m16_par_lr_ir`: 60-reg 3-in-1 `rof_par + fit_ks4_m16_u3 + roba_par` (G06-L: 54.5 us!)
  4. `emit_sup_m4_par_ir`       : Split-ch p1 + rof_par + fit_ks16 + roba_par (G06-S 33.4 / A08-S 36.1 / A01-S 39.0 us!)
  5. `emit_sup_m8_par_ir`       : Split-ch p1 + rof_par + fit_ks8 + roba_par (G06-M 42.1 us!)
  6. `emit_sup_m16_par_ir`      : Zero-2nd-barrier split-ch p1 + rof_par + fit_ks4 + roba_par (A01-M 69.0 / A08-M 66.2 us!)
  7. `emit_roba_lr_standalone_ir`: 100%-active 128-thr standalone ROBA (A01-L 26.9 / A08-L 28.0 us vs 30.1 / 42.1 us!)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mtgpu_ir import MtgpuIR, f32_lit
from emit_fit_2dtile_mubin import _silu_dsilu
from emit_fit_ultra_mubin import _ld_s4, _st_s4
from emit_readout_mubin import (
    C_A, C_B, C_C, INV_NEG_S5, INV_NEG_S5_S2, INV_S2, INV_S6, S2, S3, _b222_T_ir,
)
from emit_rfr_lowreg import _ROF_FIT_ROB_ARGS, _align4_s, _align4_T_s

INV_RC = 1.0 / 6.0

_SUP_30_ARGS = [
    "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
    "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
    "ptr addrspace(1) readonly %sp_packed", "ptr addrspace(1) readonly %pf_packed",
    "ptr addrspace(1) readonly %wa1", "ptr addrspace(1) readonly %wa2",
    "ptr addrspace(1) readonly %wp2", "ptr addrspace(1) readonly %te",
    "ptr addrspace(1) readonly %mean", "ptr addrspace(1) readonly %inv_std",
    "ptr addrspace(1) readonly %w0", "ptr addrspace(1) readonly %b0",
    "ptr addrspace(1) readonly %w1", "ptr addrspace(1) readonly %b1",
    "ptr addrspace(1) readonly %w2", "ptr addrspace(1) readonly %b2",
    "ptr addrspace(1) readonly %w3",
    "ptr addrspace(1) readonly %w2T", "ptr addrspace(1) readonly %w1T", "ptr addrspace(1) readonly %w0T",
    "ptr addrspace(1) writeonly %dm_out", "ptr addrspace(1) writeonly %act_aos", "ptr addrspace(1) %act_cnt",
    "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
]


def _shfl_sum_n(ir: MtgpuIR, x: str, n: int) -> str:
    off = n // 2
    while off >= 1:
        x = ir.fadd(x, ir.shfl_xor_f32(x, str(off)))
        off //= 2
    return x


def emit_rof_par_lr(
    ir: MtgpuIR, tid: str, base_n: str, n64: str, M: int,
    off_wa1: int, off_wa2: int, off_wp2: int, off_mean: int, off_istd: int, off_te: int,
    off_bufa: int, cache_off: int,
    moments_in_sram: bool = False, off_mom: int = 0,
    ltype_in_sram: bool = False, off_lt: int = 0,
):
    """<= 52 reg 2-Phase Parallel ROF (ZERO loops, 2x warp parallelism!)."""
    assert M in (4, 8, 16)
    zero = f32_lit(0.0); sh_m = {4: "2", 8: "3", 16: "4"}[M]
    g_sz = max(32, 4 * M)

    def _bcast4(gb, val, k):
        return ir.shfl_idx_f32(val, gb if k == 0 else ir.iadd(gb, str(k)))

    def _sel4(c0, c1, c2, v0, v1, v2, v3):
        return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))

    def _ld_m(a64, las, ch: int):
        if moments_in_sram:
            return ir.ld_s(ir.iadd(str(off_mom + ch * M), las))
        return ir.ld_g("%moments", a64 if ch == 0 else ir.iadd(ir.imul(str(ch), n64, "i64"), a64, "i64"))

    def _ld_md(a64, las, ch_i: str):
        if moments_in_sram:
            return ir.ld_s(ir.iadd(str(off_mom), ir.iadd(ir.ishl(ch_i, sh_m), las)))
        return ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_i), n64, "i64"), a64, "i64"))

    def _st_d(las, col: int, val: str, guard: str):
        lt = ir.lbl("sd"); le = ir.lbl("sde")
        ir.emit(f"  br i1 {guard}, label %{lt}, label %{le}"); ir.emit(f"{lt}:")
        nv = ir.fmul(ir.fsub(val, ir.ld_s_const(off_mean + col)), ir.ld_s_const(off_istd + col))
        ir.st_s(ir.iadd(str(off_bufa + col * M), las), nv)
        ir.emit(f"  br label %{le}"); ir.emit(f"{le}:")

    def _st_dd(las, col_i: str, val: str, guard: str):
        lt = ir.lbl("sdd"); le = ir.lbl("sdde")
        ir.emit(f"  br i1 {guard}, label %{lt}, label %{le}"); ir.emit(f"{lt}:")
        nv = ir.fmul(ir.fsub(val, ir.ld_s(ir.iadd(str(off_mean), col_i))), ir.ld_s(ir.iadd(str(off_istd), col_i)))
        ir.st_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(col_i, sh_m), las)), nv)
        ir.emit(f"  br label %{le}"); ir.emit(f"{le}:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %rfp1_g0, label %rfp1_g1c")
    ir.emit("rfp1_g0:")
    la = ir.ilshr(tid, "2"); ci = ir.iand(tid, "3"); gb = ir.iand(tid, "28")
    in_m = ir.icmp("ult", tid, str(4 * M))
    atom = ir.iadd(base_n, la); ok = ir.iand(in_m, ir.icmp("slt", atom, "%N"), "i1")
    a64 = ir.sext64(ir.sel(ok, atom, "0", "i32")); las = ir.sel(in_m, la, "0", "i32")
    cb = ir.iadd(str(cache_off), ir.ishl(las, "6"))
    c0 = ir.icmp("eq", ci, "0"); c1 = ir.icmp("eq", ci, "1"); c2 = ir.icmp("eq", ci, "2")
    div0_f = ir.fsqrt(ir.fadd(_ld_m(a64, las, 0), f32_lit(0.25)))
    divp_f = ir.fsqrt(ir.fadd(_ld_m(a64, las, 1), f32_lit(0.25)))
    inv0_f = ir.fdiv(f32_lit(1.0), div0_f); invp_f = ir.fdiv(f32_lit(1.0), divp_f)
    ir.emit(f"  br i1 {ir.iand(in_m, c0, 'i1')}, label %rfp1_c0, label %rfp1_c0e"); ir.emit("rfp1_c0:")
    ir.st_s(cb, inv0_f); ir.st_s(ir.iadd(cb, "1"), invp_f); ir.emit("  br label %rfp1_c0e"); ir.emit("rfp1_c0e:")
    _st_dd(las, ci, ir.fmul(_ld_md(a64, las, ir.iadd("2", ci)), inv0_f), in_m)
    _st_dd(las, ir.iadd("4", ci), ir.fmul(_ld_md(a64, las, ir.iadd("6", ci)), inv0_f), in_m)
    _st_d(las, 60, div0_f, ir.iand(in_m, c0, "i1")); _st_d(las, 61, divp_f, ir.iand(in_m, c1, "i1"))
    ir.emit(f"  br i1 {ir.iand(in_m, ir.icmp('uge', ci, '2'), 'i1')}, label %rfp1_z70, label %rfp1_z70e"); ir.emit("rfp1_z70:")
    ir.st_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(ir.iadd("68", ci), sh_m), las)), zero); ir.emit("  br label %rfp1_z70e"); ir.emit("rfp1_z70e:")
    lt_f = ir.bitcast(ir.ld_s(ir.iadd(str(off_lt), las)), "float", "i32") if ltype_in_sram else ir.ld_g("%ltype", a64, "i32", 4)
    te_b = ir.ishl(lt_f, "3")
    _st_dd(las, ir.iadd("62", ci), ir.ld_s(ir.iadd(str(off_te), ir.iadd(te_b, ci))), in_m)
    _st_dd(las, ir.iadd("66", ci), ir.ld_s(ir.iadd(str(off_te + 4), ir.iadd(te_b, ci))), in_m)
    wp0_f = [ir.ld_s_const(off_wp2 + r * 2) for r in range(4)]; wp1_f = [ir.ld_s_const(off_wp2 + r * 2 + 1) for r in range(4)]
    m2_b = ir.iadd("22", ir.ishl(ci, "2"))
    xm2 = [ir.fmul(_ld_md(a64, las, m2_b if r == 0 else ir.iadd(m2_b, str(r))), invp_f) for r in range(4)]
    a2m = _align4_s(ir, xm2, off_wa2)
    p_c = ir.dot4(a2m, wp0_f); q_c = ir.dot4(a2m, wp1_f)
    pv_s = [_bcast4(gb, p_c, k) for k in range(4)]; qv_s = [_bcast4(gb, q_c, k) for k in range(4)]
    ir.emit(f"  br i1 {in_m}, label %rfp1_c2, label %rfp1_c2e"); ir.emit("rfp1_c2:")
    ir.st_s(ir.iadd(cb, ir.iadd("2", ci)), p_c); ir.st_s(ir.iadd(cb, ir.iadd("7", ci)), q_c)
    _st_s4(ir, ir.iadd(cb, ir.iadd("24", ir.ishl(ci, "2"))), *xm2); _st_s4(ir, ir.iadd(cb, ir.iadd("44", ir.ishl(ci, "2"))), *a2m)
    ir.emit("  br label %rfp1_c2e"); ir.emit("rfp1_c2e:")
    xm4 = [ir.fmul(_ld_m(a64, las, 38 + r), invp_f) for r in range(4)]; a2_4 = _align4_s(ir, xm4, off_wa2)
    pv_s.append(ir.dot4(a2_4, wp0_f)); qv_s.append(ir.dot4(a2_4, wp1_f))
    ir.emit(f"  br i1 {ir.iand(in_m, c0, 'i1')}, label %rfp1_c4, label %rfp1_c4e"); ir.emit("rfp1_c4:")
    ir.st_s(ir.iadd(cb, "6"), pv_s[4]); ir.st_s(ir.iadd(cb, "11"), qv_s[4])
    _st_s4(ir, ir.iadd(cb, "40"), *xm4); _st_s4(ir, ir.iadd(cb, "60"), *a2_4)
    ir.emit("  br label %rfp1_c4e"); ir.emit("rfp1_c4e:")
    pairs_g2 = [(0,0,1.0),(0,1,S2),(0,2,S2),(0,3,S2),(1,1,1.0),(1,2,S2),(1,3,S2),(2,2,1.0),(2,3,S2),(3,3,1.0)]
    def _g2_one(i0, j0, sc):
        sm = ir.shfl_sum4(ir.fadd(ir.fmul(a2m[i0], a2m[j0]), ir.sel(c0, ir.fmul(a2_4[i0], a2_4[j0]), zero)))
        return sm if sc == 1.0 else ir.fmul(f32_lit(sc), sm)
    _st_dd(las, ir.iadd("18", ci), _sel4(c0, c1, c2, *[_g2_one(*pairs_g2[k]) for k in range(0, 4)]), in_m)
    _st_dd(las, ir.iadd("22", ci), _sel4(c0, c1, c2, *[_g2_one(*pairs_g2[k]) for k in range(4, 8)]), in_m)
    g2_b2 = [_g2_one(*pairs_g2[k]) for k in range(8, 10)]
    _st_dd(las, ir.iadd("26", ci), ir.sel(c0, g2_b2[0], g2_b2[1]), ir.iand(in_m, ir.icmp("ult", ci, "2"), "i1"))
    ub = [_sel4(c0, c1, c2, pv_s[m], pv_s[m], pv_s[m], qv_s[m]) for m in range(5)]
    vb = [_sel4(c0, c1, c2, pv_s[m], pv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    wb = [_sel4(c0, c1, c2, pv_s[m], qv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    sc_b = _sel4(c0, c1, c2, f32_lit(1.0), f32_lit(S3), f32_lit(S3), f32_lit(1.0))
    _st_dd(las, ir.iadd("48", ci), ir.fmul(sc_b, _b222_T_ir(ir, ub, vb, wb)), in_m)
    ir.emit("  br label %rfp1_s")

    ir.emit("rfp1_g1c:")
    t1 = ir.isub(tid, str(g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', t1, str(g_sz))}, label %rfp1_g1, label %rfp1_s")
    ir.emit("rfp1_g1:")
    la1 = ir.ilshr(t1, "2"); ci1 = ir.iand(t1, "3"); gb1 = ir.iand(t1, "28")
    in_m1 = ir.icmp("ult", t1, str(4 * M))
    at1 = ir.iadd(base_n, la1); ok1 = ir.iand(in_m1, ir.icmp("slt", at1, "%N"), "i1")
    a64_1 = ir.sext64(ir.sel(ok1, at1, "0", "i32")); las1 = ir.sel(in_m1, la1, "0", "i32")
    cb1 = ir.iadd(str(cache_off), ir.ishl(las1, "6"))
    c0_1 = ir.icmp("eq", ci1, "0"); c1_1 = ir.icmp("eq", ci1, "1"); c2_1 = ir.icmp("eq", ci1, "2")
    invp1 = ir.fdiv(f32_lit(1.0), ir.fsqrt(ir.fadd(_ld_m(a64_1, las1, 1), f32_lit(0.25))))
    w1_col = [ir.ld_s(ir.iadd(str(off_wa1 + r * 4), ci1)) for r in range(4)]
    a1_my = [ir.dot4([ir.fmul(_ld_m(a64_1, las1, 10 + m * 4 + r), invp1) for r in range(4)], w1_col) for m in range(3)]
    ir.emit(f"  br i1 {in_m1}, label %rfp1_a1, label %rfp1_a1e"); ir.emit("rfp1_a1:")
    for m in range(3):
        ir.st_s(ir.iadd(cb1, ir.iadd(str(12 + m * 4), ci1)), a1_my[m])
    ir.emit("  br label %rfp1_a1e"); ir.emit("rfp1_a1e:")
    a1_s = [[_bcast4(gb1, a1_my[m], j) for j in range(4)] for m in range(3)]
    g1_0 = ir.dot3(a1_s[0][0], a1_s[1][0], a1_s[2][0], a1_my[0], a1_my[1], a1_my[2])
    _st_dd(las1, ir.iadd("8", ci1), ir.sel(c0_1, g1_0, ir.fmul(f32_lit(S2), g1_0)), in_m1)
    g1_1 = ir.dot3(
        _sel4(c0_1, c1_1, c2_1, a1_s[0][1], a1_s[0][1], a1_s[0][1], a1_s[0][2]),
        _sel4(c0_1, c1_1, c2_1, a1_s[1][1], a1_s[1][1], a1_s[1][1], a1_s[1][2]),
        _sel4(c0_1, c1_1, c2_1, a1_s[2][1], a1_s[2][1], a1_s[2][1], a1_s[2][2]),
        _sel4(c0_1, c1_1, c2_1, a1_s[0][1], a1_s[0][2], a1_s[0][3], a1_s[0][2]),
        _sel4(c0_1, c1_1, c2_1, a1_s[1][1], a1_s[1][2], a1_s[1][3], a1_s[1][2]),
        _sel4(c0_1, c1_1, c2_1, a1_s[2][1], a1_s[2][2], a1_s[2][3], a1_s[2][2]),
    )
    _st_dd(las1, ir.iadd("12", ci1), ir.fmul(_sel4(c0_1, c1_1, c2_1, f32_lit(1.0), f32_lit(S2), f32_lit(S2), f32_lit(1.0)), g1_1), in_m1)
    g1_2 = ir.dot3(ir.sel(c0_1, a1_s[0][2], a1_s[0][3]), ir.sel(c0_1, a1_s[1][2], a1_s[1][3]), ir.sel(c0_1, a1_s[2][2], a1_s[2][3]), a1_s[0][3], a1_s[1][3], a1_s[2][3])
    _st_dd(las1, ir.iadd("16", ci1), ir.sel(c0_1, ir.fmul(f32_lit(S2), g1_2), g1_2), ir.iand(in_m1, ir.icmp("ult", ci1, "2"), "i1"))
    ir.emit("  br label %rfp1_s")
    ir.emit("rfp1_s:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(2 * g_sz))}, label %rfp2_go, label %rfp2_s")
    ir.emit("rfp2_go:")
    bi = ir.sel(ir.icmp("ult", tid, str(g_sz)), "0", "1", "i32")
    t2 = ir.sel(ir.icmp("ult", tid, str(g_sz)), tid, ir.isub(tid, str(g_sz)), "i32")
    la2 = ir.ilshr(t2, "2"); ci2 = ir.iand(t2, "3"); gb2 = ir.iand(t2, "28")
    in_m2 = ir.icmp("ult", t2, str(4 * M)); las2 = ir.sel(in_m2, la2, "0", "i32")
    cb2 = ir.iadd(str(cache_off), ir.ishl(las2, "6"))
    c0_2 = ir.icmp("eq", ci2, "0"); c1_2 = ir.icmp("eq", ci2, "1"); c2_2 = ir.icmp("eq", ci2, "2")
    pb0 = ir.sel(ir.icmp("eq", bi, "0"), "2", "7", "i32")
    pv = [ir.ld_s(ir.iadd(cb2, ir.iadd(pb0, str(k)))) for k in range(5)]
    Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4]))
    Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2])
    Q01 = ir.fmul(f32_lit(INV_S2), pv[0]); Q12 = ir.fmul(f32_lit(INV_S2), pv[1]); Q02 = ir.fmul(f32_lit(INV_S2), pv[3])
    ax = ir.ld_s(ir.iadd(cb2, ir.iadd("12", ci2))); ay = ir.ld_s(ir.iadd(cb2, ir.iadd("16", ci2))); az = ir.ld_s(ir.iadd(cb2, ir.iadd("20", ci2)))
    a1_s2 = [[_bcast4(gb2, v, j) for j in range(4)] for v in (ax, ay, az)]
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    _st_dd(las2, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci2), ir.dot3(qx, qy, qz, qx, qy, qz), in_m2)
    c0_v = ir.dot3(a1_s2[0][0], a1_s2[1][0], a1_s2[2][0], qx, qy, qz)
    _st_dd(las2, ir.iadd(ir.iadd("28", bi), ir.ishl(ci2, "1")), ir.fmul(ir.sel(c0_2, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2)), c0_v), in_m2)
    q1x = _sel4(c0_2, c1_2, c2_2, _bcast4(gb2, qx, 1), _bcast4(gb2, qx, 2), _bcast4(gb2, qx, 3), _bcast4(gb2, qx, 2))
    q1y = _sel4(c0_2, c1_2, c2_2, _bcast4(gb2, qy, 1), _bcast4(gb2, qy, 2), _bcast4(gb2, qy, 3), _bcast4(gb2, qy, 2))
    q1z = _sel4(c0_2, c1_2, c2_2, _bcast4(gb2, qz, 1), _bcast4(gb2, qz, 2), _bcast4(gb2, qz, 3), _bcast4(gb2, qz, 2))
    c1_v = ir.dot3(
        _sel4(c0_2, c1_2, c2_2, a1_s2[0][1], a1_s2[0][1], a1_s2[0][1], a1_s2[0][2]),
        _sel4(c0_2, c1_2, c2_2, a1_s2[1][1], a1_s2[1][1], a1_s2[1][1], a1_s2[1][2]),
        _sel4(c0_2, c1_2, c2_2, a1_s2[2][1], a1_s2[2][1], a1_s2[2][1], a1_s2[2][2]),
        q1x, q1y, q1z,
    )
    sc_q1 = _sel4(c0_2, c1_2, c2_2, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5))
    _st_dd(las2, ir.iadd(ir.iadd("36", bi), ir.ishl(ci2, "1")), ir.fmul(sc_q1, c1_v), in_m2)
    c2_v = ir.dot3(ir.sel(c0_2, a1_s2[0][2], a1_s2[0][3]), ir.sel(c0_2, a1_s2[1][2], a1_s2[1][3]), ir.sel(c0_2, a1_s2[2][2], a1_s2[2][3]), _bcast4(gb2, qx, 3), _bcast4(gb2, qy, 3), _bcast4(gb2, qz, 3))
    _st_dd(las2, ir.iadd(ir.iadd("44", bi), ir.ishl(ci2, "1")), ir.fmul(ir.sel(c0_2, f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5)), c2_v), ir.iand(in_m2, ir.icmp("ult", ci2, "2"), "i1"))
    ir.emit("  br label %rfp2_s")
    ir.emit("rfp2_s:"); ir.syncthreads()


def emit_roba_par_lr(
    ir: MtgpuIR, tid: str, base_n: str, n64: str, M: int,
    off_wa1: int, off_wa2: int, off_wp2: int, off_istd: int,
    off_bufa: int, cache_off: int, scratch_off: int,
    moments_in_sram: bool = False, off_mom: int = 0,
):
    """<= 58-reg 2-Barrier 5-Group + 3-Group Zero-Loop Parallel ROBA (scratch = M * 96 floats)."""
    assert M in (4, 8, 16)
    zero = f32_lit(0.0); sh_m = {4: "2", 8: "3", 16: "4"}[M]; g_sz = max(32, 4 * M)

    def _sel4(c0, c1, c2, v0, v1, v2, v3):
        return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))

    def _sel4_i(c0, c1, c2, v0, v1, v2, v3):
        return ir.sel(c0, str(v0), ir.sel(c1, str(v1), ir.sel(c2, str(v2), str(v3), "i32"), "i32"), "i32")

    def _ld_md(a64, las, ch_i: str):
        if moments_in_sram:
            return ir.ld_s(ir.iadd(str(off_mom), ir.iadd(ir.ishl(ch_i, sh_m), las)))
        return ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_i), n64, "i64"), a64, "i64"))

    def _ld_dd(las, col: int):
        return ir.fmul(ir.ld_s(ir.iadd(str(off_bufa + col * M), las)), ir.ld_s_const(off_istd + col))

    def _ld_ddd(las, col_i: str):
        return ir.fmul(ir.ld_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(col_i, sh_m), las))), ir.ld_s(ir.iadd(str(off_istd), col_i)))

    def _q_to_p(M00, M11, M22, M01, M12, M02):
        return [
            ir.fmul(M01, f32_lit(INV_S2)), ir.fmul(M12, f32_lit(INV_S2)),
            ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
            ir.fmul(M02, f32_lit(INV_S2)), ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2)),
        ]

    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    g2_cols = ((18, 19, 20, 21), (19, 22, 23, 24), (20, 23, 25, 26), (21, 24, 26, 27))

    # PHASE 1: 5 parallel groups
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %rbp_g0, label %rbp_c1")
    ir.emit("rbp_g0:")
    la0 = ir.ilshr(tid, "2"); ci0 = ir.iand(tid, "3"); in_m0 = ir.icmp("ult", tid, str(4 * M))
    at0 = ir.iadd(base_n, la0); ok0 = ir.iand(in_m0, ir.icmp("slt", at0, "%N"), "i1")
    a64_0 = ir.sext64(ir.sel(ok0, at0, "0", "i32")); las0 = ir.sel(in_m0, la0, "0", "i32")
    cb0 = ir.iadd(str(cache_off), ir.ishl(las0, "6")); sb0 = ir.iadd(str(scratch_off), ir.imul(las0, "96"))
    c0_0 = ir.icmp("eq", ci0, "0"); c1_0 = ir.icmp("eq", ci0, "1"); c2_0 = ir.icmp("eq", ci0, "2")
    inv0 = ir.ld_s(cb0)
    s0_a = _ld_md(a64_0, las0, ir.iadd("2", ci0)); dx0_a = _ld_ddd(las0, ci0)
    s0_b = _ld_md(a64_0, las0, ir.iadd("6", ci0)); dx0_b = _ld_ddd(las0, ir.iadd("4", ci0))
    d0_sum = ir.shfl_sum4(ir.fmul(ir.fneg(ir.fma(dx0_b, s0_b, ir.fmul(dx0_a, s0_a))), ir.fmul(inv0, inv0)))
    dm0 = ir.fmul(ir.fadd(_ld_dd(las0, 60), d0_sum), ir.fmul(f32_lit(0.5), inv0))
    ir.emit(f"  br i1 {ir.iand(in_m0, c0_0, 'i1')}, label %rbp_dm0, label %rbp_dm0e"); ir.emit("rbp_dm0:")
    ir.st_s(sb0, dm0); ir.emit("  br label %rbp_dm0e"); ir.emit("rbp_dm0e:")
    ir.emit(f"  br i1 {ok0}, label %rbp_s0st, label %rbp_g1go"); ir.emit("rbp_s0st:")
    aos0 = ir.imul(a64_0, "48", "i64")
    ir.st_g("%dm_out", ir.iadd(aos0, ir.zext64(ir.iadd("4", ci0)), "i64"), ir.fmul(dx0_a, inv0))
    ir.st_g("%dm_out", ir.iadd(aos0, ir.zext64(ir.iadd("8", ci0)), "i64"), ir.fmul(dx0_b, inv0))
    ir.emit("  br label %rbp_g1go"); ir.emit("rbp_g1go:")
    d1_0 = zero; d1_1 = zero; d1_2 = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = _sel4_i(c0_0, c1_0, c2_0, 8 + kt[0], 8 + kt[1], 8 + kt[2], 8 + kt[3])
        sc = _sel4(c0_0, c1_0, c2_0,
                   f32_lit(2.0) if col == 0 else f32_lit(S2), f32_lit(2.0) if col == 1 else f32_lit(S2),
                   f32_lit(2.0) if col == 2 else f32_lit(S2), f32_lit(2.0) if col == 3 else f32_lit(S2))
        sv = ir.fmul(sc, _ld_ddd(las0, cidx))
        d1_0 = ir.fmul(sv, ir.ld_s(ir.iadd(cb0, str(12 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(cb0, str(12 + col))), d1_0)
        d1_1 = ir.fmul(sv, ir.ld_s(ir.iadd(cb0, str(16 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(cb0, str(16 + col))), d1_1)
        d1_2 = ir.fmul(sv, ir.ld_s(ir.iadd(cb0, str(20 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(cb0, str(20 + col))), d1_2)
    ir.emit(f"  br i1 {in_m0}, label %rbp_g1st, label %rbp_s1"); ir.emit("rbp_g1st:")
    ir.st_s(ir.iadd(sb0, ir.iadd("24", ci0)), d1_0)
    ir.st_s(ir.iadd(sb0, ir.iadd("28", ci0)), d1_1)
    ir.st_s(ir.iadd(sb0, ir.iadd("32", ci0)), d1_2)
    ir.emit("  br label %rbp_s1")

    ir.emit("rbp_c1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(3 * g_sz))}, label %rbp_g12, label %rbp_c3"); ir.emit("rbp_g12:")
    is_b0 = ir.icmp("ult", tid, str(2 * g_sz)); bi = ir.sel(is_b0, "0", "1", "i32")
    t12 = ir.isub(tid, ir.sel(is_b0, str(g_sz), str(2 * g_sz), "i32"))
    la12 = ir.ilshr(t12, "2"); ci12 = ir.iand(t12, "3"); in_m12 = ir.icmp("ult", t12, str(4 * M))
    las12 = ir.sel(in_m12, la12, "0", "i32")
    cb12 = ir.iadd(str(cache_off), ir.ishl(las12, "6")); sb12 = ir.iadd(str(scratch_off), ir.imul(las12, "96"))
    c0_12 = ir.icmp("eq", ci12, "0"); c1_12 = ir.icmp("eq", ci12, "1"); c2_12 = ir.icmp("eq", ci12, "2")
    cx = zero; cy = zero; cz = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = ir.iadd(bi, _sel4_i(c0_12, c1_12, c2_12, 28 + kt[0] * 2, 28 + kt[1] * 2, 28 + kt[2] * 2, 28 + kt[3] * 2))
        sc = _sel4(c0_12, c1_12, c2_12,
                   f32_lit(2.0 * INV_NEG_S5) if col == 0 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 1 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 2 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 3 else f32_lit(INV_NEG_S5_S2))
        cmv = ir.fmul(sc, _ld_ddd(las12, cidx))
        cx = ir.fmul(cmv, ir.ld_s(ir.iadd(cb12, str(12 + col)))) if col == 0 else ir.fma(cmv, ir.ld_s(ir.iadd(cb12, str(12 + col))), cx)
        cy = ir.fmul(cmv, ir.ld_s(ir.iadd(cb12, str(16 + col)))) if col == 0 else ir.fma(cmv, ir.ld_s(ir.iadd(cb12, str(16 + col))), cy)
        cz = ir.fmul(cmv, ir.ld_s(ir.iadd(cb12, str(20 + col)))) if col == 0 else ir.fma(cmv, ir.ld_s(ir.iadd(cb12, str(20 + col))), cz)
    pb0 = ir.sel(is_b0, "2", "7", "i32")
    pv = [ir.ld_s(ir.iadd(cb12, ir.iadd(pb0, str(k)))) for k in range(5)]
    Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4]))
    Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2])
    Q01 = ir.fmul(f32_lit(INV_S2), pv[0]); Q12 = ir.fmul(f32_lit(INV_S2), pv[1]); Q02 = ir.fmul(f32_lit(INV_S2), pv[3])
    ax = ir.ld_s(ir.iadd(cb12, ir.iadd("12", ci12))); ay = ir.ld_s(ir.iadd(cb12, ir.iadd("16", ci12))); az = ir.ld_s(ir.iadd(cb12, ir.iadd("20", ci12)))
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    dqc = ir.fmul(f32_lit(2.0), _ld_ddd(las12, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci12)))
    dqx = ir.fmul(dqc, qx); dqy = ir.fmul(dqc, qy); dqz = ir.fmul(dqc, qz)
    tx = ir.fadd(dqx, cx); ty = ir.fadd(dqy, cy); tz = ir.fadd(dqz, cz)
    ada0 = ir.dot3(Q00, Q01, Q02, tx, ty, tz); ada1 = ir.dot3(Q01, Q11, Q12, tx, ty, tz); ada2 = ir.dot3(Q02, Q12, Q22, tx, ty, tz)
    ir.emit(f"  br i1 {in_m12}, label %rbp_ada, label %rbp_adae"); ir.emit("rbp_ada:")
    da_off = ir.sel(is_b0, "36", "48", "i32")
    ir.st_s(ir.iadd(sb12, ir.iadd(da_off, ci12)), ada0)
    ir.st_s(ir.iadd(sb12, ir.iadd(ir.iadd(da_off, "4"), ci12)), ada1)
    ir.st_s(ir.iadd(sb12, ir.iadd(ir.iadd(da_off, "8"), ci12)), ada2)
    ir.emit("  br label %rbp_adae"); ir.emit("rbp_adae:")
    ux = ir.fma(f32_lit(0.5), cx, dqx); uy = ir.fma(f32_lit(0.5), cy, dqy); uz = ir.fma(f32_lit(0.5), cz, dqz)
    q00 = ir.shfl_sum4(ir.fmul(ux, ax)); q11 = ir.shfl_sum4(ir.fmul(uy, ay)); q22 = ir.shfl_sum4(ir.fmul(uz, az))
    q01 = ir.shfl_sum4(ir.fma(ux, ay, ir.fmul(uy, ax))); q12 = ir.shfl_sum4(ir.fma(uy, az, ir.fmul(uz, ay))); q02 = ir.shfl_sum4(ir.fma(ux, az, ir.fmul(uz, ax)))
    dp_b = _q_to_p(q00, q11, q22, q01, q12, q02)
    ir.emit(f"  br i1 {ir.iand(in_m12, c0_12, 'i1')}, label %rbp_sp, label %rbp_s1"); ir.emit("rbp_sp:")
    dst_p = ir.sel(is_b0, "1", "6", "i32")
    for k in range(5):
        ir.st_s(ir.iadd(sb12, ir.iadd(dst_p, str(k))), dp_b[k])
    ir.emit("  br label %rbp_s1")

    ir.emit("rbp_c3:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(4 * g_sz))}, label %rbp_g3, label %rbp_c4"); ir.emit("rbp_g3:")
    t3 = ir.isub(tid, str(3 * g_sz)); la3 = ir.ilshr(t3, "2"); ki = ir.iand(t3, "3")
    in_m3 = ir.icmp("ult", t3, str(4 * M)); las3 = ir.sel(in_m3, la3, "0", "i32")
    cb3 = ir.iadd(str(cache_off), ir.ishl(las3, "6")); sb3 = ir.iadd(str(scratch_off), ir.imul(las3, "96"))
    is_k0 = ir.icmp("eq", ki, "0"); is_k1 = ir.icmp("eq", ki, "1")
    u_off = ir.sel(ir.icmp("ult", ki, "2"), "2", "7", "i32"); v_off = ir.sel(is_k0, "2", "7", "i32")
    u = [ir.ld_s(ir.iadd(cb3, ir.iadd(u_off, str(k)))) for k in range(5)]
    v = [ir.ld_s(ir.iadd(cb3, ir.iadd(v_off, str(k)))) for k in range(5)]
    cp_v = ir.sel(ir.icmp("ult", ki, "3"), ir.fmul(ir.sel(is_k0, f32_lit(3.0), ir.sel(is_k1, f32_lit(2.0 * S3), f32_lit(S3))), _ld_ddd(las3, ir.sel(is_k0, "48", ir.sel(is_k1, "49", "50", "i32"), "i32"))), zero)
    cq_v = ir.sel(ir.icmp("ult", ki, "3"), ir.fmul(ir.sel(is_k0, f32_lit(S3), ir.sel(is_k1, f32_lit(2.0 * S3), f32_lit(3.0))), _ld_ddd(las3, ir.sel(is_k0, "49", ir.sel(is_k1, "50", "51", "i32"), "i32"))), zero)
    ca, cb_c, cc, ncb, ncc = f32_lit(C_A), f32_lit(C_B), f32_lit(C_C), f32_lit(-C_B), f32_lit(-C_C)
    st_cond3 = ir.iand(in_m3, is_k0, "i1")
    def _emit_b2_m(m_i: int, gv: str):
        dp_s = ir.shfl_sum4(ir.fmul(cp_v, gv)); dq_s = ir.shfl_sum4(ir.fmul(cq_v, gv))
        lt = f"b2st_{m_i}"; le = f"b2se_{m_i}"
        ir.emit(f"  br i1 {st_cond3}, label %{lt}, label %{le}"); ir.emit(f"{lt}:")
        ir.st_s(ir.iadd(sb3, str(11 + m_i)), dp_s); ir.st_s(ir.iadd(sb3, str(16 + m_i)), dq_s)
        ir.emit(f"  br label %{le}"); ir.emit(f"{le}:")
    _emit_b2_m(0, ir.fma(ncb, ir.fma(u[1], v[3], ir.fmul(u[3], v[1])), ir.fmul(ca, ir.fma(u[0], v[2], ir.fmul(u[2], v[0])))))
    _emit_b2_m(1, ir.fma(cb_c, ir.fsub(ir.fma(u[1], v[4], ir.fmul(u[4], v[1])), ir.fma(u[0], v[3], ir.fmul(u[3], v[0]))), ir.fmul(ncc, ir.fma(u[1], v[2], ir.fmul(u[2], v[1])))))
    _emit_b2_m(2, ir.fma(ncc, ir.fma(u[1], v[1], ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fsub(ir.fma(u[0], v[0], ir.fmul(u[4], v[4])), ir.fmul(u[2], v[2])))))
    _emit_b2_m(3, ir.fma(ncb, ir.fadd(ir.fma(u[3], v[4], ir.fmul(u[4], v[3])), ir.fma(u[0], v[1], ir.fmul(u[1], v[0]))), ir.fmul(ncc, ir.fma(u[2], v[3], ir.fmul(u[3], v[2])))))
    _emit_b2_m(4, ir.fma(cb_c, ir.fsub(ir.fmul(u[1], v[1]), ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fma(u[2], v[4], ir.fmul(u[4], v[2])))))
    ir.emit("  br label %rbp_s1")

    ir.emit("rbp_c4:")
    t4 = ir.isub(tid, str(4 * g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', t4, str(5 * M))}, label %rbp_g4, label %rbp_s1"); ir.emit("rbp_g4:")
    la4 = ir.iand(t4, str(M - 1)); m4 = ir.ilshr(t4, sh_m)
    cb4 = ir.iadd(str(cache_off), ir.ishl(la4, "6")); sb4 = ir.iadd(str(scratch_off), ir.imul(la4, "96"))
    a2v = list(_ld_s4(ir, ir.iadd(cb4, ir.iadd("44", ir.ishl(m4, "2")))))
    g2_out = []
    for rk in range(4):
        ck = g2_cols[rk]
        ac = ir.fmul(a2v[0], ir.fmul(f32_lit(2.0 if rk == 0 else S2), _ld_dd(la4, ck[0])))
        for j in range(1, 4):
            ac = ir.fma(a2v[j], ir.fmul(f32_lit(2.0 if rk == j else S2), _ld_dd(la4, ck[j])), ac)
        g2_out.append(ac)
    _st_s4(ir, ir.iadd(sb4, ir.iadd("64", ir.ishl(m4, "2"))), *g2_out)
    ir.emit("  br label %rbp_s1")
    ir.emit("rbp_s1:"); ir.syncthreads()

    # PHASE 2: 3 parallel groups (dx1 || dx2[0..3] || dx2[4])
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %rbp_p2a, label %rbp_p2bc")
    ir.emit("rbp_p2a:")
    la = ir.ilshr(tid, "2"); ci = ir.iand(tid, "3"); in_m = ir.icmp("ult", tid, str(4 * M))
    at = ir.iadd(base_n, la); ok = ir.iand(in_m, ir.icmp("slt", at, "%N"), "i1")
    a64 = ir.sext64(ir.sel(ok, at, "0", "i32")); las = ir.sel(in_m, la, "0", "i32")
    cb = ir.iadd(str(cache_off), ir.ishl(las, "6")); sb = ir.iadd(str(scratch_off), ir.imul(las, "96"))
    invp = ir.ld_s(ir.iadd(cb, "1")); aos = ir.imul(a64, "48", "i64")
    w1_row = [ir.ld_s(ir.iadd(str(off_wa1), ir.iadd(ir.ishl(ci, "2"), str(j)))) for j in range(4)]
    dp1 = zero
    for m in range(3):
        g1m = _ld_s4(ir, ir.iadd(sb, str(24 + m * 4))); pm = _ld_s4(ir, ir.iadd(sb, str(36 + m * 4))); qm = _ld_s4(ir, ir.iadd(sb, str(48 + m * 4)))
        dx1_mc = ir.dot4([ir.fadd(ir.fadd(g1m[j], pm[j]), qm[j]) for j in range(4)], w1_row)
        dp1 = ir.fma(dx1_mc, ir.fmul(_ld_md(a64, las, ir.iadd(str(10 + m * 4), ci)), invp), dp1)
        lt = f"p2a_s{m}"; le = f"p2a_e{m}"
        ir.emit(f"  br i1 {ok}, label %{lt}, label %{le}"); ir.emit(f"{lt}:")
        ir.st_g("%dm_out", ir.iadd(aos, ir.zext64(ir.iadd(str(12 + m * 4), ci)), "i64"), ir.fmul(dx1_mc, invp))
        ir.emit(f"  br label %{le}"); ir.emit(f"{le}:")
    dp1_s = ir.shfl_sum4(dp1)
    ir.emit(f"  br i1 {ir.iand(in_m, ir.icmp('eq', ci, '0'), 'i1')}, label %p2a_dp, label %rbp_s2"); ir.emit("p2a_dp:")
    ir.st_s(ir.iadd(sb, "84"), dp1_s); ir.emit("  br label %rbp_s2")

    ir.emit("rbp_p2bc:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(2 * g_sz))}, label %rbp_p2b, label %rbp_p2cc"); ir.emit("rbp_p2b:")
    tb = ir.isub(tid, str(g_sz)); lab = ir.ilshr(tb, "2"); cib = ir.iand(tb, "3"); in_mb = ir.icmp("ult", tb, str(4 * M))
    atb = ir.iadd(base_n, lab); okb = ir.iand(in_mb, ir.icmp("slt", atb, "%N"), "i1"); lasb = ir.sel(in_mb, lab, "0", "i32")
    cbb = ir.iadd(str(cache_off), ir.ishl(lasb, "6")); sbb = ir.iadd(str(scratch_off), ir.imul(lasb, "96"))
    invpb = ir.ld_s(ir.iadd(cbb, "1"))
    dpm = ir.fadd(ir.ld_s(ir.iadd(sbb, ir.iadd("1", cib))), ir.ld_s(ir.iadd(sbb, ir.iadd("11", cib))))
    dqm = ir.fadd(ir.ld_s(ir.iadd(sbb, ir.iadd("6", cib))), ir.ld_s(ir.iadd(sbb, ir.iadd("16", cib))))
    g2m = list(_ld_s4(ir, ir.iadd(sbb, ir.iadd("64", ir.ishl(cib, "2")))))
    da2_m = [ir.fma(dqm, ir.ld_s_const(off_wp2 + k * 2 + 1), ir.fma(dpm, ir.ld_s_const(off_wp2 + k * 2), g2m[k])) for k in range(4)]
    dx2_m = _align4_T_s(ir, da2_m, off_wa2)
    dp2_s = ir.shfl_sum4(ir.dot4(dx2_m, list(_ld_s4(ir, ir.iadd(cbb, ir.iadd("24", ir.ishl(cib, "2")))))))
    ir.emit(f"  br i1 {ir.iand(in_mb, ir.icmp('eq', cib, '0'), 'i1')}, label %p2b_dp, label %p2b_dpe"); ir.emit("p2b_dp:")
    ir.st_s(ir.iadd(sbb, "85"), dp2_s); ir.emit("  br label %p2b_dpe"); ir.emit("p2b_dpe:")
    ir.emit(f"  br i1 {okb}, label %p2b_st, label %rbp_s2"); ir.emit("p2b_st:")
    aosb = ir.imul(ir.sext64(atb), "48", "i64")
    ir.st_g4("%dm_out", ir.iadd(aosb, ir.zext64(ir.iadd("24", ir.ishl(cib, "2"))), "i64"), *[ir.fmul(dx2_m[k], invpb) for k in range(4)])
    ir.emit("  br label %rbp_s2")

    ir.emit("rbp_p2cc:")
    tc = ir.isub(tid, str(2 * g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', tc, str(M))}, label %rbp_p2c, label %rbp_s2"); ir.emit("rbp_p2c:")
    atc = ir.iadd(base_n, tc); okc = ir.icmp("slt", atc, "%N")
    cbc = ir.iadd(str(cache_off), ir.ishl(tc, "6")); sbc = ir.iadd(str(scratch_off), ir.imul(tc, "96"))
    invpc = ir.ld_s(ir.iadd(cbc, "1"))
    dp4 = ir.fadd(ir.ld_s(ir.iadd(sbc, "5")), ir.ld_s(ir.iadd(sbc, "15")))
    dq4 = ir.fadd(ir.ld_s(ir.iadd(sbc, "10")), ir.ld_s(ir.iadd(sbc, "20")))
    g2_4 = list(_ld_s4(ir, ir.iadd(sbc, "80")))
    da2_4 = [ir.fma(dq4, ir.ld_s_const(off_wp2 + k * 2 + 1), ir.fma(dp4, ir.ld_s_const(off_wp2 + k * 2), g2_4[k])) for k in range(4)]
    dx2_4 = _align4_T_s(ir, da2_4, off_wa2)
    ir.st_s(ir.iadd(sbc, "86"), ir.dot4(dx2_4, list(_ld_s4(ir, ir.iadd(cbc, "40")))))
    ir.emit(f"  br i1 {okc}, label %p2c_st, label %rbp_s2"); ir.emit("p2c_st:")
    ir.st_g4("%dm_out", ir.iadd(ir.imul(ir.sext64(atc), "48", "i64"), "40", "i64"), *[ir.fmul(dx2_4[k], invpc) for k in range(4)])
    ir.emit("  br label %rbp_s2")
    ir.emit("rbp_s2:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(M))}, label %rbp_fin, label %rbp_done"); ir.emit("rbp_fin:")
    atf = ir.iadd(base_n, tid); ir.emit(f"  br i1 {ir.icmp('slt', atf, '%N')}, label %rbp_fok, label %rbp_done"); ir.emit("rbp_fok:")
    cbf = ir.iadd(str(cache_off), ir.ishl(tid, "6")); sbf = ir.iadd(str(scratch_off), ir.imul(tid, "96"))
    invpf = ir.ld_s(ir.iadd(cbf, "1"))
    dp_tot = ir.fadd(ir.fadd(ir.ld_s(ir.iadd(sbf, "84")), ir.ld_s(ir.iadd(sbf, "85"))), ir.ld_s(ir.iadd(sbf, "86")))
    dm1 = ir.fmul(ir.fma(ir.fneg(dp_tot), invpf, _ld_dd(tid, 61)), ir.fmul(f32_lit(0.5), invpf))
    ir.st_g4("%dm_out", ir.imul(ir.sext64(atf), "48", "i64"), ir.ld_s(sbf), dm1, zero, zero)
    ir.emit("  br label %rbp_done"); ir.emit("rbp_done:")


def emit_rfr_ks4_m16_par_lr_ir(fn_name: str = "rfr_ks4_m16_par_lr") -> Tuple[str, int, int]:
    """60-reg 3-in-1 `rof_par_lr + fit_ks4_mg_m16_u3 + roba_par_lr` (384 thr, M=16, 29,696 B SMEM)."""
    M = 16; unroll = 3; n_threads = 384; sh_m = "4"
    stride_buf = 96 * M
    OFF_BUFA = 0; OFF_BUFB = stride_buf; OFF_CACHE = 4 * stride_buf; OFF_C = OFF_CACHE + M * 64
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    smem_bytes = (OFF_C + 256) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N")

    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("rc"); le = ir.lbl("rce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}"); ir.emit(f"{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v); ir.emit(f"  br label %{le}"); ir.emit(f"{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %rc_ms, label %rc_te_chk"); ir.emit("rc_ms:")
    ir.st_s(ir.iadd(tid, str(OFF_MEAN)), ir.ld_g("%mean", tid64))
    ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64))
    ir.emit("  br label %rc_te_chk"); ir.emit("rc_te_chk:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %rc_te, label %rc_done"); ir.emit("rc_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64)); ir.emit("  br label %rc_done"); ir.emit("rc_done:")
    ir.syncthreads()

    emit_rof_par_lr(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE)

    mg = ir.iand(tid, "3"); ks = ir.iand(ir.ilshr(tid, "2"), "3"); cg = ir.ilshr(tid, "4")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0); m0 = ir.ishl(mg, "2")
    my_c = ir.iadd(c0, ks); my_c64 = ir.zext64(my_c)
    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0"); bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0")
    my_off0 = ir.iadd(ir.ishl(my_c, sh_m), m0)

    def st_my(buf: int, vals4, sync: bool = True):
        bb = buf * stride_buf
        _st_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb)), *vals4)
        if sync:
            ir.syncthreads()

    def ld_my(buf: int):
        bb = buf * stride_buf
        return list(_ld_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb))))

    def mm(tag: str, w_arg: str, K: int, src_buf: int, init4):
        sb = src_buf * stride_buf; chunk = K // 4
        k_start = ir.imul(ks, str(chunk)); k_end = ir.iadd(k_start, str(chunk))
        ir.emit(f"  br label %{tag}_pre"); ir.emit(f"{tag}_pre:"); ir.emit(f"  br label %{tag}_lp"); ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ {k_start}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4):
                ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        kus = [kp if u == 0 else ir.iadd(kp, str(u)) for u in range(unroll)]
        wvs = [ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(kus[u]), "96", "i64"), c0_64, "i64")) for u in range(unroll)]
        cur = [list(r) for r in ap]
        for u in range(unroll):
            xo = ir.iadd(ir.ishl(kus[u], sh_m), m0)
            if sb != 0:
                xo = ir.iadd(xo, str(sb))
            xm = _ld_s4(ir, xo); wu = wvs[u]
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an[j][m] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_rs"); ir.emit(f"{tag}_rs:")
        out = []
        for m in range(4):
            t0 = ir.fadd(ir.sel(bit1, an[2][m], an[0][m]), ir.shfl_xor_f32(ir.sel(bit1, an[0][m], an[2][m]), "8"))
            t1 = ir.fadd(ir.sel(bit1, an[3][m], an[1][m]), ir.shfl_xor_f32(ir.sel(bit1, an[1][m], an[3][m]), "8"))
            v = ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), "4"))
            out.append(v if init4[m] == zero else ir.fadd(init4[m], v))
        return out

    b0v = ir.ld_g("%b0", my_c64); z0 = mm("l0", "%w0", 72, 0, [b0v] * 4)
    h0, ds0 = zip(*[_silu_dsilu(ir, v) for v in z0]); st_my(1, list(h0), False); st_my(2, list(ds0), True)
    b1v = ir.ld_g("%b1", my_c64); z1 = mm("l1", "%w1", 96, 1, [b1v] * 4)
    h0r = ld_my(1); h1, ds1 = [], []
    for i in range(4):
        s, ds = _silu_dsilu(ir, z1[i]); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my(0, h1, False); st_my(3, ds1, True)
    b2v = ir.ld_g("%b2", my_c64); z2 = mm("l2", "%w2", 96, 0, [b2v] * 4); w3v = ir.ld_g("%w3", my_c64)
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, z2[i])[1]) for i in range(4)], True)
    dh1 = mm("b2", "%w2T", 96, 1, [ir.ld_g("%w3", my_c64)] * 4); ds1r = ld_my(3)
    st_my(3, dh1, False); st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], True)
    dh0 = mm("b1", "%w1T", 96, 0, ld_my(3)); ds0r = ld_my(2); st_my(1, [ir.fmul(dh0[i], ds0r[i]) for i in range(4)], True)
    dd = mm("b0", "%w0T", 96, 1, [zero] * 4); st_my(0, dd, True)

    emit_roba_par_lr(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m4_par_ir(fn_name: str = "sup_m4_par") -> Tuple[str, int, int]:
    """1-Wave Split-Channel 4-in-1 Super-Kernel (`M=4, 384 thr, 101 regs, 8,192 B SMEM`):
    Optimal for G06-S (33.4 us), A08-S (36.1 us), A01-S (39.0 us; 144 blks = 1 wave @ 3 blks/SM!).
    """
    M = 4; n_threads = 384; sh_m = "2"
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_MOM, OFF_LT, OFF_ACT, OFF_CACHE = 512, 680, 684, 688
    OFF_BUFA = 1024; STRIDE_BUF = 384
    OFF_BUFB = OFF_BUFA + STRIDE_BUF  # 1408 (roba_par_lr scratch[4*96=384])
    OFF_P1SCR = 1792
    smem_bytes = 2048 * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _SUP_30_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")

    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, pf_len)}, label %l_pf, label %l_pf_e"); ir.emit("l_pf:")
    ir.st_s(tid, ir.ld_g("%pf_packed", tid64)); ir.emit("  br label %l_pf_e"); ir.emit("l_pf_e:")
    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("lc"); le = ir.lbl("lce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}"); ir.emit(f"{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v); ir.emit(f"  br label %{le}"); ir.emit(f"{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %l_mi, label %l_mi_e"); ir.emit("l_mi:")
    ir.st_s(ir.iadd(tid, str(OFF_MEAN)), ir.ld_g("%mean", tid64)); ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64))
    ir.emit("  br label %l_mi_e"); ir.emit("l_mi_e:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %l_te, label %l_te_e"); ir.emit("l_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64)); ir.emit("  br label %l_te_e"); ir.emit("l_te_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '4')}, label %z_act, label %z_act_e"); ir.emit("z_act:")
    ir.st_s(ir.iadd(str(OFF_ACT), tid), "0", "i32", 4); ir.emit("  br label %z_act_e"); ir.emit("z_act_e:")
    ir.syncthreads()

    cell = [ir.ld_g("%cell", str(k)) for k in range(9)]
    sub = ir.iand(tid, "31")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi")

    ir.emit("p1_lo:")
    w_lo = ir.ilshr(tid, "5"); la_lo = ir.iand(w_lo, "3"); grp_lo = ir.ilshr(w_lo, "2")
    lane64 = ir.iadd(ir.ishl(grp_lo, "5"), sub); at_lo = ir.iadd(base_n, la_lo); ok_lo = ir.icmp("slt", at_lo, "%N")
    sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', lane64, '0')}, label %st_lt, label %st_lt_e"); ir.emit("st_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f); ir.emit("  br label %st_lt_e"); ir.emit("st_lt_e:")
    cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
    rb_lo = ir.imul(sa64_lo, cap64, "i64"); tiK_lo = ir.imul(ti, "%K")
    ir.emit("  br label %lo_hdr"); ir.emit("lo_hdr:")
    kp = ir.tmp("k"); kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {lane64}, %st_lt_e ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(22)]; an = [ir.tmp(f"an{c}") for c in range(22)]
    for c in range(22):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done")
    ir.emit("lo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4); j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
    dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
    dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg")
    ir.emit("lo_b:")
    px_h = ir.tmp("pxh"); ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kn_h = ir.tmp("knh"); ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe"); ir.emit("lo_cp:")
    pac = ir.tmp("pac"); asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(asl), "i64"), pk, "i32", 4); ir.emit("  br label %lo_cpe"); ir.emit("lo_cpe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h"); kb_raw = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb_raw, nb_m1), kb_raw, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16"); sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    upd = [None] * 22; upd[0] = ir.fadd(ap[0], chi2); upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        g = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
        p = ir.fmul(ir.fma(g, sc, sh), chi); upd[2 + c] = ir.fadd(ap[2 + c], p)
        if c < 4:
            pc = ir.fmul(p, chi)
            upd[10 + c] = ir.fma(ux, pc, ap[10 + c]); upd[14 + c] = ir.fma(uy, pc, ap[14 + c]); upd[18 + c] = ir.fma(uz, pc, ap[18 + c])
    ir.emit("  br label %lo_mrg"); ir.emit("lo_mrg:")
    for c in range(22):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {upd[c]}, %lo_cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 64"); ir.emit("  br label %lo_hdr")
    ir.emit("lo_done:")
    wred_lo = [ir.shfl_sum32(ap[c]) for c in range(22)]
    ir.emit(f"  br i1 {ir.icmp('eq', sub, '0')}, label %lo_sw, label %p1_sy"); ir.emit("lo_sw:")
    wb_lo = ir.iadd(str(OFF_P1SCR), ir.iadd(ir.imul(grp_lo, "88"), la_lo))
    for c in range(22):
        ir.st_s(wb_lo if c == 0 else ir.iadd(wb_lo, str(c * 4)), wred_lo[c])
    ir.emit("  br label %p1_sy")

    ir.emit("p1_hi:")
    la_hi = ir.isub(ir.ilshr(tid, "5"), "8"); at_hi = ir.iadd(base_n, la_hi); ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64"); tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    ir.emit("  br label %hi_hdr"); ir.emit("hi_hdr:")
    kh = ir.tmp("kh"); khn = ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {sub}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"h{c}") for c in range(20)]; ahn = [ir.tmp(f"hn{c}") for c in range(20)]
    for c in range(20):
        ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done")
    ir.emit("hi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4); jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, cell[6], ir.fma(syfh, cell[3], ir.fma(sxfh, cell[0], xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, cell[7], ir.fma(syfh, cell[4], ir.fma(sxfh, cell[1], yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, cell[8], ir.fma(syfh, cell[5], ir.fma(sxfh, cell[2], zjh))), zh)
    r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg")
    ir.emit("hi_b:")
    rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14))); inv_rh = ir.frcp(rh)
    uxh = ir.fmul(dxh, inv_rh); uyh = ir.fmul(dyh, inv_rh); uzh = ir.fmul(dzh, inv_rh)
    u_eh = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), rh), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_eh = ir.fsub(f32_lit(1.0), u_eh); u2h = ir.fmul(u_eh, u_eh)
    polyh = ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chih = ir.fmul(ir.fmul(u2h, u2h), polyh); chi2h = ir.fmul(chih, chih)
    rfh = ir.fmul(rh, "%inv_h"); kbh = ir.fptosi32(rfh); k_bh = ir.sel(ir.icmp("slt", kbh, nb_m1), kbh, nb_m1, "i32")
    th = ir.fsub(rfh, ir.sitofp32(k_bh))
    pb_bh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16"); sb_bh = ir.imul(ir.sext64(k_bh), "32", "i64")
    un2h = ir.dot3(uxh, uyh, uzh, uxh, uyh, uzh); s3l = f32_lit(S3)
    b2h = [
        ir.fmul(s3l, ir.fmul(uxh, uyh)), ir.fmul(s3l, ir.fmul(uyh, uzh)),
        ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(f32_lit(3.0), ir.fmul(uzh, uzh)), un2h)),
        ir.fmul(s3l, ir.fmul(uxh, uzh)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
    ]
    uh = [None] * 20
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_bh if c == 0 else ir.iadd(sb_bh, str(c * 4), "i64"))
        g = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_bh if c == 0 else ir.iadd(pb_bh, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_bh, str(c * 2 + 1)))
        pc = ir.fmul(ir.fma(g, sc, sh), chi2h)
        for m in range(5):
            uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
    ir.emit("  br label %hi_mrg"); ir.emit("hi_mrg:")
    for c in range(20):
        ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 32"); ir.emit("  br label %hi_hdr")
    ir.emit("hi_done:")
    wred_hi = [ir.shfl_sum32(ah[c]) for c in range(20)]
    ir.emit(f"  br i1 {ir.icmp('eq', sub, '0')}, label %hi_sw, label %p1_sy"); ir.emit("hi_sw:")
    for c in range(20):
        ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * 4), la_hi), wred_hi[c])
    ir.emit("  br label %p1_sy")
    ir.emit("p1_sy:"); ir.syncthreads()

    at_wb = ir.iadd(base_n, tid)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', tid, '4'), ir.icmp('slt', at_wb, '%N'), 'i1')}, label %wb_ac, label %wb_ace"); ir.emit("wb_ac:")
    ir.st_g("%act_cnt", ir.sext64(at_wb), ir.ld_s(ir.iadd(str(OFF_ACT), tid), "i32", 4), "i32", 4); ir.emit("  br label %wb_ace"); ir.emit("wb_ace:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '88')}, label %p1_sum, label %p1_s2"); ir.emit("p1_sum:")
    ir.st_s(ir.iadd(str(OFF_MOM), tid), ir.fadd(ir.ld_s(ir.iadd(str(OFF_P1SCR), tid)), ir.ld_s(ir.iadd(str(OFF_P1SCR + 88), tid))))
    ir.emit("  br label %p1_s2"); ir.emit("p1_s2:"); ir.syncthreads()

    emit_rof_par_lr(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE,
        moments_in_sram=True, off_mom=OFF_MOM, ltype_in_sram=True, off_lt=OFF_LT,
    )

    ks = ir.iand(tid, "15"); cg = ir.ilshr(tid, "4")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0); k_start = ir.imul(ks, "6")
    bit3 = ir.icmp("ne", ir.iand(ks, "8"), "0"); bit2 = ir.icmp("ne", ir.iand(ks, "4"), "0")
    bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0"); bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
    ch_r = ir.ilshr(tid, "2"); ch_r64 = ir.zext64(ch_r)
    b0_r = ir.ld_g("%b0", ch_r64); b1_r = ir.ld_g("%b1", ch_r64); b2_r = ir.ld_g("%b2", ch_r64); w3_r = ir.ld_g("%w3", ch_r64)

    def mm16(tag: str, w_arg: str, K: int, src_off: int, init_r: str) -> str:
        n_act = K // 6
        if n_act < 16:
            ir.emit(f"  br i1 {ir.icmp('ult', ks, str(n_act))}, label %{tag}_go, label %{tag}_z")
            ir.emit(f"{tag}_go:")
        wvs = [ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(k_start if u == 0 else ir.iadd(k_start, str(u))), "96", "i64"), c0_64, "i64")) for u in range(6)]
        acc = [[zero] * 4 for _ in range(4)]
        for u in range(6):
            ku = k_start if u == 0 else ir.iadd(k_start, str(u))
            xm = _ld_s4(ir, ir.iadd(str(src_off), ir.ishl(ku, "2")))
            wu = wvs[u]
            for j in range(4):
                for m in range(4):
                    acc[j][m] = ir.fmul(wu[j], xm[m]) if u == 0 else ir.fma(wu[j], xm[m], acc[j][m])
        if n_act < 16:
            ir.emit(f"  br label %{tag}_m"); ir.emit(f"{tag}_z:"); ir.emit(f"  br label %{tag}_m"); ir.emit(f"{tag}_m:")
            am = [[ir.tmp("am") for _ in range(4)] for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ir.emit(f"  {am[j][m]} = phi float [ {acc[j][m]}, %{tag}_go ], [ {zero}, %{tag}_z ]")
            acc = am
        a8 = [[ir.fadd(ir.sel(bit3, acc[j + 2][m], acc[j][m]), ir.shfl_xor_f32(ir.sel(bit3, acc[j][m], acc[j + 2][m]), "8")) for m in range(4)] for j in range(2)]
        a4 = [ir.fadd(ir.sel(bit2, a8[1][m], a8[0][m]), ir.shfl_xor_f32(ir.sel(bit2, a8[0][m], a8[1][m]), "4")) for m in range(4)]
        a2 = [ir.fadd(ir.sel(bit1, a4[m + 2], a4[m]), ir.shfl_xor_f32(ir.sel(bit1, a4[m], a4[m + 2]), "2")) for m in range(2)]
        v = ir.fadd(ir.sel(bit0, a2[1], a2[0]), ir.shfl_xor_f32(ir.sel(bit0, a2[0], a2[1]), "1"))
        return v if init_r == zero else ir.fadd(init_r, v)

    z0 = mm16("l0", "%w0", 72, OFF_BUFA, b0_r); h0, ds0 = _silu_dsilu(ir, z0)
    ir.st_s(ir.iadd(str(OFF_BUFB), tid), h0); ir.syncthreads()
    z1 = mm16("l1", "%w1", 96, OFF_BUFB, b1_r); s1, ds1 = _silu_dsilu(ir, z1)
    ir.st_s(ir.iadd(str(OFF_BUFA), tid), ir.fadd(h0, s1)); ir.syncthreads()
    z2 = mm16("l2", "%w2", 96, OFF_BUFA, b2_r); _, ds2 = _silu_dsilu(ir, z2)
    ir.st_s(ir.iadd(str(OFF_BUFB), tid), ir.fmul(w3_r, ds2)); ir.syncthreads()
    dh1 = mm16("b2", "%w2T", 96, OFF_BUFB, w3_r)
    ir.st_s(ir.iadd(str(OFF_BUFA), tid), ir.fmul(dh1, ds1)); ir.syncthreads()
    dh0 = mm16("b1", "%w1T", 96, OFF_BUFA, dh1)
    ir.st_s(ir.iadd(str(OFF_BUFB), tid), ir.fmul(dh0, ds0)); ir.syncthreads()
    dd = mm16("b0", "%w0T", 96, OFF_BUFB, zero)
    ir.st_s(ir.iadd(str(OFF_BUFA), tid), dd); ir.syncthreads()

    emit_roba_par_lr(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB,
        moments_in_sram=True, off_mom=OFF_MOM,
    )
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m8_par_ir(fn_name: str = "sup_m8_par") -> Tuple[str, int, int]:
    """1-Wave Split-Channel 4-in-1 Super-Kernel (`M=8, 384 thr, 102 regs, 17,920 B SMEM`):
    Optimal for G06-M (864 atoms = 108 blks -> 42.1 us!).
    """
    M = 8; unroll = 3; n_threads = 384; sh_m = "3"
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_MOM, OFF_LT, OFF_ACT, OFF_CACHE = 512, 848, 856, 864
    OFF_BUFA = 1408; stride_buf = 96 * M; OFF_BUFB = OFF_BUFA + stride_buf
    smem_bytes = (OFF_BUFA + 4 * stride_buf) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _SUP_30_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")

    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, pf_len)}, label %l_pf, label %l_pf_e"); ir.emit("l_pf:")
    ir.st_s(tid, ir.ld_g("%pf_packed", tid64)); ir.emit("  br label %l_pf_e"); ir.emit("l_pf_e:")
    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("lc"); le = ir.lbl("lce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}"); ir.emit(f"{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v); ir.emit(f"  br label %{le}"); ir.emit(f"{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %l_mi, label %l_mi_e"); ir.emit("l_mi:")
    ir.st_s(ir.iadd(tid, str(OFF_MEAN)), ir.ld_g("%mean", tid64)); ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64))
    ir.emit("  br label %l_mi_e"); ir.emit("l_mi_e:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %l_te, label %l_te_e"); ir.emit("l_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64)); ir.emit("  br label %l_te_e"); ir.emit("l_te_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '8')}, label %z_act, label %z_act_e"); ir.emit("z_act:")
    ir.st_s(ir.iadd(str(OFF_ACT), tid), "0", "i32", 4); ir.emit("  br label %z_act_e"); ir.emit("z_act_e:")
    ir.syncthreads()

    cell = [ir.ld_g("%cell", str(k)) for k in range(9)]
    sub16 = ir.iand(tid, "15")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi")

    ir.emit("p1_lo:")
    la_lo = ir.iand(ir.ilshr(tid, "4"), "7"); grp_lo = ir.ilshr(tid, "7")
    lane32 = ir.iadd(ir.ishl(grp_lo, "4"), sub16); at_lo = ir.iadd(base_n, la_lo); ok_lo = ir.icmp("slt", at_lo, "%N")
    sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', lane32, '0')}, label %st_lt, label %st_lt_e"); ir.emit("st_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f); ir.emit("  br label %st_lt_e"); ir.emit("st_lt_e:")
    cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
    rb_lo = ir.imul(sa64_lo, cap64, "i64"); tiK_lo = ir.imul(ti, "%K")
    ir.emit("  br label %lo_hdr"); ir.emit("lo_hdr:")
    kp = ir.tmp("k"); kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {lane32}, %st_lt_e ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(22)]; an = [ir.tmp(f"an{c}") for c in range(22)]
    for c in range(22):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done")
    ir.emit("lo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4); j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
    dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
    dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg")
    ir.emit("lo_b:")
    px_h = ir.tmp("pxh"); ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kn_h = ir.tmp("knh"); ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe"); ir.emit("lo_cp:")
    pac = ir.tmp("pac"); asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(asl), "i64"), pk, "i32", 4); ir.emit("  br label %lo_cpe"); ir.emit("lo_cpe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h"); kb_raw = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb_raw, nb_m1), kb_raw, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16"); sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    upd = [None] * 22; upd[0] = ir.fadd(ap[0], chi2); upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        g = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
        p = ir.fmul(ir.fma(g, sc, sh), chi); upd[2 + c] = ir.fadd(ap[2 + c], p)
        if c < 4:
            pc = ir.fmul(p, chi)
            upd[10 + c] = ir.fma(ux, pc, ap[10 + c]); upd[14 + c] = ir.fma(uy, pc, ap[14 + c]); upd[18 + c] = ir.fma(uz, pc, ap[18 + c])
    ir.emit("  br label %lo_mrg"); ir.emit("lo_mrg:")
    for c in range(22):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {upd[c]}, %lo_cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 32"); ir.emit("  br label %lo_hdr")
    ir.emit("lo_done:")
    wred_lo = [_shfl_sum_n(ir, ap[c], 16) for c in range(22)]
    ir.emit(f"  br i1 {ir.icmp('eq', sub16, '0')}, label %lo_sw, label %p1_sy"); ir.emit("lo_sw:")
    wb_lo = ir.iadd(str(OFF_BUFA), ir.iadd(ir.imul(grp_lo, "176"), la_lo))
    for c in range(22):
        ir.st_s(wb_lo if c == 0 else ir.iadd(wb_lo, str(c * 8)), wred_lo[c])
    ir.emit("  br label %p1_sy")

    ir.emit("p1_hi:")
    la_hi = ir.iand(ir.ilshr(tid, "4"), "7"); at_hi = ir.iadd(base_n, la_hi); ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64"); tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    ir.emit("  br label %hi_hdr"); ir.emit("hi_hdr:")
    kh = ir.tmp("kh"); khn = ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {sub16}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"h{c}") for c in range(20)]; ahn = [ir.tmp(f"hn{c}") for c in range(20)]
    for c in range(20):
        ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done")
    ir.emit("hi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4); jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, cell[6], ir.fma(syfh, cell[3], ir.fma(sxfh, cell[0], xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, cell[7], ir.fma(syfh, cell[4], ir.fma(sxfh, cell[1], yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, cell[8], ir.fma(syfh, cell[5], ir.fma(sxfh, cell[2], zjh))), zh)
    r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg")
    ir.emit("hi_b:")
    rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14))); inv_rh = ir.frcp(rh)
    uxh = ir.fmul(dxh, inv_rh); uyh = ir.fmul(dyh, inv_rh); uzh = ir.fmul(dzh, inv_rh)
    u_eh = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), rh), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_eh = ir.fsub(f32_lit(1.0), u_eh); u2h = ir.fmul(u_eh, u_eh)
    polyh = ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chih = ir.fmul(ir.fmul(u2h, u2h), polyh); chi2h = ir.fmul(chih, chih)
    rfh = ir.fmul(rh, "%inv_h"); kbh = ir.fptosi32(rfh); k_bh = ir.sel(ir.icmp("slt", kbh, nb_m1), kbh, nb_m1, "i32")
    th = ir.fsub(rfh, ir.sitofp32(k_bh))
    pb_bh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16"); sb_bh = ir.imul(ir.sext64(k_bh), "32", "i64")
    un2h = ir.dot3(uxh, uyh, uzh, uxh, uyh, uzh); s3l = f32_lit(S3)
    b2h = [
        ir.fmul(s3l, ir.fmul(uxh, uyh)), ir.fmul(s3l, ir.fmul(uyh, uzh)),
        ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(f32_lit(3.0), ir.fmul(uzh, uzh)), un2h)),
        ir.fmul(s3l, ir.fmul(uxh, uzh)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
    ]
    uh = [None] * 20
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_bh if c == 0 else ir.iadd(sb_bh, str(c * 4), "i64"))
        g = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_bh if c == 0 else ir.iadd(pb_bh, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_bh, str(c * 2 + 1)))
        pc = ir.fmul(ir.fma(g, sc, sh), chi2h)
        for m in range(5):
            uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
    ir.emit("  br label %hi_mrg"); ir.emit("hi_mrg:")
    for c in range(20):
        ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 16"); ir.emit("  br label %hi_hdr")
    ir.emit("hi_done:")
    wred_hi = [_shfl_sum_n(ir, ah[c], 16) for c in range(20)]
    ir.emit(f"  br i1 {ir.icmp('eq', sub16, '0')}, label %hi_sw, label %p1_sy"); ir.emit("hi_sw:")
    for c in range(20):
        ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * 8), la_hi), wred_hi[c])
    ir.emit("  br label %p1_sy")
    ir.emit("p1_sy:"); ir.syncthreads()

    at_wb = ir.iadd(base_n, tid)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', tid, '8'), ir.icmp('slt', at_wb, '%N'), 'i1')}, label %wb_ac, label %wb_ace"); ir.emit("wb_ac:")
    ir.st_g("%act_cnt", ir.sext64(at_wb), ir.ld_s(ir.iadd(str(OFF_ACT), tid), "i32", 4), "i32", 4); ir.emit("  br label %wb_ace"); ir.emit("wb_ace:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '176')}, label %p1_sum, label %p1_s2"); ir.emit("p1_sum:")
    ir.st_s(ir.iadd(str(OFF_MOM), tid), ir.fadd(ir.ld_s(ir.iadd(str(OFF_BUFA), tid)), ir.ld_s(ir.iadd(str(OFF_BUFA + 176), tid))))
    ir.emit("  br label %p1_s2"); ir.emit("p1_s2:"); ir.syncthreads()

    emit_rof_par_lr(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE,
        moments_in_sram=True, off_mom=OFF_MOM, ltype_in_sram=True, off_lt=OFF_LT,
    )

    mg = ir.iand(tid, "1"); ks = ir.iand(ir.ilshr(tid, "1"), "7"); cg = ir.ilshr(tid, "4")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0); m0 = ir.ishl(mg, "2")
    my_c = ir.iadd(c0, ir.iand(ks, "3")); my_c64 = ir.zext64(my_c)
    my_m2 = ir.iadd(m0, ir.ilshr(ir.iand(ks, "4"), "1"))
    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0"); bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0"); bit2 = ir.icmp("ne", ir.iand(ks, "4"), "0")
    my_off2 = ir.iadd(str(OFF_BUFA), ir.iadd(ir.ishl(my_c, sh_m), my_m2))

    def st_my2(buf: int, vals2, sync: bool = True):
        bb = buf * stride_buf
        o0 = my_off2 if bb == 0 else ir.iadd(my_off2, str(bb))
        ir.st_s(o0, vals2[0]); ir.st_s(ir.iadd(o0, "1"), vals2[1])
        if sync:
            ir.syncthreads()

    def ld_my2(buf: int):
        bb = buf * stride_buf
        o0 = my_off2 if bb == 0 else ir.iadd(my_off2, str(bb))
        return [ir.ld_s(o0), ir.ld_s(ir.iadd(o0, "1"))]

    def mm8(tag: str, w_arg: str, K: int, src_buf: int, init2):
        sb = OFF_BUFA + src_buf * stride_buf; chunk = K // 8
        k_start = ir.imul(ks, str(chunk)); k_end = ir.iadd(k_start, str(chunk))
        ir.emit(f"  br label %{tag}_pre"); ir.emit(f"{tag}_pre:"); ir.emit(f"  br label %{tag}_lp"); ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ {k_start}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap2 = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an2 = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4):
                ir.emit(f"  {ap2[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an2[j][m]}, %{tag}_lp ]")
        kus = [kp if u == 0 else ir.iadd(kp, str(u)) for u in range(unroll)]
        wvs = [ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(kus[u]), "96", "i64"), c0_64, "i64")) for u in range(unroll)]
        cur = [list(r) for r in ap2]
        for u in range(unroll):
            xo = ir.iadd(str(sb), ir.iadd(ir.ishl(kus[u], sh_m), m0))
            xm = _ld_s4(ir, xo); wu = wvs[u]
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an2[j][m] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_rs"); ir.emit(f"{tag}_rs:")
        out = []
        for ms in range(2):
            a2 = [ir.fadd(ir.sel(bit2, an2[j][ms + 2], an2[j][ms]), ir.shfl_xor_f32(ir.sel(bit2, an2[j][ms], an2[j][ms + 2]), "8")) for j in range(4)]
            t0 = ir.fadd(ir.sel(bit1, a2[2], a2[0]), ir.shfl_xor_f32(ir.sel(bit1, a2[0], a2[2]), "4"))
            t1 = ir.fadd(ir.sel(bit1, a2[3], a2[1]), ir.shfl_xor_f32(ir.sel(bit1, a2[1], a2[3]), "4"))
            v = ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), "2"))
            out.append(v if init2[ms] == zero else ir.fadd(init2[ms], v))
        return out

    b0v = ir.ld_g("%b0", my_c64); z0 = mm8("l0", "%w0", 72, 0, [b0v, b0v])
    h0, ds0 = zip(*[_silu_dsilu(ir, v) for v in z0]); st_my2(1, list(h0), False); st_my2(2, list(ds0), True)
    b1v = ir.ld_g("%b1", my_c64); z1 = mm8("l1", "%w1", 96, 1, [b1v, b1v])
    h0r = ld_my2(1); h1, ds1 = [], []
    for i in range(2):
        s, ds = _silu_dsilu(ir, z1[i]); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my2(0, h1, False); st_my2(3, ds1, True)
    b2v = ir.ld_g("%b2", my_c64); z2 = mm8("l2", "%w2", 96, 0, [b2v, b2v]); w3v = ir.ld_g("%w3", my_c64)
    st_my2(1, [ir.fmul(w3v, _silu_dsilu(ir, z2[i])[1]) for i in range(2)], True)
    dh1 = mm8("b2", "%w2T", 96, 1, [ir.ld_g("%w3", my_c64)] * 2); ds1r = ld_my2(3)
    st_my2(3, dh1, False); st_my2(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(2)], True)
    dh0 = mm8("b1", "%w1T", 96, 0, ld_my2(3)); ds0r = ld_my2(2); st_my2(1, [ir.fmul(dh0[i], ds0r[i]) for i in range(2)], True)
    dd = mm8("b0", "%w0T", 96, 1, [zero, zero]); st_my2(0, dd, True)

    emit_roba_par_lr(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB,
        moments_in_sram=True, off_mom=OFF_MOM,
    )
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m16_par_ir(fn_name: str = "sup_m16_par") -> Tuple[str, int, int]:
    """1-Wave Zero-2nd-Barrier Split-Channel 4-in-1 Super-Kernel (`M=16, 384 thr, 93 regs, 33,792 B SMEM`):
    Optimal for A01-M (1944 -> 122 blks: 69.0 us!) and A08-M (2048 -> 128 blks: 66.2 us!).
    """
    M = 16; unroll = 3; n_threads = 384; sh_m = "4"
    stride_buf = 96 * M
    OFF_BUFA = 0; OFF_BUFB = stride_buf
    OFF_CACHE = 4 * stride_buf      # 6144
    OFF_MOM   = OFF_CACHE + M * 64  # 7168
    OFF_C     = 7872
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    OFF_CELL, OFF_LT, OFF_ACT = OFF_C + 244, OFF_C + 256, OFF_C + 272
    OFF_PF = 8192
    smem_bytes = 8448 * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _SUP_30_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")

    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, pf_len)}, label %l_pf, label %l_pf_e"); ir.emit("l_pf:")
    ir.st_s(ir.iadd(str(OFF_PF), tid), ir.ld_g("%pf_packed", tid64)); ir.emit("  br label %l_pf_e"); ir.emit("l_pf_e:")
    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False), ("%cell", OFF_CELL, 9, False)):
        lt = ir.lbl("lc"); le = ir.lbl("lce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}"); ir.emit(f"{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v); ir.emit(f"  br label %{le}"); ir.emit(f"{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %l_mi, label %l_mi_e"); ir.emit("l_mi:")
    ir.st_s(ir.iadd(tid, str(OFF_MEAN)), ir.ld_g("%mean", tid64)); ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64))
    ir.emit("  br label %l_mi_e"); ir.emit("l_mi_e:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %l_te, label %l_te_e"); ir.emit("l_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64)); ir.emit("  br label %l_te_e"); ir.emit("l_te_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '16')}, label %z_act, label %z_act_e"); ir.emit("z_act:")
    ir.st_s(ir.iadd(str(OFF_ACT), tid), "0", "i32", 4); ir.emit("  br label %z_act_e"); ir.emit("z_act_e:")
    ir.syncthreads()

    def c_s(k: int):
        return ir.ld_s_const(OFF_CELL + k)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi")

    ir.emit("p1_lo:")
    la_lo = ir.ilshr(tid, "4"); ln16 = ir.iand(tid, "15")
    at_lo = ir.iadd(base_n, la_lo); ok_lo = ir.icmp("slt", at_lo, "%N")
    sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', ln16, '0')}, label %st_lt, label %st_lt_e"); ir.emit("st_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f); ir.emit("  br label %st_lt_e"); ir.emit("st_lt_e:")
    cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
    rb_lo = ir.imul(sa64_lo, cap64, "i64"); tiK_lo = ir.imul(ti, "%K")
    ir.emit("  br label %lo_hdr"); ir.emit("lo_hdr:")
    kp = ir.tmp("k"); kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {ln16}, %st_lt_e ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(22)]; an = [ir.tmp(f"an{c}") for c in range(22)]
    for c in range(22):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done")
    ir.emit("lo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4); j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, c_s(6), ir.fma(syf, c_s(3), ir.fma(sxf, c_s(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, c_s(7), ir.fma(syf, c_s(4), ir.fma(sxf, c_s(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, c_s(8), ir.fma(syf, c_s(5), ir.fma(sxf, c_s(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg")
    ir.emit("lo_b:")
    px_h = ir.tmp("pxh"); ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kn_h = ir.tmp("knh"); ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe"); ir.emit("lo_cp:")
    pac = ir.tmp("pac"); asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(asl), "i64"), pk, "i32", 4); ir.emit("  br label %lo_cpe"); ir.emit("lo_cpe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h"); kb_raw = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb_raw, nb_m1), kb_raw, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.iadd(str(OFF_PF), ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16"))
    sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    upd = [None] * 22; upd[0] = ir.fadd(ap[0], chi2); upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        g = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
        p = ir.fmul(ir.fma(g, sc, sh), chi); upd[2 + c] = ir.fadd(ap[2 + c], p)
        if c < 4:
            pc = ir.fmul(p, chi)
            upd[10 + c] = ir.fma(ux, pc, ap[10 + c]); upd[14 + c] = ir.fma(uy, pc, ap[14 + c]); upd[18 + c] = ir.fma(uz, pc, ap[18 + c])
    ir.emit("  br label %lo_mrg"); ir.emit("lo_mrg:")
    for c in range(22):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {upd[c]}, %lo_cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 16"); ir.emit("  br label %lo_hdr")
    ir.emit("lo_done:")
    wred_lo = [_shfl_sum_n(ir, ap[c], 16) for c in range(22)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln16, '0')}, label %lo_sw, label %p1_sy"); ir.emit("lo_sw:")
    for c in range(22):
        ir.st_s(ir.iadd(str(OFF_MOM + c * 16), la_lo), wred_lo[c])
    ir.emit(f"  br i1 {ok_lo}, label %lo_ac, label %p1_sy"); ir.emit("lo_ac:")
    ir.st_g("%act_cnt", sa64_lo, ir.ld_s(ir.iadd(str(OFF_ACT), la_lo), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy")

    ir.emit("p1_hi:")
    t_hi = ir.isub(tid, "256"); la_hi = ir.ilshr(t_hi, "3"); ln8 = ir.iand(t_hi, "7")
    at_hi = ir.iadd(base_n, la_hi); ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64"); tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    ir.emit("  br label %hi_hdr"); ir.emit("hi_hdr:")
    kh = ir.tmp("kh"); khn = ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {ln8}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"h{c}") for c in range(20)]; ahn = [ir.tmp(f"hn{c}") for c in range(20)]
    for c in range(20):
        ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done")
    ir.emit("hi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4); jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, c_s(6), ir.fma(syfh, c_s(3), ir.fma(sxfh, c_s(0), xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, c_s(7), ir.fma(syfh, c_s(4), ir.fma(sxfh, c_s(1), yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, c_s(8), ir.fma(syfh, c_s(5), ir.fma(sxfh, c_s(2), zjh))), zh)
    r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg")
    ir.emit("hi_b:")
    rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14))); inv_rh = ir.frcp(rh)
    uxh = ir.fmul(dxh, inv_rh); uyh = ir.fmul(dyh, inv_rh); uzh = ir.fmul(dzh, inv_rh)
    u_eh = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), rh), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_eh = ir.fsub(f32_lit(1.0), u_eh); u2h = ir.fmul(u_eh, u_eh)
    polyh = ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chih = ir.fmul(ir.fmul(u2h, u2h), polyh); chi2h = ir.fmul(chih, chih)
    rfh = ir.fmul(rh, "%inv_h"); kbh = ir.fptosi32(rfh); k_bh = ir.sel(ir.icmp("slt", kbh, nb_m1), kbh, nb_m1, "i32")
    th = ir.fsub(rfh, ir.sitofp32(k_bh))
    pb_bh = ir.iadd(str(OFF_PF), ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16"))
    sb_bh = ir.imul(ir.sext64(k_bh), "32", "i64")
    un2h = ir.dot3(uxh, uyh, uzh, uxh, uyh, uzh); s3l = f32_lit(S3)
    b2h = [
        ir.fmul(s3l, ir.fmul(uxh, uyh)), ir.fmul(s3l, ir.fmul(uyh, uzh)),
        ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(f32_lit(3.0), ir.fmul(uzh, uzh)), un2h)),
        ir.fmul(s3l, ir.fmul(uxh, uzh)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
    ]
    uh = [None] * 20
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_bh if c == 0 else ir.iadd(sb_bh, str(c * 4), "i64"))
        g = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_bh if c == 0 else ir.iadd(pb_bh, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_bh, str(c * 2 + 1)))
        pc = ir.fmul(ir.fma(g, sc, sh), chi2h)
        for m in range(5):
            uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
    ir.emit("  br label %hi_mrg"); ir.emit("hi_mrg:")
    for c in range(20):
        ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 8"); ir.emit("  br label %hi_hdr")
    ir.emit("hi_done:")
    wred_hi = [_shfl_sum_n(ir, ah[c], 8) for c in range(20)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln8, '0')}, label %hi_sw, label %p1_sy"); ir.emit("hi_sw:")
    for c in range(20):
        ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * 16), la_hi), wred_hi[c])
    ir.emit("  br label %p1_sy")
    ir.emit("p1_sy:"); ir.syncthreads()

    emit_rof_par_lr(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE,
        moments_in_sram=True, off_mom=OFF_MOM, ltype_in_sram=True, off_lt=OFF_LT,
    )

    mg = ir.iand(tid, "3"); ks = ir.iand(ir.ilshr(tid, "2"), "3"); cg = ir.ilshr(tid, "4")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0); m0 = ir.ishl(mg, "2")
    my_c = ir.iadd(c0, ks); my_c64 = ir.zext64(my_c)
    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0"); bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0")
    my_off0 = ir.iadd(ir.ishl(my_c, sh_m), m0)

    def st_my(buf: int, vals4, sync: bool = True):
        bb = buf * stride_buf
        _st_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb)), *vals4)
        if sync:
            ir.syncthreads()

    def ld_my(buf: int):
        bb = buf * stride_buf
        return list(_ld_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb))))

    def mm(tag: str, w_arg: str, K: int, src_buf: int, init4):
        sb = src_buf * stride_buf; chunk = K // 4
        k_start = ir.imul(ks, str(chunk)); k_end = ir.iadd(k_start, str(chunk))
        ir.emit(f"  br label %{tag}_pre"); ir.emit(f"{tag}_pre:"); ir.emit(f"  br label %{tag}_lp"); ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ {k_start}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap2 = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an2 = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4):
                ir.emit(f"  {ap2[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an2[j][m]}, %{tag}_lp ]")
        kus = [kp if u == 0 else ir.iadd(kp, str(u)) for u in range(unroll)]
        wvs = [ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(kus[u]), "96", "i64"), c0_64, "i64")) for u in range(unroll)]
        cur = [list(r) for r in ap2]
        for u in range(unroll):
            xo = ir.iadd(ir.ishl(kus[u], sh_m), m0)
            if sb != 0:
                xo = ir.iadd(xo, str(sb))
            xm = _ld_s4(ir, xo); wu = wvs[u]
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an2[j][m] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_rs"); ir.emit(f"{tag}_rs:")
        out = []
        for m in range(4):
            t0 = ir.fadd(ir.sel(bit1, an2[2][m], an2[0][m]), ir.shfl_xor_f32(ir.sel(bit1, an2[0][m], an2[2][m]), "8"))
            t1 = ir.fadd(ir.sel(bit1, an2[3][m], an2[1][m]), ir.shfl_xor_f32(ir.sel(bit1, an2[1][m], an2[3][m]), "8"))
            v = ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), "4"))
            out.append(v if init4[m] == zero else ir.fadd(init4[m], v))
        return out

    b0v = ir.ld_g("%b0", my_c64); z0 = mm("l0", "%w0", 72, 0, [b0v] * 4)
    h0, ds0 = zip(*[_silu_dsilu(ir, v) for v in z0]); st_my(1, list(h0), False); st_my(2, list(ds0), True)
    b1v = ir.ld_g("%b1", my_c64); z1 = mm("l1", "%w1", 96, 1, [b1v] * 4)
    h0r = ld_my(1); h1, ds1 = [], []
    for i in range(4):
        s, ds = _silu_dsilu(ir, z1[i]); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my(0, h1, False); st_my(3, ds1, True)
    b2v = ir.ld_g("%b2", my_c64); z2 = mm("l2", "%w2", 96, 0, [b2v] * 4); w3v = ir.ld_g("%w3", my_c64)
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, z2[i])[1]) for i in range(4)], True)
    dh1 = mm("b2", "%w2T", 96, 1, [ir.ld_g("%w3", my_c64)] * 4); ds1r = ld_my(3)
    st_my(3, dh1, False); st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], True)
    dh0 = mm("b1", "%w1T", 96, 0, ld_my(3)); ds0r = ld_my(2); st_my(1, [ir.fmul(dh0[i], ds0r[i]) for i in range(4)], True)
    dd = mm("b0", "%w0T", 96, 1, [zero] * 4); st_my(0, dd, True)

    emit_roba_par_lr(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB,
        moments_in_sram=True, off_mom=OFF_MOM,
    )
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_roba_lr_standalone_ir(fn_name: str = "roba_lr_32", block_atoms: int = 32) -> Tuple[str, int, int]:
    """100%-Active Standalone ROBA (`block_atoms=32 -> 128 thr, 93 regs, 12,800 B SMEM`):
    Beats `roba_shfl_16` on A01-L (26.9 vs 30.1 us) and A08-L (28.0 vs 42.1 us -> -14.1 us/step!).
    Args (8): moments[42,N], d_desc[72,N], wa1, wa2, wp2, inv_std[70], dm_out[N,48], i32 N
    """
    M = block_atoms; n_threads = 4 * M; sh_m = {16: "4", 32: "5"}[M]
    OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_AB = 0, 16, 32, 40, 128
    smem_bytes = (OFF_AB + M * 96) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %moments", "ptr addrspace(1) readonly %d_desc",
            "ptr addrspace(1) readonly %wa1", "ptr addrspace(1) readonly %wa2",
            "ptr addrspace(1) readonly %wp2", "ptr addrspace(1) readonly %inv_std",
            "ptr addrspace(1) writeonly %dm_out", "i32 %N",
        ],
        maxntidx=n_threads,
    )
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    n64 = ir.sext64("%N"); base_n = ir.ishl(bid, sh_m)
    la = ir.ilshr(tid, "2"); ci = ir.iand(tid, "3")
    atom = ir.iadd(base_n, la); ok = ir.icmp("slt", atom, "%N")
    a64 = ir.sext64(ir.sel(ok, atom, "0", "i32"))
    ab = ir.iadd(str(OFF_AB), ir.imul(la, "96"))
    c0 = ir.icmp("eq", ci, "0"); c1 = ir.icmp("eq", ci, "1"); c2 = ir.icmp("eq", ci, "2")

    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("lc"); le = ir.lbl("lce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}"); ir.emit(f"{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(tid if dst == 0 else ir.iadd(tid, str(dst)), v); ir.emit(f"  br label %{le}"); ir.emit(f"{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %lc_is, label %lc_done"); ir.emit("lc_is:")
    ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64)); ir.emit("  br label %lc_done"); ir.emit("lc_done:")
    ir.syncthreads()

    def _sel4(v0, v1, v2, v3):
        return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))

    def _sel4_i(v0, v1, v2, v3):
        return ir.sel(c0, str(v0), ir.sel(c1, str(v1), ir.sel(c2, str(v2), str(v3), "i32"), "i32"), "i32")

    def _ld_m(ch: int):
        return ir.ld_g("%moments", a64 if ch == 0 else ir.iadd(ir.imul(str(ch), n64, "i64"), a64, "i64"))

    def _ld_md(ch_i: str):
        return ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_i), n64, "i64"), a64, "i64"))

    def _ld_dd(col: int):
        return ir.fmul(ir.ld_g("%d_desc", a64 if col == 0 else ir.iadd(ir.imul(str(col), n64, "i64"), a64, "i64")), ir.ld_s_const(OFF_ISTD + col))

    def _ld_ddd(col_i: str):
        return ir.fmul(ir.ld_g("%d_desc", ir.iadd(ir.imul(ir.zext64(col_i), n64, "i64"), a64, "i64")), ir.ld_s(ir.iadd(str(OFF_ISTD), col_i)))

    def _q_to_p(M00, M11, M22, M01, M12, M02):
        return [
            ir.fmul(M01, f32_lit(INV_S2)), ir.fmul(M12, f32_lit(INV_S2)),
            ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
            ir.fmul(M02, f32_lit(INV_S2)), ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2)),
        ]

    # Phase 1: s0 + dm0 + a1 + a2 + p + q
    inv0 = ir.fdiv(f32_lit(1.0), ir.fsqrt(ir.fadd(_ld_m(0), f32_lit(0.25))))
    invp = ir.fdiv(f32_lit(1.0), ir.fsqrt(ir.fadd(_ld_m(1), f32_lit(0.25))))
    s0_a = _ld_md(ir.iadd("2", ci)); dx0_a = _ld_ddd(ci)
    s0_b = _ld_md(ir.iadd("6", ci)); dx0_b = _ld_ddd(ir.iadd("4", ci))
    d0_sum = ir.shfl_sum4(ir.fmul(ir.fneg(ir.fma(dx0_b, s0_b, ir.fmul(dx0_a, s0_a))), ir.fmul(inv0, inv0)))
    dm0 = ir.fmul(ir.fadd(_ld_dd(60), d0_sum), ir.fmul(f32_lit(0.5), inv0))
    aos = ir.imul(a64, "48", "i64")
    ir.emit(f"  br i1 {ok}, label %p1_st0, label %p1_c"); ir.emit("p1_st0:")
    ir.st_g("%dm_out", ir.iadd(aos, ir.zext64(ir.iadd("4", ci)), "i64"), ir.fmul(dx0_a, inv0))
    ir.st_g("%dm_out", ir.iadd(aos, ir.zext64(ir.iadd("8", ci)), "i64"), ir.fmul(dx0_b, inv0))
    ir.emit("  br label %p1_c"); ir.emit("p1_c:")
    w1_col = [ir.ld_s(ir.iadd(str(OFF_WA1 + r * 4), ci)) for r in range(4)]
    for m in range(3):
        ir.st_s(ir.iadd(ab, ir.iadd(str(12 + m * 4), ci)), ir.dot4([ir.fmul(_ld_m(10 + m * 4 + r), invp) for r in range(4)], w1_col))
    wp0 = [ir.ld_s_const(OFF_WP2 + r * 2) for r in range(4)]; wp1 = [ir.ld_s_const(OFF_WP2 + r * 2 + 1) for r in range(4)]
    m2_b = ir.iadd("22", ir.ishl(ci, "2"))
    xm2 = [ir.fmul(_ld_md(m2_b if r == 0 else ir.iadd(m2_b, str(r))), invp) for r in range(4)]
    a2m = _align4_s(ir, xm2, OFF_WA2)
    ir.st_s(ir.iadd(ab, ir.iadd("2", ci)), ir.dot4(a2m, wp0)); ir.st_s(ir.iadd(ab, ir.iadd("7", ci)), ir.dot4(a2m, wp1))
    _st_s4(ir, ir.iadd(ab, ir.iadd("24", ir.ishl(ci, "2"))), *xm2); _st_s4(ir, ir.iadd(ab, ir.iadd("44", ir.ishl(ci, "2"))), *a2m)
    ir.emit(f"  br i1 {c0}, label %p1_m4, label %p1_sy"); ir.emit("p1_m4:")
    ir.st_s(ab, dm0); ir.st_s(ir.iadd(ab, "1"), invp)
    xm4 = [ir.fmul(_ld_m(38 + r), invp) for r in range(4)]; a2_4 = _align4_s(ir, xm4, OFF_WA2)
    ir.st_s(ir.iadd(ab, "6"), ir.dot4(a2_4, wp0)); ir.st_s(ir.iadd(ab, "11"), ir.dot4(a2_4, wp1))
    _st_s4(ir, ir.iadd(ab, "40"), *xm4); _st_s4(ir, ir.iadd(ab, "60"), *a2_4)
    ir.emit("  br label %p1_sy"); ir.emit("p1_sy:"); ir.syncthreads()

    # Phase 2: G1 + 2-iter probe
    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    d1_0 = zero; d1_1 = zero; d1_2 = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = _sel4_i(8 + kt[0], 8 + kt[1], 8 + kt[2], 8 + kt[3])
        sc = _sel4(f32_lit(2.0) if col == 0 else f32_lit(S2), f32_lit(2.0) if col == 1 else f32_lit(S2),
                   f32_lit(2.0) if col == 2 else f32_lit(S2), f32_lit(2.0) if col == 3 else f32_lit(S2))
        sv = ir.fmul(sc, _ld_ddd(cidx))
        d1_0 = ir.fmul(sv, ir.ld_s(ir.iadd(ab, str(12 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(ab, str(12 + col))), d1_0)
        d1_1 = ir.fmul(sv, ir.ld_s(ir.iadd(ab, str(16 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(ab, str(16 + col))), d1_1)
        d1_2 = ir.fmul(sv, ir.ld_s(ir.iadd(ab, str(20 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(ab, str(20 + col))), d1_2)
    ir.st_s(ir.iadd(ab, ir.iadd("74", ci)), d1_0); ir.st_s(ir.iadd(ab, ir.iadd("78", ci)), d1_1); ir.st_s(ir.iadd(ab, ir.iadd("82", ci)), d1_2)

    ir.emit("  br label %p2_lp"); ir.emit("p2_lp:")
    bi = ir.tmp("bi"); bin_v = ir.tmp("bin")
    ir.emit(f"  {bi} = phi i32 [ 0, %p1_sy ], [ {bin_v}, %p2_lpe ]")
    is_b0 = ir.icmp("eq", bi, "0")
    cx = zero; cy = zero; cz = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = ir.iadd(bi, _sel4_i(28 + kt[0] * 2, 28 + kt[1] * 2, 28 + kt[2] * 2, 28 + kt[3] * 2))
        sc = _sel4(f32_lit(2.0 * INV_NEG_S5) if col == 0 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 1 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 2 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 3 else f32_lit(INV_NEG_S5_S2))
        cmv = ir.fmul(sc, _ld_ddd(cidx))
        cx = ir.fmul(cmv, ir.ld_s(ir.iadd(ab, str(12 + col)))) if col == 0 else ir.fma(cmv, ir.ld_s(ir.iadd(ab, str(12 + col))), cx)
        cy = ir.fmul(cmv, ir.ld_s(ir.iadd(ab, str(16 + col)))) if col == 0 else ir.fma(cmv, ir.ld_s(ir.iadd(ab, str(16 + col))), cy)
        cz = ir.fmul(cmv, ir.ld_s(ir.iadd(ab, str(20 + col)))) if col == 0 else ir.fma(cmv, ir.ld_s(ir.iadd(ab, str(20 + col))), cz)
    pb0 = ir.sel(is_b0, "2", "7", "i32")
    pv = [ir.ld_s(ir.iadd(ab, ir.iadd(pb0, str(k)))) for k in range(5)]
    Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4]))
    Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2])
    Q01 = ir.fmul(f32_lit(INV_S2), pv[0]); Q12 = ir.fmul(f32_lit(INV_S2), pv[1]); Q02 = ir.fmul(f32_lit(INV_S2), pv[3])
    ax = ir.ld_s(ir.iadd(ab, ir.iadd("12", ci))); ay = ir.ld_s(ir.iadd(ab, ir.iadd("16", ci))); az = ir.ld_s(ir.iadd(ab, ir.iadd("20", ci)))
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    dqc = ir.fmul(f32_lit(2.0), _ld_ddd(ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci)))
    dqx = ir.fmul(dqc, qx); dqy = ir.fmul(dqc, qy); dqz = ir.fmul(dqc, qz)
    tx = ir.fadd(dqx, cx); ty = ir.fadd(dqy, cy); tz = ir.fadd(dqz, cz)
    o0 = ir.iadd(ab, ir.iadd("74", ci)); ir.st_s(o0, ir.fadd(ir.ld_s(o0), ir.dot3(Q00, Q01, Q02, tx, ty, tz)))
    o1 = ir.iadd(ab, ir.iadd("78", ci)); ir.st_s(o1, ir.fadd(ir.ld_s(o1), ir.dot3(Q01, Q11, Q12, tx, ty, tz)))
    o2 = ir.iadd(ab, ir.iadd("82", ci)); ir.st_s(o2, ir.fadd(ir.ld_s(o2), ir.dot3(Q02, Q12, Q22, tx, ty, tz)))
    ux = ir.fma(f32_lit(0.5), cx, dqx); uy = ir.fma(f32_lit(0.5), cy, dqy); uz = ir.fma(f32_lit(0.5), cz, dqz)
    q00 = ir.shfl_sum4(ir.fmul(ux, ax)); q11 = ir.shfl_sum4(ir.fmul(uy, ay)); q22 = ir.shfl_sum4(ir.fmul(uz, az))
    q01 = ir.shfl_sum4(ir.fma(ux, ay, ir.fmul(uy, ax))); q12 = ir.shfl_sum4(ir.fma(uy, az, ir.fmul(uz, ay))); q02 = ir.shfl_sum4(ir.fma(ux, az, ir.fmul(uz, ax)))
    dp_b = _q_to_p(q00, q11, q22, q01, q12, q02)
    ir.emit(f"  br i1 {c0}, label %p2_sp, label %p2_lpe"); ir.emit("p2_sp:")
    dst_p = ir.sel(is_b0, "64", "69", "i32")
    for k in range(5):
        ir.st_s(ir.iadd(ab, ir.iadd(dst_p, str(k))), dp_b[k])
    ir.emit("  br label %p2_lpe"); ir.emit("p2_lpe:")
    ir.emit(f"  {bin_v} = add nuw nsw i32 {bi}, 1")
    ir.emit(f"  br i1 {ir.icmp('ult', bin_v, '2')}, label %p2_lp, label %p2_sy"); ir.emit("p2_sy:"); ir.syncthreads()

    # Phase 3: b222_B (4-lane shfl_sum4, ZERO loop!)
    u_off = ir.sel(ir.icmp("ult", ci, "2"), "2", "7", "i32"); v_off = ir.sel(c0, "2", "7", "i32")
    u = [ir.ld_s(ir.iadd(ab, ir.iadd(u_off, str(k)))) for k in range(5)]
    v = [ir.ld_s(ir.iadd(ab, ir.iadd(v_off, str(k)))) for k in range(5)]
    cp_v = ir.sel(ir.icmp("ult", ci, "3"), ir.fmul(ir.sel(c0, f32_lit(3.0), ir.sel(c1, f32_lit(2.0 * S3), f32_lit(S3))), _ld_ddd(ir.sel(c0, "48", ir.sel(c1, "49", "50", "i32"), "i32"))), zero)
    cq_v = ir.sel(ir.icmp("ult", ci, "3"), ir.fmul(ir.sel(c0, f32_lit(S3), ir.sel(c1, f32_lit(2.0 * S3), f32_lit(3.0))), _ld_ddd(ir.sel(c0, "49", ir.sel(c1, "50", "51", "i32"), "i32"))), zero)
    ca, cb_c, cc, ncb, ncc = f32_lit(C_A), f32_lit(C_B), f32_lit(C_C), f32_lit(-C_B), f32_lit(-C_C)
    gvs = [
        ir.fma(ncb, ir.fma(u[1], v[3], ir.fmul(u[3], v[1])), ir.fmul(ca, ir.fma(u[0], v[2], ir.fmul(u[2], v[0])))),
        ir.fma(cb_c, ir.fsub(ir.fma(u[1], v[4], ir.fmul(u[4], v[1])), ir.fma(u[0], v[3], ir.fmul(u[3], v[0]))), ir.fmul(ncc, ir.fma(u[1], v[2], ir.fmul(u[2], v[1])))),
        ir.fma(ncc, ir.fma(u[1], v[1], ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fsub(ir.fma(u[0], v[0], ir.fmul(u[4], v[4])), ir.fmul(u[2], v[2])))),
        ir.fma(ncb, ir.fadd(ir.fma(u[3], v[4], ir.fmul(u[4], v[3])), ir.fma(u[0], v[1], ir.fmul(u[1], v[0]))), ir.fmul(ncc, ir.fma(u[2], v[3], ir.fmul(u[3], v[2])))),
        ir.fma(cb_c, ir.fsub(ir.fmul(u[1], v[1]), ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fma(u[2], v[4], ir.fmul(u[4], v[2])))),
    ]
    dp_b2 = [ir.shfl_sum4(ir.fmul(cp_v, gvs[m])) for m in range(5)]
    dq_b2 = [ir.shfl_sum4(ir.fmul(cq_v, gvs[m])) for m in range(5)]
    ir.emit(f"  br i1 {c0}, label %p3_acc, label %p3_sy"); ir.emit("p3_acc:")
    for m in range(5):
        op = ir.iadd(ab, str(64 + m)); ir.st_s(op, ir.fadd(ir.ld_s(op), dp_b2[m]))
        oq = ir.iadd(ab, str(69 + m)); ir.st_s(oq, ir.fadd(ir.ld_s(oq), dq_b2[m]))
    ir.emit("  br label %p3_sy"); ir.emit("p3_sy:"); ir.syncthreads()

    # Phase 4: dx1 + dx2(m=ci & m=4) + dm1
    invp4 = ir.ld_s(ir.iadd(ab, "1"))
    w1_row = [ir.ld_s(ir.iadd(str(OFF_WA1), ir.iadd(ir.ishl(ci, "2"), str(j)))) for j in range(4)]
    dp_lane = zero; dx1_v = []
    for m in range(3):
        da_m = list(_ld_s4(ir, ir.iadd(ab, str(74 + m * 4))))
        dx1_mc = ir.dot4(da_m, w1_row)
        dx1_v.append(ir.fmul(dx1_mc, invp4))
        dp_lane = ir.fma(dx1_mc, ir.fmul(_ld_md(ir.iadd(str(10 + m * 4), ci)), invp4), dp_lane)

    g2_cols = ((18, 19, 20, 21), (19, 22, 23, 24), (20, 23, 25, 26), (21, 24, 26, 27))
    def _stream_dx2(a2v, dpm_v, dqm_v):
        dx = [zero, zero, zero, zero]
        for k in range(4):
            ck = g2_cols[k]
            g2k = ir.fmul(a2v[0], ir.fmul(f32_lit(2.0 if k == 0 else S2), _ld_dd(ck[0])))
            for j in range(1, 4):
                g2k = ir.fma(a2v[j], ir.fmul(f32_lit(2.0 if k == j else S2), _ld_dd(ck[j])), g2k)
            da2_k = ir.fma(dqm_v, ir.ld_s_const(OFF_WP2 + k * 2 + 1), ir.fma(dpm_v, ir.ld_s_const(OFF_WP2 + k * 2), g2k))
            for i in range(4):
                w_ik = ir.ld_s_const(OFF_WA2 + i * 4 + k)
                dx[i] = ir.fmul(da2_k, w_ik) if k == 0 else ir.fma(da2_k, w_ik, dx[i])
        return dx

    dpm = ir.ld_s(ir.iadd(ab, ir.iadd("64", ci))); dqm = ir.ld_s(ir.iadd(ab, ir.iadd("69", ci)))
    dx2_m = _stream_dx2(list(_ld_s4(ir, ir.iadd(ab, ir.iadd("44", ir.ishl(ci, "2"))))), dpm, dqm)
    xm2_4 = list(_ld_s4(ir, ir.iadd(ab, ir.iadd("24", ir.ishl(ci, "2")))))
    for k in range(4):
        dp_lane = ir.fma(dx2_m[k], xm2_4[k], dp_lane)
    ir.emit(f"  br i1 {ok}, label %p4_st, label %p4_m4c"); ir.emit("p4_st:")
    for m in range(3):
        ir.st_g("%dm_out", ir.iadd(aos, ir.zext64(ir.iadd(str(12 + m * 4), ci)), "i64"), dx1_v[m])
    ir.st_g4("%dm_out", ir.iadd(aos, ir.zext64(ir.iadd("24", ir.ishl(ci, "2"))), "i64"), *[ir.fmul(dx2_m[k], invp4) for k in range(4)])
    ir.emit("  br label %p4_m4c"); ir.emit("p4_m4c:")
    ir.emit(f"  br i1 {c0}, label %p4_m4, label %p4_m4m"); ir.emit("p4_m4:")
    dx2_4 = _stream_dx2(list(_ld_s4(ir, ir.iadd(ab, "60"))), ir.ld_s(ir.iadd(ab, "68")), ir.ld_s(ir.iadd(ab, "73")))
    xm4_4 = list(_ld_s4(ir, ir.iadd(ab, "40")))
    dp_lane4 = dp_lane
    for k in range(4):
        dp_lane4 = ir.fma(dx2_4[k], xm4_4[k], dp_lane4)
    ir.emit(f"  br i1 {ok}, label %p4_m4st, label %p4_m4m"); ir.emit("p4_m4st:")
    ir.st_g4("%dm_out", ir.iadd(aos, "40", "i64"), *[ir.fmul(dx2_4[k], invp4) for k in range(4)])
    ir.emit("  br label %p4_m4m"); ir.emit("p4_m4m:")
    dp_fin = ir.tmp("dpfin")
    ir.emit(f"  {dp_fin} = phi float [ {dp_lane}, %p4_m4c ], [ {dp_lane4}, %p4_m4 ], [ {dp_lane4}, %p4_m4st ]")
    dp_sum = ir.shfl_sum4(dp_fin)
    ir.emit(f"  br i1 {ir.iand(ok, c0, 'i1')}, label %p4_dm1, label %done"); ir.emit("p4_dm1:")
    dm1 = ir.fmul(ir.fma(ir.fneg(dp_sum), invp4, _ld_dd(61)), ir.fmul(f32_lit(0.5), invp4))
    ir.st_g4("%dm_out", aos, ir.ld_s(ab), dm1, zero, zero)
    ir.emit("  br label %done"); ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes
