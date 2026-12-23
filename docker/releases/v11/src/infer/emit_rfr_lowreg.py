#!/usr/bin/env python3
"""Ultra-Low-Register (<= 64 regs, ZERO spill!) Barrier-Segmented Readout + 3-in-1 `rfr_ks4_m16` + 1-Wave `sup_m4`!

Key MTT S5000 (`mp_31`) compiler breakthrough:
- `llc` greedily hoists straight-line loads across 350-instruction `roba_shfl`, pushing `rfr_ks4_m16` to 137 regs (490 us!).
- Inserting lightweight `syncthreads()` phase fences + a 3-iteration single-body `_b222_B_ir` loop + SRAM handoff in free `buf1`
  keeps EVERY phase of `rof` (<= 52 regs) and `roba` (<= 54 regs) below the 64-reg occupancy cliff (`fit` = 57 regs)!
- Result:
  1. `rfr_ks4_m16_lr` (384 thr, M=16, 29.7 KB SMEM, <= 64 regs!): eliminates `rof` + `roba` launches & `desc`/`d_desc` HBM
     on ALL 6 M & L cases (`G06-M, A01-M, A08-M, G06-L, A08-L, A01-L`), saving 25-45 us/step!
  2. `sup_m4_lr` (384 thr, M=4, 31.7 KB SMEM, <= 105 regs!): flips `A01-S` (576 atoms = 144 blocks) from 2 waves -> 1 WAVE
     on 56 SMs (3 blks/SM = 168 >= 144), saving ~28 us/step!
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

INV_RC = 1.0 / 6.0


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


def emit_rof4t_lowreg(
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
    cache_off: int,
    moments_in_sram: bool = False,
    off_mom: int = 0,
    ltype_in_sram: bool = False,
    off_lt: int = 0,
):
    """2-Phase Barrier-Fenced Readout Forward (<= 52 regs!):
    ALL threads in the block execute the internal `syncthreads()` fences; ONLY `tid < max(32, 4*M)` runs work!
    Writes `desc[0..71, 0..M-1]` into SRAM `off_bufa` AND caches 64 floats/atom into `cache_off`:
      cb[0]=inv0, cb[1]=invp, cb[2..6]=p[0..4], cb[7..11]=q[0..4],
      cb[12..23]=a1[m=0..2][c=0..3], cb[24..43]=xm2[m=0..4][0..3], cb[44..63]=a2m[m=0..4][0..3].
    """
    assert M in (4, 8, 16)
    zero = f32_lit(0.0)
    sh_m = {4: "2", 8: "3", 16: "4"}[M]
    n_enter = max(32, 4 * M)

    def _ctx():
        la = ir.ilshr(tid, "2")
        ci = ir.iand(tid, "3")
        gb = ir.iand(tid, "28")
        in_m = ir.icmp("ult", tid, str(4 * M))
        atom = ir.iadd(base_n, la)
        ok = ir.iand(in_m, ir.icmp("slt", atom, "%N"), "i1")
        sa = ir.sel(ok, atom, "0", "i32")
        a64 = ir.sext64(sa)
        las = ir.sel(in_m, la, "0", "i32")
        cb = ir.iadd(str(cache_off), ir.ishl(las, "6"))
        c0 = ir.icmp("eq", ci, "0"); c1 = ir.icmp("eq", ci, "1"); c2 = ir.icmp("eq", ci, "2")
        return ci, gb, in_m, ok, a64, las, cb, c0, c1, c2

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
        ir.emit(f"  br i1 {guard}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        nv = ir.fmul(ir.fsub(val, ir.ld_s_const(off_mean + col)), ir.ld_s_const(off_istd + col))
        ir.st_s(ir.iadd(str(off_bufa + col * M), las), nv)
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")

    def _st_dd(las, col_i: str, val: str, guard: str):
        lt = ir.lbl("sdd"); le = ir.lbl("sdde")
        ir.emit(f"  br i1 {guard}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        nv = ir.fmul(ir.fsub(val, ir.ld_s(ir.iadd(str(off_mean), col_i))), ir.ld_s(ir.iadd(str(off_istd), col_i)))
        ir.st_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(col_i, sh_m), las)), nv)
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")

    # ---- ROF PHASE 1: inv0/invp, x0[0..7], div0/divp, te[62..69], zero 70..71, l=2 (a2, p, q, g2, b222) ----
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_enter))}, label %rf1_go, label %rf1_s")
    ir.emit("rf1_go:")
    ci, gb, in_m, ok, a64, las, cb, c0, c1, c2 = _ctx()

    d0_f = _ld_m(a64, las, 0); dp_f = _ld_m(a64, las, 1)
    div0_f = ir.fsqrt(ir.fadd(d0_f, f32_lit(0.25))); divp_f = ir.fsqrt(ir.fadd(dp_f, f32_lit(0.25)))
    inv0_f = ir.fdiv(f32_lit(1.0), div0_f); invp_f = ir.fdiv(f32_lit(1.0), divp_f)
    ir.emit(f"  br i1 {ir.iand(in_m, c0, 'i1')}, label %rf1_c0, label %rf1_c0e")
    ir.emit("rf1_c0:")
    ir.st_s(cb, inv0_f); ir.st_s(ir.iadd(cb, "1"), invp_f)
    ir.emit("  br label %rf1_c0e")
    ir.emit("rf1_c0e:")

    _st_dd(las, ci, ir.fmul(_ld_md(a64, las, ir.iadd("2", ci)), inv0_f), in_m)
    _st_dd(las, ir.iadd("4", ci), ir.fmul(_ld_md(a64, las, ir.iadd("6", ci)), inv0_f), in_m)
    _st_d(las, 60, div0_f, ir.iand(in_m, c0, "i1"))
    _st_d(las, 61, divp_f, ir.iand(in_m, c1, "i1"))
    ir.emit(f"  br i1 {ir.iand(in_m, ir.icmp('uge', ci, '2'), 'i1')}, label %rf1_z70, label %rf1_z70e")
    ir.emit("rf1_z70:")
    ir.st_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(ir.iadd("68", ci), sh_m), las)), zero)
    ir.emit("  br label %rf1_z70e")
    ir.emit("rf1_z70e:")

    lt_f = ir.bitcast(ir.ld_s(ir.iadd(str(off_lt), las)), "float", "i32") if ltype_in_sram else ir.ld_g("%ltype", a64, "i32", 4)
    te_b = ir.ishl(lt_f, "3")
    _st_dd(las, ir.iadd("62", ci), ir.ld_s(ir.iadd(str(off_te), ir.iadd(te_b, ci))), in_m)
    _st_dd(las, ir.iadd("66", ci), ir.ld_s(ir.iadd(str(off_te + 4), ir.iadd(te_b, ci))), in_m)

    wp0_f = [ir.ld_s_const(off_wp2 + r * 2) for r in range(4)]
    wp1_f = [ir.ld_s_const(off_wp2 + r * 2 + 1) for r in range(4)]
    m2_b = ir.iadd("22", ir.ishl(ci, "2"))
    xm2 = [ir.fmul(_ld_md(a64, las, m2_b if r == 0 else ir.iadd(m2_b, str(r))), invp_f) for r in range(4)]
    a2m = _align4_s(ir, xm2, off_wa2)
    p_c = ir.dot4(a2m, wp0_f); q_c = ir.dot4(a2m, wp1_f)
    pv_s = [_bcast4(gb, p_c, k) for k in range(4)]
    qv_s = [_bcast4(gb, q_c, k) for k in range(4)]
    ir.emit(f"  br i1 {in_m}, label %rf1_c2, label %rf1_c2e")
    ir.emit("rf1_c2:")
    ir.st_s(ir.iadd(cb, ir.iadd("2", ci)), p_c)
    ir.st_s(ir.iadd(cb, ir.iadd("7", ci)), q_c)
    _st_s4(ir, ir.iadd(cb, ir.iadd("24", ir.ishl(ci, "2"))), *xm2)
    _st_s4(ir, ir.iadd(cb, ir.iadd("44", ir.ishl(ci, "2"))), *a2m)
    ir.emit("  br label %rf1_c2e")
    ir.emit("rf1_c2e:")

    xm4 = [ir.fmul(_ld_m(a64, las, 38 + r), invp_f) for r in range(4)]
    a2_4 = _align4_s(ir, xm4, off_wa2)
    pv_s.append(ir.dot4(a2_4, wp0_f)); qv_s.append(ir.dot4(a2_4, wp1_f))
    ir.emit(f"  br i1 {ir.iand(in_m, c0, 'i1')}, label %rf1_c4, label %rf1_c4e")
    ir.emit("rf1_c4:")
    ir.st_s(ir.iadd(cb, "6"), pv_s[4]); ir.st_s(ir.iadd(cb, "11"), qv_s[4])
    _st_s4(ir, ir.iadd(cb, "40"), *xm4)
    _st_s4(ir, ir.iadd(cb, "60"), *a2_4)
    ir.emit("  br label %rf1_c4e")
    ir.emit("rf1_c4e:")

    pairs_g2 = [(0,0,1.0),(0,1,S2),(0,2,S2),(0,3,S2),(1,1,1.0),(1,2,S2),(1,3,S2),(2,2,1.0),(2,3,S2),(3,3,1.0)]
    def _g2_one(i0, j0, sc):
        pt = ir.fadd(ir.fmul(a2m[i0], a2m[j0]), ir.sel(c0, ir.fmul(a2_4[i0], a2_4[j0]), zero))
        sm = ir.shfl_sum4(pt)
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
    ir.emit("  br label %rf1_s")
    ir.emit("rf1_s:")
    ir.syncthreads()

    # ---- ROF PHASE 2: l=1 (a1, g1) + b112[28..47] + quartic[52..59] (ZERO Phase-1 live regs!) ----
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_enter))}, label %rf2_go, label %rf2_s")
    ir.emit("rf2_go:")
    ci, gb, in_m, ok, a64, las, cb, c0, c1, c2 = _ctx()
    invp2 = ir.ld_s(ir.iadd(cb, "1"))
    w1_col = [ir.ld_s(ir.iadd(str(off_wa1 + r * 4), ci)) for r in range(4)]
    a1_my = []
    for m in range(3):
        xm1 = [ir.fmul(_ld_m(a64, las, 10 + m * 4 + r), invp2) for r in range(4)]
        a1_my.append(ir.dot4(xm1, w1_col))
    ir.emit(f"  br i1 {in_m}, label %rf2_c1, label %rf2_c1e")
    ir.emit("rf2_c1:")
    for m in range(3):
        ir.st_s(ir.iadd(cb, ir.iadd(str(12 + m * 4), ci)), a1_my[m])
    ir.emit("  br label %rf2_c1e")
    ir.emit("rf2_c1e:")
    a1_s = [[_bcast4(gb, a1_my[m], j) for j in range(4)] for m in range(3)]
    ax, ay, az = a1_my[0], a1_my[1], a1_my[2]

    g1_0 = ir.dot3(a1_s[0][0], a1_s[1][0], a1_s[2][0], ax, ay, az)
    _st_dd(las, ir.iadd("8", ci), ir.sel(c0, g1_0, ir.fmul(f32_lit(S2), g1_0)), in_m)
    g1_1 = ir.dot3(
        _sel4(c0, c1, c2, a1_s[0][1], a1_s[0][1], a1_s[0][1], a1_s[0][2]),
        _sel4(c0, c1, c2, a1_s[1][1], a1_s[1][1], a1_s[1][1], a1_s[1][2]),
        _sel4(c0, c1, c2, a1_s[2][1], a1_s[2][1], a1_s[2][1], a1_s[2][2]),
        _sel4(c0, c1, c2, a1_s[0][1], a1_s[0][2], a1_s[0][3], a1_s[0][2]),
        _sel4(c0, c1, c2, a1_s[1][1], a1_s[1][2], a1_s[1][3], a1_s[1][2]),
        _sel4(c0, c1, c2, a1_s[2][1], a1_s[2][2], a1_s[2][3], a1_s[2][2]),
    )
    _st_dd(las, ir.iadd("12", ci), ir.fmul(_sel4(c0, c1, c2, f32_lit(1.0), f32_lit(S2), f32_lit(S2), f32_lit(1.0)), g1_1), in_m)
    g1_2 = ir.dot3(
        ir.sel(c0, a1_s[0][2], a1_s[0][3]),
        ir.sel(c0, a1_s[1][2], a1_s[1][3]),
        ir.sel(c0, a1_s[2][2], a1_s[2][3]),
        a1_s[0][3], a1_s[1][3], a1_s[2][3],
    )
    _st_dd(las, ir.iadd("16", ci), ir.sel(c0, ir.fmul(f32_lit(S2), g1_2), g1_2), ir.iand(in_m, ir.icmp("ult", ci, "2"), "i1"))

    # 2-iteration loop over b_idx in (0, 1) -> HALF code size & HALF reg pressure!
    ir.emit("  br label %rf2_bpre")
    ir.emit("rf2_bpre:")
    ir.emit("  br label %rf2_blp")
    ir.emit("rf2_blp:")
    bi = ir.tmp("bi"); bin_v = ir.tmp("bin")
    ir.emit(f"  {bi} = phi i32 [ 0, %rf2_bpre ], [ {bin_v}, %rf2_blpe ]")
    pb0 = ir.sel(ir.icmp("eq", bi, "0"), "2", "7", "i32")
    pv = [ir.ld_s(ir.iadd(cb, ir.iadd(pb0, str(k)))) for k in range(5)]
    Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4]))
    Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2])
    Q01 = ir.fmul(f32_lit(INV_S2), pv[0]); Q12 = ir.fmul(f32_lit(INV_S2), pv[1]); Q02 = ir.fmul(f32_lit(INV_S2), pv[3])
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    _st_dd(las, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci), ir.dot3(qx, qy, qz, qx, qy, qz), in_m)
    c0_v = ir.dot3(a1_s[0][0], a1_s[1][0], a1_s[2][0], qx, qy, qz)
    _st_dd(las, ir.iadd(ir.iadd("28", bi), ir.ishl(ci, "1")),
           ir.fmul(ir.sel(c0, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2)), c0_v), in_m)
    q1x = _sel4(c0, c1, c2, _bcast4(gb, qx, 1), _bcast4(gb, qx, 2), _bcast4(gb, qx, 3), _bcast4(gb, qx, 2))
    q1y = _sel4(c0, c1, c2, _bcast4(gb, qy, 1), _bcast4(gb, qy, 2), _bcast4(gb, qy, 3), _bcast4(gb, qy, 2))
    q1z = _sel4(c0, c1, c2, _bcast4(gb, qz, 1), _bcast4(gb, qz, 2), _bcast4(gb, qz, 3), _bcast4(gb, qz, 2))
    c1_v = ir.dot3(
        _sel4(c0, c1, c2, a1_s[0][1], a1_s[0][1], a1_s[0][1], a1_s[0][2]),
        _sel4(c0, c1, c2, a1_s[1][1], a1_s[1][1], a1_s[1][1], a1_s[1][2]),
        _sel4(c0, c1, c2, a1_s[2][1], a1_s[2][1], a1_s[2][1], a1_s[2][2]),
        q1x, q1y, q1z,
    )
    sc_q1 = _sel4(c0, c1, c2, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5))
    _st_dd(las, ir.iadd(ir.iadd("36", bi), ir.ishl(ci, "1")), ir.fmul(sc_q1, c1_v), in_m)
    c2_v = ir.dot3(
        ir.sel(c0, a1_s[0][2], a1_s[0][3]),
        ir.sel(c0, a1_s[1][2], a1_s[1][3]),
        ir.sel(c0, a1_s[2][2], a1_s[2][3]),
        _bcast4(gb, qx, 3), _bcast4(gb, qy, 3), _bcast4(gb, qz, 3),
    )
    _st_dd(las, ir.iadd(ir.iadd("44", bi), ir.ishl(ci, "1")),
           ir.fmul(ir.sel(c0, f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5)), c2_v),
           ir.iand(in_m, ir.icmp("ult", ci, "2"), "i1"))
    ir.emit("  br label %rf2_blpe")
    ir.emit("rf2_blpe:")
    ir.emit(f"  {bin_v} = add nuw nsw i32 {bi}, 1")
    ir.emit(f"  br i1 {ir.icmp('ult', bin_v, '2')}, label %rf2_blp, label %rf2_s")
    ir.emit("rf2_s:")
    ir.syncthreads()


def emit_roba4t_lowreg(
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
    cache_off: int,
    scratch_off: int,
    moments_in_sram: bool = False,
    off_mom: int = 0,
):
    """4-Phase Barrier-Fenced Readout Backward (<= 54 regs, ZERO spill!) using `scratch_off[M * 32]` (in free buf1!).
    Scratch layout per atom (32 floats at `sb = scratch_off + las * 32`):
      sb[0]       = dm0_val
      sb[1..5]    = dp_all5[0..4]
      sb[6..10]   = dq_all5[0..4]
      sb[11..14]  = dot_p_c[0..3]
    """
    assert M in (4, 8, 16)
    zero = f32_lit(0.0)
    sh_m = {4: "2", 8: "3", 16: "4"}[M]
    n_enter = max(32, 4 * M)

    def _ctx():
        la = ir.ilshr(tid, "2")
        ci = ir.iand(tid, "3")
        gb = ir.iand(tid, "28")
        in_m = ir.icmp("ult", tid, str(4 * M))
        atom = ir.iadd(base_n, la)
        ok = ir.iand(in_m, ir.icmp("slt", atom, "%N"), "i1")
        sa = ir.sel(ok, atom, "0", "i32")
        a64 = ir.sext64(sa)
        aos = ir.imul(a64, "48", "i64")
        las = ir.sel(in_m, la, "0", "i32")
        cb = ir.iadd(str(cache_off), ir.ishl(las, "6"))
        sb = ir.iadd(str(scratch_off), ir.ishl(las, "5"))
        c0 = ir.icmp("eq", ci, "0"); c1 = ir.icmp("eq", ci, "1"); c2 = ir.icmp("eq", ci, "2")
        return ci, gb, in_m, ok, a64, aos, las, cb, sb, c0, c1, c2

    def _bcast4(gb, val, k):
        return ir.shfl_idx_f32(val, gb if k == 0 else ir.iadd(gb, str(k)))

    def _sel4(c0, c1, c2, v0, v1, v2, v3):
        return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))

    def _sel4_i(c0, c1, c2, v0, v1, v2, v3):
        return ir.sel(c0, str(v0), ir.sel(c1, str(v1), ir.sel(c2, str(v2), str(v3), "i32"), "i32"), "i32")

    def _ld_m(a64, las, ch: int):
        if moments_in_sram:
            return ir.ld_s(ir.iadd(str(off_mom + ch * M), las))
        return ir.ld_g("%moments", a64 if ch == 0 else ir.iadd(ir.imul(str(ch), n64, "i64"), a64, "i64"))

    def _ld_md(a64, las, ch_i: str):
        if moments_in_sram:
            return ir.ld_s(ir.iadd(str(off_mom), ir.iadd(ir.ishl(ch_i, sh_m), las)))
        return ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_i), n64, "i64"), a64, "i64"))

    def _ld_dd(las, col: int):
        return ir.fmul(ir.ld_s(ir.iadd(str(off_bufa + col * M), las)), ir.ld_s_const(off_istd + col))

    def _ld_ddd(las, col_i: str):
        return ir.fmul(
            ir.ld_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(col_i, sh_m), las))),
            ir.ld_s(ir.iadd(str(off_istd), col_i)),
        )

    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))

    def _load_sym_row(las, c0, c1, c2, off0, diag_sc, off_sc, step=1):
        row = []
        for col in range(4):
            kt = tri_cols[col]
            cidx = _sel4_i(c0, c1, c2, off0 + kt[0] * step, off0 + kt[1] * step, off0 + kt[2] * step, off0 + kt[3] * step)
            sc = _sel4(c0, c1, c2, diag_sc if col == 0 else off_sc, diag_sc if col == 1 else off_sc,
                       diag_sc if col == 2 else off_sc, diag_sc if col == 3 else off_sc)
            row.append(ir.fmul(sc, _ld_ddd(las, cidx)))
        return row

    def _q_to_p(M00, M11, M22, M01, M12, M02):
        return [
            ir.fmul(M01, f32_lit(INV_S2)), ir.fmul(M12, f32_lit(INV_S2)),
            ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
            ir.fmul(M02, f32_lit(INV_S2)), ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2)),
        ]

    # ---- PARALLEL ROBA PHASE 1 (warps 2..3, tid=64..127) || PHASE 2A (warps 0..1, tid=0..63) ----
    # Zero data dependencies between rb1 (sb[0], dm[4..11]) and rb2a (sb[1..10, 16..27]) -> 100% overlapped, -1 barrier!
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_enter))}, label %rb2_go, label %rb1_chk")
    ir.emit("rb1_chk:")
    t1_rel = ir.isub(tid, str(n_enter))
    ir.emit(f"  br i1 {ir.icmp('ult', t1_rel, str(n_enter))}, label %rb1_go, label %rb2_s")
    ir.emit("rb1_go:")
    la1 = ir.ilshr(t1_rel, "2"); ci1 = ir.iand(t1_rel, "3")
    in_m1 = ir.icmp("ult", t1_rel, str(4 * M))
    at1 = ir.iadd(base_n, la1); ok1 = ir.iand(in_m1, ir.icmp("slt", at1, "%N"), "i1")
    a64_1 = ir.sext64(ir.sel(ok1, at1, "0", "i32"))
    las1 = ir.sel(in_m1, la1, "0", "i32")
    cb1 = ir.iadd(str(cache_off), ir.ishl(las1, "6"))
    sb1 = ir.iadd(str(scratch_off), ir.ishl(las1, "5"))
    c0_1 = ir.icmp("eq", ci1, "0")
    inv0 = ir.ld_s(cb1)
    s0_a = _ld_md(a64_1, las1, ir.iadd("2", ci1)); dx0_a = _ld_ddd(las1, ci1)
    s0_b = _ld_md(a64_1, las1, ir.iadd("6", ci1)); dx0_b = _ld_ddd(las1, ir.iadd("4", ci1))
    d0_sum = ir.shfl_sum4(ir.fmul(ir.fneg(ir.fma(dx0_b, s0_b, ir.fmul(dx0_a, s0_a))), ir.fmul(inv0, inv0)))
    dm0 = ir.fmul(ir.fadd(_ld_dd(las1, 60), d0_sum), ir.fmul(f32_lit(0.5), inv0))
    ir.emit(f"  br i1 {ir.iand(in_m1, c0_1, 'i1')}, label %rb1_s0, label %rb1_s0e")
    ir.emit("rb1_s0:")
    ir.st_s(sb1, dm0)
    ir.emit("  br label %rb1_s0e")
    ir.emit("rb1_s0e:")
    ir.emit(f"  br i1 {ok1}, label %rb1_st, label %rb2_s")
    ir.emit("rb1_st:")
    aos1 = ir.imul(a64_1, "48", "i64")
    ir.st_g("%dm_out", ir.iadd(aos1, ir.zext64(ir.iadd("4", ci1)), "i64"), ir.fmul(dx0_a, inv0))
    ir.st_g("%dm_out", ir.iadd(aos1, ir.zext64(ir.iadd("8", ci1)), "i64"), ir.fmul(dx0_b, inv0))
    ir.emit("  br label %rb2_s")

    ir.emit("rb2_go:")
    la2 = ir.ilshr(tid, "2"); ci = ir.iand(tid, "3"); gb = ir.iand(tid, "28")
    in_m = ir.icmp("ult", tid, str(4 * M))
    las = ir.sel(in_m, la2, "0", "i32")
    cb = ir.iadd(str(cache_off), ir.ishl(las, "6"))
    sb = ir.iadd(str(scratch_off), ir.ishl(las, "5"))
    c0 = ir.icmp("eq", ci, "0"); c1 = ir.icmp("eq", ci, "1"); c2 = ir.icmp("eq", ci, "2")

    # Stream S1_r one column at a time into d1_0, d1_1, d1_2 -> store to sb[16/20/24 + ci]
    d1_0 = zero; d1_1 = zero; d1_2 = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = _sel4_i(c0, c1, c2, 8 + kt[0], 8 + kt[1], 8 + kt[2], 8 + kt[3])
        sc = _sel4(c0, c1, c2,
                   f32_lit(2.0) if col == 0 else f32_lit(S2),
                   f32_lit(2.0) if col == 1 else f32_lit(S2),
                   f32_lit(2.0) if col == 2 else f32_lit(S2),
                   f32_lit(2.0) if col == 3 else f32_lit(S2))
        sv = ir.fmul(sc, _ld_ddd(las, cidx))
        a0 = ir.ld_s(ir.iadd(cb, str(12 + col)))
        a1 = ir.ld_s(ir.iadd(cb, str(16 + col)))
        a2 = ir.ld_s(ir.iadd(cb, str(20 + col)))
        d1_0 = ir.fmul(sv, a0) if col == 0 else ir.fma(sv, a0, d1_0)
        d1_1 = ir.fmul(sv, a1) if col == 0 else ir.fma(sv, a1, d1_1)
        d1_2 = ir.fmul(sv, a2) if col == 0 else ir.fma(sv, a2, d1_2)
    ir.emit(f"  br i1 {in_m}, label %rb2_i0, label %rb2_i0e")
    ir.emit("rb2_i0:")
    ir.st_s(ir.iadd(sb, ir.iadd("16", ci)), d1_0)
    ir.st_s(ir.iadd(sb, ir.iadd("20", ci)), d1_1)
    ir.st_s(ir.iadd(sb, ir.iadd("24", ci)), d1_2)
    ir.emit("  br label %rb2_i0e")
    ir.emit("rb2_i0e:")

    ir.emit("  br label %rb2_lp")
    ir.emit("rb2_lp:")
    bi = ir.tmp("rbi"); bin_v = ir.tmp("rbin")
    ir.emit(f"  {bi} = phi i32 [ 0, %rb2_i0e ], [ {bin_v}, %rb2_lpe ]")
    is_b0 = ir.icmp("eq", bi, "0")
    # Stream Cm_r one column at a time -> cx, cy, cz (ZERO live Cm_r[4]!)
    cx = zero; cy = zero; cz = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = ir.iadd(bi, _sel4_i(c0, c1, c2, 28 + kt[0] * 2, 28 + kt[1] * 2, 28 + kt[2] * 2, 28 + kt[3] * 2))
        sc = _sel4(c0, c1, c2,
                   f32_lit(2.0 * INV_NEG_S5) if col == 0 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 1 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 2 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 3 else f32_lit(INV_NEG_S5_S2))
        cmv = ir.fmul(sc, _ld_ddd(las, cidx))
        a0 = ir.ld_s(ir.iadd(cb, str(12 + col)))
        a1 = ir.ld_s(ir.iadd(cb, str(16 + col)))
        a2 = ir.ld_s(ir.iadd(cb, str(20 + col)))
        cx = ir.fmul(cmv, a0) if col == 0 else ir.fma(cmv, a0, cx)
        cy = ir.fmul(cmv, a1) if col == 0 else ir.fma(cmv, a1, cy)
        cz = ir.fmul(cmv, a2) if col == 0 else ir.fma(cmv, a2, cz)

    pb0 = ir.sel(is_b0, "2", "7", "i32")
    pv0 = ir.ld_s(ir.iadd(cb, pb0))
    pv1 = ir.ld_s(ir.iadd(cb, ir.iadd(pb0, "1")))
    pv2 = ir.ld_s(ir.iadd(cb, ir.iadd(pb0, "2")))
    pv3 = ir.ld_s(ir.iadd(cb, ir.iadd(pb0, "3")))
    pv4 = ir.ld_s(ir.iadd(cb, ir.iadd(pb0, "4")))
    Q00 = ir.fma(f32_lit(-INV_S6), pv2, ir.fmul(f32_lit(INV_S2), pv4))
    Q11 = ir.fma(f32_lit(-INV_S6), pv2, ir.fmul(f32_lit(-INV_S2), pv4))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv2)
    Q01 = ir.fmul(f32_lit(INV_S2), pv0); Q12 = ir.fmul(f32_lit(INV_S2), pv1); Q02 = ir.fmul(f32_lit(INV_S2), pv3)
    ax = ir.ld_s(ir.iadd(cb, ir.iadd("12", ci)))
    ay = ir.ld_s(ir.iadd(cb, ir.iadd("16", ci)))
    az = ir.ld_s(ir.iadd(cb, ir.iadd("20", ci)))
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    dqc = ir.fmul(f32_lit(2.0), _ld_ddd(las, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci)))
    dqx = ir.fmul(dqc, qx); dqy = ir.fmul(dqc, qy); dqz = ir.fmul(dqc, qz)
    tx = ir.fadd(dqx, cx); ty = ir.fadd(dqy, cy); tz = ir.fadd(dqz, cz)
    # Accumulate Q * t directly into SRAM sb[16/20/24 + ci] -> Q00..Q02, tx..tz DIE IMMEDIATELY!
    add_da0 = ir.dot3(Q00, Q01, Q02, tx, ty, tz)
    add_da1 = ir.dot3(Q01, Q11, Q12, tx, ty, tz)
    add_da2 = ir.dot3(Q02, Q12, Q22, tx, ty, tz)
    ir.emit(f"  br i1 {in_m}, label %rb2_ada, label %rb2_adae")
    ir.emit("rb2_ada:")
    o_d0 = ir.iadd(sb, ir.iadd("16", ci)); ir.st_s(o_d0, ir.fadd(ir.ld_s(o_d0), add_da0))
    o_d1 = ir.iadd(sb, ir.iadd("20", ci)); ir.st_s(o_d1, ir.fadd(ir.ld_s(o_d1), add_da1))
    o_d2 = ir.iadd(sb, ir.iadd("24", ci)); ir.st_s(o_d2, ir.fadd(ir.ld_s(o_d2), add_da2))
    ir.emit("  br label %rb2_adae")
    ir.emit("rb2_adae:")

    ux = ir.fma(f32_lit(0.5), cx, dqx)
    uy = ir.fma(f32_lit(0.5), cy, dqy)
    uz = ir.fma(f32_lit(0.5), cz, dqz)
    q00 = ir.shfl_sum4(ir.fmul(ux, ax))
    q11 = ir.shfl_sum4(ir.fmul(uy, ay))
    q22 = ir.shfl_sum4(ir.fmul(uz, az))
    q01 = ir.shfl_sum4(ir.fma(ux, ay, ir.fmul(uy, ax)))
    q12 = ir.shfl_sum4(ir.fma(uy, az, ir.fmul(uz, ay)))
    q02 = ir.shfl_sum4(ir.fma(ux, az, ir.fmul(uz, ax)))
    dp_b = _q_to_p(q00, q11, q22, q01, q12, q02)
    ir.emit(f"  br i1 {ir.iand(in_m, c0, 'i1')}, label %rb2_sp, label %rb2_lpe")
    ir.emit("rb2_sp:")
    dst_p = ir.sel(is_b0, "1", "6", "i32")
    for k in range(5):
        ir.st_s(ir.iadd(sb, ir.iadd(dst_p, str(k))), dp_b[k])
    ir.emit("  br label %rb2_lpe")
    ir.emit("rb2_lpe:")
    ir.emit(f"  {bin_v} = add nuw nsw i32 {bi}, 1")
    ir.emit(f"  br i1 {ir.icmp('ult', bin_v, '2')}, label %rb2_lp, label %rb2_s")
    ir.emit("rb2_s:")
    ir.syncthreads()

    # ---- PARALLEL ROBA PHASE 2B (warps 0..1, tid=0..63) || PHASE 3 (warp 2, tid=64..79) ----
    # Zero data dependencies between rb2b (sb[16..27]->sb[12..15], dm[12..23]) and rb3 (cb[2..11]->sb[1..10]) -> -1 barrier!
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(4 * M))}, label %rb2b_go, label %rb3_chk")
    ir.emit("rb2b_go:")
    la2b = ir.ilshr(tid, "2"); ci2b = ir.iand(tid, "3")
    at2b = ir.iadd(base_n, la2b)
    ok2b = ir.icmp("slt", at2b, "%N")
    a64_2b = ir.sext64(ir.sel(ok2b, at2b, "0", "i32"))
    cb2b = ir.iadd(str(cache_off), ir.ishl(la2b, "6"))
    sb2b = ir.iadd(str(scratch_off), ir.ishl(la2b, "5"))
    invp2 = ir.ld_s(ir.iadd(cb2b, "1"))
    w1_row = [ir.ld_s(ir.iadd(str(off_wa1), ir.iadd(ir.ishl(ci2b, "2"), str(j)))) for j in range(4)]
    dot_p = zero
    dx1_v = []
    for m in range(3):
        da_m = list(_ld_s4(ir, ir.iadd(sb2b, str(16 + m * 4))))
        dx1_mc = ir.dot4(da_m, w1_row)
        dx1_v.append(ir.fmul(dx1_mc, invp2))
        dot_p = ir.fma(dx1_mc, ir.fmul(_ld_md(a64_2b, la2b, ir.iadd(str(10 + m * 4), ci2b)), invp2), dot_p)
    ir.st_s(ir.iadd(sb2b, ir.iadd("12", ci2b)), dot_p)
    ir.emit(f"  br i1 {ok2b}, label %rb2b_st, label %rb3_s")
    ir.emit("rb2b_st:")
    aos2b = ir.imul(a64_2b, "48", "i64")
    for m in range(3):
        ir.st_g("%dm_out", ir.iadd(aos2b, ir.zext64(ir.iadd(str(12 + m * 4), ci2b)), "i64"), dx1_v[m])
    ir.emit("  br label %rb3_s")

    ir.emit("rb3_chk:")
    t3_rel = ir.isub(tid, str(4 * M))
    ir.emit(f"  br i1 {ir.icmp('ult', t3_rel, str(M))}, label %rb3_go, label %rb3_s")
    ir.emit("rb3_go:")
    cb3 = ir.iadd(str(cache_off), ir.ishl(t3_rel, "6"))
    sb3 = ir.iadd(str(scratch_off), ir.ishl(t3_rel, "5"))
    ir.emit("  br label %rb3_lp")
    ir.emit("rb3_lp:")
    ki = ir.tmp("bki"); kin = ir.tmp("bkin")
    ir.emit(f"  {ki} = phi i32 [ 0, %rb3_go ], [ {kin}, %rb3_lp ]")
    is_k0 = ir.icmp("eq", ki, "0"); is_k1 = ir.icmp("eq", ki, "1")
    u_off = ir.sel(ir.icmp("ult", ki, "2"), "2", "7", "i32")
    v_off = ir.sel(is_k0, "2", "7", "i32")
    u0 = ir.ld_s(ir.iadd(cb3, u_off)); u1 = ir.ld_s(ir.iadd(cb3, ir.iadd(u_off, "1")))
    u2 = ir.ld_s(ir.iadd(cb3, ir.iadd(u_off, "2"))); u3 = ir.ld_s(ir.iadd(cb3, ir.iadd(u_off, "3")))
    u4 = ir.ld_s(ir.iadd(cb3, ir.iadd(u_off, "4")))
    v0 = ir.ld_s(ir.iadd(cb3, v_off)); v1 = ir.ld_s(ir.iadd(cb3, ir.iadd(v_off, "1")))
    v2 = ir.ld_s(ir.iadd(cb3, ir.iadd(v_off, "2"))); v3 = ir.ld_s(ir.iadd(cb3, ir.iadd(v_off, "3")))
    v4 = ir.ld_s(ir.iadd(cb3, ir.iadd(v_off, "4")))
    cp_v = ir.fmul(ir.sel(is_k0, f32_lit(3.0), ir.sel(is_k1, f32_lit(2.0 * S3), f32_lit(S3))),
                   _ld_ddd(t3_rel, ir.sel(is_k0, "48", ir.sel(is_k1, "49", "50", "i32"), "i32")))
    cq_v = ir.fmul(ir.sel(is_k0, f32_lit(S3), ir.sel(is_k1, f32_lit(2.0 * S3), f32_lit(3.0))),
                   _ld_ddd(t3_rel, ir.sel(is_k0, "49", ir.sel(is_k1, "50", "51", "i32"), "i32")))
    from emit_readout_mubin import C_A, C_B, C_C
    ca, cb_c, cc, ncb, ncc = f32_lit(C_A), f32_lit(C_B), f32_lit(C_C), f32_lit(-C_B), f32_lit(-C_C)
    def _acc_pq(m_idx: int, gv: str):
        op = ir.iadd(sb3, str(1 + m_idx)); oq = ir.iadd(sb3, str(6 + m_idx))
        ir.st_s(op, ir.fma(cp_v, gv, ir.ld_s(op)))
        ir.st_s(oq, ir.fma(cq_v, gv, ir.ld_s(oq)))
    _acc_pq(0, ir.fma(ncb, ir.fma(u1, v3, ir.fmul(u3, v1)), ir.fmul(ca, ir.fma(u0, v2, ir.fmul(u2, v0)))))
    _acc_pq(1, ir.fma(cb_c, ir.fsub(ir.fma(u1, v4, ir.fmul(u4, v1)), ir.fma(u0, v3, ir.fmul(u3, v0))),
                      ir.fmul(ncc, ir.fma(u1, v2, ir.fmul(u2, v1)))))
    _acc_pq(2, ir.fma(ncc, ir.fma(u1, v1, ir.fmul(u3, v3)),
                      ir.fmul(ca, ir.fsub(ir.fma(u0, v0, ir.fmul(u4, v4)), ir.fmul(u2, v2)))))
    _acc_pq(3, ir.fma(ncb, ir.fadd(ir.fma(u3, v4, ir.fmul(u4, v3)), ir.fma(u0, v1, ir.fmul(u1, v0))),
                      ir.fmul(ncc, ir.fma(u2, v3, ir.fmul(u3, v2)))))
    _acc_pq(4, ir.fma(cb_c, ir.fsub(ir.fmul(u1, v1), ir.fmul(u3, v3)), ir.fmul(ca, ir.fma(u2, v4, ir.fmul(u4, v2)))))
    ir.emit(f"  {kin} = add nuw nsw i32 {ki}, 1")
    ir.emit(f"  br i1 {ir.icmp('ult', kin, '3')}, label %rb3_lp, label %rb3_s")
    ir.emit("rb3_s:")
    ir.syncthreads()

    # ---- ROBA PHASE 4A: Streamed G2 + dx2 for m=0..3 (ONE k at a time -> <= 46 regs!) ----
    g2_cols = ((18, 19, 20, 21), (19, 22, 23, 24), (20, 23, 25, 26), (21, 24, 26, 27))
    def _g2_row(las_r, vec4, rk):
        ck = g2_cols[rk]
        ac = ir.fmul(vec4[0], ir.fmul(f32_lit(2.0 if rk == 0 else S2), _ld_dd(las_r, ck[0])))
        for j in range(1, 4):
            ac = ir.fma(vec4[j], ir.fmul(f32_lit(2.0 if rk == j else S2), _ld_dd(las_r, ck[j])), ac)
        return ac

    def _stream_dx2(las_r, a2v, dpm_v, dqm_v):
        dx = [zero, zero, zero, zero]
        for k in range(4):
            da2_k = ir.fma(dqm_v, ir.ld_s_const(off_wp2 + k * 2 + 1),
                           ir.fma(dpm_v, ir.ld_s_const(off_wp2 + k * 2), _g2_row(las_r, a2v, k)))
            for i in range(4):
                w_ik = ir.ld_s_const(off_wa2 + i * 4 + k)
                dx[i] = ir.fmul(da2_k, w_ik) if k == 0 else ir.fma(da2_k, w_ik, dx[i])
        return dx

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(4 * M))}, label %rb4a_go, label %rb4a_s")
    ir.emit("rb4a_go:")
    la4 = ir.ilshr(tid, "2"); ci4 = ir.iand(tid, "3")
    at4 = ir.iadd(base_n, la4); ok4 = ir.icmp("slt", at4, "%N")
    cb4 = ir.iadd(str(cache_off), ir.ishl(la4, "6"))
    sb4 = ir.iadd(str(scratch_off), ir.ishl(la4, "5"))
    invp4 = ir.ld_s(ir.iadd(cb4, "1"))
    dpm = ir.ld_s(ir.iadd(sb4, ir.iadd("1", ci4)))
    dqm = ir.ld_s(ir.iadd(sb4, ir.iadd("6", ci4)))
    a2m = list(_ld_s4(ir, ir.iadd(cb4, ir.iadd("44", ir.ishl(ci4, "2")))))
    dx2_m = _stream_dx2(la4, a2m, dpm, dqm)
    xm2 = list(_ld_s4(ir, ir.iadd(cb4, ir.iadd("24", ir.ishl(ci4, "2")))))
    dp_tot = ir.ld_s(ir.iadd(sb4, ir.iadd("12", ci4)))
    for k in range(4):
        dp_tot = ir.fma(dx2_m[k], xm2[k], dp_tot)
    ir.st_s(ir.iadd(sb4, ir.iadd("12", ci4)), dp_tot)
    ir.emit(f"  br i1 {ok4}, label %rb4a_st, label %rb4a_s")
    ir.emit("rb4a_st:")
    aos4 = ir.imul(ir.sext64(at4), "48", "i64")
    ir.st_g4("%dm_out", ir.iadd(aos4, ir.zext64(ir.iadd("24", ir.ishl(ci4, "2"))), "i64"), *[ir.fmul(dx2_m[k], invp4) for k in range(4)])
    ir.emit("  br label %rb4a_s")
    ir.emit("rb4a_s:")
    ir.syncthreads()

    # ---- ROBA PHASE 4B: m=4 + dm1 + final store (only `tid < M`, ZERO shuffles -> <= 42 regs!) ----
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(M))}, label %rb4b_go, label %rb4_done")
    ir.emit("rb4b_go:")
    at4b = ir.iadd(base_n, tid)
    ir.emit(f"  br i1 {ir.icmp('slt', at4b, '%N')}, label %rb4b_ok, label %rb4_done")
    ir.emit("rb4b_ok:")
    cb4b = ir.iadd(str(cache_off), ir.ishl(tid, "6"))
    sb4b = ir.iadd(str(scratch_off), ir.ishl(tid, "5"))
    invp4b = ir.ld_s(ir.iadd(cb4b, "1"))
    dp4 = ir.ld_s(ir.iadd(sb4b, "5")); dq4 = ir.ld_s(ir.iadd(sb4b, "10"))
    a2_4 = list(_ld_s4(ir, ir.iadd(cb4b, "60")))
    dx2_4 = _stream_dx2(tid, a2_4, dp4, dq4)
    xm4 = list(_ld_s4(ir, ir.iadd(cb4b, "40")))
    d0p, d1p, d2p, d3p = _ld_s4(ir, ir.iadd(sb4b, "12"))
    dp_sum = ir.fadd(ir.fadd(d0p, d1p), ir.fadd(d2p, d3p))
    for k in range(4):
        dp_sum = ir.fma(dx2_4[k], xm4[k], dp_sum)
    dm1 = ir.fmul(ir.fma(ir.fneg(dp_sum), invp4b, _ld_dd(tid, 61)), ir.fmul(f32_lit(0.5), invp4b))
    aos4b = ir.imul(ir.sext64(at4b), "48", "i64")
    ir.st_g4("%dm_out", ir.iadd(aos4b, "40", "i64"), *[ir.fmul(dx2_4[k], invp4b) for k in range(4)])
    ir.st_g4("%dm_out", aos4b, ir.ld_s(sb4b), dm1, zero, zero)
    ir.emit("  br label %rb4_done")
    ir.emit("rb4_done:")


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


def emit_rfr_ks4_m16_lowreg_ir(fn_name: str = "rfr_ks4_m16_lr", M: int = 16) -> Tuple[str, int, int]:
    """ULTRA-LOW-REG (<= 64 regs!) 3-in-1 `rof_lr + fit_ks4_mg_u3_sram + roba_lr`!
    - M=16: 384 thr, 29,696 B SMEM (< 32 KB!)
    - M=8:  192 thr, 15,360 B SMEM
    """
    assert M in (8, 16)
    K_SPLIT = 4; unroll = 3
    n_mg = M // 4; n_threads = n_mg * 24 * K_SPLIT
    sh_m = {8: "3", 16: "4"}[M]
    sh_mg = {2: "1", 4: "2"}[n_mg]
    stride_buf = 96 * M
    OFF_BUFA = 0
    OFF_BUFB = stride_buf  # reused as roba scratch[M*32] AFTER fit finishes!
    OFF_CACHE = 4 * stride_buf
    OFF_C = OFF_CACHE + M * 64
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    smem_bytes = (OFF_C + 256) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N")

    # 1. Cooperative load constants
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
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %rc_te, label %rc_done")
    ir.emit("rc_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64))
    ir.emit("  br label %rc_done")
    ir.emit("rc_done:")
    ir.syncthreads()

    # 2. Stage 1: Barrier-fenced low-reg ROF (<= 52 regs!)
    emit_rof4t_lowreg(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE)

    # 3. Stage 2: Exact 57-reg `fit_ks4_mg_u3_sram`
    mg = ir.iand(tid, str(n_mg - 1))
    ks = ir.iand(ir.ilshr(tid, sh_mg), "3")
    cg = ir.ilshr(tid, str(int(sh_mg) + 2))
    xor0 = str(n_mg); xor1 = str(2 * n_mg)
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0); m0 = ir.ishl(mg, "2")
    my_c = ir.iadd(c0, ks); my_c64 = ir.zext64(my_c)
    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
    bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0")
    my_off0 = ir.iadd(ir.ishl(my_c, sh_m), m0)

    def st_my(buf: int, vals4: List[str], sync: bool = True):
        bb = buf * stride_buf
        _st_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb)), *vals4)
        if sync:
            ir.syncthreads()

    def ld_my(buf: int) -> List[str]:
        bb = buf * stride_buf
        return list(_ld_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb))))

    def mm(tag: str, w_arg: str, K: int, src_buf: int, init4: List[str]) -> List[str]:
        sb = src_buf * stride_buf
        chunk = K // 4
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
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_rs")
        ir.emit(f"{tag}_rs:")
        out = []
        for m in range(4):
            s0 = ir.sel(bit1, an[0][m], an[2][m]); s1 = ir.sel(bit1, an[1][m], an[3][m])
            k0 = ir.sel(bit1, an[2][m], an[0][m]); k1 = ir.sel(bit1, an[3][m], an[1][m])
            t0 = ir.fadd(k0, ir.shfl_xor_f32(s0, xor1)); t1 = ir.fadd(k1, ir.shfl_xor_f32(s1, xor1))
            sf = ir.sel(bit0, t0, t1); kf = ir.sel(bit0, t1, t0)
            v = ir.fadd(kf, ir.shfl_xor_f32(sf, xor0))
            out.append(v if init4[m] == zero else ir.fadd(init4[m], v))
        return out

    b0v = ir.ld_g("%b0", my_c64)
    z0 = mm("l0", "%w0", 72, 0, [b0v]*4)
    h0, ds0 = zip(*[_silu_dsilu(ir, v) for v in z0])
    st_my(1, list(h0), sync=False); st_my(2, list(ds0), sync=True)

    b1v = ir.ld_g("%b1", my_c64)
    z1 = mm("l1", "%w1", 96, 1, [b1v]*4)
    h0r = ld_my(1)
    h1, ds1 = [], []
    for i in range(4):
        s, ds = _silu_dsilu(ir, z1[i]); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my(0, h1, sync=False); st_my(3, ds1, sync=True)

    b2v = ir.ld_g("%b2", my_c64)
    z2 = mm("l2", "%w2", 96, 0, [b2v]*4)
    w3v = ir.ld_g("%w3", my_c64)
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, z2[i])[1]) for i in range(4)], sync=True)

    dh1 = mm("b2", "%w2T", 96, 1, [ir.ld_g("%w3", my_c64)]*4)
    ds1r = ld_my(3)
    st_my(3, dh1, sync=False); st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], sync=True)

    dh0 = mm("b1", "%w1T", 96, 0, ld_my(3))
    ds0r = ld_my(2)
    st_my(1, [ir.fmul(dh0[i], ds0r[i]) for i in range(4)], sync=True)

    dd = mm("b0", "%w0T", 96, 1, [zero]*4)
    st_my(0, dd, sync=True)

    # 4. Stage 3: Barrier-fenced low-reg ROBA (<= 54 regs!) using free buf1 as scratch!
    emit_roba4t_lowreg(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_rfr_ks8_m8_lowreg_ir(fn_name: str = "rfr_ks8_m8_lr") -> Tuple[str, int, int]:
    """ULTRA-LOW-REG (<= 64 regs, 15.3 KB SMEM!) 3-in-1 `rof_lr + fit_ks8_mg_m8_u3 + roba_lr`!
    - 384 thr, M=8 atoms/block, K_SPLIT=8 (K=72->3 iters, K=96->4 iters: HALF the loop of ks4!)
    - 5 blocks/SM = 280 blocks/wave -> 1-WAVE on A01-S (72), G06-M (108), A01-M (243), A08-M (256)!
    - 14 within-warp shfl_xor reduce-scatter (ZERO barriers!), 2 outputs/thread -> 100% active SiLU & SRAM store!
    """
    M = 8; K_SPLIT = 8; unroll = 3
    n_threads = 384
    sh_m = "3"
    stride_buf = 96 * M  # 768
    OFF_BUFA = 0
    OFF_BUFB = stride_buf  # 768 floats >= 8*32=256 floats for roba scratch!
    OFF_CACHE = 4 * stride_buf  # 3072
    OFF_C = OFF_CACHE + M * 64  # 3584
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    smem_bytes = (OFF_C + 256) * 4  # 15,360 B!

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N")

    # 1. Cooperative load constants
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
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %rc_te, label %rc_done")
    ir.emit("rc_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64))
    ir.emit("  br label %rc_done")
    ir.emit("rc_done:")
    ir.syncthreads()

    # 2. Stage 1: Barrier-fenced low-reg ROF (M=8 -> 32 active threads!)
    emit_rof4t_lowreg(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE)

    # 3. Stage 2: 57-reg `fit_ks8_mg_m8_u3` (HALF K-loop iters, 14 in-warp shfl_xor, 2 outputs/thr!)
    mg = ir.iand(tid, "1")
    ks = ir.iand(ir.ilshr(tid, "1"), "7")
    cg = ir.ilshr(tid, "4")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0); m0 = ir.ishl(mg, "2")
    my_c = ir.iadd(c0, ir.iand(ks, "3")); my_c64 = ir.zext64(my_c)
    my_m2 = ir.iadd(m0, ir.ilshr(ir.iand(ks, "4"), "1"))  # m0 + 0 or m0 + 2
    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
    bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0")
    bit2 = ir.icmp("ne", ir.iand(ks, "4"), "0")
    my_off2 = ir.iadd(ir.ishl(my_c, sh_m), my_m2)

    def st_my2(buf: int, vals2: List[str], sync: bool = True):
        bb = buf * stride_buf
        o0 = my_off2 if bb == 0 else ir.iadd(my_off2, str(bb))
        ir.st_s(o0, vals2[0])
        ir.st_s(ir.iadd(o0, "1"), vals2[1])
        if sync:
            ir.syncthreads()

    def ld_my2(buf: int) -> List[str]:
        bb = buf * stride_buf
        o0 = my_off2 if bb == 0 else ir.iadd(my_off2, str(bb))
        return [ir.ld_s(o0), ir.ld_s(ir.iadd(o0, "1"))]

    def mm8(tag: str, w_arg: str, K: int, src_buf: int, init2: List[str]) -> List[str]:
        sb = src_buf * stride_buf
        chunk = K // 8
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
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_rs")
        ir.emit(f"{tag}_rs:")
        # 3-stage within-warp reduce-scatter: xor 8 (split m), xor 4 (split j hi/lo), xor 2 (split j parity) -> 2 outputs/thr!
        out = []
        for ms in range(2):
            a2 = []
            for j in range(4):
                sm = ir.sel(bit2, an[j][ms], an[j][ms + 2])
                km = ir.sel(bit2, an[j][ms + 2], an[j][ms])
                a2.append(ir.fadd(km, ir.shfl_xor_f32(sm, "8")))
            s0 = ir.sel(bit1, a2[0], a2[2]); s1 = ir.sel(bit1, a2[1], a2[3])
            k0 = ir.sel(bit1, a2[2], a2[0]); k1 = ir.sel(bit1, a2[3], a2[1])
            t0 = ir.fadd(k0, ir.shfl_xor_f32(s0, "4")); t1 = ir.fadd(k1, ir.shfl_xor_f32(s1, "4"))
            sf = ir.sel(bit0, t0, t1); kf = ir.sel(bit0, t1, t0)
            v = ir.fadd(kf, ir.shfl_xor_f32(sf, "2"))
            out.append(v if init2[ms] == zero else ir.fadd(init2[ms], v))
        return out

    b0v = ir.ld_g("%b0", my_c64)
    z0 = mm8("l0", "%w0", 72, 0, [b0v, b0v])
    h0, ds0 = zip(*[_silu_dsilu(ir, v) for v in z0])
    st_my2(1, list(h0), sync=False); st_my2(2, list(ds0), sync=True)

    b1v = ir.ld_g("%b1", my_c64)
    z1 = mm8("l1", "%w1", 96, 1, [b1v, b1v])
    h0r = ld_my2(1)
    h1, ds1 = [], []
    for i in range(2):
        s, ds = _silu_dsilu(ir, z1[i]); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my2(0, h1, sync=False); st_my2(3, ds1, sync=True)

    b2v = ir.ld_g("%b2", my_c64)
    z2 = mm8("l2", "%w2", 96, 0, [b2v, b2v])
    w3v = ir.ld_g("%w3", my_c64)
    st_my2(1, [ir.fmul(w3v, _silu_dsilu(ir, z2[i])[1]) for i in range(2)], sync=True)

    dh1 = mm8("b2", "%w2T", 96, 1, [ir.ld_g("%w3", my_c64)] * 2)
    ds1r = ld_my2(3)
    st_my2(3, dh1, sync=False); st_my2(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(2)], sync=True)

    dh0 = mm8("b1", "%w1T", 96, 0, ld_my2(3))
    ds0r = ld_my2(2)
    st_my2(1, [ir.fmul(dh0[i], ds0r[i]) for i in range(2)], sync=True)

    dd = mm8("b0", "%w0T", 96, 1, [zero, zero])
    st_my2(0, dd, sync=True)

    # 4. Stage 3: Barrier-fenced low-reg ROBA (M=8 -> 32 active threads!) using free buf1 as scratch!
    emit_roba4t_lowreg(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_rfr_ks8_m8_shfl_ir(fn_name: str = "rfr_ks8_m8_shfl") -> Tuple[str, int, int]:
    """1-WAVE ZERO-BARRIER 3-in-1 `rof_shfl + fit_ks8_mg_m8_u3 + roba_shfl` (384 thr, M=8, 15.3 KB SMEM)!
    For A01-S (72 blks) & G06-M (108 blks <= 112 = 2 blks/SM -> 100% SINGLE WAVE even at 135 regs!):
    Combines ZERO-barrier in-register `rof_shfl`/`roba_shfl` with HALF-K-loop `fit_ks8_mg_m8_u3`!
    """
    from emit_fit_rob_shfl_mubin import emit_rof4t_shfl, emit_roba4t_shfl

    M = 8; unroll = 3; n_threads = 384; sh_m = "3"
    stride_buf = 96 * M  # 768
    OFF_BUFA = 0
    OFF_CACHE = 4 * stride_buf  # 3072
    OFF_C = OFF_CACHE + M * 64  # 3584
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    smem_bytes = (OFF_C + 256) * 4  # 15,360 B!

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N")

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
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %rc_te, label %rc_done")
    ir.emit("rc_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64))
    ir.emit("  br label %rc_done")
    ir.emit("rc_done:")
    ir.syncthreads()

    # Stage 1: ZERO-BARRIER warp-shuffle ROF + SRAM cache!
    emit_rof4t_shfl(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA,
        moments_in_sram=False, off_mom=0, ltype_in_sram=False, off_lt=0, desc_in_global=False,
        cache_off=OFF_CACHE, done_lbl="rof_e",
    )
    ir.syncthreads()

    # Stage 2: 3/4-iter `fit_ks8_mg_m8_u3`!
    mg = ir.iand(tid, "1"); ks = ir.iand(ir.ilshr(tid, "1"), "7"); cg = ir.ilshr(tid, "4")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0); m0 = ir.ishl(mg, "2")
    my_c = ir.iadd(c0, ir.iand(ks, "3")); my_c64 = ir.zext64(my_c)
    my_m2 = ir.iadd(m0, ir.ilshr(ir.iand(ks, "4"), "1"))
    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
    bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0")
    bit2 = ir.icmp("ne", ir.iand(ks, "4"), "0")
    my_off2 = ir.iadd(ir.ishl(my_c, sh_m), my_m2)

    def st_my2(buf: int, vals2: List[str], sync: bool = True):
        bb = buf * stride_buf
        o0 = my_off2 if bb == 0 else ir.iadd(my_off2, str(bb))
        ir.st_s(o0, vals2[0]); ir.st_s(ir.iadd(o0, "1"), vals2[1])
        if sync: ir.syncthreads()

    def ld_my2(buf: int) -> List[str]:
        bb = buf * stride_buf
        o0 = my_off2 if bb == 0 else ir.iadd(my_off2, str(bb))
        return [ir.ld_s(o0), ir.ld_s(ir.iadd(o0, "1"))]

    def mm8(tag: str, w_arg: str, K: int, src_buf: int, init2: List[str]) -> List[str]:
        sb = src_buf * stride_buf; chunk = K // 8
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
            if sb != 0: xo = ir.iadd(xo, str(sb))
            xm = _ld_s4(ir, xo); wu = wvs[u]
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
        out = []
        for ms in range(2):
            a2 = []
            for j in range(4):
                sm = ir.sel(bit2, an[j][ms], an[j][ms + 2])
                km = ir.sel(bit2, an[j][ms + 2], an[j][ms])
                a2.append(ir.fadd(km, ir.shfl_xor_f32(sm, "8")))
            s0 = ir.sel(bit1, a2[0], a2[2]); s1 = ir.sel(bit1, a2[1], a2[3])
            k0 = ir.sel(bit1, a2[2], a2[0]); k1 = ir.sel(bit1, a2[3], a2[1])
            t0 = ir.fadd(k0, ir.shfl_xor_f32(s0, "4")); t1 = ir.fadd(k1, ir.shfl_xor_f32(s1, "4"))
            sf = ir.sel(bit0, t0, t1); kf = ir.sel(bit0, t1, t0)
            v = ir.fadd(kf, ir.shfl_xor_f32(sf, "2"))
            out.append(v if init2[ms] == zero else ir.fadd(init2[ms], v))
        return out

    b0v = ir.ld_g("%b0", my_c64)
    z0 = mm8("l0", "%w0", 72, 0, [b0v, b0v])
    h0, ds0 = zip(*[_silu_dsilu(ir, v) for v in z0])
    st_my2(1, list(h0), sync=False); st_my2(2, list(ds0), sync=True)

    b1v = ir.ld_g("%b1", my_c64)
    z1 = mm8("l1", "%w1", 96, 1, [b1v, b1v])
    h0r = ld_my2(1); h1, ds1 = [], []
    for i in range(2):
        s, ds = _silu_dsilu(ir, z1[i]); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my2(0, h1, sync=False); st_my2(3, ds1, sync=True)

    b2v = ir.ld_g("%b2", my_c64)
    z2 = mm8("l2", "%w2", 96, 0, [b2v, b2v])
    w3v = ir.ld_g("%w3", my_c64)
    st_my2(1, [ir.fmul(w3v, _silu_dsilu(ir, z2[i])[1]) for i in range(2)], sync=True)

    dh1 = mm8("b2", "%w2T", 96, 1, [ir.ld_g("%w3", my_c64)] * 2)
    ds1r = ld_my2(3)
    st_my2(3, dh1, sync=False); st_my2(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(2)], sync=True)

    dh0 = mm8("b1", "%w1T", 96, 0, ld_my2(3))
    ds0r = ld_my2(2)
    st_my2(1, [ir.fmul(dh0[i], ds0r[i]) for i in range(2)], sync=True)

    dd = mm8("b0", "%w0T", 96, 1, [zero, zero])
    st_my2(0, dd, sync=True)

    # Stage 3: ZERO-BARRIER warp-shuffle ROBA straight from SRAM cache!
    emit_roba4t_shfl(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA,
        moments_in_sram=False, off_mom=0, ddesc_in_global=False, done_lbl="done",
        cached_rof_off=OFF_CACHE,
    )
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m8_ks8_shfl_ir(fn_name: str = "sup_m8_ks8_shfl") -> Tuple[str, int, int]:
    """1-WAVE 4-in-1 Super-Kernel `p1(48t/a) + rof_shfl + fit_ks8_m8 + roba_shfl` (384 thr, M=8, 17.9 KB SMEM)!
    - Designed specifically for A01-S (576 -> 72 blks) & G06-M (864 -> 108 blks <= 112 = 100% 1 WAVE!!).
    - Eliminates `p1` launch + `moments`/`desc`/`d_desc` HBM + 2nd wave on A01-S + half K-loop on G06-M!
    - Exact 30-arg signature identical to `p1_rof_fit_rob_m4_ns`.
    """
    from emit_fit_rob_shfl_mubin import emit_rof4t_shfl, emit_roba4t_shfl

    M = 8; unroll = 3; n_threads = 384; sh_m = "3"
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_MOM, OFF_LT, OFF_ACT, OFF_CACHE = 512, 848, 856, 864
    OFF_BUFA = 1408  # 64B aligned!
    stride_buf = 96 * M  # 768
    smem_bytes = (OFF_BUFA + 4 * stride_buf) * 4  # 17,920 B!

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %pos_f4",
            "ptr addrspace(1) readonly %nbr_aos",
            "ptr addrspace(1) readonly %nbr_cnt",
            "ptr addrspace(1) readonly %cell",
            "ptr addrspace(1) readonly %sp_packed",
            "ptr addrspace(1) readonly %pf_packed",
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
            "ptr addrspace(1) writeonly %act_aos",
            "ptr addrspace(1) %act_cnt",
            "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
        ],
        maxntidx=n_threads,
    )
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")

    # Prologue: cooperative 1-shot load of ALL constants + zero SRAM act_cnt[0..7]
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, pf_len)}, label %l_pf, label %l_pf_e")
    ir.emit("l_pf:")
    ir.st_s(tid, ir.ld_g("%pf_packed", tid64))
    ir.emit("  br label %l_pf_e")
    ir.emit("l_pf_e:")
    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("lc"); le = ir.lbl("lce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v)
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %l_mi, label %l_mi_e")
    ir.emit("l_mi:")
    ir.st_s(ir.iadd(tid, str(OFF_MEAN)), ir.ld_g("%mean", tid64))
    ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64))
    ir.emit("  br label %l_mi_e")
    ir.emit("l_mi_e:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %l_te, label %l_te_e")
    ir.emit("l_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64))
    ir.emit("  br label %l_te_e")
    ir.emit("l_te_e:")
    cell = [ir.ld_g("%cell", str(k)) for k in range(9)]
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '8')}, label %z_act, label %z_act_e")
    ir.emit("z_act:")
    ir.st_s(ir.iadd(str(OFF_ACT), tid), "0", "i32", 4)
    ir.emit("  br label %z_act_e")
    ir.emit("z_act_e:")
    ir.syncthreads()

    # STAGE 1: Pass 1 (48 threads/atom = 3 half-warps of 16 lanes per atom -> 100% within-warp shfl!)
    sub16 = ir.iand(tid, "15")             # 0..15 (within half-warp!)
    la_p1 = ir.iand(ir.ilshr(tid, "4"), "7")  # 0..7 (8 atoms/block)
    grp = ir.ilshr(tid, "7")               # 0..2 (3 groups of 16 -> 48 lanes/atom!)
    lane48 = ir.iadd(ir.ishl(grp, "4"), sub16)
    atom_p1 = ir.iadd(base_n, la_p1)
    ok_p1 = ir.icmp("slt", atom_p1, "%N")
    sa64 = ir.sext64(ir.sel(ok_p1, atom_p1, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', lane48, '0')}, label %st_lt, label %st_lt_e")
    ir.emit("st_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la_p1), ti_f)
    ir.emit("  br label %st_lt_e")
    ir.emit("st_lt_e:")
    cnt_p1 = ir.sel(ok_p1, ir.ld_g("%nbr_cnt", sa64, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64, cap64, "i64"); tiK = ir.imul(ti, "%K")

    ir.emit("  br label %p1_hdr")
    ir.emit("p1_hdr:")
    kp = ir.tmp("k"); kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {lane48}, %st_lt_e ], [ {kn}, %p1_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(42)]
    an = [ir.tmp(f"an{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %p1_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_p1)}, label %p1_ld, label %p1_done")
    ir.emit("p1_ld:")
    packed = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(packed, "8388607"); j64 = ir.zext64(j)
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(j64, "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
    dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
    dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %p1_body, label %p1_mrg")
    ir.emit("p1_body:")
    is_eq_h = ir.icmp("eq", j, atom_p1); is_gt_h = ir.icmp("sgt", j, atom_p1)
    px_h = ir.tmp("pxh"); ir.emit(f"  {px_h} = xor i32 {atom_p1}, {j}")
    kn_h = ir.tmp("knh"); ir.emit(f"  {kn_h} = xor i1 {is_gt_h}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(is_eq_h, kn_h, 'i1')}, label %p1_cph, label %p1_cphe")
    ir.emit("p1_cph:")
    pac = ir.tmp("pac"); asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_p1)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(row_base, ir.sext64(asl), "i64"), packed, "i32", 4)
    ir.emit("  br label %p1_cphe")
    ir.emit("p1_cphe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h"); kb_raw = ir.fptosi32(rf)
    k_bin = ir.sel(ir.icmp("slt", kb_raw, nb_m1), kb_raw, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    tj = ir.bitcast(tj_f, "float", "i32")
    pb_base = ir.imul(ir.iadd(tiK, tj), "16"); sb_base = ir.imul(ir.sext64(k_bin), "32", "i64")
    un2 = ir.dot3(ux, uy, uz, ux, uy, uz); s3l = f32_lit(S3)
    b_all = [
        ux, uy, uz, ir.fmul(s3l, ir.fmul(ux, uy)), ir.fmul(s3l, ir.fmul(uy, uz)),
        ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(f32_lit(3.0), ir.fmul(uz, uz)), un2)),
        ir.fmul(s3l, ir.fmul(ux, uz)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy))),
    ]
    upd = [None] * 42
    upd[0] = ir.fadd(ap[0], chi2); upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_base if c == 0 else ir.iadd(sb_base, str(c * 4), "i64"))
        g = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_base if c == 0 else ir.iadd(pb_base, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb_base, str(c * 2 + 1)))
        p = ir.fmul(ir.fma(g, sc, sh), chi)
        upd[2 + c] = ir.fadd(ap[2 + c], p)
        if c < 4:
            pc = ir.fmul(p, chi)
            for m in range(3):
                upd[10 + m * 4 + c] = ir.fma(b_all[m], pc, ap[10 + m * 4 + c])
            for m in range(5):
                upd[22 + m * 4 + c] = ir.fma(b_all[3 + m], pc, ap[22 + m * 4 + c])
    ir.emit("  br label %p1_mrg")
    ir.emit("p1_mrg:")
    for c in range(42):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %p1_ld ], [ {upd[c]}, %p1_cphe ]")
    ir.emit(f"  {kn} = add i32 {kp}, 48")
    ir.emit("  br label %p1_hdr")

    # 16-lane half-warp shuffle reduction (4 shfl_xor: 8, 4, 2, 1) -> 3 groups -> 336-thr 3-way sum into OFF_MOM!
    ir.emit("p1_done:")
    w_red = []
    for c in range(42):
        v = ir.fadd(ap[c], ir.shfl_xor_f32(ap[c], "8"))
        v = ir.fadd(v, ir.shfl_xor_f32(v, "4"))
        v = ir.fadd(v, ir.shfl_xor_f32(v, "2"))
        v = ir.fadd(v, ir.shfl_xor_f32(v, "1"))
        w_red.append(v)
    ir.emit(f"  br i1 {ir.icmp('eq', sub16, '0')}, label %p1_sw, label %p1_swe")
    ir.emit("p1_sw:")
    w_grp_base = ir.iadd(str(OFF_BUFA), ir.iadd(ir.imul(grp, "336"), la_p1))
    for c in range(42):
        ir.st_s(w_grp_base if c == 0 else ir.iadd(w_grp_base, str(c * 8)), w_red[c])
    ir.emit("  br label %p1_swe")
    ir.emit("p1_swe:")
    ir.syncthreads()

    atom_wb = ir.iadd(base_n, tid)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', tid, '8'), ir.icmp('slt', atom_wb, '%N'), 'i1')}, label %p1_wbac, label %p1_wbace")
    ir.emit("p1_wbac:")
    ir.st_g("%act_cnt", ir.sext64(atom_wb), ir.ld_s(ir.iadd(str(OFF_ACT), tid), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_wbace")
    ir.emit("p1_wbace:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '336')}, label %p1_red, label %p1_rede")
    ir.emit("p1_red:")
    g0v = ir.ld_s(ir.iadd(str(OFF_BUFA), tid))
    g1v = ir.ld_s(ir.iadd(str(OFF_BUFA + 336), tid))
    g2v = ir.ld_s(ir.iadd(str(OFF_BUFA + 672), tid))
    ir.st_s(ir.iadd(str(OFF_MOM), tid), ir.fadd(ir.fadd(g0v, g1v), g2v))
    ir.emit("  br label %p1_rede")
    ir.emit("p1_rede:")
    ir.syncthreads()

    # STAGE 2: ZERO-BARRIER warp-shuffle ROF from SRAM moments -> OFF_BUFA + OFF_CACHE!
    emit_rof4t_shfl(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA,
        moments_in_sram=True, off_mom=OFF_MOM, ltype_in_sram=True, off_lt=OFF_LT, desc_in_global=False,
        cache_off=OFF_CACHE, done_lbl="rof_e",
    )
    ir.syncthreads()

    # STAGE 3: 3/4-iter `fit_ks8_mg_m8_u3` (at OFF_BUFA + buf * stride_buf)!
    mg = ir.iand(tid, "1"); ks = ir.iand(ir.ilshr(tid, "1"), "7"); cg = ir.ilshr(tid, "4")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0); m0 = ir.ishl(mg, "2")
    my_c = ir.iadd(c0, ir.iand(ks, "3")); my_c64 = ir.zext64(my_c)
    my_m2 = ir.iadd(m0, ir.ilshr(ir.iand(ks, "4"), "1"))
    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
    bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0")
    bit2 = ir.icmp("ne", ir.iand(ks, "4"), "0")
    my_off2 = ir.iadd(ir.ishl(my_c, sh_m), my_m2)

    def st_my2(buf: int, vals2: List[str], sync: bool = True):
        bb = OFF_BUFA + buf * stride_buf
        o0 = ir.iadd(my_off2, str(bb))
        ir.st_s(o0, vals2[0]); ir.st_s(ir.iadd(o0, "1"), vals2[1])
        if sync: ir.syncthreads()

    def ld_my2(buf: int) -> List[str]:
        bb = OFF_BUFA + buf * stride_buf
        o0 = ir.iadd(my_off2, str(bb))
        return [ir.ld_s(o0), ir.ld_s(ir.iadd(o0, "1"))]

    def mm8(tag: str, w_arg: str, K: int, src_buf: int, init2: List[str]) -> List[str]:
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
            xo = ir.iadd(ir.iadd(ir.ishl(kus[u], sh_m), m0), str(sb))
            xm = _ld_s4(ir, xo); wu = wvs[u]
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an2[j][m] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_rs")
        ir.emit(f"{tag}_rs:")
        out = []
        for ms in range(2):
            a2 = []
            for j in range(4):
                sm = ir.sel(bit2, an2[j][ms], an2[j][ms + 2])
                km = ir.sel(bit2, an2[j][ms + 2], an2[j][ms])
                a2.append(ir.fadd(km, ir.shfl_xor_f32(sm, "8")))
            s0 = ir.sel(bit1, a2[0], a2[2]); s1 = ir.sel(bit1, a2[1], a2[3])
            k0 = ir.sel(bit1, a2[2], a2[0]); k1 = ir.sel(bit1, a2[3], a2[1])
            t0 = ir.fadd(k0, ir.shfl_xor_f32(s0, "4")); t1 = ir.fadd(k1, ir.shfl_xor_f32(s1, "4"))
            sf = ir.sel(bit0, t0, t1); kf = ir.sel(bit0, t1, t0)
            v = ir.fadd(kf, ir.shfl_xor_f32(sf, "2"))
            out.append(v if init2[ms] == zero else ir.fadd(init2[ms], v))
        return out

    b0v = ir.ld_g("%b0", my_c64)
    z0 = mm8("l0", "%w0", 72, 0, [b0v, b0v])
    h0, ds0 = zip(*[_silu_dsilu(ir, v) for v in z0])
    st_my2(1, list(h0), sync=False); st_my2(2, list(ds0), sync=True)

    b1v = ir.ld_g("%b1", my_c64)
    z1 = mm8("l1", "%w1", 96, 1, [b1v, b1v])
    h0r = ld_my2(1); h1, ds1 = [], []
    for i in range(2):
        s, ds = _silu_dsilu(ir, z1[i]); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my2(0, h1, sync=False); st_my2(3, ds1, sync=True)

    b2v = ir.ld_g("%b2", my_c64)
    z2 = mm8("l2", "%w2", 96, 0, [b2v, b2v])
    w3v = ir.ld_g("%w3", my_c64)
    st_my2(1, [ir.fmul(w3v, _silu_dsilu(ir, z2[i])[1]) for i in range(2)], sync=True)

    dh1 = mm8("b2", "%w2T", 96, 1, [ir.ld_g("%w3", my_c64)] * 2)
    ds1r = ld_my2(3)
    st_my2(3, dh1, sync=False); st_my2(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(2)], sync=True)

    dh0 = mm8("b1", "%w1T", 96, 0, ld_my2(3))
    ds0r = ld_my2(2)
    st_my2(1, [ir.fmul(dh0[i], ds0r[i]) for i in range(2)], sync=True)

    dd = mm8("b0", "%w0T", 96, 1, [zero, zero])
    st_my2(0, dd, sync=True)

    # STAGE 4: ZERO-BARRIER warp-shuffle ROBA straight from SRAM moments + OFF_BUFA + OFF_CACHE!
    emit_roba4t_shfl(
        ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA,
        moments_in_sram=True, off_mom=OFF_MOM, ddesc_in_global=False, done_lbl="done",
        cached_rof_off=OFF_CACHE,
    )
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m4_lowreg_ir(fn_name: str = "sup_m4_lr") -> Tuple[str, int, int]:
    """1-WAVE (<= 110 regs!) 4-in-1 `p1 + rof_lr + fit_ks16(3+3) + roba_lr` (384 thr, M=4, 31,744 B SMEM)!"""
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_MOM, OFF_LT, OFF_CACHE = 512, 680, 688
    OFF_CELL = 944
    OFF_BUFA, OFF_BUFB, OFF_SCR = 1024, 1408, 1792
    STRIDE_BUF = 384
    SMEM_BYTES = (OFF_SCR + 16 * STRIDE_BUF) * 4  # 31,744 B (< 32 KB!)

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %pos_f4",
            "ptr addrspace(1) readonly %nbr_aos",
            "ptr addrspace(1) readonly %nbr_cnt",
            "ptr addrspace(1) readonly %cell",
            "ptr addrspace(1) readonly %sp_packed",
            "ptr addrspace(1) readonly %pf_packed",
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
            "ptr addrspace(1) writeonly %act_aos",
            "ptr addrspace(1) %act_cnt",
            "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
        ],
        maxntidx=384,
    )
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, "2"); n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")

    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, pf_len)}, label %l_pf, label %l_pf_e")
    ir.emit("l_pf:")
    ir.st_s(tid, ir.ld_g("%pf_packed", tid64))
    ir.emit("  br label %l_pf_e")
    ir.emit("l_pf_e:")
    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("lc"); le = ir.lbl("lce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v)
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %l_mi, label %l_mi_e")
    ir.emit("l_mi:")
    ir.st_s(ir.iadd(tid, str(OFF_MEAN)), ir.ld_g("%mean", tid64))
    ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64))
    ir.emit("  br label %l_mi_e")
    ir.emit("l_mi_e:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %l_te, label %l_te_e")
    ir.emit("l_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64))
    ir.emit("  br label %l_te_e")
    ir.emit("l_te_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %l_c9, label %l_c9_e")
    ir.emit("l_c9:")
    ir.st_s(ir.iadd(str(OFF_CELL), tid), ir.ld_g("%cell", tid64))
    ir.emit("  br label %l_c9_e")
    ir.emit("l_c9_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '4')}, label %z_act, label %z_act_e")
    ir.emit("z_act:")
    ir.st_s(ir.iadd("684", tid), "0", "i32", 4)
    ir.emit("  br label %z_act_e")
    ir.emit("z_act_e:")
    ir.syncthreads()

    # STAGE 1: Pass 1 (96 thr/atom, exact 105-reg layout: cell in SRAM, c=4..7 before b_all, ZERO w_id/sub/grp live!)
    la_p1 = ir.iand(ir.ilshr(tid, "5"), "3")
    lane96 = ir.iadd(ir.ishl(ir.ilshr(tid, "7"), "5"), ir.iand(tid, "31"))
    atom_p1 = ir.iadd(base_n, la_p1)
    ok_p1 = ir.icmp("slt", atom_p1, "%N")
    sa64 = ir.sext64(ir.sel(ok_p1, atom_p1, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', lane96, '0')}, label %st_lt, label %st_lt_e")
    ir.emit("st_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la_p1), ti_f)
    ir.emit("  br label %st_lt_e")
    ir.emit("st_lt_e:")
    cnt_p1 = ir.sel(ok_p1, ir.ld_g("%nbr_cnt", sa64, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64, cap64, "i64"); tiK = ir.imul(ti, "%K")

    ir.emit("  br label %p1_hdr")
    ir.emit("p1_hdr:")
    kp = ir.tmp("k"); kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {lane96}, %st_lt_e ], [ {kn}, %p1_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(42)]
    an = [ir.tmp(f"an{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %p1_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_p1)}, label %p1_ld, label %p1_done")
    ir.emit("p1_ld:")
    packed = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(packed, "8388607"); j64 = ir.zext64(j)
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(j64, "2", "i64"))
    dx = ir.fsub(ir.fma(szf, ir.ld_s_const(OFF_CELL+6), ir.fma(syf, ir.ld_s_const(OFF_CELL+3), ir.fma(sxf, ir.ld_s_const(OFF_CELL+0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, ir.ld_s_const(OFF_CELL+7), ir.fma(syf, ir.ld_s_const(OFF_CELL+4), ir.fma(sxf, ir.ld_s_const(OFF_CELL+1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, ir.ld_s_const(OFF_CELL+8), ir.fma(syf, ir.ld_s_const(OFF_CELL+5), ir.fma(sxf, ir.ld_s_const(OFF_CELL+2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %p1_body, label %p1_mrg")
    ir.emit("p1_body:")
    is_eq_h = ir.icmp("eq", j, atom_p1); is_gt_h = ir.icmp("sgt", j, atom_p1)
    px_h = ir.tmp("pxh"); ir.emit(f"  {px_h} = xor i32 {atom_p1}, {j}")
    kn_h = ir.tmp("knh"); ir.emit(f"  {kn_h} = xor i1 {is_gt_h}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(is_eq_h, kn_h, 'i1')}, label %p1_cph, label %p1_cphe")
    ir.emit("p1_cph:")
    pac = ir.tmp("pac"); asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd('684', ir.iand(ir.ilshr(tid, '5'), '3'))}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(row_base, ir.sext64(asl), "i64"), packed, "i32", 4)
    ir.emit("  br label %p1_cphe")
    ir.emit("p1_cphe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h"); kb_raw = ir.fptosi32(rf)
    k_bin = ir.sel(ir.icmp("slt", kb_raw, nb_m1), kb_raw, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    tj = ir.bitcast(tj_f, "float", "i32")
    pb_base = ir.imul(ir.iadd(tiK, tj), "16"); sb_base = ir.imul(ir.sext64(k_bin), "32", "i64")
    upd = [None] * 42
    upd[0] = ir.fadd(ap[0], chi2); upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in (4, 5, 6, 7):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", ir.iadd(sb_base, str(c * 4), "i64"))
        g = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(ir.iadd(pb_base, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb_base, str(c * 2 + 1)))
        upd[2 + c] = ir.fadd(ap[2 + c], ir.fmul(ir.fma(g, sc, sh), chi))
    un2 = ir.dot3(ux, uy, uz, ux, uy, uz); s3l = f32_lit(S3)
    b_all = [
        ux, uy, uz, ir.fmul(s3l, ir.fmul(ux, uy)), ir.fmul(s3l, ir.fmul(uy, uz)),
        ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(f32_lit(3.0), ir.fmul(uz, uz)), un2)),
        ir.fmul(s3l, ir.fmul(ux, uz)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy))),
    ]
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_base if c == 0 else ir.iadd(sb_base, str(c * 4), "i64"))
        g = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_base if c == 0 else ir.iadd(pb_base, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb_base, str(c * 2 + 1)))
        p = ir.fmul(ir.fma(g, sc, sh), chi)
        upd[2 + c] = ir.fadd(ap[2 + c], p)
        pc = ir.fmul(p, chi)
        for m in range(3):
            upd[10 + m * 4 + c] = ir.fma(b_all[m], pc, ap[10 + m * 4 + c])
        for m in range(5):
            upd[22 + m * 4 + c] = ir.fma(b_all[3 + m], pc, ap[22 + m * 4 + c])
    ir.emit("  br label %p1_mrg")
    ir.emit("p1_mrg:")
    for c in range(42):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %p1_ld ], [ {upd[c]}, %p1_cphe ]")
    ir.emit(f"  {kn} = add i32 {kp}, 96")
    ir.emit("  br label %p1_hdr")

    ir.emit("p1_done:")
    sub_d = ir.iand(tid, "31"); grp_d = ir.ilshr(tid, "7"); la_d = ir.iand(ir.ilshr(tid, "5"), "3")
    slot24 = ir.iadd(ir.ishl(grp_d, "3"), sub_d)
    w_grp_base = ir.iadd(str(OFF_SCR), ir.iadd(ir.imul(slot24, "168"), la_d))
    lt8 = ir.icmp("ult", sub_d, "8")
    for b_idx, c_start in enumerate((0, 14, 28)):
        w_red = []
        for c in range(c_start, c_start + 14):
            v1 = ir.fadd(ap[c], ir.shfl_xor_f32(ap[c], "16"))
            w_red.append(ir.fadd(v1, ir.shfl_xor_f32(v1, "8")))
        ir.emit(f"  br i1 {lt8}, label %p1_sw{b_idx}, label %p1_swe{b_idx}")
        ir.emit(f"p1_sw{b_idx}:")
        for k_i, c in enumerate(range(c_start, c_start + 14)):
            ir.st_s(w_grp_base if c == 0 else ir.iadd(w_grp_base, str(c * 4)), w_red[k_i])
        ir.emit(f"  br label %p1_swe{b_idx}")
        ir.emit(f"p1_swe{b_idx}:")
    ir.syncthreads()

    atom_wb = ir.iadd(base_n, tid)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', tid, '4'), ir.icmp('slt', atom_wb, '%N'), 'i1')}, label %p1_wbac, label %p1_wbace")
    ir.emit("p1_wbac:")
    ir.st_g("%act_cnt", ir.sext64(atom_wb), ir.ld_s(ir.iadd("684", tid), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_wbace")
    ir.emit("p1_wbace:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '168')}, label %p1_red, label %p1_red_e")
    ir.emit("p1_red:")
    acc_r = zero
    for s in range(24):
        v = ir.ld_s(ir.iadd(str(OFF_SCR + s * 168), tid))
        acc_r = v if s == 0 else ir.fadd(acc_r, v)
    ir.st_s(ir.iadd(str(OFF_MOM), tid), acc_r)
    ir.emit("  br label %p1_red_e")
    ir.emit("p1_red_e:")
    ir.syncthreads()

    # STAGE 2: Low-reg ROF (<= 52 regs!)
    emit_rof4t_lowreg(
        ir, tid, base_n, n64, 4, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE,
        moments_in_sram=True, off_mom=OFF_MOM, ltype_in_sram=True, off_lt=OFF_LT,
    )

    # STAGE 3: Streamed 3+3 `ks16` Fitting MLP (ds0/ds1 stored in OFF_SCR+16*384? Wait: OFF_BUFB=1408..1791, OFF_SCR=1792..7935!
    # Keep h0/ds0/ds1 in registers? Just 3 floats! Streaming 3+3 W cuts peak live regs from 117 -> <= 96!)
    ks = ir.tmp("ks"); cg = ir.tmp("cg")
    ir.emit(f"  {ks} = udiv i32 {tid}, 24")
    ir.emit(f"  {cg} = urem i32 {tid}, 24")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0)
    k_start = ir.imul(ks, "6")
    red_slice_base = ir.iadd(str(OFF_SCR), ir.iadd(ir.imul(ks, str(STRIDE_BUF)), ir.ishl(c0, "2")))
    ch_r64 = ir.zext64(ir.ilshr(tid, "2"))

    def mm16(tag: str, w_arg: str, K: int, src_off: int, init_r: str) -> str:
        n_act = K // 6
        if n_act < 16:
            ir.emit(f"  br i1 {ir.icmp('ult', ks, str(n_act))}, label %{tag}_go, label %{tag}_sync")
            ir.emit(f"{tag}_go:")
        acc = [[zero] * 4 for _ in range(4)]
        for blk_u in (0, 3):
            wvs = [ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(k_start if u == 0 else ir.iadd(k_start, str(u))), "96", "i64"), c0_64, "i64"))
                   for u in range(blk_u, blk_u + 3)]
            for idx_u, u in enumerate(range(blk_u, blk_u + 3)):
                ku = k_start if u == 0 else ir.iadd(k_start, str(u))
                xm = _ld_s4(ir, ir.iadd(str(src_off), ir.ishl(ku, "2")))
                wu = wvs[idx_u]
                for j in range(4):
                    for m in range(4):
                        acc[j][m] = ir.fmul(wu[j], xm[m]) if u == 0 else ir.fma(wu[j], xm[m], acc[j][m])
        for j in range(4):
            _st_s4(ir, red_slice_base if j == 0 else ir.iadd(red_slice_base, str(j * 4)), *acc[j])
        if n_act < 16:
            ir.emit(f"  br label %{tag}_sync")
            ir.emit(f"{tag}_sync:")
        ir.syncthreads()
        cur = [ir.ld_s(ir.iadd(tid, str(OFF_SCR + k_s * STRIDE_BUF))) for k_s in range(n_act)]
        while len(cur) > 1:
            cur = [ir.fadd(cur[i], cur[i + 1]) if i + 1 < len(cur) else cur[i] for i in range(0, len(cur), 2)]
        return cur[0] if init_r == zero else ir.fadd(init_r, cur[0])

    z0_r = mm16("l0", "%w0", 72, OFF_BUFA, ir.ld_g("%b0", ch_r64))
    h0_r, ds0_r = _silu_dsilu(ir, z0_r)
    ir.st_s(ir.iadd(tid, str(OFF_BUFB)), h0_r); ir.syncthreads()

    z1_r = mm16("l1", "%w1", 96, OFF_BUFB, ir.ld_g("%b1", ch_r64))
    s1_r, ds1_r = _silu_dsilu(ir, z1_r)
    ir.st_s(ir.iadd(tid, str(OFF_BUFA)), ir.fadd(h0_r, s1_r)); ir.syncthreads()

    z2_r = mm16("l2", "%w2", 96, OFF_BUFA, ir.ld_g("%b2", ch_r64))
    ir.st_s(ir.iadd(tid, str(OFF_BUFB)), ir.fmul(ir.ld_g("%w3", ch_r64), _silu_dsilu(ir, z2_r)[1])); ir.syncthreads()

    dh1_r = mm16("b2", "%w2T", 96, OFF_BUFB, ir.ld_g("%w3", ch_r64))
    ir.st_s(ir.iadd(tid, str(OFF_BUFA)), ir.fmul(dh1_r, ds1_r)); ir.syncthreads()

    dh0_r = mm16("b1", "%w1T", 96, OFF_BUFA, dh1_r)
    ir.st_s(ir.iadd(tid, str(OFF_BUFB)), ir.fmul(dh0_r, ds0_r)); ir.syncthreads()

    dd_r = mm16("b0", "%w0T", 96, OFF_BUFB, zero)
    ir.st_s(ir.iadd(tid, str(OFF_BUFA)), dd_r); ir.syncthreads()

    # STAGE 4: Low-reg ROBA (<= 54 regs!) using OFF_BUFB as scratch[4*32=128]!
    emit_roba4t_lowreg(
        ir, tid, base_n, n64, 4, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB,
        moments_in_sram=True, off_mom=OFF_MOM,
    )
    ir.end_kernel()
    return ir.finish(), 384, SMEM_BYTES
