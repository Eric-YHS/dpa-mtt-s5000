#!/usr/bin/env python3
"""Stage-2 v8 Breakthrough Native MTGPU Inference Kernels (100% Strict IEEE FP32 + FP64 Integrator, 0B Spill!).

Verified exact against Stage-2 v7 & FP64 reference across ALL 9 benchmark scales:
  1. `emit_rfr_m16_v8_soa_ir`   : Zero-bank-conflict SoA `cache[64,16]` & `scratch[90,16]` + `OFF_MOM_SAVE` + coalesced `st_g2` flush
                                  (A01-L: -22.0 us, A08-L: -21.3 us, G06-L: -8.7 us; 64r, 0B, 30,976 B SMEM; err=1.12e-8!)
  2. `emit_sup_m4_v8_soa_ir`    : SoA ROF/ROBA + `s_env = r * INV_RC` for S-cases (G06-S -2.7 us, A08-S -2.6 us, A01-S -2.2 us; 98r, 0B)
  3. `emit_sup_m8_v8_soa_ir`    : SoA ROF/ROBA + `s_env = r * INV_RC` for G06-M (-2.25 us; 77r, 0B)
  4. `emit_sup_m16_v8_soa_ir`   : SoA ROF/ROBA + u4 MLP + `s_env = r * INV_RC` for A08-M / A01-M (-4.3 / -4.4 us; 78r, 0B)
  5. `emit_p1_v8_wb_ir`         : SMEM-staged 100%-coalesced `moments[42, N]` writeback (`cr` 132r for A01-L -4.5 us; `cs` 123r for A08-L -3.1 us!)
  6. `emit_p2s_v8_cr_ir`        : Cell-in-regs `p2s_v8_e4_cr` (164r, A08-L -1.7 us) & 256t `p2s_v8_e8_256` (G06-L -0.6 us)
  7. `emit_integ_coop_ir`       : 56-SM 1-Kernel Cooperative FP64 `step2 + NH + step1` (`integ_coop_320_{sc,nc}`, 76r, 0B, 0.00e+00 bit-exact,
                                  A01-L -3.0 us & A08-L -2.1 us + eliminates 1 kernel launch/step!)
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mtgpu_ir import MtgpuIR, f32_lit, f64_lit
from emit_infer_v5 import (
    _ROF_FIT_ROB_ARGS,
    _SUP_30_ARGS,
    _align4_T_s,
    _align4_s,
    _b222_T_ir,
    _emit_const_setup,
    _extract4_v7,
    _ld_s4,
    _shfl_sum_n,
    _shfl_xor_f64,
    _silu_dsilu,
    _st_s4,
    C_A,
    C_B,
    C_C,
    DCHI_COEF,
    INV_NEG_S5,
    INV_NEG_S5_S2,
    INV_RC,
    INV_S2,
    INV_S6,
    S2,
    S3,
)
from emit_md_native_mubin import _emit_nh_2iter_loop


def emit_rof_v8_soa_sram(
    ir: MtgpuIR, tid: str, M: int,
    OFF_WA1: int, OFF_WA2: int, OFF_WP2: int, OFF_MEAN: int, OFF_ISTD: int, OFF_TE: int,
    OFF_BUFA: int, OFF_CACHE: int, OFF_MOM: int, OFF_LT: int,
):
    """ZERO-BANK-CONFLICT SoA `ROF` reading `moments[42, M]` & `ltype[M]` from SMEM (`M in {4, 8, 16}`, `384t`)."""
    assert M in (4, 8, 16)
    sh_m = {4: "2", 8: "3", 16: "4"}[M]
    m_mask = str(M - 1)
    zero = f32_lit(0.0)

    def c_idx(la_i, slot):
        if isinstance(slot, int):
            return ir.iadd(str(OFF_CACHE + slot * M), la_i)
        return ir.iadd(str(OFF_CACHE), ir.iadd(ir.ishl(slot, sh_m), la_i))

    def _sel4(c0, c1, c2, v0, v1, v2, v3):
        return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))

    def _bcast4(gb, val, k):
        return ir.shfl_idx_f32(val, gb if k == 0 else ir.iadd(gb, str(k)))

    def _st_d_dyn(la_i, col_i, val):
        nv = ir.fmul(ir.fsub(val, ir.ld_s(ir.iadd(str(OFF_MEAN), col_i))), ir.ld_s(ir.iadd(str(OFF_ISTD), col_i)))
        ir.st_s(ir.iadd(str(OFF_BUFA), ir.iadd(ir.ishl(col_i, sh_m), la_i)), nv)

    # Pre-stage: `inv0` (0..M-1) & `invp` (M..2M-1) + desc[60..61] + zero desc[70..71]
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(2 * M))}, label %rf0_go, label %rf0_s\nrf0_go:")
    is_p = ir.icmp("uge", tid, str(M))
    la0 = ir.iand(tid, m_mask)
    dv = ir.fsqrt(ir.fadd(ir.ld_s(ir.iadd(str(OFF_MOM), tid)), f32_lit(0.25)))
    ir.st_s(ir.iadd(str(OFF_CACHE), tid), ir.fdiv(f32_lit(1.0), dv))
    _st_d_dyn(la0, ir.sel(is_p, "61", "60", "i32"), dv)
    ir.st_s(ir.iadd(str(OFF_BUFA + 70 * M), tid), zero)
    ir.emit("  br label %rf0_s\nrf0_s:")
    ir.syncthreads()

    # Stage 1: Group A [0..5M), B [96..96+4M), C [160..160+8M), D [288..288+4M)
    g_a, g_b, g_c, g_te = 5 * M, 4 * M, 8 * M, 4 * M
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_a))}, label %rf1_a, label %rf1_bc\nrf1_a:")
    m_a = ir.ilshr(tid, sh_m)
    la_a = ir.iand(tid, m_mask)
    invp_a = ir.ld_s(c_idx(la_a, 1))
    m_base_a = ir.iadd(str(OFF_MOM + 22 * M), ir.iadd(ir.ishl(m_a, str(int(sh_m) + 2)), la_a))
    xm2_a = [ir.fmul(ir.ld_s(m_base_a if r == 0 else ir.iadd(m_base_a, str(r * M))), invp_a) for r in range(4)]
    a2_a = _align4_s(ir, xm2_a, OFF_WA2)
    wp0_a = [ir.ld_s_const(OFF_WP2 + r * 2) for r in range(4)]
    wp1_a = [ir.ld_s_const(OFF_WP2 + r * 2 + 1) for r in range(4)]
    ir.st_s(c_idx(la_a, ir.iadd("2", m_a)), ir.dot4(a2_a, wp0_a))
    ir.st_s(c_idx(la_a, ir.iadd("7", m_a)), ir.dot4(a2_a, wp1_a))
    m4_a = ir.ishl(m_a, "2")
    for r in range(4):
        ir.st_s(c_idx(la_a, ir.iadd(str(24 + r), m4_a)), xm2_a[r])
        ir.st_s(c_idx(la_a, ir.iadd(str(44 + r), m4_a)), a2_a[r])
    ir.emit("  br label %rf1_s\nrf1_bc:")

    b_st, b_en = 96, 96 + g_b
    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, str(b_st)), ir.icmp('ult', tid, str(b_en)), 'i1')}, label %rf1_b, label %rf1_cd\nrf1_b:")
    tb = ir.isub(tid, str(b_st))
    ci_b = ir.ilshr(tb, sh_m)
    la_b = ir.iand(tb, m_mask)
    invp_b = ir.ld_s(c_idx(la_b, 1))
    w1_col = [ir.ld_s(ir.iadd(str(OFF_WA1 + r * 4), ci_b)) for r in range(4)]
    for m_i in range(3):
        mb_i = ir.iadd(str(OFF_MOM + (10 + m_i * 4) * M), la_b)
        v_a1 = ir.dot4([ir.fmul(ir.ld_s(mb_i if r == 0 else ir.iadd(mb_i, str(r * M))), invp_b) for r in range(4)], w1_col)
        ir.st_s(c_idx(la_b, ir.iadd(str(12 + m_i * 4), ci_b)), v_a1)
    ir.emit("  br label %rf1_s\nrf1_cd:")

    c_st, c_en = 160, 160 + g_c
    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, str(c_st)), ir.icmp('ult', tid, str(c_en)), 'i1')}, label %rf1_c, label %rf1_d_c\nrf1_c:")
    tc = ir.isub(tid, str(c_st))
    ch_c = ir.ilshr(tc, sh_m)
    la_c = ir.iand(tc, m_mask)
    _st_d_dyn(la_c, ch_c, ir.fmul(ir.ld_s(ir.iadd(str(OFF_MOM + 2 * M), tc)), ir.ld_s(c_idx(la_c, 0))))
    ir.emit("  br label %rf1_s\nrf1_d_c:")

    d_st, d_en = 288, 288 + g_te
    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, str(d_st)), ir.icmp('ult', tid, str(d_en)), 'i1')}, label %rf1_te, label %rf1_s\nrf1_te:")
    td = ir.isub(tid, str(d_st))
    ch_t = ir.ilshr(td, sh_m)
    la_d = ir.iand(td, m_mask)
    lt_d = ir.bitcast(ir.ld_s(ir.iadd(str(OFF_LT), la_d)), "float", "i32")
    te_b = ir.ishl(lt_d, "3")
    _st_d_dyn(la_d, ir.iadd("62", ch_t), ir.ld_s(ir.iadd(str(OFF_TE), ir.iadd(te_b, ch_t))))
    _st_d_dyn(la_d, ir.iadd("66", ch_t), ir.ld_s(ir.iadd(str(OFF_TE + 4), ir.iadd(te_b, ch_t))))
    ir.emit("  br label %rf1_s\nrf1_s:")
    ir.syncthreads()

    # Stage 2: parallel 10-pair g1/g2 [0..10M), b222_T [160..160+4M), Q/b112 [224..224+8M)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(10 * M))}, label %rf2_g, label %rf2_bt\nrf2_g:")
    pk = ir.ilshr(tid, sh_m)
    la_g = ir.iand(tid, m_mask)
    i0_g = ir.sel(ir.icmp("ult", pk, "4"), "0", ir.sel(ir.icmp("ult", pk, "7"), "1", ir.sel(ir.icmp("ult", pk, "9"), "2", "3", "i32"), "i32"), "i32")
    j0_g = ir.sel(ir.icmp("ult", pk, "4"), pk, ir.sel(ir.icmp("ult", pk, "7"), ir.isub(pk, "3"), ir.sel(ir.icmp("eq", pk, "7"), "2", "3", "i32"), "i32"), "i32")
    sc_g = ir.sel(ir.icmp("eq", i0_g, j0_g), f32_lit(1.0), f32_lit(S2))
    g1_v = zero
    for m_i in range(3):
        g1_v = ir.fma(ir.ld_s(c_idx(la_g, ir.iadd(str(12 + m_i * 4), i0_g))), ir.ld_s(c_idx(la_g, ir.iadd(str(12 + m_i * 4), j0_g))), g1_v)
    _st_d_dyn(la_g, ir.iadd("8", pk), ir.fmul(sc_g, g1_v))
    g2_v = zero
    for m_i in range(5):
        g2_v = ir.fma(ir.ld_s(c_idx(la_g, ir.iadd(str(44 + m_i * 4), i0_g))), ir.ld_s(c_idx(la_g, ir.iadd(str(44 + m_i * 4), j0_g))), g2_v)
    _st_d_dyn(la_g, ir.iadd("18", pk), ir.fmul(sc_g, g2_v))
    ir.emit("  br label %rf2_s\nrf2_bt:")

    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, '160'), ir.icmp('ult', tid, str(160 + 4 * M)), 'i1')}, label %rf2_b2, label %rf2_q_c\nrf2_b2:")
    tb2 = ir.isub(tid, "160")
    ci_2 = ir.ilshr(tb2, sh_m)
    la_2 = ir.iand(tb2, m_mask)
    c0_2 = ir.icmp("eq", ci_2, "0")
    c1_2 = ir.icmp("eq", ci_2, "1")
    c2_2 = ir.icmp("eq", ci_2, "2")
    pv_s = [ir.ld_s(c_idx(la_2, 2 + m)) for m in range(5)]
    qv_s = [ir.ld_s(c_idx(la_2, 7 + m)) for m in range(5)]
    ub = [_sel4(c0_2, c1_2, c2_2, pv_s[m], pv_s[m], pv_s[m], qv_s[m]) for m in range(5)]
    vb = [_sel4(c0_2, c1_2, c2_2, pv_s[m], pv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    wb = [_sel4(c0_2, c1_2, c2_2, pv_s[m], qv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    _st_d_dyn(la_2, ir.iadd("48", ci_2), ir.fmul(_sel4(c0_2, c1_2, c2_2, f32_lit(1.0), f32_lit(S3), f32_lit(S3), f32_lit(1.0)), _b222_T_ir(ir, ub, vb, wb)))
    ir.emit("  br label %rf2_s\nrf2_q_c:")

    q_sh = str(int(sh_m) + 2)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, '224'), ir.icmp('ult', tid, str(224 + 8 * M)), 'i1')}, label %rf2_q, label %rf2_s\nrf2_q:")
    tq = ir.isub(tid, "224")
    bi = ir.ilshr(tq, q_sh)
    t2 = ir.iand(tq, str(4 * M - 1))
    la2 = ir.ilshr(t2, "2")
    ci2 = ir.iand(t2, "3")
    gb2 = ir.iand(ir.iand(tq, "31"), "28")
    c0_q = ir.icmp("eq", ci2, "0")
    c1_q = ir.icmp("eq", ci2, "1")
    c2_q = ir.icmp("eq", ci2, "2")
    pb0 = ir.sel(ir.icmp("eq", bi, "0"), "2", "7", "i32")
    pv = [ir.ld_s(c_idx(la2, ir.iadd(pb0, str(k)))) for k in range(5)]
    Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4]))
    Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2])
    Q01 = ir.fmul(f32_lit(INV_S2), pv[0])
    Q12 = ir.fmul(f32_lit(INV_S2), pv[1])
    Q02 = ir.fmul(f32_lit(INV_S2), pv[3])
    ax = ir.ld_s(c_idx(la2, ir.iadd("12", ci2)))
    ay = ir.ld_s(c_idx(la2, ir.iadd("16", ci2)))
    az = ir.ld_s(c_idx(la2, ir.iadd("20", ci2)))
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az)
    qy = ir.dot3(Q01, Q11, Q12, ax, ay, az)
    qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    _st_d_dyn(la2, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci2), ir.dot3(qx, qy, qz, qx, qy, qz))
    c0_v = ir.dot3(ir.ld_s(c_idx(la2, 12)), ir.ld_s(c_idx(la2, 16)), ir.ld_s(c_idx(la2, 20)), qx, qy, qz)
    _st_d_dyn(la2, ir.iadd(ir.iadd("28", bi), ir.ishl(ci2, "1")), ir.fmul(ir.sel(c0_q, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2)), c0_v))
    q1x = _sel4(c0_q, c1_q, c2_q, _bcast4(gb2, qx, 1), _bcast4(gb2, qx, 2), _bcast4(gb2, qx, 3), _bcast4(gb2, qx, 2))
    q1y = _sel4(c0_q, c1_q, c2_q, _bcast4(gb2, qy, 1), _bcast4(gb2, qy, 2), _bcast4(gb2, qy, 3), _bcast4(gb2, qy, 2))
    q1z = _sel4(c0_q, c1_q, c2_q, _bcast4(gb2, qz, 1), _bcast4(gb2, qz, 2), _bcast4(gb2, qz, 3), _bcast4(gb2, qz, 2))
    a1i_idx = ir.sel(ir.icmp("ult", ci2, "3"), "1", "2", "i32")
    c1_v = ir.dot3(ir.ld_s(c_idx(la2, ir.iadd("12", a1i_idx))), ir.ld_s(c_idx(la2, ir.iadd("16", a1i_idx))), ir.ld_s(c_idx(la2, ir.iadd("20", a1i_idx))), q1x, q1y, q1z)
    _st_d_dyn(la2, ir.iadd(ir.iadd("36", bi), ir.ishl(ci2, "1")), ir.fmul(_sel4(c0_q, c1_q, c2_q, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5)), c1_v))
    a2i_idx = ir.sel(c0_q, "2", "3", "i32")
    c2_v = ir.dot3(ir.ld_s(c_idx(la2, ir.iadd("12", a2i_idx))), ir.ld_s(c_idx(la2, ir.iadd("16", a2i_idx))), ir.ld_s(c_idx(la2, ir.iadd("20", a2i_idx))), _bcast4(gb2, qx, 3), _bcast4(gb2, qy, 3), _bcast4(gb2, qz, 3))
    ir.emit(f"  br i1 {ir.icmp('ult', ci2, '2')}, label %rf2_c2s, label %rf2_s\nrf2_c2s:")
    _st_d_dyn(la2, ir.iadd(ir.iadd("44", bi), ir.ishl(ci2, "1")), ir.fmul(ir.sel(c0_q, f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5)), c2_v))
    ir.emit("  br label %rf2_s\nrf2_s:")
    ir.syncthreads()


def emit_roba_v8_soa_sram(
    ir: MtgpuIR, tid_r: str, base_n: str, M: int,
    OFF_WA1: int, OFF_WA2: int, OFF_WP2: int, OFF_ISTD: int,
    OFF_BUFA: int, OFF_CACHE: int, OFF_SCR: int, OFF_DMST: int, OFF_MOM: int,
):
    """ZERO-BANK-CONFLICT SoA `ROBA` reading `moments[42, M]` from SMEM + coalesced `st_g2` flush (`M in {4, 8, 16}`, `384t`)."""
    assert M in (4, 8, 16)
    sh_m = {4: "2", 8: "3", 16: "4"}[M]
    m_mask = str(M - 1)
    g_sz = max(32, 4 * M)
    zero = f32_lit(0.0)

    def c_idx(la_i, slot):
        if isinstance(slot, int):
            return ir.iadd(str(OFF_CACHE + slot * M), la_i)
        return ir.iadd(str(OFF_CACHE), ir.iadd(ir.ishl(slot, sh_m), la_i))

    def s_idx(la_i, slot):
        if isinstance(slot, int):
            return ir.iadd(str(OFF_SCR + slot * M), la_i)
        return ir.iadd(str(OFF_SCR), ir.iadd(ir.ishl(slot, sh_m), la_i))

    def dm_idx(la_i, slot):
        if isinstance(slot, int):
            return ir.iadd(str(OFF_DMST + slot * M), la_i)
        return ir.iadd(str(OFF_DMST), ir.iadd(ir.ishl(slot, sh_m), la_i))

    def _ld_msv(la_i, ch_i):
        return ir.ld_s(ir.iadd(str(OFF_MOM), ir.iadd(ir.ishl(ch_i, sh_m), la_i)))

    def _ld_dd(la_i, col):
        return ir.fmul(ir.ld_s(ir.iadd(str(OFF_BUFA + col * M), la_i)), ir.ld_s_const(OFF_ISTD + col))

    def _ld_ddd(la_i, col_i):
        return ir.fmul(ir.ld_s(ir.iadd(str(OFF_BUFA), ir.iadd(ir.ishl(col_i, sh_m), la_i))), ir.ld_s(ir.iadd(str(OFF_ISTD), col_i)))

    def _sel4(c0, c1, c2, v0, v1, v2, v3):
        return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))

    def _sel4_i(c0, c1, c2, v0, v1, v2, v3):
        return ir.sel(c0, str(v0), ir.sel(c1, str(v1), ir.sel(c2, str(v2), str(v3), "i32"), "i32"), "i32")

    def _q_to_p(M00, M11, M22, M01, M12, M02):
        return [
            ir.fmul(M01, f32_lit(INV_S2)),
            ir.fmul(M12, f32_lit(INV_S2)),
            ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
            ir.fmul(M02, f32_lit(INV_S2)),
            ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2)),
        ]

    def st_g2(ptr, idx64, v0, v1):
        t0 = ir.tmp("g2a")
        t1 = ir.tmp("g2b")
        gp = ir.tmp("gp2")
        ir.emit(f"  {t0} = insertelement <2 x float> undef, float {v0}, i32 0\n  {t1} = insertelement <2 x float> {t0}, float {v1}, i32 1")
        ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n  store <2 x float> {t1}, ptr addrspace(1) {gp}, align 8")

    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    g2_cols = ((18, 19, 20, 21), (19, 22, 23, 24), (20, 23, 25, 26), (21, 24, 26, 27))

    # Stage 1
    ir.emit(f"  br i1 {ir.icmp('ult', tid_r, str(g_sz))}, label %rbp_g0, label %rbp_c1\nrbp_g0:")
    in_m0 = ir.icmp("ult", tid_r, str(4 * M))
    la0 = ir.sel(in_m0, ir.ilshr(tid_r, "2"), "0", "i32")
    ci0 = ir.iand(tid_r, "3")
    c0_0 = ir.icmp("eq", ci0, "0")
    c1_0 = ir.icmp("eq", ci0, "1")
    c2_0 = ir.icmp("eq", ci0, "2")
    inv0 = ir.ld_s(c_idx(la0, 0))
    s0_a = _ld_msv(la0, ir.iadd("2", ci0))
    dx0_a = _ld_ddd(la0, ci0)
    s0_b = _ld_msv(la0, ir.iadd("6", ci0))
    dx0_b = _ld_ddd(la0, ir.iadd("4", ci0))
    d0_sum = ir.shfl_sum4(ir.fmul(ir.fneg(ir.fma(dx0_b, s0_b, ir.fmul(dx0_a, s0_a))), ir.fmul(inv0, inv0)))
    dm0_v = ir.fmul(ir.fadd(_ld_dd(la0, 60), d0_sum), ir.fmul(f32_lit(0.5), inv0))
    ir.emit(f"  br i1 {ir.iand(in_m0, c0_0, 'i1')}, label %rbp_dm0, label %rbp_dm0e\nrbp_dm0:")
    ir.st_s(dm_idx(la0, 0), dm0_v)
    ir.st_s(dm_idx(la0, 2), zero)
    ir.st_s(dm_idx(la0, 3), zero)
    for zc in range(44, 48):
        ir.st_s(dm_idx(la0, zc), zero)
    ir.emit("  br label %rbp_dm0e\nrbp_dm0e:")
    ir.emit(f"  br i1 {in_m0}, label %rbp_s0w, label %rbp_s1\nrbp_s0w:")
    ir.st_s(dm_idx(la0, ir.iadd("4", ci0)), ir.fmul(dx0_a, inv0))
    ir.st_s(dm_idx(la0, ir.iadd("8", ci0)), ir.fmul(dx0_b, inv0))
    d1_0 = zero
    d1_1 = zero
    d1_2 = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = _sel4_i(c0_0, c1_0, c2_0, 8 + kt[0], 8 + kt[1], 8 + kt[2], 8 + kt[3])
        sc = _sel4(
            c0_0, c1_0, c2_0,
            f32_lit(2.0) if col == 0 else f32_lit(S2),
            f32_lit(2.0) if col == 1 else f32_lit(S2),
            f32_lit(2.0) if col == 2 else f32_lit(S2),
            f32_lit(2.0) if col == 3 else f32_lit(S2),
        )
        sv = ir.fmul(sc, _ld_ddd(la0, cidx))
        d1_0 = ir.fmul(sv, ir.ld_s(c_idx(la0, 12 + col))) if col == 0 else ir.fma(sv, ir.ld_s(c_idx(la0, 12 + col)), d1_0)
        d1_1 = ir.fmul(sv, ir.ld_s(c_idx(la0, 16 + col))) if col == 0 else ir.fma(sv, ir.ld_s(c_idx(la0, 16 + col)), d1_1)
        d1_2 = ir.fmul(sv, ir.ld_s(c_idx(la0, 20 + col))) if col == 0 else ir.fma(sv, ir.ld_s(c_idx(la0, 20 + col)), d1_2)
    ir.st_s(s_idx(la0, ir.iadd("24", ci0)), d1_0)
    ir.st_s(s_idx(la0, ir.iadd("28", ci0)), d1_1)
    ir.st_s(s_idx(la0, ir.iadd("32", ci0)), d1_2)
    ir.emit("  br label %rbp_s1\nrbp_c1:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid_r, str(3 * g_sz))}, label %rbp_g12, label %rbp_c3\nrbp_g12:")
    is_b0 = ir.icmp("ult", tid_r, str(2 * g_sz))
    bi = ir.sel(is_b0, "0", "1", "i32")
    t12 = ir.isub(tid_r, ir.sel(is_b0, str(g_sz), str(2 * g_sz), "i32"))
    in_m12 = ir.icmp("ult", t12, str(4 * M))
    la12 = ir.sel(in_m12, ir.ilshr(t12, "2"), "0", "i32")
    ci12 = ir.iand(t12, "3")
    c0_12 = ir.icmp("eq", ci12, "0")
    c1_12 = ir.icmp("eq", ci12, "1")
    c2_12 = ir.icmp("eq", ci12, "2")
    cx = zero
    cy = zero
    cz = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = ir.iadd(bi, _sel4_i(c0_12, c1_12, c2_12, 28 + kt[0] * 2, 28 + kt[1] * 2, 28 + kt[2] * 2, 28 + kt[3] * 2))
        sc = _sel4(
            c0_12, c1_12, c2_12,
            f32_lit(2.0 * INV_NEG_S5) if col == 0 else f32_lit(INV_NEG_S5_S2),
            f32_lit(2.0 * INV_NEG_S5) if col == 1 else f32_lit(INV_NEG_S5_S2),
            f32_lit(2.0 * INV_NEG_S5) if col == 2 else f32_lit(INV_NEG_S5_S2),
            f32_lit(2.0 * INV_NEG_S5) if col == 3 else f32_lit(INV_NEG_S5_S2),
        )
        cmv = ir.fmul(sc, _ld_ddd(la12, cidx))
        cx = ir.fmul(cmv, ir.ld_s(c_idx(la12, 12 + col))) if col == 0 else ir.fma(cmv, ir.ld_s(c_idx(la12, 12 + col)), cx)
        cy = ir.fmul(cmv, ir.ld_s(c_idx(la12, 16 + col))) if col == 0 else ir.fma(cmv, ir.ld_s(c_idx(la12, 16 + col)), cy)
        cz = ir.fmul(cmv, ir.ld_s(c_idx(la12, 20 + col))) if col == 0 else ir.fma(cmv, ir.ld_s(c_idx(la12, 20 + col)), cz)
    pb0 = ir.sel(is_b0, "2", "7", "i32")
    pv2 = ir.ld_s(c_idx(la12, ir.iadd(pb0, "2")))
    pv4 = ir.ld_s(c_idx(la12, ir.iadd(pb0, "4")))
    Q00 = ir.fma(f32_lit(-INV_S6), pv2, ir.fmul(f32_lit(INV_S2), pv4))
    Q11 = ir.fma(f32_lit(-INV_S6), pv2, ir.fmul(f32_lit(-INV_S2), pv4))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv2)
    Q01 = ir.fmul(f32_lit(INV_S2), ir.ld_s(c_idx(la12, pb0)))
    Q12 = ir.fmul(f32_lit(INV_S2), ir.ld_s(c_idx(la12, ir.iadd(pb0, "1"))))
    Q02 = ir.fmul(f32_lit(INV_S2), ir.ld_s(c_idx(la12, ir.iadd(pb0, "3"))))
    ax = ir.ld_s(c_idx(la12, ir.iadd("12", ci12)))
    ay = ir.ld_s(c_idx(la12, ir.iadd("16", ci12)))
    az = ir.ld_s(c_idx(la12, ir.iadd("20", ci12)))
    dqc = ir.fmul(f32_lit(2.0), _ld_ddd(la12, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci12)))
    dqx = ir.fmul(dqc, ir.dot3(Q00, Q01, Q02, ax, ay, az))
    dqy = ir.fmul(dqc, ir.dot3(Q01, Q11, Q12, ax, ay, az))
    dqz = ir.fmul(dqc, ir.dot3(Q02, Q12, Q22, ax, ay, az))
    tx = ir.fadd(dqx, cx)
    ty = ir.fadd(dqy, cy)
    tz = ir.fadd(dqz, cz)
    ir.emit(f"  br i1 {in_m12}, label %rbp_ada, label %rbp_adae\nrbp_ada:")
    da_off = ir.sel(is_b0, "36", "48", "i32")
    ir.st_s(s_idx(la12, ir.iadd(da_off, ci12)), ir.dot3(Q00, Q01, Q02, tx, ty, tz))
    ir.st_s(s_idx(la12, ir.iadd(ir.iadd(da_off, "4"), ci12)), ir.dot3(Q01, Q11, Q12, tx, ty, tz))
    ir.st_s(s_idx(la12, ir.iadd(ir.iadd(da_off, "8"), ci12)), ir.dot3(Q02, Q12, Q22, tx, ty, tz))
    ir.emit("  br label %rbp_adae\nrbp_adae:")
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
    ir.emit(f"  br i1 {ir.iand(in_m12, c0_12, 'i1')}, label %rbp_sp, label %rbp_s1\nrbp_sp:")
    dst_p = ir.sel(is_b0, "1", "6", "i32")
    for k in range(5):
        ir.st_s(s_idx(la12, ir.iadd(dst_p, str(k))), dp_b[k])
    ir.emit("  br label %rbp_s1\nrbp_c3:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid_r, str(4 * g_sz))}, label %rbp_g3, label %rbp_c4\nrbp_g3:")
    t3 = ir.isub(tid_r, str(3 * g_sz))
    in_m3 = ir.icmp("ult", t3, str(4 * M))
    la3 = ir.sel(in_m3, ir.ilshr(t3, "2"), "0", "i32")
    ki = ir.iand(t3, "3")
    is_k0 = ir.icmp("eq", ki, "0")
    is_k1 = ir.icmp("eq", ki, "1")
    u_off = ir.sel(ir.icmp("ult", ki, "2"), "2", "7", "i32")
    v_off = ir.sel(is_k0, "2", "7", "i32")
    u = [ir.ld_s(c_idx(la3, ir.iadd(u_off, str(k)))) for k in range(5)]
    v = [ir.ld_s(c_idx(la3, ir.iadd(v_off, str(k)))) for k in range(5)]
    cp_v = ir.sel(
        ir.icmp("ult", ki, "3"),
        ir.fmul(ir.sel(is_k0, f32_lit(3.0), ir.sel(is_k1, f32_lit(2.0 * S3), f32_lit(S3))), _ld_ddd(la3, ir.sel(is_k0, "48", ir.sel(is_k1, "49", "50", "i32"), "i32"))),
        zero,
    )
    cq_v = ir.sel(
        ir.icmp("ult", ki, "3"),
        ir.fmul(ir.sel(is_k0, f32_lit(S3), ir.sel(is_k1, f32_lit(2.0 * S3), f32_lit(3.0))), _ld_ddd(la3, ir.sel(is_k0, "49", ir.sel(is_k1, "50", "51", "i32"), "i32"))),
        zero,
    )
    ca, cb_c, cc, ncb, ncc = f32_lit(C_A), f32_lit(C_B), f32_lit(C_C), f32_lit(-C_B), f32_lit(-C_C)

    def _emit_b2_m(m_i, gv):
        dp_s = ir.shfl_sum4(ir.fmul(cp_v, gv))
        dq_s = ir.shfl_sum4(ir.fmul(cq_v, gv))
        lt = f"b2st_{m_i}"
        le = f"b2se_{m_i}"
        ir.emit(f"  br i1 {ir.iand(in_m3, is_k0, 'i1')}, label %{lt}, label %{le}\n{lt}:")
        ir.st_s(s_idx(la3, 11 + m_i), dp_s)
        ir.st_s(s_idx(la3, 16 + m_i), dq_s)
        ir.emit(f"  br label %{le}\n{le}:")

    _emit_b2_m(0, ir.fma(ncb, ir.fma(u[1], v[3], ir.fmul(u[3], v[1])), ir.fmul(ca, ir.fma(u[0], v[2], ir.fmul(u[2], v[0])))))
    _emit_b2_m(1, ir.fma(cb_c, ir.fsub(ir.fma(u[1], v[4], ir.fmul(u[4], v[1])), ir.fma(u[0], v[3], ir.fmul(u[3], v[0]))), ir.fmul(ncc, ir.fma(u[1], v[2], ir.fmul(u[2], v[1])))))
    _emit_b2_m(2, ir.fma(ncc, ir.fma(u[1], v[1], ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fsub(ir.fma(u[0], v[0], ir.fmul(u[4], v[4])), ir.fmul(u[2], v[2])))))
    _emit_b2_m(3, ir.fma(ncb, ir.fadd(ir.fma(u[3], v[4], ir.fmul(u[4], v[3])), ir.fma(u[0], v[1], ir.fmul(u[1], v[0]))), ir.fmul(ncc, ir.fma(u[2], v[3], ir.fmul(u[3], v[2])))))
    _emit_b2_m(4, ir.fma(cb_c, ir.fsub(ir.fmul(u[1], v[1]), ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fma(u[2], v[4], ir.fmul(u[4], v[2])))))
    ir.emit("  br label %rbp_s1\nrbp_c4:")

    t4 = ir.isub(tid_r, str(4 * g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', t4, str(5 * M))}, label %rbp_g4, label %rbp_s1\nrbp_g4:")
    la4 = ir.iand(t4, m_mask)
    m4 = ir.ilshr(t4, sh_m)
    m4_4 = ir.ishl(m4, "2")
    a2v = [ir.ld_s(c_idx(la4, ir.iadd(str(44 + r), m4_4))) for r in range(4)]
    for rk in range(4):
        ck = g2_cols[rk]
        ac = ir.fmul(a2v[0], ir.fmul(f32_lit(2.0 if rk == 0 else S2), _ld_dd(la4, ck[0])))
        for j in range(1, 4):
            ac = ir.fma(a2v[j], ir.fmul(f32_lit(2.0 if rk == j else S2), _ld_dd(la4, ck[j])), ac)
        ir.st_s(s_idx(la4, ir.iadd(str(64 + rk), m4_4)), ac)
    ir.emit("  br label %rbp_s1\nrbp_s1:")
    ir.syncthreads()

    # Stage 2
    ir.emit(f"  br i1 {ir.icmp('ult', tid_r, str(g_sz))}, label %rbp_p2a, label %rbp_p2bc\nrbp_p2a:")
    in_ma = ir.icmp("ult", tid_r, str(4 * M))
    la = ir.sel(in_ma, ir.ilshr(tid_r, "2"), "0", "i32")
    ci = ir.iand(tid_r, "3")
    invp = ir.ld_s(c_idx(la, 1))
    w1_row = [ir.ld_s(ir.iadd(str(OFF_WA1), ir.iadd(ir.ishl(ci, "2"), str(j)))) for j in range(4)]
    dp1 = zero
    for m in range(3):
        dx1_mc = ir.dot4(
            [ir.fadd(ir.fadd(ir.ld_s(s_idx(la, 24 + m * 4 + j)), ir.ld_s(s_idx(la, 36 + m * 4 + j))), ir.ld_s(s_idx(la, 48 + m * 4 + j))) for j in range(4)],
            w1_row,
        )
        dp1 = ir.fma(dx1_mc, ir.fmul(_ld_msv(la, ir.iadd(str(10 + m * 4), ci)), invp), dp1)
        lt = f"p2as_{m}"
        le = f"p2ae_{m}"
        ir.emit(f"  br i1 {in_ma}, label %{lt}, label %{le}\n{lt}:")
        ir.st_s(dm_idx(la, ir.iadd(str(12 + m * 4), ci)), ir.fmul(dx1_mc, invp))
        ir.emit(f"  br label %{le}\n{le}:")
    dp1_s = ir.shfl_sum4(dp1)
    ir.emit(f"  br i1 {ir.iand(in_ma, ir.icmp('eq', ci, '0'), 'i1')}, label %p2a_dp, label %rbp_s2\np2a_dp:")
    ir.st_s(s_idx(la, 84), dp1_s)
    ir.emit("  br label %rbp_s2\nrbp_p2bc:")

    tb = ir.isub(tid_r, str(g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', tb, str(5 * M))}, label %rbp_p2b, label %rbp_s2\nrbp_p2b:")
    mb = ir.ilshr(tb, sh_m)
    lab = ir.iand(tb, m_mask)
    mb4 = ir.ishl(mb, "2")
    invpb = ir.ld_s(c_idx(lab, 1))
    dpm = ir.fadd(ir.ld_s(s_idx(lab, ir.iadd("1", mb))), ir.ld_s(s_idx(lab, ir.iadd("11", mb))))
    dqm = ir.fadd(ir.ld_s(s_idx(lab, ir.iadd("6", mb))), ir.ld_s(s_idx(lab, ir.iadd("16", mb))))
    g2m = [ir.ld_s(s_idx(lab, ir.iadd(str(64 + k), mb4))) for k in range(4)]
    da2_m = [ir.fma(dqm, ir.ld_s_const(OFF_WP2 + k * 2 + 1), ir.fma(dpm, ir.ld_s_const(OFF_WP2 + k * 2), g2m[k])) for k in range(4)]
    dx2_m = _align4_T_s(ir, da2_m, OFF_WA2)
    ir.st_s(s_idx(lab, ir.iadd("85", mb)), ir.dot4(dx2_m, [ir.ld_s(c_idx(lab, ir.iadd(str(24 + k), mb4))) for k in range(4)]))
    for k in range(4):
        ir.st_s(dm_idx(lab, ir.iadd(str(24 + k), mb4)), ir.fmul(dx2_m[k], invpb))
    ir.emit("  br label %rbp_s2\nrbp_s2:")
    ir.syncthreads()

    # Coalesced linear `st_g2` flush of `24 * M` pairs
    rem_f = ir.imul(ir.isub("%N", base_n), "48")
    t2_out = ir.ishl(tid_r, "1")
    ok_fl = ir.iand(ir.icmp("ult", tid_r, str(24 * M)), ir.icmp("slt", t2_out, rem_f), "i1")
    ir.emit(f"  br i1 {ok_fl}, label %rbp_fl, label %rbp_done\nrbp_fl:")
    la_f = ir.ilshr(ir.imul(tid_r, "171"), "12")  # exact udiv 24 for 0..383
    c2_f = ir.isub(tid_r, ir.imul(la_f, "24"))
    ch_lo = ir.ishl(c2_f, "1")
    v_lo = ir.ld_s(dm_idx(la_f, ch_lo))
    v_hi_s = ir.ld_s(dm_idx(la_f, ir.iadd(ch_lo, "1")))
    ir.emit(f"  br i1 {ir.icmp('eq', c2_f, '0')}, label %rbp_dm1c, label %rbp_fl_st\nrbp_dm1c:")
    invpf = ir.ld_s(c_idx(la_f, 1))
    dp_tot = ir.ld_s(s_idx(la_f, 84))
    for k in range(5):
        dp_tot = ir.fadd(dp_tot, ir.ld_s(s_idx(la_f, 85 + k)))
    dm1_v = ir.fmul(ir.fma(ir.fneg(dp_tot), invpf, _ld_dd(la_f, 61)), ir.fmul(f32_lit(0.5), invpf))
    ir.emit("  br label %rbp_fl_st\nrbp_fl_st:")
    v_hi = ir.tmp("vhi")
    ir.emit(f"  {v_hi} = phi float [ {v_hi_s}, %rbp_fl ], [ {dm1_v}, %rbp_dm1c ]")
    g_out64 = ir.iadd(ir.imul(ir.sext64(base_n), "48", "i64"), ir.zext64(t2_out), "i64")
    st_g2("%dm_out", g_out64, v_lo, v_hi)
    ir.emit("  br label %rbp_done\nrbp_done:")


def emit_rfr_m16_v8_soa_ir(fn_name: str = "rfr_m16_v8_soa4", unroll: int = 4) -> tuple:
    """Zero-bank-conflict SoA 3-in-1 `ROF + 6-layer MLP + ROBA` (`M=16, 384t, 64r, 0B, 30,976 B`)."""
    M = 16
    n_threads = 384
    sh_m = "4"
    stride_buf = 96 * M
    OFF_BUFA = 0
    OFF_BUFB = stride_buf
    OFF_BUF2 = 2 * stride_buf
    OFF_CACHE = 4 * stride_buf
    OFF_C = OFF_CACHE + 64 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    OFF_LTYPE = OFF_C + 240
    OFF_MOM_SAVE = OFF_C + 256
    OFF_MOM_TMP = OFF_BUFB
    smem_bytes = (OFF_MOM_SAVE + 20 * M) * 4  # 30,976 B

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    zero = f32_lit(0.0)
    tid = ir.tid_x()
    tid64 = ir.zext64(tid)
    base_n = ir.ishl(ir.ctaid_x(), sh_m)
    n64 = ir.sext64("%N")

    def c_idx(la_i, slot):
        if isinstance(slot, int):
            return ir.iadd(str(OFF_CACHE + slot * M), la_i)
        return ir.iadd(str(OFF_CACHE), ir.iadd(ir.ishl(slot, sh_m), la_i))

    def s_idx(la_i, slot):
        if isinstance(slot, int):
            return ir.iadd(str(OFF_BUFB + slot * M), la_i)
        return ir.iadd(str(OFF_BUFB), ir.iadd(ir.ishl(slot, sh_m), la_i))

    def st_s_i32(i, v):
        p = ir.tmp("si32p")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  store i32 {v}, ptr addrspace(3) {p}, align 4")

    def ld_s_i32(i):
        p = ir.tmp("li32p")
        v = ir.tmp("li32v")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4")
        return v

    def st_g2(ptr, idx64, v0, v1):
        t0 = ir.tmp("g2a")
        t1 = ir.tmp("g2b")
        gp = ir.tmp("gp2")
        ir.emit(f"  {t0} = insertelement <2 x float> undef, float {v0}, i32 0\n  {t1} = insertelement <2 x float> {t0}, float {v1}, i32 1")
        ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n  store <2 x float> {t1}, ptr addrspace(1) {gp}, align 8")

    def _sel4(c0, c1, c2, v0, v1, v2, v3):
        return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))

    def _sel4_i(c0, c1, c2, v0, v1, v2, v3):
        return ir.sel(c0, str(v0), ir.sel(c1, str(v1), ir.sel(c2, str(v2), str(v3), "i32"), "i32"), "i32")

    def _bcast4(gb, val, k):
        return ir.shfl_idx_f32(val, gb if k == 0 else ir.iadd(gb, str(k)))

    def _st_d_dyn(la_i, col_i, val):
        nv = ir.fmul(ir.fsub(val, ir.ld_s(ir.iadd(str(OFF_MEAN), col_i))), ir.ld_s(ir.iadd(str(OFF_ISTD), col_i)))
        ir.st_s(ir.iadd(str(OFF_BUFA), ir.iadd(ir.ishl(col_i, sh_m), la_i)), nv)

    # STAGE 0: Coalesced preload of `moments[0..41, 16]` + constants + `OFF_MOM_SAVE[2..21, 16]`
    la_p = ir.iand(tid, "15")
    ch_p = ir.ilshr(tid, "4")
    at_p = ir.iadd(base_n, la_p)
    at_ok = ir.icmp("slt", at_p, "%N")
    a64_p = ir.sext64(ir.sel(at_ok, at_p, "0", "i32"))
    m0_v = ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_p), n64, "i64"), a64_p, "i64"))
    ir.st_s(ir.iadd(str(OFF_MOM_TMP), tid), m0_v)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', ch_p, '2'), ir.icmp('ult', ch_p, '22'), 'i1')}, label %s0_sv, label %s0_c1\ns0_sv:")
    ir.st_s(ir.iadd(str(OFF_MOM_SAVE - 32), tid), m0_v)
    ir.emit("  br label %s0_c1\ns0_c1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '288')}, label %s0_m1, label %s0_hi\ns0_m1:")
    ir.st_s(ir.iadd(str(OFF_MOM_TMP + 384), tid), ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ir.iadd(ch_p, "24")), n64, "i64"), a64_p, "i64")))
    ir.emit("  br label %s0_consts\ns0_hi:")
    t_hi = ir.isub(tid, "288")
    t_hi64 = ir.zext64(t_hi)
    ir.emit(f"  br i1 {ir.icmp('ult', t_hi, '70')}, label %s0_ms, label %s0_lt_c\ns0_ms:")
    ir.st_s(ir.iadd(t_hi, str(OFF_MEAN)), ir.ld_g("%mean", t_hi64))
    ir.st_s(ir.iadd(t_hi, str(OFF_ISTD)), ir.ld_g("%inv_std", t_hi64))
    ir.emit("  br label %s0_consts\ns0_lt_c:")
    t_l = ir.isub(t_hi, "70")
    ir.emit(f"  br i1 {ir.icmp('ult', t_l, '16')}, label %s0_lt, label %s0_consts\ns0_lt:")
    at_lt = ir.iadd(base_n, t_l)
    st_s_i32(ir.iadd(str(OFF_LTYPE), t_l), ir.ld_g("%ltype", ir.sext64(ir.sel(ir.icmp("slt", at_lt, "%N"), at_lt, "0", "i32")), "i32", 4))
    ir.emit("  br label %s0_consts\ns0_consts:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '16')}, label %s0_w1, label %s0_w2c\ns0_w1:")
    w1v = ir.ld_g("%wa1", tid64)
    w1v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(w1v, f32_lit(1.0)), w1v)
    ir.st_s(ir.iadd(tid, str(OFF_WA1)), w1v)
    ir.st_s(c_idx(la_p, 0), ir.fdiv(f32_lit(1.0), ir.fsqrt(ir.fadd(m0_v, f32_lit(0.25)))))
    ir.st_s(ir.iadd(str(OFF_BUFA + 70 * M), la_p), zero)
    ir.emit("  br label %s0_sync\ns0_w2c:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %s0_w2, label %s0_wpc\ns0_w2:")
    t16 = ir.isub(tid, "16")
    w2v = ir.ld_g("%wa2", ir.zext64(t16))
    w2v = ir.sel(ir.icmp("eq", ir.ilshr(t16, "2"), ir.iand(t16, "3")), ir.fadd(w2v, f32_lit(1.0)), w2v)
    ir.st_s(ir.iadd(t16, str(OFF_WA2)), w2v)
    ir.st_s(c_idx(la_p, 1), ir.fdiv(f32_lit(1.0), ir.fsqrt(ir.fadd(m0_v, f32_lit(0.25)))))
    ir.st_s(ir.iadd(str(OFF_BUFA + 71 * M), la_p), zero)
    ir.emit("  br label %s0_sync\ns0_wpc:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '40')}, label %s0_wp, label %s0_tec\ns0_wp:")
    t32 = ir.isub(tid, "32")
    ir.st_s(ir.iadd(t32, str(OFF_WP2)), ir.ld_g("%wp2", ir.zext64(t32)))
    ir.emit("  br label %s0_sync\ns0_tec:")
    t64_c = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, '64'), ir.icmp('slt', t64_c, ir.ishl('%K', '3')), 'i1')}, label %s0_te, label %s0_sync\ns0_te:")
    ir.st_s(ir.iadd(t64_c, str(OFF_TE)), ir.ld_g("%te", ir.zext64(t64_c)))
    ir.emit("  br label %s0_sync\ns0_sync:")
    ir.syncthreads()

    # ROF STAGE 1
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '80')}, label %rf1_a, label %rf1_bc\nrf1_a:")
    m_a = ir.ilshr(tid, "4")
    la_a = ir.iand(tid, "15")
    invp_a = ir.ld_s(c_idx(la_a, 1))
    m_base_a = ir.iadd(str(OFF_MOM_TMP + 22 * M), ir.iadd(ir.ishl(m_a, "6"), la_a))
    xm2_a = [ir.fmul(ir.ld_s(m_base_a if r == 0 else ir.iadd(m_base_a, str(r * M))), invp_a) for r in range(4)]
    a2_a = _align4_s(ir, xm2_a, OFF_WA2)
    wp0_a = [ir.ld_s_const(OFF_WP2 + r * 2) for r in range(4)]
    wp1_a = [ir.ld_s_const(OFF_WP2 + r * 2 + 1) for r in range(4)]
    ir.st_s(c_idx(la_a, ir.iadd("2", m_a)), ir.dot4(a2_a, wp0_a))
    ir.st_s(c_idx(la_a, ir.iadd("7", m_a)), ir.dot4(a2_a, wp1_a))
    m4_a = ir.ishl(m_a, "2")
    for r in range(4):
        ir.st_s(c_idx(la_a, ir.iadd(str(24 + r), m4_a)), xm2_a[r])
        ir.st_s(c_idx(la_a, ir.iadd(str(44 + r), m4_a)), a2_a[r])
    ir.emit("  br label %rf1_s\nrf1_bc:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '160')}, label %rf1_b_chk, label %rf1_cd\nrf1_b_chk:")
    ir.emit(f"  br i1 {ir.icmp('uge', tid, '96')}, label %rf1_b, label %rf1_s\nrf1_b:")
    tb = ir.isub(tid, "96")
    ci_b = ir.ilshr(tb, "4")
    la_b = ir.iand(tb, "15")
    invp_b = ir.ld_s(c_idx(la_b, 1))
    w1_col = [ir.ld_s(ir.iadd(str(OFF_WA1 + r * 4), ci_b)) for r in range(4)]
    for m_i in range(3):
        mb_i = ir.iadd(str(OFF_MOM_TMP + (10 + m_i * 4) * M), la_b)
        v_a1 = ir.dot4([ir.fmul(ir.ld_s(mb_i if r == 0 else ir.iadd(mb_i, str(r * M))), invp_b) for r in range(4)], w1_col)
        ir.st_s(c_idx(la_b, ir.iadd(str(12 + m_i * 4), ci_b)), v_a1)
    ir.emit("  br label %rf1_s\nrf1_cd:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '288')}, label %rf1_c, label %rf1_d\nrf1_c:")
    tc = ir.isub(tid, "160")
    ch_c = ir.ilshr(tc, "4")
    la_c = ir.iand(tc, "15")
    _st_d_dyn(la_c, ch_c, ir.fmul(ir.ld_s(ir.iadd(str(OFF_MOM_TMP + 2 * M), tc)), ir.ld_s(c_idx(la_c, 0))))
    ir.emit("  br label %rf1_s\nrf1_d:")
    td_i = ir.isub(tid, "288")
    la_d = ir.iand(td_i, "15")
    ir.emit(f"  br i1 {ir.icmp('ult', td_i, '32')}, label %rf1_d0, label %rf1_te\nrf1_d0:")
    _st_d_dyn(la_d, ir.sel(ir.icmp("uge", td_i, "16"), "61", "60", "i32"), ir.fsqrt(ir.fadd(ir.ld_s(ir.iadd(str(OFF_MOM_TMP), td_i)), f32_lit(0.25))))
    ir.emit("  br label %rf1_s\nrf1_te:")
    tte = ir.isub(td_i, "32")
    ch_t = ir.ilshr(tte, "4")
    te_b = ir.ishl(ld_s_i32(ir.iadd(str(OFF_LTYPE), la_d)), "3")
    _st_d_dyn(la_d, ir.iadd("62", ch_t), ir.ld_s(ir.iadd(str(OFF_TE), ir.iadd(te_b, ch_t))))
    _st_d_dyn(la_d, ir.iadd("66", ch_t), ir.ld_s(ir.iadd(str(OFF_TE + 4), ir.iadd(te_b, ch_t))))
    ir.emit("  br label %rf1_s\nrf1_s:")
    ir.syncthreads()

    # ROF STAGE 2
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '160')}, label %rf2_g, label %rf2_bt\nrf2_g:")
    pk = ir.ilshr(tid, "4")
    la_g = ir.iand(tid, "15")
    i0_g = ir.sel(ir.icmp("ult", pk, "4"), "0", ir.sel(ir.icmp("ult", pk, "7"), "1", ir.sel(ir.icmp("ult", pk, "9"), "2", "3", "i32"), "i32"), "i32")
    j0_g = ir.sel(ir.icmp("ult", pk, "4"), pk, ir.sel(ir.icmp("ult", pk, "7"), ir.isub(pk, "3"), ir.sel(ir.icmp("eq", pk, "7"), "2", "3", "i32"), "i32"), "i32")
    sc_g = ir.sel(ir.icmp("eq", i0_g, j0_g), f32_lit(1.0), f32_lit(S2))
    g1_v = zero
    for m_i in range(3):
        g1_v = ir.fma(ir.ld_s(c_idx(la_g, ir.iadd(str(12 + m_i * 4), i0_g))), ir.ld_s(c_idx(la_g, ir.iadd(str(12 + m_i * 4), j0_g))), g1_v)
    _st_d_dyn(la_g, ir.iadd("8", pk), ir.fmul(sc_g, g1_v))
    g2_v = zero
    for m_i in range(5):
        g2_v = ir.fma(ir.ld_s(c_idx(la_g, ir.iadd(str(44 + m_i * 4), i0_g))), ir.ld_s(c_idx(la_g, ir.iadd(str(44 + m_i * 4), j0_g))), g2_v)
    _st_d_dyn(la_g, ir.iadd("18", pk), ir.fmul(sc_g, g2_v))
    ir.emit("  br label %rf2_s\nrf2_bt:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '224')}, label %rf2_b2, label %rf2_q_c\nrf2_b2:")
    tb2 = ir.isub(tid, "160")
    ci_2 = ir.ilshr(tb2, "4")
    la_2 = ir.iand(tb2, "15")
    c0_2 = ir.icmp("eq", ci_2, "0")
    c1_2 = ir.icmp("eq", ci_2, "1")
    c2_2 = ir.icmp("eq", ci_2, "2")
    pv_s = [ir.ld_s(c_idx(la_2, 2 + m)) for m in range(5)]
    qv_s = [ir.ld_s(c_idx(la_2, 7 + m)) for m in range(5)]
    ub = [_sel4(c0_2, c1_2, c2_2, pv_s[m], pv_s[m], pv_s[m], qv_s[m]) for m in range(5)]
    vb = [_sel4(c0_2, c1_2, c2_2, pv_s[m], pv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    wb = [_sel4(c0_2, c1_2, c2_2, pv_s[m], qv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    _st_d_dyn(la_2, ir.iadd("48", ci_2), ir.fmul(_sel4(c0_2, c1_2, c2_2, f32_lit(1.0), f32_lit(S3), f32_lit(S3), f32_lit(1.0)), _b222_T_ir(ir, ub, vb, wb)))
    ir.emit("  br label %rf2_s\nrf2_q_c:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '352')}, label %rf2_q, label %rf2_s\nrf2_q:")
    tq = ir.isub(tid, "224")
    bi = ir.ilshr(tq, "6")
    t2 = ir.iand(tq, "63")
    la2 = ir.ilshr(t2, "2")
    ci2 = ir.iand(t2, "3")
    gb2 = ir.iand(t2, "28")
    c0_q = ir.icmp("eq", ci2, "0")
    c1_q = ir.icmp("eq", ci2, "1")
    c2_q = ir.icmp("eq", ci2, "2")
    pb0 = ir.sel(ir.icmp("eq", bi, "0"), "2", "7", "i32")
    pv = [ir.ld_s(c_idx(la2, ir.iadd(pb0, str(k)))) for k in range(5)]
    Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4]))
    Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2])
    Q01 = ir.fmul(f32_lit(INV_S2), pv[0])
    Q12 = ir.fmul(f32_lit(INV_S2), pv[1])
    Q02 = ir.fmul(f32_lit(INV_S2), pv[3])
    ax = ir.ld_s(c_idx(la2, ir.iadd("12", ci2)))
    ay = ir.ld_s(c_idx(la2, ir.iadd("16", ci2)))
    az = ir.ld_s(c_idx(la2, ir.iadd("20", ci2)))
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az)
    qy = ir.dot3(Q01, Q11, Q12, ax, ay, az)
    qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    _st_d_dyn(la2, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci2), ir.dot3(qx, qy, qz, qx, qy, qz))
    c0_v = ir.dot3(ir.ld_s(c_idx(la2, 12)), ir.ld_s(c_idx(la2, 16)), ir.ld_s(c_idx(la2, 20)), qx, qy, qz)
    _st_d_dyn(la2, ir.iadd(ir.iadd("28", bi), ir.ishl(ci2, "1")), ir.fmul(ir.sel(c0_q, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2)), c0_v))
    q1x = _sel4(c0_q, c1_q, c2_q, _bcast4(gb2, qx, 1), _bcast4(gb2, qx, 2), _bcast4(gb2, qx, 3), _bcast4(gb2, qx, 2))
    q1y = _sel4(c0_q, c1_q, c2_q, _bcast4(gb2, qy, 1), _bcast4(gb2, qy, 2), _bcast4(gb2, qy, 3), _bcast4(gb2, qy, 2))
    q1z = _sel4(c0_q, c1_q, c2_q, _bcast4(gb2, qz, 1), _bcast4(gb2, qz, 2), _bcast4(gb2, qz, 3), _bcast4(gb2, qz, 2))
    a1i_idx = ir.sel(ir.icmp("ult", ci2, "3"), "1", "2", "i32")
    c1_v = ir.dot3(ir.ld_s(c_idx(la2, ir.iadd("12", a1i_idx))), ir.ld_s(c_idx(la2, ir.iadd("16", a1i_idx))), ir.ld_s(c_idx(la2, ir.iadd("20", a1i_idx))), q1x, q1y, q1z)
    _st_d_dyn(la2, ir.iadd(ir.iadd("36", bi), ir.ishl(ci2, "1")), ir.fmul(_sel4(c0_q, c1_q, c2_q, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5)), c1_v))
    a2i_idx = ir.sel(c0_q, "2", "3", "i32")
    c2_v = ir.dot3(ir.ld_s(c_idx(la2, ir.iadd("12", a2i_idx))), ir.ld_s(c_idx(la2, ir.iadd("16", a2i_idx))), ir.ld_s(c_idx(la2, ir.iadd("20", a2i_idx))), _bcast4(gb2, qx, 3), _bcast4(gb2, qy, 3), _bcast4(gb2, qz, 3))
    ir.emit(f"  br i1 {ir.icmp('ult', ci2, '2')}, label %rf2_c2s, label %rf2_s\nrf2_c2s:")
    _st_d_dyn(la2, ir.iadd(ir.iadd("44", bi), ir.ishl(ci2, "1")), ir.fmul(ir.sel(c0_q, f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5)), c2_v))
    ir.emit("  br label %rf2_s\nrf2_s:")
    ir.syncthreads()

    # 6-LAYER MLP (ptr-induction + 1-ahead X/W prefetch)
    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "3")
        ks = ir.iand(ir.ilshr(t, "2"), "3")
        cg = ir.ilshr(t, "4")
        c0 = ir.ishl(cg, "2")
        m0 = ir.ishl(mg, "2")
        my_c = ir.iadd(c0, ks)
        return t, mg, ks, cg, m0, my_c, ir.iadd(ir.ishl(my_c, sh_m), m0)

    def st_my(buf, vals4, sync=True):
        _, _, _, _, _, _, my_off0 = _idx()
        bb = buf * stride_buf
        _st_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb)), *vals4)
        if sync:
            ir.syncthreads()

    def ld_my(buf):
        _, _, _, _, _, _, my_off0 = _idx()
        bb = buf * stride_buf
        return list(_ld_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb))))

    def ld_b(ptr):
        _, _, _, _, _, my_c, _ = _idx()
        return ir.ld_g(ptr, ir.zext64(my_c))

    def mm(tag, w_arg, K, src_buf):
        t, mg, ks, cg, m0, _, _ = _idx()
        w_id = ir.ilshr(t, "5")
        csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        sb = src_buf * stride_buf
        chunk = K // 4
        u_eff = min(unroll, chunk)
        while chunk % u_eff != 0:
            u_eff -= 1
        n_iters = chunk // u_eff
        wb0_i64 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0_i64}")
        xoff0 = ir.iadd(ir.ishl(ks, sh_m), m0)
        if sb != 0:
            xoff0 = ir.iadd(xoff0, str(sb))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp = f"%{tag}_it"
        itn = f"%{tag}_itn"
        wpp = f"%{tag}_wp"
        wpn = f"%{tag}_wpn"
        xop = f"%{tag}_xo"
        xon = f"%{tag}_xon"
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4):
                ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")

        def ld_wp(u_i):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 32}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return _extract4_v7(ir, v)

        cur = [list(r) for r in ap]
        wbuf = {0: ld_wp(0)}
        xbuf = {0: _ld_s4(ir, xop)}
        for u in range(u_eff):
            if u + 1 < u_eff:
                wbuf[u + 1] = ld_wp(u + 1)
                xbuf[u + 1] = _ld_s4(ir, ir.iadd(xop, str((u + 1) * 64)))
            wu = wbuf[u]
            xm = xbuf[u]
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an[j][m] if u == u_eff - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 32}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 64}\n  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x()
        ks2 = ir.iand(ir.ilshr(t2, "2"), "3")
        bit0 = ir.icmp("ne", ir.iand(ks2, "1"), "0")
        bit1 = ir.icmp("ne", ir.iand(ks2, "2"), "0")
        out = []
        for m in range(4):
            t0 = ir.fadd(ir.sel(bit1, an[2][m], an[0][m]), ir.shfl_xor_f32(ir.sel(bit1, an[0][m], an[2][m]), "8"))
            t1 = ir.fadd(ir.sel(bit1, an[3][m], an[1][m]), ir.shfl_xor_f32(ir.sel(bit1, an[1][m], an[3][m]), "8"))
            out.append(ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), "4")))
        return out

    z0 = mm("l0", "%w0", 72, 0)
    b0v = ld_b("%b0")
    h0, ds0 = zip(*[_silu_dsilu(ir, ir.fadd(v, b0v)) for v in z0])
    st_my(1, list(h0), False)
    st_my(2, list(ds0), True)
    z1 = mm("l1", "%w1", 96, 1)
    b1v = ld_b("%b1")
    h0r = ld_my(1)
    h1, ds1 = [], []
    for i in range(4):
        s, ds = _silu_dsilu(ir, ir.fadd(z1[i], b1v))
        h1.append(ir.fadd(h0r[i], s))
        ds1.append(ds)
    st_my(0, h1, False)
    st_my(3, ds1, True)
    z2 = mm("l2", "%w2", 96, 0)
    b2v = ld_b("%b2")
    w3v = ld_b("%w3")
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, ir.fadd(z2[i], b2v))[1]) for i in range(4)], True)
    t2 = mm("b2", "%w2T", 96, 1)
    w3v2 = ld_b("%w3")
    ds1r = ld_my(3)
    dh1 = [ir.fadd(w3v2, t2[i]) for i in range(4)]
    st_my(3, dh1, False)
    st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], True)
    t1 = mm("b1", "%w1T", 96, 0)
    dh1r = ld_my(3)
    ds0r = ld_my(2)
    st_my(1, [ir.fmul(ir.fadd(dh1r[i], t1[i]), ds0r[i]) for i in range(4)], True)
    dd = mm("b0", "%w0T", 96, 1)
    st_my(0, dd, True)

    # ZERO-BANK-CONFLICT SoA ROBA (reads `OFF_MOM_SAVE[2..21, 16]` -> ZERO global loads!)
    def _ld_msv(la_i, ch_i):
        return ir.ld_s(ir.iadd(str(OFF_MOM_SAVE), ir.iadd(ir.ishl(ir.isub(ch_i, "2"), sh_m), la_i)))

    def _ld_dd(la_i, col):
        return ir.fmul(ir.ld_s(ir.iadd(str(OFF_BUFA + col * M), la_i)), ir.ld_s_const(OFF_ISTD + col))

    def _ld_ddd(la_i, col_i):
        return ir.fmul(ir.ld_s(ir.iadd(str(OFF_BUFA), ir.iadd(ir.ishl(col_i, sh_m), la_i))), ir.ld_s(ir.iadd(str(OFF_ISTD), col_i)))

    def dm_idx(la_i, slot):
        if isinstance(slot, int):
            return ir.iadd(str(OFF_BUF2 + slot * M), la_i)
        return ir.iadd(str(OFF_BUF2), ir.iadd(ir.ishl(slot, sh_m), la_i))

    def _q_to_p(M00, M11, M22, M01, M12, M02):
        return [
            ir.fmul(M01, f32_lit(INV_S2)),
            ir.fmul(M12, f32_lit(INV_S2)),
            ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
            ir.fmul(M02, f32_lit(INV_S2)),
            ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2)),
        ]

    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    g2_cols = ((18, 19, 20, 21), (19, 22, 23, 24), (20, 23, 25, 26), (21, 24, 26, 27))
    tid_r = ir.tid_x()

    ir.emit(f"  br i1 {ir.icmp('ult', tid_r, '64')}, label %rbp_g0, label %rbp_c1\nrbp_g0:")
    la0 = ir.ilshr(tid_r, "2")
    ci0 = ir.iand(tid_r, "3")
    c0_0 = ir.icmp("eq", ci0, "0")
    c1_0 = ir.icmp("eq", ci0, "1")
    c2_0 = ir.icmp("eq", ci0, "2")
    inv0 = ir.ld_s(c_idx(la0, 0))
    s0_a = _ld_msv(la0, ir.iadd("2", ci0))
    dx0_a = _ld_ddd(la0, ci0)
    s0_b = _ld_msv(la0, ir.iadd("6", ci0))
    dx0_b = _ld_ddd(la0, ir.iadd("4", ci0))
    d0_sum = ir.shfl_sum4(ir.fmul(ir.fneg(ir.fma(dx0_b, s0_b, ir.fmul(dx0_a, s0_a))), ir.fmul(inv0, inv0)))
    dm0_v = ir.fmul(ir.fadd(_ld_dd(la0, 60), d0_sum), ir.fmul(f32_lit(0.5), inv0))
    ir.emit(f"  br i1 {c0_0}, label %rbp_dm0, label %rbp_dm0e\nrbp_dm0:")
    ir.st_s(dm_idx(la0, 0), dm0_v)
    ir.st_s(dm_idx(la0, 2), zero)
    ir.st_s(dm_idx(la0, 3), zero)
    for zc in range(44, 48):
        ir.st_s(dm_idx(la0, zc), zero)
    ir.emit("  br label %rbp_dm0e\nrbp_dm0e:")
    ir.st_s(dm_idx(la0, ir.iadd("4", ci0)), ir.fmul(dx0_a, inv0))
    ir.st_s(dm_idx(la0, ir.iadd("8", ci0)), ir.fmul(dx0_b, inv0))
    d1_0 = zero
    d1_1 = zero
    d1_2 = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = _sel4_i(c0_0, c1_0, c2_0, 8 + kt[0], 8 + kt[1], 8 + kt[2], 8 + kt[3])
        sc = _sel4(
            c0_0, c1_0, c2_0,
            f32_lit(2.0) if col == 0 else f32_lit(S2),
            f32_lit(2.0) if col == 1 else f32_lit(S2),
            f32_lit(2.0) if col == 2 else f32_lit(S2),
            f32_lit(2.0) if col == 3 else f32_lit(S2),
        )
        sv = ir.fmul(sc, _ld_ddd(la0, cidx))
        d1_0 = ir.fmul(sv, ir.ld_s(c_idx(la0, 12 + col))) if col == 0 else ir.fma(sv, ir.ld_s(c_idx(la0, 12 + col)), d1_0)
        d1_1 = ir.fmul(sv, ir.ld_s(c_idx(la0, 16 + col))) if col == 0 else ir.fma(sv, ir.ld_s(c_idx(la0, 16 + col)), d1_1)
        d1_2 = ir.fmul(sv, ir.ld_s(c_idx(la0, 20 + col))) if col == 0 else ir.fma(sv, ir.ld_s(c_idx(la0, 20 + col)), d1_2)
    ir.st_s(s_idx(la0, ir.iadd("24", ci0)), d1_0)
    ir.st_s(s_idx(la0, ir.iadd("28", ci0)), d1_1)
    ir.st_s(s_idx(la0, ir.iadd("32", ci0)), d1_2)
    ir.emit("  br label %rbp_s1\nrbp_c1:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid_r, '192')}, label %rbp_g12, label %rbp_c3\nrbp_g12:")
    is_b0 = ir.icmp("ult", tid_r, "128")
    bi = ir.sel(is_b0, "0", "1", "i32")
    t12 = ir.isub(tid_r, ir.sel(is_b0, "64", "128", "i32"))
    la12 = ir.ilshr(t12, "2")
    ci12 = ir.iand(t12, "3")
    c0_12 = ir.icmp("eq", ci12, "0")
    c1_12 = ir.icmp("eq", ci12, "1")
    c2_12 = ir.icmp("eq", ci12, "2")
    cx = zero
    cy = zero
    cz = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = ir.iadd(bi, _sel4_i(c0_12, c1_12, c2_12, 28 + kt[0] * 2, 28 + kt[1] * 2, 28 + kt[2] * 2, 28 + kt[3] * 2))
        sc = _sel4(
            c0_12, c1_12, c2_12,
            f32_lit(2.0 * INV_NEG_S5) if col == 0 else f32_lit(INV_NEG_S5_S2),
            f32_lit(2.0 * INV_NEG_S5) if col == 1 else f32_lit(INV_NEG_S5_S2),
            f32_lit(2.0 * INV_NEG_S5) if col == 2 else f32_lit(INV_NEG_S5_S2),
            f32_lit(2.0 * INV_NEG_S5) if col == 3 else f32_lit(INV_NEG_S5_S2),
        )
        cmv = ir.fmul(sc, _ld_ddd(la12, cidx))
        cx = ir.fmul(cmv, ir.ld_s(c_idx(la12, 12 + col))) if col == 0 else ir.fma(cmv, ir.ld_s(c_idx(la12, 12 + col)), cx)
        cy = ir.fmul(cmv, ir.ld_s(c_idx(la12, 16 + col))) if col == 0 else ir.fma(cmv, ir.ld_s(c_idx(la12, 16 + col)), cy)
        cz = ir.fmul(cmv, ir.ld_s(c_idx(la12, 20 + col))) if col == 0 else ir.fma(cmv, ir.ld_s(c_idx(la12, 20 + col)), cz)
    pb0 = ir.sel(is_b0, "2", "7", "i32")
    pv2 = ir.ld_s(c_idx(la12, ir.iadd(pb0, "2")))
    pv4 = ir.ld_s(c_idx(la12, ir.iadd(pb0, "4")))
    Q00 = ir.fma(f32_lit(-INV_S6), pv2, ir.fmul(f32_lit(INV_S2), pv4))
    Q11 = ir.fma(f32_lit(-INV_S6), pv2, ir.fmul(f32_lit(-INV_S2), pv4))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv2)
    Q01 = ir.fmul(f32_lit(INV_S2), ir.ld_s(c_idx(la12, pb0)))
    Q12 = ir.fmul(f32_lit(INV_S2), ir.ld_s(c_idx(la12, ir.iadd(pb0, "1"))))
    Q02 = ir.fmul(f32_lit(INV_S2), ir.ld_s(c_idx(la12, ir.iadd(pb0, "3"))))
    ax = ir.ld_s(c_idx(la12, ir.iadd("12", ci12)))
    ay = ir.ld_s(c_idx(la12, ir.iadd("16", ci12)))
    az = ir.ld_s(c_idx(la12, ir.iadd("20", ci12)))
    dqc = ir.fmul(f32_lit(2.0), _ld_ddd(la12, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci12)))
    dqx = ir.fmul(dqc, ir.dot3(Q00, Q01, Q02, ax, ay, az))
    dqy = ir.fmul(dqc, ir.dot3(Q01, Q11, Q12, ax, ay, az))
    dqz = ir.fmul(dqc, ir.dot3(Q02, Q12, Q22, ax, ay, az))
    tx = ir.fadd(dqx, cx)
    ty = ir.fadd(dqy, cy)
    tz = ir.fadd(dqz, cz)
    da_off = ir.sel(is_b0, "36", "48", "i32")
    ir.st_s(s_idx(la12, ir.iadd(da_off, ci12)), ir.dot3(Q00, Q01, Q02, tx, ty, tz))
    ir.st_s(s_idx(la12, ir.iadd(ir.iadd(da_off, "4"), ci12)), ir.dot3(Q01, Q11, Q12, tx, ty, tz))
    ir.st_s(s_idx(la12, ir.iadd(ir.iadd(da_off, "8"), ci12)), ir.dot3(Q02, Q12, Q22, tx, ty, tz))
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
    ir.emit(f"  br i1 {c0_12}, label %rbp_sp, label %rbp_s1\nrbp_sp:")
    dst_p = ir.sel(is_b0, "1", "6", "i32")
    for k in range(5):
        ir.st_s(s_idx(la12, ir.iadd(dst_p, str(k))), dp_b[k])
    ir.emit("  br label %rbp_s1\nrbp_c3:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid_r, '256')}, label %rbp_g3, label %rbp_c4\nrbp_g3:")
    t3 = ir.isub(tid_r, "192")
    la3 = ir.ilshr(t3, "2")
    ki = ir.iand(t3, "3")
    is_k0 = ir.icmp("eq", ki, "0")
    is_k1 = ir.icmp("eq", ki, "1")
    u_off = ir.sel(ir.icmp("ult", ki, "2"), "2", "7", "i32")
    v_off = ir.sel(is_k0, "2", "7", "i32")
    u = [ir.ld_s(c_idx(la3, ir.iadd(u_off, str(k)))) for k in range(5)]
    v = [ir.ld_s(c_idx(la3, ir.iadd(v_off, str(k)))) for k in range(5)]
    cp_v = ir.sel(
        ir.icmp("ult", ki, "3"),
        ir.fmul(ir.sel(is_k0, f32_lit(3.0), ir.sel(is_k1, f32_lit(2.0 * S3), f32_lit(S3))), _ld_ddd(la3, ir.sel(is_k0, "48", ir.sel(is_k1, "49", "50", "i32"), "i32"))),
        zero,
    )
    cq_v = ir.sel(
        ir.icmp("ult", ki, "3"),
        ir.fmul(ir.sel(is_k0, f32_lit(S3), ir.sel(is_k1, f32_lit(2.0 * S3), f32_lit(3.0))), _ld_ddd(la3, ir.sel(is_k0, "49", ir.sel(is_k1, "50", "51", "i32"), "i32"))),
        zero,
    )
    ca, cb_c, cc, ncb, ncc = f32_lit(C_A), f32_lit(C_B), f32_lit(C_C), f32_lit(-C_B), f32_lit(-C_C)

    def _emit_b2_m(m_i, gv):
        dp_s = ir.shfl_sum4(ir.fmul(cp_v, gv))
        dq_s = ir.shfl_sum4(ir.fmul(cq_v, gv))
        lt = f"b2st_{m_i}"
        le = f"b2se_{m_i}"
        ir.emit(f"  br i1 {is_k0}, label %{lt}, label %{le}\n{lt}:")
        ir.st_s(s_idx(la3, 11 + m_i), dp_s)
        ir.st_s(s_idx(la3, 16 + m_i), dq_s)
        ir.emit(f"  br label %{le}\n{le}:")

    _emit_b2_m(0, ir.fma(ncb, ir.fma(u[1], v[3], ir.fmul(u[3], v[1])), ir.fmul(ca, ir.fma(u[0], v[2], ir.fmul(u[2], v[0])))))
    _emit_b2_m(1, ir.fma(cb_c, ir.fsub(ir.fma(u[1], v[4], ir.fmul(u[4], v[1])), ir.fma(u[0], v[3], ir.fmul(u[3], v[0]))), ir.fmul(ncc, ir.fma(u[1], v[2], ir.fmul(u[2], v[1])))))
    _emit_b2_m(2, ir.fma(ncc, ir.fma(u[1], v[1], ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fsub(ir.fma(u[0], v[0], ir.fmul(u[4], v[4])), ir.fmul(u[2], v[2])))))
    _emit_b2_m(3, ir.fma(ncb, ir.fadd(ir.fma(u[3], v[4], ir.fmul(u[4], v[3])), ir.fma(u[0], v[1], ir.fmul(u[1], v[0]))), ir.fmul(ncc, ir.fma(u[2], v[3], ir.fmul(u[3], v[2])))))
    _emit_b2_m(4, ir.fma(cb_c, ir.fsub(ir.fmul(u[1], v[1]), ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fma(u[2], v[4], ir.fmul(u[4], v[2])))))
    ir.emit("  br label %rbp_s1\nrbp_c4:")

    t4 = ir.isub(tid_r, "256")
    ir.emit(f"  br i1 {ir.icmp('ult', t4, '80')}, label %rbp_g4, label %rbp_s1\nrbp_g4:")
    la4 = ir.iand(t4, "15")
    m4 = ir.ilshr(t4, "4")
    m4_4 = ir.ishl(m4, "2")
    a2v = [ir.ld_s(c_idx(la4, ir.iadd(str(44 + r), m4_4))) for r in range(4)]
    for rk in range(4):
        ck = g2_cols[rk]
        ac = ir.fmul(a2v[0], ir.fmul(f32_lit(2.0 if rk == 0 else S2), _ld_dd(la4, ck[0])))
        for j in range(1, 4):
            ac = ir.fma(a2v[j], ir.fmul(f32_lit(2.0 if rk == j else S2), _ld_dd(la4, ck[j])), ac)
        ir.st_s(s_idx(la4, ir.iadd(str(64 + rk), m4_4)), ac)
    ir.emit("  br label %rbp_s1\nrbp_s1:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid_r, '64')}, label %rbp_p2a, label %rbp_p2bc\nrbp_p2a:")
    la = ir.ilshr(tid_r, "2")
    ci = ir.iand(tid_r, "3")
    invp = ir.ld_s(c_idx(la, 1))
    w1_row = [ir.ld_s(ir.iadd(str(OFF_WA1), ir.iadd(ir.ishl(ci, "2"), str(j)))) for j in range(4)]
    dp1 = zero
    for m in range(3):
        dx1_mc = ir.dot4(
            [ir.fadd(ir.fadd(ir.ld_s(s_idx(la, 24 + m * 4 + j)), ir.ld_s(s_idx(la, 36 + m * 4 + j))), ir.ld_s(s_idx(la, 48 + m * 4 + j))) for j in range(4)],
            w1_row,
        )
        dp1 = ir.fma(dx1_mc, ir.fmul(_ld_msv(la, ir.iadd(str(10 + m * 4), ci)), invp), dp1)
        ir.st_s(dm_idx(la, ir.iadd(str(12 + m * 4), ci)), ir.fmul(dx1_mc, invp))
    dp1_s = ir.shfl_sum4(dp1)
    ir.emit(f"  br i1 {ir.icmp('eq', ci, '0')}, label %p2a_dp, label %rbp_s2\np2a_dp:")
    ir.st_s(s_idx(la, 84), dp1_s)
    ir.emit("  br label %rbp_s2\nrbp_p2bc:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid_r, '144')}, label %rbp_p2b, label %rbp_s2\nrbp_p2b:")
    tb = ir.isub(tid_r, "64")
    mb = ir.ilshr(tb, "4")
    lab = ir.iand(tb, "15")
    mb4 = ir.ishl(mb, "2")
    invpb = ir.ld_s(c_idx(lab, 1))
    dpm = ir.fadd(ir.ld_s(s_idx(lab, ir.iadd("1", mb))), ir.ld_s(s_idx(lab, ir.iadd("11", mb))))
    dqm = ir.fadd(ir.ld_s(s_idx(lab, ir.iadd("6", mb))), ir.ld_s(s_idx(lab, ir.iadd("16", mb))))
    g2m = [ir.ld_s(s_idx(lab, ir.iadd(str(64 + k), mb4))) for k in range(4)]
    da2_m = [ir.fma(dqm, ir.ld_s_const(OFF_WP2 + k * 2 + 1), ir.fma(dpm, ir.ld_s_const(OFF_WP2 + k * 2), g2m[k])) for k in range(4)]
    dx2_m = _align4_T_s(ir, da2_m, OFF_WA2)
    ir.st_s(s_idx(lab, ir.iadd("85", mb)), ir.dot4(dx2_m, [ir.ld_s(c_idx(lab, ir.iadd(str(24 + k), mb4))) for k in range(4)]))
    for k in range(4):
        ir.st_s(dm_idx(lab, ir.iadd(str(24 + k), mb4)), ir.fmul(dx2_m[k], invpb))
    ir.emit("  br label %rbp_s2\nrbp_s2:")
    ir.syncthreads()

    rem_f = ir.imul(ir.isub("%N", base_n), "48")
    t2_out = ir.ishl(tid_r, "1")
    ir.emit(f"  br i1 {ir.icmp('slt', t2_out, rem_f)}, label %rbp_fl, label %rbp_done\nrbp_fl:")
    la_f = ir.ilshr(ir.imul(tid_r, "171"), "12")
    c2_f = ir.isub(tid_r, ir.imul(la_f, "24"))
    ch_lo = ir.ishl(c2_f, "1")
    v_lo = ir.ld_s(dm_idx(la_f, ch_lo))
    v_hi_s = ir.ld_s(dm_idx(la_f, ir.iadd(ch_lo, "1")))
    ir.emit(f"  br i1 {ir.icmp('eq', c2_f, '0')}, label %rbp_dm1c, label %rbp_fl_st\nrbp_dm1c:")
    invpf = ir.ld_s(c_idx(la_f, 1))
    dp_tot = ir.ld_s(s_idx(la_f, 84))
    for k in range(5):
        dp_tot = ir.fadd(dp_tot, ir.ld_s(s_idx(la_f, 85 + k)))
    dm1_v = ir.fmul(ir.fma(ir.fneg(dp_tot), invpf, _ld_dd(la_f, 61)), ir.fmul(f32_lit(0.5), invpf))
    ir.emit("  br label %rbp_fl_st\nrbp_fl_st:")
    v_hi = ir.tmp("vhi")
    ir.emit(f"  {v_hi} = phi float [ {v_hi_s}, %rbp_fl ], [ {dm1_v}, %rbp_dm1c ]")
    g_out64 = ir.iadd(ir.imul(ir.sext64(base_n), "48", "i64"), ir.zext64(t2_out), "i64")
    st_g2("%dm_out", g_out64, v_lo, v_hi)
    ir.emit("  br label %rbp_done\nrbp_done:")
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m16_v8_soa_ir(fn_name: str = "sup_m16_v8_soa", unroll: int = 4, pf_w: int = 1) -> tuple:
    """4-in-1 `Pass1 + SoA ROF + u4 MLP + SoA ROBA` (`M=16, 384t, 78r, 0B`, A08-M & A01-M!)."""
    M = 16
    n_threads = 384
    sh_m = "4"
    stride_buf = 96 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_MOM = 512
    OFF_LT = 1184
    OFF_ACT = 1200
    OFF_CACHE = 1216
    OFF_BUFA = 2240
    OFF_BUFB = OFF_BUFA + stride_buf
    OFF_BUF2 = OFF_BUFA + 2 * stride_buf
    smem_bytes = (OFF_BUFA + 4 * stride_buf) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _SUP_30_ARGS, maxntidx=n_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)
    zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m)
    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    cell = [ir.ld_g("%cell", str(k)) for k in range(9)]

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi\np1_lo:")
    la_lo = ir.ilshr(tid, "4")
    ln_lo = ir.iand(tid, "15")
    at_lo = ir.iadd(base_n, la_lo)
    ok_lo = ir.icmp("slt", at_lo, "%N")
    sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %st_lt, label %st_lt_e\nst_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f)
    ir.emit("  br label %st_lt_e\nst_lt_e:")
    cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
    rb_lo = ir.imul(sa64_lo, cap64, "i64")
    tiK_lo = ir.imul(ti, "%K")
    ir.emit("  br label %lo_hdr\nlo_hdr:")
    kp = ir.tmp("k")
    kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {ln_lo}, %st_lt_e ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(22)]
    an = [ir.tmp(f"an{c}") for c in range(22)]
    for c in range(22):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
    dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
    dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
    px_h = ir.tmp("pxh")
    ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kn_h = ir.tmp("knh")
    ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
    pac = ir.tmp("pac")
    asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(asl), "i64"), pk, "i32", 4)
    ir.emit("  br label %lo_cpe\nlo_cpe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r)
    uy = ir.fmul(dy, inv_r)
    uz = ir.fmul(dz, inv_r)
    s_env = ir.fmul(r, f32_lit(INV_RC))
    u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h")
    kb = ir.fptosi32(rf)
    k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16")
    sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    upd = [None] * 22
    upd[0] = ir.fadd(ap[0], chi2)
    upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
        p = ir.fma(gt, sc, ir.fmul(sh, chi))
        upd[2 + c] = ir.fadd(ap[2 + c], p)
        if c < 4:
            pc = ir.fmul(p, chi)
            upd[10 + c] = ir.fma(ux, pc, ap[10 + c])
            upd[14 + c] = ir.fma(uy, pc, ap[14 + c])
            upd[18 + c] = ir.fma(uz, pc, ap[18 + c])
    ir.emit("  br label %lo_mrg\nlo_mrg:")
    for c in range(22):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {upd[c]}, %lo_cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 16\n  br label %lo_hdr\nlo_done:")
    wred_lo = [_shfl_sum_n(ir, ap[c], 16) for c in range(22)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
    for c in range(22):
        ir.st_s(ir.iadd(str(OFF_MOM + c * M), la_lo), wred_lo[c])
    ir.emit(f"  br i1 {ok_lo}, label %lo_ac, label %p1_sy\nlo_ac:")
    ir.st_g("%act_cnt", sa64_lo, ir.ld_s(ir.iadd(str(OFF_ACT), la_lo), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_hi:")
    t_hi = ir.isub(tid, "256")
    la_hi = ir.ilshr(t_hi, "3")
    ln_hi = ir.iand(t_hi, "7")
    at_hi = ir.iadd(base_n, la_hi)
    ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64")
    tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    ir.emit("  br label %hi_hdr\nhi_hdr:")
    kh = ir.tmp("kh")
    khn = ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {ln_hi}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"h{c}") for c in range(20)]
    ahn = [ir.tmp(f"hn{c}") for c in range(20)]
    for c in range(20):
        ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4)
    jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, cell[6], ir.fma(syfh, cell[3], ir.fma(sxfh, cell[0], xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, cell[7], ir.fma(syfh, cell[4], ir.fma(sxfh, cell[1], yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, cell[8], ir.fma(syfh, cell[5], ir.fma(sxfh, cell[2], zjh))), zh)
    r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg\nhi_b:")
    rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14)))
    inv_rh = ir.frcp(rh)
    uxh = ir.fmul(dxh, inv_rh)
    uyh = ir.fmul(dyh, inv_rh)
    uzh = ir.fmul(dzh, inv_rh)
    s_eh = ir.fmul(rh, f32_lit(INV_RC))
    u_eh = ir.fsub(f32_lit(1.0), s_eh)
    u2h = ir.fmul(u_eh, u_eh)
    polyh = ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chih = ir.fmul(ir.fmul(u2h, u2h), polyh)
    chi2h = ir.fmul(chih, chih)
    rfh = ir.fmul(rh, "%inv_h")
    kbh = ir.fptosi32(rfh)
    k_bh = ir.sel(ir.icmp("slt", kbh, nb_m1), kbh, nb_m1, "i32")
    th = ir.fsub(rfh, ir.sitofp32(k_bh))
    pb_bh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16")
    sb_bh = ir.imul(ir.sext64(k_bh), "32", "i64")
    s3l = f32_lit(S3)
    b2h = [
        ir.fmul(s3l, ir.fmul(uxh, uyh)),
        ir.fmul(s3l, ir.fmul(uyh, uzh)),
        ir.fma(f32_lit(1.5), ir.fmul(uzh, uzh), f32_lit(-0.5)),
        ir.fmul(s3l, ir.fmul(uxh, uzh)),
        ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
    ]
    uh = [None] * 20
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_bh if c == 0 else ir.iadd(sb_bh, str(c * 4), "i64"))
        gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_bh if c == 0 else ir.iadd(pb_bh, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb_bh, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h))
        for m in range(5):
            uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
    ir.emit("  br label %hi_mrg\nhi_mrg:")
    for c in range(20):
        ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 8\n  br label %hi_hdr\nhi_done:")
    wred_hi = [_shfl_sum_n(ir, ah[c], 8) for c in range(20)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_hi, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
    for c in range(20):
        ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * M), la_hi), wred_hi[c])
    ir.emit("  br label %p1_sy\np1_sy:")
    ir.syncthreads()

    emit_rof_v8_soa_sram(ir, ir.tid_x(), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "3")
        ks = ir.iand(ir.ilshr(t, "2"), "3")
        cg = ir.ilshr(t, "4")
        c0 = ir.ishl(cg, "2")
        m0 = ir.ishl(mg, "2")
        my_c = ir.iadd(c0, ks)
        return t, mg, ks, cg, m0, my_c, ir.iadd(ir.ishl(my_c, sh_m), m0)

    def st_my(buf, vals4, sync=True):
        _, _, _, _, _, _, my_off0 = _idx()
        _st_s4(ir, ir.iadd(my_off0, str(OFF_BUFA + buf * stride_buf)), *vals4)
        if sync:
            ir.syncthreads()

    def ld_my(buf):
        _, _, _, _, _, _, my_off0 = _idx()
        return list(_ld_s4(ir, ir.iadd(my_off0, str(OFF_BUFA + buf * stride_buf))))

    def ld_b(ptr):
        _, _, _, _, _, my_c, _ = _idx()
        return ir.ld_g(ptr, ir.zext64(my_c))

    def mm(tag, w_arg, K, src_buf):
        t, mg, ks, cg, m0, _, _ = _idx()
        w_id = ir.ilshr(t, "5")
        csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        sb = OFF_BUFA + src_buf * stride_buf
        chunk = K // 4
        u_eff = min(unroll, chunk)
        while chunk % u_eff != 0:
            u_eff -= 1
        n_iters = chunk // u_eff
        wb0_i64 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0_i64}")
        xoff0 = ir.iadd(ir.iadd(ir.ishl(ks, sh_m), m0), str(sb))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp = f"%{tag}_it"
        itn = f"%{tag}_itn"
        wpp = f"%{tag}_wp"
        wpn = f"%{tag}_wpn"
        xop = f"%{tag}_xo"
        xon = f"%{tag}_xon"
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        ap2 = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an2 = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4):
                ir.emit(f"  {ap2[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an2[j][m]}, %{tag}_lp ]")

        def ld_wp(u_i):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 32}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return _extract4_v7(ir, v)

        cur = [list(r) for r in ap2]
        wbuf = {}
        xbuf = {}
        eff_pw = min(pf_w, u_eff)
        for p in range(eff_pw):
            wbuf[p] = ld_wp(p)
        xbuf[0] = _ld_s4(ir, xop)
        if u_eff > 1:
            xbuf[1] = _ld_s4(ir, ir.iadd(xop, "64"))
        for u in range(u_eff):
            if u + eff_pw < u_eff:
                wbuf[u + eff_pw] = ld_wp(u + eff_pw)
            if u + 2 < u_eff:
                xbuf[u + 2] = _ld_s4(ir, ir.iadd(xop, str((u + 2) * 64)))
            wu = wbuf[u]
            xm = xbuf[u]
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an2[j][m] if u == u_eff - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 32}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 64}\n  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x()
        ks2 = ir.iand(ir.ilshr(t2, "2"), "3")
        bit0 = ir.icmp("ne", ir.iand(ks2, "1"), "0")
        bit1 = ir.icmp("ne", ir.iand(ks2, "2"), "0")
        out = []
        for m in range(4):
            t0 = ir.fadd(ir.sel(bit1, an2[2][m], an2[0][m]), ir.shfl_xor_f32(ir.sel(bit1, an2[0][m], an2[2][m]), "8"))
            t1 = ir.fadd(ir.sel(bit1, an2[3][m], an2[1][m]), ir.shfl_xor_f32(ir.sel(bit1, an2[1][m], an2[3][m]), "8"))
            out.append(ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), "4")))
        return out

    z0 = mm("l0", "%w0", 72, 0)
    b0v = ld_b("%b0")
    h0, ds0 = zip(*[_silu_dsilu(ir, ir.fadd(v, b0v)) for v in z0])
    st_my(1, list(h0), False)
    st_my(2, list(ds0), True)
    z1 = mm("l1", "%w1", 96, 1)
    b1v = ld_b("%b1")
    h0r = ld_my(1)
    h1, ds1 = [], []
    for i in range(4):
        s, ds = _silu_dsilu(ir, ir.fadd(z1[i], b1v))
        h1.append(ir.fadd(h0r[i], s))
        ds1.append(ds)
    st_my(0, h1, False)
    st_my(3, ds1, True)
    z2 = mm("l2", "%w2", 96, 0)
    b2v = ld_b("%b2")
    w3v = ld_b("%w3")
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, ir.fadd(z2[i], b2v))[1]) for i in range(4)], True)
    t2 = mm("b2", "%w2T", 96, 1)
    w3v2 = ld_b("%w3")
    ds1r = ld_my(3)
    dh1 = [ir.fadd(w3v2, t2[i]) for i in range(4)]
    st_my(3, dh1, False)
    st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], True)
    t1 = mm("b1", "%w1T", 96, 0)
    dh1r = ld_my(3)
    ds0r = ld_my(2)
    st_my(1, [ir.fmul(ir.fadd(dh1r[i], t1[i]), ds0r[i]) for i in range(4)], True)
    dd = mm("b0", "%w0T", 96, 1)
    st_my(0, dd, True)

    emit_roba_v8_soa_sram(ir, ir.tid_x(), base_n, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUF2, OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m8_v8_soa_ir(fn_name: str = "sup_m8_v8_soa", unroll: int = 3, pf_w: int = 2) -> tuple:
    """4-in-1 `Pass1 + SoA ROF + ks=8 MLP + SoA ROBA` (`M=8, 384t, 77r, 0B`, G06-M!)."""
    M = 8
    n_threads = 384
    sh_m = "3"
    stride_buf = 96 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_MOM = 512
    OFF_LT = 848
    OFF_ACT = 856
    OFF_CACHE = 896
    OFF_BUFA = 1408
    OFF_BUFB = OFF_BUFA + stride_buf
    OFF_BUF2 = OFF_BUFA + 2 * stride_buf
    smem_bytes = (OFF_BUFA + 4 * stride_buf) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _SUP_30_ARGS, maxntidx=n_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)
    zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m)
    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    cell = [ir.ld_g("%cell", str(k)) for k in range(9)]

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi\np1_lo:")
    la_lo = ir.ilshr(tid, "5")
    ln_lo = ir.iand(tid, "31")
    at_lo = ir.iadd(base_n, la_lo)
    ok_lo = ir.icmp("slt", at_lo, "%N")
    sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %st_lt, label %st_lt_e\nst_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f)
    ir.emit("  br label %st_lt_e\nst_lt_e:")
    cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
    rb_lo = ir.imul(sa64_lo, cap64, "i64")
    tiK_lo = ir.imul(ti, "%K")
    ir.emit("  br label %lo_hdr\nlo_hdr:")
    kp = ir.tmp("k")
    kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {ln_lo}, %st_lt_e ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(22)]
    an = [ir.tmp(f"an{c}") for c in range(22)]
    for c in range(22):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
    dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
    dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
    px_h = ir.tmp("pxh")
    ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kn_h = ir.tmp("knh")
    ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
    pac = ir.tmp("pac")
    asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(asl), "i64"), pk, "i32", 4)
    ir.emit("  br label %lo_cpe\nlo_cpe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r)
    uy = ir.fmul(dy, inv_r)
    uz = ir.fmul(dz, inv_r)
    s_env = ir.fmul(r, f32_lit(INV_RC))
    u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h")
    kb = ir.fptosi32(rf)
    k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16")
    sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    upd = [None] * 22
    upd[0] = ir.fadd(ap[0], chi2)
    upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
        p = ir.fma(gt, sc, ir.fmul(sh, chi))
        upd[2 + c] = ir.fadd(ap[2 + c], p)
        if c < 4:
            pc = ir.fmul(p, chi)
            upd[10 + c] = ir.fma(ux, pc, ap[10 + c])
            upd[14 + c] = ir.fma(uy, pc, ap[14 + c])
            upd[18 + c] = ir.fma(uz, pc, ap[18 + c])
    ir.emit("  br label %lo_mrg\nlo_mrg:")
    for c in range(22):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {upd[c]}, %lo_cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 32\n  br label %lo_hdr\nlo_done:")
    wred_lo = [ir.shfl_sum32(ap[c]) for c in range(22)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
    for c in range(22):
        ir.st_s(ir.iadd(str(OFF_MOM + c * 8), la_lo), wred_lo[c])
    ir.emit(f"  br i1 {ok_lo}, label %lo_ac, label %p1_sy\nlo_ac:")
    ir.st_g("%act_cnt", sa64_lo, ir.ld_s(ir.iadd(str(OFF_ACT), la_lo), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_hi:")
    t_hi = ir.isub(tid, "256")
    la_hi = ir.ilshr(t_hi, "4")
    ln_hi = ir.iand(t_hi, "15")
    at_hi = ir.iadd(base_n, la_hi)
    ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64")
    tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    ir.emit("  br label %hi_hdr\nhi_hdr:")
    kh = ir.tmp("kh")
    khn = ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {ln_hi}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"h{c}") for c in range(20)]
    ahn = [ir.tmp(f"hn{c}") for c in range(20)]
    for c in range(20):
        ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4)
    jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, cell[6], ir.fma(syfh, cell[3], ir.fma(sxfh, cell[0], xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, cell[7], ir.fma(syfh, cell[4], ir.fma(sxfh, cell[1], yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, cell[8], ir.fma(syfh, cell[5], ir.fma(sxfh, cell[2], zjh))), zh)
    r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg\nhi_b:")
    rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14)))
    inv_rh = ir.frcp(rh)
    uxh = ir.fmul(dxh, inv_rh)
    uyh = ir.fmul(dyh, inv_rh)
    uzh = ir.fmul(dzh, inv_rh)
    s_eh = ir.fmul(rh, f32_lit(INV_RC))
    u_eh = ir.fsub(f32_lit(1.0), s_eh)
    u2h = ir.fmul(u_eh, u_eh)
    polyh = ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chih = ir.fmul(ir.fmul(u2h, u2h), polyh)
    chi2h = ir.fmul(chih, chih)
    rfh = ir.fmul(rh, "%inv_h")
    kbh = ir.fptosi32(rfh)
    k_bh = ir.sel(ir.icmp("slt", kbh, nb_m1), kbh, nb_m1, "i32")
    th = ir.fsub(rfh, ir.sitofp32(k_bh))
    pb_bh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16")
    sb_bh = ir.imul(ir.sext64(k_bh), "32", "i64")
    s3l = f32_lit(S3)
    b2h = [
        ir.fmul(s3l, ir.fmul(uxh, uyh)),
        ir.fmul(s3l, ir.fmul(uyh, uzh)),
        ir.fma(f32_lit(1.5), ir.fmul(uzh, uzh), f32_lit(-0.5)),
        ir.fmul(s3l, ir.fmul(uxh, uzh)),
        ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
    ]
    uh = [None] * 20
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_bh if c == 0 else ir.iadd(sb_bh, str(c * 4), "i64"))
        gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_bh if c == 0 else ir.iadd(pb_bh, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb_bh, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h))
        for m in range(5):
            uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
    ir.emit("  br label %hi_mrg\nhi_mrg:")
    for c in range(20):
        ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 16\n  br label %hi_hdr\nhi_done:")
    wred_hi = [_shfl_sum_n(ir, ah[c], 16) for c in range(20)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_hi, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
    for c in range(20):
        ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * 8), la_hi), wred_hi[c])
    ir.emit("  br label %p1_sy\np1_sy:")
    ir.syncthreads()

    emit_rof_v8_soa_sram(ir, ir.tid_x(), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)

    def _idx8():
        t = ir.tid_x()
        mg = ir.iand(t, "1")
        ks = ir.iand(ir.ilshr(t, "1"), "7")
        cg = ir.ilshr(t, "4")
        c0 = ir.ishl(cg, "2")
        m0 = ir.ishl(mg, "2")
        ks4 = ir.iand(ks, "3")
        my_c = ir.iadd(c0, ks4)
        return t, mg, ks, cg, m0, ks4, my_c, ir.iadd(ir.ishl(my_c, "3"), m0), ir.icmp("ult", ks, "4")

    def st_my(buf, vals4, sync=True):
        _, _, _, _, _, _, _, my_off0, is_ks_lo = _idx8()
        lt = ir.lbl("sm8")
        le = ir.lbl("sme8")
        ir.emit(f"  br i1 {is_ks_lo}, label %{lt}, label %{le}\n{lt}:")
        _st_s4(ir, ir.iadd(my_off0, str(OFF_BUFA + buf * stride_buf)), *vals4)
        ir.emit(f"  br label %{le}\n{le}:")
        if sync:
            ir.syncthreads()

    def ld_my(buf):
        _, _, _, _, _, _, _, my_off0, _ = _idx8()
        return list(_ld_s4(ir, ir.iadd(my_off0, str(OFF_BUFA + buf * stride_buf))))

    def ld_b(ptr):
        _, _, _, _, _, _, my_c, _, _ = _idx8()
        return ir.ld_g(ptr, ir.zext64(my_c))

    def mm(tag, w_arg, K, src_buf):
        t, mg, ks, cg, m0, _, _, _, _ = _idx8()
        w_id = ir.ilshr(t, "5")
        csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "3"), ks), "2")
        sb = OFF_BUFA + src_buf * stride_buf
        chunk = K // 8
        u_eff = min(unroll, chunk)
        while chunk % u_eff != 0:
            u_eff -= 1
        n_iters = chunk // u_eff
        wb0_i64 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 64)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0_i64}")
        xoff0 = ir.iadd(ir.iadd(ir.ishl(ks, "3"), m0), str(sb))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp = f"%{tag}_it"
        itn = f"%{tag}_itn"
        wpp = f"%{tag}_wp"
        wpn = f"%{tag}_wpn"
        xop = f"%{tag}_xo"
        xon = f"%{tag}_xon"
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        ap2 = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an2 = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4):
                ir.emit(f"  {ap2[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an2[j][m]}, %{tag}_lp ]")

        def ld_wp(u_i):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 64}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return _extract4_v7(ir, v)

        cur = [list(r) for r in ap2]
        wbuf = {}
        xbuf = {}
        eff_pw = min(pf_w, u_eff)
        for p in range(eff_pw):
            wbuf[p] = ld_wp(p)
        xbuf[0] = _ld_s4(ir, xop)
        if u_eff > 1:
            xbuf[1] = _ld_s4(ir, ir.iadd(xop, "64"))
        for u in range(u_eff):
            if u + eff_pw < u_eff:
                wbuf[u + eff_pw] = ld_wp(u + eff_pw)
            if u + 2 < u_eff:
                xbuf[u + 2] = _ld_s4(ir, ir.iadd(xop, str((u + 2) * 64)))
            wu = wbuf[u]
            xm = xbuf[u]
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an2[j][m] if u == u_eff - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 64}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 64}\n  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x()
        ks2 = ir.iand(ir.ilshr(t2, "1"), "7")
        bit0 = ir.icmp("ne", ir.iand(ks2, "1"), "0")
        bit1 = ir.icmp("ne", ir.iand(ks2, "2"), "0")
        out = []
        for m in range(4):
            a4 = [ir.fadd(an2[j][m], ir.shfl_xor_f32(an2[j][m], "8")) for j in range(4)]
            t0 = ir.fadd(ir.sel(bit1, a4[2], a4[0]), ir.shfl_xor_f32(ir.sel(bit1, a4[0], a4[2]), "4"))
            t1 = ir.fadd(ir.sel(bit1, a4[3], a4[1]), ir.shfl_xor_f32(ir.sel(bit1, a4[1], a4[3]), "4"))
            out.append(ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), "2")))
        return out

    z0 = mm("l0", "%w0", 72, 0)
    b0v = ld_b("%b0")
    h0, ds0 = zip(*[_silu_dsilu(ir, ir.fadd(v, b0v)) for v in z0])
    st_my(1, list(h0), False)
    st_my(2, list(ds0), True)
    z1 = mm("l1", "%w1", 96, 1)
    b1v = ld_b("%b1")
    h0r = ld_my(1)
    h1, ds1 = [], []
    for i in range(4):
        s, ds = _silu_dsilu(ir, ir.fadd(z1[i], b1v))
        h1.append(ir.fadd(h0r[i], s))
        ds1.append(ds)
    st_my(0, h1, False)
    st_my(3, ds1, True)
    z2 = mm("l2", "%w2", 96, 0)
    b2v = ld_b("%b2")
    w3v = ld_b("%w3")
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, ir.fadd(z2[i], b2v))[1]) for i in range(4)], True)
    t2 = mm("b2", "%w2T", 96, 1)
    w3v2 = ld_b("%w3")
    ds1r = ld_my(3)
    dh1 = [ir.fadd(w3v2, t2[i]) for i in range(4)]
    st_my(3, dh1, False)
    st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], True)
    t1 = mm("b1", "%w1T", 96, 0)
    dh1r = ld_my(3)
    ds0r = ld_my(2)
    st_my(1, [ir.fmul(ir.fadd(dh1r[i], t1[i]), ds0r[i]) for i in range(4)], True)
    dd = mm("b0", "%w0T", 96, 1)
    st_my(0, dd, True)

    emit_roba_v8_soa_sram(ir, ir.tid_x(), base_n, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUF2, OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m4_v8_soa_ir(fn_name: str = "sup_m4_v8_soa", pipe_depth: int = 2, pf_x: int = 2) -> tuple:
    """4-in-1 `Pass1 + SoA ROF + ks=16 MLP + SoA ROBA` (`M=4, 384t, 98r, 0B`, G06-S, A08-S, A01-S!)."""
    M = 4
    n_threads = 384
    sh_m = "2"
    stride_buf = 96 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_MOM = 512
    OFF_LT = 680
    OFF_ACT = 684
    OFF_P1SCR = 704
    OFF_CACHE = 896
    OFF_BUFA = 1152
    OFF_BUFB = OFF_BUFA + stride_buf
    OFF_BUF2 = OFF_BUFA + 2 * stride_buf
    smem_bytes = (OFF_BUFA + 3 * stride_buf) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _SUP_30_ARGS, maxntidx=n_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)
    zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m)
    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    cell = [ir.ld_g("%cell", str(k)) for k in range(9)]

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi\np1_lo:")
    la_lo = ir.ilshr(tid, "6")
    ln_lo = ir.iand(tid, "63")
    sub = ir.iand(tid, "31")
    half = ir.ilshr(ln_lo, "5")
    at_lo = ir.iadd(base_n, la_lo)
    ok_lo = ir.icmp("slt", at_lo, "%N")
    sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %st_lt, label %st_lt_e\nst_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f)
    ir.emit("  br label %st_lt_e\nst_lt_e:")
    cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
    rb_lo = ir.imul(sa64_lo, cap64, "i64")
    tiK_lo = ir.imul(ti, "%K")
    ir.emit("  br label %lo_hdr\nlo_hdr:")
    kp = ir.tmp("k")
    kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {ln_lo}, %st_lt_e ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(22)]
    an = [ir.tmp(f"an{c}") for c in range(22)]
    for c in range(22):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
    dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
    dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
    px_h = ir.tmp("pxh")
    ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kn_h = ir.tmp("knh")
    ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
    pac = ir.tmp("pac")
    asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(asl), "i64"), pk, "i32", 4)
    ir.emit("  br label %lo_cpe\nlo_cpe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r)
    uy = ir.fmul(dy, inv_r)
    uz = ir.fmul(dz, inv_r)
    s_env = ir.fmul(r, f32_lit(INV_RC))
    u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h")
    kb = ir.fptosi32(rf)
    k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16")
    sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    upd = [None] * 22
    upd[0] = ir.fadd(ap[0], chi2)
    upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
        p = ir.fma(gt, sc, ir.fmul(sh, chi))
        upd[2 + c] = ir.fadd(ap[2 + c], p)
        if c < 4:
            pc = ir.fmul(p, chi)
            upd[10 + c] = ir.fma(ux, pc, ap[10 + c])
            upd[14 + c] = ir.fma(uy, pc, ap[14 + c])
            upd[18 + c] = ir.fma(uz, pc, ap[18 + c])
    ir.emit("  br label %lo_mrg\nlo_mrg:")
    for c in range(22):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {upd[c]}, %lo_cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 64\n  br label %lo_hdr\nlo_done:")
    wred_lo = [ir.shfl_sum32(ap[c]) for c in range(22)]
    ir.emit(f"  br i1 {ir.icmp('eq', sub, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
    hb = ir.iadd(str(OFF_P1SCR), ir.imul(half, "88"))
    for c in range(22):
        ir.st_s(ir.iadd(hb, ir.iadd(str(c * 4), la_lo)), wred_lo[c])
    ir.emit("  br label %p1_sy\np1_hi:")
    t_hi = ir.isub(tid, "256")
    la_hi = ir.ilshr(t_hi, "5")
    sub_h = ir.iand(t_hi, "31")
    at_hi = ir.iadd(base_n, la_hi)
    ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64")
    tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    ir.emit("  br label %hi_hdr\nhi_hdr:")
    kh = ir.tmp("kh")
    khn = ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {sub_h}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"h{c}") for c in range(20)]
    ahn = [ir.tmp(f"hn{c}") for c in range(20)]
    for c in range(20):
        ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4)
    jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, cell[6], ir.fma(syfh, cell[3], ir.fma(sxfh, cell[0], xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, cell[7], ir.fma(syfh, cell[4], ir.fma(sxfh, cell[1], yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, cell[8], ir.fma(syfh, cell[5], ir.fma(sxfh, cell[2], zjh))), zh)
    r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg\nhi_b:")
    rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14)))
    inv_rh = ir.frcp(rh)
    uxh = ir.fmul(dxh, inv_rh)
    uyh = ir.fmul(dyh, inv_rh)
    uzh = ir.fmul(dzh, inv_rh)
    s_eh = ir.fmul(rh, f32_lit(INV_RC))
    u_eh = ir.fsub(f32_lit(1.0), s_eh)
    u2h = ir.fmul(u_eh, u_eh)
    polyh = ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chih = ir.fmul(ir.fmul(u2h, u2h), polyh)
    chi2h = ir.fmul(chih, chih)
    rfh = ir.fmul(rh, "%inv_h")
    kbh = ir.fptosi32(rfh)
    k_bh = ir.sel(ir.icmp("slt", kbh, nb_m1), kbh, nb_m1, "i32")
    th = ir.fsub(rfh, ir.sitofp32(k_bh))
    pb_bh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16")
    sb_bh = ir.imul(ir.sext64(k_bh), "32", "i64")
    s3l = f32_lit(S3)
    b2h = [
        ir.fmul(s3l, ir.fmul(uxh, uyh)),
        ir.fmul(s3l, ir.fmul(uyh, uzh)),
        ir.fma(f32_lit(1.5), ir.fmul(uzh, uzh), f32_lit(-0.5)),
        ir.fmul(s3l, ir.fmul(uxh, uzh)),
        ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
    ]
    uh = [None] * 20
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_bh if c == 0 else ir.iadd(sb_bh, str(c * 4), "i64"))
        gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_bh if c == 0 else ir.iadd(pb_bh, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb_bh, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h))
        for m in range(5):
            uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
    ir.emit("  br label %hi_mrg\nhi_mrg:")
    for c in range(20):
        ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 32\n  br label %hi_hdr\nhi_done:")
    wred_hi = [ir.shfl_sum32(ah[c]) for c in range(20)]
    ir.emit(f"  br i1 {ir.icmp('eq', sub_h, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
    for c in range(20):
        ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * 4), la_hi), wred_hi[c])
    ir.emit("  br label %p1_sy\np1_sy:")
    ir.syncthreads()

    at_wb = ir.iadd(base_n, tid)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', tid, '4'), ir.icmp('slt', at_wb, '%N'), 'i1')}, label %wb_ac, label %wb_ace\nwb_ac:")
    ir.st_g("%act_cnt", ir.sext64(at_wb), ir.ld_s(ir.iadd(str(OFF_ACT), tid), "i32", 4), "i32", 4)
    ir.emit("  br label %wb_ace\nwb_ace:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '88')}, label %p1_sum, label %p1_s2\np1_sum:")
    ir.st_s(ir.iadd(str(OFF_MOM), tid), ir.fadd(ir.ld_s(ir.iadd(str(OFF_P1SCR), tid)), ir.ld_s(ir.iadd(str(OFF_P1SCR + 88), tid))))
    ir.emit("  br label %p1_s2\np1_s2:")
    ir.syncthreads()

    emit_rof_v8_soa_sram(ir, ir.tid_x(), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %zp72, label %zp72_e\nzp72:")
    ir.st_s(ir.iadd(str(OFF_BUFA + 288), tid), zero)
    ir.emit("  br label %zp72_e\nzp72_e:")
    ir.syncthreads()

    ks = ir.iand(tid, "15")
    w_id = ir.ilshr(tid, "5")
    lane = ir.iand(tid, "31")
    k_start4 = ir.imul(ks, "24")
    w_base = ir.zext64(ir.iadd(ir.imul(w_id, "768"), ir.ishl(lane, "2")))
    bit3 = ir.icmp("ne", ir.iand(ks, "8"), "0")
    bit2 = ir.icmp("ne", ir.iand(ks, "4"), "0")
    bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0")
    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
    ch_r = ir.ilshr(tid, "2")
    ch_r64 = ir.zext64(ch_r)

    def mm16_pk(tag: str, w_arg: str, src_off: int, init_r: str) -> str:
        acc = [[zero] * 4 for _ in range(4)]
        wbuf = {}
        xbuf = {}
        xb0 = ir.iadd(str(src_off), k_start4)
        for p in range(min(pipe_depth, 6)):
            wbuf[p] = ir.ld_g4(w_arg, w_base if p == 0 else ir.iadd(w_base, str(p * 128), "i64"))
        for p in range(min(pf_x, 6)):
            xbuf[p] = _ld_s4(ir, xb0 if p == 0 else ir.iadd(xb0, str(p * 4)))
        for u in range(6):
            np_u = u + pipe_depth
            if np_u < 6:
                wbuf[np_u] = ir.ld_g4(w_arg, ir.iadd(w_base, str(np_u * 128), "i64"))
            if u + pf_x < 6:
                xbuf[u + pf_x] = _ld_s4(ir, ir.iadd(xb0, str((u + pf_x) * 4)))
            wu = wbuf[u]
            xm = xbuf[u]
            for j in range(4):
                for m in range(4):
                    acc[j][m] = ir.fmul(wu[j], xm[m]) if u == 0 else ir.fma(wu[j], xm[m], acc[j][m])
        a8 = [[ir.fadd(ir.sel(bit3, acc[j + 2][m], acc[j][m]), ir.shfl_xor_f32(ir.sel(bit3, acc[j][m], acc[j + 2][m]), "8")) for m in range(4)] for j in range(2)]
        a4 = [ir.fadd(ir.sel(bit2, a8[1][m], a8[0][m]), ir.shfl_xor_f32(ir.sel(bit2, a8[0][m], a8[1][m]), "4")) for m in range(4)]
        a2 = [ir.fadd(ir.sel(bit1, a4[m + 2], a4[m]), ir.shfl_xor_f32(ir.sel(bit1, a4[m], a4[m + 2]), "2")) for m in range(2)]
        v = ir.fadd(ir.sel(bit0, a2[1], a2[0]), ir.shfl_xor_f32(ir.sel(bit0, a2[0], a2[1]), "1"))
        return v if init_r == zero else ir.fadd(init_r, v)

    z0 = mm16_pk("l0", "%w0", OFF_BUFA, ir.ld_g("%b0", ch_r64))
    h0, ds0 = _silu_dsilu(ir, z0)
    ir.st_s(ir.iadd(str(OFF_BUFB), tid), h0)
    ir.syncthreads()
    z1 = mm16_pk("l1", "%w1", OFF_BUFB, ir.ld_g("%b1", ch_r64))
    s1, ds1 = _silu_dsilu(ir, z1)
    ir.st_s(ir.iadd(str(OFF_BUFA), tid), ir.fadd(h0, s1))
    ir.syncthreads()
    z2 = mm16_pk("l2", "%w2", OFF_BUFA, ir.ld_g("%b2", ch_r64))
    _, ds2 = _silu_dsilu(ir, z2)
    w3_r = ir.ld_g("%w3", ch_r64)
    ir.st_s(ir.iadd(str(OFF_BUFB), tid), ir.fmul(w3_r, ds2))
    ir.syncthreads()
    dh1 = mm16_pk("b2", "%w2T", OFF_BUFB, w3_r)
    ir.st_s(ir.iadd(str(OFF_BUFA), tid), ir.fmul(dh1, ds1))
    ir.syncthreads()
    dh0 = mm16_pk("b1", "%w1T", OFF_BUFA, dh1)
    ir.st_s(ir.iadd(str(OFF_BUFB), tid), ir.fmul(dh0, ds0))
    ir.syncthreads()
    dd = mm16_pk("b0", "%w0T", OFF_BUFB, zero)
    ir.st_s(ir.iadd(str(OFF_BUFA), tid), dd)
    ir.syncthreads()

    emit_roba_v8_soa_sram(ir, ir.tid_x(), base_n, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUF2, OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_p1_v8_wb_ir(fn_name: str, cell_in_smem: bool = False) -> tuple:
    """Pass-1 `sp_gtilde` with SMEM-staged 100%-coalesced `moments[42, N]` burst writeback!
    - `cell_in_smem=False` (`132r, 0B`): A01-L `97.4 -> 92.9 us` (`-4.5 us`, `0.00e+00` bit-exact!)
    - `cell_in_smem=True`  (`123r, 0B`): A08-L `81.8 -> 78.7 us` (`-3.1 us`, `0.00e+00` bit-exact!)
    """
    block_threads = 128
    act_s_off = 256
    cell_s_off = 272
    mom_s_off = 288
    smem_bytes = (mom_s_off + 42 * 16) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_packed", "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %act_aos",
        "ptr addrspace(1) writeonly %act_cnt",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '16')}, label %za, label %zae\nza:")
    ir.st_s(ir.iadd(str(act_s_off), tid), "0", "i32", 4)
    ir.emit("  br label %zae\nzae:")
    if cell_in_smem:
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc, label %lce\nlc:")
        ir.st_s(ir.iadd(str(cell_s_off), tid), ir.ld_g("%cell", ir.zext64(tid)))
        ir.emit("  br label %lce\nlce:")
        pre_pf = "%lce"
    else:
        pre_pf = "%zae"
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi = ir.tmp("pfi")
    pfn = ir.tmp("pfn")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, {pre_pf} ], [ {pfn}, %pf_t ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_t, label %pf_e\npf_t:")
    ir.st_s(pfi, ir.ld_g("%pf_packed", ir.sext64(pfi)))
    ir.emit(f"  {pfn} = add nuw nsw i32 {pfi}, 128\n  br label %pf_lp\npf_e:")
    if not cell_in_smem:
        cell = [ir.ld_g("%cell", str(k)) for k in range(9)]
    ir.syncthreads()

    la = ir.ilshr(tid, "3")
    lane = ir.iand(tid, "7")
    atom = ir.iadd(ir.imul(bid, "16"), la)
    ok = ir.icmp("slt", atom, "%N")
    a64 = ir.sext64(atom)
    sa64 = ir.sel(ok, a64, "0", "i64")
    n64 = ir.sext64("%N")
    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    cnt = ir.sel(ok, ir.ld_g("%nbr_cnt", sa64, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64, cap64, "i64")
    tiK = ir.imul(ti, "%K")
    ir.emit("  br label %lh\nlh:")
    kp = ir.tmp("k")
    kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {lane}, %pf_e ], [ {kn}, %em ]")
    ap = [ir.tmp(f"a{c}") for c in range(42)]
    an = [ir.tmp(f"an{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %pf_e ], [ {an[c]}, %em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt)}, label %el, label %ld\nel:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    cf = (lambda k: ir.ld_s_const(cell_s_off + k)) if cell_in_smem else (lambda k: cell[k])
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %eb, label %em\neb:")
    px_h = ir.tmp("px")
    ir.emit(f"  {px_h} = xor i32 {atom}, {j}")
    kh_v = ir.tmp("kh")
    ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j, atom)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, atom), kh_v, 'i1')}, label %cp, label %cpe\ncp:")
    pa = ir.tmp("pac")
    sl = ir.tmp("asl")
    ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(act_s_off), la)}")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(row_base, ir.sext64(sl), "i64"), pk, "i32", 4)
    ir.emit("  br label %cpe\ncpe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r)
    uy = ir.fmul(dy, inv_r)
    uz = ir.fmul(dz, inv_r)
    s_env = ir.fmul(r, f32_lit(INV_RC))
    u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h")
    kb = ir.fptosi32(rf)
    k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK, ir.bitcast(tj_f, "float", "i32")), "16")
    sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    b_all = [
        ux, uy, uz,
        ir.fmul(s3l, ir.fmul(ux, uy)),
        ir.fmul(s3l, ir.fmul(uy, uz)),
        ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5)),
        ir.fmul(s3l, ir.fmul(ux, uz)),
        ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy))),
    ]
    upd = [None] * 42
    upd[0] = ir.fadd(ap[0], chi2)
    upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(8):
        c0, c1, c2, c3 = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2)))
        shv = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
        p = ir.fma(gt, sc, ir.fmul(shv, chi))
        upd[2 + c] = ir.fadd(ap[2 + c], p)
        if c < 4:
            pc = ir.fmul(p, chi)
            for m in range(8):
                upd[10 + m * 4 + c] = ir.fma(b_all[m], pc, ap[10 + m * 4 + c])
    ir.emit("  br label %em\nem:")
    for c in range(42):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %el ], [ {upd[c]}, %cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 8\n  br label %lh\nld:")

    rv = [_shfl_sum_n(ir, ap[c], 8) for c in range(42)]
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %wb_s, label %wb_se\nwb_s:")
    ir.emit(f"  br i1 {ok}, label %st_ac, label %st_ace\nst_ac:")
    ir.st_g("%act_cnt", a64, ir.ld_s(ir.iadd(str(act_s_off), la), "i32", 4), "i32", 4)
    ir.emit("  br label %st_ace\nst_ace:")
    for c in range(42):
        ir.st_s(ir.iadd(str(mom_s_off + c * 16), la), rv[c])
    ir.emit("  br label %wb_se\nwb_se:")
    ir.syncthreads()

    loc_a = ir.iand(tid, "15")
    ch_lane = ir.ilshr(tid, "4")
    g_atom = ir.iadd(ir.imul(bid, "16"), loc_a)
    ga64 = ir.sext64(g_atom)
    ir.emit(f"  br i1 {ir.icmp('slt', g_atom, '%N')}, label %wb_g, label %dn\nwb_g:")
    for step_c in range(0, 42, 8):
        ch_v = ch_lane if step_c == 0 else ir.iadd(ch_lane, str(step_c))
        if step_c + 8 > 42:
            lt = ir.lbl("wbt")
            le = ir.lbl("wbe")
            ir.emit(f"  br i1 {ir.icmp('ult', ch_v, '42')}, label %{lt}, label %{le}\n{lt}:")
            val = ir.ld_s(ir.iadd(str(mom_s_off), ir.iadd(ir.ishl(ch_v, "4"), loc_a)))
            ir.st_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_v), n64, "i64"), ga64, "i64"), val)
            ir.emit(f"  br label %{le}\n{le}:")
        else:
            val = ir.ld_s(ir.iadd(str(mom_s_off), ir.iadd(ir.ishl(ch_v, "4"), loc_a)))
            ir.st_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_v), n64, "i64"), ga64, "i64"), val)
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def emit_p2s_v8_cr_ir(fn_name: str, e_split: int = 4, block_threads: int = 128, cell_in_regs: bool = True) -> tuple:
    """Pass-2 Symmetric `sp_gtilde` with cell-in-regs (`164r, 0B`) and configurable `block_threads` (`128` or `256`)."""
    atoms_per_blk = block_threads // e_split
    sh = {4: "2", 8: "3", 16: "4"}[e_split]
    cell_off = 256
    dm_off = 272
    smem_bytes = (dm_off + atoms_per_blk * 44) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_packed", "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) readonly %dm_aos", "ptr addrspace(1) writeonly %force",
        "ptr addrspace(1) writeonly %atom_vir",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero32 = f32_lit(0.0)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi = ir.tmp("pfi")
    pfin = ir.tmp("pfin")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, %entry ], [ {pfin}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_b, label %pf_e\npf_b:")
    ir.st_s(pfi, ir.ld_g("%pf_packed", ir.sext64(pfi)))
    ir.emit(f"  {pfin} = add nuw nsw i32 {pfi}, {block_threads}\n  br label %pf_lp\npf_e:")
    if cell_in_regs:
        cell_r = [ir.ld_g("%cell", str(k)) for k in range(9)]
    else:
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc, label %lce\nlc:")
        ir.st_s(ir.iadd(str(cell_off), tid), ir.ld_g("%cell", ir.zext64(tid)))
        ir.emit("  br label %lce\nlce:")
    la = ir.ilshr(tid, sh)
    lane = ir.iand(tid, str(e_split - 1))
    atom = ir.iadd(ir.imul(bid, str(atoms_per_blk)), la)
    a64 = ir.sext64(atom)
    ok = ir.icmp("slt", atom, "%N")
    dmi_base = ir.iadd(str(dm_off), ir.imul(la, "44"))
    a_dm_g = ir.imul(a64, "48", "i64")
    ir.emit(f"  br i1 {ok}, label %dmi_go, label %dmi_e\ndmi_go:")
    if e_split == 16:
        ir.emit(f"  br i1 {ir.icmp('ult', lane, '11')}, label %dmi_g1, label %dmi_e\ndmi_g1:")
        l4 = ir.ishl(lane, "2")
        _st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4), "i64")))
    elif e_split == 8:
        l4_0 = ir.ishl(lane, "2")
        _st_s4(ir, ir.iadd(dmi_base, l4_0), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4_0), "i64")))
        ir.emit(f"  br i1 {ir.icmp('ult', lane, '3')}, label %dmi_g2, label %dmi_e\ndmi_g2:")
        l4_1 = ir.ishl(ir.iadd(lane, "8"), "2")
        _st_s4(ir, ir.iadd(dmi_base, l4_1), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4_1), "i64")))
    else:
        for rep in range(3):
            if rep == 2:
                ir.emit(f"  br i1 {ir.icmp('ult', lane, '3')}, label %dmi_g2, label %dmi_e\ndmi_g2:")
            l4 = ir.ishl(lane if rep == 0 else ir.iadd(lane, str(rep * 4)), "2")
            _st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4), "i64")))
    ir.emit("  br label %dmi_e\ndmi_e:")
    ir.syncthreads()

    sa64 = ir.sel(ok, a64, "0", "i64")
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    cnt = ir.sel(ok, ir.ld_g("%nbr_cnt", sa64, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64")
    tiK = ir.imul(ti, "%K")
    nb_m1 = ir.isub("%N_BINS", "1")
    ir.emit("  br label %lh\nlh:")
    k_phi = ir.tmp("k")
    k_next = ir.tmp("kn")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %dmi_e ], [ {k_next}, %em ]")
    ap = [ir.tmp(f"f{c}") for c in range(3)]
    an = [ir.tmp(f"fn{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {ap[c]} = phi float [ {zero32}, %dmi_e ], [ {an[c]}, %em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k_phi, cnt)}, label %eb, label %ld\neb:")
    packed = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(k_phi), "i64"), "i32", 4)
    j = ir.iand(packed, "8388607")
    j64 = ir.zext64(j)
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(j64, "2", "i64"))
    cf = (lambda k: cell_r[k]) if cell_in_regs else (lambda k: ir.ld_s_const(cell_off + k))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r)
    uy = ir.fmul(dy, inv_r)
    uz = ir.fmul(dz, inv_r)
    s_env = ir.fmul(r, f32_lit(INV_RC))
    u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env)
    u3 = ir.fmul(u2, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    s2e = ir.fmul(s_env, s_env)
    dchi_dr = ir.fmul(ir.fmul(f32_lit(DCHI_COEF), ir.fmul(s2e, s2e)), u3)
    rf = ir.fmul(r, "%inv_h")
    kb = ir.fptosi32(rf)
    k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    tj = ir.bitcast(tj_f, "float", "i32")
    pb_ij = ir.imul(ir.iadd(tiK, tj), "16")
    pb_ji = ir.imul(ir.iadd(ir.imul(tj, "%K"), ti), "16")
    sb_base = ir.imul(ir.sext64(k_bin), "32", "i64")
    jb_g = ir.imul(j64, "48", "i64")
    jd0, jdp, _, _ = ir.ld_g4("%dm_aos", jb_g)
    js0_47 = ir.ld_g4("%dm_aos", ir.iadd(jb_g, "8", "i64"))
    js0_03 = ir.ld_g4("%dm_aos", ir.iadd(jb_g, "4", "i64"))
    dE_dchi = ir.fma(
        ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)),
        ir.fadd(ir.ld_s(ir.iadd(dmi_base, "1")), jdp),
        ir.fmul(ir.fmul(f32_lit(2.0), chi), ir.fadd(ir.ld_s(dmi_base), jd0)),
    )
    dE_dr_phi = zero32
    for c in range(4, 8):
        _, c1, c2, c3 = ir.ld_g4("%sp_packed", ir.iadd(sb_base, str(c * 4), "i64"))
        dgt = ir.fmul(ir.fma(t, ir.fma(t, ir.fmul(f32_lit(3.0), c3), ir.fmul(f32_lit(2.0), c2)), c1), "%inv_h")
        sci = ir.ld_s(ir.iadd(pb_ij, str(c * 2)))
        shi = ir.ld_s(ir.iadd(pb_ij, str(c * 2 + 1)))
        scj = ir.ld_s(ir.iadd(pb_ji, str(c * 2)))
        shj = ir.ld_s(ir.iadd(pb_ji, str(c * 2 + 1)))
        ds0i = ir.ld_s(ir.iadd(dmi_base, str(4 + c)))
        ds0j = js0_47[c - 4]
        dE_dr_phi = ir.fma(dgt, ir.fma(ds0j, scj, ir.fmul(ds0i, sci)), dE_dr_phi)
        dE_dchi = ir.fma(ds0j, shj, ir.fma(ds0i, shi, dE_dchi))
    pic_l, pjc_l, dpic_l, dpjc_l = [], [], [], []
    for c in range(4):
        c0, c1, c2, c3 = ir.ld_g4("%sp_packed", sb_base if c == 0 else ir.iadd(sb_base, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        dgt = ir.fmul(ir.fma(t, ir.fma(t, ir.fmul(f32_lit(3.0), c3), ir.fmul(f32_lit(2.0), c2)), c1), "%inv_h")
        sci = ir.ld_s(pb_ij if c == 0 else ir.iadd(pb_ij, str(c * 2)))
        shi = ir.ld_s(ir.iadd(pb_ij, str(c * 2 + 1)))
        scj = ir.ld_s(pb_ji if c == 0 else ir.iadd(pb_ji, str(c * 2)))
        shj = ir.ld_s(ir.iadd(pb_ji, str(c * 2 + 1)))
        pi = ir.fma(gt, sci, ir.fmul(shi, chi))
        dpi = ir.fma(dgt, sci, ir.fmul(shi, dchi_dr))
        pj = ir.fma(gt, scj, ir.fmul(shj, chi))
        dpj = ir.fma(dgt, scj, ir.fmul(shj, dchi_dr))
        dE_dr_phi = ir.fma(js0_03[c], dpj, ir.fma(ir.ld_s(ir.iadd(dmi_base, str(4 + c))), dpi, dE_dr_phi))
        pic_l.append(ir.fmul(pi, chi))
        pjc_l.append(ir.fmul(pj, chi))
        dpic_l.append(ir.fma(chi, dpi, ir.fmul(pi, dchi_dr)))
        dpjc_l.append(ir.fma(chi, dpj, ir.fmul(pj, dchi_dr)))
    dE_dr = ir.fma(dE_dchi, dchi_dr, dE_dr_phi)
    s3l = f32_lit(S3)
    g_ux = zero32
    g_uy = zero32
    g_uz = zero32
    for row_idx in range(8):
        off_f = 12 + row_idx * 4
        j_row = ir.ld_g4("%dm_aos", ir.iadd(jb_g, str(off_f), "i64"))
        i_row = _ld_s4(ir, ir.iadd(dmi_base, str(off_f)))
        if row_idx == 0:
            bi_w = ux
        elif row_idx == 1:
            bi_w = uy
        elif row_idx == 2:
            bi_w = uz
        elif row_idx == 3:
            bi_w = ir.fmul(s3l, ir.fmul(ux, uy))
        elif row_idx == 4:
            bi_w = ir.fmul(s3l, ir.fmul(uy, uz))
        elif row_idx == 5:
            bi_w = ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5))
        elif row_idx == 6:
            bi_w = ir.fmul(s3l, ir.fmul(ux, uz))
        else:
            bi_w = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))
        db_val = zero32
        dr_row = zero32
        for c in range(4):
            pj_s = ir.fneg(pjc_l[c]) if row_idx < 3 else pjc_l[c]
            dpj_s = ir.fneg(dpjc_l[c]) if row_idx < 3 else dpjc_l[c]
            db_val = ir.fma(pj_s, j_row[c], ir.fma(pic_l[c], i_row[c], db_val))
            dr_row = ir.fma(dpj_s, j_row[c], ir.fma(dpic_l[c], i_row[c], dr_row))
        dE_dr = ir.fma(bi_w, dr_row, dE_dr)
        if row_idx == 0:
            g_ux = db_val
        elif row_idx == 1:
            g_uy = db_val
        elif row_idx == 2:
            g_uz = db_val
        elif row_idx == 3:
            s3_db = ir.fmul(s3l, db_val)
            g_ux = ir.fma(s3_db, uy, g_ux)
            g_uy = ir.fma(s3_db, ux, g_uy)
        elif row_idx == 4:
            s3_db = ir.fmul(s3l, db_val)
            g_uy = ir.fma(s3_db, uz, g_uy)
            g_uz = ir.fma(s3_db, uy, g_uz)
        elif row_idx == 5:
            g_ux = ir.fsub(g_ux, ir.fmul(db_val, ux))
            g_uy = ir.fsub(g_uy, ir.fmul(db_val, uy))
            g_uz = ir.fma(f32_lit(2.0), ir.fmul(db_val, uz), g_uz)
        elif row_idx == 6:
            s3_db = ir.fmul(s3l, db_val)
            g_ux = ir.fma(s3_db, uz, g_ux)
            g_uz = ir.fma(s3_db, ux, g_uz)
        else:
            s3_db = ir.fmul(s3l, db_val)
            g_ux = ir.fma(s3_db, ux, g_ux)
            g_uy = ir.fsub(g_uy, ir.fmul(s3_db, uy))
    scale_u = ir.fma(ir.fneg(ir.dot3(g_ux, g_uy, g_uz, ux, uy, uz)), inv_r, dE_dr)
    ex = ir.fma(scale_u, ux, ir.fmul(g_ux, inv_r))
    ey = ir.fma(scale_u, uy, ir.fmul(g_uy, inv_r))
    ez = ir.fma(scale_u, uz, ir.fmul(g_uz, inv_r))
    upd = [ir.fadd(ap[0], ex), ir.fadd(ap[1], ey), ir.fadd(ap[2], ez)]
    ir.emit(f"  br i1 {ir.icmp('ne', j, atom)}, label %atj, label %em\natj:")
    j3 = ir.imul(j64, "3", "i64")
    for sub_c, ev in enumerate((ex, ey, ez)):
        pj_ptr = ir.tmp("pj")
        idx_j = j3 if sub_c == 0 else ir.iadd(j3, str(sub_c), "i64")
        ir.emit(f"  {pj_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_j}")
        ir.emit(f"  %oa_{sub_c} = atomicrmw fadd ptr addrspace(1) {pj_ptr}, float {ir.fneg(ev)} monotonic, align 4")
    ir.emit("  br label %em\nem:")
    for c in range(3):
        ir.emit(f"  {an[c]} = phi float [ {upd[c]}, %eb ], [ {upd[c]}, %atj ]")
    ir.emit(f"  {k_next} = add i32 {k_phi}, {e_split}\n  br label %lh\nld:")
    s_red = [_shfl_sum_n(ir, ap[c], e_split) for c in range(3)]
    ir.emit(f"  br i1 {ir.iand(ok, ir.icmp('eq', lane, '0'), 'i1')}, label %sti, label %dn\nsti:")
    fb = ir.imul(a64, "3", "i64")
    for c in range(3):
        pi_ptr = ir.tmp("pi")
        idx_i = fb if c == 0 else ir.iadd(fb, str(c), "i64")
        ir.emit(f"  {pi_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_i}")
        ir.emit(f"  %oi_{c} = atomicrmw fadd ptr addrspace(1) {pi_ptr}, float {s_red[c]} monotonic, align 4")
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def emit_integ_coop_ir(fn_name: str, block_n: int = 320, do_skin_check: bool = True) -> tuple:
    """56-SM 1-Kernel Cooperative FP64 `step2 + NH + step1` (`76r, 0B`, 0.00e+00 bit-exact, 100% musaGraph safe!).
    `grid = cdiv(N, block_n) <= 56` -> 100% simultaneously resident on MTT S5000 (56 SMs)!
    For `block_n = 320`: supports up to `56 * 320 = 17,920` atoms at 1 atom/thread (A01-L 15,552 & A08-L 16,384!).
    """
    assert block_n % 32 == 0 and block_n <= 512
    n_w = block_n // 32
    smem_bytes = 35 * 8
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare void @llvm.musa.membar.gl() #2")
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) %pos", "ptr addrspace(1) writeonly %pos_f4",
            "ptr addrspace(1) readonly %center",
            "ptr addrspace(1) %vel", "ptr addrspace(1) %force",
            "ptr addrspace(1) readonly %inv_mass", "ptr addrspace(1) readonly %mass",
            "ptr addrspace(1) readonly %ltype", "ptr addrspace(1) readonly %pos_ref",
            "ptr addrspace(1) %ke_blk", "ptr addrspace(1) %nh",
            "ptr addrspace(1) %done_cnt", "ptr addrspace(1) %gen_flag",
            "ptr addrspace(1) %rebuild",
            "i32 %n_blks", "double %ndof", "double %dt", "double %half_skin_sq",
            "i32 %w0_end", "i32 %w1_end", "i32 %N",
        ],
        maxntidx=block_n,
    )
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    wid = ir.ilshr(tid, "5")
    lane = ir.iand(tid, "31")
    zero64 = f64_lit(0.0)
    z0f = f32_lit(0.0)

    p_gprev_s = ir.tmp("pgps")
    ir.emit(f"  {p_gprev_s} = getelementptr i32, ptr addrspace(3) @global_smem, i32 66")
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %rd_gp, label %p1_go\nrd_gp:")
    gp0 = ir.tmp("gp0")
    ir.emit(f"  {gp0} = load volatile i32, ptr addrspace(1) %gen_flag, align 4")
    ir.emit(f"  store i32 {gp0}, ptr addrspace(3) {p_gprev_s}, align 4\n  br label %p1_go\np1_go:")

    atom = ir.iadd(ir.imul(bid, str(block_n)), tid)
    ok = ir.icmp("slt", atom, "%N")
    ir.emit(f"  br i1 {ok}, label %p1_w, label %p1_o\np1_w:")
    a64 = ir.sext64(atom)
    a3 = ir.imul(a64, "3", "i64")
    a3_1 = ir.iadd(a3, "1", "i64")
    a3_2 = ir.iadd(a3, "2", "i64")
    lt_v = ir.ld_g("%ltype", a64, "i32", 4)
    lt64 = ir.sext64(lt_v)
    hm_v = ir.ld_g("%inv_mass", lt64, "double", 8)
    m_v = ir.ld_g("%mass", lt64, "double", 8)
    fx_v = ir.fpext(ir.ld_g("%force", a3))
    fy_v = ir.fpext(ir.ld_g("%force", a3_1))
    fz_v = ir.fpext(ir.ld_g("%force", a3_2))
    ir.st_g("%force", a3, z0f)
    ir.st_g("%force", a3_1, z0f)
    ir.st_g("%force", a3_2, z0f)
    hfx = ir.dmul(hm_v, fx_v)
    hfy = ir.dmul(hm_v, fy_v)
    hfz = ir.dmul(hm_v, fz_v)
    vx_v = ir.dadd(ir.ld_g("%vel", a3, "double", 8), hfx)
    vy_v = ir.dadd(ir.ld_g("%vel", a3_1, "double", 8), hfy)
    vz_v = ir.dadd(ir.ld_g("%vel", a3_2, "double", 8), hfz)
    mv_k = ir.dmul(m_v, ir.dfma(vz_v, vz_v, ir.dfma(vy_v, vy_v, ir.dmul(vx_v, vx_v))))
    ir.emit("  br label %p1_m\np1_o:\n  br label %p1_m\np1_m:")
    p_lt = ir.tmp("plt")
    p_vx = ir.tmp("pvx")
    p_vy = ir.tmp("pvy")
    p_vz = ir.tmp("pvz")
    p_hfx = ir.tmp("phx")
    p_hfy = ir.tmp("phy")
    p_hfz = ir.tmp("phz")
    p_mv = ir.tmp("pmv")
    ir.emit(f"  {p_lt} = phi i32 [ {lt_v}, %p1_w ], [ 0, %p1_o ]")
    ir.emit(f"  {p_vx} = phi double [ {vx_v}, %p1_w ], [ {zero64}, %p1_o ]")
    ir.emit(f"  {p_vy} = phi double [ {vy_v}, %p1_w ], [ {zero64}, %p1_o ]")
    ir.emit(f"  {p_vz} = phi double [ {vz_v}, %p1_w ], [ {zero64}, %p1_o ]")
    ir.emit(f"  {p_hfx} = phi double [ {hfx}, %p1_w ], [ {zero64}, %p1_o ]")
    ir.emit(f"  {p_hfy} = phi double [ {hfy}, %p1_w ], [ {zero64}, %p1_o ]")
    ir.emit(f"  {p_hfz} = phi double [ {hfz}, %p1_w ], [ {zero64}, %p1_o ]")
    ir.emit(f"  {p_mv} = phi double [ {mv_k}, %p1_w ], [ {zero64}, %p1_o ]")

    wsum = p_mv
    for m in (16, 8, 4, 2, 1):
        wsum = ir.dadd(wsum, _shfl_xor_f64(ir, wsum, m))
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %st_ws, label %ws_sy\nst_ws:")
    ir.st_s(wid, wsum, "double", 8)
    ir.emit("  br label %ws_sy\nws_sy:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %w0_el, label %grid_sy\nw0_el:")
    lt_nw = ir.icmp("ult", tid, str(n_w))
    wv = ir.sel(lt_nw, ir.ld_s(ir.sel(lt_nw, tid, "0", "i32"), "double", 8), zero64, "double")
    p2 = 1
    while p2 < n_w:
        p2 *= 2
    m = p2 // 2
    while m >= 1:
        wv = ir.dadd(wv, _shfl_xor_f64(ir, wv, m))
        m //= 2

    p_islast_s = ir.tmp("pils")
    ir.emit(f"  {p_islast_s} = getelementptr i32, ptr addrspace(3) @global_smem, i32 67")
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %el_t0, label %w0_wait\nel_t0:")
    p_kbw = ir.tmp("pkbw")
    ir.emit(f"  {p_kbw} = getelementptr double, ptr addrspace(1) %ke_blk, i64 {ir.sext64(bid)}")
    ir.emit(f"  store volatile double {wv}, ptr addrspace(1) {p_kbw}, align 8")
    ir.emit("  tail call void @llvm.musa.membar.gl()")
    old_c = ir.tmp("oldc")
    ir.emit(f"  {old_c} = atomicrmw add ptr addrspace(1) %done_cnt, i32 1 monotonic, align 4")
    is_last = ir.icmp("eq", old_c, ir.isub("%n_blks", "1"))
    ir.emit(f"  store i32 {ir.sel(is_last, '1', '0', 'i32')}, ptr addrspace(3) {p_islast_s}, align 4")
    ir.emit("  br label %w0_wait\nw0_wait:")
    il_v = ir.tmp("ilv")
    ir.emit(f"  {il_v} = load i32, ptr addrspace(3) {p_islast_s}, align 4")
    il_b = ir.bitcast(ir.shfl_idx_f32(ir.bitcast(il_v, "i32", "float"), "0"), "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('ne', il_b, '0')}, label %last_w0, label %spin_c\nlast_w0:")
    ir.emit("  tail call void @llvm.musa.membar.gl()\n  br label %klp\nklp:")
    ki = ir.tmp("ki")
    kin = ir.tmp("kin")
    ks = ir.tmp("ks")
    ksn = ir.tmp("ksn")
    ir.emit(f"  {ki} = phi i32 [ {tid}, %last_w0 ], [ {kin}, %klp_b ]")
    ir.emit(f"  {ks} = phi double [ {zero64}, %last_w0 ], [ {ksn}, %klp_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ki, '%n_blks')}, label %klp_b, label %klp_e\nklp_b:")
    p_kbr = ir.tmp("pkbr")
    kv = ir.tmp("kv")
    ir.emit(f"  {p_kbr} = getelementptr double, ptr addrspace(1) %ke_blk, i64 {ir.sext64(ki)}")
    ir.emit(f"  {kv} = load volatile double, ptr addrspace(1) {p_kbr}, align 8")
    ir.emit(f"  {ksn} = fadd double {ks}, {kv}\n  {kin} = add nuw nsw i32 {ki}, 32\n  br label %klp\nklp_e:")
    ktot = ks
    for sh in (16, 8, 4, 2, 1):
        ktot = ir.dadd(ktot, _shfl_xor_f64(ir, ktot, sh))
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %nh_t0, label %grid_sy\nnh_t0:")
    ir.emit("  %zcnt = atomicrmw xchg ptr addrspace(1) %done_cnt, i32 0 monotonic, align 4")
    _emit_nh_2iter_loop(ir, ktot, 32, "nh_pub")
    ir.emit("nh_pub:")
    ir.emit("  tail call void @llvm.musa.membar.gl()")
    gp_cur = ir.tmp("gpc")
    ir.emit(f"  {gp_cur} = load i32, ptr addrspace(3) {p_gprev_s}, align 4")
    gp_nxt = ir.iadd(gp_cur, "1")
    ir.emit(f"  store volatile i32 {gp_nxt}, ptr addrspace(1) %gen_flag, align 4")
    ir.emit("  br label %grid_sy\nspin_c:")
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %spin_ent, label %grid_sy\nspin_ent:")
    gp_w = ir.tmp("gpw")
    ir.emit(f"  {gp_w} = load i32, ptr addrspace(3) {p_gprev_s}, align 4\n  br label %spin_lp\nspin_lp:")
    gf = ir.tmp("gf")
    ir.emit(f"  {gf} = load volatile i32, ptr addrspace(1) %gen_flag, align 4")
    ir.emit(f"  br i1 {ir.icmp('eq', gf, gp_w)}, label %spin_lp, label %spin_dn\nspin_dn:")
    ir.emit("  tail call void @llvm.musa.membar.gl()")
    p_vs_g = ir.tmp("pvsg")
    vs_g = ir.tmp("vsg")
    ir.emit(f"  {p_vs_g} = getelementptr double, ptr addrspace(1) %nh, i64 0")
    ir.emit(f"  {vs_g} = load volatile double, ptr addrspace(1) {p_vs_g}, align 8")
    ir.st_s("32", vs_g, "double", 8)
    ir.emit("  br label %grid_sy\ngrid_sy:")
    ir.syncthreads()

    vscale = ir.ld_s("32", "double", 8)
    cx = ir.ld_g("%center", "0", "double", 8)
    cy = ir.ld_g("%center", "1", "double", 8)
    cz = ir.ld_g("%center", "2", "double", 8)
    ir.emit(f"  br i1 {ok}, label %p2_w, label %dn\np2_w:")
    b64 = ir.sext64(atom)
    b3 = ir.imul(b64, "3", "i64")
    b3_1 = ir.iadd(b3, "1", "i64")
    b3_2 = ir.iadd(b3, "2", "i64")
    vx3 = ir.dfma(p_vx, vscale, p_hfx)
    vy3 = ir.dfma(p_vy, vscale, p_hfy)
    vz3 = ir.dfma(p_vz, vscale, p_hfz)
    x3 = ir.dfma("%dt", vx3, ir.ld_g("%pos", b3, "double", 8))
    y3 = ir.dfma("%dt", vy3, ir.ld_g("%pos", b3_1, "double", 8))
    z3 = ir.dfma("%dt", vz3, ir.ld_g("%pos", b3_2, "double", 8))
    ir.st_g("%vel", b3, vx3, "double", 8)
    ir.st_g("%vel", b3_1, vy3, "double", 8)
    ir.st_g("%vel", b3_2, vz3, "double", 8)
    ir.st_g("%pos", b3, x3, "double", 8)
    ir.st_g("%pos", b3_1, y3, "double", 8)
    ir.st_g("%pos", b3_2, z3, "double", 8)
    ir.st_g4(
        "%pos_f4", ir.ishl(b64, "2", "i64"),
        ir.fptrunc(ir.dsub(x3, cx)), ir.fptrunc(ir.dsub(y3, cy)), ir.fptrunc(ir.dsub(z3, cz)),
        ir.bitcast(p_lt, "i32", "float"),
    )
    if do_skin_check:
        rx = ir.dsub(x3, ir.ld_g("%pos_ref", b3, "double", 8))
        ry = ir.dsub(y3, ir.ld_g("%pos_ref", b3_1, "double", 8))
        rz = ir.dsub(z3, ir.ld_g("%pos_ref", b3_2, "double", 8))
        d2 = ir.dfma(rz, rz, ir.dfma(ry, ry, ir.dmul(rx, rx)))
        ir.emit(f"  br i1 {ir.fcmp('ogt', d2, '%half_skin_sq', 'double')}, label %p2_r, label %dn\np2_r:")
        ir.st_g("%rebuild", "0", "1", "i32", 4)
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    return ir.finish(), block_n, smem_bytes
