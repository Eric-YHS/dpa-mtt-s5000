#!/usr/bin/env python3
"""Stage-2 v9 Self-Contained Native MTGPU Inference Kernels (100% Strict IEEE FP32 + FP64 Integrator, 0B Spill!).

Zero `scratch/` dependency — cleanly packages all verified Wave 19–24 winners for offline Docker AOT build:
  1. `emit_sup_m4_5grp_v9_ir`   : 79r (2 blks/SM) 5-group Pass-1 + SoA ROF + ks=16 MLP + SoA ROBA
                                  (wins G06-S -2.42 us, A08-S -0.73 us, G06-M -7.54 us vs v8 `sup_m8_v8`!)
  2. `emit_sup_m16_2grp_ks2_ir` : 74r (2 blks/SM) 2-group Pass-1 + SoA ROF + 2x4 ks=2 u8 MLP + SoA ROBA
                                  (wins A01-M, A08-M, G06-L in true full-step back-to-back A/B; 3 kernels/step!)
  3. `emit_rfr_m16_2x4_ks2_ir`  : 60r (2 blks/SM) 2x4 ks=2 u6p1 SoA RFR
                                  (wins A01-L 164.98 us & A08-L 172.57 us, -4.7..-4.8 us vs v8 `rfr_m16_v8_soa4`!)
  4. `emit_integ_coop_v9_ir`    : Non-volatile atomicrmw-poll 56-SM Cooperative FP64 Integrator (`block_n=64/320`)
                                  (0.00e+00 bit-exact vs v8, wins G06-L, A01-L, A08-L!)
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mtgpu_ir import MtgpuIR, f32_lit, f64_lit
from emit_nbr_cond_mubin import _emit_cond_guard, _floor_f64_to_i32
from emit_infer_v5 import (
    _ROF_FIT_ROB_ARGS,
    _SUP_30_ARGS,
    DCHI_COEF,
    INV_RC,
    S3,
    _emit_const_setup,
    _extract4_v7,
    _ld_s4,
    _shfl_sum_n,
    _shfl_xor_f64,
    _silu_dsilu,
    _st_s4,
)
from emit_infer_v8 import (
    emit_integ_coop_ir,
    emit_roba_v8_soa_sram,
    emit_rof_v8_soa_sram,
)


def _ld_s2(ir: MtgpuIR, off: str):
    p = ir.tmp("ls2p")
    v = ir.tmp("ls2v")
    e0 = ir.tmp("e0")
    e1 = ir.tmp("e1")
    ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off}")
    ir.emit(f"  {v} = load <2 x float>, ptr addrspace(3) {p}, align 8")
    ir.emit(f"  {e0} = extractelement <2 x float> {v}, i32 0\n  {e1} = extractelement <2 x float> {v}, i32 1")
    return e0, e1


def _st_s2(ir: MtgpuIR, off: str, v0: str, v1: str):
    t0 = ir.tmp("s2a")
    t1 = ir.tmp("s2b")
    p = ir.tmp("ss2p")
    ir.emit(
        f"  {t0} = insertelement <2 x float> undef, float {v0}, i32 0\n"
        f"  {t1} = insertelement <2 x float> {t0}, float {v1}, i32 1"
    )
    ir.emit(
        f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off}\n"
        f"  store <2 x float> {t1}, ptr addrspace(3) {p}, align 8"
    )


def _emit_p1_52reg_gtilde(
    ir: MtgpuIR, tid: str, base_n: str, M: int,
    OFF_MOM: int, OFF_LT: int, OFF_ACT: int, OFF_CELL: int,
):
    """Low-register 5-group Pass-1 (`cell` in SMEM + `s_env = r * INV_RC`):
      - tid 0..127:   10 accs (chi2, chi4, s0[0..7]) + act_aos half-list compaction (`128/M` lanes/atom)
      - tid 128..383: 4x64t unified angular groups (8 accs ONLY per thread, `64/M` lanes/atom)
    Writes `moments[42, M]` directly into SMEM via warp shuffle."""
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")
    lanes_s0 = 128 // M
    sh_s0 = {8: "3", 16: "4", 32: "5"}[lanes_s0]
    lanes_an = 64 // M
    sh_an = {4: "2", 8: "3", 16: "4"}[lanes_an]

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %p1_lc, label %p1_lce\np1_lc:")
    ir.st_s(ir.iadd(str(OFF_CELL), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %p1_lce\np1_lce:")
    ir.syncthreads()

    def cf(k: int):
        return ir.ld_s_const(OFF_CELL + k)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %p1_s0, label %p1_an\np1_s0:")
    la0 = ir.ilshr(tid, sh_s0)
    ln0 = ir.iand(tid, str(lanes_s0 - 1))
    at0 = ir.iadd(base_n, la0)
    ok0 = ir.icmp("slt", at0, "%N")
    sa64_0 = ir.sext64(ir.sel(ok0, at0, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_0, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %st_lt0, label %st_lt0e\nst_lt0:")
    ir.st_s(ir.iadd(str(OFF_LT), la0), ti_f)
    ir.emit("  br label %st_lt0e\nst_lt0e:")
    cnt0 = ir.sel(ok0, ir.ld_g("%nbr_cnt", sa64_0, "i32", 4), "0", "i32")
    rb0 = ir.imul(sa64_0, cap64, "i64")
    tiK0 = ir.imul(ti, "%K")
    ir.emit("  br label %s0_hdr\ns0_hdr:")
    k0 = ir.tmp("k0")
    k0n = ir.tmp("k0n")
    ir.emit(f"  {k0} = phi i32 [ {ln0}, %st_lt0e ], [ {k0n}, %s0_mrg ]")
    a0p = [ir.tmp(f"s0p{c}") for c in range(10)]
    a0n = [ir.tmp(f"s0n{c}") for c in range(10)]
    for c in range(10):
        ir.emit(f"  {a0p[c]} = phi float [ {zero}, %st_lt0e ], [ {a0n[c]}, %s0_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k0, cnt0)}, label %s0_ld, label %s0_done\ns0_ld:")
    pk0 = ir.ld_g("%nbr_aos", ir.iadd(rb0, ir.sext64(k0), "i64"), "i32", 4)
    j0 = ir.iand(pk0, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j0), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %s0_b, label %s0_mrg\ns0_b:")
    px_h = ir.tmp("pxh")
    ir.emit(f"  {px_h} = xor i32 {at0}, {j0}")
    kn_h = ir.tmp("knh")
    ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j0, at0)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j0, at0), kn_h, 'i1')}, label %s0_cp, label %s0_cpe\ns0_cp:")
    pac = ir.tmp("pac")
    asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la0)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(rb0, ir.sext64(asl), "i64"), pk0, "i32", 4)
    ir.emit("  br label %s0_cpe\ns0_cpe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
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
    pb0 = ir.imul(ir.iadd(tiK0, ir.bitcast(tj_f, "float", "i32")), "16")
    sb0 = ir.imul(ir.sext64(k_bin), "32", "i64")
    u0 = [ir.fadd(a0p[0], chi2), ir.fma(chi2, chi2, a0p[1])]
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb0 if c == 0 else ir.iadd(sb0, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb0 if c == 0 else ir.iadd(pb0, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb0, str(c * 2 + 1)))
        u0.append(ir.fadd(a0p[2 + c], ir.fma(gt, sc, ir.fmul(sh, chi))))
    ir.emit("  br label %s0_mrg\ns0_mrg:")
    for c in range(10):
        ir.emit(f"  {a0n[c]} = phi float [ {a0p[c]}, %s0_ld ], [ {u0[c]}, %s0_cpe ]")
    ir.emit(f"  {k0n} = add nuw nsw i32 {k0}, {lanes_s0}\n  br label %s0_hdr\ns0_done:")
    r0 = [ir.shfl_sum32(a0p[c]) if lanes_s0 == 32 else _shfl_sum_n(ir, a0p[c], lanes_s0) for c in range(10)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %s0_sw, label %p1_sy\ns0_sw:")
    for c in range(10):
        ir.st_s(ir.iadd(str(OFF_MOM + c * M), la0), r0[c])
    ir.emit(f"  br i1 {ok0}, label %s0_ac, label %p1_sy\ns0_ac:")
    ir.st_g("%act_cnt", sa64_0, ir.ld_s(ir.iadd(str(OFF_ACT), la0), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_an:")

    # 4 x 64t unified angular groups (8 accs ONLY per thread):
    #   gid=0: ux, uy -> ch 10..17 | gid=1: uz, b2_0 -> ch 18..25
    #   gid=2: b2_1, b2_2 -> ch 26..33 | gid=3: b2_3, b2_4 -> ch 34..41
    t_an = ir.isub(tid, "128")
    gid = ir.ilshr(t_an, "6")
    loc_an = ir.iand(t_an, "63")
    la_a = ir.ilshr(loc_an, sh_an)
    ln_a = ir.iand(loc_an, str(lanes_an - 1))
    at_a = ir.iadd(base_n, la_a)
    ok_a = ir.icmp("slt", at_a, "%N")
    sa64_a = ir.sext64(ir.sel(ok_a, at_a, "0", "i32"))
    xa, ya, za, tia_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_a, "2", "i64"))
    cnt_a = ir.sel(ok_a, ir.ld_g("%nbr_cnt", sa64_a, "i32", 4), "0", "i32")
    rb_a = ir.imul(sa64_a, cap64, "i64")
    tiK_a = ir.imul(ir.bitcast(tia_f, "float", "i32"), "%K")
    is_g0 = ir.icmp("eq", gid, "0")
    is_g1 = ir.icmp("eq", gid, "1")
    is_g2 = ir.icmp("eq", gid, "2")
    ir.emit("  br label %an_hdr\nan_hdr:")
    ka = ir.tmp("ka")
    kan = ir.tmp("kan")
    ir.emit(f"  {ka} = phi i32 [ {ln_a}, %p1_an ], [ {kan}, %an_mrg ]")
    aap = [ir.tmp(f"ap{c}") for c in range(8)]
    aan = [ir.tmp(f"an{c}") for c in range(8)]
    for c in range(8):
        ir.emit(f"  {aap[c]} = phi float [ {zero}, %p1_an ], [ {aan[c]}, %an_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ka, cnt_a)}, label %an_ld, label %an_done\nan_ld:")
    pka = ir.ld_g("%nbr_aos", ir.iadd(rb_a, ir.sext64(ka), "i64"), "i32", 4)
    ja = ir.iand(pka, "8388607")
    sxfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "23"), "7"), "3"))
    syfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "26"), "7"), "3"))
    szfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "29"), "7"), "3"))
    xja, yja, zja, tja_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(ja), "2", "i64"))
    dxa = ir.fsub(ir.fma(szfa, cf(6), ir.fma(syfa, cf(3), ir.fma(sxfa, cf(0), xja))), xa)
    dya = ir.fsub(ir.fma(szfa, cf(7), ir.fma(syfa, cf(4), ir.fma(sxfa, cf(1), yja))), ya)
    dza = ir.fsub(ir.fma(szfa, cf(8), ir.fma(syfa, cf(5), ir.fma(sxfa, cf(2), zja))), za)
    r2a = ir.dot3(dxa, dya, dza, dxa, dya, dza)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2a, zero), ir.fcmp('olt', r2a, f32_lit(36.0)), 'i1')}, label %an_b, label %an_mrg\nan_b:")
    ra = ir.fsqrt(ir.fadd(r2a, f32_lit(1e-14)))
    inv_ra = ir.frcp(ra)
    uxa = ir.fmul(dxa, inv_ra)
    uya = ir.fmul(dya, inv_ra)
    uza = ir.fmul(dza, inv_ra)
    s_ea = ir.fmul(ra, f32_lit(INV_RC))
    u_ea = ir.fsub(f32_lit(1.0), s_ea)
    u2a = ir.fmul(u_ea, u_ea)
    polya = ir.fma(s_ea, ir.fma(s_ea, ir.fma(s_ea, ir.fma(s_ea, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chia = ir.fmul(ir.fmul(u2a, u2a), polya)
    chi2a = ir.fmul(chia, chia)
    bv0 = ir.sel(
        is_g0, uxa,
        ir.sel(is_g1, uza, ir.sel(is_g2, ir.fmul(s3l, ir.fmul(uya, uza)), ir.fmul(s3l, ir.fmul(uxa, uza)))),
    )
    bv1 = ir.sel(
        is_g0, uya,
        ir.sel(
            is_g1, ir.fmul(s3l, ir.fmul(uxa, uya)),
            ir.sel(
                is_g2, ir.fma(f32_lit(1.5), ir.fmul(uza, uza), f32_lit(-0.5)),
                ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxa, uxa), ir.fmul(uya, uya))),
            ),
        ),
    )
    rfa = ir.fmul(ra, "%inv_h")
    kba = ir.fptosi32(rfa)
    k_ba = ir.sel(ir.icmp("slt", kba, nb_m1), kba, nb_m1, "i32")
    ta = ir.fsub(rfa, ir.sitofp32(k_ba))
    pba = ir.imul(ir.iadd(tiK_a, ir.bitcast(tja_f, "float", "i32")), "16")
    sba = ir.imul(ir.sext64(k_ba), "32", "i64")
    ua = [None] * 8
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sba if c == 0 else ir.iadd(sba, str(c * 4), "i64"))
        gt = ir.fma(ta, ir.fma(ta, ir.fma(ta, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pba if c == 0 else ir.iadd(pba, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pba, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chia, ir.fmul(sh, chi2a))
        ua[c] = ir.fma(bv0, pc, aap[c])
        ua[4 + c] = ir.fma(bv1, pc, aap[4 + c])
    ir.emit("  br label %an_mrg\nan_mrg:")
    for c in range(8):
        ir.emit(f"  {aan[c]} = phi float [ {aap[c]}, %an_ld ], [ {ua[c]}, %an_b ]")
    ir.emit(f"  {kan} = add nuw nsw i32 {ka}, {lanes_an}\n  br label %an_hdr\nan_done:")
    ra_red = [_shfl_sum_n(ir, aap[c], lanes_an) for c in range(8)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_a, '0')}, label %an_sw, label %p1_sy\nan_sw:")
    ch_base = ir.iadd("10", ir.ishl(gid, "3"))
    for c in range(8):
        ch_c = ch_base if c == 0 else ir.iadd(ch_base, str(c))
        ir.st_s(ir.iadd(str(OFF_MOM), ir.iadd(ir.imul(ch_c, str(M)), la_a)), ra_red[c])
    ir.emit("  br label %p1_sy\np1_sy:")
    ir.syncthreads()


def emit_sup_m4_5grp_v9_ir(fn_name: str = "sup_m4_5grp_v9") -> tuple[str, int, int]:
    """Low-Reg 4-in-1 `M=4, 384t` (`79r, 0B, 8448B SMEM`, 2 blks/SM) — wins G06-S, A08-S, G06-M!"""
    M = 4
    n_threads = 384
    sh_m = "2"
    stride_buf = 96 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_CELL = 496
    OFF_MOM = 512
    OFF_LT = 680
    OFF_ACT = 688
    OFF_CACHE = 704
    OFF_BUFA = 960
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
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    _emit_p1_52reg_gtilde(ir, tid, base_n, M, OFF_MOM, OFF_LT, OFF_ACT, OFF_CELL)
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

    def mm16_pk(tag, w_arg, src_off, init_r):
        acc = [[zero] * 4 for _ in range(4)]
        xb0 = ir.iadd(str(src_off), k_start4)
        for u in range(6):
            wu = ir.ld_g4(w_arg, w_base if u == 0 else ir.iadd(w_base, str(u * 128), "i64"))
            xm = _ld_s4(ir, xb0 if u == 0 else ir.iadd(xb0, str(u * 4)))
            for j in range(4):
                for m in range(4):
                    acc[j][m] = ir.fmul(wu[j], xm[m]) if u == 0 else ir.fma(wu[j], xm[m], acc[j][m])
        a8 = [
            [ir.fadd(ir.sel(bit3, acc[j + 2][m], acc[j][m]), ir.shfl_xor_f32(ir.sel(bit3, acc[j][m], acc[j + 2][m]), "8")) for m in range(4)]
            for j in range(2)
        ]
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


def _emit_p1_2grp_lowreg_ir(
    ir: MtgpuIR, tid: str, base_n: str, M: int,
    OFF_MOM: int, OFF_LT: int, OFF_ACT: int, OFF_CELL: int,
    split_s0: bool = True,
):
    """Sub-76r 2-group Pass-1 (`16` lanes/atom in `lo`, `8` lanes/atom in `hi`) with `cell` in SMEM
    and SMEM-staged `s0[4..7]` / `a2[m=4]` to break register hoisting -> 2 blks/SM!"""
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")
    lanes_lo = 256 // M
    sh_lo = {16: "4", 32: "5"}[lanes_lo]
    lanes_hi = 128 // M
    sh_hi = {8: "3", 16: "4"}[lanes_hi]

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %p1_lc, label %p1_lce\np1_lc:")
    ir.st_s(ir.iadd(str(OFF_CELL), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %p1_lce\np1_lce:")
    ir.syncthreads()

    def cf(k: int):
        return ir.ld_s_const(OFF_CELL + k)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi\np1_lo:")
    la_lo = ir.ilshr(tid, sh_lo)
    ln_lo = ir.iand(tid, str(lanes_lo - 1))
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
    SCR_S0 = 2240
    if split_s0:
        for k in range(4):
            ir.st_s(ir.iadd(str(SCR_S0 + k * 256), tid), zero)
    n_lo_regs = 18 if split_s0 else 22

    ir.emit("  br label %lo_hdr\nlo_hdr:")
    kp = ir.tmp("k")
    kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {ln_lo}, %st_lt_e ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(n_lo_regs)]
    an = [ir.tmp(f"an{c}") for c in range(n_lo_regs)]
    for c in range(n_lo_regs):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
    px_h = ir.tmp("px")
    ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kh_v = ir.tmp("kh")
    ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kh_v, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
    pa = ir.tmp("pac")
    sl = ir.tmp("asl")
    ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(sl), "i64"), pk, "i32", 4)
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
    pb = ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16")
    sb = ir.imul(ir.sext64(k_bin), "32", "i64")
    ul = [ir.fadd(ap[0], chi2), ir.fma(chi2, chi2, ap[1])] + [None] * (n_lo_regs - 2)
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb if c == 0 else ir.iadd(sb, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb if c == 0 else ir.iadd(pb, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb, str(c * 2 + 1)))
        phi_c = ir.fma(gt, sc, ir.fmul(sh, chi))
        ul[2 + c] = ir.fadd(ap[2 + c], phi_c)
        pc = ir.fmul(phi_c, chi)
        base_a1 = 6 if split_s0 else 10
        ul[base_a1 + c] = ir.fma(ux, pc, ap[base_a1 + c])
        ul[base_a1 + 4 + c] = ir.fma(uy, pc, ap[base_a1 + 4 + c])
        ul[base_a1 + 8 + c] = ir.fma(uz, pc, ap[base_a1 + 8 + c])
    if split_s0:
        ir.emit("  br label %s0h_lp\ns0h_lp:")
        c4 = ir.tmp("c4")
        c4n = ir.tmp("c4n")
        ir.emit(f"  {c4} = phi i32 [ 0, %lo_cpe ], [ {c4n}, %s0h_lp ]")
        c4_p4 = ir.iadd(c4, "4")
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", ir.iadd(sb, ir.ishl(ir.zext64(c4_p4), "2", "i64"), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        c2i = ir.ishl(c4_p4, "1")
        sc = ir.ld_s(ir.iadd(pb, c2i))
        sh = ir.ld_s(ir.iadd(pb, ir.iadd(c2i, "1")))
        so = ir.iadd(str(SCR_S0), ir.iadd(ir.ishl(c4, "8"), tid))
        ir.st_s(so, ir.fadd(ir.ld_s(so), ir.fma(gt, sc, ir.fmul(sh, chi))))
        ir.emit(f"  {c4n} = add nuw nsw i32 {c4}, 1")
        ir.emit(f"  br i1 {ir.icmp('ult', c4n, '4')}, label %s0h_lp, label %lo_mrg")
        src_lo_done = "%s0h_lp"
    else:
        for c in range(4, 8):
            c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", ir.iadd(sb, str(c * 4), "i64"))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
            sc = ir.ld_s(ir.iadd(pb, str(c * 2)))
            sh = ir.ld_s(ir.iadd(pb, str(c * 2 + 1)))
            ul[2 + c] = ir.fadd(ap[2 + c], ir.fma(gt, sc, ir.fmul(sh, chi)))
        ir.emit("  br label %lo_mrg")
        src_lo_done = "%lo_cpe"
    ir.emit("lo_mrg:")
    for c in range(n_lo_regs):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {ul[c]}, {src_lo_done} ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {lanes_lo}\n  br label %lo_hdr\nlo_done:")
    r_lo = [ir.shfl_sum32(ap[c]) if lanes_lo == 32 else _shfl_sum_n(ir, ap[c], lanes_lo) for c in range(n_lo_regs)]
    if split_s0:
        r_s0h = [
            ir.shfl_sum32(ir.ld_s(ir.iadd(str(SCR_S0 + k * 256), tid))) if lanes_lo == 32
            else _shfl_sum_n(ir, ir.ld_s(ir.iadd(str(SCR_S0 + k * 256), tid)), lanes_lo)
            for k in range(4)
        ]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
    if split_s0:
        for c in range(6):
            ir.st_s(ir.iadd(str(OFF_MOM + c * M), la_lo), r_lo[c])
        for k in range(4):
            ir.st_s(ir.iadd(str(OFF_MOM + (6 + k) * M), la_lo), r_s0h[k])
        for c in range(12):
            ir.st_s(ir.iadd(str(OFF_MOM + (10 + c) * M), la_lo), r_lo[6 + c])
    else:
        for c in range(22):
            ir.st_s(ir.iadd(str(OFF_MOM + c * M), la_lo), r_lo[c])
    ir.emit(f"  br i1 {ok_lo}, label %lo_ac, label %p1_sy\nlo_ac:")
    ir.st_g("%act_cnt", sa64_lo, ir.ld_s(ir.iadd(str(OFF_ACT), la_lo), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_hi:")

    t_hi = ir.isub(tid, "256")
    la_hi = ir.ilshr(t_hi, sh_hi)
    ln_hi = ir.iand(t_hi, str(lanes_hi - 1))
    at_hi = ir.iadd(base_n, la_hi)
    ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64")
    tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    SCR_HI = 3264
    if split_s0:
        for k in range(4):
            ir.st_s(ir.iadd(str(SCR_HI + k * 128), t_hi), zero)
    n_hi_regs = 16 if split_s0 else 20
    ir.emit("  br label %hi_hdr\nhi_hdr:")
    kh = ir.tmp("kh")
    khn = ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {ln_hi}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"ah{c}") for c in range(n_hi_regs)]
    ahn = [ir.tmp(f"ahn{c}") for c in range(n_hi_regs)]
    for c in range(n_hi_regs):
        ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4)
    jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, cf(6), ir.fma(syfh, cf(3), ir.fma(sxfh, cf(0), xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, cf(7), ir.fma(syfh, cf(4), ir.fma(sxfh, cf(1), yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, cf(8), ir.fma(syfh, cf(5), ir.fma(sxfh, cf(2), zjh))), zh)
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
    pbh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16")
    sbh = ir.imul(ir.sext64(k_bh), "32", "i64")
    b2h = [
        ir.fmul(s3l, ir.fmul(uxh, uyh)),
        ir.fmul(s3l, ir.fmul(uyh, uzh)),
        ir.fma(f32_lit(1.5), ir.fmul(uzh, uzh), f32_lit(-0.5)),
        ir.fmul(s3l, ir.fmul(uxh, uzh)),
        ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
    ]
    uh = [None] * n_hi_regs
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sbh if c == 0 else ir.iadd(sbh, str(c * 4), "i64"))
        gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pbh if c == 0 else ir.iadd(pbh, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pbh, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h))
        for m in range(4 if split_s0 else 5):
            uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
        if split_s0:
            soh = ir.iadd(str(SCR_HI + c * 128), t_hi)
            ir.st_s(soh, ir.fma(b2h[4], pc, ir.ld_s(soh)))
    ir.emit("  br label %hi_mrg\nhi_mrg:")
    for c in range(n_hi_regs):
        ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, {lanes_hi}\n  br label %hi_hdr\nhi_done:")
    r_hi = [_shfl_sum_n(ir, ah[c], lanes_hi) for c in range(n_hi_regs)]
    if split_s0:
        r_m4 = [_shfl_sum_n(ir, ir.ld_s(ir.iadd(str(SCR_HI + k * 128), t_hi)), lanes_hi) for k in range(4)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_hi, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
    for c in range(n_hi_regs):
        ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * M), la_hi), r_hi[c])
    if split_s0:
        for k in range(4):
            ir.st_s(ir.iadd(str(OFF_MOM + (38 + k) * M), la_hi), r_m4[k])
    ir.emit("  br label %p1_sy\np1_sy:")
    ir.syncthreads()


def emit_sup_m16_2grp_ks2_ir(fn_name: str = "sup_m16_2grp_ks2_u8", split_s0: bool = True, unroll: int = 8) -> tuple[str, int, int]:
    """Sub-76r 4-in-1 `M=16, 384t` (`74r, 0B, 33536B SMEM`, 2 blks/SM) — wins A01-M, A08-M, G06-L!"""
    M = 16
    n_threads = 384
    sh_m = "4"
    stride_buf = 96 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE, OFF_CELL = 296, 366, 436, 496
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
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    _emit_p1_2grp_lowreg_ir(ir, tid, base_n, M, OFF_MOM, OFF_LT, OFF_ACT, OFF_CELL, split_s0=split_s0)
    emit_rof_v8_soa_sram(ir, ir.tid_x(), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "7")
        ks = ir.iand(ir.ilshr(t, "3"), "1")
        cg = ir.ilshr(t, "4")
        c_out0 = ir.iadd(ir.ishl(cg, "2"), ir.ishl(ks, "1"))
        m0 = ir.ishl(mg, "1")
        return t, mg, ks, cg, m0, c_out0

    def st_my(buf, v_c0, v_c1, sync=True):
        _, _, _, _, m0, c_out0 = _idx()
        o0 = ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out0, "4"), m0))
        _st_s2(ir, o0, v_c0[0], v_c0[1])
        _st_s2(ir, ir.iadd(o0, "16"), v_c1[0], v_c1[1])
        if sync:
            ir.syncthreads()

    def ld_my(buf):
        _, _, _, _, m0, c_out0 = _idx()
        o0 = ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out0, "4"), m0))
        return list(_ld_s2(ir, o0)), list(_ld_s2(ir, ir.iadd(o0, "16")))

    def ld_b2(ptr):
        _, _, _, _, _, c_out0 = _idx()
        c64 = ir.zext64(c_out0)
        return ir.ld_g(ptr, c64), ir.ld_g(ptr, ir.iadd(c64, "1", "i64"))

    def mm(tag, w_arg, K, src_buf):
        t, mg, ks, cg, m0, _ = _idx()
        w_id = ir.ilshr(t, "5")
        csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "1"), ks), "2")
        sb = OFF_BUFA + src_buf * stride_buf
        chunk = K // 2
        u_eff = min(unroll, chunk)
        while chunk % u_eff != 0:
            u_eff -= 1
        n_iters = chunk // u_eff
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 16)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")
        xoff0 = ir.iadd(str(sb), ir.iadd(ir.ishl(ks, "4"), m0))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp, itn = f"%{tag}_it", f"%{tag}_itn"
        wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"
        xop, xon = f"%{tag}_xo", f"%{tag}_xon"
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        ap2 = [[f"%{tag}_p_{j}_{m}" for m in range(2)] for j in range(4)]
        an2 = [[f"%{tag}_n_{j}_{m}" for m in range(2)] for j in range(4)]
        for j in range(4):
            for m in range(2):
                ir.emit(f"  {ap2[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an2[j][m]}, %{tag}_lp ]")

        def ld_wp(u_i):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 16}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return _extract4_v7(ir, v)

        def ld_xp(u_i):
            return _ld_s2(ir, xop if u_i == 0 else ir.iadd(xop, str(u_i * 32)))

        cur = [list(r) for r in ap2]
        wbuf = {0: ld_wp(0)}
        for u in range(u_eff):
            if u + 1 < u_eff:
                wbuf[u + 1] = ld_wp(u + 1)
            wu = wbuf[u]
            xm = ld_xp(u)
            nxt = [[None] * 2 for _ in range(4)]
            for j in range(4):
                for m in range(2):
                    ov = an2[j][m] if u == u_eff - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 16}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 32}\n  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x()
        bit0 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "3"), "1"), "0")
        c0_o, c1_o = [], []
        for m in range(2):
            c0_o.append(ir.fadd(ir.sel(bit0, an2[2][m], an2[0][m]), ir.shfl_xor_f32(ir.sel(bit0, an2[0][m], an2[2][m]), "8")))
            c1_o.append(ir.fadd(ir.sel(bit0, an2[3][m], an2[1][m]), ir.shfl_xor_f32(ir.sel(bit0, an2[1][m], an2[3][m]), "8")))
        return c0_o, c1_o

    z0a, z0b = mm("l0", "%w0", 72, 0)
    b0a, b0b = ld_b2("%b0")
    h0a, ds0a = zip(*[_silu_dsilu(ir, ir.fadd(v, b0a)) for v in z0a])
    h0b, ds0b = zip(*[_silu_dsilu(ir, ir.fadd(v, b0b)) for v in z0b])
    st_my(1, list(h0a), list(h0b), False)
    st_my(2, list(ds0a), list(ds0b), True)
    z1a, z1b = mm("l1", "%w1", 96, 1)
    b1a, b1b = ld_b2("%b1")
    h0ra, h0rb = ld_my(1)
    h1a, ds1a = zip(*[(ir.fadd(h0ra[i], s), ds) for i, (s, ds) in enumerate([_silu_dsilu(ir, ir.fadd(z1a[i], b1a)) for i in range(2)])])
    h1b, ds1b = zip(*[(ir.fadd(h0rb[i], s), ds) for i, (s, ds) in enumerate([_silu_dsilu(ir, ir.fadd(z1b[i], b1b)) for i in range(2)])])
    st_my(0, list(h1a), list(h1b), False)
    st_my(3, list(ds1a), list(ds1b), True)
    z2a, z2b = mm("l2", "%w2", 96, 0)
    b2a, b2b = ld_b2("%b2")
    w3a, w3b = ld_b2("%w3")
    st_my(
        1,
        [ir.fmul(w3a, _silu_dsilu(ir, ir.fadd(z2a[i], b2a))[1]) for i in range(2)],
        [ir.fmul(w3b, _silu_dsilu(ir, ir.fadd(z2b[i], b2b))[1]) for i in range(2)],
        True,
    )
    t2a, t2b = mm("b2", "%w2T", 96, 1)
    w3a2, w3b2 = ld_b2("%w3")
    ds1ra, ds1rb = ld_my(3)
    dh1a = [ir.fadd(w3a2, t2a[i]) for i in range(2)]
    dh1b = [ir.fadd(w3b2, t2b[i]) for i in range(2)]
    st_my(3, dh1a, dh1b, False)
    st_my(
        0,
        [ir.fmul(dh1a[i], ds1ra[i]) for i in range(2)],
        [ir.fmul(dh1b[i], ds1rb[i]) for i in range(2)],
        True,
    )
    t1a, t1b = mm("b1", "%w1T", 96, 0)
    dh1ra, dh1rb = ld_my(3)
    ds0ra, ds0rb = ld_my(2)
    st_my(
        1,
        [ir.fmul(ir.fadd(dh1ra[i], t1a[i]), ds0ra[i]) for i in range(2)],
        [ir.fmul(ir.fadd(dh1rb[i], t1b[i]), ds0rb[i]) for i in range(2)],
        True,
    )
    dda, ddb = mm("b0", "%w0T", 96, 1)
    st_my(0, dda, ddb, True)
    emit_roba_v8_soa_sram(ir, ir.tid_x(), ir.ishl(ir.ctaid_x(), sh_m), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUF2, OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def _emit_rfr_preload(
    ir: MtgpuIR, M: int, sh_m: str,
    OFF_WA1: int, OFF_WA2: int, OFF_WP2: int,
    OFF_MEAN: int, OFF_ISTD: int, OFF_TE: int,
    OFF_LT: int, OFF_BUFB: int, OFF_MOM_SAVE: int,
):
    zero = f32_lit(0.0)
    tid0 = ir.tid_x()
    tid64_0 = ir.zext64(tid0)
    base_n = ir.ishl(ir.ctaid_x(), sh_m)
    n64 = ir.sext64("%N")
    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("rc")
        le = ir.lbl("rce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid0, str(n_el))}, label %{lt}, label %{le}\n{lt}:")
        v = ir.ld_g(src_ptr, tid64_0)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid0, "2"), ir.iand(tid0, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid0, str(dst)), v)
        ir.emit(f"  br label %{le}\n{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid0, '70')}, label %rc_ms, label %rc_te_chk\nrc_ms:")
    ir.st_s(ir.iadd(tid0, str(OFF_MEAN)), ir.ld_g("%mean", tid64_0))
    ir.st_s(ir.iadd(tid0, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64_0))
    ir.emit("  br label %rc_te_chk\nrc_te_chk:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid0, ir.ishl('%K', '3'))}, label %rc_te, label %rc_lt_c\nrc_te:")
    ir.st_s(ir.iadd(tid0, str(OFF_TE)), ir.ld_g("%te", tid64_0))
    ir.emit("  br label %rc_lt_c\nrc_lt_c:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid0, str(M))}, label %rc_lt, label %rc_mom\nrc_lt:")
    at_lt = ir.iadd(base_n, tid0)
    ok_lt = ir.icmp("slt", at_lt, "%N")
    lt_v = ir.sel(ok_lt, ir.ld_g("%ltype", ir.sext64(ir.sel(ok_lt, at_lt, "0", "i32")), "i32", 4), "0", "i32")
    ir.st_s(ir.iadd(str(OFF_LT), tid0), ir.bitcast(lt_v, "i32", "float"))
    ir.emit("  br label %rc_mom\nrc_mom:")
    tot_m = 42 * M
    sav_m = 22 * M
    m_mask = str(M - 1)
    for pass_i in range(0, tot_m, 384):
        ti_m = tid0 if pass_i == 0 else ir.iadd(tid0, str(pass_i))
        lt_m = ir.lbl("rm")
        le_m = ir.lbl("rme")
        if pass_i + 384 > tot_m:
            ir.emit(f"  br i1 {ir.icmp('ult', ti_m, str(tot_m))}, label %{lt_m}, label %{le_m}\n{lt_m}:")
        ch_m = ir.ilshr(ti_m, sh_m)
        la_m = ir.iand(ti_m, m_mask)
        at_m = ir.iadd(base_n, la_m)
        ok_m = ir.icmp("slt", at_m, "%N")
        mv = ir.sel(
            ok_m,
            ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_m), n64, "i64"), ir.sext64(ir.sel(ok_m, at_m, "0", "i32")), "i64")),
            zero,
        )
        ir.st_s(ir.iadd(str(OFF_BUFB), ti_m), mv)
        if pass_i < sav_m:
            lt_s = ir.lbl("rms")
            le_s = ir.lbl("rmse")
            ir.emit(f"  br i1 {ir.icmp('ult', ti_m, str(sav_m))}, label %{lt_s}, label %{le_s}\n{lt_s}:")
            ir.st_s(ir.iadd(str(OFF_MOM_SAVE), ti_m), mv)
            ir.emit(f"  br label %{le_s}\n{le_s}:")
        if pass_i + 384 > tot_m:
            ir.emit(f"  br label %{le_m}\n{le_m}:")
    ir.syncthreads()


def emit_rfr_m16_2x4_ks2_ir(fn_name: str = "rfr_2x4_ks2_u6p1", unroll: int = 6, pf_w: int = 1) -> tuple[str, int, int]:
    """60r SoA `ROF + 6-layer MLP (2x4 ks=2) + ROBA` (`M=16, 384t, 0B spill, K<=8 safe`) — wins A01-L & A08-L!"""
    M = 16
    n_threads = 384
    sh_m = "4"
    stride_buf = 96 * M
    OFF_BUFA = 0
    OFF_BUFB = stride_buf
    OFF_CACHE = 4 * stride_buf
    OFF_C = OFF_CACHE + 64 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    # Leave 76 floats (180..255) for OFF_TE so up to K=9 types never overlap OFF_LT!
    OFF_LT = OFF_C + 256
    OFF_MOM_SAVE = OFF_C + 272
    smem_bytes = (OFF_MOM_SAVE + 22 * M) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    zero = f32_lit(0.0)
    base_n = ir.ishl(ir.ctaid_x(), sh_m)
    _emit_rfr_preload(ir, M, sh_m, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_LT, OFF_BUFB, OFF_MOM_SAVE)
    emit_rof_v8_soa_sram(ir, ir.tid_x(), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_LT)

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "7")
        ks = ir.iand(ir.ilshr(t, "3"), "1")
        cg = ir.ilshr(t, "4")
        c_out0 = ir.iadd(ir.ishl(cg, "2"), ir.ishl(ks, "1"))
        m0 = ir.ishl(mg, "1")
        return t, mg, ks, cg, m0, c_out0

    def st_my(buf, v_c0, v_c1, sync=True):
        _, _, _, _, m0, c_out0 = _idx()
        o0 = ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out0, "4"), m0))
        _st_s2(ir, o0, v_c0[0], v_c0[1])
        _st_s2(ir, ir.iadd(o0, "16"), v_c1[0], v_c1[1])
        if sync:
            ir.syncthreads()

    def ld_my(buf):
        _, _, _, _, m0, c_out0 = _idx()
        o0 = ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out0, "4"), m0))
        return list(_ld_s2(ir, o0)), list(_ld_s2(ir, ir.iadd(o0, "16")))

    def ld_b2(ptr):
        _, _, _, _, _, c_out0 = _idx()
        c64 = ir.zext64(c_out0)
        return ir.ld_g(ptr, c64), ir.ld_g(ptr, ir.iadd(c64, "1", "i64"))

    def mm(tag, w_arg, K, src_buf):
        t, mg, ks, cg, m0, _ = _idx()
        w_id = ir.ilshr(t, "5")
        csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "1"), ks), "2")
        sb = OFF_BUFA + src_buf * stride_buf
        chunk = K // 2
        u_eff = min(unroll, chunk)
        while chunk % u_eff != 0:
            u_eff -= 1
        n_iters = chunk // u_eff
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 16)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")
        xoff0 = ir.iadd(str(sb), ir.iadd(ir.ishl(ks, "4"), m0))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp, itn = f"%{tag}_it", f"%{tag}_itn"
        wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"
        xop, xon = f"%{tag}_xo", f"%{tag}_xon"
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        ap2 = [[f"%{tag}_p_{j}_{m}" for m in range(2)] for j in range(4)]
        an2 = [[f"%{tag}_n_{j}_{m}" for m in range(2)] for j in range(4)]
        for j in range(4):
            for m in range(2):
                ir.emit(f"  {ap2[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an2[j][m]}, %{tag}_lp ]")

        def ld_wp(u_i):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 16}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return _extract4_v7(ir, v)

        def ld_xp(u_i):
            return _ld_s2(ir, xop if u_i == 0 else ir.iadd(xop, str(u_i * 32)))

        cur = [list(r) for r in ap2]
        wbuf = {k: ld_wp(k) for k in range(min(pf_w, u_eff))}
        for u in range(u_eff):
            if u + pf_w < u_eff:
                wbuf[u + pf_w] = ld_wp(u + pf_w)
            wu = wbuf[u]
            xm = ld_xp(u)
            nxt = [[None] * 2 for _ in range(4)]
            for j in range(4):
                for m in range(2):
                    ov = an2[j][m] if u == u_eff - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 16}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 32}\n  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x()
        bit0 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "3"), "1"), "0")
        c0_o, c1_o = [], []
        for m in range(2):
            c0_o.append(ir.fadd(ir.sel(bit0, an2[2][m], an2[0][m]), ir.shfl_xor_f32(ir.sel(bit0, an2[0][m], an2[2][m]), "8")))
            c1_o.append(ir.fadd(ir.sel(bit0, an2[3][m], an2[1][m]), ir.shfl_xor_f32(ir.sel(bit0, an2[1][m], an2[3][m]), "8")))
        return c0_o, c1_o

    z0a, z0b = mm("l0", "%w0", 72, 0)
    b0a, b0b = ld_b2("%b0")
    h0a, ds0a = zip(*[_silu_dsilu(ir, ir.fadd(v, b0a)) for v in z0a])
    h0b, ds0b = zip(*[_silu_dsilu(ir, ir.fadd(v, b0b)) for v in z0b])
    st_my(1, list(h0a), list(h0b), False)
    st_my(2, list(ds0a), list(ds0b), True)
    z1a, z1b = mm("l1", "%w1", 96, 1)
    b1a, b1b = ld_b2("%b1")
    h0ra, h0rb = ld_my(1)
    h1a, ds1a = zip(*[(ir.fadd(h0ra[i], s), ds) for i, (s, ds) in enumerate([_silu_dsilu(ir, ir.fadd(z1a[i], b1a)) for i in range(2)])])
    h1b, ds1b = zip(*[(ir.fadd(h0rb[i], s), ds) for i, (s, ds) in enumerate([_silu_dsilu(ir, ir.fadd(z1b[i], b1b)) for i in range(2)])])
    st_my(0, list(h1a), list(h1b), False)
    st_my(3, list(ds1a), list(ds1b), True)
    z2a, z2b = mm("l2", "%w2", 96, 0)
    b2a, b2b = ld_b2("%b2")
    w3a, w3b = ld_b2("%w3")
    st_my(
        1,
        [ir.fmul(w3a, _silu_dsilu(ir, ir.fadd(z2a[i], b2a))[1]) for i in range(2)],
        [ir.fmul(w3b, _silu_dsilu(ir, ir.fadd(z2b[i], b2b))[1]) for i in range(2)],
        True,
    )
    t2a, t2b = mm("b2", "%w2T", 96, 1)
    w3a2, w3b2 = ld_b2("%w3")
    ds1ra, ds1rb = ld_my(3)
    dh1a = [ir.fadd(w3a2, t2a[i]) for i in range(2)]
    dh1b = [ir.fadd(w3b2, t2b[i]) for i in range(2)]
    st_my(0, [ir.fmul(dh1a[i], ds1ra[i]) for i in range(2)], [ir.fmul(dh1b[i], ds1rb[i]) for i in range(2)], False)
    st_my(3, dh1a, dh1b, True)
    t1a, t1b = mm("b1", "%w1T", 96, 0)
    dh1ra, dh1rb = ld_my(3)
    ds0ra, ds0rb = ld_my(2)
    st_my(
        1,
        [ir.fmul(ir.fadd(dh1ra[i], t1a[i]), ds0ra[i]) for i in range(2)],
        [ir.fmul(ir.fadd(dh1rb[i], t1b[i]), ds0rb[i]) for i in range(2)],
        True,
    )
    dd0a, dd0b = mm("b0", "%w0T", 96, 1)
    st_my(0, dd0a, dd0b, True)
    emit_roba_v8_soa_sram(ir, ir.tid_x(), base_n, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUFA + 2 * stride_buf, OFF_MOM_SAVE)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_integ_coop_v9_ir(fn_name: str, block_n: int = 320, do_skin_check: bool = True) -> tuple[str, int, int]:
    """Non-volatile atomicrmw-poll 56-SM Cooperative FP64 Integrator (bit-exact vs v8, -2.1..-3.6 us on L-scales!)."""
    ir_txt, bx, sm = emit_integ_coop_ir(fn_name, block_n=block_n, do_skin_check=do_skin_check)
    ir_txt = ir_txt.replace(
        "load volatile i32, ptr addrspace(1) %gen_flag, align 4",
        "atomicrmw add ptr addrspace(1) %gen_flag, i32 0 monotonic, align 4",
    )
    ir_txt = ir_txt.replace(
        "store volatile i32 ",
        "%_xchg_gf = atomicrmw xchg ptr addrspace(1) %gen_flag, i32 ",
    )
    lines = []
    for ln in ir_txt.splitlines():
        if "%_xchg_gf = atomicrmw xchg ptr addrspace(1) %gen_flag, i32 " in ln:
            val = ln.split(", i32 ")[1].split(",")[0].strip()
            lines.append(f"  %_xchg_gf = atomicrmw xchg ptr addrspace(1) %gen_flag, i32 {val} monotonic, align 4")
        elif "store volatile double " in ln:
            lines.append(ln.replace("store volatile double ", "store double "))
        elif "load volatile double, " in ln:
            lines.append(ln.replace("load volatile double, ", "load double, "))
        else:
            lines.append(ln)
    return "\n".join(lines) + "\n", bx, sm


# =============================================================================
# Stage-2 v10 Breakthrough Kernels (Wave-26 verified, 0B spill, strict IEEE FP32!):
#   1. `emit_p1_v10_ec_ir`          : Pass-1 writing compact half-list `act_aos = j|(tj<<23)` + `act_edge = (ux,uy,uz,r)`
#   2. `emit_p2s_v10_ec_ir`         : Edge-cached Pass-2 (`157r, 0B`, ZERO pos_f4[j] gather, ZERO cell regs, ZERO fsqrt!)
#   3. `emit_rfr_m16_1x4_ks1_ir`    : ZERO-shuffle `1x4 ks=1` SoA RFR (`57r, 0B`, A01-L -6.1 us & A08-L -5.2 us!)
#   4. `emit_sup_m4_5grp_v10_ec_ir` : `sup_m4_5grp_v9` + compact `act_edge` output (G06-S & G06-M!)
#   5. `emit_sup_m16_2grp_ks2_ec_ir`: `sup_m16_2grp_ks2` + compact `act_edge` output (A01-M, A08-M, G06-L!)
# =============================================================================

def _st_g4(ir: MtgpuIR, ptr: str, idx64: str, v0: str, v1: str, v2: str, v3: str):
    t0 = ir.tmp("v4a")
    t1 = ir.tmp("v4b")
    t2 = ir.tmp("v4c")
    t3 = ir.tmp("v4d")
    gp = ir.tmp("gp4")
    ir.emit(
        f"  {t0} = insertelement <4 x float> undef, float {v0}, i32 0\n"
        f"  {t1} = insertelement <4 x float> {t0}, float {v1}, i32 1\n"
        f"  {t2} = insertelement <4 x float> {t1}, float {v2}, i32 2\n"
        f"  {t3} = insertelement <4 x float> {t2}, float {v3}, i32 3\n"
        f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n"
        f"  store <4 x float> {t3}, ptr addrspace(1) {gp}, align 16"
    )


def emit_p1_v10_ec_ir(fn_name: str = "p1_v10_ec_cr", cell_in_smem: bool = False) -> tuple[str, int, int]:
    """Pass-1 writing compact half-list `act_aos = j|(tj<<23)` + `act_edge = (ux,uy,uz,r)` (`132r/122r, 0B`)!"""
    block_threads = 128
    cell_s_off = 256
    act_s_off = 272
    mom_s_off = 288
    smem_bytes = (mom_s_off + 42 * 16) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_packed", "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %act_aos",
        "ptr addrspace(1) writeonly %act_edge", "ptr addrspace(1) writeonly %act_cnt",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi = ir.tmp("pfi")
    pfin = ir.tmp("pfin")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, %entry ], [ {pfin}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_b, label %pf_e\npf_b:")
    ir.st_s(pfi, ir.ld_g("%pf_packed", ir.sext64(pfi)))
    ir.emit(f"  {pfin} = add nuw nsw i32 {pfi}, 128\n  br label %pf_lp\npf_e:")
    if cell_in_smem:
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc, label %lce\nlc:")
        ir.st_s(ir.iadd(str(cell_s_off), tid), ir.ld_g("%cell", ir.zext64(tid)))
        ir.emit("  br label %lce\nlce:")
    else:
        cell_r = [ir.ld_g("%cell", str(k)) for k in range(9)]
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '16')}, label %za, label %zae\nza:")
    ir.st_s(ir.iadd(str(act_s_off), tid), "0", "i32", 4)
    ir.emit("  br label %zae\nzae:")
    ir.syncthreads()

    la = ir.ilshr(tid, "3")
    lane = ir.iand(tid, "7")
    atom = ir.iadd(ir.imul(bid, "16"), la)
    a64 = ir.sext64(atom)
    n64 = ir.sext64("%N")
    ok = ir.icmp("slt", atom, "%N")
    sa64 = ir.sel(ok, a64, "0", "i64")
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    cnt = ir.sel(ok, ir.ld_g("%nbr_cnt", sa64, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64")
    tiK = ir.imul(ti, "%K")
    nb_m1 = ir.isub("%N_BINS", "1")
    cf = (lambda k: ir.ld_s_const(cell_s_off + k)) if cell_in_smem else (lambda k: cell_r[k])

    ir.emit("  br label %lh\nlh:")
    kp = ir.tmp("k")
    kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {lane}, %zae ], [ {kn}, %em ]")
    ap = [ir.tmp(f"a{c}") for c in range(42)]
    an = [ir.tmp(f"an{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %zae ], [ {an[c]}, %em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt)}, label %el, label %ld\nel:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %eb, label %em\neb:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r)
    uy = ir.fmul(dy, inv_r)
    uz = ir.fmul(dz, inv_r)
    tj = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("px")
    ir.emit(f"  {px_h} = xor i32 {atom}, {j}")
    kh_v = ir.tmp("kh")
    ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j, atom)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, atom), kh_v, 'i1')}, label %cp, label %cpe\ncp:")
    pa = ir.tmp("pac")
    sl = ir.tmp("asl")
    ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(act_s_off), la)}")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
    e_idx = ir.iadd(row_base, ir.sext64(sl), "i64")
    ir.st_g("%act_aos", e_idx, ir.ior(j, ir.ishl(tj, "23"), "i32"), "i32", 4)
    _st_g4(ir, "%act_edge", ir.ishl(e_idx, "2", "i64"), ux, uy, uz, r)
    ir.emit("  br label %cpe\ncpe:")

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
    pb_b = ir.imul(ir.iadd(tiK, tj), "16")
    sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    b_all = [
        ux, uy, uz,
        ir.fmul(s3l, ir.fmul(ux, uy)), ir.fmul(s3l, ir.fmul(uy, uz)),
        ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5)),
        ir.fmul(s3l, ir.fmul(ux, uz)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy))),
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
            lt, le = ir.lbl("wbt"), ir.lbl("wbe")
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



def emit_p2s_v10_ec_ir(fn_name: str, e_split: int = 8, block_threads: int = 128) -> tuple[str, int, int]:
    """Edge-Cached Pass-2 Symmetric (`157r, 0B`): ZERO `pos_f4[j]` gathers, ZERO `cell` regs, ZERO PBC, ZERO `fsqrt`!"""
    atoms_per_blk = block_threads // e_split
    sh = {4: "2", 8: "3", 16: "4", 32: "5"}[e_split]
    dm_off = 256
    smem_bytes = (dm_off + atoms_per_blk * 44) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %ltype",
        "ptr addrspace(1) readonly %act_aos", "ptr addrspace(1) readonly %act_edge",
        "ptr addrspace(1) readonly %act_cnt",
        "ptr addrspace(1) readonly %sp_packed", "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) readonly %dm_aos", "ptr addrspace(1) %force",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero32 = f32_lit(0.0)
    s3l = f32_lit(S3)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi = ir.tmp("pfi")
    pfin = ir.tmp("pfin")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, %entry ], [ {pfin}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_b, label %pf_e\npf_b:")
    ir.st_s(pfi, ir.ld_g("%pf_packed", ir.sext64(pfi)))
    ir.emit(f"  {pfin} = add nuw nsw i32 {pfi}, {block_threads}\n  br label %pf_lp\npf_e:")

    la = ir.ilshr(tid, sh)
    lane = ir.iand(tid, str(e_split - 1))
    atom = ir.iadd(ir.imul(bid, str(atoms_per_blk)), la)
    a64 = ir.sext64(atom)
    ok = ir.icmp("slt", atom, "%N")
    sa64 = ir.sel(ok, a64, "0", "i64")
    a_dm_g = ir.imul(sa64, "48", "i64")
    dmi_base = ir.iadd(str(dm_off), ir.imul(la, "44"))
    ir.emit(f"  br i1 {ok}, label %dmi_go, label %dmi_e\ndmi_go:")
    if e_split >= 16:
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

    ti = ir.ld_g("%ltype", sa64, "i32", 4)
    cnt = ir.sel(ok, ir.ld_g("%act_cnt", sa64, "i32", 4), "0", "i32")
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
    e_idx = ir.iadd(row_base, ir.sext64(k_phi), "i64")
    pk = ir.ld_g("%act_aos", e_idx, "i32", 4)
    ux, uy, uz, r = ir.ld_g4("%act_edge", ir.ishl(e_idx, "2", "i64"))
    j = ir.iand(pk, "8388607")
    j64 = ir.zext64(j)
    tj = ir.ilshr(pk, "23")
    inv_r = ir.frcp(r)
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
    g_ux, g_uy, g_uz = zero32, zero32, zero32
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
    s_red = [ir.shfl_sum32(ap[c]) if e_split == 32 else _shfl_sum_n(ir, ap[c], e_split) for c in range(3)]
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



def emit_rfr_m16_1x4_ks1_ir(fn_name: str = "rfr_1x4_ks1_u8p2", unroll: int = 8, pf_w: int = 2) -> tuple[str, int, int]:
    """57r ZERO-shuffle SoA `ROF + 6-layer MLP (1x4 ks=1) + ROBA` (`M=16, 384t, 0B spill, K<=8 safe`) — wins A01-L & A08-L!"""
    M = 16
    n_threads = 384
    sh_m = "4"
    stride_buf = 96 * M
    OFF_BUFA = 0
    OFF_BUFB = stride_buf
    OFF_CACHE = 4 * stride_buf
    OFF_C = OFF_CACHE + 64 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    OFF_LT = OFF_C + 256
    OFF_MOM_SAVE = OFF_C + 272
    smem_bytes = (OFF_MOM_SAVE + 22 * M) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    zero = f32_lit(0.0)
    base_n = ir.ishl(ir.ctaid_x(), sh_m)
    _emit_rfr_preload(ir, M, sh_m, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_LT, OFF_BUFB, OFF_MOM_SAVE)
    emit_rof_v8_soa_sram(ir, ir.tid_x(), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_LT)

    def _idx():
        t = ir.tid_x()
        m_i = ir.iand(t, "15")
        cg = ir.ilshr(t, "4")
        return t, m_i, cg, ir.ishl(cg, "2")

    def st_my(buf, v4, sync=True):
        _, m_i, _, c_out0 = _idx()
        base_b = OFF_BUFA + buf * stride_buf
        for ci in range(4):
            c_cur = c_out0 if ci == 0 else ir.iadd(c_out0, str(ci))
            ir.st_s(ir.iadd(str(base_b), ir.iadd(ir.ishl(c_cur, "4"), m_i)), v4[ci])
        if sync:
            ir.syncthreads()

    def ld_my(buf):
        _, m_i, _, c_out0 = _idx()
        base_b = OFF_BUFA + buf * stride_buf
        return [ir.ld_s(ir.iadd(str(base_b), ir.iadd(ir.ishl(c_out0 if ci == 0 else ir.iadd(c_out0, str(ci)), "4"), m_i))) for ci in range(4)]

    def ld_b4(ptr):
        _, _, _, c_out0 = _idx()
        return list(ir.ld_g4(ptr, ir.zext64(c_out0)))

    def mm(tag, w_arg, K, src_buf):
        _, m_i, cg, _ = _idx()
        sb = OFF_BUFA + src_buf * stride_buf
        u_eff = min(unroll, K)
        while K % u_eff != 0:
            u_eff -= 1
        n_iters = K // u_eff
        wb0 = ir.zext64(ir.imul(cg, str(K * 4)))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")
        xoff0 = ir.iadd(str(sb), m_i)
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp, itn = f"%{tag}_it", f"%{tag}_itn"
        wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"
        xop, xon = f"%{tag}_xo", f"%{tag}_xon"
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        ap = [f"%{tag}_p_{j}" for j in range(4)]
        an = [f"%{tag}_n_{j}" for j in range(4)]
        for j in range(4):
            ir.emit(f"  {ap[j]} = phi float [ {zero}, %{tag}_pre ], [ {an[j]}, %{tag}_lp ]")

        def ld_wp(u_i):
            p0 = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p0} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 4}")
            v0 = ir.tmp("wpv")
            ir.emit(f"  {v0} = load <4 x float>, ptr addrspace(1) {p0}, align 16")
            return _extract4_v7(ir, v0)

        cur = list(ap)
        wbuf = {k: ld_wp(k) for k in range(min(pf_w, u_eff))}
        for u in range(u_eff):
            if u + pf_w < u_eff:
                wbuf[u + pf_w] = ld_wp(u + pf_w)
            wu = wbuf[u]
            xv = ir.ld_s(xop if u == 0 else ir.iadd(xop, str(u * 16)))
            nxt = [None] * 4
            for j in range(4):
                ov = an[j] if u == u_eff - 1 else ir.tmp("am")
                ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xv}, float {cur[j]})")
                nxt[j] = ov
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 4}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 16}\n  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        return an

    z0 = mm("l0", "%w0", 72, 0)
    b0 = ld_b4("%b0")
    h0_ds0 = [_silu_dsilu(ir, ir.fadd(z0[i], b0[i])) for i in range(4)]
    st_my(1, [x[0] for x in h0_ds0], False)
    st_my(2, [x[1] for x in h0_ds0], True)
    z1 = mm("l1", "%w1", 96, 1)
    b1 = ld_b4("%b1")
    h0r = ld_my(1)
    s1_ds1 = [_silu_dsilu(ir, ir.fadd(z1[i], b1[i])) for i in range(4)]
    st_my(0, [ir.fadd(h0r[i], s1_ds1[i][0]) for i in range(4)], False)
    st_my(3, [x[1] for x in s1_ds1], True)
    z2 = mm("l2", "%w2", 96, 0)
    b2 = ld_b4("%b2")
    w3 = ld_b4("%w3")
    st_my(1, [ir.fmul(w3[i], _silu_dsilu(ir, ir.fadd(z2[i], b2[i]))[1]) for i in range(4)], True)
    t2 = mm("b2", "%w2T", 96, 1)
    w3_2 = ld_b4("%w3")
    ds1r = ld_my(3)
    dh1 = [ir.fadd(w3_2[i], t2[i]) for i in range(4)]
    st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], False)
    st_my(3, dh1, True)
    t1 = mm("b1", "%w1T", 96, 0)
    dh1r = ld_my(3)
    ds0r = ld_my(2)
    st_my(1, [ir.fmul(ir.fadd(dh1r[i], t1[i]), ds0r[i]) for i in range(4)], True)
    dd = mm("b0", "%w0T", 96, 1)
    st_my(0, dd, True)
    emit_roba_v8_soa_sram(ir, ir.tid_x(), base_n, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUFA + 2 * stride_buf, OFF_MOM_SAVE)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m4_5grp_v10_ec_ir(fn_name: str = "sup_m4_5grp_v10_ec") -> tuple[str, int, int]:
    """`sup_m4_5grp_v9` + compact half-list `act_aos = j|(tj<<23)` & `act_edge = (ux,uy,uz,r)` (31 args, 0B spill)!"""
    M = 4
    n_threads = 384
    sh_m = "2"
    stride_buf = 96 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_CELL = 496
    OFF_MOM = 512
    OFF_LT = 680
    OFF_ACT = 688
    OFF_CACHE = 704
    OFF_BUFA = 960
    OFF_BUFB = OFF_BUFA + stride_buf
    OFF_BUF2 = OFF_BUFA + 2 * stride_buf
    smem_bytes = (OFF_BUFA + 3 * stride_buf) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, list(_SUP_30_ARGS) + ["ptr addrspace(1) writeonly %act_edge"], maxntidx=n_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    base_n = ir.ishl(bid, sh_m)
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)

    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %p1_lc, label %p1_lce\np1_lc:")
    ir.st_s(ir.iadd(str(OFF_CELL), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %p1_lce\np1_lce:")
    ir.syncthreads()

    def cf(k: int):
        return ir.ld_s_const(OFF_CELL + k)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %p1_s0, label %p1_an\np1_s0:")
    la0 = ir.ilshr(tid, "5")
    ln0 = ir.iand(tid, "31")
    at0 = ir.iadd(base_n, la0)
    ok0 = ir.icmp("slt", at0, "%N")
    sa64_0 = ir.sext64(ir.sel(ok0, at0, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_0, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %st_lt0, label %st_lt0e\nst_lt0:")
    ir.st_s(ir.iadd(str(OFF_LT), la0), ti_f)
    ir.emit("  br label %st_lt0e\nst_lt0e:")
    cnt0 = ir.sel(ok0, ir.ld_g("%nbr_cnt", sa64_0, "i32", 4), "0", "i32")
    rb0 = ir.imul(sa64_0, cap64, "i64")
    tiK0 = ir.imul(ti, "%K")
    ir.emit("  br label %s0_hdr\ns0_hdr:")
    k0 = ir.tmp("k0")
    k0n = ir.tmp("k0n")
    ir.emit(f"  {k0} = phi i32 [ {ln0}, %st_lt0e ], [ {k0n}, %s0_mrg ]")
    a0p = [ir.tmp(f"s0p{c}") for c in range(10)]
    a0n = [ir.tmp(f"s0n{c}") for c in range(10)]
    for c in range(10):
        ir.emit(f"  {a0p[c]} = phi float [ {zero}, %st_lt0e ], [ {a0n[c]}, %s0_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k0, cnt0)}, label %s0_ld, label %s0_done\ns0_ld:")
    pk0 = ir.ld_g("%nbr_aos", ir.iadd(rb0, ir.sext64(k0), "i64"), "i32", 4)
    j0 = ir.iand(pk0, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j0), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %s0_b, label %s0_mrg\ns0_b:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    tj0 = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("pxh")
    ir.emit(f"  {px_h} = xor i32 {at0}, {j0}")
    kn_h = ir.tmp("knh")
    ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j0, at0)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j0, at0), kn_h, 'i1')}, label %s0_cp, label %s0_cpe\ns0_cp:")
    inv_r0 = ir.frcp(r)
    pac = ir.tmp("pac")
    asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la0)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    e_idx0 = ir.iadd(rb0, ir.sext64(asl), "i64")
    ir.st_g("%act_aos", e_idx0, ir.ior(j0, ir.ishl(tj0, "23"), "i32"), "i32", 4)
    _st_g4(ir, "%act_edge", ir.ishl(e_idx0, "2", "i64"), ir.fmul(dx, inv_r0), ir.fmul(dy, inv_r0), ir.fmul(dz, inv_r0), r)
    ir.emit("  br label %s0_cpe\ns0_cpe:")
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
    pb0 = ir.imul(ir.iadd(tiK0, tj0), "16")
    sb0 = ir.imul(ir.sext64(k_bin), "32", "i64")
    u0 = [ir.fadd(a0p[0], chi2), ir.fma(chi2, chi2, a0p[1])]
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb0 if c == 0 else ir.iadd(sb0, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb0 if c == 0 else ir.iadd(pb0, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb0, str(c * 2 + 1)))
        u0.append(ir.fadd(a0p[2 + c], ir.fma(gt, sc, ir.fmul(sh, chi))))
    ir.emit("  br label %s0_mrg\ns0_mrg:")
    for c in range(10):
        ir.emit(f"  {a0n[c]} = phi float [ {a0p[c]}, %s0_ld ], [ {u0[c]}, %s0_cpe ]")
    ir.emit(f"  {k0n} = add nuw nsw i32 {k0}, 32\n  br label %s0_hdr\ns0_done:")
    r0 = [ir.shfl_sum32(a0p[c]) for c in range(10)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %s0_sw, label %p1_sy\ns0_sw:")
    for c in range(10):
        ir.st_s(ir.iadd(str(OFF_MOM + c * M), la0), r0[c])
    ir.emit(f"  br i1 {ok0}, label %s0_ac, label %p1_sy\ns0_ac:")
    ir.st_g("%act_cnt", sa64_0, ir.ld_s(ir.iadd(str(OFF_ACT), la0), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_an:")

    t_an = ir.isub(tid, "128")
    gid = ir.ilshr(t_an, "6")
    loc_an = ir.iand(t_an, "63")
    la_a = ir.ilshr(loc_an, "4")
    ln_a = ir.iand(loc_an, "15")
    at_a = ir.iadd(base_n, la_a)
    ok_a = ir.icmp("slt", at_a, "%N")
    sa64_a = ir.sext64(ir.sel(ok_a, at_a, "0", "i32"))
    xa, ya, za, tia_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_a, "2", "i64"))
    cnt_a = ir.sel(ok_a, ir.ld_g("%nbr_cnt", sa64_a, "i32", 4), "0", "i32")
    rb_a = ir.imul(sa64_a, cap64, "i64")
    tiK_a = ir.imul(ir.bitcast(tia_f, "float", "i32"), "%K")
    is_g0 = ir.icmp("eq", gid, "0")
    is_g1 = ir.icmp("eq", gid, "1")
    is_g2 = ir.icmp("eq", gid, "2")
    ir.emit("  br label %an_hdr\nan_hdr:")
    ka = ir.tmp("ka")
    kan = ir.tmp("kan")
    ir.emit(f"  {ka} = phi i32 [ {ln_a}, %p1_an ], [ {kan}, %an_mrg ]")
    aap = [ir.tmp(f"ap{c}") for c in range(8)]
    aan = [ir.tmp(f"an{c}") for c in range(8)]
    for c in range(8):
        ir.emit(f"  {aap[c]} = phi float [ {zero}, %p1_an ], [ {aan[c]}, %an_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ka, cnt_a)}, label %an_ld, label %an_done\nan_ld:")
    pka = ir.ld_g("%nbr_aos", ir.iadd(rb_a, ir.sext64(ka), "i64"), "i32", 4)
    ja = ir.iand(pka, "8388607")
    sxfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "23"), "7"), "3"))
    syfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "26"), "7"), "3"))
    szfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "29"), "7"), "3"))
    xja, yja, zja, tja_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(ja), "2", "i64"))
    dxa = ir.fsub(ir.fma(szfa, cf(6), ir.fma(syfa, cf(3), ir.fma(sxfa, cf(0), xja))), xa)
    dya = ir.fsub(ir.fma(szfa, cf(7), ir.fma(syfa, cf(4), ir.fma(sxfa, cf(1), yja))), ya)
    dza = ir.fsub(ir.fma(szfa, cf(8), ir.fma(syfa, cf(5), ir.fma(sxfa, cf(2), zja))), za)
    r2a = ir.dot3(dxa, dya, dza, dxa, dya, dza)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2a, zero), ir.fcmp('olt', r2a, f32_lit(36.0)), 'i1')}, label %an_b, label %an_mrg\nan_b:")
    ra = ir.fsqrt(ir.fadd(r2a, f32_lit(1e-14)))
    inv_ra = ir.frcp(ra)
    uxa = ir.fmul(dxa, inv_ra)
    uya = ir.fmul(dya, inv_ra)
    uza = ir.fmul(dza, inv_ra)
    s_ea = ir.fmul(ra, f32_lit(INV_RC))
    u_ea = ir.fsub(f32_lit(1.0), s_ea)
    u2a = ir.fmul(u_ea, u_ea)
    polya = ir.fma(s_ea, ir.fma(s_ea, ir.fma(s_ea, ir.fma(s_ea, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chia = ir.fmul(ir.fmul(u2a, u2a), polya)
    chi2a = ir.fmul(chia, chia)
    bv0 = ir.sel(is_g0, uxa, ir.sel(is_g1, uza, ir.sel(is_g2, ir.fmul(s3l, ir.fmul(uya, uza)), ir.fmul(s3l, ir.fmul(uxa, uza)))))
    bv1 = ir.sel(is_g0, uya, ir.sel(is_g1, ir.fmul(s3l, ir.fmul(uxa, uya)), ir.sel(is_g2, ir.fma(f32_lit(1.5), ir.fmul(uza, uza), f32_lit(-0.5)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxa, uxa), ir.fmul(uya, uya))))))
    rfa = ir.fmul(ra, "%inv_h")
    kba = ir.fptosi32(rfa)
    k_ba = ir.sel(ir.icmp("slt", kba, nb_m1), kba, nb_m1, "i32")
    ta = ir.fsub(rfa, ir.sitofp32(k_ba))
    pba = ir.imul(ir.iadd(tiK_a, ir.bitcast(tja_f, "float", "i32")), "16")
    sba = ir.imul(ir.sext64(k_ba), "32", "i64")
    ua = [None] * 8
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sba if c == 0 else ir.iadd(sba, str(c * 4), "i64"))
        gt = ir.fma(ta, ir.fma(ta, ir.fma(ta, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pba if c == 0 else ir.iadd(pba, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pba, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chia, ir.fmul(sh, chi2a))
        ua[c] = ir.fma(bv0, pc, aap[c])
        ua[4 + c] = ir.fma(bv1, pc, aap[4 + c])
    ir.emit("  br label %an_mrg\nan_mrg:")
    for c in range(8):
        ir.emit(f"  {aan[c]} = phi float [ {aap[c]}, %an_ld ], [ {ua[c]}, %an_b ]")
    ir.emit(f"  {kan} = add nuw nsw i32 {ka}, 16\n  br label %an_hdr\nan_done:")
    ra_red = [_shfl_sum_n(ir, aap[c], 16) for c in range(8)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_a, '0')}, label %an_sw, label %p1_sy\nan_sw:")
    ch_base = ir.iadd("10", ir.ishl(gid, "3"))
    for c in range(8):
        ch_c = ch_base if c == 0 else ir.iadd(ch_base, str(c))
        ir.st_s(ir.iadd(str(OFF_MOM), ir.iadd(ir.imul(ch_c, str(M)), la_a)), ra_red[c])
    ir.emit("  br label %p1_sy\np1_sy:")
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

    def mm16_pk(tag, w_arg, src_off, init_r):
        acc = [[zero] * 4 for _ in range(4)]
        xb0 = ir.iadd(str(src_off), k_start4)
        for u in range(6):
            wu = ir.ld_g4(w_arg, w_base if u == 0 else ir.iadd(w_base, str(u * 128), "i64"))
            xm = _ld_s4(ir, xb0 if u == 0 else ir.iadd(xb0, str(u * 4)))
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


def emit_sup_m16_2grp_ks2_ec_ir(fn_name: str, split_s0: bool = True, unroll: int = 8) -> tuple[str, int, int]:
    """`sup_m16_2grp_ks2` + compact half-list `act_aos = j|(tj<<23)` & `act_edge = (ux,uy,uz,r)` (31 args, 0B spill)!"""
    M = 16
    n_threads = 384
    sh_m = "4"
    stride_buf = 96 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE, OFF_CELL = 296, 366, 436, 496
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
    ir.begin_kernel(fn_name, list(_SUP_30_ARGS) + ["ptr addrspace(1) writeonly %act_edge"], maxntidx=n_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    base_n = ir.ishl(bid, sh_m)
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)

    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %p1_lc, label %p1_lce\np1_lc:")
    ir.st_s(ir.iadd(str(OFF_CELL), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %p1_lce\np1_lce:")
    ir.syncthreads()

    def cf(k: int):
        return ir.ld_s_const(OFF_CELL + k)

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
    SCR_S0 = 2240
    if split_s0:
        for k in range(4):
            ir.st_s(ir.iadd(str(SCR_S0 + k * 256), tid), zero)
    n_lo_regs = 18 if split_s0 else 22

    ir.emit("  br label %lo_hdr\nlo_hdr:")
    kp = ir.tmp("k")
    kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {ln_lo}, %st_lt_e ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(n_lo_regs)]
    an = [ir.tmp(f"an{c}") for c in range(n_lo_regs)]
    for c in range(n_lo_regs):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r)
    uy = ir.fmul(dy, inv_r)
    uz = ir.fmul(dz, inv_r)
    tj = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("px")
    ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kh_v = ir.tmp("kh")
    ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kh_v, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
    pa = ir.tmp("pac")
    sl = ir.tmp("asl")
    ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
    e_idx = ir.iadd(rb_lo, ir.sext64(sl), "i64")
    ir.st_g("%act_aos", e_idx, ir.ior(j, ir.ishl(tj, "23"), "i32"), "i32", 4)
    _st_g4(ir, "%act_edge", ir.ishl(e_idx, "2", "i64"), ux, uy, uz, r)
    ir.emit("  br label %lo_cpe\nlo_cpe:")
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
    pb = ir.imul(ir.iadd(tiK_lo, tj), "16")
    sb = ir.imul(ir.sext64(k_bin), "32", "i64")
    ul = [ir.fadd(ap[0], chi2), ir.fma(chi2, chi2, ap[1])] + [None] * (n_lo_regs - 2)
    base_a1 = 6 if split_s0 else 10
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb if c == 0 else ir.iadd(sb, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb if c == 0 else ir.iadd(pb, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb, str(c * 2 + 1)))
        phi_c = ir.fma(gt, sc, ir.fmul(sh, chi))
        ul[2 + c] = ir.fadd(ap[2 + c], phi_c)
        pc = ir.fmul(phi_c, chi)
        ul[base_a1 + c] = ir.fma(ux, pc, ap[base_a1 + c])
        ul[base_a1 + 4 + c] = ir.fma(uy, pc, ap[base_a1 + 4 + c])
        ul[base_a1 + 8 + c] = ir.fma(uz, pc, ap[base_a1 + 8 + c])
    if split_s0:
        ir.emit("  br label %s0h_lp\ns0h_lp:")
        c4 = ir.tmp("c4")
        c4n = ir.tmp("c4n")
        ir.emit(f"  {c4} = phi i32 [ 0, %lo_cpe ], [ {c4n}, %s0h_lp ]")
        c4_p4 = ir.iadd(c4, "4")
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", ir.iadd(sb, ir.ishl(ir.zext64(c4_p4), "2", "i64"), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        c2i = ir.ishl(c4_p4, "1")
        sc = ir.ld_s(ir.iadd(pb, c2i))
        sh = ir.ld_s(ir.iadd(pb, ir.iadd(c2i, "1")))
        so = ir.iadd(str(SCR_S0), ir.iadd(ir.ishl(c4, "8"), tid))
        ir.st_s(so, ir.fadd(ir.ld_s(so), ir.fma(gt, sc, ir.fmul(sh, chi))))
        ir.emit(f"  {c4n} = add nuw nsw i32 {c4}, 1")
        cond_c4 = ir.icmp("ult", c4n, "4")
        ir.emit(f"  br i1 {cond_c4}, label %s0h_lp, label %lo_mrg")
        src_lo_done = "%s0h_lp"
    else:
        for c in range(4, 8):
            c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", ir.iadd(sb, str(c * 4), "i64"))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
            sc = ir.ld_s(ir.iadd(pb, str(c * 2)))
            sh = ir.ld_s(ir.iadd(pb, str(c * 2 + 1)))
            ul[2 + c] = ir.fadd(ap[2 + c], ir.fma(gt, sc, ir.fmul(sh, chi)))
        ir.emit("  br label %lo_mrg")
        src_lo_done = "%lo_cpe"
    ir.emit("lo_mrg:")
    for c in range(n_lo_regs):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {ul[c]}, {src_lo_done} ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 16\n  br label %lo_hdr\nlo_done:")
    r_lo = [_shfl_sum_n(ir, ap[c], 16) for c in range(n_lo_regs)]
    if split_s0:
        r_s0h = [_shfl_sum_n(ir, ir.ld_s(ir.iadd(str(SCR_S0 + k * 256), tid)), 16) for k in range(4)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
    if split_s0:
        for c in range(6):
            ir.st_s(ir.iadd(str(OFF_MOM + c * M), la_lo), r_lo[c])
        for k in range(4):
            ir.st_s(ir.iadd(str(OFF_MOM + (6 + k) * M), la_lo), r_s0h[k])
        for c in range(12):
            ir.st_s(ir.iadd(str(OFF_MOM + (10 + c) * M), la_lo), r_lo[6 + c])
    else:
        for c in range(22):
            ir.st_s(ir.iadd(str(OFF_MOM + c * M), la_lo), r_lo[c])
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
    SCR_HI = 3264
    if split_s0:
        for k in range(4):
            ir.st_s(ir.iadd(str(SCR_HI + k * 128), t_hi), zero)
    n_hi_regs = 16 if split_s0 else 20
    ir.emit("  br label %hi_hdr\nhi_hdr:")
    kh = ir.tmp("kh")
    khn = ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {ln_hi}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"ah{c}") for c in range(n_hi_regs)]
    ahn = [ir.tmp(f"ahn{c}") for c in range(n_hi_regs)]
    for c in range(n_hi_regs):
        ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4)
    jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, cf(6), ir.fma(syfh, cf(3), ir.fma(sxfh, cf(0), xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, cf(7), ir.fma(syfh, cf(4), ir.fma(sxfh, cf(1), yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, cf(8), ir.fma(syfh, cf(5), ir.fma(sxfh, cf(2), zjh))), zh)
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
    pbh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16")
    sbh = ir.imul(ir.sext64(k_bh), "32", "i64")
    b2h = [
        ir.fmul(s3l, ir.fmul(uxh, uyh)), ir.fmul(s3l, ir.fmul(uyh, uzh)),
        ir.fma(f32_lit(1.5), ir.fmul(uzh, uzh), f32_lit(-0.5)),
        ir.fmul(s3l, ir.fmul(uxh, uzh)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
    ]
    uh = [None] * n_hi_regs
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sbh if c == 0 else ir.iadd(sbh, str(c * 4), "i64"))
        gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pbh if c == 0 else ir.iadd(pbh, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pbh, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h))
        for m in range(4 if split_s0 else 5):
            uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
        if split_s0:
            soh = ir.iadd(str(SCR_HI + c * 128), t_hi)
            ir.st_s(soh, ir.fma(b2h[4], pc, ir.ld_s(soh)))
    ir.emit("  br label %hi_mrg\nhi_mrg:")
    for c in range(n_hi_regs):
        ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 8\n  br label %hi_hdr\nhi_done:")
    r_hi = [_shfl_sum_n(ir, ah[c], 8) for c in range(n_hi_regs)]
    if split_s0:
        r_m4 = [_shfl_sum_n(ir, ir.ld_s(ir.iadd(str(SCR_HI + k * 128), t_hi)), 8) for k in range(4)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_hi, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
    for c in range(n_hi_regs):
        ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * M), la_hi), r_hi[c])
    if split_s0:
        for k in range(4):
            ir.st_s(ir.iadd(str(OFF_MOM + (38 + k) * M), la_hi), r_m4[k])
    ir.emit("  br label %p1_sy\np1_sy:")
    ir.syncthreads()

    emit_rof_v8_soa_sram(ir, ir.tid_x(), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "7")
        ks = ir.iand(ir.ilshr(t, "3"), "1")
        cg = ir.ilshr(t, "4")
        return t, mg, ks, cg, ir.ishl(mg, "1"), ir.iadd(ir.ishl(cg, "2"), ir.ishl(ks, "1"))

    def st_my(buf, v_c0, v_c1, sync=True):
        _, _, _, _, m0, c_out0 = _idx()
        o0 = ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out0, "4"), m0))
        _st_s2(ir, o0, v_c0[0], v_c0[1])
        _st_s2(ir, ir.iadd(o0, "16"), v_c1[0], v_c1[1])
        if sync:
            ir.syncthreads()

    def ld_my(buf):
        _, _, _, _, m0, c_out0 = _idx()
        o0 = ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out0, "4"), m0))
        return list(_ld_s2(ir, o0)), list(_ld_s2(ir, ir.iadd(o0, "16")))

    def ld_b2(ptr):
        _, _, _, _, _, c_out0 = _idx()
        c64 = ir.zext64(c_out0)
        return ir.ld_g(ptr, c64), ir.ld_g(ptr, ir.iadd(c64, "1", "i64"))

    def mm(tag, w_arg, K, src_buf):
        t, mg, ks, cg, m0, _ = _idx()
        w_id = ir.ilshr(t, "5")
        csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "1"), ks), "2")
        sb_m = OFF_BUFA + src_buf * stride_buf
        chunk = K // 2
        u_eff = min(unroll, chunk)
        while chunk % u_eff != 0:
            u_eff -= 1
        n_iters = chunk // u_eff
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 16)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")
        xoff0 = ir.iadd(str(sb_m), ir.iadd(ir.ishl(ks, "4"), m0))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp, itn = f"%{tag}_it", f"%{tag}_itn"
        wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"
        xop, xon = f"%{tag}_xo", f"%{tag}_xon"
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        ap2 = [[f"%{tag}_p_{j}_{m}" for m in range(2)] for j in range(4)]
        an2 = [[f"%{tag}_n_{j}_{m}" for m in range(2)] for j in range(4)]
        for j in range(4):
            for m in range(2):
                ir.emit(f"  {ap2[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an2[j][m]}, %{tag}_lp ]")

        def ld_wp(u_i):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 16}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return _extract4_v7(ir, v)

        def ld_xp(u_i):
            return _ld_s2(ir, xop if u_i == 0 else ir.iadd(xop, str(u_i * 32)))

        cur = [list(r) for r in ap2]
        wbuf = {0: ld_wp(0)}
        for u in range(u_eff):
            if u + 1 < u_eff:
                wbuf[u + 1] = ld_wp(u + 1)
            wu = wbuf[u]
            xm = ld_xp(u)
            nxt = [[None] * 2 for _ in range(4)]
            for j in range(4):
                for m in range(2):
                    ov = an2[j][m] if u == u_eff - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 16}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 32}\n  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x()
        bit0 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "3"), "1"), "0")
        c0_o, c1_o = [], []
        for m in range(2):
            c0_o.append(ir.fadd(ir.sel(bit0, an2[2][m], an2[0][m]), ir.shfl_xor_f32(ir.sel(bit0, an2[0][m], an2[2][m]), "8")))
            c1_o.append(ir.fadd(ir.sel(bit0, an2[3][m], an2[1][m]), ir.shfl_xor_f32(ir.sel(bit0, an2[1][m], an2[3][m]), "8")))
        return c0_o, c1_o

    z0a, z0b = mm("l0", "%w0", 72, 0)
    b0a, b0b = ld_b2("%b0")
    h0a, ds0a = zip(*[_silu_dsilu(ir, ir.fadd(v, b0a)) for v in z0a])
    h0b, ds0b = zip(*[_silu_dsilu(ir, ir.fadd(v, b0b)) for v in z0b])
    st_my(1, list(h0a), list(h0b), False)
    st_my(2, list(ds0a), list(ds0b), True)
    z1a, z1b = mm("l1", "%w1", 96, 1)
    b1a, b1b = ld_b2("%b1")
    h0ra, h0rb = ld_my(1)
    h1a, ds1a = zip(*[(ir.fadd(h0ra[i], s), ds) for i, (s, ds) in enumerate([_silu_dsilu(ir, ir.fadd(z1a[i], b1a)) for i in range(2)])])
    h1b, ds1b = zip(*[(ir.fadd(h0rb[i], s), ds) for i, (s, ds) in enumerate([_silu_dsilu(ir, ir.fadd(z1b[i], b1b)) for i in range(2)])])
    st_my(0, list(h1a), list(h1b), False)
    st_my(3, list(ds1a), list(ds1b), True)
    z2a, z2b = mm("l2", "%w2", 96, 0)
    b2a, b2b = ld_b2("%b2")
    w3a, w3b = ld_b2("%w3")
    st_my(1, [ir.fmul(w3a, _silu_dsilu(ir, ir.fadd(z2a[i], b2a))[1]) for i in range(2)], [ir.fmul(w3b, _silu_dsilu(ir, ir.fadd(z2b[i], b2b))[1]) for i in range(2)], True)
    t2a, t2b = mm("b2", "%w2T", 96, 1)
    w3a2, w3b2 = ld_b2("%w3")
    ds1ra, ds1rb = ld_my(3)
    dh1a = [ir.fadd(w3a2, t2a[i]) for i in range(2)]
    dh1b = [ir.fadd(w3b2, t2b[i]) for i in range(2)]
    st_my(3, dh1a, dh1b, False)
    st_my(0, [ir.fmul(dh1a[i], ds1ra[i]) for i in range(2)], [ir.fmul(dh1b[i], ds1rb[i]) for i in range(2)], True)
    t1a, t1b = mm("b1", "%w1T", 96, 0)
    dh1ra, dh1rb = ld_my(3)
    ds0ra, ds0rb = ld_my(2)
    st_my(1, [ir.fmul(ir.fadd(dh1ra[i], t1a[i]), ds0ra[i]) for i in range(2)], [ir.fmul(ir.fadd(dh1rb[i], t1b[i]), ds0rb[i]) for i in range(2)], True)
    dda, ddb = mm("b0", "%w0T", 96, 1)
    st_my(0, dda, ddb, True)
    emit_roba_v8_soa_sram(ir, ir.tid_x(), ir.ishl(ir.ctaid_x(), sh_m), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUF2, OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m4_v8_soa_ec_ir(fn_name: str = "sup_m4_v8_soa_ec", pipe_depth: int = 2, pf_x: int = 2) -> tuple[str, int, int]:
    """`sup_m4_v8_soa` + compact half-list `act_aos = j|(tj<<23)` & `act_edge = (ux,uy,uz,r)` (31 args, 0B spill, A08-S & A01-S)!"""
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
    ir.begin_kernel(fn_name, list(_SUP_30_ARGS) + ["ptr addrspace(1) writeonly %act_edge"], maxntidx=n_threads)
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
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r)
    uy = ir.fmul(dy, inv_r)
    uz = ir.fmul(dz, inv_r)
    tj = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("pxh")
    ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kn_h = ir.tmp("knh")
    ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
    pac = ir.tmp("pac")
    asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    e_idx = ir.iadd(rb_lo, ir.sext64(asl), "i64")
    ir.st_g("%act_aos", e_idx, ir.ior(j, ir.ishl(tj, "23"), "i32"), "i32", 4)
    _st_g4(ir, "%act_edge", ir.ishl(e_idx, "2", "i64"), ux, uy, uz, r)
    ir.emit("  br label %lo_cpe\nlo_cpe:")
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
    pb_b = ir.imul(ir.iadd(tiK_lo, tj), "16")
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




# =============================================================================
# Stage-2 v11 (v7 Release) Hardware `fma.f.bst4.src12` + High-Reuse Breakthrough Kernels
# (100% Strict IEEE FP32, 0B register spill, self-contained zero scratch/ dependency!)
# =============================================================================


def _ld_g4_v(ir: MtgpuIR, base: str, idx64: str) -> str:
    p = ir.tmp("gp4")
    v = ir.tmp("v4")
    ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {base}, i64 {idx64}\n  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
    return v


def _ld_s4_v(ir: MtgpuIR, idx32: str) -> str:
    p = ir.tmp("sp4")
    v = ir.tmp("sv4")
    ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {idx32}\n  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
    return v


def emit_sup_m4_5grp_ks8_2x4_bst4_ir(
    fn_name: str,
    u72: int = 9,
    u96: int = 12,
    pf_w: int = 1,
    reg_res: bool = False,
) -> tuple[str, int, int]:
    """`sup_m4_5grp` + compact edge-cache + **`2x4_ks8_bst4`** (uses `pack_w_ks8_tn4`, 1 scalar output & 1 SiLU/thread):
      - `(9, 12, 1, False)` + `LS_REORD` (`104r, 0B, 3 blk/SM=168`): wins G06-S (21.77 us), A08-S (26.89 us), A01-S (29.35 us)!
      - `(3,  6, 2, True )` + `LSOPT_R`  (` 77r, 0B, 4 blk/SM=224`): wins G06-M (27.30 us)!
    """
    M = 4
    n_threads = 384
    sh_m = "2"
    stride_buf = 96 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_CELL = 496
    OFF_MOM = 512
    OFF_LT = 680
    OFF_ACT = 688
    OFF_CACHE = 704
    OFF_BUFA = 960
    OFF_BUFB = OFF_BUFA + stride_buf
    OFF_BUF2 = OFF_BUFA + 2 * stride_buf
    smem_bytes = (OFF_BUFA + (3 if reg_res else 4) * stride_buf) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    ir.begin_kernel(fn_name, list(_SUP_30_ARGS) + ["ptr addrspace(1) writeonly %act_edge"], maxntidx=n_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    base_n = ir.ishl(bid, sh_m)
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %p1_lc, label %p1_lce\np1_lc:")
    ir.st_s(ir.iadd(str(OFF_CELL), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %p1_lce\np1_lce:")
    ir.syncthreads()

    def cf(k: int):
        return ir.ld_s_const(OFF_CELL + k)

    # 5-group Pass-1 + compact half-list edge cache `(ux, uy, uz, r)`
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %p1_s0, label %p1_an\np1_s0:")
    la0 = ir.ilshr(tid, "5")
    ln0 = ir.iand(tid, "31")
    at0 = ir.iadd(base_n, la0)
    ok0 = ir.icmp("slt", at0, "%N")
    sa64_0 = ir.sext64(ir.sel(ok0, at0, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_0, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %st_lt0, label %st_lt0e\nst_lt0:")
    ir.st_s(ir.iadd(str(OFF_LT), la0), ti_f)
    ir.emit("  br label %st_lt0e\nst_lt0e:")
    cnt0 = ir.sel(ok0, ir.ld_g("%nbr_cnt", sa64_0, "i32", 4), "0", "i32")
    rb0 = ir.imul(sa64_0, cap64, "i64")
    tiK0 = ir.imul(ti, "%K")
    ir.emit("  br label %s0_hdr\ns0_hdr:")
    k0, k0n = ir.tmp("k0"), ir.tmp("k0n")
    ir.emit(f"  {k0} = phi i32 [ {ln0}, %st_lt0e ], [ {k0n}, %s0_mrg ]")
    a0p = [ir.tmp(f"s0p{c}") for c in range(10)]
    a0n = [ir.tmp(f"s0n{c}") for c in range(10)]
    for c in range(10):
        ir.emit(f"  {a0p[c]} = phi float [ {zero}, %st_lt0e ], [ {a0n[c]}, %s0_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k0, cnt0)}, label %s0_ld, label %s0_done\ns0_ld:")
    pk0 = ir.ld_g("%nbr_aos", ir.iadd(rb0, ir.sext64(k0), "i64"), "i32", 4)
    j0 = ir.iand(pk0, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j0), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %s0_b, label %s0_mrg\ns0_b:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    tj0 = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("pxh")
    ir.emit(f"  {px_h} = xor i32 {at0}, {j0}")
    kn_h = ir.tmp("knh")
    ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j0, at0)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j0, at0), kn_h, 'i1')}, label %s0_cp, label %s0_cpe\ns0_cp:")
    inv_r0 = ir.frcp(r)
    pac = ir.tmp("pac")
    asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la0)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    e_idx0 = ir.iadd(rb0, ir.sext64(asl), "i64")
    ir.st_g("%act_aos", e_idx0, ir.ior(j0, ir.ishl(tj0, "23"), "i32"), "i32", 4)
    _st_g4(ir, "%act_edge", ir.ishl(e_idx0, "2", "i64"), ir.fmul(dx, inv_r0), ir.fmul(dy, inv_r0), ir.fmul(dz, inv_r0), r)
    ir.emit("  br label %s0_cpe\ns0_cpe:")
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
    pb0 = ir.imul(ir.iadd(tiK0, tj0), "16")
    sb0 = ir.imul(ir.sext64(k_bin), "32", "i64")
    u0 = [ir.fadd(a0p[0], chi2), ir.fma(chi2, chi2, a0p[1])]
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb0 if c == 0 else ir.iadd(sb0, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb0 if c == 0 else ir.iadd(pb0, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb0, str(c * 2 + 1)))
        u0.append(ir.fadd(a0p[2 + c], ir.fma(gt, sc, ir.fmul(sh, chi))))
    ir.emit("  br label %s0_mrg\ns0_mrg:")
    for c in range(10):
        ir.emit(f"  {a0n[c]} = phi float [ {a0p[c]}, %s0_ld ], [ {u0[c]}, %s0_cpe ]")
    ir.emit(f"  {k0n} = add nuw nsw i32 {k0}, 32\n  br label %s0_hdr\ns0_done:")
    r0 = [ir.shfl_sum32(a0p[c]) for c in range(10)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %s0_sw, label %p1_sy\ns0_sw:")
    for c in range(10):
        ir.st_s(ir.iadd(str(OFF_MOM + c * M), la0), r0[c])
    ir.emit(f"  br i1 {ok0}, label %s0_ac, label %p1_sy\ns0_ac:")
    ir.st_g("%act_cnt", sa64_0, ir.ld_s(ir.iadd(str(OFF_ACT), la0), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_an:")

    t_an = ir.isub(tid, "128")
    grp = ir.ilshr(t_an, "6")
    t_in = ir.iand(t_an, "63")
    la_a = ir.ilshr(t_in, "4")
    ln_a = ir.iand(t_in, "15")
    at_a = ir.iadd(base_n, la_a)
    ok_a = ir.icmp("slt", at_a, "%N")
    sa64_a = ir.sext64(ir.sel(ok_a, at_a, "0", "i32"))
    xa, ya, za, tia_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_a, "2", "i64"))
    cnt_a = ir.sel(ok_a, ir.ld_g("%nbr_cnt", sa64_a, "i32", 4), "0", "i32")
    rb_a = ir.imul(sa64_a, cap64, "i64")
    tiK_a = ir.imul(ir.bitcast(tia_f, "float", "i32"), "%K")
    ir.emit("  br label %an_hdr\nan_hdr:")
    ka, kan = ir.tmp("ka"), ir.tmp("kan")
    ir.emit(f"  {ka} = phi i32 [ {ln_a}, %p1_an ], [ {kan}, %an_mrg ]")
    aap = [ir.tmp(f"ap{c}") for c in range(8)]
    aan = [ir.tmp(f"an{c}") for c in range(8)]
    for c in range(8):
        ir.emit(f"  {aap[c]} = phi float [ {zero}, %p1_an ], [ {aan[c]}, %an_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ka, cnt_a)}, label %an_ld, label %an_done\nan_ld:")
    pka = ir.ld_g("%nbr_aos", ir.iadd(rb_a, ir.sext64(ka), "i64"), "i32", 4)
    ja = ir.iand(pka, "8388607")
    sxfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "23"), "7"), "3"))
    syfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "26"), "7"), "3"))
    szfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "29"), "7"), "3"))
    xja, yja, zja, tja_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(ja), "2", "i64"))
    dxa = ir.fsub(ir.fma(szfa, cf(6), ir.fma(syfa, cf(3), ir.fma(sxfa, cf(0), xja))), xa)
    dya = ir.fsub(ir.fma(szfa, cf(7), ir.fma(syfa, cf(4), ir.fma(sxfa, cf(1), yja))), ya)
    dza = ir.fsub(ir.fma(szfa, cf(8), ir.fma(syfa, cf(5), ir.fma(sxfa, cf(2), zja))), za)
    r2a = ir.dot3(dxa, dya, dza, dxa, dya, dza)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2a, zero), ir.fcmp('olt', r2a, f32_lit(36.0)), 'i1')}, label %an_b, label %an_mrg\nan_b:")
    ra = ir.fsqrt(ir.fadd(r2a, f32_lit(1e-14)))
    inv_ra = ir.frcp(ra)
    uxa, uya, uza = ir.fmul(dxa, inv_ra), ir.fmul(dya, inv_ra), ir.fmul(dza, inv_ra)
    s_ea = ir.fmul(ra, f32_lit(INV_RC))
    u_ea = ir.fsub(f32_lit(1.0), s_ea)
    u2a = ir.fmul(u_ea, u_ea)
    polya = ir.fma(s_ea, ir.fma(s_ea, ir.fma(s_ea, ir.fma(s_ea, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chia = ir.fmul(ir.fmul(u2a, u2a), polya)
    chi2a = ir.fmul(chia, chia)
    rfa = ir.fmul(ra, "%inv_h")
    kba = ir.fptosi32(rfa)
    k_ba = ir.sel(ir.icmp("slt", kba, nb_m1), kba, nb_m1, "i32")
    ta = ir.fsub(rfa, ir.sitofp32(k_ba))
    pba = ir.imul(ir.iadd(tiK_a, ir.bitcast(tja_f, "float", "i32")), "16")
    sba = ir.imul(ir.sext64(k_ba), "32", "i64")
    g0_c, g1_c, g2_c = ir.icmp("eq", grp, "0"), ir.icmp("eq", grp, "1"), ir.icmp("eq", grp, "2")
    w0 = ir.sel(g0_c, uxa, ir.sel(g1_c, uza, ir.sel(g2_c, ir.fmul(s3l, ir.fmul(uya, uza)), ir.fmul(s3l, ir.fmul(uxa, uza)))))
    w1 = ir.sel(
        g0_c, uya,
        ir.sel(
            g1_c, ir.fmul(s3l, ir.fmul(uxa, uya)),
            ir.sel(
                g2_c, ir.fma(f32_lit(1.5), ir.fmul(uza, uza), f32_lit(-0.5)),
                ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxa, uxa), ir.fmul(uya, uya))),
            ),
        ),
    )
    ua = [None] * 8
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sba if c == 0 else ir.iadd(sba, str(c * 4), "i64"))
        gt = ir.fma(ta, ir.fma(ta, ir.fma(ta, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pba if c == 0 else ir.iadd(pba, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pba, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chia, ir.fmul(sh, chi2a))
        ua[c] = ir.fma(w0, pc, aap[c])
        ua[4 + c] = ir.fma(w1, pc, aap[4 + c])
    ir.emit("  br label %an_mrg\nan_mrg:")
    for c in range(8):
        ir.emit(f"  {aan[c]} = phi float [ {aap[c]}, %an_ld ], [ {ua[c]}, %an_b ]")
    ir.emit(f"  {kan} = add nuw nsw i32 {ka}, 16\n  br label %an_hdr\nan_done:")
    ra_v = [_shfl_sum_n(ir, aap[c], 16) for c in range(8)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_a, '0')}, label %an_sw, label %p1_sy\nan_sw:")
    base_ch = ir.iadd("10", ir.ishl(grp, "3"))
    for c in range(8):
        ir.st_s(ir.iadd(str(OFF_MOM), ir.iadd(ir.ishl(ir.iadd(base_ch, str(c)), "2"), la_a)), ra_v[c])
    ir.emit("  br label %p1_sy\np1_sy:")
    ir.syncthreads()

    emit_rof_v8_soa_sram(ir, ir.tid_x(), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)

    # 2x4_ks8_bst4 MLP (1 unique scalar (c_out, atom_m) per thread, 1 SiLU/thread!)
    t_m = ir.tid_x()
    mg = ir.iand(t_m, "1")
    ks = ir.iand(ir.ilshr(t_m, "1"), "7")
    cg = ir.ilshr(t_m, "4")
    c_out = ir.iadd(ir.ishl(cg, "2"), ir.ilshr(ks, "1"))
    atom_m = ir.ior(ir.ishl(mg, "1"), ir.iand(ks, "1"))
    my_off = ir.iadd(ir.ishl(c_out, "2"), atom_m)

    def st_my(buf: int, val: str, sync: bool = True):
        ir.st_s(ir.iadd(str(OFF_BUFA + buf * stride_buf), my_off), val)
        if sync:
            ir.syncthreads()

    def ld_my(buf: int):
        return ir.ld_s(ir.iadd(str(OFF_BUFA + buf * stride_buf), my_off))

    def ld_b1(ptr: str):
        return ir.ld_g(ptr, ir.zext64(c_out))

    def mm(tag: str, w_arg: str, K: int, src_buf: int) -> str:
        w_id = ir.ilshr(t_m, "5")
        csub = ir.iand(cg, "1")
        sb_m = OFF_BUFA + src_buf * stride_buf
        chunk = K // 8
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "3"), ks), "2")
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 64)), w_lane_off))
        xoff0 = ir.iadd(str(sb_m), ir.iadd(ir.ishl(ks, "2"), ir.ishl(mg, "1")))
        u_eff = u72 if K == 72 else u96
        assert chunk % u_eff == 0
        n_iters = chunk // u_eff
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")

        def ld_wv(bp: str, u_i: int) -> str:
            p = bp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {bp}, i64 {u_i * 64}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return v

        if n_iters == 1:
            c0v, c1v = "zeroinitializer", "zeroinitializer"
            wbuf = {k: ld_wv(wptr0, k) for k in range(min(pf_w, u_eff))}
            for u in range(u_eff):
                if u + pf_w < u_eff:
                    wbuf[u + pf_w] = ld_wv(wptr0, u + pf_w)
                x0, x1 = _ld_s2(ir, xoff0 if u == 0 else ir.iadd(xoff0, str(u * 32)))
                n0, n1 = ir.tmp("a0"), ir.tmp("a1")
                ir.emit(f"  {n0} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {x0}, <4 x float> {wbuf[u]}, <4 x float> {c0v})")
                ir.emit(f"  {n1} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {x1}, <4 x float> {wbuf[u]}, <4 x float> {c1v})")
                c0v, c1v = n0, n1
            an0, an1 = c0v, c1v
        else:
            ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
            itp, itn = f"%{tag}_it", f"%{tag}_itn"
            wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"
            xop, xon = f"%{tag}_xo", f"%{tag}_xon"
            ap0, an0 = f"%{tag}_p0", f"%{tag}_n0"
            ap1, an1 = f"%{tag}_p1", f"%{tag}_n1"
            ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
            ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
            ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
            ir.emit(f"  {ap0} = phi <4 x float> [ zeroinitializer, %{tag}_pre ], [ {an0}, %{tag}_lp ]")
            ir.emit(f"  {ap1} = phi <4 x float> [ zeroinitializer, %{tag}_pre ], [ {an1}, %{tag}_lp ]")
            c0v, c1v = ap0, ap1
            wbuf = {k: ld_wv(wpp, k) for k in range(min(pf_w, u_eff))}
            for u in range(u_eff):
                if u + pf_w < u_eff:
                    wbuf[u + pf_w] = ld_wv(wpp, u + pf_w)
                x0, x1 = _ld_s2(ir, xop if u == 0 else ir.iadd(xop, str(u * 32)))
                n0 = an0 if u == u_eff - 1 else ir.tmp("a0")
                n1 = an1 if u == u_eff - 1 else ir.tmp("a1")
                ir.emit(f"  {n0} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {x0}, <4 x float> {wbuf[u]}, <4 x float> {c0v})")
                ir.emit(f"  {n1} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {x1}, <4 x float> {wbuf[u]}, <4 x float> {c1v})")
                c0v, c1v = n0, n1
            ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 64}")
            ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 32}")
            ir.emit(f"  {itn} = add nsw i32 {itp}, -1")
            ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        e0 = _extract4_v7(ir, an0)
        e1 = _extract4_v7(ir, an1)
        b0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
        b1 = ir.icmp("ne", ir.iand(ir.ilshr(ks, "1"), "1"), "0")
        b2 = ir.icmp("ne", ir.iand(ir.ilshr(ks, "2"), "1"), "0")
        r0 = [ir.fadd(ir.sel(b0, e1[j], e0[j]), ir.shfl_xor_f32(ir.sel(b0, e0[j], e1[j]), "2")) for j in range(4)]
        p0 = ir.fadd(ir.sel(b1, r0[1], r0[0]), ir.shfl_xor_f32(ir.sel(b1, r0[0], r0[1]), "4"))
        p2 = ir.fadd(ir.sel(b1, r0[3], r0[2]), ir.shfl_xor_f32(ir.sel(b1, r0[2], r0[3]), "4"))
        return ir.fadd(ir.sel(b2, p2, p0), ir.shfl_xor_f32(ir.sel(b2, p0, p2), "8"))

    if reg_res:
        z0 = mm("l0", "%w0", 72, 0)
        h0, ds0 = _silu_dsilu(ir, ir.fadd(z0, ld_b1("%b0")))
        st_my(1, h0, True)
        z1 = mm("l1", "%w1", 96, 1)
        s1, ds1 = _silu_dsilu(ir, ir.fadd(z1, ld_b1("%b1")))
        st_my(0, ir.fadd(h0, s1), True)
        z2 = mm("l2", "%w2", 96, 0)
        w3r = ld_b1("%w3")
        st_my(1, ir.fmul(w3r, _silu_dsilu(ir, ir.fadd(z2, ld_b1("%b2")))[1]), True)
        t2 = mm("b2", "%w2T", 96, 1)
        dh1 = ir.fadd(w3r, t2)
        st_my(0, ir.fmul(dh1, ds1), True)
        t1 = mm("b1", "%w1T", 96, 0)
        st_my(1, ir.fmul(ir.fadd(dh1, t1), ds0), True)
        dd = mm("b0", "%w0T", 96, 1)
        st_my(0, dd, True)
    else:
        z0 = mm("l0", "%w0", 72, 0)
        h0, ds0 = _silu_dsilu(ir, ir.fadd(z0, ld_b1("%b0")))
        st_my(1, h0, False)
        st_my(2, ds0, True)
        z1 = mm("l1", "%w1", 96, 1)
        s1, ds1 = _silu_dsilu(ir, ir.fadd(z1, ld_b1("%b1")))
        st_my(0, ir.fadd(ld_my(1), s1), False)
        st_my(3, ds1, True)
        z2 = mm("l2", "%w2", 96, 0)
        st_my(1, ir.fmul(ld_b1("%w3"), _silu_dsilu(ir, ir.fadd(z2, ld_b1("%b2")))[1]), True)
        t2 = mm("b2", "%w2T", 96, 1)
        ds1r = ld_my(3)
        dh1 = ir.fadd(ld_b1("%w3"), t2)
        st_my(3, dh1, False)
        st_my(0, ir.fmul(dh1, ds1r), True)
        t1 = mm("b1", "%w1T", 96, 0)
        st_my(1, ir.fmul(ir.fadd(ld_my(3), t1), ld_my(2)), True)
        dd = mm("b0", "%w0T", 96, 1)
        st_my(0, dd, True)

    emit_roba_v8_soa_sram(ir, ir.tid_x(), base_n, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUF2, OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m16_4x4_ks4_bst4_ir(
    fn_name: str,
    split_s0: bool = False,
    u72: int = 6,
    u96: int = 6,
    pf_w: int = 2,
    pf_x: int = 0,
) -> tuple[str, int, int]:
    """`sup_m16_2grp_{ns,s}` + compact edge-cache + **`4x4_ks4_bst4`** (uses `pack_w_ks4_tn4`, 4x weight reuse + `_ld_s4/_st_s4`):
      - `(False, 6, 6, 2)` + `LS_REORD` (`98r, 0B, 3 blk/SM=168`): wins A08-M (49.69 us) & A01-M (52.81 us)!
      - `(True,  3, 4, 2)` + `LSOPT`    (`75r, 0B, 4 blk/SM=224`): wins G06-L (52.00-52.77 us)!
    """
    M = 16
    R = 4
    n_threads = 384
    sh_m = "4"
    stride_buf = 96 * M
    lanes_lo = 16
    sh_lo = "4"
    lanes_hi = 8
    sh_hi = "3"
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE, OFF_CELL = 296, 366, 436, 496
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
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    ir.begin_kernel(fn_name, list(_SUP_30_ARGS) + ["ptr addrspace(1) writeonly %act_edge"], maxntidx=n_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    base_n = ir.ishl(bid, sh_m)
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %p1_lc, label %p1_lce\np1_lc:")
    ir.st_s(ir.iadd(str(OFF_CELL), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %p1_lce\np1_lce:")
    ir.syncthreads()

    def cf(k: int):
        return ir.ld_s_const(OFF_CELL + k)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi\np1_lo:")
    la_lo = ir.ilshr(tid, sh_lo)
    ln_lo = ir.iand(tid, str(lanes_lo - 1))
    at_lo = ir.iadd(base_n, la_lo)
    ok_lo = ir.icmp("slt", at_lo, "%N")
    sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64"))
    cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
    rb_lo = ir.imul(sa64_lo, cap64, "i64")
    tiK_lo = ir.imul(ir.bitcast(ti_f, "float", "i32"), "%K")
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %st_lt, label %st_lte\nst_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f)
    ir.emit("  br label %st_lte\nst_lte:")
    SCR_S0 = OFF_BUFA
    if split_s0:
        for k in range(4):
            ir.st_s(ir.iadd(str(SCR_S0 + k * 256), tid), zero)
    n_lo_regs = 18 if split_s0 else 22
    ir.emit("  br label %lo_hdr\nlo_hdr:")
    kp, kn = ir.tmp("kl"), ir.tmp("kln")
    ir.emit(f"  {kp} = phi i32 [ {ln_lo}, %st_lte ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"al{c}") for c in range(n_lo_regs)]
    an = [ir.tmp(f"aln{c}") for c in range(n_lo_regs)]
    for c in range(n_lo_regs):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lte ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux, uy, uz = ir.fmul(dx, inv_r), ir.fmul(dy, inv_r), ir.fmul(dz, inv_r)
    tj = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("px")
    ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kh_v = ir.tmp("kh")
    ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kh_v, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
    pa = ir.tmp("pac")
    sl = ir.tmp("asl")
    ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
    e_idx = ir.iadd(rb_lo, ir.sext64(sl), "i64")
    ir.st_g("%act_aos", e_idx, ir.ior(j, ir.ishl(tj, "23"), "i32"), "i32", 4)
    _st_g4(ir, "%act_edge", ir.ishl(e_idx, "2", "i64"), ux, uy, uz, r)
    ir.emit("  br label %lo_cpe\nlo_cpe:")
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
    pb = ir.imul(ir.iadd(tiK_lo, tj), "16")
    sb = ir.imul(ir.sext64(k_bin), "32", "i64")
    ul = [ir.fadd(ap[0], chi2), ir.fma(chi2, chi2, ap[1])] + [None] * (n_lo_regs - 2)
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb if c == 0 else ir.iadd(sb, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb if c == 0 else ir.iadd(pb, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pb, str(c * 2 + 1)))
        phi_c = ir.fma(gt, sc, ir.fmul(sh, chi))
        pc = ir.fmul(phi_c, chi)
        ul[2 + c] = ir.fadd(ap[2 + c], phi_c)
        ba = 6 if split_s0 else 10
        ul[ba + c] = ir.fma(ux, pc, ap[ba + c])
        ul[ba + 4 + c] = ir.fma(uy, pc, ap[ba + 4 + c])
        ul[ba + 8 + c] = ir.fma(uz, pc, ap[ba + 8 + c])
    if split_s0:
        ir.emit("  br label %s0h_lp\ns0h_lp:")
        c4, c4n = ir.tmp("c4"), ir.tmp("c4n")
        ir.emit(f"  {c4} = phi i32 [ 0, %lo_cpe ], [ {c4n}, %s0h_lp ]")
        c4_p4 = ir.iadd(c4, "4")
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", ir.iadd(sb, ir.ishl(ir.zext64(c4_p4), "2", "i64"), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        c2i = ir.ishl(c4_p4, "1")
        sc = ir.ld_s(ir.iadd(pb, c2i))
        sh = ir.ld_s(ir.iadd(pb, ir.iadd(c2i, "1")))
        so = ir.iadd(str(SCR_S0), ir.iadd(ir.ishl(c4, "8"), tid))
        ir.st_s(so, ir.fadd(ir.ld_s(so), ir.fma(gt, sc, ir.fmul(sh, chi))))
        ir.emit(f"  {c4n} = add nuw nsw i32 {c4}, 1")
        ir.emit(f"  br i1 {ir.icmp('ult', c4n, '4')}, label %s0h_lp, label %lo_mrg")
        src_lo = "%s0h_lp"
    else:
        for c in range(4, 8):
            c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", ir.iadd(sb, str(c * 4), "i64"))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
            sc = ir.ld_s(ir.iadd(pb, str(c * 2)))
            sh = ir.ld_s(ir.iadd(pb, str(c * 2 + 1)))
            ul[2 + c] = ir.fadd(ap[2 + c], ir.fma(gt, sc, ir.fmul(sh, chi)))
        ir.emit("  br label %lo_mrg")
        src_lo = "%lo_cpe"
    ir.emit("lo_mrg:")
    for c in range(n_lo_regs):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {ul[c]}, {src_lo} ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {lanes_lo}\n  br label %lo_hdr\nlo_done:")
    r_lo = [_shfl_sum_n(ir, ap[c], lanes_lo) for c in range(n_lo_regs)]
    if split_s0:
        r_s0h = [_shfl_sum_n(ir, ir.ld_s(ir.iadd(str(SCR_S0 + k * 256), tid)), lanes_lo) for k in range(4)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
    if split_s0:
        for c in range(6):
            ir.st_s(ir.iadd(str(OFF_MOM + c * M), la_lo), r_lo[c])
        for k in range(4):
            ir.st_s(ir.iadd(str(OFF_MOM + (6 + k) * M), la_lo), r_s0h[k])
        for c in range(12):
            ir.st_s(ir.iadd(str(OFF_MOM + (10 + c) * M), la_lo), r_lo[6 + c])
    else:
        for c in range(22):
            ir.st_s(ir.iadd(str(OFF_MOM + c * M), la_lo), r_lo[c])
    ir.emit(f"  br i1 {ok_lo}, label %lo_ac, label %p1_sy\nlo_ac:")
    ir.st_g("%act_cnt", sa64_lo, ir.ld_s(ir.iadd(str(OFF_ACT), la_lo), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_hi:")

    t_hi = ir.isub(tid, "256")
    la_hi = ir.ilshr(t_hi, sh_hi)
    ln_hi = ir.iand(t_hi, str(lanes_hi - 1))
    at_hi = ir.iadd(base_n, la_hi)
    ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64")
    tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    SCR_HI = OFF_BUFA + 1024
    if split_s0:
        for k in range(4):
            ir.st_s(ir.iadd(str(SCR_HI + k * 128), t_hi), zero)
    n_hi = 16 if split_s0 else 20
    ir.emit("  br label %hi_hdr\nhi_hdr:")
    kh, khn = ir.tmp("kh"), ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {ln_hi}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"ah{c}") for c in range(n_hi)]
    ahn = [ir.tmp(f"ahn{c}") for c in range(n_hi)]
    for c in range(n_hi):
        ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4)
    jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, cf(6), ir.fma(syfh, cf(3), ir.fma(sxfh, cf(0), xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, cf(7), ir.fma(syfh, cf(4), ir.fma(sxfh, cf(1), yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, cf(8), ir.fma(syfh, cf(5), ir.fma(sxfh, cf(2), zjh))), zh)
    r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg\nhi_b:")
    rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14)))
    inv_rh = ir.frcp(rh)
    uxh, uyh, uzh = ir.fmul(dxh, inv_rh), ir.fmul(dyh, inv_rh), ir.fmul(dzh, inv_rh)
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
    pbh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16")
    sbh = ir.imul(ir.sext64(k_bh), "32", "i64")
    b2h = [
        ir.fmul(s3l, ir.fmul(uxh, uyh)),
        ir.fmul(s3l, ir.fmul(uyh, uzh)),
        ir.fma(f32_lit(1.5), ir.fmul(uzh, uzh), f32_lit(-0.5)),
        ir.fmul(s3l, ir.fmul(uxh, uzh)),
        ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
    ]
    uh = [None] * n_hi
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sbh if c == 0 else ir.iadd(sbh, str(c * 4), "i64"))
        gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pbh if c == 0 else ir.iadd(pbh, str(c * 2)))
        sh = ir.ld_s(ir.iadd(pbh, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h))
        for m in range(4 if split_s0 else 5):
            uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
        if split_s0:
            soh = ir.iadd(str(SCR_HI + c * 128), t_hi)
            ir.st_s(soh, ir.fma(b2h[4], pc, ir.ld_s(soh)))
    ir.emit("  br label %hi_mrg\nhi_mrg:")
    for c in range(n_hi):
        ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, {lanes_hi}\n  br label %hi_hdr\nhi_done:")
    r_hi = [_shfl_sum_n(ir, ah[c], lanes_hi) for c in range(n_hi)]
    if split_s0:
        r_m4 = [_shfl_sum_n(ir, ir.ld_s(ir.iadd(str(SCR_HI + k * 128), t_hi)), lanes_hi) for k in range(4)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_hi, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
    for c in range(n_hi):
        ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * M), la_hi), r_hi[c])
    if split_s0:
        for k in range(4):
            ir.st_s(ir.iadd(str(OFF_MOM + (38 + k) * M), la_hi), r_m4[k])
    ir.emit("  br label %p1_sy\np1_sy:")
    ir.syncthreads()

    emit_rof_v8_soa_sram(ir, ir.tid_x(), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "3")
        ks = ir.iand(ir.ilshr(t, "2"), "3")
        cg = ir.ilshr(t, "4")
        return t, mg, ks, cg, ir.ishl(mg, "2"), ir.iadd(ir.ishl(cg, "2"), ks)

    def st_my(buf: int, vals, sync: bool = True):
        _, _, _, _, m0, c_out = _idx()
        _st_s4(ir, ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, "4"), m0)), vals[0], vals[1], vals[2], vals[3])
        if sync:
            ir.syncthreads()

    def ld_my(buf: int):
        _, _, _, _, m0, c_out = _idx()
        return list(_ld_s4(ir, ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, "4"), m0))))

    def ld_b1(ptr: str):
        _, _, _, _, _, c_out = _idx()
        return ir.ld_g(ptr, ir.zext64(c_out))

    def mm(tag: str, w_arg: str, K: int, src_buf: int):
        t, mg, ks, cg, m0, _ = _idx()
        w_id = ir.ilshr(t, "5")
        csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        sb_m = OFF_BUFA + src_buf * stride_buf
        chunk = K // 4
        u_eff = u72 if K == 72 else u96
        assert chunk % u_eff == 0
        n_iters = chunk // u_eff
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")
        xoff0 = ir.iadd(str(sb_m), ir.iadd(ir.ishl(ks, "4"), m0))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp, itn = f"%{tag}_it", f"%{tag}_itn"
        wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"
        xop, xon = f"%{tag}_xo", f"%{tag}_xon"
        ap_m = [f"%{tag}_p{r}" for r in range(R)]
        an_m = [f"%{tag}_n{r}" for r in range(R)]
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        for r in range(R):
            ir.emit(f"  {ap_m[r]} = phi <4 x float> [ zeroinitializer, %{tag}_pre ], [ {an_m[r]}, %{tag}_lp ]")

        def ld_wv(u_i: int) -> str:
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 32}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return v

        def ld_xv(u_i: int):
            return _ld_s4(ir, xop if u_i == 0 else ir.iadd(xop, str(u_i * 64)))

        cur = list(ap_m)
        wbuf = {k: ld_wv(k) for k in range(min(pf_w, u_eff))}
        xbuf = {k: ld_xv(k) for k in range(min(pf_x, u_eff))}
        for u in range(u_eff):
            if u + pf_w < u_eff:
                wbuf[u + pf_w] = ld_wv(u + pf_w)
            if pf_x > 0:
                if u + pf_x < u_eff:
                    xbuf[u + pf_x] = ld_xv(u + pf_x)
                xs = xbuf[u]
            else:
                xs = ld_xv(u)
            nxt = []
            for r in range(R):
                ov = an_m[r] if u == u_eff - 1 else ir.tmp("av")
                ir.emit(f"  {ov} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {xs[r]}, <4 x float> {wbuf[u]}, <4 x float> {cur[r]})")
                nxt.append(ov)
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 32}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 64}")
        ir.emit(f"  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x()
        b0 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "2"), "1"), "0")
        b1 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "3"), "1"), "0")
        out_r = []
        for r in range(R):
            e = _extract4_v7(ir, an_m[r])
            p0 = ir.fadd(ir.sel(b0, e[1], e[0]), ir.shfl_xor_f32(ir.sel(b0, e[0], e[1]), "4"))
            p2 = ir.fadd(ir.sel(b0, e[3], e[2]), ir.shfl_xor_f32(ir.sel(b0, e[2], e[3]), "4"))
            out_r.append(ir.fadd(ir.sel(b1, p2, p0), ir.shfl_xor_f32(ir.sel(b1, p0, p2), "8")))
        return out_r

    z0 = mm("l0", "%w0", 72, 0)
    b0v = ld_b1("%b0")
    hd0 = [_silu_dsilu(ir, ir.fadd(z0[r], b0v)) for r in range(R)]
    st_my(1, [x[0] for x in hd0], False)
    st_my(2, [x[1] for x in hd0], True)
    z1 = mm("l1", "%w1", 96, 1)
    b1v = ld_b1("%b1")
    h0r = ld_my(1)
    sd1 = [_silu_dsilu(ir, ir.fadd(z1[r], b1v)) for r in range(R)]
    st_my(0, [ir.fadd(h0r[r], sd1[r][0]) for r in range(R)], False)
    st_my(3, [x[1] for x in sd1], True)
    z2 = mm("l2", "%w2", 96, 0)
    b2v = ld_b1("%b2")
    w3v = ld_b1("%w3")
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, ir.fadd(z2[r], b2v))[1]) for r in range(R)], True)
    t2 = mm("b2", "%w2T", 96, 1)
    w3v2 = ld_b1("%w3")
    ds1r = ld_my(3)
    dh1 = [ir.fadd(w3v2, t2[r]) for r in range(R)]
    st_my(3, dh1, False)
    st_my(0, [ir.fmul(dh1[r], ds1r[r]) for r in range(R)], True)
    t1 = mm("b1", "%w1T", 96, 0)
    dh1r = ld_my(3)
    ds0r = ld_my(2)
    st_my(1, [ir.fmul(ir.fadd(dh1r[r], t1[r]), ds0r[r]) for r in range(R)], True)
    dd = mm("b0", "%w0T", 96, 1)
    st_my(0, dd, True)
    emit_roba_v8_soa_sram(ir, ir.tid_x(), base_n, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUF2, OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_rfr_m16_4x4_ks4_bst4_ir(
    fn_name: str = "rfr_m16_4x4_ks4_u3_3",
    u72: int = 3,
    u96: int = 3,
    pf_w: int = 1,
) -> tuple[str, int, int]:
    """**`59r, 0B, 5 blk/SM` `rfr_m16_4x4_ks4_bst4`** (uses `pack_w_ks4_tn4`, `K<=8` safe!):
    Wins A01-L (146.10 us vs v6 167.39 us, -21.3 us!) & A08-L (153.83 us vs v6 175.34 us, -21.5 us!)!
    """
    M = 16
    R = 4
    n_threads = 384
    sh_m = "4"
    stride_buf = 96 * M
    OFF_BUFA = 0
    OFF_BUFB = stride_buf
    OFF_CACHE = 4 * stride_buf
    OFF_C = OFF_CACHE + 64 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    OFF_LT = OFF_C + 256
    OFF_MOM_SAVE = OFF_C + 272
    smem_bytes = (OFF_MOM_SAVE + 22 * M) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    base_n = ir.ishl(ir.ctaid_x(), sh_m)
    _emit_rfr_preload(ir, M, sh_m, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_LT, OFF_BUFB, OFF_MOM_SAVE)
    emit_rof_v8_soa_sram(ir, ir.tid_x(), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_LT)

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "3")
        ks = ir.iand(ir.ilshr(t, "2"), "3")
        cg = ir.ilshr(t, "4")
        return t, mg, ks, cg, ir.ishl(mg, "2"), ir.iadd(ir.ishl(cg, "2"), ks)

    def st_my(buf: int, vals, sync: bool = True):
        _, _, _, _, m0, c_out = _idx()
        _st_s4(ir, ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, "4"), m0)), vals[0], vals[1], vals[2], vals[3])
        if sync:
            ir.syncthreads()

    def ld_my(buf: int):
        _, _, _, _, m0, c_out = _idx()
        return list(_ld_s4(ir, ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, "4"), m0))))

    def ld_b1(ptr: str):
        _, _, _, _, _, c_out = _idx()
        return ir.ld_g(ptr, ir.zext64(c_out))

    def mm(tag: str, w_arg: str, K: int, src_buf: int):
        t, mg, ks, cg, m0, _ = _idx()
        w_id = ir.ilshr(t, "5")
        csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        sb_m = OFF_BUFA + src_buf * stride_buf
        chunk = K // 4
        u_eff = u72 if K == 72 else u96
        assert chunk % u_eff == 0
        n_iters = chunk // u_eff
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")
        xoff0 = ir.iadd(str(sb_m), ir.iadd(ir.ishl(ks, "4"), m0))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp, itn = f"%{tag}_it", f"%{tag}_itn"
        wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"
        xop, xon = f"%{tag}_xo", f"%{tag}_xon"
        ap = [f"%{tag}_p{r}" for r in range(R)]
        an = [f"%{tag}_n{r}" for r in range(R)]
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        for r in range(R):
            ir.emit(f"  {ap[r]} = phi <4 x float> [ zeroinitializer, %{tag}_pre ], [ {an[r]}, %{tag}_lp ]")

        def ld_wv(u_i: int) -> str:
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 32}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return v

        cur = list(ap)
        wbuf = {k: ld_wv(k) for k in range(min(pf_w, u_eff))}
        for u in range(u_eff):
            if u + pf_w < u_eff:
                wbuf[u + pf_w] = ld_wv(u + pf_w)
            xs = _ld_s4(ir, xop if u == 0 else ir.iadd(xop, str(u * 64)))
            nxt = []
            for r in range(R):
                ov = an[r] if u == u_eff - 1 else ir.tmp("av")
                ir.emit(f"  {ov} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {xs[r]}, <4 x float> {wbuf[u]}, <4 x float> {cur[r]})")
                nxt.append(ov)
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 32}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 64}")
        ir.emit(f"  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x()
        b0 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "2"), "1"), "0")
        b1 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "3"), "1"), "0")
        out_r = []
        for r in range(R):
            e = _extract4_v7(ir, an[r])
            p0 = ir.fadd(ir.sel(b0, e[1], e[0]), ir.shfl_xor_f32(ir.sel(b0, e[0], e[1]), "4"))
            p2 = ir.fadd(ir.sel(b0, e[3], e[2]), ir.shfl_xor_f32(ir.sel(b0, e[2], e[3]), "4"))
            out_r.append(ir.fadd(ir.sel(b1, p2, p0), ir.shfl_xor_f32(ir.sel(b1, p0, p2), "8")))
        return out_r

    z0 = mm("l0", "%w0", 72, 0)
    b0v = ld_b1("%b0")
    hd0 = [_silu_dsilu(ir, ir.fadd(z0[r], b0v)) for r in range(R)]
    st_my(1, [x[0] for x in hd0], False)
    st_my(2, [x[1] for x in hd0], True)
    z1 = mm("l1", "%w1", 96, 1)
    b1v = ld_b1("%b1")
    h0r = ld_my(1)
    sd1 = [_silu_dsilu(ir, ir.fadd(z1[r], b1v)) for r in range(R)]
    st_my(0, [ir.fadd(h0r[r], sd1[r][0]) for r in range(R)], False)
    st_my(3, [x[1] for x in sd1], True)
    z2 = mm("l2", "%w2", 96, 0)
    b2v = ld_b1("%b2")
    w3v = ld_b1("%w3")
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, ir.fadd(z2[r], b2v))[1]) for r in range(R)], True)
    t2 = mm("b2", "%w2T", 96, 1)
    w3v2 = ld_b1("%w3")
    ds1r = ld_my(3)
    dh1 = [ir.fadd(w3v2, t2[r]) for r in range(R)]
    st_my(3, dh1, False)
    st_my(0, [ir.fmul(dh1[r], ds1r[r]) for r in range(R)], True)
    t1 = mm("b1", "%w1T", 96, 0)
    dh1r = ld_my(3)
    ds0r = ld_my(2)
    st_my(1, [ir.fmul(ir.fadd(dh1r[r], t1[r]), ds0r[r]) for r in range(R)], True)
    dd = mm("b0", "%w0T", 96, 1)
    st_my(0, dd, True)
    emit_roba_v8_soa_sram(ir, ir.tid_x(), base_n, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUFA + 2 * stride_buf, OFF_MOM_SAVE)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_p2s_v11_bst4_v2_ir(fn_name: str, e_split: int = 32, block_threads: int = 128) -> tuple[str, int, int]:
    """Vectorized algebraic-derivative `p2s_v11_b4v2` (uses `sp_t4` & `pf_t4`, `0B` spill, `5 blk/SM`):
    Wins G06-S (7.42 us, e32), A08-S (12.83 us, e32), A01-S (15.52 us, e16), G06-M (7.98 us, e16)!
    """
    apb = block_threads // e_split
    sh = {4: "2", 8: "3", 16: "4", 32: "5"}[e_split]
    dm_off = 256
    smem_bytes = (dm_off + apb * 44) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    args = [
        "ptr addrspace(1) readonly %ltype",
        "ptr addrspace(1) readonly %act_aos",
        "ptr addrspace(1) readonly %act_edge",
        "ptr addrspace(1) readonly %act_cnt",
        "ptr addrspace(1) readonly %sp_t4",
        "ptr addrspace(1) readonly %pf_t4",
        "ptr addrspace(1) readonly %dm_aos",
        "ptr addrspace(1) %force",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero32 = f32_lit(0.0)
    s3l = f32_lit(S3)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi, pfin = ir.tmp("pfi"), ir.tmp("pfin")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, %entry ], [ {pfin}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_b, label %pf_e\npf_b:")
    ir.st_s(pfi, ir.ld_g("%pf_t4", ir.sext64(pfi)))
    ir.emit(f"  {pfin} = add nuw nsw i32 {pfi}, {block_threads}\n  br label %pf_lp\npf_e:")

    la = ir.ilshr(tid, sh)
    lane = ir.iand(tid, str(e_split - 1))
    atom = ir.iadd(ir.imul(bid, str(apb)), la)
    a64 = ir.sext64(atom)
    ok = ir.icmp("slt", atom, "%N")
    sa64 = ir.sel(ok, a64, "0", "i64")
    a_dm_g = ir.imul(sa64, "48", "i64")
    dmi_base = ir.iadd(str(dm_off), ir.imul(la, "44"))
    ir.emit(f"  br i1 {ok}, label %dmi_go, label %dmi_e\ndmi_go:")
    if e_split >= 16:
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

    ti = ir.ld_g("%ltype", sa64, "i32", 4)
    cnt = ir.sel(ok, ir.ld_g("%act_cnt", sa64, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64")
    tiK = ir.imul(ti, "%K")
    nb_m1 = ir.isub("%N_BINS", "1")
    inv_h2 = ir.fmul(f32_lit(2.0), "%inv_h")

    def bst4(sc_f: str, v_a: str, v_c: str) -> str:
        rv = ir.tmp("b4")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {sc_f}, <4 x float> {v_a}, <4 x float> {v_c})")
        return rv

    def vmul(a: str, b: str) -> str:
        rv = ir.tmp("vm")
        ir.emit(f"  {rv} = fmul <4 x float> {a}, {b}")
        return rv

    def vadd(a: str, b: str) -> str:
        rv = ir.tmp("va")
        ir.emit(f"  {rv} = fadd <4 x float> {a}, {b}")
        return rv

    def vneg(a: str) -> str:
        rv = ir.tmp("vn")
        ir.emit(f"  {rv} = fneg <4 x float> {a}")
        return rv

    def hsum4(v: str) -> str:
        e = _extract4_v7(ir, v)
        return ir.fadd(ir.fadd(e[0], e[1]), ir.fadd(e[2], e[3]))

    ir.emit("  br label %lh\nlh:")
    k_phi, k_next = ir.tmp("k"), ir.tmp("kn")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %dmi_e ], [ {k_next}, %em ]")
    ap = [ir.tmp(f"f{c}") for c in range(3)]
    an = [ir.tmp(f"fn{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {ap[c]} = phi float [ {zero32}, %dmi_e ], [ {an[c]}, %em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k_phi, cnt)}, label %eb, label %ld\neb:")
    e_idx = ir.iadd(row_base, ir.sext64(k_phi), "i64")
    pk = ir.ld_g("%act_aos", e_idx, "i32", 4)
    ux, uy, uz, r = ir.ld_g4("%act_edge", ir.ishl(e_idx, "2", "i64"))
    j = ir.iand(pk, "8388607")
    j64 = ir.zext64(j)
    tj = ir.ilshr(pk, "23")
    inv_r = ir.frcp(r)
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
    t15 = ir.fmul(f32_lit(1.5), t)
    t2ih = ir.fmul(inv_h2, t)
    pb_ij = ir.imul(ir.iadd(tiK, tj), "16")
    pb_ji = ir.imul(ir.iadd(ir.imul(tj, "%K"), ti), "16")
    sb_base = ir.imul(ir.sext64(k_bin), "32", "i64")
    jb_g = ir.imul(j64, "48", "i64")
    jd0, jdp, _, _ = ir.ld_g4("%dm_aos", jb_g)
    dE_dchi = ir.fma(
        ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ir.fadd(ir.ld_s(ir.iadd(dmi_base, "1")), jdp),
        ir.fmul(ir.fmul(f32_lit(2.0), chi), ir.fadd(ir.ld_s(dmi_base), jd0)),
    )

    d1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "20", "i64"))
    d2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "24", "i64"))
    d3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "28", "i64"))
    dgt1 = bst4(t2ih, bst4(t15, d3v, d2v), bst4("%inv_h", d1v, "zeroinitializer"))
    sci1 = _ld_s4_v(ir, ir.iadd(pb_ij, "8"))
    shi1 = _ld_s4_v(ir, ir.iadd(pb_ij, "12"))
    scj1 = _ld_s4_v(ir, ir.iadd(pb_ji, "8"))
    shj1 = _ld_s4_v(ir, ir.iadd(pb_ji, "12"))
    is0_47 = _ld_s4_v(ir, ir.iadd(dmi_base, "8"))
    js0_47 = _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "8", "i64"))
    dE_dr_phi = hsum4(vmul(dgt1, vadd(vmul(is0_47, sci1), vmul(js0_47, scj1))))
    dE_dchi = ir.fadd(dE_dchi, hsum4(vadd(vmul(is0_47, shi1), vmul(js0_47, shj1))))

    c0v = _ld_g4_v(ir, "%sp_t4", sb_base)
    c1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "4", "i64"))
    c2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "8", "i64"))
    c3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "12", "i64"))
    gt0 = bst4(t, bst4(t, bst4(t, c3v, c2v), c1v), c0v)
    dgt0 = bst4(t2ih, bst4(t15, c3v, c2v), bst4("%inv_h", c1v, "zeroinitializer"))
    sci0 = _ld_s4_v(ir, pb_ij)
    shi0 = _ld_s4_v(ir, ir.iadd(pb_ij, "4"))
    scj0 = _ld_s4_v(ir, pb_ji)
    shj0 = _ld_s4_v(ir, ir.iadd(pb_ji, "4"))
    pi_v = bst4(chi, shi0, vmul(gt0, sci0))
    dpi_v = bst4(dchi_dr, shi0, vmul(dgt0, sci0))
    pj_v = bst4(chi, shj0, vmul(gt0, scj0))
    dpj_v = bst4(dchi_dr, shj0, vmul(dgt0, scj0))
    is0_03 = _ld_s4_v(ir, ir.iadd(dmi_base, "4"))
    js0_03 = _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "4", "i64"))
    dE_dr_phi = ir.fadd(dE_dr_phi, hsum4(vadd(vmul(is0_03, dpi_v), vmul(js0_03, dpj_v))))
    pic_v = bst4(chi, pi_v, "zeroinitializer")
    pjc_v = bst4(chi, pj_v, "zeroinitializer")
    dpic_v = bst4(dchi_dr, pi_v, bst4(chi, dpi_v, "zeroinitializer"))
    dpjc_v = bst4(dchi_dr, pj_v, bst4(chi, dpj_v, "zeroinitializer"))
    pjc_n = vneg(pjc_v)
    dpjc_n = vneg(dpjc_v)
    dE_dr = ir.fma(dE_dchi, dchi_dr, dE_dr_phi)

    g_ux, g_uy, g_uz = zero32, zero32, zero32
    for row_idx in range(8):
        off_f = 12 + row_idx * 4
        j_row = _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, str(off_f), "i64"))
        i_row = _ld_s4_v(ir, ir.iadd(dmi_base, str(off_f)))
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
        pj_s = pjc_n if row_idx < 3 else pjc_v
        dpj_s = dpjc_n if row_idx < 3 else dpjc_v
        db_val = hsum4(vadd(vmul(pic_v, i_row), vmul(pj_s, j_row)))
        dr_row = hsum4(vadd(vmul(dpic_v, i_row), vmul(dpj_s, j_row)))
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



def emit_p2s_v11_jit_ir(fn_name: str, e_split: int = 8, use_bst4: bool = False) -> tuple[str, int, int]:
    """JIT-staged Pass-2 Symmetric (`0B` spill, scalar-row dot products):
      - `use_bst4=True`  + `LS_REORD` (`183r, 5 blk/SM`, `sp_t4` & `pf_t4`): wins A08-M (16.97 us, e16), A01-M (18.28 us, e16), G06-L (13.96 us, e8)!
      - `use_bst4=False` + `LSOPT_R`  (`157r, 6 blk/SM`, `sp_gtilde` & `pf_packed`): wins A01-L (76.32 us, e8), A08-L (68.28 us, e4)!
    """
    block_threads = 128
    apb = block_threads // e_split
    sh = {4: "2", 8: "3", 16: "4"}[e_split]
    dm_off = 256
    smem_bytes = (dm_off + apb * 44) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    if use_bst4:
        ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    args = [
        "ptr addrspace(1) readonly %ltype",
        "ptr addrspace(1) readonly %act_aos",
        "ptr addrspace(1) readonly %act_edge",
        "ptr addrspace(1) readonly %act_cnt",
        "ptr addrspace(1) readonly %sp_packed",
        "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) readonly %dm_aos",
        "ptr addrspace(1) %force",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero32 = f32_lit(0.0)
    s3l = f32_lit(S3)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi, pfin = ir.tmp("pfi"), ir.tmp("pfin")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, %entry ], [ {pfin}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_b, label %pf_e\npf_b:")
    ir.st_s(pfi, ir.ld_g("%pf_packed", ir.sext64(pfi)))
    ir.emit(f"  {pfin} = add nuw nsw i32 {pfi}, 128\n  br label %pf_lp\npf_e:")

    la = ir.ilshr(tid, sh)
    lane = ir.iand(tid, str(e_split - 1))
    atom = ir.iadd(ir.imul(bid, str(apb)), la)
    a64 = ir.sext64(atom)
    ok = ir.icmp("slt", atom, "%N")
    sa64 = ir.sel(ok, a64, "0", "i64")
    a_dm_g = ir.imul(sa64, "48", "i64")
    dmi_base = ir.iadd(str(dm_off), ir.imul(la, "44"))
    ir.emit(f"  br i1 {ok}, label %dmi_go, label %dmi_e\ndmi_go:")
    if e_split >= 16:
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

    ti = ir.ld_g("%ltype", sa64, "i32", 4)
    cnt = ir.sel(ok, ir.ld_g("%act_cnt", sa64, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64")
    tiK = ir.imul(ti, "%K")
    nb_m1 = ir.isub("%N_BINS", "1")
    inv_h2 = ir.fmul(f32_lit(2.0), "%inv_h")

    def bst4(sc_f: str, v_a: str, v_c: str) -> str:
        rv = ir.tmp("b4")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {sc_f}, <4 x float> {v_a}, <4 x float> {v_c})")
        return rv

    def vmul(a: str, b: str) -> str:
        rv = ir.tmp("vm")
        ir.emit(f"  {rv} = fmul <4 x float> {a}, {b}")
        return rv

    def vadd(a: str, b: str) -> str:
        rv = ir.tmp("va")
        ir.emit(f"  {rv} = fadd <4 x float> {a}, {b}")
        return rv

    def hsum4(v: str) -> str:
        e = _extract4_v7(ir, v)
        return ir.fadd(ir.fadd(e[0], e[1]), ir.fadd(e[2], e[3]))

    ir.emit("  br label %lh\nlh:")
    k_phi, k_next = ir.tmp("k"), ir.tmp("kn")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %dmi_e ], [ {k_next}, %em ]")
    ap = [ir.tmp(f"f{c}") for c in range(3)]
    an = [ir.tmp(f"fn{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {ap[c]} = phi float [ {zero32}, %dmi_e ], [ {an[c]}, %em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k_phi, cnt)}, label %eb, label %ld\neb:")
    e_idx = ir.iadd(row_base, ir.sext64(k_phi), "i64")
    pk = ir.ld_g("%act_aos", e_idx, "i32", 4)
    ux, uy, uz, r = ir.ld_g4("%act_edge", ir.ishl(e_idx, "2", "i64"))
    j = ir.iand(pk, "8388607")
    j64 = ir.zext64(j)
    tj = ir.ilshr(pk, "23")
    inv_r = ir.frcp(r)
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
    pb_ij = ir.imul(ir.iadd(tiK, tj), "16")
    pb_ji = ir.imul(ir.iadd(ir.imul(tj, "%K"), ti), "16")
    sb_base = ir.imul(ir.sext64(k_bin), "32", "i64")
    jb_g = ir.imul(j64, "48", "i64")
    jd0, jdp, _, _ = ir.ld_g4("%dm_aos", jb_g)
    dE_dchi = ir.fma(
        ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ir.fadd(ir.ld_s(ir.iadd(dmi_base, "1")), jdp),
        ir.fmul(ir.fmul(f32_lit(2.0), chi), ir.fadd(ir.ld_s(dmi_base), jd0)),
    )

    if use_bst4:
        t15 = ir.fmul(f32_lit(1.5), t)
        t2ih = ir.fmul(inv_h2, t)
        d1v = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb_base, "20", "i64"))
        d2v = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb_base, "24", "i64"))
        d3v = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb_base, "28", "i64"))
        dgt1 = bst4(t2ih, bst4(t15, d3v, d2v), bst4("%inv_h", d1v, "zeroinitializer"))
        sci1 = _ld_s4_v(ir, ir.iadd(pb_ij, "8"))
        shi1 = _ld_s4_v(ir, ir.iadd(pb_ij, "12"))
        scj1 = _ld_s4_v(ir, ir.iadd(pb_ji, "8"))
        shj1 = _ld_s4_v(ir, ir.iadd(pb_ji, "12"))
        is0_47 = _ld_s4_v(ir, ir.iadd(dmi_base, "8"))
        js0_47 = _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "8", "i64"))
        dE_dr_phi = hsum4(vmul(dgt1, vadd(vmul(is0_47, sci1), vmul(js0_47, scj1))))
        dE_dchi = ir.fadd(dE_dchi, hsum4(vadd(vmul(is0_47, shi1), vmul(js0_47, shj1))))

        c0v = _ld_g4_v(ir, "%sp_packed", sb_base)
        c1v = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb_base, "4", "i64"))
        c2v = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb_base, "8", "i64"))
        c3v = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb_base, "12", "i64"))
        gt0 = bst4(t, bst4(t, bst4(t, c3v, c2v), c1v), c0v)
        dgt0 = bst4(t2ih, bst4(t15, c3v, c2v), bst4("%inv_h", c1v, "zeroinitializer"))
        sci0 = _ld_s4_v(ir, pb_ij)
        shi0 = _ld_s4_v(ir, ir.iadd(pb_ij, "4"))
        scj0 = _ld_s4_v(ir, pb_ji)
        shj0 = _ld_s4_v(ir, ir.iadd(pb_ji, "4"))
        pi_v = bst4(chi, shi0, vmul(gt0, sci0))
        dpi_v = bst4(dchi_dr, shi0, vmul(dgt0, sci0))
        pj_v = bst4(chi, shj0, vmul(gt0, scj0))
        dpj_v = bst4(dchi_dr, shj0, vmul(dgt0, scj0))
        is0_03 = _ld_s4_v(ir, ir.iadd(dmi_base, "4"))
        js0_03 = _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "4", "i64"))
        dE_dr_phi = ir.fadd(dE_dr_phi, hsum4(vadd(vmul(is0_03, dpi_v), vmul(js0_03, dpj_v))))
        pic_l = list(_extract4_v7(ir, bst4(chi, pi_v, "zeroinitializer")))
        pjc_l = list(_extract4_v7(ir, bst4(chi, pj_v, "zeroinitializer")))
        dpic_l = list(_extract4_v7(ir, bst4(dchi_dr, pi_v, bst4(chi, dpi_v, "zeroinitializer"))))
        dpjc_l = list(_extract4_v7(ir, bst4(dchi_dr, pj_v, bst4(chi, dpj_v, "zeroinitializer"))))
    else:
        js0_47 = ir.ld_g4("%dm_aos", ir.iadd(jb_g, "8", "i64"))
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
        js0_03 = ir.ld_g4("%dm_aos", ir.iadd(jb_g, "4", "i64"))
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
    g_ux, g_uy, g_uz = zero32, zero32, zero32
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


# =============================================================================
# Stage-2 v12 (v8 Release) Vectorized 128-bit `st_g4` + 3K Piggyback Clear +
# Cell-Centric SMEM Neighbor Builder (`0B` spill, strict IEEE FP32/FP64!)
# =============================================================================

def _patch_roba_stg4(
    ir_txt: str, M: int,
    OFF_BUFA: int, OFF_DMST: int, OFF_SCR: int, OFF_CACHE: int, OFF_ISTD: int,
) -> str:
    """Upgrade `emit_roba_v8_soa_sram` 64-bit `st_g2` flush to 128-bit `st_g4` (`M*12` threads, `0.00e+00` bit-exact!)."""
    idx = ir_txt.index("rbp_s2:")
    end_fn = ir_txt.index("\n}\n", idx)
    head = ir_txt[:idx]
    sh_m = {4: 2, 16: 4}[M]
    n_fl = M * 12
    s = [
        "rbp_s2:",
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %f4_tid = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        "  %f4_bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        f"  %f4_bn = shl i32 %f4_bid, {sh_m}",
        "  %f4_rem = mul i32 %N, 48",
        "  %f4_bn48 = mul i32 %f4_bn, 48",
        "  %f4_rem2 = sub i32 %f4_rem, %f4_bn48",
        "  %f4_t4 = shl nuw nsw i32 %f4_tid, 2",
        f"  %f4_ok1 = icmp ult i32 %f4_tid, {n_fl}",
        "  %f4_ok2 = icmp slt i32 %f4_t4, %f4_rem2",
        "  %f4_ok = and i1 %f4_ok1, %f4_ok2",
        "  br i1 %f4_ok, label %f4_fl, label %f4_done",
        "f4_fl:",
        "  %f4_m = mul nuw nsw i32 %f4_tid, 342",
        "  %f4_la = lshr i32 %f4_m, 12",
        "  %f4_la12 = mul nuw nsw i32 %f4_la, 12",
        "  %f4_c4 = sub nuw nsw i32 %f4_tid, %f4_la12",
        "  %f4_ch0 = shl nuw nsw i32 %f4_c4, 2",
    ]
    for k in range(4):
        ck = "%f4_ch0" if k == 0 else f"%f4_ch{k}"
        if k > 0:
            s.append(f"  {ck} = or i32 %f4_ch0, {k}")
        s.append(f"  %f4_sh{k} = shl nuw nsw i32 {ck}, {sh_m}")
        s.append(f"  %f4_o{k} = add nuw nsw i32 %f4_sh{k}, %f4_la")
        s.append(f"  %f4_i{k} = add nuw nsw i32 %f4_o{k}, {OFF_DMST}")
        s.append(f"  %f4_p{k} = getelementptr float, ptr addrspace(3) @global_smem, i32 %f4_i{k}")
        s.append(f"  %f4_v{k}s = load float, ptr addrspace(3) %f4_p{k}, align 4")
    s += [
        "  %f4_isc0 = icmp eq i32 %f4_c4, 0",
        "  br i1 %f4_isc0, label %f4_dm1, label %f4_st",
        "f4_dm1:",
        f"  %f4_ip_i = add nuw nsw i32 %f4_la, {OFF_CACHE + M}",
        "  %f4_ip_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %f4_ip_i",
        "  %f4_invp = load float, ptr addrspace(3) %f4_ip_p, align 4",
        f"  %f4_d0_i = add nuw nsw i32 %f4_la, {OFF_SCR + 84 * M}",
        "  %f4_d0_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %f4_d0_i",
        "  %f4_dp0 = load float, ptr addrspace(3) %f4_d0_p, align 4",
    ]
    for k in range(1, 6):
        s += [
            f"  %f4_d{k}_i = add nuw nsw i32 %f4_la, {OFF_SCR + (84 + k) * M}",
            f"  %f4_d{k}_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %f4_d{k}_i",
            f"  %f4_dv{k} = load float, ptr addrspace(3) %f4_d{k}_p, align 4",
            f"  %f4_dp{k} = fadd float %f4_dp{k-1}, %f4_dv{k}",
        ]
    s += [
        f"  %f4_dd_i = add nuw nsw i32 %f4_la, {OFF_BUFA + 61 * M}",
        "  %f4_dd_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %f4_dd_i",
        "  %f4_ddv = load float, ptr addrspace(3) %f4_dd_p, align 4",
        f"  %f4_is_p = getelementptr float, ptr addrspace(3) @global_smem, i32 {OFF_ISTD + 61}",
        "  %f4_isv = load float, ptr addrspace(3) %f4_is_p, align 4",
        "  %f4_dd61 = fmul float %f4_ddv, %f4_isv",
        "  %f4_ndp = fneg float %f4_dp5",
        "  %f4_dm1a = call float @llvm.fma.f32(float %f4_ndp, float %f4_invp, float %f4_dd61)",
        "  %f4_hinvp = fmul float 0x3FE0000000000000, %f4_invp",
        "  %f4_dm1v = fmul float %f4_dm1a, %f4_hinvp",
        "  br label %f4_st",
        "f4_st:",
        "  %f4_v1 = phi float [ %f4_v1s, %f4_fl ], [ %f4_dm1v, %f4_dm1 ]",
        "  %f4_q0 = insertelement <4 x float> undef, float %f4_v0s, i32 0",
        "  %f4_q1 = insertelement <4 x float> %f4_q0, float %f4_v1, i32 1",
        "  %f4_q2 = insertelement <4 x float> %f4_q1, float %f4_v2s, i32 2",
        "  %f4_q3 = insertelement <4 x float> %f4_q2, float %f4_v3s, i32 3",
        "  %f4_bn64 = sext i32 %f4_bn to i64",
        "  %f4_b48 = mul nsw i64 %f4_bn64, 48",
        "  %f4_t464 = zext i32 %f4_t4 to i64",
        "  %f4_gidx = add nsw i64 %f4_b48, %f4_t464",
        "  %f4_gp = getelementptr float, ptr addrspace(1) %dm_out, i64 %f4_gidx",
        "  store <4 x float> %f4_q3, ptr addrspace(1) %f4_gp, align 16",
        "  br label %f4_done",
        "f4_done:",
        "  ret void",
        "}",
    ]
    return head + "\n".join(s) + ir_txt[end_fn + 2:]


def emit_sup_m4_v12_stg4_ir(
    fn_name: str, u72: int = 9, u96: int = 12, pf_w: int = 1, reg_res: bool = False
) -> tuple[str, int, int]:
    """`sup_m4_5grp_ks8_2x4_bst4` + 48-thread 128-bit `st_g4` flush (wins G06-S, A08-S, A01-S, G06-M!)."""
    ir_txt, bx, sm = emit_sup_m4_5grp_ks8_2x4_bst4_ir(fn_name, u72=u72, u96=u96, pf_w=pf_w, reg_res=reg_res)
    return _patch_roba_stg4(ir_txt, 4, 960, 1728, 1344, 704, 366), bx, sm


def emit_sup_m16_v12_stg4_ir(
    fn_name: str, split_s0: bool = False, u72: int = 6, u96: int = 6, pf_w: int = 2, pf_x: int = 0
) -> tuple[str, int, int]:
    """`sup_m16_4x4_ks4_bst4` + 192-thread 128-bit `st_g4` flush (wins A01-M, A08-M, G06-L!)."""
    ir_txt, bx, sm = emit_sup_m16_4x4_ks4_bst4_ir(fn_name, split_s0=split_s0, u72=u72, u96=u96, pf_w=pf_w, pf_x=pf_x)
    return _patch_roba_stg4(ir_txt, 16, 2240, 5312, 3776, 1216, 366), bx, sm


def emit_rfr_m16_4x4_v12_stg4_ir(
    fn_name: str = "rfr_m16_4x4_ks4_u3_3", u72: int = 3, u96: int = 3, pf_w: int = 1
) -> tuple[str, int, int]:
    """`rfr_m16_4x4_ks4_bst4` + 192-thread 128-bit `st_g4` flush (`59r, 0B, 5 blk/SM`, wins A01-L & A08-L!)."""
    ir_txt, bx, sm = emit_rfr_m16_4x4_ks4_bst4_ir(fn_name, u72=u72, u96=u96, pf_w=pf_w)
    return _patch_roba_stg4(ir_txt, 16, 0, 3072, 1536, 6144, 7278), bx, sm


def emit_p1_v12_ec_stg4_ir(fn_name: str = "p1_v10_ec_cs_ls", cell_in_smem: bool = True) -> tuple[str, int, int]:
    """`p1_v10_ec_cs` + 168-float4 128-bit `st_g4` moments writeback (with 100%-safe scalar fallback for tail/non-mult-4 `N`)."""
    ir_txt, bx, sm = emit_p1_v10_ec_ir(fn_name, cell_in_smem=cell_in_smem)
    idx = ir_txt.index("wb_se:")
    end_fn = ir_txt.index("\n}\n", idx)
    head = ir_txt[:idx]
    mom_s_off = 288
    s = [
        "wb_se:",
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %g4_tid = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        "  %g4_bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %g4_bn = shl i32 %g4_bid, 4",
        "  %g4_n64 = sext i32 %N to i64",
        "  %g4_n3 = and i32 %N, 3",
        "  %g4_al = icmp eq i32 %g4_n3, 0",
        "  %g4_end = add nuw nsw i32 %g4_bn, 16",
        "  %g4_full = icmp sle i32 %g4_end, %N",
        "  %g4_fast = and i1 %g4_al, %g4_full",
        "  br i1 %g4_fast, label %g4_f0, label %g4_slow",
        "g4_f0:",
        "  %g4_c0 = lshr i32 %g4_tid, 2",
        "  %g4_q0 = shl nuw nsw i32 %g4_tid, 2",
        "  %g4_m0 = and i32 %g4_q0, 12",
        f"  %g4_si0 = add nuw nsw i32 %g4_q0, {mom_s_off}",
        "  %g4_sp0 = getelementptr float, ptr addrspace(3) @global_smem, i32 %g4_si0",
        "  %g4_v0 = load <4 x float>, ptr addrspace(3) %g4_sp0, align 16",
        "  %g4_c0_64 = zext i32 %g4_c0 to i64",
        "  %g4_row0 = mul nsw i64 %g4_c0_64, %g4_n64",
        "  %g4_ga0 = add nuw nsw i32 %g4_bn, %g4_m0",
        "  %g4_ga0_64 = sext i32 %g4_ga0 to i64",
        "  %g4_go0 = add nsw i64 %g4_row0, %g4_ga0_64",
        "  %g4_gp0 = getelementptr float, ptr addrspace(1) %moments, i64 %g4_go0",
        "  store <4 x float> %g4_v0, ptr addrspace(1) %g4_gp0, align 16",
        "  %g4_ok1 = icmp ult i32 %g4_tid, 40",
        "  br i1 %g4_ok1, label %g4_f1, label %g4_dn",
        "g4_f1:",
        "  %g4_fi1 = add nuw nsw i32 %g4_tid, 128",
        "  %g4_c1 = lshr i32 %g4_fi1, 2",
        "  %g4_q1 = shl nuw nsw i32 %g4_fi1, 2",
        "  %g4_m1 = and i32 %g4_q1, 12",
        f"  %g4_si1 = add nuw nsw i32 %g4_q1, {mom_s_off}",
        "  %g4_sp1 = getelementptr float, ptr addrspace(3) @global_smem, i32 %g4_si1",
        "  %g4_v1 = load <4 x float>, ptr addrspace(3) %g4_sp1, align 16",
        "  %g4_c1_64 = zext i32 %g4_c1 to i64",
        "  %g4_row1 = mul nsw i64 %g4_c1_64, %g4_n64",
        "  %g4_ga1 = add nuw nsw i32 %g4_bn, %g4_m1",
        "  %g4_ga1_64 = sext i32 %g4_ga1 to i64",
        "  %g4_go1 = add nsw i64 %g4_row1, %g4_ga1_64",
        "  %g4_gp1 = getelementptr float, ptr addrspace(1) %moments, i64 %g4_go1",
        "  store <4 x float> %g4_v1, ptr addrspace(1) %g4_gp1, align 16",
        "  br label %g4_dn",
        "g4_slow:",
        "  br label %g4_slp",
        "g4_slp:",
        "  %g4_sfi = phi i32 [ %g4_tid, %g4_slow ], [ %g4_sfin, %g4_sle ]",
        "  %g4_sok = icmp slt i32 %g4_sfi, 672",
        "  br i1 %g4_sok, label %g4_slb, label %g4_dn",
        "g4_slb:",
        "  %g4_sfc = lshr i32 %g4_sfi, 4",
        "  %g4_sfa = and i32 %g4_sfi, 15",
        "  %g4_sga = add nsw i32 %g4_bn, %g4_sfa",
        "  %g4_sgok = icmp slt i32 %g4_sga, %N",
        "  br i1 %g4_sgok, label %g4_slst, label %g4_sle",
        "g4_slst:",
        f"  %g4_ssi = add nuw nsw i32 %g4_sfi, {mom_s_off}",
        "  %g4_ssp = getelementptr float, ptr addrspace(3) @global_smem, i32 %g4_ssi",
        "  %g4_sv = load float, ptr addrspace(3) %g4_ssp, align 4",
        "  %g4_sfc64 = sext i32 %g4_sfc to i64",
        "  %g4_sga64 = sext i32 %g4_sga to i64",
        "  %g4_srow = mul nsw i64 %g4_sfc64, %g4_n64",
        "  %g4_sgo = add nsw i64 %g4_srow, %g4_sga64",
        "  %g4_sgp = getelementptr float, ptr addrspace(1) %moments, i64 %g4_sgo",
        "  store float %g4_sv, ptr addrspace(1) %g4_sgp, align 4",
        "  br label %g4_sle",
        "g4_sle:",
        "  %g4_sfin = add nuw nsw i32 %g4_sfi, 128",
        "  br label %g4_slp",
        "g4_dn:",
        "  ret void",
        "}",
    ]
    return head + "\n".join(s) + ir_txt[end_fn + 2:], bx, sm


def emit_p2s_v11_jit_256_ir(fn_name: str = "p2s_v11_jit_256_e16", e_split: int = 16) -> tuple[str, int, int]:
    """256-thread JIT Edge-Cached Pass-2 Symmetric (`157r, 0B spill, 3 blk/SM=24w/SM`, wins A08-M at 17.08 us!)."""
    block_threads = 256
    apb = block_threads // e_split
    sh = {4: "2", 8: "3", 16: "4", 32: "5"}[e_split]
    dm_off = 256
    smem_bytes = (dm_off + apb * 44) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %ltype",
        "ptr addrspace(1) readonly %act_aos",
        "ptr addrspace(1) readonly %act_edge",
        "ptr addrspace(1) readonly %act_cnt",
        "ptr addrspace(1) readonly %sp_packed",
        "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) readonly %dm_aos",
        "ptr addrspace(1) %force",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero32 = f32_lit(0.0)
    s3l = f32_lit(S3)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi, pfin = ir.tmp("pfi"), ir.tmp("pfin")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, %entry ], [ {pfin}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_b, label %pf_e\npf_b:")
    ir.st_s(pfi, ir.ld_g("%pf_packed", ir.sext64(pfi)))
    ir.emit(f"  {pfin} = add nuw nsw i32 {pfi}, {block_threads}\n  br label %pf_lp\npf_e:")

    la = ir.ilshr(tid, sh)
    lane = ir.iand(tid, str(e_split - 1))
    atom = ir.iadd(ir.imul(bid, str(apb)), la)
    a64 = ir.sext64(atom)
    ok = ir.icmp("slt", atom, "%N")
    sa64 = ir.sel(ok, a64, "0", "i64")
    a_dm_g = ir.imul(sa64, "48", "i64")
    dmi_base = ir.iadd(str(dm_off), ir.imul(la, "44"))
    ir.emit(f"  br i1 {ok}, label %dmi_go, label %dmi_e\ndmi_go:")
    if e_split >= 16:
        ir.emit(f"  br i1 {ir.icmp('ult', lane, '11')}, label %dmi_g1, label %dmi_e\ndmi_g1:")
        l4 = ir.ishl(lane, "2")
        _st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4), "i64")))
    else:
        l4_0 = ir.ishl(lane, "2")
        _st_s4(ir, ir.iadd(dmi_base, l4_0), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4_0), "i64")))
        ir.emit(f"  br i1 {ir.icmp('ult', lane, '3')}, label %dmi_g2, label %dmi_e\ndmi_g2:")
        l4_1 = ir.ishl(ir.iadd(lane, "8"), "2")
        _st_s4(ir, ir.iadd(dmi_base, l4_1), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4_1), "i64")))
    ir.emit("  br label %dmi_e\ndmi_e:")
    ir.syncthreads()

    ti = ir.ld_g("%ltype", sa64, "i32", 4)
    cnt = ir.sel(ok, ir.ld_g("%act_cnt", sa64, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64")
    tiK = ir.imul(ti, "%K")
    nb_m1 = ir.isub("%N_BINS", "1")

    ir.emit("  br label %lh\nlh:")
    k_phi, k_next = ir.tmp("k"), ir.tmp("kn")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %dmi_e ], [ {k_next}, %em ]")
    ap = [ir.tmp(f"f{c}") for c in range(3)]
    an = [ir.tmp(f"fn{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {ap[c]} = phi float [ {zero32}, %dmi_e ], [ {an[c]}, %em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k_phi, cnt)}, label %eb, label %ld\neb:")
    e_idx = ir.iadd(row_base, ir.sext64(k_phi), "i64")
    pk = ir.ld_g("%act_aos", e_idx, "i32", 4)
    ux, uy, uz, r = ir.ld_g4("%act_edge", ir.ishl(e_idx, "2", "i64"))
    j = ir.iand(pk, "8388607")
    j64 = ir.zext64(j)
    tj = ir.ilshr(pk, "23")
    inv_r = ir.frcp(r)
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
    pb_ij = ir.imul(ir.iadd(tiK, tj), "16")
    pb_ji = ir.imul(ir.iadd(ir.imul(tj, "%K"), ti), "16")
    sb_base = ir.imul(ir.sext64(k_bin), "32", "i64")
    jb_g = ir.imul(j64, "48", "i64")
    jd0, jdp, _, _ = ir.ld_g4("%dm_aos", jb_g)
    dE_dchi = ir.fma(
        ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ir.fadd(ir.ld_s(ir.iadd(dmi_base, "1")), jdp),
        ir.fmul(ir.fmul(f32_lit(2.0), chi), ir.fadd(ir.ld_s(dmi_base), jd0)),
    )
    js0_47 = ir.ld_g4("%dm_aos", ir.iadd(jb_g, "8", "i64"))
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
    js0_03 = ir.ld_g4("%dm_aos", ir.iadd(jb_g, "4", "i64"))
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
    g_ux, g_uy, g_uz = zero32, zero32, zero32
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
            pj_c = ir.fneg(pjc_l[c]) if row_idx < 3 else pjc_l[c]
            dpj_c = ir.fneg(dpjc_l[c]) if row_idx < 3 else dpjc_l[c]
            db_val = ir.fma(pj_c, j_row[c], ir.fma(pic_l[c], i_row[c], db_val))
            dr_row = ir.fma(dpj_c, j_row[c], ir.fma(dpic_l[c], i_row[c], dr_row))
        dE_dr = ir.fma(bi_w, dr_row, dE_dr)
        if row_idx == 0:
            g_ux = db_val
        elif row_idx == 1:
            g_uy = db_val
        elif row_idx == 2:
            g_uz = db_val
        elif row_idx == 3:
            s3d = ir.fmul(s3l, db_val)
            g_ux = ir.fma(s3d, uy, g_ux)
            g_uy = ir.fma(s3d, ux, g_uy)
        elif row_idx == 4:
            s3d = ir.fmul(s3l, db_val)
            g_uy = ir.fma(s3d, uz, g_uy)
            g_uz = ir.fma(s3d, uy, g_uz)
        elif row_idx == 5:
            g_ux = ir.fsub(g_ux, ir.fmul(db_val, ux))
            g_uy = ir.fsub(g_uy, ir.fmul(db_val, uy))
            g_uz = ir.fma(f32_lit(2.0), ir.fmul(db_val, uz), g_uz)
        elif row_idx == 6:
            s3d = ir.fmul(s3l, db_val)
            g_ux = ir.fma(s3d, uz, g_ux)
            g_uz = ir.fma(s3d, ux, g_uz)
        else:
            s3d = ir.fmul(s3l, db_val)
            g_ux = ir.fma(s3d, ux, g_ux)
            g_uy = ir.fsub(g_uy, ir.fmul(s3d, uy))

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


def _inject_piggyback_clear_reb(ir_txt: str) -> str:
    """Piggyback 1-thread `%rebuild[0] -> 0` + `%rebuild[1] += 1` inside `nh_t0:` (eliminates `cond_clear_reb` inside MUSA graphs!)."""
    patch = (
        "nh_t0:\n"
        "  %pb_r0 = load i32, ptr addrspace(1) %rebuild, align 4\n"
        "  %pb_nz = icmp ne i32 %pb_r0, 0\n"
        "  br i1 %pb_nz, label %pb_clr, label %pb_clre\n"
        "pb_clr:\n"
        "  store i32 0, ptr addrspace(1) %rebuild, align 4\n"
        "  %pb_rcp = getelementptr i32, ptr addrspace(1) %rebuild, i64 1\n"
        "  %pb_rc0 = load i32, ptr addrspace(1) %pb_rcp, align 4\n"
        "  %pb_rc1 = add nsw i32 %pb_rc0, 1\n"
        "  store i32 %pb_rc1, ptr addrspace(1) %pb_rcp, align 4\n"
        "  br label %pb_clre\n"
        "pb_clre:\n"
    )
    assert "nh_t0:\n" in ir_txt
    return ir_txt.replace("nh_t0:\n", patch, 1)


def emit_integ_coop_v9_pb_ir(
    fn_name: str, block_n: int = 256, do_skin_check: bool = True, clear_reb_pb: bool = False
) -> tuple[str, int, int]:
    """`integ_coop_v9` with optional zero-cost piggyback `cond_clear_reb` inside `nh_t0:` (when `clear_reb_pb=True`)."""
    ir_txt, bx, sm = emit_integ_coop_v9_ir(fn_name, block_n=block_n, do_skin_check=do_skin_check)
    if clear_reb_pb:
        ir_txt = _inject_piggyback_clear_reb(ir_txt)
    return ir_txt, bx, sm


def emit_integ_1p_pb_ir(
    fn_name: str, block_n: int, atoms_per_thr: int = 1, do_skin_check: bool = True, clear_reb_pb: bool = False
) -> tuple[str, int, int]:
    """`integ_1p` with optional zero-cost piggyback `cond_clear_reb` inside `nh_t0:` (when `clear_reb_pb=True`)."""
    from emit_infer_v5 import emit_step2_nh_step1_1pass_v2_ir
    ir_txt, bx, sm = emit_step2_nh_step1_1pass_v2_ir(fn_name, block_n=block_n, atoms_per_thr=atoms_per_thr, do_skin_check=do_skin_check)
    if clear_reb_pb:
        ir_txt = _inject_piggyback_clear_reb(ir_txt)
    return ir_txt, bx, sm


def emit_cond_nbr_cc2_4_ir(
    fn_name: str = "cond_nbr_cc2_4", block_n: int = 128, lanes_j: int = 4, max_mpc: int = 192
) -> tuple[str, int, int]:
    """2D Cell-Centric SMEM-Cached Conditional Neighbor Builder (`51r, 0B spill, 18 blk/SM`, wins A08-L by `-22.5 us`!).

    1 block = 1 cell `cid`; cooperatively caches each of the 27 neighbor cells' `pos_f4[j]` into SMEM ONCE
    (22x fewer global loads!). Guards `ccnt_raw > max_mpc` by flagging `*ovf = 1` for safe retry fallback.
    Args (16): reb, pos_f4, cell32, cell_cnt, cell_atoms, nbr, nbr_cnt, ovf,
               r2_cut(f32), N, CAP, NX, NY, NZ, MPC, force
    """
    apb = block_n // lanes_j
    sh_lj = {2: "1", 4: "2", 8: "3"}[lanes_j]
    OFF_JX = 0
    OFF_JY = max_mpc
    OFF_JZ = 2 * max_mpc
    OFF_JID = 3 * max_mpc
    OFF_C32 = 4 * max_mpc
    OFF_SCNT = OFF_C32 + 16
    smem_bytes = (OFF_SCNT + apb) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %reb",
        "ptr addrspace(1) readonly %pos_f4",
        "ptr addrspace(1) readonly %cell32",
        "ptr addrspace(1) readonly %cell_cnt",
        "ptr addrspace(1) readonly %cell_atoms",
        "ptr addrspace(1) writeonly %nbr",
        "ptr addrspace(1) writeonly %nbr_cnt",
        "ptr addrspace(1) writeonly %ovf",
        "float %r2_cut",
        "i32 %N", "i32 %CAP", "i32 %NX", "i32 %NY", "i32 %NZ", "i32 %MPC", "i32 %force",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_n)
    ir.emit(f"  br i1 {ir.icmp('ne', '%force', '0')}, label %work, label %chk_r\nchk_r:")
    ir.emit(f"  br i1 {ir.icmp('ne', ir.ld_g('%reb', '0', 'i32', 4), '0')}, label %work, label %done\nwork:")

    tid = ir.tid_x()
    cid = ir.ctaid_x()
    n_cells = ir.imul(ir.imul("%NX", "%NY"), "%NZ")
    ir.emit(f"  br i1 {ir.icmp('slt', cid, n_cells)}, label %c_ok, label %done\nc_ok:")
    cnt_c_raw = ir.ld_g("%cell_cnt", ir.sext64(cid), "i32", 4)
    mpc_eff = ir.sel(ir.icmp("slt", "%MPC", str(max_mpc)), "%MPC", str(max_mpc), "i32")
    cnt_c = ir.sel(ir.icmp("sle", cnt_c_raw, mpc_eff), cnt_c_raw, mpc_eff, "i32")
    ir.emit(f"  br i1 {ir.icmp('sgt', cnt_c_raw, str(max_mpc))}, label %c_ovf, label %c_chk0\nc_ovf:")
    ir.st_g("%ovf", "0", "1", "i32", 4)
    ir.emit("  br label %done\nc_chk0:")
    ir.emit(f"  br i1 {ir.icmp('sgt', cnt_c, '0')}, label %c_go, label %done\nc_go:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc32, label %lc32e\nlc32:")
    ir.st_s(ir.iadd(str(OFF_C32), tid), ir.ld_g("%cell32", ir.zext64(tid)))
    ir.emit("  br label %lc32e\nlc32e:")
    ir.syncthreads()
    c32 = [ir.ld_s_const(OFF_C32 + k) for k in range(9)]

    nxy = ir.imul("%NX", "%NY")
    bz = ir.tmp("bz")
    rem = ir.tmp("rem")
    by = ir.tmp("by")
    bx = ir.tmp("bx")
    ir.emit(f"  {bz} = udiv i32 {cid}, {nxy}\n  {rem} = urem i32 {cid}, {nxy}\n  {by} = udiv i32 {rem}, %NX\n  {bx} = urem i32 {rem}, %NX")
    mpc64 = ir.sext64("%MPC")
    cap64 = ir.sext64("%CAP")
    my_ca_base = ir.imul(ir.sext64(cid), mpc64, "i64")
    la = ir.ilshr(tid, sh_lj)
    ln = ir.iand(tid, str(lanes_j - 1))
    p_sc = ir.tmp("psc")
    ir.emit(f"  {p_sc} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_SCNT), la)}")

    ir.emit("  br label %ib_lp\nib_lp:")
    ib0, ib0_n = ir.tmp("ib0"), ir.tmp("ib0n")
    ir.emit(f"  {ib0} = phi i32 [ 0, %lc32e ], [ {ib0_n}, %ib_end ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ib0, cnt_c)}, label %ib_go, label %done\nib_go:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(apb))}, label %zc, label %zce\nzc:")
    ir.st_s(ir.iadd(str(OFF_SCNT), tid), "0", "i32", 4)
    ir.emit("  br label %zce\nzce:")
    ir.syncthreads()

    ia = ir.iadd(ib0, la)
    act_i = ir.icmp("slt", ia, cnt_c)
    ia_safe = ir.sel(act_i, ia, "0", "i32")
    atom_i = ir.ld_g("%cell_atoms", ir.iadd(my_ca_base, ir.sext64(ia_safe), "i64"), "i32", 4)
    a64 = ir.sext64(atom_i)
    xi, yi, zi, _ = ir.ld_g4("%pos_f4", ir.ishl(a64, "2", "i64"))
    row_base = ir.imul(a64, cap64, "i64")

    ir.emit("  br label %nc_lp\nnc_lp:")
    nc, nc_n = ir.tmp("nc"), ir.tmp("ncn")
    ir.emit(f"  {nc} = phi i32 [ 0, %zce ], [ {nc_n}, %nc_end ]")
    ir.emit(f"  br i1 {ir.icmp('slt', nc, '27')}, label %nc_b, label %nc_done\nnc_b:")
    oz0 = ir.tmp("oz0")
    r0 = ir.tmp("r0")
    oy0 = ir.tmp("oy0")
    ox0 = ir.tmp("ox0")
    ir.emit(f"  {oz0} = udiv i32 {nc}, 9\n  {r0} = urem i32 {nc}, 9\n  {oy0} = udiv i32 {r0}, 3\n  {ox0} = urem i32 {r0}, 3")
    rz = ir.iadd(bz, ir.isub(oz0, "1"))
    ry = ir.iadd(by, ir.isub(oy0, "1"))
    rx = ir.iadd(bx, ir.isub(ox0, "1"))
    sz = ir.sel(ir.icmp("slt", rz, "0"), "-1", ir.sel(ir.icmp("sge", rz, "%NZ"), "1", "0", "i32"), "i32")
    sy = ir.sel(ir.icmp("slt", ry, "0"), "-1", ir.sel(ir.icmp("sge", ry, "%NY"), "1", "0", "i32"), "i32")
    sx = ir.sel(ir.icmp("slt", rx, "0"), "-1", ir.sel(ir.icmp("sge", rx, "%NX"), "1", "0", "i32"), "i32")
    nbz = ir.isub(rz, ir.imul(sz, "%NZ"))
    nby = ir.isub(ry, ir.imul(sy, "%NY"))
    nbx = ir.isub(rx, ir.imul(sx, "%NX"))
    ncid = ir.iadd(ir.imul(ir.iadd(ir.imul(nbz, "%NY"), nby), "%NX"), nbx)
    ccnt_r = ir.ld_g("%cell_cnt", ir.sext64(ncid), "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('sgt', ccnt_r, str(max_mpc))}, label %nc_ovf, label %nc_go\nnc_ovf:")
    ir.st_g("%ovf", "0", "1", "i32", 4)
    ir.emit("  br label %nc_go\nnc_go:")
    ccnt = ir.sel(ir.icmp("sle", ccnt_r, mpc_eff), ccnt_r, mpc_eff, "i32")
    ca_base = ir.imul(ir.sext64(ncid), mpc64, "i64")
    sxf = ir.sitofp32(sx)
    syf = ir.sitofp32(sy)
    szf = ir.sitofp32(sz)
    shx = ir.fma(szf, c32[6], ir.fma(syf, c32[3], ir.fmul(sxf, c32[0])))
    shy = ir.fma(szf, c32[7], ir.fma(syf, c32[4], ir.fmul(sxf, c32[1])))
    shz = ir.fma(szf, c32[8], ir.fma(syf, c32[5], ir.fmul(sxf, c32[2])))
    sh_bits = ir.ior(ir.ishl(ir.iadd(sx, "3"), "23"), ir.ior(ir.ishl(ir.iadd(sy, "3"), "26"), ir.ishl(ir.iadd(sz, "3"), "29")))
    same_img = ir.iand(ir.icmp("eq", sx, "0"), ir.iand(ir.icmp("eq", sy, "0"), ir.icmp("eq", sz, "0"), "i1"), "i1")

    ir.emit("  br label %ldj_lp\nldj_lp:")
    jm, jmn = ir.tmp("jm"), ir.tmp("jmn")
    ir.emit(f"  {jm} = phi i32 [ {tid}, %nc_go ], [ {jmn}, %ldj_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', jm, ccnt)}, label %ldj_b, label %ldj_e\nldj_b:")
    jid = ir.ld_g("%cell_atoms", ir.iadd(ca_base, ir.sext64(jm), "i64"), "i32", 4)
    xj, yj, zj, _ = ir.ld_g4("%pos_f4", ir.ishl(ir.sext64(jid), "2", "i64"))
    ir.st_s(ir.iadd(str(OFF_JX), jm), ir.fadd(xj, shx))
    ir.st_s(ir.iadd(str(OFF_JY), jm), ir.fadd(yj, shy))
    ir.st_s(ir.iadd(str(OFF_JZ), jm), ir.fadd(zj, shz))
    ir.st_s(ir.iadd(str(OFF_JID), jm), jid, "i32", 4)
    ir.emit(f"  {jmn} = add nuw nsw i32 {jm}, {block_n}\n  br label %ldj_lp\nldj_e:")
    ir.syncthreads()

    ir.emit(f"  br i1 {act_i}, label %sc_lp, label %nc_end\nsc_lp:")
    m, mn = ir.tmp("m"), ir.tmp("mn")
    ir.emit(f"  {m} = phi i32 [ {ln}, %ldj_e ], [ {mn}, %sc_nxt ]")
    ir.emit(f"  br i1 {ir.icmp('slt', m, ccnt)}, label %sc_b, label %nc_end\nsc_b:")
    dx = ir.fsub(ir.ld_s(ir.iadd(str(OFF_JX), m)), xi)
    dy = ir.fsub(ir.ld_s(ir.iadd(str(OFF_JY), m)), yi)
    dz = ir.fsub(ir.ld_s(ir.iadd(str(OFF_JZ), m)), zi)
    r2 = ir.fma(dz, dz, ir.fma(dy, dy, ir.fmul(dx, dx)))
    j_s = ir.ld_s(ir.iadd(str(OFF_JID), m), "i32", 4)
    not_self = ir.ior(ir.icmp("ne", j_s, atom_i), ir.icmp("eq", same_img, "0", "i1"), "i1")
    ir.emit(f"  br i1 {ir.iand(not_self, ir.fcmp('olt', r2, '%r2_cut'), 'i1')}, label %sc_hit, label %sc_nxt\nsc_hit:")
    sl = ir.tmp("sl")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {p_sc}, i32 1 monotonic")
    ir.emit(f"  br i1 {ir.icmp('slt', sl, '%CAP')}, label %sc_st, label %sc_ovf\nsc_st:")
    ir.st_g("%nbr", ir.iadd(row_base, ir.sext64(sl), "i64"), ir.ior(j_s, sh_bits), "i32", 4)
    ir.emit("  br label %sc_nxt\nsc_ovf:")
    ir.st_g("%ovf", "0", "1", "i32", 4)
    ir.emit("  br label %sc_nxt\nsc_nxt:")
    ir.emit(f"  {mn} = add nuw nsw i32 {m}, {lanes_j}\n  br label %sc_lp\nnc_end:")
    ir.syncthreads()
    ir.emit(f"  {nc_n} = add nuw nsw i32 {nc}, 1\n  br label %nc_lp\nnc_done:")

    ir.syncthreads()
    ir.emit(f"  br i1 {ir.iand(act_i, ir.icmp('eq', ln, '0'), 'i1')}, label %wb_cnt, label %ib_end\nwb_cnt:")
    raw_c1 = ir.ld_s(ir.iadd(str(OFF_SCNT), la), "i32", 4)
    ir.st_g("%nbr_cnt", a64, ir.sel(ir.icmp("slt", raw_c1, "%CAP"), raw_c1, "%CAP", "i32"), "i32", 4)
    ir.emit("  br label %ib_end\nib_end:")
    ir.emit(f"  {ib0_n} = add nuw nsw i32 {ib0}, {apb}\n  br label %ib_lp\ndone:")
    ir.end_kernel()
    return ir.finish(), block_n, smem_bytes


# =============================================================================
# Stage-2 v14 (v9 Release) Dual `bst4.src12` Transposed Contraction Pass-2 +
# 128-bit `ld_g4` Preload + Double-Buffered `pf_x=2` `rfr_m16_4x4` (`0B` spill!)
# =============================================================================


def _emit_rfr_preload_ldg4(
    ir: MtgpuIR, M: int, sh_m: str,
    OFF_WA1: int, OFF_WA2: int, OFF_WP2: int,
    OFF_MEAN: int, OFF_ISTD: int, OFF_TE: int,
    OFF_LT: int, OFF_BUFB: int, OFF_MOM_SAVE: int,
):
    """128-bit `ld_g4` preload of `moments[42, 16]` (168 float4s in ONE pass; safe scalar fallback for non-mult-4 `N`!)."""
    assert M == 16 and sh_m == "4"
    zero = f32_lit(0.0)
    tid0 = ir.tid_x()
    tid64_0 = ir.zext64(tid0)
    base_n = ir.ishl(ir.ctaid_x(), sh_m)
    n64 = ir.sext64("%N")
    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("rc")
        le = ir.lbl("rce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid0, str(n_el))}, label %{lt}, label %{le}\n{lt}:")
        v = ir.ld_g(src_ptr, tid64_0)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid0, "2"), ir.iand(tid0, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid0, str(dst)), v)
        ir.emit(f"  br label %{le}\n{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid0, '70')}, label %rc_ms, label %rc_te_chk\nrc_ms:")
    ir.st_s(ir.iadd(tid0, str(OFF_MEAN)), ir.ld_g("%mean", tid64_0))
    ir.st_s(ir.iadd(tid0, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64_0))
    ir.emit("  br label %rc_te_chk\nrc_te_chk:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid0, ir.ishl('%K', '3'))}, label %rc_te, label %rc_lt_c\nrc_te:")
    ir.st_s(ir.iadd(tid0, str(OFF_TE)), ir.ld_g("%te", tid64_0))
    ir.emit("  br label %rc_lt_c\nrc_lt_c:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid0, '16')}, label %rc_lt, label %rc_mom\nrc_lt:")
    at_lt = ir.iadd(base_n, tid0)
    ok_lt = ir.icmp("slt", at_lt, "%N")
    lt_v = ir.sel(ok_lt, ir.ld_g("%ltype", ir.sext64(ir.sel(ok_lt, at_lt, "0", "i32")), "i32", 4), "0", "i32")
    ir.st_s(ir.iadd(str(OFF_LT), tid0), ir.bitcast(lt_v, "i32", "float"))
    ir.emit("  br label %rc_mom\nrc_mom:")

    # Fast 128-bit `ld_g4` path when `(N & 3) == 0` and `base_n + 16 <= N`; otherwise 100%-exact scalar fallback!
    fast_ok = ir.iand(ir.icmp("eq", ir.iand("%N", "3"), "0"), ir.icmp("sle", ir.iadd(base_n, "16"), "%N"), "i1")
    ir.emit(f"  br i1 {fast_ok}, label %rm_f4c, label %rm_slow\nrm_f4c:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid0, '168')}, label %rm_f4, label %rm_dn\nrm_f4:")
    ch4 = ir.ilshr(tid0, "2")
    q4 = ir.ishl(tid0, "2")
    m4 = ir.iand(q4, "12")
    go4 = ir.iadd(ir.imul(ir.zext64(ch4), n64, "i64"), ir.sext64(ir.iadd(base_n, m4)), "i64")
    gp4 = ir.tmp("rmgp")
    gv4 = ir.tmp("rmgv")
    ir.emit(f"  {gp4} = getelementptr float, ptr addrspace(1) %moments, i64 {go4}")
    ir.emit(f"  {gv4} = load <4 x float>, ptr addrspace(1) {gp4}, align 16")
    sp_b = ir.tmp("rmspb")
    ir.emit(f"  {sp_b} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_BUFB), q4)}")
    ir.emit(f"  store <4 x float> {gv4}, ptr addrspace(3) {sp_b}, align 16")
    ir.emit(f"  br i1 {ir.icmp('ult', tid0, '88')}, label %rm_f4s, label %rm_dn\nrm_f4s:")
    sp_s = ir.tmp("rmsps")
    ir.emit(f"  {sp_s} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_MOM_SAVE), q4)}")
    ir.emit(f"  store <4 x float> {gv4}, ptr addrspace(3) {sp_s}, align 16")
    ir.emit("  br label %rm_dn\nrm_slow:")
    for pass_i in range(0, 672, 384):
        ti_m = tid0 if pass_i == 0 else ir.iadd(tid0, str(pass_i))
        lt_m = ir.lbl("rms")
        le_m = ir.lbl("rmse")
        if pass_i + 384 > 672:
            ir.emit(f"  br i1 {ir.icmp('ult', ti_m, '672')}, label %{lt_m}, label %{le_m}\n{lt_m}:")
        ch_m = ir.ilshr(ti_m, "4")
        la_m = ir.iand(ti_m, "15")
        at_m = ir.iadd(base_n, la_m)
        ok_m = ir.icmp("slt", at_m, "%N")
        mv = ir.sel(
            ok_m,
            ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_m), n64, "i64"), ir.sext64(ir.sel(ok_m, at_m, "0", "i32")), "i64")),
            zero,
        )
        ir.st_s(ir.iadd(str(OFF_BUFB), ti_m), mv)
        if pass_i < 352:
            lts = ir.lbl("rmss")
            les = ir.lbl("rmsse")
            ir.emit(f"  br i1 {ir.icmp('ult', ti_m, '352')}, label %{lts}, label %{les}\n{lts}:")
            ir.st_s(ir.iadd(str(OFF_MOM_SAVE), ti_m), mv)
            ir.emit(f"  br label %{les}\n{les}:")
        if pass_i + 384 > 672:
            ir.emit(f"  br label %{le_m}\n{le_m}:")
    ir.emit("  br label %rm_dn\nrm_dn:")
    ir.syncthreads()


def emit_rfr_m16_4x4_v14_ir(
    fn_name: str = "rfr_m16_4x4_ks4_u3_3",
    u72: int = 3,
    u96: int = 3,
    pf_w: int = 2,
    pf_x: int = 2,
) -> tuple[str, int, int]:
    """**`59r, 0B, 5 blk/SM (60w)` `rfr_m16_4x4_v14`**:
    168-float4 128-bit `ld_g4` preload (with safe non-mult-4 scalar fallback) + `pf_w=2, pf_x=2` double-buffered SMEM `X`
    prefetch + 192-thread 128-bit `st_g4` ROBA flush (`0.00e+00` bit-exact, wins A08-L `-4.64 us` & A01-L `-5.19 us`!).
    """
    M = 16
    R = 4
    n_threads = 384
    sh_m = "4"
    stride_buf = 96 * M
    OFF_BUFA = 0
    OFF_BUFB = stride_buf
    OFF_CACHE = 4 * stride_buf
    OFF_C = OFF_CACHE + 64 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    OFF_LT = OFF_C + 256
    OFF_MOM_SAVE = OFF_C + 272
    smem_bytes = (OFF_MOM_SAVE + 22 * M) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    base_n = ir.ishl(ir.ctaid_x(), sh_m)
    _emit_rfr_preload_ldg4(ir, M, sh_m, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_LT, OFF_BUFB, OFF_MOM_SAVE)
    emit_rof_v8_soa_sram(ir, ir.tid_x(), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_LT)

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "3")
        ks = ir.iand(ir.ilshr(t, "2"), "3")
        cg = ir.ilshr(t, "4")
        return t, mg, ks, cg, ir.ishl(mg, "2"), ir.iadd(ir.ishl(cg, "2"), ks)

    def st_my(buf: int, vals, sync: bool = True):
        _, _, _, _, m0, c_out = _idx()
        _st_s4(ir, ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, "4"), m0)), vals[0], vals[1], vals[2], vals[3])
        if sync:
            ir.syncthreads()

    def ld_my(buf: int):
        _, _, _, _, m0, c_out = _idx()
        return list(_ld_s4(ir, ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, "4"), m0))))

    def ld_b1(ptr: str):
        _, _, _, _, _, c_out = _idx()
        return ir.ld_g(ptr, ir.zext64(c_out))

    def mm(tag: str, w_arg: str, K: int, src_buf: int):
        t, mg, ks, cg, m0, _ = _idx()
        w_id = ir.ilshr(t, "5")
        csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        sb_m = OFF_BUFA + src_buf * stride_buf
        chunk = K // 4
        u_eff = u72 if K == 72 else u96
        assert chunk % u_eff == 0
        n_iters = chunk // u_eff
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")
        xoff0 = ir.iadd(str(sb_m), ir.iadd(ir.ishl(ks, "4"), m0))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp, itn = f"%{tag}_it", f"%{tag}_itn"
        wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"
        xop, xon = f"%{tag}_xo", f"%{tag}_xon"
        ap = [f"%{tag}_p{r}" for r in range(R)]
        an = [f"%{tag}_n{r}" for r in range(R)]
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        for r in range(R):
            ir.emit(f"  {ap[r]} = phi <4 x float> [ zeroinitializer, %{tag}_pre ], [ {an[r]}, %{tag}_lp ]")

        def ld_wv(u_i: int) -> str:
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 32}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return v

        def ld_xv(u_i: int):
            return _ld_s4(ir, xop if u_i == 0 else ir.iadd(xop, str(u_i * 64)))

        cur = list(ap)
        wbuf = {k: ld_wv(k) for k in range(min(pf_w, u_eff))}
        xbuf = {k: ld_xv(k) for k in range(min(pf_x, u_eff))}
        for u in range(u_eff):
            if u + pf_w < u_eff:
                wbuf[u + pf_w] = ld_wv(u + pf_w)
            if pf_x > 0:
                if u + pf_x < u_eff:
                    xbuf[u + pf_x] = ld_xv(u + pf_x)
                xs = xbuf[u]
            else:
                xs = ld_xv(u)
            nxt = []
            for r in range(R):
                ov = an[r] if u == u_eff - 1 else ir.tmp("av")
                ir.emit(f"  {ov} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {xs[r]}, <4 x float> {wbuf[u]}, <4 x float> {cur[r]})")
                nxt.append(ov)
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 32}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 64}")
        ir.emit(f"  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x()
        b0 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "2"), "1"), "0")
        b1 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "3"), "1"), "0")
        out_r = []
        for r in range(R):
            e = _extract4_v7(ir, an[r])
            p0 = ir.fadd(ir.sel(b0, e[1], e[0]), ir.shfl_xor_f32(ir.sel(b0, e[0], e[1]), "4"))
            p2 = ir.fadd(ir.sel(b0, e[3], e[2]), ir.shfl_xor_f32(ir.sel(b0, e[2], e[3]), "4"))
            out_r.append(ir.fadd(ir.sel(b1, p2, p0), ir.shfl_xor_f32(ir.sel(b1, p0, p2), "8")))
        return out_r

    z0 = mm("l0", "%w0", 72, 0)
    b0v = ld_b1("%b0")
    hd0 = [_silu_dsilu(ir, ir.fadd(z0[r], b0v)) for r in range(R)]
    st_my(1, [x[0] for x in hd0], False)
    st_my(2, [x[1] for x in hd0], True)
    z1 = mm("l1", "%w1", 96, 1)
    b1v = ld_b1("%b1")
    h0r = ld_my(1)
    sd1 = [_silu_dsilu(ir, ir.fadd(z1[r], b1v)) for r in range(R)]
    st_my(0, [ir.fadd(h0r[r], sd1[r][0]) for r in range(R)], False)
    st_my(3, [x[1] for x in sd1], True)
    z2 = mm("l2", "%w2", 96, 0)
    b2v = ld_b1("%b2")
    w3v = ld_b1("%w3")
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, ir.fadd(z2[r], b2v))[1]) for r in range(R)], True)
    t2 = mm("b2", "%w2T", 96, 1)
    w3v2 = ld_b1("%w3")
    ds1r = ld_my(3)
    dh1 = [ir.fadd(w3v2, t2[r]) for r in range(R)]
    st_my(3, dh1, False)
    st_my(0, [ir.fmul(dh1[r], ds1r[r]) for r in range(R)], True)
    t1 = mm("b1", "%w1T", 96, 0)
    dh1r = ld_my(3)
    ds0r = ld_my(2)
    st_my(1, [ir.fmul(ir.fadd(dh1r[r], t1[r]), ds0r[r]) for r in range(R)], True)
    dd = mm("b0", "%w0T", 96, 1)
    st_my(0, dd, True)
    emit_roba_v8_soa_sram(ir, ir.tid_x(), base_n, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUFA + 2 * stride_buf, OFF_MOM_SAVE)
    ir.end_kernel()
    ir_txt = _patch_roba_stg4(ir.finish(), 16, OFF_BUFA, OFF_BUFA + 2 * stride_buf, OFF_BUFB, OFF_CACHE, OFF_ISTD)
    return ir_txt, n_threads, smem_bytes


def emit_p2s_v14_dual_bst4_ir(
    fn_name: str,
    e_split: int = 8,
    noz: bool = False,
    skip_self_br: bool = False,
    block_threads: int = 128,
) -> tuple[str, int, int]:
    """**ALL-9-SCALE Winner `p2s_v14_dual_bst4`** (`169–189r, 0B spill, 2–5 blk/SM`, strict IEEE FP32, `sp_t4/pf_t4`!):
      - Reverses contraction order across rows `0..7` using 34 `@llvm.musa.fma.f.bst4.src12` + 8 `vmul` (replaces 141 scalar FMAs!).
      - Exact tangential projection identity for `row 5`: `(-ux,-uy,2*uz) = (0,0,3*uz) - u`, and `(I - u u^T) u == 0` identically!
      - `noz=True` replaces `bst4(sc, v, zeroinitializer)` with splat+`fmul` (`-15..-20` regs!).
      - `skip_self_br=True` omits `j != atom` branch; MUST ONLY be dispatched when box min perp height > `max(15.0, 2*(6+skin)+1)`!
      - Supports `block_threads=256, e_split=32` (`apb=8`) for `A08-S`!
    """
    apb = block_threads // e_split
    sh = {4: "2", 8: "3", 16: "4", 32: "5"}[e_split]
    dm_off = 256
    smem_bytes = (dm_off + apb * 44) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    args = [
        "ptr addrspace(1) readonly %ltype",
        "ptr addrspace(1) readonly %act_aos",
        "ptr addrspace(1) readonly %act_edge",
        "ptr addrspace(1) readonly %act_cnt",
        "ptr addrspace(1) readonly %sp_t4",
        "ptr addrspace(1) readonly %pf_t4",
        "ptr addrspace(1) readonly %dm_aos",
        "ptr addrspace(1) %force",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero32 = f32_lit(0.0)
    s3l = f32_lit(S3)

    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi, pfin = ir.tmp("pfi"), ir.tmp("pfin")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, %entry ], [ {pfin}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_b, label %pf_e\npf_b:")
    ir.st_s(pfi, ir.ld_g("%pf_t4", ir.sext64(pfi)))
    ir.emit(f"  {pfin} = add nuw nsw i32 {pfi}, {block_threads}\n  br label %pf_lp\npf_e:")

    la = ir.ilshr(tid, sh)
    lane = ir.iand(tid, str(e_split - 1))
    atom = ir.iadd(ir.imul(bid, str(apb)), la)
    a64 = ir.sext64(atom)
    ok = ir.icmp("slt", atom, "%N")
    sa64 = ir.sel(ok, a64, "0", "i64")
    a_dm_g = ir.imul(sa64, "48", "i64")
    dmi_base = ir.iadd(str(dm_off), ir.imul(la, "44"))
    ir.emit(f"  br i1 {ok}, label %dmi_go, label %dmi_e\ndmi_go:")
    if e_split >= 16:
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

    ti = ir.ld_g("%ltype", sa64, "i32", 4)
    cnt = ir.sel(ok, ir.ld_g("%act_cnt", sa64, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64")
    tiK = ir.imul(ti, "%K")
    nb_m1 = ir.isub("%N_BINS", "1")
    inv_h2 = ir.fmul(f32_lit(2.0), "%inv_h")

    def bst4(sc_f: str, v_a: str, v_c: str) -> str:
        rv = ir.tmp("b4")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {sc_f}, <4 x float> {v_a}, <4 x float> {v_c})")
        return rv

    def vscale(sc_f: str, v_a: str) -> str:
        if not noz:
            return bst4(sc_f, v_a, "zeroinitializer")
        s0 = ir.tmp("sp0")
        sv = ir.tmp("spv")
        rv = ir.tmp("vsc")
        ir.emit(f"  {s0} = insertelement <4 x float> undef, float {sc_f}, i32 0")
        ir.emit(f"  {sv} = shufflevector <4 x float> {s0}, <4 x float> undef, <4 x i32> zeroinitializer")
        ir.emit(f"  {rv} = fmul <4 x float> {sv}, {v_a}")
        return rv

    def vmul(a: str, b: str) -> str:
        rv = ir.tmp("vm")
        ir.emit(f"  {rv} = fmul <4 x float> {a}, {b}")
        return rv

    def vadd(a: str, b: str) -> str:
        rv = ir.tmp("va")
        ir.emit(f"  {rv} = fadd <4 x float> {a}, {b}")
        return rv

    def vneg(a: str) -> str:
        rv = ir.tmp("vn")
        ir.emit(f"  {rv} = fneg <4 x float> {a}")
        return rv

    def hsum4(v: str) -> str:
        e = _extract4_v7(ir, v)
        return ir.fadd(ir.fadd(e[0], e[1]), ir.fadd(e[2], e[3]))

    ir.emit("  br label %lh\nlh:")
    k_phi, k_next = ir.tmp("k"), ir.tmp("kn")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %dmi_e ], [ {k_next}, %em ]")
    ap = [ir.tmp(f"f{c}") for c in range(3)]
    an = [ir.tmp(f"fn{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {ap[c]} = phi float [ {zero32}, %dmi_e ], [ {an[c]}, %em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k_phi, cnt)}, label %eb, label %ld\neb:")

    e_idx = ir.iadd(row_base, ir.sext64(k_phi), "i64")
    pk = ir.ld_g("%act_aos", e_idx, "i32", 4)
    ux, uy, uz, r = ir.ld_g4("%act_edge", ir.ishl(e_idx, "2", "i64"))
    j = ir.iand(pk, "8388607")
    j64 = ir.zext64(j)
    tj = ir.ilshr(pk, "23")
    inv_r = ir.frcp(r)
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
    pb_ij = ir.imul(ir.iadd(tiK, tj), "16")
    pb_ji = ir.imul(ir.iadd(ir.imul(tj, "%K"), ti), "16")
    sb_base = ir.imul(ir.sext64(k_bin), "32", "i64")
    jb_g = ir.imul(j64, "48", "i64")

    jd0, jdp, _, _ = ir.ld_g4("%dm_aos", jb_g)
    dE_dchi = ir.fma(
        ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ir.fadd(ir.ld_s(ir.iadd(dmi_base, "1")), jdp),
        ir.fmul(ir.fmul(f32_lit(2.0), chi), ir.fadd(ir.ld_s(dmi_base), jd0)),
    )

    t15 = ir.fmul(f32_lit(1.5), t)
    t2ih = ir.fmul(inv_h2, t)
    d1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "20", "i64"))
    d2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "24", "i64"))
    d3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "28", "i64"))
    dgt1 = bst4(t2ih, bst4(t15, d3v, d2v), vscale("%inv_h", d1v))
    sci1 = _ld_s4_v(ir, ir.iadd(pb_ij, "8"))
    shi1 = _ld_s4_v(ir, ir.iadd(pb_ij, "12"))
    scj1 = _ld_s4_v(ir, ir.iadd(pb_ji, "8"))
    shj1 = _ld_s4_v(ir, ir.iadd(pb_ji, "12"))
    is0_47 = _ld_s4_v(ir, ir.iadd(dmi_base, "8"))
    js0_47 = _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "8", "i64"))
    dE_dr_phi = hsum4(vmul(dgt1, vadd(vmul(is0_47, sci1), vmul(js0_47, scj1))))
    dE_dchi = ir.fadd(dE_dchi, hsum4(vadd(vmul(is0_47, shi1), vmul(js0_47, shj1))))

    c0v = _ld_g4_v(ir, "%sp_t4", sb_base)
    c1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "4", "i64"))
    c2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "8", "i64"))
    c3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "12", "i64"))
    gt0 = bst4(t, bst4(t, bst4(t, c3v, c2v), c1v), c0v)
    dgt0 = bst4(t2ih, bst4(t15, c3v, c2v), vscale("%inv_h", c1v))
    sci0 = _ld_s4_v(ir, pb_ij)
    shi0 = _ld_s4_v(ir, ir.iadd(pb_ij, "4"))
    scj0 = _ld_s4_v(ir, pb_ji)
    shj0 = _ld_s4_v(ir, ir.iadd(pb_ji, "4"))
    pi_v = bst4(chi, shi0, vmul(gt0, sci0))
    dpi_v = bst4(dchi_dr, shi0, vmul(dgt0, sci0))
    pj_v = bst4(chi, shj0, vmul(gt0, scj0))
    dpj_v = bst4(dchi_dr, shj0, vmul(dgt0, scj0))
    is0_03 = _ld_s4_v(ir, ir.iadd(dmi_base, "4"))
    js0_03 = _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "4", "i64"))
    dE_dr_phi = ir.fadd(dE_dr_phi, hsum4(vadd(vmul(is0_03, dpi_v), vmul(js0_03, dpj_v))))
    pic_v = vscale(chi, pi_v)
    dpic_v = bst4(dchi_dr, pi_v, vscale(chi, dpi_v))
    pjc_v = vscale(chi, pj_v)
    dpjc_v = bst4(dchi_dr, pj_v, vscale(chi, dpj_v))
    dE_dr = ir.fma(dE_dchi, dchi_dr, dE_dr_phi)

    def contract_8rows(load_row_fn, l1_neg: bool):
        sx = ir.fmul(s3l, ux)
        sy = ir.fmul(s3l, uy)
        sz = ir.fmul(s3l, uz)
        nsy = ir.fneg(sy)
        u3z = ir.fmul(f32_lit(3.0), uz)
        lb3 = ir.fmul(sx, uy)
        lb4 = ir.fmul(sy, uz)
        lb5 = ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5))
        lb6 = ir.fmul(sx, uz)
        lb7 = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))
        r0 = load_row_fn(0)
        r1 = load_row_fn(1)
        r2 = load_row_fn(2)
        if l1_neg:
            gx, gy, gz = vneg(r0), vneg(r1), vneg(r2)
            ar = bst4(ir.fneg(uz), r2, bst4(ir.fneg(uy), r1, vscale(ir.fneg(ux), r0)))
        else:
            gx, gy, gz = r0, r1, r2
            ar = bst4(uz, r2, bst4(uy, r1, vscale(ux, r0)))
        r3 = load_row_fn(3)
        ar = bst4(lb3, r3, ar)
        gx = bst4(sy, r3, gx)
        gy = bst4(sx, r3, gy)
        r4 = load_row_fn(4)
        ar = bst4(lb4, r4, ar)
        gy = bst4(sz, r4, gy)
        gz = bst4(sy, r4, gz)
        r5 = load_row_fn(5)
        ar = bst4(lb5, r5, ar)
        gz = bst4(u3z, r5, gz)
        r6 = load_row_fn(6)
        ar = bst4(lb6, r6, ar)
        gx = bst4(sz, r6, gx)
        gz = bst4(sx, r6, gz)
        r7 = load_row_fn(7)
        ar = bst4(lb7, r7, ar)
        gx = bst4(sx, r7, gx)
        gy = bst4(nsy, r7, gy)
        return ar, gx, gy, gz

    ar_i, gxi_v, gyi_v, gzi_v = contract_8rows(lambda r_i: _ld_s4_v(ir, ir.iadd(dmi_base, str(12 + r_i * 4))), False)
    ar_j, gxj_v, gyj_v, gzj_v = contract_8rows(lambda r_i: _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, str(12 + r_i * 4), "i64")), True)
    dE_dr = ir.fadd(dE_dr, hsum4(vadd(vmul(ar_i, dpic_v), vmul(ar_j, dpjc_v))))
    g_ux = hsum4(vadd(vmul(gxi_v, pic_v), vmul(gxj_v, pjc_v)))
    g_uy = hsum4(vadd(vmul(gyi_v, pic_v), vmul(gyj_v, pjc_v)))
    g_uz = hsum4(vadd(vmul(gzi_v, pic_v), vmul(gzj_v, pjc_v)))

    scale_u = ir.fma(ir.fneg(ir.dot3(g_ux, g_uy, g_uz, ux, uy, uz)), inv_r, dE_dr)
    ex = ir.fma(scale_u, ux, ir.fmul(g_ux, inv_r))
    ey = ir.fma(scale_u, uy, ir.fmul(g_uy, inv_r))
    ez = ir.fma(scale_u, uz, ir.fmul(g_uz, inv_r))
    upd = [ir.fadd(ap[0], ex), ir.fadd(ap[1], ey), ir.fadd(ap[2], ez)]

    if skip_self_br:
        j3 = ir.imul(j64, "3", "i64")
        for sub_c, ev in enumerate((ex, ey, ez)):
            pj_ptr = ir.tmp("pj")
            idx_j = j3 if sub_c == 0 else ir.iadd(j3, str(sub_c), "i64")
            ir.emit(f"  {pj_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_j}")
            ir.emit(f"  %oa_{sub_c} = atomicrmw fadd ptr addrspace(1) {pj_ptr}, float {ir.fneg(ev)} monotonic, align 4")
        ir.emit("  br label %em\nem:")
        for c in range(3):
            ir.emit(f"  {an[c]} = phi float [ {upd[c]}, %eb ]")
    else:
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




# ==============================================================================
# Stage-2 v10 Self-Contained Native MTGPU Winners (ZERO scratch/ dependency!):
#   1. `emit_p1_v16_bt_ir`        : Block-tiled contiguous `moments` (guarded `(N&15)==0`) + `no_self` (guarded `min_h>15`)
#   2. `emit_rfr_v16_vec_silu_ir` : Hardware vector `exp2.f.bst4 + rcp.f.bst4` SiLU + optional block-tiled `moments`
#   3. `emit_sup_m16_v16_ir`      : `sup_m16_v12_stg4` upgraded with hardware vector `exp2.f.bst4 + rcp.f.bst4` SiLU
#   4. `emit_integ_coop_v10_ir`   : ZERO-`membar.gl` native L2-coherent `atomicrmw i64` + Early-Wakeup + Deg-4 Horner FP64 exp
#   5. `emit_integ_1p_v10_fast_ir`: Unrolled Deg-4 Horner FP64 exp straight-line NH + piggyback `clear_reb`
# ==============================================================================


def _horner_exp64_deg4(ir: MtgpuIR, x: str) -> str:
    """Degree-4 Horner FP64 exp(x): error < 8.3e-18 for |x| <= 1e-3 (far below FP64 eps 2.2e-16!)."""
    p = f64_lit(1.0 / 24.0)
    for inv_f in (1.0 / 6.0, 0.5, 1.0, 1.0):
        p = ir.dfma(p, x, f64_lit(inv_f))
    return p


def emit_p1_v16_bt_ir(
    fn_name: str,
    no_self: bool = False,
    block_tiled: bool = True,
) -> tuple[str, int, int]:
    """`p1_v16`: `cell_in_smem` + optional `no_self` (`min_h > max(15, 2*(6+skin)+1)`) + block-tiled `[N/16, 42, 16]` `moments`!"""
    block_threads = 128
    cell_s_off, act_s_off, mom_s_off = 256, 272, 288
    smem_bytes = (mom_s_off + 42 * 16) * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_packed", "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %act_aos",
        "ptr addrspace(1) writeonly %act_edge", "ptr addrspace(1) writeonly %act_cnt",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi, pfin = ir.tmp("pfi"), ir.tmp("pfin")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, %entry ], [ {pfin}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_b, label %pf_e\npf_b:")
    ir.st_s(pfi, ir.ld_g("%pf_packed", ir.sext64(pfi)))
    ir.emit(f"  {pfin} = add nuw nsw i32 {pfi}, 128\n  br label %pf_lp\npf_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc, label %lce\nlc:")
    ir.st_s(ir.iadd(str(cell_s_off), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %lce\nlce:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '16')}, label %za, label %zae\nza:")
    ir.st_s(ir.iadd(str(act_s_off), tid), "0", "i32", 4)
    ir.emit("  br label %zae\nzae:")
    ir.syncthreads()

    la = ir.ilshr(tid, "3")
    lane = ir.iand(tid, "7")
    base_n = ir.ishl(bid, "4")
    atom = ir.iadd(base_n, la)
    a64 = ir.sext64(atom)
    n64 = ir.sext64("%N")
    ok = ir.icmp("slt", atom, "%N")
    sa64 = ir.sel(ok, a64, "0", "i64")
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    cnt = ir.sel(ok, ir.ld_g("%nbr_cnt", sa64, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64")
    tiK = ir.imul(ti, "%K")
    nb_m1 = ir.isub("%N_BINS", "1")
    cf = lambda k: ir.ld_s_const(cell_s_off + k)

    ir.emit("  br label %lh\nlh:")
    kp, kn = ir.tmp("k"), ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {lane}, %zae ], [ {kn}, %em ]")
    ap = [ir.tmp(f"a{c}") for c in range(42)]
    an = [ir.tmp(f"an{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %zae ], [ {an[c]}, %em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt)}, label %el, label %ld\nel:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %eb, label %em\neb:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r)
    uy = ir.fmul(dy, inv_r)
    uz = ir.fmul(dz, inv_r)
    tj = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("px")
    ir.emit(f"  {px_h} = xor i32 {atom}, {j}")
    kh_v = ir.tmp("kh")
    ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j, atom)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    cond_cp = kh_v if no_self else ir.ior(ir.icmp("eq", j, atom), kh_v, "i1")
    ir.emit(f"  br i1 {cond_cp}, label %cp, label %cpe\ncp:")
    pa, sl = ir.tmp("pac"), ir.tmp("asl")
    ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(act_s_off), la)}")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
    e_idx = ir.iadd(row_base, ir.sext64(sl), "i64")
    ir.st_g("%act_aos", e_idx, ir.ior(j, ir.ishl(tj, "23"), "i32"), "i32", 4)
    _st_g4(ir, "%act_edge", ir.ishl(e_idx, "2", "i64"), ux, uy, uz, r)
    ir.emit("  br label %cpe\ncpe:")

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
    pb_b = ir.imul(ir.iadd(tiK, tj), "16")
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

    if block_tiled:
        fast_ok = ir.icmp("eq", ir.iand("%N", "15"), "0")
        ir.emit(f"  br i1 {fast_ok}, label %g4_f0, label %g4_slow\ng4_f0:")
        bb = ir.imul(ir.zext64(bid), "672", "i64")
        q0 = ir.ishl(tid, "2")
        sp0, v0 = ir.tmp("sp0"), ir.tmp("v0")
        ir.emit(f"  {sp0} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(q0, str(mom_s_off))}\n  {v0} = load <4 x float>, ptr addrspace(3) {sp0}, align 16")
        gp0 = ir.tmp("gp0")
        ir.emit(f"  {gp0} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.iadd(bb, ir.zext64(q0), 'i64')}\n  store <4 x float> {v0}, ptr addrspace(1) {gp0}, align 16")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '40')}, label %g4_f1, label %dn\ng4_f1:")
        q1 = ir.ishl(ir.iadd(tid, "128"), "2")
        sp1, v1 = ir.tmp("sp1"), ir.tmp("v1")
        ir.emit(f"  {sp1} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(q1, str(mom_s_off))}\n  {v1} = load <4 x float>, ptr addrspace(3) {sp1}, align 16")
        gp1 = ir.tmp("gp1")
        ir.emit(f"  {gp1} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.iadd(bb, ir.zext64(q1), 'i64')}\n  store <4 x float> {v1}, ptr addrspace(1) {gp1}, align 16")
        ir.emit("  br label %dn\ng4_slow:")
    else:
        fast_ok = ir.iand(ir.icmp("eq", ir.iand("%N", "3"), "0"), ir.icmp("sle", ir.iadd(base_n, "16"), "%N"), "i1")
        ir.emit(f"  br i1 {fast_ok}, label %g4_f0, label %g4_slow\ng4_f0:")
        c0 = ir.ilshr(tid, "2")
        q0 = ir.ishl(tid, "2")
        m0 = ir.iand(q0, "12")
        sp0, v0 = ir.tmp("sp0"), ir.tmp("v0")
        ir.emit(f"  {sp0} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(q0, str(mom_s_off))}\n  {v0} = load <4 x float>, ptr addrspace(3) {sp0}, align 16")
        gp0 = ir.tmp("gp0")
        ir.emit(f"  {gp0} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.iadd(ir.imul(ir.zext64(c0), n64, 'i64'), ir.sext64(ir.iadd(base_n, m0)), 'i64')}\n  store <4 x float> {v0}, ptr addrspace(1) {gp0}, align 16")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '40')}, label %g4_f1, label %dn\ng4_f1:")
        fi1 = ir.iadd(tid, "128")
        c1 = ir.ilshr(fi1, "2")
        q1 = ir.ishl(fi1, "2")
        m1 = ir.iand(q1, "12")
        sp1, v1 = ir.tmp("sp1"), ir.tmp("v1")
        ir.emit(f"  {sp1} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(q1, str(mom_s_off))}\n  {v1} = load <4 x float>, ptr addrspace(3) {sp1}, align 16")
        gp1 = ir.tmp("gp1")
        ir.emit(f"  {gp1} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.iadd(ir.imul(ir.zext64(c1), n64, 'i64'), ir.sext64(ir.iadd(base_n, m1)), 'i64')}\n  store <4 x float> {v1}, ptr addrspace(1) {gp1}, align 16")
        ir.emit("  br label %dn\ng4_slow:")
    ir.emit("  br label %slp\nslp:")
    sfi, sfin = ir.tmp("sfi"), ir.tmp("sfin")
    ir.emit(f"  {sfi} = phi i32 [ {tid}, %g4_slow ], [ {sfin}, %sle ]")
    ir.emit(f"  br i1 {ir.icmp('slt', sfi, '672')}, label %slb, label %dn\nslb:")
    sfc = ir.ilshr(sfi, "4")
    sfa = ir.iand(sfi, "15")
    sga = ir.iadd(base_n, sfa)
    ir.emit(f"  br i1 {ir.icmp('slt', sga, '%N')}, label %slst, label %sle\nslst:")
    sv = ir.ld_s(ir.iadd(sfi, str(mom_s_off)))
    ir.st_g("%moments", ir.iadd(ir.imul(ir.zext64(sfc), n64, "i64"), ir.sext64(sga), "i64"), sv)
    ir.emit("  br label %sle\nsle:")
    ir.emit(f"  {sfin} = add nuw nsw i32 {sfi}, 128\n  br label %slp\ndn:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def emit_rfr_v16_vec_silu_ir(fn_name: str = "rfr_v16_bt", block_tiled: bool = True) -> tuple[str, int, int]:
    """`rfr_m16_4x4_v14` + hardware vector `exp2.f.bst4 + rcp.f.bst4` SiLU + optional block-tiled `[N/16, 42, 16]` `moments`!"""
    M, R, n_threads, sh_m = 16, 4, 384, "4"
    stride_buf = 96 * M
    OFF_BUFA, OFF_BUFB, OFF_CACHE = 0, stride_buf, 4 * stride_buf
    OFF_C = OFF_CACHE + 64 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    OFF_LT, OFF_MOM_SAVE = OFF_C + 256, OFF_C + 272
    smem_bytes = (OFF_MOM_SAVE + 22 * M) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1")
    ir.decl("declare <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float>, <4 x float>) #1")
    ir.decl("declare <4 x float> @llvm.musa.mul.f.bst4.src1(float, <4 x float>) #1")
    ir.decl("declare <4 x float> @llvm.musa.add.f.bst4.src01(<4 x float>, <4 x float>) #1")
    ir.decl("declare <4 x float> @llvm.musa.add.f.bst4.src1(float, <4 x float>) #1")
    ir.decl("declare <4 x float> @llvm.musa.exp2.f.bst4(<4 x float>) #1")
    ir.decl("declare <4 x float> @llvm.musa.rcp.f.bst4(<4 x float>) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    base_n = ir.ishl(ir.ctaid_x(), sh_m)
    _emit_rfr_preload_ldg4(ir, M, sh_m, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_LT, OFF_BUFB, OFF_MOM_SAVE)
    emit_rof_v8_soa_sram(ir, ir.tid_x(), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_LT)

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "3")
        ks = ir.iand(ir.ilshr(t, "2"), "3")
        cg = ir.ilshr(t, "4")
        return t, mg, ks, cg, ir.ishl(mg, "2"), ir.iadd(ir.ishl(cg, "2"), ks)

    def pack4(vals):
        v = "undef"
        for i, x in enumerate(vals):
            nv = ir.tmp("pk")
            ir.emit(f"  {nv} = insertelement <4 x float> {v}, float {x}, i32 {i}")
            v = nv
        return v

    def st_my_v(buf: int, vec: str, sync: bool = True):
        _, _, _, _, m0, c_out = _idx()
        p = ir.tmp("smv")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, '4'), m0))}")
        ir.emit(f"  store <4 x float> {vec}, ptr addrspace(3) {p}, align 16")
        if sync:
            ir.syncthreads()

    def ld_my_v(buf: int) -> str:
        _, _, _, _, m0, c_out = _idx()
        p, v = ir.tmp("lmvp"), ir.tmp("lmv")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, '4'), m0))}")
        ir.emit(f"  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
        return v

    def ld_b1(ptr: str):
        _, _, _, _, _, c_out = _idx()
        return ir.ld_g(ptr, ir.zext64(c_out))

    def vec_silu_dsilu(z_v: str):
        arg = ir.tmp("va")
        ir.emit(f"  {arg} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {f32_lit(-1.4426950408889634)}, <4 x float> {z_v})")
        ex = ir.tmp("ve")
        ir.emit(f"  {ex} = call <4 x float> @llvm.musa.exp2.f.bst4(<4 x float> {arg})")
        p1 = ir.tmp("vp1")
        ir.emit(f"  {p1} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {f32_lit(1.0)}, <4 x float> {ex})")
        sig = ir.tmp("vsig")
        ir.emit(f"  {sig} = call <4 x float> @llvm.musa.rcp.f.bst4(<4 x float> {p1})")
        sv = ir.tmp("vsv")
        ir.emit(f"  {sv} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {z_v}, <4 x float> {sig})")
        nsig = ir.tmp("vns")
        ir.emit(f"  {nsig} = fneg <4 x float> {sig}")
        om = ir.tmp("vom")
        ir.emit(f"  {om} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {f32_lit(1.0)}, <4 x float> {nsig})")
        one_v = f"<4 x float> <float {f32_lit(1.0)}, float {f32_lit(1.0)}, float {f32_lit(1.0)}, float {f32_lit(1.0)}>"
        inn = ir.tmp("vin")
        ir.emit(f"  {inn} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {z_v}, <4 x float> {om}, {one_v})")
        ds = ir.tmp("vds")
        ir.emit(f"  {ds} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {sig}, <4 x float> {inn})")
        return sv, ds

    def mm(tag: str, w_arg: str, K: int, src_buf: int):
        t, mg, ks, cg, m0, _ = _idx()
        w_id = ir.ilshr(t, "5")
        csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        sb_m = OFF_BUFA + src_buf * stride_buf
        chunk = K // 4
        u_eff = 3
        n_iters = chunk // u_eff
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")
        xoff0 = ir.iadd(str(sb_m), ir.iadd(ir.ishl(ks, "4"), m0))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp, itn = f"%{tag}_it", f"%{tag}_itn"
        wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"
        xop, xon = f"%{tag}_xo", f"%{tag}_xon"
        ap = [f"%{tag}_p{r}" for r in range(R)]
        an = [f"%{tag}_n{r}" for r in range(R)]
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        for r in range(R):
            ir.emit(f"  {ap[r]} = phi <4 x float> [ zeroinitializer, %{tag}_pre ], [ {an[r]}, %{tag}_lp ]")

        def ld_wv(u_i: int):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 32}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return v

        def ld_xv(u_i: int):
            return _ld_s4(ir, xop if u_i == 0 else ir.iadd(xop, str(u_i * 64)))

        cur = list(ap)
        wbuf = {k: ld_wv(k) for k in range(2)}
        xbuf = {k: ld_xv(k) for k in range(2)}
        for u in range(u_eff):
            if u + 2 < u_eff:
                wbuf[u + 2] = ld_wv(u + 2)
                xbuf[u + 2] = ld_xv(u + 2)
            xs = xbuf[u]
            nxt = []
            for r in range(R):
                ov = an[r] if u == u_eff - 1 else ir.tmp("av")
                ir.emit(f"  {ov} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {xs[r]}, <4 x float> {wbuf[u]}, <4 x float> {cur[r]})")
                nxt.append(ov)
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 32}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 64}")
        ir.emit(f"  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x()
        b0 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "2"), "1"), "0")
        b1 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "3"), "1"), "0")
        out_r = []
        for r in range(R):
            e = _extract4_v7(ir, an[r])
            p0 = ir.fadd(ir.sel(b0, e[1], e[0]), ir.shfl_xor_f32(ir.sel(b0, e[0], e[1]), "4"))
            p2 = ir.fadd(ir.sel(b0, e[3], e[2]), ir.shfl_xor_f32(ir.sel(b0, e[2], e[3]), "4"))
            out_r.append(ir.fadd(ir.sel(b1, p2, p0), ir.shfl_xor_f32(ir.sel(b1, p0, p2), "8")))
        return pack4(out_r)

    def vadd_s(s, v):
        rv = ir.tmp("vas")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {s}, <4 x float> {v})")
        return rv

    def vadd_v(a, b):
        rv = ir.tmp("vav")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.add.f.bst4.src01(<4 x float> {a}, <4 x float> {b})")
        return rv

    def vmul_s(s, v):
        rv = ir.tmp("vms")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {s}, <4 x float> {v})")
        return rv

    def vmul_v(a, b):
        rv = ir.tmp("vmv")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {a}, <4 x float> {b})")
        return rv

    z0 = vadd_s(ld_b1("%b0"), mm("l0", "%w0", 72, 0))
    h0, ds0 = vec_silu_dsilu(z0)
    st_my_v(1, h0, False)
    st_my_v(2, ds0, True)
    z1 = vadd_s(ld_b1("%b1"), mm("l1", "%w1", 96, 1))
    s1, ds1 = vec_silu_dsilu(z1)
    st_my_v(0, vadd_v(ld_my_v(1), s1), False)
    st_my_v(3, ds1, True)
    z2 = vadd_s(ld_b1("%b2"), mm("l2", "%w2", 96, 0))
    _, ds2 = vec_silu_dsilu(z2)
    st_my_v(1, vmul_s(ld_b1("%w3"), ds2), True)
    dh1 = vadd_s(ld_b1("%w3"), mm("b2", "%w2T", 96, 1))
    ds1r = ld_my_v(3)
    st_my_v(3, dh1, False)
    st_my_v(0, vmul_v(dh1, ds1r), True)
    t1 = mm("b1", "%w1T", 96, 0)
    st_my_v(1, vmul_v(vadd_v(ld_my_v(3), t1), ld_my_v(2)), True)
    dd = mm("b0", "%w0T", 96, 1)
    st_my_v(0, dd, True)
    emit_roba_v8_soa_sram(ir, ir.tid_x(), base_n, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUFA + 2 * stride_buf, OFF_MOM_SAVE)
    ir.end_kernel()
    ir_txt = _patch_roba_stg4(ir.finish(), 16, OFF_BUFA, OFF_BUFA + 2 * stride_buf, OFF_BUFB, OFF_CACHE, OFF_ISTD)
    if block_tiled:
        i0 = ir_txt.index("rc_mom:")
        i1 = ir_txt.index("rm_slow:", i0)
        rep = f"""rc_mom:
  %bt_tid = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()
  %bt_bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()
  %bt_n15 = and i32 %N, 15
  %bt_ok = icmp eq i32 %bt_n15, 0
  br i1 %bt_ok, label %rm_f4c, label %rm_slow
rm_f4c:
  %bt_t168 = icmp ult i32 %bt_tid, 168
  br i1 %bt_t168, label %rm_f4, label %rm_dn
rm_f4:
  %bt_bid64 = zext i32 %bt_bid to i64
  %bt_bbase = mul nuw nsw i64 %bt_bid64, 672
  %bt_q4 = shl nuw nsw i32 %bt_tid, 2
  %bt_q464 = zext i32 %bt_q4 to i64
  %bt_go = add nuw nsw i64 %bt_bbase, %bt_q464
  %bt_gp = getelementptr float, ptr addrspace(1) %moments, i64 %bt_go
  %bt_gv = load <4 x float>, ptr addrspace(1) %bt_gp, align 16
  %bt_sb = add nuw nsw i32 %bt_q4, {OFF_BUFB}
  %bt_spb = getelementptr float, ptr addrspace(3) @global_smem, i32 %bt_sb
  store <4 x float> %bt_gv, ptr addrspace(3) %bt_spb, align 16
  %bt_t88 = icmp ult i32 %bt_tid, 88
  br i1 %bt_t88, label %rm_f4s, label %rm_dn
rm_f4s:
  %bt_ss = add nuw nsw i32 %bt_q4, {OFF_MOM_SAVE}
  %bt_sps = getelementptr float, ptr addrspace(3) @global_smem, i32 %bt_ss
  store <4 x float> %bt_gv, ptr addrspace(3) %bt_sps, align 16
  br label %rm_dn
"""
        ir_txt = ir_txt[:i0] + rep + ir_txt[i1:]
    return ir_txt, n_threads, smem_bytes


def emit_sup_m16_v16_ir(
    fn_name: str,
    split_s0: bool = False,
    u72: int = 6,
    u96: int = 6,
    pf_w: int = 3,
    pf_x: int = 3,
) -> tuple[str, int, int]:
    """`sup_m16_v12_stg4` upgraded with hardware vector `exp2.f.bst4 + rcp.f.bst4` SiLU!"""
    ir_orig, nth, sm = emit_sup_m16_v12_stg4_ir(fn_name, split_s0=split_s0, u72=u72, u96=u96, pf_w=pf_w, pf_x=pf_x)
    idx_l0 = ir_orig.index("br label %l0_pre")
    idx_rof_end = ir_orig.rindex("syncthreads.lm()", 0, idx_l0)
    idx_cut = ir_orig.index("\n", idx_rof_end) + 1
    idx_b0rs = ir_orig.index("b0_rs:")
    idx_b0sy = ir_orig.index("syncthreads.lm()", idx_b0rs)
    idx_after_mlp = ir_orig.index("\n", idx_b0sy) + 1

    M, R = 16, 4
    OFF_BUFA = 2240
    stride_buf = 96 * M
    ir = MtgpuIR("_tmp")
    ir.lines = []
    ir._id = 90000

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "3")
        ks = ir.iand(ir.ilshr(t, "2"), "3")
        cg = ir.ilshr(t, "4")
        return t, mg, ks, cg, ir.ishl(mg, "2"), ir.iadd(ir.ishl(cg, "2"), ks)

    def pack4(vals):
        v = "undef"
        for i, x in enumerate(vals):
            nv = ir.tmp("vpk")
            ir.emit(f"  {nv} = insertelement <4 x float> {v}, float {x}, i32 {i}")
            v = nv
        return v

    def st_my_v(buf: int, vec: str, sync: bool = True):
        _, _, _, _, m0, c_out = _idx()
        p = ir.tmp("vsm")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, '4'), m0))}")
        ir.emit(f"  store <4 x float> {vec}, ptr addrspace(3) {p}, align 16")
        if sync:
            ir.syncthreads()

    def ld_my_v(buf: int) -> str:
        _, _, _, _, m0, c_out = _idx()
        p, v = ir.tmp("vlmp"), ir.tmp("vlm")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, '4'), m0))}")
        ir.emit(f"  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
        return v

    def ld_b1(ptr: str):
        _, _, _, _, _, c_out = _idx()
        return ir.ld_g(ptr, ir.zext64(c_out))

    def vec_silu_dsilu(z_v: str):
        arg = ir.tmp("va")
        ir.emit(f"  {arg} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {f32_lit(-1.4426950408889634)}, <4 x float> {z_v})")
        ex = ir.tmp("ve")
        ir.emit(f"  {ex} = call <4 x float> @llvm.musa.exp2.f.bst4(<4 x float> {arg})")
        p1 = ir.tmp("vp1")
        ir.emit(f"  {p1} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {f32_lit(1.0)}, <4 x float> {ex})")
        sig = ir.tmp("vsig")
        ir.emit(f"  {sig} = call <4 x float> @llvm.musa.rcp.f.bst4(<4 x float> {p1})")
        sv = ir.tmp("vsv")
        ir.emit(f"  {sv} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {z_v}, <4 x float> {sig})")
        nsig = ir.tmp("vns")
        ir.emit(f"  {nsig} = fneg <4 x float> {sig}")
        om = ir.tmp("vom")
        ir.emit(f"  {om} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {f32_lit(1.0)}, <4 x float> {nsig})")
        one_v = f"<4 x float> <float {f32_lit(1.0)}, float {f32_lit(1.0)}, float {f32_lit(1.0)}, float {f32_lit(1.0)}>"
        inn = ir.tmp("vin")
        ir.emit(f"  {inn} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {z_v}, <4 x float> {om}, {one_v})")
        ds = ir.tmp("vds")
        ir.emit(f"  {ds} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {sig}, <4 x float> {inn})")
        return sv, ds

    def mm(tag: str, w_arg: str, K: int, src_buf: int):
        t, mg, ks, cg, m0, _ = _idx()
        w_id = ir.ilshr(t, "5")
        csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        sb_m = OFF_BUFA + src_buf * stride_buf
        chunk = K // 4
        u_eff = u72 if K == 72 else u96
        n_iters = chunk // u_eff
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")
        xoff0 = ir.iadd(str(sb_m), ir.iadd(ir.ishl(ks, "4"), m0))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp, itn = f"%{tag}_it", f"%{tag}_itn"
        wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"
        xop, xon = f"%{tag}_xo", f"%{tag}_xon"
        ap = [f"%{tag}_p{r}" for r in range(R)]
        an = [f"%{tag}_n{r}" for r in range(R)]
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        for r in range(R):
            ir.emit(f"  {ap[r]} = phi <4 x float> [ zeroinitializer, %{tag}_pre ], [ {an[r]}, %{tag}_lp ]")

        def ld_wv(u_i: int):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 32}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return v

        def ld_xv(u_i: int):
            return _ld_s4(ir, xop if u_i == 0 else ir.iadd(xop, str(u_i * 64)))

        cur = list(ap)
        wbuf = {k: ld_wv(k) for k in range(min(pf_w, u_eff))}
        xbuf = {k: ld_xv(k) for k in range(min(pf_x, u_eff))}
        for u in range(u_eff):
            if u + pf_w < u_eff:
                wbuf[u + pf_w] = ld_wv(u + pf_w)
            if pf_x > 0:
                if u + pf_x < u_eff:
                    xbuf[u + pf_x] = ld_xv(u + pf_x)
                xs = xbuf[u]
            else:
                xs = ld_xv(u)
            nxt = []
            for r in range(R):
                ov = an[r] if u == u_eff - 1 else ir.tmp("av")
                ir.emit(f"  {ov} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {xs[r]}, <4 x float> {wbuf[u]}, <4 x float> {cur[r]})")
                nxt.append(ov)
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 32}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 64}")
        ir.emit(f"  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x()
        b0 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "2"), "1"), "0")
        b1 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "3"), "1"), "0")
        out_r = []
        for r in range(R):
            e = _extract4_v7(ir, an[r])
            p0 = ir.fadd(ir.sel(b0, e[1], e[0]), ir.shfl_xor_f32(ir.sel(b0, e[0], e[1]), "4"))
            p2 = ir.fadd(ir.sel(b0, e[3], e[2]), ir.shfl_xor_f32(ir.sel(b0, e[2], e[3]), "4"))
            out_r.append(ir.fadd(ir.sel(b1, p2, p0), ir.shfl_xor_f32(ir.sel(b1, p0, p2), "8")))
        return pack4(out_r)

    def vadd_s(s, v):
        rv = ir.tmp("vas")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {s}, <4 x float> {v})")
        return rv

    def vadd_v(a, b):
        rv = ir.tmp("vav")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.add.f.bst4.src01(<4 x float> {a}, <4 x float> {b})")
        return rv

    def vmul_s(s, v):
        rv = ir.tmp("vms")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {s}, <4 x float> {v})")
        return rv

    def vmul_v(a, b):
        rv = ir.tmp("vmv")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {a}, <4 x float> {b})")
        return rv

    z0 = vadd_s(ld_b1("%b0"), mm("l0", "%w0", 72, 0))
    h0, ds0 = vec_silu_dsilu(z0)
    st_my_v(1, h0, False)
    st_my_v(2, ds0, True)
    z1 = vadd_s(ld_b1("%b1"), mm("l1", "%w1", 96, 1))
    s1, ds1 = vec_silu_dsilu(z1)
    st_my_v(0, vadd_v(ld_my_v(1), s1), False)
    st_my_v(3, ds1, True)
    z2 = vadd_s(ld_b1("%b2"), mm("l2", "%w2", 96, 0))
    _, ds2 = vec_silu_dsilu(z2)
    st_my_v(1, vmul_s(ld_b1("%w3"), ds2), True)
    dh1 = vadd_s(ld_b1("%w3"), mm("b2", "%w2T", 96, 1))
    ds1r = ld_my_v(3)
    st_my_v(3, dh1, False)
    st_my_v(0, vmul_v(dh1, ds1r), True)
    t1 = mm("b1", "%w1T", 96, 0)
    st_my_v(1, vmul_v(vadd_v(ld_my_v(3), t1), ld_my_v(2)), True)
    dd = mm("b0", "%w0T", 96, 1)
    st_my_v(0, dd, True)

    extra_decls = (
        "declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1\n"
        "declare <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float>, <4 x float>) #1\n"
        "declare <4 x float> @llvm.musa.mul.f.bst4.src1(float, <4 x float>) #1\n"
        "declare <4 x float> @llvm.musa.add.f.bst4.src01(<4 x float>, <4 x float>) #1\n"
        "declare <4 x float> @llvm.musa.add.f.bst4.src1(float, <4 x float>) #1\n"
        "declare <4 x float> @llvm.musa.exp2.f.bst4(<4 x float>) #1\n"
        "declare <4 x float> @llvm.musa.rcp.f.bst4(<4 x float>) #1\n"
    )
    ins_pt = ir_orig.index("define mtgpu_kernel")
    full = ir_orig[:ins_pt] + extra_decls + ir_orig[ins_pt:idx_cut] + "\n".join(ir.lines) + "\n" + ir_orig[idx_after_mlp:]
    return full, nth, sm


def emit_integ_coop_v10_ir(
    fn_name: str,
    block_n: int = 352,
    do_skin_check: bool = True,
    clear_reb_pb: bool = False,
) -> tuple[str, int, int]:
    """ZERO-`membar.gl` L2-Atomic `i64` + Early-Wakeup + Deg-4 Horner FP64 Cooperative Integrator (`64r, 0B spill`)!"""
    assert block_n % 32 == 0 and block_n <= 512
    n_w = block_n // 32
    smem_bytes = 35 * 8
    ir = MtgpuIR(fn_name)
    ir.need_smem()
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
    one64 = f64_lit(1.0)
    z0f = f32_lit(0.0)

    def st_l2_f64(ptr_f64: str, idx64: str, val_f64: str):
        bits = ir.tmp("b64")
        ir.emit(f"  {bits} = bitcast double {val_f64} to i64")
        p = ir.tmp("pa64")
        o = ir.tmp("oa64")
        ir.emit(f"  {p} = getelementptr i64, ptr addrspace(1) {ptr_f64}, i64 {idx64}")
        ir.emit(f"  {o} = atomicrmw xchg ptr addrspace(1) {p}, i64 {bits} monotonic, align 8")

    def ld_l2_f64(ptr_f64: str, idx64: str) -> str:
        p, v, rv = ir.tmp("pl64"), ir.tmp("vl64"), ir.tmp("rf64")
        ir.emit(f"  {p} = getelementptr i64, ptr addrspace(1) {ptr_f64}, i64 {idx64}")
        ir.emit(f"  {v} = atomicrmw add ptr addrspace(1) {p}, i64 0 monotonic, align 8")
        ir.emit(f"  {rv} = bitcast i64 {v} to double")
        return rv

    p_gprev_s = ir.tmp("pgps")
    ir.emit(f"  {p_gprev_s} = getelementptr i32, ptr addrspace(3) @global_smem, i32 66")
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %rd_gp, label %p1_go\nrd_gp:")
    gp0 = ir.tmp("gp0")
    ir.emit(f"  {gp0} = atomicrmw add ptr addrspace(1) %gen_flag, i32 0 monotonic, align 4")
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
    p_lt, p_vx, p_vy, p_vz, p_hfx, p_hfy, p_hfz, p_mv = [ir.tmp(s) for s in ("plt", "pvx", "pvy", "pvz", "phx", "phy", "phz", "pmv")]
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
    st_l2_f64("%ke_blk", ir.sext64(bid), wv)
    old_c = ir.tmp("oldc")
    ir.emit(f"  {old_c} = atomicrmw add ptr addrspace(1) %done_cnt, i32 1 monotonic, align 4")
    is_last = ir.icmp("eq", old_c, ir.isub("%n_blks", "1"))
    ir.emit(f"  store i32 {ir.sel(is_last, '1', '0', 'i32')}, ptr addrspace(3) {p_islast_s}, align 4\n  br label %w0_wait\nw0_wait:")
    il_v = ir.tmp("ilv")
    ir.emit(f"  {il_v} = load i32, ptr addrspace(3) {p_islast_s}, align 4")
    il_b = ir.bitcast(ir.shfl_idx_f32(ir.bitcast(il_v, "i32", "float"), "0"), "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('ne', il_b, '0')}, label %last_w0, label %spin_c\nlast_w0:")
    ir.emit("  br label %klp\nklp:")
    ki, kin, ks, ksn = ir.tmp("ki"), ir.tmp("kin"), ir.tmp("ks"), ir.tmp("ksn")
    ir.emit(f"  {ki} = phi i32 [ {tid}, %last_w0 ], [ {kin}, %klp_b ]")
    ir.emit(f"  {ks} = phi double [ {zero64}, %last_w0 ], [ {ksn}, %klp_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ki, '%n_blks')}, label %klp_b, label %klp_e\nklp_b:")
    kv = ld_l2_f64("%ke_blk", ir.sext64(ki))
    ir.emit(f"  {ksn} = fadd double {ks}, {kv}\n  {kin} = add nuw nsw i32 {ki}, 32\n  br label %klp\nklp_e:")
    ktot = ks
    for sh in (16, 8, 4, 2, 1):
        ktot = ir.dadd(ktot, _shfl_xor_f64(ir, ktot, sh))
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %nh_t0, label %grid_sy\nnh_t0:")
    ir.emit("  %zcnt = atomicrmw xchg ptr addrspace(1) %done_cnt, i32 0 monotonic, align 4")

    inv_td2 = ir.ld_g("%nh", "11", "double", 8)
    inv_tt = ir.ld_g("%nh", "12", "double", 8)
    mk_ndof = ir.ld_g("%nh", "13", "double", 8)
    temp0 = ir.dmul(ktot, mk_ndof)
    xi1_0 = ir.ld_g("%nh", "1", "double", 8)
    xi2_0 = ir.ld_g("%nh", "2", "double", 8)
    xi3_0 = ir.ld_g("%nh", "3", "double", 8)
    dt2 = ir.dmul(f64_lit(0.5), "%dt")
    dt4 = ir.dmul(f64_lit(0.25), "%dt")
    ndt2 = ir.dneg(dt2)
    ndt4 = ir.dneg(dt4)

    def nh_half(x1p, x2p, x3p, tp):
        x3a = ir.dfma(dt4, ir.dsub(ir.dmul(x2p, x2p), inv_td2), x3p)
        e3 = _horner_exp64_deg4(ir, ir.dmul(ndt4, x3a))
        g2 = ir.dsub(ir.dmul("%ndof", ir.dmul(x1p, x1p)), inv_td2)
        x2a = ir.dmul(ir.dfma(dt4, g2, ir.dmul(x2p, e3)), e3)
        e2 = _horner_exp64_deg4(ir, ir.dmul(ndt4, x2a))
        g1 = ir.dmul(ir.dsub(ir.dmul(tp, inv_tt), one64), inv_td2)
        x1a = ir.dmul(ir.dfma(dt4, g1, ir.dmul(x1p, e2)), e2)
        sc = _horner_exp64_deg4(ir, ir.dmul(ndt2, x1a))
        to = ir.dmul(tp, ir.dmul(sc, sc))
        g1b = ir.dmul(ir.dsub(ir.dmul(to, inv_tt), one64), inv_td2)
        x1o = ir.dmul(ir.dfma(dt4, g1b, ir.dmul(x1a, e2)), e2)
        g2b = ir.dsub(ir.dmul("%ndof", ir.dmul(x1o, x1o)), inv_td2)
        x2o = ir.dmul(ir.dfma(dt4, g2b, ir.dmul(x2a, e3)), e3)
        x3o = ir.dfma(dt4, ir.dsub(ir.dmul(x2o, x2o), inv_td2), x3a)
        return x1o, x2o, x3o, to, sc

    x1_1, x2_1, x3_1, t_mid, sc1 = nh_half(xi1_0, xi2_0, xi3_0, temp0)
    x3a2 = ir.dfma(dt4, ir.dsub(ir.dmul(x2_1, x2_1), inv_td2), x3_1)
    e3_2 = _horner_exp64_deg4(ir, ir.dmul(ndt4, x3a2))
    g2_2 = ir.dsub(ir.dmul("%ndof", ir.dmul(x1_1, x1_1)), inv_td2)
    x2a2 = ir.dmul(ir.dfma(dt4, g2_2, ir.dmul(x2_1, e3_2)), e3_2)
    e2_2 = _horner_exp64_deg4(ir, ir.dmul(ndt4, x2a2))
    g1_2 = ir.dmul(ir.dsub(ir.dmul(t_mid, inv_tt), one64), inv_td2)
    x1a2 = ir.dmul(ir.dfma(dt4, g1_2, ir.dmul(x1_1, e2_2)), e2_2)
    sc2 = _horner_exp64_deg4(ir, ir.dmul(ndt2, x1a2))
    s_step = ir.dmul(sc1, sc2)

    # Publish vscale via L2-coherent i64 xchg + wake all other blocks BEFORE writing nh[1..10]!
    st_l2_f64("%nh", "0", s_step)
    ir.st_s("32", s_step, "double", 8)
    gp_cur = ir.tmp("gpc")
    ir.emit(f"  {gp_cur} = load i32, ptr addrspace(3) {p_gprev_s}, align 4")
    gp_nxt = ir.iadd(gp_cur, "1")
    ir.emit(f"  %_xchg_gf = atomicrmw xchg ptr addrspace(1) %gen_flag, i32 {gp_nxt} monotonic, align 4")

    t2_o = ir.dmul(t_mid, ir.dmul(sc2, sc2))
    g1b2 = ir.dmul(ir.dsub(ir.dmul(t2_o, inv_tt), one64), inv_td2)
    x1_2 = ir.dmul(ir.dfma(dt4, g1b2, ir.dmul(x1a2, e2_2)), e2_2)
    g2b2 = ir.dsub(ir.dmul("%ndof", ir.dmul(x1_2, x1_2)), inv_td2)
    x2_2 = ir.dmul(ir.dfma(dt4, g2b2, ir.dmul(x2a2, e3_2)), e3_2)
    x3_2 = ir.dfma(dt4, ir.dsub(ir.dmul(x2_2, x2_2), inv_td2), x3a2)
    ir.st_g("%nh", "1", x1_2, "double", 8)
    ir.st_g("%nh", "2", x2_2, "double", 8)
    ir.st_g("%nh", "3", x3_2, "double", 8)
    ir.st_g("%nh", "8", t_mid, "double", 8)
    ir.st_g("%nh", "9", sc1, "double", 8)
    ir.st_g("%nh", "10", sc2, "double", 8)
    step_f = ir.ld_g("%nh", "7", "double", 8)
    step_i = ir.dptosi32(step_f)
    ir.st_g("%nh", "7", ir.dadd(step_f, one64), "double", 8)
    if clear_reb_pb:
        ir.emit("  %_pb_r0 = load i32, ptr addrspace(1) %rebuild, align 4")
        ir.emit("  %_pb_nz = icmp ne i32 %_pb_r0, 0")
        ir.emit("  br i1 %_pb_nz, label %_pb_clr, label %nh_wchk\n_pb_clr:")
        ir.emit("  store i32 0, ptr addrspace(1) %rebuild, align 4")
        ir.emit("  br label %nh_wchk\nnh_wchk:")
    ir.emit(f"  br i1 {ir.icmp('sge', step_i, '0')}, label %nh_wacc, label %grid_sy\nnh_wacc:")
    widx = ir.sel(ir.icmp("slt", step_i, "%w0_end"), "4", ir.sel(ir.icmp("slt", step_i, "%w1_end"), "5", "6", "i64"), "i64")
    ir.st_g("%nh", widx, ir.dadd(ir.ld_g("%nh", widx, "double", 8), t_mid), "double", 8)
    ir.emit("  br label %grid_sy\nspin_c:")
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %spin_ent, label %grid_sy\nspin_ent:")
    gp_w = ir.tmp("gpw")
    ir.emit(f"  {gp_w} = load i32, ptr addrspace(3) {p_gprev_s}, align 4\n  br label %spin_lp\nspin_lp:")
    gf = ir.tmp("gf")
    ir.emit(f"  {gf} = atomicrmw add ptr addrspace(1) %gen_flag, i32 0 monotonic, align 4")
    ir.emit(f"  br i1 {ir.icmp('eq', gf, gp_w)}, label %spin_lp, label %spin_dn\nspin_dn:")
    vs_g = ld_l2_f64("%nh", "0")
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


def emit_integ_1p_v10_fast_ir(
    fn_name: str,
    block_n: int = 256,
    atoms_per_thr: int = 1,
    do_skin_check: bool = True,
    clear_reb_pb: bool = False,
) -> tuple[str, int, int]:
    """Single-block `integ_1p` with unrolled Deg-4 Horner FP64 exp straight-line NH + piggyback `clear_reb`!"""
    ir_orig, bx, sm = emit_integ_1p_pb_ir(fn_name, block_n, atoms_per_thr, do_skin_check, clear_reb_pb)
    s_idx = ir_orig.index("nh_t0:\n")
    e_idx = ir_orig.index("nh_sync:\n")
    nh_chunk = ir_orig[s_idx:e_idx]
    m_k = re.search(r"fmul double (%[A-Za-z0-9_.]+), (%[A-Za-z0-9_.]+)", nh_chunk)
    assert m_k is not None
    ktot_var = m_k.group(1)
    m_st = re.search(r"getelementptr double, ptr addrspace\(3\) @global_smem, i32 (\d+)", nh_chunk)
    sm_idx = m_st.group(1) if m_st else "32"

    ir = MtgpuIR("_tmp")
    ir.lines = []
    ir._id = 80000
    one64 = f64_lit(1.0)

    ir.emit("nh_t0:")
    if clear_reb_pb:
        ir.emit("  %_pb_r0 = load i32, ptr addrspace(1) %rebuild, align 4")
        ir.emit("  %_pb_nz = icmp ne i32 %_pb_r0, 0")
        ir.emit("  br i1 %_pb_nz, label %_pb_clr, label %_pb_dn\n_pb_clr:")
        ir.emit("  store i32 0, ptr addrspace(1) %rebuild, align 4\n  br label %_pb_dn\n_pb_dn:")
    inv_td2 = ir.ld_g("%nh", "11", "double", 8)
    inv_tt = ir.ld_g("%nh", "12", "double", 8)
    mk_ndof = ir.ld_g("%nh", "13", "double", 8)
    temp0 = ir.dmul(ktot_var, mk_ndof)
    xi1_0 = ir.ld_g("%nh", "1", "double", 8)
    xi2_0 = ir.ld_g("%nh", "2", "double", 8)
    xi3_0 = ir.ld_g("%nh", "3", "double", 8)
    step_f = ir.ld_g("%nh", "7", "double", 8)
    dt2 = ir.dmul(f64_lit(0.5), "%dt")
    dt4 = ir.dmul(f64_lit(0.25), "%dt")
    ndt2 = ir.dneg(dt2)
    ndt4 = ir.dneg(dt4)

    def nh_step(x1p, x2p, x3p, tp):
        x3a = ir.dfma(dt4, ir.dsub(ir.dmul(x2p, x2p), inv_td2), x3p)
        e3 = _horner_exp64_deg4(ir, ir.dmul(ndt4, x3a))
        x2a = ir.dmul(ir.dfma(dt4, ir.dsub(ir.dmul("%ndof", ir.dmul(x1p, x1p)), inv_td2), ir.dmul(x2p, e3)), e3)
        e2 = _horner_exp64_deg4(ir, ir.dmul(ndt4, x2a))
        x1a = ir.dmul(ir.dfma(dt4, ir.dmul(ir.dsub(ir.dmul(tp, inv_tt), one64), inv_td2), ir.dmul(x1p, e2)), e2)
        sc = _horner_exp64_deg4(ir, ir.dmul(ndt2, x1a))
        to = ir.dmul(tp, ir.dmul(sc, sc))
        x1o = ir.dmul(ir.dfma(dt4, ir.dmul(ir.dsub(ir.dmul(to, inv_tt), one64), inv_td2), ir.dmul(x1a, e2)), e2)
        x2o = ir.dmul(ir.dfma(dt4, ir.dsub(ir.dmul("%ndof", ir.dmul(x1o, x1o)), inv_td2), ir.dmul(x2a, e3)), e3)
        x3o = ir.dfma(dt4, ir.dsub(ir.dmul(x2o, x2o), inv_td2), x3a)
        return x1o, x2o, x3o, to, sc

    x1_1, x2_1, x3_1, t_mid, sc1 = nh_step(xi1_0, xi2_0, xi3_0, temp0)
    x1_2, x2_2, x3_2, _, sc2 = nh_step(x1_1, x2_1, x3_1, t_mid)
    s_step = ir.dmul(sc1, sc2)
    ir.st_s(sm_idx, s_step, "double", 8)
    ir.st_g("%nh", "0", s_step, "double", 8)
    ir.st_g("%nh", "1", x1_2, "double", 8)
    ir.st_g("%nh", "2", x2_2, "double", 8)
    ir.st_g("%nh", "3", x3_2, "double", 8)
    ir.st_g("%nh", "7", ir.dadd(step_f, one64), "double", 8)
    ir.st_g("%nh", "8", t_mid, "double", 8)
    ir.st_g("%nh", "9", sc1, "double", 8)
    ir.st_g("%nh", "10", sc2, "double", 8)
    step_i = ir.dptosi32(step_f)
    ir.emit(f"  br i1 {ir.icmp('sge', step_i, '0')}, label %nw_a, label %nh_sync\nnw_a:")
    widx = ir.sel(ir.icmp("slt", step_i, "%w0_end"), "4", ir.sel(ir.icmp("slt", step_i, "%w1_end"), "5", "6", "i64"), "i64")
    ir.st_g("%nh", widx, ir.dadd(ir.ld_g("%nh", widx, "double", 8), t_mid), "double", 8)
    ir.emit("  br label %nh_sync\n")
    return ir_orig[:s_idx] + "\n".join(ir.lines) + ir_orig[e_idx:], bx, sm


# =============================================================================
# Stage-2 v17 (v11 Release): IR Attribute Helpers + `p1_v17_lr` (`131r 7b/SM`)
# + `rfr_v17_fprep` (`58r 5b/SM`, Disjoint-Warp Preload + Zero-Sync `inv0/invp`)
# =============================================================================

def add_optsize_attr(ir_txt: str) -> str:
    """Attach LLVM `optsize` attribute (shrinks `.text` for S5000 32KB L1I wall; NEVER use `minsize` on udiv3!)."""
    m = re.search(r"attributes\s+#0\s*=\s*\{([^}]*)\}", ir_txt)
    if m:
        return ir_txt[:m.start()] + f"attributes #0 = {{{m.group(1)} optsize }}" + ir_txt[m.end():]
    ir_txt = re.sub(r"(define\s+void\s+@[\w.]+\([^)]*\))", r"\1 #77", ir_txt, count=1)
    return ir_txt + "\nattributes #77 = { optsize }\n"


def add_invariant_load_md(ir_txt: str) -> str:
    """Tag readonly global `<4 x float>` loads with `!invariant.load` (verified safe on `p1`, `rfr`, `sup_m16`)."""
    out = re.sub(r"(load <4 x float>, ptr addrspace\(1\) %[\w]+, align 16)", r"\1, !invariant.load !99", ir_txt)
    if "!99 = !{}" not in out:
        out += "\n!99 = !{}\n"
    return out


def patch_sup4_noself_ir(ir_txt: str) -> str:
    """Drop `j == atom` self-image branch in `sup_m4` (strictly guarded in C++ by `min_h > 2*(6+skin)+1 && min_h > 15`)."""
    return re.sub(
        r"  %ic_(\d+) = icmp eq i32 (%[\w]+), (%[\w]+)\n"
        r"  %or_(\d+) = or i1 %ic_\1, (%knh_?\d*)\n"
        r"  br i1 %or_\4, label %s0_cp, label %s0_cpe",
        r"  br i1 \5, label %s0_cp, label %s0_cpe",
        ir_txt,
    )


def patch_sup16_noself_ir(ir_txt: str) -> str:
    """Drop `j == atom` self-image branch in `sup_m16` (strictly guarded in C++ by `min_h > 2*(6+skin)+1 && min_h > 15`)."""
    return re.sub(
        r"  %ic_(\d+) = icmp eq i32 (%[\w]+), (%[\w]+)\n"
        r"  %or_(\d+) = or i1 %ic_\1, (%kh_?\d*)\n"
        r"  br i1 %or_\4, label %lo_cp, label %lo_cpe",
        r"  br i1 \5, label %lo_cp, label %lo_cpe",
        ir_txt,
    )


def emit_p1_v17_lr_ir(fn_name: str = "p1_v16_bt_ns", no_self: bool = True) -> tuple[str, int, int]:
    """Low-register Pass-1 (`131r, 0B, 7b/SM`, block-tiled 168x `st_g4`):
    evaluates scalar channels `c4..7` BEFORE `c0..3`, uses 64-bit `_ld_s2` for `(sc, sh)` Pair-FiLM,
    computes `b2` angular basis late on-the-fly, and recomputes `tid/bid` after the loop."""
    block_threads = 128
    cell_s_off, act_s_off, mom_s_off = 256, 272, 288
    smem_bytes = 1024 * 4  # 4096 B

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_packed", "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %act_aos",
        "ptr addrspace(1) writeonly %act_edge", "ptr addrspace(1) writeonly %act_cnt",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi, pfin = ir.tmp("pfi"), ir.tmp("pfin")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, %entry ], [ {pfin}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_b, label %pf_e\npf_b:")
    ir.st_s(pfi, ir.ld_g("%pf_packed", ir.sext64(pfi)))
    ir.emit(f"  {pfin} = add nuw nsw i32 {pfi}, 128\n  br label %pf_lp\npf_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc, label %lce\nlc:")
    ir.st_s(ir.iadd(str(cell_s_off), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %lce\nlce:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '16')}, label %za, label %zae\nza:")
    ir.st_s(ir.iadd(str(act_s_off), tid), "0", "i32", 4)
    ir.emit("  br label %zae\nzae:")
    ir.syncthreads()

    la = ir.ilshr(tid, "3")
    lane = ir.iand(tid, "7")
    atom = ir.iadd(ir.ishl(bid, "4"), la)
    ok_init = ir.icmp("slt", atom, "%N")
    sa64_0 = ir.sext64(ir.sel(ok_init, atom, "0", "i32"))
    cnt = ir.sel(ok_init, ir.ld_g("%nbr_cnt", sa64_0, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64_0, ir.sext64("%CAP"), "i64")
    xi_r, yi_r, zi_r, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_0, "2", "i64"))
    tiK_r = ir.imul(ir.bitcast(ti_f, "float", "i32"), "%K")
    cf = lambda k: ir.ld_s_const(cell_s_off + k)

    ir.emit("  br label %lh\nlh:")
    kp, kn = ir.tmp("k"), ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {lane}, %zae ], [ {kn}, %em ]")
    ap = [ir.tmp(f"a{c}") for c in range(42)]
    an = [ir.tmp(f"an{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %zae ], [ {an[c]}, %em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt)}, label %el, label %ld\nel:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi_r)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi_r)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi_r)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %eb, label %em\neb:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux, uy, uz = ir.fmul(dx, inv_r), ir.fmul(dy, inv_r), ir.fmul(dz, inv_r)
    tj = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("px")
    ir.emit(f"  {px_h} = xor i32 {atom}, {j}")
    kh_v = ir.tmp("kh")
    ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j, atom)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    cond_cp = kh_v if no_self else ir.ior(ir.icmp("eq", j, atom), kh_v, "i1")
    ir.emit(f"  br i1 {cond_cp}, label %cp, label %cpe\ncp:")
    pa, sl = ir.tmp("pac"), ir.tmp("asl")
    ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(act_s_off), la)}")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
    e_idx = ir.iadd(row_base, ir.sext64(sl), "i64")
    ir.st_g("%act_aos", e_idx, ir.ior(j, ir.ishl(tj, "23"), "i32"), "i32", 4)
    _st_g4(ir, "%act_edge", ir.ishl(e_idx, "2", "i64"), ux, uy, uz, r)
    ir.emit("  br label %cpe\ncpe:")

    s_env = ir.fmul(r, f32_lit(INV_RC))
    u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h")
    kb = ir.fptosi32(rf)
    nb_m1_e = ir.isub("%N_BINS", "1")
    k_bin = ir.sel(ir.icmp("slt", kb, nb_m1_e), kb, nb_m1_e, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK_r, tj), "16")
    sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    upd = [None] * 42
    upd[0] = ir.fadd(ap[0], chi2)
    upd[1] = ir.fma(chi2, chi2, ap[1])

    for c in range(4, 8):
        c0, c1, c2, c3 = ir.ld_g4("%sp_packed", ir.iadd(sb_b, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        sc, shv = _ld_s2(ir, ir.iadd(pb_b, str(c * 2)))
        upd[2 + c] = ir.fadd(ap[2 + c], ir.fma(gt, sc, ir.fmul(shv, chi)))
    for c in range(4):
        c0, c1, c2, c3 = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        sc, shv = _ld_s2(ir, pb_b if c == 0 else ir.iadd(pb_b, str(c * 2)))
        p = ir.fma(gt, sc, ir.fmul(shv, chi))
        upd[2 + c] = ir.fadd(ap[2 + c], p)
        pc = ir.fmul(p, chi)
        upd[10 + 0 * 4 + c] = ir.fma(ux, pc, ap[10 + 0 * 4 + c])
        upd[10 + 1 * 4 + c] = ir.fma(uy, pc, ap[10 + 1 * 4 + c])
        upd[10 + 2 * 4 + c] = ir.fma(uz, pc, ap[10 + 2 * 4 + c])
        s3pc = ir.fmul(s3l, pc)
        upd[10 + 3 * 4 + c] = ir.fma(ir.fmul(ux, uy), s3pc, ap[10 + 3 * 4 + c])
        upd[10 + 4 * 4 + c] = ir.fma(ir.fmul(uy, uz), s3pc, ap[10 + 4 * 4 + c])
        upd[10 + 5 * 4 + c] = ir.fma(ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5)), pc, ap[10 + 5 * 4 + c])
        upd[10 + 6 * 4 + c] = ir.fma(ir.fmul(ux, uz), s3pc, ap[10 + 6 * 4 + c])
        upd[10 + 7 * 4 + c] = ir.fma(ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy))), s3pc, ap[10 + 7 * 4 + c])

    ir.emit("  br label %em\nem:")
    for c in range(42):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %el ], [ {upd[c]}, %cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 8\n  br label %lh\nld:")
    rv = [_shfl_sum_n(ir, ap[c], 8) for c in range(42)]
    t_end = ir.tid_x()
    b_end = ir.ctaid_x()
    la_e = ir.ilshr(t_end, "3")
    ln_e = ir.iand(t_end, "7")
    at_e = ir.iadd(ir.ishl(b_end, "4"), la_e)
    ir.emit(f"  br i1 {ir.icmp('eq', ln_e, '0')}, label %wb_s, label %wb_se\nwb_s:")
    ir.emit(f"  br i1 {ir.icmp('slt', at_e, '%N')}, label %st_ac, label %st_ace\nst_ac:")
    ir.st_g("%act_cnt", ir.sext64(at_e), ir.ld_s(ir.iadd(str(act_s_off), la_e), "i32", 4), "i32", 4)
    ir.emit("  br label %st_ace\nst_ace:")
    for c in range(42):
        ir.st_s(ir.iadd(str(mom_s_off + c * 16), la_e), rv[c])
    ir.emit("  br label %wb_se\nwb_se:")
    ir.syncthreads()

    bb = ir.imul(ir.zext64(b_end), "672", "i64")
    q0 = ir.ishl(t_end, "2")
    sp0, v0 = ir.tmp("sp0"), ir.tmp("v0")
    ir.emit(f"  {sp0} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(q0, str(mom_s_off))}\n  {v0} = load <4 x float>, ptr addrspace(3) {sp0}, align 16")
    gp0 = ir.tmp("gp0")
    ir.emit(f"  {gp0} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.iadd(bb, ir.zext64(q0), 'i64')}\n  store <4 x float> {v0}, ptr addrspace(1) {gp0}, align 16")
    ir.emit(f"  br i1 {ir.icmp('ult', t_end, '40')}, label %g4_f1, label %dn\ng4_f1:")
    q1 = ir.ishl(ir.iadd(t_end, "128"), "2")
    sp1, v1 = ir.tmp("sp1"), ir.tmp("v1")
    ir.emit(f"  {sp1} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(q1, str(mom_s_off))}\n  {v1} = load <4 x float>, ptr addrspace(3) {sp1}, align 16")
    gp1 = ir.tmp("gp1")
    ir.emit(f"  {gp1} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.iadd(bb, ir.zext64(q1), 'i64')}\n  store <4 x float> {v1}, ptr addrspace(1) {gp1}, align 16")
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def _emit_disjoint_preload_bt_v17(
    ir: MtgpuIR,
    OFF_WA1: int, OFF_WA2: int, OFF_WP2: int, OFF_MEAN: int, OFF_ISTD: int, OFF_TE: int,
    OFF_LT: int, OFF_BUFB: int, OFF_MOM_SAVE: int, OFF_CACHE: int, OFF_BUFA: int,
) -> None:
    """Disjoint-warp parallel preload for `M=16, 384t` + inline `inv0/invp` on `tid 0..7` + zero `desc[70..71]`."""
    M = 16
    zero = f32_lit(0.0)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    base_n = ir.ishl(bid, "4")
    n64 = ir.sext64("%N")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '192')}, label %dp_mom, label %dp_hi\ndp_mom:")
    fast_ok = ir.icmp("eq", ir.iand("%N", "15"), "0")
    ir.emit(f"  br i1 {fast_ok}, label %dp_f4c, label %dp_slow\ndp_f4c:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '168')}, label %dp_f4, label %dp_sy\ndp_f4:")
    bbase = ir.imul(ir.zext64(bid), "672", "i64")
    q4 = ir.ishl(tid, "2")
    gp = ir.tmp("dpgp")
    gv = ir.tmp("dpgv")
    ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.iadd(bbase, ir.zext64(q4), 'i64')}")
    ir.emit(f"  {gv} = load <4 x float>, ptr addrspace(1) {gp}, align 16")
    spb = ir.tmp("dpspb")
    ir.emit(f"  {spb} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(q4, str(OFF_BUFB))}")
    ir.emit(f"  store <4 x float> {gv}, ptr addrspace(3) {spb}, align 16")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '88')}, label %dp_f4s, label %dp_sy\ndp_f4s:")
    sps = ir.tmp("dpsps")
    ir.emit(f"  {sps} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(q4, str(OFF_MOM_SAVE))}")
    ir.emit(f"  store <4 x float> {gv}, ptr addrspace(3) {sps}, align 16")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '8')}, label %dp_inv, label %dp_sy\ndp_inv:")
    e4 = _extract4_v7(ir, gv)
    for k in range(4):
        dv_k = ir.fsqrt(ir.fadd(e4[k], f32_lit(0.25)))
        inv_k = ir.fdiv(f32_lit(1.0), dv_k)
        slot_k = ir.iadd(q4, str(k))
        ir.st_s(ir.iadd(str(OFF_CACHE), slot_k), inv_k)
        ir.st_s(ir.iadd(str(OFF_BUFB), slot_k), dv_k)
    ir.emit("  br label %dp_sy\ndp_slow:")
    for pass_i in range(0, 672, 192):
        ti_m = tid if pass_i == 0 else ir.iadd(tid, str(pass_i))
        lt_m, le_m = ir.lbl("ds"), ir.lbl("dse")
        if pass_i + 192 > 672:
            ir.emit(f"  br i1 {ir.icmp('ult', ti_m, '672')}, label %{lt_m}, label %{le_m}\n{lt_m}:")
        ch_m = ir.ilshr(ti_m, "4")
        la_m = ir.iand(ti_m, "15")
        at_m = ir.iadd(base_n, la_m)
        ok_m = ir.icmp("slt", at_m, "%N")
        mv = ir.sel(ok_m, ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_m), n64, "i64"), ir.sext64(ir.sel(ok_m, at_m, "0", "i32")), "i64")), zero)
        ir.st_s(ir.iadd(str(OFF_BUFB), ti_m), mv)
        if pass_i < 352:
            lts, les = ir.lbl("dss"), ir.lbl("dsse")
            ir.emit(f"  br i1 {ir.icmp('ult', ti_m, '352')}, label %{lts}, label %{les}\n{lts}:")
            ir.st_s(ir.iadd(str(OFF_MOM_SAVE), ti_m), mv)
            ir.emit(f"  br label %{les}\n{les}:")
        if pass_i == 0:
            lti, lei = ir.lbl("dsi"), ir.lbl("dsie")
            ir.emit(f"  br i1 {ir.icmp('ult', ti_m, '32')}, label %{lti}, label %{lei}\n{lti}:")
            dvs = ir.fsqrt(ir.fadd(mv, f32_lit(0.25)))
            ir.st_s(ir.iadd(str(OFF_CACHE), ti_m), ir.fdiv(f32_lit(1.0), dvs))
            ir.st_s(ir.iadd(str(OFF_BUFB), ti_m), dvs)
            ir.emit(f"  br label %{lei}\n{lei}:")
        if pass_i + 192 > 672:
            ir.emit(f"  br label %{le_m}\n{le_m}:")
    ir.emit("  br label %dp_sy\ndp_hi:")

    t_ms = ir.isub(tid, "192")
    ir.emit(f"  br i1 {ir.icmp('ult', t_ms, '70')}, label %dp_ms, label %dp_w9c\ndp_ms:")
    t_ms64 = ir.zext64(t_ms)
    ir.st_s(ir.iadd(t_ms, str(OFF_MEAN)), ir.ld_g("%mean", t_ms64))
    ir.st_s(ir.iadd(t_ms, str(OFF_ISTD)), ir.ld_g("%inv_std", t_ms64))
    ir.emit("  br label %dp_sy\ndp_w9c:")

    t_w9 = ir.isub(tid, "288")
    ir.emit(f"  br i1 {ir.icmp('ult', t_w9, '16')}, label %dp_w9, label %dp_w10c\ndp_w9:")
    t_w9_64 = ir.zext64(t_w9)
    is_dg = ir.icmp("eq", ir.ilshr(t_w9, "2"), ir.iand(t_w9, "3"))
    v1 = ir.ld_g("%wa1", t_w9_64)
    ir.st_s(ir.iadd(t_w9, str(OFF_WA1)), ir.sel(is_dg, ir.fadd(v1, f32_lit(1.0)), v1))
    v2 = ir.ld_g("%wa2", t_w9_64)
    ir.st_s(ir.iadd(t_w9, str(OFF_WA2)), ir.sel(is_dg, ir.fadd(v2, f32_lit(1.0)), v2))
    at_lt = ir.iadd(base_n, t_w9)
    ok_lt = ir.icmp("slt", at_lt, "%N")
    lt_v = ir.sel(ok_lt, ir.ld_g("%ltype", ir.sext64(ir.sel(ok_lt, at_lt, "0", "i32")), "i32", 4), "0", "i32")
    ir.st_s(ir.iadd(str(OFF_LT), t_w9), ir.bitcast(lt_v, "i32", "float"))
    ir.emit("  br label %dp_sy\ndp_w10c:")

    t_w10 = ir.isub(tid, "320")
    ir.emit(f"  br i1 {ir.icmp('ult', t_w10, '32')}, label %dp_w10, label %dp_w11c\ndp_w10:")
    ir.emit(f"  br i1 {ir.icmp('ult', t_w10, '8')}, label %dp_wp, label %dp_te_l\ndp_wp:")
    ir.st_s(ir.iadd(t_w10, str(OFF_WP2)), ir.ld_g("%wp2", ir.zext64(t_w10)))
    ir.emit("  br label %dp_te_l\ndp_te_l:")
    te_len = ir.ishl("%K", "3")
    ir.emit("  br label %dp_telp\ndp_telp:")
    tei, tein = ir.tmp("tei"), ir.tmp("tein")
    ir.emit(f"  {tei} = phi i32 [ {t_w10}, %dp_te_l ], [ {tein}, %dp_teb ]")
    ir.emit(f"  br i1 {ir.icmp('slt', tei, te_len)}, label %dp_teb, label %dp_sy\ndp_teb:")
    ir.st_s(ir.iadd(tei, str(OFF_TE)), ir.ld_g("%te", ir.zext64(tei)))
    ir.emit(f"  {tein} = add nuw nsw i32 {tei}, 32\n  br label %dp_telp\ndp_w11c:")

    t_w11 = ir.isub(tid, "352")
    ir.emit(f"  br i1 {ir.icmp('ult', t_w11, '32')}, label %dp_z70, label %dp_sy\ndp_z70:")
    ir.st_s(ir.iadd(str(OFF_BUFA + 70 * M), t_w11), zero)
    ir.emit("  br label %dp_sy\ndp_sy:")
    ir.syncthreads()


def emit_rfr_v17_fprep_ir(fn_name: str = "rfr_v16_bt") -> tuple[str, int, int]:
    """`rfr_v16_bt` (`58r, 0B, 5b/SM = 60w/SM`) upgraded with Disjoint-Warp Parallel Preload + Zero-Sync `inv0/invp`!"""
    ir_orig, nth, sm = emit_rfr_v16_vec_silu_ir(fn_name, block_tiled=True)
    M = 16
    stride_buf = 96 * M
    OFF_BUFA, OFF_BUFB, OFF_CACHE = 0, stride_buf, 4 * stride_buf
    OFF_C = OFF_CACHE + 64 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    OFF_LT, OFF_MOM_SAVE = OFF_C + 256, OFF_C + 272

    i_rf0s = ir_orig.index("rf0_s:\n")
    i_after_rf0 = ir_orig.index("\n", ir_orig.index("syncthreads.lm()", i_rf0s)) + 1
    m_tid = re.search(r"icmp ult i32 (%[\w]+), 80", ir_orig[i_after_rf0:i_after_rf0 + 300])
    assert m_tid, "could not find rf1_a tid"
    tid_rf = m_tid.group(1)

    ir_p = MtgpuIR("_fp")
    ir_p.lines = []
    ir_p._id = 80000
    _emit_disjoint_preload_bt_v17(ir_p, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_LT, OFF_BUFB, OFF_MOM_SAVE, OFF_CACHE, OFF_BUFA)
    ir_p.emit(f"  {tid_rf} = call i32 @llvm.musa.read.ptx.sreg.tid.x()")
    ir_p.emit(f"  br i1 {ir_p.icmp('uge', tid_rf, '352')}, label %rf1_d60, label %rf1_n60\nrf1_d60:")
    t60 = ir_p.isub(tid_rf, "352")
    la60 = ir_p.iand(t60, "15")
    col60 = ir_p.sel(ir_p.icmp("uge", t60, "16"), "61", "60", "i32")
    dv60 = ir_p.ld_s(ir_p.iadd(str(OFF_BUFB), t60))
    nv60 = ir_p.fmul(ir_p.fsub(dv60, ir_p.ld_s(ir_p.iadd(str(OFF_MEAN), col60))), ir_p.ld_s(ir_p.iadd(str(OFF_ISTD), col60)))
    ir_p.st_s(ir_p.iadd(str(OFF_BUFA), ir_p.iadd(ir_p.ishl(col60, "4"), la60)), nv60)
    ir_p.emit("  br label %rf1_n60\nrf1_n60:")

    i_ent = ir_orig.index("entry:\n") + len("entry:\n")
    i_base_end = ir_orig.index("\n", ir_orig.index("shl i32", i_ent)) + 1
    ir_new = ir_orig[:i_base_end] + "\n".join(ir_p.lines) + "\n" + ir_orig[i_after_rf0:]
    return ir_new, nth, sm



# ==============================================================================
# Stage-2 v12_final Self-Contained Emitters & IR Transforms (0B Spill, IEEE FP32/FP64)
# ==============================================================================
_S2_V12 = math.sqrt(2.0)


def patch_p2s_vector_film(ir_t: str) -> str:
    """Vectorize `pf_t4` SMEM copy in `p2s_v14_dual_*` into 128-bit `<4 x float>` loads/stores."""
    start = ir_t.index("  br label %pf_lp\n")
    end = ir_t.index("pf_e:\n", start)
    tid, = re.findall(r"  (%\w+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", ir_t[:start])
    count, = re.findall(r"  (%\w+) = mul i32 %\w+, 16", ir_t[:start])
    return ir_t[:start] + f"""  %pf.base = shl i32 {tid}, 2
  %pf.in = icmp ult i32 %pf.base, {count}
  br i1 %pf.in, label %pf.copy, label %pf_e
pf.copy:
  %pf.off = zext i32 %pf.base to i64
  %pf.src = getelementptr float, ptr addrspace(1) %pf_t4, i64 %pf.off
  %pf.val = load <4 x float>, ptr addrspace(1) %pf.src, align 16
  %pf.dst = getelementptr float, ptr addrspace(3) @global_smem, i32 %pf.base
  store <4 x float> %pf.val, ptr addrspace(3) %pf.dst, align 16
  br label %pf_e
""" + ir_t[end:]


def emit_p1_v18_1p_ir(fn_name: str, lanes: int = 8, apb: int = 16, no_self: bool = True) -> tuple[str, int, int]:
    """1-Pass `p1_v17_lr` upgraded with 128-bit vectorized `pf_packed` SMEM copy (129r/0B/7b/SM)."""
    block_threads = lanes * apb
    sh_l = {4: "2", 8: "3", 16: "4"}[lanes]
    cell_s_off = 256
    act_s_off = 272
    mom_s_off = 304  # aligned to 16
    smem_bytes = (mom_s_off + apb * 42 + 16) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_packed", "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %act_aos",
        "ptr addrspace(1) writeonly %act_edge", "ptr addrspace(1) writeonly %act_cnt",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    pf_b = ir.ishl(tid, "2")
    ir.emit(f"  br i1 {ir.icmp('ult', pf_b, pf_len)}, label %pf_cp, label %pf_e\npf_cp:")
    pgp = ir.tmp("pgp")
    pv = ir.tmp("pv")
    psp = ir.tmp("psp")
    ir.emit(f"  {pgp} = getelementptr float, ptr addrspace(1) %pf_packed, i64 {ir.zext64(pf_b)}")
    ir.emit(f"  {pv} = load <4 x float>, ptr addrspace(1) {pgp}, align 16")
    ir.emit(f"  {psp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {pf_b}")
    ir.emit(f"  store <4 x float> {pv}, ptr addrspace(3) {psp}, align 16\n  br label %pf_e\npf_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc, label %lce\nlc:")
    ir.st_s(ir.iadd(str(cell_s_off), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %lce\nlce:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(apb))}, label %za, label %zae\nza:")
    ir.st_s(ir.iadd(str(act_s_off), tid), "0", "i32", 4)
    ir.emit("  br label %zae\nzae:")
    ir.syncthreads()

    la = ir.ilshr(tid, sh_l)
    lane = ir.iand(tid, str(lanes - 1))
    sh_a = {16: "4", 32: "5"}[apb]
    atom = ir.iadd(ir.ishl(bid, sh_a), la)
    ok_init = ir.icmp("slt", atom, "%N")
    sa64_0 = ir.sext64(ir.sel(ok_init, atom, "0", "i32"))
    cnt = ir.sel(ok_init, ir.ld_g("%nbr_cnt", sa64_0, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64_0, ir.sext64("%CAP"), "i64")
    xi_r, yi_r, zi_r, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_0, "2", "i64"))
    tiK_r = ir.imul(ir.bitcast(ti_f, "float", "i32"), "%K")
    cf = lambda k: ir.ld_s_const(cell_s_off + k)

    ir.emit("  br label %lh\nlh:")
    kp, kn = ir.tmp("k"), ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {lane}, %zae ], [ {kn}, %em ]")
    ap = [ir.tmp(f"a{c}") for c in range(42)]
    an = [ir.tmp(f"an{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %zae ], [ {an[c]}, %em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt)}, label %el, label %ld\nel:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi_r)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi_r)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi_r)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %eb, label %em\neb:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux, uy, uz = ir.fmul(dx, inv_r), ir.fmul(dy, inv_r), ir.fmul(dz, inv_r)
    tj = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("px")
    ir.emit(f"  {px_h} = xor i32 {atom}, {j}")
    kh_v = ir.tmp("kh")
    ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j, atom)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    cond_cp = kh_v if no_self else ir.ior(ir.icmp("eq", j, atom), kh_v, "i1")
    ir.emit(f"  br i1 {cond_cp}, label %cp, label %cpe\ncp:")
    pa, sl = ir.tmp("pac"), ir.tmp("asl")
    ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(act_s_off), la)}")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
    e_idx = ir.iadd(row_base, ir.sext64(sl), "i64")
    ir.st_g("%act_aos", e_idx, ir.ior(j, ir.ishl(tj, "23"), "i32"), "i32", 4)
    _st_g4(ir, "%act_edge", ir.ishl(e_idx, "2", "i64"), ux, uy, uz, r)
    ir.emit("  br label %cpe\ncpe:")
    s_env = ir.fmul(r, f32_lit(INV_RC))
    u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h")
    kb = ir.fptosi32(rf)
    nb_m1_e = ir.isub("%N_BINS", "1")
    k_bin = ir.sel(ir.icmp("slt", kb, nb_m1_e), kb, nb_m1_e, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK_r, tj), "16")
    sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    upd = [None] * 42
    upd[0] = ir.fadd(ap[0], chi2)
    upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(4, 8):
        c0, c1, c2, c3 = ir.ld_g4("%sp_packed", ir.iadd(sb_b, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        sc, shv = _ld_s2(ir, ir.iadd(pb_b, str(c * 2)))
        upd[2 + c] = ir.fadd(ap[2 + c], ir.fma(gt, sc, ir.fmul(shv, chi)))
    for c in range(4):
        c0, c1, c2, c3 = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        sc, shv = _ld_s2(ir, pb_b if c == 0 else ir.iadd(pb_b, str(c * 2)))
        p = ir.fma(gt, sc, ir.fmul(shv, chi))
        upd[2 + c] = ir.fadd(ap[2 + c], p)
        pc = ir.fmul(p, chi)
        upd[10 + 0 * 4 + c] = ir.fma(ux, pc, ap[10 + 0 * 4 + c])
        upd[10 + 1 * 4 + c] = ir.fma(uy, pc, ap[10 + 1 * 4 + c])
        upd[10 + 2 * 4 + c] = ir.fma(uz, pc, ap[10 + 2 * 4 + c])
        s3pc = ir.fmul(s3l, pc)
        upd[10 + 3 * 4 + c] = ir.fma(ir.fmul(ux, uy), s3pc, ap[10 + 3 * 4 + c])
        upd[10 + 4 * 4 + c] = ir.fma(ir.fmul(uy, uz), s3pc, ap[10 + 4 * 4 + c])
        upd[10 + 5 * 4 + c] = ir.fma(ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5)), pc, ap[10 + 5 * 4 + c])
        upd[10 + 6 * 4 + c] = ir.fma(ir.fmul(ux, uz), s3pc, ap[10 + 6 * 4 + c])
        upd[10 + 7 * 4 + c] = ir.fma(ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy))), s3pc, ap[10 + 7 * 4 + c])
    ir.emit("  br label %em\nem:")
    for c in range(42):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %el ], [ {upd[c]}, %cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {lanes}\n  br label %lh\nld:")
    rv = [_shfl_sum_n(ir, ap[c], lanes) for c in range(42)]
    t_end = ir.tid_x()
    b_end = ir.ctaid_x()
    la_e = ir.ilshr(t_end, sh_l)
    ln_e = ir.iand(t_end, str(lanes - 1))
    at_e = ir.iadd(ir.ishl(b_end, sh_a), la_e)
    ir.emit(f"  br i1 {ir.icmp('eq', ln_e, '0')}, label %wb_s, label %wb_se\nwb_s:")
    ir.emit(f"  br i1 {ir.icmp('slt', at_e, '%N')}, label %st_ac, label %st_ace\nst_ac:")
    ir.st_g("%act_cnt", ir.sext64(at_e), ir.ld_s(ir.iadd(str(act_s_off), la_e), "i32", 4), "i32", 4)
    ir.emit("  br label %st_ace\nst_ace:")
    if apb == 16:
        for c in range(42):
            ir.st_s(ir.iadd(str(mom_s_off + c * 16), la_e), rv[c])
    else:
        sb_o = ir.imul(ir.ilshr(la_e, "4"), "672")
        sa_o = ir.iand(la_e, "15")
        base_s = ir.iadd(str(mom_s_off), ir.iadd(sb_o, sa_o))
        for c in range(42):
            ir.st_s(ir.iadd(base_s, str(c * 16)), rv[c])
    ir.emit("  br label %wb_se\nwb_se:")
    ir.syncthreads()

    n_f4 = (apb // 16) * 168
    bb = ir.imul(ir.zext64(b_end), str(n_f4 * 4), "i64")
    for p_i in range(0, n_f4, block_threads):
        ti_f4 = t_end if p_i == 0 else ir.iadd(t_end, str(p_i))
        need_br = (p_i + block_threads > n_f4)
        if need_br:
            ir.emit(f"  br i1 {ir.icmp('ult', ti_f4, str(n_f4))}, label %gf_{p_i}, label %dn\ngf_{p_i}:")
        q = ir.ishl(ti_f4, "2")
        sp = ir.tmp("sp")
        vv = ir.tmp("vv")
        gp = ir.tmp("gp")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(q, str(mom_s_off))}")
        ir.emit(f"  {vv} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
        ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.iadd(bb, ir.zext64(q), 'i64')}")
        ir.emit(f"  store <4 x float> {vv}, ptr addrspace(1) {gp}, align 16")
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def patch_rfr_trim_rof_roba(ir_txt: str) -> str:
    """Trim `ROBA` `rbp_g4` in `rfr_v17_fprep`: load 10 unique `dd[18..27]` once instead of 16x."""
    M = 16
    OFF_BUFA, OFF_SCR, OFF_CACHE, OFF_ISTD = 0, 1536, 6144, 7278
    i0 = ir_txt.index("rbp_g4:\n")
    i1 = ir_txt.index("rbp_s1:\n", i0)
    m_t4 = re.search(r"icmp ult i32 (%[\w]+), 80", ir_txt[i0 - 300:i0])
    assert m_t4, "t4 not found"
    t4_v = m_t4.group(1)

    ir = MtgpuIR("_g4")
    ir.lines = []
    ir._id = 77000
    ir.emit("rbp_g4:")
    la4 = ir.iand(t4_v, "15")
    m4 = ir.ilshr(t4_v, "4")
    m4_4 = ir.ishl(m4, "2")
    a2v = [ir.ld_s(ir.iadd(str(OFF_CACHE), ir.iadd(ir.ishl(ir.iadd(str(44 + r), m4_4), "4"), la4))) for r in range(4)]
    dd = {col: ir.fmul(ir.ld_s(ir.iadd(str(OFF_BUFA + col * M), la4)), ir.ld_s_const(OFF_ISTD + col)) for col in range(18, 28)}
    g2_cols = ((18, 19, 20, 21), (19, 22, 23, 24), (20, 23, 25, 26), (21, 24, 26, 27))
    for rk in range(4):
        ck = g2_cols[rk]
        ac = ir.fmul(a2v[0], ir.fmul(f32_lit(2.0 if rk == 0 else _S2_V12), dd[ck[0]]))
        for j in range(1, 4):
            ac = ir.fma(a2v[j], ir.fmul(f32_lit(2.0 if rk == j else _S2_V12), dd[ck[j]]), ac)
        ir.st_s(ir.iadd(str(OFF_SCR), ir.iadd(ir.ishl(ir.iadd(str(64 + rk), m4_4), "4"), la4)), ac)
    ir.emit("  br label %rbp_s1\n")
    return ir_txt[:i0] + "\n".join(ir.lines) + ir_txt[i1:]


def patch_sup_trim_roba_g4(ir_txt: str, M: int, OFF_BUFA: int, OFF_SCR: int, OFF_CACHE: int, OFF_ISTD: int) -> str:
    """Replace 16x `_ld_dd` in `rbp_g4` with 10 unique `dd[18..27]` loads."""
    sh_m = {4: "2", 16: "4"}[M]
    m_mask = str(M - 1)
    i0 = ir_txt.index("rbp_g4:\n")
    i1 = ir_txt.index("rbp_s1:\n", i0)
    m_t4 = re.search(rf"icmp ult i32 (%[\w]+), {5 * M}", ir_txt[i0 - 300:i0])
    assert m_t4, "t4 not found"
    t4_v = m_t4.group(1)

    ir = MtgpuIR("_g4s")
    ir.lines = []
    ir._id = 88000
    ir.emit("rbp_g4:")
    la4 = ir.iand(t4_v, m_mask)
    m4 = ir.ilshr(t4_v, sh_m)
    m4_4 = ir.ishl(m4, "2")
    a2v = [ir.ld_s(ir.iadd(str(OFF_CACHE), ir.iadd(ir.ishl(ir.iadd(str(44 + r), m4_4), sh_m), la4))) for r in range(4)]
    dd = {col: ir.fmul(ir.ld_s(ir.iadd(str(OFF_BUFA + col * M), la4)), ir.ld_s_const(OFF_ISTD + col)) for col in range(18, 28)}
    g2_cols = ((18, 19, 20, 21), (19, 22, 23, 24), (20, 23, 25, 26), (21, 24, 26, 27))
    for rk in range(4):
        ck = g2_cols[rk]
        ac = ir.fmul(a2v[0], ir.fmul(f32_lit(2.0 if rk == 0 else _S2_V12), dd[ck[0]]))
        for j in range(1, 4):
            ac = ir.fma(a2v[j], ir.fmul(f32_lit(2.0 if rk == j else _S2_V12), dd[ck[j]]), ac)
        ir.st_s(ir.iadd(str(OFF_SCR), ir.iadd(ir.ishl(ir.iadd(str(64 + rk), m4_4), sh_m), la4)), ac)
    ir.emit("  br label %rbp_s1\n")
    return ir_txt[:i0] + "\n".join(ir.lines) + ir_txt[i1:]


def patch_sup4_del_rf0_sync(ir_txt: str) -> str:
    """Fuse `rf0_go` right into `s0_sw` in `sup_m4` -> deletes 1 full `syncthreads`."""
    M = 4
    OFF_MEAN, OFF_ISTD, OFF_MOM, OFF_CACHE, OFF_BUFA = 296, 366, 512, 704, 960
    i_rf0 = ir_txt.index("rf0_go:\n")
    i_rf0_br = ir_txt.rindex("br i1 ", 0, i_rf0)
    i_rf0s = ir_txt.index("rf0_s:\n", i_rf0)
    i_after_rf0 = ir_txt.index("\n", ir_txt.index("syncthreads.lm()", i_rf0s)) + 1

    i_s0sw = ir_txt.index("s0_sw:\n")
    i_s0ac = ir_txt.index("br i1 ", i_s0sw)
    m_la = re.search(r"add i32 512, (%[\w]+)", ir_txt[i_s0sw:i_s0ac])
    assert m_la, "la0 not found in s0_sw"
    la_v = m_la.group(1)

    ir = MtgpuIR("_zrf4")
    ir.lines = []
    ir._id = 84000
    for idx_m, col_i in ((0, 60), (1, 61)):
        m_val = ir.ld_s(ir.iadd(str(OFF_MOM + idx_m * M), la_v))
        dv = ir.fsqrt(ir.fadd(m_val, f32_lit(0.25)))
        ir.st_s(ir.iadd(str(OFF_CACHE + idx_m * M), la_v), ir.fdiv(f32_lit(1.0), dv))
        nv = ir.fmul(ir.fsub(dv, ir.ld_s_const(OFF_MEAN + col_i)), ir.ld_s_const(OFF_ISTD + col_i))
        ir.st_s(ir.iadd(str(OFF_BUFA + col_i * M), la_v), nv)
    ir.st_s(ir.iadd(str(OFF_BUFA + 70 * M), la_v), f32_lit(0.0))
    ir.st_s(ir.iadd(str(OFF_BUFA + 71 * M), la_v), f32_lit(0.0))

    out = ir_txt[:i_rf0_br] + ir_txt[i_after_rf0:]
    out = out[:i_s0ac] + "\n".join(ir.lines) + "\n  " + out[i_s0ac:]
    return out


def patch_sup16_del_rf0_racefree(ir_txt: str) -> str:
    """Race-free `del_rf0_sync` for both `split_s0=False` and `split_s0=True` in `sup_m16`/`sup_m12`."""
    M = 16
    OFF_MEAN, OFF_ISTD, OFF_MOM, OFF_CACHE, OFF_BUFA = 296, 366, 512, 1216, 2240
    i_rf0 = ir_txt.index("rf0_go:\n")
    i_rf0_br = ir_txt.rindex("br i1 ", 0, i_rf0)
    i_rf0s = ir_txt.index("rf0_s:\n", i_rf0)
    i_after_rf0 = ir_txt.index("\n", ir_txt.index("syncthreads.lm()", i_rf0s)) + 1

    m_tid = re.search(r"icmp ult i32 (%[\w]+), 80", ir_txt[i_after_rf0:i_after_rf0 + 250])
    assert m_tid, "tid_rf not found"
    tid_rf = m_tid.group(1)

    ir_s1 = MtgpuIR("_rfs1")
    ir_s1.lines = []
    ir_s1._id = 83500
    ir_s1.emit(f"  br i1 {ir_s1.icmp('uge', tid_rf, '352')}, label %rf1_d60z, label %rf1_n60z\nrf1_d60z:")
    t32 = ir_s1.isub(tid_rf, "352")
    la32 = ir_s1.iand(t32, "15")
    col60 = ir_s1.sel(ir_s1.icmp("uge", t32, "16"), "61", "60", "i32")
    dv = ir_s1.ld_s(ir_s1.iadd(str(OFF_MOM), t32))
    nv = ir_s1.fmul(ir_s1.fsub(dv, ir_s1.ld_s(ir_s1.iadd(str(OFF_MEAN), col60))), ir_s1.ld_s(ir_s1.iadd(str(OFF_ISTD), col60)))
    ir_s1.st_s(ir_s1.iadd(str(OFF_BUFA), ir_s1.iadd(ir_s1.ishl(col60, "4"), la32)), nv)
    ir_s1.st_s(ir_s1.iadd(str(OFF_BUFA + 70 * M), t32), f32_lit(0.0))
    ir_s1.emit("  br label %rf1_n60z\nrf1_n60z:")

    i_losw = ir_txt.index("lo_sw:\n")
    i_loac = ir_txt.index("br i1 ", i_losw)
    m_la = re.search(r"add i32 512, (%[\w]+)", ir_txt[i_losw:i_loac])
    assert m_la, "la_lo not found"
    la_v = m_la.group(1)

    ir_sw = MtgpuIR("_zrsw")
    ir_sw.lines = []
    ir_sw._id = 83000
    for idx_m in (0, 1):
        m_val = ir_sw.ld_s(ir_sw.iadd(str(OFF_MOM + idx_m * M), la_v))
        dv = ir_sw.fsqrt(ir_sw.fadd(m_val, f32_lit(0.25)))
        ir_sw.st_s(ir_sw.iadd(str(OFF_CACHE + idx_m * M), la_v), ir_sw.fdiv(f32_lit(1.0), dv))
        ir_sw.st_s(ir_sw.iadd(str(OFF_MOM + idx_m * M), la_v), dv)

    out = ir_txt[:i_rf0_br] + "\n".join(ir_s1.lines) + "\n" + ir_txt[i_after_rf0:]
    out = out[:i_loac] + "\n".join(ir_sw.lines) + "\n  " + out[i_loac:]
    return out


def patch_pf_lds2(ir_txt: str) -> str:
    """Upgrade adjacent 32-bit Pair-FiLM SMEM loads `(pb + 2*c, pb + 2*c + 1)` into 64-bit `<2 x float>` loads."""
    pat0 = re.compile(
        r"  (%sp_\d+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 (%[\w]+)\n"
        r"  (%sv_\d+) = load float, ptr addrspace\(3\) \1, align 4\n"
        r"  (%[\w]+) = add i32 \2, 1\n"
        r"  (%sp_\d+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 \4\n"
        r"  (%sv_\d+) = load float, ptr addrspace\(3\) \5, align 4"
    )
    cnt = [0]

    def rep0(m):
        cnt[0] += 1
        sp1, pb, sc, _, _, sh = m.groups()
        k = cnt[0]
        return (
            f"  {sp1} = getelementptr float, ptr addrspace(3) @global_smem, i32 {pb}\n"
            f"  %_l2v_{k} = load <2 x float>, ptr addrspace(3) {sp1}, align 8\n"
            f"  {sc} = extractelement <2 x float> %_l2v_{k}, i32 0\n"
            f"  {sh} = extractelement <2 x float> %_l2v_{k}, i32 1"
        )

    out = pat0.sub(rep0, ir_txt)
    pat1 = re.compile(
        r"  (%[\w]+) = add i32 (%[\w]+), (\d+)\n"
        r"  (%sp_\d+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 \1\n"
        r"  (%sv_\d+) = load float, ptr addrspace\(3\) \4, align 4\n"
        r"  (%[\w]+) = add i32 \2, (\d+)\n"
        r"  (%sp_\d+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 \6\n"
        r"  (%sv_\d+) = load float, ptr addrspace\(3\) \8, align 4"
    )

    def rep1(m):
        ia1, pb, o1, sp1, sc, _, o2, _, sh = m.groups()
        if int(o1) % 2 != 0 or int(o2) != int(o1) + 1:
            return m.group(0)
        cnt[0] += 1
        k = cnt[0]
        return (
            f"  {ia1} = add i32 {pb}, {o1}\n"
            f"  {sp1} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ia1}\n"
            f"  %_l2v_{k} = load <2 x float>, ptr addrspace(3) {sp1}, align 8\n"
            f"  {sc} = extractelement <2 x float> %_l2v_{k}, i32 0\n"
            f"  {sh} = extractelement <2 x float> %_l2v_{k}, i32 1"
        )

    out = pat1.sub(rep1, out)
    assert cnt[0] >= 8, f"Expected >= 8 Pair-FiLM ld_s2 upgrades, got {cnt[0]}"
    return out


def patch_sup4_p1_t4(ir_txt: str) -> str:
    """Replace scalar 8-ch (`s0`) & 4-ch (`an`) Horner loops in `sup_m4` Pass-1 with `sp_t4/pf_t4` `bst4`."""
    for d in (
        "declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1",
        "declare <4 x float> @llvm.musa.mul.f.bst4.src1(float, <4 x float>) #1",
    ):
        if d not in ir_txt:
            ir_txt = ir_txt.replace("declare <4 x float> @llvm.musa.fma.f.bst4.src12", d + "\ndeclare <4 x float> @llvm.musa.fma.f.bst4.src12", 1)

    def mk_horner4(ir: MtgpuIR, sb64: str, pb32: str, grp: int, t_val: str, chi_val: str) -> list[str]:
        go = grp * 16

        def lg(o):
            gp, v = ir.tmp("gv"), ir.tmp("vv")
            oo = sb64 if o == 0 else ir.iadd(sb64, str(o), "i64")
            ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) %sp_packed, i64 {oo}")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {gp}, align 16")
            return v

        def ls(o):
            sp, v = ir.tmp("sv"), ir.tmp("svv")
            oo = pb32 if o == 0 else ir.iadd(pb32, str(o))
            ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {oo}")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
            return v

        c0, c1, c2, c3 = lg(go), lg(go + 4), lg(go + 8), lg(go + 12)
        h1, h2, gt = ir.tmp("h1"), ir.tmp("h2"), ir.tmp("gt")
        ir.emit(f"  {h1} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {t_val}, <4 x float> {c3}, <4 x float> {c2})")
        ir.emit(f"  {h2} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {t_val}, <4 x float> {h1}, <4 x float> {c1})")
        ir.emit(f"  {gt} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {t_val}, <4 x float> {h2}, <4 x float> {c0})")
        po = grp * 8
        scv, shv = ls(po), ls(po + 4)
        shc, pv = ir.tmp("shc"), ir.tmp("pv")
        ir.emit(f"  {shc} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {chi_val}, <4 x float> {shv})")
        ir.emit(f"  {pv} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {gt}, <4 x float> {scv}, <4 x float> {shc})")
        return _extract4_v7(ir, pv)

    i_s0 = ir_txt.index("s0_cpe:\n")
    i_s0m = ir_txt.index("  br label %s0_mrg\ns0_mrg:", i_s0)
    blk_s0 = ir_txt[i_s0:i_s0m]
    m_sb = re.search(r"  (%\w+) = mul i64 %\w+, 32\n", blk_s0)
    assert m_sb
    m_pb = re.search(r"  (%\w+) = mul i32 %\w+, 16\n", blk_s0)
    assert m_pb
    m_t = re.search(r"sitofp i32 %\w+ to float\n  (%\w+) = fsub float %\w+, %\w+", blk_s0)
    assert m_t
    i_ih0 = blk_s0.index("%inv_h")
    m_chis0 = re.findall(r"  (%\w+) = fmul float (%\w+), \2\n", blk_s0[:i_ih0])
    assert m_chis0
    chi_s0 = m_chis0[-1][1]
    s0_phis = re.findall(r"  %\w+ = phi float \[ (%\w+), %s0_ld \], \[ (%\w+), %s0_cpe \]", ir_txt[i_s0m:i_s0m + 1200])
    assert len(s0_phis) == 10
    u1_var = s0_phis[1][1]
    i_cut_s0 = ir_txt.index("\n", ir_txt.index(f"  {u1_var} = ", i_s0)) + 1
    ir0 = MtgpuIR("_s0t4")
    ir0.lines = []
    ir0._id = 71000
    p_all = mk_horner4(ir0, m_sb.group(1), m_pb.group(1), 0, m_t.group(1), chi_s0) + mk_horner4(ir0, m_sb.group(1), m_pb.group(1), 1, m_t.group(1), chi_s0)
    for c in range(8):
        ap_c, u_c = s0_phis[2 + c]
        ir0.emit(f"  {u_c} = fadd float {ap_c}, {p_all[c]}")
    ir_txt = ir_txt[:i_cut_s0] + "\n".join(ir0.lines) + "\n" + ir_txt[i_s0m:]

    i_an = ir_txt.index("an_b:\n")
    i_anm = ir_txt.index("  br label %an_mrg\nan_mrg:", i_an)
    blk_an = ir_txt[i_an:i_anm]
    m_sba = re.search(r"  (%\w+) = mul i64 %\w+, 32\n", blk_an)
    assert m_sba
    m_pba = re.search(r"  (%\w+) = mul i32 %\w+, 16\n", blk_an)
    assert m_pba
    m_ta = re.search(r"sitofp i32 %\w+ to float\n  (%\w+) = fsub float %\w+, %\w+", blk_an)
    assert m_ta
    i_iha = blk_an.index("%inv_h")
    m_chisa = re.findall(r"  (%\w+) = fmul float (%\w+), \2\n", blk_an[:i_iha])
    assert m_chisa
    chi_an = m_chisa[-1][1]
    an_phis = re.findall(r"  %\w+ = phi float \[ (%\w+), %an_ld \], \[ (%\w+), %an_b \]", ir_txt[i_anm:i_anm + 1000])
    assert len(an_phis) == 8
    m_bv0 = re.search(rf"  {re.escape(an_phis[0][1])} = call float @llvm\.fma\.f32\(float (%\w+),", blk_an)
    assert m_bv0
    m_bv1 = re.search(rf"  {re.escape(an_phis[4][1])} = call float @llvm\.fma\.f32\(float (%\w+),", blk_an)
    assert m_bv1
    bv0, bv1 = m_bv0.group(1), m_bv1.group(1)
    i_cut_an = ir_txt.rindex("\n", 0, ir_txt.index("ptr addrspace(1) %sp_packed", i_an)) + 1
    ira = MtgpuIR("_ant4")
    ira.lines = []
    ira._id = 72000
    pa03 = mk_horner4(ira, m_sba.group(1), m_pba.group(1), 0, m_ta.group(1), chi_an)
    for c in range(4):
        pc = ira.fmul(pa03[c], chi_an)
        ap0, u0v = an_phis[c]
        ap1, u1v = an_phis[4 + c]
        ira.emit(f"  {u0v} = call float @llvm.fma.f32(float {bv0}, float {pc}, float {ap0})")
        ira.emit(f"  {u1v} = call float @llvm.fma.f32(float {bv1}, float {pc}, float {ap1})")
    return ir_txt[:i_cut_an] + "\n".join(ira.lines) + "\n" + ir_txt[i_anm:]


def _la12_to_col16(ir: MtgpuIR, la: str) -> str:
    """Bijection `la in 0..11 -> col in {0,1,2, 4,5,6, 8,9,10, 12,13,14}` with zero division."""
    q1 = ir.sel(ir.icmp("uge", la, "3"), "1", "0", "i32")
    q2 = ir.sel(ir.icmp("uge", la, "6"), "1", "0", "i32")
    q3 = ir.sel(ir.icmp("uge", la, "9"), "1", "0", "i32")
    return ir.iadd(la, ir.iadd(q1, ir.iadd(q2, q3)))


def _patch_m12_drf0_trim(ir_txt: str) -> str:
    """Apply zero-race `del_rf0_sync` + `trim_roba_g4` to `sup_m12_2g_t4`."""
    ir_txt = patch_sup_trim_roba_g4(ir_txt, 16, 2240, 3776, 1216, 366)
    ir_txt = patch_sup16_del_rf0_racefree(ir_txt)
    z_mark = "  br label %z_dume\nz_dume:"
    z_add = (
        "  %zc_ok = icmp ult i32 %tid_0, 8\n"
        "  br i1 %zc_ok, label %zc_go, label %z_dume\n"
        "zc_go:\n"
        "  %zc_r = lshr i32 %tid_0, 2\n"
        "  %zc_g = and i32 %tid_0, 3\n"
        "  %zc_s1 = shl nuw nsw i32 %zc_g, 2\n"
        "  %zc_d = or i32 %zc_s1, 3\n"
        "  %zc_r4 = shl nuw nsw i32 %zc_r, 4\n"
        "  %zc_o0 = add nuw nsw i32 %zc_r4, %zc_d\n"
        "  %zc_oc = add nuw nsw i32 %zc_o0, 1216\n"
        "  %zc_pc = getelementptr float, ptr addrspace(3) @global_smem, i32 %zc_oc\n"
        "  store float 0x4000000000000000, ptr addrspace(3) %zc_pc, align 4\n"
        "  %zc_om = add nuw nsw i32 %zc_o0, 512\n"
        "  %zc_pm = getelementptr float, ptr addrspace(3) @global_smem, i32 %zc_om\n"
        "  store float 0x3FE0000000000000, ptr addrspace(3) %zc_pm, align 4\n"
        "  br label %z_dume\nz_dume:"
    )
    m_tid = re.search(r"z_dum:\n  %\w+ = lshr i32 (%\w+), 2", ir_txt)
    assert m_tid, "tid not found at z_dum!"
    z_add = z_add.replace("%tid_0", m_tid.group(1))
    assert z_mark in ir_txt
    return ir_txt.replace(z_mark, z_add, 1)


def emit_sup_m12_2g_t4_ir(
    fn_name: str,
    use_t4: bool = True,
    split_s0: bool = False,
    u72: int = 6,
    u96: int = 6,
    pf_w: int = 2,
    pf_x: int = 2,
    no_self: bool = True,
) -> tuple[str, int, int]:
    """1-Wave 162-CTA (`<= 168 = 3b/SM x 56`) `M=12` 384t 4-in-1 Superkernel (`99r/0B/3b/SM`, `A01-M`)."""
    M, M_STR, R, n_threads = 12, 16, 3, 384
    stride_buf = 96 * M_STR
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE, OFF_CELL = 296, 366, 436, 496
    OFF_MOM, OFF_LT, OFF_ACT, OFF_CACHE, OFF_BUFA = 512, 1184, 1200, 1216, 2240
    OFF_BUFB, OFF_BUF2 = OFF_BUFA + stride_buf, OFF_BUFA + 2 * stride_buf
    smem_bytes = (OFF_BUFA + 4 * stride_buf) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    for d in (
        "declare float @llvm.fma.f32(float, float, float) #1",
        "declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1",
        "declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1",
        "declare <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float>, <4 x float>) #1",
        "declare <4 x float> @llvm.musa.mul.f.bst4.src1(float, <4 x float>) #1",
        "declare <4 x float> @llvm.musa.add.f.bst4.src01(<4 x float>, <4 x float>) #1",
        "declare <4 x float> @llvm.musa.add.f.bst4.src1(float, <4 x float>) #1",
        "declare <4 x float> @llvm.musa.exp2.f.bst4(<4 x float>) #1",
        "declare <4 x float> @llvm.musa.rcp.f.bst4(<4 x float>) #1",
    ):
        ir.decl(d)
    ir.begin_kernel(fn_name, list(_SUP_30_ARGS) + ["ptr addrspace(1) writeonly %act_edge"], maxntidx=n_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    base_n = ir.imul(bid, str(M))
    _emit_const_setup(ir, tid, tid64, M_STR, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '172')}, label %z_dum, label %z_dume\nz_dum:")
    d_c = ir.ilshr(tid, "2")
    d_col = ir.ior(ir.ishl(ir.iand(tid, "3"), "2"), "3")
    ir.st_s(ir.iadd(str(OFF_MOM), ir.iadd(ir.ishl(d_c, "4"), d_col)), zero)
    ir.emit("  br label %z_dume\nz_dume:")
    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %p1_lc, label %p1_lce\np1_lc:")
    ir.st_s(ir.iadd(str(OFF_CELL), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %p1_lce\np1_lce:")
    ir.syncthreads()
    cf = lambda k: ir.ld_s_const(OFF_CELL + k)

    def ld_g4v(ptr, off64):
        gp, v = ir.tmp("gv"), ir.tmp("vv")
        ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {off64}")
        ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {gp}, align 16")
        return v

    def ld_s4v(off32):
        sp, v = ir.tmp("sv"), ir.tmp("svv")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off32}")
        ir.emit(f"  {v} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
        return v

    def horner4_bst4(sb64, pb32, grp: int, t_val: str, chi_val: str) -> list[str]:
        go = grp * 16
        c0 = ld_g4v("%sp_packed", sb64 if go == 0 else ir.iadd(sb64, str(go), "i64"))
        c1 = ld_g4v("%sp_packed", ir.iadd(sb64, str(go + 4), "i64"))
        c2 = ld_g4v("%sp_packed", ir.iadd(sb64, str(go + 8), "i64"))
        c3 = ld_g4v("%sp_packed", ir.iadd(sb64, str(go + 12), "i64"))
        h1, h2, gt = ir.tmp("h1"), ir.tmp("h2"), ir.tmp("gt")
        ir.emit(f"  {h1} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {t_val}, <4 x float> {c3}, <4 x float> {c2})")
        ir.emit(f"  {h2} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {t_val}, <4 x float> {h1}, <4 x float> {c1})")
        ir.emit(f"  {gt} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {t_val}, <4 x float> {h2}, <4 x float> {c0})")
        po = grp * 8
        scv = ld_s4v(pb32 if po == 0 else ir.iadd(pb32, str(po)))
        shv = ld_s4v(ir.iadd(pb32, str(po + 4)))
        shc, pv = ir.tmp("shc"), ir.tmp("pv")
        ir.emit(f"  {shc} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {chi_val}, <4 x float> {shv})")
        ir.emit(f"  {pv} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {gt}, <4 x float> {scv}, <4 x float> {shc})")
        return _extract4_v7(ir, pv)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '192')}, label %p1_lo, label %p1_hi\np1_lo:")
    la_lo = ir.ilshr(tid, "4")
    ln_lo = ir.iand(tid, "15")
    col_lo = _la12_to_col16(ir, la_lo)
    at_lo = ir.iadd(base_n, la_lo)
    ok_lo = ir.icmp("slt", at_lo, "%N")
    sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64"))
    cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
    rb_lo = ir.imul(sa64_lo, cap64, "i64")
    tiK_lo = ir.imul(ir.bitcast(ti_f, "float", "i32"), "%K")
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %st_lt, label %st_lte\nst_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), col_lo), ti_f)
    ir.emit("  br label %st_lte\nst_lte:")
    SCR_S0 = OFF_BUFA
    if split_s0:
        for k in range(4):
            ir.st_s(ir.iadd(str(SCR_S0 + k * 192), tid), zero)
    n_lo = 18 if split_s0 else 22
    ir.emit("  br label %lo_hdr\nlo_hdr:")
    kp, kn = ir.tmp("kl"), ir.tmp("kln")
    ir.emit(f"  {kp} = phi i32 [ {ln_lo}, %st_lte ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"al{c}") for c in range(n_lo)]
    an = [ir.tmp(f"aln{c}") for c in range(n_lo)]
    for c in range(n_lo):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lte ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux, uy, uz = ir.fmul(dx, inv_r), ir.fmul(dy, inv_r), ir.fmul(dz, inv_r)
    tj = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("px")
    ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kh_v = ir.tmp("kh")
    ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    cond_cp = kh_v if no_self else ir.ior(ir.icmp("eq", j, at_lo), kh_v, "i1")
    ir.emit(f"  br i1 {cond_cp}, label %lo_cp, label %lo_cpe\nlo_cp:")
    pa, sl = ir.tmp("pac"), ir.tmp("asl")
    ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), col_lo)}")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
    e_idx = ir.iadd(rb_lo, ir.sext64(sl), "i64")
    ir.st_g("%act_aos", e_idx, ir.ior(j, ir.ishl(tj, "23"), "i32"), "i32", 4)
    _st_g4(ir, "%act_edge", ir.ishl(e_idx, "2", "i64"), ux, uy, uz, r)
    ir.emit("  br label %lo_cpe\nlo_cpe:")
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
    pb = ir.imul(ir.iadd(tiK_lo, tj), "16")
    sb = ir.imul(ir.sext64(k_bin), "32", "i64")
    ul = [ir.fadd(ap[0], chi2), ir.fma(chi2, chi2, ap[1])] + [None] * (n_lo - 2)
    ba = 6 if split_s0 else 10
    if use_t4:
        p03 = horner4_bst4(sb, pb, 0, t, chi)
        for c in range(4):
            pc = ir.fmul(p03[c], chi)
            ul[2 + c] = ir.fadd(ap[2 + c], p03[c])
            ul[ba + c] = ir.fma(ux, pc, ap[ba + c])
            ul[ba + 4 + c] = ir.fma(uy, pc, ap[ba + 4 + c])
            ul[ba + 8 + c] = ir.fma(uz, pc, ap[ba + 8 + c])
        p47 = horner4_bst4(sb, pb, 1, t, chi)
        if split_s0:
            for c in range(4):
                so = ir.iadd(str(SCR_S0 + c * 192), tid)
                ir.st_s(so, ir.fadd(ir.ld_s(so), p47[c]))
        else:
            for c in range(4):
                ul[6 + c] = ir.fadd(ap[6 + c], p47[c])
    else:
        for c in range(4):
            c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb if c == 0 else ir.iadd(sb, str(c * 4), "i64"))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
            sc, sh = _ld_s2(ir, pb if c == 0 else ir.iadd(pb, str(c * 2)))
            phi_c = ir.fma(gt, sc, ir.fmul(sh, chi))
            pc = ir.fmul(phi_c, chi)
            ul[2 + c] = ir.fadd(ap[2 + c], phi_c)
            ul[ba + c] = ir.fma(ux, pc, ap[ba + c])
            ul[ba + 4 + c] = ir.fma(uy, pc, ap[ba + 4 + c])
            ul[ba + 8 + c] = ir.fma(uz, pc, ap[ba + 8 + c])
        for c in range(4, 8):
            c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", ir.iadd(sb, str(c * 4), "i64"))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
            sc, sh = _ld_s2(ir, ir.iadd(pb, str(c * 2)))
            v_c = ir.fma(gt, sc, ir.fmul(sh, chi))
            if split_s0:
                so = ir.iadd(str(SCR_S0 + (c - 4) * 192), tid)
                ir.st_s(so, ir.fadd(ir.ld_s(so), v_c))
            else:
                ul[2 + c] = ir.fadd(ap[2 + c], v_c)
    ir.emit("  br label %lo_mrg\nlo_mrg:")
    for c in range(n_lo):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {ul[c]}, %lo_cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 16\n  br label %lo_hdr\nlo_done:")
    r_lo = [_shfl_sum_n(ir, ap[c], 16) for c in range(n_lo)]
    if split_s0:
        r_s0h = [_shfl_sum_n(ir, ir.ld_s(ir.iadd(str(SCR_S0 + k * 192), tid)), 16) for k in range(4)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
    if split_s0:
        for c in range(6):
            ir.st_s(ir.iadd(str(OFF_MOM + c * M_STR), col_lo), r_lo[c])
        for k in range(4):
            ir.st_s(ir.iadd(str(OFF_MOM + (6 + k) * M_STR), col_lo), r_s0h[k])
        for c in range(12):
            ir.st_s(ir.iadd(str(OFF_MOM + (10 + c) * M_STR), col_lo), r_lo[6 + c])
    else:
        for c in range(22):
            ir.st_s(ir.iadd(str(OFF_MOM + c * M_STR), col_lo), r_lo[c])
    ir.emit(f"  br i1 {ok_lo}, label %lo_ac, label %p1_sy\nlo_ac:")
    ir.st_g("%act_cnt", sa64_lo, ir.ld_s(ir.iadd(str(OFF_ACT), col_lo), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_hi:")

    t_hi = ir.isub(tid, "192")
    la_hi = ir.ilshr(t_hi, "4")
    ln_hi = ir.iand(t_hi, "15")
    col_hi = _la12_to_col16(ir, la_hi)
    at_hi = ir.iadd(base_n, la_hi)
    ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64")
    tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    SCR_HI = OFF_BUFA + 768
    if split_s0:
        for k in range(4):
            ir.st_s(ir.iadd(str(SCR_HI + k * 192), t_hi), zero)
    n_hi = 16 if split_s0 else 20
    ir.emit("  br label %hi_hdr\nhi_hdr:")
    kh, khn = ir.tmp("kh"), ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {ln_hi}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"ah{c}") for c in range(n_hi)]
    ahn = [ir.tmp(f"ahn{c}") for c in range(n_hi)]
    for c in range(n_hi):
        ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4)
    jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, cf(6), ir.fma(syfh, cf(3), ir.fma(sxfh, cf(0), xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, cf(7), ir.fma(syfh, cf(4), ir.fma(sxfh, cf(1), yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, cf(8), ir.fma(syfh, cf(5), ir.fma(sxfh, cf(2), zjh))), zh)
    r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg\nhi_b:")
    rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14)))
    inv_rh = ir.frcp(rh)
    uxh, uyh, uzh = ir.fmul(dxh, inv_rh), ir.fmul(dyh, inv_rh), ir.fmul(dzh, inv_rh)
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
    pbh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16")
    sbh = ir.imul(ir.sext64(k_bh), "32", "i64")
    b2h = [
        ir.fmul(s3l, ir.fmul(uxh, uyh)), ir.fmul(s3l, ir.fmul(uyh, uzh)),
        ir.fma(f32_lit(1.5), ir.fmul(uzh, uzh), f32_lit(-0.5)),
        ir.fmul(s3l, ir.fmul(uxh, uzh)),
        ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
    ]
    uh = [None] * n_hi
    if use_t4:
        p03h = horner4_bst4(sbh, pbh, 0, th, chih)
        pcs = [ir.fmul(p03h[c], chih) for c in range(4)]
    else:
        pcs = []
        for c in range(4):
            c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sbh if c == 0 else ir.iadd(sbh, str(c * 4), "i64"))
            gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
            sc, sh = _ld_s2(ir, pbh if c == 0 else ir.iadd(pbh, str(c * 2)))
            pcs.append(ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h)))
    for c in range(4):
        for m_i in range(4 if split_s0 else 5):
            uh[m_i * 4 + c] = ir.fma(b2h[m_i], pcs[c], ah[m_i * 4 + c])
        if split_s0:
            so = ir.iadd(str(SCR_HI + c * 192), t_hi)
            ir.st_s(so, ir.fma(b2h[4], pcs[c], ir.ld_s(so)))
    ir.emit("  br label %hi_mrg\nhi_mrg:")
    for c in range(n_hi):
        ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 16\n  br label %hi_hdr\nhi_done:")
    r_hi = [_shfl_sum_n(ir, ah[c], 16) for c in range(n_hi)]
    if split_s0:
        r_m4 = [_shfl_sum_n(ir, ir.ld_s(ir.iadd(str(SCR_HI + c * 192), t_hi)), 16) for c in range(4)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_hi, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
    for c in range(n_hi):
        ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * M_STR), col_hi), r_hi[c])
    if split_s0:
        for c in range(4):
            ir.st_s(ir.iadd(str(OFF_MOM + (38 + c) * M_STR), col_hi), r_m4[c])
    ir.emit("  br label %p1_sy\np1_sy:")
    ir.syncthreads()

    emit_rof_v8_soa_sram(ir, ir.tid_x(), M_STR, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "3")
        ks = ir.iand(ir.ilshr(t, "2"), "3")
        cg = ir.ilshr(t, "4")
        return t, mg, ks, cg, ir.ishl(mg, "2"), ir.iadd(ir.ishl(cg, "2"), ks)

    def pack3_to_4(vals):
        v = "undef"
        for i in range(3):
            nv = ir.tmp("vpk")
            ir.emit(f"  {nv} = insertelement <4 x float> {v}, float {vals[i]}, i32 {i}")
            v = nv
        nv = ir.tmp("vpk")
        ir.emit(f"  {nv} = insertelement <4 x float> {v}, float {zero}, i32 3")
        return nv

    def st_my_v(buf: int, vec: str, sync: bool = True):
        _, _, _, _, m0, c_out = _idx()
        p = ir.tmp("vsm")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, '4'), m0))}")
        ir.emit(f"  store <4 x float> {vec}, ptr addrspace(3) {p}, align 16")
        if sync:
            ir.syncthreads()

    def ld_my_v(buf: int):
        _, _, _, _, m0, c_out = _idx()
        p, v = ir.tmp("vlmp"), ir.tmp("vlm")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, '4'), m0))}")
        ir.emit(f"  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
        return v

    def ld_b1(ptr: str):
        _, _, _, _, _, c_out = _idx()
        return ir.ld_g(ptr, ir.zext64(c_out))

    def vec_silu_dsilu(z_v: str):
        arg, ex, p1, sig, sv = ir.tmp("va"), ir.tmp("ve"), ir.tmp("vp1"), ir.tmp("vsig"), ir.tmp("vsv")
        nsig, om, inn, ds = ir.tmp("vns"), ir.tmp("vom"), ir.tmp("vin"), ir.tmp("vds")
        one_v = f"<4 x float> <float {f32_lit(1.0)}, float {f32_lit(1.0)}, float {f32_lit(1.0)}, float {f32_lit(1.0)}>"
        ir.emit(f"  {arg} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {f32_lit(-1.4426950408889634)}, <4 x float> {z_v})")
        ir.emit(f"  {ex} = call <4 x float> @llvm.musa.exp2.f.bst4(<4 x float> {arg})")
        ir.emit(f"  {p1} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {f32_lit(1.0)}, <4 x float> {ex})")
        ir.emit(f"  {sig} = call <4 x float> @llvm.musa.rcp.f.bst4(<4 x float> {p1})")
        ir.emit(f"  {sv} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {z_v}, <4 x float> {sig})")
        ir.emit(f"  {nsig} = fneg <4 x float> {sig}")
        ir.emit(f"  {om} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {f32_lit(1.0)}, <4 x float> {nsig})")
        ir.emit(f"  {inn} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {z_v}, <4 x float> {om}, {one_v})")
        ir.emit(f"  {ds} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {sig}, <4 x float> {inn})")
        return sv, ds

    def mm(tag: str, w_arg: str, K: int, src_buf: int):
        t, mg, ks, cg, m0, _ = _idx()
        w_id = ir.ilshr(t, "5")
        csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        sb_m = OFF_BUFA + src_buf * stride_buf
        chunk = K // 4
        u_eff = u72 if K == 72 else u96
        n_iters = chunk // u_eff
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")
        xoff0 = ir.iadd(str(sb_m), ir.iadd(ir.ishl(ks, "4"), m0))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp, itn = f"%{tag}_it", f"%{tag}_itn"
        wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"
        xop, xon = f"%{tag}_xo", f"%{tag}_xon"
        ap_m = [f"%{tag}_p{r}" for r in range(R)]
        an_m = [f"%{tag}_n{r}" for r in range(R)]
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        for r in range(R):
            ir.emit(f"  {ap_m[r]} = phi <4 x float> [ zeroinitializer, %{tag}_pre ], [ {an_m[r]}, %{tag}_lp ]")

        def ld_wv(u_i: int):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 32}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return v

        def ld_xv(u_i: int):
            return _ld_s4(ir, xop if u_i == 0 else ir.iadd(xop, str(u_i * 64)))[:3]

        cur = list(ap_m)
        wbuf = {k: ld_wv(k) for k in range(min(pf_w, u_eff))}
        xbuf = {k: ld_xv(k) for k in range(min(pf_x, u_eff))}
        for u in range(u_eff):
            if u + pf_w < u_eff:
                wbuf[u + pf_w] = ld_wv(u + pf_w)
            if pf_x > 0:
                if u + pf_x < u_eff:
                    xbuf[u + pf_x] = ld_xv(u + pf_x)
                xs = xbuf[u]
            else:
                xs = ld_xv(u)
            nxt = []
            for r in range(R):
                ov = an_m[r] if u == u_eff - 1 else ir.tmp("av")
                ir.emit(f"  {ov} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {xs[r]}, <4 x float> {wbuf[u]}, <4 x float> {cur[r]})")
                nxt.append(ov)
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 32}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 64}\n  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x()
        b0 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "2"), "1"), "0")
        b1 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "3"), "1"), "0")
        out_r = []
        for r in range(R):
            e = _extract4_v7(ir, an_m[r])
            p0 = ir.fadd(ir.sel(b0, e[1], e[0]), ir.shfl_xor_f32(ir.sel(b0, e[0], e[1]), "4"))
            p2 = ir.fadd(ir.sel(b0, e[3], e[2]), ir.shfl_xor_f32(ir.sel(b0, e[2], e[3]), "4"))
            out_r.append(ir.fadd(ir.sel(b1, p2, p0), ir.shfl_xor_f32(ir.sel(b1, p0, p2), "8")))
        return pack3_to_4(out_r)

    def vadd_s(s, v):
        rv = ir.tmp("vas")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {s}, <4 x float> {v})")
        return rv

    def vadd_v(a, b):
        rv = ir.tmp("vav")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.add.f.bst4.src01(<4 x float> {a}, <4 x float> {b})")
        return rv

    def vmul_s(s, v):
        rv = ir.tmp("vms")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {s}, <4 x float> {v})")
        return rv

    def vmul_v(a, b):
        rv = ir.tmp("vmv")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {a}, <4 x float> {b})")
        return rv

    z0 = vadd_s(ld_b1("%b0"), mm("l0", "%w0", 72, 0))
    h0, ds0 = vec_silu_dsilu(z0)
    st_my_v(1, h0, False)
    st_my_v(2, ds0, True)
    z1 = vadd_s(ld_b1("%b1"), mm("l1", "%w1", 96, 1))
    s1, ds1 = vec_silu_dsilu(z1)
    st_my_v(0, vadd_v(ld_my_v(1), s1), False)
    st_my_v(3, ds1, True)
    z2 = vadd_s(ld_b1("%b2"), mm("l2", "%w2", 96, 0))
    _, ds2 = vec_silu_dsilu(z2)
    st_my_v(1, vmul_s(ld_b1("%w3"), ds2), True)
    dh1 = vadd_s(ld_b1("%w3"), mm("b2", "%w2T", 96, 1))
    ds1r = ld_my_v(3)
    st_my_v(3, dh1, False)
    st_my_v(0, vmul_v(dh1, ds1r), True)
    t1 = mm("b1", "%w1T", 96, 0)
    st_my_v(1, vmul_v(vadd_v(ld_my_v(3), t1), ld_my_v(2)), True)
    dd = mm("b0", "%w0T", 96, 1)
    st_my_v(0, dd, True)

    emit_roba_v8_soa_sram(ir, ir.tid_x(), base_n, M_STR, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUF2, OFF_MOM)
    ir.end_kernel()
    ir_txt = _patch_roba_stg4(ir.finish(), M_STR, OFF_BUFA, OFF_BUF2, OFF_BUFB, OFF_CACHE, OFF_ISTD)
    ir_txt = ir_txt.replace("  %f4_bn = shl i32 %f4_bid, 4\n", "  %f4_bn = mul nuw nsw i32 %f4_bid, 12\n", 1)
    ir_txt = ir_txt.replace("  %f4_ok1 = icmp ult i32 %f4_tid, 192\n", "  %f4_ok1 = icmp ult i32 %f4_tid, 144\n", 1)
    old_la = "  %f4_la = lshr i32 %f4_m, 12\n  %f4_la12 = mul nuw nsw i32 %f4_la, 12\n  %f4_c4 = sub nuw nsw i32 %f4_tid, %f4_la12\n"
    new_la = (
        "  %f4_lar = lshr i32 %f4_m, 12\n  %f4_la12 = mul nuw nsw i32 %f4_lar, 12\n  %f4_c4 = sub nuw nsw i32 %f4_tid, %f4_la12\n"
        "  %f4_g1 = icmp uge i32 %f4_lar, 3\n  %f4_k1 = select i1 %f4_g1, i32 1, i32 0\n"
        "  %f4_g2 = icmp uge i32 %f4_lar, 6\n  %f4_k2 = select i1 %f4_g2, i32 1, i32 0\n"
        "  %f4_g3 = icmp uge i32 %f4_lar, 9\n  %f4_k3 = select i1 %f4_g3, i32 1, i32 0\n"
        "  %f4_k12 = add nuw nsw i32 %f4_k1, %f4_k2\n  %f4_k = add nuw nsw i32 %f4_k12, %f4_k3\n"
        "  %f4_la = add nuw nsw i32 %f4_lar, %f4_k\n"
    )
    ir_txt = ir_txt.replace(old_la, new_la, 1)
    return _patch_m12_drf0_trim(ir_txt), n_threads, smem_bytes


def _patch_flex_del_rf0_only(ir_txt: str) -> str:
    """Replace `rf0_go..rf0_s` with race-free Stage-1 `tid 352..383` normalization in `sup_m12_16_flex`."""
    M = 16
    OFF_MEAN, OFF_ISTD, OFF_MOM, OFF_BUFA = 296, 366, 512, 2240
    i_rf0 = ir_txt.index("rf0_go:\n")
    i_rf0_br = ir_txt.rindex("br i1 ", 0, i_rf0)
    i_rf0s = ir_txt.index("rf0_s:\n", i_rf0)
    i_after_rf0 = ir_txt.index("\n", ir_txt.index("syncthreads.lm()", i_rf0s)) + 1
    m_tid = re.search(r"icmp ult i32 (%[\w]+), 80", ir_txt[i_after_rf0:i_after_rf0 + 250])
    assert m_tid, "tid_rf not found"
    tid_rf = m_tid.group(1)
    ir_s1 = MtgpuIR("_rfs1")
    ir_s1.lines = []
    ir_s1._id = 83500
    ir_s1.emit(f"  br i1 {ir_s1.icmp('uge', tid_rf, '352')}, label %rf1_d60z, label %rf1_n60z\nrf1_d60z:")
    t32 = ir_s1.isub(tid_rf, "352")
    la32 = ir_s1.iand(t32, "15")
    col60 = ir_s1.sel(ir_s1.icmp("uge", t32, "16"), "61", "60", "i32")
    dv = ir_s1.ld_s(ir_s1.iadd(str(OFF_MOM), t32))
    nv = ir_s1.fmul(ir_s1.fsub(dv, ir_s1.ld_s(ir_s1.iadd(str(OFF_MEAN), col60))), ir_s1.ld_s(ir_s1.iadd(str(OFF_ISTD), col60)))
    ir_s1.st_s(ir_s1.iadd(str(OFF_BUFA), ir_s1.iadd(ir_s1.ishl(col60, "4"), la32)), nv)
    ir_s1.st_s(ir_s1.iadd(str(OFF_BUFA + 70 * M), t32), f32_lit(0.0))
    ir_s1.emit("  br label %rf1_n60z\nrf1_n60z:")
    return ir_txt[:i_rf0_br] + "\n".join(ir_s1.lines) + "\n" + ir_txt[i_after_rf0:]


def emit_sup_m12_16_flex_ir(
    fn_name: str,
    use_t4: bool = True,
    u72: int = 6,
    u96: int = 6,
    pf_w: int = 3,
    pf_x: int = 3,
    no_self: bool = True,
    branch_mlp: bool = True,
) -> tuple[str, int, int]:
    """1-Wave 168-CTA Hybrid `M=16 (bid < n_big)` + `M=12 (bid >= n_big)` Superkernel (`95r/0B/3b/SM`, `A08-M`)."""
    M_STR, n_threads = 16, 384
    stride_buf = 96 * M_STR
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE, OFF_CELL = 296, 366, 436, 496
    OFF_MOM, OFF_LT, OFF_ACT, OFF_CACHE, OFF_BUFA = 512, 1184, 1200, 1216, 2240
    OFF_BUFB, OFF_BUF2 = OFF_BUFA + stride_buf, OFF_BUFA + 2 * stride_buf
    smem_bytes = (OFF_BUFA + 4 * stride_buf) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    for d in (
        "declare float @llvm.fma.f32(float, float, float) #1",
        "declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1",
        "declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1",
        "declare <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float>, <4 x float>) #1",
        "declare <4 x float> @llvm.musa.mul.f.bst4.src1(float, <4 x float>) #1",
        "declare <4 x float> @llvm.musa.add.f.bst4.src01(<4 x float>, <4 x float>) #1",
        "declare <4 x float> @llvm.musa.add.f.bst4.src1(float, <4 x float>) #1",
        "declare <4 x float> @llvm.musa.exp2.f.bst4(<4 x float>) #1",
        "declare <4 x float> @llvm.musa.rcp.f.bst4(<4 x float>) #1",
    ):
        ir.decl(d)
    ir.begin_kernel(fn_name, list(_SUP_30_ARGS) + ["ptr addrspace(1) writeonly %act_edge"], maxntidx=n_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)

    gt2016 = ir.icmp("sgt", "%N", "2016")
    n_big = ir.sel(gt2016, ir.ilshr(ir.isub("%N", "2013"), "2"), "0", "i32")
    is_big = ir.icmp("ult", bid, n_big)
    base_big = ir.ishl(bid, "4")
    base_sm = ir.iadd(ir.ishl(n_big, "4"), ir.imul(ir.isub(bid, n_big), "12"))
    base_n = ir.sel(is_big, base_big, base_sm, "i32")

    _emit_const_setup(ir, tid, tid64, M_STR, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '172')}, label %z_dum, label %z_dume\nz_dum:")
    d_c = ir.ilshr(tid, "2")
    d_col = ir.ior(ir.ishl(ir.iand(tid, "3"), "2"), "3")
    ir.st_s(ir.iadd(str(OFF_MOM), ir.iadd(ir.ishl(d_c, "4"), d_col)), zero)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '8')}, label %zc_go, label %z_dume\nzc_go:")
    zc_r = ir.ilshr(tid, "2")
    zc_d = ir.ior(ir.ishl(ir.iand(tid, "3"), "2"), "3")
    zc_o = ir.iadd(ir.ishl(zc_r, "4"), zc_d)
    ir.st_s(ir.iadd(str(OFF_CACHE), zc_o), f32_lit(2.0))
    ir.st_s(ir.iadd(str(OFF_MOM), zc_o), f32_lit(0.5))
    ir.emit("  br label %z_dume\nz_dume:")
    cap64 = ir.sext64("%CAP")
    nb_m1 = ir.isub("%N_BINS", "1")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %p1_lc, label %p1_lce\np1_lc:")
    ir.st_s(ir.iadd(str(OFF_CELL), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %p1_lce\np1_lce:")
    ir.syncthreads()
    cf = lambda k: ir.ld_s_const(OFF_CELL + k)

    def ld_g4v(ptr, off64):
        gp, v = ir.tmp("gv"), ir.tmp("vv")
        ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {off64}")
        ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {gp}, align 16")
        return v

    def ld_s4v(off32):
        sp, v = ir.tmp("sv"), ir.tmp("svv")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off32}")
        ir.emit(f"  {v} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
        return v

    def horner4_bst4(sb64, pb32, grp: int, t_val: str, chi_val: str) -> list[str]:
        go = grp * 16
        c0 = ld_g4v("%sp_packed", sb64 if go == 0 else ir.iadd(sb64, str(go), "i64"))
        c1 = ld_g4v("%sp_packed", ir.iadd(sb64, str(go + 4), "i64"))
        c2 = ld_g4v("%sp_packed", ir.iadd(sb64, str(go + 8), "i64"))
        c3 = ld_g4v("%sp_packed", ir.iadd(sb64, str(go + 12), "i64"))
        h1, h2, gt = ir.tmp("h1"), ir.tmp("h2"), ir.tmp("gt")
        ir.emit(f"  {h1} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {t_val}, <4 x float> {c3}, <4 x float> {c2})")
        ir.emit(f"  {h2} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {t_val}, <4 x float> {h1}, <4 x float> {c1})")
        ir.emit(f"  {gt} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {t_val}, <4 x float> {h2}, <4 x float> {c0})")
        po = grp * 8
        scv = ld_s4v(pb32 if po == 0 else ir.iadd(pb32, str(po)))
        shv = ld_s4v(ir.iadd(pb32, str(po + 4)))
        shc, pv = ir.tmp("shc"), ir.tmp("pv")
        ir.emit(f"  {shc} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {chi_val}, <4 x float> {shv})")
        ir.emit(f"  {pv} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {gt}, <4 x float> {scv}, <4 x float> {shc})")
        return _extract4_v7(ir, pv)

    lo_lim = ir.sel(is_big, "256", "192", "i32")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, lo_lim)}, label %p1_lo, label %p1_hi\np1_lo:")
    la_lo = ir.ilshr(tid, "4")
    ln_lo = ir.iand(tid, "15")
    col_lo = ir.sel(is_big, la_lo, _la12_to_col16(ir, la_lo), "i32")
    at_lo = ir.iadd(base_n, la_lo)
    ok_lo = ir.icmp("slt", at_lo, "%N")
    sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64"))
    cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
    rb_lo = ir.imul(sa64_lo, cap64, "i64")
    tiK_lo = ir.imul(ir.bitcast(ti_f, "float", "i32"), "%K")
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %st_lt, label %st_lte\nst_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), col_lo), ti_f)
    ir.emit("  br label %st_lte\nst_lte:")
    ir.emit("  br label %lo_hdr\nlo_hdr:")
    kp, kn = ir.tmp("kl"), ir.tmp("kln")
    ir.emit(f"  {kp} = phi i32 [ {ln_lo}, %st_lte ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"al{c}") for c in range(22)]
    an = [ir.tmp(f"aln{c}") for c in range(22)]
    for c in range(22):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lte ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux, uy, uz = ir.fmul(dx, inv_r), ir.fmul(dy, inv_r), ir.fmul(dz, inv_r)
    tj = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("px")
    ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kh_v = ir.tmp("kh")
    ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    cond_cp = kh_v if no_self else ir.ior(ir.icmp("eq", j, at_lo), kh_v, "i1")
    ir.emit(f"  br i1 {cond_cp}, label %lo_cp, label %lo_cpe\nlo_cp:")
    pa, sl = ir.tmp("pac"), ir.tmp("asl")
    ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), col_lo)}")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
    e_idx = ir.iadd(rb_lo, ir.sext64(sl), "i64")
    ir.st_g("%act_aos", e_idx, ir.ior(j, ir.ishl(tj, "23"), "i32"), "i32", 4)
    _st_g4(ir, "%act_edge", ir.ishl(e_idx, "2", "i64"), ux, uy, uz, r)
    ir.emit("  br label %lo_cpe\nlo_cpe:")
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
    pb = ir.imul(ir.iadd(tiK_lo, tj), "16")
    sb = ir.imul(ir.sext64(k_bin), "32", "i64")
    ul = [ir.fadd(ap[0], chi2), ir.fma(chi2, chi2, ap[1])] + [None] * 20
    if use_t4:
        p03 = horner4_bst4(sb, pb, 0, t, chi)
        for c in range(4):
            pc = ir.fmul(p03[c], chi)
            ul[2 + c] = ir.fadd(ap[2 + c], p03[c])
            ul[10 + c] = ir.fma(ux, pc, ap[10 + c])
            ul[14 + c] = ir.fma(uy, pc, ap[14 + c])
            ul[18 + c] = ir.fma(uz, pc, ap[18 + c])
        p47 = horner4_bst4(sb, pb, 1, t, chi)
        for c in range(4):
            ul[6 + c] = ir.fadd(ap[6 + c], p47[c])
    else:
        for c in range(4):
            c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb if c == 0 else ir.iadd(sb, str(c * 4), "i64"))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
            sc, sh = _ld_s2(ir, pb if c == 0 else ir.iadd(pb, str(c * 2)))
            phi_c = ir.fma(gt, sc, ir.fmul(sh, chi))
            pc = ir.fmul(phi_c, chi)
            ul[2 + c] = ir.fadd(ap[2 + c], phi_c)
            ul[10 + c] = ir.fma(ux, pc, ap[10 + c])
            ul[14 + c] = ir.fma(uy, pc, ap[14 + c])
            ul[18 + c] = ir.fma(uz, pc, ap[18 + c])
        for c in range(4, 8):
            c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", ir.iadd(sb, str(c * 4), "i64"))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
            sc, sh = _ld_s2(ir, ir.iadd(pb, str(c * 2)))
            ul[2 + c] = ir.fadd(ap[2 + c], ir.fma(gt, sc, ir.fmul(sh, chi)))
    ir.emit("  br label %lo_mrg\nlo_mrg:")
    for c in range(22):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {ul[c]}, %lo_cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 16\n  br label %lo_hdr\nlo_done:")
    r_lo = [_shfl_sum_n(ir, ap[c], 16) for c in range(22)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
    for c in (0, 1):
        dv = ir.fsqrt(ir.fadd(r_lo[c], f32_lit(0.25)))
        ir.st_s(ir.iadd(str(OFF_CACHE + c * M_STR), col_lo), ir.fdiv(f32_lit(1.0), dv))
        ir.st_s(ir.iadd(str(OFF_MOM + c * M_STR), col_lo), dv)
    for c in range(2, 22):
        ir.st_s(ir.iadd(str(OFF_MOM + c * M_STR), col_lo), r_lo[c])
    ir.emit(f"  br i1 {ok_lo}, label %lo_ac, label %p1_sy\nlo_ac:")
    ir.st_g("%act_cnt", sa64_lo, ir.ld_s(ir.iadd(str(OFF_ACT), col_lo), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_hi:")

    t_hi = ir.isub(tid, lo_lim)
    la_hi = ir.sel(is_big, ir.ilshr(t_hi, "3"), ir.ilshr(t_hi, "4"), "i32")
    ln_hi = ir.sel(is_big, ir.iand(t_hi, "7"), ir.iand(t_hi, "15"), "i32")
    step_hi = ir.sel(is_big, "8", "16", "i32")
    col_hi = ir.sel(is_big, la_hi, _la12_to_col16(ir, la_hi), "i32")
    at_hi = ir.iadd(base_n, la_hi)
    ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64")
    tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    ir.emit("  br label %hi_hdr\nhi_hdr:")
    kh, khn = ir.tmp("kh"), ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {ln_hi}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"ah{c}") for c in range(20)]
    ahn = [ir.tmp(f"ahn{c}") for c in range(20)]
    for c in range(20):
        ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4)
    jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, cf(6), ir.fma(syfh, cf(3), ir.fma(sxfh, cf(0), xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, cf(7), ir.fma(syfh, cf(4), ir.fma(sxfh, cf(1), yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, cf(8), ir.fma(syfh, cf(5), ir.fma(sxfh, cf(2), zjh))), zh)
    r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg\nhi_b:")
    rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14)))
    inv_rh = ir.frcp(rh)
    uxh, uyh, uzh = ir.fmul(dxh, inv_rh), ir.fmul(dyh, inv_rh), ir.fmul(dzh, inv_rh)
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
    pbh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16")
    sbh = ir.imul(ir.sext64(k_bh), "32", "i64")
    b2h = [
        ir.fmul(s3l, ir.fmul(uxh, uyh)), ir.fmul(s3l, ir.fmul(uyh, uzh)),
        ir.fma(f32_lit(1.5), ir.fmul(uzh, uzh), f32_lit(-0.5)),
        ir.fmul(s3l, ir.fmul(uxh, uzh)),
        ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
    ]
    uh = [None] * 20
    if use_t4:
        p03h = horner4_bst4(sbh, pbh, 0, th, chih)
        pcs = [ir.fmul(p03h[c], chih) for c in range(4)]
    else:
        pcs = []
        for c in range(4):
            c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sbh if c == 0 else ir.iadd(sbh, str(c * 4), "i64"))
            gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
            sc, sh = _ld_s2(ir, pbh if c == 0 else ir.iadd(pbh, str(c * 2)))
            pcs.append(ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h)))
    for c in range(4):
        for m_i in range(5):
            uh[m_i * 4 + c] = ir.fma(b2h[m_i], pcs[c], ah[m_i * 4 + c])
    ir.emit("  br label %hi_mrg\nhi_mrg:")
    for c in range(20):
        ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, {step_hi}\n  br label %hi_hdr\nhi_done:")
    r_hi8 = [_shfl_sum_n(ir, ah[c], 8) for c in range(20)]
    ir.emit(f"  br i1 {is_big}, label %hi_red_m, label %hi_sh16\nhi_sh16:")
    r_hi16 = [ir.fadd(r_hi8[c], ir.shfl_xor_f32(r_hi8[c], "8")) for c in range(20)]
    ir.emit("  br label %hi_red_m\nhi_red_m:")
    r_hi = []
    for c in range(20):
        v = ir.tmp(f"rhf{c}")
        ir.emit(f"  {v} = phi float [ {r_hi8[c]}, %hi_done ], [ {r_hi16[c]}, %hi_sh16 ]")
        r_hi.append(v)
    ir.emit(f"  br i1 {ir.icmp('eq', ln_hi, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
    for c in range(20):
        ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * M_STR), col_hi), r_hi[c])
    ir.emit("  br label %p1_sy\np1_sy:")
    ir.syncthreads()

    emit_rof_v8_soa_sram(ir, ir.tid_x(), M_STR, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "3")
        ks = ir.iand(ir.ilshr(t, "2"), "3")
        cg = ir.ilshr(t, "4")
        return t, mg, ks, cg, ir.ishl(mg, "2"), ir.iadd(ir.ishl(cg, "2"), ks)

    def pack4(vals):
        v = "undef"
        for i in range(4):
            nv = ir.tmp("vpk")
            ir.emit(f"  {nv} = insertelement <4 x float> {v}, float {vals[i]}, i32 {i}")
            v = nv
        return v

    def st_my_v(buf: int, vec: str, sync: bool = True):
        _, _, _, _, m0, c_out = _idx()
        p = ir.tmp("vsm")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, '4'), m0))}")
        ir.emit(f"  store <4 x float> {vec}, ptr addrspace(3) {p}, align 16")
        if sync:
            ir.syncthreads()

    def ld_my_v(buf: int):
        _, _, _, _, m0, c_out = _idx()
        p, v = ir.tmp("vlmp"), ir.tmp("vlm")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_BUFA + buf * stride_buf), ir.iadd(ir.ishl(c_out, '4'), m0))}")
        ir.emit(f"  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
        return v

    def ld_b1(ptr: str):
        _, _, _, _, _, c_out = _idx()
        return ir.ld_g(ptr, ir.zext64(c_out))

    def vec_silu_dsilu(z_v: str):
        arg, ex, p1, sig, sv = ir.tmp("va"), ir.tmp("ve"), ir.tmp("vp1"), ir.tmp("vsig"), ir.tmp("vsv")
        nsig, om, inn, ds = ir.tmp("vns"), ir.tmp("vom"), ir.tmp("vin"), ir.tmp("vds")
        one_v = f"<4 x float> <float {f32_lit(1.0)}, float {f32_lit(1.0)}, float {f32_lit(1.0)}, float {f32_lit(1.0)}>"
        ir.emit(f"  {arg} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {f32_lit(-1.4426950408889634)}, <4 x float> {z_v})")
        ir.emit(f"  {ex} = call <4 x float> @llvm.musa.exp2.f.bst4(<4 x float> {arg})")
        ir.emit(f"  {p1} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {f32_lit(1.0)}, <4 x float> {ex})")
        ir.emit(f"  {sig} = call <4 x float> @llvm.musa.rcp.f.bst4(<4 x float> {p1})")
        ir.emit(f"  {sv} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {z_v}, <4 x float> {sig})")
        ir.emit(f"  {nsig} = fneg <4 x float> {sig}")
        ir.emit(f"  {om} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {f32_lit(1.0)}, <4 x float> {nsig})")
        ir.emit(f"  {inn} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {z_v}, <4 x float> {om}, {one_v})")
        ir.emit(f"  {ds} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {sig}, <4 x float> {inn})")
        return sv, ds

    def mm(tag: str, w_arg: str, K: int, src_buf: int):
        t, mg, ks, cg, m0, _ = _idx()
        w_id = ir.ilshr(t, "5")
        csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        sb_m = OFF_BUFA + src_buf * stride_buf
        chunk = K // 4
        u_eff = u72 if K == 72 else u96
        n_iters = chunk // u_eff
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")
        xoff0 = ir.iadd(str(sb_m), ir.iadd(ir.ishl(ks, "4"), m0))

        def emit_loop(sub: str, R_loc: int, done_lbl: str):
            ir.emit(f"  br label %{sub}_lp\n{sub}_lp:")
            itp, itn = f"%{sub}_it", f"%{sub}_itn"
            wpp, wpn = f"%{sub}_wp", f"%{sub}_wpn"
            xop, xon = f"%{sub}_xo", f"%{sub}_xon"
            ap_m = [f"%{sub}_p{r}" for r in range(R_loc)]
            an_m = [f"%{sub}_n{r}" for r in range(R_loc)]
            ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{sub}_pre ], [ {itn}, %{sub}_lp ]")
            ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{sub}_pre ], [ {wpn}, %{sub}_lp ]")
            ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{sub}_pre ], [ {xon}, %{sub}_lp ]")
            for r in range(R_loc):
                ir.emit(f"  {ap_m[r]} = phi <4 x float> [ zeroinitializer, %{sub}_pre ], [ {an_m[r]}, %{sub}_lp ]")

            def ld_wv(u_i: int):
                p = wpp if u_i == 0 else ir.tmp("wpg")
                if u_i > 0:
                    ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 32}")
                v = ir.tmp("wpv")
                ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
                return v

            def ld_xv(u_i: int):
                return _ld_s4(ir, xop if u_i == 0 else ir.iadd(xop, str(u_i * 64)))[:R_loc]

            cur = list(ap_m)
            wbuf = {k: ld_wv(k) for k in range(min(pf_w, u_eff))}
            xbuf = {k: ld_xv(k) for k in range(min(pf_x, u_eff))}
            for u in range(u_eff):
                if u + pf_w < u_eff:
                    wbuf[u + pf_w] = ld_wv(u + pf_w)
                if pf_x > 0:
                    if u + pf_x < u_eff:
                        xbuf[u + pf_x] = ld_xv(u + pf_x)
                    xs = xbuf[u]
                else:
                    xs = ld_xv(u)
                nxt = []
                for r in range(R_loc):
                    ov = an_m[r] if u == u_eff - 1 else ir.tmp("av")
                    ir.emit(f"  {ov} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {xs[r]}, <4 x float> {wbuf[u]}, <4 x float> {cur[r]})")
                    nxt.append(ov)
                cur = nxt
            ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 32}")
            ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 64}\n  {itn} = add nsw i32 {itp}, -1")
            ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{sub}_lp, label %{done_lbl}")
            return an_m

        if branch_mlp:
            ir.emit(f"  br i1 {is_big}, label %{tag}_b_pre, label %{tag}_s_pre\n{tag}_b_pre:")
            an_b = emit_loop(f"{tag}_b", 4, f"{tag}_rs")
            ir.emit(f"{tag}_s_pre:")
            an_s = emit_loop(f"{tag}_s", 3, f"{tag}_rs")
            ir.emit(f"{tag}_rs:")
            an_m = []
            for r in range(4):
                v = ir.tmp(f"{tag}_m{r}")
                s_val = an_s[r] if r < 3 else "zeroinitializer"
                ir.emit(f"  {v} = phi <4 x float> [ {an_b[r]}, %{tag}_b_lp ], [ {s_val}, %{tag}_s_lp ]")
                an_m.append(v)
        else:
            ir.emit(f"  br label %{tag}_pre\n{tag}_pre:")
            an_m = emit_loop(tag, 4, f"{tag}_rs")
            ir.emit(f"{tag}_rs:")

        t2 = ir.tid_x()
        b0 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "2"), "1"), "0")
        b1 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "3"), "1"), "0")
        out_r = []
        for r in range(4):
            e = _extract4_v7(ir, an_m[r])
            p0 = ir.fadd(ir.sel(b0, e[1], e[0]), ir.shfl_xor_f32(ir.sel(b0, e[0], e[1]), "4"))
            p2 = ir.fadd(ir.sel(b0, e[3], e[2]), ir.shfl_xor_f32(ir.sel(b0, e[2], e[3]), "4"))
            out_r.append(ir.fadd(ir.sel(b1, p2, p0), ir.shfl_xor_f32(ir.sel(b1, p0, p2), "8")))
        return pack4(out_r)

    def vadd_s(s, v):
        rv = ir.tmp("vas")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {s}, <4 x float> {v})")
        return rv

    def vadd_v(a, b):
        rv = ir.tmp("vav")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.add.f.bst4.src01(<4 x float> {a}, <4 x float> {b})")
        return rv

    def vmul_s(s, v):
        rv = ir.tmp("vms")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {s}, <4 x float> {v})")
        return rv

    def vmul_v(a, b):
        rv = ir.tmp("vmv")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {a}, <4 x float> {b})")
        return rv

    z0 = vadd_s(ld_b1("%b0"), mm("l0", "%w0", 72, 0))
    h0, ds0 = vec_silu_dsilu(z0)
    st_my_v(1, h0, False)
    st_my_v(2, ds0, True)
    z1 = vadd_s(ld_b1("%b1"), mm("l1", "%w1", 96, 1))
    s1, ds1 = vec_silu_dsilu(z1)
    st_my_v(0, vadd_v(ld_my_v(1), s1), False)
    st_my_v(3, ds1, True)
    z2 = vadd_s(ld_b1("%b2"), mm("l2", "%w2", 96, 0))
    _, ds2 = vec_silu_dsilu(z2)
    st_my_v(1, vmul_s(ld_b1("%w3"), ds2), True)
    dh1 = vadd_s(ld_b1("%w3"), mm("b2", "%w2T", 96, 1))
    ds1r = ld_my_v(3)
    st_my_v(3, dh1, False)
    st_my_v(0, vmul_v(dh1, ds1r), True)
    t1 = mm("b1", "%w1T", 96, 0)
    st_my_v(1, vmul_v(vadd_v(ld_my_v(3), t1), ld_my_v(2)), True)
    dd = mm("b0", "%w0T", 96, 1)
    st_my_v(0, dd, True)

    emit_roba_v8_soa_sram(ir, ir.tid_x(), base_n, M_STR, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUF2, OFF_MOM)
    ir.end_kernel()
    ir_txt = _patch_roba_stg4(ir.finish(), M_STR, OFF_BUFA, OFF_BUF2, OFF_BUFB, OFF_CACHE, OFF_ISTD)
    old_bn = "  %f4_bn = shl i32 %f4_bid, 4\n"
    new_bn = (
        "  %f4_gt = icmp sgt i32 %N, 2016\n"
        "  %f4_n2 = sub i32 %N, 2013\n"
        "  %f4_nr = lshr i32 %f4_n2, 2\n"
        "  %f4_nb = select i1 %f4_gt, i32 %f4_nr, i32 0\n"
        "  %f4_isb = icmp ult i32 %f4_bid, %f4_nb\n"
        "  %f4_b16 = shl i32 %f4_bid, 4\n"
        "  %f4_nb16 = shl i32 %f4_nb, 4\n"
        "  %f4_d = sub i32 %f4_bid, %f4_nb\n"
        "  %f4_d12 = mul i32 %f4_d, 12\n"
        "  %f4_b12 = add i32 %f4_nb16, %f4_d12\n"
        "  %f4_bn = select i1 %f4_isb, i32 %f4_b16, i32 %f4_b12\n"
    )
    assert old_bn in ir_txt
    ir_txt = ir_txt.replace(old_bn, new_bn, 1)
    old_ok1 = "  %f4_ok1 = icmp ult i32 %f4_tid, 192\n"
    new_ok1 = "  %f4_lim = select i1 %f4_isb, i32 192, i32 144\n  %f4_ok1 = icmp ult i32 %f4_tid, %f4_lim\n"
    assert old_ok1 in ir_txt
    ir_txt = ir_txt.replace(old_ok1, new_ok1, 1)
    old_la = "  %f4_la = lshr i32 %f4_m, 12\n  %f4_la12 = mul nuw nsw i32 %f4_la, 12\n  %f4_c4 = sub nuw nsw i32 %f4_tid, %f4_la12\n"
    new_la = (
        "  %f4_lar = lshr i32 %f4_m, 12\n  %f4_la12 = mul nuw nsw i32 %f4_lar, 12\n  %f4_c4 = sub nuw nsw i32 %f4_tid, %f4_la12\n"
        "  %f4_g1 = icmp uge i32 %f4_lar, 3\n  %f4_k1 = select i1 %f4_g1, i32 1, i32 0\n"
        "  %f4_g2 = icmp uge i32 %f4_lar, 6\n  %f4_k2 = select i1 %f4_g2, i32 1, i32 0\n"
        "  %f4_g3 = icmp uge i32 %f4_lar, 9\n  %f4_k3 = select i1 %f4_g3, i32 1, i32 0\n"
        "  %f4_k12 = add nuw nsw i32 %f4_k1, %f4_k2\n  %f4_k = add nuw nsw i32 %f4_k12, %f4_k3\n"
        "  %f4_ke = select i1 %f4_isb, i32 0, i32 %f4_k\n"
        "  %f4_la = add nuw nsw i32 %f4_lar, %f4_ke\n"
    )
    assert old_la in ir_txt
    ir_txt = ir_txt.replace(old_la, new_la, 1)
    ir_txt = patch_sup_trim_roba_g4(ir_txt, 16, 2240, 3776, 1216, 366)
    ir_txt = _patch_flex_del_rf0_only(ir_txt)
    return ir_txt, n_threads, smem_bytes


def emit_integ_coop_v10_zcc_ir(fn_name: str, block_n: int) -> tuple[str, int, int]:
    """`integ_coop_v10` (`clear_reb_pb=True`) that pre-zeroes `cell_cnt[0..n_cells-1]` at entry when `*rebuild != 0`."""
    ir_txt, nth, sm = emit_integ_coop_v10_ir(fn_name, block_n=block_n, do_skin_check=False, clear_reb_pb=True)
    ir_txt = ir_txt.replace(
        "i32 %w0_end, i32 %w1_end, i32 %N)",
        "i32 %w0_end, i32 %w1_end, i32 %N, ptr addrspace(1) writeonly %cell_cnt, i32 %n_cells)",
        1,
    )
    marker = "p1_go:\n"
    idx = ir_txt.index(marker) + len(marker)
    zcc_ir = f"""  %_z_r0 = load i32, ptr addrspace(1) %rebuild, align 4
  %_z_nz = icmp ne i32 %_z_r0, 0
  br i1 %_z_nz, label %_z_pre, label %_z_dn
_z_pre:
  %_z_tid = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()
  %_z_bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()
  %_z_i0 = add nuw nsw i32 %_z_tid, 0
  %_z_bm = mul nuw nsw i32 %_z_bid, {block_n}
  %_z_g0 = add nuw nsw i32 %_z_bm, %_z_i0
  %_z_str = mul nuw nsw i32 %n_blks, {block_n}
  br label %_z_lp
_z_lp:
  %_z_i = phi i32 [ %_z_g0, %_z_pre ], [ %_z_in, %_z_b ]
  %_z_lt = icmp slt i32 %_z_i, %n_cells
  br i1 %_z_lt, label %_z_b, label %_z_dn
_z_b:
  %_z_i64 = sext i32 %_z_i to i64
  %_z_p = getelementptr i32, ptr addrspace(1) %cell_cnt, i64 %_z_i64
  store i32 0, ptr addrspace(1) %_z_p, align 4
  %_z_in = add nuw nsw i32 %_z_i, %_z_str
  br label %_z_lp
_z_dn:
"""
    return ir_txt[:idx] + zcc_ir + ir_txt[idx:], nth, sm


def emit_cond_wrap_bin_fast_ir(
    fn_name: str = "cond_wrap_bin_f32",
    block_n: int = 256,
    grid_stride: bool = False,
) -> tuple[str, int, int]:
    """256t direct FP64 wrap + cell-bin kernel for fast NVT (skips unused `px64/py64/pz64` writes; 65r/0B/7b)."""
    ir = MtgpuIR(fn_name)
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %reb",
            "ptr addrspace(1) %pos",
            "ptr addrspace(1) %img_box",
            "ptr addrspace(1) writeonly %pos_ref",
            "ptr addrspace(1) writeonly %px64",
            "ptr addrspace(1) writeonly %py64",
            "ptr addrspace(1) writeonly %pz64",
            "ptr addrspace(1) writeonly %pos_f4",
            "ptr addrspace(1) readonly %ltype",
            "ptr addrspace(1) readonly %cell",
            "ptr addrspace(1) readonly %inv_cell",
            "ptr addrspace(1) readonly %center",
            "ptr addrspace(1) writeonly %atom_cell",
            "ptr addrspace(1) %cell_cnt",
            "ptr addrspace(1) writeonly %cell_atoms",
            "ptr addrspace(1) writeonly %ovf",
            "i32 %N", "i32 %NX", "i32 %NY", "i32 %NZ", "i32 %MPC", "i32 %force",
        ],
        maxntidx=block_n,
    )
    _emit_cond_guard(ir, "%reb", "%force", "work", "done")
    ir.emit("work:")
    ic = [ir.ld_g("%inv_cell", str(k), "double", 8) for k in range(9)]
    c = [ir.ld_g("%cell", str(k), "double", 8) for k in range(9)]
    cx = ir.ld_g("%center", "0", "double", 8)
    cy = ir.ld_g("%center", "1", "double", 8)
    cz = ir.ld_g("%center", "2", "double", 8)
    a0 = ir.iadd(ir.imul(ir.ctaid_x(), str(block_n)), ir.tid_x())
    if grid_stride:
        stride = str(56 * block_n)
        ir.emit("  br label %lp\nlp:")
        atom, atom_n = ir.tmp("at"), ir.tmp("atn")
        ir.emit(f"  {atom} = phi i32 [ {a0}, %work ], [ {atom_n}, %lp_e ]")
        ir.emit(f"  br i1 {ir.icmp('slt', atom, '%N')}, label %go, label %done\ngo:")
    else:
        atom = a0
        ir.emit(f"  br i1 {ir.icmp('slt', atom, '%N')}, label %go, label %done\ngo:")
    a64 = ir.sext64(atom)
    a3 = ir.imul(a64, "3", "i64")
    a3_1 = ir.iadd(a3, "1", "i64")
    a3_2 = ir.iadd(a3, "2", "i64")
    x = ir.ld_g("%pos", a3, "double", 8)
    y = ir.ld_g("%pos", a3_1, "double", 8)
    z = ir.ld_g("%pos", a3_2, "double", 8)
    fx = ir.dfma(z, ic[6], ir.dfma(y, ic[3], ir.dmul(x, ic[0])))
    fy = ir.dfma(z, ic[7], ir.dfma(y, ic[4], ir.dmul(x, ic[1])))
    fz = ir.dfma(z, ic[8], ir.dfma(y, ic[5], ir.dmul(x, ic[2])))
    ix = _floor_f64_to_i32(ir, fx)
    iy = _floor_f64_to_i32(ir, fy)
    iz = _floor_f64_to_i32(ir, fz)
    wfx = ir.dsub(fx, ir.sitofp64(ix))
    wfy = ir.dsub(fy, ir.sitofp64(iy))
    wfz = ir.dsub(fz, ir.sitofp64(iz))
    wx = ir.dfma(wfz, c[6], ir.dfma(wfy, c[3], ir.dmul(wfx, c[0])))
    wy = ir.dfma(wfz, c[7], ir.dfma(wfy, c[4], ir.dmul(wfx, c[1])))
    wz = ir.dfma(wfz, c[8], ir.dfma(wfy, c[5], ir.dmul(wfx, c[2])))
    ir.st_g("%pos", a3, wx, "double", 8)
    ir.st_g("%pos", a3_1, wy, "double", 8)
    ir.st_g("%pos", a3_2, wz, "double", 8)
    ir.st_g("%img_box", a3, ir.iadd(ir.ld_g("%img_box", a3, "i32", 4), ix), "i32", 4)
    ir.st_g("%img_box", a3_1, ir.iadd(ir.ld_g("%img_box", a3_1, "i32", 4), iy), "i32", 4)
    ir.st_g("%img_box", a3_2, ir.iadd(ir.ld_g("%img_box", a3_2, "i32", 4), iz), "i32", 4)
    ir.st_g("%pos_ref", a3, wx, "double", 8)
    ir.st_g("%pos_ref", a3_1, wy, "double", 8)
    ir.st_g("%pos_ref", a3_2, wz, "double", 8)
    lt_f = ir.bitcast(ir.ld_g("%ltype", a64, "i32", 4), "i32", "float")
    ir.st_g4("%pos_f4", ir.ishl(a64, "2", "i64"), ir.fptrunc(ir.dsub(wx, cx)), ir.fptrunc(ir.dsub(wy, cy)), ir.fptrunc(ir.dsub(wz, cz)), lt_f)

    def clamp_b(wf, n_dim):
        b = _floor_f64_to_i32(ir, ir.dmul(wf, ir.sitofp64(n_dim)))
        b = ir.sel(ir.icmp("slt", b, "0"), "0", b, "i32")
        return ir.sel(ir.icmp("sge", b, n_dim), ir.isub(n_dim, "1"), b, "i32")

    bx = clamp_b(wfx, "%NX")
    by = clamp_b(wfy, "%NY")
    bz = clamp_b(wfz, "%NZ")
    ir.st_g("%atom_cell", a3, bx, "i32", 4)
    ir.st_g("%atom_cell", a3_1, by, "i32", 4)
    ir.st_g("%atom_cell", a3_2, bz, "i32", 4)
    cid = ir.iadd(ir.imul(ir.iadd(ir.imul(bz, "%NY"), by), "%NX"), bx)
    p_cc = ir.tmp("pcc")
    slot = ir.tmp("slot")
    ir.emit(f"  {p_cc} = getelementptr i32, ptr addrspace(1) %cell_cnt, i64 {ir.sext64(cid)}")
    ir.emit(f"  {slot} = atomicrmw add ptr addrspace(1) {p_cc}, i32 1 monotonic")
    next_lbl = "lp_e" if grid_stride else "done"
    ir.emit(f"  br i1 {ir.icmp('slt', slot, '%MPC')}, label %st_ca, label %st_ovf\nst_ca:")
    ir.st_g("%cell_atoms", ir.iadd(ir.imul(ir.sext64(cid), ir.sext64("%MPC"), "i64"), ir.sext64(slot), "i64"), atom, "i32", 4)
    ir.emit(f"  br label %{next_lbl}\nst_ovf:")
    ir.st_g("%ovf", "0", "1", "i32", 4)
    ir.emit(f"  br label %{next_lbl}")
    if grid_stride:
        ir.emit(f"lp_e:\n  {atom_n} = add nuw nsw i32 {atom}, {stride}\n  br label %lp")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, 0


def emit_cond_nbr_cc2_s4_ir(
    fn_name: str = "cond_nbr_cc2_4",
    block_n: int = 128,
    lanes_j: int = 4,
    max_mpc: int = 192,
) -> tuple[str, int, int]:
    """`cond_nbr_cc2_4` upgraded with 128-bit AoS `st_s4`/`ld_s4` SMEM `[jx+shx, jy+shy, jz+shz, j|sh_bits]` (49r/0B/19b)."""
    apb = block_n // lanes_j
    sh_lj = {2: "1", 4: "2", 8: "3"}[lanes_j]
    OFF_C32 = max_mpc * 4
    OFF_SCNT = OFF_C32 + 16
    smem_bytes = (OFF_SCNT + apb) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %reb", "ptr addrspace(1) readonly %pos_f4",
        "ptr addrspace(1) readonly %cell32", "ptr addrspace(1) readonly %cell_cnt",
        "ptr addrspace(1) readonly %cell_atoms", "ptr addrspace(1) writeonly %nbr",
        "ptr addrspace(1) writeonly %nbr_cnt", "ptr addrspace(1) writeonly %ovf",
        "float %r2_cut", "i32 %N", "i32 %CAP", "i32 %NX", "i32 %NY", "i32 %NZ", "i32 %MPC", "i32 %force",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_n)
    ir.emit(f"  br i1 {ir.icmp('ne', '%force', '0')}, label %work, label %chk_r\nchk_r:")
    ir.emit(f"  br i1 {ir.icmp('ne', ir.ld_g('%reb', '0', 'i32', 4), '0')}, label %work, label %done\nwork:")
    tid = ir.tid_x()
    cid = ir.ctaid_x()
    n_cells = ir.imul(ir.imul("%NX", "%NY"), "%NZ")
    ir.emit(f"  br i1 {ir.icmp('slt', cid, n_cells)}, label %c_ok, label %done\nc_ok:")
    cnt_c_raw = ir.ld_g("%cell_cnt", ir.sext64(cid), "i32", 4)
    mpc_eff = ir.sel(ir.icmp("slt", "%MPC", str(max_mpc)), "%MPC", str(max_mpc), "i32")
    cnt_c = ir.sel(ir.icmp("sle", cnt_c_raw, mpc_eff), cnt_c_raw, mpc_eff, "i32")
    ir.emit(f"  br i1 {ir.icmp('sgt', cnt_c_raw, str(max_mpc))}, label %c_ovf, label %c_chk0\nc_ovf:")
    ir.st_g("%ovf", "0", "1", "i32", 4)
    ir.emit("  br label %done\nc_chk0:")
    ir.emit(f"  br i1 {ir.icmp('sgt', cnt_c, '0')}, label %c_go, label %done\nc_go:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc32, label %lc32e\nlc32:")
    ir.st_s(ir.iadd(str(OFF_C32), tid), ir.ld_g("%cell32", ir.zext64(tid)))
    ir.emit("  br label %lc32e\nlc32e:")
    ir.syncthreads()
    c32 = [ir.ld_s_const(OFF_C32 + k) for k in range(9)]
    nxy = ir.imul("%NX", "%NY")
    bz, rem, by, bx = ir.tmp("bz"), ir.tmp("rem"), ir.tmp("by"), ir.tmp("bx")
    ir.emit(f"  {bz} = udiv i32 {cid}, {nxy}\n  {rem} = urem i32 {cid}, {nxy}\n  {by} = udiv i32 {rem}, %NX\n  {bx} = urem i32 {rem}, %NX")
    mpc64 = ir.sext64("%MPC")
    cap64 = ir.sext64("%CAP")
    my_ca_base = ir.imul(ir.sext64(cid), mpc64, "i64")
    la = ir.ilshr(tid, sh_lj)
    ln = ir.iand(tid, str(lanes_j - 1))
    p_sc = ir.tmp("psc")
    ir.emit(f"  {p_sc} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_SCNT), la)}")

    ir.emit("  br label %ib_lp\nib_lp:")
    ib0, ib0_n = ir.tmp("ib0"), ir.tmp("ib0n")
    ir.emit(f"  {ib0} = phi i32 [ 0, %lc32e ], [ {ib0_n}, %ib_end ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ib0, cnt_c)}, label %ib_go, label %done\nib_go:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(apb))}, label %zc, label %zce\nzc:")
    ir.st_s(ir.iadd(str(OFF_SCNT), tid), "0", "i32", 4)
    ir.emit("  br label %zce\nzce:")
    ir.syncthreads()

    ia = ir.iadd(ib0, la)
    act_i = ir.icmp("slt", ia, cnt_c)
    ia_safe = ir.sel(act_i, ia, "0", "i32")
    atom_i = ir.ld_g("%cell_atoms", ir.iadd(my_ca_base, ir.sext64(ia_safe), "i64"), "i32", 4)
    a64 = ir.sext64(atom_i)
    xi, yi, zi, _ = ir.ld_g4("%pos_f4", ir.ishl(a64, "2", "i64"))
    row_base = ir.imul(a64, cap64, "i64")

    ir.emit("  br label %nc_lp\nnc_lp:")
    nc, nc_n = ir.tmp("nc"), ir.tmp("ncn")
    ir.emit(f"  {nc} = phi i32 [ 0, %zce ], [ {nc_n}, %nc_end ]")
    ir.emit(f"  br i1 {ir.icmp('slt', nc, '27')}, label %nc_b, label %nc_done\nnc_b:")
    oz0, r0, oy0, ox0 = ir.tmp("oz0"), ir.tmp("r0"), ir.tmp("oy0"), ir.tmp("ox0")
    ir.emit(f"  {oz0} = udiv i32 {nc}, 9\n  {r0} = urem i32 {nc}, 9\n  {oy0} = udiv i32 {r0}, 3\n  {ox0} = urem i32 {r0}, 3")
    rz = ir.iadd(bz, ir.isub(oz0, "1"))
    ry = ir.iadd(by, ir.isub(oy0, "1"))
    rx = ir.iadd(bx, ir.isub(ox0, "1"))
    sz = ir.sel(ir.icmp("slt", rz, "0"), "-1", ir.sel(ir.icmp("sge", rz, "%NZ"), "1", "0", "i32"), "i32")
    sy = ir.sel(ir.icmp("slt", ry, "0"), "-1", ir.sel(ir.icmp("sge", ry, "%NY"), "1", "0", "i32"), "i32")
    sx = ir.sel(ir.icmp("slt", rx, "0"), "-1", ir.sel(ir.icmp("sge", rx, "%NX"), "1", "0", "i32"), "i32")
    nbz = ir.isub(rz, ir.imul(sz, "%NZ"))
    nby = ir.isub(ry, ir.imul(sy, "%NY"))
    nbx = ir.isub(rx, ir.imul(sx, "%NX"))
    ncid = ir.iadd(ir.imul(ir.iadd(ir.imul(nbz, "%NY"), nby), "%NX"), nbx)
    ccnt_r = ir.ld_g("%cell_cnt", ir.sext64(ncid), "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('sgt', ccnt_r, str(max_mpc))}, label %nc_ovf, label %nc_go\nnc_ovf:")
    ir.st_g("%ovf", "0", "1", "i32", 4)
    ir.emit("  br label %nc_go\nnc_go:")
    ccnt = ir.sel(ir.icmp("sle", ccnt_r, mpc_eff), ccnt_r, mpc_eff, "i32")
    ca_base = ir.imul(ir.sext64(ncid), mpc64, "i64")
    sxf, syf, szf = ir.sitofp32(sx), ir.sitofp32(sy), ir.sitofp32(sz)
    shx = ir.fma(szf, c32[6], ir.fma(syf, c32[3], ir.fmul(sxf, c32[0])))
    shy = ir.fma(szf, c32[7], ir.fma(syf, c32[4], ir.fmul(sxf, c32[1])))
    shz = ir.fma(szf, c32[8], ir.fma(syf, c32[5], ir.fmul(sxf, c32[2])))
    sh_bits = ir.ior(ir.ishl(ir.iadd(sx, "3"), "23"), ir.ior(ir.ishl(ir.iadd(sy, "3"), "26"), ir.ishl(ir.iadd(sz, "3"), "29")))
    same_img = ir.iand(ir.icmp("eq", sx, "0"), ir.iand(ir.icmp("eq", sy, "0"), ir.icmp("eq", sz, "0"), "i1"), "i1")
    self_tok = ir.ior(atom_i, sh_bits)

    ir.emit("  br label %ldj_lp\nldj_lp:")
    jm, jmn = ir.tmp("jm"), ir.tmp("jmn")
    ir.emit(f"  {jm} = phi i32 [ {tid}, %nc_go ], [ {jmn}, %ldj_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', jm, ccnt)}, label %ldj_b, label %ldj_e\nldj_b:")
    jid = ir.ld_g("%cell_atoms", ir.iadd(ca_base, ir.sext64(jm), "i64"), "i32", 4)
    xj, yj, zj, _ = ir.ld_g4("%pos_f4", ir.ishl(ir.sext64(jid), "2", "i64"))
    pk_j_f = ir.bitcast(ir.ior(jid, sh_bits), "i32", "float")
    v0, v1, v2, v3 = ir.tmp("v0"), ir.tmp("v1"), ir.tmp("v2"), ir.tmp("v3")
    ir.emit(f"  {v0} = insertelement <4 x float> undef, float {ir.fadd(xj, shx)}, i32 0")
    ir.emit(f"  {v1} = insertelement <4 x float> {v0}, float {ir.fadd(yj, shy)}, i32 1")
    ir.emit(f"  {v2} = insertelement <4 x float> {v1}, float {ir.fadd(zj, shz)}, i32 2")
    ir.emit(f"  {v3} = insertelement <4 x float> {v2}, float {pk_j_f}, i32 3")
    ps = ir.tmp("ps")
    ir.emit(f"  {ps} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.ishl(jm, '2')}")
    ir.emit(f"  store <4 x float> {v3}, ptr addrspace(3) {ps}, align 16")
    ir.emit(f"  {jmn} = add nuw nsw i32 {jm}, {block_n}\n  br label %ldj_lp\nldj_e:")
    ir.syncthreads()

    ir.emit(f"  br i1 {act_i}, label %sc_lp, label %nc_end\nsc_lp:")
    m, mn = ir.tmp("m"), ir.tmp("mn")
    ir.emit(f"  {m} = phi i32 [ {ln}, %ldj_e ], [ {mn}, %sc_nxt ]")
    ir.emit(f"  br i1 {ir.icmp('slt', m, ccnt)}, label %sc_b, label %nc_end\nsc_b:")
    pl, jv = ir.tmp("pl"), ir.tmp("jv")
    ir.emit(f"  {pl} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.ishl(m, '2')}")
    ir.emit(f"  {jv} = load <4 x float>, ptr addrspace(3) {pl}, align 16")
    jx, jy, jz, jpkf = ir.tmp("jx"), ir.tmp("jy"), ir.tmp("jz"), ir.tmp("jpk")
    ir.emit(f"  {jx} = extractelement <4 x float> {jv}, i32 0")
    ir.emit(f"  {jy} = extractelement <4 x float> {jv}, i32 1")
    ir.emit(f"  {jz} = extractelement <4 x float> {jv}, i32 2")
    ir.emit(f"  {jpkf} = extractelement <4 x float> {jv}, i32 3")
    jpk = ir.bitcast(jpkf, "float", "i32")
    dx = ir.fsub(jx, xi)
    dy = ir.fsub(jy, yi)
    dz = ir.fsub(jz, zi)
    r2 = ir.fma(dz, dz, ir.fma(dy, dy, ir.fmul(dx, dx)))
    not_self = ir.ior(ir.icmp("ne", jpk, self_tok), ir.icmp("eq", same_img, "0", "i1"), "i1")
    ir.emit(f"  br i1 {ir.iand(not_self, ir.fcmp('olt', r2, '%r2_cut'), 'i1')}, label %sc_hit, label %sc_nxt\nsc_hit:")
    sl = ir.tmp("sl")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {p_sc}, i32 1 monotonic")
    ir.emit(f"  br i1 {ir.icmp('slt', sl, '%CAP')}, label %sc_st, label %sc_ovf\nsc_st:")
    ir.st_g("%nbr", ir.iadd(row_base, ir.sext64(sl), "i64"), jpk, "i32", 4)
    ir.emit("  br label %sc_nxt\nsc_ovf:")
    ir.st_g("%ovf", "0", "1", "i32", 4)
    ir.emit("  br label %sc_nxt\nsc_nxt:")
    ir.emit(f"  {mn} = add nuw nsw i32 {m}, {lanes_j}\n  br label %sc_lp\nnc_end:")
    ir.syncthreads()
    ir.emit(f"  {nc_n} = add nuw nsw i32 {nc}, 1\n  br label %nc_lp\nnc_done:")
    ir.syncthreads()
    ir.emit(f"  br i1 {ir.iand(act_i, ir.icmp('eq', ln, '0'), 'i1')}, label %wb_cnt, label %ib_end\nwb_cnt:")
    raw_c2 = ir.ld_s(ir.iadd(str(OFF_SCNT), la), "i32", 4)
    ir.st_g("%nbr_cnt", a64, ir.sel(ir.icmp("slt", raw_c2, "%CAP"), raw_c2, "%CAP", "i32"), "i32", 4)
    ir.emit("  br label %ib_end\nib_end:")
    ir.emit(f"  {ib0_n} = add nuw nsw i32 {ib0}, {apb}\n  br label %ib_lp\ndone:")
    ir.end_kernel()
    return ir.finish(), block_n, smem_bytes



# =============================================================================
# Stage-2 v13 (v7 Release) Breakthrough Emitters (Zero-Spill, Strict IEEE FP32, 0 UB)
#   1. `emit_p1_v20_l2a64_ir`: 1-Wave K-Way `p1` (`lanes=2, apb=64, kway=4, smem=12,096B<=12KB`, 191r/0B/5b)
#   2. `emit_cond_nbr_mask_ir`: Warp-mask 27-cell `cond_nbr_mask_w4` (`32r/0B/24b, smem=0B`, -11..-16 us on M/G06-L)
# =============================================================================


def emit_p1_v20_l2a64_ir(
    fn_name: str,
    lanes: int = 2,
    apb: int = 64,
    kway: int = 4,
    vec_nbr: bool = False,
    no_self: bool = True,
) -> tuple[str, int, int]:
    """1-Wave K-way Pass-1 (`smem = 12,096 B <= 12 KB` = 5b/SM = 280 slots >= 243/256 CTAs on A01-L & A08-L!)."""
    block_threads = lanes * apb
    sh_l = {2: "1", 4: "2", 8: "3"}[lanes]
    sh_a = {16: "4", 32: "5", 64: "6"}[apb]
    cell_s_off, act_s_off, mom_s_off = 256, 272, 336
    smem_bytes = (mom_s_off + apb * 42) * 4  # 12,096 B <= 12,288 B (12 KB cliff!)

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_packed", "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %act_aos",
        "ptr addrspace(1) writeonly %act_edge", "ptr addrspace(1) writeonly %act_cnt",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid, bid = ir.tid_x(), ir.ctaid_x()
    zero, s3l = f32_lit(0.0), f32_lit(S3)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    pf_b = ir.ishl(tid, "2")
    ir.emit(f"  br i1 {ir.icmp('ult', pf_b, pf_len)}, label %pf_cp, label %pf_e\npf_cp:")
    pgp, pv, psp = ir.tmp("pgp"), ir.tmp("pv"), ir.tmp("psp")
    ir.emit(f"  {pgp} = getelementptr float, ptr addrspace(1) %pf_packed, i64 {ir.zext64(pf_b)}")
    ir.emit(f"  {pv} = load <4 x float>, ptr addrspace(1) {pgp}, align 16")
    ir.emit(f"  {psp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {pf_b}")
    ir.emit(f"  store <4 x float> {pv}, ptr addrspace(3) {psp}, align 16\n  br label %pf_e\npf_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc, label %lce\nlc:")
    ir.st_s(ir.iadd(str(cell_s_off), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %lce\nlce:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(apb))}, label %za, label %zae\nza:")
    ir.st_s(ir.iadd(str(act_s_off), tid), "0", "i32", 4)
    ir.emit("  br label %zae\nzae:")
    ir.syncthreads()

    la = ir.ilshr(tid, sh_l)
    lane = ir.iand(tid, str(lanes - 1))
    atom = ir.iadd(ir.ishl(bid, sh_a), la)
    ok_init = ir.icmp("slt", atom, "%N")
    sa64_0 = ir.sext64(ir.sel(ok_init, atom, "0", "i32"))
    cnt = ir.sel(ok_init, ir.ld_g("%nbr_cnt", sa64_0, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64_0, ir.sext64("%CAP"), "i64")
    xi_r, yi_r, zi_r, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_0, "2", "i64"))
    tiK_r = ir.imul(ir.bitcast(ti_f, "float", "i32"), "%K")
    cf = lambda k: ir.ld_s_const(cell_s_off + k)

    def emit_active_body(tag, j_v, tj_f_v, dx_v, dy_v, dz_v, r2_v, cur_a, out_a, pred_skip, next_lbl):
        ir.emit(f"{tag}_eb:")
        r = ir.fsqrt(ir.fadd(r2_v, f32_lit(1e-14)))
        inv_r = ir.frcp(r)
        ux, uy, uz = ir.fmul(dx_v, inv_r), ir.fmul(dy_v, inv_r), ir.fmul(dz_v, inv_r)
        tj = ir.bitcast(tj_f_v, "float", "i32")
        px_h = ir.tmp("px")
        ir.emit(f"  {px_h} = xor i32 {atom}, {j_v}")
        kh_v = ir.tmp("kh")
        ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j_v, atom)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
        cond_cp = kh_v if no_self else ir.ior(ir.icmp("eq", j_v, atom), kh_v, "i1")
        ir.emit(f"  br i1 {cond_cp}, label %{tag}_cp, label %{tag}_cpe\n{tag}_cp:")
        pa, sl = ir.tmp("pac"), ir.tmp("asl")
        ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(act_s_off), la)}")
        ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
        e_idx = ir.iadd(row_base, ir.sext64(sl), "i64")
        ir.st_g("%act_aos", e_idx, ir.ior(j_v, ir.ishl(tj, "23"), "i32"), "i32", 4)
        _st_g4(ir, "%act_edge", ir.ishl(e_idx, "2", "i64"), ux, uy, uz, r)
        ir.emit(f"  br label %{tag}_cpe\n{tag}_cpe:")
        s_env = ir.fmul(r, f32_lit(INV_RC))
        u_env = ir.fsub(f32_lit(1.0), s_env)
        u2 = ir.fmul(u_env, u_env)
        poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
        chi = ir.fmul(ir.fmul(u2, u2), poly)
        chi2 = ir.fmul(chi, chi)
        rf = ir.fmul(r, "%inv_h")
        kb = ir.fptosi32(rf)
        nb_m1 = ir.isub("%N_BINS", "1")
        k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
        t = ir.fsub(rf, ir.sitofp32(k_bin))
        pb_b = ir.imul(ir.iadd(tiK_r, tj), "16")
        sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
        upd = [None] * 42
        upd[0] = ir.fadd(cur_a[0], chi2)
        upd[1] = ir.fma(chi2, chi2, cur_a[1])
        for c in range(4, 8):
            c0, c1, c2, c3 = ir.ld_g4("%sp_packed", ir.iadd(sb_b, str(c * 4), "i64"))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
            sc, shv = _ld_s2(ir, ir.iadd(pb_b, str(c * 2)))
            upd[2 + c] = ir.fadd(cur_a[2 + c], ir.fma(gt, sc, ir.fmul(shv, chi)))
        for c in range(4):
            c0, c1, c2, c3 = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
            sc, shv = _ld_s2(ir, pb_b if c == 0 else ir.iadd(pb_b, str(c * 2)))
            p = ir.fma(gt, sc, ir.fmul(shv, chi))
            upd[2 + c] = ir.fadd(cur_a[2 + c], p)
            pc = ir.fmul(p, chi)
            upd[10 + 0 * 4 + c] = ir.fma(ux, pc, cur_a[10 + 0 * 4 + c])
            upd[10 + 1 * 4 + c] = ir.fma(uy, pc, cur_a[10 + 1 * 4 + c])
            upd[10 + 2 * 4 + c] = ir.fma(uz, pc, cur_a[10 + 2 * 4 + c])
            s3pc = ir.fmul(s3l, pc)
            upd[10 + 3 * 4 + c] = ir.fma(ir.fmul(ux, uy), s3pc, cur_a[10 + 3 * 4 + c])
            upd[10 + 4 * 4 + c] = ir.fma(ir.fmul(uy, uz), s3pc, cur_a[10 + 4 * 4 + c])
            upd[10 + 5 * 4 + c] = ir.fma(ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5)), pc, cur_a[10 + 5 * 4 + c])
            upd[10 + 6 * 4 + c] = ir.fma(ir.fmul(ux, uz), s3pc, cur_a[10 + 6 * 4 + c])
            upd[10 + 7 * 4 + c] = ir.fma(ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy))), s3pc, cur_a[10 + 7 * 4 + c])
        ir.emit(f"  br label %{next_lbl}\n{next_lbl}:")
        for c in range(42):
            ir.emit(f"  {out_a[c]} = phi float [ {cur_a[c]}, %{pred_skip} ], [ {upd[c]}, %{tag}_cpe ]")

    k_init = ir.imul(lane, str(kway)) if vec_nbr else lane
    k_step = kway * lanes
    ir.emit("  br label %lhk\nlhk:")
    kp, kn = ir.tmp("k"), ir.tmp("kn")
    last_em = f"em_{kway - 1}"
    ir.emit(f"  {kp} = phi i32 [ {k_init}, %zae ], [ {kn}, %{last_em} ]")
    a_stages = [[ir.tmp(f"a{s}_{c}") for c in range(42)] for s in range(kway + 1)]
    for c in range(42):
        ir.emit(f"  {a_stages[0][c]} = phi float [ {zero}, %zae ], [ {a_stages[kway][c]}, %{last_em} ]")
    k_last = ir.iadd(kp, str((kway - 1) * (1 if vec_nbr else lanes)))
    tail_entry = "tl_pre" if vec_nbr else "tl_lp"
    ir.emit(f"  br i1 {ir.icmp('slt', k_last, cnt)}, label %elk, label %{tail_entry}\nelk:")
    if vec_nbr and kway == 4:
        nbp, nbv = ir.tmp("nbp"), ir.tmp("nbv")
        ir.emit(f"  {nbp} = getelementptr i32, ptr addrspace(1) %nbr_aos, i64 {ir.iadd(row_base, ir.sext64(kp), 'i64')}")
        ir.emit(f"  {nbv} = load <4 x i32>, ptr addrspace(1) {nbp}, align 16")
        pks = []
        for s in range(4):
            e = ir.tmp(f"pk{s}")
            ir.emit(f"  {e} = extractelement <4 x i32> {nbv}, i32 {s}")
            pks.append(e)
    else:
        st_k = 1 if vec_nbr else lanes
        pks = [ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(kp if s == 0 else ir.iadd(kp, str(s * st_k))), "i64"), "i32", 4) for s in range(kway)]
    js = [ir.iand(pk, "8388607") for pk in pks]
    pos_js = [ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jv), "2", "i64")) for jv in js]
    for s in range(kway):
        pred_lbl = "elk" if s == 0 else f"em_{s - 1}"
        next_lbl = f"em_{s}"
        pk = pks[s]
        xj, yj, zj, tj_f = pos_js[s]
        sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
        syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
        szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
        dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi_r)
        dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi_r)
        dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi_r)
        r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
        ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %h{s}_eb, label %{next_lbl}")
        emit_active_body(f"h{s}", js[s], tj_f, dx, dy, dz, r2, a_stages[s], a_stages[s + 1], pred_lbl, next_lbl)
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {k_step}\n  br label %lhk")

    if vec_nbr:
        ir.emit("tl_pre:")
        kt_end = ir.iadd(kp, str(kway))
        kt_lim = ir.sel(ir.icmp("slt", kt_end, cnt), kt_end, cnt, "i32")
        ir.emit("  br label %tl_lp\ntl_lp:")
        tl_pred, kt_step = "tl_pre", 1
    else:
        ir.emit("tl_lp:")
        kt_lim, tl_pred, kt_step = cnt, "lhk", lanes
    ktp, ktn = ir.tmp("kt"), ir.tmp("ktn")
    ir.emit(f"  {ktp} = phi i32 [ {kp}, %{tl_pred} ], [ {ktn}, %tl_em ]")
    atp = [ir.tmp(f"atp{c}") for c in range(42)]
    atn = [ir.tmp(f"atn{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {atp[c]} = phi float [ {a_stages[0][c]}, %{tl_pred} ], [ {atn[c]}, %tl_em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ktp, kt_lim)}, label %tl_el, label %ld\ntl_el:")
    pkt = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(ktp), "i64"), "i32", 4)
    jt = ir.iand(pkt, "8388607")
    xjt, yjt, zjt, tjt_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jt), "2", "i64"))
    sxft = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkt, "23"), "7"), "3"))
    syft = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkt, "26"), "7"), "3"))
    szft = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkt, "29"), "7"), "3"))
    dxt = ir.fsub(ir.fma(szft, cf(6), ir.fma(syft, cf(3), ir.fma(sxft, cf(0), xjt))), xi_r)
    dyt = ir.fsub(ir.fma(szft, cf(7), ir.fma(syft, cf(4), ir.fma(sxft, cf(1), yjt))), yi_r)
    dzt = ir.fsub(ir.fma(szft, cf(8), ir.fma(syft, cf(5), ir.fma(sxft, cf(2), zjt))), zi_r)
    r2t = ir.dot3(dxt, dyt, dzt, dxt, dyt, dzt)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2t, zero), ir.fcmp('olt', r2t, f32_lit(36.0)), 'i1')}, label %ht_eb, label %tl_em")
    emit_active_body("ht", jt, tjt_f, dxt, dyt, dzt, r2t, atp, atn, "tl_el", "tl_em")
    ir.emit(f"  {ktn} = add nuw nsw i32 {ktp}, {kt_step}\n  br label %tl_lp\nld:")

    rv = [_shfl_sum_n(ir, atp[c], lanes) for c in range(42)]
    t_end, b_end = ir.tid_x(), ir.ctaid_x()
    la_e, ln_e = ir.ilshr(t_end, sh_l), ir.iand(t_end, str(lanes - 1))
    at_e = ir.iadd(ir.ishl(b_end, sh_a), la_e)
    ir.emit(f"  br i1 {ir.icmp('eq', ln_e, '0')}, label %wb_s, label %wb_se\nwb_s:")
    ir.emit(f"  br i1 {ir.icmp('slt', at_e, '%N')}, label %st_ac, label %st_ace\nst_ac:")
    ir.st_g("%act_cnt", ir.sext64(at_e), ir.ld_s(ir.iadd(str(act_s_off), la_e), "i32", 4), "i32", 4)
    ir.emit("  br label %st_ace\nst_ace:")
    sb_o = ir.imul(ir.ilshr(la_e, "4"), "672")
    sa_o = ir.iand(la_e, "15")
    base_s = ir.iadd(str(mom_s_off), ir.iadd(sb_o, sa_o))
    for c in range(42):
        ir.st_s(ir.iadd(base_s, str(c * 16)), rv[c])
    ir.emit("  br label %wb_se\nwb_se:")
    ir.syncthreads()

    n_f4 = (apb // 16) * 168
    bb = ir.imul(ir.zext64(b_end), str(n_f4 * 4), "i64")
    for p_i in range(0, n_f4, block_threads):
        ti_f4 = t_end if p_i == 0 else ir.iadd(t_end, str(p_i))
        if p_i + block_threads > n_f4:
            ir.emit(f"  br i1 {ir.icmp('ult', ti_f4, str(n_f4))}, label %gf_{p_i}, label %dn\ngf_{p_i}:")
        q = ir.ishl(ti_f4, "2")
        sp, vv, gp = ir.tmp("sp"), ir.tmp("vv"), ir.tmp("gp")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(q, str(mom_s_off))}")
        ir.emit(f"  {vv} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
        ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.iadd(bb, ir.zext64(q), 'i64')}")
        ir.emit(f"  store <4 x float> {vv}, ptr addrspace(1) {gp}, align 16")
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def emit_cond_nbr_mask_ir(fn_name: str = "cond_nbr_mask_w4", warps: int = 4) -> tuple[str, int, int]:
    """Warp-mask 27-cell conditional neighbor builder (`32r/0B/24b, smem=0B`, 17 args identical to `cond_nbr_cell_sram`)."""
    ir = MtgpuIR(fn_name)
    ir.decl("declare i32 @llvm.ctpop.i32(i32) #1")
    ir.decl("declare i32 @llvm.cttz.i32(i32, i1 immarg) #1")
    args = [
        "ptr addrspace(1) readonly %reb",
        "ptr addrspace(1) readonly %pos_f4",
        "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %atom_cell",
        "ptr addrspace(1) readonly %cell_cnt",
        "ptr addrspace(1) readonly %cell_atoms",
        "ptr addrspace(1) writeonly %nbr",
        "ptr addrspace(1) writeonly %nbr_cnt",
        "ptr addrspace(1) %ovf",
        "float %r2_cut", "i32 %N", "i32 %CAP", "i32 %NX", "i32 %NY", "i32 %NZ", "i32 %MPC", "i32 %force",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=warps * 32)
    run = ir.icmp("ne", ir.ior("%force", ir.ld_g("%reb", "0", "i32")), "0")
    ir.emit(f"  br i1 {run}, label %work, label %done\nwork:")
    tid, bid = ir.tid_x(), ir.ctaid_x()
    lane, warp = ir.iand(tid, "31"), ir.ilshr(tid, "5")
    mpc = ir.zext64("%MPC")
    atom = ir.iadd(ir.imul(bid, str(warps)), warp)
    ir.emit(f"  br i1 {ir.icmp('ult', atom, '%N')}, label %row, label %done\nrow:")
    base = ir.imul(ir.zext64(atom), "3", "i64")
    xyz = [ir.ld_g("%atom_cell", ir.iadd(base, str(ax), "i64"), "i32") for ax in range(3)]
    atom64 = ir.zext64(atom)
    pos = ir.ld_g4("%pos_f4", ir.ishl(atom64, "2", "i64"))[:3]
    row = ir.imul(atom64, ir.zext64("%CAP"), "i64")

    cl = ir.sel(ir.icmp("ult", lane, "27"), lane, "13", "i32")
    shifts, cells = [], []
    for dim, b_dim in zip(("%NX", "%NY", "%NZ"), xyz):
        dg, qt = ir.tmp("dg"), ir.tmp("qt")
        ir.emit(f"  {dg} = urem i32 {cl}, 3\n  {qt} = udiv i32 {cl}, 3")
        cl = qt
        raw_d = ir.iadd(b_dim, ir.isub(dg, "1"))
        sh_d = ir.sel(ir.icmp("slt", raw_d, "0"), "-1", ir.sel(ir.icmp("sge", raw_d, dim), "1", "0", "i32"), "i32")
        cells.append(ir.isub(raw_d, ir.imul(dim, sh_d)))
        shifts.append(sh_d)
    cid = ir.iadd(cells[0], ir.imul("%NX", ir.iadd(cells[1], ir.imul("%NY", cells[2]))))
    flds = [ir.ishl(ir.iadd(sh_d, "3"), bit) for sh_d, bit in zip(shifts, ("23", "26", "29"))]
    bits = ir.ior(ir.ior(flds[0], flds[1]), flds[2])
    sh_f = [ir.sitofp32(v) for v in shifts]
    delta = [ir.dot3(*sh_f, *(ir.ld_g("%cell", str(col + r_i * 3)) for r_i in range(3))) for col in range(3)]

    nonzero = ir.icmp("ne", bits, str((3 << 23) | (3 << 26) | (3 << 29)))
    raw_c = ir.ld_g("%cell_cnt", ir.zext64(cid), "i32")
    ovf = ir.icmp("ugt", raw_c, "%MPC")
    ir.emit(f"  br i1 {ovf}, label %overflow, label %ready\noverflow:")
    ir.emit("  %old = atomicrmw xchg ptr addrspace(1) %ovf, i32 1 monotonic, align 4\n  br label %ready\nready:")
    count = ir.sel(ir.icmp("ult", lane, "27"), ir.sel(ovf, "%MPC", raw_c, "i32"), "0", "i32")
    cands = ir.imul(ir.zext64(cid), mpc, "i64")
    longest = count
    for dist in (1, 2, 4, 8, 16):
        pt = ir.bitcast(ir.shfl_xor_f32(ir.bitcast(longest, "i32", "float"), dist), "float", "i32")
        longest = ir.sel(ir.icmp("ugt", longest, pt), longest, pt, "i32")

    ir.emit("  br label %batch\nbatch:")
    ir.emit("  %begin = phi i32 [ 0, %ready ], [ %end, %next ]\n  %total = phi i32 [ 0, %ready ], [ %sum, %next ]")
    ir.emit(f"  br i1 {ir.icmp('ult', '%begin', longest)}, label %prepare, label %finish\nprepare:")
    ir.emit("  %end = add i32 %begin, 32")
    limit = ir.sel(ir.icmp("ult", count, "%end"), count, "%end", "i32")
    ir.emit("  br label %scan\nscan:")
    ir.emit("  %slot = phi i32 [ %begin, %prepare ], [ %inc, %probe ]\n  %mask = phi i32 [ 0, %prepare ], [ %hitmask, %probe ]")
    ir.emit(f"  br i1 {ir.icmp('ult', '%slot', limit)}, label %probe, label %prefix\nprobe:")
    nbr_j = ir.ld_g("%cell_atoms", ir.iadd(cands, ir.zext64("%slot"), "i64"), "i32")
    other = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(nbr_j), "2", "i64"))[:3]
    diff = [ir.fadd(co, ir.fsub(dl, ct)) for co, ct, dl in zip(other, pos, delta)]
    hit = ir.iand(ir.ior(nonzero, ir.icmp("ne", atom, nbr_j), "i1"), ir.fcmp("olt", ir.dot3(*diff, *diff), "%r2_cut"), "i1")
    flag = ir.ishl(ir.sel(hit, "1", "0", "i32"), ir.iand("%slot", "31"))
    ir.emit(f"  %hitmask = or i32 %mask, {flag}\n  %inc = add i32 %slot, 1\n  br label %scan\nprefix:")
    ir.emit("  %hits = call i32 @llvm.ctpop.i32(i32 %mask)")

    def bcast_i32(w: str, src: str) -> str:
        return ir.bitcast(ir.shfl_idx_f32(ir.bitcast(w, "i32", "float"), src), "float", "i32")

    part = "%hits"
    for stp in ("1", "2", "4", "8", "16"):
        v_ok = ir.icmp("uge", lane, stp)
        src_l = ir.sel(v_ok, ir.isub(lane, stp), "0", "i32")
        oth = bcast_i32(part, src_l)
        part = ir.iadd(part, ir.sel(v_ok, oth, "0", "i32"))
    skip, b_cnt = ir.isub(part, "%hits"), bcast_i32(part, "31")
    offset = ir.iadd("%total", skip)
    ir.emit(f"  %sum = add i32 %total, {b_cnt}\n  br label %flush\nflush:")
    ir.emit(f"  %word = phi i32 [ %mask, %prefix ], [ %rest, %write ]\n  %out = phi i32 [ {offset}, %prefix ], [ %more, %write ]")
    wr = ir.iand(ir.icmp("ne", "%word", "0"), ir.icmp("ult", "%out", "%CAP"), "i1")
    ir.emit(f"  br i1 {wr}, label %write, label %next\nwrite:")
    ir.emit("  %bit = call i32 @llvm.cttz.i32(i32 %word, i1 true)")
    src_idx = ir.iadd(cands, ir.zext64(ir.iadd("%begin", "%bit")), "i64")
    pk_out = ir.ior(ir.ld_g("%cell_atoms", src_idx, "i32"), bits)
    ir.st_g("%nbr", ir.iadd(row, ir.zext64("%out"), "i64"), pk_out, "i32")
    ir.emit("  %prev = sub i32 %word, 1\n  %rest = and i32 %word, %prev\n  %more = add i32 %out, 1")
    ir.emit("  br label %flush\nnext:\n  br label %batch\nfinish:")
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %publish, label %done\npublish:")
    exc = ir.icmp("ugt", "%total", "%CAP")
    ir.st_g("%nbr_cnt", atom64, ir.sel(exc, "%CAP", "%total", "i32"), "i32")
    ir.emit(f"  br i1 {exc}, label %full, label %done\nfull:")
    ir.emit("  %caperr = atomicrmw xchg ptr addrspace(1) %ovf, i32 1 monotonic, align 4\n  br label %done\ndone:")
    ir.end_kernel()
    ir_txt = ir.finish().replace("fdiv arcp float", "fdiv float")
    return add_optsize_attr(add_invariant_load_md(ir_txt)), warps * 32, 0


# ==============================================================================
# Stage-2 v14 Self-Contained Bit-Exact FP64 Integrator Upgrades (0B Spill, 0 UB)
# ==============================================================================


def emit_integ_1p_early_ir(
    fn_name: str,
    block_n: int = 256,
    do_skin_check: bool = False,
    clear_reb_pb: bool = True,
) -> tuple[str, int, int]:
    """`integ_1p` with Early Wakeup: thread 0 writes `s_step = sc1*sc2` to SMEM & runs `nh_sync` immediately,
    then finishes `x1_2, x2_2, x3_2` + `nh[0..10]` stores while all threads execute Step 1. Bit-exact FP64."""
    ir_orig, bx, sm = emit_integ_1p_pb_ir(fn_name, block_n, 1, do_skin_check, clear_reb_pb)
    s_idx = ir_orig.index("nh_t0:\n")
    e_idx = ir_orig.index("nh_sync:\n")
    nh_chunk = ir_orig[s_idx:e_idx]
    m_k = re.search(r"fmul double (%[A-Za-z0-9_.]+), (%[A-Za-z0-9_.]+)", nh_chunk)
    assert m_k is not None
    ktot_var = m_k.group(1)
    m_st = re.search(r"getelementptr double, ptr addrspace\(3\) @global_smem, i32 (\d+)", nh_chunk)
    sm_idx = int(m_st.group(1)) if m_st else 32
    sm = max(sm, (sm_idx + 14) * 8)

    ir = MtgpuIR("_tmp")
    ir.lines = []
    ir._id = 80000
    one64 = f64_lit(1.0)
    ir.emit("nh_t0:")
    inv_td2 = ir.ld_g("%nh", "11", "double", 8)
    inv_tt = ir.ld_g("%nh", "12", "double", 8)
    mk_ndof = ir.ld_g("%nh", "13", "double", 8)
    temp0 = ir.dmul(ktot_var, mk_ndof)
    xi1_0 = ir.ld_g("%nh", "1", "double", 8)
    xi2_0 = ir.ld_g("%nh", "2", "double", 8)
    xi3_0 = ir.ld_g("%nh", "3", "double", 8)
    dt2 = ir.dmul(f64_lit(0.5), "%dt")
    dt4 = ir.dmul(f64_lit(0.25), "%dt")
    ndt2 = ir.dneg(dt2)
    ndt4 = ir.dneg(dt4)

    def nh_step(x1p, x2p, x3p, tp):
        x3a = ir.dfma(dt4, ir.dsub(ir.dmul(x2p, x2p), inv_td2), x3p)
        e3 = _horner_exp64_deg4(ir, ir.dmul(ndt4, x3a))
        x2a = ir.dmul(ir.dfma(dt4, ir.dsub(ir.dmul("%ndof", ir.dmul(x1p, x1p)), inv_td2), ir.dmul(x2p, e3)), e3)
        e2 = _horner_exp64_deg4(ir, ir.dmul(ndt4, x2a))
        x1a = ir.dmul(ir.dfma(dt4, ir.dmul(ir.dsub(ir.dmul(tp, inv_tt), one64), inv_td2), ir.dmul(x1p, e2)), e2)
        sc = _horner_exp64_deg4(ir, ir.dmul(ndt2, x1a))
        to = ir.dmul(tp, ir.dmul(sc, sc))
        x1o = ir.dmul(ir.dfma(dt4, ir.dmul(ir.dsub(ir.dmul(to, inv_tt), one64), inv_td2), ir.dmul(x1a, e2)), e2)
        x2o = ir.dmul(ir.dfma(dt4, ir.dsub(ir.dmul("%ndof", ir.dmul(x1o, x1o)), inv_td2), ir.dmul(x2a, e3)), e3)
        x3o = ir.dfma(dt4, ir.dsub(ir.dmul(x2o, x2o), inv_td2), x3a)
        return x1o, x2o, x3o, to, sc

    x1_1, x2_1, x3_1, t_mid, sc1 = nh_step(xi1_0, xi2_0, xi3_0, temp0)
    x3a2 = ir.dfma(dt4, ir.dsub(ir.dmul(x2_1, x2_1), inv_td2), x3_1)
    e3_2 = _horner_exp64_deg4(ir, ir.dmul(ndt4, x3a2))
    x2a2 = ir.dmul(ir.dfma(dt4, ir.dsub(ir.dmul("%ndof", ir.dmul(x1_1, x1_1)), inv_td2), ir.dmul(x2_1, e3_2)), e3_2)
    e2_2 = _horner_exp64_deg4(ir, ir.dmul(ndt4, x2a2))
    x1a2 = ir.dmul(ir.dfma(dt4, ir.dmul(ir.dsub(ir.dmul(t_mid, inv_tt), one64), inv_td2), ir.dmul(x1_1, e2_2)), e2_2)
    sc2 = _horner_exp64_deg4(ir, ir.dmul(ndt2, x1a2))
    s_step = ir.dmul(sc1, sc2)
    ir.st_s(str(sm_idx), s_step, "double", 8)
    for off_i, v in enumerate((x1a2, e2_2, x2a2, e3_2, x3a2, t_mid, sc1, sc2, inv_td2, inv_tt)):
        ir.st_s(str(sm_idx + 1 + off_i), v, "double", 8)
    ir.emit("  br label %nh_sync\n")

    ir_tail = MtgpuIR("_tail")
    ir_tail.lines = []
    ir_tail._id = 85000
    t0_id = ir_tail.tid_x()
    ir_tail.emit(f"  br i1 {ir_tail.icmp('eq', t0_id, '0')}, label %nh_tail, label %nh_tail_e\nnh_tail:")
    s_step_t = ir_tail.ld_s(str(sm_idx), "double", 8)
    vals = [ir_tail.ld_s(str(sm_idx + 1 + i), "double", 8) for i in range(10)]
    x1a2, e2_2, x2a2, e3_2, x3a2, t_mid, sc1, sc2, inv_td2, inv_tt = vals
    dt4_t = ir_tail.dmul(f64_lit(0.25), "%dt")
    t2_o = ir_tail.dmul(t_mid, ir_tail.dmul(sc2, sc2))
    x1_2 = ir_tail.dmul(ir_tail.dfma(dt4_t, ir_tail.dmul(ir_tail.dsub(ir_tail.dmul(t2_o, inv_tt), one64), inv_td2), ir_tail.dmul(x1a2, e2_2)), e2_2)
    x2_2 = ir_tail.dmul(ir_tail.dfma(dt4_t, ir_tail.dsub(ir_tail.dmul("%ndof", ir_tail.dmul(x1_2, x1_2)), inv_td2), ir_tail.dmul(x2a2, e3_2)), e3_2)
    x3_2 = ir_tail.dfma(dt4_t, ir_tail.dsub(ir_tail.dmul(x2_2, x2_2), inv_td2), x3a2)
    step_f = ir_tail.ld_g("%nh", "7", "double", 8)
    ir_tail.st_g("%nh", "0", s_step_t, "double", 8)
    ir_tail.st_g("%nh", "1", x1_2, "double", 8)
    ir_tail.st_g("%nh", "2", x2_2, "double", 8)
    ir_tail.st_g("%nh", "3", x3_2, "double", 8)
    ir_tail.st_g("%nh", "7", ir_tail.dadd(step_f, one64), "double", 8)
    ir_tail.st_g("%nh", "8", t_mid, "double", 8)
    ir_tail.st_g("%nh", "9", sc1, "double", 8)
    ir_tail.st_g("%nh", "10", sc2, "double", 8)
    if clear_reb_pb:
        ir_tail.emit("  %_pb_r0 = load i32, ptr addrspace(1) %rebuild, align 4")
        ir_tail.emit("  %_pb_nz = icmp ne i32 %_pb_r0, 0")
        ir_tail.emit("  br i1 %_pb_nz, label %_pb_clr, label %_pb_dn\n_pb_clr:")
        ir_tail.emit("  store i32 0, ptr addrspace(1) %rebuild, align 4\n  br label %_pb_dn\n_pb_dn:")
    step_i = ir_tail.dptosi32(step_f)
    ir_tail.emit(f"  br i1 {ir_tail.icmp('sge', step_i, '0')}, label %nw_a, label %nh_tail_e\nnw_a:")
    widx = ir_tail.sel(ir_tail.icmp("slt", step_i, "%w0_end"), "4", ir_tail.sel(ir_tail.icmp("slt", step_i, "%w1_end"), "5", "6", "i64"), "i64")
    ir_tail.st_g("%nh", widx, ir_tail.dadd(ir_tail.ld_g("%nh", widx, "double", 8), t_mid), "double", 8)
    ir_tail.emit("  br label %nh_tail_e\nnh_tail_e:")

    out = ir_orig[:s_idx] + "\n".join(ir.lines) + ir_orig[e_idx:]
    ret_idx = out.index("  ret void")
    out = out[:ret_idx] + "\n".join(ir_tail.lines) + "\n" + out[ret_idx:]
    return out, bx, sm


def emit_integ_1p_early_prepos_ir(
    fn_name: str,
    block_n: int = 256,
    do_skin_check: bool = False,
    clear_reb_pb: bool = True,
) -> tuple[str, int, int]:
    """`integ_1p_early` + pre-load FP64 `pos[3*atom]` before `nh_sync` (hides DRAM behind NH, bit-exact FP64!)."""
    ir_orig, bx, sm = emit_integ_1p_early_ir(fn_name, block_n=block_n, do_skin_check=do_skin_check, clear_reb_pb=clear_reb_pb)
    m_a3 = re.search(r"(%[a-z0-9_]+) = mul i64 (%[a-z0-9_]+), 3\n  (%[a-z0-9_]+) = add i64 \1, 1\n  (%[a-z0-9_]+) = add i64 \1, 2", ir_orig)
    assert m_a3 is not None
    a3, a3_1, a3_2 = m_a3.group(1), m_a3.group(3), m_a3.group(4)
    p1_br = "  br label %p1_m0\np1_o0:"
    pre_ld = (
        f"  %_pxp0 = getelementptr double, ptr addrspace(1) %pos, i64 {a3}\n"
        f"  %_pxv0 = load double, ptr addrspace(1) %_pxp0, align 8\n"
        f"  %_pxp1 = getelementptr double, ptr addrspace(1) %pos, i64 {a3_1}\n"
        f"  %_pxv1 = load double, ptr addrspace(1) %_pxp1, align 8\n"
        f"  %_pxp2 = getelementptr double, ptr addrspace(1) %pos, i64 {a3_2}\n"
        f"  %_pxv2 = load double, ptr addrspace(1) %_pxp2, align 8\n"
    )
    out = ir_orig.replace(p1_br, pre_ld + p1_br, 1)
    z64 = f64_lit(0.0)
    phi_ins = (
        f"  %_ppx = phi double [ %_pxv0, %p1_w0 ], [ {z64}, %p1_o0 ]\n"
        f"  %_ppy = phi double [ %_pxv1, %p1_w0 ], [ {z64}, %p1_o0 ]\n"
        f"  %_ppz = phi double [ %_pxv2, %p1_w0 ], [ {z64}, %p1_o0 ]\n"
    )
    out = out.replace("p1_m0:\n", "p1_m0:\n" + phi_ins, 1)
    p3_idx = out.index("p3_w0:\n")
    p3_part = out[p3_idx:]
    pos_loads = list(re.finditer(r"  (%[a-z0-9_]+) = getelementptr double, ptr addrspace\(1\) %pos, i64 (%[a-z0-9_]+)\n  (%[a-z0-9_]+) = load double, ptr addrspace\(1\) \1, align 8\n", p3_part))
    assert len(pos_loads) == 3, f"expected 3 pos loads in p3_w0, got {len(pos_loads)}"
    for m, rep in zip(reversed(pos_loads), ("%_ppz", "%_ppy", "%_ppx")):
        var = m.group(3)
        p3_part = p3_part[:m.start()] + p3_part[m.end():]
        p3_part = p3_part.replace(var, rep)
    return out[:p3_idx] + p3_part, bx, sm


def emit_integ_coop_prepos_ir(
    fn_name: str,
    block_n: int = 320,
    do_skin_check: bool = False,
    clear_reb_pb: bool = True,
) -> tuple[str, int, int]:
    """`integ_coop_v10` + pre-load FP64 `pos[3*atom]` in Phase 1 before `grid_sy` (bit-exact FP64, 0B spill!)."""
    ir_orig, bx, sm = emit_integ_coop_v10_ir(fn_name, block_n=block_n, do_skin_check=do_skin_check, clear_reb_pb=clear_reb_pb)
    m_a3 = re.search(r"(%[a-z0-9_]+) = mul i64 (%[a-z0-9_]+), 3\n  (%[a-z0-9_]+) = add i64 \1, 1\n  (%[a-z0-9_]+) = add i64 \1, 2", ir_orig)
    assert m_a3 is not None
    a3, a3_1, a3_2 = m_a3.group(1), m_a3.group(3), m_a3.group(4)
    p1_br = "  br label %p1_m\np1_o:"
    pre_ld = (
        f"  %_pxp0 = getelementptr double, ptr addrspace(1) %pos, i64 {a3}\n"
        f"  %_pxv0 = load double, ptr addrspace(1) %_pxp0, align 8\n"
        f"  %_pxp1 = getelementptr double, ptr addrspace(1) %pos, i64 {a3_1}\n"
        f"  %_pxv1 = load double, ptr addrspace(1) %_pxp1, align 8\n"
        f"  %_pxp2 = getelementptr double, ptr addrspace(1) %pos, i64 {a3_2}\n"
        f"  %_pxv2 = load double, ptr addrspace(1) %_pxp2, align 8\n"
    )
    out = ir_orig.replace(p1_br, pre_ld + p1_br, 1)
    z64 = f64_lit(0.0)
    phi_ins = (
        f"  %_ppx = phi double [ %_pxv0, %p1_w ], [ {z64}, %p1_o ]\n"
        f"  %_ppy = phi double [ %_pxv1, %p1_w ], [ {z64}, %p1_o ]\n"
        f"  %_ppz = phi double [ %_pxv2, %p1_w ], [ {z64}, %p1_o ]\n"
    )
    out = out.replace("p1_m:\n", "p1_m:\n" + phi_ins, 1)
    p2_idx = out.index("p2_w:\n")
    p2_part = out[p2_idx:]
    pos_loads = list(re.finditer(r"  (%[a-z0-9_]+) = getelementptr double, ptr addrspace\(1\) %pos, i64 (%[a-z0-9_]+)\n  (%[a-z0-9_]+) = load double, ptr addrspace\(1\) \1, align 8\n", p2_part))
    assert len(pos_loads) == 3, f"expected 3 pos loads in p2_w, got {len(pos_loads)}"
    for m, rep in zip(reversed(pos_loads), ("%_ppz", "%_ppy", "%_ppx")):
        var = m.group(3)
        p2_part = p2_part[:m.start()] + p2_part[m.end():]
        p2_part = p2_part.replace(var, rep)
    return out[:p2_idx] + p2_part, bx, sm


def emit_integ_coop_prepos_zcc_ir(fn_name: str, block_n: int) -> tuple[str, int, int]:
    """Production 23-arg `integ_coop_v10_zcc` upgraded with `prepos` (bit-exact FP64, 0B spill!)."""
    ir_txt, nth, sm = emit_integ_coop_prepos_ir(fn_name, block_n=block_n, do_skin_check=False, clear_reb_pb=True)
    ir_txt = ir_txt.replace(
        "i32 %w0_end, i32 %w1_end, i32 %N)",
        "i32 %w0_end, i32 %w1_end, i32 %N, ptr addrspace(1) writeonly %cell_cnt, i32 %n_cells)",
        1,
    )
    marker = "p1_go:\n"
    idx = ir_txt.index(marker) + len(marker)
    zcc_ir = f"""  %_z_r0 = load i32, ptr addrspace(1) %rebuild, align 4
  %_z_nz = icmp ne i32 %_z_r0, 0
  br i1 %_z_nz, label %_z_pre, label %_z_dn
_z_pre:
  %_z_tid = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()
  %_z_bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()
  %_z_bm = mul nuw nsw i32 %_z_bid, {block_n}
  %_z_g0 = add nuw nsw i32 %_z_bm, %_z_tid
  %_z_str = mul nuw nsw i32 %n_blks, {block_n}
  br label %_z_lp
_z_lp:
  %_z_i = phi i32 [ %_z_g0, %_z_pre ], [ %_z_in, %_z_b ]
  %_z_lt = icmp slt i32 %_z_i, %n_cells
  br i1 %_z_lt, label %_z_b, label %_z_dn
_z_b:
  %_z_i64 = sext i32 %_z_i to i64
  %_z_p = getelementptr i32, ptr addrspace(1) %cell_cnt, i64 %_z_i64
  store i32 0, ptr addrspace(1) %_z_p, align 4
  %_z_in = add nuw nsw i32 %_z_i, %_z_str
  br label %_z_lp
_z_dn:
"""
    return ir_txt[:idx] + zcc_ir + ir_txt[idx:], nth, sm



# ==============================================================================
# Stage-2 v15 Dual-Machine Verified Emitters & Surgical Patches (100% 0B spill,
# strict IEEE FP32/FP64, zero writeonly %force UB, zero scratch/ dependency!)
# ==============================================================================


def add_minsize_attr(ir_txt: str) -> str:
    """Attach LLVM `minsize optsize` function attributes (NEVER call on kernels with `udiv 3`!)."""
    m = re.search(r"attributes\s+#0\s*=\s*\{([^}]*)\}", ir_txt)
    if m:
        return ir_txt[:m.start()] + f"attributes #0 = {{{m.group(1)} minsize optsize }}" + ir_txt[m.end():]
    return ir_txt


def patch_kill_p1_src012(ir_txt: str) -> str:
    """Replace half-rate `mul.bst4.src1 + fma.bst4.src012` in Pass-1 `horner4_bst4` with `fmul + full-rate fma.bst4.src12`."""
    pat = re.compile(
        r"  (%\w+) = call <4 x float> @llvm\.musa\.mul\.f\.bst4\.src1\(float ([^,]+), <4 x float> ([^)]+)\)\n"
        r"  (%\w+) = call <4 x float> @llvm\.musa\.fma\.f\.bst4\.src012\(<4 x float> ([^,]+), <4 x float> ([^,]+), <4 x float> \1\)\n"
    )
    def repl(m):
        shc, chi, shv, pv, gt, scv = m.groups()
        return (
            f"  {shc} = fmul <4 x float> {gt}, {scv}\n"
            f"  {pv} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {chi}, <4 x float> {shv}, <4 x float> {shc})\n"
        )
    out, n = pat.subn(repl, ir_txt)
    assert n >= 1, "patch_kill_p1_src012: no Pass-1 src012 pattern matched"
    return out


def patch_sup4_b0_skip9w(ir_txt: str) -> str:
    """Wrap `b0` (`%w0T`) in `sup_m4` with `if (tid < 288)` (skips unused padding channels 72..95, bit-exact!)."""
    i_ent = ir_txt.index("entry:")
    i_w0t = ir_txt.index("%w0T", i_ent)
    i_sy1 = ir_txt.rindex("syncthreads", i_ent, i_w0t)
    i_start = ir_txt.index("\n", i_sy1) + 1
    i_sy2 = ir_txt.index("syncthreads", i_w0t)
    i_end = ir_txt.rindex("\n", 0, i_sy2) + 1
    guard = (
        "  %_b0s_t = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()\n"
        "  %_b0s_ok = icmp ult i32 %_b0s_t, 288\n"
        "  br i1 %_b0s_ok, label %b0_sk_go, label %b0_sk_dn\n"
        "b0_sk_go:\n"
    )
    end_blk = "  br label %b0_sk_dn\nb0_sk_dn:\n"
    return ir_txt[:i_start] + guard + ir_txt[i_start:i_end] + end_blk + ir_txt[i_end:]


def patch_rfr_b0_skip9w(ir_txt: str) -> str:
    """Wrap `b0` (`%w0T`) in `emit_rfr_v17_fprep_ir` with `if (tid < 288)` (58r/0B/5b, err=0.00e+00 bit-exact!)."""
    i_b1rs = ir_txt.index("b1_rs:")
    i_b0_start = ir_txt.index("\n", ir_txt.index("syncthreads", i_b1rs)) + 1
    i_b0rs = ir_txt.index("b0_rs:")
    i_b0_sync_line = ir_txt.rindex("\n", 0, ir_txt.index("syncthreads", i_b0rs)) + 1
    i_b0_end = ir_txt.index("\n", i_b0_sync_line) + 1
    b0_body = ir_txt[i_b0_start:i_b0_sync_line]
    sync_line = ir_txt[i_b0_sync_line:i_b0_end]
    guard = (
        "  %b0sk_t = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()\n"
        "  %b0sk_c = icmp ult i32 %b0sk_t, 288\n"
        "  br i1 %b0sk_c, label %b0sk_go, label %b0sk_dn\n"
        "b0sk_go:\n"
        + b0_body
        + "  br label %b0sk_dn\n"
        "b0sk_dn:\n"
        + sync_line
    )
    return ir_txt[:i_b0_start] + guard + ir_txt[i_b0_end:]


def patch_sup_m12_ha_c3(ir_txt: str, u72: int = 6, u96: int = 6, pf_w: int = 2, pf_x: int = 2) -> str:
    """Upgrade `emit_sup_m12_2g_t4_ir` (`R=3`) MLP with `compact3` hoist + `bias_after=True` + `b0_skip9w` (99r/0B/3b, bit-exact!)."""
    R, OFF_BUFA, stride_buf = 3, 2240, 96 * 16
    ir = MtgpuIR("_m12ha")
    ir.lines = []
    ir._id = 96000
    zero = f32_lit(0.0)

    def _raw():
        tt = ir.tid_x()
        mg = ir.iand(tt, "3"); ks = ir.iand(ir.ilshr(tt, "2"), "3"); cg = ir.ilshr(tt, "4")
        m0 = ir.ishl(mg, "2"); wid = ir.ilshr(tt, "5"); csub = ir.iand(cg, "1")
        wlo = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        cout = ir.iadd(ir.ishl(cg, "2"), ks)
        return tt, mg, ks, cg, m0, wid, csub, wlo, cout

    _, _, ks0, _, m0_0, wid0, _, wlo0, cout0 = _raw()
    h_my = ir.iadd(ir.ishl(cout0, "4"), m0_0)
    h_xb = ir.iadd(ir.ishl(ks0, "4"), m0_0)
    h_wb96 = ir.iadd(ir.imul(wid0, str(24 * 32)), wlo0)

    def pack_r(vals):
        v = "undef"
        for i in range(R):
            nv = ir.tmp("vpk"); ir.emit(f"  {nv} = insertelement <4 x float> {v}, float {vals[i]}, i32 {i}"); v = nv
        nv = ir.tmp("vpk"); ir.emit(f"  {nv} = insertelement <4 x float> {v}, float {zero}, i32 3"); return nv

    def st_my_v(buf: int, vec: str, sync: bool = True):
        p = ir.tmp("vsm")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_BUFA + buf * stride_buf), h_my)}")
        ir.emit(f"  store <4 x float> {vec}, ptr addrspace(3) {p}, align 16")
        if sync:
            ir.syncthreads()

    def ld_my_v(buf: int) -> str:
        p, v = ir.tmp("vlmp"), ir.tmp("vlm")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_BUFA + buf * stride_buf), h_my)}")
        ir.emit(f"  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
        return v

    def ld_b1(ptr: str):
        return ir.ld_g(ptr, ir.zext64(ir.ilshr(h_my, "4")))

    def vadd_s(s, v):
        rv = ir.tmp("vas"); ir.emit(f"  {rv} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {s}, <4 x float> {v})"); return rv
    def vmul_s(s, v):
        rv = ir.tmp("vms"); ir.emit(f"  {rv} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {s}, <4 x float> {v})"); return rv
    def vadd_v(a, b):
        rv = ir.tmp("vav"); ir.emit(f"  {rv} = call <4 x float> @llvm.musa.add.f.bst4.src01(<4 x float> {a}, <4 x float> {b})"); return rv
    def vmul_v(a, b):
        rv = ir.tmp("vmv"); ir.emit(f"  {rv} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {a}, <4 x float> {b})"); return rv

    def vec_silu_dsilu(z_v: str):
        arg = vmul_s(f32_lit(-1.4426950408889634), z_v)
        ex = ir.tmp("ve"); ir.emit(f"  {ex} = call <4 x float> @llvm.musa.exp2.f.bst4(<4 x float> {arg})")
        p1 = vadd_s(f32_lit(1.0), ex)
        sig = ir.tmp("vsig"); ir.emit(f"  {sig} = call <4 x float> @llvm.musa.rcp.f.bst4(<4 x float> {p1})")
        sv = vmul_v(z_v, sig)
        nsig = ir.tmp("vns"); ir.emit(f"  {nsig} = fneg <4 x float> {sig}")
        om = vadd_s(f32_lit(1.0), nsig)
        one_v = f"<4 x float> <float {f32_lit(1.0)}, float {f32_lit(1.0)}, float {f32_lit(1.0)}, float {f32_lit(1.0)}>"
        inn = ir.tmp("vin"); ir.emit(f"  {inn} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {z_v}, <4 x float> {om}, {one_v})")
        return sv, vmul_v(sig, inn)

    def mm(tag: str, w_arg: str, K: int, src_buf: int):
        sb_m = OFF_BUFA + src_buf * stride_buf
        chunk = K // 4
        ue = u72 if K == 72 else u96
        n_iters = chunk // ue
        if K == 96:
            wb0 = ir.zext64(h_wb96)
        else:
            _, _, _, _, _, w_id, _, w_lane_off, _ = _raw()
            wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        xoff0 = ir.iadd(str(sb_m), h_xb)
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp, itn = f"%{tag}_it", f"%{tag}_itn"
        wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"
        xop, xon = f"%{tag}_xo", f"%{tag}_xon"
        ap = [f"%{tag}_p{r}" for r in range(R)]; an = [f"%{tag}_n{r}" for r in range(R)]
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        for r in range(R):
            ir.emit(f"  {ap[r]} = phi <4 x float> [ zeroinitializer, %{tag}_pre ], [ {an[r]}, %{tag}_lp ]")
        def ld_wv(u_i):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 32}")
            v = ir.tmp("wpv"); ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16"); return v
        def ld_xv(u_i):
            return _ld_s4(ir, xop if u_i == 0 else ir.iadd(xop, str(u_i * 64)))[:R]
        cur = list(ap)
        pw = min(pf_w, ue); px = min(pf_x, ue)
        wbuf = {k: ld_wv(k) for k in range(pw)}
        xbuf = {k: ld_xv(k) for k in range(px)}
        for u in range(ue):
            if u + pw < ue: wbuf[u + pw] = ld_wv(u + pw)
            if u + px < ue: xbuf[u + px] = ld_xv(u + px)
            xs = xbuf[u]; nxt = []
            for r in range(R):
                ov = an[r] if u == ue - 1 else ir.tmp("av")
                ir.emit(f"  {ov} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {xs[r]}, <4 x float> {wbuf[u]}, <4 x float> {cur[r]})")
                nxt.append(ov)
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {ue * 32}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {ue * 64}\n  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x()
        b0 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "2"), "1"), "0")
        b1 = ir.icmp("ne", ir.iand(ir.ilshr(t2, "3"), "1"), "0")
        out_r = []
        for r in range(R):
            e = _extract4_v7(ir, an[r])
            p0 = ir.fadd(ir.sel(b0, e[1], e[0]), ir.shfl_xor_f32(ir.sel(b0, e[0], e[1]), "4"))
            p2 = ir.fadd(ir.sel(b0, e[3], e[2]), ir.shfl_xor_f32(ir.sel(b0, e[2], e[3]), "4"))
            out_r.append(ir.fadd(ir.sel(b1, p2, p0), ir.shfl_xor_f32(ir.sel(b1, p0, p2), "8")))
        return pack_r(out_r)

    mv0 = mm("l0", "%w0", 72, 0); z0 = vadd_s(ld_b1("%b0"), mv0)
    h0, ds0 = vec_silu_dsilu(z0); st_my_v(1, h0, False); st_my_v(2, ds0, True)
    mv1 = mm("l1", "%w1", 96, 1); z1 = vadd_s(ld_b1("%b1"), mv1)
    s1, ds1 = vec_silu_dsilu(z1); st_my_v(0, vadd_v(ld_my_v(1), s1), False); st_my_v(3, ds1, True)
    mv2 = mm("l2", "%w2", 96, 0); z2 = vadd_s(ld_b1("%b2"), mv2)
    _, ds2 = vec_silu_dsilu(z2); st_my_v(1, vmul_s(ld_b1("%w3"), ds2), True)
    mb2 = mm("b2", "%w2T", 96, 1); dh1 = vadd_s(ld_b1("%w3"), mb2)
    ds1r = ld_my_v(3); st_my_v(3, dh1, False); st_my_v(0, vmul_v(dh1, ds1r), True)
    t1 = mm("b1", "%w1T", 96, 0); st_my_v(1, vmul_v(vadd_v(ld_my_v(3), t1), ld_my_v(2)), True)
    ir.emit(f"  br i1 {ir.icmp('ult', ir.tid_x(), '288')}, label %b0_go, label %b0_dn\nb0_go:")
    st_my_v(0, mm("b0", "%w0T", 96, 1), False)
    ir.emit("  br label %b0_dn\nb0_dn:")
    ir.syncthreads()

    i_rf = ir_txt.index("rf2_s:")
    i_start = ir_txt.index("\n", ir_txt.index("syncthreads", i_rf)) + 1
    i_b0 = ir_txt.index("b0_rs:")
    i_end = ir_txt.index("\n", ir_txt.index("syncthreads", i_b0)) + 1
    return ir_txt[:i_start] + "\n".join(ir.lines) + "\n" + ir_txt[i_end:]


def emit_2x4_ks2_mlp_ba(
    u72: int = 6, u96: int = 8, pf_w: int = 3, pf_x: int = 2,
    b0_skip: bool = True, OFF_BUFA: int = 2240,
) -> str:
    """Shared `bias_after=True` `2x4_ks2_bst4` 6-layer MLP (`cgmajor` `W[24, K//2, 2, 4]`, 4 shfl/layer, stays `79r/4b` on G06-L!)."""
    M = 16
    stride_buf = 96 * M
    ir = MtgpuIR("_k2ba")
    ir.lines = []
    ir._id = 98500
    tt = ir.tid_x()
    mg = ir.iand(tt, "7"); ks = ir.iand(ir.ilshr(tt, "3"), "1"); cg = ir.ilshr(tt, "4")
    m0 = ir.ishl(mg, "1")
    c_out0 = ir.iadd(ir.ishl(cg, "2"), ir.ishl(ks, "1"))
    my_base = ir.iadd(ir.ishl(c_out0, "4"), m0)
    x_base = ir.iadd(ir.ishl(ks, "4"), m0)
    b_sel = ir.icmp("ne", ks, "0")

    def pack4(vals):
        v = "undef"
        for i, x in enumerate(vals):
            nv = ir.tmp("pk"); ir.emit(f"  {nv} = insertelement <4 x float> {v}, float {x}, i32 {i}"); v = nv
        return v
    def pack2(a, b):
        v0, v1 = ir.tmp("p2a"), ir.tmp("p2b")
        ir.emit(f"  {v0} = insertelement <2 x float> undef, float {a}, i32 0")
        ir.emit(f"  {v1} = insertelement <2 x float> {v0}, float {b}, i32 1"); return v1
    def ld_s2v(off):
        p, v, e0, e1 = ir.tmp("p2"), ir.tmp("v2"), ir.tmp("e0"), ir.tmp("e1")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off}")
        ir.emit(f"  {v} = load <2 x float>, ptr addrspace(3) {p}, align 8")
        ir.emit(f"  {e0} = extractelement <2 x float> {v}, i32 0")
        ir.emit(f"  {e1} = extractelement <2 x float> {v}, i32 1"); return e0, e1
    def st_s2v(off, a, b):
        p = ir.tmp("sp2")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off}")
        ir.emit(f"  store <2 x float> {pack2(a, b)}, ptr addrspace(3) {p}, align 8")
    def st_my4(buf, v4, sync=True):
        e = _extract4_v7(ir, v4); bo = OFF_BUFA + buf * stride_buf
        st_s2v(ir.iadd(str(bo), my_base), e[0], e[1])
        st_s2v(ir.iadd(str(bo + M), my_base), e[2], e[3])
        if sync:
            ir.syncthreads()
    def ld_my4(buf):
        bo = OFF_BUFA + buf * stride_buf
        a0, a1 = ld_s2v(ir.iadd(str(bo), my_base))
        b0, b1 = ld_s2v(ir.iadd(str(bo + M), my_base))
        return pack4([a0, a1, b0, b1])
    def ld_b_pair(ptr):
        p, v2, sv = ir.tmp("bp2"), ir.tmp("bv2"), ir.tmp("b4v")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {ptr}, i64 {ir.zext64(c_out0)}")
        ir.emit(f"  {v2} = load <2 x float>, ptr addrspace(1) {p}, align 8")
        ir.emit(f"  {sv} = shufflevector <2 x float> {v2}, <2 x float> undef, <4 x i32> <i32 0, i32 0, i32 1, i32 1>"); return sv
    def vadd_s(s, v): rv = ir.tmp("vas"); ir.emit(f"  {rv} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {s}, <4 x float> {v})"); return rv
    def vmul_s(s, v): rv = ir.tmp("vms"); ir.emit(f"  {rv} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {s}, <4 x float> {v})"); return rv
    def vadd_v(a, b): rv = ir.tmp("vav"); ir.emit(f"  {rv} = call <4 x float> @llvm.musa.add.f.bst4.src01(<4 x float> {a}, <4 x float> {b})"); return rv
    def vmul_v(a, b): rv = ir.tmp("vmv"); ir.emit(f"  {rv} = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {a}, <4 x float> {b})"); return rv
    def vec_silu_dsilu(z_v):
        arg = vmul_s(f32_lit(-1.4426950408889634), z_v)
        ex = ir.tmp("ve"); ir.emit(f"  {ex} = call <4 x float> @llvm.musa.exp2.f.bst4(<4 x float> {arg})")
        p1 = vadd_s(f32_lit(1.0), ex)
        sig = ir.tmp("vsig"); ir.emit(f"  {sig} = call <4 x float> @llvm.musa.rcp.f.bst4(<4 x float> {p1})")
        sv = vmul_v(z_v, sig); nsig = ir.tmp("vns"); ir.emit(f"  {nsig} = fneg <4 x float> {sig}")
        om = vadd_s(f32_lit(1.0), nsig)
        one_v = f"<4 x float> <float {f32_lit(1.0)}, float {f32_lit(1.0)}, float {f32_lit(1.0)}, float {f32_lit(1.0)}>"
        inn = ir.tmp("vin"); ir.emit(f"  {inn} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {z_v}, <4 x float> {om}, {one_v})")
        return sv, vmul_v(sig, inn)

    def mm(tag, w_arg, K, src_buf):
        chunk = K // 2; ue = u72 if K == 72 else u96; n_iters = chunk // ue
        wb0 = ir.zext64(ir.iadd(ir.imul(cg, str(chunk * 8)), ir.ishl(ks, "2")))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")
        xoff0 = ir.iadd(str(OFF_BUFA + src_buf * stride_buf), x_base)
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp, itn = f"%{tag}_it", f"%{tag}_itn"; wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"; xop, xon = f"%{tag}_xo", f"%{tag}_xon"
        ap = [f"%{tag}_p{r}" for r in range(2)]; an = [f"%{tag}_n{r}" for r in range(2)]
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        for r in range(2):
            ir.emit(f"  {ap[r]} = phi <4 x float> [ zeroinitializer, %{tag}_pre ], [ {an[r]}, %{tag}_lp ]")
        def ld_wv(u_i):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 8}")
            v = ir.tmp("wpv"); ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16"); return v
        def ld_xv(u_i):
            return ld_s2v(xop if u_i == 0 else ir.iadd(xop, str(u_i * 32)))
        cur = list(ap); pw = min(pf_w, ue); px = min(pf_x, ue)
        wbuf = {k: ld_wv(k) for k in range(pw)}; xbuf = {k: ld_xv(k) for k in range(px)}
        for u in range(ue):
            if u + pw < ue: wbuf[u + pw] = ld_wv(u + pw)
            if u + px < ue: xbuf[u + px] = ld_xv(u + px)
            xs = xbuf[u]; nxt = []
            for r in range(2):
                ov = an[r] if u == ue - 1 else ir.tmp("av")
                ir.emit(f"  {ov} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {xs[r]}, <4 x float> {wbuf[u]}, <4 x float> {cur[r]})")
                nxt.append(ov)
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {ue * 8}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {ue * 32}\n  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        c0s, c1s = [], []
        for r in range(2):
            e = _extract4_v7(ir, an[r])
            s0 = ir.fadd(ir.sel(b_sel, e[2], e[0]), ir.shfl_xor_f32(ir.sel(b_sel, e[0], e[2]), "8"))
            s1 = ir.fadd(ir.sel(b_sel, e[3], e[1]), ir.shfl_xor_f32(ir.sel(b_sel, e[1], e[3]), "8"))
            c0s.append(s0); c1s.append(s1)
        return pack4([c0s[0], c0s[1], c1s[0], c1s[1]])

    mv0 = mm("l0", "%w0", 72, 0); z0 = vadd_v(ld_b_pair("%b0"), mv0)
    h0, ds0 = vec_silu_dsilu(z0); st_my4(1, h0, False); st_my4(2, ds0, True)
    mv1 = mm("l1", "%w1", 96, 1); z1 = vadd_v(ld_b_pair("%b1"), mv1)
    s1, ds1 = vec_silu_dsilu(z1); st_my4(0, vadd_v(ld_my4(1), s1), False); st_my4(3, ds1, True)
    mv2 = mm("l2", "%w2", 96, 0); z2 = vadd_v(ld_b_pair("%b2"), mv2)
    _, ds2 = vec_silu_dsilu(z2); st_my4(1, vmul_v(ld_b_pair("%w3"), ds2), True)
    mb2 = mm("b2", "%w2T", 96, 1); dh1 = vadd_v(ld_b_pair("%w3"), mb2)
    ds1r = ld_my4(3); st_my4(3, dh1, False); st_my4(0, vmul_v(dh1, ds1r), True)
    t1 = mm("b1", "%w1T", 96, 0); st_my4(1, vmul_v(vadd_v(ld_my4(3), t1), ld_my4(2)), True)
    if b0_skip:
        ir.emit(f"  br i1 {ir.icmp('ult', cg, '18')}, label %b0_go, label %b0_skdn\nb0_go:")
        st_my4(0, mm("b0", "%w0T", 96, 1), False)
        ir.emit("  br label %b0_skdn\nb0_skdn:")
    else:
        st_my4(0, mm("b0", "%w0T", 96, 1), False)
    ir.syncthreads()
    return "\n".join(ir.lines) + "\n"


def emit_sup_m16_s_k2_ir(fn_name: str, no_self: bool = True) -> tuple[str, int, int]:
    """`G06-L` (`M=16, split_s0=True`) upgraded with `bias_after=True 2x4_ks2_bst4` (`79r/0B/4b/SM`, `-1.94/-1.91 us`!)."""
    ir0, nth, sm = emit_sup_m16_v16_ir(fn_name, split_s0=True, u72=3, u96=4, pf_w=2, pf_x=2)
    if no_self:
        ir0 = patch_sup16_noself_ir(ir0)
    ir0 = patch_pf_lds2(patch_sup_trim_roba_g4(patch_sup16_del_rf0_racefree(ir0), 16, 2240, 3776, 1216, 366))
    i_rf = ir0.index("rf2_s:")
    i_s = ir0.index("\n", ir0.index("syncthreads", i_rf)) + 1
    i_b0 = ir0.index("b0_rs:")
    i_e = ir0.index("\n", ir0.index("syncthreads", i_b0)) + 1
    return ir0[:i_s] + emit_2x4_ks2_mlp_ba(6, 8, 3, 2, True, 2240) + ir0[i_e:], nth, sm


def emit_p2s_v15_pf_ir(
    fn_name: str,
    e_split: int = 4,
    skip_self_br: bool = True,
    block_threads: int = 128,
) -> tuple[str, int, int]:
    """`166r/0B/6b` software-pipelined `eb_cont` Pass-2 (`A01-L -2.60 us`, `A08-L -0.88..-1.01 us`, zero `writeonly %force` UB!)."""
    apb = block_threads // e_split
    sh = {2: "1", 4: "2", 8: "3", 16: "4", 32: "5"}[e_split]
    dm_off = 256
    smem_bytes = (dm_off + apb * 44) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    args = [
        "ptr addrspace(1) readonly %ltype", "ptr addrspace(1) readonly %act_aos",
        "ptr addrspace(1) readonly %act_edge", "ptr addrspace(1) readonly %act_cnt",
        "ptr addrspace(1) readonly %sp_t4", "ptr addrspace(1) readonly %pf_t4",
        "ptr addrspace(1) readonly %dm_aos", "ptr addrspace(1) %force",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x()
    zero32 = f32_lit(0.0); s3l = f32_lit(S3)

    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi, pfin = ir.tmp("pfi"), ir.tmp("pfin")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, %entry ], [ {pfin}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_b, label %pf_e\npf_b:")
    ir.st_s(pfi, ir.ld_g("%pf_t4", ir.sext64(pfi)))
    ir.emit(f"  {pfin} = add nuw nsw i32 {pfi}, {block_threads}\n  br label %pf_lp\npf_e:")

    la = ir.ilshr(tid, sh); lane = ir.iand(tid, str(e_split - 1))
    atom = ir.iadd(ir.imul(bid, str(apb)), la); a64 = ir.sext64(atom)
    ok = ir.icmp("slt", atom, "%N"); sa64 = ir.sel(ok, a64, "0", "i64")
    a_dm_g = ir.imul(sa64, "48", "i64"); dmi_base = ir.iadd(str(dm_off), ir.imul(la, "44"))
    ir.emit(f"  br i1 {ok}, label %dmi_go, label %dmi_e\ndmi_go:")
    if e_split >= 16:
        ir.emit(f"  br i1 {ir.icmp('ult', lane, '11')}, label %dmi_g1, label %dmi_e\ndmi_g1:")
        l4 = ir.ishl(lane, "2")
        _st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4), "i64")))
    elif e_split == 8:
        l4_0 = ir.ishl(lane, "2")
        _st_s4(ir, ir.iadd(dmi_base, l4_0), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4_0), "i64")))
        ir.emit(f"  br i1 {ir.icmp('ult', lane, '3')}, label %dmi_g2, label %dmi_e\ndmi_g2:")
        l4_1 = ir.ishl(ir.iadd(lane, "8"), "2")
        _st_s4(ir, ir.iadd(dmi_base, l4_1), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4_1), "i64")))
    elif e_split == 4:
        for rep in range(3):
            if rep == 2:
                ir.emit(f"  br i1 {ir.icmp('ult', lane, '3')}, label %dmi_g2, label %dmi_e\ndmi_g2:")
            l4 = ir.ishl(lane if rep == 0 else ir.iadd(lane, str(rep * 4)), "2")
            _st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4), "i64")))
    else:
        for rep in range(6):
            if rep == 5:
                ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %dmi_g2, label %dmi_e\ndmi_g2:")
            l4 = ir.ishl(lane if rep == 0 else ir.iadd(lane, str(rep * 2)), "2")
            _st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4), "i64")))
    ir.emit("  br label %dmi_e\ndmi_e:")
    ir.syncthreads()

    ti = ir.ld_g("%ltype", sa64, "i32", 4)
    cnt = ir.sel(ok, ir.ld_g("%act_cnt", sa64, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64")
    tiK = ir.imul(ti, "%K"); nb_m1 = ir.isub("%N_BINS", "1"); inv_h2 = ir.fmul(f32_lit(2.0), "%inv_h")

    def bst4(sc_f, v_a, v_c):
        rv = ir.tmp("b4"); ir.emit(f"  {rv} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {sc_f}, <4 x float> {v_a}, <4 x float> {v_c})"); return rv
    def vscale(sc_f, v_a):
        s0, sv, rv = ir.tmp("sp0"), ir.tmp("spv"), ir.tmp("vsc")
        ir.emit(f"  {s0} = insertelement <4 x float> undef, float {sc_f}, i32 0")
        ir.emit(f"  {sv} = shufflevector <4 x float> {s0}, <4 x float> undef, <4 x i32> zeroinitializer")
        ir.emit(f"  {rv} = fmul <4 x float> {sv}, {v_a}"); return rv
    def vmul(a, b): rv = ir.tmp("vm"); ir.emit(f"  {rv} = fmul <4 x float> {a}, {b}"); return rv
    def vadd(a, b): rv = ir.tmp("va"); ir.emit(f"  {rv} = fadd <4 x float> {a}, {b}"); return rv
    def vneg(a): rv = ir.tmp("vn"); ir.emit(f"  {rv} = fneg <4 x float> {a}"); return rv
    def hsum4(v): e = _extract4_v7(ir, v); return ir.fadd(ir.fadd(e[0], e[1]), ir.fadd(e[2], e[3]))

    ir.emit(f"  br i1 {ir.icmp('slt', lane, cnt)}, label %pro, label %ld0\npro:")
    e0_idx = ir.iadd(row_base, ir.sext64(lane), "i64")
    pk0 = ir.ld_g("%act_aos", e0_idx, "i32", 4)
    ae0 = _ld_g4_v(ir, "%act_edge", ir.ishl(e0_idx, "2", "i64"))
    ir.emit("  br label %lh\nlh:")
    k_phi, k_next = ir.tmp("k"), ir.tmp("kn")
    pk_p, pk_n = ir.tmp("pkp"), ir.tmp("pkn")
    ae_p, ae_n = ir.tmp("aep"), ir.tmp("aen")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %pro ], [ {k_next}, %eb_cont ]")
    ir.emit(f"  {pk_p} = phi i32 [ {pk0}, %pro ], [ {pk_n}, %eb_cont ]")
    ir.emit(f"  {ae_p} = phi <4 x float> [ {ae0}, %pro ], [ {ae_n}, %eb_cont ]")
    ap = [ir.tmp(f"f{c}") for c in range(3)]
    an = [ir.tmp(f"fn{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {ap[c]} = phi float [ {zero32}, %pro ], [ {an[c]}, %eb_cont ]")

    ux, uy, uz, r = _extract4_v7(ir, ae_p)
    j = ir.iand(pk_p, "8388607"); j64 = ir.zext64(j); tj = ir.ilshr(pk_p, "23")
    inv_r = ir.frcp(r); s_env = ir.fmul(r, f32_lit(INV_RC)); u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env); u3 = ir.fmul(u2, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi); s2e = ir.fmul(s_env, s_env)
    dchi_dr = ir.fmul(ir.fmul(f32_lit(DCHI_COEF), ir.fmul(s2e, s2e)), u3)
    rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf)
    k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32"); t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_ij = ir.imul(ir.iadd(tiK, tj), "16"); pb_ji = ir.imul(ir.iadd(ir.imul(tj, "%K"), ti), "16")
    sb_base = ir.imul(ir.sext64(k_bin), "32", "i64"); jb_g = ir.imul(j64, "48", "i64")

    jd0, jdp, _, _ = ir.ld_g4("%dm_aos", jb_g)
    dE_dchi = ir.fma(
        ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ir.fadd(ir.ld_s(ir.iadd(dmi_base, "1")), jdp),
        ir.fmul(ir.fmul(f32_lit(2.0), chi), ir.fadd(ir.ld_s(dmi_base), jd0)),
    )
    t15 = ir.fmul(f32_lit(1.5), t); t2ih = ir.fmul(inv_h2, t)
    d1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "20", "i64"))
    d2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "24", "i64"))
    d3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "28", "i64"))
    dgt1 = bst4(t2ih, bst4(t15, d3v, d2v), vscale("%inv_h", d1v))
    sci1 = _ld_s4_v(ir, ir.iadd(pb_ij, "8")); shi1 = _ld_s4_v(ir, ir.iadd(pb_ij, "12"))
    scj1 = _ld_s4_v(ir, ir.iadd(pb_ji, "8")); shj1 = _ld_s4_v(ir, ir.iadd(pb_ji, "12"))
    is0_47 = _ld_s4_v(ir, ir.iadd(dmi_base, "8")); js0_47 = _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "8", "i64"))
    dE_dr_phi = hsum4(vmul(dgt1, vadd(vmul(is0_47, sci1), vmul(js0_47, scj1))))
    dE_dchi = ir.fadd(dE_dchi, hsum4(vadd(vmul(is0_47, shi1), vmul(js0_47, shj1))))

    c0v = _ld_g4_v(ir, "%sp_t4", sb_base)
    c1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "4", "i64"))
    c2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "8", "i64"))
    c3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "12", "i64"))
    gt0 = bst4(t, bst4(t, bst4(t, c3v, c2v), c1v), c0v)
    dgt0 = bst4(t2ih, bst4(t15, c3v, c2v), vscale("%inv_h", c1v))
    sci0 = _ld_s4_v(ir, pb_ij); shi0 = _ld_s4_v(ir, ir.iadd(pb_ij, "4"))
    scj0 = _ld_s4_v(ir, pb_ji); shj0 = _ld_s4_v(ir, ir.iadd(pb_ji, "4"))
    pi_v = bst4(chi, shi0, vmul(gt0, sci0)); dpi_v = bst4(dchi_dr, shi0, vmul(dgt0, sci0))
    pj_v = bst4(chi, shj0, vmul(gt0, scj0)); dpj_v = bst4(dchi_dr, shj0, vmul(dgt0, scj0))
    is0_03 = _ld_s4_v(ir, ir.iadd(dmi_base, "4")); js0_03 = _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "4", "i64"))
    dE_dr_phi = ir.fadd(dE_dr_phi, hsum4(vadd(vmul(is0_03, dpi_v), vmul(js0_03, dpj_v))))
    pic_v = vscale(chi, pi_v); dpic_v = bst4(dchi_dr, pi_v, vscale(chi, dpi_v))
    pjc_v = vscale(chi, pj_v); dpjc_v = bst4(dchi_dr, pj_v, vscale(chi, dpj_v))
    dE_dr = ir.fma(dE_dchi, dchi_dr, dE_dr_phi)

    # Software-pipelined `before_i` prefetch of next active edge (keeps `166r/0B/6b`!)
    kn_v = ir.iadd(k_phi, str(e_split))
    has_n = ir.icmp("slt", kn_v, cnt)
    ksafe = ir.sel(has_n, kn_v, k_phi, "i32")
    e_n = ir.iadd(row_base, ir.sext64(ksafe), "i64")
    pk_v = ir.ld_g("%act_aos", e_n, "i32", 4)
    ae_v = _ld_g4_v(ir, "%act_edge", ir.ishl(e_n, "2", "i64"))

    def contract_8rows(load_row_fn, l1_neg: bool):
        sx = ir.fmul(s3l, ux); sy = ir.fmul(s3l, uy); sz = ir.fmul(s3l, uz)
        nsy = ir.fneg(sy); u3z = ir.fmul(f32_lit(3.0), uz)
        lb3 = ir.fmul(sx, uy); lb4 = ir.fmul(sy, uz)
        lb5 = ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5))
        lb6 = ir.fmul(sx, uz); lb7 = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))
        r0, r1, r2 = load_row_fn(0), load_row_fn(1), load_row_fn(2)
        if l1_neg:
            gx, gy, gz = vneg(r0), vneg(r1), vneg(r2)
            ar = bst4(ir.fneg(uz), r2, bst4(ir.fneg(uy), r1, vscale(ir.fneg(ux), r0)))
        else:
            gx, gy, gz = r0, r1, r2
            ar = bst4(uz, r2, bst4(uy, r1, vscale(ux, r0)))
        r3 = load_row_fn(3); ar = bst4(lb3, r3, ar); gx = bst4(sy, r3, gx); gy = bst4(sx, r3, gy)
        r4 = load_row_fn(4); ar = bst4(lb4, r4, ar); gy = bst4(sz, r4, gy); gz = bst4(sy, r4, gz)
        r5 = load_row_fn(5); ar = bst4(lb5, r5, ar); gz = bst4(u3z, r5, gz)
        r6 = load_row_fn(6); ar = bst4(lb6, r6, ar); gx = bst4(sz, r6, gx); gz = bst4(sx, r6, gz)
        r7 = load_row_fn(7); ar = bst4(lb7, r7, ar); gx = bst4(sx, r7, gx); gy = bst4(nsy, r7, gy)
        return ar, gx, gy, gz

    ar_i, gxi_v, gyi_v, gzi_v = contract_8rows(lambda r_i: _ld_s4_v(ir, ir.iadd(dmi_base, str(12 + r_i * 4))), False)
    ar_j, gxj_v, gyj_v, gzj_v = contract_8rows(lambda r_i: _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, str(12 + r_i * 4), "i64")), True)
    dE_dr = ir.fadd(dE_dr, hsum4(vadd(vmul(ar_i, dpic_v), vmul(ar_j, dpjc_v))))
    g_ux = hsum4(vadd(vmul(gxi_v, pic_v), vmul(gxj_v, pjc_v)))
    g_uy = hsum4(vadd(vmul(gyi_v, pic_v), vmul(gyj_v, pjc_v)))
    g_uz = hsum4(vadd(vmul(gzi_v, pic_v), vmul(gzj_v, pjc_v)))

    scale_u = ir.fma(ir.fneg(ir.dot3(g_ux, g_uy, g_uz, ux, uy, uz)), inv_r, dE_dr)
    ex = ir.fma(scale_u, ux, ir.fmul(g_ux, inv_r))
    ey = ir.fma(scale_u, uy, ir.fmul(g_uy, inv_r))
    ez = ir.fma(scale_u, uz, ir.fmul(g_uz, inv_r))
    upd = [ir.fadd(ap[0], ex), ir.fadd(ap[1], ey), ir.fadd(ap[2], ez)]

    j3 = ir.imul(j64, "3", "i64")
    if skip_self_br:
        for sub_c, ev in enumerate((ex, ey, ez)):
            pj_ptr = ir.tmp("pj")
            idx_j = j3 if sub_c == 0 else ir.iadd(j3, str(sub_c), "i64")
            ir.emit(f"  {pj_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_j}")
            ir.emit(f"  %oa_{sub_c} = atomicrmw fadd ptr addrspace(1) {pj_ptr}, float {ir.fneg(ev)} monotonic, align 4")
    else:
        ir.emit(f"  br i1 {ir.icmp('ne', j, atom)}, label %atj, label %ate\natj:")
        for sub_c, ev in enumerate((ex, ey, ez)):
            pj_ptr = ir.tmp("pj")
            idx_j = j3 if sub_c == 0 else ir.iadd(j3, str(sub_c), "i64")
            ir.emit(f"  {pj_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_j}")
            ir.emit(f"  %oa_{sub_c} = atomicrmw fadd ptr addrspace(1) {pj_ptr}, float {ir.fneg(ev)} monotonic, align 4")
        ir.emit("  br label %ate\nate:")

    ir.emit(f"  br i1 {has_n}, label %eb_cont, label %ld_pre\neb_cont:")
    ir.emit(f"  {k_next} = add i32 {kn_v}, 0")
    ir.emit(f"  {pk_n} = add i32 {pk_v}, 0")
    ir.emit(f"  {ae_n} = fadd <4 x float> {ae_v}, zeroinitializer")
    for c in range(3):
        ir.emit(f"  {an[c]} = fadd float {upd[c]}, {zero32}")
    ir.emit("  br label %lh\nld_pre:\n  br label %ld\nld0:\n  br label %ld\nld:")
    af = [ir.tmp(f"ff{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {af[c]} = phi float [ {zero32}, %ld0 ], [ {upd[c]}, %ld_pre ]")
    s_red = [_shfl_sum_n(ir, af[c], e_split) for c in range(3)]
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


# ==============================================================================
# Stage-2 v16 Dual-Machine Verified Emitters & Surgical IR Passes
# (100% 0B spill, strict IEEE FP32/FP64, zero writeonly %force UB, zero scratch/)
# ==============================================================================


def emit_p1_v26_fi32_ir(fn_name: str, no_self: bool = True, trim_lvl: int = 2) -> tuple[str, int, int]:
    """`p1_v20_l2a64_str` upgraded with `elk_cont` software-pipelined `kway=4` `nbr_aos` prefetch
    + 32-bit inner-loop index arithmetic (`rb32 = sa32 * CAP`, `e32`, `j<<2`, `k_bin<<5` -> 1 `zext64`).
    149r/0B/6b/SM, tx=14,912 B, bit-exact (`0.00e+00`, `dAC=0`). Guard `N * CAP < 256,000,000` in C++!
    """
    lanes, apb = 2, 64
    block_threads = lanes * apb
    cell_s_off = 256
    act_s_off = 272
    mom_s_off = 336
    smem_bytes = (mom_s_off + (apb // 16) * 672 + 16) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_tbl", "ptr addrspace(1) readonly %pf_tbl",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %act_aos",
        "ptr addrspace(1) writeonly %act_edge", "ptr addrspace(1) writeonly %act_cnt",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid, bid = ir.tid_x(), ir.ctaid_x()
    zero, s3l = f32_lit(0.0), f32_lit(S3)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    pf_b = ir.ishl(tid, "2")
    ir.emit(f"  br i1 {ir.icmp('ult', pf_b, pf_len)}, label %pf_cp, label %pf_e\npf_cp:")
    pgp, pv, psp = ir.tmp("pgp"), ir.tmp("pv"), ir.tmp("psp")
    ir.emit(f"  {pgp} = getelementptr float, ptr addrspace(1) %pf_tbl, i64 {ir.zext64(pf_b)}")
    ir.emit(f"  {pv} = load <4 x float>, ptr addrspace(1) {pgp}, align 16")
    ir.emit(f"  {psp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {pf_b}")
    ir.emit(f"  store <4 x float> {pv}, ptr addrspace(3) {psp}, align 16\n  br label %pf_e\npf_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc, label %lce\nlc:")
    ir.st_s(ir.iadd(str(cell_s_off), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %lce\nlce:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(apb))}, label %za, label %zae\nza:")
    ir.st_s(ir.iadd(str(act_s_off), tid), "0", "i32", 4)
    ir.emit("  br label %zae\nzae:")
    ir.syncthreads()

    la = ir.ilshr(tid, "1")
    lane = ir.iand(tid, "1")
    atom = ir.iadd(ir.ishl(bid, "6"), la)
    ok_init = ir.icmp("slt", atom, "%N")
    sa32 = ir.sel(ok_init, atom, "0", "i32")
    cnt = ir.sel(ok_init, ir.ld_g("%nbr_cnt", ir.zext64(sa32), "i32", 4), "0", "i32")
    rb32 = ir.imul(sa32, "%CAP")
    xi_r, yi_r, zi_r, ti_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(sa32, "2")))
    tiK_r = ir.imul(ir.bitcast(ti_f, "float", "i32"), "%K")
    nb_m1_h = ir.isub("%N_BINS", "1") if trim_lvl < 2 else None
    cf = lambda k: ir.ld_s_const(cell_s_off + k)

    def nbr_off(k_i32):
        return ir.zext64(ir.iadd(rb32, k_i32))

    def emit_active_body(tag, j_v, tj_f_v, dx_v, dy_v, dz_v, r2_v, cur_a, out_a, pred_skip, next_lbl):
        ir.emit(f"{tag}_eb:")
        r = ir.fsqrt(ir.fadd(r2_v, f32_lit(1e-14)))
        inv_r = ir.frcp(r)
        ux, uy, uz = ir.fmul(dx_v, inv_r), ir.fmul(dy_v, inv_r), ir.fmul(dz_v, inv_r)
        tj = ir.bitcast(tj_f_v, "float", "i32")
        at_u = ir.iadd(ir.ishl(ir.ctaid_x(), "6"), ir.ilshr(ir.tid_x(), "1")) if trim_lvl >= 2 else atom
        la_u = ir.ilshr(ir.tid_x(), "1") if trim_lvl >= 2 else la
        px_h = ir.tmp("px")
        ir.emit(f"  {px_h} = xor i32 {at_u}, {j_v}")
        kh_v = ir.tmp("kh")
        ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j_v, at_u)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
        cond_cp = kh_v if no_self else ir.ior(ir.icmp("eq", j_v, at_u), kh_v, "i1")
        ir.emit(f"  br i1 {cond_cp}, label %{tag}_cp, label %{tag}_cpe\n{tag}_cp:")
        pa, sl = ir.tmp("pac"), ir.tmp("asl")
        ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(act_s_off), la_u)}")
        ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
        e32 = ir.iadd(rb32, sl)
        ir.st_g("%act_aos", ir.zext64(e32), ir.ior(j_v, ir.ishl(tj, "23"), "i32"), "i32", 4)
        _st_g4(ir, "%act_edge", ir.zext64(ir.ishl(e32, "2")), ux, uy, uz, r)
        ir.emit(f"  br label %{tag}_cpe\n{tag}_cpe:")
        s_env = ir.fmul(r, f32_lit(INV_RC))
        u_env = ir.fsub(f32_lit(1.0), s_env)
        u2 = ir.fmul(u_env, u_env)
        poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
        chi = ir.fmul(ir.fmul(u2, u2), poly)
        chi2 = ir.fmul(chi, chi)
        rf = ir.fmul(r, "%inv_h")
        kb = ir.fptosi32(rf)
        nb_m1 = nb_m1_h if nb_m1_h is not None else ir.isub("%N_BINS", "1")
        k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
        t = ir.fsub(rf, ir.sitofp32(k_bin))
        pb_b = ir.imul(ir.iadd(tiK_r, tj), "16")
        sb32 = ir.ishl(k_bin, "5")
        upd = [None] * 42
        upd[0] = ir.fadd(cur_a[0], chi2)
        upd[1] = ir.fma(chi2, chi2, cur_a[1])
        for c in range(4, 8):
            c0, c1, c2, c3 = ir.ld_g4("%sp_tbl", ir.zext64(ir.iadd(sb32, str(c * 4))))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
            sc, shv = _ld_s2(ir, ir.iadd(pb_b, str(c * 2)))
            upd[2 + c] = ir.fadd(cur_a[2 + c], ir.fma(gt, sc, ir.fmul(shv, chi)))
        for c in range(4):
            c0, c1, c2, c3 = ir.ld_g4("%sp_tbl", ir.zext64(sb32 if c == 0 else ir.iadd(sb32, str(c * 4))))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
            sc, shv = _ld_s2(ir, pb_b if c == 0 else ir.iadd(pb_b, str(c * 2)))
            p = ir.fma(gt, sc, ir.fmul(shv, chi))
            upd[2 + c] = ir.fadd(cur_a[2 + c], p)
            pc = ir.fmul(p, chi)
            upd[10 + 0 * 4 + c] = ir.fma(ux, pc, cur_a[10 + 0 * 4 + c])
            upd[10 + 1 * 4 + c] = ir.fma(uy, pc, cur_a[10 + 1 * 4 + c])
            upd[10 + 2 * 4 + c] = ir.fma(uz, pc, cur_a[10 + 2 * 4 + c])
            s3pc = ir.fmul(s3l, pc)
            upd[10 + 3 * 4 + c] = ir.fma(ir.fmul(ux, uy), s3pc, cur_a[10 + 3 * 4 + c])
            upd[10 + 4 * 4 + c] = ir.fma(ir.fmul(uy, uz), s3pc, cur_a[10 + 4 * 4 + c])
            upd[10 + 5 * 4 + c] = ir.fma(ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5)), pc, cur_a[10 + 5 * 4 + c])
            upd[10 + 6 * 4 + c] = ir.fma(ir.fmul(ux, uz), s3pc, cur_a[10 + 6 * 4 + c])
            upd[10 + 7 * 4 + c] = ir.fma(ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy))), s3pc, cur_a[10 + 7 * 4 + c])
        ir.emit(f"  br label %{next_lbl}\n{next_lbl}:")
        for c in range(42):
            ir.emit(f"  {out_a[c]} = phi float [ {cur_a[c]}, %{pred_skip} ], [ {upd[c]}, %{tag}_cpe ]")

    ir.emit(f"  br i1 {ir.icmp('slt', ir.iadd(lane, '6'), cnt)}, label %prok, label %tl0\nprok:")
    pk0s = [ir.ld_g("%nbr_aos", nbr_off(lane if s == 0 else ir.iadd(lane, str(s * 2))), "i32", 4) for s in range(4)]
    ir.emit("  br label %lhk\nlhk:")
    kp, kn = ir.tmp("k"), ir.tmp("kn")
    pkp = [ir.tmp(f"pkp{s}") for s in range(4)]
    pkn = [ir.tmp(f"pkn{s}") for s in range(4)]
    a_stages = [[ir.tmp(f"a{s}_{c}") for c in range(42)] for s in range(5)]
    ir.emit(f"  {kp} = phi i32 [ {lane}, %prok ], [ {kn}, %elk_cont ]")
    for s in range(4):
        ir.emit(f"  {pkp[s]} = phi i32 [ {pk0s[s]}, %prok ], [ {pkn[s]}, %elk_cont ]")
    for c in range(42):
        ir.emit(f"  {a_stages[0][c]} = phi float [ {zero}, %prok ], [ {a_stages[4][c]}, %elk_cont ]")
    js = [ir.iand(pk, "8388607") for pk in pkp]
    pos_js = [ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(jv, "2"))) for jv in js]
    kn_v = ir.iadd(kp, "8")
    has_nk = ir.icmp("slt", ir.iadd(kn_v, "6"), cnt)
    ks_pf = ir.sel(has_nk, kn_v, kp, "i32")
    pkn_v = [ir.ld_g("%nbr_aos", nbr_off(ks_pf if s == 0 else ir.iadd(ks_pf, str(s * 2))), "i32", 4) for s in range(4)]
    for s in range(4):
        pred_lbl = "lhk" if s == 0 else f"em_{s - 1}"
        next_lbl = f"em_{s}"
        pk = pkp[s]
        xj, yj, zj, tj_f = pos_js[s]
        sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
        syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
        szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
        dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi_r)
        dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi_r)
        dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi_r)
        r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
        cond = ir.fcmp("olt", r2, f32_lit(36.0)) if no_self else ir.iand(ir.fcmp("ogt", r2, zero), ir.fcmp("olt", r2, f32_lit(36.0)), "i1")
        ir.emit(f"  br i1 {cond}, label %h{s}_eb, label %{next_lbl}")
        emit_active_body(f"h{s}", js[s], tj_f, dx, dy, dz, r2, a_stages[s], a_stages[s + 1], pred_lbl, next_lbl)
    ir.emit(f"  br i1 {has_nk}, label %elk_cont, label %tl_from_k\nelk_cont:")
    ir.emit(f"  {kn} = add i32 {kn_v}, 0")
    for s in range(4):
        ir.emit(f"  {pkn[s]} = add i32 {pkn_v[s]}, 0")
    ir.emit("  br label %lhk\ntl0:\n  br label %tl_j\ntl_from_k:\n  br label %tl_j\ntl_j:")
    kp_tl = ir.tmp("kptl")
    a_tl = [ir.tmp(f"atl{c}") for c in range(42)]
    ir.emit(f"  {kp_tl} = phi i32 [ {lane}, %tl0 ], [ {kn_v}, %tl_from_k ]")
    for c in range(42):
        ir.emit(f"  {a_tl[c]} = phi float [ {zero}, %tl0 ], [ {a_stages[4][c]}, %tl_from_k ]")
    ir.emit("  br label %tl_lp\ntl_lp:")
    ktp, ktn = ir.tmp("kt"), ir.tmp("ktn")
    ir.emit(f"  {ktp} = phi i32 [ {kp_tl}, %tl_j ], [ {ktn}, %tl_em ]")
    atp = [ir.tmp(f"atp{c}") for c in range(42)]
    atn = [ir.tmp(f"atn{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {atp[c]} = phi float [ {a_tl[c]}, %tl_j ], [ {atn[c]}, %tl_em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ktp, cnt)}, label %tl_el, label %ld\ntl_el:")
    pkt = ir.ld_g("%nbr_aos", nbr_off(ktp), "i32", 4)
    jt = ir.iand(pkt, "8388607")
    xjt, yjt, zjt, tjt_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(jt, "2")))
    sxft = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkt, "23"), "7"), "3"))
    syft = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkt, "26"), "7"), "3"))
    szft = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkt, "29"), "7"), "3"))
    dxt = ir.fsub(ir.fma(szft, cf(6), ir.fma(syft, cf(3), ir.fma(sxft, cf(0), xjt))), xi_r)
    dyt = ir.fsub(ir.fma(szft, cf(7), ir.fma(syft, cf(4), ir.fma(sxft, cf(1), yjt))), yi_r)
    dzt = ir.fsub(ir.fma(szft, cf(8), ir.fma(syft, cf(5), ir.fma(sxft, cf(2), zjt))), zi_r)
    r2t = ir.dot3(dxt, dyt, dzt, dxt, dyt, dzt)
    condt = ir.fcmp("olt", r2t, f32_lit(36.0)) if no_self else ir.iand(ir.fcmp("ogt", r2t, zero), ir.fcmp("olt", r2t, f32_lit(36.0)), "i1")
    ir.emit(f"  br i1 {condt}, label %ht_eb, label %tl_em")
    emit_active_body("ht", jt, tjt_f, dxt, dyt, dzt, r2t, atp, atn, "tl_el", "tl_em")
    ir.emit(f"  {ktn} = add nuw nsw i32 {ktp}, 2\n  br label %tl_lp\nld:")
    rv = [_shfl_sum_n(ir, atp[c], 2) for c in range(42)]
    t_end, b_end = ir.tid_x(), ir.ctaid_x()
    la_e, ln_e = ir.ilshr(t_end, "1"), ir.iand(t_end, "1")
    at_e = ir.iadd(ir.ishl(b_end, "6"), la_e)
    ir.emit(f"  br i1 {ir.icmp('eq', ln_e, '0')}, label %wb_s, label %wb_se\nwb_s:")
    ir.emit(f"  br i1 {ir.icmp('slt', at_e, '%N')}, label %st_ac, label %st_ace\nst_ac:")
    ir.st_g("%act_cnt", ir.zext64(at_e), ir.ld_s(ir.iadd(str(act_s_off), la_e), "i32", 4), "i32", 4)
    ir.emit("  br label %st_ace\nst_ace:")
    sb_o = ir.imul(ir.ilshr(la_e, "4"), "672")
    sa_o = ir.iand(la_e, "15")
    base_s = ir.iadd(str(mom_s_off), ir.iadd(sb_o, sa_o))
    for c in range(42):
        ir.st_s(ir.iadd(base_s, str(c * 16)), rv[c])
    ir.emit("  br label %wb_se\nwb_se:")
    ir.syncthreads()
    n_f4 = 4 * 168
    bb = ir.imul(ir.zext64(b_end), str(n_f4 * 4), "i64")
    for p_i in range(0, n_f4, 128):
        ti_f4 = t_end if p_i == 0 else ir.iadd(t_end, str(p_i))
        if p_i + 128 > n_f4:
            ir.emit(f"  br i1 {ir.icmp('ult', ti_f4, str(n_f4))}, label %gf_{p_i}, label %dn\ngf_{p_i}:")
        q = ir.ishl(ti_f4, "2")
        sp, vv, gp = ir.tmp("sp"), ir.tmp("vv"), ir.tmp("gp")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(q, str(mom_s_off))}")
        ir.emit(f"  {vv} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
        ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.iadd(bb, ir.zext64(q), 'i64')}")
        ir.emit(f"  store <4 x float> {vv}, ptr addrspace(1) {gp}, align 16")
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def emit_p2s_v16_trim_ir(
    fn_name: str,
    e_split: int = 4,
    skip_self_br: bool = True,
    row_i32: bool = False,
    block_threads: int = 128,
    interleave_j: bool = False,
) -> tuple[str, int, int]:
    """Dual-machine verified v16 Pass-2 symmetric force kernel (zero `writeonly %force` UB, 0B spill):
    - 128-bit vectorized `pf_t4` copy + software-pipelined edge prefetch (`eb_cont`)
    - Base-only 32-bit `j*48`, `k_bin<<5`, `j*3` -> 1 `zext64` (preserves `-mtgpu-enable-lsu-imm-offset`!)
    - Late `inv_r = rcp(r)` + post-loop `atom/ok` recompute (`row_i32=False` wins e4/e8/e16-M/e32; `row_i32=True` wins e16-S/G06-M!)
    Guard `N * 48 < 2e9 && N * CAP < 256e6` in C++!
    """
    apb = block_threads // e_split
    sh = {2: "1", 4: "2", 8: "3", 16: "4", 32: "5"}[e_split]
    dm_off = 256
    smem_bytes = (dm_off + apb * 44) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    args = [
        "ptr addrspace(1) readonly %ltype", "ptr addrspace(1) readonly %act_aos",
        "ptr addrspace(1) readonly %act_edge", "ptr addrspace(1) readonly %act_cnt",
        "ptr addrspace(1) readonly %sp_t4", "ptr addrspace(1) readonly %pf_t4",
        "ptr addrspace(1) readonly %dm_aos", "ptr addrspace(1) %force",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero32 = f32_lit(0.0)
    s3l = f32_lit(S3)

    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    pf_b = ir.ishl(tid, "2")
    ir.emit(f"  br i1 {ir.icmp('ult', pf_b, pf_len)}, label %pf.copy, label %pf_e\npf.copy:")
    p_src, p_val, p_dst = ir.tmp("pfs"), ir.tmp("pfv"), ir.tmp("pfd")
    ir.emit(f"  {p_src} = getelementptr float, ptr addrspace(1) %pf_t4, i64 {ir.zext64(pf_b)}")
    ir.emit(f"  {p_val} = load <4 x float>, ptr addrspace(1) {p_src}, align 16")
    ir.emit(f"  {p_dst} = getelementptr float, ptr addrspace(3) @global_smem, i32 {pf_b}")
    ir.emit(f"  store <4 x float> {p_val}, ptr addrspace(3) {p_dst}, align 16\n  br label %pf_e\npf_e:")

    la = ir.ilshr(tid, sh)
    lane = ir.iand(tid, str(e_split - 1))
    atom0 = ir.iadd(ir.imul(bid, str(apb)), la)
    ok0 = ir.icmp("slt", atom0, "%N")
    sa32 = ir.sel(ok0, atom0, "0", "i32")
    dmi_base = ir.iadd(str(dm_off), ir.imul(la, "44"))
    if row_i32:
        a_dm32 = ir.imul(sa32, "48")
        def _dm_off(l4_v):
            return ir.zext64(ir.iadd(a_dm32, l4_v))
    else:
        sa64 = ir.sext64(sa32)
        a_dm_g = ir.imul(sa64, "48", "i64")
        def _dm_off(l4_v):
            return ir.iadd(a_dm_g, ir.zext64(l4_v), "i64")
    ir.emit(f"  br i1 {ok0}, label %dmi_go, label %dmi_e\ndmi_go:")
    if e_split >= 16:
        ir.emit(f"  br i1 {ir.icmp('ult', lane, '11')}, label %dmi_g1, label %dmi_e\ndmi_g1:")
        l4 = ir.ishl(lane, "2")
        _st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", _dm_off(l4)))
    elif e_split == 8:
        l4_0 = ir.ishl(lane, "2")
        _st_s4(ir, ir.iadd(dmi_base, l4_0), *ir.ld_g4("%dm_aos", _dm_off(l4_0)))
        ir.emit(f"  br i1 {ir.icmp('ult', lane, '3')}, label %dmi_g2, label %dmi_e\ndmi_g2:")
        l4_1 = ir.ishl(ir.iadd(lane, "8"), "2")
        _st_s4(ir, ir.iadd(dmi_base, l4_1), *ir.ld_g4("%dm_aos", _dm_off(l4_1)))
    elif e_split == 4:
        for rep in range(3):
            if rep == 2:
                ir.emit(f"  br i1 {ir.icmp('ult', lane, '3')}, label %dmi_g2, label %dmi_e\ndmi_g2:")
            l4 = ir.ishl(lane if rep == 0 else ir.iadd(lane, str(rep * 4)), "2")
            _st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", _dm_off(l4)))
    ir.emit("  br label %dmi_e\ndmi_e:")
    ir.syncthreads()

    if row_i32:
        ti = ir.ld_g("%ltype", ir.zext64(sa32), "i32", 4)
        cnt = ir.sel(ok0, ir.ld_g("%act_cnt", ir.zext64(sa32), "i32", 4), "0", "i32")
        rb32 = ir.imul(sa32, "%CAP")
    else:
        ti = ir.ld_g("%ltype", sa64, "i32", 4)
        cnt = ir.sel(ok0, ir.ld_g("%act_cnt", sa64, "i32", 4), "0", "i32")
        row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64")

    def bst4(sc_f, v_a, v_c):
        rv = ir.tmp("b4")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {sc_f}, <4 x float> {v_a}, <4 x float> {v_c})")
        return rv

    def vscale(sc_f, v_a):
        s0, sv, rv = ir.tmp("sp0"), ir.tmp("spv"), ir.tmp("vsc")
        ir.emit(f"  {s0} = insertelement <4 x float> undef, float {sc_f}, i32 0")
        ir.emit(f"  {sv} = shufflevector <4 x float> {s0}, <4 x float> undef, <4 x i32> zeroinitializer")
        ir.emit(f"  {rv} = fmul <4 x float> {sv}, {v_a}")
        return rv

    def vmul(a, b):
        rv = ir.tmp("vm")
        ir.emit(f"  {rv} = fmul <4 x float> {a}, {b}")
        return rv

    def vadd(a, b):
        rv = ir.tmp("va")
        ir.emit(f"  {rv} = fadd <4 x float> {a}, {b}")
        return rv

    def vneg(a):
        rv = ir.tmp("vn")
        ir.emit(f"  {rv} = fneg <4 x float> {a}")
        return rv

    def hsum4(v):
        e = _extract4_v7(ir, v)
        return ir.fadd(ir.fadd(e[0], e[1]), ir.fadd(e[2], e[3]))

    ir.emit(f"  br i1 {ir.icmp('slt', lane, cnt)}, label %pro, label %ld0\npro:")
    if row_i32:
        e0_32 = ir.iadd(rb32, lane)
        pk0 = ir.ld_g("%act_aos", ir.zext64(e0_32), "i32", 4)
        ae0 = _ld_g4_v(ir, "%act_edge", ir.zext64(ir.ishl(e0_32, "2")))
    else:
        e0_idx = ir.iadd(row_base, ir.sext64(lane), "i64")
        pk0 = ir.ld_g("%act_aos", e0_idx, "i32", 4)
        ae0 = _ld_g4_v(ir, "%act_edge", ir.ishl(e0_idx, "2", "i64"))
    ir.emit("  br label %lh\nlh:")
    k_phi, k_next = ir.tmp("k"), ir.tmp("kn")
    pk_p, pk_n = ir.tmp("pkp"), ir.tmp("pkn")
    ae_p, ae_n = ir.tmp("aep"), ir.tmp("aen")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %pro ], [ {k_next}, %eb_cont ]")
    ir.emit(f"  {pk_p} = phi i32 [ {pk0}, %pro ], [ {pk_n}, %eb_cont ]")
    ir.emit(f"  {ae_p} = phi <4 x float> [ {ae0}, %pro ], [ {ae_n}, %eb_cont ]")
    ap = [ir.tmp(f"f{c}") for c in range(3)]
    an = [ir.tmp(f"fn{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {ap[c]} = phi float [ {zero32}, %pro ], [ {an[c]}, %eb_cont ]")

    ux, uy, uz, r = _extract4_v7(ir, ae_p)
    j = ir.iand(pk_p, "8388607")
    tj = ir.ilshr(pk_p, "23")
    jb_g = ir.zext64(ir.imul(j, "48"))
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
    nb1 = ir.isub("%N_BINS", "1")
    k_bin = ir.sel(ir.icmp("slt", kb, nb1), kb, nb1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    tiK = ir.imul(ti, "%K")
    pb_ij = ir.imul(ir.iadd(tiK, tj), "16")
    pb_ji = ir.imul(ir.iadd(ir.imul(tj, "%K"), ti), "16")
    sb_base = ir.zext64(ir.ishl(k_bin, "5"))

    jd0, jdp, _, _ = ir.ld_g4("%dm_aos", jb_g)
    dE_dchi = ir.fma(
        ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ir.fadd(ir.ld_s(ir.iadd(dmi_base, "1")), jdp),
        ir.fmul(ir.fmul(f32_lit(2.0), chi), ir.fadd(ir.ld_s(dmi_base), jd0)),
    )
    t15 = ir.fmul(f32_lit(1.5), t)
    t2ih = ir.fmul(ir.fmul(f32_lit(2.0), "%inv_h"), t)
    d1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "20", "i64"))
    d2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "24", "i64"))
    d3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "28", "i64"))
    dgt1 = bst4(t2ih, bst4(t15, d3v, d2v), vscale("%inv_h", d1v))
    sci1 = _ld_s4_v(ir, ir.iadd(pb_ij, "8"))
    shi1 = _ld_s4_v(ir, ir.iadd(pb_ij, "12"))
    scj1 = _ld_s4_v(ir, ir.iadd(pb_ji, "8"))
    shj1 = _ld_s4_v(ir, ir.iadd(pb_ji, "12"))
    is0_47 = _ld_s4_v(ir, ir.iadd(dmi_base, "8"))
    js0_47 = _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "8", "i64"))
    dE_dr_phi = hsum4(vmul(dgt1, vadd(vmul(is0_47, sci1), vmul(js0_47, scj1))))
    dE_dchi = ir.fadd(dE_dchi, hsum4(vadd(vmul(is0_47, shi1), vmul(js0_47, shj1))))

    c0v = _ld_g4_v(ir, "%sp_t4", sb_base)
    c1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "4", "i64"))
    c2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "8", "i64"))
    c3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "12", "i64"))
    gt0 = bst4(t, bst4(t, bst4(t, c3v, c2v), c1v), c0v)
    dgt0 = bst4(t2ih, bst4(t15, c3v, c2v), vscale("%inv_h", c1v))
    sci0 = _ld_s4_v(ir, pb_ij)
    shi0 = _ld_s4_v(ir, ir.iadd(pb_ij, "4"))
    scj0 = _ld_s4_v(ir, pb_ji)
    shj0 = _ld_s4_v(ir, ir.iadd(pb_ji, "4"))
    pi_v = bst4(chi, shi0, vmul(gt0, sci0))
    dpi_v = bst4(dchi_dr, shi0, vmul(dgt0, sci0))
    pj_v = bst4(chi, shj0, vmul(gt0, scj0))
    dpj_v = bst4(dchi_dr, shj0, vmul(dgt0, scj0))
    is0_03 = _ld_s4_v(ir, ir.iadd(dmi_base, "4"))
    js0_03 = _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "4", "i64"))
    dE_dr_phi = ir.fadd(dE_dr_phi, hsum4(vadd(vmul(is0_03, dpi_v), vmul(js0_03, dpj_v))))
    pic_v = vscale(chi, pi_v)
    dpic_v = bst4(dchi_dr, pi_v, vscale(chi, dpi_v))
    pjc_v = vscale(chi, pj_v)
    dpjc_v = bst4(dchi_dr, pj_v, vscale(chi, dpj_v))
    dE_dr = ir.fma(dE_dchi, dchi_dr, dE_dr_phi)

    kn_v = ir.iadd(k_phi, str(e_split))
    has_n = ir.icmp("slt", kn_v, cnt)
    ksafe = ir.sel(has_n, kn_v, k_phi, "i32")
    if row_i32:
        e_n32 = ir.iadd(rb32, ksafe)
        pk_v = ir.ld_g("%act_aos", ir.zext64(e_n32), "i32", 4)
        ae_v = _ld_g4_v(ir, "%act_edge", ir.zext64(ir.ishl(e_n32, "2")))
    else:
        e_n = ir.iadd(row_base, ir.sext64(ksafe), "i64")
        pk_v = ir.ld_g("%act_aos", e_n, "i32", 4)
        ae_v = _ld_g4_v(ir, "%act_edge", ir.ishl(e_n, "2", "i64"))

    def contract_8rows(load_row_fn, l1_neg: bool):
        sx = ir.fmul(s3l, ux)
        sy = ir.fmul(s3l, uy)
        sz = ir.fmul(s3l, uz)
        nsy = ir.fneg(sy)
        u3z = ir.fmul(f32_lit(3.0), uz)
        lb3 = ir.fmul(sx, uy)
        lb4 = ir.fmul(sy, uz)
        lb5 = ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5))
        lb6 = ir.fmul(sx, uz)
        lb7 = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))
        r0, r1, r2 = load_row_fn(0), load_row_fn(1), load_row_fn(2)
        if l1_neg:
            gx, gy, gz = vneg(r0), vneg(r1), vneg(r2)
            ar = bst4(ir.fneg(uz), r2, bst4(ir.fneg(uy), r1, vscale(ir.fneg(ux), r0)))
        else:
            gx, gy, gz = r0, r1, r2
            ar = bst4(uz, r2, bst4(uy, r1, vscale(ux, r0)))
        r3 = load_row_fn(3); ar = bst4(lb3, r3, ar); gx = bst4(sy, r3, gx); gy = bst4(sx, r3, gy)
        r4 = load_row_fn(4); ar = bst4(lb4, r4, ar); gy = bst4(sz, r4, gy); gz = bst4(sy, r4, gz)
        r5 = load_row_fn(5); ar = bst4(lb5, r5, ar); gz = bst4(u3z, r5, gz)
        r6 = load_row_fn(6); ar = bst4(lb6, r6, ar); gx = bst4(sz, r6, gx); gz = bst4(sx, r6, gz)
        r7 = load_row_fn(7); ar = bst4(lb7, r7, ar); gx = bst4(sx, r7, gx); gy = bst4(nsy, r7, gy)
        return ar, gx, gy, gz

    if interleave_j:
        sx = ir.fmul(s3l, ux)
        sy = ir.fmul(s3l, uy)
        sz = ir.fmul(s3l, uz)
        nsy = ir.fneg(sy)
        u3z = ir.fmul(f32_lit(3.0), uz)
        lb3 = ir.fmul(sx, uy)
        lb4 = ir.fmul(sy, uz)
        lb5 = ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5))
        lb6 = ir.fmul(sx, uz)
        lb7 = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))
        ld_i = lambda r_i: _ld_s4_v(ir, ir.iadd(dmi_base, str(12 + r_i * 4)))
        ld_j = lambda r_i: _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, str(12 + r_i * 4), "i64"))
        rj = [ld_j(k) for k in range(3)]
        ri0, ri1, ri2 = ld_i(0), ld_i(1), ld_i(2)
        gxi_v, gyi_v, gzi_v = ri0, ri1, ri2
        ar_i = bst4(uz, ri2, bst4(uy, ri1, vscale(ux, ri0)))
        gxj_v, gyj_v, gzj_v = vneg(rj[0]), vneg(rj[1]), vneg(rj[2])
        ar_j = bst4(ir.fneg(uz), rj[2], bst4(ir.fneg(uy), rj[1], vscale(ir.fneg(ux), rj[0])))
        rj3 = ld_j(3); rj4 = ld_j(4)
        ri3 = ld_i(3); ar_i = bst4(lb3, ri3, ar_i); gxi_v = bst4(sy, ri3, gxi_v); gyi_v = bst4(sx, ri3, gyi_v)
        ri4 = ld_i(4); ar_i = bst4(lb4, ri4, ar_i); gyi_v = bst4(sz, ri4, gyi_v); gzi_v = bst4(sy, ri4, gzi_v)
        rj5 = ld_j(5); rj6 = ld_j(6); rj7 = ld_j(7)
        ar_j = bst4(lb3, rj3, ar_j); gxj_v = bst4(sy, rj3, gxj_v); gyj_v = bst4(sx, rj3, gyj_v)
        ar_j = bst4(lb4, rj4, ar_j); gyj_v = bst4(sz, rj4, gyj_v); gzj_v = bst4(sy, rj4, gzj_v)
        ri5 = ld_i(5); ar_i = bst4(lb5, ri5, ar_i); gzi_v = bst4(u3z, ri5, gzi_v)
        ri6 = ld_i(6); ar_i = bst4(lb6, ri6, ar_i); gxi_v = bst4(sz, ri6, gxi_v); gzi_v = bst4(sx, ri6, gzi_v)
        ri7 = ld_i(7); ar_i = bst4(lb7, ri7, ar_i); gxi_v = bst4(sx, ri7, gxi_v); gyi_v = bst4(nsy, ri7, gyi_v)
        ar_j = bst4(lb5, rj5, ar_j); gzj_v = bst4(u3z, rj5, gzj_v)
        ar_j = bst4(lb6, rj6, ar_j); gxj_v = bst4(sz, rj6, gxj_v); gzj_v = bst4(sx, rj6, gzj_v)
        ar_j = bst4(lb7, rj7, ar_j); gxj_v = bst4(sx, rj7, gxj_v); gyj_v = bst4(nsy, rj7, gyj_v)
    else:
        ar_i, gxi_v, gyi_v, gzi_v = contract_8rows(lambda r_i: _ld_s4_v(ir, ir.iadd(dmi_base, str(12 + r_i * 4))), False)
        ar_j, gxj_v, gyj_v, gzj_v = contract_8rows(lambda r_i: _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, str(12 + r_i * 4), "i64")), True)
    dE_dr = ir.fadd(dE_dr, hsum4(vadd(vmul(ar_i, dpic_v), vmul(ar_j, dpjc_v))))
    g_ux = hsum4(vadd(vmul(gxi_v, pic_v), vmul(gxj_v, pjc_v)))
    g_uy = hsum4(vadd(vmul(gyi_v, pic_v), vmul(gyj_v, pjc_v)))
    g_uz = hsum4(vadd(vmul(gzi_v, pic_v), vmul(gzj_v, pjc_v)))

    inv_r = ir.frcp(r)
    scale_u = ir.fma(ir.fneg(ir.dot3(g_ux, g_uy, g_uz, ux, uy, uz)), inv_r, dE_dr)
    ex = ir.fma(scale_u, ux, ir.fmul(g_ux, inv_r))
    ey = ir.fma(scale_u, uy, ir.fmul(g_uy, inv_r))
    ez = ir.fma(scale_u, uz, ir.fmul(g_uz, inv_r))
    upd = [ir.fadd(ap[0], ex), ir.fadd(ap[1], ey), ir.fadd(ap[2], ez)]

    j3 = ir.zext64(ir.imul(j, "3"))
    if skip_self_br:
        for sub_c, ev in enumerate((ex, ey, ez)):
            pj_ptr = ir.tmp("pj")
            idx_j = j3 if sub_c == 0 else ir.iadd(j3, str(sub_c), "i64")
            ir.emit(f"  {pj_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_j}")
            ir.emit(f"  %oa_{sub_c} = atomicrmw fadd ptr addrspace(1) {pj_ptr}, float {ir.fneg(ev)} monotonic, align 4")
    else:
        at_chk = ir.iadd(ir.imul(ir.ctaid_x(), str(apb)), ir.ilshr(ir.tid_x(), sh))
        ir.emit(f"  br i1 {ir.icmp('ne', j, at_chk)}, label %atj, label %ate\natj:")
        for sub_c, ev in enumerate((ex, ey, ez)):
            pj_ptr = ir.tmp("pj")
            idx_j = j3 if sub_c == 0 else ir.iadd(j3, str(sub_c), "i64")
            ir.emit(f"  {pj_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_j}")
            ir.emit(f"  %oa_{sub_c} = atomicrmw fadd ptr addrspace(1) {pj_ptr}, float {ir.fneg(ev)} monotonic, align 4")
        ir.emit("  br label %ate\nate:")

    ir.emit(f"  br i1 {has_n}, label %eb_cont, label %ld_pre\neb_cont:")
    ir.emit(f"  {k_next} = add i32 {kn_v}, 0\n  {pk_n} = add i32 {pk_v}, 0\n  {ae_n} = fadd <4 x float> {ae_v}, zeroinitializer")
    for c in range(3):
        ir.emit(f"  {an[c]} = fadd float {upd[c]}, {zero32}")
    ir.emit("  br label %lh\nld_pre:\n  br label %ld\nld0:\n  br label %ld\nld:")
    af = [ir.tmp(f"ff{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {af[c]} = phi float [ {zero32}, %ld0 ], [ {upd[c]}, %ld_pre ]")
    s_red = [_shfl_sum_n(ir, af[c], e_split) for c in range(3)]
    t_e, b_e = ir.tid_x(), ir.ctaid_x()
    la_e, ln_e = ir.ilshr(t_e, sh), ir.iand(t_e, str(e_split - 1))
    at_e = ir.iadd(ir.imul(b_e, str(apb)), la_e)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('slt', at_e, '%N'), ir.icmp('eq', ln_e, '0'), 'i1')}, label %sti, label %dn\nsti:")
    fb = ir.zext64(ir.imul(at_e, "3"))
    for c in range(3):
        pi_ptr = ir.tmp("pi")
        idx_i = fb if c == 0 else ir.iadd(fb, str(c), "i64")
        ir.emit(f"  {pi_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_i}")
        ir.emit(f"  %oi_{c} = atomicrmw fadd ptr addrspace(1) {pi_ptr}, float {s_red[c]} monotonic, align 4")
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def patch_sup_i32_sel(ir_txt: str, mode: str = "j") -> str:
    """Bit-exact (`0.00e+00`) selective 32-bit index pass for `sup_*` Pass-1 loops:
    - `mode='j'`: replaces `shl i64 (zext i32 %j), 2` -> `zext(shl i32 %j, 2)` (safe up to N <= 536M).
    - `mode='full'`: also converts `k_bin*32` and `sa*CAP + k/sl` (only use on `N <= 2688` kernels!).
    """
    if mode in ("j", "jk", "full"):
        p1 = re.compile(r"  (%\w+) = zext i32 (%\w+) to i64\n  (%\w+) = shl i64 \1, 2\n")
        ir_txt = p1.sub(
            lambda m: f"  {m.group(1)}_32 = shl nuw i32 {m.group(2)}, 2\n  {m.group(3)} = zext i32 {m.group(1)}_32 to i64\n",
            ir_txt,
        )
    if mode in ("jk", "full"):
        p2 = re.compile(r"  (%\w+) = sext i32 (%\w+) to i64\n  (%\w+) = mul i64 \1, 32\n")
        ir_txt = p2.sub(
            lambda m: f"  {m.group(3)}_32 = shl nuw nsw i32 {m.group(2)}, 5\n  {m.group(3)} = zext i32 {m.group(3)}_32 to i64\n",
            ir_txt,
        )
    if mode == "full":
        m_c64 = re.search(r"  (%\w+) = sext i32 %CAP to i64\n", ir_txt)
        if m_c64:
            c64 = m_c64.group(1)
            sext_map = dict(re.findall(r"  (%\w+) = sext i32 (%\w+) to i64\n", ir_txt))
            rbs = []
            p3 = re.compile(rf"  (%\w+) = mul i64 (%\w+), {re.escape(c64)}\n")
            def r3(m):
                rb64, sa64 = m.group(1), m.group(2)
                if sa64 not in sext_map:
                    return m.group(0)
                rb32 = f"{rb64}_32"
                rbs.append((rb64, rb32))
                return f"  {rb32} = mul nuw i32 {sext_map[sa64]}, %CAP\n  {rb64} = zext i32 {rb32} to i64\n"
            ir_txt = p3.sub(r3, ir_txt)
            for rb64, rb32 in rbs:
                pe = re.compile(rf"  (%\w+) = sext i32 (%\w+) to i64\n  (%\w+) = add i64 {re.escape(rb64)}, \1\n")
                es = []
                def re_fn(m, r32=rb32):
                    e32 = f"{m.group(3)}_32"
                    es.append((m.group(3), e32))
                    return f"  {e32} = add nuw i32 {r32}, {m.group(2)}\n  {m.group(3)} = zext i32 {e32} to i64\n"
                ir_txt = pe.sub(re_fn, ir_txt)
                for e64, e32 in es:
                    ps4 = re.compile(rf"  (%\w+) = shl i64 {re.escape(e64)}, 2\n")
                    ir_txt = ps4.sub(
                        lambda m, e32=e32: f"  {m.group(1)}_32 = shl nuw i32 {e32}, 2\n  {m.group(1)} = zext i32 {m.group(1)}_32 to i64\n",
                        ir_txt,
                    )
    return ir_txt


def patch_rfr_kill_silu_src012(ir_txt: str) -> str:
    """Replace half-rate `fma.f.bst4.src012(z_v, om, <1,1,1,1>)` in `rfr_v16_bt` SiLU with `mul.src01 + add.src1(1.0)`."""
    pat = re.compile(
        r"  (%\w+) = call <4 x float> @llvm\.musa\.fma\.f\.bst4\.src012\(<4 x float> (%\w+), <4 x float> (%\w+), <4 x float> <float (0x[0-9A-Fa-f]+), [^>]+>\)\n"
    )
    def repl(m):
        dst, zv, om, c1 = m.groups()
        return (
            f"  {dst}_m = call <4 x float> @llvm.musa.mul.f.bst4.src01(<4 x float> {zv}, <4 x float> {om})\n"
            f"  {dst} = call <4 x float> @llvm.musa.add.f.bst4.src1(float {c1}, <4 x float> {dst}_m)\n"
        )
    out, n = pat.subn(repl, ir_txt)
    assert n == 3, f"patch_rfr_kill_silu_src012: expected 3 replacements, got {n}"
    return out


def emit_sup_m12_2g_t4_bi32_ir(
    fn_name: str,
    u72: int = 6,
    u96: int = 4,
    pf_w: int = 2,
    pf_x: int = 2,
    no_self: bool = True,
) -> tuple[str, int, int]:
    """Stage-2 v17 `A01-M` (`1025..2016`) Superkernel (`87r/0B/3b/SM`, `tx=32,108 B`, `-1.81 us B2 / -1.91 us node1`!):
    Clean base-only 32-bit Pass-1 (`rb32 = sa32 * CAP`, `e32 = rb32 + sl`, `j<<2`, `k_bin<<5` -> 1 `zext64`)
    + exact `d0/inv0, d1/invp` write in `lo_sw:` + `patch_sup_m12_ha_c3` + `patch_rfr_kill_silu_src012`.
    Guard `N * CAP < 256,000,000` in C++!
    """
    ir_orig, nth, sm = emit_sup_m12_2g_t4_ir(
        fn_name, use_t4=True, split_s0=False, u72=u72, u96=u96, pf_w=pf_w, pf_x=pf_x, no_self=no_self
    )
    ir_orig = patch_sup_m12_ha_c3(ir_orig, u72=u72, u96=u96, pf_w=pf_w, pf_x=pf_x)
    i_lce = ir_orig.index("p1_lce:\n")
    i_p1_start = ir_orig.index("\n", ir_orig.index("syncthreads.lm()", i_lce)) + 1
    i_p1_sy = ir_orig.index("p1_sy:\n", i_p1_start)
    i_p1_end = ir_orig.index("\n", ir_orig.index("syncthreads.lm()", i_p1_sy)) + 1

    M, M_STR = 12, 16
    OFF_CELL, OFF_MOM, OFF_LT, OFF_ACT, OFF_CACHE = 496, 512, 1184, 1200, 1216
    ir = MtgpuIR("_p1b")
    ir.lines = []
    ir._id = 60000
    zero, s3l = f32_lit(0.0), f32_lit(S3)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    base_n = ir.imul(bid, str(M))
    cf = lambda k: ir.ld_s_const(OFF_CELL + k)

    def horner4_bst4(sb64, pb32, grp, t_val, chi_val):
        go = grp * 16
        c0 = _ld_g4_v(ir, "%sp_packed", sb64 if go == 0 else ir.iadd(sb64, str(go), "i64"))
        c1 = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb64, str(go + 4), "i64"))
        c2 = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb64, str(go + 8), "i64"))
        c3 = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb64, str(go + 12), "i64"))
        h1, h2, gt = ir.tmp("h1"), ir.tmp("h2"), ir.tmp("gt")
        ir.emit(f"  {h1} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {t_val}, <4 x float> {c3}, <4 x float> {c2})")
        ir.emit(f"  {h2} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {t_val}, <4 x float> {h1}, <4 x float> {c1})")
        ir.emit(f"  {gt} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {t_val}, <4 x float> {h2}, <4 x float> {c0})")
        po = grp * 8
        scv = _ld_s4_v(ir, pb32 if po == 0 else ir.iadd(pb32, str(po)))
        shv = _ld_s4_v(ir, ir.iadd(pb32, str(po + 4)))
        gm, pv = ir.tmp("gm"), ir.tmp("pv")
        ir.emit(f"  {gm} = fmul <4 x float> {gt}, {scv}")
        ir.emit(f"  {pv} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {chi_val}, <4 x float> {shv}, <4 x float> {gm})")
        return _extract4_v7(ir, pv)

    def emit_group(is_lo: bool):
        g = "lo" if is_lo else "hi"
        t_g = tid if is_lo else ir.isub(tid, "192")
        la_g = ir.ilshr(t_g, "4")
        ln_g = ir.iand(t_g, "15")
        col_g = _la12_to_col16(ir, la_g)
        at_g = ir.iadd(base_n, la_g)
        ok_g = ir.icmp("slt", at_g, "%N")
        sa32 = ir.sel(ok_g, at_g, "0", "i32")
        sa64 = ir.zext64(sa32)
        xg, yg, zg, tg_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(sa32, "2")))
        cnt_g = ir.sel(ok_g, ir.ld_g("%nbr_cnt", sa64, "i32", 4), "0", "i32")
        rb_g = ir.imul(sa32, "%CAP")
        tiK_g = ir.imul(ir.bitcast(tg_f, "float", "i32"), "%K")
        nb_m1 = ir.isub("%N_BINS", "1")
        n_acc = 22 if is_lo else 20
        if is_lo:
            ir.emit(f"  br i1 {ir.icmp('eq', ln_g, '0')}, label %st_lt, label %st_lte\nst_lt:")
            ir.st_s(ir.iadd(str(OFF_LT), col_g), tg_f)
            ir.emit("  br label %st_lte\nst_lte:")
        pre_lbl = "st_lte" if is_lo else "p1_hi"
        ir.emit(f"  br label %{g}_hdr\n{g}_hdr:")
        kp, kn = ir.tmp(f"k{g}"), ir.tmp(f"kn{g}")
        ap = [ir.tmp(f"a{g}_{c}") for c in range(n_acc)]
        an = [ir.tmp(f"an{g}_{c}") for c in range(n_acc)]
        ir.emit(f"  {kp} = phi i32 [ {ln_g}, %{pre_lbl} ], [ {kn}, %{g}_mrg ]")
        for c in range(n_acc):
            ir.emit(f"  {ap[c]} = phi float [ {zero}, %{pre_lbl} ], [ {an[c]}, %{g}_mrg ]")
        ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_g)}, label %{g}_ld, label %{g}_done\n{g}_ld:")
        pk = ir.ld_g("%nbr_aos", ir.zext64(ir.iadd(rb_g, kp)), "i32", 4)
        jv = ir.iand(pk, "8388607")
        xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(jv, "2")))
        sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
        syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
        szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
        dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xg)
        dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yg)
        dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zg)
        r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
        ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %{g}s_b, label %{g}_mrg\n{g}s_b:")
        r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
        inv_r = ir.frcp(r)
        ux, uy, uz = ir.fmul(dx, inv_r), ir.fmul(dy, inv_r), ir.fmul(dz, inv_r)
        tj = ir.bitcast(tj_f, "float", "i32")
        if is_lo:
            px_h = ir.tmp("px")
            ir.emit(f"  {px_h} = xor i32 {at_g}, {jv}")
            kh_v = ir.tmp("kh")
            ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', jv, at_g)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
            cond_cp = kh_v if no_self else ir.ior(ir.icmp("eq", jv, at_g), kh_v, "i1")
            ir.emit(f"  br i1 {cond_cp}, label %{g}s_cp, label %{g}s_cpe\n{g}s_cp:")
            pa, sl = ir.tmp("pac"), ir.tmp("asl")
            ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), col_g)}")
            ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
            e32 = ir.iadd(rb_g, sl)
            ir.st_g("%act_aos", ir.zext64(e32), ir.ior(jv, ir.ishl(tj, "23"), "i32"), "i32", 4)
            _st_g4(ir, "%act_edge", ir.zext64(ir.ishl(e32, "2")), ux, uy, uz, r)
            ir.emit(f"  br label %{g}s_cpe\n{g}s_cpe:")
            end_b = f"{g}s_cpe"
        else:
            end_b = f"{g}s_b"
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
        pb = ir.imul(ir.iadd(tiK_g, tj), "16")
        sb = ir.zext64(ir.ishl(k_bin, "5"))
        if is_lo:
            ul = [ir.fadd(ap[0], chi2), ir.fma(chi2, chi2, ap[1])] + [None] * 20
            p03 = horner4_bst4(sb, pb, 0, t, chi)
            for c in range(4):
                pc = ir.fmul(p03[c], chi)
                ul[2 + c] = ir.fadd(ap[2 + c], p03[c])
                ul[10 + c] = ir.fma(ux, pc, ap[10 + c])
                ul[14 + c] = ir.fma(uy, pc, ap[14 + c])
                ul[18 + c] = ir.fma(uz, pc, ap[18 + c])
            p47 = horner4_bst4(sb, pb, 1, t, chi)
            for c in range(4):
                ul[6 + c] = ir.fadd(ap[6 + c], p47[c])
            upd = ul
        else:
            b2h = [
                ir.fmul(s3l, ir.fmul(ux, uy)),
                ir.fmul(s3l, ir.fmul(uy, uz)),
                ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5)),
                ir.fmul(s3l, ir.fmul(ux, uz)),
                ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy))),
            ]
            p03h = horner4_bst4(sb, pb, 0, t, chi)
            pcs = [ir.fmul(p03h[c], chi) for c in range(4)]
            upd = [None] * 20
            for c in range(4):
                for m_i in range(5):
                    upd[m_i * 4 + c] = ir.fma(b2h[m_i], pcs[c], ap[m_i * 4 + c])
        ir.emit(f"  br label %{g}_mrg\n{g}_mrg:")
        for c in range(n_acc):
            ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %{g}_ld ], [ {upd[c]}, %{end_b} ]")
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 16\n  br label %{g}_hdr\n{g}_done:")
        reds = [_shfl_sum_n(ir, ap[c], 16) for c in range(n_acc)]
        ir.emit(f"  br i1 {ir.icmp('eq', ln_g, '0')}, label %{g}_sw, label %p1_sy\n{g}_sw:")
        if is_lo:
            d0 = ir.fsqrt(ir.fadd(reds[0], f32_lit(0.25)))
            d1 = ir.fsqrt(ir.fadd(reds[1], f32_lit(0.25)))
            ir.st_s(ir.iadd(str(OFF_MOM), col_g), d0)
            ir.st_s(ir.iadd(str(OFF_CACHE), col_g), ir.fdiv(f32_lit(1.0), d0))
            ir.st_s(ir.iadd(str(OFF_MOM + M_STR), col_g), d1)
            ir.st_s(ir.iadd(str(OFF_CACHE + M_STR), col_g), ir.fdiv(f32_lit(1.0), d1))
            for c in range(2, 22):
                ir.st_s(ir.iadd(str(OFF_MOM + c * M_STR), col_g), reds[c])
            ir.emit(f"  br i1 {ok_g}, label %lo_ac, label %p1_sy\nlo_ac:")
            ir.st_g("%act_cnt", sa64, ir.ld_s(ir.iadd(str(OFF_ACT), col_g), "i32", 4), "i32", 4)
        else:
            for c in range(20):
                ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * M_STR), col_g), reds[c])
        ir.emit("  br label %p1_sy")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '192')}, label %p1_lo, label %p1_hi\np1_lo:")
    emit_group(True)
    ir.emit("p1_hi:")
    emit_group(False)
    ir.emit("p1_sy:")
    ir.syncthreads()
    out_ir = ir_orig[:i_p1_start] + "\n".join(ir.lines) + "\n" + ir_orig[i_p1_end:]
    for d in sorted(ir.decls):
        if d not in out_ir:
            out_ir = out_ir.replace("define ", d + "\ndefine ", 1)
    return patch_rfr_kill_silu_src012(out_ir), nth, sm


# ==============================================================================
# Stage-2 v18 Self-Contained Emitters & IR Transforms (0B Spill, 0 UB, IEEE FP32)
# ==============================================================================


def patch_rev_horner(ir_txt: str) -> str:
    """Reverse `sp_packed` Horner load order (`c3, c2, c1, c0`) in `sup_m4` `t4` to save ~4 VGPRs (`80r/4b` on G06-M!)."""
    pat = re.compile(
        r"  (%\w+) = getelementptr float, ptr addrspace\(1\) %sp_packed, i64 (%\w+)\n"
        r"  (%\w+) = load <4 x float>, ptr addrspace\(1\) \1, align 16\n"
        r"  (%\w+) = add i64 \2, 4\n"
        r"  (%\w+) = getelementptr float, ptr addrspace\(1\) %sp_packed, i64 \4\n"
        r"  (%\w+) = load <4 x float>, ptr addrspace\(1\) \5, align 16\n"
        r"  (%\w+) = add i64 \2, 8\n"
        r"  (%\w+) = getelementptr float, ptr addrspace\(1\) %sp_packed, i64 \7\n"
        r"  (%\w+) = load <4 x float>, ptr addrspace\(1\) \8, align 16\n"
        r"  (%\w+) = add i64 \2, 12\n"
        r"  (%\w+) = getelementptr float, ptr addrspace\(1\) %sp_packed, i64 \10\n"
        r"  (%\w+) = load <4 x float>, ptr addrspace\(1\) \11, align 16\n"
    )

    def repl(m):
        g0, sb, v0, a1, g1, v1, a2, g2, v2, a3, g3, v3 = m.groups()
        return (
            f"  {a3} = add i64 {sb}, 12\n  {g3} = getelementptr float, ptr addrspace(1) %sp_packed, i64 {a3}\n  {v3} = load <4 x float>, ptr addrspace(1) {g3}, align 16\n"
            f"  {a2} = add i64 {sb}, 8\n  {g2} = getelementptr float, ptr addrspace(1) %sp_packed, i64 {a2}\n  {v2} = load <4 x float>, ptr addrspace(1) {g2}, align 16\n"
            f"  {a1} = add i64 {sb}, 4\n  {g1} = getelementptr float, ptr addrspace(1) %sp_packed, i64 {a1}\n  {v1} = load <4 x float>, ptr addrspace(1) {g1}, align 16\n"
            f"  {g0} = getelementptr float, ptr addrspace(1) %sp_packed, i64 {sb}\n  {v0} = load <4 x float>, ptr addrspace(1) {g0}, align 16\n"
        )

    return pat.sub(repl, ir_txt)


def patch_sup_cell_mode(ir_txt: str, cell_mode: str, expect_n: int = 2) -> str:
    """Bit-exact (`0.00e+00`) cell-shift zero-term elimination for `sup_*` kernels (`ortho` 3-FMA / `xy` 4-FMA / `tri` 6-FMA).
    Strictly guarded in C++ by exact `|offdiag| < 1e-12` checks with automatic `full` 9-FMA fallback!
    """
    if cell_mode == "full":
        return ir_txt

    def _ax(tag: str) -> str:
        return (
            rf"  (?P<p2_{tag}>%\w+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 (?P<o2_{tag}>\d+)\n"
            rf"  (?P<c2_{tag}>%\w+) = load float, ptr addrspace\(3\) (?P=p2_{tag}), align 4\n"
            rf"  (?P<p1_{tag}>%\w+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 (?P<o1_{tag}>\d+)\n"
            rf"  (?P<c1_{tag}>%\w+) = load float, ptr addrspace\(3\) (?P=p1_{tag}), align 4\n"
            rf"  (?P<p0_{tag}>%\w+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 (?P<o0_{tag}>\d+)\n"
            rf"  (?P<c0_{tag}>%\w+) = load float, ptr addrspace\(3\) (?P=p0_{tag}), align 4\n"
            rf"  (?P<f0_{tag}>%\w+) = call float @llvm\.fma\.f32\(float (?P<sx_{tag}>%\w+), float (?P=c0_{tag}), float (?P<pj_{tag}>%\w+)\)\n"
            rf"  (?P<f1_{tag}>%\w+) = call float @llvm\.fma\.f32\(float (?P<sy_{tag}>%\w+), float (?P=c1_{tag}), float (?P=f0_{tag})\)\n"
            rf"  (?P<f2_{tag}>%\w+) = call float @llvm\.fma\.f32\(float (?P<sz_{tag}>%\w+), float (?P=c2_{tag}), float (?P=f1_{tag})\)\n"
            rf"  (?P<d_{tag}>%\w+) = fsub float (?P=f2_{tag}), (?P<pi_{tag}>%\w+)\n"
        )

    pat = re.compile(_ax("x") + _ax("y") + _ax("z"))
    cnt = [0]
    ld = lambda p, o, c: f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {o}\n  {c} = load float, ptr addrspace(3) {p}, align 4\n"

    def repl(m):
        g = m.groupdict()
        cnt[0] += 1
        sx, sy, sz = g["sx_x"], g["sy_x"], g["sz_x"]
        out = []
        out.append(ld(g["p0_x"], g["o0_x"], g["c0_x"]))
        out.append(f"  {g['f0_x']} = call float @llvm.fma.f32(float {sx}, float {g['c0_x']}, float {g['pj_x']})\n")
        if cell_mode == "ortho":
            out.append(f"  {g['d_x']} = fsub float {g['f0_x']}, {g['pi_x']}\n")
        elif cell_mode == "xy":
            out.append(ld(g["p1_x"], g["o1_x"], g["c1_x"]))
            out.append(f"  {g['f1_x']} = call float @llvm.fma.f32(float {sy}, float {g['c1_x']}, float {g['f0_x']})\n")
            out.append(f"  {g['d_x']} = fsub float {g['f1_x']}, {g['pi_x']}\n")
        else:
            out.append(ld(g["p1_x"], g["o1_x"], g["c1_x"]))
            out.append(f"  {g['f1_x']} = call float @llvm.fma.f32(float {sy}, float {g['c1_x']}, float {g['f0_x']})\n")
            out.append(ld(g["p2_x"], g["o2_x"], g["c2_x"]))
            out.append(f"  {g['f2_x']} = call float @llvm.fma.f32(float {sz}, float {g['c2_x']}, float {g['f1_x']})\n")
            out.append(f"  {g['d_x']} = fsub float {g['f2_x']}, {g['pi_x']}\n")
        out.append(ld(g["p1_y"], g["o1_y"], g["c1_y"]))
        out.append(f"  {g['f1_y']} = call float @llvm.fma.f32(float {sy}, float {g['c1_y']}, float {g['pj_y']})\n")
        if cell_mode in ("ortho", "xy"):
            out.append(f"  {g['d_y']} = fsub float {g['f1_y']}, {g['pi_y']}\n")
        else:
            out.append(ld(g["p2_y"], g["o2_y"], g["c2_y"]))
            out.append(f"  {g['f2_y']} = call float @llvm.fma.f32(float {sz}, float {g['c2_y']}, float {g['f1_y']})\n")
            out.append(f"  {g['d_y']} = fsub float {g['f2_y']}, {g['pi_y']}\n")
        out.append(ld(g["p2_z"], g["o2_z"], g["c2_z"]))
        out.append(f"  {g['f2_z']} = call float @llvm.fma.f32(float {sz}, float {g['c2_z']}, float {g['pj_z']})\n")
        out.append(f"  {g['d_z']} = fsub float {g['f2_z']}, {g['pi_z']}\n")
        return "".join(out)

    new_ir = pat.sub(repl, ir_txt)
    assert cnt[0] == expect_n, f"patch_sup_cell_mode({cell_mode}): expected {expect_n}, got {cnt[0]}"
    return new_ir


def emit_p2s_v18_dl_ir(
    fn_name: str,
    e_pairs: int = 16,
    block_threads: int = 32,
    row_i32: bool = True,
    prefetch: bool = True,
    skip_self_br: bool = True,
) -> tuple[str, int, int]:
    """Stage-2 v18 Zero-SMEM, Zero-`syncthreads()`, Symmetric 2-Lane Edge-Split `p2s_v18_dl` (0B spill, zero UB!).
    Even lane (`side=0`) contracts `dm_aos[i]`, odd lane (`side=1`) contracts `dm_aos[j]`, 4-cycle `shfl_xor(..., 1)` sums pair forces!
    """
    lpa = 2 * e_pairs
    apb = block_threads // lpa
    sh_lpa = {2: "1", 4: "2", 8: "3", 16: "4", 32: "5"}[lpa]
    ir = MtgpuIR(fn_name)
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    args = [
        "ptr addrspace(1) readonly %ltype", "ptr addrspace(1) readonly %act_aos",
        "ptr addrspace(1) readonly %act_edge", "ptr addrspace(1) readonly %act_cnt",
        "ptr addrspace(1) readonly %sp_t4", "ptr addrspace(1) readonly %pf_t4",
        "ptr addrspace(1) readonly %dm_aos", "ptr addrspace(1) %force",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); zero32 = f32_lit(0.0); s3l = f32_lit(S3)
    la = "0" if apb == 1 else ir.ilshr(tid, sh_lpa)
    lane = tid if apb == 1 else ir.iand(tid, str(lpa - 1))
    ep = ir.ilshr(lane, "1"); side = ir.iand(lane, "1"); is_j = ir.icmp("ne", side, "0")
    s_l1 = ir.sel(is_j, f32_lit(-1.0), f32_lit(1.0), "float")
    atom0 = bid if apb == 1 else ir.iadd(ir.imul(bid, str(apb)), la)
    ok0 = ir.icmp("slt", atom0, "%N"); sa32 = ir.sel(ok0, atom0, "0", "i32")
    ia_g = ir.zext64(ir.imul(sa32, "48"))
    if row_i32:
        ti = ir.ld_g("%ltype", ir.zext64(sa32), "i32", 4)
        cnt = ir.sel(ok0, ir.ld_g("%act_cnt", ir.zext64(sa32), "i32", 4), "0", "i32")
        rb32 = ir.imul(sa32, "%CAP")
    else:
        sa64 = ir.sext64(sa32); ti = ir.ld_g("%ltype", sa64, "i32", 4)
        cnt = ir.sel(ok0, ir.ld_g("%act_cnt", sa64, "i32", 4), "0", "i32")
        row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64")

    def bst4(sc_f, v_a, v_c):
        rv = ir.tmp("b4"); ir.emit(f"  {rv} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {sc_f}, <4 x float> {v_a}, <4 x float> {v_c})"); return rv
    def vscale(sc_f, v_a):
        s0, sv, rv = ir.tmp("sp0"), ir.tmp("spv"), ir.tmp("vsc")
        ir.emit(f"  {s0} = insertelement <4 x float> undef, float {sc_f}, i32 0")
        ir.emit(f"  {sv} = shufflevector <4 x float> {s0}, <4 x float> undef, <4 x i32> zeroinitializer")
        ir.emit(f"  {rv} = fmul <4 x float> {sv}, {v_a}"); return rv
    def vmul(a, b):
        rv = ir.tmp("vm"); ir.emit(f"  {rv} = fmul <4 x float> {a}, {b}"); return rv
    def hsum4(v):
        e = _extract4_v7(ir, v); return ir.fadd(ir.fadd(e[0], e[1]), ir.fadd(e[2], e[3]))
    def ld_pf4(off32): return _ld_g4_v(ir, "%pf_t4", ir.zext64(off32))

    if prefetch:
        ir.emit(f"  br i1 {ir.icmp('slt', ep, cnt)}, label %pro, label %ld0\npro:")
        if row_i32:
            e0_32 = ir.iadd(rb32, ep); pk0 = ir.ld_g("%act_aos", ir.zext64(e0_32), "i32", 4); ae0 = _ld_g4_v(ir, "%act_edge", ir.zext64(ir.ishl(e0_32, "2")))
        else:
            e0_i = ir.iadd(row_base, ir.sext64(ep), "i64"); pk0 = ir.ld_g("%act_aos", e0_i, "i32", 4); ae0 = _ld_g4_v(ir, "%act_edge", ir.ishl(e0_i, "2", "i64"))
        ir.emit("  br label %lh\nlh:")
        k_phi, k_next = ir.tmp("k"), ir.tmp("kn"); pk_p, pk_n = ir.tmp("pkp"), ir.tmp("pkn"); ae_p, ae_n = ir.tmp("aep"), ir.tmp("aen")
        ir.emit(f"  {k_phi} = phi i32 [ {ep}, %pro ], [ {k_next}, %eb_cont ]")
        ir.emit(f"  {pk_p} = phi i32 [ {pk0}, %pro ], [ {pk_n}, %eb_cont ]")
        ir.emit(f"  {ae_p} = phi <4 x float> [ {ae0}, %pro ], [ {ae_n}, %eb_cont ]")
    else:
        ir.emit(f"  br i1 {ir.icmp('slt', ep, cnt)}, label %pro, label %ld0\npro:\n  br label %lh\nlh:")
        k_phi, k_next = ir.tmp("k"), ir.tmp("kn")
        ir.emit(f"  {k_phi} = phi i32 [ {ep}, %pro ], [ {k_next}, %eb_cont ]")

    ap = [ir.tmp(f"f{c}") for c in range(3)]; an = [ir.tmp(f"fn{c}") for c in range(3)]
    for c in range(3): ir.emit(f"  {ap[c]} = phi float [ {zero32}, %pro ], [ {an[c]}, %eb_cont ]")

    if not prefetch:
        if row_i32:
            e_32 = ir.iadd(rb32, k_phi); pk_p = ir.ld_g("%act_aos", ir.zext64(e_32), "i32", 4); ae_p = _ld_g4_v(ir, "%act_edge", ir.zext64(ir.ishl(e_32, "2")))
        else:
            e_i = ir.iadd(row_base, ir.sext64(k_phi), "i64"); pk_p = ir.ld_g("%act_aos", e_i, "i32", 4); ae_p = _ld_g4_v(ir, "%act_edge", ir.ishl(e_i, "2", "i64"))

    ux, uy, uz, r = _extract4_v7(ir, ae_p)
    j = ir.iand(pk_p, "8388607"); tj = ir.ilshr(pk_p, "23")
    jb_g = ir.zext64(ir.imul(j, "48")); dm_g = ir.sel(is_j, jb_g, ia_g, "i64")
    t_a = ir.sel(is_j, tj, ti, "i32"); t_b = ir.sel(is_j, ti, tj, "i32")
    pb_s = ir.imul(ir.iadd(ir.imul(t_a, "%K"), t_b), "16")
    kn_v = ir.iadd(k_phi, str(e_pairs)); has_n = ir.icmp("slt", kn_v, cnt)
    if prefetch:
        ksafe = ir.sel(has_n, kn_v, k_phi, "i32")
        if row_i32:
            e_n32 = ir.iadd(rb32, ksafe); pk_v = ir.ld_g("%act_aos", ir.zext64(e_n32), "i32", 4); ae_v = _ld_g4_v(ir, "%act_edge", ir.zext64(ir.ishl(e_n32, "2")))
        else:
            e_n = ir.iadd(row_base, ir.sext64(ksafe), "i64"); pk_v = ir.ld_g("%act_aos", e_n, "i32", 4); ae_v = _ld_g4_v(ir, "%act_edge", ir.ishl(e_n, "2", "i64"))

    s_env = ir.fmul(r, f32_lit(INV_RC)); u_env = ir.fsub(f32_lit(1.0), s_env); u2 = ir.fmul(u_env, u_env); u3 = ir.fmul(u2, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi); s2e = ir.fmul(s_env, s_env)
    dchi_dr = ir.fmul(ir.fmul(f32_lit(DCHI_COEF), ir.fmul(s2e, s2e)), u3)
    rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf); nb1 = ir.isub("%N_BINS", "1")
    k_bin = ir.sel(ir.icmp("slt", kb, nb1), kb, nb1, "i32"); t = ir.fsub(rf, ir.sitofp32(k_bin))
    sb_base = ir.zext64(ir.ishl(k_bin, "5"))

    d0, dp, _, _ = ir.ld_g4("%dm_aos", dm_g)
    dE_dchi = ir.fma(ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), dp, ir.fmul(ir.fmul(f32_lit(2.0), chi), d0))
    t15 = ir.fmul(f32_lit(1.5), t); t2ih = ir.fmul(ir.fmul(f32_lit(2.0), "%inv_h"), t)
    d1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "20", "i64"))
    d2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "24", "i64"))
    d3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "28", "i64"))
    dgt1 = bst4(t2ih, bst4(t15, d3v, d2v), vscale("%inv_h", d1v))
    sc1 = ld_pf4(ir.iadd(pb_s, "8")); sh1 = ld_pf4(ir.iadd(pb_s, "12"))
    s0_47 = _ld_g4_v(ir, "%dm_aos", ir.iadd(dm_g, "8", "i64"))
    dE_dr_phi = hsum4(vmul(dgt1, vmul(s0_47, sc1)))
    dE_dchi = ir.fadd(dE_dchi, hsum4(vmul(s0_47, sh1)))

    c0v = _ld_g4_v(ir, "%sp_t4", sb_base)
    c1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "4", "i64"))
    c2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "8", "i64"))
    c3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "12", "i64"))
    gt0 = bst4(t, bst4(t, bst4(t, c3v, c2v), c1v), c0v)
    dgt0 = bst4(t2ih, bst4(t15, c3v, c2v), vscale("%inv_h", c1v))
    sc0 = ld_pf4(pb_s); sh0 = ld_pf4(ir.iadd(pb_s, "4"))
    p_v = bst4(chi, sh0, vmul(gt0, sc0)); dp_v = bst4(dchi_dr, sh0, vmul(dgt0, sc0))
    s0_03 = _ld_g4_v(ir, "%dm_aos", ir.iadd(dm_g, "4", "i64"))
    dE_dr_phi = ir.fadd(dE_dr_phi, hsum4(vmul(s0_03, dp_v)))
    pc_v = vscale(chi, p_v); dpc_v = bst4(dchi_dr, p_v, vscale(chi, dp_v))
    dE_dr_s = ir.fma(dE_dchi, dchi_dr, dE_dr_phi)

    ld_r = lambda r_i: _ld_g4_v(ir, "%dm_aos", ir.iadd(dm_g, str(12 + r_i * 4), "i64"))
    sx = ir.fmul(s3l, ux); sy = ir.fmul(s3l, uy); sz = ir.fmul(s3l, uz); nsy = ir.fneg(sy); u3z = ir.fmul(f32_lit(3.0), uz)
    lb3 = ir.fmul(sx, uy); lb4 = ir.fmul(sy, uz); lb5 = ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5))
    lb6 = ir.fmul(sx, uz); lb7 = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))

    r0, r1, r2 = ld_r(0), ld_r(1), ld_r(2)
    s_x = ir.fmul(s_l1, hsum4(vmul(r0, pc_v))); s_y = ir.fmul(s_l1, hsum4(vmul(r1, pc_v))); s_z = ir.fmul(s_l1, hsum4(vmul(r2, pc_v)))
    g_l1 = vscale(s_l1, bst4(ux, r0, bst4(uy, r1, vscale(uz, r2))))

    r3, r4, r5, r6, r7 = ld_r(3), ld_r(4), ld_r(5), ld_r(6), ld_r(7)
    s3_v, s4_v, s5_v, s6_v, s7_v = (hsum4(vmul(rv, pc_v)) for rv in (r3, r4, r5, r6, r7))
    g_rad = bst4(lb3, r3, bst4(lb4, r4, bst4(lb5, r5, bst4(lb6, r6, bst4(lb7, r7, g_l1)))))
    dE_dr_loc = ir.fadd(dE_dr_s, hsum4(vmul(dpc_v, g_rad)))
    gx_loc = ir.fma(sy, s3_v, ir.fma(sz, s6_v, ir.fma(sx, s7_v, s_x)))
    gy_loc = ir.fma(sx, s3_v, ir.fma(sz, s4_v, ir.fma(nsy, s7_v, s_y)))
    gz_loc = ir.fma(sy, s4_v, ir.fma(u3z, s5_v, ir.fma(sx, s6_v, s_z)))

    dE_dr = ir.fadd(dE_dr_loc, ir.shfl_xor_f32(dE_dr_loc, "1"))
    gx_u = ir.fadd(gx_loc, ir.shfl_xor_f32(gx_loc, "1"))
    gy_u = ir.fadd(gy_loc, ir.shfl_xor_f32(gy_loc, "1"))
    gz_u = ir.fadd(gz_loc, ir.shfl_xor_f32(gz_loc, "1"))

    inv_r = ir.frcp(r); u_dot_g = ir.dot3(ux, uy, uz, gx_u, gy_u, gz_u)
    ex = ir.fma(ir.fsub(gx_u, ir.fmul(u_dot_g, ux)), inv_r, ir.fmul(dE_dr, ux))
    ey = ir.fma(ir.fsub(gy_u, ir.fmul(u_dot_g, uy)), inv_r, ir.fmul(dE_dr, uy))
    ez = ir.fma(ir.fsub(gz_u, ir.fmul(u_dot_g, uz)), inv_r, ir.fmul(dE_dr, uz))

    if skip_self_br:
        fx_v = ir.sel(is_j, ap[0], ir.fadd(ap[0], ex), "float")
        fy_v = ir.sel(is_j, ap[1], ir.fadd(ap[1], ey), "float")
        fz_v = ir.sel(is_j, ap[2], ir.fadd(ap[2], ez), "float")
        ir.emit(f"  br i1 {is_j}, label %atj, label %atje\natj:")
    else:
        is_ns = ir.icmp("ne", j, atom0)
        do_i = ir.iand(ir.icmp("eq", side, "0"), is_ns, "i1")
        do_at = ir.iand(is_j, is_ns, "i1")
        fx_v = ir.sel(do_i, ir.fadd(ap[0], ex), ap[0], "float")
        fy_v = ir.sel(do_i, ir.fadd(ap[1], ey), ap[1], "float")
        fz_v = ir.sel(do_i, ir.fadd(ap[2], ez), ap[2], "float")
        ir.emit(f"  br i1 {do_at}, label %atj, label %atje\natj:")
    j3 = ir.zext64(ir.imul(j, "3"))
    for c_i, ev in enumerate((ex, ey, ez)):
        p_f = ir.tmp("fj")
        ir.emit(f"  {p_f} = getelementptr float, ptr addrspace(1) %force, i64 {j3 if c_i == 0 else ir.iadd(j3, str(c_i), 'i64')}")
        ir.emit(f"  {ir.tmp('fa')} = atomicrmw fadd ptr addrspace(1) {p_f}, float {ir.fneg(ev)} monotonic")
    ir.emit("  br label %atje\natje:")

    ir.emit(f"  br i1 {has_n}, label %eb_cont, label %ld1\neb_cont:")
    ir.emit(f"  {k_next} = add i32 {kn_v}, 0")
    if prefetch:
        ir.emit(f"  {pk_n} = add i32 {pk_v}, 0\n  {ae_n} = bitcast <4 x float> {ae_v} to <4 x float>")
    for c, fv in enumerate((fx_v, fy_v, fz_v)): ir.emit(f"  {an[c]} = fadd float {fv}, {zero32}")
    ir.emit("  br label %lh\nld0:\n  br label %ldone\nld1:\n  br label %ldone\nldone:")

    fin = [ir.tmp(f"fin{c}") for c in range(3)]
    for c, fv in enumerate((fx_v, fy_v, fz_v)): ir.emit(f"  {fin[c]} = phi float [ {zero32}, %ld0 ], [ {fv}, %ld1 ]")
    rfx, rfy, rfz = (_shfl_sum_n(ir, fin[c], lpa) for c in range(3))
    t_end = ir.tid_x(); ln_end = t_end if apb == 1 else ir.iand(t_end, str(lpa - 1))
    at_end = ir.ctaid_x() if apb == 1 else ir.iadd(ir.imul(ir.ctaid_x(), str(apb)), ir.ilshr(t_end, sh_lpa))
    ir.emit(f"  br i1 {ir.iand(ir.icmp('eq', ln_end, '0'), ir.icmp('slt', at_end, '%N'), 'i1')}, label %wi, label %done\nwi:")
    i3 = ir.zext64(ir.imul(at_end, "3"))
    for c_i, rv in enumerate((rfx, rfy, rfz)):
        p_f = ir.tmp("fi")
        ir.emit(f"  {p_f} = getelementptr float, ptr addrspace(1) %force, i64 {i3 if c_i == 0 else ir.iadd(i3, str(c_i), 'i64')}")
        ir.emit(f"  {ir.tmp('fa')} = atomicrmw fadd ptr addrspace(1) {p_f}, float {rv} monotonic")
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), block_threads, 0


def emit_p1_v29_a32_k2_ir(fn_name: str, no_self: bool = True) -> tuple[str, int, int]:
    """Stage-2 v18 SMEM-Overlapped `64t (apb=32, kway=2)` `130r/0B/14b (28w/SM)` Bit-Exact (`0.00e+00`) Pass-1!
    100% general 9-FMA cell shift (works on arbitrary triclinic/skewed boxes!).
    SMEM = 5504 B (`mom_s_off=0` overlaps dead `pf_tbl/cell` after `syncthreads()`, `act_s_off=1344`).
    Guard `can_i32_p1 && (N & 31) == 0 && cdiv(N, 32) <= 504` in C++ (100% 1-wave on A01-L 486 CTAs, -2.26 us B2 / -2.29 us node1!).
    """
    lanes, apb, block_threads = 2, 32, 64
    sh_l, sh_a = "1", "5"
    n_tiles, mom_s_off, act_s_off, cell_s_off = 2, 0, 1344, 256
    smem_bytes = (act_s_off + apb) * 4  # 5504 B
    ir = MtgpuIR(fn_name); ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_tbl", "ptr addrspace(1) readonly %pf_tbl",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %act_aos",
        "ptr addrspace(1) writeonly %act_edge", "ptr addrspace(1) writeonly %act_cnt",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid, bid = ir.tid_x(), ir.ctaid_x(); zero, s3l = f32_lit(0.0), f32_lit(S3)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16"); pf_b = ir.ishl(tid, "2")
    ir.emit(f"  br i1 {ir.icmp('ult', pf_b, pf_len)}, label %pf_cp, label %pf_e\npf_cp:")
    pgp, pv, psp = ir.tmp("pgp"), ir.tmp("pv"), ir.tmp("psp")
    ir.emit(f"  {pgp} = getelementptr float, ptr addrspace(1) %pf_tbl, i64 {ir.zext64(pf_b)}")
    ir.emit(f"  {pv} = load <4 x float>, ptr addrspace(1) {pgp}, align 16")
    ir.emit(f"  {psp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {pf_b}")
    ir.emit(f"  store <4 x float> {pv}, ptr addrspace(3) {psp}, align 16\n  br label %pf_e\npf_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc, label %lce\nlc:")
    ir.st_s(ir.iadd(str(cell_s_off), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %lce\nlce:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(apb))}, label %za, label %zae\nza:")
    ir.st_s(ir.iadd(str(act_s_off), tid), "0", "i32", 4)
    ir.emit("  br label %zae\nzae:")
    ir.syncthreads()

    la = ir.ilshr(tid, sh_l); lane = ir.iand(tid, "1")
    atom = ir.iadd(ir.ishl(bid, sh_a), la); ok_init = ir.icmp("slt", atom, "%N")
    sa32 = ir.sel(ok_init, atom, "0", "i32")
    cnt = ir.sel(ok_init, ir.ld_g("%nbr_cnt", ir.zext64(sa32), "i32", 4), "0", "i32")
    rb32 = ir.imul(sa32, "%CAP")
    xi_r, yi_r, zi_r, ti_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(sa32, "2")))
    tiK_r = ir.imul(ir.bitcast(ti_f, "float", "i32"), "%K")
    cf = lambda k: ir.ld_s_const(cell_s_off + k)

    def nbr_off(k_i32): return ir.zext64(ir.iadd(rb32, k_i32))
    def ld_nbr2(k_i32):
        return [ir.ld_g("%nbr_aos", nbr_off(k_i32 if s == 0 else ir.iadd(k_i32, "2")), "i32", 4) for s in range(2)]

    def emit_active_body(tag, j_v, tj_f_v, dx_v, dy_v, dz_v, r2_v, cur_a, out_a, pred_skip, next_lbl):
        ir.emit(f"{tag}_eb:")
        r = ir.fsqrt(ir.fadd(r2_v, f32_lit(1e-14))); inv_r = ir.frcp(r)
        ux, uy, uz = ir.fmul(dx_v, inv_r), ir.fmul(dy_v, inv_r), ir.fmul(dz_v, inv_r)
        tj = ir.bitcast(tj_f_v, "float", "i32")
        at_u = ir.iadd(ir.ishl(ir.ctaid_x(), sh_a), ir.ilshr(ir.tid_x(), sh_l))
        la_u = ir.ilshr(ir.tid_x(), sh_l)
        px_h = ir.tmp("px"); ir.emit(f"  {px_h} = xor i32 {at_u}, {j_v}")
        kh_v = ir.tmp("kh"); ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j_v, at_u)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
        cond_cp = kh_v if no_self else ir.ior(ir.icmp("eq", j_v, at_u), kh_v, "i1")
        ir.emit(f"  br i1 {cond_cp}, label %{tag}_cp, label %{tag}_cpe\n{tag}_cp:")
        pa, sl = ir.tmp("pac"), ir.tmp("asl")
        ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(act_s_off), la_u)}")
        ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
        e32 = ir.iadd(rb32, sl)
        ir.st_g("%act_aos", ir.zext64(e32), ir.ior(j_v, ir.ishl(tj, "23"), "i32"), "i32", 4)
        _st_g4(ir, "%act_edge", ir.zext64(ir.ishl(e32, "2")), ux, uy, uz, r)
        ir.emit(f"  br label %{tag}_cpe\n{tag}_cpe:")
        s_env = ir.fmul(r, f32_lit(INV_RC)); u_env = ir.fsub(f32_lit(1.0), s_env); u2 = ir.fmul(u_env, u_env)
        poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
        chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
        rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf); nb_m1 = ir.isub("%N_BINS", "1")
        k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32"); t = ir.fsub(rf, ir.sitofp32(k_bin))
        pb_b = ir.imul(ir.iadd(tiK_r, tj), "16"); sb32 = ir.ishl(k_bin, "5")
        upd = [None] * 42; upd[0] = ir.fadd(cur_a[0], chi2); upd[1] = ir.fma(chi2, chi2, cur_a[1])
        for c in range(4, 8):
            c0, c1, c2, c3 = ir.ld_g4("%sp_tbl", ir.zext64(ir.iadd(sb32, str(c * 4))))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0); sc, shv = _ld_s2(ir, ir.iadd(pb_b, str(c * 2)))
            upd[2 + c] = ir.fadd(cur_a[2 + c], ir.fma(gt, sc, ir.fmul(shv, chi)))
        for c in range(4):
            c0, c1, c2, c3 = ir.ld_g4("%sp_tbl", ir.zext64(sb32 if c == 0 else ir.iadd(sb32, str(c * 4))))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0); sc, shv = _ld_s2(ir, pb_b if c == 0 else ir.iadd(pb_b, str(c * 2)))
            p = ir.fma(gt, sc, ir.fmul(shv, chi)); upd[2 + c] = ir.fadd(cur_a[2 + c], p); pc = ir.fmul(p, chi)
            upd[10 + 0 * 4 + c] = ir.fma(ux, pc, cur_a[10 + 0 * 4 + c])
            upd[10 + 1 * 4 + c] = ir.fma(uy, pc, cur_a[10 + 1 * 4 + c])
            upd[10 + 2 * 4 + c] = ir.fma(uz, pc, cur_a[10 + 2 * 4 + c])
            s3pc = ir.fmul(s3l, pc)
            upd[10 + 3 * 4 + c] = ir.fma(ir.fmul(ux, uy), s3pc, cur_a[10 + 3 * 4 + c])
            upd[10 + 4 * 4 + c] = ir.fma(ir.fmul(uy, uz), s3pc, cur_a[10 + 4 * 4 + c])
            upd[10 + 5 * 4 + c] = ir.fma(ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5)), pc, cur_a[10 + 5 * 4 + c])
            upd[10 + 6 * 4 + c] = ir.fma(ir.fmul(ux, uz), s3pc, cur_a[10 + 6 * 4 + c])
            upd[10 + 7 * 4 + c] = ir.fma(ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy))), s3pc, cur_a[10 + 7 * 4 + c])
        ir.emit(f"  br label %{next_lbl}\n{next_lbl}:")
        for c in range(42): ir.emit(f"  {out_a[c]} = phi float [ {cur_a[c]}, %{pred_skip} ], [ {upd[c]}, %{tag}_cpe ]")

    def shift_diff(pk, xj, yj, zj):
        sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
        syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
        szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
        dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi_r)
        dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi_r)
        dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi_r)
        return dx, dy, dz

    k0 = lane; step_k = "4"; lim_off = "2"
    ir.emit(f"  br i1 {ir.icmp('slt', ir.iadd(k0, lim_off), cnt)}, label %prok, label %tl0\nprok:")
    pk0s = ld_nbr2(k0)
    ir.emit("  br label %lhk\nlhk:")
    kp, kn = ir.tmp("k"), ir.tmp("kn")
    pkp = [ir.tmp("pkp0"), ir.tmp("pkp1")]; pkn = [ir.tmp("pkn0"), ir.tmp("pkn1")]
    a_stages = [[ir.tmp(f"a{s}_{c}") for c in range(42)] for s in range(3)]
    ir.emit(f"  {kp} = phi i32 [ {k0}, %prok ], [ {kn}, %elk_cont ]")
    for s in range(2): ir.emit(f"  {pkp[s]} = phi i32 [ {pk0s[s]}, %prok ], [ {pkn[s]}, %elk_cont ]")
    for c in range(42): ir.emit(f"  {a_stages[0][c]} = phi float [ {zero}, %prok ], [ {a_stages[2][c]}, %elk_cont ]")
    js = [ir.iand(pk, "8388607") for pk in pkp]
    pos_js = [ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(jv, "2"))) for jv in js]
    kn_v = ir.iadd(kp, step_k); has_nk = ir.icmp("slt", ir.iadd(kn_v, lim_off), cnt)
    ks_pf = ir.sel(has_nk, kn_v, kp, "i32"); pkn_v = ld_nbr2(ks_pf)
    for s in range(2):
        pred_lbl = "lhk" if s == 0 else f"em_{s - 1}"; next_lbl = f"em_{s}"
        xj, yj, zj, tj_f = pos_js[s]; dx, dy, dz = shift_diff(pkp[s], xj, yj, zj)
        r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
        cond = ir.fcmp("olt", r2, f32_lit(36.0)) if no_self else ir.iand(ir.fcmp("ogt", r2, zero), ir.fcmp("olt", r2, f32_lit(36.0)), "i1")
        ir.emit(f"  br i1 {cond}, label %h{s}_eb, label %{next_lbl}")
        emit_active_body(f"h{s}", js[s], tj_f, dx, dy, dz, r2, a_stages[s], a_stages[s + 1], pred_lbl, next_lbl)
    ir.emit(f"  br i1 {has_nk}, label %elk_cont, label %tl_from_k\nelk_cont:")
    ir.emit(f"  {kn} = add i32 {kn_v}, 0")
    for s in range(2): ir.emit(f"  {pkn[s]} = add i32 {pkn_v[s]}, 0")
    ir.emit("  br label %lhk\ntl0:\n  br label %tl_j\ntl_from_k:\n  br label %tl_j\ntl_j:")
    kp_tl = ir.tmp("kptl"); a_tl = [ir.tmp(f"atl{c}") for c in range(42)]
    ir.emit(f"  {kp_tl} = phi i32 [ {k0}, %tl0 ], [ {kn_v}, %tl_from_k ]")
    for c in range(42): ir.emit(f"  {a_tl[c]} = phi float [ {zero}, %tl0 ], [ {a_stages[2][c]}, %tl_from_k ]")
    ir.emit("  br label %tl_lp\ntl_lp:")
    ktp, ktn = ir.tmp("kt"), ir.tmp("ktn")
    ir.emit(f"  {ktp} = phi i32 [ {kp_tl}, %tl_j ], [ {ktn}, %tl_em ]")
    atp = [ir.tmp(f"atp{c}") for c in range(42)]; atn = [ir.tmp(f"atn{c}") for c in range(42)]
    for c in range(42): ir.emit(f"  {atp[c]} = phi float [ {a_tl[c]}, %tl_j ], [ {atn[c]}, %tl_em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ktp, cnt)}, label %tl_el, label %ld\ntl_el:")
    pkt = ir.ld_g("%nbr_aos", nbr_off(ktp), "i32", 4); jt = ir.iand(pkt, "8388607")
    xjt, yjt, zjt, tjt_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(jt, "2")))
    dxt, dyt, dzt = shift_diff(pkt, xjt, yjt, zjt); r2t = ir.dot3(dxt, dyt, dzt, dxt, dyt, dzt)
    condt = ir.fcmp("olt", r2t, f32_lit(36.0)) if no_self else ir.iand(ir.fcmp("ogt", r2t, zero), ir.fcmp("olt", r2t, f32_lit(36.0)), "i1")
    ir.emit(f"  br i1 {condt}, label %ht_eb, label %tl_em")
    emit_active_body("ht", jt, tjt_f, dxt, dyt, dzt, r2t, atp, atn, "tl_el", "tl_em")
    ir.emit(f"  {ktn} = add nuw nsw i32 {ktp}, 2\n  br label %tl_lp\nld:")
    rv = [_shfl_sum_n(ir, atp[c], 2) for c in range(42)]
    ir.syncthreads()
    t_end, b_end = ir.tid_x(), ir.ctaid_x(); la_e, ln_e = ir.ilshr(t_end, sh_l), ir.iand(t_end, "1")
    at_e = ir.iadd(ir.ishl(b_end, sh_a), la_e)
    ir.emit(f"  br i1 {ir.icmp('eq', ln_e, '0')}, label %wb_s, label %wb_se\nwb_s:")
    ir.emit(f"  br i1 {ir.icmp('slt', at_e, '%N')}, label %st_ac, label %st_ace\nst_ac:")
    ir.st_g("%act_cnt", ir.zext64(at_e), ir.ld_s(ir.iadd(str(act_s_off), la_e), "i32", 4), "i32", 4)
    ir.emit("  br label %st_ace\nst_ace:")
    m_col = ir.iand(la_e, "15"); m_tb = ir.imul(ir.ilshr(la_e, "4"), "672")
    for c in range(42): ir.st_s(ir.iadd(m_tb, ir.iadd(str(c * 16), m_col)), rv[c])
    ir.emit("  br label %wb_se\nwb_se:")
    ir.syncthreads()
    for t_i in range(n_tiles):
        t_bid = ir.iadd(ir.ishl(b_end, "1"), str(t_i))
        gb_t = ir.imul(ir.zext64(t_bid), "672", "i64"); sb_t = mom_s_off + t_i * 672
        for rep in range(3):
            idx = t_end if rep == 0 else ir.iadd(t_end, str(rep * block_threads))
            if rep == 2:
                ir.emit(f"  br i1 {ir.icmp('ult', idx, '168')}, label %w{t_i}_{rep}g, label %w{t_i}_{rep}e\nw{t_i}_{rep}g:")
            q4 = ir.ishl(idx, "2")
            sp, sv, gp = ir.tmp("sp"), ir.tmp("sv"), ir.tmp("gp")
            ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(sb_t), q4)}")
            ir.emit(f"  {sv} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
            ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.iadd(gb_t, ir.zext64(q4), 'i64')}")
            ir.emit(f"  store <4 x float> {sv}, ptr addrspace(1) {gp}, align 16")
            if rep == 2:
                ir.emit(f"  br label %w{t_i}_{rep}e\nw{t_i}_{rep}e:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes
