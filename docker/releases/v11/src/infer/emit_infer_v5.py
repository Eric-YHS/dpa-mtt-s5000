#!/usr/bin/env python3
"""Stage-2 Pass-G8J/G9/G9B/G9C/G9D Ultra-Fast Native MTGPU Inference Kernels (:v5).

Verified exact FP32 force & FP64 integrator winners across ALL 9 benchmark scales:
  - emit_sup_m4_packed_ir           : `sup_m4_64reg_packed` (G06-S) & `sup_m4_par_packed` (A08-S, A01-S)
  - emit_sup_m8_par_ks8_packed_ir   : `sup_m8_par_ks8_packed` (G06-M, 100%-coalesced ks=8 packed W + sp_gtilde)
  - emit_sup_m16_or_m8_packed_ir    : `sup_m16_par_packed` (A08-M, A01-M)
  - emit_rfr_ks4_m32_768_packed_ir  : `rfr_m32_u3_pk` (G06-L: M=32, 768t, 8x W broadcast, HALF L2 traffic)
  - emit_rfr_56r_ir                 : `rfr_m16_u3p_pk` (A08-L, A01-L: <=56-reg 3-in-1, 6 blks/SM, cuts 7->5 kernels/step!)
  - emit_p1_nat_gtilde_ir           : `p1_nat_e8_gt` (A08-L, A01-L: sp_gtilde + un2=1 + cell in regs)
  - emit_p2s_gtilde_nostash_ir      : `p2s_gtilde_nostash_e{4,8,16,32}` (ALL 9 cases: factored c=4..7 + sp_gtilde + un2=1)
  - emit_step2_nh_step1_1pass_v2_ir : `integ_1p_{256,1024,1024_a2}_v2` (ALL 6 S/M cases: warp-shfl FP64 + 2-iter NH)
  - emit_step2_nh_lb_v2_ir          : `verlet_step2_nh_lb_v2_{128,256}` (ALL 3 L cases: 62r = 2x occ via warp-shfl FP64!)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mtgpu_ir import MtgpuIR, f32_lit, f64_lit
from emit_fit_2dtile_mubin import _silu_dsilu
from emit_fit_ultra_mubin import _ld_s4, _st_s4
from emit_infer_par import (
    _shfl_sum_n, emit_rof_par_lr, emit_roba_par_lr, _SUP_30_ARGS, S3, INV_RC,
)
from emit_readout_mubin import (
    C_A, C_B, C_C, INV_NEG_S5, INV_NEG_S5_S2, INV_S2, INV_S6, S2, _b222_T_ir,
)
from emit_rfr_lowreg import _ROF_FIT_ROB_ARGS, _align4_s, _align4_T_s
from emit_md_native_mubin import _emit_nh_2iter_loop

DCHI_COEF = -280.0 / 6.0


def _emit_const_setup(ir: MtgpuIR, tid: str, tid64: str, M: int,
                      OFF_WA1: int, OFF_WA2: int, OFF_WP2: int, OFF_MEAN: int, OFF_ISTD: int, OFF_TE: int, OFF_ACT: int):
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, pf_len)}, label %l_pf, label %l_pf_e\nl_pf:")
    ir.st_s(tid, ir.ld_g("%pf_packed", tid64)); ir.emit("  br label %l_pf_e\nl_pf_e:")
    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("lc"); le = ir.lbl("lce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}\n{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v); ir.emit(f"  br label %{le}\n{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %l_mi, label %l_mi_e\nl_mi:")
    ir.st_s(ir.iadd(tid, str(OFF_MEAN)), ir.ld_g("%mean", tid64))
    ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64))
    ir.emit("  br label %l_mi_e\nl_mi_e:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %l_te, label %l_te_e\nl_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64)); ir.emit("  br label %l_te_e\nl_te_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(M))}, label %z_act, label %z_act_e\nz_act:")
    ir.st_s(ir.iadd(str(OFF_ACT), tid), "0", "i32", 4); ir.emit("  br label %z_act_e\nz_act_e:")
    ir.syncthreads()


def _emit_p1_64reg_gtilde(ir: MtgpuIR, tid: str, base_n: str, cap64: str, nb_m1: str, M: int,
                          OFF_MOM: int, OFF_LT: int, OFF_ACT: int):
    """<=64-reg split-channel Pass-1 using `sp_gtilde` (`g_c*chi`):
      - tid 0..127:   10 accs (chi2, chi4, s0[0..7]) + act_aos compaction (M=4: 32 lanes; M=8: 16 lanes; M=16: 8 lanes)
      - tid 128..383: 4x64t UNIFIED angular group (8 accs ONLY! M=4: 16 lanes; M=8: 8 lanes; M=16: 4 lanes)
    ZERO SMEM scratch buffer! Writes directly to `OFF_MOM[c*M + la]` via warp shfl!
    """
    zero = f32_lit(0.0); s3l = f32_lit(S3)
    cell = [ir.ld_g("%cell", str(k)) for k in range(9)]
    lanes_s0 = 128 // M
    sh_s0 = {8: "3", 16: "4", 32: "5"}[lanes_s0]
    lanes_an = 64 // M
    sh_an = {4: "2", 8: "3", 16: "4"}[lanes_an]

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %p1_s0, label %p1_an\np1_s0:")
    la0 = ir.ilshr(tid, sh_s0); ln0 = ir.iand(tid, str(lanes_s0 - 1))
    at0 = ir.iadd(base_n, la0); ok0 = ir.icmp("slt", at0, "%N")
    sa64_0 = ir.sext64(ir.sel(ok0, at0, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_0, "2", "i64"))
    ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %st_lt0, label %st_lt0e\nst_lt0:")
    ir.st_s(ir.iadd(str(OFF_LT), la0), ti_f); ir.emit("  br label %st_lt0e\nst_lt0e:")
    cnt0 = ir.sel(ok0, ir.ld_g("%nbr_cnt", sa64_0, "i32", 4), "0", "i32")
    rb0 = ir.imul(sa64_0, cap64, "i64"); tiK0 = ir.imul(ti, "%K")
    ir.emit("  br label %s0_hdr\ns0_hdr:")
    k0 = ir.tmp("k0"); k0n = ir.tmp("k0n")
    ir.emit(f"  {k0} = phi i32 [ {ln0}, %st_lt0e ], [ {k0n}, %s0_mrg ]")
    a0p = [ir.tmp(f"s0p{c}") for c in range(10)]; a0n = [ir.tmp(f"s0n{c}") for c in range(10)]
    for c in range(10): ir.emit(f"  {a0p[c]} = phi float [ {zero}, %st_lt0e ], [ {a0n[c]}, %s0_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k0, cnt0)}, label %s0_ld, label %s0_done\ns0_ld:")
    pk0 = ir.ld_g("%nbr_aos", ir.iadd(rb0, ir.sext64(k0), "i64"), "i32", 4); j0 = ir.iand(pk0, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j0), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
    dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
    dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %s0_b, label %s0_mrg\ns0_b:")
    px_h = ir.tmp("pxh"); ir.emit(f"  {px_h} = xor i32 {at0}, {j0}")
    kn_h = ir.tmp("knh"); ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j0, at0)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j0, at0), kn_h, 'i1')}, label %s0_cp, label %s0_cpe\ns0_cp:")
    pac = ir.tmp("pac"); asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la0)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(rb0, ir.sext64(asl), "i64"), pk0, "i32", 4); ir.emit("  br label %s0_cpe\ns0_cpe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb0 = ir.imul(ir.iadd(tiK0, ir.bitcast(tj_f, "float", "i32")), "16"); sb0 = ir.imul(ir.sext64(k_bin), "32", "i64")
    u0 = [ir.fadd(a0p[0], chi2), ir.fma(chi2, chi2, a0p[1])]
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb0 if c == 0 else ir.iadd(sb0, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb0 if c == 0 else ir.iadd(pb0, str(c * 2))); sh = ir.ld_s(ir.iadd(pb0, str(c * 2 + 1)))
        u0.append(ir.fadd(a0p[2 + c], ir.fma(gt, sc, ir.fmul(sh, chi))))
    ir.emit("  br label %s0_mrg\ns0_mrg:")
    for c in range(10): ir.emit(f"  {a0n[c]} = phi float [ {a0p[c]}, %s0_ld ], [ {u0[c]}, %s0_cpe ]")
    ir.emit(f"  {k0n} = add nuw nsw i32 {k0}, {lanes_s0}\n  br label %s0_hdr\ns0_done:")
    r0 = [_shfl_sum_n(ir, a0p[c], lanes_s0) for c in range(10)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %s0_sw, label %p1_sy\ns0_sw:")
    for c in range(10): ir.st_s(ir.iadd(str(OFF_MOM + c * M), la0), r0[c])
    ir.emit(f"  br i1 {ok0}, label %s0_ac, label %p1_sy\ns0_ac:")
    ir.st_g("%act_cnt", sa64_0, ir.ld_s(ir.iadd(str(OFF_ACT), la0), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_an:")

    # Unified 4x64t angular groups: gid=0:(ux,uy), 1:(uz,b2_0), 2:(b2_1,b2_2), 3:(b2_3,b2_4) -> ONLY 8 ACCS!
    t_an = ir.isub(tid, "128"); gid = ir.ilshr(t_an, "6"); sub64 = ir.iand(t_an, "63")
    laa = ir.ilshr(sub64, sh_an); lna = ir.iand(sub64, str(lanes_an - 1))
    ata = ir.iadd(base_n, laa); oka = ir.icmp("slt", ata, "%N")
    sa64_a = ir.sext64(ir.sel(oka, ata, "0", "i32"))
    xa, ya, za, tia_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_a, "2", "i64"))
    cnta = ir.sel(oka, ir.ld_g("%nbr_cnt", sa64_a, "i32", 4), "0", "i32")
    rba = ir.imul(sa64_a, cap64, "i64"); tiKa = ir.imul(ir.bitcast(tia_f, "float", "i32"), "%K")
    is_g0 = ir.icmp("eq", gid, "0"); is_g1 = ir.icmp("eq", gid, "1"); is_g2 = ir.icmp("eq", gid, "2")
    ir.emit("  br label %an_hdr\nan_hdr:")
    ka = ir.tmp("ka"); kan = ir.tmp("kan")
    ir.emit(f"  {ka} = phi i32 [ {lna}, %p1_an ], [ {kan}, %an_mrg ]")
    aap = [ir.tmp(f"ap{c}") for c in range(8)]; aan = [ir.tmp(f"an{c}") for c in range(8)]
    for c in range(8): ir.emit(f"  {aap[c]} = phi float [ {zero}, %p1_an ], [ {aan[c]}, %an_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ka, cnta)}, label %an_ld, label %an_done\nan_ld:")
    pka = ir.ld_g("%nbr_aos", ir.iadd(rba, ir.sext64(ka), "i64"), "i32", 4); ja = ir.iand(pka, "8388607")
    sxfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "23"), "7"), "3"))
    syfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "26"), "7"), "3"))
    szfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "29"), "7"), "3"))
    xja, yja, zja, tja_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(ja), "2", "i64"))
    dxa = ir.fsub(ir.fma(szfa, cell[6], ir.fma(syfa, cell[3], ir.fma(sxfa, cell[0], xja))), xa)
    dya = ir.fsub(ir.fma(szfa, cell[7], ir.fma(syfa, cell[4], ir.fma(sxfa, cell[1], yja))), ya)
    dza = ir.fsub(ir.fma(szfa, cell[8], ir.fma(syfa, cell[5], ir.fma(sxfa, cell[2], zja))), za)
    r2a = ir.dot3(dxa, dya, dza, dxa, dya, dza)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2a, zero), ir.fcmp('olt', r2a, f32_lit(36.0)), 'i1')}, label %an_b, label %an_mrg\nan_b:")
    ra = ir.fsqrt(ir.fadd(r2a, f32_lit(1e-14))); ira = ir.frcp(ra)
    uxa = ir.fmul(dxa, ira); uya = ir.fmul(dya, ira); uza = ir.fmul(dza, ira)
    u_ea = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), ra), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_ea = ir.fsub(f32_lit(1.0), u_ea); u2a = ir.fmul(u_ea, u_ea)
    polya = ir.fma(s_ea, ir.fma(s_ea, ir.fma(s_ea, ir.fma(s_ea, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chia = ir.fmul(ir.fmul(u2a, u2a), polya); chi2a = ir.fmul(chia, chia)
    # Branch on warp-uniform gid (2 full warps per gid -> ZERO divergence!)
    ir.emit(f"  br i1 {is_g0}, label %ag_0, label %ag_c1\nag_0:\n  br label %ag_m\nag_c1:")
    ir.emit(f"  br i1 {is_g1}, label %ag_1, label %ag_c2\nag_1:")
    b1_1 = ir.fmul(s3l, ir.fmul(uxa, uya)); ir.emit("  br label %ag_m\nag_c2:")
    ir.emit(f"  br i1 {is_g2}, label %ag_2, label %ag_3\nag_2:")
    b2_0 = ir.fmul(s3l, ir.fmul(uya, uza))
    un2a = ir.dot3(uxa, uya, uza, uxa, uya, uza)
    b2_1 = ir.fmul(f32_lit(0.5), ir.fsub(ir.fmul(f32_lit(3.0), ir.fmul(uza, uza)), un2a))
    ir.emit("  br label %ag_m\nag_3:")
    b3_0 = ir.fmul(s3l, ir.fmul(uxa, uza))
    b3_1 = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxa, uxa), ir.fmul(uya, uya)))
    ir.emit("  br label %ag_m\nag_m:")
    bv0 = ir.tmp("bv0"); bv1 = ir.tmp("bv1")
    ir.emit(f"  {bv0} = phi float [ {uxa}, %ag_0 ], [ {uza}, %ag_1 ], [ {b2_0}, %ag_2 ], [ {b3_0}, %ag_3 ]")
    ir.emit(f"  {bv1} = phi float [ {uya}, %ag_0 ], [ {b1_1}, %ag_1 ], [ {b2_1}, %ag_2 ], [ {b3_1}, %ag_3 ]")
    rfa = ir.fmul(ra, "%inv_h"); kba = ir.fptosi32(rfa); k_ba = ir.sel(ir.icmp("slt", kba, nb_m1), kba, nb_m1, "i32")
    ta = ir.fsub(rfa, ir.sitofp32(k_ba))
    pba = ir.imul(ir.iadd(tiKa, ir.bitcast(tja_f, "float", "i32")), "16"); sba = ir.imul(ir.sext64(k_ba), "32", "i64")
    ua = [None] * 8
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sba if c == 0 else ir.iadd(sba, str(c * 4), "i64"))
        gt = ir.fma(ta, ir.fma(ta, ir.fma(ta, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pba if c == 0 else ir.iadd(pba, str(c * 2))); sh = ir.ld_s(ir.iadd(pba, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chia, ir.fmul(sh, chi2a))
        ua[c] = ir.fma(bv0, pc, aap[c]); ua[4 + c] = ir.fma(bv1, pc, aap[4 + c])
    ir.emit("  br label %an_mrg\nan_mrg:")
    for c in range(8): ir.emit(f"  {aan[c]} = phi float [ {aap[c]}, %an_ld ], [ {ua[c]}, %ag_m ]")
    ir.emit(f"  {kan} = add nuw nsw i32 {ka}, {lanes_an}\n  br label %an_hdr\nan_done:")
    ra_red = [_shfl_sum_n(ir, aap[c], lanes_an) for c in range(8)]
    ir.emit(f"  br i1 {ir.icmp('eq', lna, '0')}, label %an_sw, label %p1_sy\nan_sw:")
    mom_g = ir.iadd(str(OFF_MOM + 10 * M), ir.iadd(ir.imul(gid, str(8 * M)), laa))
    for c in range(8): ir.st_s(mom_g if c == 0 else ir.iadd(mom_g, str(c * M)), ra_red[c])
    ir.emit("  br label %p1_sy\np1_sy:"); ir.syncthreads()


def emit_sup_m16_or_m8_packed_ir(fn_name: str, M: int, split_64reg: bool) -> tuple:
    assert M in (8, 16)
    n_threads = 384; sh_m = "3" if M == 8 else "4"; stride_buf = 96 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_MOM = 512
    OFF_LT = OFF_MOM + 42 * M
    OFF_ACT = OFF_LT + M
    OFF_CACHE = (OFF_ACT + M + 15) & ~15
    OFF_BUFA = (OFF_CACHE + 64 * M + 63) & ~63
    OFF_BUFB = OFF_BUFA + stride_buf
    smem_bytes = (OFF_BUFA + 4 * stride_buf) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _SUP_30_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)

    if split_64reg:
        _emit_p1_64reg_gtilde(ir, tid, base_n, cap64, nb_m1, M, OFF_MOM, OFF_LT, OFF_ACT)
    else:
        # Original 256+128 p1 upgraded with `sp_gtilde`!
        cell = [ir.ld_g("%cell", str(k)) for k in range(9)]
        lanes_lo = 256 // M; sh_lo = {16: "4", 32: "5"}[lanes_lo]
        lanes_hi = 128 // M; sh_hi = {8: "3", 16: "4"}[lanes_hi]
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi\np1_lo:")
        la_lo = ir.ilshr(tid, sh_lo); ln_lo = ir.iand(tid, str(lanes_lo - 1))
        at_lo = ir.iadd(base_n, la_lo); ok_lo = ir.icmp("slt", at_lo, "%N")
        sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
        xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64")); ti = ir.bitcast(ti_f, "float", "i32")
        ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %st_lt, label %st_lt_e\nst_lt:")
        ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f); ir.emit("  br label %st_lt_e\nst_lt_e:")
        cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
        rb_lo = ir.imul(sa64_lo, cap64, "i64"); tiK_lo = ir.imul(ti, "%K")
        ir.emit("  br label %lo_hdr\nlo_hdr:")
        kp = ir.tmp("k"); kn = ir.tmp("kn")
        ir.emit(f"  {kp} = phi i32 [ {ln_lo}, %st_lt_e ], [ {kn}, %lo_mrg ]")
        ap = [ir.tmp(f"a{c}") for c in range(22)]; an = [ir.tmp(f"an{c}") for c in range(22)]
        for c in range(22): ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
        ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
        pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4); j = ir.iand(pk, "8388607")
        sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
        syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
        szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
        xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
        dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
        dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
        dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
        r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
        ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
        px_h = ir.tmp("pxh"); ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
        kn_h = ir.tmp("knh"); ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
        ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
        pac = ir.tmp("pac"); asl = ir.tmp("asl")
        ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
        ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
        ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(asl), "i64"), pk, "i32", 4); ir.emit("  br label %lo_cpe\nlo_cpe:")
        r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
        ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
        u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
        s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
        poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
        chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
        rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
        t = ir.fsub(rf, ir.sitofp32(k_bin))
        pb_b = ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16"); sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
        upd = [None] * 22; upd[0] = ir.fadd(ap[0], chi2); upd[1] = ir.fma(chi2, chi2, ap[1])
        for c in range(8):
            c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
            sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
            p = ir.fma(gt, sc, ir.fmul(sh, chi)); upd[2 + c] = ir.fadd(ap[2 + c], p)
            if c < 4:
                pc = ir.fmul(p, chi)
                upd[10 + c] = ir.fma(ux, pc, ap[10 + c]); upd[14 + c] = ir.fma(uy, pc, ap[14 + c]); upd[18 + c] = ir.fma(uz, pc, ap[18 + c])
        ir.emit("  br label %lo_mrg\nlo_mrg:")
        for c in range(22): ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {upd[c]}, %lo_cpe ]")
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {lanes_lo}\n  br label %lo_hdr\nlo_done:")
        wred_lo = [_shfl_sum_n(ir, ap[c], lanes_lo) for c in range(22)]
        ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
        for c in range(22): ir.st_s(ir.iadd(str(OFF_MOM + c * M), la_lo), wred_lo[c])
        ir.emit(f"  br i1 {ok_lo}, label %lo_ac, label %p1_sy\nlo_ac:")
        ir.st_g("%act_cnt", sa64_lo, ir.ld_s(ir.iadd(str(OFF_ACT), la_lo), "i32", 4), "i32", 4)
        ir.emit("  br label %p1_sy\np1_hi:")
        t_hi = ir.isub(tid, "256"); la_hi = ir.ilshr(t_hi, sh_hi); ln_hi = ir.iand(t_hi, str(lanes_hi - 1))
        at_hi = ir.iadd(base_n, la_hi); ok_hi = ir.icmp("slt", at_hi, "%N")
        sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
        xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
        cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
        rb_hi = ir.imul(sa64_hi, cap64, "i64"); tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
        ir.emit("  br label %hi_hdr\nhi_hdr:")
        kh = ir.tmp("kh"); khn = ir.tmp("khn")
        ir.emit(f"  {kh} = phi i32 [ {ln_hi}, %p1_hi ], [ {khn}, %hi_mrg ]")
        ah = [ir.tmp(f"h{c}") for c in range(20)]; ahn = [ir.tmp(f"hn{c}") for c in range(20)]
        for c in range(20): ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
        ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
        pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4); jh = ir.iand(pkh, "8388607")
        sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
        syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
        szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
        xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
        dxh = ir.fsub(ir.fma(szfh, cell[6], ir.fma(syfh, cell[3], ir.fma(sxfh, cell[0], xjh))), xh)
        dyh = ir.fsub(ir.fma(szfh, cell[7], ir.fma(syfh, cell[4], ir.fma(sxfh, cell[1], yjh))), yh)
        dzh = ir.fsub(ir.fma(szfh, cell[8], ir.fma(syfh, cell[5], ir.fma(sxfh, cell[2], zjh))), zh)
        r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
        ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg\nhi_b:")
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
            gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
            sc = ir.ld_s(pb_bh if c == 0 else ir.iadd(pb_bh, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_bh, str(c * 2 + 1)))
            pc = ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h))
            for m in range(5): uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
        ir.emit("  br label %hi_mrg\nhi_mrg:")
        for c in range(20): ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
        ir.emit(f"  {khn} = add nuw nsw i32 {kh}, {lanes_hi}\n  br label %hi_hdr\nhi_done:")
        wred_hi = [_shfl_sum_n(ir, ah[c], lanes_hi) for c in range(20)]
        ir.emit(f"  br i1 {ir.icmp('eq', ln_hi, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
        for c in range(20): ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * M), la_hi), wred_hi[c])
        ir.emit("  br label %p1_sy\np1_sy:"); ir.syncthreads()

    emit_rof_par_lr(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE,
                    moments_in_sram=True, off_mom=OFF_MOM, ltype_in_sram=True, off_lt=OFF_LT)

    # Packed-W (`pack_w_ks4_tn4`) Fit!
    if M == 16:
        mg = ir.iand(tid, "3"); ks = ir.iand(ir.ilshr(tid, "2"), "3"); cg = ir.ilshr(tid, "4")
        w_id = ir.ilshr(tid, "5"); csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        c0 = ir.ishl(cg, "2"); m0 = ir.ishl(mg, "2")
        my_c = ir.iadd(c0, ks); my_c64 = ir.zext64(my_c)
        bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0"); bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0")
        my_off0 = ir.iadd(ir.ishl(my_c, sh_m), m0)
        def st_my(buf, vals4, sync=True):
            bb = OFF_BUFA + buf * stride_buf; _st_s4(ir, ir.iadd(my_off0, str(bb)), *vals4)
            if sync: ir.syncthreads()
        def ld_my(buf):
            bb = OFF_BUFA + buf * stride_buf; return list(_ld_s4(ir, ir.iadd(my_off0, str(bb))))
        def mm(tag, w_arg, K, src_buf, init4):
            sb = OFF_BUFA + src_buf * stride_buf; chunk = K // 4
            k_start = ir.imul(ks, str(chunk))
            wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
            ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
            kp = f"%{tag}_k"; kn = f"%{tag}_kn"
            ir.emit(f"  {kp} = phi i32 [ 0, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
            ap2 = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
            an2 = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
            for j in range(4):
                for m in range(4): ir.emit(f"  {ap2[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an2[j][m]}, %{tag}_lp ]")
            k_abs0 = ir.iadd(k_start, kp)
            wbase = ir.iadd(wb0, ir.ishl(ir.zext64(kp), "5", "i64"), "i64")
            wvs = [ir.ld_g4(w_arg, wbase if u == 0 else ir.iadd(wbase, str(u * 32), "i64")) for u in range(3)]
            cur = [list(r) for r in ap2]
            for u in range(3):
                ku = k_abs0 if u == 0 else ir.iadd(k_abs0, str(u))
                xm = _ld_s4(ir, ir.iadd(ir.iadd(ir.ishl(ku, sh_m), m0), str(sb))); wu = wvs[u]
                nxt = [[None] * 4 for _ in range(4)]
                for j in range(4):
                    for m in range(4):
                        ov = an2[j][m] if u == 2 else ir.tmp("am")
                        ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                        nxt[j][m] = ov
                cur = nxt
            ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 3")
            ir.emit(f"  br i1 {ir.icmp('ult', kn, str(chunk))}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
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
        for i in range(4): s, ds = _silu_dsilu(ir, z1[i]); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
        st_my(0, h1, False); st_my(3, ds1, True)
        b2v = ir.ld_g("%b2", my_c64); z2 = mm("l2", "%w2", 96, 0, [b2v] * 4); w3v = ir.ld_g("%w3", my_c64)
        st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, z2[i])[1]) for i in range(4)], True)
        dh1 = mm("b2", "%w2T", 96, 1, [ir.ld_g("%w3", my_c64)] * 4); ds1r = ld_my(3)
        st_my(3, dh1, False); st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], True)
        dh0 = mm("b1", "%w1T", 96, 0, ld_my(3)); ds0r = ld_my(2); st_my(1, [ir.fmul(dh0[i], ds0r[i]) for i in range(4)], True)
        dd = mm("b0", "%w0T", 96, 1, [zero] * 4); st_my(0, dd, True)
    else:  # M == 8: mg=tid&1 (0..1 -> m0=0,4), ks=(tid>>1)&7 (0..7), cg=tid>>4 (0..23) -> uses pack_w_ks8? Wait: use ks=4 + mg=2?
        # Even better for M=8: ks=tid&3 (0..3 -> same pack_w_ks4_tn4!!), mg=(tid>>2)&1 (0..1 -> m0=0,4), cg=tid>>3? No, 96/4=24 -> 24*4*2=192 thr!
        # With 384 thr: ks=8 (chunk=12 or 9), mg=2 (4 atoms/thr), cg=24 -> 24*8*2=384 thr! Use pack_w_ks4_tn4 by having ks8_hi=(ks8>>1)=ks4 (0..3), ks8_lo=ks8&1 (split chunk in 2)!
        # Let's map: mg=tid&1, ks4=(tid>>2)&3, kh=(tid>>1)&1, cg=tid>>4 -> w_id=tid>>5, csub=cg&1 -> lane = (csub<<4)|(ks4<<2)|(kh<<1)|mg!
        # Wait: simpler! Just use ks4=(tid>>1)&3, kh=(tid>>3)&1, cg=tid>>4 -> wait: in pack_w_ks4_tn4, 32 lanes = 2 csub x 4 ks x 4 mg. Here 2 csub x 4 ks4 x 2 kh x 2 mg = 32 lanes!
        # For any lane, w_lane_off = (csub*4 + ks4)*4, and kp starts at kh*(chunk//2) -> EXACT SAME `pack_w_ks4_tn4` BUFFER!!
        mg = ir.iand(tid, "1"); kh = ir.iand(ir.ilshr(tid, "1"), "1"); ks = ir.iand(ir.ilshr(tid, "2"), "3"); cg = ir.ilshr(tid, "4")
        w_id = ir.ilshr(tid, "5"); csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        c0 = ir.ishl(cg, "2"); m0 = ir.ishl(mg, "2")
        my_c = ir.iadd(c0, ks); my_c64 = ir.zext64(my_c)
        bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0"); bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0")
        is_kh0 = ir.icmp("eq", kh, "0")
        my_off0 = ir.iadd(ir.ishl(my_c, sh_m), m0)
        def st_my(buf, vals4, sync=True):
            bb = OFF_BUFA + buf * stride_buf
            lt = ir.lbl("sm"); le = ir.lbl("sme")
            ir.emit(f"  br i1 {is_kh0}, label %{lt}, label %{le}\n{lt}:")
            _st_s4(ir, ir.iadd(my_off0, str(bb)), *vals4)
            ir.emit(f"  br label %{le}\n{le}:")
            if sync: ir.syncthreads()
        def ld_my(buf):
            bb = OFF_BUFA + buf * stride_buf; return list(_ld_s4(ir, ir.iadd(my_off0, str(bb))))
        def mm8(tag, w_arg, K, src_buf, init4):
            sb = OFF_BUFA + src_buf * stride_buf; chunk = K // 4; half = chunk // 2  # K=72: chunk=18, half=9; K=96: chunk=24, half=12!
            k_start = ir.iadd(ir.imul(ks, str(chunk)), ir.imul(kh, str(half)))
            wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
            kp0 = ir.imul(kh, str(half)); kpend = ir.iadd(kp0, str(half))
            ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
            kp = f"%{tag}_k"; kn = f"%{tag}_kn"
            ir.emit(f"  {kp} = phi i32 [ {kp0}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
            ap2 = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
            an2 = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
            for j in range(4):
                for m in range(4): ir.emit(f"  {ap2[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an2[j][m]}, %{tag}_lp ]")
            k_abs0 = ir.iadd(ir.imul(ks, str(chunk)), kp)
            wbase = ir.iadd(wb0, ir.ishl(ir.zext64(kp), "5", "i64"), "i64")
            wvs = [ir.ld_g4(w_arg, wbase if u == 0 else ir.iadd(wbase, str(u * 32), "i64")) for u in range(3)]
            cur = [list(r) for r in ap2]
            for u in range(3):
                ku = k_abs0 if u == 0 else ir.iadd(k_abs0, str(u))
                xm = _ld_s4(ir, ir.iadd(ir.iadd(ir.ishl(ku, sh_m), m0), str(sb))); wu = wvs[u]
                nxt = [[None] * 4 for _ in range(4)]
                for j in range(4):
                    for m in range(4):
                        ov = an2[j][m] if u == 2 else ir.tmp("am")
                        ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                        nxt[j][m] = ov
                cur = nxt
            ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 3")
            ir.emit(f"  br i1 {ir.icmp('ult', kn, kpend)}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
            out = []
            for m in range(4):
                # Reduce kh via xor 2 FIRST, then ks via xor 8 & xor 4!
                r0 = ir.fadd(an2[0][m], ir.shfl_xor_f32(an2[0][m], "2"))
                r1 = ir.fadd(an2[1][m], ir.shfl_xor_f32(an2[1][m], "2"))
                r2 = ir.fadd(an2[2][m], ir.shfl_xor_f32(an2[2][m], "2"))
                r3 = ir.fadd(an2[3][m], ir.shfl_xor_f32(an2[3][m], "2"))
                t0 = ir.fadd(ir.sel(bit1, r2, r0), ir.shfl_xor_f32(ir.sel(bit1, r0, r2), "8"))
                t1 = ir.fadd(ir.sel(bit1, r3, r1), ir.shfl_xor_f32(ir.sel(bit1, r1, r3), "8"))
                v = ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), "4"))
                out.append(v if init4[m] == zero else ir.fadd(init4[m], v))
            return out
        b0v = ir.ld_g("%b0", my_c64); z0 = mm8("l0", "%w0", 72, 0, [b0v] * 4)
        h0, ds0 = zip(*[_silu_dsilu(ir, v) for v in z0]); st_my(1, list(h0), False); st_my(2, list(ds0), True)
        b1v = ir.ld_g("%b1", my_c64); z1 = mm8("l1", "%w1", 96, 1, [b1v] * 4)
        h0r = ld_my(1); h1, ds1 = [], []
        for i in range(4): s, ds = _silu_dsilu(ir, z1[i]); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
        st_my(0, h1, False); st_my(3, ds1, True)
        b2v = ir.ld_g("%b2", my_c64); z2 = mm8("l2", "%w2", 96, 0, [b2v] * 4); w3v = ir.ld_g("%w3", my_c64)
        st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, z2[i])[1]) for i in range(4)], True)
        dh1 = mm8("b2", "%w2T", 96, 1, [ir.ld_g("%w3", my_c64)] * 4); ds1r = ld_my(3)
        st_my(3, dh1, False); st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], True)
        dh0 = mm8("b1", "%w1T", 96, 0, ld_my(3)); ds0r = ld_my(2); st_my(1, [ir.fmul(dh0[i], ds0r[i]) for i in range(4)], True)
        dd = mm8("b0", "%w0T", 96, 1, [zero] * 4); st_my(0, dd, True)

    emit_roba_par_lr(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB,
                     moments_in_sram=True, off_mom=OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m4_packed_ir(fn_name: str, split_64reg: bool) -> tuple:
    """M=4, 384 thr with `pack_w_ks16_tn4` (100% coalesced, streaming u, zero-pad K=72 -> ZERO branch!) + `sp_gtilde`!"""
    M = 4; n_threads = 384; sh_m = "2"
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_MOM, OFF_LT, OFF_ACT, OFF_CACHE = 512, 680, 684, 688
    OFF_BUFA = 1024; OFF_BUFB = 1408; OFF_P1SCR = 1792
    smem_bytes = 2048 * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _SUP_30_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)

    if split_64reg:
        _emit_p1_64reg_gtilde(ir, tid, base_n, cap64, nb_m1, M, OFF_MOM, OFF_LT, OFF_ACT)
    else:
        cell = [ir.ld_g("%cell", str(k)) for k in range(9)]
        sub = ir.iand(tid, "31")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi\np1_lo:")
        w_lo = ir.ilshr(tid, "5"); la_lo = ir.iand(w_lo, "3"); grp_lo = ir.ilshr(w_lo, "2")
        lane64 = ir.iadd(ir.ishl(grp_lo, "5"), sub); at_lo = ir.iadd(base_n, la_lo); ok_lo = ir.icmp("slt", at_lo, "%N")
        sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
        xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64")); ti = ir.bitcast(ti_f, "float", "i32")
        ir.emit(f"  br i1 {ir.icmp('eq', lane64, '0')}, label %st_lt, label %st_lt_e\nst_lt:")
        ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f); ir.emit("  br label %st_lt_e\nst_lt_e:")
        cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
        rb_lo = ir.imul(sa64_lo, cap64, "i64"); tiK_lo = ir.imul(ti, "%K")
        ir.emit("  br label %lo_hdr\nlo_hdr:")
        kp = ir.tmp("k"); kn = ir.tmp("kn")
        ir.emit(f"  {kp} = phi i32 [ {lane64}, %st_lt_e ], [ {kn}, %lo_mrg ]")
        ap = [ir.tmp(f"a{c}") for c in range(22)]; an = [ir.tmp(f"an{c}") for c in range(22)]
        for c in range(22): ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
        ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
        pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4); j = ir.iand(pk, "8388607")
        sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
        syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
        szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
        xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
        dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
        dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
        dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
        r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
        ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
        px_h = ir.tmp("pxh"); ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
        kn_h = ir.tmp("knh"); ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
        ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
        pac = ir.tmp("pac"); asl = ir.tmp("asl")
        ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
        ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
        ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(asl), "i64"), pk, "i32", 4); ir.emit("  br label %lo_cpe\nlo_cpe:")
        r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
        ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
        u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
        s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
        poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
        chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
        rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
        t = ir.fsub(rf, ir.sitofp32(k_bin))
        pb_b = ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16"); sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
        upd = [None] * 22; upd[0] = ir.fadd(ap[0], chi2); upd[1] = ir.fma(chi2, chi2, ap[1])
        for c in range(8):
            c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
            sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
            p = ir.fma(gt, sc, ir.fmul(sh, chi)); upd[2 + c] = ir.fadd(ap[2 + c], p)
            if c < 4:
                pc = ir.fmul(p, chi)
                upd[10 + c] = ir.fma(ux, pc, ap[10 + c]); upd[14 + c] = ir.fma(uy, pc, ap[14 + c]); upd[18 + c] = ir.fma(uz, pc, ap[18 + c])
        ir.emit("  br label %lo_mrg\nlo_mrg:")
        for c in range(22): ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {upd[c]}, %lo_cpe ]")
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 64\n  br label %lo_hdr\nlo_done:")
        wred_lo = [ir.shfl_sum32(ap[c]) for c in range(22)]
        ir.emit(f"  br i1 {ir.icmp('eq', sub, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
        wb_lo = ir.iadd(str(OFF_P1SCR), ir.iadd(ir.imul(grp_lo, "88"), la_lo))
        for c in range(22): ir.st_s(wb_lo if c == 0 else ir.iadd(wb_lo, str(c * 4)), wred_lo[c])
        ir.emit("  br label %p1_sy\np1_hi:")
        la_hi = ir.isub(ir.ilshr(tid, "5"), "8"); at_hi = ir.iadd(base_n, la_hi); ok_hi = ir.icmp("slt", at_hi, "%N")
        sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
        xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
        cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
        rb_hi = ir.imul(sa64_hi, cap64, "i64"); tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
        ir.emit("  br label %hi_hdr\nhi_hdr:")
        kh = ir.tmp("kh"); khn = ir.tmp("khn")
        ir.emit(f"  {kh} = phi i32 [ {sub}, %p1_hi ], [ {khn}, %hi_mrg ]")
        ah = [ir.tmp(f"h{c}") for c in range(20)]; ahn = [ir.tmp(f"hn{c}") for c in range(20)]
        for c in range(20): ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
        ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
        pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4); jh = ir.iand(pkh, "8388607")
        sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
        syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
        szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
        xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
        dxh = ir.fsub(ir.fma(szfh, cell[6], ir.fma(syfh, cell[3], ir.fma(sxfh, cell[0], xjh))), xh)
        dyh = ir.fsub(ir.fma(szfh, cell[7], ir.fma(syfh, cell[4], ir.fma(sxfh, cell[1], yjh))), yh)
        dzh = ir.fsub(ir.fma(szfh, cell[8], ir.fma(syfh, cell[5], ir.fma(sxfh, cell[2], zjh))), zh)
        r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
        ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg\nhi_b:")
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
            gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
            sc = ir.ld_s(pb_bh if c == 0 else ir.iadd(pb_bh, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_bh, str(c * 2 + 1)))
            pc = ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h))
            for m in range(5): uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
        ir.emit("  br label %hi_mrg\nhi_mrg:")
        for c in range(20): ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
        ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 32\n  br label %hi_hdr\nhi_done:")
        wred_hi = [ir.shfl_sum32(ah[c]) for c in range(20)]
        ir.emit(f"  br i1 {ir.icmp('eq', sub, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
        for c in range(20): ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * 4), la_hi), wred_hi[c])
        ir.emit("  br label %p1_sy\np1_sy:"); ir.syncthreads()
        at_wb = ir.iadd(base_n, tid)
        ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', tid, '4'), ir.icmp('slt', at_wb, '%N'), 'i1')}, label %wb_ac, label %wb_ace\nwb_ac:")
        ir.st_g("%act_cnt", ir.sext64(at_wb), ir.ld_s(ir.iadd(str(OFF_ACT), tid), "i32", 4), "i32", 4); ir.emit("  br label %wb_ace\nwb_ace:")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '88')}, label %p1_sum, label %p1_s2\np1_sum:")
        ir.st_s(ir.iadd(str(OFF_MOM), tid), ir.fadd(ir.ld_s(ir.iadd(str(OFF_P1SCR), tid)), ir.ld_s(ir.iadd(str(OFF_P1SCR + 88), tid))))
        ir.emit("  br label %p1_s2\np1_s2:"); ir.syncthreads()

    emit_rof_par_lr(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE,
                    moments_in_sram=True, off_mom=OFF_MOM, ltype_in_sram=True, off_lt=OFF_LT)

    # Zero-pad OFF_BUFA[72*4..96*4] so K=72 has ZERO branch in mm16_pk!
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %zp72, label %zp72_e\nzp72:")
    ir.st_s(ir.iadd(str(OFF_BUFA + 288), tid), zero); ir.emit("  br label %zp72_e\nzp72_e:"); ir.syncthreads()

    ks = ir.iand(tid, "15"); w_id = ir.ilshr(tid, "5"); lane = ir.iand(tid, "31")
    k_start = ir.imul(ks, "6")
    w_base = ir.zext64(ir.iadd(ir.imul(w_id, "768"), ir.ishl(lane, "2")))
    bit3 = ir.icmp("ne", ir.iand(ks, "8"), "0"); bit2 = ir.icmp("ne", ir.iand(ks, "4"), "0")
    bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0"); bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
    ch_r = ir.ilshr(tid, "2"); ch_r64 = ir.zext64(ch_r)

    def mm16_pk(tag: str, w_arg: str, src_off: int, init_r: str) -> str:
        # Stream u=0..5 (1 ld_g4 per u -> ONLY 24 live regs instead of 40!)
        acc = [[zero] * 4 for _ in range(4)]
        for u in range(6):
            wu = ir.ld_g4(w_arg, w_base if u == 0 else ir.iadd(w_base, str(u * 128), "i64"))
            ku = k_start if u == 0 else ir.iadd(k_start, str(u))
            xm = _ld_s4(ir, ir.iadd(str(src_off), ir.ishl(ku, "2")))
            for j in range(4):
                for m in range(4):
                    acc[j][m] = ir.fmul(wu[j], xm[m]) if u == 0 else ir.fma(wu[j], xm[m], acc[j][m])
        a8 = [[ir.fadd(ir.sel(bit3, acc[j + 2][m], acc[j][m]), ir.shfl_xor_f32(ir.sel(bit3, acc[j][m], acc[j + 2][m]), "8")) for m in range(4)] for j in range(2)]
        a4 = [ir.fadd(ir.sel(bit2, a8[1][m], a8[0][m]), ir.shfl_xor_f32(ir.sel(bit2, a8[0][m], a8[1][m]), "4")) for m in range(4)]
        a2 = [ir.fadd(ir.sel(bit1, a4[m + 2], a4[m]), ir.shfl_xor_f32(ir.sel(bit1, a4[m], a4[m + 2]), "2")) for m in range(2)]
        v = ir.fadd(ir.sel(bit0, a2[1], a2[0]), ir.shfl_xor_f32(ir.sel(bit0, a2[0], a2[1]), "1"))
        return v if init_r == zero else ir.fadd(init_r, v)

    z0 = mm16_pk("l0", "%w0", OFF_BUFA, ir.ld_g("%b0", ch_r64)); h0, ds0 = _silu_dsilu(ir, z0)
    ir.st_s(ir.iadd(str(OFF_BUFB), tid), h0); ir.syncthreads()
    z1 = mm16_pk("l1", "%w1", OFF_BUFB, ir.ld_g("%b1", ch_r64)); s1, ds1 = _silu_dsilu(ir, z1)
    ir.st_s(ir.iadd(str(OFF_BUFA), tid), ir.fadd(h0, s1)); ir.syncthreads()
    z2 = mm16_pk("l2", "%w2", OFF_BUFA, ir.ld_g("%b2", ch_r64)); _, ds2 = _silu_dsilu(ir, z2)
    w3_r = ir.ld_g("%w3", ch_r64)
    ir.st_s(ir.iadd(str(OFF_BUFB), tid), ir.fmul(w3_r, ds2)); ir.syncthreads()
    dh1 = mm16_pk("b2", "%w2T", OFF_BUFB, w3_r)
    ir.st_s(ir.iadd(str(OFF_BUFA), tid), ir.fmul(dh1, ds1)); ir.syncthreads()
    dh0 = mm16_pk("b1", "%w1T", OFF_BUFA, dh1)
    ir.st_s(ir.iadd(str(OFF_BUFB), tid), ir.fmul(dh0, ds0)); ir.syncthreads()
    dd = mm16_pk("b0", "%w0T", OFF_BUFB, zero)
    ir.st_s(ir.iadd(str(OFF_BUFA), tid), dd); ir.syncthreads()

    emit_roba_par_lr(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB,
                     moments_in_sram=True, off_mom=OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m8_par_ks8_packed_ir(fn_name: str = "sup_m8_par_ks8_packed") -> tuple:
    M = 8; unroll = 3; n_threads = 384; sh_m = "3"
    stride_buf = 96 * M  # 768
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_CELL = 500  # 9 floats -> 509
    OFF_MOM = 512   # 42 * 8 = 336 -> 848
    OFF_LT = 848    # 8 -> 856
    OFF_ACT = 856   # 8 -> 864
    OFF_CACHE = 896 # 64 * 8 = 512 -> 1408
    OFF_BUFA = 1408 # 4 * 768 = 3072 -> 4480 (17,920 B SMEM!)
    OFF_BUFB = OFF_BUFA + stride_buf
    smem_bytes = (OFF_BUFA + 4 * stride_buf) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _SUP_30_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")

    # Coop load constants + cell[0..8] into SMEM (saves 9 regs!)
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc_cell, label %lc_celle\nlc_cell:")
    ir.st_s(ir.iadd(str(OFF_CELL), tid), ir.ld_g("%cell", tid64))
    ir.emit("  br label %lc_celle\nlc_celle:")
    ir.syncthreads()

    def c_s(k: int):
        return ir.ld_s_const(OFF_CELL + k)

    # Zero-2nd-barrier split-channel P1 (256 lo: 32 lanes/atom; 128 hi: 16 lanes/atom) with `sp_gtilde` + `un2=1`!
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi\np1_lo:")
    la_lo = ir.ilshr(tid, "5"); ln_lo = ir.iand(tid, "31")
    at_lo = ir.iadd(base_n, la_lo); ok_lo = ir.icmp("slt", at_lo, "%N")
    sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64")); ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %st_lt, label %st_lt_e\nst_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f); ir.emit("  br label %st_lt_e\nst_lt_e:")
    cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
    rb_lo = ir.imul(sa64_lo, cap64, "i64"); tiK_lo = ir.imul(ti, "%K")
    ir.emit("  br label %lo_hdr\nlo_hdr:")
    kp = ir.tmp("k"); kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {ln_lo}, %st_lt_e ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(22)]; an = [ir.tmp(f"an{c}") for c in range(22)]
    for c in range(22): ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4); j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, c_s(6), ir.fma(syf, c_s(3), ir.fma(sxf, c_s(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, c_s(7), ir.fma(syf, c_s(4), ir.fma(sxf, c_s(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, c_s(8), ir.fma(syf, c_s(5), ir.fma(sxf, c_s(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
    px_h = ir.tmp("pxh"); ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kn_h = ir.tmp("knh"); ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
    pac = ir.tmp("pac"); asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(asl), "i64"), pk, "i32", 4); ir.emit("  br label %lo_cpe\nlo_cpe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16"); sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    upd = [None] * 22; upd[0] = ir.fadd(ap[0], chi2); upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
        p = ir.fma(gt, sc, ir.fmul(sh, chi)); upd[2 + c] = ir.fadd(ap[2 + c], p)
        if c < 4:
            pc = ir.fmul(p, chi)
            upd[10 + c] = ir.fma(ux, pc, ap[10 + c]); upd[14 + c] = ir.fma(uy, pc, ap[14 + c]); upd[18 + c] = ir.fma(uz, pc, ap[18 + c])
    ir.emit("  br label %lo_mrg\nlo_mrg:")
    for c in range(22): ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {upd[c]}, %lo_cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 32\n  br label %lo_hdr\nlo_done:")
    wred_lo = [ir.shfl_sum32(ap[c]) for c in range(22)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
    for c in range(22): ir.st_s(ir.iadd(str(OFF_MOM + c * 8), la_lo), wred_lo[c])
    ir.emit(f"  br i1 {ok_lo}, label %lo_ac, label %p1_sy\nlo_ac:")
    ir.st_g("%act_cnt", sa64_lo, ir.ld_s(ir.iadd(str(OFF_ACT), la_lo), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_hi:")

    t_hi = ir.isub(tid, "256"); la_hi = ir.ilshr(t_hi, "4"); ln_hi = ir.iand(t_hi, "15")
    at_hi = ir.iadd(base_n, la_hi); ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64"); tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    ir.emit("  br label %hi_hdr\nhi_hdr:")
    kh = ir.tmp("kh"); khn = ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {ln_hi}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"h{c}") for c in range(20)]; ahn = [ir.tmp(f"hn{c}") for c in range(20)]
    for c in range(20): ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4); jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, c_s(6), ir.fma(syfh, c_s(3), ir.fma(sxfh, c_s(0), xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, c_s(7), ir.fma(syfh, c_s(4), ir.fma(sxfh, c_s(1), yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, c_s(8), ir.fma(syfh, c_s(5), ir.fma(sxfh, c_s(2), zjh))), zh)
    r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg\nhi_b:")
    rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14))); inv_rh = ir.frcp(rh)
    uxh = ir.fmul(dxh, inv_rh); uyh = ir.fmul(dyh, inv_rh); uzh = ir.fmul(dzh, inv_rh)
    u_eh = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), rh), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_eh = ir.fsub(f32_lit(1.0), u_eh); u2h = ir.fmul(u_eh, u_eh)
    polyh = ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chih = ir.fmul(ir.fmul(u2h, u2h), polyh); chi2h = ir.fmul(chih, chih)
    rfh = ir.fmul(rh, "%inv_h"); kbh = ir.fptosi32(rfh); k_bh = ir.sel(ir.icmp("slt", kbh, nb_m1), kbh, nb_m1, "i32")
    th = ir.fsub(rfh, ir.sitofp32(k_bh))
    pb_bh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16"); sb_bh = ir.imul(ir.sext64(k_bh), "32", "i64")
    s3l = f32_lit(S3)
    b2h = [
        ir.fmul(s3l, ir.fmul(uxh, uyh)), ir.fmul(s3l, ir.fmul(uyh, uzh)),
        ir.fma(f32_lit(1.5), ir.fmul(uzh, uzh), f32_lit(-0.5)),
        ir.fmul(s3l, ir.fmul(uxh, uzh)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
    ]
    uh = [None] * 20
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_bh if c == 0 else ir.iadd(sb_bh, str(c * 4), "i64"))
        gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_bh if c == 0 else ir.iadd(pb_bh, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_bh, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h))
        for m in range(5): uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
    ir.emit("  br label %hi_mrg\nhi_mrg:")
    for c in range(20): ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 16\n  br label %hi_hdr\nhi_done:")
    wred_hi = [_shfl_sum_n(ir, ah[c], 16) for c in range(20)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_hi, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
    for c in range(20): ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * 8), la_hi), wred_hi[c])
    ir.emit("  br label %p1_sy\np1_sy:"); ir.syncthreads()

    emit_rof_par_lr(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE,
                    moments_in_sram=True, off_mom=OFF_MOM, ltype_in_sram=True, off_lt=OFF_LT)

    # Exact ks=8 M=8 Fit with 100%-coalesced `pack_w_ks8_tn4` (`[12 warps, K//8, 2 csub, 8 ks, 4 out]`)!
    mg = ir.iand(tid, "1"); ks = ir.iand(ir.ilshr(tid, "1"), "7"); cg = ir.ilshr(tid, "4")
    w_id = ir.ilshr(tid, "5"); csub = ir.iand(cg, "1")
    w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "3"), ks), "2")  # (csub*8 + ks)*4 in 0..60
    c0 = ir.ishl(cg, "2"); m0 = ir.ishl(mg, "2")
    my_c = ir.iadd(c0, ir.iand(ks, "3")); my_c64 = ir.zext64(my_c)
    my_m2 = ir.iadd(m0, ir.ilshr(ir.iand(ks, "4"), "1"))
    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0"); bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0"); bit2 = ir.icmp("ne", ir.iand(ks, "4"), "0")
    my_off2 = ir.iadd(str(OFF_BUFA), ir.iadd(ir.ishl(my_c, sh_m), my_m2))

    def st_my2(buf: int, vals2, sync: bool = True):
        bb = buf * stride_buf
        o0 = my_off2 if bb == 0 else ir.iadd(my_off2, str(bb))
        ir.st_s(o0, vals2[0]); ir.st_s(ir.iadd(o0, "1"), vals2[1])
        if sync: ir.syncthreads()

    def ld_my2(buf: int):
        bb = buf * stride_buf
        o0 = my_off2 if bb == 0 else ir.iadd(my_off2, str(bb))
        return [ir.ld_s(o0), ir.ld_s(ir.iadd(o0, "1"))]

    def mm8_pk(tag: str, w_arg: str, K: int, src_buf: int, init2):
        sb = OFF_BUFA + src_buf * stride_buf; chunk = K // 8
        k_start = ir.imul(ks, str(chunk))
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 64)), w_lane_off))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ 0, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap2 = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an2 = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4): ir.emit(f"  {ap2[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an2[j][m]}, %{tag}_lp ]")
        k_abs0 = ir.iadd(k_start, kp)
        wbase = ir.iadd(wb0, ir.ishl(ir.zext64(kp), "6", "i64"), "i64")
        wvs = [ir.ld_g4(w_arg, wbase if u == 0 else ir.iadd(wbase, str(u * 64), "i64")) for u in range(unroll)]
        cur = [list(r) for r in ap2]
        for u in range(unroll):
            ku = k_abs0 if u == 0 else ir.iadd(k_abs0, str(u))
            xm = _ld_s4(ir, ir.iadd(str(sb), ir.iadd(ir.ishl(ku, sh_m), m0))); wu = wvs[u]
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an2[j][m] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, str(chunk))}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        out = []
        for ms in range(2):
            a2 = [ir.fadd(ir.sel(bit2, an2[j][ms + 2], an2[j][ms]), ir.shfl_xor_f32(ir.sel(bit2, an2[j][ms], an2[j][ms + 2]), "8")) for j in range(4)]
            t0 = ir.fadd(ir.sel(bit1, a2[2], a2[0]), ir.shfl_xor_f32(ir.sel(bit1, a2[0], a2[2]), "4"))
            t1 = ir.fadd(ir.sel(bit1, a2[3], a2[1]), ir.shfl_xor_f32(ir.sel(bit1, a2[1], a2[3]), "4"))
            v = ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), "2"))
            out.append(v if init2[ms] == zero else ir.fadd(init2[ms], v))
        return out

    b0v = ir.ld_g("%b0", my_c64); z0 = mm8_pk("l0", "%w0", 72, 0, [b0v, b0v])
    h0, ds0 = zip(*[_silu_dsilu(ir, v) for v in z0]); st_my2(1, list(h0), False); st_my2(2, list(ds0), True)
    b1v = ir.ld_g("%b1", my_c64); z1 = mm8_pk("l1", "%w1", 96, 1, [b1v, b1v])
    h0r = ld_my2(1); h1, ds1 = [], []
    for i in range(2): s, ds = _silu_dsilu(ir, z1[i]); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my2(0, h1, False); st_my2(3, ds1, True)
    b2v = ir.ld_g("%b2", my_c64); z2 = mm8_pk("l2", "%w2", 96, 0, [b2v, b2v]); w3v = ir.ld_g("%w3", my_c64)
    st_my2(1, [ir.fmul(w3v, _silu_dsilu(ir, z2[i])[1]) for i in range(2)], True)
    dh1 = mm8_pk("b2", "%w2T", 96, 1, [ir.ld_g("%w3", my_c64)] * 2); ds1r = ld_my2(3)
    st_my2(3, dh1, False); st_my2(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(2)], True)
    dh0 = mm8_pk("b1", "%w1T", 96, 0, ld_my2(3)); ds0r = ld_my2(2); st_my2(1, [ir.fmul(dh0[i], ds0r[i]) for i in range(2)], True)
    dd = mm8_pk("b0", "%w0T", 96, 1, [zero, zero]); st_my2(0, dd, True)

    emit_roba_par_lr(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB,
                     moments_in_sram=True, off_mom=OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_rof_par_lr_m(ir, tid, base_n, n64, M, off_wa1, off_wa2, off_wp2, off_mean, off_istd, off_te, off_bufa, cache_off):
    """Exact copy of emit_rof_par_lr supporting M in (4, 8, 16, 32)!"""
    zero = f32_lit(0.0); sh_m = {4: "2", 8: "3", 16: "4", 32: "5"}[M]; g_sz = max(32, 4 * M)
    def _bcast4(gb, val, k): return ir.shfl_idx_f32(val, gb if k == 0 else ir.iadd(gb, str(k)))
    def _sel4(c0, c1, c2, v0, v1, v2, v3): return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))
    def _ld_m(a64, ch): return ir.ld_g("%moments", a64 if ch == 0 else ir.iadd(ir.imul(str(ch), n64, "i64"), a64, "i64"))
    def _ld_md(a64, ch_i): return ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_i), n64, "i64"), a64, "i64"))
    def _st_d(las, col, val, guard):
        lt = ir.lbl("sd"); le = ir.lbl("sde")
        ir.emit(f"  br i1 {guard}, label %{lt}, label %{le}\n{lt}:")
        nv = ir.fmul(ir.fsub(val, ir.ld_s_const(off_mean + col)), ir.ld_s_const(off_istd + col))
        ir.st_s(ir.iadd(str(off_bufa + col * M), las), nv); ir.emit(f"  br label %{le}\n{le}:")
    def _st_dd(las, col_i, val, guard):
        lt = ir.lbl("sdd"); le = ir.lbl("sdde")
        ir.emit(f"  br i1 {guard}, label %{lt}, label %{le}\n{lt}:")
        nv = ir.fmul(ir.fsub(val, ir.ld_s(ir.iadd(str(off_mean), col_i))), ir.ld_s(ir.iadd(str(off_istd), col_i)))
        ir.st_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(col_i, sh_m), las)), nv); ir.emit(f"  br label %{le}\n{le}:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %rfp1_g0, label %rfp1_g1c\nrfp1_g0:")
    la = ir.ilshr(tid, "2"); ci = ir.iand(tid, "3"); gb = ir.iand(tid, "28")
    in_m = ir.icmp("ult", tid, str(4 * M))
    atom = ir.iadd(base_n, la); ok = ir.iand(in_m, ir.icmp("slt", atom, "%N"), "i1")
    a64 = ir.sext64(ir.sel(ok, atom, "0", "i32")); las = ir.sel(in_m, la, "0", "i32")
    cb = ir.iadd(str(cache_off), ir.ishl(las, "6"))
    c0 = ir.icmp("eq", ci, "0"); c1 = ir.icmp("eq", ci, "1"); c2 = ir.icmp("eq", ci, "2")
    div0_f = ir.fsqrt(ir.fadd(_ld_m(a64, 0), f32_lit(0.25)))
    divp_f = ir.fsqrt(ir.fadd(_ld_m(a64, 1), f32_lit(0.25)))
    inv0_f = ir.fdiv(f32_lit(1.0), div0_f); invp_f = ir.fdiv(f32_lit(1.0), divp_f)
    ir.emit(f"  br i1 {ir.iand(in_m, c0, 'i1')}, label %rfp1_c0, label %rfp1_c0e\nrfp1_c0:")
    ir.st_s(cb, inv0_f); ir.st_s(ir.iadd(cb, "1"), invp_f); ir.emit("  br label %rfp1_c0e\nrfp1_c0e:")
    _st_dd(las, ci, ir.fmul(_ld_md(a64, ir.iadd("2", ci)), inv0_f), in_m)
    _st_dd(las, ir.iadd("4", ci), ir.fmul(_ld_md(a64, ir.iadd("6", ci)), inv0_f), in_m)
    _st_d(las, 60, div0_f, ir.iand(in_m, c0, "i1")); _st_d(las, 61, divp_f, ir.iand(in_m, c1, "i1"))
    ir.emit(f"  br i1 {ir.iand(in_m, ir.icmp('uge', ci, '2'), 'i1')}, label %rfp1_z70, label %rfp1_z70e\nrfp1_z70:")
    ir.st_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(ir.iadd("68", ci), sh_m), las)), zero); ir.emit("  br label %rfp1_z70e\nrfp1_z70e:")
    lt_f = ir.ld_g("%ltype", a64, "i32", 4); te_b = ir.ishl(lt_f, "3")
    _st_dd(las, ir.iadd("62", ci), ir.ld_s(ir.iadd(str(off_te), ir.iadd(te_b, ci))), in_m)
    _st_dd(las, ir.iadd("66", ci), ir.ld_s(ir.iadd(str(off_te + 4), ir.iadd(te_b, ci))), in_m)
    wp0_f = [ir.ld_s_const(off_wp2 + r * 2) for r in range(4)]; wp1_f = [ir.ld_s_const(off_wp2 + r * 2 + 1) for r in range(4)]
    m2_b = ir.iadd("22", ir.ishl(ci, "2"))
    xm2 = [ir.fmul(_ld_md(a64, m2_b if r == 0 else ir.iadd(m2_b, str(r))), invp_f) for r in range(4)]
    a2m = _align4_s(ir, xm2, off_wa2)
    p_c = ir.dot4(a2m, wp0_f); q_c = ir.dot4(a2m, wp1_f)
    pv_s = [_bcast4(gb, p_c, k) for k in range(4)]; qv_s = [_bcast4(gb, q_c, k) for k in range(4)]
    ir.emit(f"  br i1 {in_m}, label %rfp1_c2, label %rfp1_c2e\nrfp1_c2:")
    ir.st_s(ir.iadd(cb, ir.iadd("2", ci)), p_c); ir.st_s(ir.iadd(cb, ir.iadd("7", ci)), q_c)
    _st_s4(ir, ir.iadd(cb, ir.iadd("24", ir.ishl(ci, "2"))), *xm2); _st_s4(ir, ir.iadd(cb, ir.iadd("44", ir.ishl(ci, "2"))), *a2m)
    ir.emit("  br label %rfp1_c2e\nrfp1_c2e:")
    xm4 = [ir.fmul(_ld_m(a64, 38 + r), invp_f) for r in range(4)]; a2_4 = _align4_s(ir, xm4, off_wa2)
    pv_s.append(ir.dot4(a2_4, wp0_f)); qv_s.append(ir.dot4(a2_4, wp1_f))
    ir.emit(f"  br i1 {ir.iand(in_m, c0, 'i1')}, label %rfp1_c4, label %rfp1_c4e\nrfp1_c4:")
    ir.st_s(ir.iadd(cb, "6"), pv_s[4]); ir.st_s(ir.iadd(cb, "11"), qv_s[4])
    _st_s4(ir, ir.iadd(cb, "40"), *xm4); _st_s4(ir, ir.iadd(cb, "60"), *a2_4)
    ir.emit("  br label %rfp1_c4e\nrfp1_c4e:")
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
    ir.emit("  br label %rfp1_s\nrfp1_g1c:")
    t1 = ir.isub(tid, str(g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', t1, str(g_sz))}, label %rfp1_g1, label %rfp1_s\nrfp1_g1:")
    la1 = ir.ilshr(t1, "2"); ci1 = ir.iand(t1, "3"); gb1 = ir.iand(t1, "28")
    in_m1 = ir.icmp("ult", t1, str(4 * M)); at1 = ir.iadd(base_n, la1); ok1 = ir.iand(in_m1, ir.icmp("slt", at1, "%N"), "i1")
    a64_1 = ir.sext64(ir.sel(ok1, at1, "0", "i32")); las1 = ir.sel(in_m1, la1, "0", "i32")
    cb1 = ir.iadd(str(cache_off), ir.ishl(las1, "6"))
    c0_1 = ir.icmp("eq", ci1, "0"); c1_1 = ir.icmp("eq", ci1, "1"); c2_1 = ir.icmp("eq", ci1, "2")
    invp1 = ir.fdiv(f32_lit(1.0), ir.fsqrt(ir.fadd(_ld_m(a64_1, 1), f32_lit(0.25))))
    w1_col = [ir.ld_s(ir.iadd(str(off_wa1 + r * 4), ci1)) for r in range(4)]
    a1_my = [ir.dot4([ir.fmul(_ld_m(a64_1, 10 + m * 4 + r), invp1) for r in range(4)], w1_col) for m in range(3)]
    ir.emit(f"  br i1 {in_m1}, label %rfp1_a1, label %rfp1_a1e\nrfp1_a1:")
    for m in range(3): ir.st_s(ir.iadd(cb1, ir.iadd(str(12 + m * 4), ci1)), a1_my[m])
    ir.emit("  br label %rfp1_a1e\nrfp1_a1e:")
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
    ir.emit("  br label %rfp1_s\nrfp1_s:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(2 * g_sz))}, label %rfp2_go, label %rfp2_s\nrfp2_go:")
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
        _sel4(c0_2, c1_2, c2_2, a1_s2[2][1], a1_s2[2][1], a1_s2[2][1], a1_s2[2][2]), q1x, q1y, q1z)
    sc_q1 = _sel4(c0_2, c1_2, c2_2, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5))
    _st_dd(las2, ir.iadd(ir.iadd("36", bi), ir.ishl(ci2, "1")), ir.fmul(sc_q1, c1_v), in_m2)
    c2_v = ir.dot3(ir.sel(c0_2, a1_s2[0][2], a1_s2[0][3]), ir.sel(c0_2, a1_s2[1][2], a1_s2[1][3]), ir.sel(c0_2, a1_s2[2][2], a1_s2[2][3]), _bcast4(gb2, qx, 3), _bcast4(gb2, qy, 3), _bcast4(gb2, qz, 3))
    _st_dd(las2, ir.iadd(ir.iadd("44", bi), ir.ishl(ci2, "1")), ir.fmul(ir.sel(c0_2, f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5)), c2_v), ir.iand(in_m2, ir.icmp("ult", ci2, "2"), "i1"))
    ir.emit("  br label %rfp2_s\nrfp2_s:"); ir.syncthreads()


def emit_roba_par_lr_m(ir, tid, base_n, n64, M, off_wa1, off_wa2, off_wp2, off_istd, off_bufa, cache_off, scratch_off):
    """Exact copy of emit_roba_par_lr supporting M in (4, 8, 16, 32)!"""
    zero = f32_lit(0.0); sh_m = {4: "2", 8: "3", 16: "4", 32: "5"}[M]; g_sz = max(32, 4 * M)
    def _sel4(c0, c1, c2, v0, v1, v2, v3): return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))
    def _sel4_i(c0, c1, c2, v0, v1, v2, v3): return ir.sel(c0, str(v0), ir.sel(c1, str(v1), ir.sel(c2, str(v2), str(v3), "i32"), "i32"), "i32")
    def _ld_md(a64, ch_i): return ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_i), n64, "i64"), a64, "i64"))
    def _ld_dd(las, col): return ir.fmul(ir.ld_s(ir.iadd(str(off_bufa + col * M), las)), ir.ld_s_const(off_istd + col))
    def _ld_ddd(las, col_i): return ir.fmul(ir.ld_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(col_i, sh_m), las))), ir.ld_s(ir.iadd(str(off_istd), col_i)))
    def _q_to_p(M00, M11, M22, M01, M12, M02):
        return [ir.fmul(M01, f32_lit(INV_S2)), ir.fmul(M12, f32_lit(INV_S2)),
                ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
                ir.fmul(M02, f32_lit(INV_S2)), ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2))]
    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    g2_cols = ((18, 19, 20, 21), (19, 22, 23, 24), (20, 23, 25, 26), (21, 24, 26, 27))

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %rbp_g0, label %rbp_c1\nrbp_g0:")
    la0 = ir.ilshr(tid, "2"); ci0 = ir.iand(tid, "3"); in_m0 = ir.icmp("ult", tid, str(4 * M))
    at0 = ir.iadd(base_n, la0); ok0 = ir.iand(in_m0, ir.icmp("slt", at0, "%N"), "i1")
    a64_0 = ir.sext64(ir.sel(ok0, at0, "0", "i32")); las0 = ir.sel(in_m0, la0, "0", "i32")
    cb0 = ir.iadd(str(cache_off), ir.ishl(las0, "6")); sb0 = ir.iadd(str(scratch_off), ir.imul(las0, "96"))
    c0_0 = ir.icmp("eq", ci0, "0"); c1_0 = ir.icmp("eq", ci0, "1"); c2_0 = ir.icmp("eq", ci0, "2")
    inv0 = ir.ld_s(cb0)
    s0_a = _ld_md(a64_0, ir.iadd("2", ci0)); dx0_a = _ld_ddd(las0, ci0)
    s0_b = _ld_md(a64_0, ir.iadd("6", ci0)); dx0_b = _ld_ddd(las0, ir.iadd("4", ci0))
    d0_sum = ir.shfl_sum4(ir.fmul(ir.fneg(ir.fma(dx0_b, s0_b, ir.fmul(dx0_a, s0_a))), ir.fmul(inv0, inv0)))
    dm0 = ir.fmul(ir.fadd(_ld_dd(las0, 60), d0_sum), ir.fmul(f32_lit(0.5), inv0))
    ir.emit(f"  br i1 {ir.iand(in_m0, c0_0, 'i1')}, label %rbp_dm0, label %rbp_dm0e\nrbp_dm0:")
    ir.st_s(sb0, dm0); ir.emit("  br label %rbp_dm0e\nrbp_dm0e:")
    ir.emit(f"  br i1 {ok0}, label %rbp_s0st, label %rbp_g1go\nrbp_s0st:")
    aos0 = ir.imul(a64_0, "48", "i64")
    ir.st_g("%dm_out", ir.iadd(aos0, ir.zext64(ir.iadd("4", ci0)), "i64"), ir.fmul(dx0_a, inv0))
    ir.st_g("%dm_out", ir.iadd(aos0, ir.zext64(ir.iadd("8", ci0)), "i64"), ir.fmul(dx0_b, inv0))
    ir.emit("  br label %rbp_g1go\nrbp_g1go:")
    d1_0 = zero; d1_1 = zero; d1_2 = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = _sel4_i(c0_0, c1_0, c2_0, 8 + kt[0], 8 + kt[1], 8 + kt[2], 8 + kt[3])
        sc = _sel4(c0_0, c1_0, c2_0, f32_lit(2.0) if col == 0 else f32_lit(S2), f32_lit(2.0) if col == 1 else f32_lit(S2),
                   f32_lit(2.0) if col == 2 else f32_lit(S2), f32_lit(2.0) if col == 3 else f32_lit(S2))
        sv = ir.fmul(sc, _ld_ddd(las0, cidx))
        d1_0 = ir.fmul(sv, ir.ld_s(ir.iadd(cb0, str(12 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(cb0, str(12 + col))), d1_0)
        d1_1 = ir.fmul(sv, ir.ld_s(ir.iadd(cb0, str(16 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(cb0, str(16 + col))), d1_1)
        d1_2 = ir.fmul(sv, ir.ld_s(ir.iadd(cb0, str(20 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(cb0, str(20 + col))), d1_2)
    ir.emit(f"  br i1 {in_m0}, label %rbp_g1st, label %rbp_s1\nrbp_g1st:")
    ir.st_s(ir.iadd(sb0, ir.iadd("24", ci0)), d1_0); ir.st_s(ir.iadd(sb0, ir.iadd("28", ci0)), d1_1); ir.st_s(ir.iadd(sb0, ir.iadd("32", ci0)), d1_2)
    ir.emit("  br label %rbp_s1\nrbp_c1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(3 * g_sz))}, label %rbp_g12, label %rbp_c3\nrbp_g12:")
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
        sc = _sel4(c0_12, c1_12, c2_12, f32_lit(2.0 * INV_NEG_S5) if col == 0 else f32_lit(INV_NEG_S5_S2),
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
    ir.emit(f"  br i1 {in_m12}, label %rbp_ada, label %rbp_adae\nrbp_ada:")
    da_off = ir.sel(is_b0, "36", "48", "i32")
    ir.st_s(ir.iadd(sb12, ir.iadd(da_off, ci12)), ada0); ir.st_s(ir.iadd(sb12, ir.iadd(ir.iadd(da_off, "4"), ci12)), ada1); ir.st_s(ir.iadd(sb12, ir.iadd(ir.iadd(da_off, "8"), ci12)), ada2)
    ir.emit("  br label %rbp_adae\nrbp_adae:")
    ux = ir.fma(f32_lit(0.5), cx, dqx); uy = ir.fma(f32_lit(0.5), cy, dqy); uz = ir.fma(f32_lit(0.5), cz, dqz)
    q00 = ir.shfl_sum4(ir.fmul(ux, ax)); q11 = ir.shfl_sum4(ir.fmul(uy, ay)); q22 = ir.shfl_sum4(ir.fmul(uz, az))
    q01 = ir.shfl_sum4(ir.fma(ux, ay, ir.fmul(uy, ax))); q12 = ir.shfl_sum4(ir.fma(uy, az, ir.fmul(uz, ay))); q02 = ir.shfl_sum4(ir.fma(ux, az, ir.fmul(uz, ax)))
    dp_b = _q_to_p(q00, q11, q22, q01, q12, q02)
    ir.emit(f"  br i1 {ir.iand(in_m12, c0_12, 'i1')}, label %rbp_sp, label %rbp_s1\nrbp_sp:")
    dst_p = ir.sel(is_b0, "1", "6", "i32")
    for k in range(5): ir.st_s(ir.iadd(sb12, ir.iadd(dst_p, str(k))), dp_b[k])
    ir.emit("  br label %rbp_s1\nrbp_c3:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(4 * g_sz))}, label %rbp_g3, label %rbp_c4\nrbp_g3:")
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
    def _emit_b2_m(m_i, gv):
        dp_s = ir.shfl_sum4(ir.fmul(cp_v, gv)); dq_s = ir.shfl_sum4(ir.fmul(cq_v, gv))
        lt = f"b2st_{m_i}"; le = f"b2se_{m_i}"
        ir.emit(f"  br i1 {st_cond3}, label %{lt}, label %{le}\n{lt}:")
        ir.st_s(ir.iadd(sb3, str(11 + m_i)), dp_s); ir.st_s(ir.iadd(sb3, str(16 + m_i)), dq_s); ir.emit(f"  br label %{le}\n{le}:")
    _emit_b2_m(0, ir.fma(ncb, ir.fma(u[1], v[3], ir.fmul(u[3], v[1])), ir.fmul(ca, ir.fma(u[0], v[2], ir.fmul(u[2], v[0])))))
    _emit_b2_m(1, ir.fma(cb_c, ir.fsub(ir.fma(u[1], v[4], ir.fmul(u[4], v[1])), ir.fma(u[0], v[3], ir.fmul(u[3], v[0]))), ir.fmul(ncc, ir.fma(u[1], v[2], ir.fmul(u[2], v[1])))))
    _emit_b2_m(2, ir.fma(ncc, ir.fma(u[1], v[1], ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fsub(ir.fma(u[0], v[0], ir.fmul(u[4], v[4])), ir.fmul(u[2], v[2])))))
    _emit_b2_m(3, ir.fma(ncb, ir.fadd(ir.fma(u[3], v[4], ir.fmul(u[4], v[3])), ir.fma(u[0], v[1], ir.fmul(u[1], v[0]))), ir.fmul(ncc, ir.fma(u[2], v[3], ir.fmul(u[3], v[2])))))
    _emit_b2_m(4, ir.fma(cb_c, ir.fsub(ir.fmul(u[1], v[1]), ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fma(u[2], v[4], ir.fmul(u[4], v[2])))))
    ir.emit("  br label %rbp_s1\nrbp_c4:")
    t4 = ir.isub(tid, str(4 * g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', t4, str(5 * M))}, label %rbp_g4, label %rbp_s1\nrbp_g4:")
    la4 = ir.iand(t4, str(M - 1)); m4 = ir.ilshr(t4, sh_m)
    cb4 = ir.iadd(str(cache_off), ir.ishl(la4, "6")); sb4 = ir.iadd(str(scratch_off), ir.imul(la4, "96"))
    a2v = list(_ld_s4(ir, ir.iadd(cb4, ir.iadd("44", ir.ishl(m4, "2")))))
    g2_out = []
    for rk in range(4):
        ck = g2_cols[rk]
        ac = ir.fmul(a2v[0], ir.fmul(f32_lit(2.0 if rk == 0 else S2), _ld_dd(la4, ck[0])))
        for j in range(1, 4): ac = ir.fma(a2v[j], ir.fmul(f32_lit(2.0 if rk == j else S2), _ld_dd(la4, ck[j])), ac)
        g2_out.append(ac)
    _st_s4(ir, ir.iadd(sb4, ir.iadd("64", ir.ishl(m4, "2"))), *g2_out)
    ir.emit("  br label %rbp_s1\nrbp_s1:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %rbp_p2a, label %rbp_p2bc\nrbp_p2a:")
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
        dp1 = ir.fma(dx1_mc, ir.fmul(_ld_md(a64, ir.iadd(str(10 + m * 4), ci)), invp), dp1)
        lt = f"p2a_s{m}"; le = f"p2a_e{m}"
        ir.emit(f"  br i1 {ok}, label %{lt}, label %{le}\n{lt}:")
        ir.st_g("%dm_out", ir.iadd(aos, ir.zext64(ir.iadd(str(12 + m * 4), ci)), "i64"), ir.fmul(dx1_mc, invp))
        ir.emit(f"  br label %{le}\n{le}:")
    dp1_s = ir.shfl_sum4(dp1)
    ir.emit(f"  br i1 {ir.iand(in_m, ir.icmp('eq', ci, '0'), 'i1')}, label %p2a_dp, label %rbp_s2\np2a_dp:")
    ir.st_s(ir.iadd(sb, "84"), dp1_s); ir.emit("  br label %rbp_s2\nrbp_p2bc:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(2 * g_sz))}, label %rbp_p2b, label %rbp_p2cc\nrbp_p2b:")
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
    ir.emit(f"  br i1 {ir.iand(in_mb, ir.icmp('eq', cib, '0'), 'i1')}, label %p2b_dp, label %p2b_dpe\np2b_dp:")
    ir.st_s(ir.iadd(sbb, "85"), dp2_s); ir.emit("  br label %p2b_dpe\np2b_dpe:")
    ir.emit(f"  br i1 {okb}, label %p2b_st, label %rbp_s2\np2b_st:")
    aosb = ir.imul(ir.sext64(atb), "48", "i64")
    ir.st_g4("%dm_out", ir.iadd(aosb, ir.zext64(ir.iadd("24", ir.ishl(cib, "2"))), "i64"), *[ir.fmul(dx2_m[k], invpb) for k in range(4)])
    ir.emit("  br label %rbp_s2\nrbp_p2cc:")
    tc = ir.isub(tid, str(2 * g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', tc, str(M))}, label %rbp_p2c, label %rbp_s2\nrbp_p2c:")
    atc = ir.iadd(base_n, tc); okc = ir.icmp("slt", atc, "%N")
    cbc = ir.iadd(str(cache_off), ir.ishl(tc, "6")); sbc = ir.iadd(str(scratch_off), ir.imul(tc, "96"))
    invpc = ir.ld_s(ir.iadd(cbc, "1"))
    dp4 = ir.fadd(ir.ld_s(ir.iadd(sbc, "5")), ir.ld_s(ir.iadd(sbc, "15")))
    dq4 = ir.fadd(ir.ld_s(ir.iadd(sbc, "10")), ir.ld_s(ir.iadd(sbc, "20")))
    g2_4 = list(_ld_s4(ir, ir.iadd(sbc, "80")))
    da2_4 = [ir.fma(dq4, ir.ld_s_const(off_wp2 + k * 2 + 1), ir.fma(dp4, ir.ld_s_const(off_wp2 + k * 2), g2_4[k])) for k in range(4)]
    dx2_4 = _align4_T_s(ir, da2_4, off_wa2)
    ir.st_s(ir.iadd(sbc, "86"), ir.dot4(dx2_4, list(_ld_s4(ir, ir.iadd(cbc, "40")))))
    ir.emit(f"  br i1 {okc}, label %p2c_st, label %rbp_s2\np2c_st:")
    ir.st_g4("%dm_out", ir.iadd(ir.imul(ir.sext64(atc), "48", "i64"), "40", "i64"), *[ir.fmul(dx2_4[k], invpc) for k in range(4)])
    ir.emit("  br label %rbp_s2\nrbp_s2:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(M))}, label %rbp_fin, label %rbp_done\nrbp_fin:")
    atf = ir.iadd(base_n, tid); ir.emit(f"  br i1 {ir.icmp('slt', atf, '%N')}, label %rbp_fok, label %rbp_done\nrbp_fok:")
    cbf = ir.iadd(str(cache_off), ir.ishl(tid, "6")); sbf = ir.iadd(str(scratch_off), ir.imul(tid, "96"))
    invpf = ir.ld_s(ir.iadd(cbf, "1"))
    dp_tot = ir.fadd(ir.fadd(ir.ld_s(ir.iadd(sbf, "84")), ir.ld_s(ir.iadd(sbf, "85"))), ir.ld_s(ir.iadd(sbf, "86")))
    dm1 = ir.fmul(ir.fma(ir.fneg(dp_tot), invpf, _ld_dd(tid, 61)), ir.fmul(f32_lit(0.5), invpf))
    ir.st_g4("%dm_out", ir.imul(ir.sext64(atf), "48", "i64"), ir.ld_s(sbf), dm1, zero, zero)
    ir.emit("  br label %rbp_done\nrbp_done:")


def emit_rfr_ks4_m32_768_packed_ir(fn_name: str, unroll: int = 3) -> tuple:
    M = 32; n_threads = 768; sh_m = "5"
    stride_buf = 96 * M  # 3072
    OFF_BUFA = 0; OFF_BUFB = stride_buf; OFF_CACHE = 4 * stride_buf  # 12288
    OFF_C = OFF_CACHE + M * 64  # 14336
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    smem_bytes = (OFF_C + 256) * 4  # 58,368 B (3 blks/SM = 175 KB <= 192 KB!)

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N")

    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("rc"); le = ir.lbl("rce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}\n{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye: v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v); ir.emit(f"  br label %{le}\n{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %rc_ms, label %rc_te_chk\nrc_ms:")
    ir.st_s(ir.iadd(tid, str(OFF_MEAN)), ir.ld_g("%mean", tid64))
    ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64))
    ir.emit("  br label %rc_te_chk\nrc_te_chk:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %rc_te, label %rc_done\nrc_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64)); ir.emit("  br label %rc_done\nrc_done:")
    ir.syncthreads()

    emit_rof_par_lr_m(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE)

    mg = ir.iand(tid, "7"); ks = ir.iand(ir.ilshr(tid, "3"), "3"); cg = ir.ilshr(tid, "5")  # 0..23
    c0 = ir.ishl(cg, "2"); m0 = ir.ishl(mg, "2")
    my_c = ir.iadd(c0, ks); my_c64 = ir.zext64(my_c)
    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0"); bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0")
    my_off0 = ir.iadd(ir.ishl(my_c, sh_m), m0); ks4 = ir.ishl(ks, "2")

    def st_my(buf, vals4, sync=True):
        bb = buf * stride_buf; _st_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb)), *vals4)
        if sync: ir.syncthreads()
    def ld_my(buf):
        bb = buf * stride_buf; return list(_ld_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb))))
    def mm(tag, w_arg, K, src_buf, init4):
        sb = src_buf * stride_buf; chunk = K // 4; k_start = ir.imul(ks, str(chunk))
        wb0 = ir.zext64(ir.iadd(ir.imul(cg, str(chunk * 16)), ks4))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ 0, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4): ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        k_abs0 = ir.iadd(k_start, kp)
        wbase = ir.iadd(wb0, ir.ishl(ir.zext64(kp), "4", "i64"), "i64")
        wvs = [ir.ld_g4(w_arg, wbase if u == 0 else ir.iadd(wbase, str(u * 16), "i64")) for u in range(unroll)]
        cur = [list(r) for r in ap]
        for u in range(unroll):
            ku = k_abs0 if u == 0 else ir.iadd(k_abs0, str(u))
            xo = ir.iadd(ir.ishl(ku, sh_m), m0)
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
        ir.emit(f"  br i1 {ir.icmp('ult', kn, str(chunk))}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        out = []
        for m in range(4):
            t0 = ir.fadd(ir.sel(bit1, an[2][m], an[0][m]), ir.shfl_xor_f32(ir.sel(bit1, an[0][m], an[2][m]), "16"))
            t1 = ir.fadd(ir.sel(bit1, an[3][m], an[1][m]), ir.shfl_xor_f32(ir.sel(bit1, an[1][m], an[3][m]), "16"))
            v = ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), "8"))
            out.append(v if init4[m] == zero else ir.fadd(init4[m], v))
        return out

    b0v = ir.ld_g("%b0", my_c64); z0 = mm("l0", "%w0", 72, 0, [b0v] * 4)
    h0, ds0 = zip(*[_silu_dsilu(ir, v) for v in z0]); st_my(1, list(h0), False); st_my(2, list(ds0), True)
    b1v = ir.ld_g("%b1", my_c64); z1 = mm("l1", "%w1", 96, 1, [b1v] * 4)
    h0r = ld_my(1); h1, ds1 = [], []
    for i in range(4): s, ds = _silu_dsilu(ir, z1[i]); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my(0, h1, False); st_my(3, ds1, True)
    b2v = ir.ld_g("%b2", my_c64); z2 = mm("l2", "%w2", 96, 0, [b2v] * 4); w3v = ir.ld_g("%w3", my_c64)
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, z2[i])[1]) for i in range(4)], True)
    dh1 = mm("b2", "%w2T", 96, 1, [ir.ld_g("%w3", my_c64)] * 4); ds1r = ld_my(3)
    st_my(3, dh1, False); st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], True)
    dh0 = mm("b1", "%w1T", 96, 0, ld_my(3)); ds0r = ld_my(2); st_my(1, [ir.fmul(dh0[i], ds0r[i]) for i in range(4)], True)
    dd = mm("b0", "%w0T", 96, 1, [zero] * 4); st_my(0, dd, True)

    emit_roba_par_lr_m(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_rof_par_56r(ir, tid, base_n, n64, M, off_wa1, off_wa2, off_wp2, off_mean, off_istd, off_te, off_bufa, cache_off):
    """<= 48-reg ROF: reloads pv_s/qv_s from SMEM after g2_one (-10 live regs!), reloads a1 from SMEM in rfp2!"""
    zero = f32_lit(0.0); sh_m = {4: "2", 8: "3", 16: "4", 32: "5"}[M]; g_sz = max(32, 4 * M)
    def _bcast4(gb, val, k): return ir.shfl_idx_f32(val, gb if k == 0 else ir.iadd(gb, str(k)))
    def _sel4(c0, c1, c2, v0, v1, v2, v3): return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))
    def _ld_m(a64, ch): return ir.ld_g("%moments", a64 if ch == 0 else ir.iadd(ir.imul(str(ch), n64, "i64"), a64, "i64"))
    def _ld_md(a64, ch_i): return ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_i), n64, "i64"), a64, "i64"))
    def _st_d(las, col, val, guard):
        lt = ir.lbl("sd"); le = ir.lbl("sde")
        ir.emit(f"  br i1 {guard}, label %{lt}, label %{le}\n{lt}:")
        nv = ir.fmul(ir.fsub(val, ir.ld_s_const(off_mean + col)), ir.ld_s_const(off_istd + col))
        ir.st_s(ir.iadd(str(off_bufa + col * M), las), nv); ir.emit(f"  br label %{le}\n{le}:")
    def _st_dd(las, col_i, val, guard):
        lt = ir.lbl("sdd"); le = ir.lbl("sdde")
        ir.emit(f"  br i1 {guard}, label %{lt}, label %{le}\n{lt}:")
        nv = ir.fmul(ir.fsub(val, ir.ld_s(ir.iadd(str(off_mean), col_i))), ir.ld_s(ir.iadd(str(off_istd), col_i)))
        ir.st_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(col_i, sh_m), las)), nv); ir.emit(f"  br label %{le}\n{le}:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %rfp1_g0, label %rfp1_g1c\nrfp1_g0:")
    la = ir.ilshr(tid, "2"); ci = ir.iand(tid, "3")
    in_m = ir.icmp("ult", tid, str(4 * M))
    atom = ir.iadd(base_n, la); ok = ir.iand(in_m, ir.icmp("slt", atom, "%N"), "i1")
    a64 = ir.sext64(ir.sel(ok, atom, "0", "i32")); las = ir.sel(in_m, la, "0", "i32")
    cb = ir.iadd(str(cache_off), ir.ishl(las, "6"))
    c0 = ir.icmp("eq", ci, "0"); c1 = ir.icmp("eq", ci, "1"); c2 = ir.icmp("eq", ci, "2")
    div0_f = ir.fsqrt(ir.fadd(_ld_m(a64, 0), f32_lit(0.25)))
    divp_f = ir.fsqrt(ir.fadd(_ld_m(a64, 1), f32_lit(0.25)))
    inv0_f = ir.fdiv(f32_lit(1.0), div0_f); invp_f = ir.fdiv(f32_lit(1.0), divp_f)
    ir.emit(f"  br i1 {ir.iand(in_m, c0, 'i1')}, label %rfp1_c0, label %rfp1_c0e\nrfp1_c0:")
    ir.st_s(cb, inv0_f); ir.st_s(ir.iadd(cb, "1"), invp_f); ir.emit("  br label %rfp1_c0e\nrfp1_c0e:")
    _st_dd(las, ci, ir.fmul(_ld_md(a64, ir.iadd("2", ci)), inv0_f), in_m)
    _st_dd(las, ir.iadd("4", ci), ir.fmul(_ld_md(a64, ir.iadd("6", ci)), inv0_f), in_m)
    _st_d(las, 60, div0_f, ir.iand(in_m, c0, "i1")); _st_d(las, 61, divp_f, ir.iand(in_m, c1, "i1"))
    ir.emit(f"  br i1 {ir.iand(in_m, ir.icmp('uge', ci, '2'), 'i1')}, label %rfp1_z70, label %rfp1_z70e\nrfp1_z70:")
    ir.st_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(ir.iadd("68", ci), sh_m), las)), zero); ir.emit("  br label %rfp1_z70e\nrfp1_z70e:")
    lt_f = ir.ld_g("%ltype", a64, "i32", 4); te_b = ir.ishl(lt_f, "3")
    _st_dd(las, ir.iadd("62", ci), ir.ld_s(ir.iadd(str(off_te), ir.iadd(te_b, ci))), in_m)
    _st_dd(las, ir.iadd("66", ci), ir.ld_s(ir.iadd(str(off_te + 4), ir.iadd(te_b, ci))), in_m)
    wp0_f = [ir.ld_s_const(off_wp2 + r * 2) for r in range(4)]; wp1_f = [ir.ld_s_const(off_wp2 + r * 2 + 1) for r in range(4)]
    m2_b = ir.iadd("22", ir.ishl(ci, "2"))
    xm2 = [ir.fmul(_ld_md(a64, m2_b if r == 0 else ir.iadd(m2_b, str(r))), invp_f) for r in range(4)]
    a2m = _align4_s(ir, xm2, off_wa2)
    p_c = ir.dot4(a2m, wp0_f); q_c = ir.dot4(a2m, wp1_f)
    ir.emit(f"  br i1 {in_m}, label %rfp1_c2, label %rfp1_c2e\nrfp1_c2:")
    ir.st_s(ir.iadd(cb, ir.iadd("2", ci)), p_c); ir.st_s(ir.iadd(cb, ir.iadd("7", ci)), q_c)
    _st_s4(ir, ir.iadd(cb, ir.iadd("24", ir.ishl(ci, "2"))), *xm2); _st_s4(ir, ir.iadd(cb, ir.iadd("44", ir.ishl(ci, "2"))), *a2m)
    ir.emit("  br label %rfp1_c2e\nrfp1_c2e:")
    xm4 = [ir.fmul(_ld_m(a64, 38 + r), invp_f) for r in range(4)]; a2_4 = _align4_s(ir, xm4, off_wa2)
    p4_v = ir.dot4(a2_4, wp0_f); q4_v = ir.dot4(a2_4, wp1_f)
    ir.emit(f"  br i1 {ir.iand(in_m, c0, 'i1')}, label %rfp1_c4, label %rfp1_c4e\nrfp1_c4:")
    ir.st_s(ir.iadd(cb, "6"), p4_v); ir.st_s(ir.iadd(cb, "11"), q4_v)
    _st_s4(ir, ir.iadd(cb, "40"), *xm4); _st_s4(ir, ir.iadd(cb, "60"), *a2_4)
    ir.emit("  br label %rfp1_c4e\nrfp1_c4e:")
    # g2_one runs with ZERO live pv_s/qv_s!
    pairs_g2 = [(0,0,1.0),(0,1,S2),(0,2,S2),(0,3,S2),(1,1,1.0),(1,2,S2),(1,3,S2),(2,2,1.0),(2,3,S2),(3,3,1.0)]
    def _g2_one(i0, j0, sc):
        sm = ir.shfl_sum4(ir.fadd(ir.fmul(a2m[i0], a2m[j0]), ir.sel(c0, ir.fmul(a2_4[i0], a2_4[j0]), zero)))
        return sm if sc == 1.0 else ir.fmul(f32_lit(sc), sm)
    _st_dd(las, ir.iadd("18", ci), _sel4(c0, c1, c2, *[_g2_one(*pairs_g2[k]) for k in range(0, 4)]), in_m)
    _st_dd(las, ir.iadd("22", ci), _sel4(c0, c1, c2, *[_g2_one(*pairs_g2[k]) for k in range(4, 8)]), in_m)
    g2_b2 = [_g2_one(*pairs_g2[k]) for k in range(8, 10)]
    _st_dd(las, ir.iadd("26", ci), ir.sel(c0, g2_b2[0], g2_b2[1]), ir.iand(in_m, ir.icmp("ult", ci, "2"), "i1"))
    # Now a2m & a2_4 are DEAD! Load pv_s & qv_s from SMEM (same warp wrote them!)
    pv_s = [ir.ld_s(ir.iadd(cb, str(2 + m))) for m in range(5)]
    qv_s = [ir.ld_s(ir.iadd(cb, str(7 + m))) for m in range(5)]
    ub = [_sel4(c0, c1, c2, pv_s[m], pv_s[m], pv_s[m], qv_s[m]) for m in range(5)]
    vb = [_sel4(c0, c1, c2, pv_s[m], pv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    wb = [_sel4(c0, c1, c2, pv_s[m], qv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    sc_b = _sel4(c0, c1, c2, f32_lit(1.0), f32_lit(S3), f32_lit(S3), f32_lit(1.0))
    _st_dd(las, ir.iadd("48", ci), ir.fmul(sc_b, _b222_T_ir(ir, ub, vb, wb)), in_m)
    ir.emit("  br label %rfp1_s\nrfp1_g1c:")
    t1 = ir.isub(tid, str(g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', t1, str(g_sz))}, label %rfp1_g1, label %rfp1_s\nrfp1_g1:")
    la1 = ir.ilshr(t1, "2"); ci1 = ir.iand(t1, "3"); gb1 = ir.iand(t1, "28")
    in_m1 = ir.icmp("ult", t1, str(4 * M)); at1 = ir.iadd(base_n, la1); ok1 = ir.iand(in_m1, ir.icmp("slt", at1, "%N"), "i1")
    a64_1 = ir.sext64(ir.sel(ok1, at1, "0", "i32")); las1 = ir.sel(in_m1, la1, "0", "i32")
    cb1 = ir.iadd(str(cache_off), ir.ishl(las1, "6"))
    c0_1 = ir.icmp("eq", ci1, "0"); c1_1 = ir.icmp("eq", ci1, "1"); c2_1 = ir.icmp("eq", ci1, "2")
    invp1 = ir.fdiv(f32_lit(1.0), ir.fsqrt(ir.fadd(_ld_m(a64_1, 1), f32_lit(0.25))))
    w1_col = [ir.ld_s(ir.iadd(str(off_wa1 + r * 4), ci1)) for r in range(4)]
    a1_my = [ir.dot4([ir.fmul(_ld_m(a64_1, 10 + m * 4 + r), invp1) for r in range(4)], w1_col) for m in range(3)]
    ir.emit(f"  br i1 {in_m1}, label %rfp1_a1, label %rfp1_a1e\nrfp1_a1:")
    for m in range(3): ir.st_s(ir.iadd(cb1, ir.iadd(str(12 + m * 4), ci1)), a1_my[m])
    ir.emit("  br label %rfp1_a1e\nrfp1_a1e:")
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
    ir.emit("  br label %rfp1_s\nrfp1_s:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(2 * g_sz))}, label %rfp2_go, label %rfp2_s\nrfp2_go:")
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
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    _st_dd(las2, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci2), ir.dot3(qx, qy, qz, qx, qy, qz), in_m2)
    # Read a1[0..3] straight from SMEM (cb2+12/16/20) instead of holding 12 bcast4 regs live!
    c0_v = ir.dot3(ir.ld_s(ir.iadd(cb2, "12")), ir.ld_s(ir.iadd(cb2, "16")), ir.ld_s(ir.iadd(cb2, "20")), qx, qy, qz)
    _st_dd(las2, ir.iadd(ir.iadd("28", bi), ir.ishl(ci2, "1")), ir.fmul(ir.sel(c0_2, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2)), c0_v), in_m2)
    q1x = _sel4(c0_2, c1_2, c2_2, _bcast4(gb2, qx, 1), _bcast4(gb2, qx, 2), _bcast4(gb2, qx, 3), _bcast4(gb2, qx, 2))
    q1y = _sel4(c0_2, c1_2, c2_2, _bcast4(gb2, qy, 1), _bcast4(gb2, qy, 2), _bcast4(gb2, qy, 3), _bcast4(gb2, qy, 2))
    q1z = _sel4(c0_2, c1_2, c2_2, _bcast4(gb2, qz, 1), _bcast4(gb2, qz, 2), _bcast4(gb2, qz, 3), _bcast4(gb2, qz, 2))
    a1i_idx = ir.sel(ir.icmp("ult", ci2, "3"), "1", "2", "i32")
    c1_v = ir.dot3(ir.ld_s(ir.iadd(cb2, ir.iadd("12", a1i_idx))), ir.ld_s(ir.iadd(cb2, ir.iadd("16", a1i_idx))), ir.ld_s(ir.iadd(cb2, ir.iadd("20", a1i_idx))), q1x, q1y, q1z)
    sc_q1 = _sel4(c0_2, c1_2, c2_2, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5))
    _st_dd(las2, ir.iadd(ir.iadd("36", bi), ir.ishl(ci2, "1")), ir.fmul(sc_q1, c1_v), in_m2)
    a2i_idx = ir.sel(c0_2, "2", "3", "i32")
    c2_v = ir.dot3(ir.ld_s(ir.iadd(cb2, ir.iadd("12", a2i_idx))), ir.ld_s(ir.iadd(cb2, ir.iadd("16", a2i_idx))), ir.ld_s(ir.iadd(cb2, ir.iadd("20", a2i_idx))), _bcast4(gb2, qx, 3), _bcast4(gb2, qy, 3), _bcast4(gb2, qz, 3))
    _st_dd(las2, ir.iadd(ir.iadd("44", bi), ir.ishl(ci2, "1")), ir.fmul(ir.sel(c0_2, f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5)), c2_v), ir.iand(in_m2, ir.icmp("ult", ci2, "2"), "i1"))
    ir.emit("  br label %rfp2_s\nrfp2_s:"); ir.syncthreads()


def emit_roba_par_56r(ir, tid, base_n, n64, M, off_wa1, off_wa2, off_wp2, off_istd, off_bufa, cache_off, scratch_off):
    """<= 52-reg ROBA: cuts peak live regs in rbp_g12 & rbp_g3!"""
    zero = f32_lit(0.0); sh_m = {4: "2", 8: "3", 16: "4", 32: "5"}[M]; g_sz = max(32, 4 * M)
    def _sel4(c0, c1, c2, v0, v1, v2, v3): return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))
    def _sel4_i(c0, c1, c2, v0, v1, v2, v3): return ir.sel(c0, str(v0), ir.sel(c1, str(v1), ir.sel(c2, str(v2), str(v3), "i32"), "i32"), "i32")
    def _ld_md(a64, ch_i): return ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_i), n64, "i64"), a64, "i64"))
    def _ld_dd(las, col): return ir.fmul(ir.ld_s(ir.iadd(str(off_bufa + col * M), las)), ir.ld_s_const(off_istd + col))
    def _ld_ddd(las, col_i): return ir.fmul(ir.ld_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(col_i, sh_m), las))), ir.ld_s(ir.iadd(str(off_istd), col_i)))
    def _q_to_p(M00, M11, M22, M01, M12, M02):
        return [ir.fmul(M01, f32_lit(INV_S2)), ir.fmul(M12, f32_lit(INV_S2)),
                ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
                ir.fmul(M02, f32_lit(INV_S2)), ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2))]
    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    g2_cols = ((18, 19, 20, 21), (19, 22, 23, 24), (20, 23, 25, 26), (21, 24, 26, 27))

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %rbp_g0, label %rbp_c1\nrbp_g0:")
    la0 = ir.ilshr(tid, "2"); ci0 = ir.iand(tid, "3"); in_m0 = ir.icmp("ult", tid, str(4 * M))
    at0 = ir.iadd(base_n, la0); ok0 = ir.iand(in_m0, ir.icmp("slt", at0, "%N"), "i1")
    a64_0 = ir.sext64(ir.sel(ok0, at0, "0", "i32")); las0 = ir.sel(in_m0, la0, "0", "i32")
    cb0 = ir.iadd(str(cache_off), ir.ishl(las0, "6")); sb0 = ir.iadd(str(scratch_off), ir.imul(las0, "96"))
    c0_0 = ir.icmp("eq", ci0, "0"); c1_0 = ir.icmp("eq", ci0, "1"); c2_0 = ir.icmp("eq", ci0, "2")
    inv0 = ir.ld_s(cb0)
    s0_a = _ld_md(a64_0, ir.iadd("2", ci0)); dx0_a = _ld_ddd(las0, ci0)
    s0_b = _ld_md(a64_0, ir.iadd("6", ci0)); dx0_b = _ld_ddd(las0, ir.iadd("4", ci0))
    d0_sum = ir.shfl_sum4(ir.fmul(ir.fneg(ir.fma(dx0_b, s0_b, ir.fmul(dx0_a, s0_a))), ir.fmul(inv0, inv0)))
    dm0 = ir.fmul(ir.fadd(_ld_dd(las0, 60), d0_sum), ir.fmul(f32_lit(0.5), inv0))
    ir.emit(f"  br i1 {ir.iand(in_m0, c0_0, 'i1')}, label %rbp_dm0, label %rbp_dm0e\nrbp_dm0:")
    ir.st_s(sb0, dm0); ir.emit("  br label %rbp_dm0e\nrbp_dm0e:")
    ir.emit(f"  br i1 {ok0}, label %rbp_s0st, label %rbp_g1go\nrbp_s0st:")
    aos0 = ir.imul(a64_0, "48", "i64")
    ir.st_g("%dm_out", ir.iadd(aos0, ir.zext64(ir.iadd("4", ci0)), "i64"), ir.fmul(dx0_a, inv0))
    ir.st_g("%dm_out", ir.iadd(aos0, ir.zext64(ir.iadd("8", ci0)), "i64"), ir.fmul(dx0_b, inv0))
    ir.emit("  br label %rbp_g1go\nrbp_g1go:")
    d1_0 = zero; d1_1 = zero; d1_2 = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = _sel4_i(c0_0, c1_0, c2_0, 8 + kt[0], 8 + kt[1], 8 + kt[2], 8 + kt[3])
        sc = _sel4(c0_0, c1_0, c2_0, f32_lit(2.0) if col == 0 else f32_lit(S2), f32_lit(2.0) if col == 1 else f32_lit(S2),
                   f32_lit(2.0) if col == 2 else f32_lit(S2), f32_lit(2.0) if col == 3 else f32_lit(S2))
        sv = ir.fmul(sc, _ld_ddd(las0, cidx))
        d1_0 = ir.fmul(sv, ir.ld_s(ir.iadd(cb0, str(12 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(cb0, str(12 + col))), d1_0)
        d1_1 = ir.fmul(sv, ir.ld_s(ir.iadd(cb0, str(16 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(cb0, str(16 + col))), d1_1)
        d1_2 = ir.fmul(sv, ir.ld_s(ir.iadd(cb0, str(20 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(cb0, str(20 + col))), d1_2)
    ir.emit(f"  br i1 {in_m0}, label %rbp_g1st, label %rbp_s1\nrbp_g1st:")
    ir.st_s(ir.iadd(sb0, ir.iadd("24", ci0)), d1_0); ir.st_s(ir.iadd(sb0, ir.iadd("28", ci0)), d1_1); ir.st_s(ir.iadd(sb0, ir.iadd("32", ci0)), d1_2)
    ir.emit("  br label %rbp_s1\nrbp_c1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(3 * g_sz))}, label %rbp_g12, label %rbp_c3\nrbp_g12:")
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
        sc = _sel4(c0_12, c1_12, c2_12, f32_lit(2.0 * INV_NEG_S5) if col == 0 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 1 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 2 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 3 else f32_lit(INV_NEG_S5_S2))
        cmv = ir.fmul(sc, _ld_ddd(las12, cidx))
        cx = ir.fmul(cmv, ir.ld_s(ir.iadd(cb12, str(12 + col)))) if col == 0 else ir.fma(cmv, ir.ld_s(ir.iadd(cb12, str(12 + col))), cx)
        cy = ir.fmul(cmv, ir.ld_s(ir.iadd(cb12, str(16 + col)))) if col == 0 else ir.fma(cmv, ir.ld_s(ir.iadd(cb12, str(16 + col))), cy)
        cz = ir.fmul(cmv, ir.ld_s(ir.iadd(cb12, str(20 + col)))) if col == 0 else ir.fma(cmv, ir.ld_s(ir.iadd(cb12, str(20 + col))), cz)
    pb0 = ir.sel(is_b0, "2", "7", "i32")
    pv2 = ir.ld_s(ir.iadd(cb12, ir.iadd(pb0, "2"))); pv4 = ir.ld_s(ir.iadd(cb12, ir.iadd(pb0, "4")))
    Q00 = ir.fma(f32_lit(-INV_S6), pv2, ir.fmul(f32_lit(INV_S2), pv4))
    Q11 = ir.fma(f32_lit(-INV_S6), pv2, ir.fmul(f32_lit(-INV_S2), pv4))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv2)
    Q01 = ir.fmul(f32_lit(INV_S2), ir.ld_s(ir.iadd(cb12, pb0)))
    Q12 = ir.fmul(f32_lit(INV_S2), ir.ld_s(ir.iadd(cb12, ir.iadd(pb0, "1"))))
    Q02 = ir.fmul(f32_lit(INV_S2), ir.ld_s(ir.iadd(cb12, ir.iadd(pb0, "3"))))
    ax = ir.ld_s(ir.iadd(cb12, ir.iadd("12", ci12))); ay = ir.ld_s(ir.iadd(cb12, ir.iadd("16", ci12))); az = ir.ld_s(ir.iadd(cb12, ir.iadd("20", ci12)))
    dqc = ir.fmul(f32_lit(2.0), _ld_ddd(las12, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci12)))
    dqx = ir.fmul(dqc, ir.dot3(Q00, Q01, Q02, ax, ay, az))
    dqy = ir.fmul(dqc, ir.dot3(Q01, Q11, Q12, ax, ay, az))
    dqz = ir.fmul(dqc, ir.dot3(Q02, Q12, Q22, ax, ay, az))
    tx = ir.fadd(dqx, cx); ty = ir.fadd(dqy, cy); tz = ir.fadd(dqz, cz)
    # Store ada immediately so Q00..Q22 & tx..tz die BEFORE shfl_sum4!
    ir.emit(f"  br i1 {in_m12}, label %rbp_ada, label %rbp_adae\nrbp_ada:")
    da_off = ir.sel(is_b0, "36", "48", "i32")
    ir.st_s(ir.iadd(sb12, ir.iadd(da_off, ci12)), ir.dot3(Q00, Q01, Q02, tx, ty, tz))
    ir.st_s(ir.iadd(sb12, ir.iadd(ir.iadd(da_off, "4"), ci12)), ir.dot3(Q01, Q11, Q12, tx, ty, tz))
    ir.st_s(ir.iadd(sb12, ir.iadd(ir.iadd(da_off, "8"), ci12)), ir.dot3(Q02, Q12, Q22, tx, ty, tz))
    ir.emit("  br label %rbp_adae\nrbp_adae:")
    ux = ir.fma(f32_lit(0.5), cx, dqx); uy = ir.fma(f32_lit(0.5), cy, dqy); uz = ir.fma(f32_lit(0.5), cz, dqz)
    q00 = ir.shfl_sum4(ir.fmul(ux, ax)); q11 = ir.shfl_sum4(ir.fmul(uy, ay)); q22 = ir.shfl_sum4(ir.fmul(uz, az))
    q01 = ir.shfl_sum4(ir.fma(ux, ay, ir.fmul(uy, ax))); q12 = ir.shfl_sum4(ir.fma(uy, az, ir.fmul(uz, ay))); q02 = ir.shfl_sum4(ir.fma(ux, az, ir.fmul(uz, ax)))
    dp_b = _q_to_p(q00, q11, q22, q01, q12, q02)
    ir.emit(f"  br i1 {ir.iand(in_m12, c0_12, 'i1')}, label %rbp_sp, label %rbp_s1\nrbp_sp:")
    dst_p = ir.sel(is_b0, "1", "6", "i32")
    for k in range(5): ir.st_s(ir.iadd(sb12, ir.iadd(dst_p, str(k))), dp_b[k])
    ir.emit("  br label %rbp_s1\nrbp_c3:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(4 * g_sz))}, label %rbp_g3, label %rbp_c4\nrbp_g3:")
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
    def _emit_b2_m(m_i, gv):
        dp_s = ir.shfl_sum4(ir.fmul(cp_v, gv)); dq_s = ir.shfl_sum4(ir.fmul(cq_v, gv))
        lt = f"b2st_{m_i}"; le = f"b2se_{m_i}"
        ir.emit(f"  br i1 {st_cond3}, label %{lt}, label %{le}\n{lt}:")
        ir.st_s(ir.iadd(sb3, str(11 + m_i)), dp_s); ir.st_s(ir.iadd(sb3, str(16 + m_i)), dq_s); ir.emit(f"  br label %{le}\n{le}:")
    _emit_b2_m(0, ir.fma(ncb, ir.fma(u[1], v[3], ir.fmul(u[3], v[1])), ir.fmul(ca, ir.fma(u[0], v[2], ir.fmul(u[2], v[0])))))
    _emit_b2_m(1, ir.fma(cb_c, ir.fsub(ir.fma(u[1], v[4], ir.fmul(u[4], v[1])), ir.fma(u[0], v[3], ir.fmul(u[3], v[0]))), ir.fmul(ncc, ir.fma(u[1], v[2], ir.fmul(u[2], v[1])))))
    _emit_b2_m(2, ir.fma(ncc, ir.fma(u[1], v[1], ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fsub(ir.fma(u[0], v[0], ir.fmul(u[4], v[4])), ir.fmul(u[2], v[2])))))
    _emit_b2_m(3, ir.fma(ncb, ir.fadd(ir.fma(u[3], v[4], ir.fmul(u[4], v[3])), ir.fma(u[0], v[1], ir.fmul(u[1], v[0]))), ir.fmul(ncc, ir.fma(u[2], v[3], ir.fmul(u[3], v[2])))))
    _emit_b2_m(4, ir.fma(cb_c, ir.fsub(ir.fmul(u[1], v[1]), ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fma(u[2], v[4], ir.fmul(u[4], v[2])))))
    ir.emit("  br label %rbp_s1\nrbp_c4:")
    t4 = ir.isub(tid, str(4 * g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', t4, str(5 * M))}, label %rbp_g4, label %rbp_s1\nrbp_g4:")
    la4 = ir.iand(t4, str(M - 1)); m4 = ir.ilshr(t4, sh_m)
    cb4 = ir.iadd(str(cache_off), ir.ishl(la4, "6")); sb4 = ir.iadd(str(scratch_off), ir.imul(la4, "96"))
    a2v = list(_ld_s4(ir, ir.iadd(cb4, ir.iadd("44", ir.ishl(m4, "2")))))
    g2_out = []
    for rk in range(4):
        ck = g2_cols[rk]
        ac = ir.fmul(a2v[0], ir.fmul(f32_lit(2.0 if rk == 0 else S2), _ld_dd(la4, ck[0])))
        for j in range(1, 4): ac = ir.fma(a2v[j], ir.fmul(f32_lit(2.0 if rk == j else S2), _ld_dd(la4, ck[j])), ac)
        g2_out.append(ac)
    _st_s4(ir, ir.iadd(sb4, ir.iadd("64", ir.ishl(m4, "2"))), *g2_out)
    ir.emit("  br label %rbp_s1\nrbp_s1:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %rbp_p2a, label %rbp_p2bc\nrbp_p2a:")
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
        dp1 = ir.fma(dx1_mc, ir.fmul(_ld_md(a64, ir.iadd(str(10 + m * 4), ci)), invp), dp1)
        lt = f"p2a_s{m}"; le = f"p2a_e{m}"
        ir.emit(f"  br i1 {ok}, label %{lt}, label %{le}\n{lt}:")
        ir.st_g("%dm_out", ir.iadd(aos, ir.zext64(ir.iadd(str(12 + m * 4), ci)), "i64"), ir.fmul(dx1_mc, invp))
        ir.emit(f"  br label %{le}\n{le}:")
    dp1_s = ir.shfl_sum4(dp1)
    ir.emit(f"  br i1 {ir.iand(in_m, ir.icmp('eq', ci, '0'), 'i1')}, label %p2a_dp, label %rbp_s2\np2a_dp:")
    ir.st_s(ir.iadd(sb, "84"), dp1_s); ir.emit("  br label %rbp_s2\nrbp_p2bc:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(2 * g_sz))}, label %rbp_p2b, label %rbp_p2cc\nrbp_p2b:")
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
    ir.emit(f"  br i1 {ir.iand(in_mb, ir.icmp('eq', cib, '0'), 'i1')}, label %p2b_dp, label %p2b_dpe\np2b_dp:")
    ir.st_s(ir.iadd(sbb, "85"), dp2_s); ir.emit("  br label %p2b_dpe\np2b_dpe:")
    ir.emit(f"  br i1 {okb}, label %p2b_st, label %rbp_s2\np2b_st:")
    aosb = ir.imul(ir.sext64(atb), "48", "i64")
    ir.st_g4("%dm_out", ir.iadd(aosb, ir.zext64(ir.iadd("24", ir.ishl(cib, "2"))), "i64"), *[ir.fmul(dx2_m[k], invpb) for k in range(4)])
    ir.emit("  br label %rbp_s2\nrbp_p2cc:")
    tc = ir.isub(tid, str(2 * g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', tc, str(M))}, label %rbp_p2c, label %rbp_s2\nrbp_p2c:")
    atc = ir.iadd(base_n, tc); okc = ir.icmp("slt", atc, "%N")
    cbc = ir.iadd(str(cache_off), ir.ishl(tc, "6")); sbc = ir.iadd(str(scratch_off), ir.imul(tc, "96"))
    invpc = ir.ld_s(ir.iadd(cbc, "1"))
    dp4 = ir.fadd(ir.ld_s(ir.iadd(sbc, "5")), ir.ld_s(ir.iadd(sbc, "15")))
    dq4 = ir.fadd(ir.ld_s(ir.iadd(sbc, "10")), ir.ld_s(ir.iadd(sbc, "20")))
    g2_4 = list(_ld_s4(ir, ir.iadd(sbc, "80")))
    da2_4 = [ir.fma(dq4, ir.ld_s_const(off_wp2 + k * 2 + 1), ir.fma(dp4, ir.ld_s_const(off_wp2 + k * 2), g2_4[k])) for k in range(4)]
    dx2_4 = _align4_T_s(ir, da2_4, off_wa2)
    ir.st_s(ir.iadd(sbc, "86"), ir.dot4(dx2_4, list(_ld_s4(ir, ir.iadd(cbc, "40")))))
    ir.emit(f"  br i1 {okc}, label %p2c_st, label %rbp_s2\np2c_st:")
    ir.st_g4("%dm_out", ir.iadd(ir.imul(ir.sext64(atc), "48", "i64"), "40", "i64"), *[ir.fmul(dx2_4[k], invpc) for k in range(4)])
    ir.emit("  br label %rbp_s2\nrbp_s2:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(M))}, label %rbp_fin, label %rbp_done\nrbp_fin:")
    atf = ir.iadd(base_n, tid); ir.emit(f"  br i1 {ir.icmp('slt', atf, '%N')}, label %rbp_fok, label %rbp_done\nrbp_fok:")
    cbf = ir.iadd(str(cache_off), ir.ishl(tid, "6")); sbf = ir.iadd(str(scratch_off), ir.imul(tid, "96"))
    invpf = ir.ld_s(ir.iadd(cbf, "1"))
    dp_tot = ir.fadd(ir.fadd(ir.ld_s(ir.iadd(sbf, "84")), ir.ld_s(ir.iadd(sbf, "85"))), ir.ld_s(ir.iadd(sbf, "86")))
    dm1 = ir.fmul(ir.fma(ir.fneg(dp_tot), invpf, _ld_dd(tid, 61)), ir.fmul(f32_lit(0.5), invpf))
    ir.st_g4("%dm_out", ir.imul(ir.sext64(atf), "48", "i64"), ir.ld_s(sbf), dm1, zero, zero)
    ir.emit("  br label %rbp_done\nrbp_done:")


def emit_rfr_56r_ir(fn_name: str, M: int, unroll: int = 2, pipe2: bool = False) -> tuple:
    """`<= 56-reg` 3-in-1 RFR for BOTH `M=16 (384t, bps=6!)` and `M=32 (768t, bps=3!)`!"""
    assert M in (16, 32)
    n_threads = 384 if M == 16 else 768
    sh_m = "4" if M == 16 else "5"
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
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}\n{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye: v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v); ir.emit(f"  br label %{le}\n{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %rc_ms, label %rc_te_chk\nrc_ms:")
    ir.st_s(ir.iadd(tid, str(OFF_MEAN)), ir.ld_g("%mean", tid64)); ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64))
    ir.emit("  br label %rc_te_chk\nrc_te_chk:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %rc_te, label %rc_done\nrc_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64)); ir.emit("  br label %rc_done\nrc_done:")
    ir.syncthreads()

    emit_rof_par_56r(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE)

    if M == 16:
        mg = ir.iand(tid, "3"); ks = ir.iand(ir.ilshr(tid, "2"), "3"); cg = ir.ilshr(tid, "4")
        w_id = ir.ilshr(tid, "5"); csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        w_sh = "5"; w_step = 32; shfl1 = "8"; shfl0 = "4"
    else:
        mg = ir.iand(tid, "7"); ks = ir.iand(ir.ilshr(tid, "3"), "3"); cg = ir.ilshr(tid, "5")
        w_lane_off = ir.ishl(ks, "2")
        w_sh = "4"; w_step = 16; shfl1 = "16"; shfl0 = "8"
    c0 = ir.ishl(cg, "2"); m0 = ir.ishl(mg, "2")
    my_c = ir.iadd(c0, ks); my_c64 = ir.zext64(my_c)
    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0"); bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0")
    my_off0 = ir.iadd(ir.ishl(my_c, sh_m), m0)

    def st_my(buf, vals4, sync=True):
        bb = buf * stride_buf; _st_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb)), *vals4)
        if sync: ir.syncthreads()
    def ld_my(buf):
        bb = buf * stride_buf; return list(_ld_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb))))
    def mm(tag, w_arg, K, src_buf, init4):
        sb = src_buf * stride_buf; chunk = K // 4; k_start = ir.imul(ks, str(chunk))
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id if M == 16 else cg, str(chunk * w_step)), w_lane_off))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ 0, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4): ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        k_abs0 = ir.iadd(k_start, kp)
        wbase = ir.iadd(wb0, ir.ishl(ir.zext64(kp), w_sh, "i64"), "i64")
        cur = [list(r) for r in ap]
        if pipe2 and unroll == 3:
            # 2-ahead prefetch (max 8 W regs live instead of 12 -> -4 regs!)
            w0v = ir.ld_g4(w_arg, wbase)
            w1v = ir.ld_g4(w_arg, ir.iadd(wbase, str(w_step), "i64"))
            for u in range(3):
                if u == 1: w2v = ir.ld_g4(w_arg, ir.iadd(wbase, str(2 * w_step), "i64"))
                wu = w0v if u == 0 else (w1v if u == 1 else w2v)
                ku = k_abs0 if u == 0 else ir.iadd(k_abs0, str(u))
                xo = ir.iadd(ir.ishl(ku, sh_m), m0)
                if sb != 0: xo = ir.iadd(xo, str(sb))
                xm = _ld_s4(ir, xo)
                nxt = [[None] * 4 for _ in range(4)]
                for j in range(4):
                    for m in range(4):
                        ov = an[j][m] if u == 2 else ir.tmp("am")
                        ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                        nxt[j][m] = ov
                cur = nxt
        else:
            wvs = [ir.ld_g4(w_arg, wbase if u == 0 else ir.iadd(wbase, str(u * w_step), "i64")) for u in range(unroll)]
            for u in range(unroll):
                ku = k_abs0 if u == 0 else ir.iadd(k_abs0, str(u))
                xo = ir.iadd(ir.ishl(ku, sh_m), m0)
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
        ir.emit(f"  br i1 {ir.icmp('ult', kn, str(chunk))}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        out = []
        for m in range(4):
            t0 = ir.fadd(ir.sel(bit1, an[2][m], an[0][m]), ir.shfl_xor_f32(ir.sel(bit1, an[0][m], an[2][m]), shfl1))
            t1 = ir.fadd(ir.sel(bit1, an[3][m], an[1][m]), ir.shfl_xor_f32(ir.sel(bit1, an[1][m], an[3][m]), shfl1))
            v = ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), shfl0))
            out.append(v if init4[m] == zero else ir.fadd(init4[m], v))
        return out

    b0v = ir.ld_g("%b0", my_c64); z0 = mm("l0", "%w0", 72, 0, [b0v] * 4)
    h0, ds0 = zip(*[_silu_dsilu(ir, v) for v in z0]); st_my(1, list(h0), False); st_my(2, list(ds0), True)
    b1v = ir.ld_g("%b1", my_c64); z1 = mm("l1", "%w1", 96, 1, [b1v] * 4)
    h0r = ld_my(1); h1, ds1 = [], []
    for i in range(4): s, ds = _silu_dsilu(ir, z1[i]); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my(0, h1, False); st_my(3, ds1, True)
    b2v = ir.ld_g("%b2", my_c64); z2 = mm("l2", "%w2", 96, 0, [b2v] * 4); w3v = ir.ld_g("%w3", my_c64)
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, z2[i])[1]) for i in range(4)], True)
    dh1 = mm("b2", "%w2T", 96, 1, [ir.ld_g("%w3", my_c64)] * 4); ds1r = ld_my(3)
    st_my(3, dh1, False); st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], True)
    dh0 = mm("b1", "%w1T", 96, 0, ld_my(3)); ds0r = ld_my(2); st_my(1, [ir.fmul(dh0[i], ds0r[i]) for i in range(4)], True)
    dd = mm("b0", "%w0T", 96, 1, [zero] * 4); st_my(0, dd, True)

    emit_roba_par_56r(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_p1_nat_gtilde_ir(fn_name: str, e_split: int) -> tuple:
    block_threads = 128; atoms_per_blk = 128 // e_split
    sh = {4: "2", 8: "3"}[e_split]
    act_s_off = 256; smem_bytes = (act_s_off + max(16, atoms_per_blk)) * 4
    ir = MtgpuIR(fn_name); ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_packed", "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %act_aos",
        "ptr addrspace(1) writeonly %act_cnt",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); zero = f32_lit(0.0)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(atoms_per_blk))}, label %za, label %zae\nza:")
    ir.st_s(ir.iadd(str(act_s_off), tid), "0", "i32", 4); ir.emit("  br label %zae\nzae:")
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi = ir.tmp("pfi"); pfn = ir.tmp("pfn")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, %zae ], [ {pfn}, %pf_t ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_t, label %pf_e\npf_t:")
    ir.st_s(pfi, ir.ld_g("%pf_packed", ir.sext64(pfi)))
    ir.emit(f"  {pfn} = add nuw nsw i32 {pfi}, 128\n  br label %pf_lp\npf_e:")
    cell = [ir.ld_g("%cell", str(k)) for k in range(9)]
    ir.syncthreads()

    la = ir.ilshr(tid, sh); lane = ir.iand(tid, str(e_split - 1))
    atom = ir.iadd(ir.imul(bid, str(atoms_per_blk)), la); ok = ir.icmp("slt", atom, "%N")
    a64 = ir.sext64(atom); safe_a64 = ir.sel(ok, a64, "0", "i64")
    n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(safe_a64, "2", "i64")); ti = ir.bitcast(ti_f, "float", "i32")
    cnt = ir.sel(ok, ir.ld_g("%nbr_cnt", safe_a64, "i32", 4), "0", "i32")
    row_base = ir.imul(safe_a64, cap64, "i64"); tiK = ir.imul(ti, "%K")
    act_s_idx = ir.iadd(str(act_s_off), la)

    ir.emit("  br label %lh\nlh:")
    kp = ir.tmp("k"); kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {lane}, %pf_e ], [ {kn}, %em ]")
    ap = [ir.tmp(f"a{c}") for c in range(42)]; an = [ir.tmp(f"an{c}") for c in range(42)]
    for c in range(42): ir.emit(f"  {ap[c]} = phi float [ {zero}, %pf_e ], [ {an[c]}, %em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt)}, label %el, label %ld\nel:")

    pk = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(kp), "i64"), "i32", 4)
    j = ir.iand(pk, "8388607"); j64 = ir.zext64(j)
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(j64, "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
    dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
    dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %eb, label %em\neb:")

    px_h = ir.tmp("px"); ir.emit(f"  {px_h} = xor i32 {atom}, {j}")
    kh_v = ir.tmp("kh"); ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j, atom)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, atom), kh_v, 'i1')}, label %cp, label %cpe\ncp:")
    pa = ir.tmp("pac"); sl = ir.tmp("asl")
    ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {act_s_idx}")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(row_base, ir.sext64(sl), "i64"), pk, "i32", 4); ir.emit("  br label %cpe\ncpe:")

    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK, ir.bitcast(tj_f, "float", "i32")), "16"); sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    s3l = f32_lit(S3)
    b_all = [ux, uy, uz, ir.fmul(s3l, ir.fmul(ux, uy)), ir.fmul(s3l, ir.fmul(uy, uz)),
             ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5)),
             ir.fmul(s3l, ir.fmul(ux, uz)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))]
    upd = [None] * 42; upd[0] = ir.fadd(ap[0], chi2); upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(8):
        c0, c1, c2, c3 = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2))); shv = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
        p = ir.fma(gt, sc, ir.fmul(shv, chi))
        upd[2 + c] = ir.fadd(ap[2 + c], p)
        if c < 4:
            pc = ir.fmul(p, chi)
            for m in range(8): upd[10 + m * 4 + c] = ir.fma(b_all[m], pc, ap[10 + m * 4 + c])
    ir.emit("  br label %em\nem:")
    for c in range(42): ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %el ], [ {upd[c]}, %cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {e_split}\n  br label %lh\nld:")
    rv = [_shfl_sum_n(ir, ap[c], e_split) for c in range(42)]
    ir.emit(f"  br i1 {ir.iand(ok, ir.icmp('eq', lane, '0'), 'i1')}, label %wb, label %dn\nwb:")
    ir.st_g("%act_cnt", a64, ir.ld_s(act_s_idx, "i32", 4), "i32", 4)
    for c in range(42): ir.st_g("%moments", a64 if c == 0 else ir.iadd(ir.imul(str(c), n64, "i64"), a64, "i64"), rv[c])
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def emit_p2s_gtilde_nostash_ir(fn_name: str, e_split: int) -> tuple:
    block_threads = 128; atoms_per_blk = block_threads // e_split
    sh = {4: 2, 8: 3, 16: 4, 32: 5}[e_split]
    cell_off = 256; dm_off = 272; smem_bytes = (dm_off + atoms_per_blk * 44) * 4
    ir = MtgpuIR(fn_name); ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_packed", "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) readonly %dm_aos", "ptr addrspace(1) writeonly %force",
        "ptr addrspace(1) writeonly %atom_vir",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); zero32 = f32_lit(0.0)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi = ir.tmp("pfi"); pfin = ir.tmp("pfin")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, %entry ], [ {pfin}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_b, label %pf_e\npf_b:")
    ir.st_s(pfi, ir.ld_g("%pf_packed", ir.sext64(pfi)))
    ir.emit(f"  {pfin} = add nuw nsw i32 {pfi}, 128\n  br label %pf_lp\npf_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc, label %lce\nlc:")
    ir.st_s(ir.iadd(str(cell_off), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %lce\nlce:")
    la = ir.ilshr(tid, str(sh)); lane = ir.iand(tid, str(e_split - 1))
    atom = ir.iadd(ir.imul(bid, str(atoms_per_blk)), la); a64 = ir.sext64(atom)
    ok = ir.icmp("slt", atom, "%N")
    dmi_base = ir.iadd(str(dm_off), ir.imul(la, "44")); a_dm_g = ir.imul(a64, "48", "i64")
    if e_split >= 16:
        ir.emit(f"  br i1 {ir.iand(ok, ir.icmp('ult', lane, '11'), 'i1')}, label %dmi_go, label %dmi_e\ndmi_go:")
        l4 = ir.ishl(lane, "2")
        _st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4), "i64")))
        ir.emit("  br label %dmi_e\ndmi_e:")
    elif e_split == 8:
        ir.emit(f"  br i1 {ok}, label %dmi_go, label %dmi_e\ndmi_go:")
        l4_0 = ir.ishl(lane, "2")
        _st_s4(ir, ir.iadd(dmi_base, l4_0), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4_0), "i64")))
        ir.emit(f"  br i1 {ir.icmp('ult', lane, '3')}, label %dmi_go2, label %dmi_e\ndmi_go2:")
        l4_1 = ir.ishl(ir.iadd(lane, "8"), "2")
        _st_s4(ir, ir.iadd(dmi_base, l4_1), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4_1), "i64")))
        ir.emit("  br label %dmi_e\ndmi_e:")
    else:
        ir.emit(f"  br i1 {ok}, label %dmi_go, label %dmi_e\ndmi_go:")
        for rep in range(3):
            if rep == 2: ir.emit(f"  br i1 {ir.icmp('ult', lane, '3')}, label %dmi_g2, label %dmi_e\ndmi_g2:")
            l4 = ir.ishl(lane if rep == 0 else ir.iadd(lane, str(rep * 4)), "2")
            _st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4), "i64")))
        ir.emit("  br label %dmi_e\ndmi_e:")
    ir.syncthreads()

    sa64 = ir.sel(ok, a64, "0", "i64")
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.imul(sa64, "4", "i64")); ti = ir.bitcast(ti_f, "float", "i32")
    cnt = ir.sel(ok, ir.ld_g("%nbr_cnt", sa64, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64"); tiK = ir.imul(ti, "%K"); nb_m1 = ir.isub("%N_BINS", "1")
    ir.emit("  br label %lh\nlh:")
    k_phi = ir.tmp("k"); k_next = ir.tmp("kn")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %dmi_e ], [ {k_next}, %em ]")
    ap = [ir.tmp(f"f{c}") for c in range(3)]; an = [ir.tmp(f"fn{c}") for c in range(3)]
    for c in range(3): ir.emit(f"  {ap[c]} = phi float [ {zero32}, %dmi_e ], [ {an[c]}, %em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k_phi, cnt)}, label %eb, label %ld\neb:")
    packed = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(k_phi), "i64"), "i32", 4)
    j = ir.iand(packed, "8388607"); j64 = ir.zext64(j)
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.imul(j64, "4", "i64"))
    dx = ir.fsub(ir.fma(szf, ir.ld_s_const(cell_off + 6), ir.fma(syf, ir.ld_s_const(cell_off + 3), ir.fma(sxf, ir.ld_s_const(cell_off + 0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, ir.ld_s_const(cell_off + 7), ir.fma(syf, ir.ld_s_const(cell_off + 4), ir.fma(sxf, ir.ld_s_const(cell_off + 1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, ir.ld_s_const(cell_off + 8), ir.fma(syf, ir.ld_s_const(cell_off + 5), ir.fma(sxf, ir.ld_s_const(cell_off + 2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz); r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero32)
    s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env); u3 = ir.fmul(u2, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
    s2e = ir.fmul(s_env, s_env); dchi_dr = ir.fmul(ir.fmul(f32_lit(DCHI_COEF), ir.fmul(s2e, s2e)), u3)
    rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin)); tj = ir.bitcast(tj_f, "float", "i32")
    pb_ij = ir.imul(ir.iadd(tiK, tj), "16"); pb_ji = ir.imul(ir.iadd(ir.imul(tj, "%K"), ti), "16")
    sb_base = ir.imul(ir.sext64(k_bin), "32", "i64"); jb_g = ir.imul(j64, "48", "i64")
    jd0, jdp, _, _ = ir.ld_g4("%dm_aos", jb_g)
    dE_dchi = ir.fma(ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ir.fadd(ir.ld_s(ir.iadd(dmi_base, "1")), jdp),
                     ir.fmul(ir.fmul(f32_lit(2.0), chi), ir.fadd(ir.ld_s(dmi_base), jd0)))
    dE_dr_phi = zero32
    js0_47 = ir.ld_g4("%dm_aos", ir.iadd(jb_g, "8", "i64"))
    for c in range(4, 8):
        _, c1, c2, c3 = ir.ld_g4("%sp_packed", ir.iadd(sb_base, str(c * 4), "i64"))
        dgt = ir.fmul(ir.fma(t, ir.fma(t, ir.fmul(f32_lit(3.0), c3), ir.fmul(f32_lit(2.0), c2)), c1), "%inv_h")
        sci = ir.ld_s(ir.iadd(pb_ij, str(c * 2))); shi = ir.ld_s(ir.iadd(pb_ij, str(c * 2 + 1)))
        scj = ir.ld_s(ir.iadd(pb_ji, str(c * 2))); shj = ir.ld_s(ir.iadd(pb_ji, str(c * 2 + 1)))
        ds0i = ir.ld_s(ir.iadd(dmi_base, str(4 + c))); ds0j = js0_47[c - 4]
        dE_dr_phi = ir.fma(dgt, ir.fma(ds0j, scj, ir.fmul(ds0i, sci)), dE_dr_phi)
        dE_dchi = ir.fma(ds0j, shj, ir.fma(ds0i, shi, dE_dchi))
    pi_l, pj_l, dpic_l, dpjc_l = [], [], [], []
    js0_03 = ir.ld_g4("%dm_aos", ir.iadd(jb_g, "4", "i64"))
    for c in range(4):
        c0, c1, c2, c3 = ir.ld_g4("%sp_packed", sb_base if c == 0 else ir.iadd(sb_base, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        dgt = ir.fmul(ir.fma(t, ir.fma(t, ir.fmul(f32_lit(3.0), c3), ir.fmul(f32_lit(2.0), c2)), c1), "%inv_h")
        sci = ir.ld_s(pb_ij if c == 0 else ir.iadd(pb_ij, str(c * 2))); shi = ir.ld_s(ir.iadd(pb_ij, str(c * 2 + 1)))
        scj = ir.ld_s(pb_ji if c == 0 else ir.iadd(pb_ji, str(c * 2))); shj = ir.ld_s(ir.iadd(pb_ji, str(c * 2 + 1)))
        pi = ir.fma(gt, sci, ir.fmul(shi, chi)); dpi = ir.fma(dgt, sci, ir.fmul(shi, dchi_dr))
        pj = ir.fma(gt, scj, ir.fmul(shj, chi)); dpj = ir.fma(dgt, scj, ir.fmul(shj, dchi_dr))
        dE_dr_phi = ir.fma(js0_03[c], dpj, ir.fma(ir.ld_s(ir.iadd(dmi_base, str(4 + c))), dpi, dE_dr_phi))
        pi_l.append(pi); pj_l.append(pj)
        dpic_l.append(ir.fma(chi, dpi, ir.fmul(pi, dchi_dr))); dpjc_l.append(ir.fma(chi, dpj, ir.fmul(pj, dchi_dr)))
    dE_dr = ir.fma(dE_dchi, dchi_dr, dE_dr_phi)
    s3l = f32_lit(S3); dai = [zero32] * 4; daj = [zero32] * 4; g_ux = zero32; g_uy = zero32; g_uz = zero32
    for row_idx in range(8):
        off_f = 12 + row_idx * 4
        j_row = ir.ld_g4("%dm_aos", ir.iadd(jb_g, str(off_f), "i64"))
        i_row = _ld_s4(ir, ir.iadd(dmi_base, str(off_f)))
        if row_idx == 0: bi_w = ux
        elif row_idx == 1: bi_w = uy
        elif row_idx == 2: bi_w = uz
        elif row_idx == 3: bi_w = ir.fmul(s3l, ir.fmul(ux, uy))
        elif row_idx == 4: bi_w = ir.fmul(s3l, ir.fmul(uy, uz))
        elif row_idx == 5: bi_w = ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5))
        elif row_idx == 6: bi_w = ir.fmul(s3l, ir.fmul(ux, uz))
        else: bi_w = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))
        bj_w = ir.fneg(bi_w) if row_idx < 3 else bi_w
        db_val = zero32
        for c in range(4):
            dai[c] = ir.fma(bi_w, i_row[c], dai[c]); daj[c] = ir.fma(bj_w, j_row[c], daj[c])
            db_val = ir.fma(ir.fneg(pj_l[c]) if row_idx < 3 else pj_l[c], j_row[c], ir.fma(pi_l[c], i_row[c], db_val))
        db_val = ir.fmul(db_val, chi)
        if row_idx == 0: g_ux = db_val
        elif row_idx == 1: g_uy = db_val
        elif row_idx == 2: g_uz = db_val
        elif row_idx == 3: s3_db = ir.fmul(s3l, db_val); g_ux = ir.fma(s3_db, uy, g_ux); g_uy = ir.fma(s3_db, ux, g_uy)
        elif row_idx == 4: s3_db = ir.fmul(s3l, db_val); g_uy = ir.fma(s3_db, uz, g_uy); g_uz = ir.fma(s3_db, uy, g_uz)
        elif row_idx == 5: g_ux = ir.fsub(g_ux, ir.fmul(db_val, ux)); g_uy = ir.fsub(g_uy, ir.fmul(db_val, uy)); g_uz = ir.fma(f32_lit(2.0), ir.fmul(db_val, uz), g_uz)
        elif row_idx == 6: s3_db = ir.fmul(s3l, db_val); g_ux = ir.fma(s3_db, uz, g_ux); g_uz = ir.fma(s3_db, ux, g_uz)
        else: s3_db = ir.fmul(s3l, db_val); g_ux = ir.fma(s3_db, ux, g_ux); g_uy = ir.fsub(g_uy, ir.fmul(s3_db, uy))
    for c in range(4): dE_dr = ir.fma(daj[c], dpjc_l[c], ir.fma(dai[c], dpic_l[c], dE_dr))
    scale_u = ir.fma(ir.fneg(ir.dot3(g_ux, g_uy, g_uz, ux, uy, uz)), inv_r, dE_dr)
    ex = ir.fma(scale_u, ux, ir.fmul(g_ux, inv_r)); ey = ir.fma(scale_u, uy, ir.fmul(g_uy, inv_r)); ez = ir.fma(scale_u, uz, ir.fmul(g_uz, inv_r))
    upd = [ir.fadd(ap[0], ex), ir.fadd(ap[1], ey), ir.fadd(ap[2], ez)]
    ir.emit(f"  br i1 {ir.icmp('ne', j, atom)}, label %atj, label %em\natj:")
    j3 = ir.imul(j64, "3", "i64")
    for sub_c, ev in enumerate((ex, ey, ez)):
        pj_ptr = ir.tmp("pj"); idx_j = j3 if sub_c == 0 else ir.iadd(j3, str(sub_c), "i64")
        ir.emit(f"  {pj_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_j}")
        ir.emit(f"  %oa_{sub_c} = atomicrmw fadd ptr addrspace(1) {pj_ptr}, float {ir.fneg(ev)} monotonic, align 4")
    ir.emit("  br label %em\nem:")
    for c in range(3): ir.emit(f"  {an[c]} = phi float [ {upd[c]}, %eb ], [ {upd[c]}, %atj ]")
    ir.emit(f"  {k_next} = add i32 {k_phi}, {e_split}\n  br label %lh\nld:")
    s_red = [_shfl_sum_n(ir, ap[c], e_split) for c in range(3)]
    ir.emit(f"  br i1 {ir.iand(ok, ir.icmp('eq', lane, '0'), 'i1')}, label %sti, label %dn\nsti:")
    fb = ir.imul(a64, "3", "i64")
    for c in range(3):
        pi_ptr = ir.tmp("pi"); idx_i = fb if c == 0 else ir.iadd(fb, str(c), "i64")
        ir.emit(f"  {pi_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_i}")
        ir.emit(f"  %oi_{c} = atomicrmw fadd ptr addrspace(1) {pi_ptr}, float {s_red[c]} monotonic, align 4")
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def _shfl_xor_f64(ir: MtgpuIR, val: str, mask: int) -> str:
    """Bit-exact FP64 warp-shuffle xor via two i32 shuffles (ZERO SMEM, ZERO extra barrier!)."""
    bits = ir.tmp("db"); lo = ir.tmp("dlo"); hi = ir.tmp("dhi")
    ir.emit(f"  {bits} = bitcast double {val} to i64")
    ir.emit(f"  {lo} = trunc i64 {bits} to i32")
    hi64 = ir.tmp("dhi64"); ir.emit(f"  {hi64} = lshr i64 {bits}, 32")
    ir.emit(f"  {hi} = trunc i64 {hi64} to i32")
    lo_f = ir.bitcast(lo, "i32", "float"); hi_f = ir.bitcast(hi, "i32", "float")
    slo_f = ir.shfl_xor_f32(lo_f, str(mask)); shi_f = ir.shfl_xor_f32(hi_f, str(mask))
    slo = ir.zext64(ir.bitcast(slo_f, "float", "i32"))
    shi = ir.zext64(ir.bitcast(shi_f, "float", "i32"))
    shi_s = ir.tmp("dshs"); comb = ir.tmp("dcmb"); out = ir.tmp("dout")
    ir.emit(f"  {shi_s} = shl i64 {shi}, 32")
    ir.emit(f"  {comb} = or i64 {shi_s}, {slo}")
    ir.emit(f"  {out} = bitcast i64 {comb} to double")
    return out


def emit_step2_nh_step1_1pass_v2_ir(fn_name: str, block_n: int, atoms_per_thr: int = 1, do_skin_check: bool = True) -> tuple:
    """1-Pass Register-Resident Fused FP64 Integrator with:
      - 2-iter NH loop (`~48 regs` instead of `114 regs` -> ZERO SPILL even at 1024 thr!)
      - 1-barrier + 5-step warp-shuffle FP64 KE reduction (eliminates 2nd syncthreads & 32-double tree regs!)
    Same 23-arg ABI as `step2_nh_step1_nospill_1024`!
    """
    n_w = block_n // 32
    smem_bytes = (max(32, n_w) + 4) * 8  # ONLY 288 B SMEM (was 8 KB!)
    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) %pos", "ptr addrspace(1) writeonly %px64",
            "ptr addrspace(1) writeonly %py64", "ptr addrspace(1) writeonly %pz64",
            "ptr addrspace(1) writeonly %pos_f4", "ptr addrspace(1) readonly %center",
            "ptr addrspace(1) %vel", "ptr addrspace(1) %force",
            "ptr addrspace(1) readonly %inv_mass", "ptr addrspace(1) readonly %mass",
            "ptr addrspace(1) readonly %ltype", "ptr addrspace(1) readonly %pos_ref",
            "ptr addrspace(1) %nh", "ptr addrspace(1) %rebuild",
            "double %ndof", "double %t_target", "double %tdamp", "double %dt",
            "double %half_skin_sq", "double %mvv2e_over_kb", "i32 %w0_end", "i32 %w1_end", "i32 %N",
        ],
        maxntidx=block_n,
    )
    tid = ir.tid_x(); zero64 = f64_lit(0.0); z0f = f32_lit(0.0)
    wid = ir.ilshr(tid, "5"); lane = ir.iand(tid, "31")

    mv_tot = zero64
    regs = []
    for k in range(atoms_per_thr):
        ai = tid if k == 0 else ir.iadd(tid, str(k * block_n))
        ok = ir.icmp("slt", ai, "%N")
        ir.emit(f"  br i1 {ok}, label %p1_w{k}, label %p1_o{k}\np1_w{k}:")
        a64 = ir.sext64(ai); a3 = ir.imul(a64, "3", "i64")
        a3_1 = ir.iadd(a3, "1", "i64"); a3_2 = ir.iadd(a3, "2", "i64")
        lt_v = ir.ld_g("%ltype", a64, "i32", 4); lt64 = ir.sext64(lt_v)
        hm_v = ir.ld_g("%inv_mass", lt64, "double", 8); m_v = ir.ld_g("%mass", lt64, "double", 8)
        fx_v = ir.fpext(ir.ld_g("%force", a3)); fy_v = ir.fpext(ir.ld_g("%force", a3_1)); fz_v = ir.fpext(ir.ld_g("%force", a3_2))
        ir.st_g("%force", a3, z0f); ir.st_g("%force", a3_1, z0f); ir.st_g("%force", a3_2, z0f)
        hfx = ir.dmul(hm_v, fx_v); hfy = ir.dmul(hm_v, fy_v); hfz = ir.dmul(hm_v, fz_v)
        vx_v = ir.dadd(ir.ld_g("%vel", a3, "double", 8), hfx)
        vy_v = ir.dadd(ir.ld_g("%vel", a3_1, "double", 8), hfy)
        vz_v = ir.dadd(ir.ld_g("%vel", a3_2, "double", 8), hfz)
        mv_k = ir.dmul(m_v, ir.dfma(vz_v, vz_v, ir.dfma(vy_v, vy_v, ir.dmul(vx_v, vx_v))))
        ir.emit(f"  br label %p1_m{k}\np1_o{k}:\n  br label %p1_m{k}\np1_m{k}:")
        p_lt = ir.tmp("plt"); p_vx = ir.tmp("pvx"); p_vy = ir.tmp("pvy"); p_vz = ir.tmp("pvz")
        p_hfx = ir.tmp("phx"); p_hfy = ir.tmp("phy"); p_hfz = ir.tmp("phz"); p_mv = ir.tmp("pmv")
        ir.emit(f"  {p_lt} = phi i32 [ {lt_v}, %p1_w{k} ], [ 0, %p1_o{k} ]")
        ir.emit(f"  {p_vx} = phi double [ {vx_v}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        ir.emit(f"  {p_vy} = phi double [ {vy_v}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        ir.emit(f"  {p_vz} = phi double [ {vz_v}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        ir.emit(f"  {p_hfx} = phi double [ {hfx}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        ir.emit(f"  {p_hfy} = phi double [ {hfy}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        ir.emit(f"  {p_hfz} = phi double [ {hfz}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        ir.emit(f"  {p_mv} = phi double [ {mv_k}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        mv_tot = p_mv if k == 0 else ir.dadd(mv_tot, p_mv)
        regs.append((ok, ai, p_lt, p_vx, p_vy, p_vz, p_hfx, p_hfy, p_hfz))

    # 1-barrier warp-shuffle FP64 KE reduction!
    wsum = mv_tot
    for m in (16, 8, 4, 2, 1):
        wsum = ir.dadd(wsum, _shfl_xor_f64(ir, wsum, m))
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %st_ws, label %ws_sy\nst_ws:")
    ir.st_s(wid, wsum, "double", 8); ir.emit("  br label %ws_sy\nws_sy:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %w0_red, label %nh_sync\nw0_red:")
    if n_w == 32:
        wv = ir.ld_s(tid, "double", 8)
    else:
        lt_nw = ir.icmp("ult", tid, str(n_w))
        wv = ir.sel(lt_nw, ir.ld_s(ir.sel(lt_nw, tid, "0", "i32"), "double", 8), zero64, "double")
    m = n_w // 2
    while m >= 1:
        wv = ir.dadd(wv, _shfl_xor_f64(ir, wv, m)); m //= 2
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %nh_t0, label %nh_sync\nnh_t0:")
    _emit_nh_2iter_loop(ir, wv, max(32, n_w), "nh_sync")
    ir.emit("nh_sync:"); ir.syncthreads()

    vscale = ir.ld_s(str(max(32, n_w)), "double", 8)
    cx = ir.ld_g("%center", "0", "double", 8); cy = ir.ld_g("%center", "1", "double", 8); cz = ir.ld_g("%center", "2", "double", 8)
    for k, (ok, ai, p_lt, p_vx, p_vy, p_vz, p_hfx, p_hfy, p_hfz) in enumerate(regs):
        ir.emit(f"  br i1 {ok}, label %p3_w{k}, label %p3_e{k}\np3_w{k}:")
        b64 = ir.sext64(ai); b3 = ir.imul(b64, "3", "i64")
        b3_1 = ir.iadd(b3, "1", "i64"); b3_2 = ir.iadd(b3, "2", "i64")
        vx3 = ir.dfma(p_vx, vscale, p_hfx); vy3 = ir.dfma(p_vy, vscale, p_hfy); vz3 = ir.dfma(p_vz, vscale, p_hfz)
        x3 = ir.dfma("%dt", vx3, ir.ld_g("%pos", b3, "double", 8))
        y3 = ir.dfma("%dt", vy3, ir.ld_g("%pos", b3_1, "double", 8))
        z3 = ir.dfma("%dt", vz3, ir.ld_g("%pos", b3_2, "double", 8))
        ir.st_g("%vel", b3, vx3, "double", 8); ir.st_g("%vel", b3_1, vy3, "double", 8); ir.st_g("%vel", b3_2, vz3, "double", 8)
        ir.st_g("%pos", b3, x3, "double", 8); ir.st_g("%pos", b3_1, y3, "double", 8); ir.st_g("%pos", b3_2, z3, "double", 8)
        ir.st_g4("%pos_f4", ir.imul(b64, "4", "i64"),
                 ir.fptrunc(ir.dsub(x3, cx)), ir.fptrunc(ir.dsub(y3, cy)), ir.fptrunc(ir.dsub(z3, cz)),
                 ir.bitcast(p_lt, "i32", "float"))
        if do_skin_check:
            rx = ir.dsub(x3, ir.ld_g("%pos_ref", b3, "double", 8))
            ry = ir.dsub(y3, ir.ld_g("%pos_ref", b3_1, "double", 8))
            rz = ir.dsub(z3, ir.ld_g("%pos_ref", b3_2, "double", 8))
            d2 = ir.dfma(rz, rz, ir.dfma(ry, ry, ir.dmul(rx, rx)))
            ir.emit(f"  br i1 {ir.fcmp('ogt', d2, '%half_skin_sq', 'double')}, label %p3_r{k}, label %p3_e{k}\np3_r{k}:")
            ir.st_g("%rebuild", "0", "1", "i32", 4)
        ir.emit(f"  br label %p3_e{k}\np3_e{k}:")
    ir.end_kernel()
    return ir.finish(), block_n, smem_bytes


def emit_step2_nh_lb_v2_ir(fn_name: str, block_n: int = 256) -> tuple:
    n_w = block_n // 32
    smem_bytes = (max(32, n_w) + 4) * 8  # ONLY 288 B SMEM!
    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare void @llvm.musa.membar.gl() #2")
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) %vel", "ptr addrspace(1) readonly %force",
            "ptr addrspace(1) readonly %inv_mass", "ptr addrspace(1) readonly %mass",
            "ptr addrspace(1) readonly %ltype", "ptr addrspace(1) %ke_blk",
            "ptr addrspace(1) %nh", "ptr addrspace(1) %done_cnt",
            "i32 %n_blks", "double %ndof", "double %dt",
            "i32 %w0_end", "i32 %w1_end", "i32 %N",
        ],
        maxntidx=block_n,
    )
    tid = ir.tid_x(); bid = ir.ctaid_x(); wid = ir.ilshr(tid, "5"); lane = ir.iand(tid, "31")
    zero64 = f64_lit(0.0)
    atom = ir.iadd(ir.imul(bid, str(block_n)), tid)
    ir.emit(f"  br i1 {ir.icmp('slt', atom, '%N')}, label %work, label %oob\nwork:")
    a64 = ir.sext64(atom); a3 = ir.imul(a64, "3", "i64")
    a3_1 = ir.iadd(a3, "1", "i64"); a3_2 = ir.iadd(a3, "2", "i64")
    lt64 = ir.sext64(ir.ld_g("%ltype", a64, "i32", 4))
    hm = ir.ld_g("%inv_mass", lt64, "double", 8); m = ir.ld_g("%mass", lt64, "double", 8)
    vx = ir.dfma(hm, ir.fpext(ir.ld_g("%force", a3)), ir.ld_g("%vel", a3, "double", 8))
    vy = ir.dfma(hm, ir.fpext(ir.ld_g("%force", a3_1)), ir.ld_g("%vel", a3_1, "double", 8))
    vz = ir.dfma(hm, ir.fpext(ir.ld_g("%force", a3_2)), ir.ld_g("%vel", a3_2, "double", 8))
    ir.st_g("%vel", a3, vx, "double", 8); ir.st_g("%vel", a3_1, vy, "double", 8); ir.st_g("%vel", a3_2, vz, "double", 8)
    mv2 = ir.dmul(m, ir.dfma(vz, vz, ir.dfma(vy, vy, ir.dmul(vx, vx))))
    ir.emit("  br label %red_st\noob:\n  br label %red_st\nred_st:")
    val = ir.tmp("mv2"); ir.emit(f"  {val} = phi double [ {mv2}, %work ], [ {zero64}, %oob ]")

    # 1-barrier warp-shuffle reduction!
    wsum = val
    for sh in (16, 8, 4, 2, 1): wsum = ir.dadd(wsum, _shfl_xor_f64(ir, wsum, sh))
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %st_ws, label %ws_sy\nst_ws:")
    ir.st_s(wid, wsum, "double", 8); ir.emit("  br label %ws_sy\nws_sy:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %w0_el, label %el_sy\nw0_el:")
    lt_nw = ir.icmp("ult", tid, str(n_w))
    wv = ir.sel(lt_nw, ir.ld_s(ir.sel(lt_nw, tid, "0", "i32"), "double", 8), zero64, "double")
    sh = n_w // 2
    while sh >= 1: wv = ir.dadd(wv, _shfl_xor_f64(ir, wv, sh)); sh //= 2
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %elect, label %el_sy\nelect:")
    p_kbw = ir.tmp("pkbw")
    ir.emit(f"  {p_kbw} = getelementptr double, ptr addrspace(1) %ke_blk, i64 {ir.sext64(bid)}")
    ir.emit(f"  store volatile double {wv}, ptr addrspace(1) {p_kbw}, align 8")
    ir.emit("  tail call void @llvm.musa.membar.gl()")
    old_c = ir.tmp("oldc")
    ir.emit(f"  {old_c} = atomicrmw add ptr addrspace(1) %done_cnt, i32 1 monotonic, align 4")
    last_i32 = ir.sel(ir.icmp("eq", old_c, ir.isub("%n_blks", "1")), "1", "0", "i32")
    p_sf = ir.tmp("psf")
    ir.emit(f"  {p_sf} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {max(32, n_w) * 2}")
    ir.emit(f"  store i32 {last_i32}, ptr addrspace(3) {p_sf}, align 4\n  br label %el_sy\nel_sy:")
    ir.syncthreads()

    p_lf = ir.tmp("plf"); v_lf = ir.tmp("vlf")
    ir.emit(f"  {p_lf} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {max(32, n_w) * 2}")
    ir.emit(f"  {v_lf} = load i32, ptr addrspace(3) {p_lf}, align 4")
    ir.emit(f"  br i1 {ir.icmp('ne', v_lf, '0')}, label %last_blk, label %done\nlast_blk:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %last_w0, label %done\nlast_w0:")
    ir.emit("  tail call void @llvm.musa.membar.gl()\n  br label %klp\nklp:")
    ki = ir.tmp("ki"); kin = ir.tmp("kin"); ks = ir.tmp("ks"); ksn = ir.tmp("ksn")
    ir.emit(f"  {ki} = phi i32 [ {tid}, %last_w0 ], [ {kin}, %klp_b ]")
    ir.emit(f"  {ks} = phi double [ {zero64}, %last_w0 ], [ {ksn}, %klp_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ki, '%n_blks')}, label %klp_b, label %klp_e\nklp_b:")
    p_kbr = ir.tmp("pkbr"); kv = ir.tmp("kv")
    ir.emit(f"  {p_kbr} = getelementptr double, ptr addrspace(1) %ke_blk, i64 {ir.sext64(ki)}")
    ir.emit(f"  {kv} = load volatile double, ptr addrspace(1) {p_kbr}, align 8")
    ir.emit(f"  {ksn} = fadd double {ks}, {kv}\n  {kin} = add nuw nsw i32 {ki}, 32\n  br label %klp\nklp_e:")
    # Warp-shuffle sum across 32 lanes (ZERO 2nd syncthreads & ZERO 64-reg tree!!)
    ktot = ks
    for sh in (16, 8, 4, 2, 1): ktot = ir.dadd(ktot, _shfl_xor_f64(ir, ktot, sh))
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %nh_t0, label %done\nnh_t0:")
    ir.emit("  %zcnt = atomicrmw xchg ptr addrspace(1) %done_cnt, i32 0 monotonic, align 4")
    _emit_nh_2iter_loop(ir, ktot, None, "done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, smem_bytes


# =============================================================================
# Stage-2 v6 Breakthrough Kernels (Verified Exact `rel < 1e-5`, `loc=0B`!)
#   - `sup_m4_par_p6`      : 56r SRAM ROF/ROBA + pipe6 W-prefetch (ALL 3 S-cases!)
#   - `sup_m16_56r_par_il` : 56r SRAM ROF/ROBA + cell in SMEM + pipe2 + interleaved-k (ALL 3 M-cases!)
#   - `rfr_m16_il_u4p1`    : 67r lean 3-in-1 interleaved-k RFR (G06-L: 50.7 us!)
#   - `rfr_m16_il_u3p2`    : 58r lean 3-in-1 interleaved-k RFR (A08-L: 207.7 us, A01-L: 201.0 us!)
#   - `p2s_v6_e{4,8}`      : pre-scaled `pic/pjc` + inline `dE_dr` (A08-L: 78.8 us, G06-L: 13.7 us!)
# =============================================================================

def emit_rof_par_56r_sram(ir, tid, base_n, n64, M, off_wa1, off_wa2, off_wp2, off_mean, off_istd, off_te, off_bufa, cache_off,
                          off_mom: int, off_lt: int):
    """<= 48-reg ROF reading moments & ltype from SMEM (for `sup_m4/m16`!)."""
    zero = f32_lit(0.0); sh_m = {4: "2", 8: "3", 16: "4", 32: "5"}[M]; g_sz = max(32, 4 * M)
    def _bcast4(gb, val, k): return ir.shfl_idx_f32(val, gb if k == 0 else ir.iadd(gb, str(k)))
    def _sel4(c0, c1, c2, v0, v1, v2, v3): return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))
    def _ld_m(las, ch): return ir.ld_s(ir.iadd(str(off_mom + ch * M), las))
    def _ld_md(las, ch_i): return ir.ld_s(ir.iadd(str(off_mom), ir.iadd(ir.ishl(ch_i, sh_m), las)))
    def _st_d(las, col, val, guard):
        lt = ir.lbl("sd"); le = ir.lbl("sde")
        ir.emit(f"  br i1 {guard}, label %{lt}, label %{le}\n{lt}:")
        nv = ir.fmul(ir.fsub(val, ir.ld_s_const(off_mean + col)), ir.ld_s_const(off_istd + col))
        ir.st_s(ir.iadd(str(off_bufa + col * M), las), nv); ir.emit(f"  br label %{le}\n{le}:")
    def _st_dd(las, col_i, val, guard):
        lt = ir.lbl("sdd"); le = ir.lbl("sdde")
        ir.emit(f"  br i1 {guard}, label %{lt}, label %{le}\n{lt}:")
        nv = ir.fmul(ir.fsub(val, ir.ld_s(ir.iadd(str(off_mean), col_i))), ir.ld_s(ir.iadd(str(off_istd), col_i)))
        ir.st_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(col_i, sh_m), las)), nv); ir.emit(f"  br label %{le}\n{le}:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %rfp1_g0, label %rfp1_g1c\nrfp1_g0:")
    la = ir.ilshr(tid, "2"); ci = ir.iand(tid, "3")
    in_m = ir.icmp("ult", tid, str(4 * M))
    las = ir.sel(in_m, la, "0", "i32")
    cb = ir.iadd(str(cache_off), ir.ishl(las, "6"))
    c0 = ir.icmp("eq", ci, "0"); c1 = ir.icmp("eq", ci, "1"); c2 = ir.icmp("eq", ci, "2")
    div0_f = ir.fsqrt(ir.fadd(_ld_m(las, 0), f32_lit(0.25)))
    divp_f = ir.fsqrt(ir.fadd(_ld_m(las, 1), f32_lit(0.25)))
    inv0_f = ir.fdiv(f32_lit(1.0), div0_f); invp_f = ir.fdiv(f32_lit(1.0), divp_f)
    ir.emit(f"  br i1 {ir.iand(in_m, c0, 'i1')}, label %rfp1_c0, label %rfp1_c0e\nrfp1_c0:")
    ir.st_s(cb, inv0_f); ir.st_s(ir.iadd(cb, "1"), invp_f); ir.emit("  br label %rfp1_c0e\nrfp1_c0e:")
    _st_dd(las, ci, ir.fmul(_ld_md(las, ir.iadd("2", ci)), inv0_f), in_m)
    _st_dd(las, ir.iadd("4", ci), ir.fmul(_ld_md(las, ir.iadd("6", ci)), inv0_f), in_m)
    _st_d(las, 60, div0_f, ir.iand(in_m, c0, "i1")); _st_d(las, 61, divp_f, ir.iand(in_m, c1, "i1"))
    ir.emit(f"  br i1 {ir.iand(in_m, ir.icmp('uge', ci, '2'), 'i1')}, label %rfp1_z70, label %rfp1_z70e\nrfp1_z70:")
    ir.st_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(ir.iadd("68", ci), sh_m), las)), zero); ir.emit("  br label %rfp1_z70e\nrfp1_z70e:")
    lt_f = ir.bitcast(ir.ld_s(ir.iadd(str(off_lt), las)), "float", "i32"); te_b = ir.ishl(lt_f, "3")
    _st_dd(las, ir.iadd("62", ci), ir.ld_s(ir.iadd(str(off_te), ir.iadd(te_b, ci))), in_m)
    _st_dd(las, ir.iadd("66", ci), ir.ld_s(ir.iadd(str(off_te + 4), ir.iadd(te_b, ci))), in_m)
    wp0_f = [ir.ld_s_const(off_wp2 + r * 2) for r in range(4)]; wp1_f = [ir.ld_s_const(off_wp2 + r * 2 + 1) for r in range(4)]
    m2_b = ir.iadd("22", ir.ishl(ci, "2"))
    xm2 = [ir.fmul(_ld_md(las, m2_b if r == 0 else ir.iadd(m2_b, str(r))), invp_f) for r in range(4)]
    a2m = _align4_s(ir, xm2, off_wa2)
    p_c = ir.dot4(a2m, wp0_f); q_c = ir.dot4(a2m, wp1_f)
    ir.emit(f"  br i1 {in_m}, label %rfp1_c2, label %rfp1_c2e\nrfp1_c2:")
    ir.st_s(ir.iadd(cb, ir.iadd("2", ci)), p_c); ir.st_s(ir.iadd(cb, ir.iadd("7", ci)), q_c)
    _st_s4(ir, ir.iadd(cb, ir.iadd("24", ir.ishl(ci, "2"))), *xm2); _st_s4(ir, ir.iadd(cb, ir.iadd("44", ir.ishl(ci, "2"))), *a2m)
    ir.emit("  br label %rfp1_c2e\nrfp1_c2e:")
    xm4 = [ir.fmul(_ld_m(las, 38 + r), invp_f) for r in range(4)]; a2_4 = _align4_s(ir, xm4, off_wa2)
    p4_v = ir.dot4(a2_4, wp0_f); q4_v = ir.dot4(a2_4, wp1_f)
    ir.emit(f"  br i1 {ir.iand(in_m, c0, 'i1')}, label %rfp1_c4, label %rfp1_c4e\nrfp1_c4:")
    ir.st_s(ir.iadd(cb, "6"), p4_v); ir.st_s(ir.iadd(cb, "11"), q4_v)
    _st_s4(ir, ir.iadd(cb, "40"), *xm4); _st_s4(ir, ir.iadd(cb, "60"), *a2_4)
    ir.emit("  br label %rfp1_c4e\nrfp1_c4e:")
    pairs_g2 = [(0,0,1.0),(0,1,S2),(0,2,S2),(0,3,S2),(1,1,1.0),(1,2,S2),(1,3,S2),(2,2,1.0),(2,3,S2),(3,3,1.0)]
    def _g2_one(i0, j0, sc):
        sm = ir.shfl_sum4(ir.fadd(ir.fmul(a2m[i0], a2m[j0]), ir.sel(c0, ir.fmul(a2_4[i0], a2_4[j0]), zero)))
        return sm if sc == 1.0 else ir.fmul(f32_lit(sc), sm)
    _st_dd(las, ir.iadd("18", ci), _sel4(c0, c1, c2, *[_g2_one(*pairs_g2[k]) for k in range(0, 4)]), in_m)
    _st_dd(las, ir.iadd("22", ci), _sel4(c0, c1, c2, *[_g2_one(*pairs_g2[k]) for k in range(4, 8)]), in_m)
    g2_b2 = [_g2_one(*pairs_g2[k]) for k in range(8, 10)]
    _st_dd(las, ir.iadd("26", ci), ir.sel(c0, g2_b2[0], g2_b2[1]), ir.iand(in_m, ir.icmp("ult", ci, "2"), "i1"))
    pv_s = [ir.ld_s(ir.iadd(cb, str(2 + m))) for m in range(5)]
    qv_s = [ir.ld_s(ir.iadd(cb, str(7 + m))) for m in range(5)]
    ub = [_sel4(c0, c1, c2, pv_s[m], pv_s[m], pv_s[m], qv_s[m]) for m in range(5)]
    vb = [_sel4(c0, c1, c2, pv_s[m], pv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    wb = [_sel4(c0, c1, c2, pv_s[m], qv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    sc_b = _sel4(c0, c1, c2, f32_lit(1.0), f32_lit(S3), f32_lit(S3), f32_lit(1.0))
    _st_dd(las, ir.iadd("48", ci), ir.fmul(sc_b, _b222_T_ir(ir, ub, vb, wb)), in_m)
    ir.emit("  br label %rfp1_s\nrfp1_g1c:")
    t1 = ir.isub(tid, str(g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', t1, str(g_sz))}, label %rfp1_g1, label %rfp1_s\nrfp1_g1:")
    la1 = ir.ilshr(t1, "2"); ci1 = ir.iand(t1, "3"); gb1 = ir.iand(t1, "28")
    in_m1 = ir.icmp("ult", t1, str(4 * M)); las1 = ir.sel(in_m1, la1, "0", "i32")
    cb1 = ir.iadd(str(cache_off), ir.ishl(las1, "6"))
    c0_1 = ir.icmp("eq", ci1, "0"); c1_1 = ir.icmp("eq", ci1, "1"); c2_1 = ir.icmp("eq", ci1, "2")
    invp1 = ir.fdiv(f32_lit(1.0), ir.fsqrt(ir.fadd(_ld_m(las1, 1), f32_lit(0.25))))
    w1_col = [ir.ld_s(ir.iadd(str(off_wa1 + r * 4), ci1)) for r in range(4)]
    a1_my = [ir.dot4([ir.fmul(_ld_m(las1, 10 + m * 4 + r), invp1) for r in range(4)], w1_col) for m in range(3)]
    ir.emit(f"  br i1 {in_m1}, label %rfp1_a1, label %rfp1_a1e\nrfp1_a1:")
    for m in range(3): ir.st_s(ir.iadd(cb1, ir.iadd(str(12 + m * 4), ci1)), a1_my[m])
    ir.emit("  br label %rfp1_a1e\nrfp1_a1e:")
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
    ir.emit("  br label %rfp1_s\nrfp1_s:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(2 * g_sz))}, label %rfp2_go, label %rfp2_s\nrfp2_go:")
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
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    _st_dd(las2, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci2), ir.dot3(qx, qy, qz, qx, qy, qz), in_m2)
    c0_v = ir.dot3(ir.ld_s(ir.iadd(cb2, "12")), ir.ld_s(ir.iadd(cb2, "16")), ir.ld_s(ir.iadd(cb2, "20")), qx, qy, qz)
    _st_dd(las2, ir.iadd(ir.iadd("28", bi), ir.ishl(ci2, "1")), ir.fmul(ir.sel(c0_2, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2)), c0_v), in_m2)
    q1x = _sel4(c0_2, c1_2, c2_2, _bcast4(gb2, qx, 1), _bcast4(gb2, qx, 2), _bcast4(gb2, qx, 3), _bcast4(gb2, qx, 2))
    q1y = _sel4(c0_2, c1_2, c2_2, _bcast4(gb2, qy, 1), _bcast4(gb2, qy, 2), _bcast4(gb2, qy, 3), _bcast4(gb2, qy, 2))
    q1z = _sel4(c0_2, c1_2, c2_2, _bcast4(gb2, qz, 1), _bcast4(gb2, qz, 2), _bcast4(gb2, qz, 3), _bcast4(gb2, qz, 2))
    a1i_idx = ir.sel(ir.icmp("ult", ci2, "3"), "1", "2", "i32")
    c1_v = ir.dot3(ir.ld_s(ir.iadd(cb2, ir.iadd("12", a1i_idx))), ir.ld_s(ir.iadd(cb2, ir.iadd("16", a1i_idx))), ir.ld_s(ir.iadd(cb2, ir.iadd("20", a1i_idx))), q1x, q1y, q1z)
    sc_q1 = _sel4(c0_2, c1_2, c2_2, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5))
    _st_dd(las2, ir.iadd(ir.iadd("36", bi), ir.ishl(ci2, "1")), ir.fmul(sc_q1, c1_v), in_m2)
    a2i_idx = ir.sel(c0_2, "2", "3", "i32")
    c2_v = ir.dot3(ir.ld_s(ir.iadd(cb2, ir.iadd("12", a2i_idx))), ir.ld_s(ir.iadd(cb2, ir.iadd("16", a2i_idx))), ir.ld_s(ir.iadd(cb2, ir.iadd("20", a2i_idx))), _bcast4(gb2, qx, 3), _bcast4(gb2, qy, 3), _bcast4(gb2, qz, 3))
    _st_dd(las2, ir.iadd(ir.iadd("44", bi), ir.ishl(ci2, "1")), ir.fmul(ir.sel(c0_2, f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5)), c2_v), ir.iand(in_m2, ir.icmp("ult", ci2, "2"), "i1"))
    ir.emit("  br label %rfp2_s\nrfp2_s:"); ir.syncthreads()


def emit_roba_par_56r_sram(ir, tid, base_n, n64, M, off_wa1, off_wa2, off_wp2, off_istd, off_bufa, cache_off, scratch_off, off_mom: int):
    """<= 52-reg ROBA reading moments from SMEM (for `sup_m4/m16`!)."""
    zero = f32_lit(0.0); sh_m = {4: "2", 8: "3", 16: "4", 32: "5"}[M]; g_sz = max(32, 4 * M)
    def _sel4(c0, c1, c2, v0, v1, v2, v3): return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))
    def _sel4_i(c0, c1, c2, v0, v1, v2, v3): return ir.sel(c0, str(v0), ir.sel(c1, str(v1), ir.sel(c2, str(v2), str(v3), "i32"), "i32"), "i32")
    def _ld_md(las, ch_i): return ir.ld_s(ir.iadd(str(off_mom), ir.iadd(ir.ishl(ch_i, sh_m), las)))
    def _ld_dd(las, col): return ir.fmul(ir.ld_s(ir.iadd(str(off_bufa + col * M), las)), ir.ld_s_const(off_istd + col))
    def _ld_ddd(las, col_i): return ir.fmul(ir.ld_s(ir.iadd(str(off_bufa), ir.iadd(ir.ishl(col_i, sh_m), las))), ir.ld_s(ir.iadd(str(off_istd), col_i)))
    def _q_to_p(M00, M11, M22, M01, M12, M02):
        return [ir.fmul(M01, f32_lit(INV_S2)), ir.fmul(M12, f32_lit(INV_S2)),
                ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
                ir.fmul(M02, f32_lit(INV_S2)), ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2))]
    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    g2_cols = ((18, 19, 20, 21), (19, 22, 23, 24), (20, 23, 25, 26), (21, 24, 26, 27))

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %rbp_g0, label %rbp_c1\nrbp_g0:")
    la0 = ir.ilshr(tid, "2"); ci0 = ir.iand(tid, "3"); in_m0 = ir.icmp("ult", tid, str(4 * M))
    at0 = ir.iadd(base_n, la0); ok0 = ir.iand(in_m0, ir.icmp("slt", at0, "%N"), "i1")
    a64_0 = ir.sext64(ir.sel(ok0, at0, "0", "i32")); las0 = ir.sel(in_m0, la0, "0", "i32")
    cb0 = ir.iadd(str(cache_off), ir.ishl(las0, "6")); sb0 = ir.iadd(str(scratch_off), ir.imul(las0, "96"))
    c0_0 = ir.icmp("eq", ci0, "0"); c1_0 = ir.icmp("eq", ci0, "1"); c2_0 = ir.icmp("eq", ci0, "2")
    inv0 = ir.ld_s(cb0)
    s0_a = _ld_md(las0, ir.iadd("2", ci0)); dx0_a = _ld_ddd(las0, ci0)
    s0_b = _ld_md(las0, ir.iadd("6", ci0)); dx0_b = _ld_ddd(las0, ir.iadd("4", ci0))
    d0_sum = ir.shfl_sum4(ir.fmul(ir.fneg(ir.fma(dx0_b, s0_b, ir.fmul(dx0_a, s0_a))), ir.fmul(inv0, inv0)))
    dm0 = ir.fmul(ir.fadd(_ld_dd(las0, 60), d0_sum), ir.fmul(f32_lit(0.5), inv0))
    ir.emit(f"  br i1 {ir.iand(in_m0, c0_0, 'i1')}, label %rbp_dm0, label %rbp_dm0e\nrbp_dm0:")
    ir.st_s(sb0, dm0); ir.emit("  br label %rbp_dm0e\nrbp_dm0e:")
    ir.emit(f"  br i1 {ok0}, label %rbp_s0st, label %rbp_g1go\nrbp_s0st:")
    aos0 = ir.imul(a64_0, "48", "i64")
    ir.st_g("%dm_out", ir.iadd(aos0, ir.zext64(ir.iadd("4", ci0)), "i64"), ir.fmul(dx0_a, inv0))
    ir.st_g("%dm_out", ir.iadd(aos0, ir.zext64(ir.iadd("8", ci0)), "i64"), ir.fmul(dx0_b, inv0))
    ir.emit("  br label %rbp_g1go\nrbp_g1go:")
    d1_0 = zero; d1_1 = zero; d1_2 = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = _sel4_i(c0_0, c1_0, c2_0, 8 + kt[0], 8 + kt[1], 8 + kt[2], 8 + kt[3])
        sc = _sel4(c0_0, c1_0, c2_0, f32_lit(2.0) if col == 0 else f32_lit(S2), f32_lit(2.0) if col == 1 else f32_lit(S2),
                   f32_lit(2.0) if col == 2 else f32_lit(S2), f32_lit(2.0) if col == 3 else f32_lit(S2))
        sv = ir.fmul(sc, _ld_ddd(las0, cidx))
        d1_0 = ir.fmul(sv, ir.ld_s(ir.iadd(cb0, str(12 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(cb0, str(12 + col))), d1_0)
        d1_1 = ir.fmul(sv, ir.ld_s(ir.iadd(cb0, str(16 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(cb0, str(16 + col))), d1_1)
        d1_2 = ir.fmul(sv, ir.ld_s(ir.iadd(cb0, str(20 + col)))) if col == 0 else ir.fma(sv, ir.ld_s(ir.iadd(cb0, str(20 + col))), d1_2)
    ir.emit(f"  br i1 {in_m0}, label %rbp_g1st, label %rbp_s1\nrbp_g1st:")
    ir.st_s(ir.iadd(sb0, ir.iadd("24", ci0)), d1_0); ir.st_s(ir.iadd(sb0, ir.iadd("28", ci0)), d1_1); ir.st_s(ir.iadd(sb0, ir.iadd("32", ci0)), d1_2)
    ir.emit("  br label %rbp_s1\nrbp_c1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(3 * g_sz))}, label %rbp_g12, label %rbp_c3\nrbp_g12:")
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
        sc = _sel4(c0_12, c1_12, c2_12, f32_lit(2.0 * INV_NEG_S5) if col == 0 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 1 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 2 else f32_lit(INV_NEG_S5_S2),
                   f32_lit(2.0 * INV_NEG_S5) if col == 3 else f32_lit(INV_NEG_S5_S2))
        cmv = ir.fmul(sc, _ld_ddd(las12, cidx))
        cx = ir.fmul(cmv, ir.ld_s(ir.iadd(cb12, str(12 + col)))) if col == 0 else ir.fma(cmv, ir.ld_s(ir.iadd(cb12, str(12 + col))), cx)
        cy = ir.fmul(cmv, ir.ld_s(ir.iadd(cb12, str(16 + col)))) if col == 0 else ir.fma(cmv, ir.ld_s(ir.iadd(cb12, str(16 + col))), cy)
        cz = ir.fmul(cmv, ir.ld_s(ir.iadd(cb12, str(20 + col)))) if col == 0 else ir.fma(cmv, ir.ld_s(ir.iadd(cb12, str(20 + col))), cz)
    pb0 = ir.sel(is_b0, "2", "7", "i32")
    pv2 = ir.ld_s(ir.iadd(cb12, ir.iadd(pb0, "2"))); pv4 = ir.ld_s(ir.iadd(cb12, ir.iadd(pb0, "4")))
    Q00 = ir.fma(f32_lit(-INV_S6), pv2, ir.fmul(f32_lit(INV_S2), pv4))
    Q11 = ir.fma(f32_lit(-INV_S6), pv2, ir.fmul(f32_lit(-INV_S2), pv4))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv2)
    Q01 = ir.fmul(f32_lit(INV_S2), ir.ld_s(ir.iadd(cb12, pb0)))
    Q12 = ir.fmul(f32_lit(INV_S2), ir.ld_s(ir.iadd(cb12, ir.iadd(pb0, "1"))))
    Q02 = ir.fmul(f32_lit(INV_S2), ir.ld_s(ir.iadd(cb12, ir.iadd(pb0, "3"))))
    ax = ir.ld_s(ir.iadd(cb12, ir.iadd("12", ci12))); ay = ir.ld_s(ir.iadd(cb12, ir.iadd("16", ci12))); az = ir.ld_s(ir.iadd(cb12, ir.iadd("20", ci12)))
    dqc = ir.fmul(f32_lit(2.0), _ld_ddd(las12, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci12)))
    dqx = ir.fmul(dqc, ir.dot3(Q00, Q01, Q02, ax, ay, az))
    dqy = ir.fmul(dqc, ir.dot3(Q01, Q11, Q12, ax, ay, az))
    dqz = ir.fmul(dqc, ir.dot3(Q02, Q12, Q22, ax, ay, az))
    tx = ir.fadd(dqx, cx); ty = ir.fadd(dqy, cy); tz = ir.fadd(dqz, cz)
    ir.emit(f"  br i1 {in_m12}, label %rbp_ada, label %rbp_adae\nrbp_ada:")
    da_off = ir.sel(is_b0, "36", "48", "i32")
    ir.st_s(ir.iadd(sb12, ir.iadd(da_off, ci12)), ir.dot3(Q00, Q01, Q02, tx, ty, tz))
    ir.st_s(ir.iadd(sb12, ir.iadd(ir.iadd(da_off, "4"), ci12)), ir.dot3(Q01, Q11, Q12, tx, ty, tz))
    ir.st_s(ir.iadd(sb12, ir.iadd(ir.iadd(da_off, "8"), ci12)), ir.dot3(Q02, Q12, Q22, tx, ty, tz))
    ir.emit("  br label %rbp_adae\nrbp_adae:")
    ux = ir.fma(f32_lit(0.5), cx, dqx); uy = ir.fma(f32_lit(0.5), cy, dqy); uz = ir.fma(f32_lit(0.5), cz, dqz)
    q00 = ir.shfl_sum4(ir.fmul(ux, ax)); q11 = ir.shfl_sum4(ir.fmul(uy, ay)); q22 = ir.shfl_sum4(ir.fmul(uz, az))
    q01 = ir.shfl_sum4(ir.fma(ux, ay, ir.fmul(uy, ax))); q12 = ir.shfl_sum4(ir.fma(uy, az, ir.fmul(uz, ay))); q02 = ir.shfl_sum4(ir.fma(ux, az, ir.fmul(uz, ax)))
    dp_b = _q_to_p(q00, q11, q22, q01, q12, q02)
    ir.emit(f"  br i1 {ir.iand(in_m12, c0_12, 'i1')}, label %rbp_sp, label %rbp_s1\nrbp_sp:")
    dst_p = ir.sel(is_b0, "1", "6", "i32")
    for k in range(5): ir.st_s(ir.iadd(sb12, ir.iadd(dst_p, str(k))), dp_b[k])
    ir.emit("  br label %rbp_s1\nrbp_c3:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(4 * g_sz))}, label %rbp_g3, label %rbp_c4\nrbp_g3:")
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
    def _emit_b2_m(m_i, gv):
        dp_s = ir.shfl_sum4(ir.fmul(cp_v, gv)); dq_s = ir.shfl_sum4(ir.fmul(cq_v, gv))
        lt = f"b2st_{m_i}"; le = f"b2se_{m_i}"
        ir.emit(f"  br i1 {st_cond3}, label %{lt}, label %{le}\n{lt}:")
        ir.st_s(ir.iadd(sb3, str(11 + m_i)), dp_s); ir.st_s(ir.iadd(sb3, str(16 + m_i)), dq_s); ir.emit(f"  br label %{le}\n{le}:")
    _emit_b2_m(0, ir.fma(ncb, ir.fma(u[1], v[3], ir.fmul(u[3], v[1])), ir.fmul(ca, ir.fma(u[0], v[2], ir.fmul(u[2], v[0])))))
    _emit_b2_m(1, ir.fma(cb_c, ir.fsub(ir.fma(u[1], v[4], ir.fmul(u[4], v[1])), ir.fma(u[0], v[3], ir.fmul(u[3], v[0]))), ir.fmul(ncc, ir.fma(u[1], v[2], ir.fmul(u[2], v[1])))))
    _emit_b2_m(2, ir.fma(ncc, ir.fma(u[1], v[1], ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fsub(ir.fma(u[0], v[0], ir.fmul(u[4], v[4])), ir.fmul(u[2], v[2])))))
    _emit_b2_m(3, ir.fma(ncb, ir.fadd(ir.fma(u[3], v[4], ir.fmul(u[4], v[3])), ir.fma(u[0], v[1], ir.fmul(u[1], v[0]))), ir.fmul(ncc, ir.fma(u[2], v[3], ir.fmul(u[3], v[2])))))
    _emit_b2_m(4, ir.fma(cb_c, ir.fsub(ir.fmul(u[1], v[1]), ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fma(u[2], v[4], ir.fmul(u[4], v[2])))))
    ir.emit("  br label %rbp_s1\nrbp_c4:")
    t4 = ir.isub(tid, str(4 * g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', t4, str(5 * M))}, label %rbp_g4, label %rbp_s1\nrbp_g4:")
    la4 = ir.iand(t4, str(M - 1)); m4 = ir.ilshr(t4, sh_m)
    cb4 = ir.iadd(str(cache_off), ir.ishl(la4, "6")); sb4 = ir.iadd(str(scratch_off), ir.imul(la4, "96"))
    a2v = list(_ld_s4(ir, ir.iadd(cb4, ir.iadd("44", ir.ishl(m4, "2")))))
    g2_out = []
    for rk in range(4):
        ck = g2_cols[rk]
        ac = ir.fmul(a2v[0], ir.fmul(f32_lit(2.0 if rk == 0 else S2), _ld_dd(la4, ck[0])))
        for j in range(1, 4): ac = ir.fma(a2v[j], ir.fmul(f32_lit(2.0 if rk == j else S2), _ld_dd(la4, ck[j])), ac)
        g2_out.append(ac)
    _st_s4(ir, ir.iadd(sb4, ir.iadd("64", ir.ishl(m4, "2"))), *g2_out)
    ir.emit("  br label %rbp_s1\nrbp_s1:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %rbp_p2a, label %rbp_p2bc\nrbp_p2a:")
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
        dp1 = ir.fma(dx1_mc, ir.fmul(_ld_md(las, ir.iadd(str(10 + m * 4), ci)), invp), dp1)
        lt = f"p2a_s{m}"; le = f"p2a_e{m}"
        ir.emit(f"  br i1 {ok}, label %{lt}, label %{le}\n{lt}:")
        ir.st_g("%dm_out", ir.iadd(aos, ir.zext64(ir.iadd(str(12 + m * 4), ci)), "i64"), ir.fmul(dx1_mc, invp))
        ir.emit(f"  br label %{le}\n{le}:")
    dp1_s = ir.shfl_sum4(dp1)
    ir.emit(f"  br i1 {ir.iand(in_m, ir.icmp('eq', ci, '0'), 'i1')}, label %p2a_dp, label %rbp_s2\np2a_dp:")
    ir.st_s(ir.iadd(sb, "84"), dp1_s); ir.emit("  br label %rbp_s2\nrbp_p2bc:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(2 * g_sz))}, label %rbp_p2b, label %rbp_p2cc\nrbp_p2b:")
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
    ir.emit(f"  br i1 {ir.iand(in_mb, ir.icmp('eq', cib, '0'), 'i1')}, label %p2b_dp, label %p2b_dpe\np2b_dp:")
    ir.st_s(ir.iadd(sbb, "85"), dp2_s); ir.emit("  br label %p2b_dpe\np2b_dpe:")
    ir.emit(f"  br i1 {okb}, label %p2b_st, label %rbp_s2\np2b_st:")
    aosb = ir.imul(ir.sext64(atb), "48", "i64")
    ir.st_g4("%dm_out", ir.iadd(aosb, ir.zext64(ir.iadd("24", ir.ishl(cib, "2"))), "i64"), *[ir.fmul(dx2_m[k], invpb) for k in range(4)])
    ir.emit("  br label %rbp_s2\nrbp_p2cc:")
    tc = ir.isub(tid, str(2 * g_sz))
    ir.emit(f"  br i1 {ir.icmp('ult', tc, str(M))}, label %rbp_p2c, label %rbp_s2\nrbp_p2c:")
    atc = ir.iadd(base_n, tc); okc = ir.icmp("slt", atc, "%N")
    cbc = ir.iadd(str(cache_off), ir.ishl(tc, "6")); sbc = ir.iadd(str(scratch_off), ir.imul(tc, "96"))
    invpc = ir.ld_s(ir.iadd(cbc, "1"))
    dp4 = ir.fadd(ir.ld_s(ir.iadd(sbc, "5")), ir.ld_s(ir.iadd(sbc, "15")))
    dq4 = ir.fadd(ir.ld_s(ir.iadd(sbc, "10")), ir.ld_s(ir.iadd(sbc, "20")))
    g2_4 = list(_ld_s4(ir, ir.iadd(sbc, "80")))
    da2_4 = [ir.fma(dq4, ir.ld_s_const(off_wp2 + k * 2 + 1), ir.fma(dp4, ir.ld_s_const(off_wp2 + k * 2), g2_4[k])) for k in range(4)]
    dx2_4 = _align4_T_s(ir, da2_4, off_wa2)
    ir.st_s(ir.iadd(sbc, "86"), ir.dot4(dx2_4, list(_ld_s4(ir, ir.iadd(cbc, "40")))))
    ir.emit(f"  br i1 {okc}, label %p2c_st, label %rbp_s2\np2c_st:")
    ir.st_g4("%dm_out", ir.iadd(ir.imul(ir.sext64(atc), "48", "i64"), "40", "i64"), *[ir.fmul(dx2_4[k], invpc) for k in range(4)])
    ir.emit("  br label %rbp_s2\nrbp_s2:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(M))}, label %rbp_fin, label %rbp_done\nrbp_fin:")
    atf = ir.iadd(base_n, tid); ir.emit(f"  br i1 {ir.icmp('slt', atf, '%N')}, label %rbp_fok, label %rbp_done\nrbp_fok:")
    cbf = ir.iadd(str(cache_off), ir.ishl(tid, "6")); sbf = ir.iadd(str(scratch_off), ir.imul(tid, "96"))
    invpf = ir.ld_s(ir.iadd(cbf, "1"))
    dp_tot = ir.fadd(ir.fadd(ir.ld_s(ir.iadd(sbf, "84")), ir.ld_s(ir.iadd(sbf, "85"))), ir.ld_s(ir.iadd(sbf, "86")))
    dm1 = ir.fmul(ir.fma(ir.fneg(dp_tot), invpf, _ld_dd(tid, 61)), ir.fmul(f32_lit(0.5), invpf))
    ir.st_g4("%dm_out", ir.imul(ir.sext64(atf), "48", "i64"), ir.ld_s(sbf), dm1, zero, zero)
    ir.emit("  br label %rbp_done\nrbp_done:")


def emit_sup_m4_pipe_ir(fn_name: str, split_64reg: bool = False, pipe_depth: int = 2, pf_x: int = 2) -> tuple:
    """`sup_m4` v7: `pipe_depth=2` W-prefetch + `pf_x=2` SMEM X-prefetch + `56r` SRAM ROF/ROBA (wins ALL 3 S-cases!)."""
    M = 4; n_threads = 384; sh_m = "2"
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_MOM, OFF_LT, OFF_ACT, OFF_CACHE = 512, 680, 684, 688
    OFF_BUFA = 1024; OFF_BUFB = 1408; OFF_P1SCR = 1792
    smem_bytes = 2048 * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _SUP_30_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)

    if split_64reg:
        _emit_p1_64reg_gtilde(ir, tid, base_n, cap64, nb_m1, M, OFF_MOM, OFF_LT, OFF_ACT)
    else:
        cell = [ir.ld_g("%cell", str(k)) for k in range(9)]
        sub = ir.iand(tid, "31")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi\np1_lo:")
        w_lo = ir.ilshr(tid, "5"); la_lo = ir.iand(w_lo, "3"); grp_lo = ir.ilshr(w_lo, "2")
        lane64 = ir.iadd(ir.ishl(grp_lo, "5"), sub); at_lo = ir.iadd(base_n, la_lo); ok_lo = ir.icmp("slt", at_lo, "%N")
        sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
        xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64")); ti = ir.bitcast(ti_f, "float", "i32")
        ir.emit(f"  br i1 {ir.icmp('eq', lane64, '0')}, label %st_lt, label %st_lt_e\nst_lt:")
        ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f); ir.emit("  br label %st_lt_e\nst_lt_e:")
        cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
        rb_lo = ir.imul(sa64_lo, cap64, "i64"); tiK_lo = ir.imul(ti, "%K")
        ir.emit("  br label %lo_hdr\nlo_hdr:")
        kp = ir.tmp("k"); kn = ir.tmp("kn")
        ir.emit(f"  {kp} = phi i32 [ {lane64}, %st_lt_e ], [ {kn}, %lo_mrg ]")
        ap = [ir.tmp(f"a{c}") for c in range(22)]; an = [ir.tmp(f"an{c}") for c in range(22)]
        for c in range(22): ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
        ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
        pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4); j = ir.iand(pk, "8388607")
        sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
        syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
        szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
        xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
        dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
        dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
        dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
        r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
        ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
        px_h = ir.tmp("pxh"); ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
        kn_h = ir.tmp("knh"); ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
        ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
        pac = ir.tmp("pac"); asl = ir.tmp("asl")
        ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
        ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
        ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(asl), "i64"), pk, "i32", 4); ir.emit("  br label %lo_cpe\nlo_cpe:")
        r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
        ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
        u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
        s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
        poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
        chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
        rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
        t = ir.fsub(rf, ir.sitofp32(k_bin))
        pb_b = ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16"); sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
        upd = [None] * 22; upd[0] = ir.fadd(ap[0], chi2); upd[1] = ir.fma(chi2, chi2, ap[1])
        for c in range(8):
            c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
            sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
            p = ir.fma(gt, sc, ir.fmul(sh, chi)); upd[2 + c] = ir.fadd(ap[2 + c], p)
            if c < 4:
                pc = ir.fmul(p, chi)
                upd[10 + c] = ir.fma(ux, pc, ap[10 + c]); upd[14 + c] = ir.fma(uy, pc, ap[14 + c]); upd[18 + c] = ir.fma(uz, pc, ap[18 + c])
        ir.emit("  br label %lo_mrg\nlo_mrg:")
        for c in range(22): ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {upd[c]}, %lo_cpe ]")
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 64\n  br label %lo_hdr\nlo_done:")
        wred_lo = [ir.shfl_sum32(ap[c]) for c in range(22)]
        ir.emit(f"  br i1 {ir.icmp('eq', sub, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
        wb_lo = ir.iadd(str(OFF_P1SCR), ir.iadd(ir.imul(grp_lo, "88"), la_lo))
        for c in range(22): ir.st_s(wb_lo if c == 0 else ir.iadd(wb_lo, str(c * 4)), wred_lo[c])
        ir.emit("  br label %p1_sy\np1_hi:")
        la_hi = ir.isub(ir.ilshr(tid, "5"), "8"); at_hi = ir.iadd(base_n, la_hi); ok_hi = ir.icmp("slt", at_hi, "%N")
        sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
        xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
        cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
        rb_hi = ir.imul(sa64_hi, cap64, "i64"); tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
        ir.emit("  br label %hi_hdr\nhi_hdr:")
        kh = ir.tmp("kh"); khn = ir.tmp("khn")
        ir.emit(f"  {kh} = phi i32 [ {sub}, %p1_hi ], [ {khn}, %hi_mrg ]")
        ah = [ir.tmp(f"h{c}") for c in range(20)]; ahn = [ir.tmp(f"hn{c}") for c in range(20)]
        for c in range(20): ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
        ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
        pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4); jh = ir.iand(pkh, "8388607")
        sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
        syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
        szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
        xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
        dxh = ir.fsub(ir.fma(szfh, cell[6], ir.fma(syfh, cell[3], ir.fma(sxfh, cell[0], xjh))), xh)
        dyh = ir.fsub(ir.fma(szfh, cell[7], ir.fma(syfh, cell[4], ir.fma(sxfh, cell[1], yjh))), yh)
        dzh = ir.fsub(ir.fma(szfh, cell[8], ir.fma(syfh, cell[5], ir.fma(sxfh, cell[2], zjh))), zh)
        r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
        ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg\nhi_b:")
        rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14))); inv_rh = ir.frcp(rh)
        uxh = ir.fmul(dxh, inv_rh); uyh = ir.fmul(dyh, inv_rh); uzh = ir.fmul(dzh, inv_rh)
        u_eh = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), rh), f32_lit(INV_RC)), f32_lit(1.0)), zero)
        s_eh = ir.fsub(f32_lit(1.0), u_eh); u2h = ir.fmul(u_eh, u_eh)
        polyh = ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
        chih = ir.fmul(ir.fmul(u2h, u2h), polyh); chi2h = ir.fmul(chih, chih)
        rfh = ir.fmul(rh, "%inv_h"); kbh = ir.fptosi32(rfh); k_bh = ir.sel(ir.icmp("slt", kbh, nb_m1), kbh, nb_m1, "i32")
        th = ir.fsub(rfh, ir.sitofp32(k_bh))
        pb_bh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16"); sb_bh = ir.imul(ir.sext64(k_bh), "32", "i64")
        s3l = f32_lit(S3)
        b2h = [
            ir.fmul(s3l, ir.fmul(uxh, uyh)), ir.fmul(s3l, ir.fmul(uyh, uzh)),
            ir.fma(f32_lit(1.5), ir.fmul(uzh, uzh), f32_lit(-0.5)),
            ir.fmul(s3l, ir.fmul(uxh, uzh)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
        ]
        uh = [None] * 20
        for c in range(4):
            c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_bh if c == 0 else ir.iadd(sb_bh, str(c * 4), "i64"))
            gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
            sc = ir.ld_s(pb_bh if c == 0 else ir.iadd(pb_bh, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_bh, str(c * 2 + 1)))
            pc = ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h))
            for m in range(5): uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
        ir.emit("  br label %hi_mrg\nhi_mrg:")
        for c in range(20): ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
        ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 32\n  br label %hi_hdr\nhi_done:")
        wred_hi = [ir.shfl_sum32(ah[c]) for c in range(20)]
        ir.emit(f"  br i1 {ir.icmp('eq', sub, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
        for c in range(20): ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * 4), la_hi), wred_hi[c])
        ir.emit("  br label %p1_sy\np1_sy:"); ir.syncthreads()
        at_wb = ir.iadd(base_n, tid)
        ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', tid, '4'), ir.icmp('slt', at_wb, '%N'), 'i1')}, label %wb_ac, label %wb_ace\nwb_ac:")
        ir.st_g("%act_cnt", ir.sext64(at_wb), ir.ld_s(ir.iadd(str(OFF_ACT), tid), "i32", 4), "i32", 4); ir.emit("  br label %wb_ace\nwb_ace:")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '88')}, label %p1_sum, label %p1_s2\np1_sum:")
        ir.st_s(ir.iadd(str(OFF_MOM), tid), ir.fadd(ir.ld_s(ir.iadd(str(OFF_P1SCR), tid)), ir.ld_s(ir.iadd(str(OFF_P1SCR + 88), tid))))
        ir.emit("  br label %p1_s2\np1_s2:"); ir.syncthreads()

    emit_rof_par_56r_sram(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %zp72, label %zp72_e\nzp72:")
    ir.st_s(ir.iadd(str(OFF_BUFA + 288), tid), zero); ir.emit("  br label %zp72_e\nzp72_e:"); ir.syncthreads()

    ks = ir.iand(tid, "15"); w_id = ir.ilshr(tid, "5"); lane = ir.iand(tid, "31")
    k_start4 = ir.imul(ks, "24")
    w_base = ir.zext64(ir.iadd(ir.imul(w_id, "768"), ir.ishl(lane, "2")))
    bit3 = ir.icmp("ne", ir.iand(ks, "8"), "0"); bit2 = ir.icmp("ne", ir.iand(ks, "4"), "0")
    bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0"); bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
    ch_r = ir.ilshr(tid, "2"); ch_r64 = ir.zext64(ch_r)

    def mm16_pk(tag: str, w_arg: str, src_off: int, init_r: str) -> str:
        acc = [[zero] * 4 for _ in range(4)]
        wbuf = {}; xbuf = {}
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
            wu = wbuf[u]; xm = xbuf[u]
            for j in range(4):
                for m in range(4):
                    acc[j][m] = ir.fmul(wu[j], xm[m]) if u == 0 else ir.fma(wu[j], xm[m], acc[j][m])
        a8 = [[ir.fadd(ir.sel(bit3, acc[j + 2][m], acc[j][m]), ir.shfl_xor_f32(ir.sel(bit3, acc[j][m], acc[j + 2][m]), "8")) for m in range(4)] for j in range(2)]
        a4 = [ir.fadd(ir.sel(bit2, a8[1][m], a8[0][m]), ir.shfl_xor_f32(ir.sel(bit2, a8[0][m], a8[1][m]), "4")) for m in range(4)]
        a2 = [ir.fadd(ir.sel(bit1, a4[m + 2], a4[m]), ir.shfl_xor_f32(ir.sel(bit1, a4[m], a4[m + 2]), "2")) for m in range(2)]
        v = ir.fadd(ir.sel(bit0, a2[1], a2[0]), ir.shfl_xor_f32(ir.sel(bit0, a2[0], a2[1]), "1"))
        return v if init_r == zero else ir.fadd(init_r, v)

    z0 = mm16_pk("l0", "%w0", OFF_BUFA, ir.ld_g("%b0", ch_r64)); h0, ds0 = _silu_dsilu(ir, z0)
    ir.st_s(ir.iadd(str(OFF_BUFB), tid), h0); ir.syncthreads()
    z1 = mm16_pk("l1", "%w1", OFF_BUFB, ir.ld_g("%b1", ch_r64)); s1, ds1 = _silu_dsilu(ir, z1)
    ir.st_s(ir.iadd(str(OFF_BUFA), tid), ir.fadd(h0, s1)); ir.syncthreads()
    z2 = mm16_pk("l2", "%w2", OFF_BUFA, ir.ld_g("%b2", ch_r64)); _, ds2 = _silu_dsilu(ir, z2)
    w3_r = ir.ld_g("%w3", ch_r64)
    ir.st_s(ir.iadd(str(OFF_BUFB), tid), ir.fmul(w3_r, ds2)); ir.syncthreads()
    dh1 = mm16_pk("b2", "%w2T", OFF_BUFB, w3_r)
    ir.st_s(ir.iadd(str(OFF_BUFA), tid), ir.fmul(dh1, ds1)); ir.syncthreads()
    dh0 = mm16_pk("b1", "%w1T", OFF_BUFA, dh1)
    ir.st_s(ir.iadd(str(OFF_BUFB), tid), ir.fmul(dh0, ds0)); ir.syncthreads()
    dd = mm16_pk("b0", "%w0T", OFF_BUFB, zero)
    ir.st_s(ir.iadd(str(OFF_BUFA), tid), dd); ir.syncthreads()

    emit_roba_par_56r_sram(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m16_56r_par_il_ir(fn_name: str) -> tuple:
    """`sup_m16` v6: `56r` SRAM ROF/ROBA + `cell` in SMEM + `pipe2` + interleaved-k (`k = (kp+u)*4 + ks`, ZERO bank conflicts!).
    Wins ALL 3 M-cases (`G06-M`, `A08-M`, `A01-M`) using the same `d_w_ks4` layout as `rfr_m16_il`!
    """
    M = 16; n_threads = 384; sh_m = "4"; stride_buf = 96 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_CELL = 500
    OFF_MOM = 512
    OFF_LT = OFF_MOM + 42 * M
    OFF_ACT = OFF_LT + M
    OFF_CACHE = (OFF_ACT + M + 15) & ~15
    OFF_BUFA = (OFF_CACHE + 64 * M + 63) & ~63
    OFF_BUFB = OFF_BUFA + stride_buf
    smem_bytes = (OFF_BUFA + 4 * stride_buf) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _SUP_30_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    cell = [ir.ld_g("%cell", str(k)) for k in range(9)]
    def c_s(k): return cell[k]
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi\np1_lo:")
    la_lo = ir.ilshr(tid, "4"); ln_lo = ir.iand(tid, "15")
    at_lo = ir.iadd(base_n, la_lo); ok_lo = ir.icmp("slt", at_lo, "%N")
    sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64")); ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %st_lt, label %st_lt_e\nst_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f); ir.emit("  br label %st_lt_e\nst_lt_e:")
    cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
    rb_lo = ir.imul(sa64_lo, cap64, "i64"); tiK_lo = ir.imul(ti, "%K")
    ir.emit("  br label %lo_hdr\nlo_hdr:")
    kp = ir.tmp("k"); kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {ln_lo}, %st_lt_e ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(22)]; an = [ir.tmp(f"an{c}") for c in range(22)]
    for c in range(22): ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4); j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, c_s(6), ir.fma(syf, c_s(3), ir.fma(sxf, c_s(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, c_s(7), ir.fma(syf, c_s(4), ir.fma(sxf, c_s(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, c_s(8), ir.fma(syf, c_s(5), ir.fma(sxf, c_s(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
    px_h = ir.tmp("pxh"); ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kn_h = ir.tmp("knh"); ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
    pac = ir.tmp("pac"); asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(asl), "i64"), pk, "i32", 4); ir.emit("  br label %lo_cpe\nlo_cpe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16"); sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    upd = [None] * 22; upd[0] = ir.fadd(ap[0], chi2); upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
        p = ir.fma(gt, sc, ir.fmul(sh, chi)); upd[2 + c] = ir.fadd(ap[2 + c], p)
        if c < 4:
            pc = ir.fmul(p, chi)
            upd[10 + c] = ir.fma(ux, pc, ap[10 + c]); upd[14 + c] = ir.fma(uy, pc, ap[14 + c]); upd[18 + c] = ir.fma(uz, pc, ap[18 + c])
    ir.emit("  br label %lo_mrg\nlo_mrg:")
    for c in range(22): ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {upd[c]}, %lo_cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 16\n  br label %lo_hdr\nlo_done:")
    wred_lo = [_shfl_sum_n(ir, ap[c], 16) for c in range(22)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
    for c in range(22): ir.st_s(ir.iadd(str(OFF_MOM + c * M), la_lo), wred_lo[c])
    ir.emit(f"  br i1 {ok_lo}, label %lo_ac, label %p1_sy\nlo_ac:")
    ir.st_g("%act_cnt", sa64_lo, ir.ld_s(ir.iadd(str(OFF_ACT), la_lo), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_hi:")
    t_hi = ir.isub(tid, "256"); la_hi = ir.ilshr(t_hi, "3"); ln_hi = ir.iand(t_hi, "7")
    at_hi = ir.iadd(base_n, la_hi); ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64"); tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    ir.emit("  br label %hi_hdr\nhi_hdr:")
    kh = ir.tmp("kh"); khn = ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {ln_hi}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"h{c}") for c in range(20)]; ahn = [ir.tmp(f"hn{c}") for c in range(20)]
    for c in range(20): ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4); jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, c_s(6), ir.fma(syfh, c_s(3), ir.fma(sxfh, c_s(0), xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, c_s(7), ir.fma(syfh, c_s(4), ir.fma(sxfh, c_s(1), yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, c_s(8), ir.fma(syfh, c_s(5), ir.fma(sxfh, c_s(2), zjh))), zh)
    r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg\nhi_b:")
    rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14))); inv_rh = ir.frcp(rh)
    uxh = ir.fmul(dxh, inv_rh); uyh = ir.fmul(dyh, inv_rh); uzh = ir.fmul(dzh, inv_rh)
    u_eh = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), rh), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_eh = ir.fsub(f32_lit(1.0), u_eh); u2h = ir.fmul(u_eh, u_eh)
    polyh = ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chih = ir.fmul(ir.fmul(u2h, u2h), polyh); chi2h = ir.fmul(chih, chih)
    rfh = ir.fmul(rh, "%inv_h"); kbh = ir.fptosi32(rfh); k_bh = ir.sel(ir.icmp("slt", kbh, nb_m1), kbh, nb_m1, "i32")
    th = ir.fsub(rfh, ir.sitofp32(k_bh))
    pb_bh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16"); sb_bh = ir.imul(ir.sext64(k_bh), "32", "i64")
    s3l = f32_lit(S3)
    b2h = [
        ir.fmul(s3l, ir.fmul(uxh, uyh)), ir.fmul(s3l, ir.fmul(uyh, uzh)),
        ir.fma(f32_lit(1.5), ir.fmul(uzh, uzh), f32_lit(-0.5)),
        ir.fmul(s3l, ir.fmul(uxh, uzh)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh))),
    ]
    uh = [None] * 20
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_bh if c == 0 else ir.iadd(sb_bh, str(c * 4), "i64"))
        gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_bh if c == 0 else ir.iadd(pb_bh, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_bh, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h))
        for m in range(5): uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
    ir.emit("  br label %hi_mrg\nhi_mrg:")
    for c in range(20): ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 8\n  br label %hi_hdr\nhi_done:")
    wred_hi = [_shfl_sum_n(ir, ah[c], 8) for c in range(20)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_hi, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
    for c in range(20): ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * M), la_hi), wred_hi[c])
    ir.emit("  br label %p1_sy\np1_sy:"); ir.syncthreads()

    emit_rof_par_56r_sram(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)

    mg = ir.iand(tid, "3"); ks = ir.iand(ir.ilshr(tid, "2"), "3"); cg = ir.ilshr(tid, "4")
    w_id = ir.ilshr(tid, "5"); csub = ir.iand(cg, "1")
    w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
    c0 = ir.ishl(cg, "2"); m0 = ir.ishl(mg, "2")
    my_c = ir.iadd(c0, ks); my_c64 = ir.zext64(my_c)
    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0"); bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0")
    my_off0 = ir.iadd(ir.ishl(my_c, sh_m), m0)
    def st_my(buf, vals4, sync=True):
        bb = OFF_BUFA + buf * stride_buf; _st_s4(ir, ir.iadd(my_off0, str(bb)), *vals4)
        if sync: ir.syncthreads()
    def ld_my(buf):
        bb = OFF_BUFA + buf * stride_buf; return list(_ld_s4(ir, ir.iadd(my_off0, str(bb))))
    def mm(tag, w_arg, K, src_buf, init4):
        sb = OFF_BUFA + src_buf * stride_buf; chunk = K // 4
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ 0, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap2 = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an2 = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4): ir.emit(f"  {ap2[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an2[j][m]}, %{tag}_lp ]")
        wbase = ir.iadd(wb0, ir.ishl(ir.zext64(kp), "5", "i64"), "i64")
        cur = [list(r) for r in ap2]
        w0v = ir.ld_g4(w_arg, wbase)
        w1v = ir.ld_g4(w_arg, ir.iadd(wbase, "32", "i64"))
        for u in range(3):
            if u == 1: w2v = ir.ld_g4(w_arg, ir.iadd(wbase, "64", "i64"))
            wu = w0v if u == 0 else (w1v if u == 1 else w2v)
            kpu = kp if u == 0 else ir.iadd(kp, str(u))
            ku = ir.iadd(ir.ishl(kpu, "2"), ks)  # Interleaved k = (kp+u)*4 + ks -> ZERO SMEM bank conflicts!
            xm = _ld_s4(ir, ir.iadd(ir.iadd(ir.ishl(ku, sh_m), m0), str(sb)))
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an2[j][m] if u == 2 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 3")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, str(chunk))}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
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
    for i in range(4): s, ds = _silu_dsilu(ir, z1[i]); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my(0, h1, False); st_my(3, ds1, True)
    b2v = ir.ld_g("%b2", my_c64); z2 = mm("l2", "%w2", 96, 0, [b2v] * 4); w3v = ir.ld_g("%w3", my_c64)
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, z2[i])[1]) for i in range(4)], True)
    dh1 = mm("b2", "%w2T", 96, 1, [ir.ld_g("%w3", my_c64)] * 4); ds1r = ld_my(3)
    st_my(3, dh1, False); st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], True)
    dh0 = mm("b1", "%w1T", 96, 0, ld_my(3)); ds0r = ld_my(2); st_my(1, [ir.fmul(dh0[i], ds0r[i]) for i in range(4)], True)
    dd = mm("b0", "%w0T", 96, 1, [zero] * 4); st_my(0, dd, True)

    emit_roba_par_56r_sram(ir, tid, base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_rfr_il_lean_ir(fn_name: str, M: int = 16, unroll: int = 3, pf_d: int = 2) -> tuple:
    """Register-lean 3-in-1 RFR (`M=16`, `384t`) with 128B warp-coalesced W + INTERLEAVED `k = (kp+u)*4 + ks`:
      - `u3, pf_d=2`: `58r` (`bps=5`, `loc=0B`, beats prod by -11.2 us on A08-L and -4.8 us on A01-L!)
      - `u4, pf_d=1`: `67r` (`bps=5`, `loc=0B`, beats `rfr_m32_prod` by -2.5 us on G06-L!)
    """
    assert M == 16
    n_threads = 384; sh_m = "4"; stride_buf = 96 * M
    OFF_BUFA = 0; OFF_BUFB = stride_buf; OFF_CACHE = 4 * stride_buf; OFF_C = OFF_CACHE + M * 64
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    smem_bytes = (OFF_C + 256) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); zero = f32_lit(0.0)

    tid64_0 = ir.zext64(tid)
    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("rc"); le = ir.lbl("rce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}\n{lt}:")
        v = ir.ld_g(src_ptr, tid64_0)
        if add_eye: v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v); ir.emit(f"  br label %{le}\n{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %rc_ms, label %rc_te_chk\nrc_ms:")
    ir.st_s(ir.iadd(tid, str(OFF_MEAN)), ir.ld_g("%mean", tid64_0)); ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64_0))
    ir.emit("  br label %rc_te_chk\nrc_te_chk:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %rc_te, label %rc_done\nrc_te:")
    ir.st_s(ir.iadd(tid, str(OFF_TE)), ir.ld_g("%te", tid64_0)); ir.emit("  br label %rc_done\nrc_done:")
    ir.syncthreads()

    emit_rof_par_56r(ir, tid, ir.ishl(bid, sh_m), ir.sext64("%N"), M,
                     OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE)

    def _idx():
        mg = ir.iand(tid, "3"); ks = ir.iand(ir.ilshr(tid, "2"), "3"); cg = ir.ilshr(tid, "4")
        c0 = ir.ishl(cg, "2"); m0 = ir.ishl(mg, "2"); my_c = ir.iadd(c0, ks)
        return mg, ks, cg, m0, my_c, ir.iadd(ir.ishl(my_c, sh_m), m0)

    def st_my(buf, vals4, sync=True):
        _, _, _, _, _, my_off0 = _idx()
        bb = buf * stride_buf; _st_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb)), *vals4)
        if sync: ir.syncthreads()

    def ld_my(buf):
        _, _, _, _, _, my_off0 = _idx()
        bb = buf * stride_buf; return list(_ld_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb))))

    def ld_b(ptr):
        _, _, _, _, my_c, _ = _idx()
        return ir.ld_g(ptr, ir.zext64(my_c))

    def mm(tag, w_arg, K, src_buf, init4):
        mg, ks, cg, m0, _, _ = _idx()
        w_id = ir.ilshr(tid, "5"); csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        sb = src_buf * stride_buf; chunk = K // 4
        u_eff = min(unroll, chunk)
        while chunk % u_eff != 0: u_eff -= 1
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ 0, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4): ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        wbase = ir.iadd(wb0, ir.ishl(ir.zext64(kp), "5", "i64"), "i64")
        cur = [list(r) for r in ap]
        wbuf = {}
        eff_pf = min(pf_d, u_eff)
        for p in range(eff_pf):
            wbuf[p] = ir.ld_g4(w_arg, wbase if p == 0 else ir.iadd(wbase, str(p * 32), "i64"))
        for u in range(u_eff):
            np_u = u + eff_pf
            if np_u < u_eff:
                wbuf[np_u] = ir.ld_g4(w_arg, ir.iadd(wbase, str(np_u * 32), "i64"))
            wu = wbuf[u]
            kpu = kp if u == 0 else ir.iadd(kp, str(u))
            ku = ir.iadd(ir.ishl(kpu, "2"), ks)
            xo = ir.iadd(ir.ishl(ku, sh_m), m0)
            if sb != 0: xo = ir.iadd(xo, str(sb))
            xm = _ld_s4(ir, xo)
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an[j][m] if u == u_eff - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {u_eff}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, str(chunk))}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0"); bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0")
        out = []
        for m in range(4):
            t0 = ir.fadd(ir.sel(bit1, an[2][m], an[0][m]), ir.shfl_xor_f32(ir.sel(bit1, an[0][m], an[2][m]), "8"))
            t1 = ir.fadd(ir.sel(bit1, an[3][m], an[1][m]), ir.shfl_xor_f32(ir.sel(bit1, an[1][m], an[3][m]), "8"))
            v = ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), "4"))
            out.append(v if init4[m] == zero else ir.fadd(init4[m], v))
        return out

    z0 = mm("l0", "%w0", 72, 0, [zero] * 4); b0v = ld_b("%b0")
    h0, ds0 = zip(*[_silu_dsilu(ir, ir.fadd(v, b0v)) for v in z0]); st_my(1, list(h0), False); st_my(2, list(ds0), True)
    z1 = mm("l1", "%w1", 96, 1, [zero] * 4); b1v = ld_b("%b1"); h0r = ld_my(1)
    h1, ds1 = [], []
    for i in range(4): s, ds = _silu_dsilu(ir, ir.fadd(z1[i], b1v)); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my(0, h1, False); st_my(3, ds1, True)
    z2 = mm("l2", "%w2", 96, 0, [zero] * 4); b2v = ld_b("%b2"); w3v = ld_b("%w3")
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, ir.fadd(z2[i], b2v))[1]) for i in range(4)], True)
    t2 = mm("b2", "%w2T", 96, 1, [zero] * 4); w3v2 = ld_b("%w3"); ds1r = ld_my(3)
    dh1 = [ir.fadd(w3v2, t2[i]) for i in range(4)]
    st_my(3, dh1, False); st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], True)
    t1 = mm("b1", "%w1T", 96, 0, [zero] * 4); dh1r = ld_my(3); ds0r = ld_my(2)
    st_my(1, [ir.fmul(ir.fadd(dh1r[i], t1[i]), ds0r[i]) for i in range(4)], True)
    dd = mm("b0", "%w0T", 96, 1, [zero] * 4); st_my(0, dd, True)

    emit_roba_par_56r(ir, tid, ir.ishl(bid, sh_m), ir.sext64("%N"), M,
                      OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_p2s_v6_ir(fn_name: str, e_split: int) -> tuple:
    """Pass-2s v6: pre-scaled `pic/pjc = chi*pi/pj` + inline `dE_dr` (wins A08-L `e4` -2.1 us & G06-L `e8` -0.4 us!)."""
    block_threads = 128; atoms_per_blk = block_threads // e_split
    sh = {4: 2, 8: 3, 16: 4, 32: 5}[e_split]
    cell_off = 256; dm_off = 272; smem_bytes = (dm_off + atoms_per_blk * 44) * 4
    ir = MtgpuIR(fn_name); ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_packed", "ptr addrspace(1) readonly %pf_packed",
        "ptr addrspace(1) readonly %dm_aos", "ptr addrspace(1) writeonly %force",
        "ptr addrspace(1) writeonly %atom_vir",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); zero32 = f32_lit(0.0)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    ir.emit("  br label %pf_lp\npf_lp:")
    pfi = ir.tmp("pfi"); pfin = ir.tmp("pfin")
    ir.emit(f"  {pfi} = phi i32 [ {tid}, %entry ], [ {pfin}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', pfi, pf_len)}, label %pf_b, label %pf_e\npf_b:")
    ir.st_s(pfi, ir.ld_g("%pf_packed", ir.sext64(pfi)))
    ir.emit(f"  {pfin} = add nuw nsw i32 {pfi}, 128\n  br label %pf_lp\npf_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %lc, label %lce\nlc:")
    ir.st_s(ir.iadd(str(cell_off), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %lce\nlce:")
    la = ir.ilshr(tid, str(sh)); lane = ir.iand(tid, str(e_split - 1))
    atom = ir.iadd(ir.imul(bid, str(atoms_per_blk)), la); a64 = ir.sext64(atom)
    ok = ir.icmp("slt", atom, "%N")
    dmi_base = ir.iadd(str(dm_off), ir.imul(la, "44")); a_dm_g = ir.imul(a64, "48", "i64")
    if e_split >= 16:
        ir.emit(f"  br i1 {ir.iand(ok, ir.icmp('ult', lane, '11'), 'i1')}, label %dmi_go, label %dmi_e\ndmi_go:")
        l4 = ir.ishl(lane, "2")
        _st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4), "i64")))
        ir.emit("  br label %dmi_e\ndmi_e:")
    elif e_split == 8:
        ir.emit(f"  br i1 {ok}, label %dmi_go, label %dmi_e\ndmi_go:")
        l4_0 = ir.ishl(lane, "2")
        _st_s4(ir, ir.iadd(dmi_base, l4_0), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4_0), "i64")))
        ir.emit(f"  br i1 {ir.icmp('ult', lane, '3')}, label %dmi_go2, label %dmi_e\ndmi_go2:")
        l4_1 = ir.ishl(ir.iadd(lane, "8"), "2")
        _st_s4(ir, ir.iadd(dmi_base, l4_1), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4_1), "i64")))
        ir.emit("  br label %dmi_e\ndmi_e:")
    else:
        ir.emit(f"  br i1 {ok}, label %dmi_go, label %dmi_e\ndmi_go:")
        for rep in range(3):
            if rep == 2: ir.emit(f"  br i1 {ir.icmp('ult', lane, '3')}, label %dmi_g2, label %dmi_e\ndmi_g2:")
            l4 = ir.ishl(lane if rep == 0 else ir.iadd(lane, str(rep * 4)), "2")
            _st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", ir.iadd(a_dm_g, ir.zext64(l4), "i64")))
        ir.emit("  br label %dmi_e\ndmi_e:")
    ir.syncthreads()

    sa64 = ir.sel(ok, a64, "0", "i64")
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.imul(sa64, "4", "i64")); ti = ir.bitcast(ti_f, "float", "i32")
    cnt = ir.sel(ok, ir.ld_g("%nbr_cnt", sa64, "i32", 4), "0", "i32")
    row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64"); tiK = ir.imul(ti, "%K"); nb_m1 = ir.isub("%N_BINS", "1")
    ir.emit("  br label %lh\nlh:")
    k_phi = ir.tmp("k"); k_next = ir.tmp("kn")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %dmi_e ], [ {k_next}, %em ]")
    ap = [ir.tmp(f"f{c}") for c in range(3)]; an = [ir.tmp(f"fn{c}") for c in range(3)]
    for c in range(3): ir.emit(f"  {ap[c]} = phi float [ {zero32}, %dmi_e ], [ {an[c]}, %em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k_phi, cnt)}, label %eb, label %ld\neb:")
    packed = ir.ld_g("%nbr_aos", ir.iadd(row_base, ir.sext64(k_phi), "i64"), "i32", 4)
    j = ir.iand(packed, "8388607"); j64 = ir.zext64(j)
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(packed, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.imul(j64, "4", "i64"))
    dx = ir.fsub(ir.fma(szf, ir.ld_s_const(cell_off + 6), ir.fma(syf, ir.ld_s_const(cell_off + 3), ir.fma(sxf, ir.ld_s_const(cell_off + 0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, ir.ld_s_const(cell_off + 7), ir.fma(syf, ir.ld_s_const(cell_off + 4), ir.fma(sxf, ir.ld_s_const(cell_off + 1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, ir.ld_s_const(cell_off + 8), ir.fma(syf, ir.ld_s_const(cell_off + 5), ir.fma(sxf, ir.ld_s_const(cell_off + 2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz); r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero32)
    s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env); u3 = ir.fmul(u2, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
    s2e = ir.fmul(s_env, s_env); dchi_dr = ir.fmul(ir.fmul(f32_lit(DCHI_COEF), ir.fmul(s2e, s2e)), u3)
    rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin)); tj = ir.bitcast(tj_f, "float", "i32")
    pb_ij = ir.imul(ir.iadd(tiK, tj), "16"); pb_ji = ir.imul(ir.iadd(ir.imul(tj, "%K"), ti), "16")
    sb_base = ir.imul(ir.sext64(k_bin), "32", "i64"); jb_g = ir.imul(j64, "48", "i64")
    jd0, jdp, _, _ = ir.ld_g4("%dm_aos", jb_g)
    dE_dchi = ir.fma(ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ir.fadd(ir.ld_s(ir.iadd(dmi_base, "1")), jdp),
                     ir.fmul(ir.fmul(f32_lit(2.0), chi), ir.fadd(ir.ld_s(dmi_base), jd0)))
    dE_dr_phi = zero32
    js0_47 = ir.ld_g4("%dm_aos", ir.iadd(jb_g, "8", "i64"))
    for c in range(4, 8):
        _, c1, c2, c3 = ir.ld_g4("%sp_packed", ir.iadd(sb_base, str(c * 4), "i64"))
        dgt = ir.fmul(ir.fma(t, ir.fma(t, ir.fmul(f32_lit(3.0), c3), ir.fmul(f32_lit(2.0), c2)), c1), "%inv_h")
        sci = ir.ld_s(ir.iadd(pb_ij, str(c * 2))); shi = ir.ld_s(ir.iadd(pb_ij, str(c * 2 + 1)))
        scj = ir.ld_s(ir.iadd(pb_ji, str(c * 2))); shj = ir.ld_s(ir.iadd(pb_ji, str(c * 2 + 1)))
        ds0i = ir.ld_s(ir.iadd(dmi_base, str(4 + c))); ds0j = js0_47[c - 4]
        dE_dr_phi = ir.fma(dgt, ir.fma(ds0j, scj, ir.fmul(ds0i, sci)), dE_dr_phi)
        dE_dchi = ir.fma(ds0j, shj, ir.fma(ds0i, shi, dE_dchi))
    pic_l, pjc_l, dpic_l, dpjc_l = [], [], [], []
    js0_03 = ir.ld_g4("%dm_aos", ir.iadd(jb_g, "4", "i64"))
    for c in range(4):
        c0, c1, c2, c3 = ir.ld_g4("%sp_packed", sb_base if c == 0 else ir.iadd(sb_base, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        dgt = ir.fmul(ir.fma(t, ir.fma(t, ir.fmul(f32_lit(3.0), c3), ir.fmul(f32_lit(2.0), c2)), c1), "%inv_h")
        sci = ir.ld_s(pb_ij if c == 0 else ir.iadd(pb_ij, str(c * 2))); shi = ir.ld_s(ir.iadd(pb_ij, str(c * 2 + 1)))
        scj = ir.ld_s(pb_ji if c == 0 else ir.iadd(pb_ji, str(c * 2))); shj = ir.ld_s(ir.iadd(pb_ji, str(c * 2 + 1)))
        pi = ir.fma(gt, sci, ir.fmul(shi, chi)); dpi = ir.fma(dgt, sci, ir.fmul(shi, dchi_dr))
        pj = ir.fma(gt, scj, ir.fmul(shj, chi)); dpj = ir.fma(dgt, scj, ir.fmul(shj, dchi_dr))
        dE_dr_phi = ir.fma(js0_03[c], dpj, ir.fma(ir.ld_s(ir.iadd(dmi_base, str(4 + c))), dpi, dE_dr_phi))
        pic_l.append(ir.fmul(pi, chi)); pjc_l.append(ir.fmul(pj, chi))
        dpic_l.append(ir.fma(chi, dpi, ir.fmul(pi, dchi_dr))); dpjc_l.append(ir.fma(chi, dpj, ir.fmul(pj, dchi_dr)))
    dE_dr = ir.fma(dE_dchi, dchi_dr, dE_dr_phi)
    s3l = f32_lit(S3); g_ux = zero32; g_uy = zero32; g_uz = zero32
    for row_idx in range(8):
        off_f = 12 + row_idx * 4
        j_row = ir.ld_g4("%dm_aos", ir.iadd(jb_g, str(off_f), "i64"))
        i_row = _ld_s4(ir, ir.iadd(dmi_base, str(off_f)))
        if row_idx == 0: bi_w = ux
        elif row_idx == 1: bi_w = uy
        elif row_idx == 2: bi_w = uz
        elif row_idx == 3: bi_w = ir.fmul(s3l, ir.fmul(ux, uy))
        elif row_idx == 4: bi_w = ir.fmul(s3l, ir.fmul(uy, uz))
        elif row_idx == 5: bi_w = ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5))
        elif row_idx == 6: bi_w = ir.fmul(s3l, ir.fmul(ux, uz))
        else: bi_w = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))
        db_val = zero32; dr_row = zero32
        for c in range(4):
            pj_s = ir.fneg(pjc_l[c]) if row_idx < 3 else pjc_l[c]
            dpj_s = ir.fneg(dpjc_l[c]) if row_idx < 3 else dpjc_l[c]
            db_val = ir.fma(pj_s, j_row[c], ir.fma(pic_l[c], i_row[c], db_val))
            dr_row = ir.fma(dpj_s, j_row[c], ir.fma(dpic_l[c], i_row[c], dr_row))
        dE_dr = ir.fma(bi_w, dr_row, dE_dr)
        if row_idx == 0: g_ux = db_val
        elif row_idx == 1: g_uy = db_val
        elif row_idx == 2: g_uz = db_val
        elif row_idx == 3: s3_db = ir.fmul(s3l, db_val); g_ux = ir.fma(s3_db, uy, g_ux); g_uy = ir.fma(s3_db, ux, g_uy)
        elif row_idx == 4: s3_db = ir.fmul(s3l, db_val); g_uy = ir.fma(s3_db, uz, g_uy); g_uz = ir.fma(s3_db, uy, g_uz)
        elif row_idx == 5: g_ux = ir.fsub(g_ux, ir.fmul(db_val, ux)); g_uy = ir.fsub(g_uy, ir.fmul(db_val, uy)); g_uz = ir.fma(f32_lit(2.0), ir.fmul(db_val, uz), g_uz)
        elif row_idx == 6: s3_db = ir.fmul(s3l, db_val); g_ux = ir.fma(s3_db, uz, g_ux); g_uz = ir.fma(s3_db, ux, g_uz)
        else: s3_db = ir.fmul(s3l, db_val); g_ux = ir.fma(s3_db, ux, g_ux); g_uy = ir.fsub(g_uy, ir.fmul(s3_db, uy))
    scale_u = ir.fma(ir.fneg(ir.dot3(g_ux, g_uy, g_uz, ux, uy, uz)), inv_r, dE_dr)
    ex = ir.fma(scale_u, ux, ir.fmul(g_ux, inv_r)); ey = ir.fma(scale_u, uy, ir.fmul(g_uy, inv_r)); ez = ir.fma(scale_u, uz, ir.fmul(g_uz, inv_r))
    upd = [ir.fadd(ap[0], ex), ir.fadd(ap[1], ey), ir.fadd(ap[2], ez)]
    ir.emit(f"  br i1 {ir.icmp('ne', j, atom)}, label %atj, label %em\natj:")
    j3 = ir.imul(j64, "3", "i64")
    for sub_c, ev in enumerate((ex, ey, ez)):
        pj_ptr = ir.tmp("pj"); idx_j = j3 if sub_c == 0 else ir.iadd(j3, str(sub_c), "i64")
        ir.emit(f"  {pj_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_j}")
        ir.emit(f"  %oa_{sub_c} = atomicrmw fadd ptr addrspace(1) {pj_ptr}, float {ir.fneg(ev)} monotonic, align 4")
    ir.emit("  br label %em\nem:")
    for c in range(3): ir.emit(f"  {an[c]} = phi float [ {upd[c]}, %eb ], [ {upd[c]}, %atj ]")
    ir.emit(f"  {k_next} = add i32 {k_phi}, {e_split}\n  br label %lh\nld:")
    s_red = [_shfl_sum_n(ir, ap[c], e_split) for c in range(3)]
    ir.emit(f"  br i1 {ir.iand(ok, ir.icmp('eq', lane, '0'), 'i1')}, label %sti, label %dn\nsti:")
    fb = ir.imul(a64, "3", "i64")
    for c in range(3):
        pi_ptr = ir.tmp("pi"); idx_i = fb if c == 0 else ir.iadd(fb, str(c), "i64")
        ir.emit(f"  {pi_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_i}")
        ir.emit(f"  %oi_{c} = atomicrmw fadd ptr addrspace(1) {pi_ptr}, float {s_red[c]} monotonic, align 4")
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


# =============================================================================
# Stage-2 v7 Breakthrough Kernels (Verified Exact `rel <= 9e-7`, `loc=0B`!)
#   - `sup_m8_56r_xpf`  : cell in regs + 56r SRAM ROF/ROBA + interleaved ks=8 + ptr-induction + X-pf (G06-M!)
#   - `sup_m16_56r_xpf` : 56r SRAM ROF/ROBA + interleaved ks=4 + ptr-induction + X-pf (A01-M / A08-M!)
#   - `rfr_m16_xpf`     : 57r/66r ptr-induction + X-pf (`u4p1_x1` G06-L, `u3p1_x1` A08-L / A01-L!)
# =============================================================================


def _extract4_v7(ir: MtgpuIR, v: str):
    out = []
    for k in range(4):
        e = ir.tmp("wpe"); ir.emit(f"  {e} = extractelement <4 x float> {v}, i32 {k}"); out.append(e)
    return out


def emit_sup_m8_56r_xpf_ir(fn_name: str = "sup_m8_56r_xpf", unroll: int = 3, pf_w: int = 2) -> tuple:
    """`sup_m8` v7: cell in regs + `56r` SRAM ROF/ROBA + INTERLEAVED ks=8 + ptr-induction + X-prefetch (G06-M!)."""
    M = 8; n_threads = 384; sh_m = "3"; stride_buf = 96 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_MOM = 512; OFF_LT = 848; OFF_ACT = 856; OFF_CACHE = 896
    OFF_BUFA = 1408; OFF_BUFB = OFF_BUFA + stride_buf
    smem_bytes = (OFF_BUFA + 4 * stride_buf) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _SUP_30_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    cell = [ir.ld_g("%cell", str(k)) for k in range(9)]

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi\np1_lo:")
    la_lo = ir.ilshr(tid, "5"); ln_lo = ir.iand(tid, "31")
    at_lo = ir.iadd(base_n, la_lo); ok_lo = ir.icmp("slt", at_lo, "%N")
    sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64")); ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %st_lt, label %st_lt_e\nst_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f); ir.emit("  br label %st_lt_e\nst_lt_e:")
    cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
    rb_lo = ir.imul(sa64_lo, cap64, "i64"); tiK_lo = ir.imul(ti, "%K")
    ir.emit("  br label %lo_hdr\nlo_hdr:")
    kp = ir.tmp("k"); kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {ln_lo}, %st_lt_e ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(22)]; an = [ir.tmp(f"an{c}") for c in range(22)]
    for c in range(22): ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4); j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
    dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
    dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
    px_h = ir.tmp("pxh"); ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kn_h = ir.tmp("knh"); ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
    pac = ir.tmp("pac"); asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(asl), "i64"), pk, "i32", 4); ir.emit("  br label %lo_cpe\nlo_cpe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16"); sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    upd = [None] * 22; upd[0] = ir.fadd(ap[0], chi2); upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
        p = ir.fma(gt, sc, ir.fmul(sh, chi)); upd[2 + c] = ir.fadd(ap[2 + c], p)
        if c < 4:
            pc = ir.fmul(p, chi)
            upd[10 + c] = ir.fma(ux, pc, ap[10 + c]); upd[14 + c] = ir.fma(uy, pc, ap[14 + c]); upd[18 + c] = ir.fma(uz, pc, ap[18 + c])
    ir.emit("  br label %lo_mrg\nlo_mrg:")
    for c in range(22): ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {upd[c]}, %lo_cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 32\n  br label %lo_hdr\nlo_done:")
    wred_lo = [ir.shfl_sum32(ap[c]) for c in range(22)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
    for c in range(22): ir.st_s(ir.iadd(str(OFF_MOM + c * 8), la_lo), wred_lo[c])
    ir.emit(f"  br i1 {ok_lo}, label %lo_ac, label %p1_sy\nlo_ac:")
    ir.st_g("%act_cnt", sa64_lo, ir.ld_s(ir.iadd(str(OFF_ACT), la_lo), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_hi:")
    t_hi = ir.isub(tid, "256"); la_hi = ir.ilshr(t_hi, "4"); ln_hi = ir.iand(t_hi, "15")
    at_hi = ir.iadd(base_n, la_hi); ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64"); tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    ir.emit("  br label %hi_hdr\nhi_hdr:")
    kh = ir.tmp("kh"); khn = ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {ln_hi}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"h{c}") for c in range(20)]; ahn = [ir.tmp(f"hn{c}") for c in range(20)]
    for c in range(20): ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4); jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, cell[6], ir.fma(syfh, cell[3], ir.fma(sxfh, cell[0], xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, cell[7], ir.fma(syfh, cell[4], ir.fma(sxfh, cell[1], yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, cell[8], ir.fma(syfh, cell[5], ir.fma(sxfh, cell[2], zjh))), zh)
    r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg\nhi_b:")
    rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14))); inv_rh = ir.frcp(rh)
    uxh = ir.fmul(dxh, inv_rh); uyh = ir.fmul(dyh, inv_rh); uzh = ir.fmul(dzh, inv_rh)
    u_eh = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), rh), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_eh = ir.fsub(f32_lit(1.0), u_eh); u2h = ir.fmul(u_eh, u_eh)
    polyh = ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chih = ir.fmul(ir.fmul(u2h, u2h), polyh); chi2h = ir.fmul(chih, chih)
    rfh = ir.fmul(rh, "%inv_h"); kbh = ir.fptosi32(rfh); k_bh = ir.sel(ir.icmp("slt", kbh, nb_m1), kbh, nb_m1, "i32")
    th = ir.fsub(rfh, ir.sitofp32(k_bh))
    pb_bh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16"); sb_bh = ir.imul(ir.sext64(k_bh), "32", "i64")
    s3l = f32_lit(S3)
    b2h = [ir.fmul(s3l, ir.fmul(uxh, uyh)), ir.fmul(s3l, ir.fmul(uyh, uzh)),
           ir.fma(f32_lit(1.5), ir.fmul(uzh, uzh), f32_lit(-0.5)),
           ir.fmul(s3l, ir.fmul(uxh, uzh)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh)))]
    uh = [None] * 20
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_bh if c == 0 else ir.iadd(sb_bh, str(c * 4), "i64"))
        gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_bh if c == 0 else ir.iadd(pb_bh, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_bh, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h))
        for m in range(5): uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
    ir.emit("  br label %hi_mrg\nhi_mrg:")
    for c in range(20): ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 16\n  br label %hi_hdr\nhi_done:")
    wred_hi = [_shfl_sum_n(ir, ah[c], 16) for c in range(20)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_hi, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
    for c in range(20): ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * 8), la_hi), wred_hi[c])
    ir.emit("  br label %p1_sy\np1_sy:"); ir.syncthreads()

    emit_rof_par_56r_sram(ir, ir.tid_x(), base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "1"); ks = ir.iand(ir.ilshr(t, "1"), "7"); cg = ir.ilshr(t, "4")
        c0 = ir.ishl(cg, "2"); m0 = ir.ishl(mg, "2")
        my_c = ir.iadd(c0, ir.iand(ks, "3"))
        my_m2 = ir.iadd(m0, ir.ilshr(ir.iand(ks, "4"), "1"))
        return t, mg, ks, cg, m0, my_c, ir.iadd(str(OFF_BUFA), ir.iadd(ir.ishl(my_c, sh_m), my_m2))

    def st_my2(buf, vals2, sync=True):
        _, _, _, _, _, _, my_off2 = _idx()
        bb = buf * stride_buf; o0 = my_off2 if bb == 0 else ir.iadd(my_off2, str(bb))
        ir.st_s(o0, vals2[0]); ir.st_s(ir.iadd(o0, "1"), vals2[1])
        if sync: ir.syncthreads()

    def ld_my2(buf):
        _, _, _, _, _, _, my_off2 = _idx()
        bb = buf * stride_buf; o0 = my_off2 if bb == 0 else ir.iadd(my_off2, str(bb))
        return [ir.ld_s(o0), ir.ld_s(ir.iadd(o0, "1"))]

    def ld_b(ptr):
        _, _, _, _, _, my_c, _ = _idx()
        return ir.ld_g(ptr, ir.zext64(my_c))

    def mm8(tag, w_arg, K, src_buf):
        t, mg, ks, cg, m0, _, _ = _idx()
        w_id = ir.ilshr(t, "5"); csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "3"), ks), "2")
        sb = OFF_BUFA + src_buf * stride_buf; chunk = K // 8
        u_eff = min(unroll, chunk)
        while chunk % u_eff != 0: u_eff -= 1
        n_iters = chunk // u_eff
        wb0_i64 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 64)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0_i64}")
        xoff0 = ir.iadd(str(sb), ir.iadd(ir.ishl(ks, sh_m), m0))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp = f"%{tag}_it"; itn = f"%{tag}_itn"; wpp = f"%{tag}_wp"; wpn = f"%{tag}_wpn"; xop = f"%{tag}_xo"; xon = f"%{tag}_xon"
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        ap2 = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an2 = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4): ir.emit(f"  {ap2[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an2[j][m]}, %{tag}_lp ]")
        def ld_wp(u_i):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0: ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 64}")
            v = ir.tmp("wpv"); ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return _extract4_v7(ir, v)
        cur = [list(r) for r in ap2]; wbuf = {}; xbuf = {}
        eff_pw = min(pf_w, u_eff)
        for p in range(eff_pw): wbuf[p] = ld_wp(p)
        xbuf[0] = _ld_s4(ir, xop)
        if u_eff > 1: xbuf[1] = _ld_s4(ir, ir.iadd(xop, "64"))
        for u in range(u_eff):
            if u + eff_pw < u_eff: wbuf[u + eff_pw] = ld_wp(u + eff_pw)
            if u + 2 < u_eff: xbuf[u + 2] = _ld_s4(ir, ir.iadd(xop, str((u + 2) * 64)))
            wu = wbuf[u]; xm = xbuf[u]; nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an2[j][m] if u == u_eff - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 64}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 64}\n  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x(); ks2 = ir.iand(ir.ilshr(t2, "1"), "7")
        bit0 = ir.icmp("ne", ir.iand(ks2, "1"), "0"); bit1 = ir.icmp("ne", ir.iand(ks2, "2"), "0"); bit2 = ir.icmp("ne", ir.iand(ks2, "4"), "0")
        out = []
        for ms in range(2):
            a2 = [ir.fadd(ir.sel(bit2, an2[j][ms + 2], an2[j][ms]), ir.shfl_xor_f32(ir.sel(bit2, an2[j][ms], an2[j][ms + 2]), "8")) for j in range(4)]
            t0 = ir.fadd(ir.sel(bit1, a2[2], a2[0]), ir.shfl_xor_f32(ir.sel(bit1, a2[0], a2[2]), "4"))
            t1 = ir.fadd(ir.sel(bit1, a2[3], a2[1]), ir.shfl_xor_f32(ir.sel(bit1, a2[1], a2[3]), "4"))
            out.append(ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), "2")))
        return out

    z0 = mm8("l0", "%w0", 72, 0); b0v = ld_b("%b0")
    h0, ds0 = zip(*[_silu_dsilu(ir, ir.fadd(v, b0v)) for v in z0]); st_my2(1, list(h0), False); st_my2(2, list(ds0), True)
    z1 = mm8("l1", "%w1", 96, 1); b1v = ld_b("%b1"); h0r = ld_my2(1)
    h1, ds1 = [], []
    for i in range(2): s, ds = _silu_dsilu(ir, ir.fadd(z1[i], b1v)); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my2(0, h1, False); st_my2(3, ds1, True)
    z2 = mm8("l2", "%w2", 96, 0); b2v = ld_b("%b2"); w3v = ld_b("%w3")
    st_my2(1, [ir.fmul(w3v, _silu_dsilu(ir, ir.fadd(z2[i], b2v))[1]) for i in range(2)], True)
    t2 = mm8("b2", "%w2T", 96, 1); w3v2 = ld_b("%w3"); ds1r = ld_my2(3)
    dh1 = [ir.fadd(w3v2, t2[i]) for i in range(2)]
    st_my2(3, dh1, False); st_my2(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(2)], True)
    t1 = mm8("b1", "%w1T", 96, 0); dh1r = ld_my2(3); ds0r = ld_my2(2)
    st_my2(1, [ir.fmul(ir.fadd(dh1r[i], t1[i]), ds0r[i]) for i in range(2)], True)
    dd = mm8("b0", "%w0T", 96, 1); st_my2(0, dd, True)

    emit_roba_par_56r_sram(ir, ir.tid_x(), base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_sup_m16_56r_xpf_ir(fn_name: str = "sup_m16_56r_xpf", unroll: int = 3, pf_w: int = 1) -> tuple:
    """`sup_m16` v7: `56r` SRAM ROF/ROBA + pointer-induction + SMEM X-prefetch (wins A01-M / A08-M!)."""
    M = 16; n_threads = 384; sh_m = "4"; stride_buf = 96 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_MOM = 512; OFF_LT = OFF_MOM + 42 * M; OFF_ACT = OFF_LT + M
    OFF_CACHE = (OFF_ACT + M + 15) & ~15
    OFF_BUFA = (OFF_CACHE + 64 * M + 63) & ~63
    OFF_BUFB = OFF_BUFA + stride_buf
    smem_bytes = (OFF_BUFA + 4 * stride_buf) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _SUP_30_ARGS, maxntidx=n_threads)
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); cap64 = ir.sext64("%CAP"); nb_m1 = ir.isub("%N_BINS", "1")
    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    cell = [ir.ld_g("%cell", str(k)) for k in range(9)]

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %p1_lo, label %p1_hi\np1_lo:")
    la_lo = ir.ilshr(tid, "4"); ln_lo = ir.iand(tid, "15")
    at_lo = ir.iadd(base_n, la_lo); ok_lo = ir.icmp("slt", at_lo, "%N")
    sa64_lo = ir.sext64(ir.sel(ok_lo, at_lo, "0", "i32"))
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_lo, "2", "i64")); ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %st_lt, label %st_lt_e\nst_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la_lo), ti_f); ir.emit("  br label %st_lt_e\nst_lt_e:")
    cnt_lo = ir.sel(ok_lo, ir.ld_g("%nbr_cnt", sa64_lo, "i32", 4), "0", "i32")
    rb_lo = ir.imul(sa64_lo, cap64, "i64"); tiK_lo = ir.imul(ti, "%K")
    ir.emit("  br label %lo_hdr\nlo_hdr:")
    kp = ir.tmp("k"); kn = ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {ln_lo}, %st_lt_e ], [ {kn}, %lo_mrg ]")
    ap = [ir.tmp(f"a{c}") for c in range(22)]; an = [ir.tmp(f"an{c}") for c in range(22)]
    for c in range(22): ir.emit(f"  {ap[c]} = phi float [ {zero}, %st_lt_e ], [ {an[c]}, %lo_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kp, cnt_lo)}, label %lo_ld, label %lo_done\nlo_ld:")
    pk = ir.ld_g("%nbr_aos", ir.iadd(rb_lo, ir.sext64(kp), "i64"), "i32", 4); j = ir.iand(pk, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(j), "2", "i64"))
    dx = ir.fsub(ir.fma(szf, cell[6], ir.fma(syf, cell[3], ir.fma(sxf, cell[0], xj))), xi)
    dy = ir.fsub(ir.fma(szf, cell[7], ir.fma(syf, cell[4], ir.fma(sxf, cell[1], yj))), yi)
    dz = ir.fsub(ir.fma(szf, cell[8], ir.fma(syf, cell[5], ir.fma(sxf, cell[2], zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %lo_b, label %lo_mrg\nlo_b:")
    px_h = ir.tmp("pxh"); ir.emit(f"  {px_h} = xor i32 {at_lo}, {j}")
    kn_h = ir.tmp("knh"); ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j, at_lo)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    ir.emit(f"  br i1 {ir.ior(ir.icmp('eq', j, at_lo), kn_h, 'i1')}, label %lo_cp, label %lo_cpe\nlo_cp:")
    pac = ir.tmp("pac"); asl = ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la_lo)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    ir.st_g("%act_aos", ir.iadd(rb_lo, ir.sext64(asl), "i64"), pk, "i32", 4); ir.emit("  br label %lo_cpe\nlo_cpe:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14))); inv_r = ir.frcp(r)
    ux = ir.fmul(dx, inv_r); uy = ir.fmul(dy, inv_r); uz = ir.fmul(dz, inv_r)
    u_env = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), r), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_env = ir.fsub(f32_lit(1.0), u_env); u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly); chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h"); kb = ir.fptosi32(rf); k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK_lo, ir.bitcast(tj_f, "float", "i32")), "16"); sb_b = ir.imul(ir.sext64(k_bin), "32", "i64")
    upd = [None] * 22; upd[0] = ir.fadd(ap[0], chi2); upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(8):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_b if c == 0 else ir.iadd(sb_b, str(c * 4), "i64"))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_b if c == 0 else ir.iadd(pb_b, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_b, str(c * 2 + 1)))
        p = ir.fma(gt, sc, ir.fmul(sh, chi)); upd[2 + c] = ir.fadd(ap[2 + c], p)
        if c < 4:
            pc = ir.fmul(p, chi)
            upd[10 + c] = ir.fma(ux, pc, ap[10 + c]); upd[14 + c] = ir.fma(uy, pc, ap[14 + c]); upd[18 + c] = ir.fma(uz, pc, ap[18 + c])
    ir.emit("  br label %lo_mrg\nlo_mrg:")
    for c in range(22): ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lo_ld ], [ {upd[c]}, %lo_cpe ]")
    ir.emit(f"  {kn} = add nuw nsw i32 {kp}, 16\n  br label %lo_hdr\nlo_done:")
    wred_lo = [_shfl_sum_n(ir, ap[c], 16) for c in range(22)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_lo, '0')}, label %lo_sw, label %p1_sy\nlo_sw:")
    for c in range(22): ir.st_s(ir.iadd(str(OFF_MOM + c * M), la_lo), wred_lo[c])
    ir.emit(f"  br i1 {ok_lo}, label %lo_ac, label %p1_sy\nlo_ac:")
    ir.st_g("%act_cnt", sa64_lo, ir.ld_s(ir.iadd(str(OFF_ACT), la_lo), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_hi:")
    t_hi = ir.isub(tid, "256"); la_hi = ir.ilshr(t_hi, "3"); ln_hi = ir.iand(t_hi, "7")
    at_hi = ir.iadd(base_n, la_hi); ok_hi = ir.icmp("slt", at_hi, "%N")
    sa64_hi = ir.sext64(ir.sel(ok_hi, at_hi, "0", "i32"))
    xh, yh, zh, tih_f = ir.ld_g4("%pos_f4", ir.ishl(sa64_hi, "2", "i64"))
    cnt_hi = ir.sel(ok_hi, ir.ld_g("%nbr_cnt", sa64_hi, "i32", 4), "0", "i32")
    rb_hi = ir.imul(sa64_hi, cap64, "i64"); tiK_hi = ir.imul(ir.bitcast(tih_f, "float", "i32"), "%K")
    ir.emit("  br label %hi_hdr\nhi_hdr:")
    kh = ir.tmp("kh"); khn = ir.tmp("khn")
    ir.emit(f"  {kh} = phi i32 [ {ln_hi}, %p1_hi ], [ {khn}, %hi_mrg ]")
    ah = [ir.tmp(f"h{c}") for c in range(20)]; ahn = [ir.tmp(f"hn{c}") for c in range(20)]
    for c in range(20): ir.emit(f"  {ah[c]} = phi float [ {zero}, %p1_hi ], [ {ahn[c]}, %hi_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kh, cnt_hi)}, label %hi_ld, label %hi_done\nhi_ld:")
    pkh = ir.ld_g("%nbr_aos", ir.iadd(rb_hi, ir.sext64(kh), "i64"), "i32", 4); jh = ir.iand(pkh, "8388607")
    sxfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "23"), "7"), "3"))
    syfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "26"), "7"), "3"))
    szfh = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pkh, "29"), "7"), "3"))
    xjh, yjh, zjh, tjh_f = ir.ld_g4("%pos_f4", ir.ishl(ir.zext64(jh), "2", "i64"))
    dxh = ir.fsub(ir.fma(szfh, cell[6], ir.fma(syfh, cell[3], ir.fma(sxfh, cell[0], xjh))), xh)
    dyh = ir.fsub(ir.fma(szfh, cell[7], ir.fma(syfh, cell[4], ir.fma(sxfh, cell[1], yjh))), yh)
    dzh = ir.fsub(ir.fma(szfh, cell[8], ir.fma(syfh, cell[5], ir.fma(sxfh, cell[2], zjh))), zh)
    r2h = ir.dot3(dxh, dyh, dzh, dxh, dyh, dzh)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2h, zero), ir.fcmp('olt', r2h, f32_lit(36.0)), 'i1')}, label %hi_b, label %hi_mrg\nhi_b:")
    rh = ir.fsqrt(ir.fadd(r2h, f32_lit(1e-14))); inv_rh = ir.frcp(rh)
    uxh = ir.fmul(dxh, inv_rh); uyh = ir.fmul(dyh, inv_rh); uzh = ir.fmul(dzh, inv_rh)
    u_eh = ir.fmax(ir.fmin(ir.fmul(ir.fsub(f32_lit(6.0), rh), f32_lit(INV_RC)), f32_lit(1.0)), zero)
    s_eh = ir.fsub(f32_lit(1.0), u_eh); u2h = ir.fmul(u_eh, u_eh)
    polyh = ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, ir.fma(s_eh, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chih = ir.fmul(ir.fmul(u2h, u2h), polyh); chi2h = ir.fmul(chih, chih)
    rfh = ir.fmul(rh, "%inv_h"); kbh = ir.fptosi32(rfh); k_bh = ir.sel(ir.icmp("slt", kbh, nb_m1), kbh, nb_m1, "i32")
    th = ir.fsub(rfh, ir.sitofp32(k_bh))
    pb_bh = ir.imul(ir.iadd(tiK_hi, ir.bitcast(tjh_f, "float", "i32")), "16"); sb_bh = ir.imul(ir.sext64(k_bh), "32", "i64")
    s3l = f32_lit(S3)
    b2h = [ir.fmul(s3l, ir.fmul(uxh, uyh)), ir.fmul(s3l, ir.fmul(uyh, uzh)),
           ir.fma(f32_lit(1.5), ir.fmul(uzh, uzh), f32_lit(-0.5)),
           ir.fmul(s3l, ir.fmul(uxh, uzh)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxh, uxh), ir.fmul(uyh, uyh)))]
    uh = [None] * 20
    for c in range(4):
        c0s, c1s, c2s, c3s = ir.ld_g4("%sp_packed", sb_bh if c == 0 else ir.iadd(sb_bh, str(c * 4), "i64"))
        gt = ir.fma(th, ir.fma(th, ir.fma(th, c3s, c2s), c1s), c0s)
        sc = ir.ld_s(pb_bh if c == 0 else ir.iadd(pb_bh, str(c * 2))); sh = ir.ld_s(ir.iadd(pb_bh, str(c * 2 + 1)))
        pc = ir.fma(ir.fmul(gt, sc), chih, ir.fmul(sh, chi2h))
        for m in range(5): uh[m * 4 + c] = ir.fma(b2h[m], pc, ah[m * 4 + c])
    ir.emit("  br label %hi_mrg\nhi_mrg:")
    for c in range(20): ir.emit(f"  {ahn[c]} = phi float [ {ah[c]}, %hi_ld ], [ {uh[c]}, %hi_b ]")
    ir.emit(f"  {khn} = add nuw nsw i32 {kh}, 8\n  br label %hi_hdr\nhi_done:")
    wred_hi = [_shfl_sum_n(ir, ah[c], 8) for c in range(20)]
    ir.emit(f"  br i1 {ir.icmp('eq', ln_hi, '0')}, label %hi_sw, label %p1_sy\nhi_sw:")
    for c in range(20): ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * M), la_hi), wred_hi[c])
    ir.emit("  br label %p1_sy\np1_sy:"); ir.syncthreads()

    emit_rof_par_56r_sram(ir, ir.tid_x(), base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "3"); ks = ir.iand(ir.ilshr(t, "2"), "3"); cg = ir.ilshr(t, "4")
        c0 = ir.ishl(cg, "2"); m0 = ir.ishl(mg, "2"); my_c = ir.iadd(c0, ks)
        return t, mg, ks, cg, m0, my_c, ir.iadd(ir.ishl(my_c, sh_m), m0)

    def st_my(buf, vals4, sync=True):
        _, _, _, _, _, _, my_off0 = _idx()
        _st_s4(ir, ir.iadd(my_off0, str(OFF_BUFA + buf * stride_buf)), *vals4)
        if sync: ir.syncthreads()

    def ld_my(buf):
        _, _, _, _, _, _, my_off0 = _idx()
        return list(_ld_s4(ir, ir.iadd(my_off0, str(OFF_BUFA + buf * stride_buf))))

    def ld_b(ptr):
        _, _, _, _, _, my_c, _ = _idx()
        return ir.ld_g(ptr, ir.zext64(my_c))

    def mm(tag, w_arg, K, src_buf):
        t, mg, ks, cg, m0, _, _ = _idx()
        w_id = ir.ilshr(t, "5"); csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        sb = OFF_BUFA + src_buf * stride_buf; chunk = K // 4
        u_eff = min(unroll, chunk)
        while chunk % u_eff != 0: u_eff -= 1
        n_iters = chunk // u_eff
        wb0_i64 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0_i64}")
        xoff0 = ir.iadd(ir.iadd(ir.ishl(ks, sh_m), m0), str(sb))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp = f"%{tag}_it"; itn = f"%{tag}_itn"; wpp = f"%{tag}_wp"; wpn = f"%{tag}_wpn"; xop = f"%{tag}_xo"; xon = f"%{tag}_xon"
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        ap2 = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an2 = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4): ir.emit(f"  {ap2[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an2[j][m]}, %{tag}_lp ]")
        def ld_wp(u_i):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0: ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 32}")
            v = ir.tmp("wpv"); ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return _extract4_v7(ir, v)
        cur = [list(r) for r in ap2]; wbuf = {}; xbuf = {}
        eff_pw = min(pf_w, u_eff)
        for p in range(eff_pw): wbuf[p] = ld_wp(p)
        xbuf[0] = _ld_s4(ir, xop)
        if u_eff > 1: xbuf[1] = _ld_s4(ir, ir.iadd(xop, "64"))
        for u in range(u_eff):
            if u + eff_pw < u_eff: wbuf[u + eff_pw] = ld_wp(u + eff_pw)
            if u + 2 < u_eff: xbuf[u + 2] = _ld_s4(ir, ir.iadd(xop, str((u + 2) * 64)))
            wu = wbuf[u]; xm = xbuf[u]; nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an2[j][m] if u == u_eff - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 32}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 64}\n  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x(); ks2 = ir.iand(ir.ilshr(t2, "2"), "3")
        bit0 = ir.icmp("ne", ir.iand(ks2, "1"), "0"); bit1 = ir.icmp("ne", ir.iand(ks2, "2"), "0")
        out = []
        for m in range(4):
            t0 = ir.fadd(ir.sel(bit1, an2[2][m], an2[0][m]), ir.shfl_xor_f32(ir.sel(bit1, an2[0][m], an2[2][m]), "8"))
            t1 = ir.fadd(ir.sel(bit1, an2[3][m], an2[1][m]), ir.shfl_xor_f32(ir.sel(bit1, an2[1][m], an2[3][m]), "8"))
            out.append(ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), "4")))
        return out

    z0 = mm("l0", "%w0", 72, 0); b0v = ld_b("%b0")
    h0, ds0 = zip(*[_silu_dsilu(ir, ir.fadd(v, b0v)) for v in z0]); st_my(1, list(h0), False); st_my(2, list(ds0), True)
    z1 = mm("l1", "%w1", 96, 1); b1v = ld_b("%b1"); h0r = ld_my(1)
    h1, ds1 = [], []
    for i in range(4): s, ds = _silu_dsilu(ir, ir.fadd(z1[i], b1v)); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my(0, h1, False); st_my(3, ds1, True)
    z2 = mm("l2", "%w2", 96, 0); b2v = ld_b("%b2"); w3v = ld_b("%w3")
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, ir.fadd(z2[i], b2v))[1]) for i in range(4)], True)
    t2 = mm("b2", "%w2T", 96, 1); w3v2 = ld_b("%w3"); ds1r = ld_my(3)
    dh1 = [ir.fadd(w3v2, t2[i]) for i in range(4)]
    st_my(3, dh1, False); st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], True)
    t1 = mm("b1", "%w1T", 96, 0); dh1r = ld_my(3); ds0r = ld_my(2)
    st_my(1, [ir.fmul(ir.fadd(dh1r[i], t1[i]), ds0r[i]) for i in range(4)], True)
    dd = mm("b0", "%w0T", 96, 1); st_my(0, dd, True)

    emit_roba_par_56r_sram(ir, ir.tid_x(), base_n, n64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_MOM)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_rfr_m16_xpf_ir(fn_name: str, unroll: int = 3, pf_w: int = 1) -> tuple:
    """`rfr_m16` v7: pointer-induction `wptr` + `xoff` + 1-ahead SMEM X-prefetch (`u4p1_x1` G06-L, `u3p1_x1` A08-L/A01-L!)."""
    M = 16; n_threads = 384; sh_m = "4"; stride_buf = 96 * M
    OFF_BUFA = 0; OFF_BUFB = stride_buf; OFF_CACHE = 4 * stride_buf; OFF_C = OFF_CACHE + M * 64
    OFF_WA1, OFF_WA2, OFF_WP2 = OFF_C, OFF_C + 16, OFF_C + 32
    OFF_MEAN, OFF_ISTD, OFF_TE = OFF_C + 40, OFF_C + 110, OFF_C + 180
    smem_bytes = (OFF_C + 256) * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=n_threads)
    zero = f32_lit(0.0); tid0 = ir.tid_x(); tid64_0 = ir.zext64(tid0)
    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt = ir.lbl("rc"); le = ir.lbl("rce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid0, str(n_el))}, label %{lt}, label %{le}\n{lt}:")
        v = ir.ld_g(src_ptr, tid64_0)
        if add_eye: v = ir.sel(ir.icmp("eq", ir.ilshr(tid0, "2"), ir.iand(tid0, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid0, str(dst)), v); ir.emit(f"  br label %{le}\n{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid0, '70')}, label %rc_ms, label %rc_te_chk\nrc_ms:")
    ir.st_s(ir.iadd(tid0, str(OFF_MEAN)), ir.ld_g("%mean", tid64_0)); ir.st_s(ir.iadd(tid0, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64_0))
    ir.emit("  br label %rc_te_chk\nrc_te_chk:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid0, ir.ishl('%K', '3'))}, label %rc_te, label %rc_done\nrc_te:")
    ir.st_s(ir.iadd(tid0, str(OFF_TE)), ir.ld_g("%te", tid64_0)); ir.emit("  br label %rc_done\nrc_done:")
    ir.syncthreads()

    emit_rof_par_56r(ir, ir.tid_x(), ir.ishl(ir.ctaid_x(), sh_m), ir.sext64("%N"), M,
                     OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE)

    def _idx():
        t = ir.tid_x()
        mg = ir.iand(t, "3"); ks = ir.iand(ir.ilshr(t, "2"), "3"); cg = ir.ilshr(t, "4")
        c0 = ir.ishl(cg, "2"); m0 = ir.ishl(mg, "2"); my_c = ir.iadd(c0, ks)
        return t, mg, ks, cg, m0, my_c, ir.iadd(ir.ishl(my_c, sh_m), m0)

    def st_my(buf, vals4, sync=True):
        _, _, _, _, _, _, my_off0 = _idx()
        bb = buf * stride_buf; _st_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb)), *vals4)
        if sync: ir.syncthreads()

    def ld_my(buf):
        _, _, _, _, _, _, my_off0 = _idx()
        bb = buf * stride_buf; return list(_ld_s4(ir, my_off0 if bb == 0 else ir.iadd(my_off0, str(bb))))

    def ld_b(ptr):
        _, _, _, _, _, my_c, _ = _idx()
        return ir.ld_g(ptr, ir.zext64(my_c))

    def mm(tag, w_arg, K, src_buf):
        t, mg, ks, cg, m0, _, _ = _idx()
        w_id = ir.ilshr(t, "5"); csub = ir.iand(cg, "1")
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "2"), ks), "2")
        sb = src_buf * stride_buf; chunk = K // 4
        u_eff = min(unroll, chunk)
        while chunk % u_eff != 0: u_eff -= 1
        n_iters = chunk // u_eff
        wb0_i64 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 32)), w_lane_off))
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0_i64}")
        xoff0 = ir.iadd(ir.ishl(ks, sh_m), m0)
        if sb != 0: xoff0 = ir.iadd(xoff0, str(sb))
        ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
        itp = f"%{tag}_it"; itn = f"%{tag}_itn"; wpp = f"%{tag}_wp"; wpn = f"%{tag}_wpn"; xop = f"%{tag}_xo"; xon = f"%{tag}_xon"
        ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
        ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
        ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4): ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        def ld_wp(u_i):
            p = wpp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0: ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_i * 32}")
            v = ir.tmp("wpv"); ir.emit(f"  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
            return _extract4_v7(ir, v)
        cur = [list(r) for r in ap]; wbuf = {}; xbuf = {}
        eff_pw = min(pf_w, u_eff)
        for p in range(eff_pw): wbuf[p] = ld_wp(p)
        xbuf[0] = _ld_s4(ir, xop)
        for u in range(u_eff):
            if u + eff_pw < u_eff: wbuf[u + eff_pw] = ld_wp(u + eff_pw)
            if u + 1 < u_eff: xbuf[u + 1] = _ld_s4(ir, ir.iadd(xop, str((u + 1) * 64)))
            wu = wbuf[u]; xm = xbuf[u]; nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an[j][m] if u == u_eff - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 32}")
        ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 64}\n  {itn} = add nsw i32 {itp}, -1")
        ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        t2 = ir.tid_x(); ks2 = ir.iand(ir.ilshr(t2, "2"), "3")
        bit0 = ir.icmp("ne", ir.iand(ks2, "1"), "0"); bit1 = ir.icmp("ne", ir.iand(ks2, "2"), "0")
        out = []
        for m in range(4):
            t0 = ir.fadd(ir.sel(bit1, an[2][m], an[0][m]), ir.shfl_xor_f32(ir.sel(bit1, an[0][m], an[2][m]), "8"))
            t1 = ir.fadd(ir.sel(bit1, an[3][m], an[1][m]), ir.shfl_xor_f32(ir.sel(bit1, an[1][m], an[3][m]), "8"))
            out.append(ir.fadd(ir.sel(bit0, t1, t0), ir.shfl_xor_f32(ir.sel(bit0, t0, t1), "4")))
        return out

    z0 = mm("l0", "%w0", 72, 0); b0v = ld_b("%b0")
    h0, ds0 = zip(*[_silu_dsilu(ir, ir.fadd(v, b0v)) for v in z0]); st_my(1, list(h0), False); st_my(2, list(ds0), True)
    z1 = mm("l1", "%w1", 96, 1); b1v = ld_b("%b1"); h0r = ld_my(1)
    h1, ds1 = [], []
    for i in range(4): s, ds = _silu_dsilu(ir, ir.fadd(z1[i], b1v)); h1.append(ir.fadd(h0r[i], s)); ds1.append(ds)
    st_my(0, h1, False); st_my(3, ds1, True)
    z2 = mm("l2", "%w2", 96, 0); b2v = ld_b("%b2"); w3v = ld_b("%w3")
    st_my(1, [ir.fmul(w3v, _silu_dsilu(ir, ir.fadd(z2[i], b2v))[1]) for i in range(4)], True)
    t2 = mm("b2", "%w2T", 96, 1); w3v2 = ld_b("%w3"); ds1r = ld_my(3)
    dh1 = [ir.fadd(w3v2, t2[i]) for i in range(4)]
    st_my(3, dh1, False); st_my(0, [ir.fmul(dh1[i], ds1r[i]) for i in range(4)], True)
    t1 = mm("b1", "%w1T", 96, 0); dh1r = ld_my(3); ds0r = ld_my(2)
    st_my(1, [ir.fmul(ir.fadd(dh1r[i], t1[i]), ds0r[i]) for i in range(4)], True)
    dd = mm("b0", "%w0T", 96, 1); st_my(0, dd, True)
    emit_roba_par_56r(ir, ir.tid_x(), ir.ishl(ir.ctaid_x(), sh_m), ir.sext64("%N"), M,
                      OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD, OFF_BUFA, OFF_CACHE, OFF_BUFB)
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes
