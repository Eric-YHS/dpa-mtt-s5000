#!/usr/bin/env python3
"""Stage-1 Pass-21/23 Full-Parameter Training Native MTGPU Kernels (:v5 Ultra).

Verified exact (<= 7.3e-6 50-step Adam vs :v4/PyTorch) winners:
  - emit_tr_k2a_v8h:      128-bit <8 x half> hec_h + 3x-parallel Stage 3 (12p / 16p)
  - emit_tr_m2_p21:       52-reg 768t fwd atom + SMEM const preload + pipelined mv1 + ro_cache[80]
  - emit_tr_m2_p20:       384t ks=4 <8 x half> fwd atom (single-wave for N > 112)
  - emit_tr_k4_no_sc_par: 256t 3-way parallel xyz reduction force+v kernel (for N > 112, B == 1)
  - emit_tr_m4_p21:       768t dual atom reading ro_cache[80] + 2-stage 1-barrier Phase D
  - emit_tr_m4_p20:       384t ks=4 <8 x half> dual atom (single-wave for N > 112)
  - emit_tr_k5c_32x32:    35-block 32x32 2x2-register-tiled <4 x float> fitting grads + Adam + wT
  - emit_tr_k6_3st:       3-stage zero-s3a zero-fl_sync <8 x half> edge backward (H=4/16/20)
  - emit_tr_k7_p20:       2-block 1024t 2x-wider float2 w0/w1 Adam + next pf_fwd
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mtgpu_ir import MTGPU_DATALAYOUT, MtgpuIR, f32_lit
from emit_readout_mubin import INV_NEG_S5, INV_NEG_S5_S2, INV_S2, INV_S6, S2, S3, _b222_B_ir, _b222_T_ir
from emit_train_part1 import (
    HEC_DG, HEC_DRBF, HEC_G, HEC_RBF,
    OFF_B0, OFF_B1, OFF_B2, OFF_B3, OFF_PF_W0, OFF_PF_W1,
    OFF_TE, OFF_W0, OFF_W1, OFF_W2, OFF_W3, OFF_WA1, OFF_WA2, OFF_WP2,
    PF_OFF_A, PF_OFF_B, PF_OFF_SC, PF_OFF_SH, PF_OFF_SW, PF_OFF_T0, PF_OFF_T1,
    WTH_W0, WTH_W1, WTH_W2, WTH_W2T, WTH_W1T, WTH_W0T,
)


def _align4_s(ir: MtgpuIR, x: List[str], sb: int) -> List[str]:
    return [ir.fma(x[3], ir.ld_s_const(sb+12+j), ir.fma(x[2], ir.ld_s_const(sb+8+j), ir.fma(x[1], ir.ld_s_const(sb+4+j), ir.fmul(x[0], ir.ld_s_const(sb+j))))) for j in range(4)]


def _emit_mv_pipelined(ir: MtgpuIR, tid: str, zero: str):
    """Pipelined `ks=8` (`768t`, `<4 x half>`): issues ALL 3 global `<4 x half>` loads upfront before fpext/FMAs!"""
    warp = ir.ilshr(tid, "5"); lane = ir.iand(tid, "31")
    c_ch = ir.ilshr(tid, "3"); ks_c = ir.iand(tid, "7"); is_c96 = ir.icmp("eq", ks_c, "0")
    w_off_h = ir.iadd(ir.imul(ir.zext64(warp), "384", "i64"), ir.ishl(ir.zext64(lane), "2", "i64"), "i64")
    ks4 = ir.ishl(ks_c, "2")

    def _ld_s4(idx_i32):
        p = ir.tmp("ls4p"); v = ir.tmp("ls4v")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {idx_i32}")
        ir.emit(f"  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
        out = []
        for k in range(4):
            e = ir.tmp("ls4e"); ir.emit(f"  {e} = extractelement <4 x float> {v}, i32 {k}"); out.append(e)
        return out

    def mv1(lay_off, src_base):
        base_h = w_off_h if lay_off == 0 else ir.iadd(str(lay_off), w_off_h, "i64")
        vhs = []
        for u in range(3):
            p = ir.tmp("hp"); vh = ir.tmp("vh")
            idx_h = base_h if u == 0 else ir.iadd(base_h, str(u * 128), "i64")
            ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %wT, i64 {idx_h}")
            ir.emit(f"  {vh} = load <4 x half>, ptr addrspace(1) {p}, align 8")
            vhs.append(vh)
        acc = zero
        for u in range(3):
            vf = ir.tmp("vf"); ir.emit(f"  {vf} = fpext <4 x half> {vhs[u]} to <4 x float>")
            kb = ks4 if u == 0 else ir.iadd(str(u * 32), ks4)
            xs = _ld_s4(kb if src_base == 0 else ir.iadd(str(src_base), kb))
            for j in range(4):
                wj = ir.tmp("w"); ir.emit(f"  {wj} = extractelement <4 x float> {vf}, i32 {j}")
                acc = ir.fmul(wj, xs[j]) if (u == 0 and j == 0) else ir.fma(wj, xs[j], acc)
        s1 = ir.fadd(acc, ir.shfl_xor_f32(acc, 1)); s2 = ir.fadd(s1, ir.shfl_xor_f32(s1, 2))
        return ir.fadd(s2, ir.shfl_xor_f32(s2, 4))

    def mv2(lay_off, src_a, src_b):
        base_h = ir.iadd(str(lay_off), w_off_h, "i64")
        vhs = []
        for u in range(3):
            p = ir.tmp("hp"); vh = ir.tmp("vh")
            idx_h = base_h if u == 0 else ir.iadd(base_h, str(u * 128), "i64")
            ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %wT, i64 {idx_h}")
            ir.emit(f"  {vh} = load <4 x half>, ptr addrspace(1) {p}, align 8")
            vhs.append(vh)
        acca = zero; accb = zero
        for u in range(3):
            vf = ir.tmp("vf"); ir.emit(f"  {vf} = fpext <4 x half> {vhs[u]} to <4 x float>")
            kb = ks4 if u == 0 else ir.iadd(str(u * 32), ks4)
            xa = _ld_s4(kb if src_a == 0 else ir.iadd(str(src_a), kb)); xb = _ld_s4(ir.iadd(str(src_b), kb))
            for j in range(4):
                wj = ir.tmp("w"); ir.emit(f"  {wj} = extractelement <4 x float> {vf}, i32 {j}")
                acca = ir.fmul(wj, xa[j]) if (u == 0 and j == 0) else ir.fma(wj, xa[j], acca)
                accb = ir.fmul(wj, xb[j]) if (u == 0 and j == 0) else ir.fma(wj, xb[j], accb)
        sa1 = ir.fadd(acca, ir.shfl_xor_f32(acca, 1)); sa2 = ir.fadd(sa1, ir.shfl_xor_f32(sa1, 2))
        sb1 = ir.fadd(accb, ir.shfl_xor_f32(accb, 1)); sb2 = ir.fadd(sb1, ir.shfl_xor_f32(sb1, 2))
        return ir.fadd(sa2, ir.shfl_xor_f32(sa2, 4)), ir.fadd(sb2, ir.shfl_xor_f32(sb2, 4))

    return c_ch, ks_c, is_c96, mv1, mv2


def _emit_mv_helpers(ir: MtgpuIR, bx: int, tid: str, zero: str):
    """Emit ks=8 (<4 x half>, 768t) or ks=4 (<8 x half>, 384t) GEMV helpers on unchanged `d_wT`."""
    def _ld_s4(idx_i32):
        p = ir.tmp("ls4p"); v = ir.tmp("ls4v")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {idx_i32}")
        ir.emit(f"  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
        out = []
        for k in range(4):
            e = ir.tmp("ls4e"); ir.emit(f"  {e} = extractelement <4 x float> {v}, i32 {k}"); out.append(e)
        return out

    if bx == 768:
        warp = ir.ilshr(tid, "5"); lane = ir.iand(tid, "31")
        c_ch = ir.ilshr(tid, "3"); ks_c = ir.iand(tid, "7"); is_c96 = ir.icmp("eq", ks_c, "0")
        w_off_h = ir.iadd(ir.imul(ir.zext64(warp), "384", "i64"), ir.ishl(ir.zext64(lane), "2", "i64"), "i64")
        ks4 = ir.ishl(ks_c, "2")

        def mv1(lay_off, src_base):
            base_h = w_off_h if lay_off == 0 else ir.iadd(str(lay_off), w_off_h, "i64")
            acc = zero
            for u in range(3):
                p = ir.tmp("hp"); vh = ir.tmp("vh"); vf = ir.tmp("vf")
                idx_h = base_h if u == 0 else ir.iadd(base_h, str(u * 128), "i64")
                ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %wT, i64 {idx_h}")
                ir.emit(f"  {vh} = load <4 x half>, ptr addrspace(1) {p}, align 8")
                ir.emit(f"  {vf} = fpext <4 x half> {vh} to <4 x float>")
                kb = ks4 if u == 0 else ir.iadd(str(u * 32), ks4)
                xs = _ld_s4(kb if src_base == 0 else ir.iadd(str(src_base), kb))
                for j in range(4):
                    wj = ir.tmp("w"); ir.emit(f"  {wj} = extractelement <4 x float> {vf}, i32 {j}")
                    acc = ir.fmul(wj, xs[j]) if (u == 0 and j == 0) else ir.fma(wj, xs[j], acc)
            s1 = ir.fadd(acc, ir.shfl_xor_f32(acc, 1)); s2 = ir.fadd(s1, ir.shfl_xor_f32(s1, 2))
            return ir.fadd(s2, ir.shfl_xor_f32(s2, 4))

        def mv2(lay_off, src_a, src_b):
            base_h = ir.iadd(str(lay_off), w_off_h, "i64")
            acca = zero; accb = zero
            for u in range(3):
                p = ir.tmp("hp"); vh = ir.tmp("vh"); vf = ir.tmp("vf")
                idx_h = base_h if u == 0 else ir.iadd(base_h, str(u * 128), "i64")
                ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %wT, i64 {idx_h}")
                ir.emit(f"  {vh} = load <4 x half>, ptr addrspace(1) {p}, align 8")
                ir.emit(f"  {vf} = fpext <4 x half> {vh} to <4 x float>")
                kb = ks4 if u == 0 else ir.iadd(str(u * 32), ks4)
                xa = _ld_s4(kb if src_a == 0 else ir.iadd(str(src_a), kb))
                xb = _ld_s4(ir.iadd(str(src_b), kb))
                for j in range(4):
                    wj = ir.tmp("w"); ir.emit(f"  {wj} = extractelement <4 x float> {vf}, i32 {j}")
                    acca = ir.fmul(wj, xa[j]) if (u == 0 and j == 0) else ir.fma(wj, xa[j], acca)
                    accb = ir.fmul(wj, xb[j]) if (u == 0 and j == 0) else ir.fma(wj, xb[j], accb)
            sa1 = ir.fadd(acca, ir.shfl_xor_f32(acca, 1)); sa2 = ir.fadd(sa1, ir.shfl_xor_f32(sa1, 2))
            sb1 = ir.fadd(accb, ir.shfl_xor_f32(accb, 1)); sb2 = ir.fadd(sb1, ir.shfl_xor_f32(sb1, 2))
            return ir.fadd(sa2, ir.shfl_xor_f32(sa2, 4)), ir.fadd(sb2, ir.shfl_xor_f32(sb2, 4))
    else:
        assert bx == 384
        # ks=4: hw = tid>>4 (col_grp 0..23), loc16 = tid&15 -> 8 contiguous halfs (<8 x half> 16B aligned!)
        hw = ir.ilshr(tid, "4"); loc16 = ir.iand(tid, "15")
        c_ch = ir.ilshr(tid, "2"); ks_c = ir.iand(tid, "3"); is_c96 = ir.icmp("eq", ks_c, "0")
        w_off_h = ir.iadd(ir.imul(ir.zext64(hw), "384", "i64"), ir.ishl(ir.zext64(loc16), "3", "i64"), "i64")
        ks8 = ir.ishl(ks_c, "3")

        def mv1(lay_off, src_base):
            base_h = w_off_h if lay_off == 0 else ir.iadd(str(lay_off), w_off_h, "i64")
            acc = zero
            for u in range(3):
                p = ir.tmp("hp"); vh = ir.tmp("vh"); vf = ir.tmp("vf")
                idx_h = base_h if u == 0 else ir.iadd(base_h, str(u * 128), "i64")
                ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %wT, i64 {idx_h}")
                ir.emit(f"  {vh} = load <8 x half>, ptr addrspace(1) {p}, align 16")
                ir.emit(f"  {vf} = fpext <8 x half> {vh} to <8 x float>")
                kb = ks8 if u == 0 else ir.iadd(str(u * 32), ks8)
                sb0 = kb if src_base == 0 else ir.iadd(str(src_base), kb)
                xs = _ld_s4(sb0) + _ld_s4(ir.iadd(sb0, "4"))
                for j in range(8):
                    wj = ir.tmp("w"); ir.emit(f"  {wj} = extractelement <8 x float> {vf}, i32 {j}")
                    acc = ir.fmul(wj, xs[j]) if (u == 0 and j == 0) else ir.fma(wj, xs[j], acc)
            return ir.shfl_sum4(acc)

        def mv2(lay_off, src_a, src_b):
            base_h = ir.iadd(str(lay_off), w_off_h, "i64")
            acca = zero; accb = zero
            for u in range(3):
                p = ir.tmp("hp"); vh = ir.tmp("vh"); vf = ir.tmp("vf")
                idx_h = base_h if u == 0 else ir.iadd(base_h, str(u * 128), "i64")
                ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %wT, i64 {idx_h}")
                ir.emit(f"  {vh} = load <8 x half>, ptr addrspace(1) {p}, align 16")
                ir.emit(f"  {vf} = fpext <8 x half> {vh} to <8 x float>")
                kb = ks8 if u == 0 else ir.iadd(str(u * 32), ks8)
                sa0 = kb if src_a == 0 else ir.iadd(str(src_a), kb)
                sb0 = ir.iadd(str(src_b), kb)
                xa = _ld_s4(sa0) + _ld_s4(ir.iadd(sa0, "4"))
                xb = _ld_s4(sb0) + _ld_s4(ir.iadd(sb0, "4"))
                for j in range(8):
                    wj = ir.tmp("w"); ir.emit(f"  {wj} = extractelement <8 x float> {vf}, i32 {j}")
                    acca = ir.fmul(wj, xa[j]) if (u == 0 and j == 0) else ir.fma(wj, xa[j], acca)
                    accb = ir.fmul(wj, xb[j]) if (u == 0 and j == 0) else ir.fma(wj, xb[j], accb)
            return ir.shfl_sum4(acca), ir.shfl_sum4(accb)

    return c_ch, ks_c, is_c96, mv1, mv2


def emit_tr_k2a_v8h(fn_name: str, he_per_blk: int = 16, par_s3: bool = True) -> Tuple[str, int, int]:
    bx = he_per_blk * 24
    smem_bytes = (1232 + he_per_blk * 80) * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %pf",
        "ptr addrspace(1) readonly %he_e0", "ptr addrspace(1) readonly %he_e1",
        "ptr addrspace(1) readonly %he_p0", "ptr addrspace(1) readonly %he_p1",
        "ptr addrspace(1) readonly %he_r", "ptr addrspace(1) readonly %he_chi",
        "ptr addrspace(1) readonly %he_dchi",
        "ptr addrspace(1) writeonly %ephi", "ptr addrspace(1) writeonly %hec",
        "ptr addrspace(1) writeonly %hec_h", "i32 %E_half",
    ], maxntidx=bx)
    tid = ir.tid_x(); bid = ir.ctaid_x(); zero = f32_lit(0.0)
    hl = ir.ilshr(ir.imul(ir.ilshr(tid, "3"), "43691"), "17")
    ch = ir.isub(tid, ir.imul(hl, "24")); ch64 = ir.zext64(ch)

    def _st_s4(base_i, v4):
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4"); ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}"); t = nt
        sp = ir.tmp("sp4"); ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def st_gh8(idx64, vals6):
        """128-bit coalesced `<8 x half>` store of (sw, dsw, ca1, ca2, cb1, cb2, 0, 0) at 16B-aligned `idx64`."""
        vf = "undef"
        for k in range(8):
            fv = vals6[k] if k < 6 else zero
            nt = ir.tmp("v8f"); ir.emit(f"  {nt} = insertelement <8 x float> {vf}, float {fv}, i32 {k}"); vf = nt
        vh = ir.tmp("v8h"); p = ir.tmp("hp8")
        ir.emit(f"  {vh} = fptrunc <8 x float> {vf} to <8 x half>")
        ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}")
        ir.emit(f"  store <8 x half> {vh}, ptr addrspace(1) {p}, align 16")

    # Stage 0: loop-safe preload of 244 theta float4s + 64 pf float4s (works for any bx >= 256!)
    if bx >= 320:
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '244')}, label %lt_th, label %lt_pf_chk\nlt_th:")
        t4_0 = ir.ishl(tid, "2"); _st_s4(t4_0, ir.ld_g4("%theta", ir.zext64(t4_0))); ir.emit("  br label %lt_s\nlt_pf_chk:")
        ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, '256'), ir.icmp('ult', tid, '320'), 'i1')}, label %lt_pf, label %lt_s\nlt_pf:")
        t4_p = ir.ishl(ir.isub(tid, "256"), "2"); _st_s4(ir.iadd("976", t4_p), ir.ld_g4("%pf", ir.zext64(t4_p))); ir.emit("  br label %lt_s")
    else:
        ir.emit("  br label %l0_lp\nl0_lp:")
        li = ir.tmp("li"); lin = ir.tmp("lin")
        ir.emit(f"  {li} = phi i32 [ {tid}, %entry ], [ {lin}, %l0_nx ]")
        ir.emit(f"  br i1 {ir.icmp('ult', li, '308')}, label %l0_b, label %lt_s\nl0_b:")
        ir.emit(f"  br i1 {ir.icmp('ult', li, '244')}, label %l0_th, label %l0_pf\nl0_th:")
        t4 = ir.ishl(li, "2"); _st_s4(t4, ir.ld_g4("%theta", ir.zext64(t4))); ir.emit("  br label %l0_nx\nl0_pf:")
        p4 = ir.ishl(ir.isub(li, "244"), "2"); _st_s4(ir.iadd("976", p4), ir.ld_g4("%pf", ir.zext64(p4))); ir.emit("  br label %l0_nx\nl0_nx:")
        ir.emit(f"  {lin} = add nuw nsw i32 {li}, {bx}\n  br label %l0_lp")
    ir.emit("lt_s:")
    ir.syncthreads()

    h = ir.iadd(ir.imul(bid, str(he_per_blk)), hl)
    h_ok = ir.icmp("slt", h, "%E_half")
    h64 = ir.sext64(h); hec_row = ir.imul(h64, "48", "i64"); hech_row = ir.imul(h64, "192", "i64")
    hb = ir.iadd("1232", ir.imul(hl, "80"))

    # Stage 1: Bessel
    ir.emit(f"  br i1 {ir.iand(h_ok, ir.icmp('ult', ch, '16'), 'i1')}, label %s1, label %s1_e\ns1:")
    rv = ir.ld_g("%he_r", h64); fk = ir.ld_s(ch); rf = ir.fmul(rv, fk)
    sf, cf = ir.sincos_ieee(rf)
    is_z = ir.fcmp("oeq", rf, zero); safe_rf = ir.sel(is_z, f32_lit(1.0), rf); inv_srf = ir.frcp(safe_rf)
    sinc = ir.sel(is_z, f32_lit(1.0), ir.fmul(sf, inv_srf))
    dsinc = ir.sel(is_z, zero, ir.fmul(ir.fsub(ir.fmul(rf, cf), sf), ir.fmul(inv_srf, inv_srf)))
    rb = ir.fmul(fk, sinc); drb = ir.fmul(ir.fmul(fk, fk), dsinc)
    ir.st_s(ir.iadd(hb, ch), rb); ir.st_s(ir.iadd(hb, ir.iadd(ch, "16")), drb)
    ir.st_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_RBF), ch64, "i64"), "i64"), rb)
    ir.st_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DRBF), ch64, "i64"), "i64"), drb)
    ir.emit("  br label %s1_e\ns1_e:")
    ir.syncthreads()

    # Stage 2: SwiGLU + 128-bit `<8 x half>` store to `hec_h[h, ch, 0..7]`!
    ir.emit(f"  br i1 {h_ok}, label %s2, label %s2_e\ns2:")
    ir.emit("  br label %s2_lp\ns2_lp:")
    kk = ir.tmp("k"); kkn = ir.tmp("kn")
    rap = ir.tmp("ra"); ran = ir.tmp("ran"); rbp = ir.tmp("rb"); rbn = ir.tmp("rbn")
    rdap = ir.tmp("rda"); rdan = ir.tmp("rdan"); rdbp = ir.tmp("rdb"); rdbn = ir.tmp("rdbn")
    ir.emit(f"  {kk} = phi i32 [ 0, %s2 ], [ {kkn}, %s2_b ]")
    ir.emit(f"  {rap} = phi float [ {zero}, %s2 ], [ {ran}, %s2_b ]\n  {rbp} = phi float [ {zero}, %s2 ], [ {rbn}, %s2_b ]")
    ir.emit(f"  {rdap} = phi float [ {zero}, %s2 ], [ {rdan}, %s2_b ]\n  {rdbp} = phi float [ {zero}, %s2 ], [ {rdbn}, %s2_b ]")
    ir.emit(f"  br i1 {ir.icmp('ult', kk, '16')}, label %s2_b, label %s2_fin\ns2_b:")
    ra, rb_v, rda, rdb = rap, rbp, rdap, rdbp
    for u in range(4):
        ku = kk if u == 0 else ir.iadd(kk, str(u))
        rbk = ir.ld_s(ir.iadd(hb, ku)); drbk = ir.ld_s(ir.iadd(hb, ir.iadd("16", ku)))
        wb_row = ir.iadd(ir.iadd("16", ir.imul(ku, "48")), ch)
        wa = ir.ld_s(wb_row); wbv = ir.ld_s(ir.iadd(wb_row, "24"))
        ra = ir.fma(rbk, wa, ra); rb_v = ir.fma(rbk, wbv, rb_v)
        rda = ir.fma(drbk, wa, rda); rdb = ir.fma(drbk, wbv, rdb)
    ir.emit(f"  {ran} = fadd float {ra}, {zero}\n  {rbn} = fadd float {rb_v}, {zero}")
    ir.emit(f"  {rdan} = fadd float {rda}, {zero}\n  {rdbn} = fadd float {rdb}, {zero}")
    ir.emit(f"  {kkn} = add nuw nsw i32 {kk}, 4\n  br label %s2_lp\ns2_fin:")
    sa, dsa, ddsa = ir.silu_d_dd(rap)
    ca1 = ir.fmul(dsa, rbp); cb2 = ir.fmul(dsa, rdap)
    sw = ir.fmul(sa, rbp); dsw = ir.fma(ca1, rdap, ir.fmul(sa, rdbp))
    ca2 = ir.fma(ir.fmul(ddsa, rdap), rbp, ir.fmul(dsa, rdbp))
    ir.st_s(ir.iadd(hb, ir.iadd(ch, "32")), sw); ir.st_s(ir.iadd(hb, ir.iadd(ch, "56")), dsw)
    st_gh8(ir.iadd(hech_row, ir.ishl(ch64, "3", "i64"), "i64"), (sw, dsw, ca1, ca2, sa, cb2))
    ir.emit("  br label %s2_e\ns2_e:")
    ir.syncthreads()

    # Stage 3: either 3x-parallel (all 24 thr/edge do 8 FMAs!) or sequential (8 thr do 24 FMAs)
    if par_s3:
        ir.emit(f"  br i1 {h_ok}, label %s3_p, label %s3_sync\ns3_p:")
        g3 = ir.ilshr(ch, "3"); o3 = ir.iand(ch, "7"); c0 = ir.ishl(g3, "3")
        gv0 = zero; dgv0 = zero
        for u in range(8):
            ck = c0 if u == 0 else ir.iadd(c0, str(u))
            swv = ir.ld_s(ir.iadd(hb, ir.iadd("32", ck))); dswv = ir.ld_s(ir.iadd(hb, ir.iadd("56", ck)))
            wo = ir.ld_s(ir.iadd("784", ir.iadd(ir.ishl(ck, "3"), o3)))
            gv0 = ir.fma(swv, wo, gv0); dgv0 = ir.fma(dswv, wo, dgv0)
        # g3 == 1 writes hb + 0..15; g3 == 2 writes hb + 16..31 (reusing dead rb/drb SMEM!)
        ir.emit(f"  br i1 {ir.icmp('ne', g3, '0')}, label %s3_stp, label %s3_sync\ns3_stp:")
        p_off = ir.iadd(hb, ir.iadd(ir.sel(ir.icmp("eq", g3, "1"), "0", "16", "i32"), o3))
        ir.st_s(p_off, gv0); ir.st_s(ir.iadd(p_off, "8"), dgv0)
        ir.emit("  br label %s3_sync\ns3_sync:")
        gv_p = ir.tmp("gvp"); dgv_p = ir.tmp("dgvp")
        ir.emit(f"  {gv_p} = phi float [ {zero}, %s2_e ], [ {gv0}, %s3_p ], [ {zero}, %s3_stp ]")
        ir.emit(f"  {dgv_p} = phi float [ {zero}, %s2_e ], [ {dgv0}, %s3_p ], [ {zero}, %s3_stp ]")
        ir.syncthreads()
        ir.emit(f"  br i1 {ir.iand(h_ok, ir.icmp('ult', ch, '8'), 'i1')}, label %s3_wb, label %done\ns3_wb:")
        gv = ir.fadd(ir.fadd(gv_p, ir.ld_s(ir.iadd(hb, ch))), ir.ld_s(ir.iadd(hb, ir.iadd("16", ch))))
        dgv = ir.fadd(ir.fadd(dgv_p, ir.ld_s(ir.iadd(hb, ir.iadd("8", ch)))), ir.ld_s(ir.iadd(hb, ir.iadd("24", ch))))
    else:
        ir.emit(f"  br i1 {ir.iand(h_ok, ir.icmp('ult', ch, '8'), 'i1')}, label %s3_wb, label %done\ns3_wb:")
        gv = zero; dgv = zero
        for c_k in range(24):
            swv = ir.ld_s(ir.iadd(hb, str(32 + c_k))); dswv = ir.ld_s(ir.iadd(hb, str(56 + c_k)))
            wo = ir.ld_s(ir.iadd(str(784 + c_k * 8), ch))
            gv = ir.fma(swv, wo, gv); dgv = ir.fma(dswv, wo, dgv)

    ir.st_g("%hec", ir.iadd(hec_row, ch64, "i64"), gv)
    ir.st_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DG), ch64, "i64"), "i64"), dgv)
    chiv = ir.ld_g("%he_chi", h64); dchiv = ir.ld_g("%he_dchi", h64)
    e0_row = ir.ishl(ir.sext64(ir.ld_g("%he_e0", h64, "i32", 4)), "4", "i64")
    p0_8 = ir.ishl(ir.ld_g("%he_p0", h64, "i32", 4), "3")
    sc0 = ir.ld_s(ir.iadd(ir.iadd(p0_8, "976"), ch)); sh0 = ir.ld_s(ir.iadd(ir.iadd(p0_8, "1104"), ch))
    raw0 = ir.fma(gv, sc0, sh0)
    ir.st_g("%ephi", ir.iadd(e0_row, ch64, "i64"), ir.fmul(raw0, chiv))
    ir.st_g("%ephi", ir.iadd(e0_row, ir.iadd("8", ch64, "i64"), "i64"), ir.fma(ir.fmul(dgv, sc0), chiv, ir.fmul(raw0, dchiv)))
    e1_i = ir.ld_g("%he_e1", h64, "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('sge', e1_i, '0')}, label %s3_e1, label %done\ns3_e1:")
    e1_row = ir.ishl(ir.sext64(e1_i), "4", "i64")
    p1_8 = ir.ishl(ir.ld_g("%he_p1", h64, "i32", 4), "3")
    sc1 = ir.ld_s(ir.iadd(ir.iadd(p1_8, "976"), ch)); sh1 = ir.ld_s(ir.iadd(ir.iadd(p1_8, "1104"), ch))
    raw1 = ir.fma(gv, sc1, sh1)
    ir.st_g("%ephi", ir.iadd(e1_row, ch64, "i64"), ir.fmul(raw1, chiv))
    ir.st_g("%ephi", ir.iadd(e1_row, ir.iadd("8", ch64, "i64"), "i64"), ir.fma(ir.fmul(dgv, sc1), chiv, ir.fmul(raw1, dchiv)))
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), bx, smem_bytes


def emit_tr_m2_p21(fn_name: str = "tr_m2_p21") -> Tuple[str, int, int]:
    """Pass-21 `m2` (768t): keeps `:v4` 1-iter 4x128t Phase A, preloads `b0,b1,b2,w3,b3,div0,divp,te` in `pa_const`,
    3x-pipelined `mv1`, AND writes `ro_cache[N, 80]` (`5532..5611`) for `m4_p21`!
    """
    smem_bytes = 6016 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %wT",
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %u",
        "ptr addrspace(1) readonly %chi", "ptr addrspace(1) readonly %b2",
        "ptr addrspace(1) readonly %ephi", "ptr addrspace(1) readonly %ltype",
        "ptr addrspace(1) readonly %div0", "ptr addrspace(1) readonly %divp",
        "ptr addrspace(1) readonly %inv0", "ptr addrspace(1) readonly %invp",
        "ptr addrspace(1) readonly %mean", "ptr addrspace(1) readonly %inv_std",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %desc",
        "ptr addrspace(1) writeonly %fc", "ptr addrspace(1) writeonly %y_atom",
        "ptr addrspace(1) writeonly %dm", "ptr addrspace(1) writeonly %ro_cache",
        "i32 %N", "i32 %E",
    ], maxntidx=768)
    tid = ir.tid_x(); atom = ir.ctaid_x(); zero = f32_lit(0.0)
    a64 = ir.sext64(atom); E64 = ir.sext64("%E"); a40 = ir.imul(a64, "40", "i64")

    # Phase A: EXACT :v4 4x128t (1 single iter on A01/G06/A08!) + enhanced 256t `pa_const`!
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '512')}, label %pa_mom, label %pa_const\npa_mom:")
    eb_m = ir.ld_g("%row_ptr", a64, "i32", 4); ee_m = ir.ld_g("%row_ptr", ir.iadd(a64, "1", "i64"), "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %pa_lo_chk, label %pa_hi_chk\npa_lo_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pa_g0, label %pa_g1")

    ir.emit("pa_g0:")
    es0 = ir.iadd(eb_m, tid); ir.emit("  br label %pa_g0_lp\npa_g0_lp:")
    e0 = ir.tmp("e0"); e0n = ir.tmp("e0n")
    a0p = [ir.tmp(f"a0p{c}") for c in range(8)]; a0n = [ir.tmp(f"a0n{c}") for c in range(8)]
    ir.emit(f"  {e0} = phi i32 [ {es0}, %pa_g0 ], [ {e0n}, %pa_g0_b ]")
    for c in range(8): ir.emit(f"  {a0p[c]} = phi float [ {zero}, %pa_g0 ], [ {a0n[c]}, %pa_g0_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e0, ee_m)}, label %pa_g0_b, label %pa_g0_st\npa_g0_b:")
    ep0 = ir.ishl(ir.sext64(e0), "4", "i64")
    ph0 = list(ir.ld_g4("%ephi", ep0)) + list(ir.ld_g4("%ephi", ir.iadd(ep0, "4", "i64")))
    for c in range(8): ir.emit(f"  {a0n[c]} = fadd float {a0p[c]}, {ph0[c]}")
    ir.emit(f"  {e0n} = add nuw nsw i32 {e0}, 128\n  br label %pa_g0_lp\npa_g0_st:")
    sb0 = ir.iadd("192", tid)
    for c in range(8): ir.st_s(sb0 if c == 0 else ir.iadd(sb0, str(c * 128)), a0p[c])
    ir.emit("  br label %pa_s0")

    ir.emit("pa_g1:")
    ln1 = ir.isub(tid, "128"); es1 = ir.iadd(eb_m, ln1); ir.emit("  br label %pa_g1_lp\npa_g1_lp:")
    e1 = ir.tmp("e1"); e1n = ir.tmp("e1n")
    a1p = [ir.tmp(f"a1p{c}") for c in range(12)]; a1n = [ir.tmp(f"a1n{c}") for c in range(12)]
    ir.emit(f"  {e1} = phi i32 [ {es1}, %pa_g1 ], [ {e1n}, %pa_g1_b ]")
    for c in range(12): ir.emit(f"  {a1p[c]} = phi float [ {zero}, %pa_g1 ], [ {a1n[c]}, %pa_g1_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e1, ee_m)}, label %pa_g1_b, label %pa_g1_st\npa_g1_b:")
    e1_64 = ir.sext64(e1); ch1 = ir.ld_g("%chi", e1_64); ph1 = ir.ld_g4("%ephi", ir.ishl(e1_64, "4", "i64"))
    u1 = (ir.ld_g("%u", e1_64), ir.ld_g("%u", ir.iadd(E64, e1_64, "i64")), ir.ld_g("%u", ir.iadd(ir.imul("2", E64, "i64"), e1_64, "i64")))
    for o in range(4):
        pc1 = ir.fmul(ph1[o], ch1)
        for m in range(3): ir.emit(f"  {a1n[m*4+o]} = call float @llvm.fma.f32(float {u1[m]}, float {pc1}, float {a1p[m*4+o]})")
    ir.emit(f"  {e1n} = add nuw nsw i32 {e1}, 128\n  br label %pa_g1_lp\npa_g1_st:")
    sb1 = ir.iadd("1216", ln1)
    for c in range(12): ir.st_s(sb1 if c == 0 else ir.iadd(sb1, str(c * 128)), a1p[c])
    ir.emit("  br label %pa_s0\npa_hi_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '384')}, label %pa_g2, label %pa_g3")

    ir.emit("pa_g2:")
    ln2 = ir.isub(tid, "256"); es2 = ir.iadd(eb_m, ln2); ir.emit("  br label %pa_g2_lp\npa_g2_lp:")
    e2 = ir.tmp("e2"); e2n = ir.tmp("e2n")
    a2p = [ir.tmp(f"a2p{c}") for c in range(12)]; a2n = [ir.tmp(f"a2n{c}") for c in range(12)]
    ir.emit(f"  {e2} = phi i32 [ {es2}, %pa_g2 ], [ {e2n}, %pa_g2_b ]")
    for c in range(12): ir.emit(f"  {a2p[c]} = phi float [ {zero}, %pa_g2 ], [ {a2n[c]}, %pa_g2_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e2, ee_m)}, label %pa_g2_b, label %pa_g2_st\npa_g2_b:")
    e2_64 = ir.sext64(e2); ch2 = ir.ld_g("%chi", e2_64); ph2 = ir.ld_g4("%ephi", ir.ishl(e2_64, "4", "i64"))
    pc2 = [ir.fmul(ph2[o], ch2) for o in range(4)]
    for m in range(3):
        b2v = ir.ld_g("%b2", e2_64 if m == 0 else ir.iadd(ir.imul(str(m), E64, "i64"), e2_64, "i64"))
        for o in range(4): ir.emit(f"  {a2n[m*4+o]} = call float @llvm.fma.f32(float {b2v}, float {pc2[o]}, float {a2p[m*4+o]})")
    ir.emit(f"  {e2n} = add nuw nsw i32 {e2}, 128\n  br label %pa_g2_lp\npa_g2_st:")
    sb2 = ir.iadd("2752", ln2)
    for c in range(12): ir.st_s(sb2 if c == 0 else ir.iadd(sb2, str(c * 128)), a2p[c])
    ir.emit("  br label %pa_s0")

    ir.emit("pa_g3:")
    ln3 = ir.isub(tid, "384"); es3 = ir.iadd(eb_m, ln3); ir.emit("  br label %pa_g3_lp\npa_g3_lp:")
    e3 = ir.tmp("e3"); e3n = ir.tmp("e3n")
    a3p = [ir.tmp(f"a3p{c}") for c in range(8)]; a3n = [ir.tmp(f"a3n{c}") for c in range(8)]
    ir.emit(f"  {e3} = phi i32 [ {es3}, %pa_g3 ], [ {e3n}, %pa_g3_b ]")
    for c in range(8): ir.emit(f"  {a3p[c]} = phi float [ {zero}, %pa_g3 ], [ {a3n[c]}, %pa_g3_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e3, ee_m)}, label %pa_g3_b, label %pa_g3_st\npa_g3_b:")
    e3_64 = ir.sext64(e3); ch3 = ir.ld_g("%chi", e3_64); ph3 = ir.ld_g4("%ephi", ir.ishl(e3_64, "4", "i64"))
    pc3 = [ir.fmul(ph3[o], ch3) for o in range(4)]
    for mi, m in enumerate((3, 4)):
        b2v = ir.ld_g("%b2", ir.iadd(ir.imul(str(m), E64, "i64"), e3_64, "i64"))
        for o in range(4): ir.emit(f"  {a3n[mi*4+o]} = call float @llvm.fma.f32(float {b2v}, float {pc3[o]}, float {a3p[mi*4+o]})")
    ir.emit(f"  {e3n} = add nuw nsw i32 {e3}, 128\n  br label %pa_g3_lp\npa_g3_st:")
    sb3 = ir.iadd("4288", ln3)
    for c in range(8): ir.st_s(sb3 if c == 0 else ir.iadd(sb3, str(c * 128)), a3p[c])
    ir.emit("  br label %pa_s0")

    # pa_const (256t): preload b0,b1,b2,w3 (0..95), wa+inv+div+b3+te (96..159), mean+inv_std (160..229)!
    ir.emit("pa_const:")
    ct = ir.isub(tid, "512"); ct64 = ir.zext64(ct)
    ir.emit(f"  br i1 {ir.icmp('ult', ct, '96')}, label %pc_bw, label %pc_hi\npc_bw:")
    ir.st_s(ct, zero)
    ir.st_s(ir.iadd("5612", ct), ir.ld_g("%theta", ir.iadd(str(OFF_B0), ct64, "i64")))
    ir.st_s(ir.iadd("5708", ct), ir.ld_g("%theta", ir.iadd(str(OFF_B1), ct64, "i64")))
    ir.st_s(ir.iadd("5804", ct), ir.ld_g("%theta", ir.iadd(str(OFF_B2), ct64, "i64")))
    ir.st_s(ir.iadd("5900", ct), ir.ld_g("%theta", ir.iadd(str(OFF_W3), ct64, "i64")))
    ir.emit("  br label %pa_s0\npc_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', ct, '160')}, label %pc_aux, label %pc_mi_c\npc_aux:")
    au = ir.isub(ct, "96")
    ir.emit(f"  br i1 {ir.icmp('ult', au, '40')}, label %pc_wa, label %pc_sc\npc_wa:")
    is_w1 = ir.icmp("ult", au, "16"); is_w2 = ir.icmp("ult", au, "32")
    th_off = ir.sel(is_w1, ir.iadd(str(OFF_WA1), au), ir.sel(is_w2, ir.iadd(str(OFF_WA2), ir.isub(au, "16")), ir.iadd(str(OFF_WP2), ir.isub(au, "32")), "i32"), "i32")
    wv = ir.ld_g("%theta", ir.zext64(th_off))
    loc16 = ir.iand(au, "15"); add1 = ir.iand(is_w2, ir.icmp("eq", ir.ilshr(loc16, "2"), ir.iand(loc16, "3")), "i1")
    ir.st_s(ir.iadd("5312", au), ir.sel(add1, ir.fadd(wv, f32_lit(1.0)), wv))
    ir.emit("  br label %pa_s0\npc_sc:")
    sc_i = ir.isub(au, "40")
    ir.emit(f"  br i1 {ir.icmp('ult', sc_i, '8')}, label %pc_te, label %pc_one\npc_te:")
    ltv = ir.ld_g("%ltype", a64, "i32", 4); te_b = ir.iadd(str(OFF_TE), ir.imul(ir.sext64(ltv), "8", "i64"), "i64")
    ir.st_s(ir.iadd("6000", sc_i), ir.ld_g("%theta", ir.iadd(te_b, ir.zext64(sc_i), "i64")))
    ir.emit("  br label %pa_s0\npc_one:")
    ir.emit(f"  br i1 {ir.icmp('eq', sc_i, '8')}, label %pc_1, label %pa_s0\npc_1:")
    ir.st_s("5554", ir.ld_g("%inv0", a64)); ir.st_s("5555", ir.ld_g("%invp", a64))
    ir.st_s("5996", ir.ld_g("%theta", str(OFF_B3)))
    ir.st_s("5997", ir.ld_g("%div0", a64)); ir.st_s("5998", ir.ld_g("%divp", a64))
    ir.emit("  br label %pa_s0\npc_mi_c:")
    mk = ir.isub(ct, "160"); mk64 = ir.zext64(mk)
    ir.emit(f"  br i1 {ir.icmp('ult', mk, '70')}, label %pc_mi, label %pa_s0\npc_mi:")
    ir.st_s(ir.iadd("5352", mk), ir.ld_g("%mean", mk64)); ir.st_s(ir.iadd("5422", mk), ir.ld_g("%inv_std", mk64))
    ir.emit("  br label %pa_s0\npa_s0:")
    ir.syncthreads()

    # Exact :v4 640t reduction
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '640')}, label %pa_r1, label %pa_s1\npa_r1:")
    rb8 = ir.iadd("192", ir.ishl(tid, "3"))
    vs8 = [ir.ld_s(rb8 if j == 0 else ir.iadd(rb8, str(j))) for j in range(8)]
    s8 = ir.fadd(ir.fadd(ir.fadd(vs8[0], vs8[1]), ir.fadd(vs8[2], vs8[3])), ir.fadd(ir.fadd(vs8[4], vs8[5]), ir.fadd(vs8[6], vs8[7])))
    mtot = ir.fadd(s8, ir.shfl_xor_f32(s8, 1)); mtot = ir.fadd(mtot, ir.shfl_xor_f32(mtot, 2))
    mtot = ir.fadd(mtot, ir.shfl_xor_f32(mtot, 4)); mtot = ir.fadd(mtot, ir.shfl_xor_f32(mtot, 8))
    ir.emit(f"  br i1 {ir.icmp('eq', ir.iand(tid, '15'), '0')}, label %pa_r1_st, label %pa_s1\npa_r1_st:")
    ch_m = ir.ilshr(tid, "4"); ir.st_s(ir.iadd("5492", ch_m), mtot); ir.st_g("%moments", ir.iadd(a40, ir.zext64(ch_m), "i64"), mtot)
    ir.emit("  br label %pa_s1\npa_s1:")
    ir.syncthreads()

    # Phase B (ZERO global loads! Uses preloaded div0/divp/te from SMEM!)
    a72 = ir.imul(a64, "72", "i64"); a864 = ir.imul(a64, "864", "i64"); a80 = ir.imul(a64, "80", "i64")
    def ld_ms_dyn(ch_i): return ir.ld_s(ir.iadd("5492", ch_i))
    def st_desc_c(col, val):
        nv = ir.fmul(ir.fsub(val, ir.ld_s_const(5352 + col)), ir.ld_s_const(5422 + col))
        ir.st_s(str(col), nv); ir.st_g("%desc", a72 if col == 0 else ir.iadd(a72, str(col), "i64"), nv)
    def st_desc_dyn(col_i, val):
        nv = ir.fmul(ir.fsub(val, ir.ld_s(ir.iadd("5352", col_i))), ir.ld_s(ir.iadd("5422", col_i)))
        ir.st_s(col_i, nv); ir.st_g("%desc", ir.iadd(a72, ir.zext64(col_i), "i64"), nv)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pb1, label %pb1_s\npb1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pb1_w0, label %pb1_w1_chk\npb1_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '12')}, label %pb1_a1, label %pb1_s\npb1_a1:")
    invp_b0 = ir.ld_s_const(5555); m_a1 = ir.ilshr(tid, "2"); c_a1 = ir.iand(tid, "3")
    w1_col = [ir.ld_s(ir.iadd(str(5312 + r * 4), c_a1)) for r in range(4)]
    m1_b = ir.iadd("8", ir.ishl(m_a1, "2"))
    xm1 = [ir.fmul(ld_ms_dyn(m1_b if r == 0 else ir.iadd(m1_b, str(r))), invp_b0) for r in range(4)]
    ir.st_s(ir.iadd("5532", tid), ir.dot4(xm1, w1_col)); ir.emit("  br label %pb1_s\npb1_w1_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pb1_w1, label %pb1_w2\npb1_w1:")
    m_a2 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', m_a2, '5')}, label %pb1_a2, label %pb1_s\npb1_a2:")
    invp_b1 = ir.ld_s_const(5555)
    wp0_b = [ir.ld_s_const(5344 + r * 2) for r in range(4)]; wp1_b = [ir.ld_s_const(5344 + r * 2 + 1) for r in range(4)]
    m2_b = ir.iadd("20", ir.ishl(m_a2, "2"))
    xm2 = [ir.fmul(ld_ms_dyn(m2_b if k == 0 else ir.iadd(m2_b, str(k))), invp_b1) for k in range(4)]
    a2m = _align4_s(ir, xm2, 5328); a2_s = ir.iadd("5556", ir.ishl(m_a2, "2"))
    for k in range(4): ir.st_s(a2_s if k == 0 else ir.iadd(a2_s, str(k)), a2m[k])
    ir.st_s(ir.iadd("5544", m_a2), ir.dot4(a2m, wp0_b)); ir.st_s(ir.iadd("5549", m_a2), ir.dot4(a2m, wp1_b))
    ir.emit("  br label %pb1_s\npb1_w2:")
    w2_i = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', w2_i, '10')}, label %pb1_w2_go, label %pb1_s\npb1_w2_go:")
    ir.emit(f"  br i1 {ir.icmp('ult', w2_i, '8')}, label %pb1_s0, label %pb1_div_chk\npb1_s0:")
    st_desc_dyn(w2_i, ir.fmul(ld_ms_dyn(w2_i), ir.ld_s_const(5554)))
    st_desc_dyn(ir.iadd("62", w2_i), ir.ld_s(ir.iadd("6000", w2_i)))
    ir.emit("  br label %pb1_s\npb1_div_chk:")
    ir.emit(f"  br i1 {ir.icmp('eq', w2_i, '8')}, label %pb1_d0, label %pb1_d1\npb1_d0:")
    st_desc_c(60, ir.ld_s_const(5997)); ir.emit("  br label %pb1_s\npb1_d1:")
    st_desc_c(61, ir.ld_s_const(5998)); ir.emit("  br label %pb1_s\npb1_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pb2, label %pb2_s\npb2:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pb2_lo, label %pb2_hi\npb2_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pb2_w0, label %pb2_w1\npb2_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '4')}, label %pb2_b2, label %pb2_s\npb2_b2:")
    pv = [ir.ld_s_const(5544 + m) for m in range(5)]; qv = [ir.ld_s_const(5549 + m) for m in range(5)]
    ic0 = ir.icmp("eq", tid, "0"); ic1 = ir.icmp("eq", tid, "1"); ic2 = ir.icmp("eq", tid, "2"); ic3 = ir.icmp("eq", tid, "3")
    vA = [ir.sel(ic3, qv[m], pv[m]) for m in range(5)]; vB = [ir.sel(ir.ior(ic2, ic3, "i1"), qv[m], pv[m]) for m in range(5)]; vC = [ir.sel(ir.icmp("ne", tid, "0"), qv[m], pv[m]) for m in range(5)]
    st_desc_dyn(ir.iadd("48", tid), ir.fmul(ir.sel(ir.ior(ic1, ic2, "i1"), f32_lit(S3), f32_lit(1.0)), _b222_T_ir(ir, vA, vB, vC)))
    ir.emit("  br label %pb2_s\npb2_w1:")
    pr_i = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', pr_i, '8')}, label %pb2_pr, label %pb2_s\npb2_pr:")
    b_pr = ir.ilshr(pr_i, "2"); c_pr = ir.iand(pr_i, "3"); is_b0 = ir.icmp("eq", b_pr, "0")
    pr_base = ir.sel(is_b0, "5544", "5549", "i32")
    pr = [ir.ld_s(pr_base if m == 0 else ir.iadd(pr_base, str(m))) for m in range(5)]
    Q00 = ir.fma(f32_lit(-INV_S6), pr[2], ir.fmul(f32_lit(INV_S2), pr[4])); Q11 = ir.fma(f32_lit(-INV_S6), pr[2], ir.fmul(f32_lit(-INV_S2), pr[4]))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pr[2]); Q01 = ir.fmul(f32_lit(INV_S2), pr[0]); Q12 = ir.fmul(f32_lit(INV_S2), pr[1]); Q02 = ir.fmul(f32_lit(INV_S2), pr[3])
    ax = ir.ld_s(ir.iadd("5532", c_pr)); ay = ir.ld_s(ir.iadd("5536", c_pr)); az = ir.ld_s(ir.iadd("5540", c_pr))
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    st_desc_dyn(ir.iadd("52", pr_i), ir.dot3(qx, qy, qz, qx, qy, qz))
    qs0 = ir.iadd("5588", ir.imul(pr_i, "3"))
    ir.st_s(qs0, qx); ir.st_s(ir.iadd(qs0, "1"), qy); ir.st_s(ir.iadd(qs0, "2"), qz)
    ir.emit(f"  br i1 {ir.icmp('eq', c_pr, '0')}, label %pb2_stQ, label %pb2_s\npb2_stQ:")
    qb = ir.sel(is_b0, "5576", "5582", "i32")
    for idx_q, vq in enumerate((Q00, Q11, Q22, Q01, Q12, Q02)): ir.st_s(qb if idx_q == 0 else ir.iadd(qb, str(idx_q)), vq)
    ir.emit("  br label %pb2_s\npb2_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pb2_w2, label %pb2_w3\npb2_w2:")
    pk = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', pk, '10')}, label %pb2_g12, label %pb2_s\npb2_g12:")
    ci_k = ir.sel(ir.icmp("ult", pk, "4"), "0", ir.sel(ir.icmp("ult", pk, "7"), "1", ir.sel(ir.icmp("ult", pk, "9"), "2", "3", "i32"), "i32"), "i32")
    cj_k = ir.sel(ir.icmp("ult", pk, "4"), pk, ir.sel(ir.icmp("ult", pk, "7"), ir.isub(pk, "3"), ir.sel(ir.icmp("eq", pk, "7"), "2", "3", "i32"), "i32"), "i32")
    sc_g = ir.sel(ir.icmp("eq", ci_k, cj_k), f32_lit(1.0), f32_lit(S2))
    a1i = [ir.ld_s(ir.iadd(str(5532 + m * 4), ci_k)) for m in range(3)]; a1j = [ir.ld_s(ir.iadd(str(5532 + m * 4), cj_k)) for m in range(3)]
    st_desc_dyn(ir.iadd("8", pk), ir.fmul(sc_g, ir.dot3(a1i[0], a1i[1], a1i[2], a1j[0], a1j[1], a1j[2])))
    g2v = zero
    for m in range(5): g2v = ir.fma(ir.ld_s(ir.iadd(str(5556 + m * 4), ci_k)), ir.ld_s(ir.iadd(str(5556 + m * 4), cj_k)), g2v)
    st_desc_dyn(ir.iadd("18", pk), ir.fmul(sc_g, g2v))
    ir.emit("  br label %pb2_s\npb2_w3:")
    pb_t = ir.isub(tid, "96")
    ir.emit(f"  br i1 {ir.icmp('ult', pb_t, '20')}, label %pb2_b112, label %pb2_s\npb2_b112:")
    pk3 = ir.ilshr(pb_t, "1"); b3 = ir.iand(pb_t, "1")
    ci3 = ir.sel(ir.icmp("ult", pk3, "4"), "0", ir.sel(ir.icmp("ult", pk3, "7"), "1", ir.sel(ir.icmp("ult", pk3, "9"), "2", "3", "i32"), "i32"), "i32")
    cj3 = ir.sel(ir.icmp("ult", pk3, "4"), pk3, ir.sel(ir.icmp("ult", pk3, "7"), ir.isub(pk3, "3"), ir.sel(ir.icmp("eq", pk3, "7"), "2", "3", "i32"), "i32"), "i32")
    sc_bv = ir.sel(ir.icmp("eq", ci3, cj3), f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2))
    p_o3 = ir.sel(ir.icmp("eq", b3, "0"), "5544", "5549", "i32")
    pr_p = [ir.ld_s(p_o3 if m == 0 else ir.iadd(p_o3, str(m))) for m in range(5)]
    Qp00 = ir.fma(f32_lit(-INV_S6), pr_p[2], ir.fmul(f32_lit(INV_S2), pr_p[4])); Qp11 = ir.fma(f32_lit(-INV_S6), pr_p[2], ir.fmul(f32_lit(-INV_S2), pr_p[4]))
    Qp22 = ir.fmul(f32_lit(2.0 * INV_S6), pr_p[2]); Qp01 = ir.fmul(f32_lit(INV_S2), pr_p[0]); Qp12 = ir.fmul(f32_lit(INV_S2), pr_p[1]); Qp02 = ir.fmul(f32_lit(INV_S2), pr_p[3])
    a1i3 = [ir.ld_s(ir.iadd(str(5532 + m * 4), ci3)) for m in range(3)]; a1j3 = [ir.ld_s(ir.iadd(str(5532 + m * 4), cj3)) for m in range(3)]
    qpx = ir.dot3(Qp00, Qp01, Qp02, a1j3[0], a1j3[1], a1j3[2]); qpy = ir.dot3(Qp01, Qp11, Qp12, a1j3[0], a1j3[1], a1j3[2]); qpz = ir.dot3(Qp02, Qp12, Qp22, a1j3[0], a1j3[1], a1j3[2])
    st_desc_dyn(ir.iadd("28", pb_t), ir.fmul(sc_bv, ir.dot3(a1i3[0], a1i3[1], a1i3[2], qpx, qpy, qpz)))
    ir.emit("  br label %pb2_s\npb2_s:")
    ir.syncthreads()

    # Coalesced 80-float write of `ro_cache[atom, 0..79]` = SMEM[5532..5611] (non-blocking store, zero barrier!)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '80')}, label %st_roc, label %pc_start\nst_roc:")
    ir.st_g("%ro_cache", ir.iadd(a80, ir.zext64(tid), "i64"), ir.ld_s(ir.iadd("5532", tid)))
    ir.emit("  br label %pc_start\npc_start:")

    # Phase C: 3x-pipelined `mv1` + SMEM biases/w3/b3!
    c_ch, ks_c, is_c96, mv1, _ = _emit_mv_pipelined(ir, tid, zero)
    c_ch64 = ir.zext64(c_ch)
    def st_fc3(slot_base, v0, v1, v2):
        for si, v in ((slot_base, v0), (slot_base + 1, v1), (slot_base + 2, v2)):
            ir.st_g("%fc", ir.iadd(a864, ir.iadd(str(si * 96), c_ch64, "i64"), "i64"), v)

    z0_s = mv1(WTH_W0, 0)
    ir.emit(f"  br i1 {is_c96}, label %l0_a, label %l0_s\nl0_a:")
    h0_v, ds0_v, dds0_v = ir.silu_d_dd(ir.fadd(z0_s, ir.ld_s(ir.iadd("5612", c_ch))))
    ir.st_s(ir.iadd("96", c_ch), h0_v); ir.st_s(ir.iadd("384", c_ch), ds0_v); st_fc3(0, h0_v, ds0_v, dds0_v)
    ir.emit("  br label %l0_s\nl0_s:")
    h0_r = ir.tmp("h0r"); ir.emit(f"  {h0_r} = phi float [ {h0_v}, %l0_a ], [ {zero}, %pc_start ]")
    ir.syncthreads()

    z1_s = mv1(WTH_W1, 96)
    ir.emit(f"  br i1 {is_c96}, label %l1_a, label %l1_s\nl1_a:")
    s1_v, ds1_v, dds1_v = ir.silu_d_dd(ir.fadd(z1_s, ir.ld_s(ir.iadd("5708", c_ch))))
    h1_v = ir.fadd(h0_r, s1_v)
    ir.st_s(c_ch, h1_v); ir.st_s(ir.iadd("480", c_ch), ds1_v); st_fc3(3, h1_v, ds1_v, dds1_v)
    ir.emit("  br label %l1_s\nl1_s:")
    h1_r = ir.tmp("h1r"); ir.emit(f"  {h1_r} = phi float [ {h1_v}, %l1_a ], [ {zero}, %l0_s ]")
    ir.syncthreads()

    z2_s = mv1(WTH_W2, 0)
    ir.emit(f"  br i1 {is_c96}, label %l2_a, label %l2_s\nl2_a:")
    w3_v = ir.ld_s(ir.iadd("5900", c_ch))
    s2_v, ds2_v, dds2_v = ir.silu_d_dd(ir.fadd(z2_s, ir.ld_s(ir.iadd("5804", c_ch))))
    h2_v = ir.fadd(h1_r, s2_v)
    ir.st_s(ir.iadd("96", c_ch), ir.fmul(w3_v, ds2_v)); ir.st_s(ir.iadd("192", c_ch), ir.fmul(h2_v, w3_v)); st_fc3(6, h2_v, ds2_v, dds2_v)
    ir.emit("  br label %l2_s\nl2_s:")
    w3_r = ir.tmp("w3r"); ir.emit(f"  {w3_r} = phi float [ {w3_v}, %l2_a ], [ {zero}, %l1_s ]")
    ir.syncthreads()

    b2_s_v = mv1(WTH_W2T, 96)
    ir.emit(f"  br i1 {is_c96}, label %b2_a, label %yr1_chk\nb2_a:")
    dh1_v = ir.fadd(w3_r, b2_s_v); ir.st_s(c_ch, ir.fmul(dh1_v, ir.ld_s(ir.iadd("480", c_ch))))
    ir.emit("  br label %b2_s\nyr1_chk:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('eq', ks_c, '1'), ir.icmp('ult', c_ch, '16'), 'i1')}, label %yr1, label %b2_s\nyr1:")
    yb = ir.iadd("192", ir.imul(c_ch, "6"))
    ys6 = ir.fadd(ir.fadd(ir.ld_s(yb), ir.ld_s(ir.iadd(yb, "1"))), ir.fadd(ir.ld_s(ir.iadd(yb, "2")), ir.ld_s(ir.iadd(yb, "3"))))
    ir.st_s(ir.iadd("288", c_ch), ir.fadd(ys6, ir.fadd(ir.ld_s(ir.iadd(yb, "4")), ir.ld_s(ir.iadd(yb, "5")))))
    ir.emit("  br label %b2_s\nb2_s:")
    dh1_r = ir.tmp("dh1r"); ir.emit(f"  {dh1_r} = phi float [ {dh1_v}, %b2_a ], [ {zero}, %yr1_chk ], [ {zero}, %yr1 ]")
    ir.syncthreads()

    b1_s_v = mv1(WTH_W1T, 0)
    ir.emit(f"  br i1 {is_c96}, label %b1_a, label %yr2_chk\nb1_a:")
    dh0_v = ir.fadd(dh1_r, b1_s_v); ir.st_s(ir.iadd("96", c_ch), ir.fmul(dh0_v, ir.ld_s(ir.iadd("384", c_ch))))
    ir.emit("  br label %b1_s\nyr2_chk:")
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '1')}, label %yr2, label %b1_s\nyr2:")
    y16 = [ir.ld_s_const(288 + j) for j in range(16)]
    while len(y16) > 1: y16 = [ir.fadd(y16[i], y16[i + 1]) for i in range(0, len(y16), 2)]
    ir.st_g("%y_atom", a64, ir.fadd(ir.ld_s_const(5996), y16[0]))
    ir.emit("  br label %b1_s\nb1_s:")
    ir.syncthreads()

    b0_s_v = mv1(WTH_W0T, 96)
    ir.emit(f"  br i1 {ir.iand(is_c96, ir.icmp('ult', c_ch, '70'), 'i1')}, label %b0_st, label %pd_s0\nb0_st:")
    ir.st_s(c_ch, b0_s_v); ir.emit("  br label %pd_s0\npd_s0:")
    ir.syncthreads()

    # Phase D: EXACT :v4 2-stage 1-barrier Phase D (3.0 us)!
    a48 = ir.imul(a64, "48", "i64")
    def ld_dds_c(col): return ir.fmul(ir.ld_s_const(col), ir.ld_s_const(5422 + col))
    def ld_dds_dyn(col_i): return ir.fmul(ir.ld_s(col_i), ir.ld_s(ir.iadd("5422", col_i)))
    def st_dm_c(ch_i_c, val): ir.st_g("%dm", a48 if ch_i_c == 0 else ir.iadd(a48, str(ch_i_c), "i64"), val)
    def st_dm_dyn(ch_i, val): ir.st_g("%dm", ir.iadd(a48, ir.zext64(ch_i), "i64"), val)
    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    def load_sym_row_c(c_v, off0, diag_sc, off_sc, step=1, dyn_off=""):
        i0 = ir.icmp("eq", c_v, "0"); i1 = ir.icmp("eq", c_v, "1"); i2 = ir.icmp("eq", c_v, "2")
        row = []
        for col in range(4):
            ks_t = tri_cols[col]
            col_idx = ir.sel(i0, str(off0 + ks_t[0] * step), ir.sel(i1, str(off0 + ks_t[1] * step), ir.sel(i2, str(off0 + ks_t[2] * step), str(off0 + ks_t[3] * step), "i32"), "i32"), "i32")
            if dyn_off: col_idx = ir.iadd(col_idx, dyn_off)
            sc = ir.sel(i0, diag_sc if col == 0 else off_sc, ir.sel(i1, diag_sc if col == 1 else off_sc, ir.sel(i2, diag_sc if col == 2 else off_sc, diag_sc if col == 3 else off_sc)))
            row.append(ir.fmul(sc, ld_dds_dyn(col_idx)))
        return row
    def q_to_p(M00, M11, M22, M01, M12, M02):
        return [ir.fmul(M01, f32_lit(INV_S2)), ir.fmul(M12, f32_lit(INV_S2)),
                ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
                ir.fmul(M02, f32_lit(INV_S2)), ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2))]

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '160')}, label %pd1, label %pd1_s\npd1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pd1_lo, label %pd1_hi\npd1_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pd1_w0, label %pd1_w1\npd1_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '8')}, label %pd1_s0, label %pd1_s0m\npd1_s0:")
    inv0_d0 = ir.ld_s_const(5554); s0_v = ld_ms_dyn(tid); dx0_v = ld_dds_dyn(tid)
    st_dm_dyn(ir.iadd("4", tid), ir.fmul(dx0_v, inv0_d0))
    d0_c = ir.fmul(ir.fneg(ir.fmul(dx0_v, s0_v)), ir.fmul(inv0_d0, inv0_d0))
    ir.emit("  br label %pd1_s0m\npd1_s0m:")
    d0_m = ir.tmp("d0m"); ir.emit(f"  {d0_m} = phi float [ {d0_c}, %pd1_s0 ], [ {zero}, %pd1_w0 ]")
    d0_s = ir.fadd(d0_m, ir.shfl_xor_f32(d0_m, 1)); d0_s = ir.fadd(d0_s, ir.shfl_xor_f32(d0_s, 2)); d0_s = ir.fadd(d0_s, ir.shfl_xor_f32(d0_s, 4))
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %pd1_dm0, label %pd1_s\npd1_dm0:")
    st_dm_c(0, ir.fmul(ir.fadd(ld_dds_c(60), d0_s), ir.fmul(f32_lit(0.5), ir.ld_s_const(5554))))
    ir.emit("  br label %pd1_s\npd1_w1:")
    t1 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', t1, '12')}, label %pd1_g1, label %pd1_s\npd1_g1:")
    mg1 = ir.ilshr(t1, "2"); cg1 = ir.iand(t1, "3"); m4g = ir.ishl(mg1, "2")
    a1_m = [ir.ld_s(ir.iadd(str(5532 + j), m4g)) for j in range(4)]
    ir.st_s(ir.iadd("192", t1), ir.dot4(a1_m, load_sym_row_c(cg1, 8, f32_lit(2.0), f32_lit(S2), 1)))
    ir.emit("  br label %pd1_s\npd1_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pd1_w2, label %pd1_w34\npd1_w2:")
    t2 = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', t2, '8')}, label %pd1_pr, label %pd1_prm\npd1_pr:")
    b_d = ir.ilshr(t2, "2"); c_d = ir.iand(t2, "3"); is_b0d = ir.icmp("eq", b_d, "0")
    qb_d = ir.sel(is_b0d, "5576", "5582", "i32")
    Q00, Q11, Q22, Q01, Q12, Q02 = [ir.ld_s(qb_d if k == 0 else ir.iadd(qb_d, str(k))) for k in range(6)]
    qs_d = ir.iadd("5588", ir.imul(t2, "3"))
    qx = ir.ld_s(qs_d); qy = ir.ld_s(ir.iadd(qs_d, "1")); qz = ir.ld_s(ir.iadd(qs_d, "2"))
    ax = ir.ld_s(ir.iadd("5532", c_d)); ay = ir.ld_s(ir.iadd("5536", c_d)); az = ir.ld_s(ir.iadd("5540", c_d))
    Cm_r = load_sym_row_c(c_d, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, b_d)
    dqc = ir.fmul(f32_lit(2.0), ld_dds_dyn(ir.iadd("52", t2)))
    cx = ir.dot4(Cm_r, [ir.ld_s_const(5532 + j) for j in range(4)])
    cy = ir.dot4(Cm_r, [ir.ld_s_const(5536 + j) for j in range(4)])
    cz = ir.dot4(Cm_r, [ir.ld_s_const(5540 + j) for j in range(4)])
    tx = ir.fma(dqc, qx, cx); ty = ir.fma(dqc, qy, cy); tz = ir.fma(dqc, qz, cz)
    bo_d = ir.sel(is_b0d, "204", "216", "i32")
    ir.st_s(ir.iadd(bo_d, c_d), ir.dot3(Q00, Q01, Q02, tx, ty, tz))
    ir.st_s(ir.iadd(ir.iadd(bo_d, "4"), c_d), ir.dot3(Q01, Q11, Q12, tx, ty, tz))
    ir.st_s(ir.iadd(ir.iadd(bo_d, "8"), c_d), ir.dot3(Q02, Q12, Q22, tx, ty, tz))
    ux = ir.fma(f32_lit(0.5), cx, ir.fmul(dqc, qx)); uy = ir.fma(f32_lit(0.5), cy, ir.fmul(dqc, qy)); uz = ir.fma(f32_lit(0.5), cz, ir.fmul(dqc, qz))
    dqs = [ir.fmul(ux, ax), ir.fmul(uy, ay), ir.fmul(uz, az), ir.fma(ux, ay, ir.fmul(uy, ax)), ir.fma(uy, az, ir.fmul(uz, ay)), ir.fma(ux, az, ir.fmul(uz, ax))]
    ir.emit("  br label %pd1_prm\npd1_prm:")
    dqm = [ir.tmp(f"dqm{k}") for k in range(6)]
    for k in range(6): ir.emit(f"  {dqm[k]} = phi float [ {dqs[k]}, %pd1_pr ], [ {zero}, %pd1_w2 ]")
    dqr = [ir.shfl_sum4(dqm[k]) for k in range(6)]
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', t2, '8'), ir.icmp('eq', ir.iand(t2, '3'), '0'), 'i1')}, label %pd1_qst, label %pd1_s\npd1_qst:")
    dp_q = q_to_p(*dqr); qo = ir.sel(ir.icmp("eq", t2, "0"), "276", "281", "i32")
    for m in range(5): ir.st_s(qo if m == 0 else ir.iadd(qo, str(m)), dp_q[m])
    ir.emit("  br label %pd1_s\npd1_w34:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pd1_w3, label %pd1_w4\npd1_w3:")
    bk = ir.isub(tid, "96")
    ir.emit(f"  br i1 {ir.icmp('ult', bk, '3')}, label %pd1_b3, label %pd1_s\npd1_b3:")
    p_s = [ir.ld_s_const(5544 + m) for m in range(5)]; q_s = [ir.ld_s_const(5549 + m) for m in range(5)]
    bu = [ir.sel(ir.icmp("eq", bk, "2"), q_s[m], p_s[m]) for m in range(5)]
    bv = [ir.sel(ir.icmp("eq", bk, "0"), p_s[m], q_s[m]) for m in range(5)]
    rb_b = _b222_B_ir(ir, bu, bv); bo_b = ir.iadd("286", ir.imul(bk, "5"))
    for m in range(5): ir.st_s(bo_b if m == 0 else ir.iadd(bo_b, str(m)), rb_b[m])
    ir.emit("  br label %pd1_s\npd1_w4:")
    t4 = ir.isub(tid, "128")
    ir.emit(f"  br i1 {ir.icmp('ult', t4, '20')}, label %pd1_s2, label %pd1_s\npd1_s2:")
    mi4 = ir.ilshr(t4, "2"); ci4 = ir.iand(t4, "3"); m4_4 = ir.ishl(mi4, "2")
    a2_4 = [ir.ld_s(ir.iadd(str(5556 + j), m4_4)) for j in range(4)]
    ir.st_s(ir.iadd("320", t4), ir.dot4(a2_4, load_sym_row_c(ci4, 18, f32_lit(2.0), f32_lit(S2), 1)))
    ir.emit("  br label %pd1_s\npd1_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pd2, label %done\npd2:")
    invp_2 = ir.ld_s_const(5555)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '12')}, label %pd2_x1, label %pd2_x2\npd2_x1:")
    mx1 = ir.ilshr(tid, "2"); cx1 = ir.iand(tid, "3"); m4x = ir.ishl(mx1, "2")
    da1_v = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(192 + j), m4x)), ir.ld_s(ir.iadd(str(204 + j), m4x))), ir.ld_s(ir.iadd(str(216 + j), m4x))) for j in range(4)]
    w1_r = [ir.ld_s(ir.iadd(str(5312 + j), ir.ishl(cx1, "2"))) for j in range(4)]
    dx1_v = ir.dot4(da1_v, w1_r)
    st_dm_dyn(ir.iadd("12", tid), ir.fmul(dx1_v, invp_2))
    dp_x1 = ir.fmul(dx1_v, ir.fmul(ld_ms_dyn(ir.iadd("8", tid)), invp_2))
    ir.emit("  br label %pd2_m\npd2_x2:")
    tx2 = ir.isub(tid, "12"); mi2 = ir.ilshr(tx2, "2"); kx2 = ir.iand(tx2, "3"); m4_2 = ir.ishl(mi2, "2")
    db0 = ld_dds_c(48); db1 = ir.fmul(f32_lit(S3), ld_dds_c(49)); db2 = ir.fmul(f32_lit(S3), ld_dds_c(50)); db3 = ld_dds_c(51)
    ppm = ir.ld_s(ir.iadd("286", mi2)); pqm = ir.ld_s(ir.iadd("291", mi2)); qqm = ir.ld_s(ir.iadd("296", mi2))
    dpm = ir.fma(db2, qqm, ir.fma(ir.fmul(f32_lit(2.0), db1), pqm, ir.fma(ir.fmul(f32_lit(3.0), db0), ppm, ir.ld_s(ir.iadd("276", mi2)))))
    dqm_v = ir.fma(ir.fmul(f32_lit(3.0), db3), qqm, ir.fma(ir.fmul(f32_lit(2.0), db2), pqm, ir.fma(db1, ppm, ir.ld_s(ir.iadd("281", mi2)))))
    da2_v = [ir.fma(dqm_v, ir.ld_s_const(5344 + j * 2 + 1), ir.fma(dpm, ir.ld_s_const(5344 + j * 2), ir.ld_s(ir.iadd(str(320 + j), m4_2)))) for j in range(4)]
    w2_r = [ir.ld_s(ir.iadd(str(5328 + j), ir.ishl(kx2, "2"))) for j in range(4)]
    dx2_v = ir.dot4(da2_v, w2_r)
    st_dm_dyn(ir.iadd("24", tx2), ir.fmul(dx2_v, invp_2))
    dp_x2 = ir.fmul(dx2_v, ir.fmul(ld_ms_dyn(ir.iadd("20", tx2)), invp_2))
    ir.emit("  br label %pd2_m\npd2_m:")
    dp_l = ir.tmp("dpl"); ir.emit(f"  {dp_l} = phi float [ {dp_x1}, %pd2_x1 ], [ {dp_x2}, %pd2_x2 ]")
    dp_tot = ir.shfl_sum32(dp_l)
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %pd2_dm1, label %done\npd2_dm1:")
    st_dm_c(1, ir.fmul(ir.fma(ir.fneg(dp_tot), invp_2, ld_dds_c(61)), ir.fmul(f32_lit(0.5), invp_2)))
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), 768, smem_bytes


def emit_tr_m2_p20(fn_name: str, bx: int = 768) -> Tuple[str, int, int]:
    """Pass-20 `m2_fwd_atom` (bx=768 ks=8 OR bx=384 ks=4 <8 x half>).
    - Shfl Phase A (eliminates 20.5 KB SMEM dump + `pa_r1` + `pa_s1` barrier!)
    - Preloads `b0, b1, b2, w3, b3, div0, divp, te[8]` in `pa_const` -> ZERO global loads in Phase B & C!
    - Compact 5.8 KB SMEM!
    """
    assert bx in (384, 768)
    g_sz = 128 if bx == 768 else 64
    nw_g = g_sz // 32   # 4 or 2
    nw_sh = 2 if nw_g == 4 else 1
    # SMEM layout (1440 floats = 5,760 B):
    # [0..575]    Phase C/D scratch (same offsets as :v4!)
    # [576..671]  b0[96], [672..767] b1[96], [768..863] b2[96], [864..959] w3[96]
    # [960] b3, [961] div0, [962] divp, [963..970] te[8]
    # [976..1015] wa1(16), wa2+I(16), wp2(8)
    # [1016..1085] mean[70], [1086..1155] inv_std[70]
    # [1156..1195] moments[40]
    # [1196..1207] a1[3,4], [1208..1217] p[5],q[5], [1218..1219] inv0,invp
    # [1220..1239] a2[5,4], [1240..1251] Q0,Q1, [1252..1275] qv[8,3]
    # [1280..1439] s_part[40, nw_g]
    smem_bytes = 1440 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %wT",
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %u",
        "ptr addrspace(1) readonly %chi", "ptr addrspace(1) readonly %b2",
        "ptr addrspace(1) readonly %ephi", "ptr addrspace(1) readonly %ltype",
        "ptr addrspace(1) readonly %div0", "ptr addrspace(1) readonly %divp",
        "ptr addrspace(1) readonly %inv0", "ptr addrspace(1) readonly %invp",
        "ptr addrspace(1) readonly %mean", "ptr addrspace(1) readonly %inv_std",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %desc",
        "ptr addrspace(1) writeonly %fc", "ptr addrspace(1) writeonly %y_atom",
        "ptr addrspace(1) writeonly %dm", "i32 %N", "i32 %E",
    ], maxntidx=bx)
    tid = ir.tid_x(); atom = ir.ctaid_x(); zero = f32_lit(0.0)
    a64 = ir.sext64(atom); E64 = ir.sext64("%E"); a40 = ir.imul(a64, "40", "i64")
    mom_end = 4 * g_sz  # 512 or 256

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(mom_end))}, label %pa_mom, label %pa_const")
    ir.emit("pa_mom:")
    eb_m = ir.ld_g("%row_ptr", a64, "i32", 4); ee_m = ir.ld_g("%row_ptr", ir.iadd(a64, "1", "i64"), "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(2 * g_sz))}, label %pa_lo_chk, label %pa_hi_chk")
    ir.emit("pa_lo_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %pa_g0, label %pa_g1")

    def emit_shfl_store(tag, ch_base, vals, ln_in):
        wloc = ir.ilshr(ln_in, "5"); lane_l = ir.iand(ln_in, "31")
        sums = [ir.shfl_sum32(v) for v in vals]
        ir.emit(f"  br i1 {ir.icmp('eq', lane_l, '0')}, label %{tag}_st, label %pa_s0")
        ir.emit(f"{tag}_st:")
        base = ir.iadd(str(1280 + ch_base * nw_g), wloc)
        for c, sv in enumerate(sums):
            ir.st_s(base if c == 0 else ir.iadd(base, str(c * nw_g)), sv)
        ir.emit("  br label %pa_s0")

    # g0: s0[0..7]
    ir.emit("pa_g0:")
    es0 = ir.iadd(eb_m, tid)
    ir.emit("  br label %pa_g0_lp")
    ir.emit("pa_g0_lp:")
    e0 = ir.tmp("e0"); e0n = ir.tmp("e0n")
    a0p = [ir.tmp(f"a0p{c}") for c in range(8)]; a0n = [ir.tmp(f"a0n{c}") for c in range(8)]
    ir.emit(f"  {e0} = phi i32 [ {es0}, %pa_g0 ], [ {e0n}, %pa_g0_b ]")
    for c in range(8): ir.emit(f"  {a0p[c]} = phi float [ {zero}, %pa_g0 ], [ {a0n[c]}, %pa_g0_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e0, ee_m)}, label %pa_g0_b, label %pa_g0_fin")
    ir.emit("pa_g0_b:")
    ep0 = ir.ishl(ir.sext64(e0), "4", "i64")
    ph0 = list(ir.ld_g4("%ephi", ep0)) + list(ir.ld_g4("%ephi", ir.iadd(ep0, "4", "i64")))
    for c in range(8): ir.emit(f"  {a0n[c]} = fadd float {a0p[c]}, {ph0[c]}")
    ir.emit(f"  {e0n} = add nuw nsw i32 {e0}, {g_sz}\n  br label %pa_g0_lp")
    ir.emit("pa_g0_fin:")
    emit_shfl_store("g0", 0, a0p, tid)

    # g1: a1[3,4] -> ch 8..19
    ir.emit("pa_g1:")
    ln1 = ir.isub(tid, str(g_sz)); es1 = ir.iadd(eb_m, ln1)
    ir.emit("  br label %pa_g1_lp")
    ir.emit("pa_g1_lp:")
    e1 = ir.tmp("e1"); e1n = ir.tmp("e1n")
    a1p = [ir.tmp(f"a1p{c}") for c in range(12)]; a1n = [ir.tmp(f"a1n{c}") for c in range(12)]
    ir.emit(f"  {e1} = phi i32 [ {es1}, %pa_g1 ], [ {e1n}, %pa_g1_b ]")
    for c in range(12): ir.emit(f"  {a1p[c]} = phi float [ {zero}, %pa_g1 ], [ {a1n[c]}, %pa_g1_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e1, ee_m)}, label %pa_g1_b, label %pa_g1_fin")
    ir.emit("pa_g1_b:")
    e1_64 = ir.sext64(e1); ch1 = ir.ld_g("%chi", e1_64)
    ph1 = ir.ld_g4("%ephi", ir.ishl(e1_64, "4", "i64"))
    u1 = (ir.ld_g("%u", e1_64), ir.ld_g("%u", ir.iadd(E64, e1_64, "i64")), ir.ld_g("%u", ir.iadd(ir.imul("2", E64, "i64"), e1_64, "i64")))
    for o in range(4):
        pc1 = ir.fmul(ph1[o], ch1)
        for m in range(3): ir.emit(f"  {a1n[m*4+o]} = call float @llvm.fma.f32(float {u1[m]}, float {pc1}, float {a1p[m*4+o]})")
    ir.emit(f"  {e1n} = add nuw nsw i32 {e1}, {g_sz}\n  br label %pa_g1_lp")
    ir.emit("pa_g1_fin:")
    emit_shfl_store("g1", 8, a1p, ln1)

    ir.emit("pa_hi_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(3 * g_sz))}, label %pa_g2, label %pa_g3")

    # g2: a2 m=0,1,2 -> ch 20..31
    ir.emit("pa_g2:")
    ln2 = ir.isub(tid, str(2 * g_sz)); es2 = ir.iadd(eb_m, ln2)
    ir.emit("  br label %pa_g2_lp")
    ir.emit("pa_g2_lp:")
    e2 = ir.tmp("e2"); e2n = ir.tmp("e2n")
    a2p = [ir.tmp(f"a2p{c}") for c in range(12)]; a2n = [ir.tmp(f"a2n{c}") for c in range(12)]
    ir.emit(f"  {e2} = phi i32 [ {es2}, %pa_g2 ], [ {e2n}, %pa_g2_b ]")
    for c in range(12): ir.emit(f"  {a2p[c]} = phi float [ {zero}, %pa_g2 ], [ {a2n[c]}, %pa_g2_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e2, ee_m)}, label %pa_g2_b, label %pa_g2_fin")
    ir.emit("pa_g2_b:")
    e2_64 = ir.sext64(e2); ch2 = ir.ld_g("%chi", e2_64)
    ph2 = ir.ld_g4("%ephi", ir.ishl(e2_64, "4", "i64"))
    pc2 = [ir.fmul(ph2[o], ch2) for o in range(4)]
    for m in range(3):
        b2v = ir.ld_g("%b2", e2_64 if m == 0 else ir.iadd(ir.imul(str(m), E64, "i64"), e2_64, "i64"))
        for o in range(4): ir.emit(f"  {a2n[m*4+o]} = call float @llvm.fma.f32(float {b2v}, float {pc2[o]}, float {a2p[m*4+o]})")
    ir.emit(f"  {e2n} = add nuw nsw i32 {e2}, {g_sz}\n  br label %pa_g2_lp")
    ir.emit("pa_g2_fin:")
    emit_shfl_store("g2", 20, a2p, ln2)

    # g3: a2 m=3,4 -> ch 32..39
    ir.emit("pa_g3:")
    ln3 = ir.isub(tid, str(3 * g_sz)); es3 = ir.iadd(eb_m, ln3)
    ir.emit("  br label %pa_g3_lp")
    ir.emit("pa_g3_lp:")
    e3 = ir.tmp("e3"); e3n = ir.tmp("e3n")
    a3p = [ir.tmp(f"a3p{c}") for c in range(8)]; a3n = [ir.tmp(f"a3n{c}") for c in range(8)]
    ir.emit(f"  {e3} = phi i32 [ {es3}, %pa_g3 ], [ {e3n}, %pa_g3_b ]")
    for c in range(8): ir.emit(f"  {a3p[c]} = phi float [ {zero}, %pa_g3 ], [ {a3n[c]}, %pa_g3_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e3, ee_m)}, label %pa_g3_b, label %pa_g3_fin")
    ir.emit("pa_g3_b:")
    e3_64 = ir.sext64(e3); ch3 = ir.ld_g("%chi", e3_64)
    ph3 = ir.ld_g4("%ephi", ir.ishl(e3_64, "4", "i64"))
    pc3 = [ir.fmul(ph3[o], ch3) for o in range(4)]
    for mi, m in enumerate((3, 4)):
        b2v = ir.ld_g("%b2", ir.iadd(ir.imul(str(m), E64, "i64"), e3_64, "i64"))
        for o in range(4): ir.emit(f"  {a3n[mi*4+o]} = call float @llvm.fma.f32(float {b2v}, float {pc3[o]}, float {a3p[mi*4+o]})")
    ir.emit(f"  {e3n} = add nuw nsw i32 {e3}, {g_sz}\n  br label %pa_g3_lp")
    ir.emit("pa_g3_fin:")
    emit_shfl_store("g3", 32, a3p, ln3)

    # pa_const: 256t (bx=768) or 128t (bx=384) -> preload b0,b1,b2,w3,b3,div0,divp,te,wa,mean,inv_std,inv0,invp!
    ir.emit("pa_const:")
    ct = ir.isub(tid, str(mom_end)); ct64 = ir.zext64(ct)
    ir.emit(f"  br i1 {ir.icmp('ult', ct, '96')}, label %pc_bw, label %pc_aux")
    ir.emit("pc_bw:")
    ir.st_s(ct, zero)
    ir.st_s(ir.iadd("576", ct), ir.ld_g("%theta", ir.iadd(str(OFF_B0), ct64, "i64")))
    ir.st_s(ir.iadd("672", ct), ir.ld_g("%theta", ir.iadd(str(OFF_B1), ct64, "i64")))
    ir.st_s(ir.iadd("768", ct), ir.ld_g("%theta", ir.iadd(str(OFF_B2), ct64, "i64")))
    ir.st_s(ir.iadd("864", ct), ir.ld_g("%theta", ir.iadd(str(OFF_W3), ct64, "i64")))
    if bx == 384:
        # ct 0..69 also load mean & inv_std!
        ir.emit(f"  br i1 {ir.icmp('ult', ct, '70')}, label %pc_m384, label %pa_s0")
        ir.emit("pc_m384:")
        ir.st_s(ir.iadd("1016", ct), ir.ld_g("%mean", ct64)); ir.st_s(ir.iadd("1086", ct), ir.ld_g("%inv_std", ct64))
        ir.emit("  br label %pa_s0")
    else:
        ir.emit("  br label %pa_s0")

    ir.emit("pc_aux:")
    if bx == 384:
        # ct 96..127 (32t): load wa(40: u & u+32), te(8), b3/div0/divp/inv0/invp!
        u32 = ir.isub(ct, "96")
        def ld_wa_elem(idx_i32):
            is_w1 = ir.icmp("ult", idx_i32, "16"); is_w2 = ir.icmp("ult", idx_i32, "32")
            th_off = ir.sel(is_w1, ir.iadd(str(OFF_WA1), idx_i32), ir.sel(is_w2, ir.iadd(str(OFF_WA2), ir.isub(idx_i32, "16")), ir.iadd(str(OFF_WP2), ir.isub(idx_i32, "32")), "i32"), "i32")
            wv = ir.ld_g("%theta", ir.zext64(th_off))
            loc16 = ir.iand(idx_i32, "15"); add1 = ir.iand(is_w2, ir.icmp("eq", ir.ilshr(loc16, "2"), ir.iand(loc16, "3")), "i1")
            ir.st_s(ir.iadd("976", idx_i32), ir.sel(add1, ir.fadd(wv, f32_lit(1.0)), wv))
        ld_wa_elem(u32)
        ir.emit(f"  br i1 {ir.icmp('ult', u32, '8')}, label %pc_u8, label %pc_u16")
        ir.emit("pc_u8:")
        ld_wa_elem(ir.iadd("32", u32))
        ltv = ir.ld_g("%ltype", a64, "i32", 4); te_b = ir.iadd(str(OFF_TE), ir.imul(ir.sext64(ltv), "8", "i64"), "i64")
        ir.st_s(ir.iadd("963", u32), ir.ld_g("%theta", ir.iadd(te_b, ir.zext64(u32), "i64")))
        ir.emit("  br label %pa_s0")
        ir.emit("pc_u16:")
        ir.emit(f"  br i1 {ir.icmp('eq', u32, '8')}, label %pc_sc, label %pa_s0")
        ir.emit("pc_sc:")
        ir.st_s("960", ir.ld_g("%theta", str(OFF_B3)))
        ir.st_s("961", ir.ld_g("%div0", a64)); ir.st_s("962", ir.ld_g("%divp", a64))
        ir.st_s("1218", ir.ld_g("%inv0", a64)); ir.st_s("1219", ir.ld_g("%invp", a64))
        ir.emit("  br label %pa_s0")
    else:
        # ct 96..255 (160t): 96..135=wa(40), 136..205=mean/inv_std(70), 206..213=te(8), 214=sc(5)
        ir.emit(f"  br i1 {ir.icmp('ult', ct, '136')}, label %pc_w, label %pc_m_chk")
        ir.emit("pc_w:")
        wk = ir.isub(ct, "96")
        is_w1 = ir.icmp("ult", wk, "16"); is_w2 = ir.icmp("ult", wk, "32")
        th_off = ir.sel(is_w1, ir.iadd(str(OFF_WA1), wk), ir.sel(is_w2, ir.iadd(str(OFF_WA2), ir.isub(wk, "16")), ir.iadd(str(OFF_WP2), ir.isub(wk, "32")), "i32"), "i32")
        wv = ir.ld_g("%theta", ir.zext64(th_off))
        loc16 = ir.iand(wk, "15"); add1 = ir.iand(is_w2, ir.icmp("eq", ir.ilshr(loc16, "2"), ir.iand(loc16, "3")), "i1")
        ir.st_s(ir.iadd("976", wk), ir.sel(add1, ir.fadd(wv, f32_lit(1.0)), wv))
        ir.emit("  br label %pa_s0")
        ir.emit("pc_m_chk:")
        ir.emit(f"  br i1 {ir.icmp('ult', ct, '206')}, label %pc_m, label %pc_te_chk")
        ir.emit("pc_m:")
        mk = ir.isub(ct, "136"); mk64 = ir.zext64(mk)
        ir.st_s(ir.iadd("1016", mk), ir.ld_g("%mean", mk64)); ir.st_s(ir.iadd("1086", mk), ir.ld_g("%inv_std", mk64))
        ir.emit("  br label %pa_s0")
        ir.emit("pc_te_chk:")
        ir.emit(f"  br i1 {ir.icmp('ult', ct, '214')}, label %pc_te, label %pc_sc_chk")
        ir.emit("pc_te:")
        tk = ir.isub(ct, "206")
        ltv = ir.ld_g("%ltype", a64, "i32", 4); te_b = ir.iadd(str(OFF_TE), ir.imul(ir.sext64(ltv), "8", "i64"), "i64")
        ir.st_s(ir.iadd("963", tk), ir.ld_g("%theta", ir.iadd(te_b, ir.zext64(tk), "i64")))
        ir.emit("  br label %pa_s0")
        ir.emit("pc_sc_chk:")
        ir.emit(f"  br i1 {ir.icmp('eq', ct, '214')}, label %pc_sc, label %pa_s0")
        ir.emit("pc_sc:")
        ir.st_s("960", ir.ld_g("%theta", str(OFF_B3)))
        ir.st_s("961", ir.ld_g("%div0", a64)); ir.st_s("962", ir.ld_g("%divp", a64))
        ir.st_s("1218", ir.ld_g("%inv0", a64)); ir.st_s("1219", ir.ld_g("%invp", a64))
        ir.emit("  br label %pa_s0")

    ir.emit("pa_s0:")
    ir.syncthreads()

    # ---- PHASE B1 (NO pa_r1, NO pa_s1! Inline 2- or 4-way sum + pb1_w3 writes moments!) ----
    a72 = ir.imul(a64, "72", "i64"); a864 = ir.imul(a64, "864", "i64")
    def ld_part_sum(ch_i):
        pb = ir.iadd("1280", ir.ishl(ch_i, str(nw_sh)))
        if nw_g == 2:
            return ir.fadd(ir.ld_s(pb), ir.ld_s(ir.iadd(pb, "1")))
        return ir.fadd(ir.fadd(ir.ld_s(pb), ir.ld_s(ir.iadd(pb, "1"))), ir.fadd(ir.ld_s(ir.iadd(pb, "2")), ir.ld_s(ir.iadd(pb, "3"))))
    def ld_ms_dyn(ch_i): return ir.ld_s(ir.iadd("1156", ch_i))
    def st_desc_c(col, val):
        nv = ir.fmul(ir.fsub(val, ir.ld_s_const(1016 + col)), ir.ld_s_const(1086 + col))
        ir.st_s(str(col), nv); ir.st_g("%desc", a72 if col == 0 else ir.iadd(a72, str(col), "i64"), nv)
    def st_desc_dyn(col_i, val):
        nv = ir.fmul(ir.fsub(val, ir.ld_s(ir.iadd("1016", col_i))), ir.ld_s(ir.iadd("1086", col_i)))
        ir.st_s(col_i, nv); ir.st_g("%desc", ir.iadd(a72, ir.zext64(col_i), "i64"), nv)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '160')}, label %pb1, label %pb1_s")
    ir.emit("pb1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pb1_lo, label %pb1_hi")
    ir.emit("pb1_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pb1_w0, label %pb1_w1")
    ir.emit("pb1_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '12')}, label %pb1_a1, label %pb1_s")
    ir.emit("pb1_a1:")
    invp_b0 = ir.ld_s_const(1219); m_a1 = ir.ilshr(tid, "2"); c_a1 = ir.iand(tid, "3")
    w1_col = [ir.ld_s(ir.iadd(str(976 + r * 4), c_a1)) for r in range(4)]
    m1_b = ir.iadd("8", ir.ishl(m_a1, "2"))
    xm1 = [ir.fmul(ld_part_sum(m1_b if r == 0 else ir.iadd(m1_b, str(r))), invp_b0) for r in range(4)]
    ir.st_s(ir.iadd("1196", tid), ir.dot4(xm1, w1_col))
    ir.emit("  br label %pb1_s")
    ir.emit("pb1_w1:")
    m_a2 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', m_a2, '5')}, label %pb1_a2, label %pb1_s")
    ir.emit("pb1_a2:")
    invp_b1 = ir.ld_s_const(1219)
    wp0_b = [ir.ld_s_const(1008 + r * 2) for r in range(4)]; wp1_b = [ir.ld_s_const(1008 + r * 2 + 1) for r in range(4)]
    m2_b = ir.iadd("20", ir.ishl(m_a2, "2"))
    xm2 = [ir.fmul(ld_part_sum(m2_b if k == 0 else ir.iadd(m2_b, str(k))), invp_b1) for k in range(4)]
    a2m = _align4_s(ir, xm2, 992)
    a2_s = ir.iadd("1220", ir.ishl(m_a2, "2"))
    for k in range(4): ir.st_s(a2_s if k == 0 else ir.iadd(a2_s, str(k)), a2m[k])
    ir.st_s(ir.iadd("1208", m_a2), ir.dot4(a2m, wp0_b)); ir.st_s(ir.iadd("1213", m_a2), ir.dot4(a2m, wp1_b))
    ir.emit("  br label %pb1_s")
    ir.emit("pb1_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pb1_w2, label %pb1_w34")
    ir.emit("pb1_w2:")
    w2_i = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', w2_i, '10')}, label %pb1_w2_go, label %pb1_s")
    ir.emit("pb1_w2_go:")
    ir.emit(f"  br i1 {ir.icmp('ult', w2_i, '8')}, label %pb1_s0, label %pb1_div_chk")
    ir.emit("pb1_s0:")
    st_desc_dyn(w2_i, ir.fmul(ld_part_sum(w2_i), ir.ld_s_const(1218)))
    st_desc_dyn(ir.iadd("62", w2_i), ir.ld_s(ir.iadd("963", w2_i)))
    ir.emit("  br label %pb1_s")
    ir.emit("pb1_div_chk:")
    ir.emit(f"  br i1 {ir.icmp('eq', w2_i, '8')}, label %pb1_d0, label %pb1_d1")
    ir.emit("pb1_d0:"); st_desc_c(60, ir.ld_s_const(961)); ir.emit("  br label %pb1_s")
    ir.emit("pb1_d1:"); st_desc_c(61, ir.ld_s_const(962)); ir.emit("  br label %pb1_s")
    ir.emit("pb1_w34:")
    mc_i = ir.isub(tid, "96")
    ir.emit(f"  br i1 {ir.icmp('ult', mc_i, '40')}, label %pb1_mst, label %pb1_s")
    ir.emit("pb1_mst:")
    mtot = ld_part_sum(mc_i)
    ir.st_s(ir.iadd("1156", mc_i), mtot)
    ir.st_g("%moments", ir.iadd(a40, ir.zext64(mc_i), "i64"), mtot)
    ir.emit("  br label %pb1_s")
    ir.emit("pb1_s:")
    ir.syncthreads()

    # ---- PHASE B2 ----
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pb2, label %pb2_s")
    ir.emit("pb2:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pb2_lo, label %pb2_hi")
    ir.emit("pb2_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pb2_w0, label %pb2_w1")
    ir.emit("pb2_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '4')}, label %pb2_b2, label %pb2_s")
    ir.emit("pb2_b2:")
    pv = [ir.ld_s_const(1208 + m) for m in range(5)]; qv = [ir.ld_s_const(1213 + m) for m in range(5)]
    ic0 = ir.icmp("eq", tid, "0"); ic1 = ir.icmp("eq", tid, "1"); ic2 = ir.icmp("eq", tid, "2"); ic3 = ir.icmp("eq", tid, "3")
    vA = [ir.sel(ic3, qv[m], pv[m]) for m in range(5)]; vB = [ir.sel(ir.ior(ic2, ic3, "i1"), qv[m], pv[m]) for m in range(5)]; vC = [ir.sel(ir.icmp("ne", tid, "0"), qv[m], pv[m]) for m in range(5)]
    st_desc_dyn(ir.iadd("48", tid), ir.fmul(ir.sel(ir.ior(ic1, ic2, "i1"), f32_lit(S3), f32_lit(1.0)), _b222_T_ir(ir, vA, vB, vC)))
    ir.emit("  br label %pb2_s")
    ir.emit("pb2_w1:")
    pr_i = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', pr_i, '8')}, label %pb2_pr, label %pb2_s")
    ir.emit("pb2_pr:")
    b_pr = ir.ilshr(pr_i, "2"); c_pr = ir.iand(pr_i, "3"); is_b0 = ir.icmp("eq", b_pr, "0")
    pr_base = ir.sel(is_b0, "1208", "1213", "i32")
    pr = [ir.ld_s(pr_base if m == 0 else ir.iadd(pr_base, str(m))) for m in range(5)]
    Q00 = ir.fma(f32_lit(-INV_S6), pr[2], ir.fmul(f32_lit(INV_S2), pr[4])); Q11 = ir.fma(f32_lit(-INV_S6), pr[2], ir.fmul(f32_lit(-INV_S2), pr[4]))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pr[2]); Q01 = ir.fmul(f32_lit(INV_S2), pr[0]); Q12 = ir.fmul(f32_lit(INV_S2), pr[1]); Q02 = ir.fmul(f32_lit(INV_S2), pr[3])
    ax = ir.ld_s(ir.iadd("1196", c_pr)); ay = ir.ld_s(ir.iadd("1200", c_pr)); az = ir.ld_s(ir.iadd("1204", c_pr))
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    st_desc_dyn(ir.iadd("52", pr_i), ir.dot3(qx, qy, qz, qx, qy, qz))
    qs0 = ir.iadd("1252", ir.imul(pr_i, "3"))
    ir.st_s(qs0, qx); ir.st_s(ir.iadd(qs0, "1"), qy); ir.st_s(ir.iadd(qs0, "2"), qz)
    ir.emit(f"  br i1 {ir.icmp('eq', c_pr, '0')}, label %pb2_stQ, label %pb2_s")
    ir.emit("pb2_stQ:")
    qb = ir.sel(is_b0, "1240", "1246", "i32")
    for idx_q, vq in enumerate((Q00, Q11, Q22, Q01, Q12, Q02)): ir.st_s(qb if idx_q == 0 else ir.iadd(qb, str(idx_q)), vq)
    ir.emit("  br label %pb2_s")
    ir.emit("pb2_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pb2_w2, label %pb2_w3")
    ir.emit("pb2_w2:")
    pk = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', pk, '10')}, label %pb2_g12, label %pb2_s")
    ir.emit("pb2_g12:")
    ci_k = ir.sel(ir.icmp("ult", pk, "4"), "0", ir.sel(ir.icmp("ult", pk, "7"), "1", ir.sel(ir.icmp("ult", pk, "9"), "2", "3", "i32"), "i32"), "i32")
    cj_k = ir.sel(ir.icmp("ult", pk, "4"), pk, ir.sel(ir.icmp("ult", pk, "7"), ir.isub(pk, "3"), ir.sel(ir.icmp("eq", pk, "7"), "2", "3", "i32"), "i32"), "i32")
    sc_g = ir.sel(ir.icmp("eq", ci_k, cj_k), f32_lit(1.0), f32_lit(S2))
    a1i = [ir.ld_s(ir.iadd(str(1196 + m * 4), ci_k)) for m in range(3)]; a1j = [ir.ld_s(ir.iadd(str(1196 + m * 4), cj_k)) for m in range(3)]
    st_desc_dyn(ir.iadd("8", pk), ir.fmul(sc_g, ir.dot3(a1i[0], a1i[1], a1i[2], a1j[0], a1j[1], a1j[2])))
    g2v = zero
    for m in range(5): g2v = ir.fma(ir.ld_s(ir.iadd(str(1220 + m * 4), ci_k)), ir.ld_s(ir.iadd(str(1220 + m * 4), cj_k)), g2v)
    st_desc_dyn(ir.iadd("18", pk), ir.fmul(sc_g, g2v))
    ir.emit("  br label %pb2_s")
    ir.emit("pb2_w3:")
    pb_t = ir.isub(tid, "96")
    ir.emit(f"  br i1 {ir.icmp('ult', pb_t, '20')}, label %pb2_b112, label %pb2_s")
    ir.emit("pb2_b112:")
    pk3 = ir.ilshr(pb_t, "1"); b3 = ir.iand(pb_t, "1")
    ci3 = ir.sel(ir.icmp("ult", pk3, "4"), "0", ir.sel(ir.icmp("ult", pk3, "7"), "1", ir.sel(ir.icmp("ult", pk3, "9"), "2", "3", "i32"), "i32"), "i32")
    cj3 = ir.sel(ir.icmp("ult", pk3, "4"), pk3, ir.sel(ir.icmp("ult", pk3, "7"), ir.isub(pk3, "3"), ir.sel(ir.icmp("eq", pk3, "7"), "2", "3", "i32"), "i32"), "i32")
    sc_bv = ir.sel(ir.icmp("eq", ci3, cj3), f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2))
    p_o3 = ir.sel(ir.icmp("eq", b3, "0"), "1208", "1213", "i32")
    pr_p = [ir.ld_s(p_o3 if m == 0 else ir.iadd(p_o3, str(m))) for m in range(5)]
    Qp00 = ir.fma(f32_lit(-INV_S6), pr_p[2], ir.fmul(f32_lit(INV_S2), pr_p[4])); Qp11 = ir.fma(f32_lit(-INV_S6), pr_p[2], ir.fmul(f32_lit(-INV_S2), pr_p[4]))
    Qp22 = ir.fmul(f32_lit(2.0 * INV_S6), pr_p[2]); Qp01 = ir.fmul(f32_lit(INV_S2), pr_p[0]); Qp12 = ir.fmul(f32_lit(INV_S2), pr_p[1]); Qp02 = ir.fmul(f32_lit(INV_S2), pr_p[3])
    a1i3 = [ir.ld_s(ir.iadd(str(1196 + m * 4), ci3)) for m in range(3)]; a1j3 = [ir.ld_s(ir.iadd(str(1196 + m * 4), cj3)) for m in range(3)]
    qpx = ir.dot3(Qp00, Qp01, Qp02, a1j3[0], a1j3[1], a1j3[2]); qpy = ir.dot3(Qp01, Qp11, Qp12, a1j3[0], a1j3[1], a1j3[2]); qpz = ir.dot3(Qp02, Qp12, Qp22, a1j3[0], a1j3[1], a1j3[2])
    st_desc_dyn(ir.iadd("28", pb_t), ir.fmul(sc_bv, ir.dot3(a1i3[0], a1i3[1], a1i3[2], qpx, qpy, qpz)))
    ir.emit("  br label %pb2_s")
    ir.emit("pb2_s:")
    ir.syncthreads()

    # ---- PHASE C (ZERO global loads for biases/w3/b3!) ----
    c_ch, ks_c, is_c96, mv1, _ = _emit_mv_helpers(ir, bx, tid, zero)
    c_ch64 = ir.zext64(c_ch)
    def st_fc3(slot_base, v0, v1, v2):
        for si, v in ((slot_base, v0), (slot_base + 1, v1), (slot_base + 2, v2)):
            ir.st_g("%fc", ir.iadd(a864, ir.iadd(str(si * 96), c_ch64, "i64"), "i64"), v)

    z0_s = mv1(WTH_W0, 0)
    ir.emit(f"  br i1 {is_c96}, label %l0_a, label %l0_s")
    ir.emit("l0_a:")
    h0_v, ds0_v, dds0_v = ir.silu_d_dd(ir.fadd(z0_s, ir.ld_s(ir.iadd("576", c_ch))))
    ir.st_s(ir.iadd("96", c_ch), h0_v); ir.st_s(ir.iadd("384", c_ch), ds0_v); st_fc3(0, h0_v, ds0_v, dds0_v)
    ir.emit("  br label %l0_s")
    ir.emit("l0_s:")
    h0_r = ir.tmp("h0r"); ir.emit(f"  {h0_r} = phi float [ {h0_v}, %l0_a ], [ {zero}, %pb2_s ]")
    ir.syncthreads()

    z1_s = mv1(WTH_W1, 96)
    ir.emit(f"  br i1 {is_c96}, label %l1_a, label %l1_s")
    ir.emit("l1_a:")
    s1_v, ds1_v, dds1_v = ir.silu_d_dd(ir.fadd(z1_s, ir.ld_s(ir.iadd("672", c_ch))))
    h1_v = ir.fadd(h0_r, s1_v)
    ir.st_s(c_ch, h1_v); ir.st_s(ir.iadd("480", c_ch), ds1_v); st_fc3(3, h1_v, ds1_v, dds1_v)
    ir.emit("  br label %l1_s")
    ir.emit("l1_s:")
    h1_r = ir.tmp("h1r"); ir.emit(f"  {h1_r} = phi float [ {h1_v}, %l1_a ], [ {zero}, %l0_s ]")
    ir.syncthreads()

    z2_s = mv1(WTH_W2, 0)
    ir.emit(f"  br i1 {is_c96}, label %l2_a, label %l2_s")
    ir.emit("l2_a:")
    w3_v = ir.ld_s(ir.iadd("864", c_ch))
    s2_v, ds2_v, dds2_v = ir.silu_d_dd(ir.fadd(z2_s, ir.ld_s(ir.iadd("768", c_ch))))
    h2_v = ir.fadd(h1_r, s2_v)
    ir.st_s(ir.iadd("96", c_ch), ir.fmul(w3_v, ds2_v)); ir.st_s(ir.iadd("192", c_ch), ir.fmul(h2_v, w3_v)); st_fc3(6, h2_v, ds2_v, dds2_v)
    ir.emit("  br label %l2_s")
    ir.emit("l2_s:")
    w3_r = ir.tmp("w3r"); ir.emit(f"  {w3_r} = phi float [ {w3_v}, %l2_a ], [ {zero}, %l1_s ]")
    ir.syncthreads()

    b2_s_v = mv1(WTH_W2T, 96)
    ir.emit(f"  br i1 {is_c96}, label %b2_a, label %yr1_chk")
    ir.emit("b2_a:")
    dh1_v = ir.fadd(w3_r, b2_s_v); ir.st_s(c_ch, ir.fmul(dh1_v, ir.ld_s(ir.iadd("480", c_ch))))
    ir.emit("  br label %b2_s")
    ir.emit("yr1_chk:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('eq', ks_c, '1'), ir.icmp('ult', c_ch, '16'), 'i1')}, label %yr1, label %b2_s")
    ir.emit("yr1:")
    yb = ir.iadd("192", ir.imul(c_ch, "6"))
    ys6 = ir.fadd(ir.fadd(ir.ld_s(yb), ir.ld_s(ir.iadd(yb, "1"))), ir.fadd(ir.ld_s(ir.iadd(yb, "2")), ir.ld_s(ir.iadd(yb, "3"))))
    ir.st_s(ir.iadd("288", c_ch), ir.fadd(ys6, ir.fadd(ir.ld_s(ir.iadd(yb, "4")), ir.ld_s(ir.iadd(yb, "5")))))
    ir.emit("  br label %b2_s")
    ir.emit("b2_s:")
    dh1_r = ir.tmp("dh1r"); ir.emit(f"  {dh1_r} = phi float [ {dh1_v}, %b2_a ], [ {zero}, %yr1_chk ], [ {zero}, %yr1 ]")
    ir.syncthreads()

    b1_s_v = mv1(WTH_W1T, 0)
    ir.emit(f"  br i1 {is_c96}, label %b1_a, label %yr2_chk")
    ir.emit("b1_a:")
    dh0_v = ir.fadd(dh1_r, b1_s_v); ir.st_s(ir.iadd("96", c_ch), ir.fmul(dh0_v, ir.ld_s(ir.iadd("384", c_ch))))
    ir.emit("  br label %b1_s")
    ir.emit("yr2_chk:")
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '1')}, label %yr2, label %b1_s")
    ir.emit("yr2:")
    y16 = [ir.ld_s_const(288 + j) for j in range(16)]
    while len(y16) > 1: y16 = [ir.fadd(y16[i], y16[i + 1]) for i in range(0, len(y16), 2)]
    ir.st_g("%y_atom", a64, ir.fadd(ir.ld_s_const(960), y16[0]))
    ir.emit("  br label %b1_s")
    ir.emit("b1_s:")
    ir.syncthreads()

    b0_s_v = mv1(WTH_W0T, 96)
    ir.emit(f"  br i1 {ir.iand(is_c96, ir.icmp('ult', c_ch, '70'), 'i1')}, label %b0_st, label %pd_s0")
    ir.emit("b0_st:")
    ir.st_s(c_ch, b0_s_v)
    ir.emit("  br label %pd_s0")
    ir.emit("pd_s0:")
    ir.syncthreads()

    # ---- PHASE D (1 BARRIER!) ----
    a48 = ir.imul(a64, "48", "i64")
    def ld_dds_c(col): return ir.fmul(ir.ld_s_const(col), ir.ld_s_const(1086 + col))
    def ld_dds_dyn(col_i): return ir.fmul(ir.ld_s(col_i), ir.ld_s(ir.iadd("1086", col_i)))
    def st_dm_c(ch_i_c, val): ir.st_g("%dm", a48 if ch_i_c == 0 else ir.iadd(a48, str(ch_i_c), "i64"), val)
    def st_dm_dyn(ch_i, val): ir.st_g("%dm", ir.iadd(a48, ir.zext64(ch_i), "i64"), val)
    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    def load_sym_row_c(c_v, off0, diag_sc, off_sc, step=1, dyn_off=""):
        i0 = ir.icmp("eq", c_v, "0"); i1 = ir.icmp("eq", c_v, "1"); i2 = ir.icmp("eq", c_v, "2")
        row = []
        for col in range(4):
            ks_t = tri_cols[col]
            col_idx = ir.sel(i0, str(off0 + ks_t[0] * step), ir.sel(i1, str(off0 + ks_t[1] * step), ir.sel(i2, str(off0 + ks_t[2] * step), str(off0 + ks_t[3] * step), "i32"), "i32"), "i32")
            if dyn_off: col_idx = ir.iadd(col_idx, dyn_off)
            sc = ir.sel(i0, diag_sc if col == 0 else off_sc, ir.sel(i1, diag_sc if col == 1 else off_sc, ir.sel(i2, diag_sc if col == 2 else off_sc, diag_sc if col == 3 else off_sc)))
            row.append(ir.fmul(sc, ld_dds_dyn(col_idx)))
        return row
    def q_to_p(M00, M11, M22, M01, M12, M02):
        return [ir.fmul(M01, f32_lit(INV_S2)), ir.fmul(M12, f32_lit(INV_S2)),
                ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
                ir.fmul(M02, f32_lit(INV_S2)), ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2))]

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '160')}, label %pd1, label %pd1_s")
    ir.emit("pd1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pd1_lo, label %pd1_hi")
    ir.emit("pd1_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pd1_w0, label %pd1_w1")
    ir.emit("pd1_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '8')}, label %pd1_s0, label %pd1_s0m")
    ir.emit("pd1_s0:")
    inv0_d0 = ir.ld_s_const(1218); s0_v = ld_ms_dyn(tid); dx0_v = ld_dds_dyn(tid)
    st_dm_dyn(ir.iadd("4", tid), ir.fmul(dx0_v, inv0_d0))
    d0_c = ir.fmul(ir.fneg(ir.fmul(dx0_v, s0_v)), ir.fmul(inv0_d0, inv0_d0))
    ir.emit("  br label %pd1_s0m")
    ir.emit("pd1_s0m:")
    d0_m = ir.tmp("d0m"); ir.emit(f"  {d0_m} = phi float [ {d0_c}, %pd1_s0 ], [ {zero}, %pd1_w0 ]")
    d0_s = ir.fadd(d0_m, ir.shfl_xor_f32(d0_m, 1)); d0_s = ir.fadd(d0_s, ir.shfl_xor_f32(d0_s, 2)); d0_s = ir.fadd(d0_s, ir.shfl_xor_f32(d0_s, 4))
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %pd1_dm0, label %pd1_s")
    ir.emit("pd1_dm0:")
    st_dm_c(0, ir.fmul(ir.fadd(ld_dds_c(60), d0_s), ir.fmul(f32_lit(0.5), ir.ld_s_const(1218))))
    ir.emit("  br label %pd1_s")
    ir.emit("pd1_w1:")
    t1 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', t1, '12')}, label %pd1_g1, label %pd1_s")
    ir.emit("pd1_g1:")
    mg1 = ir.ilshr(t1, "2"); cg1 = ir.iand(t1, "3"); m4g = ir.ishl(mg1, "2")
    a1_m = [ir.ld_s(ir.iadd(str(1196 + j), m4g)) for j in range(4)]
    ir.st_s(ir.iadd("192", t1), ir.dot4(a1_m, load_sym_row_c(cg1, 8, f32_lit(2.0), f32_lit(S2), 1)))
    ir.emit("  br label %pd1_s")
    ir.emit("pd1_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pd1_w2, label %pd1_w34")
    ir.emit("pd1_w2:")
    pi_d = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', pi_d, '8')}, label %pd1_pr, label %pd1_prm")
    ir.emit("pd1_pr:")
    bi_d = ir.ilshr(pi_d, "2"); ci_d = ir.iand(pi_d, "3"); is_b0 = ir.icmp("eq", bi_d, "0")
    qb_d = ir.sel(is_b0, "1240", "1246", "i32")
    Q00 = ir.ld_s(qb_d); Q11 = ir.ld_s(ir.iadd(qb_d, "1")); Q22 = ir.ld_s(ir.iadd(qb_d, "2"))
    Q01 = ir.ld_s(ir.iadd(qb_d, "3")); Q12 = ir.ld_s(ir.iadd(qb_d, "4")); Q02 = ir.ld_s(ir.iadd(qb_d, "5"))
    qv_b = ir.iadd("1252", ir.imul(pi_d, "3"))
    qx = ir.ld_s(qv_b); qy = ir.ld_s(ir.iadd(qv_b, "1")); qz = ir.ld_s(ir.iadd(qv_b, "2"))
    ax_d = ir.ld_s(ir.iadd("1196", ci_d)); ay_d = ir.ld_s(ir.iadd("1200", ci_d)); az_d = ir.ld_s(ir.iadd("1204", ci_d))
    Cm_r = load_sym_row_c(ci_d, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, bi_d)
    dqc = ir.fmul(f32_lit(2.0), ld_dds_dyn(ir.iadd("52", pi_d)))
    a1_all = [[ir.ld_s_const(1196 + m * 4 + j) for j in range(4)] for m in range(3)]
    cx = ir.dot4(Cm_r, a1_all[0]); cy = ir.dot4(Cm_r, a1_all[1]); cz = ir.dot4(Cm_r, a1_all[2])
    tx = ir.fma(dqc, qx, cx); ty = ir.fma(dqc, qy, cy); tz = ir.fma(dqc, qz, cz)
    da1_b = ir.sel(is_b0, "204", "216", "i32")
    ir.st_s(ir.iadd(da1_b, ci_d), ir.dot3(Q00, Q01, Q02, tx, ty, tz))
    ir.st_s(ir.iadd(da1_b, ir.iadd("4", ci_d)), ir.dot3(Q01, Q11, Q12, tx, ty, tz))
    ir.st_s(ir.iadd(da1_b, ir.iadd("8", ci_d)), ir.dot3(Q02, Q12, Q22, tx, ty, tz))
    ux = ir.fma(f32_lit(0.5), cx, ir.fmul(dqc, qx)); uy = ir.fma(f32_lit(0.5), cy, ir.fmul(dqc, qy)); uz = ir.fma(f32_lit(0.5), cz, ir.fmul(dqc, qz))
    dqs = [ir.fmul(ux, ax_d), ir.fmul(uy, ay_d), ir.fmul(uz, az_d),
           ir.fma(ux, ay_d, ir.fmul(uy, ax_d)), ir.fma(uy, az_d, ir.fmul(uz, ay_d)), ir.fma(ux, az_d, ir.fmul(uz, ax_d))]
    ir.emit("  br label %pd1_prm")
    ir.emit("pd1_prm:")
    dq_ms = [ir.tmp(f"dqm{k}") for k in range(6)]
    for k in range(6): ir.emit(f"  {dq_ms[k]} = phi float [ {dqs[k]}, %pd1_pr ], [ {zero}, %pd1_w2 ]")
    qs6 = [ir.shfl_sum4(dq_ms[k]) for k in range(6)]
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', pi_d, '8'), ir.icmp('eq', ir.iand(pi_d, '3'), '0'), 'i1')}, label %pd1_qst, label %pd1_s")
    ir.emit("pd1_qst:")
    vpq = q_to_p(*qs6); dst_pq = ir.sel(ir.icmp("eq", pi_d, "0"), "276", "281", "i32")
    for m in range(5): ir.st_s(dst_pq if m == 0 else ir.iadd(dst_pq, str(m)), vpq[m])
    ir.emit("  br label %pd1_s")
    ir.emit("pd1_w34:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pd1_w3, label %pd1_w4")
    ir.emit("pd1_w3:")
    bk = ir.isub(tid, "96")
    ir.emit(f"  br i1 {ir.icmp('ult', bk, '3')}, label %pd1_b222, label %pd1_s")
    ir.emit("pd1_b222:")
    pv_2 = [ir.ld_s_const(1208 + m) for m in range(5)]; qv_2 = [ir.ld_s_const(1213 + m) for m in range(5)]
    bu = [ir.sel(ir.icmp("eq", bk, "2"), qv_2[m], pv_2[m]) for m in range(5)]
    bv = [ir.sel(ir.icmp("eq", bk, "0"), pv_2[m], qv_2[m]) for m in range(5)]
    bres = _b222_B_ir(ir, bu, bv); b_dst = ir.iadd("286", ir.imul(bk, "5"))
    for m in range(5): ir.st_s(b_dst if m == 0 else ir.iadd(b_dst, str(m)), bres[m])
    ir.emit("  br label %pd1_s")
    ir.emit("pd1_w4:")
    t4 = ir.isub(tid, "128")
    ir.emit(f"  br i1 {ir.icmp('ult', t4, '20')}, label %pd1_s2d, label %pd1_s")
    ir.emit("pd1_s2d:")
    mi4 = ir.ilshr(t4, "2"); ci4 = ir.iand(t4, "3"); m4_4 = ir.ishl(mi4, "2")
    a2_4 = [ir.ld_s(ir.iadd(str(1220 + j), m4_4)) for j in range(4)]
    ir.st_s(ir.iadd("320", t4), ir.dot4(a2_4, load_sym_row_c(ci4, 18, f32_lit(2.0), f32_lit(S2), 1)))
    ir.emit("  br label %pd1_s")
    ir.emit("pd1_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pd2_w0, label %done")
    ir.emit("pd2_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '12')}, label %pd2_x1, label %pd2_x2")
    ir.emit("pd2_x1:")
    invp_d1 = ir.ld_s_const(1219); mx1 = ir.ilshr(tid, "2"); cx1 = ir.iand(tid, "3"); m4_x1 = ir.ishl(mx1, "2")
    da1_m = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(192 + j), m4_x1)), ir.ld_s(ir.iadd(str(204 + j), m4_x1))), ir.ld_s(ir.iadd(str(216 + j), m4_x1))) for j in range(4)]
    w1_row = [ir.ld_s(ir.iadd("976", ir.iadd(ir.ishl(cx1, "2"), str(j)))) for j in range(4)]
    dx1_mc = ir.dot4(da1_m, w1_row)
    st_dm_dyn(ir.iadd("12", tid), ir.fmul(dx1_mc, invp_d1))
    dp_x1 = ir.fmul(dx1_mc, ir.fmul(ld_ms_dyn(ir.iadd("8", tid)), invp_d1))
    ir.emit("  br label %pd2_m")
    ir.emit("pd2_x2:")
    tx2 = ir.isub(tid, "12"); mi2 = ir.ilshr(tx2, "2"); k2 = ir.iand(tx2, "3"); m4_2 = ir.ishl(mi2, "2")
    invp_d2 = ir.ld_s_const(1219)
    db0 = ld_dds_c(48); db1 = ir.fmul(f32_lit(S3), ld_dds_c(49)); db2 = ir.fmul(f32_lit(S3), ld_dds_c(50)); db3 = ld_dds_c(51)
    pp_m = ir.ld_s(ir.iadd("286", mi2)); pq_m = ir.ld_s(ir.iadd("291", mi2)); qq_m = ir.ld_s(ir.iadd("296", mi2))
    dpm = ir.fma(db2, qq_m, ir.fma(ir.fmul(f32_lit(2.0), db1), pq_m, ir.fma(ir.fmul(f32_lit(3.0), db0), pp_m, ir.ld_s(ir.iadd("276", mi2)))))
    dqm = ir.fma(ir.fmul(f32_lit(3.0), db3), qq_m, ir.fma(ir.fmul(f32_lit(2.0), db2), pq_m, ir.fma(db1, pp_m, ir.ld_s(ir.iadd("281", mi2)))))
    da2_4 = [ir.fma(dqm, ir.ld_s_const(1008 + j * 2 + 1), ir.fma(dpm, ir.ld_s_const(1008 + j * 2), ir.ld_s(ir.iadd(str(320 + j), m4_2)))) for j in range(4)]
    w2_row = [ir.ld_s(ir.iadd("992", ir.iadd(ir.ishl(k2, "2"), str(j)))) for j in range(4)]
    dx2_v = ir.dot4(da2_4, w2_row)
    st_dm_dyn(ir.iadd("24", tx2), ir.fmul(dx2_v, invp_d2))
    dp_x2 = ir.fmul(dx2_v, ir.fmul(ld_ms_dyn(ir.iadd("20", tx2)), invp_d2))
    ir.emit("  br label %pd2_m")
    ir.emit("pd2_m:")
    dp_w = ir.tmp("dpw"); ir.emit(f"  {dp_w} = phi float [ {dp_x1}, %pd2_x1 ], [ {dp_x2}, %pd2_x2 ]")
    dp_w = ir.shfl_sum32(dp_w)
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %pd_wb1, label %done")
    ir.emit("pd_wb1:")
    invp_wb = ir.ld_s_const(1219)
    st_dm_c(1, ir.fmul(ir.fma(ir.fneg(dp_w), invp_wb, ld_dds_c(61)), ir.fmul(f32_lit(0.5), invp_wb)))
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), bx, smem_bytes


def emit_tr_k4_no_sc_par(fn_name: str, block_threads: int) -> Tuple[str, int, int]:
    """Parallel-reduction `k4_no_sc` (`128 / 256 / 512` threads): `tid < 3` parallel xyz reduction!"""
    nw = block_threads // 32; e_step = block_threads // 4
    smem_bytes = (64 + 3 * nw) * 4
    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %src",
        "ptr addrspace(1) readonly %rev_e", "ptr addrspace(1) readonly %inv_r",
        "ptr addrspace(1) readonly %u", "ptr addrspace(1) readonly %chi",
        "ptr addrspace(1) readonly %dchi_dr", "ptr addrspace(1) readonly %b2",
        "ptr addrspace(1) readonly %ephi", "ptr addrspace(1) readonly %dm",
        "ptr addrspace(1) readonly %f_true", "ptr addrspace(1) readonly %y_atom",
        "ptr addrspace(1) readonly %e_tgts", "ptr addrspace(1) writeonly %v_out",
        "ptr addrspace(1) %sc_acc", "ptr addrspace(1) %sc_cnt",
        "ptr addrspace(1) writeonly %scalars",
        "float %pe", "float %pf", "i32 %B", "i32 %N_frame", "i32 %N", "i32 %E",
    ], maxntidx=block_threads)
    tid = ir.tid_x(); atom = ir.ctaid_x(); a64 = ir.sext64(atom); E64 = ir.sext64("%E")
    zero = f32_lit(0.0); s3l = f32_lit(S3)
    dmi_base = ir.imul(a64, "48", "i64")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '48')}, label %ld_dmi, label %ld_s\nld_dmi:")
    ir.st_s(tid, ir.ld_g("%dm", ir.iadd(dmi_base, ir.zext64(tid), "i64")))
    ir.emit("  br label %ld_s\nld_s:")
    ir.syncthreads()

    e_beg = ir.ld_g("%row_ptr", a64, "i32", 4); e_end = ir.ld_g("%row_ptr", ir.iadd(a64, "1", "i64"), "i32", 4)
    o = ir.iand(tid, "3"); o64 = ir.zext64(o); is_o0 = ir.icmp("eq", o, "0")
    e_start = ir.iadd(e_beg, ir.ilshr(tid, "2"))
    ir.emit("  br label %elp\nelp:")
    ep = ir.tmp("e"); en = ir.tmp("en")
    fx = ir.tmp("fx"); fxn = ir.tmp("fxn"); fy = ir.tmp("fy"); fyn = ir.tmp("fyn"); fz = ir.tmp("fz"); fzn = ir.tmp("fzn")
    ir.emit(f"  {ep} = phi i32 [ {e_start}, %ld_s ], [ {en}, %emerge ]")
    ir.emit(f"  {fx} = phi float [ {zero}, %ld_s ], [ {fxn}, %emerge ]\n  {fy} = phi float [ {zero}, %ld_s ], [ {fyn}, %emerge ]\n  {fz} = phi float [ {zero}, %ld_s ], [ {fzn}, %emerge ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ep, e_end)}, label %ebody, label %red\nebody:")
    e64 = ir.sext64(ep); j_i = ir.ld_g("%src", e64, "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('ne', j_i, atom)}, label %ecomp, label %emerge\necomp:")
    j64 = ir.sext64(j_i); re64 = ir.sext64(ir.ld_g("%rev_e", e64, "i32", 4))
    chi = ir.ld_g("%chi", e64); dchi = ir.ld_g("%dchi_dr", e64); inv_r = ir.ld_g("%inv_r", e64)
    ux = ir.ld_g("%u", e64); uy = ir.ld_g("%u", ir.iadd(E64, e64, "i64")); uz = ir.ld_g("%u", ir.iadd(ir.imul("2", E64, "i64"), e64, "i64"))
    dmj_base = ir.imul(j64, "48", "i64"); dmj_o = ir.iadd(dmj_base, o64, "i64")
    ei_row = ir.ishl(e64, "4", "i64"); ej_row = ir.ishl(re64, "4", "i64")
    dmj0, dmj1 = ir.ld_g2("%dm", dmj_base)
    dd0_s = ir.fadd(ir.ld_s_const(0), dmj0); ddp_s = ir.fadd(ir.ld_s_const(1), dmj1)
    chi2 = ir.fmul(chi, chi)
    dE_dchi = ir.sel(is_o0, ir.fma(ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ddp_s, ir.fmul(ir.fmul(f32_lit(2.0), chi), dd0_s)), zero)
    phi_i = ir.ld_g("%ephi", ir.iadd(ei_row, o64, "i64")); phi_j = ir.ld_g("%ephi", ir.iadd(ej_row, o64, "i64"))
    dai = zero; daj = zero; g_u = []
    for m, um in enumerate((ux, uy, uz)):
        di = ir.ld_s(ir.iadd(str(12 + m * 4), o)); dj = ir.ld_g("%dm", ir.iadd(dmj_o, str(12 + m * 4), "i64"))
        dai = ir.fma(um, di, dai); daj = ir.fma(ir.fneg(um), dj, daj)
        g_u.append(ir.fmul(ir.fma(ir.fneg(phi_j), dj, ir.fmul(phi_i, di)), chi))
    g_ux, g_uy, g_uz = g_u
    for m in range(5):
        bm_v = ir.ld_g("%b2", e64 if m == 0 else ir.iadd(ir.imul(str(m), E64, "i64"), e64, "i64"))
        di = ir.ld_s(ir.iadd(str(24 + m * 4), o)); dj = ir.ld_g("%dm", ir.iadd(dmj_o, str(24 + m * 4), "i64"))
        dai = ir.fma(bm_v, di, dai); daj = ir.fma(bm_v, dj, daj)
        dbm = ir.fmul(ir.fma(phi_j, dj, ir.fmul(phi_i, di)), chi)
        if m == 0:   c = ir.fmul(s3l, dbm); g_ux = ir.fma(c, uy, g_ux); g_uy = ir.fma(c, ux, g_uy)
        elif m == 1: c = ir.fmul(s3l, dbm); g_uy = ir.fma(c, uz, g_uy); g_uz = ir.fma(c, uy, g_uz)
        elif m == 2: g_ux = ir.fma(ir.fneg(dbm), ux, g_ux); g_uy = ir.fma(ir.fneg(dbm), uy, g_uy); g_uz = ir.fma(ir.fmul(f32_lit(2.0), dbm), uz, g_uz)
        elif m == 3: c = ir.fmul(s3l, dbm); g_ux = ir.fma(c, uz, g_ux); g_uz = ir.fma(c, ux, g_uz)
        else:        c = ir.fmul(s3l, dbm); g_ux = ir.fma(c, ux, g_ux); g_uy = ir.fma(ir.fneg(c), uy, g_uy)
    dE_dchi = ir.fma(phi_j, daj, ir.fma(phi_i, dai, dE_dchi))
    dphi_i0 = ir.ld_g("%ephi", ir.iadd(ei_row, ir.iadd("8", o64, "i64"), "i64"))
    dphi_j0 = ir.ld_g("%ephi", ir.iadd(ej_row, ir.iadd("8", o64, "i64"), "i64"))
    ci_tot = ir.fma(chi, dai, ir.ld_s(ir.iadd("4", o))); cj_tot = ir.fma(chi, daj, ir.ld_g("%dm", ir.iadd(dmj_o, "4", "i64")))
    dE_dr_phi = ir.fma(cj_tot, dphi_j0, ir.fmul(ci_tot, dphi_i0))
    dphi_i1 = ir.ld_g("%ephi", ir.iadd(ei_row, ir.iadd("12", o64, "i64"), "i64"))
    dphi_j1 = ir.ld_g("%ephi", ir.iadd(ej_row, ir.iadd("12", o64, "i64"), "i64"))
    dE_dr_phi = ir.fma(ir.ld_g("%dm", ir.iadd(dmj_o, "8", "i64")), dphi_j1, ir.fma(ir.ld_s(ir.iadd("8", o)), dphi_i1, dE_dr_phi))
    dE_dr = ir.fma(dE_dchi, dchi, dE_dr_phi)
    sc_u = ir.fma(ir.fneg(ir.dot3(g_ux, g_uy, g_uz, ux, uy, uz)), inv_r, dE_dr)
    fx_u = ir.fadd(fx, ir.fma(sc_u, ux, ir.fmul(g_ux, inv_r)))
    fy_u = ir.fadd(fy, ir.fma(sc_u, uy, ir.fmul(g_uy, inv_r)))
    fz_u = ir.fadd(fz, ir.fma(sc_u, uz, ir.fmul(g_uz, inv_r)))
    ir.emit("  br label %emerge\nemerge:")
    ir.emit(f"  {fxn} = phi float [ {fx}, %ebody ], [ {fx_u}, %ecomp ]\n  {fyn} = phi float [ {fy}, %ebody ], [ {fy_u}, %ecomp ]\n  {fzn} = phi float [ {fz}, %ebody ], [ {fz_u}, %ecomp ]")
    ir.emit(f"  {en} = add nuw nsw i32 {ep}, {e_step}\n  br label %elp\nred:")
    fx = ir.shfl_sum32(fx); fy = ir.shfl_sum32(fy); fz = ir.shfl_sum32(fz)
    lane = ir.iand(tid, "31"); wid = ir.ilshr(tid, "5")
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %w_st, label %red_s\nw_st:")
    ir.st_s(ir.iadd("64", wid), fx); ir.st_s(ir.iadd(str(64 + nw), wid), fy); ir.st_s(ir.iadd(str(64 + 2 * nw), wid), fz)
    ir.emit("  br label %red_s\nred_s:")
    ir.syncthreads()
    # 3-way parallel xyz reduction + warp shfl_sum for nw!
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '3')}, label %wb, label %done\nwb:")
    b_o = ir.iadd("64", ir.imul(tid, str(nw)))
    sv = ir.ld_s(b_o)
    for k in range(1, nw): sv = ir.fadd(sv, ir.ld_s(ir.iadd(b_o, str(k))))
    nf = ir.sitofp32("%N"); v_coef = ir.fdiv_fast(ir.fmul(f32_lit(-2.0), "%pf"), ir.fmul(f32_lit(3.0), nf))
    a3_d = ir.iadd(ir.imul(a64, "3", "i64"), ir.zext64(tid), "i64")
    ir.st_g("%v_out", a3_d, ir.fmul(v_coef, ir.fsub(sv, ir.ld_g("%f_true", a3_d))))
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def emit_tr_m4_p21(fn_name: str = "tr_m4_p21") -> Tuple[str, int, int]:
    """Pass-21 `m4` (768t):
    - Keeps `:v4` 1-iter 5x128t Phase A (ZERO A01 regression!)
    - `pa_const` preloads `ro_cache[80]` + `ds0..2, dds0..2, w3` -> skips 50% of Phase B AND ALL global loads in Phase C!
    - 3x-pipelined `mv1` & `mv2`!
    - **2-Stage 1-Barrier Phase D** (down from 4 stages / 3 barriers -> cuts Phase D from 6.9 us -> ~3.0 us!!)!
    """
    smem_bytes = 6656 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %wT",
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %src",
        "ptr addrspace(1) readonly %inv_r", "ptr addrspace(1) readonly %u",
        "ptr addrspace(1) readonly %chi", "ptr addrspace(1) readonly %dchi_dr",
        "ptr addrspace(1) readonly %b2", "ptr addrspace(1) readonly %ephi",
        "ptr addrspace(1) readonly %v", "ptr addrspace(1) readonly %moments",
        "ptr addrspace(1) readonly %inv0", "ptr addrspace(1) readonly %invp",
        "ptr addrspace(1) readonly %inv_std", "ptr addrspace(1) readonly %fc",
        "ptr addrspace(1) readonly %scalars", "ptr addrspace(1) writeonly %desc_dot",
        "ptr addrspace(1) writeonly %dfc", "ptr addrspace(1) writeonly %bm",
        "ptr addrspace(1) writeonly %bmd", "ptr addrspace(1) %ro_acc",
        "ptr addrspace(1) readonly %ltype", "i32 %N", "i32 %E", "i32 %N_frame",
        "ptr addrspace(1) readonly %y_atom", "ptr addrspace(1) readonly %e_tgts", "float %pe",
        "ptr addrspace(1) readonly %ro_cache",
    ], maxntidx=768)
    tid = ir.tid_x(); atom = ir.ctaid_x(); zero = f32_lit(0.0); s3l = f32_lit(S3)
    a64 = ir.sext64(atom); E64 = ir.sext64("%E"); a864 = ir.imul(a64, "864", "i64")
    a80 = ir.imul(a64, "80", "i64"); a72 = ir.imul(a64, "72", "i64"); a40 = ir.imul(a64, "40", "i64")

    # ---- PHASE A: EXACT :v4 5x128t (1 single iter on A01!) + supercharged 128t `pa_const` ----
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '640')}, label %pa_mom, label %pa_const\npa_mom:")
    a3_m = ir.imul(a64, "3", "i64")
    vdx_m = ir.ld_g("%v", a3_m); vdy_m = ir.ld_g("%v", ir.iadd(a3_m, "1", "i64")); vdz_m = ir.ld_g("%v", ir.iadd(a3_m, "2", "i64"))
    eb_m = ir.ld_g("%row_ptr", a64, "i32", 4); ee_m = ir.ld_g("%row_ptr", ir.iadd(a64, "1", "i64"), "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pa_g0, label %pa_ang")

    ir.emit("pa_g0:")
    es0 = ir.iadd(eb_m, tid); ir.emit("  br label %pa_g0_lp\npa_g0_lp:")
    e0 = ir.tmp("es0"); e0n = ir.tmp("es0n")
    ds0_p = [ir.tmp(f"ds0_{c}") for c in range(10)]; ds0_n = [ir.tmp(f"ds0n_{c}") for c in range(10)]
    ir.emit(f"  {e0} = phi i32 [ {es0}, %pa_g0 ], [ {e0n}, %pa_g0_b ]")
    for c in range(10): ir.emit(f"  {ds0_p[c]} = phi float [ {zero}, %pa_g0 ], [ {ds0_n[c]}, %pa_g0_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e0, ee_m)}, label %pa_g0_b, label %pa_g0_st\npa_g0_b:")
    e64_0 = ir.sext64(e0); s3_0 = ir.imul(ir.sext64(ir.ld_g("%src", e64_0, "i32", 4)), "3", "i64")
    dvx0 = ir.fsub(ir.ld_g("%v", s3_0), vdx_m); dvy0 = ir.fsub(ir.ld_g("%v", ir.iadd(s3_0, "1", "i64")), vdy_m); dvz0 = ir.fsub(ir.ld_g("%v", ir.iadd(s3_0, "2", "i64")), vdz_m)
    ux0 = ir.ld_g("%u", e64_0); uy0 = ir.ld_g("%u", ir.iadd(E64, e64_0, "i64")); uz0 = ir.ld_g("%u", ir.iadd(ir.imul("2", E64, "i64"), e64_0, "i64"))
    rd0 = ir.dot3(ux0, uy0, uz0, dvx0, dvy0, dvz0)
    chi0 = ir.ld_g("%chi", e64_0); chid0 = ir.fmul(ir.ld_g("%dchi_dr", e64_0), rd0); chi2_0 = ir.fmul(chi0, chi0)
    ir.emit(f"  {ds0_n[0]} = call float @llvm.fma.f32(float {ir.fmul(f32_lit(2.0), chi0)}, float {chid0}, float {ds0_p[0]})")
    ir.emit(f"  {ds0_n[1]} = call float @llvm.fma.f32(float {ir.fmul(f32_lit(4.0), ir.fmul(chi0, chi2_0))}, float {chid0}, float {ds0_p[1]})")
    ep0 = ir.ishl(e64_0, "4", "i64")
    dp0_a = ir.ld_g4("%ephi", ir.iadd(ep0, "8", "i64")); dp0_b = ir.ld_g4("%ephi", ir.iadd(ep0, "12", "i64"))
    for o in range(4): ir.emit(f"  {ds0_n[2 + o]} = call float @llvm.fma.f32(float {dp0_a[o]}, float {rd0}, float {ds0_p[2 + o]})")
    for o in range(4): ir.emit(f"  {ds0_n[6 + o]} = call float @llvm.fma.f32(float {dp0_b[o]}, float {rd0}, float {ds0_p[6 + o]})")
    ir.emit(f"  {e0n} = add nuw nsw i32 {e0}, 128\n  br label %pa_g0_lp\npa_g0_st:")
    sb0 = ir.iadd("192", tid)
    for c in range(10): ir.st_s(sb0 if c == 0 else ir.iadd(sb0, str(c * 128)), ds0_p[c])
    ir.emit("  br label %pa_s0")

    ir.emit("pa_ang:")
    t_an = ir.isub(tid, "128"); gid = ir.ilshr(t_an, "7"); ln_a = ir.iand(t_an, "127"); es_a = ir.iadd(eb_m, ln_a)
    is_g0 = ir.icmp("eq", gid, "0"); is_g1 = ir.icmp("eq", gid, "1"); is_g2 = ir.icmp("eq", gid, "2")
    ir.emit("  br label %pa_a_lp\npa_a_lp:")
    ea = ir.tmp("ea"); ean = ir.tmp("ean")
    dap = [ir.tmp(f"dap{c}") for c in range(8)]; dan = [ir.tmp(f"dan{c}") for c in range(8)]
    ir.emit(f"  {ea} = phi i32 [ {es_a}, %pa_ang ], [ {ean}, %ag_m ]")
    for c in range(8): ir.emit(f"  {dap[c]} = phi float [ {zero}, %pa_ang ], [ {dan[c]}, %ag_m ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ea, ee_m)}, label %pa_a_b, label %pa_a_st\npa_a_b:")
    ea64 = ir.sext64(ea); s3a = ir.imul(ir.sext64(ir.ld_g("%src", ea64, "i32", 4)), "3", "i64")
    dvxa = ir.fsub(ir.ld_g("%v", s3a), vdx_m); dvya = ir.fsub(ir.ld_g("%v", ir.iadd(s3a, "1", "i64")), vdy_m); dvza = ir.fsub(ir.ld_g("%v", ir.iadd(s3a, "2", "i64")), vdz_m)
    ira = ir.ld_g("%inv_r", ea64); uxa = ir.ld_g("%u", ea64); uya = ir.ld_g("%u", ir.iadd(E64, ea64, "i64")); uza = ir.ld_g("%u", ir.iadd(ir.imul("2", E64, "i64"), ea64, "i64"))
    rda = ir.dot3(uxa, uya, uza, dvxa, dvya, dvza)
    udxa = ir.fmul(ir.fma(ir.fneg(rda), uxa, dvxa), ira); udya = ir.fmul(ir.fma(ir.fneg(rda), uya, dvya), ira); udza = ir.fmul(ir.fma(ir.fneg(rda), uza, dvza), ira)
    ir.emit(f"  br i1 {is_g0}, label %ag_0, label %ag_c1\nag_0:\n  br label %ag_m\nag_c1:")
    ir.emit(f"  br i1 {is_g1}, label %ag_1, label %ag_c2\nag_1:")
    b1_1 = ir.ld_g("%b2", ea64); bd1_1 = ir.fmul(s3l, ir.fma(udxa, uya, ir.fmul(uxa, udya))); ir.emit("  br label %ag_m\nag_c2:")
    ir.emit(f"  br i1 {is_g2}, label %ag_2, label %ag_3\nag_2:")
    b2_0 = ir.ld_g("%b2", ir.iadd(E64, ea64, "i64")); bd2_0 = ir.fmul(s3l, ir.fma(udya, uza, ir.fmul(uya, udza)))
    un2_a = ir.fmul(f32_lit(2.0), ir.dot3(uxa, uya, uza, udxa, udya, udza))
    b2_1 = ir.ld_g("%b2", ir.iadd(ir.imul("2", E64, "i64"), ea64, "i64"))
    bd2_1 = ir.fmul(f32_lit(0.5), ir.fma(f32_lit(6.0), ir.fmul(uza, udza), ir.fneg(un2_a))); ir.emit("  br label %ag_m\nag_3:")
    b3_0 = ir.ld_g("%b2", ir.iadd(ir.imul("3", E64, "i64"), ea64, "i64")); bd3_0 = ir.fmul(s3l, ir.fma(udxa, uza, ir.fmul(uxa, udza)))
    b3_1 = ir.ld_g("%b2", ir.iadd(ir.imul("4", E64, "i64"), ea64, "i64")); bd3_1 = ir.fmul(s3l, ir.fsub(ir.fmul(uxa, udxa), ir.fmul(uya, udya)))
    ir.emit("  br label %ag_m\nag_m:")
    bv0 = ir.tmp("bv0"); bdv0 = ir.tmp("bdv0"); bv1 = ir.tmp("bv1"); bdv1 = ir.tmp("bdv1")
    ir.emit(f"  {bv0}  = phi float [ {uxa}, %ag_0 ], [ {uza}, %ag_1 ], [ {b2_0}, %ag_2 ], [ {b3_0}, %ag_3 ]")
    ir.emit(f"  {bdv0} = phi float [ {udxa}, %ag_0 ], [ {udza}, %ag_1 ], [ {bd2_0}, %ag_2 ], [ {bd3_0}, %ag_3 ]")
    ir.emit(f"  {bv1}  = phi float [ {uya}, %ag_0 ], [ {b1_1}, %ag_1 ], [ {b2_1}, %ag_2 ], [ {b3_1}, %ag_3 ]")
    ir.emit(f"  {bdv1} = phi float [ {udya}, %ag_0 ], [ {bd1_1}, %ag_1 ], [ {bd2_1}, %ag_2 ], [ {bd3_1}, %ag_3 ]")
    chia = ir.ld_g("%chi", ea64); chida = ir.fmul(ir.ld_g("%dchi_dr", ea64), rda)
    epa = ir.ishl(ea64, "4", "i64"); phi_a = ir.ld_g4("%ephi", epa); dphi_a = ir.ld_g4("%ephi", ir.iadd(epa, "8", "i64"))
    for o in range(4):
        pco = ir.fmul(phi_a[o], chia); pcdo = ir.fma(ir.fmul(dphi_a[o], rda), chia, ir.fmul(phi_a[o], chida))
        ir.emit(f"  {dan[o]} = fadd float {dap[o]}, {ir.fma(bdv0, pco, ir.fmul(bv0, pcdo))}")
        ir.emit(f"  {dan[4 + o]} = fadd float {dap[4 + o]}, {ir.fma(bdv1, pco, ir.fmul(bv1, pcdo))}")
    ir.emit(f"  {ean} = add nuw nsw i32 {ea}, 128\n  br label %pa_a_lp\npa_a_st:")
    sb_a = ir.iadd(ir.iadd("1472", ir.ishl(gid, "10")), ln_a)
    for c in range(8): ir.st_s(sb_a if c == 0 else ir.iadd(sb_a, str(c * 128)), dap[c])
    ir.emit("  br label %pa_s0")

    # pa_const (128t):
    #   ct 0..95  -> zero[0..95] + ds0,dds0,ds1,dds1,ds2,dds2,w3 (7 loads) + ro_cache[0..79] + inv_std[0..69] + wa/mom[0..39]
    #   ct 96..127 -> y_atom sum -> gE_b1 at 5954!
    ir.emit("pa_const:")
    ct = ir.isub(tid, "640"); ct64 = ir.zext64(ct)
    ir.emit(f"  br i1 {ir.icmp('ult', ct, '96')}, label %pc_fc, label %pc_ge\npc_fc:")
    ir.st_s(ct, zero)
    for slot, dst in ((1, 5968), (2, 6064), (4, 6160), (5, 6256), (7, 6352), (8, 6448)):
        ir.st_s(ir.iadd(str(dst), ct), ir.ld_g("%fc", ir.iadd(a864, ir.iadd(str(slot * 96), ct64, "i64"), "i64")))
    ir.st_s(ir.iadd("6544", ct), ir.ld_g("%theta", ir.iadd(str(OFF_W3), ct64, "i64")))
    ir.emit(f"  br i1 {ir.icmp('ult', ct, '80')}, label %pc_roc, label %pa_s0\npc_roc:")
    ir.st_s(ir.iadd("5792", ct), ir.ld_g("%ro_cache", ir.iadd(a80, ct64, "i64")))
    ir.emit(f"  br i1 {ir.icmp('ult', ct, '70')}, label %pc_ist, label %pa_s0\npc_ist:")
    ir.st_s(ir.iadd("5640", ct), ir.ld_g("%inv_std", ct64))
    ir.emit(f"  br i1 {ir.icmp('ult', ct, '40')}, label %pc_wa, label %pa_s0\npc_wa:")
    is_w1 = ir.icmp("ult", ct, "16"); is_w2 = ir.icmp("ult", ct, "32")
    th_off = ir.sel(is_w1, ir.iadd(str(OFF_WA1), ct), ir.sel(is_w2, ir.iadd(str(OFF_WA2), ir.isub(ct, "16")), ir.iadd(str(OFF_WP2), ir.isub(ct, "32")), "i32"), "i32")
    wv = ir.ld_g("%theta", ir.zext64(th_off))
    loc16 = ir.iand(ct, "15"); add1 = ir.iand(is_w2, ir.icmp("eq", ir.ilshr(loc16, "2"), ir.iand(loc16, "3")), "i1")
    ir.st_s(ir.iadd("5600", ct), ir.sel(add1, ir.fadd(wv, f32_lit(1.0)), wv))
    ir.st_s(ir.iadd("5710", ct), ir.ld_g("%moments", ir.iadd(a40, ct64, "i64")))
    ir.emit("  br label %pa_s0\npc_ge:")
    ln_g = ir.isub(ct, "96")
    ir.emit(f"  br i1 {ir.icmp('eq', '%N', '%N_frame')}, label %pc_ge_b1, label %pc_ge_bm\npc_ge_b1:")
    ir.emit("  br label %yg_lp\nyg_lp:")
    yi_p = ir.tmp("yip"); yi_n = ir.tmp("yin"); ys_p = ir.tmp("ysp"); ys_n = ir.tmp("ysn")
    ir.emit(f"  {yi_p} = phi i32 [ {ln_g}, %pc_ge_b1 ], [ {yi_n}, %yg_b ]\n  {ys_p} = phi float [ {zero}, %pc_ge_b1 ], [ {ys_n}, %yg_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', yi_p, '%N')}, label %yg_b, label %yg_e\nyg_b:")
    ir.emit(f"  {ys_n} = fadd float {ys_p}, {ir.ld_g('%y_atom', ir.zext64(yi_p))}\n  {yi_n} = add nuw nsw i32 {yi_p}, 32\n  br label %yg_lp\nyg_e:")
    ep_tot = ir.shfl_sum32(ys_p)
    ir.emit(f"  br i1 {ir.icmp('eq', ln_g, '0')}, label %yg_st, label %pa_s0\nyg_st:")
    nf_g = ir.sitofp32("%N"); de_g = ir.fsub(ep_tot, ir.ld_g("%e_tgts", "0"))
    gE_b1 = ir.fdiv_fast(ir.fmul(ir.fmul(f32_lit(2.0), "%pe"), de_g), ir.fmul(nf_g, nf_g))
    ir.st_s("5954", gE_b1)
    ir.emit(f"  br i1 {ir.icmp('eq', atom, '0')}, label %yg_sc, label %pa_s0\nyg_sc:")
    ir.st_g("%scalars", "0", gE_b1); ir.st_g("%scalars", "11", ir.fmul(gE_b1, nf_g)); ir.emit("  br label %pa_s0\npc_ge_bm:")
    ir.emit(f"  br i1 {ir.icmp('eq', ln_g, '0')}, label %yg_bm, label %pa_s0\nyg_bm:")
    fb_bm = ir.tmp("fbbm"); ir.emit(f"  {fb_bm} = sdiv i32 {atom}, %N_frame")
    ir.st_s("5954", ir.ld_g("%scalars", ir.zext64(fb_bm))); ir.emit("  br label %pa_s0\npa_s0:")
    ir.syncthreads()

    # Exact :v4 672t reduction -> mdot[5750..5791] + inv0_d[5894], invp_d[5895], div0_d[5896], divp_d[5897]
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '672')}, label %pa_r1, label %pa_s1\npa_r1:")
    rb8 = ir.iadd("192", ir.ishl(tid, "3"))
    vs8 = [ir.ld_s(rb8 if j == 0 else ir.iadd(rb8, str(j))) for j in range(8)]
    s8_v = ir.fadd(ir.fadd(ir.fadd(vs8[0], vs8[1]), ir.fadd(vs8[2], vs8[3])), ir.fadd(ir.fadd(vs8[4], vs8[5]), ir.fadd(vs8[6], vs8[7])))
    mtot = ir.fadd(s8_v, ir.shfl_xor_f32(s8_v, 1)); mtot = ir.fadd(mtot, ir.shfl_xor_f32(mtot, 2))
    mtot = ir.fadd(mtot, ir.shfl_xor_f32(mtot, 4)); mtot = ir.fadd(mtot, ir.shfl_xor_f32(mtot, 8))
    ir.emit(f"  br i1 {ir.icmp('eq', ir.iand(tid, '15'), '0')}, label %pa_r1_st, label %pa_s1\npa_r1_st:")
    ch_m = ir.ilshr(tid, "4"); ir.st_s(ir.iadd("5750", ch_m), mtot)
    ir.emit(f"  br i1 {ir.icmp('ult', ch_m, '2')}, label %pa_r1_id, label %pa_s1\npa_r1_id:")
    inv_c = ir.ld_s(ir.iadd("5814", ch_m)); div_dc = ir.fmul(ir.fmul(f32_lit(0.5), inv_c), mtot)
    ir.st_s(ir.iadd("5894", ch_m), ir.fmul(ir.fneg(ir.fmul(inv_c, inv_c)), div_dc))
    ir.st_s(ir.iadd("5896", ch_m), div_dc); ir.emit("  br label %pa_s1\npa_s1:")
    ir.syncthreads()

    # ---- PHASE B (50% SLIMMER! a1/a2/p/q/Q/qv ALREADY IN SMEM from `ro_cache`!) ----
    def ld_ms_dyn(ch_i): return ir.ld_s(ir.iadd("5710", ch_i))
    def ld_mds_dyn(ch_i): return ir.ld_s(ir.iadd("5750", ch_i))
    def st_dd_c(col, raw_d):
        val = ir.fmul(raw_d, ir.ld_s_const(5640 + col)); ir.st_s(str(col), val)
        ir.st_g("%desc_dot", a72 if col == 0 else ir.iadd(a72, str(col), "i64"), val)
    def st_dd_dyn(col_i, raw_d):
        val = ir.fmul(raw_d, ir.ld_s(ir.iadd("5640", col_i))); ir.st_s(col_i, val)
        ir.st_g("%desc_dot", ir.iadd(a72, ir.zext64(col_i), "i64"), val)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pb1, label %pb1_s\npb1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pb1_w0, label %pb1_w1_chk\npb1_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '12')}, label %pb1_a1, label %pb1_s\npb1_a1:")
    invp_b0 = ir.ld_s_const(5815); invp_db0 = ir.ld_s_const(5895); m_a1 = ir.ilshr(tid, "2"); c_a1 = ir.iand(tid, "3")
    w1_col = [ir.ld_s(ir.iadd(str(5600 + r * 4), c_a1)) for r in range(4)]
    m1_b = ir.iadd("8", ir.ishl(m_a1, "2")); md1_b = ir.iadd("10", ir.ishl(m_a1, "2"))
    xdm1 = [ir.fma(ld_mds_dyn(md1_b if r == 0 else ir.iadd(md1_b, str(r))), invp_b0, ir.fmul(ld_ms_dyn(m1_b if r == 0 else ir.iadd(m1_b, str(r))), invp_db0)) for r in range(4)]
    ir.st_s(ir.iadd("5872", tid), ir.dot4(xdm1, w1_col)); ir.emit("  br label %pb1_s\npb1_w1_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pb1_w1, label %pb1_w2\npb1_w1:")
    m_a2 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', m_a2, '5')}, label %pb1_a2, label %pb1_s\npb1_a2:")
    invp_b1 = ir.ld_s_const(5815); invp_db1 = ir.ld_s_const(5895)
    wp0_b = [ir.ld_s_const(5632 + r * 2) for r in range(4)]; wp1_b = [ir.ld_s_const(5632 + r * 2 + 1) for r in range(4)]
    m2_b = ir.iadd("20", ir.ishl(m_a2, "2")); md2_b = ir.iadd("22", ir.ishl(m_a2, "2"))
    xdm2 = [ir.fma(ld_mds_dyn(md2_b if k == 0 else ir.iadd(md2_b, str(k))), invp_b1, ir.fmul(ld_ms_dyn(m2_b if k == 0 else ir.iadd(m2_b, str(k))), invp_db1)) for k in range(4)]
    a2dm = _align4_s(ir, xdm2, 5616); a2d_s = ir.iadd("5898", ir.ishl(m_a2, "2"))
    for k in range(4): ir.st_s(a2d_s if k == 0 else ir.iadd(a2d_s, str(k)), a2dm[k])
    ir.st_s(ir.iadd("5884", m_a2), ir.dot4(a2dm, wp0_b)); ir.st_s(ir.iadd("5889", m_a2), ir.dot4(a2dm, wp1_b))
    ir.emit("  br label %pb1_s\npb1_w2:")
    t2_b1 = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', t2_b1, '10')}, label %pb1_s0_go, label %pb1_s\npb1_s0_go:")
    ir.emit(f"  br i1 {ir.icmp('ult', t2_b1, '8')}, label %pb1_s0, label %pb1_div_chk\npb1_s0:")
    inv0_b2 = ir.ld_s_const(5814); inv0_db2 = ir.ld_s_const(5894)
    st_dd_dyn(t2_b1, ir.fma(ld_mds_dyn(ir.iadd("2", t2_b1)), inv0_b2, ir.fmul(ld_ms_dyn(t2_b1), inv0_db2)))
    ir.st_g("%desc_dot", ir.iadd(a72, ir.iadd("62", ir.zext64(t2_b1), "i64"), "i64"), zero)
    ir.emit("  br label %pb1_s\npb1_div_chk:")
    ir.emit(f"  br i1 {ir.icmp('eq', t2_b1, '8')}, label %pb1_d0, label %pb1_d1\npb1_d0:")
    st_dd_c(60, ir.ld_s_const(5896)); ir.emit("  br label %pb1_s\npb1_d1:")
    st_dd_c(61, ir.ld_s_const(5897)); ir.emit("  br label %pb1_s\npb1_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pb2, label %pb2_s\npb2:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pb2_lo, label %pb2_hi\npb2_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pb2_w0, label %pb2_w1\npb2_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '4')}, label %pb2_b2, label %pb2_s\npb2_b2:")
    pv_s = [ir.ld_s_const(5804 + m) for m in range(5)]; qv_s = [ir.ld_s_const(5809 + m) for m in range(5)]
    pd_s = [ir.ld_s_const(5884 + m) for m in range(5)]; qd_s = [ir.ld_s_const(5889 + m) for m in range(5)]
    ic0 = ir.icmp("eq", tid, "0"); ic1 = ir.icmp("eq", tid, "1"); ic2 = ir.icmp("eq", tid, "2"); ic3 = ir.icmp("eq", tid, "3")
    is_hi = ir.ior(ic2, ic3, "i1"); is_mid = ir.ior(ic1, ic2, "i1")
    t1_a = [ir.sel(is_hi, qd_s[m], pd_s[m]) for m in range(5)]; t1_b = [ir.sel(ic3, qv_s[m], pv_s[m]) for m in range(5)]; t1_c = [ir.sel(ic0, pv_s[m], qv_s[m]) for m in range(5)]
    t2_a = [ir.sel(ic1, qd_s[m], pd_s[m]) for m in range(5)]; t2_b = [ir.sel(ic1, pv_s[m], qv_s[m]) for m in range(5)]
    st_dd_dyn(ir.iadd("48", tid), ir.fma(ir.sel(is_mid, f32_lit(S3), zero), _b222_T_ir(ir, t2_a, t2_b, t2_b), ir.fmul(ir.sel(is_mid, f32_lit(2.0 * S3), f32_lit(3.0)), _b222_T_ir(ir, t1_a, t1_b, t1_c))))
    ir.emit("  br label %pb2_s\npb2_w1:")
    pr_i = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', pr_i, '8')}, label %pb2_pr, label %pb2_s\npb2_pr:")
    b_pr = ir.ilshr(pr_i, "2"); c_pr = ir.iand(pr_i, "3"); is_pb0 = ir.icmp("eq", b_pr, "0"); is_c0p = ir.icmp("eq", c_pr, "0")
    # Load Q from ro_cache (5836/5842) & qv from ro_cache (5848)! Compute ONLY Qd & qvd!
    qb = ir.sel(is_pb0, "5836", "5842", "i32")
    Q00, Q11, Q22, Q01, Q12, Q02 = [ir.ld_s(qb if k == 0 else ir.iadd(qb, str(k))) for k in range(6)]
    adx = ir.ld_s(ir.iadd("5872", c_pr)); ady = ir.ld_s(ir.iadd("5876", c_pr)); adz = ir.ld_s(ir.iadd("5880", c_pr))
    qdx0 = ir.dot3(Q00, Q01, Q02, adx, ady, adz); qdy0 = ir.dot3(Q01, Q11, Q12, adx, ady, adz); qdz0 = ir.dot3(Q02, Q12, Q22, adx, ady, adz)
    pd_base = ir.sel(is_pb0, "5884", "5889", "i32")
    pdv = [ir.ld_s(pd_base if m == 0 else ir.iadd(pd_base, str(m))) for m in range(5)]
    Qd00 = ir.fma(f32_lit(-INV_S6), pdv[2], ir.fmul(f32_lit(INV_S2), pdv[4])); Qd11 = ir.fma(f32_lit(-INV_S6), pdv[2], ir.fmul(f32_lit(-INV_S2), pdv[4]))
    Qd22 = ir.fmul(f32_lit(2.0 * INV_S6), pdv[2]); Qd01 = ir.fmul(f32_lit(INV_S2), pdv[0]); Qd12 = ir.fmul(f32_lit(INV_S2), pdv[1]); Qd02 = ir.fmul(f32_lit(INV_S2), pdv[3])
    ir.emit(f"  br i1 {is_c0p}, label %pb2_stQd, label %pb2_pr3\npb2_stQd:")
    qdb = ir.sel(is_pb0, "5918", "5924", "i32")
    for idx_q, vq in enumerate((Qd00, Qd11, Qd22, Qd01, Qd12, Qd02)): ir.st_s(qdb if idx_q == 0 else ir.iadd(qdb, str(idx_q)), vq)
    ir.emit("  br label %pb2_pr3\npb2_pr3:")
    ax = ir.ld_s(ir.iadd("5792", c_pr)); ay = ir.ld_s(ir.iadd("5796", c_pr)); az = ir.ld_s(ir.iadd("5800", c_pr))
    qdx = ir.fadd(ir.dot3(Qd00, Qd01, Qd02, ax, ay, az), qdx0)
    qdy = ir.fadd(ir.dot3(Qd01, Qd11, Qd12, ax, ay, az), qdy0)
    qdz = ir.fadd(ir.dot3(Qd02, Qd12, Qd22, ax, ay, az), qdz0)
    q_s0 = ir.iadd("5848", ir.imul(pr_i, "3")); qd_s0 = ir.iadd("5930", ir.imul(pr_i, "3"))
    qx = ir.ld_s(q_s0); qy = ir.ld_s(ir.iadd(q_s0, "1")); qz = ir.ld_s(ir.iadd(q_s0, "2"))
    st_dd_dyn(ir.iadd("52", pr_i), ir.fmul(f32_lit(2.0), ir.dot3(qx, qy, qz, qdx, qdy, qdz)))
    ir.st_s(qd_s0, qdx); ir.st_s(ir.iadd(qd_s0, "1"), qdy); ir.st_s(ir.iadd(qd_s0, "2"), qdz)
    ir.emit("  br label %pb2_s\npb2_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pb2_w2, label %pb2_w3\npb2_w2:")
    pk = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', pk, '10')}, label %pb2_g12, label %pb2_s\npb2_g12:")
    ci_k = ir.sel(ir.icmp("ult", pk, "4"), "0", ir.sel(ir.icmp("ult", pk, "7"), "1", ir.sel(ir.icmp("ult", pk, "9"), "2", "3", "i32"), "i32"), "i32")
    cj_k = ir.sel(ir.icmp("ult", pk, "4"), pk, ir.sel(ir.icmp("ult", pk, "7"), ir.isub(pk, "3"), ir.sel(ir.icmp("eq", pk, "7"), "2", "3", "i32"), "i32"), "i32")
    sc_g = ir.sel(ir.icmp("eq", ci_k, cj_k), f32_lit(1.0), f32_lit(S2))
    a1i = [ir.ld_s(ir.iadd(str(5792 + m * 4), ci_k)) for m in range(3)]; a1j = [ir.ld_s(ir.iadd(str(5792 + m * 4), cj_k)) for m in range(3)]
    a1di = [ir.ld_s(ir.iadd(str(5872 + m * 4), ci_k)) for m in range(3)]; a1dj = [ir.ld_s(ir.iadd(str(5872 + m * 4), cj_k)) for m in range(3)]
    st_dd_dyn(ir.iadd("8", pk), ir.fmul(sc_g, ir.fadd(ir.dot3(a1di[0], a1di[1], a1di[2], a1j[0], a1j[1], a1j[2]), ir.dot3(a1i[0], a1i[1], a1i[2], a1dj[0], a1dj[1], a1dj[2]))))
    g2d = zero
    for m in range(5):
        g2d = ir.fma(ir.ld_s(ir.iadd(str(5898 + m * 4), ci_k)), ir.ld_s(ir.iadd(str(5816 + m * 4), cj_k)),
                     ir.fma(ir.ld_s(ir.iadd(str(5816 + m * 4), ci_k)), ir.ld_s(ir.iadd(str(5898 + m * 4), cj_k)), g2d))
    st_dd_dyn(ir.iadd("18", pk), ir.fmul(sc_g, g2d))
    ir.emit("  br label %pb2_s\npb2_w3:")
    pb_t = ir.isub(tid, "96")
    ir.emit(f"  br i1 {ir.icmp('ult', pb_t, '20')}, label %pb2_b112, label %pb2_s\npb2_b112:")
    pk3 = ir.ilshr(pb_t, "1"); b3 = ir.iand(pb_t, "1")
    ci3 = ir.sel(ir.icmp("ult", pk3, "4"), "0", ir.sel(ir.icmp("ult", pk3, "7"), "1", ir.sel(ir.icmp("ult", pk3, "9"), "2", "3", "i32"), "i32"), "i32")
    cj3 = ir.sel(ir.icmp("ult", pk3, "4"), pk3, ir.sel(ir.icmp("ult", pk3, "7"), ir.isub(pk3, "3"), ir.sel(ir.icmp("eq", pk3, "7"), "2", "3", "i32"), "i32"), "i32")
    sc_bv = ir.sel(ir.icmp("eq", ci3, cj3), f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2))
    is_b03 = ir.icmp("eq", b3, "0")
    # Load Q directly from ro_cache (5836/5842)! Compute ONLY Qd!
    qb3 = ir.sel(is_b03, "5836", "5842", "i32")
    Qp00, Qp11, Qp22, Qp01, Qp12, Qp02 = [ir.ld_s(qb3 if k == 0 else ir.iadd(qb3, str(k))) for k in range(6)]
    a1i3 = [ir.ld_s(ir.iadd(str(5792 + m * 4), ci3)) for m in range(3)]; a1j3 = [ir.ld_s(ir.iadd(str(5792 + m * 4), cj3)) for m in range(3)]
    a1di3 = [ir.ld_s(ir.iadd(str(5872 + m * 4), ci3)) for m in range(3)]; a1dj3 = [ir.ld_s(ir.iadd(str(5872 + m * 4), cj3)) for m in range(3)]
    # Notice `Q @ a1j3` is ALREADY `qv[b3, cj3]` in ro_cache!! Only need `Q @ a1dj3`!
    qvj_o = ir.iadd("5848", ir.imul(ir.iadd(ir.ishl(b3, "2"), cj3), "3"))
    t_a = ir.dot3(a1di3[0], a1di3[1], a1di3[2], ir.ld_s(qvj_o), ir.ld_s(ir.iadd(qvj_o, "1")), ir.ld_s(ir.iadd(qvj_o, "2")))
    t_b = ir.dot3(a1i3[0], a1i3[1], a1i3[2], ir.dot3(Qp00, Qp01, Qp02, a1dj3[0], a1dj3[1], a1dj3[2]), ir.dot3(Qp01, Qp11, Qp12, a1dj3[0], a1dj3[1], a1dj3[2]), ir.dot3(Qp02, Qp12, Qp22, a1dj3[0], a1dj3[1], a1dj3[2]))
    pd_o3 = ir.sel(is_b03, "5884", "5889", "i32")
    prd_p = [ir.ld_s(pd_o3 if m == 0 else ir.iadd(pd_o3, str(m))) for m in range(5)]
    Qdp00 = ir.fma(f32_lit(-INV_S6), prd_p[2], ir.fmul(f32_lit(INV_S2), prd_p[4])); Qdp11 = ir.fma(f32_lit(-INV_S6), prd_p[2], ir.fmul(f32_lit(-INV_S2), prd_p[4]))
    Qdp22 = ir.fmul(f32_lit(2.0 * INV_S6), prd_p[2]); Qdp01 = ir.fmul(f32_lit(INV_S2), prd_p[0]); Qdp12 = ir.fmul(f32_lit(INV_S2), prd_p[1]); Qdp02 = ir.fmul(f32_lit(INV_S2), prd_p[3])
    t_c = ir.dot3(a1i3[0], a1i3[1], a1i3[2], ir.dot3(Qdp00, Qdp01, Qdp02, a1j3[0], a1j3[1], a1j3[2]), ir.dot3(Qdp01, Qdp11, Qdp12, a1j3[0], a1j3[1], a1j3[2]), ir.dot3(Qdp02, Qdp12, Qdp22, a1j3[0], a1j3[1], a1j3[2]))
    st_dd_dyn(ir.iadd("28", pb_t), ir.fmul(sc_bv, ir.fadd(ir.fadd(t_a, t_b), t_c)))
    ir.emit("  br label %pb2_s\npb2_s:")
    ir.syncthreads()

    # ---- PHASE C: 3x-pipelined `mv1`/`mv2` + ZERO global loads for ds0..2, dds0..2, w3! ----
    c_ch, ks_c, is_c96, mv1, mv2 = _emit_mv_pipelined(ir, tid, zero)
    c_ch64 = ir.zext64(c_ch)
    def st_dfc_c96(slot, v): ir.st_g("%dfc", ir.iadd(a864, ir.iadd(str(slot * 96), c_ch64, "i64"), "i64"), v)

    z0d_s = mv1(WTH_W0, 0)
    ir.emit(f"  br i1 {is_c96}, label %dl0_a, label %dl0_s\ndl0_a:")
    ds0_v = ir.ld_s(ir.iadd("5968", c_ch)); h0d_v = ir.fmul(ds0_v, z0d_s)
    ir.st_s(ir.iadd("96", c_ch), h0d_v); st_dfc_c96(0, h0d_v); ir.st_s(ir.iadd("384", c_ch), z0d_s)
    ir.emit("  br label %dl0_s\ndl0_s:")
    h0d_r = ir.tmp("h0dr"); ir.emit(f"  {h0d_r} = phi float [ {h0d_v}, %dl0_a ], [ {zero}, %pb2_s ]")
    ir.syncthreads()

    z1d_s = mv1(WTH_W1, 96)
    ir.emit(f"  br i1 {is_c96}, label %dl1_a, label %dl1_s\ndl1_a:")
    ds1_v = ir.ld_s(ir.iadd("6160", c_ch)); h1d_v = ir.fma(ds1_v, z1d_s, h0d_r)
    ir.st_s(c_ch, h1d_v); st_dfc_c96(1, h1d_v); ir.st_s(ir.iadd("576", c_ch), z1d_s)
    ir.emit("  br label %dl1_s\ndl1_s:")
    h1d_r = ir.tmp("h1dr"); ir.emit(f"  {h1d_r} = phi float [ {h1d_v}, %dl1_a ], [ {zero}, %dl0_s ]")
    ir.syncthreads()

    z2d_s = mv1(WTH_W2, 0)
    ir.emit(f"  br i1 {is_c96}, label %dl2_a, label %dl2_s\ndl2_a:")
    ds2_v = ir.ld_s(ir.iadd("6352", c_ch)); h2d_v = ir.fma(ds2_v, z2d_s, h1d_r); st_dfc_c96(2, h2d_v)
    w3_v = ir.ld_s(ir.iadd("6544", c_ch)); gE_v = ir.ld_s_const(5954)
    bh2_v = ir.fmul(gE_v, w3_v); bh2d_v = w3_v; dds2_v = ir.ld_s(ir.iadd("6448", c_ch))
    bz2_v = ir.fma(bh2d_v, ir.fmul(dds2_v, z2d_s), ir.fmul(bh2_v, ds2_v)); bz2d_v = ir.fmul(bh2d_v, ds2_v)
    ir.st_s(ir.iadd("192", c_ch), bz2_v); ir.st_s(ir.iadd("288", c_ch), bz2d_v); st_dfc_c96(7, bz2_v); st_dfc_c96(8, bz2d_v)
    ir.emit("  br label %dl2_s\ndl2_s:")
    bh2_r = ir.tmp("bh2r"); bh2d_r = ir.tmp("bh2dr")
    ir.emit(f"  {bh2_r} = phi float [ {bh2_v}, %dl2_a ], [ {zero}, %dl1_s ]\n  {bh2d_r} = phi float [ {bh2d_v}, %dl2_a ], [ {zero}, %dl1_s ]")
    ir.syncthreads()

    rb2_a, rb2_b = mv2(WTH_W2T, 192, 288)
    ir.emit(f"  br i1 {is_c96}, label %rb2_a, label %rb2_s\nrb2_a:")
    bh1_v = ir.fadd(bh2_r, rb2_a); bh1d_v = ir.fadd(bh2d_r, rb2_b)
    dds1_v = ir.ld_s(ir.iadd("6256", c_ch)); ds1_ld = ir.ld_s(ir.iadd("6160", c_ch)); z1d_ld = ir.ld_s(ir.iadd("576", c_ch))
    bz1_v = ir.fma(bh1d_v, ir.fmul(dds1_v, z1d_ld), ir.fmul(bh1_v, ds1_ld)); bz1d_v = ir.fmul(bh1d_v, ds1_ld)
    ir.st_s(c_ch, bz1_v); ir.st_s(ir.iadd("96", c_ch), bz1d_v); st_dfc_c96(5, bz1_v); st_dfc_c96(6, bz1d_v)
    ir.emit("  br label %rb2_s\nrb2_s:")
    bh1_r = ir.tmp("bh1r"); bh1d_r = ir.tmp("bh1dr")
    ir.emit(f"  {bh1_r} = phi float [ {bh1_v}, %rb2_a ], [ {zero}, %dl2_s ]\n  {bh1d_r} = phi float [ {bh1d_v}, %rb2_a ], [ {zero}, %dl2_s ]")
    ir.syncthreads()

    rb1_a, rb1_b = mv2(WTH_W1T, 0, 96)
    ir.emit(f"  br i1 {is_c96}, label %rb1_a, label %rb1_s\nrb1_a:")
    bh0_v = ir.fadd(bh1_r, rb1_a); bh0d_v = ir.fadd(bh1d_r, rb1_b)
    dds0_v = ir.ld_s(ir.iadd("6064", c_ch)); ds0_ld = ir.ld_s(ir.iadd("5968", c_ch)); z0d_ld = ir.ld_s(ir.iadd("384", c_ch))
    bz0_v = ir.fma(bh0d_v, ir.fmul(dds0_v, z0d_ld), ir.fmul(bh0_v, ds0_ld)); bz0d_v = ir.fmul(bh0d_v, ds0_ld)
    ir.st_s(ir.iadd("192", c_ch), bz0_v); ir.st_s(ir.iadd("288", c_ch), bz0d_v); st_dfc_c96(3, bz0_v); st_dfc_c96(4, bz0d_v)
    ir.emit("  br label %rb1_s\nrb1_s:")
    ir.syncthreads()

    rb0_a, rb0_b = mv2(WTH_W0T, 192, 288)
    ir.emit(f"  br i1 {ir.iand(is_c96, ir.icmp('ult', c_ch, '70'), 'i1')}, label %rb0_st, label %pd_s0\nrb0_st:")
    ir.st_s(c_ch, rb0_a); ir.st_s(ir.iadd("96", c_ch), rb0_b); ir.emit("  br label %pd_s0\npd_s0:")
    ir.syncthreads()

    # ---- PHASE D: 2-STAGE 1-BARRIER ULTRA-PARALLEL DUAL READOUT BACKWARD!! ----
    def ld_bds_c(is_d, col): return ir.fmul(ir.ld_s_const((96 if is_d else 0) + col), ir.ld_s_const(5640 + col))
    def ld_bds_dyn(is_d, col_i): return ir.fmul(ir.ld_s(ir.iadd("96", col_i) if is_d else col_i), ir.ld_s(ir.iadd("5640", col_i)))
    def st_roag_dyn(ch_i, val):
        p = ir.tmp("rop"); old = ir.tmp("roo")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) %ro_acc, i64 {ir.zext64(ch_i)}\n  {old} = atomicrmw fadd ptr addrspace(1) {p}, float {val} monotonic, align 4")
    def st_bm_dyn(ptr, ch_i, val): ir.st_g(ptr, ir.iadd(a40, ir.zext64(ch_i), "i64"), val)
    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    def load_sym_row_c(c_v, is_d, off0, diag_sc, off_sc, step=1, dyn_off=""):
        i0 = ir.icmp("eq", c_v, "0"); i1 = ir.icmp("eq", c_v, "1"); i2 = ir.icmp("eq", c_v, "2")
        row = []
        for col in range(4):
            ks_t = tri_cols[col]
            col_idx = ir.sel(i0, str(off0 + ks_t[0] * step), ir.sel(i1, str(off0 + ks_t[1] * step), ir.sel(i2, str(off0 + ks_t[2] * step), str(off0 + ks_t[3] * step), "i32"), "i32"), "i32")
            if dyn_off: col_idx = ir.iadd(col_idx, dyn_off)
            sc = ir.sel(i0, diag_sc if col == 0 else off_sc, ir.sel(i1, diag_sc if col == 1 else off_sc, ir.sel(i2, diag_sc if col == 2 else off_sc, diag_sc if col == 3 else off_sc)))
            row.append(ir.fmul(sc, ld_bds_dyn(is_d, col_idx)))
        return row
    def q_to_p(M00, M11, M22, M01, M12, M02):
        return [ir.fmul(M01, f32_lit(INV_S2)), ir.fmul(M12, f32_lit(INV_S2)),
                ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
                ir.fmul(M02, f32_lit(INV_S2)), ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2))]

    # STAGE D1 (6 parallel warps = 192t):
    #   W0 (0..31):    bm[0..7], bmd[0..7], ro_acc[te]
    #   W1 (32..63):   da1_g1[12], da1d_g1[12] -> 192..215
    #   W2 (64..95):   FUSED t,td + warp shfl_idx -> da1_p/q[24], da1d_p/q[24] -> 216..263!
    #   W3 (96..127):  FUSED u,w,ud + 4-lane shfl_sum4 -> vp_q[20] -> 460..479!
    #   W4 (128..159): _b222_B x 7 -> 384..418!
    #   W5 (160..191): s2[20], s2d[20] -> 420..459!
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '192')}, label %pd1, label %pd1_s\npd1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pd1_lo, label %pd1_hi\npd1_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pd1_w01, label %pd1_w2\npd1_w01:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pd1_w0, label %pd1_w1")

    ir.emit("pd1_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '8')}, label %pd1_s0, label %pd1_s\npd1_s0:")
    inv0_d0 = ir.ld_s_const(5814); inv0_dd0 = ir.ld_s_const(5894)
    lt_m4 = ir.ld_g("%ltype", a64, "i32", 4)
    st_roag_dyn(ir.iadd("40", ir.iadd(ir.ishl(lt_m4, "3"), tid)), ld_bds_dyn(False, ir.iadd("62", tid)))
    bx0 = ld_bds_dyn(False, tid); bx0d = ld_bds_dyn(True, tid)
    st_bm_dyn("%bm", tid, ir.fma(bx0, inv0_d0, ir.fmul(bx0d, inv0_dd0))); st_bm_dyn("%bmd", tid, ir.fmul(bx0d, inv0_d0))
    ir.emit("  br label %pd1_s")

    ir.emit("pd1_w1:")
    t1 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', t1, '12')}, label %pd1_g1, label %pd1_s\npd1_g1:")
    mg1 = ir.ilshr(t1, "2"); cg1 = ir.iand(t1, "3"); m4g = ir.ishl(mg1, "2")
    a1_m = [ir.ld_s(ir.iadd(str(5792 + j), m4g)) for j in range(4)]; a1d_m = [ir.ld_s(ir.iadd(str(5872 + j), m4g)) for j in range(4)]
    S1_r = load_sym_row_c(cg1, False, 8, f32_lit(2.0), f32_lit(S2), 1); S1d_r = load_sym_row_c(cg1, True, 8, f32_lit(2.0), f32_lit(S2), 1)
    ir.st_s(ir.iadd("192", t1), ir.fadd(ir.dot4(a1_m, S1_r), ir.dot4(a1d_m, S1d_r))); ir.st_s(ir.iadd("204", t1), ir.dot4(a1_m, S1d_r))
    ir.emit("  br label %pd1_s")

    # Warp 2 (ALL 32 lanes converged for warp `shfl_idx` -> ZERO barrier between t/td and Q@t+Qd@td!):
    ir.emit("pd1_w2:")
    t2 = ir.isub(tid, "64"); t2_ok = ir.icmp("ult", t2, "24")
    t2s = ir.sel(t2_ok, t2, "0", "i32")
    pi_d = ir.ilshr(ir.imul(t2s, "11"), "5"); m_d = ir.isub(t2s, ir.imul(pi_d, "3"))
    bi_d = ir.ilshr(pi_d, "2"); ci_d = ir.iand(pi_d, "3"); is_b0_2 = ir.icmp("eq", bi_d, "0")
    Cm_r = load_sym_row_c(ci_d, False, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, bi_d)
    Cmd_r = load_sym_row_c(ci_d, True, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, bi_d)
    dqc = ir.fmul(f32_lit(2.0), ld_bds_dyn(False, ir.iadd("52", pi_d))); dqdc = ir.fmul(f32_lit(2.0), ld_bds_dyn(True, ir.iadd("52", pi_d)))
    qm = ir.ld_s(ir.iadd("5848", t2s)); qdm = ir.ld_s(ir.iadd("5930", t2s)); m4p = ir.ishl(m_d, "2")
    a1_r = [ir.ld_s(ir.iadd(str(5792 + j), m4p)) for j in range(4)]; a1d_r = [ir.ld_s(ir.iadd(str(5872 + j), m4p)) for j in range(4)]
    cm_v = ir.dot4(Cm_r, a1_r); cdm_v = ir.dot4(Cmd_r, a1_r); cmd_v = ir.dot4(Cmd_r, a1d_r)
    tv_my = ir.fma(dqdc, qdm, ir.fma(dqc, qm, ir.fadd(cm_v, cmd_v)))
    tdv_my = ir.fma(dqdc, qm, cdm_v)
    p3_lane = ir.imul(pi_d, "3")
    tx_v = ir.shfl_idx_f32(tv_my, p3_lane); ty_v = ir.shfl_idx_f32(tv_my, ir.iadd(p3_lane, "1")); tz_v = ir.shfl_idx_f32(tv_my, ir.iadd(p3_lane, "2"))
    tdx_v = ir.shfl_idx_f32(tdv_my, p3_lane); tdy_v = ir.shfl_idx_f32(tdv_my, ir.iadd(p3_lane, "1")); tdz_v = ir.shfl_idx_f32(tdv_my, ir.iadd(p3_lane, "2"))
    ir.emit(f"  br i1 {t2_ok}, label %pd1_w2st, label %pd1_s\npd1_w2st:")
    qb2 = ir.sel(is_b0_2, "5836", "5842", "i32"); qdb2 = ir.sel(is_b0_2, "5918", "5924", "i32")
    is_m0 = ir.icmp("eq", m_d, "0"); is_m1 = ir.icmp("eq", m_d, "1")
    o0 = ir.sel(is_m0, "0", ir.sel(is_m1, "3", "5", "i32"), "i32")
    o1 = ir.sel(is_m0, "3", ir.sel(is_m1, "1", "4", "i32"), "i32")
    o2 = ir.sel(is_m0, "5", ir.sel(is_m1, "4", "2", "i32"), "i32")
    qr0 = ir.ld_s(ir.iadd(qb2, o0)); qr1 = ir.ld_s(ir.iadd(qb2, o1)); qr2 = ir.ld_s(ir.iadd(qb2, o2))
    qdr0 = ir.ld_s(ir.iadd(qdb2, o0)); qdr1 = ir.ld_s(ir.iadd(qdb2, o1)); qdr2 = ir.ld_s(ir.iadd(qdb2, o2))
    mc_o = ir.iadd(ir.ishl(m_d, "2"), ci_d)
    ir.st_s(ir.iadd(ir.sel(is_b0_2, "216", "240", "i32"), mc_o), ir.fadd(ir.dot3(qr0, qr1, qr2, tx_v, ty_v, tz_v), ir.dot3(qdr0, qdr1, qdr2, tdx_v, tdy_v, tdz_v)))
    ir.st_s(ir.iadd(ir.sel(is_b0_2, "228", "252", "i32"), mc_o), ir.dot3(qr0, qr1, qr2, tdx_v, tdy_v, tdz_v))
    ir.emit("  br label %pd1_s")

    ir.emit("pd1_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pd1_w3, label %pd1_w45")

    # Warp 3 (ALL 32 lanes converged for 4-lane `shfl_sum4` -> computes `vp_q[0..19]` at 460..479!):
    ir.emit("pd1_w3:")
    t3 = ir.isub(tid, "96"); t3s = ir.iand(t3, "15")
    is_du3 = ir.icmp("uge", t3s, "8"); b3_q = ir.iand(ir.ilshr(t3s, "2"), "1"); c3_q = ir.iand(t3s, "3")
    pi3_q = ir.iadd(ir.ishl(b3_q, "2"), c3_q)
    Cm3 = load_sym_row_c(c3_q, False, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, b3_q)
    Cmd3 = load_sym_row_c(c3_q, True, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, b3_q)
    dqc3 = ir.fmul(f32_lit(2.0), ld_bds_dyn(False, ir.iadd("52", pi3_q))); dqdc3 = ir.fmul(f32_lit(2.0), ld_bds_dyn(True, ir.iadd("52", pi3_q)))
    p3_q = ir.imul(pi3_q, "3")
    uvs = []; wvs = []
    for m in range(3):
        a1_m3 = [ir.ld_s_const(5792 + m * 4 + j) for j in range(4)]
        a1d_m3 = [ir.ld_s_const(5872 + m * 4 + j) for j in range(4)]
        qm3 = ir.ld_s(ir.iadd("5848", p3_q if m == 0 else ir.iadd(p3_q, str(m))))
        qdm3 = ir.ld_s(ir.iadd("5930", p3_q if m == 0 else ir.iadd(p3_q, str(m))))
        cm3 = ir.dot4(Cm3, a1_m3); cdm3 = ir.dot4(Cmd3, a1_m3); cmd3 = ir.dot4(Cmd3, a1d_m3)
        wm3 = ir.fmul(dqdc3, qm3)
        u_pri = ir.fma(dqdc3, qdm3, ir.fma(dqc3, qm3, ir.fma(f32_lit(0.5), cm3, cmd3)))
        u_du = ir.fma(f32_lit(0.5), cdm3, wm3)
        uvs.append(ir.sel(is_du3, u_du, u_pri))
        wvs.append(ir.sel(is_du3, zero, wm3))
    ax3 = ir.ld_s(ir.iadd("5792", c3_q)); ay3 = ir.ld_s(ir.iadd("5796", c3_q)); az3 = ir.ld_s(ir.iadd("5800", c3_q))
    adx3 = ir.ld_s(ir.iadd("5872", c3_q)); ady3 = ir.ld_s(ir.iadd("5876", c3_q)); adz3 = ir.ld_s(ir.iadd("5880", c3_q))
    s00 = ir.fma(wvs[0], adx3, ir.fmul(uvs[0], ax3)); s11 = ir.fma(wvs[1], ady3, ir.fmul(uvs[1], ay3)); s22 = ir.fma(wvs[2], adz3, ir.fmul(uvs[2], az3))
    s01 = ir.fma(wvs[0], ady3, ir.fma(wvs[1], adx3, ir.fma(uvs[0], ay3, ir.fmul(uvs[1], ax3))))
    s12 = ir.fma(wvs[1], adz3, ir.fma(wvs[2], ady3, ir.fma(uvs[1], az3, ir.fmul(uvs[2], ay3))))
    s02 = ir.fma(wvs[0], adz3, ir.fma(wvs[2], adx3, ir.fma(uvs[0], az3, ir.fmul(uvs[2], ax3))))
    S00 = ir.shfl_sum4(s00); S11 = ir.shfl_sum4(s11); S22 = ir.shfl_sum4(s22)
    S01 = ir.shfl_sum4(s01); S12 = ir.shfl_sum4(s12); S02 = ir.shfl_sum4(s02)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', t3, '16'), ir.icmp('eq', c3_q, '0'), 'i1')}, label %pd1_w3st, label %pd1_s\npd1_w3st:")
    vp5 = q_to_p(S00, S11, S22, S01, S12, S02)
    vp_dst = ir.iadd("460", ir.imul(ir.ilshr(t3, "2"), "5"))
    for m in range(5): ir.st_s(vp_dst if m == 0 else ir.iadd(vp_dst, str(m)), vp5[m])
    ir.emit("  br label %pd1_s")

    ir.emit("pd1_w45:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '160')}, label %pd1_w4, label %pd1_w5\npd1_w4:")
    bk = ir.isub(tid, "128")
    ir.emit(f"  br i1 {ir.icmp('ult', bk, '7')}, label %pd1_b7, label %pd1_s\npd1_b7:")
    p_s = [ir.ld_s_const(5804 + m) for m in range(5)]; q_s = [ir.ld_s_const(5809 + m) for m in range(5)]
    pd_s = [ir.ld_s_const(5884 + m) for m in range(5)]; qd_s = [ir.ld_s_const(5889 + m) for m in range(5)]
    bu = [ir.sel(ir.ior(ir.icmp("eq", bk, "3"), ir.icmp("eq", bk, "4"), "i1"), pd_s[m], ir.sel(ir.ior(ir.icmp("eq", bk, "2"), ir.icmp("eq", bk, "6"), "i1"), q_s[m], p_s[m])) for m in range(5)]
    bv = [ir.sel(ir.icmp("uge", bk, "5"), qd_s[m], ir.sel(ir.ior(ir.icmp("eq", bk, "0"), ir.icmp("eq", bk, "3"), "i1"), p_s[m], q_s[m])) for m in range(5)]
    res_b = _b222_B_ir(ir, bu, bv); b_dst = ir.iadd("384", ir.imul(bk, "5"))
    for m in range(5): ir.st_s(b_dst if m == 0 else ir.iadd(b_dst, str(m)), res_b[m])
    ir.emit("  br label %pd1_s\npd1_w5:")
    t5 = ir.isub(tid, "160")
    ir.emit(f"  br i1 {ir.icmp('ult', t5, '20')}, label %pd1_s2d, label %pd1_s\npd1_s2d:")
    mi5 = ir.ilshr(t5, "2"); ci5 = ir.iand(t5, "3"); m4_5 = ir.ishl(mi5, "2")
    a2_5 = [ir.ld_s(ir.iadd(str(5816 + j), m4_5)) for j in range(4)]; a2d_5 = [ir.ld_s(ir.iadd(str(5898 + j), m4_5)) for j in range(4)]
    S2_5 = load_sym_row_c(ci5, False, 18, f32_lit(2.0), f32_lit(S2), 1); S2d_5 = load_sym_row_c(ci5, True, 18, f32_lit(2.0), f32_lit(S2), 1)
    ir.st_s(ir.iadd("420", t5), ir.fadd(ir.dot4(a2_5, S2_5), ir.dot4(a2d_5, S2d_5))); ir.st_s(ir.iadd("440", t5), ir.dot4(a2_5, S2d_5))
    ir.emit("  br label %pd1_s\npd1_s:")
    ir.syncthreads()

    # Helper for Stage D2: computes (bp[m], bq[m], bpd[m], bqd[m]) inline from SMEM `vp_q[460..479]` + `_b222_B[384..418]`!
    def compute_bp4(mi_i):
        ppm = ir.ld_s(ir.iadd("384", mi_i)); pqm = ir.ld_s(ir.iadd("389", mi_i)); qqm = ir.ld_s(ir.iadd("394", mi_i))
        pdpm = ir.ld_s(ir.iadd("399", mi_i)); pdqm = ir.ld_s(ir.iadd("404", mi_i)); pqdm = ir.ld_s(ir.iadd("409", mi_i)); qqdm = ir.ld_s(ir.iadd("414", mi_i))
        db0 = ld_bds_c(False, 48); db1 = ir.fmul(s3l, ld_bds_c(False, 49)); db2 = ir.fmul(s3l, ld_bds_c(False, 50)); db3 = ld_bds_c(False, 51)
        db0d = ld_bds_c(True, 48); db1d = ir.fmul(s3l, ld_bds_c(True, 49)); db2d = ir.fmul(s3l, ld_bds_c(True, 50)); db3d = ld_bds_c(True, 51)
        pdq_s = ir.fadd(pdqm, pqdm)
        ex_p = ir.fma(ir.fmul(f32_lit(2.0), db2d), qqdm, ir.fma(ir.fmul(f32_lit(2.0), db1d), pdq_s, ir.fmul(ir.fmul(f32_lit(6.0), db0d), pdpm)))
        ex_q = ir.fma(ir.fmul(f32_lit(6.0), db3d), qqdm, ir.fma(ir.fmul(f32_lit(2.0), db2d), pdq_s, ir.fmul(ir.fmul(f32_lit(2.0), db1d), pdpm)))
        bp  = ir.fadd(ir.fma(db2, qqm, ir.fma(ir.fmul(f32_lit(2.0), db1), pqm, ir.fma(ir.fmul(f32_lit(3.0), db0), ppm, ir.ld_s(ir.iadd("460", mi_i))))), ex_p)
        bq  = ir.fadd(ir.fma(ir.fmul(f32_lit(3.0), db3), qqm, ir.fma(ir.fmul(f32_lit(2.0), db2), pqm, ir.fma(db1, ppm, ir.ld_s(ir.iadd("465", mi_i))))), ex_q)
        bpd = ir.fma(db2d, qqm, ir.fma(ir.fmul(f32_lit(2.0), db1d), pqm, ir.fma(ir.fmul(f32_lit(3.0), db0d), ppm, ir.ld_s(ir.iadd("470", mi_i)))))
        bqd = ir.fma(ir.fmul(f32_lit(3.0), db3d), qqm, ir.fma(ir.fmul(f32_lit(2.0), db2d), pqm, ir.fma(db1d, ppm, ir.ld_s(ir.iadd("475", mi_i)))))
        return bp, bq, bpd, bqd

    # STAGE D2 (v7 FINAL STAGE! ZERO MORE BARRIERS! 9 parallel warps = 288t, 5x-parallel gwp & gw2!):
    #   W0 (0..31):     bm[8..19], bmd[8..19] (x1)
    #   W1 (32..63):    ro_acc[0..15] (gw1)
    #   W2 (64..95):    FUSED ba2+x2 via 4-lane shfl_idx -> bm[20..39], bmd[20..39]!
    #   W3..4 (96..159):  5x-parallel gwp -> ro_acc[32..39] (8 ch x 8 lanes, shfl_sum8!)
    #   W5..8 (160..287): 5x-parallel gw2 -> ro_acc[16..31] (16 ch x 8 lanes, shfl_sum8!)
    def shfl_sum8(v):
        v = ir.fadd(v, ir.shfl_xor_f32(v, 1)); v = ir.fadd(v, ir.shfl_xor_f32(v, 2)); return ir.fadd(v, ir.shfl_xor_f32(v, 4))

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '288')}, label %pd2, label %done\npd2:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pd2_lo, label %pd2_hi\npd2_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pd2_w01, label %pd2_w2\npd2_w01:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pd2_w0, label %pd2_w1")

    ir.emit("pd2_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '12')}, label %pd2_x1, label %done\npd2_x1:")
    invp_x1 = ir.ld_s_const(5815); invp_dx1 = ir.ld_s_const(5895)
    mx1 = ir.ilshr(tid, "2"); cx1 = ir.iand(tid, "3"); m4x = ir.ishl(mx1, "2")
    bm_v = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(192 + j), m4x)), ir.ld_s(ir.iadd(str(216 + j), m4x))), ir.ld_s(ir.iadd(str(240 + j), m4x))) for j in range(4)]
    bmd_v = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(204 + j), m4x)), ir.ld_s(ir.iadd(str(228 + j), m4x))), ir.ld_s(ir.iadd(str(252 + j), m4x))) for j in range(4)]
    w_row_c = [ir.ld_s(ir.iadd("5600", ir.iadd(ir.ishl(cx1, "2"), str(j)))) for j in range(4)]
    bx1 = ir.dot4(bm_v, w_row_c); bx1d = ir.dot4(bmd_v, w_row_c); ch_o = ir.iadd("8", tid)
    st_bm_dyn("%bm", ch_o, ir.fma(bx1, invp_x1, ir.fmul(bx1d, invp_dx1))); st_bm_dyn("%bmd", ch_o, ir.fmul(bx1d, invp_x1))
    ir.emit("  br label %done")

    ir.emit("pd2_w1:")
    rc = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', rc, '16')}, label %pd2_gw1, label %done\npd2_gw1:")
    invp_gw = ir.ld_s_const(5815); invp_dgw = ir.ld_s_const(5895); r_g = ir.ilshr(rc, "2"); c_g = ir.iand(rc, "3")
    xr = [ir.fmul(ld_ms_dyn(ir.iadd(str(8 + m * 4), r_g)), invp_gw) for m in range(3)]
    xdr = [ir.fma(ld_mds_dyn(ir.iadd(str(10 + m * 4), r_g)), invp_gw, ir.fmul(ld_ms_dyn(ir.iadd(str(8 + m * 4), r_g)), invp_dgw)) for m in range(3)]
    b1_c = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(192 + m * 4), c_g)), ir.ld_s(ir.iadd(str(216 + m * 4), c_g))), ir.ld_s(ir.iadd(str(240 + m * 4), c_g))) for m in range(3)]
    b1d_c = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(204 + m * 4), c_g)), ir.ld_s(ir.iadd(str(228 + m * 4), c_g))), ir.ld_s(ir.iadd(str(252 + m * 4), c_g))) for m in range(3)]
    st_roag_dyn(rc, ir.fadd(ir.dot3(xr[0], xr[1], xr[2], b1_c[0], b1_c[1], b1_c[2]), ir.dot3(xdr[0], xdr[1], xdr[2], b1d_c[0], b1d_c[1], b1d_c[2])))
    ir.emit("  br label %done")

    # Warp 2 (ALL 32 lanes converged for 4-lane `shfl_idx` -> fused `ba2 + x2`!):
    ir.emit("pd2_w2:")
    t2x = ir.isub(tid, "64"); t2x_ok = ir.icmp("ult", t2x, "20")
    t2xs = ir.sel(t2x_ok, t2x, "0", "i32")
    mi3 = ir.ilshr(t2xs, "2"); ci3 = ir.iand(t2xs, "3")
    bp3, bq3, bpd3, bqd3 = compute_bp4(mi3)
    wp0_3 = ir.ld_s(ir.iadd("5632", ir.ishl(ci3, "1"))); wp1_3 = ir.ld_s(ir.iadd("5633", ir.ishl(ci3, "1")))
    ba2_my = ir.fma(bq3, wp1_3, ir.fma(bp3, wp0_3, ir.ld_s(ir.iadd("420", t2xs))))
    ba2d_my = ir.fma(bqd3, wp1_3, ir.fma(bpd3, wp0_3, ir.ld_s(ir.iadd("440", t2xs))))
    gb4 = ir.iand(t2xs, "28")
    ba2_r = [ir.shfl_idx_f32(ba2_my, gb4 if j == 0 else ir.iadd(gb4, str(j))) for j in range(4)]
    ba2d_r = [ir.shfl_idx_f32(ba2d_my, gb4 if j == 0 else ir.iadd(gb4, str(j))) for j in range(4)]
    ir.emit(f"  br i1 {t2x_ok}, label %pd2_x2st, label %done\npd2_x2st:")
    w2_r = [ir.ld_s(ir.iadd("5616", ir.iadd(ir.ishl(ci3, "2"), str(j)))) for j in range(4)]
    bx2_v = ir.dot4(ba2_r, w2_r); bx2d_v = ir.dot4(ba2d_r, w2_r)
    invp_4 = ir.ld_s_const(5815); invp_d4 = ir.ld_s_const(5895); ch2_4 = ir.iadd("20", t2x)
    st_bm_dyn("%bm", ch2_4, ir.fma(bx2_v, invp_4, ir.fmul(bx2d_v, invp_d4))); st_bm_dyn("%bmd", ch2_4, ir.fmul(bx2d_v, invp_4))
    ir.emit("  br label %done")

    ir.emit("pd2_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '160')}, label %pd2_gwp, label %pd2_gw2")

    ir.emit("pd2_gwp:")
    tgwp = ir.isub(tid, "96"); twp = ir.ilshr(tgwp, "3"); mi_p = ir.iand(tgwp, "7")
    mp_ok = ir.icmp("ult", mi_p, "5"); mp_s = ir.sel(mp_ok, mi_p, "0", "i32")
    c_wp = ir.ilshr(twp, "1"); b_wp = ir.iand(twp, "1"); is_bw0 = ir.icmp("eq", b_wp, "0")
    bp_p, bq_p, bpd_p, bqd_p = compute_bp4(mp_s)
    b_sel = ir.sel(is_bw0, bp_p, bq_p); bd_sel = ir.sel(is_bw0, bpd_p, bqd_p)
    m4_p = ir.ishl(mp_s, "2")
    a2_v = ir.ld_s(ir.iadd("5816", ir.iadd(m4_p, c_wp))); a2d_v = ir.ld_s(ir.iadd("5898", ir.iadd(m4_p, c_wp)))
    term_p = ir.sel(mp_ok, ir.fma(a2d_v, bd_sel, ir.fmul(a2_v, b_sel)), zero)
    sum_p = shfl_sum8(term_p)
    ir.emit(f"  br i1 {ir.icmp('eq', mi_p, '0')}, label %pd2_gwp_st, label %done\npd2_gwp_st:")
    st_roag_dyn(ir.iadd("32", twp), sum_p); ir.emit("  br label %done")

    ir.emit("pd2_gw2:")
    tgw2 = ir.isub(tid, "160"); tg2 = ir.ilshr(tgw2, "3"); mi_2 = ir.iand(tgw2, "7")
    m2_ok = ir.icmp("ult", mi_2, "5"); m2_s = ir.sel(m2_ok, mi_2, "0", "i32")
    r2 = ir.ilshr(tg2, "2"); c2 = ir.iand(tg2, "3")
    invp_g2 = ir.ld_s_const(5815); invp_dg2 = ir.ld_s_const(5895)
    wp0_g = ir.ld_s(ir.iadd("5632", ir.ishl(c2, "1"))); wp1_g = ir.ld_s(ir.iadd("5633", ir.ishl(c2, "1")))
    bp_2, bq_2, bpd_2, bqd_2 = compute_bp4(m2_s)
    m4_2 = ir.ishl(m2_s, "2")
    xm_v = ir.fmul(ld_ms_dyn(ir.iadd("20", ir.iadd(m4_2, r2))), invp_g2)
    xdm_v = ir.fma(ld_mds_dyn(ir.iadd("22", ir.iadd(m4_2, r2))), invp_g2, ir.fmul(ld_ms_dyn(ir.iadd("20", ir.iadd(m4_2, r2))), invp_dg2))
    ba2_mc = ir.fma(bq_2, wp1_g, ir.fma(bp_2, wp0_g, ir.ld_s(ir.iadd("420", ir.iadd(m4_2, c2)))))
    ba2d_mc = ir.fma(bqd_2, wp1_g, ir.fma(bpd_2, wp0_g, ir.ld_s(ir.iadd("440", ir.iadd(m4_2, c2)))))
    term_2 = ir.sel(m2_ok, ir.fma(xdm_v, ba2d_mc, ir.fmul(xm_v, ba2_mc)), zero)
    sum_2 = shfl_sum8(term_2)
    ir.emit(f"  br i1 {ir.icmp('eq', mi_2, '0')}, label %pd2_gw2_st, label %done\npd2_gw2_st:")
    st_roag_dyn(ir.iadd("16", tg2), sum_2); ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), 768, smem_bytes


def emit_tr_m4_p20(fn_name: str, bx: int = 768) -> Tuple[str, int, int]:
    """Pass-20 `m4_dual_atom` (bx=768 ks=8 OR bx=384 ks=4 <8 x half>).
    - 8 separate angular groups (4 accs each -> <= 52 REGS, +50% occupancy!)
    - Per-warp `shfl_sum32` -> eliminates `pa_r1` + `pa_s1` barrier!
    - Preloads `ds0..2, dds0..2, w3` in `pa_const` -> ZERO global loads in Phase C!
    - Merges `pd3 + pd4` (`x2` via 4-lane `shfl_xor`, `gw2` in `pd3_w4`) -> eliminates `pd3_s` barrier!
    """
    assert bx in (384, 768)
    g_sz = 64 if bx == 768 else 32
    ang_end = 9 * g_sz  # 576 or 288
    # SMEM layout (1920 floats = 7,680 B vs 23,936 B!):
    # [0..767]     Phase C/D scratch (0..95, 96..191, 192..287, 288..383, 384..479, 480..575, 576..671, 672..767)
    # [768..863]   ds0, [864..959] dds0, [960..1055] ds1, [1056..1151] dds1
    # [1152..1247] ds2, [1248..1343] dds2, [1344..1439] w3
    # [1440..1479] wa1(16), wa2+I(16), wp2(8)
    # [1480..1549] inv_std[70], [1550..1589] moments[40], [1590..1631] mds[42]
    # [1632..1643] a1, [1644..1655] a1d, [1656..1665] p,q, [1666..1675] pd,qd
    # [1676..1681] inv0, invp, inv0_d, invp_d, div0_d, divp_d
    # [1682..1721] a2,a2d, [1722..1745] Q0,Q1,Qd0,Qd1, [1746..1793] qv,qdv, [1794] gE
    # [1800..1883] s_part[42, 2] (only needed for bx=768!)
    smem_bytes = 1920 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %wT",
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %src",
        "ptr addrspace(1) readonly %inv_r", "ptr addrspace(1) readonly %u",
        "ptr addrspace(1) readonly %chi", "ptr addrspace(1) readonly %dchi_dr",
        "ptr addrspace(1) readonly %b2", "ptr addrspace(1) readonly %ephi",
        "ptr addrspace(1) readonly %v", "ptr addrspace(1) readonly %moments",
        "ptr addrspace(1) readonly %inv0", "ptr addrspace(1) readonly %invp",
        "ptr addrspace(1) readonly %inv_std", "ptr addrspace(1) readonly %fc",
        "ptr addrspace(1) readonly %scalars", "ptr addrspace(1) writeonly %desc_dot",
        "ptr addrspace(1) writeonly %dfc", "ptr addrspace(1) writeonly %bm",
        "ptr addrspace(1) writeonly %bmd", "ptr addrspace(1) %ro_acc",
        "ptr addrspace(1) readonly %ltype", "i32 %N", "i32 %E", "i32 %N_frame",
        "ptr addrspace(1) readonly %y_atom", "ptr addrspace(1) readonly %e_tgts", "float %pe",
    ], maxntidx=bx)
    tid = ir.tid_x(); atom = ir.ctaid_x(); zero = f32_lit(0.0); s3l = f32_lit(S3)
    a64 = ir.sext64(atom); E64 = ir.sext64("%E"); a864 = ir.imul(a64, "864", "i64")

    # ---- PHASE A (g0 + 8x ang [4 accs!] + const preload) ----
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(ang_end))}, label %pa_mom, label %pa_const")
    ir.emit("pa_mom:")
    a3_m = ir.imul(a64, "3", "i64")
    vdx_m = ir.ld_g("%v", a3_m); vdy_m = ir.ld_g("%v", ir.iadd(a3_m, "1", "i64")); vdz_m = ir.ld_g("%v", ir.iadd(a3_m, "2", "i64"))
    eb_m = ir.ld_g("%row_ptr", a64, "i32", 4); ee_m = ir.ld_g("%row_ptr", ir.iadd(a64, "1", "i64"), "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(g_sz))}, label %pa_g0, label %pa_ang")

    # g0: ch 0..9
    ir.emit("pa_g0:")
    es0 = ir.iadd(eb_m, tid)
    ir.emit("  br label %pa_g0_lp")
    ir.emit("pa_g0_lp:")
    e0 = ir.tmp("es0"); e0n = ir.tmp("es0n")
    ds0_p = [ir.tmp(f"ds0_{c}") for c in range(10)]; ds0_n = [ir.tmp(f"ds0n_{c}") for c in range(10)]
    ir.emit(f"  {e0} = phi i32 [ {es0}, %pa_g0 ], [ {e0n}, %pa_g0_b ]")
    for c in range(10): ir.emit(f"  {ds0_p[c]} = phi float [ {zero}, %pa_g0 ], [ {ds0_n[c]}, %pa_g0_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e0, ee_m)}, label %pa_g0_b, label %pa_g0_fin")
    ir.emit("pa_g0_b:")
    e64_0 = ir.sext64(e0); s3_0 = ir.imul(ir.sext64(ir.ld_g("%src", e64_0, "i32", 4)), "3", "i64")
    dvx0 = ir.fsub(ir.ld_g("%v", s3_0), vdx_m); dvy0 = ir.fsub(ir.ld_g("%v", ir.iadd(s3_0, "1", "i64")), vdy_m); dvz0 = ir.fsub(ir.ld_g("%v", ir.iadd(s3_0, "2", "i64")), vdz_m)
    ux0 = ir.ld_g("%u", e64_0); uy0 = ir.ld_g("%u", ir.iadd(E64, e64_0, "i64")); uz0 = ir.ld_g("%u", ir.iadd(ir.imul("2", E64, "i64"), e64_0, "i64"))
    rd0 = ir.dot3(ux0, uy0, uz0, dvx0, dvy0, dvz0)
    chi0 = ir.ld_g("%chi", e64_0); chid0 = ir.fmul(ir.ld_g("%dchi_dr", e64_0), rd0); chi2_0 = ir.fmul(chi0, chi0)
    ir.emit(f"  {ds0_n[0]} = call float @llvm.fma.f32(float {ir.fmul(f32_lit(2.0), chi0)}, float {chid0}, float {ds0_p[0]})")
    ir.emit(f"  {ds0_n[1]} = call float @llvm.fma.f32(float {ir.fmul(f32_lit(4.0), ir.fmul(chi0, chi2_0))}, float {chid0}, float {ds0_p[1]})")
    ep0 = ir.ishl(e64_0, "4", "i64")
    dp0_a = ir.ld_g4("%ephi", ir.iadd(ep0, "8", "i64")); dp0_b = ir.ld_g4("%ephi", ir.iadd(ep0, "12", "i64"))
    for o in range(4): ir.emit(f"  {ds0_n[2 + o]} = call float @llvm.fma.f32(float {dp0_a[o]}, float {rd0}, float {ds0_p[2 + o]})")
    for o in range(4): ir.emit(f"  {ds0_n[6 + o]} = call float @llvm.fma.f32(float {dp0_b[o]}, float {rd0}, float {ds0_p[6 + o]})")
    ir.emit(f"  {e0n} = add nuw nsw i32 {e0}, {g_sz}\n  br label %pa_g0_lp")
    ir.emit("pa_g0_fin:")
    g0_s = [ir.shfl_sum32(ds0_p[c]) for c in range(10)]
    if bx == 384:
        ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %pa_g0_st, label %pa_s0")
        ir.emit("pa_g0_st:")
        for c in range(10): ir.st_s(str(1590 + c), g0_s[c])
        ir.emit("  br label %pa_s0")
    else:
        w0l = ir.ilshr(tid, "5"); l0l = ir.iand(tid, "31")
        ir.emit(f"  br i1 {ir.icmp('eq', l0l, '0')}, label %pa_g0_st, label %pa_s0")
        ir.emit("pa_g0_st:")
        sb0 = ir.iadd("1800", w0l)
        for c in range(10): ir.st_s(sb0 if c == 0 else ir.iadd(sb0, str(c * 2)), g0_s[c])
        ir.emit("  br label %pa_s0")

    # 8 angular groups (gid 0..7 -> ONLY 4 ACCUMULATORS -> <= 48 REGS!!)
    ir.emit("pa_ang:")
    t_an = ir.isub(tid, str(g_sz))
    gid = ir.ilshr(t_an, "6" if bx == 768 else "5")
    ln_a = ir.iand(t_an, str(g_sz - 1))
    es_a = ir.iadd(eb_m, ln_a)
    ir.emit("  br label %pa_a_lp")
    ir.emit("pa_a_lp:")
    ea = ir.tmp("ea"); ean = ir.tmp("ean")
    dap = [ir.tmp(f"dap{c}") for c in range(4)]; dan = [ir.tmp(f"dan{c}") for c in range(4)]
    ir.emit(f"  {ea} = phi i32 [ {es_a}, %pa_ang ], [ {ean}, %ag_m ]")
    for c in range(4): ir.emit(f"  {dap[c]} = phi float [ {zero}, %pa_ang ], [ {dan[c]}, %ag_m ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ea, ee_m)}, label %pa_a_b, label %pa_a_fin")
    ir.emit("pa_a_b:")
    ea64 = ir.sext64(ea); s3a = ir.imul(ir.sext64(ir.ld_g("%src", ea64, "i32", 4)), "3", "i64")
    dvxa = ir.fsub(ir.ld_g("%v", s3a), vdx_m); dvya = ir.fsub(ir.ld_g("%v", ir.iadd(s3a, "1", "i64")), vdy_m); dvza = ir.fsub(ir.ld_g("%v", ir.iadd(s3a, "2", "i64")), vdz_m)
    ira = ir.ld_g("%inv_r", ea64); uxa = ir.ld_g("%u", ea64); uya = ir.ld_g("%u", ir.iadd(E64, ea64, "i64")); uza = ir.ld_g("%u", ir.iadd(ir.imul("2", E64, "i64"), ea64, "i64"))
    rda = ir.dot3(uxa, uya, uza, dvxa, dvya, dvza)
    udxa = ir.fmul(ir.fma(ir.fneg(rda), uxa, dvxa), ira); udya = ir.fmul(ir.fma(ir.fneg(rda), uya, dvya), ira); udza = ir.fmul(ir.fma(ir.fneg(rda), uza, dvza), ira)
    # Warp-uniform 8-way switch on gid (0=ux, 1=uy, 2=uz, 3..7=b2_0..4): ZERO warp divergence!
    ir.emit(f"  switch i32 {gid}, label %ag_7 [ i32 0, label %ag_0 i32 1, label %ag_1 i32 2, label %ag_2 i32 3, label %ag_3 i32 4, label %ag_4 i32 5, label %ag_5 i32 6, label %ag_6 ]")
    ir.emit("ag_0:\n  br label %ag_m")
    ir.emit("ag_1:\n  br label %ag_m")
    ir.emit("ag_2:\n  br label %ag_m")
    ir.emit("ag_3:")
    b_3 = ir.ld_g("%b2", ea64); bd_3 = ir.fmul(s3l, ir.fma(udxa, uya, ir.fmul(uxa, udya)))
    ir.emit("  br label %ag_m")
    ir.emit("ag_4:")
    b_4 = ir.ld_g("%b2", ir.iadd(E64, ea64, "i64")); bd_4 = ir.fmul(s3l, ir.fma(udya, uza, ir.fmul(uya, udza)))
    ir.emit("  br label %ag_m")
    ir.emit("ag_5:")
    un2_a = ir.fmul(f32_lit(2.0), ir.dot3(uxa, uya, uza, udxa, udya, udza))
    b_5 = ir.ld_g("%b2", ir.iadd(ir.imul("2", E64, "i64"), ea64, "i64"))
    bd_5 = ir.fmul(f32_lit(0.5), ir.fma(f32_lit(6.0), ir.fmul(uza, udza), ir.fneg(un2_a)))
    ir.emit("  br label %ag_m")
    ir.emit("ag_6:")
    b_6 = ir.ld_g("%b2", ir.iadd(ir.imul("3", E64, "i64"), ea64, "i64")); bd_6 = ir.fmul(s3l, ir.fma(udxa, uza, ir.fmul(uxa, udza)))
    ir.emit("  br label %ag_m")
    ir.emit("ag_7:")
    b_7 = ir.ld_g("%b2", ir.iadd(ir.imul("4", E64, "i64"), ea64, "i64")); bd_7 = ir.fmul(s3l, ir.fsub(ir.fmul(uxa, udxa), ir.fmul(uya, udya)))
    ir.emit("  br label %ag_m")
    ir.emit("ag_m:")
    bv = ir.tmp("bv"); bdv = ir.tmp("bdv")
    ir.emit(f"  {bv}  = phi float [ {uxa}, %ag_0 ], [ {uya}, %ag_1 ], [ {uza}, %ag_2 ], [ {b_3}, %ag_3 ], [ {b_4}, %ag_4 ], [ {b_5}, %ag_5 ], [ {b_6}, %ag_6 ], [ {b_7}, %ag_7 ]")
    ir.emit(f"  {bdv} = phi float [ {udxa}, %ag_0 ], [ {udya}, %ag_1 ], [ {udza}, %ag_2 ], [ {bd_3}, %ag_3 ], [ {bd_4}, %ag_4 ], [ {bd_5}, %ag_5 ], [ {bd_6}, %ag_6 ], [ {bd_7}, %ag_7 ]")
    chia = ir.ld_g("%chi", ea64); chida = ir.fmul(ir.ld_g("%dchi_dr", ea64), rda)
    epa = ir.ishl(ea64, "4", "i64"); phi_a = ir.ld_g4("%ephi", epa); dphi_a = ir.ld_g4("%ephi", ir.iadd(epa, "8", "i64"))
    for o in range(4):
        pco = ir.fmul(phi_a[o], chia); pcdo = ir.fma(ir.fmul(dphi_a[o], rda), chia, ir.fmul(phi_a[o], chida))
        ir.emit(f"  {dan[o]} = fadd float {dap[o]}, {ir.fma(bdv, pco, ir.fmul(bv, pcdo))}")
    ir.emit(f"  {ean} = add nuw nsw i32 {ea}, {g_sz}\n  br label %pa_a_lp")
    ir.emit("pa_a_fin:")
    ga_s = [ir.shfl_sum32(dap[o]) for o in range(4)]
    if bx == 384:
        ir.emit(f"  br i1 {ir.icmp('eq', ln_a, '0')}, label %pa_a_st, label %pa_s0")
        ir.emit("pa_a_st:")
        sb_a = ir.iadd("1600", ir.ishl(gid, "2"))
        for o in range(4): ir.st_s(sb_a if o == 0 else ir.iadd(sb_a, str(o)), ga_s[o])
        ir.emit("  br label %pa_s0")
    else:
        wal = ir.ilshr(ln_a, "5"); lal = ir.iand(ln_a, "31")
        ir.emit(f"  br i1 {ir.icmp('eq', lal, '0')}, label %pa_a_st, label %pa_s0")
        ir.emit("pa_a_st:")
        sb_a = ir.iadd(ir.iadd("1820", ir.ishl(gid, "3")), wal)
        for o in range(4): ir.st_s(sb_a if o == 0 else ir.iadd(sb_a, str(o * 2)), ga_s[o])
        ir.emit("  br label %pa_s0")

    # pa_const: 192t (bx=768) or 96t (bx=384) -> preload ds0..2, dds0..2, w3, wa, moments, inv_std, inv0, invp, gE!
    ir.emit("pa_const:")
    ct = ir.isub(tid, str(ang_end)); ct64 = ir.zext64(ct)
    def emit_ge_warp(ln_g, next_lbl):
        ir.emit(f"  br i1 {ir.icmp('eq', '%N', '%N_frame')}, label %pc_ge_b1, label %pc_ge_bm")
        ir.emit("pc_ge_b1:\n  br label %yg_lp\nyg_lp:")
        yi_p = ir.tmp("yip"); yi_n = ir.tmp("yin"); ys_p = ir.tmp("ysp"); ys_n = ir.tmp("ysn")
        ir.emit(f"  {yi_p} = phi i32 [ {ln_g}, %pc_ge_b1 ], [ {yi_n}, %yg_b ]")
        ir.emit(f"  {ys_p} = phi float [ {zero}, %pc_ge_b1 ], [ {ys_n}, %yg_b ]")
        ir.emit(f"  br i1 {ir.icmp('slt', yi_p, '%N')}, label %yg_b, label %yg_e\nyg_b:")
        ir.emit(f"  {ys_n} = fadd float {ys_p}, {ir.ld_g('%y_atom', ir.zext64(yi_p))}")
        ir.emit(f"  {yi_n} = add nuw nsw i32 {yi_p}, 32\n  br label %yg_lp\nyg_e:")
        ep_tot = ir.shfl_sum32(ys_p)
        ir.emit(f"  br i1 {ir.icmp('eq', ln_g, '0')}, label %yg_st, label %{next_lbl}\nyg_st:")
        nf_g = ir.sitofp32("%N"); de_g = ir.fsub(ep_tot, ir.ld_g("%e_tgts", "0"))
        gE_b1 = ir.fdiv_fast(ir.fmul(ir.fmul(f32_lit(2.0), "%pe"), de_g), ir.fmul(nf_g, nf_g))
        ir.st_s("1794", gE_b1)
        ir.emit(f"  br i1 {ir.icmp('eq', atom, '0')}, label %yg_sc, label %{next_lbl}\nyg_sc:")
        ir.st_g("%scalars", "0", gE_b1); ir.st_g("%scalars", "11", ir.fmul(gE_b1, nf_g))
        ir.emit(f"  br label %{next_lbl}\npc_ge_bm:")
        ir.emit(f"  br i1 {ir.icmp('eq', ln_g, '0')}, label %yg_bm, label %{next_lbl}\nyg_bm:")
        fb_bm = ir.tmp("fbbm"); ir.emit(f"  {fb_bm} = sdiv i32 {atom}, %N_frame")
        ir.st_s("1794", ir.ld_g("%scalars", ir.zext64(fb_bm)))
        ir.emit(f"  br label %{next_lbl}")

    if bx == 384:
        # ALL 96 threads load zero[0..95] + ds0,dds0,ds1,dds1,ds2,dds2,w3!
        ir.st_s(ct, zero)
        for s_off, slot in ((768, 1), (864, 2), (960, 4), (1056, 5), (1152, 7), (1248, 8)):
            ir.st_s(ir.iadd(str(s_off), ct), ir.ld_g("%fc", ir.iadd(a864, ir.iadd(str(slot * 96), ct64, "i64"), "i64")))
        ir.st_s(ir.iadd("1344", ct), ir.ld_g("%theta", ir.iadd(str(OFF_W3), ct64, "i64")))
        ir.emit(f"  br i1 {ir.icmp('ult', ct, '70')}, label %pc_ist, label %pc_w_chk")
        ir.emit("pc_ist:")
        ir.st_s(ir.iadd("1480", ct), ir.ld_g("%inv_std", ct64))
        ir.emit("  br label %pc_w_chk")
        ir.emit("pc_w_chk:")
        ir.emit(f"  br i1 {ir.icmp('ult', ct, '32')}, label %pc_ge_go, label %pc_wm_chk")
        ir.emit("pc_ge_go:")
        emit_ge_warp(ct, "pa_s0")
        ir.emit("pc_wm_chk:")
        wk = ir.isub(ct, "32")
        ir.emit(f"  br i1 {ir.icmp('ult', wk, '40')}, label %pc_wm, label %pc_inv_chk")
        ir.emit("pc_wm:")
        wk64 = ir.zext64(wk)
        is_w1 = ir.icmp("ult", wk, "16"); is_w2 = ir.icmp("ult", wk, "32")
        th_off = ir.sel(is_w1, ir.iadd(str(OFF_WA1), wk), ir.sel(is_w2, ir.iadd(str(OFF_WA2), ir.isub(wk, "16")), ir.iadd(str(OFF_WP2), ir.isub(wk, "32")), "i32"), "i32")
        wv = ir.ld_g("%theta", ir.zext64(th_off))
        loc16 = ir.iand(wk, "15"); add1 = ir.iand(is_w2, ir.icmp("eq", ir.ilshr(loc16, "2"), ir.iand(loc16, "3")), "i1")
        ir.st_s(ir.iadd("1440", wk), ir.sel(add1, ir.fadd(wv, f32_lit(1.0)), wv))
        ir.st_s(ir.iadd("1550", wk), ir.ld_g("%moments", ir.iadd(ir.imul(a64, "40", "i64"), wk64, "i64")))
        ir.emit("  br label %pa_s0")
        ir.emit("pc_inv_chk:")
        ir.emit(f"  br i1 {ir.icmp('eq', ct, '95')}, label %pc_inv, label %pa_s0")
        ir.emit("pc_inv:")
        ir.st_s("1676", ir.ld_g("%inv0", a64)); ir.st_s("1677", ir.ld_g("%invp", a64))
        ir.emit("  br label %pa_s0")
    else:
        # 192t: 0..95 = fc/w3/zero; 96..127 = ge_warp; 128..191 = wa/moments/inv_std/inv0/invp
        ir.emit(f"  br i1 {ir.icmp('ult', ct, '96')}, label %pc_fc, label %pc_hi")
        ir.emit("pc_fc:")
        ir.st_s(ct, zero)
        for s_off, slot in ((768, 1), (864, 2), (960, 4), (1056, 5), (1152, 7), (1248, 8)):
            ir.st_s(ir.iadd(str(s_off), ct), ir.ld_g("%fc", ir.iadd(a864, ir.iadd(str(slot * 96), ct64, "i64"), "i64")))
        ir.st_s(ir.iadd("1344", ct), ir.ld_g("%theta", ir.iadd(str(OFF_W3), ct64, "i64")))
        ir.emit("  br label %pa_s0")
        ir.emit("pc_hi:")
        ir.emit(f"  br i1 {ir.icmp('ult', ct, '128')}, label %pc_ge_go, label %pc_u64")
        ir.emit("pc_ge_go:")
        emit_ge_warp(ir.isub(ct, "96"), "pa_s0")
        ir.emit("pc_u64:")
        u64 = ir.isub(ct, "128"); u64_64 = ir.zext64(u64)
        ir.st_s(ir.iadd("1480", u64), ir.ld_g("%inv_std", u64_64))
        ir.emit(f"  br i1 {ir.icmp('ult', u64, '40')}, label %pc_wm, label %pc_tail")
        ir.emit("pc_wm:")
        is_w1 = ir.icmp("ult", u64, "16"); is_w2 = ir.icmp("ult", u64, "32")
        th_off = ir.sel(is_w1, ir.iadd(str(OFF_WA1), u64), ir.sel(is_w2, ir.iadd(str(OFF_WA2), ir.isub(u64, "16")), ir.iadd(str(OFF_WP2), ir.isub(u64, "32")), "i32"), "i32")
        wv = ir.ld_g("%theta", ir.zext64(th_off))
        loc16 = ir.iand(u64, "15"); add1 = ir.iand(is_w2, ir.icmp("eq", ir.ilshr(loc16, "2"), ir.iand(loc16, "3")), "i1")
        ir.st_s(ir.iadd("1440", u64), ir.sel(add1, ir.fadd(wv, f32_lit(1.0)), wv))
        ir.st_s(ir.iadd("1550", u64), ir.ld_g("%moments", ir.iadd(ir.imul(a64, "40", "i64"), u64_64, "i64")))
        ir.emit("  br label %pa_s0")
        ir.emit("pc_tail:")
        ir.emit(f"  br i1 {ir.icmp('ult', u64, '46')}, label %pc_ist2, label %pc_inv_chk")
        ir.emit("pc_ist2:")
        ik2 = ir.iadd("64", ir.isub(u64, "40"))
        ir.st_s(ir.iadd("1480", ik2), ir.ld_g("%inv_std", ir.zext64(ik2)))
        ir.emit("  br label %pa_s0")
        ir.emit("pc_inv_chk:")
        ir.emit(f"  br i1 {ir.icmp('eq', u64, '46')}, label %pc_inv, label %pa_s0")
        ir.emit("pc_inv:")
        ir.st_s("1676", ir.ld_g("%inv0", a64)); ir.st_s("1677", ir.ld_g("%invp", a64))
        ir.emit("  br label %pa_s0")

    ir.emit("pa_s0:")
    ir.syncthreads()

    # ---- PHASE B1 (NO pa_r1, NO pa_s1!) ----
    def ld_ms_dyn(ch_i): return ir.ld_s(ir.iadd("1550", ch_i))
    def ld_mds_dyn(ch_i): return ir.ld_s(ir.iadd("1590", ch_i))
    def ld_mds_pb1(ch_i):
        if bx == 384:
            return ir.ld_s(ir.iadd("1590", ch_i))
        pb = ir.iadd("1800", ir.ishl(ch_i, "1"))
        return ir.fadd(ir.ld_s(pb), ir.ld_s(ir.iadd(pb, "1")))
    def ld_mds_pb1_c(ch_c):
        if bx == 384:
            return ir.ld_s_const(1590 + ch_c)
        return ir.fadd(ir.ld_s_const(1800 + ch_c * 2), ir.ld_s_const(1801 + ch_c * 2))

    a72 = ir.imul(a64, "72", "i64")
    def st_dd_c(col, raw_d):
        val = ir.fmul(raw_d, ir.ld_s_const(1480 + col)); ir.st_s(str(col), val)
        ir.st_g("%desc_dot", a72 if col == 0 else ir.iadd(a72, str(col), "i64"), val)
    def st_dd_dyn(col_i, raw_d):
        val = ir.fmul(raw_d, ir.ld_s(ir.iadd("1480", col_i))); ir.st_s(col_i, val)
        ir.st_g("%desc_dot", ir.iadd(a72, ir.zext64(col_i), "i64"), val)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '160')}, label %pb1, label %pb1_s")
    ir.emit("pb1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pb1_lo, label %pb1_hi")
    ir.emit("pb1_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pb1_w0, label %pb1_w1")
    ir.emit("pb1_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '12')}, label %pb1_a1, label %pb1_s")
    ir.emit("pb1_a1:")
    invp_b0 = ir.ld_s_const(1677); divp_db0 = ir.fmul(ir.fmul(f32_lit(0.5), invp_b0), ld_mds_pb1_c(1))
    invp_db0 = ir.fmul(ir.fneg(ir.fmul(invp_b0, invp_b0)), divp_db0)
    m_a1 = ir.ilshr(tid, "2"); c_a1 = ir.iand(tid, "3")
    w1_col = [ir.ld_s(ir.iadd(str(1440 + r * 4), c_a1)) for r in range(4)]
    m1_b = ir.iadd("8", ir.ishl(m_a1, "2")); md1_b = ir.iadd("10", ir.ishl(m_a1, "2"))
    xm1 = [ir.fmul(ld_ms_dyn(m1_b if r == 0 else ir.iadd(m1_b, str(r))), invp_b0) for r in range(4)]
    xdm1 = [ir.fma(ld_mds_pb1(md1_b if r == 0 else ir.iadd(md1_b, str(r))), invp_b0, ir.fmul(ld_ms_dyn(m1_b if r == 0 else ir.iadd(m1_b, str(r))), invp_db0)) for r in range(4)]
    ir.st_s(ir.iadd("1632", tid), ir.dot4(xm1, w1_col)); ir.st_s(ir.iadd("1644", tid), ir.dot4(xdm1, w1_col))
    ir.emit("  br label %pb1_s")
    ir.emit("pb1_w1:")
    m_a2 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', m_a2, '5')}, label %pb1_a2, label %pb1_s")
    ir.emit("pb1_a2:")
    invp_b1 = ir.ld_s_const(1677); divp_db1 = ir.fmul(ir.fmul(f32_lit(0.5), invp_b1), ld_mds_pb1_c(1))
    invp_db1 = ir.fmul(ir.fneg(ir.fmul(invp_b1, invp_b1)), divp_db1)
    wp0_b = [ir.ld_s_const(1472 + r * 2) for r in range(4)]; wp1_b = [ir.ld_s_const(1472 + r * 2 + 1) for r in range(4)]
    m2_b = ir.iadd("20", ir.ishl(m_a2, "2")); md2_b = ir.iadd("22", ir.ishl(m_a2, "2"))
    xm2 = [ir.fmul(ld_ms_dyn(m2_b if k == 0 else ir.iadd(m2_b, str(k))), invp_b1) for k in range(4)]
    xdm2 = [ir.fma(ld_mds_pb1(md2_b if k == 0 else ir.iadd(md2_b, str(k))), invp_b1, ir.fmul(ld_ms_dyn(m2_b if k == 0 else ir.iadd(m2_b, str(k))), invp_db1)) for k in range(4)]
    a2m = _align4_s(ir, xm2, 1456); a2dm = _align4_s(ir, xdm2, 1456)
    a2_s = ir.iadd("1682", ir.ishl(m_a2, "2")); a2d_s = ir.iadd("1702", ir.ishl(m_a2, "2"))
    for k in range(4):
        ir.st_s(a2_s if k == 0 else ir.iadd(a2_s, str(k)), a2m[k]); ir.st_s(a2d_s if k == 0 else ir.iadd(a2d_s, str(k)), a2dm[k])
    ir.st_s(ir.iadd("1656", m_a2), ir.dot4(a2m, wp0_b)); ir.st_s(ir.iadd("1661", m_a2), ir.dot4(a2m, wp1_b))
    ir.st_s(ir.iadd("1666", m_a2), ir.dot4(a2dm, wp0_b)); ir.st_s(ir.iadd("1671", m_a2), ir.dot4(a2dm, wp1_b))
    ir.emit("  br label %pb1_s")
    ir.emit("pb1_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pb1_w2, label %pb1_w34")
    ir.emit("pb1_w2:")
    t2_b1 = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', t2_b1, '10')}, label %pb1_s0_go, label %pb1_s")
    ir.emit("pb1_s0_go:")
    ir.emit(f"  br i1 {ir.icmp('ult', t2_b1, '8')}, label %pb1_s0, label %pb1_div_chk")
    ir.emit("pb1_s0:")
    inv0_b2 = ir.ld_s_const(1676); div0_db2 = ir.fmul(ir.fmul(f32_lit(0.5), inv0_b2), ld_mds_pb1_c(0))
    inv0_db2 = ir.fmul(ir.fneg(ir.fmul(inv0_b2, inv0_b2)), div0_db2)
    st_dd_dyn(t2_b1, ir.fma(ld_mds_pb1(ir.iadd("2", t2_b1)), inv0_b2, ir.fmul(ld_ms_dyn(t2_b1), inv0_db2)))
    ir.st_g("%desc_dot", ir.iadd(a72, ir.iadd("62", ir.zext64(t2_b1), "i64"), "i64"), zero)
    ir.emit("  br label %pb1_s")
    ir.emit("pb1_div_chk:")
    ir.emit(f"  br i1 {ir.icmp('eq', t2_b1, '8')}, label %pb1_d0, label %pb1_d1")
    ir.emit("pb1_d0:")
    st_dd_c(60, ir.fmul(ir.fmul(f32_lit(0.5), ir.ld_s_const(1676)), ld_mds_pb1_c(0)))
    ir.emit("  br label %pb1_s")
    ir.emit("pb1_d1:")
    st_dd_c(61, ir.fmul(ir.fmul(f32_lit(0.5), ir.ld_s_const(1677)), ld_mds_pb1_c(1)))
    ir.emit("  br label %pb1_s")
    ir.emit("pb1_w34:")
    mc_i = ir.isub(tid, "96")
    if bx == 384:
        ir.emit(f"  br i1 {ir.icmp('ult', mc_i, '2')}, label %pb1_id, label %pb1_s")
        ir.emit("pb1_id:")
        inv_c = ir.ld_s(ir.iadd("1676", mc_i)); div_dc = ir.fmul(ir.fmul(f32_lit(0.5), inv_c), ir.ld_s(ir.iadd("1590", mc_i)))
        ir.st_s(ir.iadd("1678", mc_i), ir.fmul(ir.fneg(ir.fmul(inv_c, inv_c)), div_dc))
        ir.st_s(ir.iadd("1680", mc_i), div_dc)
        ir.emit("  br label %pb1_s")
    else:
        ir.emit(f"  br i1 {ir.icmp('ult', mc_i, '42')}, label %pb1_mst, label %pb1_s")
        ir.emit("pb1_mst:")
        mtot = ld_mds_pb1(mc_i); ir.st_s(ir.iadd("1590", mc_i), mtot)
        ir.emit(f"  br i1 {ir.icmp('ult', mc_i, '2')}, label %pb1_id, label %pb1_s")
        ir.emit("pb1_id:")
        inv_c = ir.ld_s(ir.iadd("1676", mc_i)); div_dc = ir.fmul(ir.fmul(f32_lit(0.5), inv_c), mtot)
        ir.st_s(ir.iadd("1678", mc_i), ir.fmul(ir.fneg(ir.fmul(inv_c, inv_c)), div_dc))
        ir.st_s(ir.iadd("1680", mc_i), div_dc)
        ir.emit("  br label %pb1_s")
    ir.emit("pb1_s:")
    ir.syncthreads()

    # ---- PHASE B2 (identical low-reg sequential Q then Qd) ----
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pb2, label %pb2_s")
    ir.emit("pb2:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pb2_lo, label %pb2_hi")
    ir.emit("pb2_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pb2_w0, label %pb2_w1")
    ir.emit("pb2_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '4')}, label %pb2_b2, label %pb2_s")
    ir.emit("pb2_b2:")
    pv_s = [ir.ld_s_const(1656 + m) for m in range(5)]; qv_s = [ir.ld_s_const(1661 + m) for m in range(5)]
    pd_s = [ir.ld_s_const(1666 + m) for m in range(5)]; qd_s = [ir.ld_s_const(1671 + m) for m in range(5)]
    ic0 = ir.icmp("eq", tid, "0"); ic1 = ir.icmp("eq", tid, "1"); ic2 = ir.icmp("eq", tid, "2"); ic3 = ir.icmp("eq", tid, "3")
    is_hi = ir.ior(ic2, ic3, "i1"); is_mid = ir.ior(ic1, ic2, "i1")
    t1_a = [ir.sel(is_hi, qd_s[m], pd_s[m]) for m in range(5)]; t1_b = [ir.sel(ic3, qv_s[m], pv_s[m]) for m in range(5)]; t1_c = [ir.sel(ic0, pv_s[m], qv_s[m]) for m in range(5)]
    t2_a = [ir.sel(ic1, qd_s[m], pd_s[m]) for m in range(5)]; t2_b = [ir.sel(ic1, pv_s[m], qv_s[m]) for m in range(5)]
    st_dd_dyn(ir.iadd("48", tid), ir.fma(ir.sel(is_mid, f32_lit(S3), zero), _b222_T_ir(ir, t2_a, t2_b, t2_b), ir.fmul(ir.sel(is_mid, f32_lit(2.0 * S3), f32_lit(3.0)), _b222_T_ir(ir, t1_a, t1_b, t1_c))))
    ir.emit("  br label %pb2_s")
    ir.emit("pb2_w1:")
    pr_i = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', pr_i, '8')}, label %pb2_pr, label %pb2_s")
    ir.emit("pb2_pr:")
    b_pr = ir.ilshr(pr_i, "2"); c_pr = ir.iand(pr_i, "3"); is_pb0 = ir.icmp("eq", b_pr, "0"); is_c0p = ir.icmp("eq", c_pr, "0")
    p_base = ir.sel(is_pb0, "1656", "1661", "i32")
    pv = [ir.ld_s(p_base if m == 0 else ir.iadd(p_base, str(m))) for m in range(5)]
    Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4])); Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2]); Q01 = ir.fmul(f32_lit(INV_S2), pv[0]); Q12 = ir.fmul(f32_lit(INV_S2), pv[1]); Q02 = ir.fmul(f32_lit(INV_S2), pv[3])
    ir.emit(f"  br i1 {is_c0p}, label %pb2_stQ, label %pb2_pr2")
    ir.emit("pb2_stQ:")
    qb = ir.sel(is_pb0, "1722", "1728", "i32")
    for idx_q, vq in enumerate((Q00, Q11, Q22, Q01, Q12, Q02)): ir.st_s(qb if idx_q == 0 else ir.iadd(qb, str(idx_q)), vq)
    ir.emit("  br label %pb2_pr2")
    ir.emit("pb2_pr2:")
    ax = ir.ld_s(ir.iadd("1632", c_pr)); ay = ir.ld_s(ir.iadd("1636", c_pr)); az = ir.ld_s(ir.iadd("1640", c_pr))
    adx = ir.ld_s(ir.iadd("1644", c_pr)); ady = ir.ld_s(ir.iadd("1648", c_pr)); adz = ir.ld_s(ir.iadd("1652", c_pr))
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    qdx0 = ir.dot3(Q00, Q01, Q02, adx, ady, adz); qdy0 = ir.dot3(Q01, Q11, Q12, adx, ady, adz); qdz0 = ir.dot3(Q02, Q12, Q22, adx, ady, adz)
    pd_base = ir.sel(is_pb0, "1666", "1671", "i32")
    pdv = [ir.ld_s(pd_base if m == 0 else ir.iadd(pd_base, str(m))) for m in range(5)]
    Qd00 = ir.fma(f32_lit(-INV_S6), pdv[2], ir.fmul(f32_lit(INV_S2), pdv[4])); Qd11 = ir.fma(f32_lit(-INV_S6), pdv[2], ir.fmul(f32_lit(-INV_S2), pdv[4]))
    Qd22 = ir.fmul(f32_lit(2.0 * INV_S6), pdv[2]); Qd01 = ir.fmul(f32_lit(INV_S2), pdv[0]); Qd12 = ir.fmul(f32_lit(INV_S2), pdv[1]); Qd02 = ir.fmul(f32_lit(INV_S2), pdv[3])
    ir.emit(f"  br i1 {is_c0p}, label %pb2_stQd, label %pb2_pr3")
    ir.emit("pb2_stQd:")
    qdb = ir.sel(is_pb0, "1734", "1740", "i32")
    for idx_q, vq in enumerate((Qd00, Qd11, Qd22, Qd01, Qd12, Qd02)): ir.st_s(qdb if idx_q == 0 else ir.iadd(qdb, str(idx_q)), vq)
    ir.emit("  br label %pb2_pr3")
    ir.emit("pb2_pr3:")
    qdx = ir.fadd(ir.dot3(Qd00, Qd01, Qd02, ax, ay, az), qdx0)
    qdy = ir.fadd(ir.dot3(Qd01, Qd11, Qd12, ax, ay, az), qdy0)
    qdz = ir.fadd(ir.dot3(Qd02, Qd12, Qd22, ax, ay, az), qdz0)
    st_dd_dyn(ir.iadd("52", pr_i), ir.fmul(f32_lit(2.0), ir.dot3(qx, qy, qz, qdx, qdy, qdz)))
    q_s0 = ir.iadd("1746", ir.imul(pr_i, "3")); qd_s0 = ir.iadd("1770", ir.imul(pr_i, "3"))
    ir.st_s(q_s0, qx); ir.st_s(ir.iadd(q_s0, "1"), qy); ir.st_s(ir.iadd(q_s0, "2"), qz)
    ir.st_s(qd_s0, qdx); ir.st_s(ir.iadd(qd_s0, "1"), qdy); ir.st_s(ir.iadd(qd_s0, "2"), qdz)
    ir.emit("  br label %pb2_s")
    ir.emit("pb2_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pb2_w2, label %pb2_w3")
    ir.emit("pb2_w2:")
    pk = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', pk, '10')}, label %pb2_g12, label %pb2_s")
    ir.emit("pb2_g12:")
    ci_k = ir.sel(ir.icmp("ult", pk, "4"), "0", ir.sel(ir.icmp("ult", pk, "7"), "1", ir.sel(ir.icmp("ult", pk, "9"), "2", "3", "i32"), "i32"), "i32")
    cj_k = ir.sel(ir.icmp("ult", pk, "4"), pk, ir.sel(ir.icmp("ult", pk, "7"), ir.isub(pk, "3"), ir.sel(ir.icmp("eq", pk, "7"), "2", "3", "i32"), "i32"), "i32")
    sc_g = ir.sel(ir.icmp("eq", ci_k, cj_k), f32_lit(1.0), f32_lit(S2))
    a1i = [ir.ld_s(ir.iadd(str(1632 + m * 4), ci_k)) for m in range(3)]; a1j = [ir.ld_s(ir.iadd(str(1632 + m * 4), cj_k)) for m in range(3)]
    a1di = [ir.ld_s(ir.iadd(str(1644 + m * 4), ci_k)) for m in range(3)]; a1dj = [ir.ld_s(ir.iadd(str(1644 + m * 4), cj_k)) for m in range(3)]
    st_dd_dyn(ir.iadd("8", pk), ir.fmul(sc_g, ir.fadd(ir.dot3(a1di[0], a1di[1], a1di[2], a1j[0], a1j[1], a1j[2]), ir.dot3(a1i[0], a1i[1], a1i[2], a1dj[0], a1dj[1], a1dj[2]))))
    g2d = zero
    for m in range(5):
        g2d = ir.fma(ir.ld_s(ir.iadd(str(1702 + m * 4), ci_k)), ir.ld_s(ir.iadd(str(1682 + m * 4), cj_k)),
                     ir.fma(ir.ld_s(ir.iadd(str(1682 + m * 4), ci_k)), ir.ld_s(ir.iadd(str(1702 + m * 4), cj_k)), g2d))
    st_dd_dyn(ir.iadd("18", pk), ir.fmul(sc_g, g2d))
    ir.emit("  br label %pb2_s")
    ir.emit("pb2_w3:")
    pb_t = ir.isub(tid, "96")
    ir.emit(f"  br i1 {ir.icmp('ult', pb_t, '20')}, label %pb2_b112, label %pb2_s")
    ir.emit("pb2_b112:")
    pk3 = ir.ilshr(pb_t, "1"); b3 = ir.iand(pb_t, "1")
    ci3 = ir.sel(ir.icmp("ult", pk3, "4"), "0", ir.sel(ir.icmp("ult", pk3, "7"), "1", ir.sel(ir.icmp("ult", pk3, "9"), "2", "3", "i32"), "i32"), "i32")
    cj3 = ir.sel(ir.icmp("ult", pk3, "4"), pk3, ir.sel(ir.icmp("ult", pk3, "7"), ir.isub(pk3, "3"), ir.sel(ir.icmp("eq", pk3, "7"), "2", "3", "i32"), "i32"), "i32")
    sc_bv = ir.sel(ir.icmp("eq", ci3, cj3), f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2))
    is_b03 = ir.icmp("eq", b3, "0")
    p_o3 = ir.sel(is_b03, "1656", "1661", "i32")
    pr_p = [ir.ld_s(p_o3 if m == 0 else ir.iadd(p_o3, str(m))) for m in range(5)]
    Qp00 = ir.fma(f32_lit(-INV_S6), pr_p[2], ir.fmul(f32_lit(INV_S2), pr_p[4])); Qp11 = ir.fma(f32_lit(-INV_S6), pr_p[2], ir.fmul(f32_lit(-INV_S2), pr_p[4]))
    Qp22 = ir.fmul(f32_lit(2.0 * INV_S6), pr_p[2]); Qp01 = ir.fmul(f32_lit(INV_S2), pr_p[0]); Qp12 = ir.fmul(f32_lit(INV_S2), pr_p[1]); Qp02 = ir.fmul(f32_lit(INV_S2), pr_p[3])
    a1i3 = [ir.ld_s(ir.iadd(str(1632 + m * 4), ci3)) for m in range(3)]; a1j3 = [ir.ld_s(ir.iadd(str(1632 + m * 4), cj3)) for m in range(3)]
    a1di3 = [ir.ld_s(ir.iadd(str(1644 + m * 4), ci3)) for m in range(3)]; a1dj3 = [ir.ld_s(ir.iadd(str(1644 + m * 4), cj3)) for m in range(3)]
    t_a = ir.dot3(a1di3[0], a1di3[1], a1di3[2], ir.dot3(Qp00, Qp01, Qp02, a1j3[0], a1j3[1], a1j3[2]), ir.dot3(Qp01, Qp11, Qp12, a1j3[0], a1j3[1], a1j3[2]), ir.dot3(Qp02, Qp12, Qp22, a1j3[0], a1j3[1], a1j3[2]))
    t_b = ir.dot3(a1i3[0], a1i3[1], a1i3[2], ir.dot3(Qp00, Qp01, Qp02, a1dj3[0], a1dj3[1], a1dj3[2]), ir.dot3(Qp01, Qp11, Qp12, a1dj3[0], a1dj3[1], a1dj3[2]), ir.dot3(Qp02, Qp12, Qp22, a1dj3[0], a1dj3[1], a1dj3[2]))
    t_ab = ir.fadd(t_a, t_b)
    pd_o3 = ir.sel(is_b03, "1666", "1671", "i32")
    prd_p = [ir.ld_s(pd_o3 if m == 0 else ir.iadd(pd_o3, str(m))) for m in range(5)]
    Qdp00 = ir.fma(f32_lit(-INV_S6), prd_p[2], ir.fmul(f32_lit(INV_S2), prd_p[4])); Qdp11 = ir.fma(f32_lit(-INV_S6), prd_p[2], ir.fmul(f32_lit(-INV_S2), prd_p[4]))
    Qdp22 = ir.fmul(f32_lit(2.0 * INV_S6), prd_p[2]); Qdp01 = ir.fmul(f32_lit(INV_S2), prd_p[0]); Qdp12 = ir.fmul(f32_lit(INV_S2), prd_p[1]); Qdp02 = ir.fmul(f32_lit(INV_S2), prd_p[3])
    t_c = ir.dot3(a1i3[0], a1i3[1], a1i3[2], ir.dot3(Qdp00, Qdp01, Qdp02, a1j3[0], a1j3[1], a1j3[2]), ir.dot3(Qdp01, Qdp11, Qdp12, a1j3[0], a1j3[1], a1j3[2]), ir.dot3(Qdp02, Qdp12, Qdp22, a1j3[0], a1j3[1], a1j3[2]))
    st_dd_dyn(ir.iadd("28", pb_t), ir.fmul(sc_bv, ir.fadd(t_ab, t_c)))
    ir.emit("  br label %pb2_s")
    ir.emit("pb2_s:")
    ir.syncthreads()

    # ---- PHASE C (ZERO global loads for ds/dds/w3!) ----
    c_ch, _, is_c96, mv1, mv2 = _emit_mv_helpers(ir, bx, tid, zero)
    c_ch64 = ir.zext64(c_ch)
    def st_dfc_c96(slot, v): ir.st_g("%dfc", ir.iadd(a864, ir.iadd(str(slot * 96), c_ch64, "i64"), "i64"), v)

    z0d_s = mv1(WTH_W0, 0)
    ir.emit(f"  br i1 {is_c96}, label %dl0_a, label %dl0_s")
    ir.emit("dl0_a:")
    ds0_v = ir.ld_s(ir.iadd("768", c_ch)); h0d_v = ir.fmul(ds0_v, z0d_s)
    ir.st_s(ir.iadd("96", c_ch), h0d_v); st_dfc_c96(0, h0d_v); ir.st_s(ir.iadd("384", c_ch), z0d_s)
    ir.emit("  br label %dl0_s")
    ir.emit("dl0_s:")
    h0d_r = ir.tmp("h0dr"); ir.emit(f"  {h0d_r} = phi float [ {h0d_v}, %dl0_a ], [ {zero}, %pb2_s ]")
    ir.syncthreads()

    z1d_s = mv1(WTH_W1, 96)
    ir.emit(f"  br i1 {is_c96}, label %dl1_a, label %dl1_s")
    ir.emit("dl1_a:")
    ds1_v = ir.ld_s(ir.iadd("960", c_ch)); h1d_v = ir.fma(ds1_v, z1d_s, h0d_r)
    ir.st_s(c_ch, h1d_v); st_dfc_c96(1, h1d_v); ir.st_s(ir.iadd("576", c_ch), z1d_s)
    ir.emit("  br label %dl1_s")
    ir.emit("dl1_s:")
    h1d_r = ir.tmp("h1dr"); ir.emit(f"  {h1d_r} = phi float [ {h1d_v}, %dl1_a ], [ {zero}, %dl0_s ]")
    ir.syncthreads()

    z2d_s = mv1(WTH_W2, 0)
    ir.emit(f"  br i1 {is_c96}, label %dl2_a, label %dl2_s")
    ir.emit("dl2_a:")
    ds2_v = ir.ld_s(ir.iadd("1152", c_ch)); h2d_v = ir.fma(ds2_v, z2d_s, h1d_r); st_dfc_c96(2, h2d_v)
    w3_v = ir.ld_s(ir.iadd("1344", c_ch))
    gE_v = ir.ld_s_const(1794); bh2_v = ir.fmul(gE_v, w3_v); bh2d_v = w3_v; dds2_v = ir.ld_s(ir.iadd("1248", c_ch))
    bz2_v = ir.fma(bh2d_v, ir.fmul(dds2_v, z2d_s), ir.fmul(bh2_v, ds2_v)); bz2d_v = ir.fmul(bh2d_v, ds2_v)
    ir.st_s(ir.iadd("192", c_ch), bz2_v); ir.st_s(ir.iadd("288", c_ch), bz2d_v); st_dfc_c96(7, bz2_v); st_dfc_c96(8, bz2d_v)
    ir.emit("  br label %dl2_s")
    ir.emit("dl2_s:")
    bh2_r = ir.tmp("bh2r"); bh2d_r = ir.tmp("bh2dr")
    ir.emit(f"  {bh2_r} = phi float [ {bh2_v}, %dl2_a ], [ {zero}, %dl1_s ]")
    ir.emit(f"  {bh2d_r} = phi float [ {bh2d_v}, %dl2_a ], [ {zero}, %dl1_s ]")
    ir.syncthreads()

    rb2_a, rb2_b = mv2(WTH_W2T, 192, 288)
    ir.emit(f"  br i1 {is_c96}, label %rb2_a, label %rb2_s")
    ir.emit("rb2_a:")
    bh1_v = ir.fadd(bh2_r, rb2_a); bh1d_v = ir.fadd(bh2d_r, rb2_b)
    dds1_v = ir.ld_s(ir.iadd("1056", c_ch)); z1d_ld = ir.ld_s(ir.iadd("576", c_ch)); ds1_ld = ir.ld_s(ir.iadd("960", c_ch))
    bz1_v = ir.fma(bh1d_v, ir.fmul(dds1_v, z1d_ld), ir.fmul(bh1_v, ds1_ld)); bz1d_v = ir.fmul(bh1d_v, ds1_ld)
    ir.st_s(c_ch, bz1_v); ir.st_s(ir.iadd("96", c_ch), bz1d_v); st_dfc_c96(5, bz1_v); st_dfc_c96(6, bz1d_v)
    ir.emit("  br label %rb2_s")
    ir.emit("rb2_s:")
    bh1_r = ir.tmp("bh1r"); bh1d_r = ir.tmp("bh1dr")
    ir.emit(f"  {bh1_r} = phi float [ {bh1_v}, %rb2_a ], [ {zero}, %dl2_s ]")
    ir.emit(f"  {bh1d_r} = phi float [ {bh1d_v}, %rb2_a ], [ {zero}, %dl2_s ]")
    ir.syncthreads()

    rb1_a, rb1_b = mv2(WTH_W1T, 0, 96)
    ir.emit(f"  br i1 {is_c96}, label %rb1_a, label %rb1_s")
    ir.emit("rb1_a:")
    bh0_v = ir.fadd(bh1_r, rb1_a); bh0d_v = ir.fadd(bh1d_r, rb1_b)
    dds0_v = ir.ld_s(ir.iadd("864", c_ch)); z0d_ld = ir.ld_s(ir.iadd("384", c_ch)); ds0_ld = ir.ld_s(ir.iadd("768", c_ch))
    bz0_v = ir.fma(bh0d_v, ir.fmul(dds0_v, z0d_ld), ir.fmul(bh0_v, ds0_ld)); bz0d_v = ir.fmul(bh0d_v, ds0_ld)
    ir.st_s(ir.iadd("192", c_ch), bz0_v); ir.st_s(ir.iadd("288", c_ch), bz0d_v); st_dfc_c96(3, bz0_v); st_dfc_c96(4, bz0d_v)
    ir.emit("  br label %rb1_s")
    ir.emit("rb1_s:")
    ir.syncthreads()

    rb0_a, rb0_b = mv2(WTH_W0T, 192, 288)
    ir.emit(f"  br i1 {ir.iand(is_c96, ir.icmp('ult', c_ch, '70'), 'i1')}, label %rb0_st, label %pd_s0")
    ir.emit("rb0_st:")
    ir.st_s(c_ch, rb0_a); ir.st_s(ir.iadd("96", c_ch), rb0_b)
    ir.emit("  br label %pd_s0")
    ir.emit("pd_s0:")
    ir.syncthreads()

    # ---- PHASE D (MERGED pd3+pd4 -> ONLY 2 BARRIERS!) ----
    a40 = ir.imul(a64, "40", "i64")
    def ld_bds_c(is_d, col): return ir.fmul(ir.ld_s_const((96 if is_d else 0) + col), ir.ld_s_const(1480 + col))
    def ld_bds_dyn(is_d, col_i): return ir.fmul(ir.ld_s(ir.iadd("96", col_i) if is_d else col_i), ir.ld_s(ir.iadd("1480", col_i)))
    def st_roag_dyn(ch_i, val):
        p = ir.tmp("rop"); old = ir.tmp("roo")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) %ro_acc, i64 {ir.zext64(ch_i)}")
        ir.emit(f"  {old} = atomicrmw fadd ptr addrspace(1) {p}, float {val} monotonic, align 4")
    def st_bm_dyn(ptr, ch_i, val): ir.st_g(ptr, ir.iadd(a40, ir.zext64(ch_i), "i64"), val)
    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    def load_sym_row_c(c_v, is_d, off0, diag_sc, off_sc, step=1, dyn_off=""):
        i0 = ir.icmp("eq", c_v, "0"); i1 = ir.icmp("eq", c_v, "1"); i2 = ir.icmp("eq", c_v, "2")
        row = []
        for col in range(4):
            ks_t = tri_cols[col]
            col_idx = ir.sel(i0, str(off0 + ks_t[0] * step), ir.sel(i1, str(off0 + ks_t[1] * step), ir.sel(i2, str(off0 + ks_t[2] * step), str(off0 + ks_t[3] * step), "i32"), "i32"), "i32")
            if dyn_off: col_idx = ir.iadd(col_idx, dyn_off)
            sc = ir.sel(i0, diag_sc if col == 0 else off_sc, ir.sel(i1, diag_sc if col == 1 else off_sc, ir.sel(i2, diag_sc if col == 2 else off_sc, diag_sc if col == 3 else off_sc)))
            row.append(ir.fmul(sc, ld_bds_dyn(is_d, col_idx)))
        return row

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '160')}, label %pd1, label %pd1_s")
    ir.emit("pd1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pd1_lo, label %pd1_hi")
    ir.emit("pd1_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pd1_w0, label %pd1_w1")
    ir.emit("pd1_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '8')}, label %pd1_s0, label %pd1_s")
    ir.emit("pd1_s0:")
    inv0_d0 = ir.ld_s_const(1676); inv0_dd0 = ir.ld_s_const(1678)
    lt_m4 = ir.ld_g("%ltype", a64, "i32", 4)
    st_roag_dyn(ir.iadd("40", ir.iadd(ir.ishl(lt_m4, "3"), tid)), ld_bds_dyn(False, ir.iadd("62", tid)))
    bx0 = ld_bds_dyn(False, tid); bx0d = ld_bds_dyn(True, tid)
    st_bm_dyn("%bm", tid, ir.fma(bx0, inv0_d0, ir.fmul(bx0d, inv0_dd0))); st_bm_dyn("%bmd", tid, ir.fmul(bx0d, inv0_d0))
    ir.emit("  br label %pd1_s")
    ir.emit("pd1_w1:")
    t1 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', t1, '12')}, label %pd1_g1, label %pd1_s")
    ir.emit("pd1_g1:")
    mg1 = ir.ilshr(t1, "2"); cg1 = ir.iand(t1, "3"); m4g = ir.ishl(mg1, "2")
    a1_m = [ir.ld_s(ir.iadd(str(1632 + j), m4g)) for j in range(4)]; a1d_m = [ir.ld_s(ir.iadd(str(1644 + j), m4g)) for j in range(4)]
    S1_r = load_sym_row_c(cg1, False, 8, f32_lit(2.0), f32_lit(S2), 1); S1d_r = load_sym_row_c(cg1, True, 8, f32_lit(2.0), f32_lit(S2), 1)
    ir.st_s(ir.iadd("192", t1), ir.fadd(ir.dot4(a1_m, S1_r), ir.dot4(a1d_m, S1d_r))); ir.st_s(ir.iadd("204", t1), ir.dot4(a1_m, S1d_r))
    ir.emit("  br label %pd1_s")
    ir.emit("pd1_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pd1_w2, label %pd1_w34")
    ir.emit("pd1_w2:")
    t2 = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', t2, '24')}, label %pd1_pr, label %pd1_s")
    ir.emit("pd1_pr:")
    pi_d = ir.ilshr(ir.imul(t2, "11"), "5"); m_d = ir.isub(t2, ir.imul(pi_d, "3")); bi_d = ir.ilshr(pi_d, "2"); ci_d = ir.iand(pi_d, "3")
    Cm_r = load_sym_row_c(ci_d, False, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, bi_d)
    Cmd_r = load_sym_row_c(ci_d, True, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, bi_d)
    dqc = ir.fmul(f32_lit(2.0), ld_bds_dyn(False, ir.iadd("52", pi_d))); dqdc = ir.fmul(f32_lit(2.0), ld_bds_dyn(True, ir.iadd("52", pi_d)))
    qm = ir.ld_s(ir.iadd("1746", t2)); qdm = ir.ld_s(ir.iadd("1770", t2)); m4p = ir.ishl(m_d, "2")
    a1_r = [ir.ld_s(ir.iadd(str(1632 + j), m4p)) for j in range(4)]; a1d_r = [ir.ld_s(ir.iadd(str(1644 + j), m4p)) for j in range(4)]
    cm_v = ir.dot4(Cm_r, a1_r); cdm_v = ir.dot4(Cmd_r, a1_r); cmd_v = ir.dot4(Cmd_r, a1d_r)
    ir.st_s(ir.iadd("264", t2), ir.fma(dqdc, qdm, ir.fma(dqc, qm, ir.fadd(cm_v, cmd_v))))
    ir.st_s(ir.iadd("288", t2), ir.fma(dqdc, qm, cdm_v))
    ir.st_s(ir.iadd("312", t2), ir.fma(dqdc, qdm, ir.fma(dqc, qm, ir.fma(f32_lit(0.5), cm_v, cmd_v))))
    wm_v = ir.fmul(dqdc, qm); ir.st_s(ir.iadd("336", t2), wm_v); ir.st_s(ir.iadd("360", t2), ir.fma(f32_lit(0.5), cdm_v, wm_v))
    ir.emit("  br label %pd1_s")
    ir.emit("pd1_w34:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pd1_w3, label %pd1_w4")
    ir.emit("pd1_w3:")
    bk = ir.isub(tid, "96")
    ir.emit(f"  br i1 {ir.icmp('ult', bk, '7')}, label %pd1_b7, label %pd1_s")
    ir.emit("pd1_b7:")
    p_s = [ir.ld_s_const(1656 + m) for m in range(5)]; q_s = [ir.ld_s_const(1661 + m) for m in range(5)]
    pd_s = [ir.ld_s_const(1666 + m) for m in range(5)]; qd_s = [ir.ld_s_const(1671 + m) for m in range(5)]
    bu = [ir.sel(ir.ior(ir.icmp("eq", bk, "3"), ir.icmp("eq", bk, "4"), "i1"), pd_s[m], ir.sel(ir.ior(ir.icmp("eq", bk, "2"), ir.icmp("eq", bk, "6"), "i1"), q_s[m], p_s[m])) for m in range(5)]
    bv = [ir.sel(ir.icmp("uge", bk, "5"), qd_s[m], ir.sel(ir.ior(ir.icmp("eq", bk, "0"), ir.icmp("eq", bk, "3"), "i1"), p_s[m], q_s[m])) for m in range(5)]
    res_b = _b222_B_ir(ir, bu, bv); b_dst = ir.iadd("384", ir.imul(bk, "5"))
    for m in range(5): ir.st_s(b_dst if m == 0 else ir.iadd(b_dst, str(m)), res_b[m])
    ir.emit("  br label %pd1_s")
    ir.emit("pd1_w4:")
    t4 = ir.isub(tid, "128")
    ir.emit(f"  br i1 {ir.icmp('ult', t4, '20')}, label %pd1_s2d, label %pd1_s")
    ir.emit("pd1_s2d:")
    mi4 = ir.ilshr(t4, "2"); ci4 = ir.iand(t4, "3"); m4_4 = ir.ishl(mi4, "2")
    a2_4 = [ir.ld_s(ir.iadd(str(1682 + j), m4_4)) for j in range(4)]; a2d_4 = [ir.ld_s(ir.iadd(str(1702 + j), m4_4)) for j in range(4)]
    S2_4 = load_sym_row_c(ci4, False, 18, f32_lit(2.0), f32_lit(S2), 1); S2d_4 = load_sym_row_c(ci4, True, 18, f32_lit(2.0), f32_lit(S2), 1)
    ir.st_s(ir.iadd("420", t4), ir.fadd(ir.dot4(a2_4, S2_4), ir.dot4(a2d_4, S2d_4))); ir.st_s(ir.iadd("440", t4), ir.dot4(a2_4, S2d_4))
    ir.emit("  br label %pd1_s")
    ir.emit("pd1_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pd2, label %pd2_s")
    ir.emit("pd2:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pd2_w0, label %pd2_w13")
    ir.emit("pd2_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '24')}, label %pd2_b1, label %pd2_s")
    ir.emit("pd2_b1:")
    pi_2 = ir.ilshr(ir.imul(tid, "11"), "5"); m_2 = ir.isub(tid, ir.imul(pi_2, "3"))
    b_2 = ir.ilshr(pi_2, "2"); c_2 = ir.iand(pi_2, "3"); is_b0_2 = ir.icmp("eq", b_2, "0")
    qb2 = ir.sel(is_b0_2, "1722", "1728", "i32"); qdb2 = ir.sel(is_b0_2, "1734", "1740", "i32")
    is_m0 = ir.icmp("eq", m_2, "0"); is_m1 = ir.icmp("eq", m_2, "1")
    o0 = ir.sel(is_m0, "0", ir.sel(is_m1, "3", "5", "i32"), "i32")
    o1 = ir.sel(is_m0, "3", ir.sel(is_m1, "1", "4", "i32"), "i32")
    o2 = ir.sel(is_m0, "5", ir.sel(is_m1, "4", "2", "i32"), "i32")
    qr0 = ir.ld_s(ir.iadd(qb2, o0)); qr1 = ir.ld_s(ir.iadd(qb2, o1)); qr2 = ir.ld_s(ir.iadd(qb2, o2))
    qdr0 = ir.ld_s(ir.iadd(qdb2, o0)); qdr1 = ir.ld_s(ir.iadd(qdb2, o1)); qdr2 = ir.ld_s(ir.iadd(qdb2, o2))
    p3_2 = ir.imul(pi_2, "3"); t_b = ir.iadd("264", p3_2); td_b = ir.iadd("288", p3_2)
    tv = [ir.ld_s(t_b), ir.ld_s(ir.iadd(t_b, "1")), ir.ld_s(ir.iadd(t_b, "2"))]
    tdv = [ir.ld_s(td_b), ir.ld_s(ir.iadd(td_b, "1")), ir.ld_s(ir.iadd(td_b, "2"))]
    mc_o = ir.iadd(ir.ishl(m_2, "2"), c_2)
    ir.st_s(ir.iadd(ir.sel(is_b0_2, "216", "240", "i32"), mc_o), ir.fadd(ir.dot3(qr0, qr1, qr2, tv[0], tv[1], tv[2]), ir.dot3(qdr0, qdr1, qdr2, tdv[0], tdv[1], tdv[2])))
    ir.st_s(ir.iadd(ir.sel(is_b0_2, "228", "252", "i32"), mc_o), ir.dot3(qr0, qr1, qr2, tdv[0], tdv[1], tdv[2]))
    ir.emit("  br label %pd2_s")
    ir.emit("pd2_w13:")
    t80 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', t80, '80')}, label %pd2_bpq, label %pd2_bpq_m")
    ir.emit("pd2_bpq:")
    tq = ir.ilshr(t80, "2"); ci_q = ir.iand(t80, "3")
    kind = ir.ilshr(ir.imul(tq, "13"), "6"); mi_q = ir.isub(tq, ir.imul(kind, "5"))
    is_du = ir.icmp("uge", kind, "2"); is_b1 = ir.icmp("eq", ir.iand(kind, "1"), "1")
    c3 = ir.iadd(ir.sel(is_b1, "12", "0", "i32"), ir.imul(ci_q, "3")); u_base = ir.sel(is_du, "360", "312", "i32")
    ux_i = ir.ld_s(ir.iadd(u_base, c3)); uy_i = ir.ld_s(ir.iadd(u_base, ir.iadd(c3, "1"))); uz_i = ir.ld_s(ir.iadd(u_base, ir.iadd(c3, "2")))
    ax_i = ir.ld_s(ir.iadd("1632", ci_q)); ay_i = ir.ld_s(ir.iadd("1636", ci_q)); az_i = ir.ld_s(ir.iadd("1640", ci_q))
    wx_i = ir.sel(is_du, zero, ir.ld_s(ir.iadd("336", c3))); wy_i = ir.sel(is_du, zero, ir.ld_s(ir.iadd("336", ir.iadd(c3, "1")))); wz_i = ir.sel(is_du, zero, ir.ld_s(ir.iadd("336", ir.iadd(c3, "2"))))
    adx_i = ir.ld_s(ir.iadd("1644", ci_q)); ady_i = ir.ld_s(ir.iadd("1648", ci_q)); adz_i = ir.ld_s(ir.iadd("1652", ci_q))
    s00 = ir.fma(wx_i, adx_i, ir.fmul(ux_i, ax_i)); s11 = ir.fma(wy_i, ady_i, ir.fmul(uy_i, ay_i)); s22 = ir.fma(wz_i, adz_i, ir.fmul(uz_i, az_i))
    s01 = ir.fma(wx_i, ady_i, ir.fma(wy_i, adx_i, ir.fma(ux_i, ay_i, ir.fmul(uy_i, ax_i))))
    s12 = ir.fma(wy_i, adz_i, ir.fma(wz_i, ady_i, ir.fma(uy_i, az_i, ir.fmul(uz_i, ay_i))))
    s02 = ir.fma(wx_i, adz_i, ir.fma(wz_i, adx_i, ir.fma(ux_i, az_i, ir.fmul(uz_i, ax_i))))
    vp_c = ir.sel(ir.icmp("eq", mi_q, "0"), ir.fmul(s01, f32_lit(INV_S2)),
           ir.sel(ir.icmp("eq", mi_q, "1"), ir.fmul(s12, f32_lit(INV_S2)),
           ir.sel(ir.icmp("eq", mi_q, "2"), ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), s22), ir.fadd(s00, s11)), f32_lit(INV_S6)),
           ir.sel(ir.icmp("eq", mi_q, "3"), ir.fmul(s02, f32_lit(INV_S2)), ir.fmul(ir.fsub(s00, s11), f32_lit(INV_S2))))))
    ir.emit("  br label %pd2_bpq_m")
    ir.emit("pd2_bpq_m:")
    vp_m = ir.tmp("vpm"); ir.emit(f"  {vp_m} = phi float [ {vp_c}, %pd2_bpq ], [ {zero}, %pd2_w13 ]")
    vp_q = ir.shfl_sum4(vp_m)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', t80, '80'), ir.icmp('eq', ir.iand(t80, '3'), '0'), 'i1')}, label %pd2_bpq_st, label %pd2_s")
    ir.emit("pd2_bpq_st:")
    tq_s = ir.ilshr(t80, "2"); kind_s = ir.ilshr(ir.imul(tq_s, "13"), "6"); mi_s = ir.isub(tq_s, ir.imul(kind_s, "5"))
    is_du_s = ir.icmp("uge", kind_s, "2"); is_b1_s = ir.icmp("eq", ir.iand(kind_s, "1"), "1")
    pp_m = ir.ld_s(ir.iadd("384", mi_s)); pq_m = ir.ld_s(ir.iadd("389", mi_s)); qq_m = ir.ld_s(ir.iadd("394", mi_s))
    pdp_m = ir.ld_s(ir.iadd("399", mi_s)); pdq_m = ir.ld_s(ir.iadd("404", mi_s)); pqd_m = ir.ld_s(ir.iadd("409", mi_s)); qqd_m = ir.ld_s(ir.iadd("414", mi_s))
    db0 = ld_bds_c(False, 48); db1 = ir.fmul(s3l, ld_bds_c(False, 49)); db2 = ir.fmul(s3l, ld_bds_c(False, 50)); db3 = ld_bds_c(False, 51)
    db0d = ld_bds_c(True, 48); db1d = ir.fmul(s3l, ld_bds_c(True, 49)); db2d = ir.fmul(s3l, ld_bds_c(True, 50)); db3d = ld_bds_c(True, 51)
    c0_a = ir.sel(is_du_s, db0d, db0); c1_a = ir.sel(is_du_s, db1d, db1); c2_a = ir.sel(is_du_s, db2d, db2); c3_a = ir.sel(is_du_s, db3d, db3)
    k_pp = ir.sel(is_b1_s, c1_a, ir.fmul(f32_lit(3.0), c0_a)); k_pq = ir.fmul(f32_lit(2.0), ir.sel(is_b1_s, c2_a, c1_a)); k_qq = ir.sel(is_b1_s, ir.fmul(f32_lit(3.0), c3_a), c2_a)
    val_q = ir.fma(k_qq, qq_m, ir.fma(k_pq, pq_m, ir.fma(k_pp, pp_m, vp_q)))
    pdq_s = ir.fadd(pdq_m, pqd_m)
    ex_p = ir.fma(ir.fmul(f32_lit(2.0), db2d), qqd_m, ir.fma(ir.fmul(f32_lit(2.0), db1d), pdq_s, ir.fmul(ir.fmul(f32_lit(6.0), db0d), pdp_m)))
    ex_q = ir.fma(ir.fmul(f32_lit(6.0), db3d), qqd_m, ir.fma(ir.fmul(f32_lit(2.0), db2d), pdq_s, ir.fmul(ir.fmul(f32_lit(2.0), db1d), pdp_m)))
    ir.st_s(ir.iadd("460", tq_s), ir.fadd(val_q, ir.sel(is_du_s, zero, ir.sel(is_b1_s, ex_q, ex_p))))
    ir.emit("  br label %pd2_s")
    ir.emit("pd2_s:")
    ir.syncthreads()

    # MERGED pd3 + pd4 (5 warps, ZERO pd3_s barrier!)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '160')}, label %pd3, label %done")
    ir.emit("pd3:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pd3_lo, label %pd3_hi")
    ir.emit("pd3_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pd3_w0, label %pd3_w1")
    # w0 (20t): ba2 + ba2d -> 4-lane shfl_xor -> x2 directly (ZERO SMEM, ZERO barrier!)
    ir.emit("pd3_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '20')}, label %pd3_ba2, label %pd3_w0m")
    ir.emit("pd3_ba2:")
    mi3 = ir.ilshr(tid, "2"); ci3 = ir.iand(tid, "3")
    wp0_3 = ir.ld_s(ir.iadd("1472", ir.ishl(ci3, "1"))); wp1_3 = ir.ld_s(ir.iadd("1473", ir.ishl(ci3, "1")))
    ba2_v = ir.fma(ir.ld_s(ir.iadd("465", mi3)), wp1_3, ir.fma(ir.ld_s(ir.iadd("460", mi3)), wp0_3, ir.ld_s(ir.iadd("420", tid))))
    ba2d_v = ir.fma(ir.ld_s(ir.iadd("475", mi3)), wp1_3, ir.fma(ir.ld_s(ir.iadd("470", mi3)), wp0_3, ir.ld_s(ir.iadd("440", tid))))
    ir.emit("  br label %pd3_w0m")
    ir.emit("pd3_w0m:")
    ba2_m = ir.tmp("ba2m"); ba2d_m = ir.tmp("ba2dm")
    ir.emit(f"  {ba2_m} = phi float [ {ba2_v}, %pd3_ba2 ], [ {zero}, %pd3_w0 ]")
    ir.emit(f"  {ba2d_m} = phi float [ {ba2d_v}, %pd3_ba2 ], [ {zero}, %pd3_w0 ]")
    # All 32 lanes participate in shfl_xor(1,2,3); lanes 0..19 compute dot4(ba2[mi,:], w2[k=ci,:])!
    b0_s = ba2_m; b1_s = ir.shfl_xor_f32(ba2_m, 1); b2_s = ir.shfl_xor_f32(ba2_m, 2); b3_s = ir.shfl_xor_f32(ba2_m, 3)
    bd0_s = ba2d_m; bd1_s = ir.shfl_xor_f32(ba2d_m, 1); bd2_s = ir.shfl_xor_f32(ba2d_m, 2); bd3_s = ir.shfl_xor_f32(ba2d_m, 3)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '20')}, label %pd3_x2, label %done")
    ir.emit("pd3_x2:")
    k4_e = ir.iand(tid, "3"); w2_rb = ir.iadd("1456", ir.ishl(k4_e, "2"))
    def ixor(a, m):
        if m == 0: return a
        r = ir.tmp("xr"); ir.emit(f"  {r} = xor i32 {a}, {m}"); return r
    w2_p = [ir.ld_s(ir.iadd(w2_rb, ixor(k4_e, m))) for m in range(4)]
    bx2_v = ir.dot4([b0_s, b1_s, b2_s, b3_s], w2_p)
    bx2d_v = ir.dot4([bd0_s, bd1_s, bd2_s, bd3_s], w2_p)
    invp_4 = ir.ld_s_const(1677); invp_d4 = ir.ld_s_const(1679)
    ch2_4 = ir.iadd("20", tid)
    st_bm_dyn("%bm", ch2_4, ir.fma(bx2_v, invp_4, ir.fmul(bx2d_v, invp_d4))); st_bm_dyn("%bmd", ch2_4, ir.fmul(bx2d_v, invp_4))
    ir.emit("  br label %done")

    # w1: pd3_x1
    ir.emit("pd3_w1:")
    tx1 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', tx1, '12')}, label %pd3_x1, label %done")
    ir.emit("pd3_x1:")
    invp_x1 = ir.ld_s_const(1677); invp_dx1 = ir.ld_s_const(1679)
    mx1 = ir.ilshr(tx1, "2"); cx1 = ir.iand(tx1, "3"); m4x = ir.ishl(mx1, "2")
    bm_v = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(192 + j), m4x)), ir.ld_s(ir.iadd(str(216 + j), m4x))), ir.ld_s(ir.iadd(str(240 + j), m4x))) for j in range(4)]
    bmd_v = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(204 + j), m4x)), ir.ld_s(ir.iadd(str(228 + j), m4x))), ir.ld_s(ir.iadd(str(252 + j), m4x))) for j in range(4)]
    w_row_c = [ir.ld_s(ir.iadd("1440", ir.iadd(ir.ishl(cx1, "2"), str(j)))) for j in range(4)]
    bx1 = ir.dot4(bm_v, w_row_c); bx1d = ir.dot4(bmd_v, w_row_c); ch_o = ir.iadd("8", tx1)
    st_bm_dyn("%bm", ch_o, ir.fma(bx1, invp_x1, ir.fmul(bx1d, invp_dx1))); st_bm_dyn("%bmd", ch_o, ir.fmul(bx1d, invp_x1))
    ir.emit("  br label %done")

    # w2, w3, w4: gw1, gwp, gw2 (inlined ba2/ba2d!)
    ir.emit("pd3_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pd3_w2, label %pd3_w34")
    ir.emit("pd3_w2:")
    rc = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', rc, '16')}, label %pd3_gw1, label %done")
    ir.emit("pd3_gw1:")
    invp_gw = ir.ld_s_const(1677); invp_dgw = ir.ld_s_const(1679); r_g = ir.ilshr(rc, "2"); c_g = ir.iand(rc, "3")
    xr = [ir.fmul(ld_ms_dyn(ir.iadd(str(8 + m * 4), r_g)), invp_gw) for m in range(3)]
    xdr = [ir.fma(ld_mds_dyn(ir.iadd(str(10 + m * 4), r_g)), invp_gw, ir.fmul(ld_ms_dyn(ir.iadd(str(8 + m * 4), r_g)), invp_dgw)) for m in range(3)]
    b1_c = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(192 + m * 4), c_g)), ir.ld_s(ir.iadd(str(216 + m * 4), c_g))), ir.ld_s(ir.iadd(str(240 + m * 4), c_g))) for m in range(3)]
    b1d_c = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(204 + m * 4), c_g)), ir.ld_s(ir.iadd(str(228 + m * 4), c_g))), ir.ld_s(ir.iadd(str(252 + m * 4), c_g))) for m in range(3)]
    st_roag_dyn(rc, ir.fadd(ir.dot3(xr[0], xr[1], xr[2], b1_c[0], b1_c[1], b1_c[2]), ir.dot3(xdr[0], xdr[1], xdr[2], b1d_c[0], b1d_c[1], b1d_c[2])))
    ir.emit("  br label %done")
    ir.emit("pd3_w34:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pd3_w3, label %pd3_w4")
    ir.emit("pd3_w3:")
    twp = ir.isub(tid, "96")
    ir.emit(f"  br i1 {ir.icmp('ult', twp, '8')}, label %pd3_gwp, label %done")
    ir.emit("pd3_gwp:")
    c_wp = ir.ilshr(twp, "1"); b_wp = ir.iand(twp, "1")
    bp_off = ir.sel(ir.icmp("eq", b_wp, "0"), "460", "465", "i32"); bpd_off = ir.sel(ir.icmp("eq", b_wp, "0"), "470", "475", "i32")
    accp = zero
    for m_i in range(5):
        a2_v = ir.ld_s(ir.iadd(str(1682 + m_i * 4), c_wp)); a2d_v = ir.ld_s(ir.iadd(str(1702 + m_i * 4), c_wp))
        accp = ir.fma(a2d_v, ir.ld_s(bpd_off if m_i == 0 else ir.iadd(bpd_off, str(m_i))), ir.fma(a2_v, ir.ld_s(bp_off if m_i == 0 else ir.iadd(bp_off, str(m_i))), accp))
    st_roag_dyn(ir.iadd("32", twp), accp)
    ir.emit("  br label %done")
    ir.emit("pd3_w4:")
    tg2 = ir.isub(tid, "128")
    ir.emit(f"  br i1 {ir.icmp('ult', tg2, '16')}, label %pd3_gw2, label %done")
    ir.emit("pd3_gw2:")
    r2 = ir.ilshr(tg2, "2"); c2 = ir.iand(tg2, "3")
    invp_g2 = ir.ld_s_const(1677); invp_dg2 = ir.ld_s_const(1679)
    wp0_g = ir.ld_s(ir.iadd("1472", ir.ishl(c2, "1"))); wp1_g = ir.ld_s(ir.iadd("1473", ir.ishl(c2, "1")))
    acc2 = zero
    for m_i in range(5):
        xm_v = ir.fmul(ld_ms_dyn(ir.iadd(str(20 + m_i * 4), r2)), invp_g2)
        xdm_v = ir.fma(ld_mds_dyn(ir.iadd(str(22 + m_i * 4), r2)), invp_g2, ir.fmul(ld_ms_dyn(ir.iadd(str(20 + m_i * 4), r2)), invp_dg2))
        ba2_mc = ir.fma(ir.ld_s_const(465 + m_i), wp1_g, ir.fma(ir.ld_s_const(460 + m_i), wp0_g, ir.ld_s(ir.iadd(str(420 + m_i * 4), c2))))
        ba2d_mc = ir.fma(ir.ld_s_const(475 + m_i), wp1_g, ir.fma(ir.ld_s_const(470 + m_i), wp0_g, ir.ld_s(ir.iadd(str(440 + m_i * 4), c2))))
        acc2 = ir.fma(xdm_v, ba2d_mc, ir.fma(xm_v, ba2_mc, acc2))
    st_roag_dyn(ir.iadd("16", tg2), acc2)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), bx, smem_bytes


def emit_tr_k5c_32x32(fn_name: str = "tr_k5c_32x32") -> Tuple[str, int, int]:
    """Grid = 35 (27 mat 32x32 tiles + 8 vec 48-ch x 4-stripe blocks), Block = 256, SMEM = 8,192 B!"""
    smem_bytes = 2048 * 4  # 4 tiles * 16 atoms * 32 ch = 2048 floats = 8192 B
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %desc",
        "ptr addrspace(1) readonly %desc_dot",
        "ptr addrspace(1) readonly %fc",
        "ptr addrspace(1) readonly %dfc",
        "ptr addrspace(1) readonly %scalars",
        "ptr addrspace(1) writeonly %grad",
        "i32 %N",
        "i32 %N_frame",
        "ptr addrspace(1) %theta",
        "ptr addrspace(1) writeonly %wT",
        "ptr addrspace(1) %adam_m",
        "ptr addrspace(1) %adam_v",
        "i32 %do_adam",
        "float %lr", "float %b1", "float %b2", "float %inv_bc1", "float %inv_bc2", "float %eps",
    ], maxntidx=256)

    tid = ir.tid_x(); bid = ir.ctaid_x(); zero = f32_lit(0.0)
    is_adam = ir.icmp("ne", "%do_adam", "0")
    om_b1 = ir.fsub(f32_lit(1.0), "%b1"); om_b2 = ir.fsub(f32_lit(1.0), "%b2")
    lr_bc1 = ir.fmul("%lr", "%inv_bc1")

    def st_s4(base_i, v4):
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4"); ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}"); t = nt
        sp = ir.tmp("sp4"); ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def ld_s2(base_i):
        sp = ir.tmp("ls2p"); v = ir.tmp("ls2v")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <2 x float>, ptr addrspace(3) {sp}, align 8")
        e0 = ir.tmp("e0"); e1 = ir.tmp("e1")
        ir.emit(f"  {e0} = extractelement <2 x float> {v}, i32 0\n  {e1} = extractelement <2 x float> {v}, i32 1")
        return e0, e1

    def st_g2(ptr, idx64, v2):
        t0 = ir.tmp("g2a"); t1 = ir.tmp("g2b"); gp = ir.tmp("gp2")
        ir.emit(f"  {t0} = insertelement <2 x float> undef, float {v2[0]}, i32 0\n  {t1} = insertelement <2 x float> {t0}, float {v2[1]}, i32 1")
        ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n  store <2 x float> {t1}, ptr addrspace(1) {gp}, align 8")

    def emit_adam1(idx64, gv):
        m = ir.fma(om_b1, gv, ir.fmul("%b1", ir.ld_g("%adam_m", idx64)))
        v = ir.fma(om_b2, ir.fmul(gv, gv), ir.fmul("%b2", ir.ld_g("%adam_v", idx64)))
        ir.st_g("%adam_m", idx64, m); ir.st_g("%adam_v", idx64, v)
        th = ir.fsub(ir.ld_g("%theta", idx64), ir.fmul(ir.fmul(lr_bc1, m), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v, "%inv_bc2")), "%eps"))))
        ir.st_g("%theta", idx64, th)
        return th

    def emit_adam2(idx64, g0, g1):
        m0, m1 = ir.ld_g2("%adam_m", idx64); v0, v1 = ir.ld_g2("%adam_v", idx64); t0, t1 = ir.ld_g2("%theta", idx64)
        mn0 = ir.fma(om_b1, g0, ir.fmul("%b1", m0)); mn1 = ir.fma(om_b1, g1, ir.fmul("%b1", m1))
        vn0 = ir.fma(om_b2, ir.fmul(g0, g0), ir.fmul("%b2", v0)); vn1 = ir.fma(om_b2, ir.fmul(g1, g1), ir.fmul("%b2", v1))
        tn0 = ir.fsub(t0, ir.fmul(ir.fmul(lr_bc1, mn0), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(vn0, "%inv_bc2")), "%eps"))))
        tn1 = ir.fsub(t1, ir.fmul(ir.fmul(lr_bc1, mn1), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(vn1, "%inv_bc2")), "%eps"))))
        st_g2("%adam_m", idx64, (mn0, mn1)); st_g2("%adam_v", idx64, (vn0, vn1)); st_g2("%theta", idx64, (tn0, tn1))
        return tn0, tn1

    def st_wT_pair(fwd_base, trn_base, row_v, c0_v, c1_v, th0, th1):
        h0 = ir.tmp("h0"); h1 = ir.tmp("h1")
        ir.emit(f"  {h0} = fptrunc float {th0} to half\n  {h1} = fptrunc float {th1} to half")
        # Forward: layout [lay, col>>2, k>>5, ((col&3)<<3)|((k>>2)&7), k&3], k=row_v, col=c0_v / c1_v
        k_hi = ir.ishl(ir.ilshr(row_v, "5"), "7"); k_mid = ir.iand(ir.ilshr(row_v, "2"), "7"); k_lo = ir.iand(row_v, "3")
        for cv, hv in ((c0_v, h0), (c1_v, h1)):
            fl = ir.ior(ir.ishl(ir.iand(cv, "3"), "3"), k_mid, "i32")
            floc = ir.iadd(ir.iadd(ir.imul(ir.ilshr(cv, "2"), "384"), k_hi), ir.iadd(ir.ishl(fl, "2"), k_lo))
            pf = ir.tmp("pwf"); ir.emit(f"  {pf} = getelementptr half, ptr addrspace(1) %wT, i64 {ir.zext64(ir.iadd(fwd_base, floc))}\n  store half {hv}, ptr addrspace(1) {pf}, align 2")
        # Transpose: k=c0_v (EVEN!) & c1_v=c0_v+1 -> SAME lane, adjacent k&3 (0,1 or 2,3) -> 32-bit `<2 x half>` store!
        tl = ir.ior(ir.ishl(ir.iand(row_v, "3"), "3"), ir.iand(ir.ilshr(c0_v, "2"), "7"), "i32")
        tloc = ir.iadd(ir.iadd(ir.imul(ir.ilshr(row_v, "2"), "384"), ir.ishl(ir.ilshr(c0_v, "5"), "7")),
                       ir.iadd(ir.ishl(tl, "2"), ir.iand(c0_v, "3")))
        vh2a = ir.tmp("vh2a"); vh2b = ir.tmp("vh2b"); pt = ir.tmp("pwt")
        ir.emit(f"  {vh2a} = insertelement <2 x half> undef, half {h0}, i32 0\n  {vh2b} = insertelement <2 x half> {vh2a}, half {h1}, i32 1")
        ir.emit(f"  {pt} = getelementptr half, ptr addrspace(1) %wT, i64 {ir.zext64(ir.iadd(trn_base, tloc))}\n  store <2 x half> {vh2b}, ptr addrspace(1) {pt}, align 4")

    ir.emit(f"  br i1 {ir.icmp('slt', bid, '27')}, label %mat_tile, label %vec_blk\nmat_tile:")
    is_w0 = ir.icmp("slt", bid, "9"); is_w1 = ir.icmp("slt", bid, "18")
    loc = ir.sel(is_w0, bid, ir.sel(is_w1, ir.isub(bid, "9"), ir.isub(bid, "18"), "i32"), "i32")
    tr = ir.tmp("tr"); tc = ir.tmp("tc")
    ir.emit(f"  {tr} = udiv i32 {loc}, 3\n  {tc} = urem i32 {loc}, 3")
    r_base = ir.ishl(tr, "5"); c_base = ir.ishl(tc, "5")  # multiples of 32!
    R_max = ir.sel(is_w0, "70", "96", "i32")
    p_ptr = ir.sel(is_w0, "%desc", "%fc", "ptr addrspace(1)")
    pd_ptr = ir.sel(is_w0, "%desc_dot", "%dfc", "ptr addrspace(1)")
    p_off = ir.sel(is_w0, "0", ir.sel(is_w1, "0", str(3 * 96), "i32"), "i32")
    pd_off = ir.sel(is_w0, "0", ir.sel(is_w1, "0", str(1 * 96), "i32"), "i32")
    q_off = ir.sel(is_w0, str(3 * 96), ir.sel(is_w1, str(5 * 96), str(7 * 96), "i32"), "i32")
    qd_off = ir.sel(is_w0, str(4 * 96), ir.sel(is_w1, str(6 * 96), str(8 * 96), "i32"), "i32")
    g_off = ir.sel(is_w0, str(OFF_W0), ir.sel(is_w1, str(OFF_W1), str(OFF_W2), "i32"), "i32")
    p_stride = ir.sel(is_w0, "72", "864", "i64")

    # Load mapping: tid 0..127 -> A (ap@0, ad@512), tid 128..255 -> B (bp@1024, bd@1536)
    is_ldA = ir.icmp("ult", tid, "128")
    lt = ir.iand(tid, "127")
    la_i = ir.ilshr(lt, "3"); lc4 = ir.ishl(ir.iand(lt, "7"), "2")  # atom 0..15, ch 0,4,..,28
    s_ld_off = ir.iadd(ir.ishl(la_i, "5"), lc4)
    a_ch = ir.iadd(r_base, lc4)
    a_ch_ok = ir.icmp("slt", a_ch, R_max)  # note: when r_base=64, lc4=4 -> a_ch=68 < 70 (loads 68..71 safely inside 72-stride desc!)
    r_p_col = ir.zext64(ir.iadd(p_off, a_ch)); r_pd_col = ir.zext64(ir.iadd(pd_off, a_ch))
    c_q_col = ir.zext64(ir.iadd(q_off, ir.iadd(c_base, lc4))); c_qd_col = ir.zext64(ir.iadd(qd_off, ir.iadd(c_base, lc4)))

    # Compute mapping: ty = tid>>4 (0..15), tx = tid&15 (0..15) -> 2x2 sub-tile!
    ty = ir.ilshr(tid, "4"); tx = ir.iand(tid, "15")
    ty2 = ir.ishl(ty, "1"); tx2 = ir.ishl(tx, "1")

    z4 = [zero, zero, zero, zero]
    ir.emit("  br label %tlp\ntlp:")
    i0 = ir.tmp("i0"); i0n = ir.tmp("i0n")
    ac = [ir.tmp(f"ac{k}") for k in range(4)]; acn = [ir.tmp(f"acn{k}") for k in range(4)]
    ir.emit(f"  {i0} = phi i32 [ 0, %mat_tile ], [ {i0n}, %tlp_end ]")
    for k in range(4): ir.emit(f"  {ac[k]} = phi float [ {zero}, %mat_tile ], [ {acn[k]}, %tlp_end ]")
    ir.emit(f"  br i1 {ir.icmp('slt', i0, '%N')}, label %tlp_ld, label %tlp_st\ntlp_ld:")
    ii = ir.iadd(i0, la_i); ii64 = ir.sext64(ii); i_ok = ir.icmp("slt", ii, "%N")
    ir.emit(f"  br i1 {is_ldA}, label %ldA_chk, label %ldB_chk\nldA_chk:")
    ir.emit(f"  br i1 {ir.iand(a_ch_ok, i_ok, 'i1')}, label %ldA_t, label %ldA_f\nldA_t:")
    p_rb = ir.imul(ii64, p_stride, "i64")
    st_s4(s_ld_off, ir.ld_g4(p_ptr, ir.iadd(p_rb, r_p_col, "i64")))
    st_s4(ir.iadd("512", s_ld_off), ir.ld_g4(pd_ptr, ir.iadd(p_rb, r_pd_col, "i64")))
    ir.emit("  br label %ld_sync\nldA_f:")
    st_s4(s_ld_off, z4); st_s4(ir.iadd("512", s_ld_off), z4)
    ir.emit("  br label %ld_sync\nldB_chk:")
    ir.emit(f"  br i1 {i_ok}, label %ldB_t, label %ldB_f\nldB_t:")
    q_rb = ir.imul(ii64, "864", "i64")
    st_s4(ir.iadd("1024", s_ld_off), ir.ld_g4("%dfc", ir.iadd(q_rb, c_q_col, "i64")))
    st_s4(ir.iadd("1536", s_ld_off), ir.ld_g4("%dfc", ir.iadd(q_rb, c_qd_col, "i64")))
    ir.emit("  br label %ld_sync\nldB_f:")
    st_s4(ir.iadd("1024", s_ld_off), z4); st_s4(ir.iadd("1536", s_ld_off), z4)
    ir.emit("  br label %ld_sync\nld_sync:")
    ir.syncthreads()

    # K = 16 loop, unrolled by 4 -> ONLY 4 iters, 8 FMAs / 4 ld_s2 per k!
    ir.emit("  br label %klp\nklp:")
    kk = ir.tmp("kk"); kkn = ir.tmp("kkn")
    ca = [ir.tmp(f"ca{k}") for k in range(4)]; can = [ir.tmp(f"can{k}") for k in range(4)]
    ir.emit(f"  {kk} = phi i32 [ 0, %ld_sync ], [ {kkn}, %klp ]")
    for k in range(4): ir.emit(f"  {ca[k]} = phi float [ {ac[k]}, %ld_sync ], [ {can[k]}, %klp ]")
    c00, c01, c10, c11 = ca
    k32_b = ir.ishl(kk, "5")
    for u in range(4):
        k_off = k32_b if u == 0 else ir.iadd(k32_b, str(u * 32))
        ka = ir.iadd(k_off, ty2); kb = ir.iadd(k_off, tx2)
        ap0, ap1 = ld_s2(ka); bp0, bp1 = ld_s2(ir.iadd("1024", kb))
        c00 = ir.fma(ap0, bp0, c00); c01 = ir.fma(ap0, bp1, c01)
        c10 = ir.fma(ap1, bp0, c10); c11 = ir.fma(ap1, bp1, c11)
        ad0, ad1 = ld_s2(ir.iadd("512", ka)); bd0, bd1 = ld_s2(ir.iadd("1536", kb))
        c00 = ir.fma(ad0, bd0, c00); c01 = ir.fma(ad0, bd1, c01)
        c10 = ir.fma(ad1, bd0, c10); c11 = ir.fma(ad1, bd1, c11)
    for k, cv in enumerate((c00, c01, c10, c11)): ir.emit(f"  {can[k]} = fadd float {cv}, {zero}")
    ir.emit(f"  {kkn} = add nuw nsw i32 {kk}, 4")
    ir.emit(f"  br i1 {ir.icmp('ult', kkn, '16')}, label %klp, label %tlp_end\ntlp_end:")
    for k in range(4): ir.emit(f"  {acn[k]} = fadd float {can[k]}, {zero}")
    ir.syncthreads()
    ir.emit(f"  {i0n} = add nuw nsw i32 {i0}, 16\n  br label %tlp\ntlp_st:")

    # Write 2x2 outputs: row0 = r_base + ty2, row1 = row0 + 1, col0 = c_base + tx2, col1 = col0 + 1
    row0 = ir.iadd(r_base, ty2); row1 = ir.iadd(row0, "1")
    col0 = ir.iadd(c_base, tx2); col1 = ir.iadd(col0, "1")
    fwd_base = ir.sel(is_w0, str(WTH_W0), ir.sel(is_w1, str(WTH_W1), str(WTH_W2), "i32"), "i32")
    trn_base = ir.sel(is_w0, str(WTH_W0T), ir.sel(is_w1, str(WTH_W1T), str(WTH_W2T), "i32"), "i32")
    ir.emit(f"  br i1 {ir.icmp('slt', row0, R_max)}, label %st_r0, label %done\nst_r0:")
    idx_r0 = ir.iadd(ir.zext64(g_off), ir.iadd(ir.imul(ir.zext64(row0), "96", "i64"), ir.zext64(col0), "i64"), "i64")
    ir.emit(f"  br i1 {is_adam}, label %st_r0_ad, label %st_r0_gr\nst_r0_gr:")
    st_g2("%grad", idx_r0, (ac[0], ac[1])); ir.emit("  br label %chk_r1\nst_r0_ad:")
    th00, th01 = emit_adam2(idx_r0, ac[0], ac[1])
    st_wT_pair(fwd_base, trn_base, row0, col0, col1, th00, th01)
    ir.emit("  br label %chk_r1\nchk_r1:")
    ir.emit(f"  br i1 {ir.icmp('slt', row1, R_max)}, label %st_r1, label %done\nst_r1:")
    idx_r1 = ir.iadd(idx_r0, "96", "i64")
    ir.emit(f"  br i1 {is_adam}, label %st_r1_ad, label %st_r1_gr\nst_r1_gr:")
    st_g2("%grad", idx_r1, (ac[2], ac[3])); ir.emit("  br label %done\nst_r1_ad:")
    th10, th11 = emit_adam2(idx_r1, ac[2], ac[3])
    st_wT_pair(fwd_base, trn_base, row1, col0, col1, th10, th11)
    ir.emit("  br label %done")

    # ---- VEC BLOCKS (bid = 27..34: 8 blocks! 48 ch/blk x 4 N-stripes = 192t, ZERO-barrier `shfl_sum4`!) ----
    ir.emit("vec_blk:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '192')}, label %vb_go, label %v_b3\nvb_go:")
    vb = ir.isub(bid, "27")
    vg = ir.ilshr(vb, "1"); vs = ir.iand(vb, "1")  # vg in 0..3 (b0,b1,b2,w3), vs in 0..1 (half 0..47, 48..95)
    ch_loc = ir.ilshr(tid, "2"); ns = ir.iand(tid, "3")
    ch = ir.iadd(ir.imul(vs, "48"), ch_loc); ch64 = ir.zext64(ch)
    ir.emit(f"  br i1 {ir.icmp('eq', vg, '3')}, label %vw3_p, label %vb_p\nvb_p:")
    is_g0 = ir.icmp("eq", vg, "0"); is_g1 = ir.icmp("eq", vg, "1")
    sl_b = ir.sel(is_g0, str(3 * 96), ir.sel(is_g1, str(5 * 96), str(7 * 96), "i32"), "i32")
    go_b = ir.sel(is_g0, str(OFF_B0), ir.sel(is_g1, str(OFF_B1), str(OFF_B2), "i32"), "i32")
    rb_b = ir.iadd(ir.zext64(sl_b), ch64, "i64")
    ir.emit("  br label %vb_lp\nvb_lp:")
    iv = ir.tmp("iv"); ivn = ir.tmp("ivn"); av = ir.tmp("av"); avn = ir.tmp("avn")
    ir.emit(f"  {iv} = phi i32 [ {ns}, %vb_p ], [ {ivn}, %vb_bd ]\n  {av} = phi float [ {zero}, %vb_p ], [ {avn}, %vb_bd ]")
    ir.emit(f"  br i1 {ir.icmp('slt', iv, '%N')}, label %vb_bd, label %v_red\nvb_bd:")
    ir.emit(f"  {avn} = fadd float {av}, {ir.ld_g('%dfc', ir.iadd(ir.imul(ir.sext64(iv), '864', 'i64'), rb_b, 'i64'))}\n  {ivn} = add nuw nsw i32 {iv}, 4\n  br label %vb_lp\nvw3_p:")
    h2_r = ir.iadd(str(6 * 96), ch64, "i64"); h2d_r = ir.iadd(str(2 * 96), ch64, "i64")
    is_b1 = ir.icmp("eq", "%N", "%N_frame"); gE_b1 = ir.ld_g("%scalars", "0")
    ir.emit(f"  br i1 {is_b1}, label %vw3_b1_lp, label %vw3_bm_lp\nvw3_b1_lp:")
    i3 = ir.tmp("i3"); i3n = ir.tmp("i3n"); a3 = ir.tmp("a3"); a3n = ir.tmp("a3n")
    ir.emit(f"  {i3} = phi i32 [ {ns}, %vw3_p ], [ {i3n}, %vw3_b1_bd ]\n  {a3} = phi float [ {zero}, %vw3_p ], [ {a3n}, %vw3_b1_bd ]")
    ir.emit(f"  br i1 {ir.icmp('slt', i3, '%N')}, label %vw3_b1_bd, label %v_red\nvw3_b1_bd:")
    i3_864 = ir.imul(ir.sext64(i3), "864", "i64")
    ir.emit(f"  {a3n} = fadd float {ir.fma(gE_b1, ir.ld_g('%fc', ir.iadd(i3_864, h2_r, 'i64')), a3)}, {ir.ld_g('%dfc', ir.iadd(i3_864, h2d_r, 'i64'))}\n  {i3n} = add nuw nsw i32 {i3}, 4\n  br label %vw3_b1_lp\nvw3_bm_lp:")
    im = ir.tmp("im"); imn = ir.tmp("imn"); am = ir.tmp("am"); amn = ir.tmp("amn")
    ir.emit(f"  {im} = phi i32 [ {ns}, %vw3_p ], [ {imn}, %vw3_bm_bd ]\n  {am} = phi float [ {zero}, %vw3_p ], [ {amn}, %vw3_bm_bd ]")
    ir.emit(f"  br i1 {ir.icmp('slt', im, '%N')}, label %vw3_bm_bd, label %v_red\nvw3_bm_bd:")
    im_864 = ir.imul(ir.sext64(im), "864", "i64")
    fb3 = ir.tmp("fb3"); ir.emit(f"  {fb3} = sdiv i32 {im}, %N_frame")
    gE3 = ir.ld_g("%scalars", ir.zext64(fb3))
    ir.emit(f"  {amn} = fadd float {ir.fma(gE3, ir.ld_g('%fc', ir.iadd(im_864, h2_r, 'i64')), am)}, {ir.ld_g('%dfc', ir.iadd(im_864, h2d_r, 'i64'))}\n  {imn} = add nuw nsw i32 {im}, 4\n  br label %vw3_bm_lp\nv_red:")
    vp = ir.tmp("vp"); vgo = ir.tmp("vgo")
    ir.emit(f"  {vp} = phi float [ {av}, %vb_lp ], [ {a3}, %vw3_b1_lp ], [ {am}, %vw3_bm_lp ]")
    ir.emit(f"  {vgo} = phi i32 [ {go_b}, %vb_lp ], [ {OFF_W3}, %vw3_b1_lp ], [ {OFF_W3}, %vw3_bm_lp ]")
    v_val = ir.shfl_sum4(vp)
    ir.emit(f"  br i1 {ir.icmp('eq', ns, '0')}, label %v_st, label %done\nv_st:")
    v_gidx = ir.iadd(ir.zext64(vgo), ch64, "i64")
    ir.emit(f"  br i1 {is_adam}, label %v_st_ad, label %v_st_gr\nv_st_gr:")
    ir.st_g("%grad", v_gidx, v_val); ir.emit("  br label %done\nv_st_ad:")
    emit_adam1(v_gidx, v_val); ir.emit("  br label %done\nv_b3:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('eq', bid, '34'), ir.icmp('eq', tid, '192'), 'i1')}, label %vb3_st, label %done\nvb3_st:")
    b3_val = ir.ld_g("%scalars", "11")
    ir.emit(f"  br i1 {is_adam}, label %vb3_ad, label %vb3_gr\nvb3_gr:")
    ir.st_g("%grad", str(OFF_B3), b3_val); ir.emit("  br label %done\nvb3_ad:")
    emit_adam1(str(OFF_B3), b3_val); ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), 256, smem_bytes


def emit_tr_k6_3st(fn_name: str, H: int, unroll_h: int = 4, pf_in_s2: bool = False) -> Tuple[str, int, int]:
    """Revolutionary 3-Stage Zero-`s3a` Zero-`fl_sync` `k6` (`bx = 512`, 128-bit `<8 x half>` `hec_h`!).
    - Stage 0: preload theta + pf + inv_f
    - Stage 1: `H*16` threads: s1 + store `he_r[h]` in `hb + 194` (free slot!)
    - Stage 2: `H*24` threads: s2 with 1x 128-bit `load <8 x half>` (and optional parallel `pf` when `pf_in_s2=True`)
    - Stage 3 (FINAL STAGE! ZERO `s3a`! ZERO `fl_sync`! ZERO Stage 4!):
      - `tid 0..255`:   `w0` + FUSED `df` (exact 16-lane half-warp `shfl_xor` across `c=0..15`!)
      - `tid 256..447`: `w1` (192t)
      - `tid 448..511`: `pf` (64t, only when `not pf_in_s2`: 1 iter for K=2, 2-3 iters for K=3!)
    """
    bx = 512
    assert H * 24 <= bx
    s2_t = H * 24
    pf_base = ((s2_t + 31) // 32) * 32
    if pf_in_s2:
        assert bx - pf_base >= 128
    smem_bytes = (1120 + H * 228) * 4  # ZERO DF_BASE!!
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %pf",
        "ptr addrspace(1) readonly %he_src", "ptr addrspace(1) readonly %he_dst",
        "ptr addrspace(1) readonly %he_e1", "ptr addrspace(1) readonly %he_p0",
        "ptr addrspace(1) readonly %he_p1", "ptr addrspace(1) readonly %he_r",
        "ptr addrspace(1) readonly %he_inv_r", "ptr addrspace(1) readonly %he_u",
        "ptr addrspace(1) readonly %he_chi", "ptr addrspace(1) readonly %he_dchi",
        "ptr addrspace(1) readonly %he_b2", "ptr addrspace(1) readonly %hec",
        "ptr addrspace(1) readonly %hec_h", "ptr addrspace(1) readonly %v",
        "ptr addrspace(1) readonly %bm", "ptr addrspace(1) readonly %bmd",
        "ptr addrspace(1) %rad_acc",
        "i32 %N", "i32 %E_half", "i32 %P", "i32 %n_stripes",
    ], maxntidx=bx)
    tid = ir.tid_x(); bid = ir.ctaid_x(); zero = f32_lit(0.0)
    Eh64 = ir.sext64("%E_half"); bH = ir.imul(bid, str(H))
    st_mask = ir.isub("%n_stripes", "1")
    stripe_off64 = ir.imul(ir.zext64(ir.iand(bid, st_mask)), "1232", "i64")

    def st_s_i32(i, v):
        p = ir.tmp("si32p"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  store i32 {v}, ptr addrspace(3) {p}, align 4")
    def ld_s_i32(i):
        p = ir.tmp("li32p"); v = ir.tmp("li32v"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4"); return v
    def ld_gh8(idx64):
        p = ir.tmp("hp8"); vh = ir.tmp("vh8"); vf = ir.tmp("vf8")
        ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}")
        ir.emit(f"  {vh} = load <8 x half>, ptr addrspace(1) {p}, align 16")
        ir.emit(f"  {vf} = fpext <8 x half> {vh} to <8 x float>")
        out = []
        for k in range(6):
            e = ir.tmp("e8"); ir.emit(f"  {e} = extractelement <8 x float> {vf}, i32 {k}"); out.append(e)
        return out
    def _st_s4(base_i, v4):
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4"); ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}"); t = nt
        sp = ir.tmp("sp4"); ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")
    def atomic_fadd_rad(idx64, val):
        p = ir.tmp("rap"); old = ir.tmp("rao"); sidx = ir.iadd(stripe_off64, idx64, "i64")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) %rad_acc, i64 {sidx}\n  {old} = atomicrmw fadd ptr addrspace(1) {p}, float {val} monotonic, align 4")

    # Stage 0
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '244')}, label %lt_th, label %lt_pf_chk\nlt_th:")
    t4_0 = ir.ishl(tid, "2"); _st_s4(t4_0, ir.ld_g4("%theta", ir.zext64(t4_0))); ir.emit("  br label %lt_sync\nlt_pf_chk:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, '256'), ir.icmp('ult', tid, '288'), 'i1')}, label %lt_pf4, label %lt_inv_chk\nlt_pf4:")
    t_pf4 = ir.ishl(ir.isub(tid, "256"), "2"); _st_s4(ir.iadd("976", t_pf4), ir.ld_g4("%pf", ir.zext64(t_pf4))); ir.emit("  br label %lt_sync\nlt_inv_chk:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, '288'), ir.icmp('ult', tid, '304'), 'i1')}, label %lt_invf, label %lt_sync\nlt_invf:")
    ti_f = ir.isub(tid, "288"); fv0 = ir.ld_g("%theta", ir.zext64(ti_f))
    ir.st_s(ir.iadd(ti_f, "1104"), ir.frcp(ir.sel(ir.fcmp("oeq", fv0, zero), f32_lit(1.0), fv0))); ir.emit("  br label %lt_sync\nlt_sync:")
    ir.syncthreads()

    # Stage 1 (`H*16` threads): ALSO stores `he_r[h]` in `hb + 194` (0.0 if out-of-bounds)!
    s1_t = H * 16
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(s1_t))}, label %s1_enter, label %s1_sync\ns1_enter:")
    hl = ir.ilshr(tid, "4"); lane = ir.iand(tid, "15"); lane64 = ir.zext64(lane)
    is_s1 = ir.icmp("uge", lane, "8"); o = ir.iand(lane, "7"); o64 = ir.zext64(o)
    hb = ir.iadd("1120", ir.imul(hl, "228")); h = ir.iadd(bH, hl); h64 = ir.sext64(h); hec_row = ir.imul(h64, "48", "i64")
    ir.emit(f"  br i1 {ir.icmp('slt', h, '%E_half')}, label %s1, label %s1_z\ns1:")
    ir.st_s(ir.iadd(hb, ir.iadd("16", lane)), ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_RBF), lane64, "i64"), "i64")))
    ir.st_s(ir.iadd(hb, ir.iadd("32", lane)), ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DRBF), lane64, "i64"), "i64")))
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %s1_str, label %s1_stre\ns1_str:")
    ir.st_s(ir.iadd(hb, "194"), ir.ld_g("%he_r", h64)); ir.emit("  br label %s1_stre\ns1_stre:")
    e1_i = ir.ld_g("%he_e1", h64, "i32", 4)
    ir.emit(f"  br i1 {ir.ior(ir.icmp('ult', lane, '8'), ir.icmp('sge', e1_i, '0'), 'i1')}, label %s1_go, label %s1_sz\ns1_go:")
    s0_64 = ir.sext64(ir.ld_g("%he_src", h64, "i32", 4)); d0_64 = ir.sext64(ir.ld_g("%he_dst", h64, "i32", 4))
    s3i = ir.imul(s0_64, "3", "i64"); d3i = ir.imul(d0_64, "3", "i64")
    dvx = ir.fsub(ir.ld_g("%v", s3i), ir.ld_g("%v", d3i)); dvy = ir.fsub(ir.ld_g("%v", ir.iadd(s3i, "1", "i64")), ir.ld_g("%v", ir.iadd(d3i, "1", "i64"))); dvz = ir.fsub(ir.ld_g("%v", ir.iadd(s3i, "2", "i64")), ir.ld_g("%v", ir.iadd(d3i, "2", "i64")))
    inv_r = ir.ld_g("%he_inv_r", h64); ux0 = ir.ld_g("%he_u", h64); uy0 = ir.ld_g("%he_u", ir.iadd(Eh64, h64, "i64")); uz0 = ir.ld_g("%he_u", ir.iadd(ir.imul("2", Eh64, "i64"), h64, "i64"))
    r_dot = ir.dot3(ux0, uy0, uz0, dvx, dvy, dvz); chi = ir.ld_g("%he_chi", h64); chi_dot = ir.fmul(ir.ld_g("%he_dchi", h64), r_dot)
    du40 = ir.imul(ir.sel(is_s1, s0_64, d0_64, "i64"), "40", "i64")
    bphi0 = ir.ld_g("%bm", ir.iadd(du40, o64, "i64")); bphid0 = ir.ld_g("%bmd", ir.iadd(du40, o64, "i64"))
    ir.emit(f"  br i1 {ir.icmp('ult', o, '4')}, label %s1_ang, label %s1_m\ns1_ang:")
    udx0 = ir.fmul(ir.fma(ir.fneg(r_dot), ux0, dvx), inv_r); udy0 = ir.fmul(ir.fma(ir.fneg(r_dot), uy0, dvy), inv_r); udz0 = ir.fmul(ir.fma(ir.fneg(r_dot), uz0, dvz), inv_r)
    sgn = ir.sel(is_s1, f32_lit(-1.0), f32_lit(1.0)); Ae = zero; Be = zero
    def _acc_ang(ch_base, bv, bdv, cur_a, cur_b):
        ci_off = ir.iadd(du40, ir.zext64(ir.iadd(str(ch_base), o)), "i64"); bmv = ir.ld_g("%bm", ci_off); bmdv = ir.ld_g("%bmd", ci_off)
        return ir.fma(bmdv, bdv, ir.fma(bmv, bv, cur_a)), ir.fma(bmdv, bv, cur_b)
    Ae, Be = _acc_ang(8, ir.fmul(sgn, ux0), ir.fmul(sgn, udx0), Ae, Be)
    Ae, Be = _acc_ang(12, ir.fmul(sgn, uy0), ir.fmul(sgn, udy0), Ae, Be)
    Ae, Be = _acc_ang(16, ir.fmul(sgn, uz0), ir.fmul(sgn, udz0), Ae, Be)
    s3l = f32_lit(S3)
    Ae, Be = _acc_ang(20, ir.ld_g("%he_b2", h64), ir.fmul(s3l, ir.fma(udx0, uy0, ir.fmul(ux0, udy0))), Ae, Be)
    Ae, Be = _acc_ang(24, ir.ld_g("%he_b2", ir.iadd(Eh64, h64, "i64")), ir.fmul(s3l, ir.fma(udy0, uz0, ir.fmul(uy0, udz0))), Ae, Be)
    un2_d = ir.fmul(f32_lit(2.0), ir.dot3(ux0, uy0, uz0, udx0, udy0, udz0))
    Ae, Be = _acc_ang(28, ir.ld_g("%he_b2", ir.iadd(ir.imul("2", Eh64, "i64"), h64, "i64")), ir.fmul(f32_lit(0.5), ir.fma(f32_lit(6.0), ir.fmul(uz0, udz0), ir.fneg(un2_d))), Ae, Be)
    Ae, Be = _acc_ang(32, ir.ld_g("%he_b2", ir.iadd(ir.imul("3", Eh64, "i64"), h64, "i64")), ir.fmul(s3l, ir.fma(udx0, uz0, ir.fmul(ux0, udz0))), Ae, Be)
    Ae, Be = _acc_ang(36, ir.ld_g("%he_b2", ir.iadd(ir.imul("4", Eh64, "i64"), h64, "i64")), ir.fmul(s3l, ir.fsub(ir.fmul(ux0, udx0), ir.fmul(uy0, udy0))), Ae, Be)
    bphi_a = ir.fma(chi_dot, Be, ir.fma(chi, Ae, bphi0)); bphid_a = ir.fma(chi, Be, bphid0)
    ir.emit("  br label %s1_m\ns1_m:")
    bphi = ir.tmp("bp"); bphid = ir.tmp("bpd")
    ir.emit(f"  {bphi} = phi float [ {bphi0}, %s1_go ], [ {bphi_a}, %s1_ang ]\n  {bphid} = phi float [ {bphid0}, %s1_go ], [ {bphid_a}, %s1_ang ]")
    cpr = ir.fma(bphid, chi_dot, ir.fmul(bphi, chi)); cdu = ir.fmul(bphid, ir.fmul(chi, r_dot))
    p_use = ir.sel(is_s1, ir.ld_g("%he_p1", h64, "i32", 4), ir.ld_g("%he_p0", h64, "i32", 4), "i32")
    sc = ir.ld_s(ir.iadd(ir.iadd(ir.ishl(p_use, "3"), "976"), o))
    bg_g = ir.fmul(cpr, sc); bdg_g = ir.fmul(cdu, sc)
    gv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_G), o64, "i64"), "i64")); dgv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DG), o64, "i64"), "i64"))
    pf_off = ir.iadd(hb, ir.iadd(ir.sel(is_s1, "212", "196", "i32"), o))
    ir.st_s(pf_off, ir.fma(cpr, gv, ir.fmul(cdu, dgv))); ir.st_s(ir.iadd(pf_off, "8"), cpr)
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_stp, label %s1_shfl\ns1_stp:")
    st_s_i32(ir.iadd(hb, ir.sel(is_s1, "193", "192", "i32")), p_use); ir.emit("  br label %s1_shfl\ns1_sz:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_szp, label %s1_shfl\ns1_szp:")
    st_s_i32(ir.iadd(hb, "193"), "-1"); ir.emit("  br label %s1_shfl\ns1_z:")
    ir.st_s(ir.iadd(hb, ir.iadd("16", lane)), zero); ir.st_s(ir.iadd(hb, ir.iadd("32", lane)), zero)
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %s1_zst, label %s1_zp_c\ns1_zst:")
    ir.st_s(ir.iadd(hb, "194"), zero); ir.emit("  br label %s1_zp_c\ns1_zp_c:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_zp, label %s1_shfl\ns1_zp:")
    st_s_i32(ir.iadd(hb, ir.sel(is_s1, "193", "192", "i32")), "-1"); ir.emit("  br label %s1_shfl\ns1_shfl:")
    bg_v = ir.tmp("bgv"); bdg_v = ir.tmp("bdgv")
    ir.emit(f"  {bg_v} = phi float [ {bg_g}, %s1_m ], [ {bg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ], [ {zero}, %s1_zp_c ], [ {zero}, %s1_zp ]")
    ir.emit(f"  {bdg_v} = phi float [ {bdg_g}, %s1_m ], [ {bdg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ], [ {zero}, %s1_zp_c ], [ {zero}, %s1_zp ]")
    bg_s = ir.fadd(bg_v, ir.shfl_xor_f32(bg_v, 8)); bdg_s = ir.fadd(bdg_v, ir.shfl_xor_f32(bdg_v, 8))
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %s1_stbg, label %s1_sync\ns1_stbg:")
    ir.st_s(ir.iadd(hb, lane), bg_s); ir.st_s(ir.iadd(hb, ir.iadd("8", lane)), bdg_s); ir.emit("  br label %s1_sync\ns1_sync:")
    ir.syncthreads()

    def emit_pf_loop(tag: str, loc_tid: str, stride: int, end_lbl: str):
        p16 = ir.ishl("%P", "4"); p8 = ir.ishl("%P", "3")
        ir.emit(f"  br label %{tag}_lp\n{tag}_lp:")
        idx_p = ir.tmp(f"{tag}_i"); idx_n = ir.tmp(f"{tag}_in")
        ir.emit(f"  {idx_p} = phi i32 [ {loc_tid}, %{tag}_ent ], [ {idx_n}, %{tag}_nx ]")
        ir.emit(f"  br i1 {ir.icmp('slt', idx_p, p16)}, label %{tag}_go, label %{end_lbl}\n{tag}_go:")
        is_sh = ir.icmp("sge", idx_p, p8)
        rem = ir.sel(is_sh, ir.isub(idx_p, p8), idx_p, "i32")
        p_t = ir.ilshr(rem, "3"); o_t = ir.iand(rem, "7")
        off_p0 = ir.iadd(ir.sel(is_sh, "204", "196", "i32"), o_t)
        off_p1 = ir.iadd(ir.sel(is_sh, "220", "212", "i32"), o_t)
        if H <= unroll_h:
            pf_fin = zero
            for u in range(H):
                hbp = str(1120 + u * 228)
                m0 = ir.icmp("eq", ld_s_i32(str(1120 + u * 228 + 192)), p_t)
                m1 = ir.icmp("eq", ld_s_i32(str(1120 + u * 228 + 193)), p_t)
                pf_fin = ir.fadd(pf_fin, ir.fadd(ir.sel(m0, ir.ld_s(ir.iadd(hbp, off_p0)), zero),
                                                 ir.sel(m1, ir.ld_s(ir.iadd(hbp, off_p1)), zero)))
        else:
            ir.emit(f"  br label %{tag}_hlp\n{tag}_hlp:")
            ph = ir.tmp("ph"); phn = ir.tmp("phn"); pfp = ir.tmp("pfp"); pfn = ir.tmp("pfn")
            ir.emit(f"  {ph} = phi i32 [ 0, %{tag}_go ], [ {phn}, %{tag}_hb ]")
            ir.emit(f"  {pfp} = phi float [ {zero}, %{tag}_go ], [ {pfn}, %{tag}_hb ]")
            ir.emit(f"  br i1 {ir.icmp('ult', ph, str(H))}, label %{tag}_hb, label %{tag}_he\n{tag}_hb:")
            acc_p = pfp; hbu_p = ir.iadd("1120", ir.imul(ph, "228"))
            for u in range(unroll_h):
                hbp = hbu_p if u == 0 else ir.iadd(hbu_p, str(u * 228))
                m0 = ir.icmp("eq", ld_s_i32(ir.iadd(hbp, "192")), p_t); m1 = ir.icmp("eq", ld_s_i32(ir.iadd(hbp, "193")), p_t)
                acc_p = ir.fadd(acc_p, ir.fadd(ir.sel(m0, ir.ld_s(ir.iadd(hbp, off_p0)), zero),
                                               ir.sel(m1, ir.ld_s(ir.iadd(hbp, off_p1)), zero)))
            ir.emit(f"  {pfn} = fadd float {acc_p}, {zero}\n  {phn} = add nuw nsw i32 {ph}, {unroll_h}\n  br label %{tag}_hlp\n{tag}_he:")
            pf_fin = pfp
        ir.emit(f"  br i1 {ir.fcmp('one', pf_fin, zero)}, label %{tag}_st, label %{tag}_nx\n{tag}_st:")
        rad_off = ir.iadd("976", ir.zext64(ir.iadd(ir.sel(is_sh, "128", "0", "i32"), rem)), "i64")
        atomic_fadd_rad(rad_off, pf_fin)
        ir.emit(f"  br label %{tag}_nx\n{tag}_nx:")
        ir.emit(f"  {idx_n} = add nuw nsw i32 {idx_p}, {stride}\n  br label %{tag}_lp")

    # Stage 2: s2 (1x 128-bit `load <8 x half>`!) || optional `pf` when pf_in_s2=True!
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(s2_t))}, label %s2_enter, label %{'pf2_chk' if pf_in_s2 else 's2_e'}\ns2_enter:")
    hl2 = ir.ilshr(ir.imul(ir.ilshr(tid, "3"), "43691"), "17"); ch2 = ir.isub(tid, ir.imul(hl2, "24")); ch2_64 = ir.zext64(ch2)
    hb2 = ir.iadd("1120", ir.imul(hl2, "228")); h2 = ir.iadd(bH, hl2)
    ir.emit(f"  br i1 {ir.icmp('slt', h2, '%E_half')}, label %s2_go, label %s2_z\ns2_go:")
    hech_row2 = ir.imul(ir.sext64(h2), "192", "i64"); bsw = zero; bdsw = zero; w1_b = ir.iadd("784", ir.ishl(ch2, "3"))
    for oi in range(8):
        wo = ir.ld_s(w1_b if oi == 0 else ir.iadd(w1_b, str(oi)))
        bsw = ir.fma(ir.ld_s(hb2 if oi == 0 else ir.iadd(hb2, str(oi))), wo, bsw)
        bdsw = ir.fma(ir.ld_s(ir.iadd(hb2, str(8 + oi))), wo, bdsw)
    sw2, dsw2, ca1, ca2, cb1, cb2 = ld_gh8(ir.iadd(hech_row2, ir.ishl(ch2_64, "3", "i64"), "i64"))
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "144")), sw2); ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "168")), dsw2)
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "48")), ir.fma(bdsw, ca2, ir.fmul(bsw, ca1))); ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "96")), ir.fmul(bdsw, ca1))
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "72")), ir.fma(bdsw, cb2, ir.fmul(bsw, cb1))); ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "120")), ir.fmul(bdsw, cb1))
    ir.emit("  br label %s2_e\ns2_z:")
    for off_z in ("48", "72", "96", "120", "144", "168"): ir.st_s(ir.iadd(hb2, ir.iadd(ch2, off_z)), zero)
    ir.emit("  br label %s2_e")
    if pf_in_s2:
        ir.emit("pf2_chk:")
        ir.emit(f"  br i1 {ir.icmp('uge', tid, str(pf_base))}, label %pf2_ent, label %s2_e\npf2_ent:")
        emit_pf_loop("pf2", ir.isub(tid, str(pf_base)), bx - pf_base, "s2_e")
    ir.emit("s2_e:"); ir.syncthreads()

    # Stage 3 (FINAL STAGE!!):
    #   tid 0..255   -> `w0` + FUSED `df` (via 16-lane half-warp `shfl_xor`!)
    #   tid 256..447 -> `w1` (192t)
    #   tid 448..511 -> `pf` (64t, only if not pf_in_s2)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %w0_ent, label %s3_hi\nw0_ent:")
    w0_r = ir.ilshr(tid, "4"); w0_c = ir.iand(tid, "15")
    fv_k = ir.ld_s(w0_r); inv_fv_k = ir.ld_s(ir.iadd(w0_r, "1104"))
    w0_row = ir.iadd("16", ir.iadd(ir.imul(w0_r, "48"), w0_c))
    w0_s0 = ir.ld_s(w0_row); w0_s1 = ir.ld_s(ir.iadd(w0_row, "16")); w0_s2 = ir.ld_s(ir.iadd(w0_row, "32"))
    if H <= unroll_h:
        w0_fins = [zero, zero, zero]; df_fin = zero
        for u in range(H):
            hbu = str(1120 + u * 228)
            rb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("16", w0_r))); drb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("32", w0_r)))
            rv_h = ir.ld_s_const(1120 + u * 228 + 194)
            v_b = ir.iadd(hbu, ir.iadd("48", w0_c)); vd_b = ir.iadd(hbu, ir.iadd("96", w0_c))
            vs = [ir.ld_s(v_b), ir.ld_s(ir.iadd(v_b, "16")), ir.ld_s(ir.iadd(v_b, "32"))]
            vds = [ir.ld_s(vd_b), ir.ld_s(ir.iadd(vd_b, "16")), ir.ld_s(ir.iadd(vd_b, "32"))]
            for j in range(3):
                w0_fins[j] = ir.fma(drb_h, vds[j], ir.fma(rb_h, vs[j], w0_fins[j]))
            sv = ir.dot3(w0_s0, w0_s1, w0_s2, vs[0], vs[1], vs[2])
            svd = ir.dot3(w0_s0, w0_s1, w0_s2, vds[0], vds[1], vds[2])
            alpha = ir.fmul(ir.fma(rv_h, drb_h, rb_h), inv_fv_k)
            beta = ir.fmul(fv_k, ir.fmul(rv_h, rb_h))
            df_fin = ir.fma(ir.fneg(beta), svd, ir.fma(alpha, sv, df_fin))
    else:
        ir.emit("  br label %w0_lp\nw0_lp:")
        wh = ir.tmp("wh"); whn = ir.tmp("whn")
        w0p = [ir.tmp(f"w0p{j}") for j in range(3)]; w0n = [ir.tmp(f"w0n{j}") for j in range(3)]
        dfp = ir.tmp("dfp"); dfn = ir.tmp("dfn")
        ir.emit(f"  {wh} = phi i32 [ 0, %w0_ent ], [ {whn}, %w0_b ]")
        for j in range(3): ir.emit(f"  {w0p[j]} = phi float [ {zero}, %w0_ent ], [ {w0n[j]}, %w0_b ]")
        ir.emit(f"  {dfp} = phi float [ {zero}, %w0_ent ], [ {dfn}, %w0_b ]")
        ir.emit(f"  br i1 {ir.icmp('ult', wh, str(H))}, label %w0_b, label %w0_e\nw0_b:")
        w0c = list(w0p); dfc = dfp; hbu_w0 = ir.iadd("1120", ir.imul(wh, "228"))
        for u in range(unroll_h):
            hbu = hbu_w0 if u == 0 else ir.iadd(hbu_w0, str(u * 228))
            rb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("16", w0_r))); drb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("32", w0_r)))
            rv_h = ir.ld_s(ir.iadd(hbu, "194"))
            v_b = ir.iadd(hbu, ir.iadd("48", w0_c)); vd_b = ir.iadd(hbu, ir.iadd("96", w0_c))
            vs = [ir.ld_s(v_b), ir.ld_s(ir.iadd(v_b, "16")), ir.ld_s(ir.iadd(v_b, "32"))]
            vds = [ir.ld_s(vd_b), ir.ld_s(ir.iadd(vd_b, "16")), ir.ld_s(ir.iadd(vd_b, "32"))]
            for j in range(3):
                w0c[j] = ir.fma(drb_h, vds[j], ir.fma(rb_h, vs[j], w0c[j]))
            sv = ir.dot3(w0_s0, w0_s1, w0_s2, vs[0], vs[1], vs[2])
            svd = ir.dot3(w0_s0, w0_s1, w0_s2, vds[0], vds[1], vds[2])
            alpha = ir.fmul(ir.fma(rv_h, drb_h, rb_h), inv_fv_k)
            beta = ir.fmul(fv_k, ir.fmul(rv_h, rb_h))
            dfc = ir.fma(ir.fneg(beta), svd, ir.fma(alpha, sv, dfc))
        for j in range(3): ir.emit(f"  {w0n[j]} = fadd float {w0c[j]}, {zero}")
        ir.emit(f"  {dfn} = fadd float {dfc}, {zero}\n  {whn} = add nuw nsw i32 {wh}, {unroll_h}\n  br label %w0_lp\nw0_e:")
        w0_fins = w0p; df_fin = dfp
    w0_goff = ir.iadd("16", ir.iadd(ir.imul(ir.zext64(w0_r), "48", "i64"), ir.zext64(w0_c), "i64"), "i64")
    for j in range(3): atomic_fadd_rad(w0_goff if j == 0 else ir.iadd(w0_goff, str(j * 16), "i64"), w0_fins[j])
    # 16-lane half-warp butterfly reduction for df[k] across w0_c = 0..15!
    dfs = ir.fadd(df_fin, ir.shfl_xor_f32(df_fin, 1))
    dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 2))
    dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 4))
    dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 8))
    ir.emit(f"  br i1 {ir.icmp('eq', w0_c, '0')}, label %df_st, label %done\ndf_st:")
    atomic_fadd_rad(ir.zext64(w0_r), dfs)
    ir.emit("  br label %done")

    # tid 256..447: w1 (192t) || tid 448..511: pf (64t if not pf_in_s2)
    ir.emit("s3_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '448')}, label %w1_go, label %{'done' if pf_in_s2 else 'pf3_ent'}\nw1_go:")
    t_w1 = ir.isub(tid, "256"); t_w1_64 = ir.zext64(t_w1); r1 = ir.ilshr(t_w1, "3"); o1 = ir.iand(t_w1, "7")
    if H <= unroll_h:
        w1_fin = zero
        for u in range(H):
            hbu1 = str(1120 + u * 228)
            w1_fin = ir.fma(ir.ld_s(ir.iadd(hbu1, ir.iadd("168", r1))), ir.ld_s(ir.iadd(hbu1, ir.iadd("8", o1))),
                            ir.fma(ir.ld_s(ir.iadd(hbu1, ir.iadd("144", r1))), ir.ld_s(ir.iadd(hbu1, o1)), w1_fin))
    else:
        ir.emit("  br label %w1_lp\nw1_lp:")
        wh1 = ir.tmp("wh1"); wh1n = ir.tmp("wh1n"); w1p = ir.tmp("w1p"); w1n = ir.tmp("w1n")
        ir.emit(f"  {wh1} = phi i32 [ 0, %w1_go ], [ {wh1n}, %w1_b ]\n  {w1p} = phi float [ {zero}, %w1_go ], [ {w1n}, %w1_b ]")
        ir.emit(f"  br i1 {ir.icmp('ult', wh1, str(H))}, label %w1_b, label %w1_e\nw1_b:")
        w1c = w1p; hbu_w1 = ir.iadd("1120", ir.imul(wh1, "228"))
        for u in range(unroll_h):
            hbu1 = hbu_w1 if u == 0 else ir.iadd(hbu_w1, str(u * 228))
            w1c = ir.fma(ir.ld_s(ir.iadd(hbu1, ir.iadd("168", r1))), ir.ld_s(ir.iadd(hbu1, ir.iadd("8", o1))),
                         ir.fma(ir.ld_s(ir.iadd(hbu1, ir.iadd("144", r1))), ir.ld_s(ir.iadd(hbu1, o1)), w1c))
        ir.emit(f"  {w1n} = fadd float {w1c}, {zero}\n  {wh1n} = add nuw nsw i32 {wh1}, {unroll_h}\n  br label %w1_lp\nw1_e:")
        w1_fin = w1p
    atomic_fadd_rad(ir.iadd("784", t_w1_64, "i64"), w1_fin)
    ir.emit("  br label %done")
    if not pf_in_s2:
        ir.emit("pf3_ent:")
        emit_pf_loop("pf3", ir.isub(tid, "448"), 64, "done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), bx, smem_bytes


def emit_tr_k7_p20(fn_name: str = "tr_k7_p20") -> Tuple[str, int, int]:
    """Pass-20 `k7`: 2x-wider Stage 2 (`384t` float2 `w1` Adam!) & Stage 3 (`768t` float2 `w0` Adam, 100% 1024t active!)."""
    smem_bytes = 8064 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) %theta", "ptr addrspace(1) %pf",
        "ptr addrspace(1) %rad_acc", "ptr addrspace(1) %ro_acc",
        "ptr addrspace(1) %grad", "ptr addrspace(1) %adam_m", "ptr addrspace(1) %adam_v",
        "i32 %K", "i32 %do_adam",
        "float %lr", "float %b1", "float %b2", "float %inv_bc1", "float %inv_bc2", "float %eps",
        "i32 %n_stripes",
    ], maxntidx=1024)
    tid = ir.tid_x(); tid64 = ir.zext64(tid); bid = ir.ctaid_x(); zero = f32_lit(0.0)
    P = ir.imul("%K", "%K"); P48 = ir.imul(P, "48"); P64 = ir.ishl(P, "6")
    is_adam = ir.icmp("ne", "%do_adam", "0")
    om_b1 = ir.fsub(f32_lit(1.0), "%b1"); om_b2 = ir.fsub(f32_lit(1.0), "%b2")
    lr_bc1 = ir.fmul("%lr", "%inv_bc1")

    def st_s_i32(i, v):
        p = ir.tmp("si32p"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  store i32 {v}, ptr addrspace(3) {p}, align 4")
    def ld_s_i32(i):
        p = ir.tmp("li32p"); v = ir.tmp("li32v"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4"); return v
    def st_s4(base_i, v4):
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4"); ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}"); t = nt
        sp = ir.tmp("sp4"); ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")
    def ld_s4(base_i):
        sp = ir.tmp("ls4p"); v = ir.tmp("ls4v")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
        return [ir.tmp("e4") for _ in range(4)] if False else _ext(ir, v, 4)
    def _ext(ir, v, n):
        out = []
        for k in range(n):
            e = ir.tmp("ex"); ir.emit(f"  {e} = extractelement <{n} x float> {v}, i32 {k}"); out.append(e)
        return out
    def st_s2(base_i, v2):
        t0 = ir.tmp("v2"); t1 = ir.tmp("v2"); sp = ir.tmp("sp2")
        ir.emit(f"  {t0} = insertelement <2 x float> undef, float {v2[0]}, i32 0\n  {t1} = insertelement <2 x float> {t0}, float {v2[1]}, i32 1")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <2 x float> {t1}, ptr addrspace(3) {sp}, align 8")
    def ld_s2(base_i):
        sp = ir.tmp("ls2p"); v = ir.tmp("ls2v")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <2 x float>, ptr addrspace(3) {sp}, align 8")
        return _ext(ir, v, 2)
    def st_g4(ptr, idx64, v4):
        t = "undef"
        for k in range(4):
            nt = ir.tmp("gv4"); ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}"); t = nt
        gp = ir.tmp("gp4"); ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n  store <4 x float> {t}, ptr addrspace(1) {gp}, align 16")
    def st_g2(ptr, idx64, v2):
        t0 = ir.tmp("gv2"); t1 = ir.tmp("gv2"); gp = ir.tmp("gp2")
        ir.emit(f"  {t0} = insertelement <2 x float> undef, float {v2[0]}, i32 0\n  {t1} = insertelement <2 x float> {t0}, float {v2[1]}, i32 1")
        ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n  store <2 x float> {t1}, ptr addrspace(1) {gp}, align 8")
    def emit_adam4(tag, idx64, gs4, next_lbl):
        ir.emit(f"  br i1 {is_adam}, label %{tag}_ad, label %{tag}_gr\n{tag}_gr:")
        st_g4("%grad", idx64, gs4); ir.emit(f"  br label %{next_lbl}\n{tag}_ad:")
        ms_o = ir.ld_g4("%adam_m", idx64); vs_o = ir.ld_g4("%adam_v", idx64); th_o = ir.ld_g4("%theta", idx64)
        ms_n, vs_n, th_n = [], [], []
        for k in range(4):
            m = ir.fma(om_b1, gs4[k], ir.fmul("%b1", ms_o[k]))
            v = ir.fma(om_b2, ir.fmul(gs4[k], gs4[k]), ir.fmul("%b2", vs_o[k]))
            t = ir.fsub(th_o[k], ir.fmul(ir.fmul(lr_bc1, m), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v, "%inv_bc2")), "%eps"))))
            ms_n.append(m); vs_n.append(v); th_n.append(t)
        st_g4("%adam_m", idx64, ms_n); st_g4("%adam_v", idx64, vs_n); st_g4("%theta", idx64, th_n)
        ir.emit(f"  br label %{next_lbl}")
    def emit_adam2(tag, idx64, gs2, next_lbl, s_dst, old_th2):
        ir.emit(f"  br i1 {is_adam}, label %{tag}_ad, label %{tag}_gr\n{tag}_gr:")
        st_g2("%grad", idx64, gs2); ir.emit(f"  br label %{next_lbl}\n{tag}_ad:")
        ms_o = ir.ld_g2("%adam_m", idx64); vs_o = ir.ld_g2("%adam_v", idx64)
        ms_n, vs_n, th_n = [], [], []
        for k in range(2):
            m = ir.fma(om_b1, gs2[k], ir.fmul("%b1", ms_o[k]))
            v = ir.fma(om_b2, ir.fmul(gs2[k], gs2[k]), ir.fmul("%b2", vs_o[k]))
            t = ir.fsub(old_th2[k], ir.fmul(ir.fmul(lr_bc1, m), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v, "%inv_bc2")), "%eps"))))
            ms_n.append(m); vs_n.append(v); th_n.append(t)
        st_g2("%adam_m", idx64, ms_n); st_g2("%adam_v", idx64, vs_n); st_g2("%theta", idx64, th_n)
        st_s2(s_dst, th_n)
        ir.emit(f"  br label %{next_lbl}")
    def emit_adam1(tag, idx64, gv, next_lbl, s_dst, old_th):
        ir.emit(f"  br i1 {is_adam}, label %{tag}_ad, label %{tag}_gr\n{tag}_gr:")
        ir.st_g("%grad", idx64, gv); ir.emit(f"  br label %{next_lbl}\n{tag}_ad:")
        m = ir.fma(om_b1, gv, ir.fmul("%b1", ir.ld_g("%adam_m", idx64)))
        v = ir.fma(om_b2, ir.fmul(gv, gv), ir.fmul("%b2", ir.ld_g("%adam_v", idx64)))
        ir.st_g("%adam_m", idx64, m); ir.st_g("%adam_v", idx64, v)
        t = ir.fsub(old_th, ir.fmul(ir.fmul(lr_bc1, m), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v, "%inv_bc2")), "%eps"))))
        ir.st_g("%theta", idx64, t); ir.st_s(s_dst, t)
        ir.emit(f"  br label %{next_lbl}")

    is_s4 = ir.icmp("sgt", "%n_stripes", "1"); is_s8 = ir.icmp("sgt", "%n_stripes", "4")
    z4 = [zero, zero, zero, zero]
    def ld_zero_rad4(tag, prev_blk, idx64):
        v0 = ir.ld_g4("%rad_acc", idx64); st_g4("%rad_acc", idx64, z4)
        ir.emit(f"  br i1 {is_s4}, label %{tag}_s4, label %{tag}_m\n{tag}_s4:")
        s1 = ir.iadd(idx64, "1232", "i64"); s2 = ir.iadd(idx64, "2464", "i64"); s3 = ir.iadd(idx64, "3696", "i64")
        v1 = ir.ld_g4("%rad_acc", s1); v2 = ir.ld_g4("%rad_acc", s2); v3 = ir.ld_g4("%rad_acc", s3)
        st_g4("%rad_acc", s1, z4); st_g4("%rad_acc", s2, z4); st_g4("%rad_acc", s3, z4)
        v4 = [ir.fadd(ir.fadd(v0[k], v1[k]), ir.fadd(v2[k], v3[k])) for k in range(4)]
        ir.emit(f"  br i1 {is_s8}, label %{tag}_s8, label %{tag}_m\n{tag}_s8:")
        s4 = ir.iadd(idx64, "4928", "i64"); s5 = ir.iadd(idx64, "6160", "i64"); s6 = ir.iadd(idx64, "7392", "i64"); s7 = ir.iadd(idx64, "8624", "i64")
        w4 = ir.ld_g4("%rad_acc", s4); w5 = ir.ld_g4("%rad_acc", s5); w6 = ir.ld_g4("%rad_acc", s6); w7 = ir.ld_g4("%rad_acc", s7)
        st_g4("%rad_acc", s4, z4); st_g4("%rad_acc", s5, z4); st_g4("%rad_acc", s6, z4); st_g4("%rad_acc", s7, z4)
        v8 = [ir.fadd(v4[k], ir.fadd(ir.fadd(w4[k], w5[k]), ir.fadd(w6[k], w7[k]))) for k in range(4)]
        ir.emit(f"  br label %{tag}_m\n{tag}_m:")
        out = []
        for k in range(4):
            o = ir.tmp(f"{tag}_{k}")
            ir.emit(f"  {o} = phi float [ {v0[k]}, %{prev_blk} ], [ {v4[k]}, %{tag}_s4 ], [ {v8[k]}, %{tag}_s8 ]")
            out.append(o)
        return out

    # Block 1: ALL rad_acc[0..975] + ro_acc[0..39]
    ir.emit(f"  br i1 {ir.icmp('eq', bid, '0')}, label %b0_start, label %b1_go\nb1_go:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '244')}, label %b1_rad, label %b1_roc\nb1_rad:")
    r4_idx = ir.ishl(tid64, "2", "i64")
    emit_adam4("b1r", r4_idx, ld_zero_rad4("lzr", "b1_rad", r4_idx), "done")
    ir.emit("b1_roc:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '254')}, label %b1_ro, label %done\nb1_ro:")
    ro4_idx = ir.ishl(ir.zext64(ir.isub(tid, "244")), "2", "i64")
    g_ro4 = ir.ld_g4("%ro_acc", ro4_idx); st_g4("%ro_acc", ro4_idx, z4)
    emit_adam4("b1o", ir.iadd(str(OFF_WA1), ro4_idx, "i64"), g_ro4, "done")

    # Block 0 Stage 1
    ir.emit("b0_start:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '384')}, label %ld_w0, label %ld_h1\nld_w0:")
    o4 = ir.ishl(tid, "2"); st_s4(ir.iadd("3424", o4), ir.ld_g4("%theta", ir.iadd(str(OFF_PF_W0), ir.zext64(o4), "i64")))
    ir.emit("  br label %s1_sync\nld_h1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '576')}, label %ld_w1, label %ld_h2\nld_w1:")
    o4w1 = ir.ishl(ir.isub(tid, "384"), "2"); st_s4(ir.iadd("4960", o4w1), ir.ld_g4("%theta", ir.iadd(str(OFF_PF_W1), ir.zext64(o4w1), "i64")))
    ir.emit("  br label %s1_sync\nld_h2:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '768')}, label %ld_sw_te, label %p0_pf\nld_sw_te:")
    tsw = ir.isub(tid, "576"); p12 = ir.imul(P, "12")
    ir.emit(f"  br i1 {ir.icmp('slt', tsw, p12)}, label %ld_sw, label %ld_te_c\nld_sw:")
    sw4 = ir.ishl(tsw, "2"); st_s4(ir.iadd("1792", sw4), ir.ld_g4("%pf", ir.iadd(str(PF_OFF_SW), ir.zext64(sw4), "i64")))
    ir.emit("  br label %ld_te_c\nld_te_c:")
    ir.emit(f"  br i1 {ir.icmp('ult', tsw, '32')}, label %p0_ted, label %p0_otec\np0_ted:")
    ro_t64 = ir.iadd("40", ir.zext64(tsw), "i64"); ir.st_s(ir.iadd("2848", tsw), ir.ld_g("%ro_acc", ro_t64)); ir.st_g("%ro_acc", ro_t64, zero)
    ir.emit("  br label %s1_sync\np0_otec:")
    ir.emit(f"  br i1 {ir.icmp('ult', tsw, '64')}, label %p0_ote, label %s1_sync\np0_ote:")
    tot = ir.isub(tsw, "32"); ir.st_s(ir.iadd("2560", tot), ir.ld_g("%theta", ir.iadd(str(OFF_TE), ir.zext64(tot), "i64")))
    ir.emit(f"  br i1 {ir.icmp('ult', tot, '16')}, label %p0_tbl, label %s1_sync\np0_tbl:")
    civ = ir.tmp("civ"); cjv = ir.tmp("cjv"); ir.emit(f"  {civ} = sdiv i32 {tot}, %K\n  {cjv} = srem i32 {tot}, %K")
    st_s_i32(ir.iadd("5728", tot), civ); st_s_i32(ir.iadd("5744", tot), cjv); ir.emit("  br label %s1_sync\np0_pf:")
    tpf = ir.isub(tid, "768")
    ir.emit(f"  br i1 {ir.icmp('ult', tpf, '64')}, label %p0_lz, label %s1_sync\np0_lz:")
    bp4_i = ir.ishl(tpf, "2")
    bp4 = ld_zero_rad4("lz0", "p0_lz", ir.iadd("976", ir.zext64(bp4_i), "i64"))
    st_s4(ir.iadd("2592", bp4_i), bp4)
    bp_hi = ir.icmp("uge", tpf, "32"); bp_loc4 = ir.ishl(ir.iand(tpf, "31"), "2")
    bp_p = ir.ilshr(bp_loc4, "3"); bp_c4 = ir.iand(bp_loc4, "7")
    ir.emit(f"  br i1 {ir.icmp('slt', bp_p, P)}, label %p0_bl, label %s1_sync\np0_bl:")
    tv4 = ir.ld_g4("%pf", ir.iadd(ir.sel(bp_hi, str(PF_OFF_T1), str(PF_OFF_T0), "i64"), ir.zext64(bp_loc4), "i64"))
    bl4 = [ir.fmul(ir.fmul(f32_lit(0.1), bp4[k]), ir.fma(ir.fneg(tv4[k]), tv4[k], f32_lit(1.0))) for k in range(4)]
    st_s4(ir.iadd(ir.ishl(bp_p, "4"), ir.iadd(ir.sel(bp_hi, "8", "0", "i32"), bp_c4)), bl4)
    ir.emit("  br label %s1_sync\ns1_sync:")
    ir.syncthreads()

    # Stage 2: 0..431 -> bh || 512..895 (384t!) -> float2 w1 Adam (2x faster!)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '512')}, label %bh_c, label %w1_c\nbh_c:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, P48)}, label %bh_b, label %bh_sync\nbh_b:")
    p_bh = ir.ilshr(ir.imul(ir.ilshr(tid, "4"), "43691"), "17"); c_bh = ir.isub(tid, ir.imul(p_bh, "48"))
    p16_b = ir.ishl(p_bh, "4"); c16_s = ir.iadd("4960", ir.ishl(c_bh, "4")); bsw = zero
    for o4i in range(0, 16, 4):
        bv = ld_s4(p16_b if o4i == 0 else ir.iadd(p16_b, str(o4i)))
        wv = ld_s4(c16_s if o4i == 0 else ir.iadd(c16_s, str(o4i)))
        for k in range(4): bsw = ir.fma(bv[k], wv[k], bsw)
    pa = ir.ld_g("%pf", ir.iadd(str(PF_OFF_A), tid64, "i64")); pb = ir.ld_g("%pf", ir.iadd(str(PF_OFF_B), tid64, "i64"))
    sa, dsa, _ = ir.silu_d_dd(pa); bhp_s = ir.iadd("256", ir.iadd(ir.imul(p_bh, "96"), c_bh))
    ir.st_s(bhp_s, ir.fmul(bsw, ir.fmul(pb, dsa))); ir.st_s(ir.iadd(bhp_s, "48"), ir.fmul(bsw, sa))
    ir.emit("  br label %bh_sync\nw1_c:")
    w1_t = ir.isub(tid, "512")
    ir.emit(f"  br i1 {ir.icmp('ult', w1_t, '384')}, label %w1_go, label %bh_sync\nw1_go:")
    r1 = ir.ilshr(w1_t, "3"); c1_2 = ir.ishl(ir.iand(w1_t, "7"), "1")
    ir.emit("  br label %w1p_lp\nw1p_lp:")
    p1 = ir.tmp("p1"); p1n = ir.tmp("p1n")
    a1p = [ir.tmp(f"a1p{k}") for k in range(2)]; a1n = [ir.tmp(f"a1n{k}") for k in range(2)]
    ir.emit(f"  {p1} = phi i32 [ 0, %w1_go ], [ {p1n}, %w1p_b ]\n  {a1p[0]} = phi float [ {zero}, %w1_go ], [ {a1n[0]}, %w1p_b ]\n  {a1p[1]} = phi float [ {zero}, %w1_go ], [ {a1n[1]}, %w1p_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', p1, P)}, label %w1p_b, label %w1_st\nw1p_b:")
    sv1 = ir.ld_s(ir.iadd(ir.iadd("1792", ir.imul(p1, "48")), r1)); bl2_1 = ld_s2(ir.iadd(ir.ishl(p1, "4"), c1_2))
    for k in range(2): ir.emit(f"  {a1n[k]} = call float @llvm.fma.f32(float {sv1}, float {bl2_1[k]}, float {a1p[k]})")
    ir.emit(f"  {p1n} = add nuw nsw i32 {p1}, 1\n  br label %w1p_lp\nw1_st:")
    w1_o2 = ir.ishl(w1_t, "1")
    emit_adam2("w1", ir.iadd(str(OFF_PF_W1), ir.zext64(w1_o2), "i64"), a1p, "bh_sync",
               ir.iadd("7296", w1_o2), ld_s2(ir.iadd("4960", w1_o2)))
    ir.emit("bh_sync:")
    ir.syncthreads()

    # Stage 3: 0..767 (768t!) -> float2 w0 Adam (2x faster!) || 768..1023 -> p3_te (100% 1024t active!)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '768')}, label %w0_go, label %p3_te\nw0_go:")
    r0 = ir.ilshr(ir.imul(ir.ilshr(tid, "4"), "43691"), "17")  # tid / 48 (0..15)
    c0_2 = ir.ishl(ir.isub(tid, ir.imul(r0, "48")), "1")
    is_j0 = ir.icmp("uge", r0, "8"); ch0 = ir.iand(r0, "7")
    ir.emit("  br label %w0_lp\nw0_lp:")
    p0 = ir.tmp("p0"); p0n = ir.tmp("p0n")
    a0p = [ir.tmp(f"a0p{k}") for k in range(2)]; a0n = [ir.tmp(f"a0n{k}") for k in range(2)]
    ir.emit(f"  {p0} = phi i32 [ 0, %w0_go ], [ {p0n}, %w0_b ]\n  {a0p[0]} = phi float [ {zero}, %w0_go ], [ {a0n[0]}, %w0_b ]\n  {a0p[1]} = phi float [ {zero}, %w0_go ], [ {a0n[1]}, %w0_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', p0, P)}, label %w0_b, label %w0_st\nw0_b:")
    el_ij = ld_s_i32(ir.iadd(ir.sel(is_j0, "5744", "5728", "i32"), p0))
    iv0 = ir.ld_s(ir.iadd("2560", ir.iadd(ir.ishl(el_ij, "3"), ch0)))
    bh2 = ld_s2(ir.iadd("256", ir.iadd(ir.imul(p0, "96"), c0_2)))
    for k in range(2): ir.emit(f"  {a0n[k]} = call float @llvm.fma.f32(float {iv0}, float {bh2[k]}, float {a0p[k]})")
    ir.emit(f"  {p0n} = add nuw nsw i32 {p0}, 1\n  br label %w0_lp\nw0_st:")
    w0_o2 = ir.ishl(tid, "1")
    emit_adam2("w0", ir.iadd(str(OFF_PF_W0), ir.zext64(w0_o2), "i64"), a0p, "s3_sync",
               ir.iadd("5760", w0_o2), ld_s2(ir.iadd("3424", w0_o2)))

    ir.emit("p3_te:")
    t_te = ir.isub(tid, "768"); lte = ir.ilshr(t_te, "3"); s8_te = ir.iand(t_te, "7")
    el_te = ir.ilshr(lte, "3"); ch_te = ir.iand(lte, "7")
    ir.emit(f"  br i1 {ir.icmp('slt', el_te, '%K')}, label %te_go, label %te_shfl\nte_go:")
    is_s0 = ir.icmp("eq", s8_te, "0"); ta_init = ir.sel(is_s0, ir.ld_s(ir.iadd("2848", lte)), zero)
    kc0 = ir.imul(s8_te, "12")
    w_rc = ir.iadd("3424", ir.iadd(ir.imul(ch_te, "96"), kc0)); w_rn = ir.iadd("4192", ir.iadd(ir.imul(ch_te, "96"), kc0))
    elK = ir.imul(el_te, "%K")
    ir.emit("  br label %tp_lp\ntp_lp:")
    q = ir.tmp("q"); qn = ir.tmp("qn"); ts = ir.tmp("ts"); tsn = ir.tmp("tsn")
    ir.emit(f"  {q} = phi i32 [ 0, %te_go ], [ {qn}, %tp_b ]\n  {ts} = phi float [ {ta_init}, %te_go ], [ {tsn}, %tp_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', q, '%K')}, label %tp_b, label %te_shfl\ntp_b:")
    p_row = ir.iadd(elK, q); p_col = ir.iadd(ir.imul(q, "%K"), el_te)
    bsh_r = ir.ld_s(ir.iadd("2720", ir.iadd(ir.ishl(p_row, "3"), ch_te)))
    bsh_c = ir.ld_s(ir.iadd("2720", ir.iadd(ir.ishl(p_col, "3"), ch_te)))
    sc = ir.fadd(ts, ir.sel(is_s0, ir.fadd(bsh_r, bsh_c), zero))
    bh_r = ir.iadd("256", ir.iadd(ir.imul(p_row, "96"), kc0)); bh_c = ir.iadd("256", ir.iadd(ir.imul(p_col, "96"), kc0))
    for k4 in range(0, 12, 4):
        bhr4 = ld_s4(bh_r if k4 == 0 else ir.iadd(bh_r, str(k4))); bhc4 = ld_s4(bh_c if k4 == 0 else ir.iadd(bh_c, str(k4)))
        wrc4 = ld_s4(w_rc if k4 == 0 else ir.iadd(w_rc, str(k4))); wrn4 = ld_s4(w_rn if k4 == 0 else ir.iadd(w_rn, str(k4)))
        for k in range(4): sc = ir.fma(bhc4[k], wrn4[k], ir.fma(bhr4[k], wrc4[k], sc))
    ir.emit(f"  {tsn} = fadd float {sc}, {zero}\n  {qn} = add nuw nsw i32 {q}, 1\n  br label %tp_lp\nte_shfl:")
    ts_m = ir.tmp("tsm"); ir.emit(f"  {ts_m} = phi float [ {ts}, %tp_lp ], [ {zero}, %p3_te ]")
    tv_s = ir.fadd(ts_m, ir.shfl_xor_f32(ts_m, 1)); tv_s = ir.fadd(tv_s, ir.shfl_xor_f32(tv_s, 2)); tv_s = ir.fadd(tv_s, ir.shfl_xor_f32(tv_s, 4))
    ir.emit(f"  br i1 {ir.iand(ir.icmp('slt', el_te, '%K'), ir.icmp('eq', s8_te, '0'), 'i1')}, label %te_wb, label %s3_sync\nte_wb:")
    emit_adam1("te", ir.iadd(str(OFF_TE), ir.zext64(lte), "i64"), tv_s, "s3_sync",
               ir.iadd("3392", lte), ir.ld_s(ir.iadd("2560", lte)))
    ir.emit("s3_sync:")
    ir.syncthreads()

    ir.emit(f"  br i1 {is_adam}, label %pf1_c, label %done\npf1_c:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, P48)}, label %pf1_b, label %pf1_s\npf1_b:")
    fp1 = ir.ilshr(ir.imul(ir.ilshr(tid, "4"), "43691"), "17"); fc1 = ir.isub(tid, ir.imul(fp1, "48"))
    fci = ld_s_i32(ir.iadd("5728", fp1)); fcj = ld_s_i32(ir.iadd("5744", fp1))
    ci8 = ir.iadd("3392", ir.ishl(fci, "3")); cj8 = ir.iadd("3392", ir.ishl(fcj, "3"))
    acc_a = zero; acc_b = zero
    for r in range(16):
        iv = ir.ld_s(ci8 if r == 0 else (ir.iadd(ci8, str(r)) if r < 8 else (cj8 if r == 8 else ir.iadd(cj8, str(r - 8)))))
        acc_a = ir.fma(iv, ir.ld_s(ir.iadd(str(5760 + r * 96), fc1)), acc_a)
        acc_b = ir.fma(iv, ir.ld_s(ir.iadd(str(5760 + r * 96 + 48), fc1)), acc_b)
    sa_n, _, _ = ir.silu_d_dd(acc_a); sw_n = ir.fmul(sa_n, acc_b)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_A), tid64, "i64"), acc_a); ir.st_g("%pf", ir.iadd(str(PF_OFF_B), tid64, "i64"), acc_b)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_SW), tid64, "i64"), sw_n); ir.st_s(tid, sw_n)
    ir.emit("  br label %pf1_s\npf1_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('slt', tid, P64)}, label %pf2_b, label %done\npf2_b:")
    po2 = ir.ilshr(tid, "2"); ks2 = ir.iand(tid, "3")
    fp2 = ir.ilshr(po2, "4"); fo2 = ir.iand(po2, "15"); k0 = ir.imul(ks2, "12")
    sw_b = ir.imul(fp2, "48"); acc_l = zero
    for u in range(12):
        ku = k0 if u == 0 else ir.iadd(k0, str(u))
        acc_l = ir.fma(ir.ld_s(ir.iadd(sw_b, ku)), ir.ld_s(ir.iadd("7296", ir.iadd(ir.ishl(ku, "4"), fo2))), acc_l)
    tot_l = ir.shfl_sum4(acc_l)
    ir.emit(f"  br i1 {ir.icmp('eq', ks2, '0')}, label %pf2_st, label %done\npf2_st:")
    tv_n = ir.tanh_ieee(ir.fmul(tot_l, f32_lit(0.1))); fp2_8 = ir.ishl(fp2, "3")
    ir.emit(f"  br i1 {ir.icmp('ult', fo2, '8')}, label %pf2_sc, label %pf2_sh\npf2_sc:")
    idx_sc = ir.zext64(ir.iadd(fp2_8, fo2))
    ir.st_g("%pf", ir.iadd(str(PF_OFF_T0), idx_sc, "i64"), tv_n); ir.st_g("%pf", ir.iadd(str(PF_OFF_SC), idx_sc, "i64"), ir.fadd(f32_lit(1.0), tv_n))
    ir.emit("  br label %done\npf2_sh:")
    ch2 = ir.isub(fo2, "8"); fci2 = ld_s_i32(ir.iadd("5728", fp2)); fcj2 = ld_s_i32(ir.iadd("5744", fp2))
    te_i = ir.ld_s(ir.iadd("3392", ir.iadd(ir.ishl(fci2, "3"), ch2))); te_j = ir.ld_s(ir.iadd("3392", ir.iadd(ir.ishl(fcj2, "3"), ch2)))
    idx_sh = ir.zext64(ir.iadd(fp2_8, ch2))
    ir.st_g("%pf", ir.iadd(str(PF_OFF_T1), idx_sh, "i64"), tv_n); ir.st_g("%pf", ir.iadd(str(PF_OFF_SH), idx_sh, "i64"), ir.fadd(ir.fadd(te_i, te_j), tv_n))
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), 1024, smem_bytes


def _extract_body_and_decls(ir_txt: str, orig_name: str, pfx: str, bid_expr: str) -> Tuple[set, list]:
    decls = set(); body = []; in_fn = False; arg_names = set()
    pat_def = re.compile(rf"^define mtgpu_kernel void @{re.escape(orig_name)}\((.*)\) local_unnamed_addr #0 \{{$")
    for line in ir_txt.splitlines():
        if line.startswith("declare "):
            decls.add(line); continue
        if not in_fn:
            m = pat_def.match(line)
            if m:
                in_fn = True
                for a in m.group(1).split(","):
                    toks = a.strip().split()
                    if toks: arg_names.add(toks[-1])
            continue
        if line == "}": break
        body.append(line)
    pat_ctaid = re.compile(r"^(\s*)(%\S+)\s*=\s*tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)\s*$")
    out = []
    for ln in body:
        if ln.strip() == "ret void": out.append(f"  br label %{pfx}__exit"); continue
        mc = pat_ctaid.match(ln)
        if mc: out.append(f"{mc.group(1)}%{pfx}_{mc.group(2)[1:]} = add i32 {bid_expr}, 0"); continue
        ml = re.match(r"^([A-Za-z0-9_.]+):$", ln)
        if ml: out.append(f"{pfx}_{ml.group(1)}:"); continue
        out.append(re.sub(r"%([A-Za-z0-9_.]+)", lambda m: "%" + m.group(1) if "%" + m.group(1) in arg_names else f"%{pfx}_{m.group(1)}", ln))
    out.append(f"{pfx}__exit:")
    return decls, out


def _make_k5c_512safe_ir() -> str:
    ir_txt, _, _ = emit_tr_k5c_32x32("tr_k5c_32x32")
    tid_v = re.search(r"^  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)$", ir_txt, re.M).group(1)
    ir_txt = ir_txt.replace("tlp_ld:\n", f"tlp_ld:\n  %k5_act_ld = icmp ult i32 {tid_v}, 256\n  br i1 %k5_act_ld, label %tlp_ld_go, label %ld_sync\ntlp_ld_go:\n", 1)
    ir_txt = ir_txt.replace(
        "ld_sync:\n  tail call void @llvm.musa.syncthreads.lm()\n  br label %klp\n",
        f"ld_sync:\n  tail call void @llvm.musa.syncthreads.lm()\n  %k5_act_k = icmp ult i32 {tid_v}, 256\n  br i1 %k5_act_k, label %klp_ent, label %tlp_end\nklp_ent:\n  br label %klp\n",
        1,
    )
    ir_txt = ir_txt.replace(", %ld_sync ]", ", %klp_ent ]")
    m_te = re.search(r"tlp_end:\n((?:  %acn\S+ = fadd float %can\S+, [^\n]+\n){4})", ir_txt)
    phi_lines = [
        f"  {mm.group(1)} = phi float [ {mm.group(2)}, %klp ], [ {mm.group(3)}, %ld_sync ]\n"
        for line in m_te.group(1).splitlines()
        for mm in [re.match(r"^  (%acn\S+) = fadd float (%can\S+), ([^\n]+)$", line)]
    ]
    ir_txt = ir_txt[:m_te.start()] + "tlp_end:\n" + "".join(phi_lines) + ir_txt[m_te.end():]
    m_st = re.search(r"  (%\S+) = icmp slt i32 (%\S+), (%\S+)\n  br i1 \1, label %st_r0, label %done", ir_txt)
    c_v, r0_v, rm_v = m_st.group(1), m_st.group(2), m_st.group(3)
    return (
        ir_txt[:m_st.start()]
        + f"  {c_v}_r = icmp slt i32 {r0_v}, {rm_v}\n  {c_v}_t = icmp ult i32 {tid_v}, 256\n  {c_v} = and i1 {c_v}_t, {c_v}_r\n  br i1 {c_v}, label %st_r0, label %done"
        + ir_txt[m_st.end():]
    )


def emit_tr_k56_v5(fn_name: str, H: int = 4, pf_in_s2: bool = True) -> Tuple[str, int, int]:
    """Fused single-launch `k6_3st` + `k5c_32x32` for tiny-N tasks (`N <= 16 && Eh <= 900`, A08 -1.4 us/step!)."""
    k6_ir, _, k6_sm = emit_tr_k6_3st("tr_k6_3st_tmp", H=H, pf_in_s2=pf_in_s2)
    k5_ir = _make_k5c_512safe_ir()
    smem_bytes = max(k6_sm, 4096 * 4)
    d6, b6 = _extract_body_and_decls(k6_ir, "tr_k6_3st_tmp", "k6", "%bid")
    d5, b5 = _extract_body_and_decls(k5_ir, "tr_k5c_32x32", "k5", "%k5_bid")
    all_decls = sorted(d6 | d5 | {"declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1"})
    args = [
        "ptr addrspace(1) %theta", "ptr addrspace(1) readonly %pf",
        "ptr addrspace(1) readonly %he_src", "ptr addrspace(1) readonly %he_dst",
        "ptr addrspace(1) readonly %he_e1", "ptr addrspace(1) readonly %he_p0",
        "ptr addrspace(1) readonly %he_p1", "ptr addrspace(1) readonly %he_r",
        "ptr addrspace(1) readonly %he_inv_r", "ptr addrspace(1) readonly %he_u",
        "ptr addrspace(1) readonly %he_chi", "ptr addrspace(1) readonly %he_dchi",
        "ptr addrspace(1) readonly %he_b2", "ptr addrspace(1) readonly %hec",
        "ptr addrspace(1) readonly %hec_h", "ptr addrspace(1) readonly %v",
        "ptr addrspace(1) readonly %bm", "ptr addrspace(1) readonly %bmd",
        "ptr addrspace(1) %rad_acc",
        "ptr addrspace(1) readonly %desc", "ptr addrspace(1) readonly %desc_dot",
        "ptr addrspace(1) readonly %fc", "ptr addrspace(1) readonly %dfc",
        "ptr addrspace(1) readonly %scalars", "ptr addrspace(1) writeonly %grad",
        "ptr addrspace(1) writeonly %wT", "ptr addrspace(1) %adam_m", "ptr addrspace(1) %adam_v",
        "i32 %N", "i32 %N_frame", "i32 %E_half", "i32 %P", "i32 %n_stripes", "i32 %n_k6",
        "i32 %do_adam", "float %lr", "float %b1", "float %b2", "float %inv_bc1", "float %inv_bc2", "float %eps",
    ]
    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(args)}) local_unnamed_addr #0 {{",
        "entry:", "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %is_k6 = icmp slt i32 %bid, %n_k6", "  br i1 %is_k6, label %k6_entry, label %k5_go",
        "k5_go:", "  %k5_bid = sub nsw i32 %bid, %n_k6", "  br label %k5_entry",
        *b6, "  ret void", *b5, "  ret void", "}", "",
        "attributes #0 = { nofree nounwind }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 512}}', "",
    ]
    return "\n".join(lines) + "\n", 512, smem_bytes


def emit_tr_k5c_sp16_54(fn_name: str = "tr_k5c_sp16_54") -> Tuple[str, int, int]:
    """Zero-barrier-in-loop 16-way split-N 1024t Fitting MLP grad+Adam+wT (54 blocks = 51 mat 16x32 + 3 vec)!
    - Mat (bid 0..50): 16 workers x 64t (2x4 reg tile, 32 KB SMEM), ONLY 1 syncthreads TOTAL!
    - Vec (bid 51: b0+b1 4-lane, bid 52: b2 8-lane, bid 53: w3 8-lane + b3).
    """
    smem_bytes = 16 * 512 * 4
    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %desc", "ptr addrspace(1) readonly %desc_dot",
        "ptr addrspace(1) readonly %fc", "ptr addrspace(1) readonly %dfc",
        "ptr addrspace(1) readonly %scalars", "ptr addrspace(1) writeonly %grad",
        "i32 %N", "i32 %N_frame",
        "ptr addrspace(1) %theta", "ptr addrspace(1) writeonly %wT",
        "ptr addrspace(1) %adam_m", "ptr addrspace(1) %adam_v",
        "i32 %do_adam", "float %lr", "float %b1", "float %b2", "float %inv_bc1", "float %inv_bc2", "float %eps",
    ], maxntidx=1024)
    tid = ir.tid_x(); bid = ir.ctaid_x(); zero = f32_lit(0.0)
    is_adam = ir.icmp("ne", "%do_adam", "0")
    om_b1 = ir.fsub(f32_lit(1.0), "%b1"); om_b2 = ir.fsub(f32_lit(1.0), "%b2")
    lr_bc1 = ir.fmul("%lr", "%inv_bc1")

    def st_s4(base_i, v4):
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4"); ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}"); t = nt
        sp = ir.tmp("sp4"); ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")
    def emit_adam1(idx64, gv):
        m = ir.fma(om_b1, gv, ir.fmul("%b1", ir.ld_g("%adam_m", idx64)))
        v = ir.fma(om_b2, ir.fmul(gv, gv), ir.fmul("%b2", ir.ld_g("%adam_v", idx64)))
        ir.st_g("%adam_m", idx64, m); ir.st_g("%adam_v", idx64, v)
        th = ir.fsub(ir.ld_g("%theta", idx64), ir.fmul(ir.fmul(lr_bc1, m), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v, "%inv_bc2")), "%eps"))))
        ir.st_g("%theta", idx64, th); return th
    def st_wT_one(fwd_base, trn_base, row_v, col_v, th_v):
        hv = ir.tmp("hv"); ir.emit(f"  {hv} = fptrunc float {th_v} to half")
        fl = ir.ior(ir.ishl(ir.iand(col_v, "3"), "3"), ir.iand(ir.ilshr(row_v, "2"), "7"), "i32")
        floc = ir.iadd(ir.iadd(ir.imul(ir.ilshr(col_v, "2"), "384"), ir.ishl(ir.ilshr(row_v, "5"), "7")),
                       ir.iadd(ir.ishl(fl, "2"), ir.iand(row_v, "3")))
        pf = ir.tmp("pwf"); ir.emit(f"  {pf} = getelementptr half, ptr addrspace(1) %wT, i64 {ir.zext64(ir.iadd(fwd_base, floc))}\n  store half {hv}, ptr addrspace(1) {pf}, align 2")
        tl = ir.ior(ir.ishl(ir.iand(row_v, "3"), "3"), ir.iand(ir.ilshr(col_v, "2"), "7"), "i32")
        tloc = ir.iadd(ir.iadd(ir.imul(ir.ilshr(row_v, "2"), "384"), ir.ishl(ir.ilshr(col_v, "5"), "7")),
                       ir.iadd(ir.ishl(tl, "2"), ir.iand(col_v, "3")))
        pt = ir.tmp("pwt"); ir.emit(f"  {pt} = getelementptr half, ptr addrspace(1) %wT, i64 {ir.zext64(ir.iadd(trn_base, tloc))}\n  store half {hv}, ptr addrspace(1) {pt}, align 2")

    ir.emit(f"  br i1 {ir.icmp('slt', bid, '51')}, label %mat_tile, label %vec_blk\nmat_tile:")
    is_w0 = ir.icmp("slt", bid, "15"); is_w1 = ir.icmp("slt", bid, "33")
    loc = ir.sel(is_w0, bid, ir.sel(is_w1, ir.isub(bid, "15"), ir.isub(bid, "33"), "i32"), "i32")
    tr = ir.tmp("tr"); tc = ir.tmp("tc")
    ir.emit(f"  {tr} = udiv i32 {loc}, 3\n  {tc} = urem i32 {loc}, 3")
    r_base = ir.ishl(tr, "4"); c_base = ir.ishl(tc, "5")
    R_max = ir.sel(is_w0, "70", "96", "i32")
    p_ptr = ir.sel(is_w0, "%desc", "%fc", "ptr addrspace(1)")
    pd_ptr = ir.sel(is_w0, "%desc_dot", "%dfc", "ptr addrspace(1)")
    p_off = ir.sel(is_w0, "0", ir.sel(is_w1, "0", str(3 * 96), "i32"), "i32")
    pd_off = ir.sel(is_w0, "0", ir.sel(is_w1, "0", str(1 * 96), "i32"), "i32")
    q_off = ir.sel(is_w0, str(3 * 96), ir.sel(is_w1, str(5 * 96), str(7 * 96), "i32"), "i32")
    qd_off = ir.sel(is_w0, str(4 * 96), ir.sel(is_w1, str(6 * 96), str(8 * 96), "i32"), "i32")
    g_off = ir.sel(is_w0, str(OFF_W0), ir.sel(is_w1, str(OFF_W1), str(OFF_W2), "i32"), "i32")
    p_stride = ir.sel(is_w0, "72", "864", "i64")

    g = ir.ilshr(tid, "6"); lt = ir.iand(tid, "63")
    wy = ir.ilshr(lt, "3"); wx = ir.iand(lt, "7")
    r_loc = ir.ishl(wy, "1"); c_loc = ir.ishl(wx, "2")
    r_glob = ir.iadd(r_base, r_loc); r_ok = ir.icmp("slt", r_glob, R_max)
    ap_col = ir.zext64(ir.iadd(p_off, r_glob)); ad_col = ir.zext64(ir.iadd(pd_off, r_glob))
    bp_col = ir.zext64(ir.iadd(q_off, ir.iadd(c_base, c_loc))); bd_col = ir.zext64(ir.iadd(qd_off, ir.iadd(c_base, c_loc)))

    ir.emit(f"  br i1 {r_ok}, label %alp_ent, label %alp_z\nalp_ent:")
    ir.emit("  br label %alp\nalp:")
    ii = ir.tmp("ii"); iin = ir.tmp("iin")
    acs = [ir.tmp(f"ac{k}") for k in range(8)]; acsn = [ir.tmp(f"acn{k}") for k in range(8)]
    ir.emit(f"  {ii} = phi i32 [ {g}, %alp_ent ], [ {iin}, %alp_b ]")
    for k in range(8): ir.emit(f"  {acs[k]} = phi float [ {zero}, %alp_ent ], [ {acsn[k]}, %alp_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ii, '%N')}, label %alp_b, label %alp_st\nalp_b:")
    ii64 = ir.sext64(ii); p_rb = ir.imul(ii64, p_stride, "i64"); q_rb = ir.imul(ii64, "864", "i64")
    ap0, ap1 = ir.ld_g2(p_ptr, ir.iadd(p_rb, ap_col, "i64"))
    ad0, ad1 = ir.ld_g2(pd_ptr, ir.iadd(p_rb, ad_col, "i64"))
    bp = ir.ld_g4("%dfc", ir.iadd(q_rb, bp_col, "i64"))
    bd = ir.ld_g4("%dfc", ir.iadd(q_rb, bd_col, "i64"))
    for c_i in range(4):
        t0 = ir.fma(ap0, bp[c_i], acs[c_i])
        ir.emit(f"  {acsn[c_i]} = call float @llvm.fma.f32(float {ad0}, float {bd[c_i]}, float {t0})")
        t1 = ir.fma(ap1, bp[c_i], acs[4 + c_i])
        ir.emit(f"  {acsn[4 + c_i]} = call float @llvm.fma.f32(float {ad1}, float {bd[c_i]}, float {t1})")
    ir.emit(f"  {iin} = add nuw nsw i32 {ii}, 16\n  br label %alp\nalp_z:")
    ir.emit("  br label %alp_st\nalp_st:")
    res = [ir.tmp(f"rs{k}") for k in range(8)]
    for k in range(8): ir.emit(f"  {res[k]} = phi float [ {acs[k]}, %alp ], [ {zero}, %alp_z ]")
    sb0 = ir.iadd(ir.ishl(g, "9"), ir.iadd(ir.ishl(r_loc, "5"), c_loc))
    st_s4(sb0, res[0:4]); st_s4(ir.iadd(sb0, "32"), res[4:8])
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '512')}, label %red_go, label %done\nred_go:")
    ty = ir.ilshr(tid, "5"); tx = ir.iand(tid, "31")
    row = ir.iadd(r_base, ty); col = ir.iadd(c_base, tx)
    fwd_base = ir.sel(is_w0, str(WTH_W0), ir.sel(is_w1, str(WTH_W1), str(WTH_W2), "i32"), "i32")
    trn_base = ir.sel(is_w0, str(WTH_W0T), ir.sel(is_w1, str(WTH_W1T), str(WTH_W2T), "i32"), "i32")
    ir.emit(f"  br i1 {ir.icmp('slt', row, R_max)}, label %st_ok, label %done\nst_ok:")
    vs = [ir.ld_s(tid if gi == 0 else ir.iadd(str(gi * 512), tid)) for gi in range(16)]
    while len(vs) > 1:
        vs = [ir.fadd(vs[i], vs[i + 1]) for i in range(0, len(vs), 2)]
    tot = vs[0]
    idx_g = ir.iadd(ir.zext64(g_off), ir.iadd(ir.imul(ir.zext64(row), "96", "i64"), ir.zext64(col), "i64"), "i64")
    ir.emit(f"  br i1 {is_adam}, label %st_ad, label %st_gr\nst_gr:")
    ir.st_g("%grad", idx_g, tot); ir.emit("  br label %done\nst_ad:")
    th_n = emit_adam1(idx_g, tot)
    st_wT_one(fwd_base, trn_base, row, col, th_n)
    ir.emit("  br label %done")

    ir.emit("vec_blk:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '768')}, label %vb_go, label %v_b3\nvb_go:")
    is_v51 = ir.icmp("eq", bid, "51")
    is_v52 = ir.icmp("eq", bid, "52")
    ir.emit(f"  br i1 {is_v51}, label %vb_01, label %vb_23\nvb_01:")
    is_b1 = ir.icmp("uge", tid, "384")
    tl01 = ir.sel(is_b1, ir.isub(tid, "384"), tid, "i32")
    ch01 = ir.ilshr(tl01, "2"); ns01 = ir.iand(tl01, "3"); ch01_64 = ir.zext64(ch01)
    sl01 = ir.sel(is_b1, str(5 * 96), str(3 * 96), "i32")
    go01 = ir.sel(is_b1, str(OFF_B1), str(OFF_B0), "i32")
    rb01 = ir.iadd(ir.zext64(sl01), ch01_64, "i64")
    ir.emit("  br label %v01_lp\nv01_lp:")
    iv01 = ir.tmp("iv01"); iv01n = ir.tmp("iv01n"); av01 = ir.tmp("av01"); av01n = ir.tmp("av01n")
    ir.emit(f"  {iv01} = phi i32 [ {ns01}, %vb_01 ], [ {iv01n}, %v01_bd ]\n  {av01} = phi float [ {zero}, %vb_01 ], [ {av01n}, %v01_bd ]")
    ir.emit(f"  br i1 {ir.icmp('slt', iv01, '%N')}, label %v01_bd, label %v01_r\nv01_bd:")
    ir.emit(f"  {av01n} = fadd float {av01}, {ir.ld_g('%dfc', ir.iadd(ir.imul(ir.sext64(iv01), '864', 'i64'), rb01, 'i64'))}\n  {iv01n} = add nuw nsw i32 {iv01}, 4\n  br label %v01_lp\nv01_r:")
    vv01 = ir.shfl_sum4(av01)
    ir.emit(f"  br i1 {ir.icmp('eq', ns01, '0')}, label %v01_st, label %done\nv01_st:")
    g01_i = ir.iadd(ir.zext64(go01), ch01_64, "i64")
    ir.emit(f"  br i1 {is_adam}, label %v01_ad, label %v01_gr\nv01_gr:")
    ir.st_g("%grad", g01_i, vv01); ir.emit("  br label %done\nv01_ad:")
    emit_adam1(g01_i, vv01); ir.emit("  br label %done")

    ir.emit("vb_23:")
    ch8 = ir.ilshr(tid, "3"); ns8 = ir.iand(tid, "7"); ch8_64 = ir.zext64(ch8)
    ir.emit(f"  br i1 {is_v52}, label %vb_2, label %vb_3\nvb_2:")
    rb2 = ir.iadd(str(7 * 96), ch8_64, "i64")
    ir.emit("  br label %v2_lp\nv2_lp:")
    iv2 = ir.tmp("iv2"); iv2n = ir.tmp("iv2n"); av2 = ir.tmp("av2"); av2n = ir.tmp("av2n")
    ir.emit(f"  {iv2} = phi i32 [ {ns8}, %vb_2 ], [ {iv2n}, %v2_bd ]\n  {av2} = phi float [ {zero}, %vb_2 ], [ {av2n}, %v2_bd ]")
    ir.emit(f"  br i1 {ir.icmp('slt', iv2, '%N')}, label %v2_bd, label %v23_r\nv2_bd:")
    ir.emit(f"  {av2n} = fadd float {av2}, {ir.ld_g('%dfc', ir.iadd(ir.imul(ir.sext64(iv2), '864', 'i64'), rb2, 'i64'))}\n  {iv2n} = add nuw nsw i32 {iv2}, 8\n  br label %v2_lp\nvb_3:")
    h2_r = ir.iadd(str(6 * 96), ch8_64, "i64"); h2d_r = ir.iadd(str(2 * 96), ch8_64, "i64")
    gE_b1 = ir.ld_g("%scalars", "0")
    ir.emit("  br label %v3_lp\nv3_lp:")
    i3 = ir.tmp("i3"); i3n = ir.tmp("i3n"); a3 = ir.tmp("a3"); a3n = ir.tmp("a3n")
    ir.emit(f"  {i3} = phi i32 [ {ns8}, %vb_3 ], [ {i3n}, %v3_bd ]\n  {a3} = phi float [ {zero}, %vb_3 ], [ {a3n}, %v3_bd ]")
    ir.emit(f"  br i1 {ir.icmp('slt', i3, '%N')}, label %v3_bd, label %v23_r\nv3_bd:")
    i3_864 = ir.imul(ir.sext64(i3), "864", "i64")
    ir.emit(f"  {a3n} = fadd float {ir.fma(gE_b1, ir.ld_g('%fc', ir.iadd(i3_864, h2_r, 'i64')), a3)}, {ir.ld_g('%dfc', ir.iadd(i3_864, h2d_r, 'i64'))}\n  {i3n} = add nuw nsw i32 {i3}, 8\n  br label %v3_lp\nv23_r:")
    vp = ir.tmp("vp"); vgo = ir.tmp("vgo")
    ir.emit(f"  {vp} = phi float [ {av2}, %v2_lp ], [ {a3}, %v3_lp ]\n  {vgo} = phi i32 [ {OFF_B2}, %v2_lp ], [ {OFF_W3}, %v3_lp ]")
    vv = ir.fadd(vp, ir.shfl_xor_f32(vp, 1)); vv = ir.fadd(vv, ir.shfl_xor_f32(vv, 2)); vv = ir.fadd(vv, ir.shfl_xor_f32(vv, 4))
    ir.emit(f"  br i1 {ir.icmp('eq', ns8, '0')}, label %v23_st, label %done\nv23_st:")
    v_gidx = ir.iadd(ir.zext64(vgo), ch8_64, "i64")
    ir.emit(f"  br i1 {is_adam}, label %v23_ad, label %v23_gr\nv23_gr:")
    ir.st_g("%grad", v_gidx, vv); ir.emit("  br label %done\nv23_ad:")
    emit_adam1(v_gidx, vv); ir.emit("  br label %done\nv_b3:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('eq', bid, '53'), ir.icmp('eq', tid, '768'), 'i1')}, label %vb3_st, label %done\nvb3_st:")
    b3_val = ir.ld_g("%scalars", "11")
    ir.emit(f"  br i1 {is_adam}, label %vb3_ad, label %vb3_gr\nvb3_gr:")
    ir.st_g("%grad", str(OFF_B3), b3_val); ir.emit("  br label %done\nvb3_ad:")
    emit_adam1(str(OFF_B3), b3_val); ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), 1024, smem_bytes


def emit_tr_k57_sp16_56(fn_name: str = "tr_k57_sp16_56") -> Tuple[str, int, int]:
    """Single-stream 56-block (= exact 56-SM fill!) x 1024t fused `k7_p20` (bid 0..1) + `k5c_sp16_54` (bid 2..55)!
    Eliminates `stream_fit`, cross-stream events, and `k6_3st` contention; hides 100% of Fitting MLP grad+Adam behind `k7_p20`!
    """
    k7_ir, _, k7_sm = emit_tr_k7_p20("tr_k7_tmp")
    k5_ir, _, k5_sm = emit_tr_k5c_sp16_54("tr_k5_tmp")
    smem_bytes = max(k7_sm, k5_sm)
    d7, b7 = _extract_body_and_decls(k7_ir, "tr_k7_tmp", "k7", "%bid")
    d5, b5 = _extract_body_and_decls(k5_ir, "tr_k5_tmp", "k5", "%k5_bid")
    all_decls = sorted(d7 | d5 | {"declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1"})
    args = [
        "ptr addrspace(1) %theta", "ptr addrspace(1) %pf",
        "ptr addrspace(1) %rad_acc", "ptr addrspace(1) %ro_acc",
        "ptr addrspace(1) readonly %desc", "ptr addrspace(1) readonly %desc_dot",
        "ptr addrspace(1) readonly %fc", "ptr addrspace(1) readonly %dfc",
        "ptr addrspace(1) readonly %scalars",
        "ptr addrspace(1) %grad", "ptr addrspace(1) writeonly %wT",
        "ptr addrspace(1) %adam_m", "ptr addrspace(1) %adam_v",
        "i32 %N", "i32 %N_frame", "i32 %K", "i32 %n_stripes",
        "i32 %do_adam", "float %lr", "float %b1", "float %b2", "float %inv_bc1", "float %inv_bc2", "float %eps",
    ]
    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(args)}) local_unnamed_addr #0 {{",
        "entry:", "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %is_k7 = icmp slt i32 %bid, 2", "  br i1 %is_k7, label %k7_entry, label %k5_go",
        "k5_go:", "  %k5_bid = sub nsw i32 %bid, 2", "  br label %k5_entry",
        *b7, "  ret void", *b5, "  ret void", "}", "",
        "attributes #0 = { nofree nounwind }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    return "\n".join(lines) + "\n", 1024, smem_bytes
