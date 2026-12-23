#!/usr/bin/env python3
"""Stage-1 v8 Self-Contained MTGPU LLVM-IR Kernels (MTT S5000 `mp_31`, 100% 0B Spill, 50-step e <= 6e-5).

All kernels are 100% offline CPU-compiled with ZERO runtime/scratch dependencies:
  1. `emit_tr_k2a_warp32_v8`: 1-warp (32t) per half-edge radial forward kernel (`he_per_blk=12`, `bx=384`,
     `4,928 B` SMEM, ONLY 1 `syncthreads` total, register-shuffle SwiGLU + 3x-parallel 24->8 matmul;
     routed for `N <= 16` -> A08 `-1.16 us`).
  2. `emit_tr_m2k4m4_n1_v8` & `emit_tr_m2k4m4_coop_v8`: strips 616 dead global stores (`%moments[40]` and
     `%fc` slots 1,2,4,5,7,8 `[576]`) already relocated in SMEM inside fused `m2->k4->m4` (`A08 -0.50 us`).
  3. `emit_tr_k6_2st_768_v8`: 2-barrier 768t wide-`H` (`H=24`, `60r / 0B spill`) edge backward kernel with
     loop-free 256t `pf3` stage (puts `A01_N72` into 1 wave -> `-1.15 us`).
  4. `emit_tr_k57_v8`: 56-block 1024t (`65r / 0B spill`) fused `k7_v8_par`/`k7_v8_k2` + `k5c_sp_bst4`
     (`adam_only` const-folded training path; 4-way parallel `shfl_sum4` `rad_acc`/`ro_acc` reduction+zeroing;
     dedicated `K <= 2` 768t 1-float/thr `w1` Adam -> `-1.10..-1.86 us` across A01/A08/G06!).
"""
from __future__ import annotations

import re
from typing import Tuple

from mtgpu_ir import MTGPU_DATALAYOUT, MtgpuIR, f32_lit
from emit_readout_mubin import S3
from emit_train_part1 import (
    HEC_DG, HEC_DRBF, HEC_G, HEC_RBF,
    OFF_PF_W0, OFF_PF_W1, OFF_TE, OFF_WA1,
    PF_OFF_A, PF_OFF_B, PF_OFF_SC, PF_OFF_SH, PF_OFF_SW, PF_OFF_T0, PF_OFF_T1,
)
from emit_train_v5 import _extract_body_and_decls
from emit_train_v7 import (
    _emit_k5c_sp_bst4,
    emit_tr_m2k4m4_coop_v7,
    emit_tr_m2k4m4_n1_v7,
)


def emit_tr_k2a_warp32_v8(
    fn_name: str = "tr_k2a_warp32_12p",
    he_per_blk: int = 12,
    use_smem_const: bool = True,
) -> Tuple[str, int, int]:
    """1-warp (32t) per half-edge `k2a` with ZERO per-edge SMEM and ONLY 1 `syncthreads` total (`73r / 0B spill`)."""
    bx = he_per_blk * 32
    smem_bytes = (1232 * 4) if use_smem_const else 0
    ir = MtgpuIR(fn_name)
    if use_smem_const:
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

    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero = f32_lit(0.0)
    hl = ir.ilshr(tid, "5")
    lane = ir.iand(tid, "31")
    ch = ir.sel(ir.icmp("ult", lane, "24"), lane, "0", "i32")
    ch64 = ir.zext64(ch)

    def _st_s4(base_i: str, v4: list[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = ir.tmp("sp4")
        ir.emit(
            f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n"
            f"  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16"
        )

    def st_gh8(idx64: str, vals6: tuple[str, ...]) -> None:
        vf = "undef"
        for k in range(8):
            fv = vals6[k] if k < 6 else zero
            nt = ir.tmp("v8f")
            ir.emit(f"  {nt} = insertelement <8 x float> {vf}, float {fv}, i32 {k}")
            vf = nt
        vh = ir.tmp("v8h")
        p = ir.tmp("hp8")
        ir.emit(f"  {vh} = fptrunc <8 x float> {vf} to <8 x half>")
        ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}")
        ir.emit(f"  store <8 x half> {vh}, ptr addrspace(1) {p}, align 16")

    # Stage 0: preload theta[0..975] + pf[0..255] into SMEM[0..1231]
    if use_smem_const:
        if bx >= 320:
            ir.emit(f"  br i1 {ir.icmp('ult', tid, '244')}, label %lt_th, label %lt_pf_chk\nlt_th:")
            t4_0 = ir.ishl(tid, "2")
            _st_s4(t4_0, ir.ld_g4("%theta", ir.zext64(t4_0)))
            ir.emit("  br label %lt_s\nlt_pf_chk:")
            ir.emit(
                f"  br i1 {ir.iand(ir.icmp('uge', tid, '256'), ir.icmp('ult', tid, '320'), 'i1')}, "
                "label %lt_pf, label %lt_s\nlt_pf:"
            )
            t4_p = ir.ishl(ir.isub(tid, "256"), "2")
            _st_s4(ir.iadd("976", t4_p), ir.ld_g4("%pf", ir.zext64(t4_p)))
            ir.emit("  br label %lt_s")
        else:
            ir.emit("  br label %l0_lp\nl0_lp:")
            li = ir.tmp("li")
            lin = ir.tmp("lin")
            ir.emit(f"  {li} = phi i32 [ {tid}, %entry ], [ {lin}, %l0_nx ]")
            ir.emit(f"  br i1 {ir.icmp('ult', li, '308')}, label %l0_b, label %lt_s\nl0_b:")
            ir.emit(f"  br i1 {ir.icmp('ult', li, '244')}, label %l0_th, label %l0_pf\nl0_th:")
            t4 = ir.ishl(li, "2")
            _st_s4(t4, ir.ld_g4("%theta", ir.zext64(t4)))
            ir.emit("  br label %l0_nx\nl0_pf:")
            p4 = ir.ishl(ir.isub(li, "244"), "2")
            _st_s4(ir.iadd("976", p4), ir.ld_g4("%pf", ir.zext64(p4)))
            ir.emit("  br label %l0_nx\nl0_nx:")
            ir.emit(f"  {lin} = add nuw nsw i32 {li}, {bx}\n  br label %l0_lp")
        ir.emit("lt_s:")
        ir.syncthreads()

    def ld_th(idx_i32: str) -> str:
        return ir.ld_s(idx_i32) if use_smem_const else ir.ld_g("%theta", ir.zext64(idx_i32))

    def ld_pf(off_i32: str) -> str:
        return ir.ld_s(ir.iadd("976", off_i32)) if use_smem_const else ir.ld_g("%pf", ir.zext64(off_i32))

    # Warp-uniform half-edge check (1 warp = 1 half-edge -> ZERO divergence across shfls, NO subsequent syncthreads!)
    h = ir.iadd(ir.imul(bid, str(he_per_blk)), hl)
    ir.emit(f"  br i1 {ir.icmp('slt', h, '%E_half')}, label %w_go, label %done\nw_go:")
    h64 = ir.sext64(h)
    hec_row = ir.imul(h64, "48", "i64")
    hech_row = ir.imul(h64, "192", "i64")

    # Stage 1: Bessel in lanes 0..15 (converges all 32 lanes before shfl!)
    is_l16 = ir.icmp("ult", lane, "16")
    ir.emit(f"  br i1 {is_l16}, label %s1, label %s1_m\ns1:")
    rv = ir.ld_g("%he_r", h64)
    fk = ld_th(lane)
    rf = ir.fmul(rv, fk)
    sf, cf = ir.sincos_ieee(rf)
    is_z = ir.fcmp("oeq", rf, zero)
    safe_rf = ir.sel(is_z, f32_lit(1.0), rf)
    inv_srf = ir.frcp(safe_rf)
    sinc = ir.sel(is_z, f32_lit(1.0), ir.fmul(sf, inv_srf))
    dsinc = ir.sel(is_z, zero, ir.fmul(ir.fsub(ir.fmul(rf, cf), sf), ir.fmul(inv_srf, inv_srf)))
    rb_c = ir.fmul(fk, sinc)
    drb_c = ir.fmul(ir.fmul(fk, fk), dsinc)
    ir.st_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_RBF), ir.zext64(lane), "i64"), "i64"), rb_c)
    ir.st_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DRBF), ir.zext64(lane), "i64"), "i64"), drb_c)
    ir.emit("  br label %s1_m\ns1_m:")
    rb_v = ir.tmp("rbv")
    drb_v = ir.tmp("drbv")
    ir.emit(f"  {rb_v} = phi float [ {rb_c}, %s1 ], [ {zero}, %w_go ]")
    ir.emit(f"  {drb_v} = phi float [ {drb_c}, %s1 ], [ {zero}, %w_go ]")

    # Stage 2: SwiGLU in all 32 lanes via register shfl_idx
    ra, rb_a, rda, rdb = zero, zero, zero, zero
    for k in range(16):
        rbk = ir.shfl_idx_f32(rb_v, str(k))
        drbk = ir.shfl_idx_f32(drb_v, str(k))
        wb_row = ir.iadd(str(16 + k * 48), ch)
        wa = ld_th(wb_row)
        wbv = ld_th(ir.iadd(wb_row, "24"))
        ra = ir.fma(rbk, wa, ra)
        rb_a = ir.fma(rbk, wbv, rb_a)
        rda = ir.fma(drbk, wa, rda)
        rdb = ir.fma(drbk, wbv, rdb)
    sa, dsa, ddsa = ir.silu_d_dd(ra)
    ca1 = ir.fmul(dsa, rb_a)
    cb2 = ir.fmul(dsa, rda)
    sw = ir.fmul(sa, rb_a)
    dsw = ir.fma(ca1, rda, ir.fmul(sa, rdb))
    ca2 = ir.fma(ir.fmul(ddsa, rda), rb_a, ir.fmul(dsa, rdb))
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '24')}, label %s2_st, label %s3_go\ns2_st:")
    st_gh8(ir.iadd(hech_row, ir.ishl(ch64, "3", "i64"), "i64"), (sw, dsw, ca1, ca2, sa, cb2))
    ir.emit("  br label %s3_go\ns3_go:")

    # Stage 3: 3x-parallel 24->8 matmul in registers via shfl_idx (ZERO SMEM, ZERO barrier!)
    g3 = ir.ilshr(ch, "3")
    o3 = ir.iand(ch, "7")
    c0 = ir.ishl(g3, "3")
    gv0 = zero
    dgv0 = zero
    for u in range(8):
        ck = c0 if u == 0 else ir.iadd(c0, str(u))
        swv = ir.shfl_idx_f32(sw, ck)
        dswv = ir.shfl_idx_f32(dsw, ck)
        wo = ld_th(ir.iadd("784", ir.iadd(ir.ishl(ck, "3"), o3)))
        gv0 = ir.fma(swv, wo, gv0)
        dgv0 = ir.fma(dswv, wo, dgv0)
    gv1 = ir.shfl_idx_f32(gv0, ir.iadd(o3, "8"))
    gv2 = ir.shfl_idx_f32(gv0, ir.iadd(o3, "16"))
    dgv1 = ir.shfl_idx_f32(dgv0, ir.iadd(o3, "8"))
    dgv2 = ir.shfl_idx_f32(dgv0, ir.iadd(o3, "16"))
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %s3_wb, label %done\ns3_wb:")
    gv = ir.fadd(ir.fadd(gv0, gv1), gv2)
    dgv = ir.fadd(ir.fadd(dgv0, dgv1), dgv2)
    ir.st_g("%hec", ir.iadd(hec_row, ch64, "i64"), gv)
    ir.st_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DG), ch64, "i64"), "i64"), dgv)
    chiv = ir.ld_g("%he_chi", h64)
    dchiv = ir.ld_g("%he_dchi", h64)
    e0_row = ir.ishl(ir.sext64(ir.ld_g("%he_e0", h64, "i32", 4)), "4", "i64")
    p0_8 = ir.ishl(ir.ld_g("%he_p0", h64, "i32", 4), "3")
    sc0 = ld_pf(ir.iadd(p0_8, ch))
    sh0 = ld_pf(ir.iadd(ir.iadd(p0_8, "128"), ch))
    raw0 = ir.fma(gv, sc0, sh0)
    ir.st_g("%ephi", ir.iadd(e0_row, ch64, "i64"), ir.fmul(raw0, chiv))
    ir.st_g(
        "%ephi",
        ir.iadd(e0_row, ir.iadd("8", ch64, "i64"), "i64"),
        ir.fma(ir.fmul(dgv, sc0), chiv, ir.fmul(raw0, dchiv)),
    )
    e1_i = ir.ld_g("%he_e1", h64, "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('sge', e1_i, '0')}, label %s3_e1, label %done\ns3_e1:")
    e1_row = ir.ishl(ir.sext64(e1_i), "4", "i64")
    p1_8 = ir.ishl(ir.ld_g("%he_p1", h64, "i32", 4), "3")
    sc1 = ld_pf(ir.iadd(p1_8, ch))
    sh1 = ld_pf(ir.iadd(ir.iadd(p1_8, "128"), ch))
    raw1 = ir.fma(gv, sc1, sh1)
    ir.st_g("%ephi", ir.iadd(e1_row, ch64, "i64"), ir.fmul(raw1, chiv))
    ir.st_g(
        "%ephi",
        ir.iadd(e1_row, ir.iadd("8", ch64, "i64"), "i64"),
        ir.fma(ir.fmul(dgv, sc1), chiv, ir.fmul(raw1, dchiv)),
    )
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), bx, smem_bytes


def _strip_dead_m2_stores(ir_txt: str) -> str:
    """Remove 616 dead global stores per atom (`%moments[40]` + `%fc` slots 1,2,4,5,7,8 `[576]`)
    that are already relocated in SMEM for fused `m4` and never read by `k5c`/`k6`/`k7`."""
    ir_txt, n_mom = re.subn(
        r"  %\S+ = getelementptr float, ptr addrspace\(1\) %moments, i64 %\S+\n"
        r"  store float %\S+, ptr addrspace\(1\) %\S+, align 4\n",
        "",
        ir_txt,
    )
    assert n_mom >= 1, f"expected %moments global store in fused m2, got {n_mom}"
    for blk in ("m2_l0_a", "m2_l1_a", "m2_l2_a"):
        ib = ir_txt.index(f"{blk}:\n")
        ie = ir_txt.index("  br label %", ib)
        seg = ir_txt[ib:ie]
        ms = list(re.finditer(
            r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %fc, i64 %\S+\n"
            r"  store float %\S+, ptr addrspace\(1\) \1, align 4\n",
            seg,
        ))
        assert len(ms) == 3, f"{blk}: expected 3 %fc stores, got {len(ms)}"
        ir_txt = ir_txt[:ib] + seg[:ms[1].start()] + seg[ms[1].end():ms[2].start()] + seg[ms[2].end():] + ir_txt[ie:]
    return ir_txt


def emit_tr_m2k4m4_n1_v8(fn_name: str = "tr_m2k4m4_n1_v8") -> Tuple[str, int, int]:
    """Single-CTA `N == 1` fused `m2->k4->m4` (`bst4.src012` + 616 dead global stores stripped, `92r / 0B spill`)."""
    ir_txt, bx, sm = emit_tr_m2k4m4_n1_v7(fn_name)
    return _strip_dead_m2_stores(ir_txt), bx, sm


def emit_tr_m2k4m4_coop_v8(fn_name: str = "tr_m2k4m4_coop_v8") -> Tuple[str, int, int]:
    """Zero-`membar.gl` L2-atomic cooperative `m2->k4->m4` for `2 <= N <= 16` (`bst4.src012` + dead stores stripped, `88r / 0B spill`)."""
    ir_txt, bx, sm = emit_tr_m2k4m4_coop_v7(fn_name)
    return _strip_dead_m2_stores(ir_txt), bx, sm


def emit_tr_k6_2st_768_v8(fn_name: str = "tr_k6_2st_768_24", H: int = 24, unroll_h: int = 4) -> Tuple[str, int, int]:
    """2-Barrier 768t (`24` warps) wide-`H` `k6_2st` (`H=24`, `60r / 0B spill`, `26,368 B` SMEM).
    Puts `A01_N72` (`Eh~2547`, 107 blks <= 112 blks/wave) into a SINGLE wave with loop-free 256t `pf3`!
    """
    bx = 768
    assert H * 24 <= bx and H * 16 <= 512 and H % unroll_h == 0
    s1_t = H * 16
    s2_t = H * 24
    smem_bytes = (1120 + H * 228) * 4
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
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero = f32_lit(0.0)
    Eh64 = ir.sext64("%E_half")
    bH = ir.imul(bid, str(H))
    st_mask = ir.isub("%n_stripes", "1")
    st_off = ir.imul(ir.zext64(ir.iand(bid, st_mask)), "1232", "i64")

    def st_s_i32(i: str, v: str) -> None:
        p = ir.tmp("si32p")
        ir.emit(
            f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n"
            f"  store i32 {v}, ptr addrspace(3) {p}, align 4"
        )

    def ld_s_i32(i: str) -> str:
        p = ir.tmp("li32p")
        v = ir.tmp("li32v")
        ir.emit(
            f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n"
            f"  {v} = load i32, ptr addrspace(3) {p}, align 4"
        )
        return v

    def _st_s4(base_i: str, v4: list[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = ir.tmp("sp4")
        ir.emit(
            f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n"
            f"  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16"
        )

    def ld_gh8(idx64: str) -> list[str]:
        p = ir.tmp("hp8")
        vh = ir.tmp("v8h")
        vf = ir.tmp("v8f")
        ir.emit(
            f"  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}\n"
            f"  {vh} = load <8 x half>, ptr addrspace(1) {p}, align 16\n"
            f"  {vf} = fpext <8 x half> {vh} to <8 x float>"
        )
        out = []
        for k in range(6):
            e = ir.tmp("h8e")
            ir.emit(f"  {e} = extractelement <8 x float> {vf}, i32 {k}")
            out.append(e)
        return out

    def atomic_fadd_rad(idx64: str, val: str) -> None:
        p = ir.tmp("rp")
        old = ir.tmp("ro")
        ir.emit(
            f"  {p} = getelementptr float, ptr addrspace(1) %rad_acc, i64 {ir.iadd(st_off, idx64, 'i64')}\n"
            f"  {old} = atomicrmw fadd ptr addrspace(1) {p}, float {val} monotonic, align 4"
        )

    # Stage 1: tid 0..H*16-1 half-edges || tid 512..755 preload theta[0..975] + inv_f[0..15]
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(s1_t))}, label %s1_enter, label %s1_ld_chk\ns1_enter:")
    hl = ir.ilshr(tid, "4")
    lane = ir.iand(tid, "15")
    is_s1 = ir.icmp("uge", lane, "8")
    o = ir.iand(lane, "7")
    o64 = ir.zext64(o)
    hb = ir.iadd("1120", ir.imul(hl, "228"))
    h = ir.iadd(bH, hl)
    ir.emit(f"  br i1 {ir.icmp('slt', h, '%E_half')}, label %s1_valid, label %s1_z\ns1_valid:")
    h64 = ir.sext64(h)
    hec_row = ir.imul(h64, "48", "i64")
    ir.st_s(ir.iadd(hb, ir.iadd("16", lane)), ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_RBF), ir.zext64(lane), "i64"), "i64")))
    ir.st_s(ir.iadd(hb, ir.iadd("32", lane)), ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DRBF), ir.zext64(lane), "i64"), "i64")))
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %s1_r, label %s1_rc\ns1_r:")
    ir.st_s(ir.iadd(hb, "194"), ir.ld_g("%he_r", h64))
    ir.emit("  br label %s1_rc\ns1_rc:")
    e1_i = ir.ld_g("%he_e1", h64, "i32", 4)
    ir.emit(f"  br i1 {ir.iand(is_s1, ir.icmp('slt', e1_i, '0'), 'i1')}, label %s1_sz, label %s1_go\ns1_go:")
    s0_64 = ir.sext64(ir.ld_g("%he_src", h64, "i32", 4))
    d0_64 = ir.sext64(ir.ld_g("%he_dst", h64, "i32", 4))
    s3_0 = ir.imul(s0_64, "3", "i64")
    d3_0 = ir.imul(d0_64, "3", "i64")
    dvx = ir.fsub(ir.ld_g("%v", s3_0), ir.ld_g("%v", d3_0))
    dvy = ir.fsub(ir.ld_g("%v", ir.iadd(s3_0, "1", "i64")), ir.ld_g("%v", ir.iadd(d3_0, "1", "i64")))
    dvz = ir.fsub(ir.ld_g("%v", ir.iadd(s3_0, "2", "i64")), ir.ld_g("%v", ir.iadd(d3_0, "2", "i64")))
    inv_r = ir.ld_g("%he_inv_r", h64)
    ux0 = ir.ld_g("%he_u", h64)
    uy0 = ir.ld_g("%he_u", ir.iadd(Eh64, h64, "i64"))
    uz0 = ir.ld_g("%he_u", ir.iadd(ir.imul("2", Eh64, "i64"), h64, "i64"))
    r_dot = ir.dot3(ux0, uy0, uz0, dvx, dvy, dvz)
    chi = ir.ld_g("%he_chi", h64)
    chi_dot = ir.fmul(ir.ld_g("%he_dchi", h64), r_dot)
    du40 = ir.imul(ir.sel(is_s1, s0_64, d0_64, "i64"), "40", "i64")
    bphi0 = ir.ld_g("%bm", ir.iadd(du40, o64, "i64"))
    bphid0 = ir.ld_g("%bmd", ir.iadd(du40, o64, "i64"))
    ir.emit(f"  br i1 {ir.icmp('ult', o, '4')}, label %s1_ang, label %s1_m\ns1_ang:")
    udx0 = ir.fmul(ir.fma(ir.fneg(r_dot), ux0, dvx), inv_r)
    udy0 = ir.fmul(ir.fma(ir.fneg(r_dot), uy0, dvy), inv_r)
    udz0 = ir.fmul(ir.fma(ir.fneg(r_dot), uz0, dvz), inv_r)
    sgn = ir.sel(is_s1, f32_lit(-1.0), f32_lit(1.0))
    Ae = zero
    Be = zero

    def _acc_ang(ch_base: int, bv: str, bdv: str, cur_a: str, cur_b: str) -> Tuple[str, str]:
        ci_off = ir.iadd(du40, ir.zext64(ir.iadd(str(ch_base), o)), "i64")
        bmv = ir.ld_g("%bm", ci_off)
        bmdv = ir.ld_g("%bmd", ci_off)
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
    bphi_a = ir.fma(chi_dot, Be, ir.fma(chi, Ae, bphi0))
    bphid_a = ir.fma(chi, Be, bphid0)
    ir.emit("  br label %s1_m\ns1_m:")
    bphi = ir.tmp("bp")
    bphid = ir.tmp("bpd")
    ir.emit(
        f"  {bphi} = phi float [ {bphi0}, %s1_go ], [ {bphi_a}, %s1_ang ]\n"
        f"  {bphid} = phi float [ {bphid0}, %s1_go ], [ {bphid_a}, %s1_ang ]"
    )
    cpr = ir.fma(bphid, chi_dot, ir.fmul(bphi, chi))
    cdu = ir.fmul(bphid, ir.fmul(chi, r_dot))
    p_use = ir.sel(is_s1, ir.ld_g("%he_p1", h64, "i32", 4), ir.ld_g("%he_p0", h64, "i32", 4), "i32")
    sc = ir.ld_g("%pf", ir.zext64(ir.iadd(ir.ishl(p_use, "3"), o)))
    bg_g = ir.fmul(cpr, sc)
    bdg_g = ir.fmul(cdu, sc)
    gv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_G), o64, "i64"), "i64"))
    dgv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DG), o64, "i64"), "i64"))
    pf_off = ir.iadd(hb, ir.iadd(ir.sel(is_s1, "212", "196", "i32"), o))
    ir.st_s(pf_off, ir.fma(cpr, gv, ir.fmul(cdu, dgv)))
    ir.st_s(ir.iadd(pf_off, "8"), cpr)
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_stp, label %s1_shfl\ns1_stp:")
    st_s_i32(ir.iadd(hb, ir.sel(is_s1, "193", "192", "i32")), p_use)
    ir.emit("  br label %s1_shfl\ns1_sz:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_szp, label %s1_shfl\ns1_szp:")
    st_s_i32(ir.iadd(hb, "193"), "-1")
    ir.emit("  br label %s1_shfl\ns1_z:")
    ir.st_s(ir.iadd(hb, ir.iadd("16", lane)), zero)
    ir.st_s(ir.iadd(hb, ir.iadd("32", lane)), zero)
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %s1_zst, label %s1_zp_c\ns1_zst:")
    ir.st_s(ir.iadd(hb, "194"), zero)
    ir.emit("  br label %s1_zp_c\ns1_zp_c:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_zp, label %s1_shfl\ns1_zp:")
    st_s_i32(ir.iadd(hb, ir.sel(is_s1, "193", "192", "i32")), "-1")
    ir.emit("  br label %s1_shfl\ns1_shfl:")
    bg_v = ir.tmp("bgv")
    bdg_v = ir.tmp("bdgv")
    ir.emit(f"  {bg_v} = phi float [ {bg_g}, %s1_m ], [ {bg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ], [ {zero}, %s1_zp_c ], [ {zero}, %s1_zp ]")
    ir.emit(f"  {bdg_v} = phi float [ {bdg_g}, %s1_m ], [ {bdg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ], [ {zero}, %s1_zp_c ], [ {zero}, %s1_zp ]")
    bg_s = ir.fadd(bg_v, ir.shfl_xor_f32(bg_v, 8))
    bdg_s = ir.fadd(bdg_v, ir.shfl_xor_f32(bdg_v, 8))
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %s1_stbg, label %s1_sync\ns1_stbg:")
    ir.st_s(ir.iadd(hb, lane), bg_s)
    ir.st_s(ir.iadd(hb, ir.iadd("8", lane)), bdg_s)
    ir.emit("  br label %s1_sync")

    ir.emit("s1_ld_chk:")
    ir.emit(f"  br i1 {ir.icmp('uge', tid, '512')}, label %s1_ld, label %s1_sync\ns1_ld:")
    lt = ir.isub(tid, "512")
    ir.emit(f"  br i1 {ir.icmp('ult', lt, '244')}, label %ld_th, label %s1_sync\nld_th:")
    t4 = ir.ishl(lt, "2")
    v4 = ir.ld_g4("%theta", ir.zext64(t4))
    _st_s4(t4, v4)
    ir.emit(f"  br i1 {ir.icmp('ult', lt, '4')}, label %ld_invf, label %s1_sync\nld_invf:")
    inv4 = [ir.frcp(ir.sel(ir.fcmp("oeq", v4[k], zero), f32_lit(1.0), v4[k])) for k in range(4)]
    _st_s4(ir.iadd("1104", t4), inv4)
    ir.emit("  br label %s1_sync\ns1_sync:")
    ir.syncthreads()

    # Stage 2: H*24 threads (576t for H=24)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(s2_t))}, label %s2_enter, label %s2_e\ns2_enter:")
    hl2 = ir.ilshr(ir.imul(ir.ilshr(tid, "3"), "43691"), "17")
    ch2 = ir.isub(tid, ir.imul(hl2, "24"))
    ch2_64 = ir.zext64(ch2)
    hb2 = ir.iadd("1120", ir.imul(hl2, "228"))
    h2 = ir.iadd(bH, hl2)
    ir.emit(f"  br i1 {ir.icmp('slt', h2, '%E_half')}, label %s2_go, label %s2_z\ns2_go:")
    hech_row2 = ir.imul(ir.sext64(h2), "192", "i64")
    bsw = zero
    bdsw = zero
    w1_b = ir.iadd("784", ir.ishl(ch2, "3"))
    for oi in range(8):
        wo = ir.ld_s(w1_b if oi == 0 else ir.iadd(w1_b, str(oi)))
        bsw = ir.fma(ir.ld_s(hb2 if oi == 0 else ir.iadd(hb2, str(oi))), wo, bsw)
        bdsw = ir.fma(ir.ld_s(ir.iadd(hb2, str(8 + oi))), wo, bdsw)
    sw2, dsw2, ca1, ca2, cb1, cb2 = ld_gh8(ir.iadd(hech_row2, ir.ishl(ch2_64, "3", "i64"), "i64"))
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "144")), sw2)
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "168")), dsw2)
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "48")), ir.fma(bdsw, ca2, ir.fmul(bsw, ca1)))
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "96")), ir.fmul(bdsw, ca1))
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "72")), ir.fma(bdsw, cb2, ir.fmul(bsw, cb1)))
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "120")), ir.fmul(bdsw, cb1))
    ir.emit("  br label %s2_e\ns2_z:")
    for off_z in ("48", "72", "96", "120", "144", "168"):
        ir.st_s(ir.iadd(hb2, ir.iadd(ch2, off_z)), zero)
    ir.emit("  br label %s2_e\ns2_e:")
    ir.syncthreads()

    # Stage 3: tid 0..255 (w0+df) || tid 256..447 (w1) || tid 448..703 (loop-free 256t pf3)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %w0_ent, label %s3_hi\nw0_ent:")
    w0_r = ir.ilshr(tid, "4")
    w0_c = ir.iand(tid, "15")
    fv_k = ir.ld_s(w0_r)
    inv_fv_k = ir.ld_s(ir.iadd(w0_r, "1104"))
    w0_row = ir.iadd("16", ir.iadd(ir.imul(w0_r, "48"), w0_c))
    w0_s0 = ir.ld_s(w0_row)
    w0_s1 = ir.ld_s(ir.iadd(w0_row, "16"))
    w0_s2 = ir.ld_s(ir.iadd(w0_row, "32"))
    ir.emit("  br label %w0_lp\nw0_lp:")
    wh = ir.tmp("wh")
    whn = ir.tmp("whn")
    w0p = [ir.tmp(f"w0p{j}") for j in range(3)]
    w0n = [ir.tmp(f"w0n{j}") for j in range(3)]
    dfp = ir.tmp("dfp")
    dfn = ir.tmp("dfn")
    ir.emit(f"  {wh} = phi i32 [ 0, %w0_ent ], [ {whn}, %w0_b ]")
    for j in range(3):
        ir.emit(f"  {w0p[j]} = phi float [ {zero}, %w0_ent ], [ {w0n[j]}, %w0_b ]")
    ir.emit(f"  {dfp} = phi float [ {zero}, %w0_ent ], [ {dfn}, %w0_b ]")
    ir.emit(f"  br i1 {ir.icmp('ult', wh, str(H))}, label %w0_b, label %w0_e\nw0_b:")
    w0c = list(w0p)
    dfc = dfp
    hbu_w0 = ir.iadd("1120", ir.imul(wh, "228"))
    for u in range(unroll_h):
        hbu = hbu_w0 if u == 0 else ir.iadd(hbu_w0, str(u * 228))
        rb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("16", w0_r)))
        drb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("32", w0_r)))
        rv_h = ir.ld_s(ir.iadd(hbu, "194"))
        v_b = ir.iadd(hbu, ir.iadd("48", w0_c))
        vd_b = ir.iadd(hbu, ir.iadd("96", w0_c))
        vs = [ir.ld_s(v_b), ir.ld_s(ir.iadd(v_b, "16")), ir.ld_s(ir.iadd(v_b, "32"))]
        vds = [ir.ld_s(vd_b), ir.ld_s(ir.iadd(vd_b, "16")), ir.ld_s(ir.iadd(vd_b, "32"))]
        for j in range(3):
            w0c[j] = ir.fma(drb_h, vds[j], ir.fma(rb_h, vs[j], w0c[j]))
        sv = ir.dot3(w0_s0, w0_s1, w0_s2, vs[0], vs[1], vs[2])
        svd = ir.dot3(w0_s0, w0_s1, w0_s2, vds[0], vds[1], vds[2])
        alpha = ir.fmul(ir.fma(rv_h, drb_h, rb_h), inv_fv_k)
        beta = ir.fmul(fv_k, ir.fmul(rv_h, rb_h))
        dfc = ir.fma(ir.fneg(beta), svd, ir.fma(alpha, sv, dfc))
    for j in range(3):
        ir.emit(f"  {w0n[j]} = fadd float {w0c[j]}, {zero}")
    ir.emit(f"  {dfn} = fadd float {dfc}, {zero}\n  {whn} = add nuw nsw i32 {wh}, {unroll_h}\n  br label %w0_lp\nw0_e:")
    w0_goff = ir.iadd("16", ir.iadd(ir.imul(ir.zext64(w0_r), "48", "i64"), ir.zext64(w0_c), "i64"), "i64")
    for j in range(3):
        atomic_fadd_rad(w0_goff if j == 0 else ir.iadd(w0_goff, str(j * 16), "i64"), w0p[j])
    dfs = ir.fadd(dfp, ir.shfl_xor_f32(dfp, 1))
    dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 2))
    dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 4))
    dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 8))
    ir.emit(f"  br i1 {ir.icmp('eq', w0_c, '0')}, label %df_st, label %done\ndf_st:")
    atomic_fadd_rad(ir.zext64(w0_r), dfs)
    ir.emit("  br label %done")

    ir.emit("s3_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '448')}, label %w1_ent, label %pf3_ent\nw1_ent:")
    t_w1 = ir.isub(tid, "256")
    r1 = ir.ilshr(t_w1, "3")
    o1 = ir.iand(t_w1, "7")
    ir.emit("  br label %w1_lp\nw1_lp:")
    wh1 = ir.tmp("wh1")
    wh1n = ir.tmp("wh1n")
    w1p = ir.tmp("w1p")
    w1n = ir.tmp("w1n")
    ir.emit(
        f"  {wh1} = phi i32 [ 0, %w1_ent ], [ {wh1n}, %w1_b ]\n"
        f"  {w1p} = phi float [ {zero}, %w1_ent ], [ {w1n}, %w1_b ]"
    )
    ir.emit(f"  br i1 {ir.icmp('ult', wh1, str(H))}, label %w1_b, label %w1_e\nw1_b:")
    w1c = w1p
    hbu_w1 = ir.iadd("1120", ir.imul(wh1, "228"))
    for u in range(unroll_h):
        hbu1 = hbu_w1 if u == 0 else ir.iadd(hbu_w1, str(u * 228))
        w1c = ir.fma(
            ir.ld_s(ir.iadd(hbu1, ir.iadd("168", r1))),
            ir.ld_s(ir.iadd(hbu1, ir.iadd("8", o1))),
            ir.fma(ir.ld_s(ir.iadd(hbu1, ir.iadd("144", r1))), ir.ld_s(ir.iadd(hbu1, o1)), w1c),
        )
    ir.emit(f"  {w1n} = fadd float {w1c}, {zero}\n  {wh1n} = add nuw nsw i32 {wh1}, {unroll_h}\n  br label %w1_lp\nw1_e:")
    atomic_fadd_rad(ir.iadd("784", ir.zext64(t_w1), "i64"), w1p)
    ir.emit("  br label %done")

    ir.emit("pf3_ent:")
    idx_p = ir.isub(tid, "448")
    p16 = ir.ishl("%P", "4")
    p8 = ir.ishl("%P", "3")
    ir.emit(f"  br i1 {ir.icmp('slt', idx_p, p16)}, label %pf3_go, label %done\npf3_go:")
    is_sh = ir.icmp("sge", idx_p, p8)
    rem = ir.sel(is_sh, ir.isub(idx_p, p8), idx_p, "i32")
    p_t = ir.ilshr(rem, "3")
    o_t = ir.iand(rem, "7")
    off_p0 = ir.iadd(ir.sel(is_sh, "204", "196", "i32"), o_t)
    off_p1 = ir.iadd(ir.sel(is_sh, "220", "212", "i32"), o_t)
    ir.emit("  br label %pf3_lp\npf3_lp:")
    ph = ir.tmp("ph")
    phn = ir.tmp("phn")
    pfp = ir.tmp("pfp")
    pfn = ir.tmp("pfn")
    ir.emit(
        f"  {ph} = phi i32 [ 0, %pf3_go ], [ {phn}, %pf3_b ]\n"
        f"  {pfp} = phi float [ {zero}, %pf3_go ], [ {pfn}, %pf3_b ]"
    )
    ir.emit(f"  br i1 {ir.icmp('ult', ph, str(H))}, label %pf3_b, label %pf3_e\npf3_b:")
    acc_p = pfp
    hbu_p = ir.iadd("1120", ir.imul(ph, "228"))
    for u in range(unroll_h):
        hbp = hbu_p if u == 0 else ir.iadd(hbu_p, str(u * 228))
        m0 = ir.icmp("eq", ld_s_i32(ir.iadd(hbp, "192")), p_t)
        m1 = ir.icmp("eq", ld_s_i32(ir.iadd(hbp, "193")), p_t)
        acc_p = ir.fadd(
            acc_p,
            ir.fadd(
                ir.sel(m0, ir.ld_s(ir.iadd(hbp, off_p0)), zero),
                ir.sel(m1, ir.ld_s(ir.iadd(hbp, off_p1)), zero),
            ),
        )
    ir.emit(f"  {pfn} = fadd float {acc_p}, {zero}\n  {phn} = add nuw nsw i32 {ph}, {unroll_h}\n  br label %pf3_lp\npf3_e:")
    ir.emit(f"  br i1 {ir.fcmp('one', pfp, zero)}, label %pf3_st, label %done\npf3_st:")
    atomic_fadd_rad(ir.iadd("976", ir.zext64(ir.iadd(ir.sel(is_sh, "128", "0", "i32"), rem)), "i64"), pfp)
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), bx, smem_bytes


def _emit_k7_v8_par(
    fn_name: str = "tr_k7_tmp",
    n_ro_str: int = 1,
    adam_only: bool = True,
    use_bst4: bool = True,
) -> Tuple[str, int, int]:
    """1024t `k7_v8_par`: 4-way parallel `shfl_sum4` `rad_acc`/`ro_acc` reduction+zeroing + `bst4.src012` (`58r / 0B spill`)."""
    assert n_ro_str in (1, 4, 8, 16)
    smem_bytes = 8064 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    if use_bst4:
        ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) %theta", "ptr addrspace(1) %pf",
        "ptr addrspace(1) %rad_acc", "ptr addrspace(1) %ro_acc",
        "ptr addrspace(1) %grad", "ptr addrspace(1) %adam_m", "ptr addrspace(1) %adam_v",
        "i32 %K", "i32 %do_adam",
        "float %lr", "float %b1", "float %b2", "float %inv_bc1", "float %inv_bc2", "float %eps",
        "i32 %n_stripes",
    ], maxntidx=1024)
    tid = ir.tid_x()
    tid64 = ir.zext64(tid)
    bid = ir.ctaid_x()
    zero = f32_lit(0.0)
    P = ir.imul("%K", "%K")
    P48 = ir.imul(P, "48")
    P64 = ir.ishl(P, "6")
    is_adam = "true" if adam_only else ir.icmp("ne", "%do_adam", "0")
    om_b1 = ir.fsub(f32_lit(1.0), "%b1")
    om_b2 = ir.fsub(f32_lit(1.0), "%b2")
    lr_bc1 = ir.fmul("%lr", "%inv_bc1")
    z4 = [zero, zero, zero, zero]

    def st_s_i32(i: str, v: str) -> None:
        p = ir.tmp("si32p")
        ir.emit(
            f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n"
            f"  store i32 {v}, ptr addrspace(3) {p}, align 4"
        )

    def ld_s_i32(i: str) -> str:
        p = ir.tmp("li32p")
        v = ir.tmp("li32v")
        ir.emit(
            f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n"
            f"  {v} = load i32, ptr addrspace(3) {p}, align 4"
        )
        return v

    def _ext(v: str, n: int) -> list[str]:
        out = []
        for k in range(n):
            e = ir.tmp("ex")
            ir.emit(f"  {e} = extractelement <{n} x float> {v}, i32 {k}")
            out.append(e)
        return out

    def st_s4(base_i: str, v4: list[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = ir.tmp("sp4")
        ir.emit(
            f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n"
            f"  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16"
        )

    def ld_s4_v(base_i: str) -> str:
        sp = ir.tmp("ls4p")
        v = ir.tmp("ls4v")
        ir.emit(
            f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n"
            f"  {v} = load <4 x float>, ptr addrspace(3) {sp}, align 16"
        )
        return v

    def ld_s4(base_i: str) -> list[str]:
        return _ext(ld_s4_v(base_i), 4)

    def st_s2(base_i: str, v2: list[str]) -> None:
        t0 = ir.tmp("v2")
        t1 = ir.tmp("v2")
        sp = ir.tmp("sp2")
        ir.emit(
            f"  {t0} = insertelement <2 x float> undef, float {v2[0]}, i32 0\n"
            f"  {t1} = insertelement <2 x float> {t0}, float {v2[1]}, i32 1"
        )
        ir.emit(
            f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n"
            f"  store <2 x float> {t1}, ptr addrspace(3) {sp}, align 8"
        )

    def ld_s2(base_i: str) -> list[str]:
        sp = ir.tmp("ls2p")
        v = ir.tmp("ls2v")
        ir.emit(
            f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n"
            f"  {v} = load <2 x float>, ptr addrspace(3) {sp}, align 8"
        )
        return _ext(v, 2)

    def st_g4(ptr: str, idx64: str, v4: list[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("gv4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        gp = ir.tmp("gp4")
        ir.emit(
            f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n"
            f"  store <4 x float> {t}, ptr addrspace(1) {gp}, align 16"
        )

    def st_g2(ptr: str, idx64: str, v2: list[str]) -> None:
        t0 = ir.tmp("gv2")
        t1 = ir.tmp("gv2")
        gp = ir.tmp("gp2")
        ir.emit(
            f"  {t0} = insertelement <2 x float> undef, float {v2[0]}, i32 0\n"
            f"  {t1} = insertelement <2 x float> {t0}, float {v2[1]}, i32 1"
        )
        ir.emit(
            f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n"
            f"  store <2 x float> {t1}, ptr addrspace(1) {gp}, align 8"
        )

    def hsum4(v4_vec: str) -> str:
        e = _ext(v4_vec, 4)
        return ir.fadd(ir.fadd(e[0], e[1]), ir.fadd(e[2], e[3]))

    def bst4_dot(a_v: str, b_v: str, c_v: str) -> str:
        r = ir.tmp("b4")
        ir.emit(f"  {r} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {a_v}, <4 x float> {b_v}, <4 x float> {c_v})")
        return r

    def emit_adam4(tag: str, idx64: str, gs4: list[str], next_lbl: str) -> None:
        if not adam_only:
            ir.emit(f"  br i1 {is_adam}, label %{tag}_ad, label %{tag}_gr\n{tag}_gr:")
            st_g4("%grad", idx64, gs4)
            ir.emit(f"  br label %{next_lbl}\n{tag}_ad:")
        ms_o = ir.ld_g4("%adam_m", idx64)
        vs_o = ir.ld_g4("%adam_v", idx64)
        th_o = ir.ld_g4("%theta", idx64)
        ms_n, vs_n, th_n = [], [], []
        for k in range(4):
            m = ir.fma(om_b1, gs4[k], ir.fmul("%b1", ms_o[k]))
            v = ir.fma(om_b2, ir.fmul(gs4[k], gs4[k]), ir.fmul("%b2", vs_o[k]))
            t = ir.fsub(th_o[k], ir.fmul(ir.fmul(lr_bc1, m), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v, "%inv_bc2")), "%eps"))))
            ms_n.append(m)
            vs_n.append(v)
            th_n.append(t)
        st_g4("%adam_m", idx64, ms_n)
        st_g4("%adam_v", idx64, vs_n)
        st_g4("%theta", idx64, th_n)
        ir.emit(f"  br label %{next_lbl}")

    def emit_adam2(tag: str, idx64: str, gs2: list[str], next_lbl: str, s_dst: str, old_th2: list[str]) -> None:
        if not adam_only:
            ir.emit(f"  br i1 {is_adam}, label %{tag}_ad, label %{tag}_gr\n{tag}_gr:")
            st_g2("%grad", idx64, gs2)
            ir.emit(f"  br label %{next_lbl}\n{tag}_ad:")
        ms_o = ir.ld_g2("%adam_m", idx64)
        vs_o = ir.ld_g2("%adam_v", idx64)
        ms_n, vs_n, th_n = [], [], []
        for k in range(2):
            m = ir.fma(om_b1, gs2[k], ir.fmul("%b1", ms_o[k]))
            v = ir.fma(om_b2, ir.fmul(gs2[k], gs2[k]), ir.fmul("%b2", vs_o[k]))
            t = ir.fsub(old_th2[k], ir.fmul(ir.fmul(lr_bc1, m), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v, "%inv_bc2")), "%eps"))))
            ms_n.append(m)
            vs_n.append(v)
            th_n.append(t)
        st_g2("%adam_m", idx64, ms_n)
        st_g2("%adam_v", idx64, vs_n)
        st_g2("%theta", idx64, th_n)
        st_s2(s_dst, th_n)
        ir.emit(f"  br label %{next_lbl}")

    def emit_adam1(tag: str, idx64: str, gv: str, next_lbl: str, s_dst: str, old_th: str) -> None:
        if not adam_only:
            ir.emit(f"  br i1 {is_adam}, label %{tag}_ad, label %{tag}_gr\n{tag}_gr:")
            ir.st_g("%grad", idx64, gv)
            ir.emit(f"  br label %{next_lbl}\n{tag}_ad:")
        m = ir.fma(om_b1, gv, ir.fmul("%b1", ir.ld_g("%adam_m", idx64)))
        v = ir.fma(om_b2, ir.fmul(gv, gv), ir.fmul("%b2", ir.ld_g("%adam_v", idx64)))
        ir.st_g("%adam_m", idx64, m)
        ir.st_g("%adam_v", idx64, v)
        t = ir.fsub(old_th, ir.fmul(ir.fmul(lr_bc1, m), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v, "%inv_bc2")), "%eps"))))
        ir.st_g("%theta", idx64, t)
        ir.st_s(s_dst, t)
        ir.emit(f"  br label %{next_lbl}")

    def par4_ld_zero_rad4(tag: str, prev_blk: str, base_idx64: str, lane4: str) -> list[str]:
        s_ok = ir.icmp("slt", lane4, "%n_stripes")
        s_hi = ir.icmp("sgt", "%n_stripes", "4")
        s_off = ir.imul(ir.zext64(lane4), "1232", "i64")
        i0 = ir.iadd(base_idx64, s_off, "i64")
        ir.emit(f"  br i1 {s_ok}, label %{tag}_l0, label %{tag}_m\n{tag}_l0:")
        v0 = ir.ld_g4("%rad_acc", i0)
        st_g4("%rad_acc", i0, z4)
        ir.emit(f"  br i1 {s_hi}, label %{tag}_l1, label %{tag}_m\n{tag}_l1:")
        i1 = ir.iadd(i0, "4928", "i64")
        v1 = ir.ld_g4("%rad_acc", i1)
        st_g4("%rad_acc", i1, z4)
        vs = [ir.fadd(v0[k], v1[k]) for k in range(4)]
        ir.emit(f"  br label %{tag}_m\n{tag}_m:")
        phis = []
        for k in range(4):
            o = ir.tmp(f"{tag}_{k}")
            ir.emit(f"  {o} = phi float [ {zero}, %{prev_blk} ], [ {v0[k]}, %{tag}_l0 ], [ {vs[k]}, %{tag}_l1 ]")
            phis.append(o)
        return [ir.shfl_sum4(o) for o in phis]

    # Block 1: 976t 4-way parallel `rad_acc[0..975]` + 40t `ro_acc[0..39]`
    ir.emit(f"  br i1 {ir.icmp('eq', bid, '0')}, label %b0_start, label %b1_go\nb1_go:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '976')}, label %b1_rad, label %b1_roc\nb1_rad:")
    g_r = ir.ilshr(tid, "2")
    l4_r = ir.iand(tid, "3")
    r4_idx = ir.ishl(ir.zext64(g_r), "2", "i64")
    r4_sum = par4_ld_zero_rad4("lzr", "b1_rad", r4_idx, l4_r)
    ir.emit(f"  br i1 {ir.icmp('eq', l4_r, '0')}, label %b1_rad_ad, label %done\nb1_rad_ad:")
    emit_adam4("b1r", r4_idx, r4_sum, "done")

    ir.emit("b1_roc:")
    tr1 = ir.isub(tid, "976")
    if n_ro_str == 1:
        ir.emit(f"  br i1 {ir.icmp('ult', tr1, '10')}, label %b1_ro, label %done\nb1_ro:")
        ro4_idx = ir.ishl(ir.zext64(tr1), "2", "i64")
        g_ro4 = ir.ld_g4("%ro_acc", ro4_idx)
        st_g4("%ro_acc", ro4_idx, z4)
        emit_adam4("b1o", ir.iadd(str(OFF_WA1), ro4_idx, "i64"), g_ro4, "done")
    else:
        ir.emit(f"  br i1 {ir.icmp('ult', tr1, '40')}, label %b1_ro, label %done\nb1_ro:")
        g_ro = ir.ilshr(tr1, "2")
        l4_ro = ir.iand(tr1, "3")
        ro4_idx = ir.ishl(ir.zext64(g_ro), "2", "i64")
        st_per = n_ro_str // 4
        acc_ro = [zero, zero, zero, zero]
        for j in range(st_per):
            s_i = ir.iadd(ir.imul(l4_ro, str(st_per)), str(j)) if st_per > 1 else l4_ro
            pi = ir.iadd(ro4_idx, ir.imul(ir.zext64(s_i), "72", "i64"), "i64")
            vv = ir.ld_g4("%ro_acc", pi)
            st_g4("%ro_acc", pi, z4)
            acc_ro = [vv[k] if j == 0 else ir.fadd(acc_ro[k], vv[k]) for k in range(4)]
        g_ro4 = [ir.shfl_sum4(acc_ro[k]) for k in range(4)]
        ir.emit(f"  br i1 {ir.icmp('eq', l4_ro, '0')}, label %b1_ro_ad, label %done\nb1_ro_ad:")
        emit_adam4("b1o", ir.iadd(str(OFF_WA1), ro4_idx, "i64"), g_ro4, "done")

    # Block 0 Stage 1: ALL 1024t active
    ir.emit("b0_start:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '384')}, label %ld_w0, label %ld_h1\nld_w0:")
    o4 = ir.ishl(tid, "2")
    st_s4(ir.iadd("3424", o4), ir.ld_g4("%theta", ir.iadd(str(OFF_PF_W0), ir.zext64(o4), "i64")))
    ir.emit("  br label %s1_sync\nld_h1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '576')}, label %ld_w1, label %ld_h2\nld_w1:")
    o4w1 = ir.ishl(ir.isub(tid, "384"), "2")
    st_s4(ir.iadd("4960", o4w1), ir.ld_g4("%theta", ir.iadd(str(OFF_PF_W1), ir.zext64(o4w1), "i64")))
    ir.emit("  br label %s1_sync\nld_h2:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '768')}, label %ld_sw_te, label %p0_pf\nld_sw_te:")
    tsw = ir.isub(tid, "576")
    p12 = ir.imul(P, "12")
    ir.emit(f"  br i1 {ir.icmp('slt', tsw, p12)}, label %ld_sw, label %ld_te_c\nld_sw:")
    sw4 = ir.ishl(tsw, "2")
    st_s4(ir.iadd("1792", sw4), ir.ld_g4("%pf", ir.iadd(str(PF_OFF_SW), ir.zext64(sw4), "i64")))
    ir.emit("  br label %ld_te_c\nld_te_c:")
    ir.emit(f"  br i1 {ir.icmp('ult', tsw, '32')}, label %p0_ote, label %p0_tedc\np0_ote:")
    ir.st_s(ir.iadd("2560", tsw), ir.ld_g("%theta", ir.iadd(str(OFF_TE), ir.zext64(tsw), "i64")))
    ir.emit(f"  br i1 {ir.icmp('ult', tsw, '16')}, label %p0_tbl, label %s1_sync\np0_tbl:")
    civ = ir.tmp("civ")
    cjv = ir.tmp("cjv")
    ir.emit(f"  {civ} = sdiv i32 {tsw}, %K\n  {cjv} = srem i32 {tsw}, %K")
    st_s_i32(ir.iadd("5728", tsw), civ)
    st_s_i32(ir.iadd("5744", tsw), cjv)
    ir.emit("  br label %s1_sync\np0_tedc:")
    if n_ro_str == 1:
        ir.emit(f"  br i1 {ir.icmp('ult', tsw, '64')}, label %p0_ted, label %s1_sync\np0_ted:")
        t_ro = ir.isub(tsw, "32")
        ro_t64 = ir.iadd("40", ir.zext64(t_ro), "i64")
        ir.st_s(ir.iadd("2848", t_ro), ir.ld_g("%ro_acc", ro_t64))
        ir.st_g("%ro_acc", ro_t64, zero)
        ir.emit("  br label %s1_sync")
    else:
        ir.emit(f"  br i1 {ir.icmp('uge', tsw, '64')}, label %p0_ted, label %s1_sync\np0_ted:")
        t_r = ir.isub(tsw, "64")
        ch_r = ir.ilshr(t_r, "2")
        l4_t = ir.iand(t_r, "3")
        ro_b = ir.iadd("40", ir.zext64(ch_r), "i64")
        st_p = n_ro_str // 4
        vr = zero
        for j in range(st_p):
            si = ir.iadd(ir.imul(l4_t, str(st_p)), str(j)) if st_p > 1 else l4_t
            pi = ir.iadd(ro_b, ir.imul(ir.zext64(si), "72", "i64"), "i64")
            v_ld = ir.ld_g("%ro_acc", pi)
            ir.st_g("%ro_acc", pi, zero)
            vr = v_ld if j == 0 else ir.fadd(vr, v_ld)
        vr_s = ir.shfl_sum4(vr)
        ir.emit(f"  br i1 {ir.icmp('eq', l4_t, '0')}, label %p0_ted_st, label %s1_sync\np0_ted_st:")
        ir.st_s(ir.iadd("2848", ch_r), vr_s)
        ir.emit("  br label %s1_sync")

    # tid 768..1023 (256t): 4-way parallel `rad_acc[976..1231]`
    ir.emit("p0_pf:")
    tpf256 = ir.isub(tid, "768")
    tpf = ir.ilshr(tpf256, "2")
    l4_pf = ir.iand(tpf256, "3")
    bp4_i = ir.ishl(tpf, "2")
    bp4 = par4_ld_zero_rad4("lz0", "p0_pf", ir.iadd("976", ir.zext64(bp4_i), "i64"), l4_pf)
    ir.emit(f"  br i1 {ir.icmp('eq', l4_pf, '0')}, label %p0_stbp, label %s1_sync\np0_stbp:")
    st_s4(ir.iadd("2592", bp4_i), bp4)
    bp_hi = ir.icmp("uge", tpf, "32")
    bp_loc4 = ir.ishl(ir.iand(tpf, "31"), "2")
    bp_p = ir.ilshr(bp_loc4, "3")
    bp_c4 = ir.iand(bp_loc4, "7")
    ir.emit(f"  br i1 {ir.icmp('slt', bp_p, P)}, label %p0_bl, label %s1_sync\np0_bl:")
    tv4 = ir.ld_g4("%pf", ir.iadd(ir.sel(bp_hi, str(PF_OFF_T1), str(PF_OFF_T0), "i64"), ir.zext64(bp_loc4), "i64"))
    bl4 = [ir.fmul(ir.fmul(f32_lit(0.1), bp4[k]), ir.fma(ir.fneg(tv4[k]), tv4[k], f32_lit(1.0))) for k in range(4)]
    st_s4(ir.iadd(ir.ishl(bp_p, "4"), ir.iadd(ir.sel(bp_hi, "8", "0", "i32"), bp_c4)), bl4)
    ir.emit("  br label %s1_sync\ns1_sync:")
    ir.syncthreads()

    # Stage 2: 0..431 -> bh (bst4) || 512..895 -> float2 w1 Adam
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '512')}, label %bh_c, label %w1_c\nbh_c:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, P48)}, label %bh_b, label %bh_sync\nbh_b:")
    p_bh = ir.ilshr(ir.imul(ir.ilshr(tid, "4"), "43691"), "17")
    c_bh = ir.isub(tid, ir.imul(p_bh, "48"))
    p16_b = ir.ishl(p_bh, "4")
    c16_s = ir.iadd("4960", ir.ishl(c_bh, "4"))
    if use_bst4:
        acc_v = "zeroinitializer"
        for o4i in range(0, 16, 4):
            acc_v = bst4_dot(
                ld_s4_v(p16_b if o4i == 0 else ir.iadd(p16_b, str(o4i))),
                ld_s4_v(c16_s if o4i == 0 else ir.iadd(c16_s, str(o4i))),
                acc_v,
            )
        bsw = hsum4(acc_v)
    else:
        bsw = zero
        for o4i in range(0, 16, 4):
            bv = ld_s4(p16_b if o4i == 0 else ir.iadd(p16_b, str(o4i)))
            wv = ld_s4(c16_s if o4i == 0 else ir.iadd(c16_s, str(o4i)))
            for k in range(4):
                bsw = ir.fma(bv[k], wv[k], bsw)
    pa = ir.ld_g("%pf", ir.iadd(str(PF_OFF_A), tid64, "i64"))
    pb = ir.ld_g("%pf", ir.iadd(str(PF_OFF_B), tid64, "i64"))
    sa, dsa, _ = ir.silu_d_dd(pa)
    bhp_s = ir.iadd("256", ir.iadd(ir.imul(p_bh, "96"), c_bh))
    ir.st_s(bhp_s, ir.fmul(bsw, ir.fmul(pb, dsa)))
    ir.st_s(ir.iadd(bhp_s, "48"), ir.fmul(bsw, sa))
    ir.emit("  br label %bh_sync\nw1_c:")
    w1_t = ir.isub(tid, "512")
    ir.emit(f"  br i1 {ir.icmp('ult', w1_t, '384')}, label %w1_go, label %bh_sync\nw1_go:")
    r1 = ir.ilshr(w1_t, "3")
    c1_2 = ir.ishl(ir.iand(w1_t, "7"), "1")
    ir.emit("  br label %w1p_lp\nw1p_lp:")
    p1 = ir.tmp("p1")
    p1n = ir.tmp("p1n")
    a1p = [ir.tmp(f"a1p{k}") for k in range(2)]
    a1n = [ir.tmp(f"a1n{k}") for k in range(2)]
    ir.emit(
        f"  {p1} = phi i32 [ 0, %w1_go ], [ {p1n}, %w1p_b ]\n"
        f"  {a1p[0]} = phi float [ {zero}, %w1_go ], [ {a1n[0]}, %w1p_b ]\n"
        f"  {a1p[1]} = phi float [ {zero}, %w1_go ], [ {a1n[1]}, %w1p_b ]"
    )
    ir.emit(f"  br i1 {ir.icmp('slt', p1, P)}, label %w1p_b, label %w1_st\nw1p_b:")
    sv1 = ir.ld_s(ir.iadd(ir.iadd("1792", ir.imul(p1, "48")), r1))
    bl2_1 = ld_s2(ir.iadd(ir.ishl(p1, "4"), c1_2))
    for k in range(2):
        ir.emit(f"  {a1n[k]} = call float @llvm.fma.f32(float {sv1}, float {bl2_1[k]}, float {a1p[k]})")
    ir.emit(f"  {p1n} = add nuw nsw i32 {p1}, 1\n  br label %w1p_lp\nw1_st:")
    w1_o2 = ir.ishl(w1_t, "1")
    emit_adam2(
        "w1",
        ir.iadd(str(OFF_PF_W1), ir.zext64(w1_o2), "i64"),
        a1p,
        "bh_sync",
        ir.iadd("7296", w1_o2),
        ld_s2(ir.iadd("4960", w1_o2)),
    )
    ir.emit("bh_sync:")
    ir.syncthreads()

    # Stage 3: 0..767 -> float2 w0 Adam || 768..1023 -> te Adam (bst4)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '768')}, label %w0_go, label %p3_te\nw0_go:")
    r0 = ir.ilshr(ir.imul(ir.ilshr(tid, "4"), "43691"), "17")
    c0_2 = ir.ishl(ir.isub(tid, ir.imul(r0, "48")), "1")
    is_j0 = ir.icmp("uge", r0, "8")
    ch0 = ir.iand(r0, "7")
    ir.emit("  br label %w0_lp\nw0_lp:")
    p0 = ir.tmp("p0")
    p0n = ir.tmp("p0n")
    a0p = [ir.tmp(f"a0p{k}") for k in range(2)]
    a0n = [ir.tmp(f"a0n{k}") for k in range(2)]
    ir.emit(
        f"  {p0} = phi i32 [ 0, %w0_go ], [ {p0n}, %w0_b ]\n"
        f"  {a0p[0]} = phi float [ {zero}, %w0_go ], [ {a0n[0]}, %w0_b ]\n"
        f"  {a0p[1]} = phi float [ {zero}, %w0_go ], [ {a0n[1]}, %w0_b ]"
    )
    ir.emit(f"  br i1 {ir.icmp('slt', p0, P)}, label %w0_b, label %w0_st\nw0_b:")
    el_ij = ld_s_i32(ir.iadd(ir.sel(is_j0, "5744", "5728", "i32"), p0))
    iv0 = ir.ld_s(ir.iadd("2560", ir.iadd(ir.ishl(el_ij, "3"), ch0)))
    bh2 = ld_s2(ir.iadd("256", ir.iadd(ir.imul(p0, "96"), c0_2)))
    for k in range(2):
        ir.emit(f"  {a0n[k]} = call float @llvm.fma.f32(float {iv0}, float {bh2[k]}, float {a0p[k]})")
    ir.emit(f"  {p0n} = add nuw nsw i32 {p0}, 1\n  br label %w0_lp\nw0_st:")
    w0_o2 = ir.ishl(tid, "1")
    emit_adam2(
        "w0",
        ir.iadd(str(OFF_PF_W0), ir.zext64(w0_o2), "i64"),
        a0p,
        "s3_sync",
        ir.iadd("5760", w0_o2),
        ld_s2(ir.iadd("3424", w0_o2)),
    )

    ir.emit("p3_te:")
    t_te = ir.isub(tid, "768")
    lte = ir.ilshr(t_te, "3")
    s8_te = ir.iand(t_te, "7")
    el_te = ir.ilshr(lte, "3")
    ch_te = ir.iand(lte, "7")
    ir.emit(f"  br i1 {ir.icmp('slt', el_te, '%K')}, label %te_go, label %te_shfl\nte_go:")
    is_s0 = ir.icmp("eq", s8_te, "0")
    ta_init = ir.sel(is_s0, ir.ld_s(ir.iadd("2848", lte)), zero)
    kc0 = ir.imul(s8_te, "12")
    w_rc = ir.iadd("3424", ir.iadd(ir.imul(ch_te, "96"), kc0))
    w_rn = ir.iadd("4192", ir.iadd(ir.imul(ch_te, "96"), kc0))
    elK = ir.imul(el_te, "%K")
    ir.emit("  br label %tp_lp\ntp_lp:")
    q = ir.tmp("q")
    qn = ir.tmp("qn")
    ts = ir.tmp("ts")
    tsn = ir.tmp("tsn")
    ir.emit(
        f"  {q} = phi i32 [ 0, %te_go ], [ {qn}, %tp_b ]\n"
        f"  {ts} = phi float [ {ta_init}, %te_go ], [ {tsn}, %tp_b ]"
    )
    ir.emit(f"  br i1 {ir.icmp('slt', q, '%K')}, label %tp_b, label %te_shfl\ntp_b:")
    p_row = ir.iadd(elK, q)
    p_col = ir.iadd(ir.imul(q, "%K"), el_te)
    bsh_r = ir.ld_s(ir.iadd("2720", ir.iadd(ir.ishl(p_row, "3"), ch_te)))
    bsh_c = ir.ld_s(ir.iadd("2720", ir.iadd(ir.ishl(p_col, "3"), ch_te)))
    sc = ir.fadd(ts, ir.sel(is_s0, ir.fadd(bsh_r, bsh_c), zero))
    bh_r = ir.iadd("256", ir.iadd(ir.imul(p_row, "96"), kc0))
    bh_c = ir.iadd("256", ir.iadd(ir.imul(p_col, "96"), kc0))
    if use_bst4:
        tv = "zeroinitializer"
        for k4 in range(0, 12, 4):
            tv = bst4_dot(
                ld_s4_v(bh_r if k4 == 0 else ir.iadd(bh_r, str(k4))),
                ld_s4_v(w_rc if k4 == 0 else ir.iadd(w_rc, str(k4))),
                tv,
            )
            tv = bst4_dot(
                ld_s4_v(bh_c if k4 == 0 else ir.iadd(bh_c, str(k4))),
                ld_s4_v(w_rn if k4 == 0 else ir.iadd(w_rn, str(k4))),
                tv,
            )
        sc = ir.fadd(sc, hsum4(tv))
    else:
        for k4 in range(0, 12, 4):
            bhr4 = ld_s4(bh_r if k4 == 0 else ir.iadd(bh_r, str(k4)))
            bhc4 = ld_s4(bh_c if k4 == 0 else ir.iadd(bh_c, str(k4)))
            wrc4 = ld_s4(w_rc if k4 == 0 else ir.iadd(w_rc, str(k4)))
            wrn4 = ld_s4(w_rn if k4 == 0 else ir.iadd(w_rn, str(k4)))
            for k in range(4):
                sc = ir.fma(bhc4[k], wrn4[k], ir.fma(bhr4[k], wrc4[k], sc))
    ir.emit(f"  {tsn} = fadd float {sc}, {zero}\n  {qn} = add nuw nsw i32 {q}, 1\n  br label %tp_lp\nte_shfl:")
    ts_m = ir.tmp("tsm")
    ir.emit(f"  {ts_m} = phi float [ {ts}, %tp_lp ], [ {zero}, %p3_te ]")
    tv_s = ir.fadd(ts_m, ir.shfl_xor_f32(ts_m, 1))
    tv_s = ir.fadd(tv_s, ir.shfl_xor_f32(tv_s, 2))
    tv_s = ir.fadd(tv_s, ir.shfl_xor_f32(tv_s, 4))
    ir.emit(f"  br i1 {ir.iand(ir.icmp('slt', el_te, '%K'), ir.icmp('eq', s8_te, '0'), 'i1')}, label %te_wb, label %s3_sync\nte_wb:")
    emit_adam1(
        "te",
        ir.iadd(str(OFF_TE), ir.zext64(lte), "i64"),
        tv_s,
        "s3_sync",
        ir.iadd("3392", lte),
        ir.ld_s(ir.iadd("2560", lte)),
    )
    ir.emit("s3_sync:")
    ir.syncthreads()

    # Stage 4: PF Forward L1 (`0..P*48-1`)
    if not adam_only:
        ir.emit(f"  br i1 {is_adam}, label %pf1_c, label %done\npf1_c:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, P48)}, label %pf1_go, label %pf1_sync\npf1_go:")
    pp1 = ir.ilshr(ir.imul(ir.ilshr(tid, "4"), "43691"), "17")
    cc1 = ir.isub(tid, ir.imul(pp1, "48"))
    ei1 = ld_s_i32(ir.iadd("5728", pp1))
    ej1 = ld_s_i32(ir.iadd("5744", pp1))
    te_i = ir.iadd("3392", ir.ishl(ei1, "3"))
    te_j = ir.iadd("3392", ir.ishl(ej1, "3"))
    ra_v = zero
    rb_v = zero
    for k in range(8):
        ti_k = ir.ld_s(te_i if k == 0 else ir.iadd(te_i, str(k)))
        tj_k = ir.ld_s(te_j if k == 0 else ir.iadd(te_j, str(k)))
        wa_i = ir.ld_s(ir.iadd(str(5760 + k * 96), cc1))
        wb_i = ir.ld_s(ir.iadd(str(5760 + k * 96 + 48), cc1))
        wa_j = ir.ld_s(ir.iadd(str(6528 + k * 96), cc1))
        wb_j = ir.ld_s(ir.iadd(str(6528 + k * 96 + 48), cc1))
        ra_v = ir.fma(tj_k, wa_j, ir.fma(ti_k, wa_i, ra_v))
        rb_v = ir.fma(tj_k, wb_j, ir.fma(ti_k, wb_i, rb_v))
    sa1, _, _ = ir.silu_d_dd(ra_v)
    sw1 = ir.fmul(sa1, rb_v)
    ir.st_s(tid, sw1)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_A), tid64, "i64"), ra_v)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_B), tid64, "i64"), rb_v)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_SW), tid64, "i64"), sw1)
    ir.emit("  br label %pf1_sync\npf1_sync:")
    ir.syncthreads()

    # Stage 5: PF Forward L2 (`0..P*64-1`, 4-way parallel)
    ir.emit(f"  br i1 {ir.icmp('slt', tid, P64)}, label %pf2_b, label %done\npf2_b:")
    po2 = ir.ilshr(tid, "2")
    ks2 = ir.iand(tid, "3")
    fp2 = ir.ilshr(po2, "4")
    fo2 = ir.iand(po2, "15")
    k0 = ir.imul(ks2, "12")
    sw_b = ir.imul(fp2, "48")
    acc_l = zero
    for u in range(12):
        ku = k0 if u == 0 else ir.iadd(k0, str(u))
        acc_l = ir.fma(ir.ld_s(ir.iadd(sw_b, ku)), ir.ld_s(ir.iadd("7296", ir.iadd(ir.ishl(ku, "4"), fo2))), acc_l)
    tot_l = ir.shfl_sum4(acc_l)
    ir.emit(f"  br i1 {ir.icmp('eq', ks2, '0')}, label %pf2_st, label %done\npf2_st:")
    tv_n = ir.tanh_ieee(ir.fmul(tot_l, f32_lit(0.1)))
    fp2_8 = ir.ishl(fp2, "3")
    ir.emit(f"  br i1 {ir.icmp('ult', fo2, '8')}, label %pf2_sc, label %pf2_sh\npf2_sc:")
    idx_sc = ir.zext64(ir.iadd(fp2_8, fo2))
    ir.st_g("%pf", ir.iadd(str(PF_OFF_T0), idx_sc, "i64"), tv_n)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_SC), idx_sc, "i64"), ir.fadd(f32_lit(1.0), tv_n))
    ir.emit("  br label %done\npf2_sh:")
    ch2 = ir.isub(fo2, "8")
    fci2 = ld_s_i32(ir.iadd("5728", fp2))
    fcj2 = ld_s_i32(ir.iadd("5744", fp2))
    te_i = ir.ld_s(ir.iadd("3392", ir.iadd(ir.ishl(fci2, "3"), ch2)))
    te_j = ir.ld_s(ir.iadd("3392", ir.iadd(ir.ishl(fcj2, "3"), ch2)))
    idx_sh = ir.zext64(ir.iadd(fp2_8, ch2))
    ir.st_g("%pf", ir.iadd(str(PF_OFF_T1), idx_sh, "i64"), tv_n)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_SH), idx_sh, "i64"), ir.fadd(ir.fadd(te_i, te_j), tv_n))
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), 1024, smem_bytes


def _emit_k7_v8_k2(
    fn_name: str = "tr_k7_tmp",
    n_ro_str: int = 1,
    adam_only: bool = True,
) -> Tuple[str, int, int]:
    """Dedicated `K <= 2` (`P <= 4`, `P48 <= 192 < 256`) 1024t `k7_v8_par` with 768t 1-float/thr `w1` Adam in Stage 2."""
    assert adam_only, "_emit_k7_v8_k2 is an adam_only training kernel"
    ir_txt, bx, sm = _emit_k7_v8_par(fn_name, n_ro_str=n_ro_str, adam_only=True, use_bst4=True)
    m_s2 = re.search(
        r"(  %\S+ = icmp ult i32 (%\S+), 512\n  br i1 %\S+, label %bh_c, label %w1_c\nbh_c:.*?br label %bh_sync\n)w1_c:\n(.*?)bh_sync:\n",
        ir_txt,
        re.S,
    )
    assert m_s2, "Stage 2 pattern not found in k7_v8_par"
    bh_part = m_s2.group(1)
    tid_v = m_s2.group(2)
    P_v = re.search(r"  (%\S+) = mul i32 %K, %K", ir_txt).group(1)
    om1 = re.search(r"  (%\S+) = fsub float 0x3FF0000000000000, %b1", ir_txt).group(1)
    om2 = re.search(r"  (%\S+) = fsub float 0x3FF0000000000000, %b2", ir_txt).group(1)
    lrb = re.search(r"  (%\S+) = fmul float %lr, %inv_bc1", ir_txt).group(1)

    bh_part2 = bh_part.replace(", 512\n", ", 256\n", 1)

    sub = MtgpuIR("w1_768")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("w1_768", [], maxntidx=1024)
    sub._id = 95000
    zero = f32_lit(0.0)
    w1_t = sub.isub(tid_v, "256")
    r1 = sub.ilshr(w1_t, "4")
    c1 = sub.iand(w1_t, "15")
    sub.emit("  br label %w1p_lp\nw1p_lp:")
    p1 = sub.tmp("p1")
    p1n = sub.tmp("p1n")
    ap = sub.tmp("a1p")
    an = sub.tmp("a1n")
    sub.emit(
        f"  {p1} = phi i32 [ 0, %w1_c ], [ {p1n}, %w1p_b ]\n"
        f"  {ap} = phi float [ {zero}, %w1_c ], [ {an}, %w1p_b ]"
    )
    sub.emit(f"  br i1 {sub.icmp('slt', p1, P_v)}, label %w1p_b, label %w1_st\nw1p_b:")
    sv1 = sub.ld_s(sub.iadd(sub.iadd("1792", sub.imul(p1, "48")), r1))
    bl1 = sub.ld_s(sub.iadd(sub.ishl(p1, "4"), c1))
    sub.emit(f"  {an} = call float @llvm.fma.f32(float {sv1}, float {bl1}, float {ap})")
    sub.emit(f"  {p1n} = add nuw nsw i32 {p1}, 1\n  br label %w1p_lp\nw1_st:")
    idx64 = sub.iadd(str(OFF_PF_W1), sub.zext64(w1_t), "i64")
    old_th = sub.ld_s(sub.iadd("4960", w1_t))
    m = sub.fma(om1, ap, sub.fmul("%b1", sub.ld_g("%adam_m", idx64)))
    v = sub.fma(om2, sub.fmul(ap, ap), sub.fmul("%b2", sub.ld_g("%adam_v", idx64)))
    sub.st_g("%adam_m", idx64, m)
    sub.st_g("%adam_v", idx64, v)
    t = sub.fsub(old_th, sub.fmul(sub.fmul(lrb, m), sub.frcp(sub.fadd(sub.fsqrt(sub.fmul(v, "%inv_bc2")), "%eps"))))
    sub.st_g("%theta", idx64, t)
    sub.st_s(sub.iadd("7296", w1_t), t)
    sub.emit("  br label %bh_sync")
    sub.end_kernel()
    w1_snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0]
    new_s2 = bh_part2 + "w1_c:\n" + w1_snip + "\nbh_sync:\n"
    return ir_txt[:m_s2.start()] + new_s2 + ir_txt[m_s2.end():], bx, sm


def _patch_adam_only(ir_txt: str) -> str:
    """Const-fold `is_adam = true` to eliminate `%grad` branches & stores in training-only `k5c`."""
    out, n = re.subn(r"(  %\S+) = icmp ne i32 %do_adam, 0", r"\1 = icmp ne i32 1, 0", ir_txt)
    assert n >= 1, "expected %do_adam check in k5c"
    return out


def emit_tr_k57_v8(
    fn_name: str = "tr_k57_v8",
    k7_mode: str = "par",
    n_ro_str: int = 1,
    sp: int = 16,
) -> Tuple[str, int, int]:
    """56-block 1024t `adam_only` fused `k7_v8` (bid 0..1) + `k5c_sp_bst4` (bid 2..55), ALL `65r / 0B spill`!
    - `k7_mode="k2"`: dedicated `K <= 2` 768t 1-float/thr `w1` Adam (`A08`, `G06`).
    - `k7_mode="par"`: general `K <= 3` 4-way parallel `shfl_sum4` `k7` (`A01`).
    """
    assert k7_mode in ("par", "k2")
    assert n_ro_str in (1, 16)
    assert sp in (8, 16)
    if k7_mode == "k2":
        k7_ir, _, k7_sm = _emit_k7_v8_k2("tr_k7_tmp", n_ro_str=n_ro_str, adam_only=True)
    else:
        k7_ir, _, k7_sm = _emit_k7_v8_par("tr_k7_tmp", n_ro_str=n_ro_str, adam_only=True, use_bst4=True)
    k5_ir, _, k5_sm = _emit_k5c_sp_bst4("tr_k5_tmp", sp)
    k5_ir = _patch_adam_only(k5_ir)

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
        "entry:",
        "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %is_k7 = icmp slt i32 %bid, 2",
        "  br i1 %is_k7, label %k7_entry, label %k5_go",
        "k5_go:",
        "  %k5_bid = sub nsw i32 %bid, 2",
        "  br label %k5_entry",
        *b7, "  ret void",
        *b5, "  ret void",
        "}", "",
        "attributes #0 = { nofree nounwind }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    return "\n".join(lines) + "\n", 1024, max(k7_sm, k5_sm)
