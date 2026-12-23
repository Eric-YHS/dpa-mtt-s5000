#!/usr/bin/env python3
"""Stage-1 v10 Self-Contained MTGPU LLVM-IR Kernels (MTT S5000 `mp_31`, 100% 0B Spill, Full 360k/400k RMSE Verified).

100% offline CPU-compiled with ZERO runtime/scratch dependencies:
  1. `emit_tr_m2_v10`, `emit_tr_m4_v10`, `emit_tr_m2k4m4_n1_v10`, `emit_tr_m2k4m4_coop_v10`:
     Upgrades all 6/12 Fitting MLP layers to native mixed-precision `@llvm.musa.fma.fhff.bst4.src012`
     (eliminating `fpext <4 x half> -> <4 x float>`), hoists next-layer `3x load <4 x half> %wT`
     across `syncthreads()` to overlap L2 latency, coalesces `%desc` flush to 18t x 128-bit `st_g4`,
     and applies `optsize` on L1I-sensitive kernels (`n1`, `coop`, `m4_s16`) for 32 KB L1I cache efficiency.
  2. `emit_tr_k6_tc_h16_v10`:
     1-barrier 512t (16-warp, `66r / 0B spill`) Tensor Core TF32 `k6` (`H = 16`):
       - Stage 1+2 fused per warp with idle lanes 16..31 preloading `theta[0..975]` + `inv_f[0..15]`;
       - Stage 3 zero-loop disjoint warps: `grad_W0` via `tfmma.m16n16k16`, `grad_W1` via `tfmma.m16n8k8`,
         `grad_freqs` via 3-tile `tfmma.m16n16k16`, loop-free `pf3` (320t covers all `K <= 4`).
  3. `emit_tr_k57_v10`:
     55-block 1024t Tensor Core + Surgical `k7` fused gradient & Adam kernel:
       - Blocks 0..1 (`k7`): `hoist_t01` + `fast_ro16` (32t `ld_g4/st_g4`) + `preload_te_mv` +
         `static_tbl` + unrolled `w0`/`w1` (and optional `te`) + `optsize`;
       - Blocks 2..52 (51 matrix blocks): `tr_k5c_tc_v2` (`tfmma.m16n16k16`, `sp_k=16` single-pass
         for all `N <= 128`, coalesced 128-bit `A` loads, 2 barriers total);
       - Blocks 53..54 (2 vector blocks): `tr_k5v_f4` (zero-SMEM, zero-barrier, 128-bit `float4`
         `sp=16` `shfl_sum16` + `bst4.src12` for `b0/b1/b2/w3/b3`, guarded `k5v_bid < 2`).
"""
from __future__ import annotations

import re
from typing import Tuple

from mtgpu_ir import MTGPU_DATALAYOUT, MtgpuIR, f32_lit
from emit_readout_mubin import S3
from emit_train_part1 import (
    HEC_DG,
    HEC_DRBF,
    HEC_G,
    HEC_RBF,
    OFF_B0,
    OFF_B1,
    OFF_B2,
    OFF_B3,
    OFF_TE,
    OFF_W0,
    OFF_W1,
    OFF_W2,
    OFF_W3,
    WTH_W0,
    WTH_W0T,
    WTH_W1,
    WTH_W1T,
    WTH_W2,
    WTH_W2T,
)
from emit_train_v5 import _extract_body_and_decls
from emit_train_v7 import emit_tr_m2_v7
from emit_train_v8 import _emit_k7_v8_k2, _emit_k7_v8_par
from emit_train_v9 import (
    _patch_coalesced_desc_st4,
    _patch_k7_smem_mv,
    emit_tr_m2k4m4_coop_v9,
    emit_tr_m2k4m4_n1_v9,
    emit_tr_m4_v9,
)


def _add_optsize(ir_txt: str) -> str:
    if "optsize" in ir_txt:
        return ir_txt
    assert "attributes #0 = { nofree nounwind }" in ir_txt, "attributes #0 not found"
    return ir_txt.replace("attributes #0 = { nofree nounwind }", "attributes #0 = { nofree nounwind optsize }", 1)


def _patch_bst4_to_fhff(ir_txt: str) -> str:
    """Replace `fpext <4 x half> -> <4 x float>` + `fma.f.bst4.src012` with native `@llvm.musa.fma.fhff.bst4.src012`."""
    if "@llvm.musa.fma.fhff.bst4.src012" not in ir_txt:
        ir_txt = ir_txt.replace(
            "declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1",
            "declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1\n"
            "declare <4 x float> @llvm.musa.fma.fhff.bst4.src012(<4 x half>, <4 x float>, <4 x float>) #1",
            1,
        )
    fpext_map = {}
    for m in re.finditer(r"  (%\S+) = fpext <4 x half> (%\S+) to <4 x float>\n", ir_txt):
        fpext_map[m.group(1)] = m.group(2)

    def _repl(m: re.Match) -> str:
        dst, vf, xv, acc = m.group(1), m.group(2), m.group(3), m.group(4)
        if vf in fpext_map:
            return f"  {dst} = call <4 x float> @llvm.musa.fma.fhff.bst4.src012(<4 x half> {fpext_map[vf]}, <4 x float> {xv}, <4 x float> {acc})"
        return m.group(0)

    ir_txt = re.sub(
        r"  (%\S+) = call <4 x float> @llvm\.musa\.fma\.f\.bst4\.src012\(<4 x float> (%\S+), <4 x float> (%\S+), <4 x float> (%\S+|zeroinitializer)\)",
        _repl,
        ir_txt,
    )
    for vf, vh in fpext_map.items():
        if ir_txt.count(vf) == 1:
            ir_txt = ir_txt.replace(f"  {vf} = fpext <4 x half> {vh} to <4 x float>\n", "", 1)
    return ir_txt


def _patch_prefetch_wT_across_sync(ir_txt: str) -> Tuple[str, int]:
    """Hoist each MLP layer's 3x `load <4 x half> %wT` above the preceding `syncthreads()`."""
    pat = re.compile(
        r"(  tail call void @llvm\.musa\.syncthreads\.lm\(\)\n)"
        r"((?:  %\S+ = add [^\n]+\n)?"
        r"(?:(?:  %\S+ = add [^\n]+\n)?  %\S+ = getelementptr half, ptr addrspace\(1\) %wT, i64 %\S+\n  %\S+ = load <4 x half>, ptr addrspace\(1\) %\S+, align 8\n){3})"
    )
    cnt = [0]

    def _repl(m: re.Match) -> str:
        cnt[0] += 1
        return m.group(2) + m.group(1)

    return pat.sub(_repl, ir_txt), cnt[0]


def emit_tr_m2_v10(fn_name: str = "tr_m2_v10") -> Tuple[str, int, int]:
    """768t `m2_v7` + coalesced `18t x st_g4` `%desc` + `fhff.bst4.src012` + `wT` prefetch (`55r / 0B spill`)."""
    ir0, bx, sm = emit_tr_m2_v7(fn_name)
    ir1, _ = _patch_prefetch_wT_across_sync(_patch_bst4_to_fhff(_patch_coalesced_desc_st4(ir0, "%desc", "st4d")))
    return ir1, bx, sm


def emit_tr_m4_v10(fn_name: str = "tr_m4_v10", n_ro_str: int = 1, use_optsize: bool = False) -> Tuple[str, int, int]:
    """768t `m4_v9` + `fhff.bst4.src012` + `wT` prefetch + optional `optsize` (`70r / 0B spill`)."""
    ir0, bx, sm = emit_tr_m4_v9(fn_name, n_ro_str=n_ro_str)
    ir1, _ = _patch_prefetch_wT_across_sync(_patch_bst4_to_fhff(ir0))
    if use_optsize:
        ir1 = _add_optsize(ir1)
    return ir1, bx, sm


def emit_tr_m2k4m4_n1_v10(fn_name: str = "tr_m2k4m4_n1_v10") -> Tuple[str, int, int]:
    """1-Block `N == 1` fused `m2->k4->m4` + `fhff.bst4.src012` + `wT` prefetch + `optsize` (`111r / 0B spill`)."""
    ir0, bx, sm = emit_tr_m2k4m4_n1_v9(fn_name)
    ir1, _ = _patch_prefetch_wT_across_sync(_patch_bst4_to_fhff(ir0))
    return _add_optsize(ir1), bx, sm


def emit_tr_m2k4m4_coop_v10(fn_name: str = "tr_m2k4m4_coop_v10") -> Tuple[str, int, int]:
    """Cooperative `2 <= N <= 16` fused `m2->k4->m4` + `fhff.bst4.src012` + `wT` prefetch + `optsize` (`98r / 0B spill`)."""
    ir0, bx, sm = emit_tr_m2k4m4_coop_v9(fn_name)
    ir1, _ = _patch_prefetch_wT_across_sync(_patch_bst4_to_fhff(ir0))
    return _add_optsize(ir1), bx, sm


def emit_tr_k6_tc_h16_v10(fn_name: str = "tr_k6_tc_h16", use_optsize: bool = True) -> Tuple[str, int, int]:
    """1-Barrier 512t (`H = 16`, 16 warps, `66r / 0B spill`, `21,632 B` SMEM) Tensor Core TF32 `k6`."""
    bx = 512
    smem_bytes = 5408 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32>, <8 x i32>, <8 x i32>, i32, i32, i32) #1")
    ir.decl("declare <4 x i32> @llvm.musa.tfmma.m16n8k8.mma(<4 x i32>, <2 x i32>, <4 x i32>, i32, i32, i32) #1")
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
    wid = ir.ilshr(tid, "5")
    lane = ir.iand(tid, "31")
    zero = f32_lit(0.0)
    Eh64 = ir.sext64("%E_half")
    st_mask = ir.isub("%n_stripes", "1")
    st_off = ir.imul(ir.zext64(ir.iand(bid, st_mask)), "1232", "i64")
    bH = ir.ishl(bid, "4")

    def st_s_i32(i: str, v: str) -> None:
        p = ir.tmp("si32p")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  store i32 {v}, ptr addrspace(3) {p}, align 4")

    def ld_s_i32(i: str) -> str:
        p = ir.tmp("li32p")
        v = ir.tmp("li32v")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4")
        return v

    def st_s4(base_i: str, v4: list[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = ir.tmp("sp4")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def pack_vi(vals: list[str]) -> str:
        cur = "undef"
        for k, v in enumerate(vals):
            nt = ir.tmp("pv")
            ir.emit(f"  {nt} = insertelement <{len(vals)} x i32> {cur}, i32 {v}, i32 {k}")
            cur = nt
        return cur

    def unpack_vf(vi: str, n: int) -> list[str]:
        vf = ir.tmp("uvf")
        ir.emit(f"  {vf} = bitcast <{n} x i32> {vi} to <{n} x float>")
        out = []
        for k in range(n):
            e = ir.tmp("ue")
            ir.emit(f"  {e} = extractelement <{n} x float> {vf}, i32 {k}")
            out.append(e)
        return out

    def ld_s4_i(base_i: str) -> list[str]:
        sp = ir.tmp("l4p")
        v = ir.tmp("l4v")
        ir.emit(f"  {sp} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <4 x i32>, ptr addrspace(3) {sp}, align 4")
        out = []
        for k in range(4):
            e = ir.tmp("l4e")
            ir.emit(f"  {e} = extractelement <4 x i32> {v}, i32 {k}")
            out.append(e)
        return out

    def ld_s2_i(base_i: str) -> list[str]:
        sp = ir.tmp("l2p")
        v = ir.tmp("l2v")
        ir.emit(f"  {sp} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <2 x i32>, ptr addrspace(3) {sp}, align 8")
        e0 = ir.tmp("l2e0")
        e1 = ir.tmp("l2e1")
        ir.emit(f"  {e0} = extractelement <2 x i32> {v}, i32 0\n  {e1} = extractelement <2 x i32> {v}, i32 1")
        return [e0, e1]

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
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) %rad_acc, i64 {ir.iadd(st_off, idx64, 'i64')}\n  {old} = atomicrmw fadd ptr addrspace(1) {p}, float {val} monotonic, align 4")

    # Stage 1+2 fused (1 single syncthreads total): idle lanes 16..31 preload theta[0..975] + inv_f[0..15]
    hl = wid
    h = ir.iadd(bH, hl)
    pfb = ir.iadd("4832", ir.imul(hl, "36"))
    ir.emit(f"  br i1 {ir.icmp('uge', lane, '16')}, label %pl_th_c, label %w12_chk\npl_th_c:")
    lt_i = ir.iadd(ir.ishl(hl, "4"), ir.isub(lane, "16"))
    ir.emit(f"  br i1 {ir.icmp('ult', lt_i, '244')}, label %pl_th, label %w12_chk\npl_th:")
    t4 = ir.ishl(lt_i, "2")
    v4 = ir.ld_g4("%theta", ir.zext64(t4))
    st_s4(t4, v4)
    ir.emit(f"  br i1 {ir.icmp('ult', lt_i, '4')}, label %pl_inv, label %w12_chk\npl_inv:")
    st_s4(ir.iadd("976", t4), [ir.frcp(ir.sel(ir.fcmp("oeq", v4[k], zero), f32_lit(1.0), v4[k])) for k in range(4)])
    ir.emit("  br label %w12_chk\nw12_chk:")

    ir.emit(f"  br i1 {ir.icmp('slt', h, '%E_half')}, label %w12_val, label %w12_z\nw12_val:")
    h64 = ir.sext64(h)
    hec_row = ir.imul(h64, "48", "i64")
    hech_row = ir.imul(h64, "192", "i64")
    is_l16 = ir.icmp("ult", lane, "16")
    ir.emit(f"  br i1 {is_l16}, label %s1_act, label %s1_mrg\ns1_act:")
    is_s1 = ir.icmp("uge", lane, "8")
    o = ir.iand(lane, "7")
    o64 = ir.zext64(o)
    rb_v1 = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_RBF), ir.zext64(lane), "i64"), "i64"))
    drb_v1 = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DRBF), ir.zext64(lane), "i64"), "i64"))
    rh_v = ir.ld_g("%he_r", h64)
    fk_v = ir.ld_g("%theta", ir.zext64(lane))
    inv_fk = ir.frcp(ir.sel(ir.fcmp("oeq", fk_v, zero), f32_lit(1.0), fk_v))
    t_off = ir.iadd(ir.imul(lane, "17"), hl)
    ir.st_s(ir.iadd("1024", t_off), rb_v1)
    ir.st_s(ir.iadd("1296", t_off), drb_v1)
    ir.st_s(ir.iadd("1568", t_off), ir.fmul(ir.fma(rh_v, drb_v1, rb_v1), inv_fk))
    ir.st_s(ir.iadd("1840", t_off), ir.fmul(fk_v, ir.fmul(rh_v, rb_v1)))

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
    Ae, Be = zero, zero

    def _acc_ang(ch_base: int, bv: str, bdv: str, ca: str, cb: str) -> Tuple[str, str]:
        ci_off = ir.iadd(du40, ir.zext64(ir.iadd(str(ch_base), o)), "i64")
        bmv = ir.ld_g("%bm", ci_off)
        bmdv = ir.ld_g("%bmd", ci_off)
        return ir.fma(bmdv, bdv, ir.fma(bmv, bv, ca)), ir.fma(bmdv, bv, cb)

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
    ir.emit(f"  {bphi} = phi float [ {bphi0}, %s1_go ], [ {bphi_a}, %s1_ang ]\n  {bphid} = phi float [ {bphid0}, %s1_go ], [ {bphid_a}, %s1_ang ]")
    cpr = ir.fma(bphid, chi_dot, ir.fmul(bphi, chi))
    cdu = ir.fmul(bphid, ir.fmul(chi, r_dot))
    p_use = ir.sel(is_s1, ir.ld_g("%he_p1", h64, "i32", 4), ir.ld_g("%he_p0", h64, "i32", 4), "i32")
    sc = ir.ld_g("%pf", ir.zext64(ir.iadd(ir.ishl(p_use, "3"), o)))
    bg_g = ir.fmul(cpr, sc)
    bdg_g = ir.fmul(cdu, sc)
    gv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_G), o64, "i64"), "i64"))
    dgv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DG), o64, "i64"), "i64"))
    pf_off = ir.iadd(pfb, ir.iadd(ir.sel(is_s1, "20", "4", "i32"), o))
    ir.st_s(pf_off, ir.fma(cpr, gv, ir.fmul(cdu, dgv)))
    ir.st_s(ir.iadd(pf_off, "8"), cpr)
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_stp, label %s1_mrg\ns1_stp:")
    st_s_i32(ir.iadd(pfb, ir.sel(is_s1, "1", "0", "i32")), p_use)
    ir.emit("  br label %s1_mrg\ns1_sz:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_szp, label %s1_mrg\ns1_szp:")
    st_s_i32(ir.iadd(pfb, "1"), "-1")
    ir.emit("  br label %s1_mrg\ns1_mrg:")
    bg_v = ir.tmp("bgv")
    bdg_v = ir.tmp("bdgv")
    ir.emit(f"  {bg_v} = phi float [ {zero}, %w12_val ], [ {bg_g}, %s1_m ], [ {bg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ]")
    ir.emit(f"  {bdg_v} = phi float [ {zero}, %w12_val ], [ {bdg_g}, %s1_m ], [ {bdg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ]")
    bg_s = ir.fadd(bg_v, ir.shfl_xor_f32(bg_v, 8))
    bdg_s = ir.fadd(bdg_v, ir.shfl_xor_f32(bdg_v, 8))
    bg_arr = [ir.shfl_idx_f32(bg_s, str(oi)) for oi in range(8)]
    bdg_arr = [ir.shfl_idx_f32(bdg_s, str(oi)) for oi in range(8)]
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %st_bg, label %s2_go_chk\nst_bg:")
    bg_off = ir.iadd(ir.imul(hl, "9"), lane)
    ir.st_s(ir.iadd("4544", bg_off), bg_s)
    ir.st_s(ir.iadd("4688", bg_off), bdg_s)
    ir.emit("  br label %s2_go_chk\ns2_go_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '24')}, label %s2_go, label %s12_sync\ns2_go:")
    ch2_64 = ir.zext64(lane)
    w1_goff = ir.iadd("784", ir.ishl(ch2_64, "3", "i64"), "i64")
    w1_8 = ir.ld_g4("%theta", w1_goff) + ir.ld_g4("%theta", ir.iadd(w1_goff, "4", "i64"))
    bsw, bdsw = zero, zero
    for oi in range(8):
        bsw = ir.fma(bg_arr[oi], w1_8[oi], bsw)
        bdsw = ir.fma(bdg_arr[oi], w1_8[oi], bdsw)
    sw2, dsw2, ca1, ca2, cb1, cb2 = ld_gh8(ir.iadd(hech_row, ir.ishl(ch2_64, "3", "i64"), "i64"))
    sw_to = ir.iadd(ir.imul(lane, "17"), hl)
    ir.st_s(ir.iadd("3712", sw_to), sw2)
    ir.st_s(ir.iadd("4128", sw_to), dsw2)
    v_row = ir.iadd(ir.imul(hl, "50"), lane)
    ir.st_s(ir.iadd("2112", v_row), ir.fma(bdsw, ca2, ir.fmul(bsw, ca1)))
    ir.st_s(ir.iadd("2136", v_row), ir.fma(bdsw, cb2, ir.fmul(bsw, cb1)))
    ir.st_s(ir.iadd("2912", v_row), ir.fmul(bdsw, ca1))
    ir.st_s(ir.iadd("2936", v_row), ir.fmul(bdsw, cb1))
    ir.emit("  br label %s12_sync")

    ir.emit("w12_z:")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '24')}, label %wz24, label %s12_sync\nwz24:")
    sw_toz = ir.iadd(ir.imul(lane, "17"), hl)
    v_rowz = ir.iadd(ir.imul(hl, "50"), lane)
    ir.st_s(ir.iadd("3712", sw_toz), zero)
    ir.st_s(ir.iadd("4128", sw_toz), zero)
    ir.st_s(ir.iadd("2112", v_rowz), zero)
    ir.st_s(ir.iadd("2136", v_rowz), zero)
    ir.st_s(ir.iadd("2912", v_rowz), zero)
    ir.st_s(ir.iadd("2936", v_rowz), zero)
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '16')}, label %wz16, label %s12_sync\nwz16:")
    tz_off = ir.iadd(ir.imul(lane, "17"), hl)
    ir.st_s(ir.iadd("1024", tz_off), zero)
    ir.st_s(ir.iadd("1296", tz_off), zero)
    ir.st_s(ir.iadd("1568", tz_off), zero)
    ir.st_s(ir.iadd("1840", tz_off), zero)
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %wz8, label %s12_sync\nwz8:")
    bg_oz = ir.iadd(ir.imul(hl, "9"), lane)
    ir.st_s(ir.iadd("4544", bg_oz), zero)
    ir.st_s(ir.iadd("4688", bg_oz), zero)
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %wz0, label %s12_sync\nwz0:")
    st_s_i32(pfb, "-1")
    st_s_i32(ir.iadd(pfb, "1"), "-1")
    ir.emit("  br label %s12_sync\ns12_sync:")
    ir.syncthreads()

    # Stage 3: disjoint warps -> low registers (66r / 0B spill)
    kb_l = ir.ilshr(lane, "3")
    nb_l = ir.iand(lane, "7")
    m0_l = ir.ilshr(lane, "2")
    k0_l = ir.iand(lane, "3")
    dm_l = kb_l

    # Warps 0..2: grad_W0[16, 48] via 2x tfmma.m16n16k16
    ir.emit(f"  br i1 {ir.icmp('ult', wid, '3')}, label %s3_w0, label %s3_c1\ns3_w0:")
    a_r0 = ir.iadd(ir.imul(m0_l, "17"), ir.ishl(k0_l, "2"))
    a_r8 = ir.iadd(a_r0, str(8 * 17))
    a_rbf = pack_vi(ld_s4_i(ir.iadd("1024", a_r0)) + ld_s4_i(ir.iadd("1024", a_r8)))
    c_t16 = ir.ishl(wid, "4")
    n2 = ir.iadd(c_t16, ir.ishl(nb_l, "1"))
    b_v_r = []
    for j in range(4):
        bo = ir.iadd(ir.imul(ir.iadd(ir.ishl(kb_l, "2"), str(j)), "50"), n2)
        b_v_r += ld_s2_i(ir.iadd("2112", bo))
    aw0_1 = ir.tmp("aw01")
    ir.emit(f"  {aw0_1} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {a_rbf}, <8 x i32> {pack_vi(b_v_r)}, <8 x i32> zeroinitializer, i32 0, i32 0, i32 0)")
    a_drb = pack_vi(ld_s4_i(ir.iadd("1296", a_r0)) + ld_s4_i(ir.iadd("1296", a_r8)))
    b_vd_r = []
    for j in range(4):
        bo = ir.iadd(ir.imul(ir.iadd(ir.ishl(kb_l, "2"), str(j)), "50"), n2)
        b_vd_r += ld_s2_i(ir.iadd("2912", bo))
    aw0_2 = ir.tmp("aw02")
    ir.emit(f"  {aw0_2} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {a_drb}, <8 x i32> {pack_vi(b_vd_r)}, <8 x i32> {aw0_1}, i32 0, i32 0, i32 0)")
    w0_f = unpack_vf(aw0_2, 8)
    for g_i in range(4):
        rg = dm_l if g_i == 0 else ir.iadd(dm_l, str(4 * g_i))
        g_off = ir.iadd("16", ir.iadd(ir.imul(ir.zext64(rg), "48", "i64"), ir.zext64(n2), "i64"), "i64")
        atomic_fadd_rad(g_off, w0_f[2 * g_i])
        atomic_fadd_rad(ir.iadd(g_off, "1", "i64"), w0_f[2 * g_i + 1])
    ir.emit("  br label %done\ns3_c1:")

    # Warps 3..4: grad_W1[24, 8] via 4x tfmma.m16n8k8
    ir.emit(f"  br i1 {ir.icmp('ult', wid, '5')}, label %s3_w1, label %s3_c2\ns3_w1:")
    is_w4 = ir.icmp("eq", wid, "4")
    r_lo = ir.iadd(ir.sel(is_w4, "16", "0", "i32"), m0_l)
    r_hi = ir.iadd(r_lo, "8")
    k2 = ir.ishl(k0_l, "1")

    def ld_sw_a(base_s: int, k_off: int) -> str:
        o_lo = ir.iadd(str(base_s + k_off), ir.iadd(ir.imul(r_lo, "17"), k2))
        o_hi = ir.iadd(str(base_s + k_off), ir.iadd(ir.imul(ir.sel(is_w4, "0", r_hi, "i32"), "17"), k2))
        return pack_vi([ld_s_i32(o_lo), ld_s_i32(ir.iadd(o_lo, "1")), ir.sel(is_w4, "0", ld_s_i32(o_hi), "i32"), ir.sel(is_w4, "0", ld_s_i32(ir.iadd(o_hi, "1")), "i32")])

    def ld_bg_b(base_s: int, k_off: int) -> str:
        o0 = ir.iadd(str(base_s), ir.iadd(ir.imul(ir.iadd(str(k_off), ir.ishl(kb_l, "1")), "9"), nb_l))
        return pack_vi([ld_s_i32(o0), ld_s_i32(ir.iadd(o0, "9"))])

    cur1 = "zeroinitializer"
    for base_sw, base_bg in ((3712, 4544), (4128, 4688)):
        for k_off in (0, 8):
            nxt = ir.tmp("aw1k")
            ir.emit(f"  {nxt} = call <4 x i32> @llvm.musa.tfmma.m16n8k8.mma(<4 x i32> {ld_sw_a(base_sw, k_off)}, <2 x i32> {ld_bg_b(base_bg, k_off)}, <4 x i32> {cur1}, i32 0, i32 0, i32 0)")
            cur1 = nxt
    w1_f = unpack_vf(cur1, 4)
    r_b1 = ir.sel(is_w4, "16", "0", "i32")
    for g_i in range(4):
        rg1 = ir.iadd(r_b1, dm_l if g_i == 0 else ir.iadd(dm_l, str(4 * g_i)))
        if g_i >= 2:
            ir.emit(f"  br i1 {ir.icmp('ult', rg1, '24')}, label %wb_w1g{g_i}, label %wb_w1n{g_i}\nwb_w1g{g_i}:")
            atomic_fadd_rad(ir.iadd("784", ir.iadd(ir.imul(ir.zext64(rg1), "8", "i64"), ir.zext64(nb_l), "i64"), "i64"), w1_f[g_i])
            ir.emit(f"  br label %wb_w1n{g_i}\nwb_w1n{g_i}:")
        else:
            atomic_fadd_rad(ir.iadd("784", ir.iadd(ir.imul(ir.zext64(rg1), "8", "i64"), ir.zext64(nb_l), "i64"), "i64"), w1_f[g_i])
    ir.emit("  br label %done\ns3_c2:")

    # Warp 5: grad_freqs[16] via 3-tile tfmma.m16n16k16
    ir.emit(f"  br i1 {ir.icmp('eq', wid, '5')}, label %s3_df, label %s3_pf_chk\ns3_df:")
    r_0 = ir.ishl(nb_l, "1")
    r_1 = ir.iadd(r_0, "1")
    ir.emit("  br label %df_lp\ndf_lp:")
    tt = ir.tmp("tt")
    ttn = ir.tmp("ttn")
    sp_v = ir.tmp("spv")
    sn_v = ir.tmp("snv")
    sdp_v = ir.tmp("sdpv")
    sdn_v = ir.tmp("sdnv")
    ir.emit(f"  {tt} = phi i32 [ 0, %s3_df ], [ {ttn}, %df_b ]")
    ir.emit(f"  {sp_v} = phi <8 x i32> [ zeroinitializer, %s3_df ], [ {sn_v}, %df_b ]\n  {sdp_v} = phi <8 x i32> [ zeroinitializer, %s3_df ], [ {sdn_v}, %df_b ]")
    ir.emit(f"  br i1 {ir.icmp('ult', tt, '48')}, label %df_b, label %df_e\ndf_b:")
    b_regs = []
    for j in range(4):
        ci = ir.iadd(tt, ir.iadd(ir.ishl(kb_l, "2"), str(j)))
        b_regs.append(ld_s_i32(ir.iadd("16", ir.iadd(ir.imul(r_0, "48"), ci))))
        b_regs.append(ld_s_i32(ir.iadd("16", ir.iadd(ir.imul(r_1, "48"), ci))))
    wb_v = pack_vi(b_regs)
    c4 = ir.iadd(tt, ir.ishl(k0_l, "2"))
    vo0 = ir.iadd(ir.imul(m0_l, "50"), c4)
    vo8 = ir.iadd(vo0, str(8 * 50))
    av = pack_vi(ld_s4_i(ir.iadd("2112", vo0)) + ld_s4_i(ir.iadd("2112", vo8)))
    avd = pack_vi(ld_s4_i(ir.iadd("2912", vo0)) + ld_s4_i(ir.iadd("2912", vo8)))
    ir.emit(f"  {sn_v} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {av}, <8 x i32> {wb_v}, <8 x i32> {sp_v}, i32 0, i32 0, i32 0)")
    ir.emit(f"  {sdn_v} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {avd}, <8 x i32> {wb_v}, <8 x i32> {sdp_v}, i32 0, i32 0, i32 0)")
    ir.emit(f"  {ttn} = add nuw nsw i32 {tt}, 16\n  br label %df_lp\ndf_e:")
    sv8 = unpack_vf(sp_v, 8)
    sdv8 = unpack_vf(sdp_v, 8)
    d0c, d1c = zero, zero
    for g_i in range(4):
        hg = dm_l if g_i == 0 else ir.iadd(dm_l, str(4 * g_i))
        o_r0 = ir.iadd(ir.imul(r_0, "17"), hg)
        o_r1 = ir.iadd(ir.imul(r_1, "17"), hg)
        d0c = ir.fma(ir.fneg(ir.ld_s(ir.iadd("1840", o_r0))), sdv8[2 * g_i], ir.fma(ir.ld_s(ir.iadd("1568", o_r0)), sv8[2 * g_i], d0c))
        d1c = ir.fma(ir.fneg(ir.ld_s(ir.iadd("1840", o_r1))), sdv8[2 * g_i + 1], ir.fma(ir.ld_s(ir.iadd("1568", o_r1)), sv8[2 * g_i + 1], d1c))
    s0 = ir.fadd(d0c, ir.shfl_xor_f32(d0c, 8))
    s0 = ir.fadd(s0, ir.shfl_xor_f32(s0, 16))
    s1 = ir.fadd(d1c, ir.shfl_xor_f32(d1c, 8))
    s1 = ir.fadd(s1, ir.shfl_xor_f32(s1, 16))
    ir.emit(f"  br i1 {ir.icmp('eq', dm_l, '0')}, label %wb_df_st, label %done\nwb_df_st:")
    atomic_fadd_rad(ir.zext64(r_0), s0)
    atomic_fadd_rad(ir.zext64(r_1), s1)
    ir.emit("  br label %done\ns3_pf_chk:")

    # Warps 6..15 (320t): loop-free pf3 for all K <= 4 (P <= 16 -> P*16 <= 256 <= 320)
    t_pf = ir.isub(tid, "192")
    p8 = ir.ishl("%P", "3")
    p16 = ir.ishl("%P", "4")
    ir.emit(f"  br i1 {ir.icmp('slt', t_pf, p16)}, label %s3_pf, label %done\ns3_pf:")
    is_sh = ir.icmp("sge", t_pf, p8)
    rem = ir.sel(is_sh, ir.isub(t_pf, p8), t_pf, "i32")
    p_t = ir.ilshr(rem, "3")
    o_t = ir.iand(rem, "7")
    off_p0 = ir.iadd(ir.sel(is_sh, "12", "4", "i32"), o_t)
    off_p1 = ir.iadd(ir.sel(is_sh, "28", "20", "i32"), o_t)
    ir.emit("  br label %pf_lp\npf_lp:")
    ph = ir.tmp("ph")
    phn = ir.tmp("phn")
    pfp = ir.tmp("pfp")
    pfn = ir.tmp("pfn")
    ir.emit(f"  {ph} = phi i32 [ 0, %s3_pf ], [ {phn}, %pf_b ]\n  {pfp} = phi float [ {zero}, %s3_pf ], [ {pfn}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('ult', ph, '16')}, label %pf_b, label %pf_e\npf_b:")
    acc_p = pfp
    hbu_p = ir.iadd("4832", ir.imul(ph, "36"))
    for u in range(4):
        hbp = hbu_p if u == 0 else ir.iadd(hbu_p, str(u * 36))
        m0p = ir.icmp("eq", ld_s_i32(hbp), p_t)
        m1p = ir.icmp("eq", ld_s_i32(ir.iadd(hbp, "1")), p_t)
        acc_p = ir.fadd(acc_p, ir.fadd(ir.sel(m0p, ir.ld_s(ir.iadd(hbp, off_p0)), zero), ir.sel(m1p, ir.ld_s(ir.iadd(hbp, off_p1)), zero)))
    ir.emit(f"  {pfn} = fadd float {acc_p}, {zero}\n  {phn} = add nuw nsw i32 {ph}, 4\n  br label %pf_lp\npf_e:")
    ir.emit(f"  br i1 {ir.fcmp('one', pfp, zero)}, label %pf_st, label %done\npf_st:")
    atomic_fadd_rad(ir.iadd("976", ir.zext64(ir.iadd(ir.sel(is_sh, "128", "0", "i32"), rem)), "i64"), pfp)
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    ir_txt = ir.finish()
    if use_optsize:
        ir_txt = _add_optsize(ir_txt)
    return ir_txt, bx, smem_bytes


def _emit_tr_k5c_tc_v2(fn_name: str, sp_k: int = 16, pad_a: int = 17) -> Tuple[str, int, int]:
    """51-block matrix-tile Tensor Core TF32 `k5c` (`tfmma.m16n16k16`, `sp_k=16` single-pass for all `N <= 128`)."""
    assert sp_k == 16
    bx = 512
    a_sm_base = sp_k * 512
    smem_bytes = (a_sm_base + sp_k * 16 * pad_a) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32>, <8 x i32>, <8 x i32>, i32, i32, i32) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) %theta",
        "ptr addrspace(1) readonly %desc", "ptr addrspace(1) readonly %desc_dot",
        "ptr addrspace(1) readonly %fc", "ptr addrspace(1) readonly %dfc",
        "ptr addrspace(1) readonly %scalars",
        "ptr addrspace(1) %grad", "ptr addrspace(1) writeonly %wT",
        "ptr addrspace(1) %adam_m", "ptr addrspace(1) %adam_v",
        "i32 %N", "i32 %N_frame",
        "i32 %do_adam", "float %lr", "float %b1", "float %b2", "float %inv_bc1", "float %inv_bc2", "float %eps",
    ], maxntidx=bx)

    tid = ir.tid_x()
    bid = ir.ctaid_x()
    wid = ir.ilshr(tid, "5")
    lane = ir.iand(tid, "31")
    zero = f32_lit(0.0)
    om_b1 = ir.fsub(f32_lit(1.0), "%b1")
    om_b2 = ir.fsub(f32_lit(1.0), "%b2")
    lr_bc1 = ir.fmul("%lr", "%inv_bc1")

    def pack_vi(vals: list[str]) -> str:
        cur = "undef"
        for k, v in enumerate(vals):
            nt = ir.tmp("pv")
            ir.emit(f"  {nt} = insertelement <{len(vals)} x i32> {cur}, i32 {v}, i32 {k}")
            cur = nt
        return cur

    def unpack_vf(vi: str) -> list[str]:
        vf = ir.tmp("uvf")
        ir.emit(f"  {vf} = bitcast <8 x i32> {vi} to <8 x float>")
        out = []
        for k in range(8):
            e = ir.tmp("ue")
            ir.emit(f"  {e} = extractelement <8 x float> {vf}, i32 {k}")
            out.append(e)
        return out

    def ld_g2_i(ptr: str, idx64: str) -> Tuple[str, str]:
        p = ir.tmp("lg2p")
        v = ir.tmp("lg2v")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n  {v} = load <2 x i32>, ptr addrspace(1) {p}, align 8")
        e0 = ir.tmp("e0")
        e1 = ir.tmp("e1")
        ir.emit(f"  {e0} = extractelement <2 x i32> {v}, i32 0\n  {e1} = extractelement <2 x i32> {v}, i32 1")
        return e0, e1

    def ld_s4_i(idx_i32: str) -> list[str]:
        p = ir.tmp("ls4p")
        v = ir.tmp("ls4v")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {idx_i32}\n  {v} = load <4 x i32>, ptr addrspace(3) {p}, align 4")
        out = []
        for k in range(4):
            e = ir.tmp("s4e")
            ir.emit(f"  {e} = extractelement <4 x i32> {v}, i32 {k}")
            out.append(e)
        return out

    def st_s2(idx_i32: str, v0: str, v1: str) -> None:
        t0 = ir.tmp("ss0")
        t1 = ir.tmp("ss1")
        p = ir.tmp("ssp")
        ir.emit(
            f"  {t0} = insertelement <2 x float> undef, float {v0}, i32 0\n"
            f"  {t1} = insertelement <2 x float> {t0}, float {v1}, i32 1\n"
            f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {idx_i32}\n"
            f"  store <2 x float> {t1}, ptr addrspace(3) {p}, align 8"
        )

    def emit_adam1(idx64: str, gv: str) -> str:
        m = ir.fma(om_b1, gv, ir.fmul("%b1", ir.ld_g("%adam_m", idx64)))
        v = ir.fma(om_b2, ir.fmul(gv, gv), ir.fmul("%b2", ir.ld_g("%adam_v", idx64)))
        ir.st_g("%adam_m", idx64, m)
        ir.st_g("%adam_v", idx64, v)
        th = ir.fsub(ir.ld_g("%theta", idx64), ir.fmul(ir.fmul(lr_bc1, m), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v, "%inv_bc2")), "%eps"))))
        ir.st_g("%theta", idx64, th)
        return th

    is_w0 = ir.icmp("slt", bid, "15")
    is_w1 = ir.icmp("slt", bid, "33")
    loc = ir.sel(is_w0, bid, ir.sel(is_w1, ir.isub(bid, "15"), ir.isub(bid, "33"), "i32"), "i32")
    tr = ir.tmp("tr")
    tc = ir.tmp("tc")
    ir.emit(f"  {tr} = udiv i32 {loc}, 3\n  {tc} = urem i32 {loc}, 3")
    r_base = ir.ishl(tr, "4")
    c_base = ir.ishl(tc, "5")
    R_max = ir.sel(is_w0, "70", "96", "i32")
    p_ptr = ir.sel(is_w0, "%desc", "%fc", "ptr addrspace(1)")
    pd_ptr = ir.sel(is_w0, "%desc_dot", "%dfc", "ptr addrspace(1)")
    p_off = ir.sel(is_w0, "0", ir.sel(is_w1, "0", str(3 * 96), "i32"), "i32")
    pd_off = ir.sel(is_w0, "0", ir.sel(is_w1, "0", str(1 * 96), "i32"), "i32")
    q_off = ir.sel(is_w0, str(3 * 96), ir.sel(is_w1, str(5 * 96), str(7 * 96), "i32"), "i32")
    qd_off = ir.sel(is_w0, str(4 * 96), ir.sel(is_w1, str(6 * 96), str(8 * 96), "i32"), "i32")
    g_off = ir.sel(is_w0, str(OFF_W0), ir.sel(is_w1, str(OFF_W1), str(OFF_W2), "i32"), "i32")
    p_stride = ir.sel(is_w0, "72", "864", "i64")

    is_kw = ir.icmp("ult", wid, str(sp_k))
    ir.emit(f"  br i1 {is_kw}, label %kw_ent, label %sm_s\nkw_ent:")

    t_a = ir.ilshr(lane, "2")
    rg = ir.iand(lane, "3")
    r_loc4 = ir.ishl(rg, "2")
    r_ag4 = ir.iadd(r_base, r_loc4)
    r_ok4 = ir.icmp("slt", r_ag4, R_max)
    ap_col4 = ir.zext64(ir.iadd(p_off, r_ag4))
    ad_col4 = ir.zext64(ir.iadd(pd_off, r_ag4))

    a_wb = ir.iadd(str(a_sm_base), ir.imul(wid, str(16 * pad_a)))
    a_st_p0 = ir.iadd(a_wb, ir.iadd(ir.imul(r_loc4, str(pad_a)), t_a))
    a_st_d0 = ir.iadd(a_st_p0, "8")

    a_rd0 = ir.iadd(a_wb, ir.iadd(ir.imul(t_a, str(pad_a)), r_loc4))
    a_rd8 = ir.iadd(a_rd0, str(8 * pad_a))

    kb = ir.ilshr(lane, "3")
    nb = ir.iand(lane, "7")
    n2 = ir.ishl(nb, "1")
    is_du_b = ir.icmp("uge", kb, "2")
    b_t0 = ir.ishl(ir.iand(kb, "1"), "2")
    b_qbase = ir.sel(is_du_b, qd_off, q_off, "i32")
    b_c0_col = ir.zext64(ir.iadd(b_qbase, ir.iadd(c_base, n2)))
    b_c1_col = ir.iadd(b_c0_col, "16", "i64")

    i_init = ir.ishl(wid, "3")
    i_step = str(sp_k * 8)
    ir.emit("  br label %klp\nklp:")
    i0 = ir.tmp("i0")
    i0n = ir.tmp("i0n")
    c0_p = ir.tmp("c0p")
    c0_n = ir.tmp("c0n")
    c1_p = ir.tmp("c1p")
    c1_n = ir.tmp("c1n")
    ir.emit(f"  {i0} = phi i32 [ {i_init}, %kw_ent ], [ {i0n}, %ald_dn ]")
    ir.emit(f"  {c0_p} = phi <8 x i32> [ zeroinitializer, %kw_ent ], [ {c0_n}, %ald_dn ]")
    ir.emit(f"  {c1_p} = phi <8 x i32> [ zeroinitializer, %kw_ent ], [ {c1_n}, %ald_dn ]")
    ir.emit(f"  br i1 {ir.icmp('slt', i0, '%N')}, label %klp_b, label %klp_e\nklp_b:")

    at = ir.iadd(i0, t_a)
    aok = ir.iand(r_ok4, ir.icmp("slt", at, "%N"), "i1")
    ir.emit(f"  br i1 {aok}, label %ald_go, label %ald_z\nald_go:")
    arow = ir.imul(ir.sext64(at), p_stride, "i64")
    ap4 = ir.ld_g4(p_ptr, ir.iadd(arow, ap_col4, "i64"))
    ad4 = ir.ld_g4(pd_ptr, ir.iadd(arow, ad_col4, "i64"))
    for j in range(4):
        ir.st_s(a_st_p0 if j == 0 else ir.iadd(a_st_p0, str(j * pad_a)), ap4[j])
        ir.st_s(a_st_d0 if j == 0 else ir.iadd(a_st_d0, str(j * pad_a)), ad4[j])
    ir.emit("  br label %ald_dn\nald_z:")
    for j in range(4):
        ir.st_s(a_st_p0 if j == 0 else ir.iadd(a_st_p0, str(j * pad_a)), zero)
        ir.st_s(a_st_d0 if j == 0 else ir.iadd(a_st_d0, str(j * pad_a)), zero)
    ir.emit("  br label %ald_dn\nald_dn:")

    A_frag = pack_vi(ld_s4_i(a_rd0) + ld_s4_i(a_rd8))
    b0_v, b1_v = [], []
    for j in range(4):
        bt = ir.iadd(i0, ir.iadd(b_t0, str(j)) if j > 0 else b_t0)
        bok = ir.icmp("slt", bt, "%N")
        bt_s = ir.sel(bok, bt, "0", "i32")
        row_q = ir.imul(ir.sext64(bt_s), "864", "i64")
        x0, x1 = ld_g2_i("%dfc", ir.iadd(row_q, b_c0_col, "i64"))
        y0, y1 = ld_g2_i("%dfc", ir.iadd(row_q, b_c1_col, "i64"))
        b0_v.append(ir.sel(bok, x0, "0", "i32"))
        b0_v.append(ir.sel(bok, x1, "0", "i32"))
        b1_v.append(ir.sel(bok, y0, "0", "i32"))
        b1_v.append(ir.sel(bok, y1, "0", "i32"))
    B0_frag = pack_vi(b0_v)
    B1_frag = pack_vi(b1_v)

    ir.emit(f"  {c0_n} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {A_frag}, <8 x i32> {B0_frag}, <8 x i32> {c0_p}, i32 0, i32 0, i32 0)")
    ir.emit(f"  {c1_n} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {A_frag}, <8 x i32> {B1_frag}, <8 x i32> {c1_p}, i32 0, i32 0, i32 0)")
    ir.emit(f"  {i0n} = add nuw nsw i32 {i0}, {i_step}\n  br label %klp\nklp_e:")

    c0_f = unpack_vf(c0_p)
    c1_f = unpack_vf(c1_p)
    w_sbase = ir.ishl(wid, "9")
    for g in range(4):
        m_i = kb if g == 0 else ir.iadd(kb, str(4 * g))
        row_s = ir.iadd(w_sbase, ir.iadd(ir.ishl(m_i, "5"), n2))
        st_s2(row_s, c0_f[2 * g], c0_f[2 * g + 1])
        st_s2(ir.iadd(row_s, "16"), c1_f[2 * g], c1_f[2 * g + 1])
    ir.emit("  br label %sm_s\nsm_s:")
    ir.syncthreads()

    fwd_base = ir.sel(is_w0, str(WTH_W0), ir.sel(is_w1, str(WTH_W1), str(WTH_W2), "i32"), "i32")
    trn_base = ir.sel(is_w0, str(WTH_W0T), ir.sel(is_w1, str(WTH_W1T), str(WTH_W2T), "i32"), "i32")
    ty = ir.ilshr(tid, "5")
    tx = ir.iand(tid, "31")
    row = ir.iadd(r_base, ty)
    col = ir.iadd(c_base, tx)
    vs = [ir.ld_s(tid if gi == 0 else ir.iadd(str(gi * 512), tid)) for gi in range(sp_k)]
    while len(vs) > 1:
        vs = [ir.fadd(vs[k], vs[k + 1]) for k in range(0, len(vs), 2)]
    tot = vs[0]
    ok_r = ir.icmp("slt", row, R_max)
    ir.emit(f"  br i1 {ok_r}, label %ad_go_0, label %ad_z_0\nad_go_0:")
    idx_g = ir.iadd(ir.zext64(g_off), ir.iadd(ir.imul(ir.zext64(row), "96", "i64"), ir.zext64(col), "i64"), "i64")
    th_v = emit_adam1(idx_g, tot)
    hv = ir.tmp("hv")
    ir.emit(f"  {hv} = fptrunc float {th_v} to half")
    fl = ir.ior(ir.ishl(ir.iand(col, "3"), "3"), ir.iand(ir.ilshr(row, "2"), "7"), "i32")
    floc = ir.iadd(ir.iadd(ir.imul(ir.ilshr(col, "2"), "384"), ir.ishl(ir.ilshr(row, "5"), "7")), ir.iadd(ir.ishl(fl, "2"), ir.iand(row, "3")))
    pf = ir.tmp("pwf")
    ir.emit(f"  {pf} = getelementptr half, ptr addrspace(1) %wT, i64 {ir.zext64(ir.iadd(fwd_base, floc))}\n  store half {hv}, ptr addrspace(1) {pf}, align 2")
    tl = ir.ior(ir.ishl(ir.iand(row, "3"), "3"), ir.iand(ir.ilshr(col, "2"), "7"), "i32")
    tloc = ir.iadd(ir.iadd(ir.imul(ir.ilshr(row, "2"), "384"), ir.ishl(ir.ilshr(col, "5"), "7")), ir.iadd(ir.ishl(tl, "2"), ir.iand(col, "3")))
    pt = ir.tmp("pwt")
    ir.emit(f"  {pt} = getelementptr half, ptr addrspace(1) %wT, i64 {ir.zext64(ir.iadd(trn_base, tloc))}\n  store half {hv}, ptr addrspace(1) {pt}, align 2")
    ir.emit("  br label %ad_dn_0\nad_z_0:\n  br label %ad_dn_0\nad_dn_0:\n  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), bx, smem_bytes


def _emit_tr_k5v_f4(fn_name: str = "tr_k5v_f4") -> str:
    """2-block 1024t zero-SMEM zero-barrier 128-bit `float4` `sp=16` vector grad+Adam (`b0/b1/b2/w3/b3`)."""
    ir = MtgpuIR(fn_name)
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) %theta",
        "ptr addrspace(1) readonly %desc", "ptr addrspace(1) readonly %desc_dot",
        "ptr addrspace(1) readonly %fc", "ptr addrspace(1) readonly %dfc",
        "ptr addrspace(1) readonly %scalars",
        "ptr addrspace(1) %grad", "ptr addrspace(1) writeonly %wT",
        "ptr addrspace(1) %adam_m", "ptr addrspace(1) %adam_v",
        "i32 %N", "i32 %N_frame",
        "i32 %do_adam", "float %lr", "float %b1", "float %b2", "float %inv_bc1", "float %inv_bc2", "float %eps",
    ], maxntidx=1024)
    tid = ir.tid_x()
    vbid = ir.ctaid_x()
    om_b1 = ir.fsub(f32_lit(1.0), "%b1")
    om_b2 = ir.fsub(f32_lit(1.0), "%b2")
    lr_bc1 = ir.fmul("%lr", "%inv_bc1")

    def ld_g4_v(ptr: str, idx64: str) -> str:
        p = ir.tmp("gp4")
        v = ir.tmp("gv4")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
        return v

    def st_g4(ptr: str, idx64: str, vs: list[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("p4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {vs[k]}, i32 {k}")
            t = nt
        p = ir.tmp("sg4")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n  store <4 x float> {t}, ptr addrspace(1) {p}, align 16")

    def shfl_sum16(v: str) -> str:
        v = ir.fadd(v, ir.shfl_xor_f32(v, 1))
        v = ir.fadd(v, ir.shfl_xor_f32(v, 2))
        v = ir.fadd(v, ir.shfl_xor_f32(v, 4))
        return ir.fadd(v, ir.shfl_xor_f32(v, 8))

    def adam4(idx64: str, gs: list[str]) -> None:
        mo = ir.ld_g4("%adam_m", idx64)
        vo = ir.ld_g4("%adam_v", idx64)
        to = ir.ld_g4("%theta", idx64)
        mn, vn, tn = [], [], []
        for k in range(4):
            m = ir.fma(om_b1, gs[k], ir.fmul("%b1", mo[k]))
            v = ir.fma(om_b2, ir.fmul(gs[k], gs[k]), ir.fmul("%b2", vo[k]))
            t = ir.fsub(to[k], ir.fmul(ir.fmul(lr_bc1, m), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v, "%inv_bc2")), "%eps"))))
            mn.append(m)
            vn.append(v)
            tn.append(t)
        st_g4("%adam_m", idx64, mn)
        st_g4("%adam_v", idx64, vn)
        st_g4("%theta", idx64, tn)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '768')}, label %v_act, label %v_b3c\nv_act:")
    grp = ir.ilshr(tid, "4")
    l16 = ir.iand(tid, "15")
    is_hi = ir.icmp("uge", grp, "24")
    c4 = ir.ishl(ir.sel(is_hi, ir.isub(grp, "24"), grp, "i32"), "2")
    c4_64 = ir.zext64(c4)
    is_vb0 = ir.icmp("eq", vbid, "0")
    is_w3 = ir.iand(ir.icmp("ne", vbid, "0"), is_hi, "i1")
    dfc_slot = ir.sel(is_vb0, ir.sel(is_hi, str(5 * 96), str(3 * 96), "i32"), ir.sel(is_hi, str(2 * 96), str(7 * 96), "i32"), "i32")
    g_base = ir.sel(is_vb0, ir.sel(is_hi, str(OFF_B1), str(OFF_B0), "i32"), ir.sel(is_hi, str(OFF_W3), str(OFF_B2), "i32"), "i32")
    dfc_col = ir.iadd(ir.zext64(dfc_slot), c4_64, "i64")
    fc_col = ir.iadd(str(6 * 96), c4_64, "i64")
    g_idx64 = ir.iadd(ir.zext64(g_base), c4_64, "i64")
    gE_0 = ir.ld_g("%scalars", "0")

    ir.emit(f"  br i1 {is_w3}, label %w3_lp, label %bi_lp\nbi_lp:")
    ib = ir.tmp("ib")
    ibn = ir.tmp("ibn")
    ab = ir.tmp("ab")
    abn = ir.tmp("abn")
    ir.emit(f"  {ib} = phi i32 [ {l16}, %v_act ], [ {ibn}, %bi_b ]\n  {ab} = phi <4 x float> [ zeroinitializer, %v_act ], [ {abn}, %bi_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ib, '%N')}, label %bi_b, label %v_red\nbi_b:")
    dv4 = ld_g4_v("%dfc", ir.iadd(ir.imul(ir.sext64(ib), "864", "i64"), dfc_col, "i64"))
    ir.emit(f"  {abn} = fadd <4 x float> {ab}, {dv4}\n  {ibn} = add nuw nsw i32 {ib}, 16\n  br label %bi_lp")

    ir.emit("w3_lp:")
    iw = ir.tmp("iw")
    iwn = ir.tmp("iwn")
    aw = ir.tmp("aw")
    awn = ir.tmp("awn")
    ir.emit(f"  {iw} = phi i32 [ {l16}, %v_act ], [ {iwn}, %w3_b ]\n  {aw} = phi <4 x float> [ zeroinitializer, %v_act ], [ {awn}, %w3_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', iw, '%N')}, label %w3_b, label %v_red\nw3_b:")
    i864 = ir.imul(ir.sext64(iw), "864", "i64")
    fv4 = ld_g4_v("%fc", ir.iadd(i864, fc_col, "i64"))
    dv4w = ld_g4_v("%dfc", ir.iadd(i864, dfc_col, "i64"))
    t_w3 = ir.tmp("tw3")
    ir.emit(f"  {t_w3} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {gE_0}, <4 x float> {fv4}, <4 x float> {aw})")
    ir.emit(f"  {awn} = fadd <4 x float> {t_w3}, {dv4w}\n  {iwn} = add nuw nsw i32 {iw}, 16\n  br label %w3_lp")

    ir.emit("v_red:")
    acc_v = ir.tmp("accv")
    ir.emit(f"  {acc_v} = phi <4 x float> [ {ab}, %bi_lp ], [ {aw}, %w3_lp ]")
    gs = []
    for k in range(4):
        ek = ir.tmp(f"ek{k}")
        ir.emit(f"  {ek} = extractelement <4 x float> {acc_v}, i32 {k}")
        gs.append(shfl_sum16(ek))
    ir.emit(f"  br i1 {ir.icmp('eq', l16, '0')}, label %v_st, label %done\nv_st:")
    adam4(g_idx64, gs)
    ir.emit("  br label %done\nv_b3c:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('eq', vbid, '1'), ir.icmp('eq', tid, '768'), 'i1')}, label %v_b3, label %done\nv_b3:")
    gb3 = ir.ld_g("%scalars", "11")
    am3 = ir.fma(om_b1, gb3, ir.fmul("%b1", ir.ld_g("%adam_m", str(OFF_B3))))
    av3 = ir.fma(om_b2, ir.fmul(gb3, gb3), ir.fmul("%b2", ir.ld_g("%adam_v", str(OFF_B3))))
    ir.st_g("%adam_m", str(OFF_B3), am3)
    ir.st_g("%adam_v", str(OFF_B3), av3)
    th3 = ir.fsub(ir.ld_g("%theta", str(OFF_B3)), ir.fmul(ir.fmul(lr_bc1, am3), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(av3, "%inv_bc2")), "%eps"))))
    ir.st_g("%theta", str(OFF_B3), th3)
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish()


def _patch_k7_hoist_t01(ir_txt: str) -> str:
    """Hoist `ld_g4("%pf", PF_OFF_T0/T1)` above `par4_ld_zero_rad4` in `p0_pf:` to overlap 2nd DRAM RTT."""
    m = re.search(
        r"(p0_pf:\n(.*?)  br i1 %\S+, label %lz0_l0, label %lz0_m\n)(.*?)(p0_bl:\n)(.*?)(  br label %s1_sync\ns1_sync:)",
        ir_txt, re.S,
    )
    assert m, "p0_pf..p0_bl not found"
    head_p0, pre_lz, mid_lz, p0_bl_lbl, bl_body, tail_sync = m.groups()
    m_tv = re.search(
        r"((?:  %\S+ = [^\n]+\n)*?  (%\S+) = getelementptr float, ptr addrspace\(1\) %pf, i64 %\S+\n"
        r"  (%\S+) = load <4 x float>, ptr addrspace\(1\) \2, align 16\n"
        r"(?:  %\S+ = extractelement <4 x float> \3, i32 [0-3]\n){4})",
        bl_body,
    )
    assert m_tv, "PF_T0/T1 load not found in p0_bl"
    m_stbp = re.search(
        r"(p0_stbp:\n.*?store <4 x float> %\S+, ptr addrspace\(3\) %\S+, align 16\n)"
        r"(  (%\S+) = icmp uge i32 (%\S+), 32\n"
        r"  %\S+ = and i32 \4, 31\n"
        r"  (%\S+) = shl [^\n]+\n"
        r"  (%\S+) = lshr i32 \5, 3\n"
        r"  (%\S+) = and i32 \5, 7\n"
        r"  (%\S+) = icmp slt i32 \6, (%\S+)\n"
        r"  br i1 \8, label %p0_bl, label %s1_sync\n)",
        mid_lz, re.S,
    )
    assert m_stbp, "p0_stbp index defs not found"
    _, idx_defs, _, _, _, _, _, p_ok, _ = m_stbp.groups()
    l4_pf = re.search(r"  (%\S+) = and i32 %\S+, 3\n", pre_lz).group(1)
    idx_arith = "\n".join(idx_defs.splitlines()[:-1]) + "\n"
    tv_vars = re.findall(r"  (%\S+) = extractelement <4 x float> %\S+, i32 [0-3]", m_tv.group(1))
    assert len(tv_vars) == 4
    hoist_blk = (
        f"  %htv_l0 = icmp eq i32 {l4_pf}, 0\n"
        + idx_arith
        + f"  %htv_ok = and i1 {p_ok}, %htv_l0\n"
        + "  br i1 %htv_ok, label %htv_ld, label %htv_m\nhtv_ld:\n"
        + m_tv.group(1)
        + "  br label %htv_m\nhtv_m:\n"
        + "".join(f"  %htv_p{k} = phi float [ {old_tv}, %htv_ld ], [ 0x0000000000000000, %p0_pf ]\n" for k, old_tv in enumerate(tv_vars))
    )
    i_br = head_p0.rindex("  br i1 ")
    new_head = head_p0[:i_br] + hoist_blk + head_p0[i_br:]
    new_mid = mid_lz.replace(", %p0_pf ]", ", %htv_m ]").replace(idx_defs, f"  br i1 {p_ok}, label %p0_bl, label %s1_sync\n", 1)
    new_bl = bl_body.replace(m_tv.group(1), "", 1)
    for k, old_tv in enumerate(tv_vars):
        new_bl = new_bl.replace(old_tv, f"%htv_p{k}")
    return ir_txt[:m.start()] + new_head + new_mid + p0_bl_lbl + new_bl + tail_sync + ir_txt[m.end():]


def _patch_k7_preload_te_mv(ir_txt: str, cur_sm_floats: int) -> Tuple[str, int]:
    """Preload `adam_m/v[OFF_TE]` (32 floats) into SMEM during Stage 1 `p0_ote:` to hide Stage 3 DRAM stall."""
    sm_m = cur_sm_floats
    sm_v = cur_sm_floats + 32
    m_ote = re.search(
        r"(p0_ote:\n.*?store float %\S+, ptr addrspace\(3\) %\S+, align 4\n)(  %\S+ = icmp ult i32 (%\S+), 16\n)",
        ir_txt, re.S,
    )
    assert m_ote, "p0_ote not found"
    tsw = m_ote.group(3)
    sub = MtgpuIR("temv")
    sub.begin_kernel("temv", [], maxntidx=1024)
    sub._id = 199000
    idx = sub.iadd(str(OFF_TE), sub.zext64(tsw), "i64")
    sub.st_s(sub.iadd(str(sm_m), tsw), sub.ld_g("%adam_m", idx))
    sub.st_s(sub.iadd(str(sm_v), tsw), sub.ld_g("%adam_v", idx))
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    out = ir_txt[:m_ote.start(2)] + snip + ir_txt[m_ote.start(2):]

    m_wb = re.search(r"te_wb:\n(.*?)s3_sync:\n", out, re.S)
    assert m_wb, "te_wb not found"
    seg = m_wb.group(1)
    lte = re.search(r"add i32 2560, (%\S+)", seg).group(1)
    seg, nm = re.subn(
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %adam_m, i64 %\S+\n  (%\S+) = load float, ptr addrspace\(1\) \1, align 4",
        f"  %tem_i = add nuw nsw i32 {sm_m}, {lte}\n  %tem_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %tem_i\n  \\2 = load float, ptr addrspace(3) %tem_p, align 4",
        seg, count=1,
    )
    seg, nv = re.subn(
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %adam_v, i64 %\S+\n  (%\S+) = load float, ptr addrspace\(1\) \1, align 4",
        f"  %tev_i = add nuw nsw i32 {sm_v}, {lte}\n  %tev_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %tev_i\n  \\2 = load float, ptr addrspace(3) %tev_p, align 4",
        seg, count=1,
    )
    assert nm == 1 and nv == 1
    return out[:m_wb.start(1)] + seg + out[m_wb.end(1):], cur_sm_floats + 64


def _patch_k7_fast_ro16(ir_txt: str) -> str:
    """Vectorize `p0_ted:` 16-stripe `%ro_acc[40..71]` reduction+zero to 32t x 128-bit `ld_g4/st_g4`."""
    m = re.search(r"p0_tedc:\n(.*?)p0_pf:\n", ir_txt, re.S)
    assert m, "p0_tedc not found"
    tsw = re.search(r"icmp uge i32 (%\S+), 64", m.group(1))
    if not tsw:
        return ir_txt
    tsw_v = tsw.group(1)
    sub = MtgpuIR("fro16")
    sub.begin_kernel("fro16", [], maxntidx=1024)
    sub._id = 199500
    zero = f32_lit(0.0)
    sub.emit(f"  br i1 {sub.iand(sub.icmp('uge', tsw_v, '64'), sub.icmp('ult', tsw_v, '96'), 'i1')}, label %p0_ted, label %s1_sync\np0_ted:")
    tr = sub.isub(tsw_v, "64")
    gt = sub.ilshr(tr, "2")
    l4 = sub.iand(tr, "3")
    o4 = sub.ishl(gt, "2")
    b64 = sub.iadd("40", sub.zext64(o4), "i64")
    acc = [zero, zero, zero, zero]
    for j in range(4):
        si = sub.iadd(sub.ishl(l4, "2"), str(j)) if j > 0 else sub.ishl(l4, "2")
        pi = sub.iadd(b64, sub.imul(sub.zext64(si), "72", "i64"), "i64")
        vv = sub.ld_g4("%ro_acc", pi)
        gp = sub.tmp("zp")
        sub.emit(f"  {gp} = getelementptr float, ptr addrspace(1) %ro_acc, i64 {pi}\n  store <4 x float> zeroinitializer, ptr addrspace(1) {gp}, align 16")
        acc = [vv[k] if j == 0 else sub.fadd(acc[k], vv[k]) for k in range(4)]
    vr = [sub.shfl_sum4(acc[k]) for k in range(4)]
    sub.emit(f"  br i1 {sub.icmp('eq', l4, '0')}, label %p0_ted_st, label %s1_sync\np0_ted_st:")
    t = "undef"
    for k in range(4):
        nt = sub.tmp("v4")
        sub.emit(f"  {nt} = insertelement <4 x float> {t}, float {vr[k]}, i32 {k}")
        t = nt
    sp = sub.tmp("sp")
    sub.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {sub.iadd('2848', o4)}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")
    sub.emit("  br label %s1_sync")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return ir_txt[:m.start(1)] + snip + ir_txt[m.end(1):]


def _patch_k7_static_tbl(ir_txt: str, K_const: int) -> str:
    """Replace `sdiv`/`srem` in `p0_tbl:` with fast bitops for K=2 or K=3."""
    m = re.search(r"(p0_tbl:\n)  (%\S+) = sdiv i32 (%\S+), %K\n  (%\S+) = srem i32 \3, %K\n", ir_txt)
    assert m, "p0_tbl sdiv not found"
    civ, tsw, cjv = m.group(2), m.group(3), m.group(4)
    if K_const == 2:
        repl = f"p0_tbl:\n  {civ} = lshr i32 {tsw}, 1\n  {cjv} = and i32 {tsw}, 1\n"
    else:
        repl = (
            f"p0_tbl:\n"
            f"  %kt_m = mul nuw nsw i32 {tsw}, 11\n"
            f"  {civ} = lshr i32 %kt_m, 5\n"
            f"  %kt_3 = mul nuw nsw i32 {civ}, 3\n"
            f"  {cjv} = sub nuw nsw i32 {tsw}, %kt_3\n"
        )
    return ir_txt[:m.start()] + repl + ir_txt[m.end():]


def _patch_k7_unroll_w0(ir_txt: str, K_const: int) -> str:
    """Unroll `w0_lp:` (`P=4` for K=2, `P=9` for K=3) with static `(ei, ej)` indices."""
    m = re.search(r"(w0_go:\n.*?)  br label %w0_lp\nw0_lp:\n.*?w0_st:\n", ir_txt, re.S)
    assert m, "w0_go..w0_st not found"
    hdr = m.group(1)
    is_j0 = re.search(r"  (%\S+) = icmp uge i32 %\S+, 8", hdr).group(1)
    ch0 = re.search(r"  (%\S+) = and i32 %\S+, 7", hdr).group(1)
    c0_2 = re.search(r"  (%\S+) = shl (?:nuw )?(?:nsw )?i32 %\S+, 1", hdr).group(1)
    a0p0, a0p1 = re.findall(r"  (%\S+) = phi float \[ 0x0000000000000000, %w0_go \]", m.group(0))
    sub = MtgpuIR("uw0")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("uw0", [], maxntidx=1024)
    sub._id = 260000
    te_e = [sub.ld_s(sub.iadd(str(2560 + e * 8), ch0)) for e in range(K_const)]
    acc0, acc1 = f32_lit(0.0), f32_lit(0.0)
    for p in range(K_const * K_const):
        ei, ej = divmod(p, K_const)
        iv = te_e[ei] if ei == ej else sub.sel(is_j0, te_e[ej], te_e[ei])
        sp = sub.tmp("b2p")
        v2 = sub.tmp("b2v")
        b0 = sub.tmp("b20")
        b1 = sub.tmp("b21")
        sub.emit(
            f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {sub.iadd(str(256 + p * 96), c0_2)}\n"
            f"  {v2} = load <2 x float>, ptr addrspace(3) {sp}, align 8\n"
            f"  {b0} = extractelement <2 x float> {v2}, i32 0\n"
            f"  {b1} = extractelement <2 x float> {v2}, i32 1"
        )
        acc0 = sub.fmul(iv, b0) if p == 0 else sub.fma(iv, b0, acc0)
        acc1 = sub.fmul(iv, b1) if p == 0 else sub.fma(iv, b1, acc1)
    sub.emit(f"  {a0p0} = fadd float {acc0}, 0x0000000000000000")
    sub.emit(f"  {a0p1} = fadd float {acc1}, 0x0000000000000000")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return ir_txt[:m.start()] + hdr + snip + "  br label %w0_st\nw0_st:\n" + ir_txt[m.end():]


def _patch_k7_unroll_w1(ir_txt: str, K_const: int) -> str:
    """Unroll `w1p_lp:` (`P=4` for K=2, `P=9` for K=3)."""
    m = re.search(r"  br label %w1p_lp\nw1p_lp:\n(.*?)w1_st:\n", ir_txt, re.S)
    assert m, "w1p_lp..w1_st not found"
    body = m.group(1)
    P = K_const * K_const
    if K_const == 2:
        r1 = re.search(r"  (%\S+) = lshr i32 %\S+, 4\n", ir_txt[:m.start()].splitlines()[-2] + "\n").group(1)
        c1 = re.search(r"  (%\S+) = and i32 %\S+, 15\n", ir_txt[:m.start()].splitlines()[-1] + "\n").group(1)
        a1p = re.search(r"  (%\S+) = phi float \[ 0x0000000000000000, %w1_c \]", body).group(1)
        sub = MtgpuIR("uw1k2")
        sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
        sub.begin_kernel("uw1k2", [], maxntidx=1024)
        sub._id = 262000
        acc = f32_lit(0.0)
        for p in range(P):
            sv = sub.ld_s(sub.iadd(str(1792 + p * 48), r1))
            bl = sub.ld_s(sub.iadd(str(p * 16), c1))
            acc = sub.fmul(sv, bl) if p == 0 else sub.fma(sv, bl, acc)
        sub.emit(f"  {a1p} = fadd float {acc}, 0x0000000000000000")
        sub.end_kernel()
        snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
        return ir_txt[:m.start()] + snip + "  br label %w1_st\nw1_st:\n" + ir_txt[m.end():]

    pre = "\n".join(ir_txt[:m.start()].splitlines()[-5:])
    r1 = re.search(r"  (%\S+) = lshr i32 %\S+, 3", pre).group(1)
    c1_2 = re.search(r"  (%\S+) = shl (?:nuw )?(?:nsw )?i32 %\S+, 1", pre).group(1)
    a1p0, a1p1 = re.findall(r"  (%\S+) = phi float \[ 0x0000000000000000, %w1_go \]", body)
    sub = MtgpuIR("uw1k3")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("uw1k3", [], maxntidx=1024)
    sub._id = 262500
    acc0, acc1 = f32_lit(0.0), f32_lit(0.0)
    for p in range(P):
        sv = sub.ld_s(sub.iadd(str(1792 + p * 48), r1))
        sp = sub.tmp("b2p")
        v2 = sub.tmp("b2v")
        b0 = sub.tmp("b20")
        b1 = sub.tmp("b21")
        sub.emit(
            f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {sub.iadd(str(p * 16), c1_2)}\n"
            f"  {v2} = load <2 x float>, ptr addrspace(3) {sp}, align 8\n"
            f"  {b0} = extractelement <2 x float> {v2}, i32 0\n"
            f"  {b1} = extractelement <2 x float> {v2}, i32 1"
        )
        acc0 = sub.fmul(sv, b0) if p == 0 else sub.fma(sv, b0, acc0)
        acc1 = sub.fmul(sv, b1) if p == 0 else sub.fma(sv, b1, acc1)
    sub.emit(f"  {a1p0} = fadd float {acc0}, 0x0000000000000000")
    sub.emit(f"  {a1p1} = fadd float {acc1}, 0x0000000000000000")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return ir_txt[:m.start()] + snip + "  br label %w1_st\nw1_st:\n" + ir_txt[m.end():]


def _patch_k7_unroll_te(ir_txt: str, K_const: int) -> str:
    """Bit-exact unroll of `tp_lp:` in Stage 3 `p3_te:` (`el_te = findall(lshr ..., 3)[1]`)."""
    m = re.search(r"  br label %tp_lp\ntp_lp:\n(.*?)te_shfl:\n", ir_txt, re.S)
    assert m, "tp_lp..te_shfl not found"
    body = m.group(1)
    p3_seg = ir_txt[ir_txt.index("p3_te:\n"):ir_txt.index("te_go:\n")]
    hdr = ir_txt[ir_txt.index("te_go:\n"):m.start()]
    lshrs = re.findall(r"  (%\S+) = lshr i32 %\S+, 3\n", p3_seg)
    assert len(lshrs) == 2, f"expected 2 lshr 3 in p3_te, got {lshrs}"
    el_te = lshrs[1]
    ch_te = re.findall(r"  (%\S+) = and i32 %\S+, 7\n", p3_seg)[-1]
    is_s0 = re.search(r"  (%\S+) = icmp eq i32 %\S+, 0", hdr).group(1)
    ta_init = re.search(r"  (%\S+) = select i1 " + re.escape(is_s0) + r", float %\S+, float 0x0000000000000000", hdr).group(1)
    kc0 = re.search(r"  (%\S+) = mul (?:nuw )?(?:nsw )?i32 %\S+, 12", hdr).group(1)
    w_rc = re.search(r"  (%\S+) = add (?:nuw )?(?:nsw )?i32 3424, %\S+", hdr).group(1)
    w_rn = re.search(r"  (%\S+) = add (?:nuw )?(?:nsw )?i32 4192, %\S+", hdr).group(1)
    ts_var = re.search(r"  (%\S+) = phi float \[ " + re.escape(ta_init) + r", %te_go \]", body).group(1)
    sub = MtgpuIR("utef")
    sub.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1")
    sub.begin_kernel("utef", [], maxntidx=1024)
    sub._id = 264000
    zero = f32_lit(0.0)

    def ld_s4_v(bi: str) -> str:
        p = sub.tmp("sp")
        v = sub.tmp("sv")
        sub.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {bi}\n  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
        return v

    def b4(a: str, b: str, c: str) -> str:
        r = sub.tmp("b4")
        sub.emit(f"  {r} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {a}, <4 x float> {b}, <4 x float> {c})")
        return r

    wrc_v = [ld_s4_v(w_rc if k4 == 0 else sub.iadd(w_rc, str(k4))) for k4 in (0, 4, 8)]
    wrn_v = [ld_s4_v(w_rn if k4 == 0 else sub.iadd(w_rn, str(k4))) for k4 in (0, 4, 8)]
    sc = ta_init
    elK = sub.imul(el_te, str(K_const))
    for q in range(K_const):
        p_row = elK if q == 0 else sub.iadd(elK, str(q))
        p_col = el_te if q == 0 else sub.iadd(str(q * K_const), el_te)
        bsh_r = sub.ld_s(sub.iadd("2720", sub.iadd(sub.ishl(p_row, "3"), ch_te)))
        bsh_c = sub.ld_s(sub.iadd("2720", sub.iadd(sub.ishl(p_col, "3"), ch_te)))
        sc = sub.fadd(sc, sub.sel(is_s0, sub.fadd(bsh_r, bsh_c), zero))
        bh_r = sub.iadd("256", sub.iadd(sub.imul(p_row, "96"), kc0))
        bh_c = sub.iadd("256", sub.iadd(sub.imul(p_col, "96"), kc0))
        tv = "zeroinitializer"
        for j, k4 in enumerate((0, 4, 8)):
            tv = b4(ld_s4_v(bh_r if k4 == 0 else sub.iadd(bh_r, str(k4))), wrc_v[j], tv)
            tv = b4(ld_s4_v(bh_c if k4 == 0 else sub.iadd(bh_c, str(k4))), wrn_v[j], tv)
        es = []
        for k in range(4):
            e = sub.tmp("ex")
            sub.emit(f"  {e} = extractelement <4 x float> {tv}, i32 {k}")
            es.append(e)
        sc = sub.fadd(sc, sub.fadd(sub.fadd(es[0], es[1]), sub.fadd(es[2], es[3])))
    sub.emit(f"  {ts_var} = fadd float {sc}, 0x0000000000000000")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    tail = ir_txt[m.end():].replace(f"[ {ts_var}, %tp_lp ]", f"[ {ts_var}, %te_go ]", 1)
    return ir_txt[:m.start()] + snip + "  br label %te_shfl\nte_shfl:\n" + tail


def emit_tr_k57_v10(
    fn_name: str,
    K_const: int = 2,
    n_ro_str: int = 1,
    unroll_te: bool = True,
    use_optsize: bool = False,
) -> Tuple[str, int, int]:
    """55-block 1024t `v10` fused `k7_surgical (2)` + `k5c_tc_v2 (51)` + `k5v_f4 (2)` (`0B spill`)."""
    assert K_const in (2, 3) and n_ro_str in (1, 16)
    if K_const == 2:
        k7_0, _, _ = _emit_k7_v8_k2("tr_k7_tmp", n_ro_str=n_ro_str, adam_only=True)
        k7_ir, sm_b = _patch_k7_smem_mv(k7_0, True)
    else:
        k7_0, _, _ = _emit_k7_v8_par("tr_k7_tmp", n_ro_str=n_ro_str, adam_only=True, use_bst4=True)
        k7_ir, sm_b = _patch_k7_smem_mv(k7_0, False)
    sm_f = sm_b // 4
    k7_ir = _patch_k7_hoist_t01(k7_ir)
    k7_ir = _patch_k7_fast_ro16(k7_ir)
    k7_ir, sm_f = _patch_k7_preload_te_mv(k7_ir, sm_f)
    k7_ir = _patch_k7_static_tbl(k7_ir, K_const)
    k7_ir = _patch_k7_unroll_w1(_patch_k7_unroll_w0(k7_ir, K_const), K_const)
    if unroll_te:
        k7_ir = _patch_k7_unroll_te(k7_ir, K_const)
    k7_sm = sm_f * 4

    k5m_ir, _, sm_m = _emit_tr_k5c_tc_v2("tr_k5m_tmp", sp_k=16, pad_a=17)
    tid_m = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", k5m_ir).group(1)
    k5m_ir = (
        k5m_ir.replace(
            "sm_s:\n  tail call void @llvm.musa.syncthreads.lm()\n",
            f"sm_s:\n  tail call void @llvm.musa.syncthreads.lm()\n  %k5m_lo = icmp ult i32 {tid_m}, 512\n  br i1 %k5m_lo, label %sm_lo, label %done\nsm_lo:\n",
            1,
        )
        .replace(", %sm_s ]", ", %sm_lo ]")
        .replace('!"maxntidx", i32 512', '!"maxntidx", i32 1024')
    )
    k5v_ir = _emit_tr_k5v_f4("tr_k5v_tmp")

    d7, b7 = _extract_body_and_decls(k7_ir, "tr_k7_tmp", "k7", "%bid")
    d5m, b5m = _extract_body_and_decls(k5m_ir, "tr_k5m_tmp", "k5m", "%k5_bid")
    d5v, b5v = _extract_body_and_decls(k5v_ir, "tr_k5v_tmp", "k5v", "%k5v_bid")
    all_decls = sorted(d7 | d5m | d5v | {"declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1"})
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
        "  br i1 %is_k7, label %k7_entry, label %k5_chk",
        "k5_chk:",
        "  %k5_bid = sub nsw i32 %bid, 2",
        "  %is_mat = icmp slt i32 %k5_bid, 51",
        "  br i1 %is_mat, label %k5m_entry, label %k5v_go",
        "k5v_go:",
        "  %k5v_bid = sub nsw i32 %k5_bid, 51",
        "  %k5v_ok = icmp slt i32 %k5v_bid, 2",
        "  br i1 %k5v_ok, label %k5v_entry, label %k5v_ret",
        "k5v_ret:",
        "  ret void",
        *b7, "  ret void",
        *b5m, "  ret void",
        *b5v, "  ret void",
        "}", "",
        "attributes #0 = { nofree nounwind }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    ir_txt = "\n".join(lines) + "\n"
    if use_optsize:
        ir_txt = _add_optsize(ir_txt)
    return ir_txt, 1024, max(k7_sm, sm_m)
