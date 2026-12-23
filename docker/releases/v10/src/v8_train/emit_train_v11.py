#!/usr/bin/env python3
"""Stage-1 v11 Self-Contained MTGPU LLVM-IR Kernels (MTT S5000 `mp_31`, 100% 0B Spill, Zero `readonly %scalars` UB).

100% offline CPU-compiled with ZERO runtime/scratch dependencies:
  1. `_fix_scalars_mut`:
     Fixes LLVM UB by stripping `readonly` from `ptr addrspace(1) %scalars` on all `m4` / `m4_p20` / `n1` / `coop`
     kernels that store to `%scalars`.
  2. `emit_tr_m4_v11`, `emit_tr_m4_p20_v11`, `emit_tr_m2k4m4_n1_v11`, `emit_tr_m2k4m4_coop_v11`:
     Splits independent `b222_B + db` `add_v[0..19]` work out of heavy `pd1_w3` into previously idle Warp 4
     (`pd1_w4`, `tid 128..147`), applies `optsize` (and `minsize` on `coop`) + removes `readonly %scalars` UB.
  3. `emit_tr_k6_1st_256_v11`:
     1-barrier 256t (8-warp, `65r / 0B spill`) exact FP32 `k6` (`H=1` for `Eh <= 150`, `H=2` for `150 < Eh <= 260`),
     fusing Stage 1+2 into 1 warp/half-edge while idle warps preload `theta[0..975] + inv_f[0..15]`.
  4. `emit_tr_k57_v11_k2_pf2` (55-block, `K=2`) & `emit_tr_k57_v11_k3_split56` (56-block, `K=3`):
     - Transposes `w1_new` `[16, 48]` in SMEM for bank-conflict-free 4-way `bst4.src012` Stage-5 `pf2` recompute;
     - For `K=3` (`ns=8` stripes), utilizes the 56th SM (`bid=55`) to split `k7_b1` across `bid=1` (`rad_acc[0..487]`)
       and `bid=55` (`rad_acc[488..975] + ro_acc[0..39]`) with 8-thread 1-pass `shfl_sum8` stripe reduction+zeroing.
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
    OFF_WA1,
    PF_OFF_SC,
    PF_OFF_SH,
    PF_OFF_T0,
    PF_OFF_T1,
)
from emit_train_v5 import _extract_body_and_decls, emit_tr_m4_p20
from emit_train_v8 import _emit_k7_v8_k2, _emit_k7_v8_par, emit_tr_k2a_warp32_v8
from emit_train_v9 import _patch_k7_smem_mv
from emit_train_v10 import (
    _add_optsize,
    _emit_tr_k5c_tc_v2,
    _emit_tr_k5v_f4,
    _patch_k7_fast_ro16,
    _patch_k7_hoist_t01,
    _patch_k7_preload_te_mv,
    _patch_k7_static_tbl,
    _patch_k7_unroll_te,
    _patch_k7_unroll_w0,
    _patch_k7_unroll_w1,
    emit_tr_m2k4m4_coop_v10,
    emit_tr_m2k4m4_n1_v10,
    emit_tr_m4_v10,
)


def _fix_scalars_mut(ir_txt: str) -> str:
    """Remove `readonly` from `%scalars` argument on kernels that store to `%scalars` (eliminates LLVM UB)."""
    out = ir_txt.replace("ptr addrspace(1) readonly %scalars", "ptr addrspace(1) %scalars")
    assert "readonly %scalars" not in out, "readonly %scalars remained after _fix_scalars_mut"
    return out


def _add_minsize(ir_txt: str) -> str:
    if "minsize" in ir_txt:
        return ir_txt
    if "attributes #0 = { nofree nounwind optsize }" in ir_txt:
        return ir_txt.replace(
            "attributes #0 = { nofree nounwind optsize }",
            "attributes #0 = { nofree nounwind minsize optsize }",
            1,
        )
    assert "attributes #0 = { nofree nounwind }" in ir_txt, "attributes #0 not found"
    return ir_txt.replace(
        "attributes #0 = { nofree nounwind }",
        "attributes #0 = { nofree nounwind minsize optsize }",
        1,
    )


def _patch_m4_pd1_w4_split(ir_txt: str, pfx: str = "") -> str:
    """Move independent `add_v[0..19]` (`b222_B + db` math) from heavy `{pfx}pd1_w3` into idle `{pfx}pd1_w4`."""
    m_w3 = re.search(rf"({pfx}w3p20_go:\n)(.*?)(  br label %{pfx}pd1_s\n)", ir_txt, re.S)
    assert m_w3, f"{pfx}w3p20_go not found"
    body = m_w3.group(2)
    i_ppm = body.index("add i32 6656,")
    pre_ppm = body[: body.rindex("\n", 0, i_ppm) + 1]
    vp_var = pre_ppm.strip().splitlines()[-1].split("=")[0].strip()
    t3_c = re.search(r"add i32 480, (%\S+)", body).group(1)

    new_w3go = (
        pre_ppm
        + f"  %w3vp_i = add nuw nsw i32 500, {t3_c}\n"
        + "  %w3vp_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %w3vp_i\n"
        + f"  store float {vp_var}, ptr addrspace(3) %w3vp_p, align 4\n"
    )
    out = ir_txt[: m_w3.start(2)] + new_w3go + ir_txt[m_w3.end(2) :]

    m_w4 = re.search(rf"({pfx}pd1_w4:\n)(  br label %{pfx}pd1_s\n)", out)
    assert m_w4, f"{pfx}pd1_w4 not found"
    tid = (
        "%tid"
        if pfx
        else re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", out).group(1)
    )
    sub = MtgpuIR("w4bp")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("w4bp", [], maxntidx=768)
    sub._id = 315000
    s3l = f32_lit(S3)
    t4 = sub.isub(tid, "128")
    sub.emit(f"  br i1 {sub.icmp('ult', t4, '20')}, label %{pfx}w4bp_go, label %{pfx}pd1_s\n{pfx}w4bp_go:")
    k4 = sub.ilshr(sub.imul(t4, "13"), "6")
    mi = sub.isub(t4, sub.imul(k4, "5"))
    ppm = sub.ld_s(sub.iadd("6656", mi))
    pqm = sub.ld_s(sub.iadd("6661", mi))
    qqm = sub.ld_s(sub.iadd("6666", mi))
    pdpm = sub.ld_s(sub.iadd("6671", mi))
    pdqm = sub.ld_s(sub.iadd("6676", mi))
    pqdm = sub.ld_s(sub.iadd("6681", mi))
    qqdm = sub.ld_s(sub.iadd("6686", mi))
    db0 = sub.ld_s_const(48)
    db1 = sub.fmul(s3l, sub.ld_s_const(49))
    db2 = sub.fmul(s3l, sub.ld_s_const(50))
    db3 = sub.ld_s_const(51)
    db0d = sub.ld_s_const(96 + 48)
    db1d = sub.fmul(s3l, sub.ld_s_const(96 + 49))
    db2d = sub.fmul(s3l, sub.ld_s_const(96 + 50))
    db3d = sub.ld_s_const(96 + 51)
    is_du_k = sub.icmp("uge", k4, "2")
    is_q_k = sub.icmp("eq", sub.iand(k4, "1"), "1")
    d0 = sub.sel(is_du_k, db0d, db0)
    d1 = sub.sel(is_du_k, db1d, db1)
    d2 = sub.sel(is_du_k, db2d, db2)
    d3 = sub.sel(is_du_k, db3d, db3)
    c_pp = sub.sel(is_q_k, d1, sub.fmul(f32_lit(3.0), d0))
    c_pq = sub.fmul(f32_lit(2.0), sub.sel(is_q_k, d2, d1))
    c_qq = sub.sel(is_q_k, sub.fmul(f32_lit(3.0), d3), d2)
    base_v = sub.fma(c_qq, qqm, sub.fma(c_pq, pqm, sub.fmul(c_pp, ppm)))
    pdq_s = sub.fadd(pdqm, pqdm)
    ce_pp = sub.sel(is_q_k, sub.fmul(f32_lit(2.0), db1d), sub.fmul(f32_lit(6.0), db0d))
    ce_pq = sub.fmul(f32_lit(2.0), sub.sel(is_q_k, db2d, db1d))
    ce_qq = sub.sel(is_q_k, sub.fmul(f32_lit(6.0), db3d), sub.fmul(f32_lit(2.0), db2d))
    ex_v = sub.fma(ce_qq, qqdm, sub.fma(ce_pq, pdq_s, sub.fmul(ce_pp, pdpm)))
    res_add = sub.sel(is_du_k, base_v, sub.fadd(base_v, ex_v))
    sub.st_s(sub.iadd("480", t4), res_add)
    sub.emit(f"  br label %{pfx}pd1_s")
    sub.end_kernel()
    w4_snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    out = out[: m_w4.start(2)] + w4_snip + out[m_w4.end(2) :]

    i_pd2 = out.index(f"{pfx}pd1_s:\n")
    head, tail = out[:i_pd2], out[i_pd2:]
    cnt = [0]

    def _repl_bp(m: re.Match) -> str:
        k = cnt[0]
        cnt[0] += 1
        off = int(m.group(2))
        mi_v = m.group(3)
        dst = m.group(5)
        return (
            f"  {m.group(1)} = add i32 {off}, {mi_v}\n"
            f"  {m.group(4)} = getelementptr float, ptr addrspace(3) @global_smem, i32 {m.group(1)}\n"
            f"  %bpa_{k} = load float, ptr addrspace(3) {m.group(4)}, align 4\n"
            f"  %bpb_i_{k} = add nuw nsw i32 {off + 20}, {mi_v}\n"
            f"  %bpb_p_{k} = getelementptr float, ptr addrspace(3) @global_smem, i32 %bpb_i_{k}\n"
            f"  %bpb_{k} = load float, ptr addrspace(3) %bpb_p_{k}, align 4\n"
            f"  {dst} = fadd float %bpa_{k}, %bpb_{k}"
        )

    tail = re.sub(
        r"  (%\S+) = add i32 (480|485|490|495), (%\S+)\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 \1\n"
        r"  (%\S+) = load float, ptr addrspace\(3\) \4, align 4",
        _repl_bp,
        tail,
    )
    assert cnt[0] == 12, f"{pfx}pd2 expected 12 get_bp4 loads, got {cnt[0]}"
    return head + tail


def emit_tr_k2a_warp32_12p_v11(fn_name: str = "tr_k2a_warp32_12p") -> Tuple[str, int, int]:
    """384t 1-warp/half-edge `k2a` (`he_per_blk=12`, `optsize`, `70r / 0B spill`)."""
    ir, bx, sm = emit_tr_k2a_warp32_v8(fn_name, 12, True)
    return _add_optsize(ir), bx, sm


def emit_tr_m4_v11(fn_name: str = "tr_m4_v9_s1", n_ro_str: int = 1) -> Tuple[str, int, int]:
    """768t `m4_v10` + `pd1_w4_split` + `optsize` + mutable `%scalars` (`70r / 0B spill`)."""
    ir, bx, sm = emit_tr_m4_v10(fn_name, n_ro_str=n_ro_str, use_optsize=True)
    return _fix_scalars_mut(_patch_m4_pd1_w4_split(ir, "")), bx, sm


def emit_tr_m4_p20_v11(fn_name: str = "tr_m4_p20_384") -> Tuple[str, int, int]:
    """384t fallback `m4_p20` (`N > 112`) with mutable `%scalars` (`90r / 0B spill`)."""
    ir, bx, sm = emit_tr_m4_p20(fn_name, 384)
    return _fix_scalars_mut(ir), bx, sm


def emit_tr_m2k4m4_n1_v11(fn_name: str = "tr_m2k4m4_n1_v9") -> Tuple[str, int, int]:
    """1-Block `N == 1` fused `m2->k4->m4` + `pd1_w4_split` + mutable `%scalars` (`111r / 0B spill`)."""
    ir, bx, sm = emit_tr_m2k4m4_n1_v10(fn_name)
    return _fix_scalars_mut(_patch_m4_pd1_w4_split(ir, "m4_")), bx, sm


def emit_tr_m2k4m4_coop_v11(fn_name: str = "tr_m2k4m4_coop_v9") -> Tuple[str, int, int]:
    """Cooperative `2 <= N <= 16` fused `m2->k4->m4` + `pd1_w4_split` + `minsize` + mutable `%scalars` (`98r / 0B spill`)."""
    ir, bx, sm = emit_tr_m2k4m4_coop_v10(fn_name)
    return _fix_scalars_mut(_add_minsize(_patch_m4_pd1_w4_split(ir, "m4_"))), bx, sm


def emit_tr_k6_1st_256_v11(fn_name: str = "tr_k6_1st_256_h1", H: int = 1) -> Tuple[str, int, int]:
    """1-Barrier 256t (8-warp, `65r / 0B spill`) exact FP32 `k6` (`H in {1, 2, 4}`) for small `Eh <= 260`."""
    assert H in (1, 2, 4)
    bx = 256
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
    wid = ir.ilshr(tid, "5")
    lane = ir.iand(tid, "31")
    zero = f32_lit(0.0)
    Eh64 = ir.sext64("%E_half")
    st_mask = ir.isub("%n_stripes", "1")
    st_off = ir.imul(ir.zext64(ir.iand(bid, st_mask)), "1232", "i64")
    bH = ir.imul(bid, str(H))

    def st_s_i32(i: str, v: str) -> None:
        p = ir.tmp("si")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  store i32 {v}, ptr addrspace(3) {p}, align 4")

    def ld_s_i32(i: str) -> str:
        p = ir.tmp("li")
        v = ir.tmp("lv")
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
        o = ir.tmp("ro")
        ir.emit(
            f"  {p} = getelementptr float, ptr addrspace(1) %rad_acc, i64 {ir.iadd(st_off, idx64, 'i64')}\n"
            f"  {o} = atomicrmw fadd ptr addrspace(1) {p}, float {val} monotonic, align 4"
        )

    s12_t = H * 32
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(s12_t))}, label %s12_ent, label %pl_th\ns12_ent:")
    hl = wid
    h = ir.iadd(bH, hl)
    hb = ir.iadd("1120", ir.imul(hl, "228"))
    ir.emit(f"  br i1 {ir.icmp('slt', h, '%E_half')}, label %w12_val, label %w12_z\nw12_val:")
    h64 = ir.sext64(h)
    hec_row = ir.imul(h64, "48", "i64")
    hech_row = ir.imul(h64, "192", "i64")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '16')}, label %s1_act, label %s1_mrg\ns1_act:")
    is_s1 = ir.icmp("uge", lane, "8")
    o = ir.iand(lane, "7")
    o64 = ir.zext64(o)
    ir.st_s(ir.iadd(hb, ir.iadd("16", lane)), ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_RBF), ir.zext64(lane), "i64"), "i64")))
    ir.st_s(ir.iadd(hb, ir.iadd("32", lane)), ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DRBF), ir.zext64(lane), "i64"), "i64")))
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %st_r, label %s1_c\nst_r:")
    ir.st_s(ir.iadd(hb, "194"), ir.ld_g("%he_r", h64))
    ir.emit("  br label %s1_c\ns1_c:")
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
    pf_off = ir.iadd(hb, ir.iadd(ir.sel(is_s1, "212", "196", "i32"), o))
    ir.st_s(pf_off, ir.fma(cpr, gv, ir.fmul(cdu, dgv)))
    ir.st_s(ir.iadd(pf_off, "8"), cpr)
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_stp, label %s1_mrg\ns1_stp:")
    st_s_i32(ir.iadd(hb, ir.sel(is_s1, "193", "192", "i32")), p_use)
    ir.emit("  br label %s1_mrg\ns1_sz:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_szp, label %s1_mrg\ns1_szp:")
    st_s_i32(ir.iadd(hb, "193"), "-1")
    ir.emit("  br label %s1_mrg\ns1_mrg:")
    bg_v = ir.tmp("bgv")
    bdg_v = ir.tmp("bdgv")
    ir.emit(f"  {bg_v} = phi float [ {zero}, %w12_val ], [ {bg_g}, %s1_m ], [ {bg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ]")
    ir.emit(f"  {bdg_v} = phi float [ {zero}, %w12_val ], [ {bdg_g}, %s1_m ], [ {bdg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ]")
    bg_s = ir.fadd(bg_v, ir.shfl_xor_f32(bg_v, 8))
    bdg_s = ir.fadd(bdg_v, ir.shfl_xor_f32(bdg_v, 8))
    bg_arr = [ir.shfl_idx_f32(bg_s, str(oi)) for oi in range(8)]
    bdg_arr = [ir.shfl_idx_f32(bdg_s, str(oi)) for oi in range(8)]
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %st_bg, label %s2_c\nst_bg:")
    ir.st_s(ir.iadd(hb, lane), bg_s)
    ir.st_s(ir.iadd(hb, ir.iadd("8", lane)), bdg_s)
    ir.emit("  br label %s2_c\ns2_c:")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '24')}, label %s2_go, label %s12_sync\ns2_go:")
    ch2_64 = ir.zext64(lane)
    w1_goff = ir.iadd("784", ir.ishl(ch2_64, "3", "i64"), "i64")
    w1_8 = ir.ld_g4("%theta", w1_goff) + ir.ld_g4("%theta", ir.iadd(w1_goff, "4", "i64"))
    bsw, bdsw = zero, zero
    for oi in range(8):
        bsw = ir.fma(bg_arr[oi], w1_8[oi], bsw)
        bdsw = ir.fma(bdg_arr[oi], w1_8[oi], bdsw)
    sw2, dsw2, ca1, ca2, cb1, cb2 = ld_gh8(ir.iadd(hech_row, ir.ishl(ch2_64, "3", "i64"), "i64"))
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "144")), sw2)
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "168")), dsw2)
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "48")), ir.fma(bdsw, ca2, ir.fmul(bsw, ca1)))
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "72")), ir.fma(bdsw, cb2, ir.fmul(bsw, cb1)))
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "96")), ir.fmul(bdsw, ca1))
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "120")), ir.fmul(bdsw, cb1))
    ir.emit("  br label %s12_sync\nw12_z:")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '24')}, label %wz24, label %s12_sync\nwz24:")
    for off_z in ("48", "72", "96", "120", "144", "168"):
        ir.st_s(ir.iadd(hb, ir.iadd(lane, off_z)), zero)
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '16')}, label %wz16, label %s12_sync\nwz16:")
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "16")), zero)
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "32")), zero)
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %wz8, label %s12_sync\nwz8:")
    ir.st_s(ir.iadd(hb, lane), zero)
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "8")), zero)
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %wz0, label %s12_sync\nwz0:")
    st_s_i32(ir.iadd(hb, "192"), "-1")
    st_s_i32(ir.iadd(hb, "193"), "-1")
    ir.st_s(ir.iadd(hb, "194"), zero)
    ir.emit("  br label %s12_sync")

    n_pl = bx - s12_t
    ir.emit("pl_th:")
    lt0 = ir.isub(tid, str(s12_t))
    ir.emit("  br label %pl_lp\npl_lp:")
    li = ir.tmp("li")
    lin = ir.tmp("lin")
    ir.emit(f"  {li} = phi i32 [ {lt0}, %pl_th ], [ {lin}, %pl_nx ]")
    ir.emit(f"  br i1 {ir.icmp('ult', li, '244')}, label %pl_b, label %s12_sync\npl_b:")
    t4 = ir.ishl(li, "2")
    v4 = ir.ld_g4("%theta", ir.zext64(t4))
    st_s4(t4, v4)
    ir.emit(f"  br i1 {ir.icmp('ult', li, '4')}, label %pl_inv, label %pl_nx\npl_inv:")
    st_s4(ir.iadd("1104", t4), [ir.frcp(ir.sel(ir.fcmp("oeq", v4[k], zero), f32_lit(1.0), v4[k])) for k in range(4)])
    ir.emit("  br label %pl_nx\npl_nx:")
    ir.emit(f"  {lin} = add nuw nsw i32 {li}, {n_pl}\n  br label %pl_lp\ns12_sync:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %w0_ent, label %s3_hi\nw0_ent:")
    w0_r = ir.ilshr(tid, "3")
    w0_c = ir.iand(tid, "7")
    fv_k = ir.ld_s(w0_r)
    inv_fv_k = ir.ld_s(ir.iadd(w0_r, "1104"))
    w0_row = ir.iadd("16", ir.iadd(ir.imul(w0_r, "48"), w0_c))
    w0_s = [ir.ld_s(w0_row if j == 0 else ir.iadd(w0_row, str(j * 8))) for j in range(6)]
    w0_fins = [zero] * 6
    df_fin = zero
    for u in range(H):
        hbu = str(1120 + u * 228)
        rb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("16", w0_r)))
        drb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("32", w0_r)))
        rv_h = ir.ld_s_const(1120 + u * 228 + 194)
        v_b = ir.iadd(hbu, ir.iadd("48", w0_c))
        vd_b = ir.iadd(hbu, ir.iadd("96", w0_c))
        sv, svd = zero, zero
        for j in range(6):
            vj = ir.ld_s(v_b if j == 0 else ir.iadd(v_b, str(j * 8)))
            vdj = ir.ld_s(vd_b if j == 0 else ir.iadd(vd_b, str(j * 8)))
            w0_fins[j] = ir.fma(drb_h, vdj, ir.fma(rb_h, vj, w0_fins[j]))
            sv = ir.fma(w0_s[j], vj, sv)
            svd = ir.fma(w0_s[j], vdj, svd)
        alpha = ir.fmul(ir.fma(rv_h, drb_h, rb_h), inv_fv_k)
        beta = ir.fmul(fv_k, ir.fmul(rv_h, rb_h))
        df_fin = ir.fma(ir.fneg(beta), svd, ir.fma(alpha, sv, df_fin))
    w0_goff = ir.iadd("16", ir.iadd(ir.imul(ir.zext64(w0_r), "48", "i64"), ir.zext64(w0_c), "i64"), "i64")
    for j in range(6):
        atomic_fadd_rad(w0_goff if j == 0 else ir.iadd(w0_goff, str(j * 8), "i64"), w0_fins[j])
    dfs = ir.fadd(df_fin, ir.shfl_xor_f32(df_fin, 1))
    dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 2))
    dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 4))
    ir.emit(f"  br i1 {ir.icmp('eq', w0_c, '0')}, label %df_st, label %done\ndf_st:")
    atomic_fadd_rad(ir.zext64(w0_r), dfs)
    ir.emit("  br label %done")

    ir.emit("s3_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '224')}, label %w1_go, label %pf3_ent\nw1_go:")
    t_w1 = ir.isub(tid, "128")
    for half_i in (0, 1):
        tw = t_w1 if half_i == 0 else ir.iadd(t_w1, "96")
        r1 = ir.ilshr(tw, "3")
        o1 = ir.iand(tw, "7")
        w1_fin = zero
        for u in range(H):
            hbu1 = str(1120 + u * 228)
            w1_fin = ir.fma(
                ir.ld_s(ir.iadd(hbu1, ir.iadd("168", r1))),
                ir.ld_s(ir.iadd(hbu1, ir.iadd("8", o1))),
                ir.fma(ir.ld_s(ir.iadd(hbu1, ir.iadd("144", r1))), ir.ld_s(ir.iadd(hbu1, o1)), w1_fin),
            )
        atomic_fadd_rad(ir.iadd("784", ir.zext64(tw), "i64"), w1_fin)
    ir.emit("  br label %done\npf3_ent:")
    loc_p = ir.isub(tid, "224")
    p16 = ir.ishl("%P", "4")
    p8 = ir.ishl("%P", "3")
    ir.emit("  br label %pf_lp\npf_lp:")
    idx_p = ir.tmp("pi")
    idx_n = ir.tmp("pin")
    ir.emit(f"  {idx_p} = phi i32 [ {loc_p}, %pf3_ent ], [ {idx_n}, %pf_nx ]")
    ir.emit(f"  br i1 {ir.icmp('slt', idx_p, p16)}, label %pf_go, label %done\npf_go:")
    is_sh = ir.icmp("sge", idx_p, p8)
    rem = ir.sel(is_sh, ir.isub(idx_p, p8), idx_p, "i32")
    p_t = ir.ilshr(rem, "3")
    o_t = ir.iand(rem, "7")
    off_p0 = ir.iadd(ir.sel(is_sh, "204", "196", "i32"), o_t)
    off_p1 = ir.iadd(ir.sel(is_sh, "220", "212", "i32"), o_t)
    pf_fin = zero
    for u in range(H):
        hbp = str(1120 + u * 228)
        m0 = ir.icmp("eq", ld_s_i32(str(1120 + u * 228 + 192)), p_t)
        m1 = ir.icmp("eq", ld_s_i32(str(1120 + u * 228 + 193)), p_t)
        pf_fin = ir.fadd(
            pf_fin,
            ir.fadd(ir.sel(m0, ir.ld_s(ir.iadd(hbp, off_p0)), zero), ir.sel(m1, ir.ld_s(ir.iadd(hbp, off_p1)), zero)),
        )
    ir.emit(f"  br i1 {ir.fcmp('one', pf_fin, zero)}, label %pf_st, label %pf_nx\npf_st:")
    atomic_fadd_rad(ir.iadd("976", ir.zext64(ir.iadd(ir.sel(is_sh, "128", "0", "i32"), rem)), "i64"), pf_fin)
    ir.emit("  br label %pf_nx\npf_nx:")
    ir.emit(f"  {idx_n} = add nuw nsw i32 {idx_p}, 32\n  br label %pf_lp\ndone:")
    ir.end_kernel()
    return _add_optsize(ir.finish()), bx, smem_bytes


def _build_k7_v10_ir(K_const: int, n_ro_str: int, unroll_te: bool) -> Tuple[str, int]:
    """Assemble the v10 surgical `k7` IR (shared base for v11 `k57` kernels)."""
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
    return k7_ir, sm_f * 4


def _patch_k7_pf2_bst4_ks4(k7_ir: str, K_const: int) -> str:
    """Transpose `w1_new` `[16, 48]` in `SMEM[7296..8063]` and vectorize Stage-5 `pf2` with 4-way `bst4.src012`."""
    tid_v = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", k7_ir).group(1)
    P_v = re.search(r"  (%\S+) = mul i32 %K, %K", k7_ir).group(1)
    out = k7_ir

    mw1 = re.search(r"w1_st:\n(.*?)bh_sync:\n", out, re.S)
    assert mw1, "w1_st not found"
    seg1 = mw1.group(1)
    if K_const == 2:
        m_st = re.search(
            r"  (%\S+) = add (?:nuw )?(?:nsw )?i32 7296, (%\S+)\n"
            r"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 \1\n"
            r"  store float (%\S+), ptr addrspace\(3\) \3, align 4",
            seg1,
        )
        assert m_st, "K=2 w1_st SMEM store not found"
        w1_t, val = m_st.group(2), m_st.group(4)
        repl = (
            f"  %tw1_r = lshr i32 {w1_t}, 4\n"
            f"  %tw1_c = and i32 {w1_t}, 15\n"
            "  %tw1_c48 = mul nuw nsw i32 %tw1_c, 48\n"
            "  %tw1_o = add nuw nsw i32 %tw1_c48, %tw1_r\n"
            "  %tw1_i = add nuw nsw i32 7296, %tw1_o\n"
            "  %tw1_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %tw1_i\n"
            f"  store float {val}, ptr addrspace(3) %tw1_p, align 4"
        )
        seg1 = seg1[: m_st.start()] + repl + seg1[m_st.end() :]
    else:
        m_o2 = re.search(r"  (%\S+) = add (?:nuw )?(?:nsw )?i32 7296, (%\S+)\n", seg1)
        assert m_o2, "K=3 w1_st 7296 add not found"
        w1_o2 = m_o2.group(2)
        m_st = re.search(
            r"  (%\S+) = insertelement <2 x float> undef, float (%\S+), i32 0\n"
            r"  (%\S+) = insertelement <2 x float> \1, float (%\S+), i32 1\n"
            r"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 " + re.escape(m_o2.group(1)) + r"\n"
            r"  store <2 x float> \3, ptr addrspace\(3\) \5, align 8",
            seg1,
        )
        assert m_st, "K=3 w1_st SMEM st_s2 not found"
        v0, v1 = m_st.group(2), m_st.group(4)
        repl = (
            f"  %tw1_r = lshr i32 {w1_o2}, 4\n"
            f"  %tw1_c = and i32 {w1_o2}, 15\n"
            "  %tw1_c48 = mul nuw nsw i32 %tw1_c, 48\n"
            "  %tw1_o0 = add nuw nsw i32 %tw1_c48, %tw1_r\n"
            "  %tw1_i0 = add nuw nsw i32 7296, %tw1_o0\n"
            "  %tw1_p0 = getelementptr float, ptr addrspace(3) @global_smem, i32 %tw1_i0\n"
            f"  store float {v0}, ptr addrspace(3) %tw1_p0, align 4\n"
            "  %tw1_i1 = add nuw nsw i32 %tw1_i0, 48\n"
            "  %tw1_p1 = getelementptr float, ptr addrspace(3) @global_smem, i32 %tw1_i1\n"
            f"  store float {v1}, ptr addrspace(3) %tw1_p1, align 4"
        )
        seg1 = seg1[: m_st.start()] + repl + seg1[m_st.end() :]
    out = out[: mw1.start(1)] + seg1 + out[mw1.end(1) :]

    m_s5 = re.search(r"(pf1_sync:\n  tail call void @llvm\.musa\.syncthreads\.lm\(\)\n)(.*?)(done:\n)", out, re.S)
    assert m_s5, "pf1_sync..done not found"
    sub = MtgpuIR("pf2b4")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1")
    sub.begin_kernel("pf2b4", [], maxntidx=1024)
    sub._id = 380000

    def ld_s4_v(bi: str) -> str:
        p = sub.tmp("sp")
        v = sub.tmp("sv")
        sub.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {bi}\n  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
        return v

    def ld_s_i32(i: str) -> str:
        p = sub.tmp("lip")
        v = sub.tmp("liv")
        sub.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4")
        return v

    P_tot = sub.ishl(P_v, "6")
    sub.emit(f"  br i1 {sub.icmp('slt', tid_v, P_tot)}, label %pf2_b, label %done\npf2_b:")
    po2 = sub.ilshr(tid_v, "2")
    ks2 = sub.iand(tid_v, "3")
    fp2 = sub.ilshr(po2, "4")
    fo2 = sub.iand(po2, "15")
    sw_b = sub.imul(fp2, "48")
    w1_b = sub.iadd("7296", sub.imul(fo2, "48"))
    k0 = sub.imul(ks2, "12")
    s_off = sub.iadd(sw_b, k0)
    w_off = sub.iadd(w1_b, k0)
    acc = "zeroinitializer"
    for o4 in (0, 4, 8):
        a4 = ld_s4_v(s_off if o4 == 0 else sub.iadd(s_off, str(o4)))
        b4 = ld_s4_v(w_off if o4 == 0 else sub.iadd(w_off, str(o4)))
        nt = sub.tmp("b4")
        sub.emit(f"  {nt} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {a4}, <4 x float> {b4}, <4 x float> {acc})")
        acc = nt
    es = []
    for k in range(4):
        e = sub.tmp("e")
        sub.emit(f"  {e} = extractelement <4 x float> {acc}, i32 {k}")
        es.append(e)
    tot_l = sub.shfl_sum4(sub.fadd(sub.fadd(es[0], es[1]), sub.fadd(es[2], es[3])))
    sub.emit(f"  br i1 {sub.icmp('eq', ks2, '0')}, label %pf2_st, label %done\npf2_st:")
    tv_n = sub.tanh_ieee(sub.fmul(tot_l, f32_lit(0.1)))
    fp2_8 = sub.ishl(fp2, "3")
    sub.emit(f"  br i1 {sub.icmp('ult', fo2, '8')}, label %pf2_sc, label %pf2_sh\npf2_sc:")
    idx_sc = sub.zext64(sub.iadd(fp2_8, fo2))
    sub.st_g("%pf", sub.iadd(str(PF_OFF_T0), idx_sc, "i64"), tv_n)
    sub.st_g("%pf", sub.iadd(str(PF_OFF_SC), idx_sc, "i64"), sub.fadd(f32_lit(1.0), tv_n))
    sub.emit("  br label %done\npf2_sh:")
    ch2 = sub.isub(fo2, "8")
    fci2 = ld_s_i32(sub.iadd("5728", fp2))
    fcj2 = ld_s_i32(sub.iadd("5744", fp2))
    te_i = sub.ld_s(sub.iadd("3392", sub.iadd(sub.ishl(fci2, "3"), ch2)))
    te_j = sub.ld_s(sub.iadd("3392", sub.iadd(sub.ishl(fcj2, "3"), ch2)))
    idx_sh = sub.zext64(sub.iadd(fp2_8, ch2))
    sub.st_g("%pf", sub.iadd(str(PF_OFF_T1), idx_sh, "i64"), tv_n)
    sub.st_g("%pf", sub.iadd(str(PF_OFF_SH), idx_sh, "i64"), sub.fadd(sub.fadd(te_i, te_j), tv_n))
    sub.emit("  br label %done")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return out[: m_s5.start(2)] + snip + out[m_s5.end(2) :]


def _emit_k7_b1_split(fn_name: str, n_ro_str: int) -> str:
    """2-block 1024t `k7_b1_split` (`bid=1` -> `rad_acc[0..487]`, `bid=55` -> `rad_acc[488..975] + ro_acc[0..39]`)
    using 8 threads per `float4` group for 1-pass `shfl_sum8` reduction+zeroing across all 8 stripes."""
    ir = MtgpuIR(fn_name)
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) %theta", "ptr addrspace(1) %pf",
        "ptr addrspace(1) %rad_acc", "ptr addrspace(1) %ro_acc",
        "ptr addrspace(1) %grad", "ptr addrspace(1) %adam_m", "ptr addrspace(1) %adam_v",
        "i32 %K", "i32 %do_adam",
        "float %lr", "float %b1", "float %b2", "float %inv_bc1", "float %inv_bc2", "float %eps",
        "i32 %n_stripes",
    ], maxntidx=1024)
    tid = ir.tid_x()
    b1id = ir.ctaid_x()
    zero = f32_lit(0.0)
    z4 = [zero, zero, zero, zero]
    om_b1 = ir.fsub(f32_lit(1.0), "%b1")
    om_b2 = ir.fsub(f32_lit(1.0), "%b2")
    lr_bc1 = ir.fmul("%lr", "%inv_bc1")

    def st_g4(ptr: str, idx64: str, v4: list[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("gv4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        gp = ir.tmp("gp4")
        ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n  store <4 x float> {t}, ptr addrspace(1) {gp}, align 16")

    def shfl_sum8(v: str) -> str:
        v = ir.fadd(v, ir.shfl_xor_f32(v, 1))
        v = ir.fadd(v, ir.shfl_xor_f32(v, 2))
        return ir.fadd(v, ir.shfl_xor_f32(v, 4))

    def emit_adam4(idx64: str, gs4: list[str], nxt: str) -> None:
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
        ir.emit(f"  br label %{nxt}")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '976')}, label %s1_rad, label %s1_roc\ns1_rad:")
    g_loc = ir.ilshr(tid, "3")
    l8 = ir.iand(tid, "7")
    g_r = ir.iadd(ir.sel(ir.icmp("ne", b1id, "0"), "122", "0", "i32"), g_loc)
    r4_idx = ir.ishl(ir.zext64(g_r), "2", "i64")
    s_ok = ir.icmp("slt", l8, "%n_stripes")
    s_off = ir.imul(ir.zext64(l8), "1232", "i64")
    i0 = ir.iadd(r4_idx, s_off, "i64")
    ir.emit(f"  br i1 {s_ok}, label %r8_l0, label %r8_m\nr8_l0:")
    v0 = ir.ld_g4("%rad_acc", i0)
    st_g4("%rad_acc", i0, z4)
    ir.emit(f"  br i1 {ir.icmp('sgt', '%n_stripes', '8')}, label %r8_l1, label %r8_m\nr8_l1:")
    i1 = ir.iadd(i0, "9856", "i64")
    v1 = ir.ld_g4("%rad_acc", i1)
    st_g4("%rad_acc", i1, z4)
    v01 = [ir.fadd(v0[k], v1[k]) for k in range(4)]
    ir.emit("  br label %r8_m\nr8_m:")
    raw_phis = []
    for k in range(4):
        o = ir.tmp(f"rp{k}")
        ir.emit(f"  {o} = phi float [ {zero}, %s1_rad ], [ {v0[k]}, %r8_l0 ], [ {v01[k]}, %r8_l1 ]")
        raw_phis.append(o)
    phis = [shfl_sum8(o) for o in raw_phis]
    ir.emit(f"  br i1 {ir.icmp('eq', l8, '0')}, label %r8_ad, label %done\nr8_ad:")
    emit_adam4(r4_idx, phis, "done")

    ir.emit("s1_roc:")
    ir.emit(f"  br i1 {ir.icmp('ne', b1id, '0')}, label %ro_c, label %done\nro_c:")
    tr1 = ir.isub(tid, "976")
    if n_ro_str == 1:
        ir.emit(f"  br i1 {ir.icmp('ult', tr1, '10')}, label %ro_go, label %done\nro_go:")
        ro4_idx = ir.ishl(ir.zext64(tr1), "2", "i64")
        g_ro4 = ir.ld_g4("%ro_acc", ro4_idx)
        st_g4("%ro_acc", ro4_idx, z4)
        emit_adam4(ir.iadd(str(OFF_WA1), ro4_idx, "i64"), g_ro4, "done")
    else:
        ir.emit(f"  br i1 {ir.icmp('ult', tr1, '40')}, label %ro_go, label %done\nro_go:")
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
        ir.emit(f"  br i1 {ir.icmp('eq', l4_ro, '0')}, label %ro_ad, label %done\nro_ad:")
        emit_adam4(ir.iadd(str(OFF_WA1), ro4_idx, "i64"), g_ro4, "done")

    ir.emit("done:")
    ir.end_kernel()
    return ir.finish()


def _prepare_k5m_1024() -> Tuple[str, int]:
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
    return k5m_ir, sm_m


def emit_tr_k57_v11_k2_pf2(fn_name: str = "tr_k57_v11_k2_r1_ao") -> Tuple[str, int, int]:
    """55-block 1024t `v11` fused `k57` for `K=2, n_ro=1` with transposed `bst4` `pf2_ks4` (`79r / 0B spill`)."""
    k7_ir, k7_sm = _build_k7_v10_ir(2, 1, unroll_te=False)
    k7_ir = _patch_k7_pf2_bst4_ks4(k7_ir, 2)
    k5m_ir, sm_m = _prepare_k5m_1024()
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
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    return "\n".join(lines) + "\n", 1024, max(k7_sm, sm_m)


def emit_tr_k57_v11_k3_split56(fn_name: str, n_ro_str: int = 1) -> Tuple[str, int, int]:
    """56-block 1024t `v11` fused `k57` for `K=3`: `bid=0: k7_b0 (pf2_ks4)`, `bid=1,55: k7_b1_split (1-pass shfl_sum8)`,
    `bid=2..52: k5c_tc_v2`, `bid=53..54: k5v_f4` (`118r / 0B spill`)."""
    assert n_ro_str in (1, 16)
    k7_ir, k7_sm = _build_k7_v10_ir(3, n_ro_str, unroll_te=True)
    k7_b0 = _patch_k7_pf2_bst4_ks4(k7_ir, 3)
    k7_b0 = re.sub(
        r"  %\S+ = icmp eq i32 %\S+, 0\n  br i1 %\S+, label %b0_start, label %b1_go\nb1_go:\n.*?b0_start:\n",
        "  br label %b0_start\nb0_start:\n",
        k7_b0, count=1, flags=re.S,
    )
    b1_ir = _emit_k7_b1_split("tr_b1s_tmp", n_ro_str)
    k5m_ir, sm_m = _prepare_k5m_1024()
    k5v_ir = _emit_tr_k5v_f4("tr_k5v_tmp")

    d7, b7 = _extract_body_and_decls(k7_b0, "tr_k7_tmp", "k7", "%bid")
    db1, bb1 = _extract_body_and_decls(b1_ir, "tr_b1s_tmp", "b1s", "%b1_id")
    d5m, b5m = _extract_body_and_decls(k5m_ir, "tr_k5m_tmp", "k5m", "%k5_bid")
    d5v, b5v = _extract_body_and_decls(k5v_ir, "tr_k5v_tmp", "k5v", "%k5v_bid")
    all_decls = sorted(d7 | db1 | d5m | d5v | {"declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1"})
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
        "  %is_b0 = icmp eq i32 %bid, 0",
        "  br i1 %is_b0, label %k7_entry, label %chk_b1",
        "chk_b1:",
        "  %is_b1a = icmp eq i32 %bid, 1",
        "  %is_b1b = icmp eq i32 %bid, 55",
        "  %is_b1 = or i1 %is_b1a, %is_b1b",
        "  %b1_id = select i1 %is_b1b, i32 1, i32 0",
        "  br i1 %is_b1, label %b1s_entry, label %k5_chk",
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
        *bb1, "  ret void",
        *b5m, "  ret void",
        *b5v, "  ret void",
        "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    return "\n".join(lines) + "\n", 1024, max(k7_sm, sm_m)
