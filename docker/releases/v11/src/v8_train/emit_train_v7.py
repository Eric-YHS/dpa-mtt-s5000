#!/usr/bin/env python3
"""Stage-1 v7 Self-Contained MTGPU LLVM-IR Kernels (MTT S5000 `mp_31`, 100% 0B Spill, 50-step e <= 7.5e-9).

All kernels are 100% offline CPU-compiled with ZERO runtime/scratch dependencies:
  1. Native Burst-4 FP32 FMA (`@llvm.musa.fma.f.bst4.src012`) in ALL 12 MLP layers (`tr_m2_v7`, `tr_m4_v7`,
     `tr_m2k4m4_n1_v7`, `tr_m2k4m4_coop_v7`).
  2. Zero-`membar.gl` L2-atomic cooperative 3-stage `m2 -> k4 -> m4` fusion (`tr_m2k4m4_coop_v7`, `2 <= N <= 16`,
     `91r / 0B spill`), reducing A08 full step from 6 launches -> 4 launches (`-4.5..-8.1 us`).
  3. 16-stripe `%ro_acc` in `tr_m4_v7(n_ro_str=16)` + `tr_k57_v7(n_ro_str=16)` to eliminate 108-SM atomic
     contention on `A01_N108` (`-3.7 us` full step).
  4. Native Burst-4 FP32 FMA (`@llvm.musa.fma.f.bst4.src12`) in `k5c` Fitting MLP gradient GEMM (`tr_k57_v7`,
     `sp=8` for `N <= 36`, `sp=16` for `N > 36`, `58r / 0B spill`).
"""
from __future__ import annotations

import re
from typing import Tuple

from mtgpu_ir import MTGPU_DATALAYOUT, MtgpuIR, f32_lit
from emit_readout_mubin import S3
from emit_train_part1 import (
    OFF_B0, OFF_B1, OFF_B2, OFF_B3, OFF_W0, OFF_W1, OFF_W2, OFF_W3,
    WTH_W0, WTH_W0T, WTH_W1, WTH_W1T, WTH_W2, WTH_W2T,
)
from emit_train_v5 import _extract_body_and_decls, emit_tr_k7_p20
from emit_train_v6 import (
    M2K4M4_N1_ARGS,
    emit_tr_m2_v6,
    emit_tr_m2k4m4_n1,
    emit_tr_m4_w3p20,
)


def patch_mv_to_bst4(ir_txt: str) -> str:
    """Replace 3x-pipelined `mv1`/`mv2` scalar FMA dot products (6 layers) with native `@llvm.musa.fma.f.bst4.src012`."""
    if "@llvm.musa.fma.f.bst4.src012" not in ir_txt:
        ir_txt = ir_txt.replace(
            "declare float @llvm.fma.f32(float, float, float) #1",
            "declare float @llvm.fma.f32(float, float, float) #1\n"
            "declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1",
            1,
        )
    cnt_mv1 = [0]
    cnt_mv2 = [0]

    def mk_u1(o: int) -> str:
        return (
            rf"  (%\S+) = fpext <4 x half> (%\S+) to <4 x float>\n"
            rf"((?:  %\S+ = add [^\n]+\n)*)"
            rf"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 (%\S+)\n"
            rf"  (%\S+) = load <4 x float>, ptr addrspace\(3\) \{o+4}, align 16\n"
            rf"(?:  %\S+ = extractelement <4 x float> \{o+6}, i32 [0-3]\n){{4}}"
            rf"(?:  %\S+ = extractelement <4 x float> \{o+1}, i32 [0-3]\n  %\S+ = (?:fmul float|call float @llvm\.fma\.f32)[^\n]+\n){{3}}"
            rf"  %\S+ = extractelement <4 x float> \{o+1}, i32 3\n  (%\S+) = call float @llvm\.fma\.f32\([^\n]+\)\n"
        )

    pat_3mv1 = re.compile(mk_u1(0) + mk_u1(7) + mk_u1(14))

    def repl_mv1(m: re.Match) -> str:
        k = cnt_mv1[0]
        cnt_mv1[0] += 1
        out = []
        acc_v = "zeroinitializer"
        final_var = ""
        for u, base in enumerate((1, 8, 15)):
            vf, vh, adds, sp, soff, xv, last_a = [m.group(base + j) for j in range(7)]
            out += [
                f"  {vf} = fpext <4 x half> {vh} to <4 x float>",
                adds.rstrip("\n") if adds else "",
                f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {soff}",
                f"  {xv} = load <4 x float>, ptr addrspace(3) {sp}, align 16",
                f"  %b4a_{k}_{u} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {vf}, <4 x float> {xv}, <4 x float> {acc_v})",
            ]
            acc_v = f"%b4a_{k}_{u}"
            final_var = last_a
        out += [
            f"  %b4e0_{k} = extractelement <4 x float> {acc_v}, i32 0",
            f"  %b4e1_{k} = extractelement <4 x float> {acc_v}, i32 1",
            f"  %b4e2_{k} = extractelement <4 x float> {acc_v}, i32 2",
            f"  %b4e3_{k} = extractelement <4 x float> {acc_v}, i32 3",
            f"  %b4s0_{k} = fadd float %b4e0_{k}, %b4e1_{k}",
            f"  %b4s1_{k} = fadd float %b4e2_{k}, %b4e3_{k}",
            f"  {final_var} = fadd float %b4s0_{k}, %b4s1_{k}",
        ]
        return "\n".join(x for x in out if x) + "\n"

    ir_txt = pat_3mv1.sub(repl_mv1, ir_txt)

    def mk_u2(o: int) -> str:
        return (
            rf"  (%\S+) = fpext <4 x half> (%\S+) to <4 x float>\n"
            rf"((?:  %\S+ = add [^\n]+\n)*)"
            rf"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 (%\S+)\n"
            rf"  (%\S+) = load <4 x float>, ptr addrspace\(3\) \{o+4}, align 16\n"
            rf"(?:  %\S+ = extractelement <4 x float> \{o+6}, i32 [0-3]\n){{4}}"
            rf"((?:  %\S+ = add [^\n]+\n)*)"
            rf"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 (%\S+)\n"
            rf"  (%\S+) = load <4 x float>, ptr addrspace\(3\) \{o+8}, align 16\n"
            rf"(?:  %\S+ = extractelement <4 x float> \{o+10}, i32 [0-3]\n){{4}}"
            rf"(?:  %\S+ = extractelement <4 x float> \{o+1}, i32 [0-3]\n  %\S+ = (?:fmul float|call float @llvm\.fma\.f32)[^\n]+\n  %\S+ = (?:fmul float|call float @llvm\.fma\.f32)[^\n]+\n){{3}}"
            rf"  %\S+ = extractelement <4 x float> \{o+1}, i32 3\n  (%\S+) = call float @llvm\.fma\.f32\([^\n]+\)\n  (%\S+) = call float @llvm\.fma\.f32\([^\n]+\)\n"
        )

    pat_3mv2 = re.compile(mk_u2(0) + mk_u2(12) + mk_u2(24))

    def repl_mv2(m: re.Match) -> str:
        k = cnt_mv2[0]
        cnt_mv2[0] += 1
        out = []
        acca = "zeroinitializer"
        accb = "zeroinitializer"
        fa, fb = "", ""
        for u, base in enumerate((1, 13, 25)):
            vf, vh, adds1, spa, sa, xva, adds2, spb, sb, xvb, la, lb = [m.group(base + j) for j in range(12)]
            out += [
                f"  {vf} = fpext <4 x half> {vh} to <4 x float>",
                adds1.rstrip("\n") if adds1 else "",
                f"  {spa} = getelementptr float, ptr addrspace(3) @global_smem, i32 {sa}",
                f"  {xva} = load <4 x float>, ptr addrspace(3) {spa}, align 16",
                adds2.rstrip("\n") if adds2 else "",
                f"  {spb} = getelementptr float, ptr addrspace(3) @global_smem, i32 {sb}",
                f"  {xvb} = load <4 x float>, ptr addrspace(3) {spb}, align 16",
                f"  %b42a_{k}_{u} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {vf}, <4 x float> {xva}, <4 x float> {acca})",
                f"  %b42b_{k}_{u} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {vf}, <4 x float> {xvb}, <4 x float> {accb})",
            ]
            acca = f"%b42a_{k}_{u}"
            accb = f"%b42b_{k}_{u}"
            fa, fb = la, lb
        for tag, av, fv in (("a", acca, fa), ("b", accb, fb)):
            out += [
                f"  %b42e0_{tag}_{k} = extractelement <4 x float> {av}, i32 0",
                f"  %b42e1_{tag}_{k} = extractelement <4 x float> {av}, i32 1",
                f"  %b42e2_{tag}_{k} = extractelement <4 x float> {av}, i32 2",
                f"  %b42e3_{tag}_{k} = extractelement <4 x float> {av}, i32 3",
                f"  %b42s0_{tag}_{k} = fadd float %b42e0_{tag}_{k}, %b42e1_{tag}_{k}",
                f"  %b42s1_{tag}_{k} = fadd float %b42e2_{tag}_{k}, %b42e3_{tag}_{k}",
                f"  {fv} = fadd float %b42s0_{tag}_{k}, %b42s1_{tag}_{k}",
            ]
        return "\n".join(x for x in out if x) + "\n"

    ir_txt = pat_3mv2.sub(repl_mv2, ir_txt)
    assert cnt_mv1[0] + cnt_mv2[0] == 6, f"expected 6 mv layers, patched mv1={cnt_mv1[0]}, mv2={cnt_mv2[0]}"
    return ir_txt


def patch_12mv_to_bst4(ir_txt: str) -> str:
    """Patch ALL 12 MLP layers (6 in m2 + 6 in m4) inside a fused `m2k4m4` kernel to `@llvm.musa.fma.f.bst4.src012`."""
    p_k4 = ir_txt.index("k4_entry:\n")
    head, tail = ir_txt[:p_k4], ir_txt[p_k4:]
    head = patch_mv_to_bst4(head)
    tail_patched = patch_mv_to_bst4("declare float @llvm.fma.f32(float, float, float) #1\n" + tail)
    tail_patched = tail_patched.split("\n", 2)[2].replace("%b4", "%m4b4")
    return head + tail_patched


def emit_tr_m2_v7(fn_name: str = "tr_m2_v7") -> Tuple[str, int, int]:
    """768t `m2_v6` upgraded with native `bst4.src012` FP32 FMA (`51r / 0B spill` with `ldst+hilat`)."""
    ir_txt, bx, sm = emit_tr_m2_v6(fn_name)
    return patch_mv_to_bst4(ir_txt), bx, sm


def emit_tr_m4_v7(fn_name: str = "tr_m4_v7", n_ro_str: int = 1) -> Tuple[str, int, int]:
    """768t `m4_w3p20` upgraded with native `bst4.src012` FP32 FMA + optional `n_ro_str`-stripe `%ro_acc` (`75-76r / 0B spill`)."""
    assert n_ro_str in (1, 4, 8, 16)
    ir_txt, bx, sm = emit_tr_m4_w3p20(fn_name)
    ir_txt = patch_mv_to_bst4(ir_txt)
    if n_ro_str == 1:
        return ir_txt, bx, sm

    atom = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)", ir_txt).group(1)
    a64 = re.search(rf"  (%\S+) = sext i32 {re.escape(atom)} to i64", ir_txt).group(1)
    ir_txt = ir_txt.replace(
        f"  {a64} = sext i32 {atom} to i64\n",
        f"  {a64} = sext i32 {atom} to i64\n"
        f"  %ros_m = and i32 {atom}, {n_ro_str - 1}\n"
        f"  %ros_64 = zext i32 %ros_m to i64\n"
        f"  %ros_off = mul nuw nsw i64 %ros_64, 72\n",
        1,
    )
    cnt = [0]

    def repl_ro(m: re.Match) -> str:
        k = cnt[0]
        cnt[0] += 1
        p_v, idx64, val_v = m.group(1), m.group(2), m.group(3)
        return (
            f"  %ros_i_{k} = add nuw nsw i64 %ros_off, {idx64}\n"
            f"  {p_v} = getelementptr float, ptr addrspace(1) %ro_acc, i64 %ros_i_{k}\n"
            f"  %ros_o_{k} = atomicrmw fadd ptr addrspace(1) {p_v}, float {val_v} monotonic, align 4"
        )

    ir_txt = re.sub(
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %ro_acc, i64 (%\S+)\n"
        r"  %\S+ = atomicrmw fadd ptr addrspace\(1\) \1, float (%\S+) monotonic, align 4",
        repl_ro,
        ir_txt,
    )
    assert cnt[0] == 4, f"expected 4 ro_acc atomics in m4, got {cnt[0]}"
    return ir_txt, bx, sm


def emit_tr_m2k4m4_n1_v7(fn_name: str = "tr_m2k4m4_n1_v7") -> Tuple[str, int, int]:
    """Single-CTA `N == 1` fused `m2 -> k4 -> m4` with all 12 MLP layers on `bst4.src012` (`101r / 0B spill`)."""
    ir_txt, bx, sm = emit_tr_m2k4m4_n1(fn_name)
    return patch_12mv_to_bst4(ir_txt), bx, sm


def _patch_store_to_l2_xchg(ir_s: str, ptr_name: str, tag: str) -> Tuple[str, int]:
    cnt = [0]
    pat = re.compile(
        rf"(  (%\S+) = getelementptr float, ptr addrspace\(1\) {re.escape(ptr_name)}, i64 [^\n]+\n)"
        r"  store float (%\S+|0x[0-9A-Fa-f]+), ptr addrspace\(1\) \2, align 4"
    )

    def repl(m: re.Match) -> str:
        k = cnt[0]
        cnt[0] += 1
        gep_ln, p_var, v_var = m.group(1), m.group(2), m.group(3)
        return (
            f"{gep_ln}"
            f"  %{tag}_i_{k} = bitcast float {v_var} to i32\n"
            f"  %{tag}_o_{k} = atomicrmw xchg ptr addrspace(1) {p_var}, i32 %{tag}_i_{k} monotonic, align 4"
        )

    return pat.sub(repl, ir_s), cnt[0]


def _emit_k4_coop_smem(fn_name: str = "tr_k4_coop_tmp") -> str:
    """768t L2-coherent `k4` for `tr_m2k4m4_coop_v7` (`1 <= N <= 56`, SMEM[256..256+N*48-1] disjoint from [5600..6691])."""
    bx = 768
    nw = bx // 32
    e_step = bx // 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %src",
        "ptr addrspace(1) readonly %rev_e", "ptr addrspace(1) readonly %inv_r",
        "ptr addrspace(1) readonly %u", "ptr addrspace(1) readonly %chi",
        "ptr addrspace(1) readonly %dchi_dr", "ptr addrspace(1) readonly %b2",
        "ptr addrspace(1) readonly %ephi", "ptr addrspace(1) %dm",
        "ptr addrspace(1) readonly %f_true", "ptr addrspace(1) %y_atom",
        "ptr addrspace(1) readonly %e_tgts", "ptr addrspace(1) %v",
        "ptr addrspace(1) writeonly %scalars",
        "float %pe", "float %pf", "i32 %N", "i32 %E",
    ], maxntidx=bx)
    tid = ir.tid_x()
    atom = ir.ctaid_x()
    a64 = ir.sext64(atom)
    E64 = ir.sext64("%E")
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    e_loc = ir.ilshr(tid, "2")
    o = ir.iand(tid, "3")
    o64 = ir.zext64(o)
    is_o0 = ir.icmp("eq", o, "0")

    def ld_l2_f32(ptr_nm: str, idx64: str) -> str:
        p = ir.tmp("l2p")
        vi = ir.tmp("l2i")
        vf = ir.tmp("l2f")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {ptr_nm}, i64 {idx64}")
        ir.emit(f"  {vi} = atomicrmw add ptr addrspace(1) {p}, i32 0 monotonic, align 4")
        ir.emit(f"  {vf} = bitcast i32 {vi} to float")
        return vf

    def st_l2_f32(ptr_nm: str, idx64: str, val: str):
        p = ir.tmp("s2p")
        vi = ir.tmp("s2i")
        vo = ir.tmp("s2o")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {ptr_nm}, i64 {idx64}")
        ir.emit(f"  {vi} = bitcast float {val} to i32")
        ir.emit(f"  {vo} = atomicrmw xchg ptr addrspace(1) {p}, i32 {vi} monotonic, align 4")

    n48 = ir.imul("%N", "48")
    ir.emit("  br label %ld_lp\nld_lp:")
    li = ir.tmp("li")
    lin = ir.tmp("lin")
    ir.emit(f"  {li} = phi i32 [ {tid}, %entry ], [ {lin}, %ld_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', li, n48)}, label %ld_b, label %ld_e\nld_b:")
    ir.st_s(ir.iadd("256", li), ld_l2_f32("%dm", ir.zext64(li)))
    ir.emit(f"  {lin} = add nuw nsw i32 {li}, {bx}\n  br label %ld_lp\nld_e:")
    ir.syncthreads()

    dmi_sb = ir.iadd("256", ir.imul(atom, "48"))
    dmi_o = ir.iadd(dmi_sb, o)
    rb = ir.ld_g("%row_ptr", a64, "i32", 4)
    re_end = ir.ld_g("%row_ptr", ir.iadd(a64, "1", "i64"), "i32", 4)
    e_start = ir.iadd(rb, e_loc)

    ir.emit("  br label %elp\nelp:")
    ep = ir.tmp("e")
    en = ir.tmp("en")
    fx = ir.tmp("fx")
    fy = ir.tmp("fy")
    fz = ir.tmp("fz")
    fxn = ir.tmp("fxn")
    fyn = ir.tmp("fyn")
    fzn = ir.tmp("fzn")
    ir.emit(f"  {ep} = phi i32 [ {e_start}, %ld_e ], [ {en}, %emerge ]")
    ir.emit(f"  {fx} = phi float [ {zero}, %ld_e ], [ {fxn}, %emerge ]")
    ir.emit(f"  {fy} = phi float [ {zero}, %ld_e ], [ {fyn}, %emerge ]")
    ir.emit(f"  {fz} = phi float [ {zero}, %ld_e ], [ {fzn}, %emerge ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ep, re_end)}, label %ebody, label %red\nebody:")
    e64 = ir.sext64(ep)
    j_i = ir.ld_g("%src", e64, "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('ne', j_i, atom)}, label %ecomp, label %emerge\necomp:")
    dmj_sb = ir.iadd("256", ir.imul(j_i, "48"))
    dmj_o = ir.iadd(dmj_sb, o)
    re64 = ir.sext64(ir.ld_g("%rev_e", e64, "i32", 4))
    inv_r = ir.ld_g("%inv_r", e64)
    chi = ir.ld_g("%chi", e64)
    dchi = ir.ld_g("%dchi_dr", e64)
    ux = ir.ld_g("%u", e64)
    uy = ir.ld_g("%u", ir.iadd(E64, e64, "i64"))
    uz = ir.ld_g("%u", ir.iadd(ir.imul("2", E64, "i64"), e64, "i64"))
    ei_row = ir.ishl(e64, "4", "i64")
    ej_row = ir.ishl(re64, "4", "i64")
    chi2 = ir.fmul(chi, chi)
    dd0_s = ir.fadd(ir.ld_s(dmi_sb), ir.ld_s(dmj_sb))
    ddp_s = ir.fadd(ir.ld_s(ir.iadd(dmi_sb, "1")), ir.ld_s(ir.iadd(dmj_sb, "1")))
    dE_dchi0 = ir.fma(ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ddp_s, ir.fmul(ir.fmul(f32_lit(2.0), chi), dd0_s))
    dE_dchi = ir.sel(is_o0, dE_dchi0, zero)
    phi_i = ir.ld_g("%ephi", ir.iadd(ei_row, o64, "i64"))
    phi_j = ir.ld_g("%ephi", ir.iadd(ej_row, o64, "i64"))
    dai = zero
    daj = zero
    g_u = []
    for m, um in enumerate((ux, uy, uz)):
        di = ir.ld_s(ir.iadd(dmi_o, str(12 + m * 4)))
        dj = ir.ld_s(ir.iadd(dmj_o, str(12 + m * 4)))
        dai = ir.fma(um, di, dai)
        daj = ir.fma(ir.fneg(um), dj, daj)
        g_u.append(ir.fmul(ir.fma(ir.fneg(phi_j), dj, ir.fmul(phi_i, di)), chi))
    g_ux, g_uy, g_uz = g_u
    for m in range(5):
        bm_v = ir.ld_g("%b2", e64 if m == 0 else ir.iadd(ir.imul(str(m), E64, "i64"), e64, "i64"))
        di = ir.ld_s(ir.iadd(dmi_o, str(24 + m * 4)))
        dj = ir.ld_s(ir.iadd(dmj_o, str(24 + m * 4)))
        dai = ir.fma(bm_v, di, dai)
        daj = ir.fma(bm_v, dj, daj)
        dbm = ir.fmul(ir.fma(phi_j, dj, ir.fmul(phi_i, di)), chi)
        if m == 0:
            c = ir.fmul(s3l, dbm)
            g_ux = ir.fma(c, uy, g_ux)
            g_uy = ir.fma(c, ux, g_uy)
        elif m == 1:
            c = ir.fmul(s3l, dbm)
            g_uy = ir.fma(c, uz, g_uy)
            g_uz = ir.fma(c, uy, g_uz)
        elif m == 2:
            g_ux = ir.fma(ir.fneg(dbm), ux, g_ux)
            g_uy = ir.fma(ir.fneg(dbm), uy, g_uy)
            g_uz = ir.fma(ir.fmul(f32_lit(2.0), dbm), uz, g_uz)
        elif m == 3:
            c = ir.fmul(s3l, dbm)
            g_ux = ir.fma(c, uz, g_ux)
            g_uz = ir.fma(c, ux, g_uz)
        else:
            c = ir.fmul(s3l, dbm)
            g_ux = ir.fma(c, ux, g_ux)
            g_uy = ir.fma(ir.fneg(c), uy, g_uy)
    dE_dchi = ir.fma(phi_j, daj, ir.fma(phi_i, dai, dE_dchi))
    dphi_i0 = ir.ld_g("%ephi", ir.iadd(ei_row, ir.iadd("8", o64, "i64"), "i64"))
    dphi_j0 = ir.ld_g("%ephi", ir.iadd(ej_row, ir.iadd("8", o64, "i64"), "i64"))
    ci_tot = ir.fma(chi, dai, ir.ld_s(ir.iadd(dmi_o, "4")))
    cj_tot = ir.fma(chi, daj, ir.ld_s(ir.iadd(dmj_o, "4")))
    dE_dr_phi = ir.fma(cj_tot, dphi_j0, ir.fmul(ci_tot, dphi_i0))
    dphi_i1 = ir.ld_g("%ephi", ir.iadd(ei_row, ir.iadd("12", o64, "i64"), "i64"))
    dphi_j1 = ir.ld_g("%ephi", ir.iadd(ej_row, ir.iadd("12", o64, "i64"), "i64"))
    dE_dr_phi = ir.fma(ir.ld_s(ir.iadd(dmj_o, "8")), dphi_j1, ir.fma(ir.ld_s(ir.iadd(dmi_o, "8")), dphi_i1, dE_dr_phi))
    dE_dr = ir.fma(dE_dchi, dchi, dE_dr_phi)
    sc_u = ir.fma(ir.fneg(ir.dot3(g_ux, g_uy, g_uz, ux, uy, uz)), inv_r, dE_dr)
    fx_u = ir.fadd(fx, ir.fma(sc_u, ux, ir.fmul(g_ux, inv_r)))
    fy_u = ir.fadd(fy, ir.fma(sc_u, uy, ir.fmul(g_uy, inv_r)))
    fz_u = ir.fadd(fz, ir.fma(sc_u, uz, ir.fmul(g_uz, inv_r)))
    ir.emit("  br label %emerge\nemerge:")
    ir.emit(f"  {fxn} = phi float [ {fx}, %ebody ], [ {fx_u}, %ecomp ]")
    ir.emit(f"  {fyn} = phi float [ {fy}, %ebody ], [ {fy_u}, %ecomp ]")
    ir.emit(f"  {fzn} = phi float [ {fz}, %ebody ], [ {fz_u}, %ecomp ]")
    ir.emit(f"  {en} = add i32 {ep}, {e_step}\n  br label %elp\nred:")
    fx = ir.shfl_sum32(fx)
    fy = ir.shfl_sum32(fy)
    fz = ir.shfl_sum32(fz)
    lane = ir.iand(tid, "31")
    wid = ir.ilshr(tid, "5")
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %w_st, label %red_s\nw_st:")
    ir.st_s(wid, fx)
    ir.st_s(ir.iadd(str(nw), wid), fy)
    ir.st_s(ir.iadd(str(2 * nw), wid), fz)
    ir.emit("  br label %red_s\nred_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '3')}, label %wb_v, label %chk_ge\nwb_v:")
    nf = ir.sitofp32("%N")
    v_coef = ir.fdiv_fast(ir.fmul(f32_lit(-2.0), "%pf"), ir.fmul(f32_lit(3.0), nf))
    wb_b = ir.imul(tid, str(nw))
    sv = ir.ld_s(wb_b)
    for k in range(1, nw):
        sv = ir.fadd(sv, ir.ld_s(ir.iadd(wb_b, str(k))))
    a3d = ir.iadd(ir.imul(a64, "3", "i64"), ir.zext64(tid), "i64")
    st_l2_f32("%v", a3d, ir.fmul(v_coef, ir.fsub(sv, ir.ld_g("%f_true", a3d))))
    ir.emit("  br label %done\nchk_ge:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, '32'), ir.icmp('ult', tid, '64'), 'i1')}, label %ge_ent, label %done\nge_ent:")
    ln_g = ir.isub(tid, "32")
    ir.emit("  br label %yg_lp\nyg_lp:")
    yi = ir.tmp("yi")
    yin = ir.tmp("yin")
    ys = ir.tmp("ys")
    ysn = ir.tmp("ysn")
    ir.emit(f"  {yi} = phi i32 [ {ln_g}, %ge_ent ], [ {yin}, %yg_b ]\n  {ys} = phi float [ {zero}, %ge_ent ], [ {ysn}, %yg_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', yi, '%N')}, label %yg_b, label %yg_e\nyg_b:")
    ir.emit(f"  {ysn} = fadd float {ys}, {ld_l2_f32('%y_atom', ir.zext64(yi))}\n  {yin} = add nuw nsw i32 {yi}, 32\n  br label %yg_lp\nyg_e:")
    ep_tot = ir.shfl_sum32(ys)
    ir.emit(f"  br i1 {ir.icmp('eq', ln_g, '0')}, label %yg_st, label %done\nyg_st:")
    nf_g = ir.sitofp32("%N")
    de_g = ir.fsub(ep_tot, ir.ld_g("%e_tgts", "0"))
    gE_b1 = ir.fdiv_fast(ir.fmul(ir.fmul(f32_lit(2.0), "%pe"), de_g), ir.fmul(nf_g, nf_g))
    ir.st_s("5954", gE_b1)
    ir.emit(f"  br i1 {ir.icmp('eq', atom, '0')}, label %yg_sc, label %done\nyg_sc:")
    ir.st_g("%scalars", "0", gE_b1)
    ir.st_g("%scalars", "11", ir.fmul(gE_b1, nf_g))
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish()


def emit_tr_m2k4m4_coop_v7(fn_name: str = "tr_m2k4m4_coop_v7") -> Tuple[str, int, int]:
    """`gx = N` (`1 <= N <= 56`, routed for `2 <= N <= 16`), `bx = 768`, ZERO-`membar.gl` L2-atomic cooperative
    `m2_v7 -> k4_coop -> m4_v7` with all 12 MLP layers on `bst4.src012` (`91r / 0B spill`).
    Args (43): `M2K4M4_N1_ARGS (41)` + `ptr addrspace(1) %bar_cnt, ptr addrspace(1) %bar_gen`.
    """
    m2_ir, _, _ = emit_tr_m2_v6("tr_m2_tmp")
    k4_ir = _emit_k4_coop_smem("tr_k4_tmp")
    m4_ir, _, _ = emit_tr_m4_w3p20("tr_m4_tmp")

    m2_ir = re.sub(
        r"  %\S+ = icmp ult i32 %\S+, 80\n  br i1 %\S+, label %st_roc, label %pc_start\nst_roc:\n(?:  [^\n]+\n)+?  br label %pc_start\n",
        "  br label %pc_start\n",
        m2_ir,
        count=1,
    )
    m_cch = re.search(r"l0_a:.*?add (?:nuw nsw )?i32 5612, (%\S+)", m2_ir, re.S)
    assert m_cch, "l0_a c_ch not found"
    c_ch_v = m_cch.group(1)

    def _stash_fc_slot(ir_s: str, blk_lbl: str, dst_a: int, dst_b: int) -> str:
        idx_b = ir_s.index(f"{blk_lbl}:\n")
        idx_e = ir_s.index("  br label %", idx_b)
        stores = re.findall(r"  store float (%\S+), ptr addrspace\(1\) (%\S+), align 4", ir_s[idx_b:idx_e])
        assert len(stores) == 3
        ds_val, dds_val = stores[1][0], stores[2][0]
        extra = (
            f"  %stf_{dst_a} = add nuw nsw i32 {dst_a}, {c_ch_v}\n"
            f"  %stp_{dst_a} = getelementptr float, ptr addrspace(3) @global_smem, i32 %stf_{dst_a}\n"
            f"  store float {ds_val}, ptr addrspace(3) %stp_{dst_a}, align 4\n"
            f"  %stf_{dst_b} = add nuw nsw i32 {dst_b}, {c_ch_v}\n"
            f"  %stp_{dst_b} = getelementptr float, ptr addrspace(3) @global_smem, i32 %stf_{dst_b}\n"
            f"  store float {dds_val}, ptr addrspace(3) %stp_{dst_b}, align 4\n"
        )
        return ir_s[:idx_e] + extra + ir_s[idx_e:]

    m2_ir = _stash_fc_slot(m2_ir, "l0_a", 6032, 6128)
    m2_ir = _stash_fc_slot(m2_ir, "l1_a", 6224, 6320)
    m2_ir = _stash_fc_slot(m2_ir, "l2_a", 6416, 6512)
    m2_ir, n_dm = _patch_store_to_l2_xchg(m2_ir, "%dm", "l2dm")
    m2_ir, n_ya = _patch_store_to_l2_xchg(m2_ir, "%y_atom", "l2ya")
    assert n_dm == 5 and n_ya == 1, f"expected 5 dm & 1 ya stores, got {n_dm}, {n_ya}"

    m4_ir, nsub = re.subn(
        r"pa_const:\n.*?\npa_s0:",
        "pa_const:\n  br label %pa_s0\npa_s0:",
        m4_ir,
        count=1,
        flags=re.S,
    )
    assert nsub == 1, "pa_const patch failed in m4_w3p20"
    m4_tid = re.search(r"^  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)$", m4_ir, re.M).group(1)
    m4_ir, nsub_z = re.subn(
        r"(pa_s0:\n  tail call void @llvm\.musa\.syncthreads\.lm\(\)\n  %\S+ = icmp ult i32 %\S+, 672\n  br i1 %\S+, label %pa_r1, label )%pa_s1",
        r"\1%pa_z96\npa_z96:\n"
        f"  %z96_i = sub nuw nsw i32 {m4_tid}, 672\n"
        "  %z96_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %z96_i\n"
        "  store float 0x0000000000000000, ptr addrspace(3) %z96_p, align 4\n"
        "  br label %pa_s1",
        m4_ir,
        count=1,
    )
    assert nsub_z == 1, "pa_z96 patch failed"

    vcnt = [0]

    def repl_v(m: re.Match) -> str:
        k = vcnt[0]
        vcnt[0] += 1
        idx64, val_v = m.group(2), m.group(3)
        return (
            f"  %vs32_{k} = trunc i64 {idx64} to i32\n"
            f"  %vsp_{k} = getelementptr float, ptr addrspace(3) @global_smem, i32 %vs32_{k}\n"
            f"  {val_v} = load float, ptr addrspace(3) %vsp_{k}, align 4"
        )

    m4_ir = re.sub(
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %v, i64 (%\S+)\n  (%\S+) = load float, ptr addrspace\(1\) \1, align 4",
        repl_v,
        m4_ir,
    )
    assert vcnt[0] == 9, f"expected 9 %v loads in m4_w3p20, got {vcnt[0]}"

    d2, b2 = _extract_body_and_decls(m2_ir, "tr_m2_tmp", "m2", "%bid")
    d4k, b4k = _extract_body_and_decls(k4_ir, "tr_k4_tmp", "k4", "%bid")
    d4m, b4m = _extract_body_and_decls(m4_ir, "tr_m4_tmp", "m4", "%bid")
    all_decls = sorted(d2 | d4k | d4m | {
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })

    reloc = [
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %r_lt40  = icmp ult i32 %tid, 40",
        "  %r_lt150 = icmp ult i32 %tid, 150",
        "  %r_lt230 = icmp ult i32 %tid, 230",
        "  %r_lt326 = icmp ult i32 %tid, 326",
        "  %r_so1 = select i1 %r_lt40, i32 5312, i32 5382",
        "  %r_so2 = select i1 %r_lt230, i32 %r_so1, i32 5670",
        "  %r_so3 = select i1 %r_lt326, i32 %r_so2, i32 5706",
        "  %r_srcA = add nuw nsw i32 %r_so3, %tid",
        "  %r_do1 = select i1 %r_lt150, i32 5600, i32 5642",
        "  %r_do2 = select i1 %r_lt230, i32 %r_do1, i32 6314",
        "  %r_do3 = select i1 %r_lt326, i32 %r_do2, i32 5642",
        "  %r_dstA = add nuw nsw i32 %r_do3, %tid",
        "  %r_spA = getelementptr float, ptr addrspace(3) @global_smem, i32 %r_srcA",
        "  %r_vA = load float, ptr addrspace(3) %r_spA, align 4",
        "  %r_hasB = icmp ult i32 %tid, 134",
        "  br i1 %r_hasB, label %r_ldB, label %r_mB",
        "r_ldB:",
        "  %r_srcB = add nuw nsw i32 6474, %tid",
        "  %r_spB = getelementptr float, ptr addrspace(3) @global_smem, i32 %r_srcB",
        "  %r_vB0 = load float, ptr addrspace(3) %r_spB, align 4",
        "  br label %r_mB",
        "r_mB:",
        "  %r_vB = phi float [ %r_vB0, %r_ldB ], [ 0.000000e+00, %m2__exit ]",
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %r_dpA = getelementptr float, ptr addrspace(3) @global_smem, i32 %r_dstA",
        "  store float %r_vA, ptr addrspace(3) %r_dpA, align 4",
        "  br i1 %r_hasB, label %r_stB, label %r_dn",
        "r_stB:",
        "  %r_dstB = add nuw nsw i32 6410, %tid",
        "  %r_dpB = getelementptr float, ptr addrspace(3) @global_smem, i32 %r_dstB",
        "  store float %r_vB, ptr addrspace(3) %r_dpB, align 4",
        "  br label %r_dn",
        "r_dn:",
    ]

    def gbar_l2(tag: str) -> list[str]:
        return [
            "  tail call void @llvm.musa.syncthreads.lm()",
            f"  %{tag}_gt1 = icmp sgt i32 %N, 1",
            f"  br i1 %{tag}_gt1, label %{tag}_chk, label %{tag}_done",
            f"{tag}_chk:",
            f"  %{tag}_t0 = icmp eq i32 %tid, 0",
            f"  br i1 %{tag}_t0, label %{tag}_go, label %{tag}_done",
            f"{tag}_go:",
            f"  %{tag}_g0 = atomicrmw add ptr addrspace(1) %bar_gen, i32 0 monotonic, align 4",
            f"  %{tag}_oc = atomicrmw add ptr addrspace(1) %bar_cnt, i32 1 monotonic, align 4",
            f"  %{tag}_nm1 = sub nsw i32 %N, 1",
            f"  %{tag}_last = icmp eq i32 %{tag}_oc, %{tag}_nm1",
            f"  br i1 %{tag}_last, label %{tag}_l, label %{tag}_w",
            f"{tag}_l:",
            f"  %{tag}_zc = atomicrmw xchg ptr addrspace(1) %bar_cnt, i32 0 monotonic, align 4",
            f"  %{tag}_ng = atomicrmw add ptr addrspace(1) %bar_gen, i32 1 monotonic, align 4",
            f"  br label %{tag}_done",
            f"{tag}_w:",
            f"  %{tag}_gc = atomicrmw add ptr addrspace(1) %bar_gen, i32 0 monotonic, align 4",
            f"  %{tag}_eq = icmp eq i32 %{tag}_gc, %{tag}_g0",
            f"  br i1 %{tag}_eq, label %{tag}_w, label %{tag}_done",
            f"{tag}_done:",
            "  tail call void @llvm.musa.syncthreads.lm()",
        ]

    preload_v = [
        "  %pv_n3 = mul nsw i32 %N, 3",
        "  %pv_ok = icmp slt i32 %tid, %pv_n3",
        "  br i1 %pv_ok, label %pv_ld, label %pv_s",
        "pv_ld:",
        "  %pv_i64 = zext i32 %tid to i64",
        "  %pv_gp = getelementptr float, ptr addrspace(1) %v, i64 %pv_i64",
        "  %pv_vi = atomicrmw add ptr addrspace(1) %pv_gp, i32 0 monotonic, align 4",
        "  %pv_vf = bitcast i32 %pv_vi to float",
        "  %pv_sp = getelementptr float, ptr addrspace(3) @global_smem, i32 %tid",
        "  store float %pv_vf, ptr addrspace(3) %pv_sp, align 4",
        "  br label %pv_s",
        "pv_s:",
        "  tail call void @llvm.musa.syncthreads.lm()",
    ]

    args = list(M2K4M4_N1_ARGS) + ["ptr addrspace(1) %bar_cnt", "ptr addrspace(1) %bar_gen"]
    smem_bytes = 6692 * 4
    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(args)}) local_unnamed_addr #0 {{",
        "entry:",
        "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %tid = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        "  br label %m2_entry",
        *b2,
        *reloc,
        *gbar_l2("gb1"),
        "  br label %k4_entry",
        *b4k,
        *gbar_l2("gb2"),
        *preload_v,
        "  br label %m4_entry",
        *b4m,
        "  ret void",
        "}", "",
        "attributes #0 = { nofree nounwind }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 768}}', "",
    ]
    return patch_12mv_to_bst4("\n".join(lines) + "\n"), 768, smem_bytes


def _emit_k5c_sp_bst4(fn_name: str, sp: int = 16) -> Tuple[str, int, int]:
    """Split-N Fitting MLP grad+Adam+wT using native `@llvm.musa.fma.f.bst4.src12` (`sp in {4, 8, 16}`)."""
    assert sp in (4, 8, 16)
    smem_bytes = sp * 512 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %desc", "ptr addrspace(1) readonly %desc_dot",
        "ptr addrspace(1) readonly %fc", "ptr addrspace(1) readonly %dfc",
        "ptr addrspace(1) readonly %scalars", "ptr addrspace(1) writeonly %grad",
        "i32 %N", "i32 %N_frame",
        "ptr addrspace(1) %theta", "ptr addrspace(1) writeonly %wT",
        "ptr addrspace(1) %adam_m", "ptr addrspace(1) %adam_v",
        "i32 %do_adam", "float %lr", "float %b1", "float %b2", "float %inv_bc1", "float %inv_bc2", "float %eps",
    ], maxntidx=1024)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero = f32_lit(0.0)
    is_adam = ir.icmp("ne", "%do_adam", "0")
    om_b1 = ir.fsub(f32_lit(1.0), "%b1")
    om_b2 = ir.fsub(f32_lit(1.0), "%b2")
    lr_bc1 = ir.fmul("%lr", "%inv_bc1")

    def ld_g4_v(ptr_n: str, idx64: str) -> str:
        p = ir.tmp("gp4")
        v = ir.tmp("gv4")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {ptr_n}, i64 {idx64}\n  {v} = load <4 x float>, ptr addrspace(1) {p}, align 16")
        return v

    def st_s4_v(base_i: str, v4: str):
        sp_v = ir.tmp("sp4")
        ir.emit(f"  {sp_v} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {v4}, ptr addrspace(3) {sp_v}, align 16")

    def bst4(s: str, v: str, a: str) -> str:
        r = ir.tmp("b4")
        ir.emit(f"  {r} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {s}, <4 x float> {v}, <4 x float> {a})")
        return r

    def emit_adam1(idx64: str, gv: str) -> str:
        m = ir.fma(om_b1, gv, ir.fmul("%b1", ir.ld_g("%adam_m", idx64)))
        v = ir.fma(om_b2, ir.fmul(gv, gv), ir.fmul("%b2", ir.ld_g("%adam_v", idx64)))
        ir.st_g("%adam_m", idx64, m)
        ir.st_g("%adam_v", idx64, v)
        th = ir.fsub(ir.ld_g("%theta", idx64), ir.fmul(ir.fmul(lr_bc1, m), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v, "%inv_bc2")), "%eps"))))
        ir.st_g("%theta", idx64, th)
        return th

    def st_wT_one(fwd_base: str, trn_base: str, row_v: str, col_v: str, th_v: str):
        hv = ir.tmp("hv")
        ir.emit(f"  {hv} = fptrunc float {th_v} to half")
        fl = ir.ior(ir.ishl(ir.iand(col_v, "3"), "3"), ir.iand(ir.ilshr(row_v, "2"), "7"), "i32")
        floc = ir.iadd(ir.iadd(ir.imul(ir.ilshr(col_v, "2"), "384"), ir.ishl(ir.ilshr(row_v, "5"), "7")), ir.iadd(ir.ishl(fl, "2"), ir.iand(row_v, "3")))
        pf = ir.tmp("pwf")
        ir.emit(f"  {pf} = getelementptr half, ptr addrspace(1) %wT, i64 {ir.zext64(ir.iadd(fwd_base, floc))}\n  store half {hv}, ptr addrspace(1) {pf}, align 2")
        tl = ir.ior(ir.ishl(ir.iand(row_v, "3"), "3"), ir.iand(ir.ilshr(col_v, "2"), "7"), "i32")
        tloc = ir.iadd(ir.iadd(ir.imul(ir.ilshr(row_v, "2"), "384"), ir.ishl(ir.ilshr(col_v, "5"), "7")), ir.iadd(ir.ishl(tl, "2"), ir.iand(col_v, "3")))
        pt = ir.tmp("pwt")
        ir.emit(f"  {pt} = getelementptr half, ptr addrspace(1) %wT, i64 {ir.zext64(ir.iadd(trn_base, tloc))}\n  store half {hv}, ptr addrspace(1) {pt}, align 2")

    ir.emit(f"  br i1 {ir.icmp('slt', bid, '51')}, label %mat_tile, label %vec_blk\nmat_tile:")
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

    g = ir.ilshr(tid, "6")
    lt = ir.iand(tid, "63")
    wy = ir.ilshr(lt, "3")
    wx = ir.iand(lt, "7")
    r_loc = ir.ishl(wy, "1")
    c_loc = ir.ishl(wx, "2")
    r_glob = ir.iadd(r_base, r_loc)
    act_ok = ir.iand(ir.icmp("ult", g, str(sp)), ir.icmp("slt", r_glob, R_max), "i1")
    ap_col = ir.zext64(ir.iadd(p_off, r_glob))
    ad_col = ir.zext64(ir.iadd(pd_off, r_glob))
    bp_col = ir.zext64(ir.iadd(q_off, ir.iadd(c_base, c_loc)))
    bd_col = ir.zext64(ir.iadd(qd_off, ir.iadd(c_base, c_loc)))

    ir.emit(f"  br i1 {act_ok}, label %alp_ent, label %alp_z\nalp_ent:\n  br label %alp\nalp:")
    ii = ir.tmp("ii")
    iin = ir.tmp("iin")
    a0 = ir.tmp("a0")
    a1 = ir.tmp("a1")
    a0n = ir.tmp("a0n")
    a1n = ir.tmp("a1n")
    ir.emit(f"  {ii} = phi i32 [ {g}, %alp_ent ], [ {iin}, %alp_b ]")
    ir.emit(f"  {a0} = phi <4 x float> [ zeroinitializer, %alp_ent ], [ {a0n}, %alp_b ]")
    ir.emit(f"  {a1} = phi <4 x float> [ zeroinitializer, %alp_ent ], [ {a1n}, %alp_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ii, '%N')}, label %alp_b, label %alp_st\nalp_b:")
    ii64 = ir.sext64(ii)
    p_rb = ir.imul(ii64, p_stride, "i64")
    q_rb = ir.imul(ii64, "864", "i64")
    ap0, ap1 = ir.ld_g2(p_ptr, ir.iadd(p_rb, ap_col, "i64"))
    ad0, ad1 = ir.ld_g2(pd_ptr, ir.iadd(p_rb, ad_col, "i64"))
    bp = ld_g4_v("%dfc", ir.iadd(q_rb, bp_col, "i64"))
    bd = ld_g4_v("%dfc", ir.iadd(q_rb, bd_col, "i64"))
    t0 = bst4(ap0, bp, a0)
    ir.emit(f"  {a0n} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {ad0}, <4 x float> {bd}, <4 x float> {t0})")
    t1 = bst4(ap1, bp, a1)
    ir.emit(f"  {a1n} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {ad1}, <4 x float> {bd}, <4 x float> {t1})")
    ir.emit(f"  {iin} = add nuw nsw i32 {ii}, {sp}\n  br label %alp\nalp_z:\n  br label %alp_st\nalp_st:")
    r0 = ir.tmp("r0")
    r1 = ir.tmp("r1")
    ir.emit(f"  {r0} = phi <4 x float> [ {a0}, %alp ], [ zeroinitializer, %alp_z ]")
    ir.emit(f"  {r1} = phi <4 x float> [ {a1}, %alp ], [ zeroinitializer, %alp_z ]")
    ir.emit(f"  br i1 {ir.icmp('ult', g, str(sp))}, label %st_sm, label %sm_s\nst_sm:")
    sb0 = ir.iadd(ir.ishl(g, "9"), ir.iadd(ir.ishl(r_loc, "5"), c_loc))
    st_s4_v(sb0, r0)
    st_s4_v(ir.iadd(sb0, "32"), r1)
    ir.emit("  br label %sm_s\nsm_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '512')}, label %red_go, label %done\nred_go:")
    ty = ir.ilshr(tid, "5")
    tx = ir.iand(tid, "31")
    row = ir.iadd(r_base, ty)
    col = ir.iadd(c_base, tx)
    fwd_base = ir.sel(is_w0, str(WTH_W0), ir.sel(is_w1, str(WTH_W1), str(WTH_W2), "i32"), "i32")
    trn_base = ir.sel(is_w0, str(WTH_W0T), ir.sel(is_w1, str(WTH_W1T), str(WTH_W2T), "i32"), "i32")
    ir.emit(f"  br i1 {ir.icmp('slt', row, R_max)}, label %st_ok, label %done\nst_ok:")
    vs = [ir.ld_s(tid if gi == 0 else ir.iadd(str(gi * 512), tid)) for gi in range(sp)]
    while len(vs) > 1:
        vs = [ir.fadd(vs[i], vs[i + 1]) for i in range(0, len(vs), 2)]
    tot = vs[0]
    idx_g = ir.iadd(ir.zext64(g_off), ir.iadd(ir.imul(ir.zext64(row), "96", "i64"), ir.zext64(col), "i64"), "i64")
    ir.emit(f"  br i1 {is_adam}, label %st_ad, label %st_gr\nst_gr:")
    ir.st_g("%grad", idx_g, tot)
    ir.emit("  br label %done\nst_ad:")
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
    ch01 = ir.ilshr(tl01, "2")
    ns01 = ir.iand(tl01, "3")
    ch01_64 = ir.zext64(ch01)
    sl01 = ir.sel(is_b1, str(5 * 96), str(3 * 96), "i32")
    go01 = ir.sel(is_b1, str(OFF_B1), str(OFF_B0), "i32")
    rb01 = ir.iadd(ir.zext64(sl01), ch01_64, "i64")
    ir.emit("  br label %v01_lp\nv01_lp:")
    iv01 = ir.tmp("iv01")
    iv01n = ir.tmp("iv01n")
    av01 = ir.tmp("av01")
    av01n = ir.tmp("av01n")
    ir.emit(f"  {iv01} = phi i32 [ {ns01}, %vb_01 ], [ {iv01n}, %v01_bd ]\n  {av01} = phi float [ {zero}, %vb_01 ], [ {av01n}, %v01_bd ]")
    ir.emit(f"  br i1 {ir.icmp('slt', iv01, '%N')}, label %v01_bd, label %v01_r\nv01_bd:")
    ir.emit(f"  {av01n} = fadd float {av01}, {ir.ld_g('%dfc', ir.iadd(ir.imul(ir.sext64(iv01), '864', 'i64'), rb01, 'i64'))}\n  {iv01n} = add nuw nsw i32 {iv01}, 4\n  br label %v01_lp\nv01_r:")
    vv01 = ir.shfl_sum4(av01)
    ir.emit(f"  br i1 {ir.icmp('eq', ns01, '0')}, label %v01_st, label %done\nv01_st:")
    g01_i = ir.iadd(ir.zext64(go01), ch01_64, "i64")
    ir.emit(f"  br i1 {is_adam}, label %v01_ad, label %v01_gr\nv01_gr:")
    ir.st_g("%grad", g01_i, vv01)
    ir.emit("  br label %done\nv01_ad:")
    emit_adam1(g01_i, vv01)
    ir.emit("  br label %done")
    ir.emit("vb_23:")
    ch8 = ir.ilshr(tid, "3")
    ns8 = ir.iand(tid, "7")
    ch8_64 = ir.zext64(ch8)
    ir.emit(f"  br i1 {is_v52}, label %vb_2, label %vb_3\nvb_2:")
    rb2 = ir.iadd(str(7 * 96), ch8_64, "i64")
    ir.emit("  br label %v2_lp\nv2_lp:")
    iv2 = ir.tmp("iv2")
    iv2n = ir.tmp("iv2n")
    av2 = ir.tmp("av2")
    av2n = ir.tmp("av2n")
    ir.emit(f"  {iv2} = phi i32 [ {ns8}, %vb_2 ], [ {iv2n}, %v2_bd ]\n  {av2} = phi float [ {zero}, %vb_2 ], [ {av2n}, %v2_bd ]")
    ir.emit(f"  br i1 {ir.icmp('slt', iv2, '%N')}, label %v2_bd, label %v23_r\nv2_bd:")
    ir.emit(f"  {av2n} = fadd float {av2}, {ir.ld_g('%dfc', ir.iadd(ir.imul(ir.sext64(iv2), '864', 'i64'), rb2, 'i64'))}\n  {iv2n} = add nuw nsw i32 {iv2}, 8\n  br label %v2_lp\nvb_3:")
    h2_r = ir.iadd(str(6 * 96), ch8_64, "i64")
    h2d_r = ir.iadd(str(2 * 96), ch8_64, "i64")
    gE_b1 = ir.ld_g("%scalars", "0")
    ir.emit("  br label %v3_lp\nv3_lp:")
    i3 = ir.tmp("i3")
    i3n = ir.tmp("i3n")
    a3 = ir.tmp("a3")
    a3n = ir.tmp("a3n")
    ir.emit(f"  {i3} = phi i32 [ {ns8}, %vb_3 ], [ {i3n}, %v3_bd ]\n  {a3} = phi float [ {zero}, %vb_3 ], [ {a3n}, %v3_bd ]")
    ir.emit(f"  br i1 {ir.icmp('slt', i3, '%N')}, label %v3_bd, label %v23_r\nv3_bd:")
    i3_864 = ir.imul(ir.sext64(i3), "864", "i64")
    ir.emit(f"  {a3n} = fadd float {ir.fma(gE_b1, ir.ld_g('%fc', ir.iadd(i3_864, h2_r, 'i64')), a3)}, {ir.ld_g('%dfc', ir.iadd(i3_864, h2d_r, 'i64'))}\n  {i3n} = add nuw nsw i32 {i3}, 8\n  br label %v3_lp\nv23_r:")
    vp = ir.tmp("vp")
    vgo = ir.tmp("vgo")
    ir.emit(f"  {vp} = phi float [ {av2}, %v2_lp ], [ {a3}, %v3_lp ]\n  {vgo} = phi i32 [ {OFF_B2}, %v2_lp ], [ {OFF_W3}, %v3_lp ]")
    vv = ir.fadd(vp, ir.shfl_xor_f32(vp, 1))
    vv = ir.fadd(vv, ir.shfl_xor_f32(vv, 2))
    vv = ir.fadd(vv, ir.shfl_xor_f32(vv, 4))
    ir.emit(f"  br i1 {ir.icmp('eq', ns8, '0')}, label %v23_st, label %done\nv23_st:")
    v_gidx = ir.iadd(ir.zext64(vgo), ch8_64, "i64")
    ir.emit(f"  br i1 {is_adam}, label %v23_ad, label %v23_gr\nv23_gr:")
    ir.st_g("%grad", v_gidx, vv)
    ir.emit("  br label %done\nv23_ad:")
    emit_adam1(v_gidx, vv)
    ir.emit("  br label %done\nv_b3:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('eq', bid, '53'), ir.icmp('eq', tid, '768'), 'i1')}, label %vb3_st, label %done\nvb3_st:")
    b3_val = ir.ld_g("%scalars", "11")
    ir.emit(f"  br i1 {is_adam}, label %vb3_ad, label %vb3_gr\nvb3_gr:")
    ir.st_g("%grad", str(OFF_B3), b3_val)
    ir.emit("  br label %done\nvb3_ad:")
    emit_adam1(str(OFF_B3), b3_val)
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), 1024, smem_bytes


def _patch_k7_ro_stripes(k7_ir: str, n_ro_str: int) -> str:
    """Patch `k7_p20` to reduce and zero `n_ro_str` stripes of `%ro_acc` (`0..n_ro_str-1`, stride 72)."""
    if n_ro_str == 1:
        return k7_ir

    m_b1 = re.search(
        r"b1_ro:\n"
        r"(  (%\S+) = sub [^\n]+\n"
        r"  (%\S+) = zext i32 \2 to i64\n"
        r"  (%\S+) = shl [^\n]+\n)"
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %ro_acc, i64 \4\n"
        r"  (%\S+) = load <4 x float>, ptr addrspace\(1\) \5, align 16\n"
        r"((?:  %\S+ = extractelement <4 x float> \6, i32 [0-3]\n){4})"
        r"(?:  %\S+ = insertelement <4 x float> [^\n]+\n){4}"
        r"  %\S+ = getelementptr float, ptr addrspace\(1\) %ro_acc, i64 \4\n"
        r"  store <4 x float> %\S+, ptr addrspace\(1\) %\S+, align 16\n",
        k7_ir,
    )
    assert m_b1, "b1_ro not found in k7_p20"
    hdr, _, _, ro4_idx, _, v4_var, exts = m_b1.groups()
    ls = [f"b1_ro:\n{hdr}"]
    prev = None
    for s in range(n_ro_str):
        idx_s = ro4_idx if s == 0 else f"%b1s_i_{s}"
        if s > 0:
            ls.append(f"  {idx_s} = add nuw nsw i64 {ro4_idx}, {s * 72}\n")
        ls.append(f"  %b1s_p_{s} = getelementptr float, ptr addrspace(1) %ro_acc, i64 {idx_s}\n")
        ls.append(f"  %b1s_v_{s} = load <4 x float>, ptr addrspace(1) %b1s_p_{s}, align 16\n")
        ls.append(f"  store <4 x float> zeroinitializer, ptr addrspace(1) %b1s_p_{s}, align 16\n")
        if prev is None:
            prev = f"%b1s_v_{s}"
        else:
            ls.append(f"  %b1s_a_{s} = fadd <4 x float> {prev}, %b1s_v_{s}\n")
            prev = f"%b1s_a_{s}"
    ls.append(exts.replace(v4_var, prev))
    k7_ir = k7_ir[:m_b1.start()] + "".join(ls) + k7_ir[m_b1.end():]

    m_p0 = re.search(
        r"p0_ted:\n"
        r"(  (%\S+) = zext i32 (%\S+) to i64\n"
        r"  (%\S+) = add [^\n]+ 40, \2\n)"
        r"  (%\S+) = add [^\n]+ 2848, \3\n"
        r"  %\S+ = getelementptr float, ptr addrspace\(1\) %ro_acc, i64 \4\n"
        r"  (%\S+) = load float, ptr addrspace\(1\) %\S+, align 4\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 \5\n"
        r"  store float \6, ptr addrspace\(3\) \7, align 4\n"
        r"  %\S+ = getelementptr float, ptr addrspace\(1\) %ro_acc, i64 \4\n"
        r"  store float 0x0000000000000000, ptr addrspace\(1\) %\S+, align 4\n",
        k7_ir,
    )
    assert m_p0, "p0_ted not found in k7_p20"
    p0_hdr, _, tsw, ro_t64, s_off, _, s_ptr = m_p0.groups()
    lp = [f"p0_ted:\n{p0_hdr}  {s_off} = add nuw nsw i32 2848, {tsw}\n"]
    prev = None
    for s in range(n_ro_str):
        idx_s = ro_t64 if s == 0 else f"%p0s_i_{s}"
        if s > 0:
            lp.append(f"  {idx_s} = add nuw nsw i64 {ro_t64}, {s * 72}\n")
        lp.append(f"  %p0s_p_{s} = getelementptr float, ptr addrspace(1) %ro_acc, i64 {idx_s}\n")
        lp.append(f"  %p0s_v_{s} = load float, ptr addrspace(1) %p0s_p_{s}, align 4\n")
        lp.append(f"  store float 0x0000000000000000, ptr addrspace(1) %p0s_p_{s}, align 4\n")
        if prev is None:
            prev = f"%p0s_v_{s}"
        else:
            lp.append(f"  %p0s_a_{s} = fadd float {prev}, %p0s_v_{s}\n")
            prev = f"%p0s_a_{s}"
    lp.append(f"  {s_ptr} = getelementptr float, ptr addrspace(3) @global_smem, i32 {s_off}\n")
    lp.append(f"  store float {prev}, ptr addrspace(3) {s_ptr}, align 4\n")
    k7_ir = k7_ir[:m_p0.start()] + "".join(lp) + k7_ir[m_p0.end():]
    return k7_ir


def emit_tr_k57_v7(fn_name: str = "tr_k57_v7", sp: int = 16, n_ro_str: int = 1) -> Tuple[str, int, int]:
    """56-block 1024t fused `k7_p20` (bid 0..1) + `k5c_sp_bst4` (bid 2..55) with optional `n_ro_str`-stripe `%ro_acc`."""
    k7_ir, _, k7_sm = emit_tr_k7_p20("tr_k7_tmp")
    k7_ir = _patch_k7_ro_stripes(k7_ir, n_ro_str)
    k5_ir, _, k5_sm = _emit_k5c_sp_bst4("tr_k5_tmp", sp)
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
