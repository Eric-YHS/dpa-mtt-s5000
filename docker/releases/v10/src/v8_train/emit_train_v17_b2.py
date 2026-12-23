#!/usr/bin/env python3
"""Stage-1 v17_b2: 4 Drop-In 100% FP32/Bit-Exact MTGPU Kernel Upgrades (ZERO C++ Engine Changes).

Upgrades on top of Stage-1 v16 (all verified 0B local spill, 0 UB, 0 membar.gl, 0 fence.acq on MTT S5000 mp_31):
  1. `emit_tr_step_g06_n36_v17` (`tr_step_g06_n36_v13`, 1024t, 58624 B SMEM, FL_HS):
     Moves `k6` to `SM 37..50` (`14` SMs x `2x512_preld` = 28 tiles, covers `Eh <= 432`), hiding 100% of `k6`
     Phase 0 inside `m4`, plus `m4_defer_ro`, `m2_pa_2grp`, and 5-SM preloaded `k7` (`SM 36, 51..54`).
  2. `emit_tr_k6tc16_k57_v17` (`tr_k6tc16_k57_v4`, 1024t, 50944 B SMEM, FL_SB):
     Balanced pure-spatial overlap for `G06 N=64` (`Eh <= 864`, `nb_k6 <= 54`): `37` SMs 1-wave FP32 `k6_2x384`
     (`2 * 37 = 74 >= 54`) overlapped with `17` SMs `k5m_dual1024` + `2` SMs `k5v -> k7_lo/hi` + `2` SMs `b1_split`,
     with `n_stripes = 8` folded and race-free `%bar_gen[1]` `rad_acc` zeroing.
  3. `emit_tr_m2_k4_m4_s16_v17` (`tr_m2_k4_m4_s16`, 768t, 27136 B SMEM, FL_NO):
     100% bit-exact 1-layer `wT` software pipelining (`P1_NO`: `lookahead = 1` across `syncthreads()`) across
     all 12 MLP layers (`M2 + M4`).
  4. `emit_tr_k57_v17_k3_r16_ao` (`tr_k57_v11_k3_r16_ao`, 1024t, 54400 B SMEM, FL_HS):
     1-pass `288t` (`tid 736..1023`, 9 full warps) `shfl_sum8` `p0_pf` + hoisted `PF_T0/T1` + SMEM `PF_A/B`
     preload (`[12736..13599]`) + const-folded `K=3, n_stripes=8`.
"""
from __future__ import annotations

import re
from typing import Tuple

from mtgpu_ir import MTGPU_DATALAYOUT, MtgpuIR, f32_lit
from emit_train_part1 import OFF_WA1, PF_OFF_A, PF_OFF_B, PF_OFF_T0, PF_OFF_T1, emit_tr_k4_atom_force_v
from emit_train_v5 import _extract_body_and_decls
from emit_train_v10 import _emit_tr_k5v_f4
from emit_train_v11 import _build_k7_v10_ir, _emit_k7_b1_split, _patch_k7_pf2_bst4_ks4, _prepare_k5m_1024
from emit_train_v12 import _emit_tr_k5m_dual1024, emit_tr_m2_v12, emit_tr_m4_v12
from emit_train_v13 import emit_tr_k6_tc_h16_5cta_v13
from emit_train_v13_b2 import DIRECT_STEP_ARGS, _bar_sig, _bar_wait, _bind_sub
from emit_train_v14_b2 import (
    _build_k7_2sm_pair,
    _emit_k2a_waitpf_t0,
    _emit_pfk2_1sm,
    _emit_reloc_lines,
    _patch_m2_v12_smem_stash,
    _patch_m4_v12_skip_preloads,
)
from emit_train_v15 import (
    _ZA_STRIDE,
    _emit_k6_1sync_512_preld,
    _emit_k7_b1_za_par8_half,
    _emit_sm45_pf_w1_768,
    _patch_k7_p0pf_za_par16,
    _patch_m4_defer_ro,
)
import emit_train_v16 as _ev16
from emit_train_v16 import (
    narrow_indices_v2,
    patch_drop_un2d,
    patch_m2_no_b222_T,
    patch_m2_pa_2grp,
    patch_m2_sym_ld4,
    patch_m4_no_b222_T,
    patch_m4_sym_ld4,
    patch_pb2_tri_lut,
)


_L2_ARGS = [
    "ptr addrspace(1) %theta", "ptr addrspace(1) %pf",
    "ptr addrspace(1) readonly %he_src", "ptr addrspace(1) readonly %he_dst",
    "ptr addrspace(1) readonly %he_e1", "ptr addrspace(1) readonly %he_p0",
    "ptr addrspace(1) readonly %he_p1", "ptr addrspace(1) readonly %he_r",
    "ptr addrspace(1) readonly %he_inv_r", "ptr addrspace(1) readonly %he_u",
    "ptr addrspace(1) readonly %he_chi", "ptr addrspace(1) readonly %he_dchi",
    "ptr addrspace(1) readonly %he_b2", "ptr addrspace(1) readonly %hec",
    "ptr addrspace(1) readonly %hec_h", "ptr addrspace(1) readonly %v",
    "ptr addrspace(1) readonly %bm", "ptr addrspace(1) readonly %bmd",
    "ptr addrspace(1) %rad_acc", "ptr addrspace(1) %ro_acc",
    "ptr addrspace(1) readonly %desc", "ptr addrspace(1) readonly %desc_dot",
    "ptr addrspace(1) readonly %fc", "ptr addrspace(1) readonly %dfc",
    "ptr addrspace(1) readonly %scalars",
    "ptr addrspace(1) %grad", "ptr addrspace(1) writeonly %wT",
    "ptr addrspace(1) %adam_m", "ptr addrspace(1) %adam_v",
    "ptr addrspace(1) %bar_cnt", "ptr addrspace(1) %bar_gen",
    "i32 %N", "i32 %N_frame", "i32 %E_half", "i32 %K", "i32 %P", "i32 %n_stripes",
    "i32 %do_adam", "i32 %nb_k6", "i32 %gen_want",
    "float %lr", "float %b1", "float %b2", "float %inv_bc1", "float %inv_bc2", "float %eps",
]


def _b1_preld(tag: str, n_grp: int, base_off: int, with_ro: bool, nxt_lbl: str) -> list[str]:
    out = [
        f"  %{tag}_ok = icmp ult i32 %tid_raw, {n_grp}",
        f"  br i1 %{tag}_ok, label %{tag}_ld, label %{tag}_ro_c" if with_ro else f"  br i1 %{tag}_ok, label %{tag}_ld, label %{nxt_lbl}",
        f"{tag}_ld:",
        f"  %{tag}_o4 = shl nuw nsw i32 %tid_raw, 2",
        f"  %{tag}_g32 = add nuw nsw i32 {base_off}, %{tag}_o4",
        f"  %{tag}_g64 = zext i32 %{tag}_g32 to i64",
        f"  %{tag}_tp = getelementptr float, ptr addrspace(1) %theta, i64 %{tag}_g64",
        f"  %{tag}_tv = load <4 x float>, ptr addrspace(1) %{tag}_tp, align 16",
        f"  %{tag}_mp = getelementptr float, ptr addrspace(1) %adam_m, i64 %{tag}_g64",
        f"  %{tag}_mv = load <4 x float>, ptr addrspace(1) %{tag}_mp, align 16",
        f"  %{tag}_vp = getelementptr float, ptr addrspace(1) %adam_v, i64 %{tag}_g64",
        f"  %{tag}_vv = load <4 x float>, ptr addrspace(1) %{tag}_vp, align 16",
        f"  %{tag}_sp0 = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_o4",
        f"  store <4 x float> %{tag}_tv, ptr addrspace(3) %{tag}_sp0, align 16",
        f"  %{tag}_si1 = add nuw nsw i32 1024, %{tag}_o4",
        f"  %{tag}_sp1 = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_si1",
        f"  store <4 x float> %{tag}_mv, ptr addrspace(3) %{tag}_sp1, align 16",
        f"  %{tag}_si2 = add nuw nsw i32 2048, %{tag}_o4",
        f"  %{tag}_sp2 = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_si2",
        f"  store <4 x float> %{tag}_vv, ptr addrspace(3) %{tag}_sp2, align 16",
        f"  br label %{nxt_lbl}",
    ]
    if with_ro:
        out += [
            f"{tag}_ro_c:",
            f"  %{tag}_rt = sub i32 %tid_raw, {n_grp}",
            f"  %{tag}_rok = icmp ult i32 %{tag}_rt, 10",
            f"  br i1 %{tag}_rok, label %{tag}_rld, label %{nxt_lbl}",
            f"{tag}_rld:",
            f"  %{tag}_ro4 = shl nuw nsw i32 %{tag}_rt, 2",
            f"  %{tag}_r64 = zext i32 %{tag}_ro4 to i64",
            f"  %{tag}_ra64 = add nuw nsw i64 {OFF_WA1}, %{tag}_r64",
            f"  %{tag}_rtp = getelementptr float, ptr addrspace(1) %theta, i64 %{tag}_ra64",
            f"  %{tag}_rtv = load <4 x float>, ptr addrspace(1) %{tag}_rtp, align 16",
            f"  %{tag}_rmp = getelementptr float, ptr addrspace(1) %adam_m, i64 %{tag}_ra64",
            f"  %{tag}_rmv = load <4 x float>, ptr addrspace(1) %{tag}_rmp, align 16",
            f"  %{tag}_rvp = getelementptr float, ptr addrspace(1) %adam_v, i64 %{tag}_ra64",
            f"  %{tag}_rvv = load <4 x float>, ptr addrspace(1) %{tag}_rvp, align 16",
            f"  %{tag}_rs0 = add nuw nsw i32 488, %{tag}_ro4",
            f"  %{tag}_rsp0 = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_rs0",
            f"  store <4 x float> %{tag}_rtv, ptr addrspace(3) %{tag}_rsp0, align 16",
            f"  %{tag}_rs1 = add nuw nsw i32 1512, %{tag}_ro4",
            f"  %{tag}_rsp1 = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_rs1",
            f"  store <4 x float> %{tag}_rmv, ptr addrspace(3) %{tag}_rsp1, align 16",
            f"  %{tag}_rs2 = add nuw nsw i32 2536, %{tag}_ro4",
            f"  %{tag}_rsp2 = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_rs2",
            f"  store <4 x float> %{tag}_rvv, ptr addrspace(3) %{tag}_rsp2, align 16",
            f"  br label %{nxt_lbl}",
        ]
    return out


def _patch_k6_preld_za_g36(k6_ir: str) -> str:
    """Patch `_emit_k6_1sync_512_preld` for `2x512` zero-atomic `%grad[tile*1056]` on `G06 N<=36` (`Eh <= 432`)."""
    s = patch_drop_un2d(k6_ir, min_hits=1)
    bid_v = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)", s).group(1)
    bH_v  = re.search(rf"  (%\S+) = shl i32 {re.escape(bid_v)}, 4", s).group(1)
    s, n_st = re.subn(
        r"  (%\S+) = mul i64 %\S+, 1232\n",
        f"  %za_b64 = zext i32 {bid_v} to i64\n  \\1 = mul nuw nsw i64 %za_b64, {_ZA_STRIDE}\n",
        s, count=1,
    )
    assert n_st == 1
    s, n_pf = re.subn(r"select i1 (%\S+), i32 1104, i32 976", r"select i1 \1, i32 1008, i32 976", s, count=1)
    assert n_pf == 1
    s = s.replace("ptr addrspace(1) %rad_acc", "ptr addrspace(1) %grad")
    s, n_at = re.subn(
        r"  %\S+ = atomicrmw fadd ptr addrspace\(1\) (%\S+), float (%\S+) monotonic, align 4",
        r"  store float \2, ptr addrspace(1) \1, align 4",
        s,
    )
    assert n_at >= 10
    s = s.replace('  call void asm sideeffect "", ""()\n', "")
    m_s2 = re.search(r"s2_sync:\n  tail call void @llvm\.musa\.syncthreads\.lm\(\)\n", s)
    assert m_s2
    s = s[:m_s2.end()] + (
        f"  %za_tok = icmp slt i32 {bH_v}, %E_half\n"
        f"  br i1 %za_tok, label %s3_guard_ok, label %done\n"
        f"s3_guard_ok:\n"
    ) + s[m_s2.end():]
    return s


def emit_tr_step_g06_n36_v17(fn_name: str = "tr_step_g06_n36_v13") -> Tuple[str, int, int]:
    """`G06 N<=36` (`Eh <= 432`) 1-launch super-megakernel: `k6_2x512_preld` on `SM 37..50` (100% hidden behind `m4`)
    + `m4_defer_ro` + `m2_pa_2grp` + `SM 0..27` `k5m/k5v` + 5-SM preloaded `k7` (`SM 36, 51..54`)."""
    zop_slot = 14592
    smem_bytes = 58624

    pfz_ir = _emit_pfk2_1sm("t_pfz", 1024)
    k2a_ir, _, _ = _emit_k2a_waitpf_t0("t_k2a")
    k2a_ir, _ = re.subn(r"br i1 %\S+, label %lt_rz, label %lt_s", "br label %lt_s", k2a_ir, count=1)

    m2_ir, _, _ = emit_tr_m2_v12("t_m2")
    m2_ir = patch_pb2_tri_lut(
        patch_m2_no_b222_T(patch_m2_sym_ld4(patch_m2_pa_2grp(_patch_m2_v12_smem_stash(m2_ir)))),
        min_hits=1,
    )
    k4_ir, _, _ = emit_tr_k4_atom_force_v("t_k4", 384, with_scalars=False)
    k4_ir = re.sub(r"%pf\b", "%pf_w_k4", re.sub(r"%v_out\b", "%v", k4_ir))

    m4_ir, _, _ = emit_tr_m4_v12("t_m4", 1)
    m4_ir = patch_drop_un2d(
        patch_pb2_tri_lut(patch_m4_no_b222_T(patch_m4_sym_ld4(_patch_m4_v12_skip_preloads(m4_ir))), min_hits=1),
        min_hits=1,
    )
    m4_ir = _patch_m4_defer_ro(m4_ir)
    m4_ir = m4_ir.replace(
        "ptr addrspace(1) readonly %ro_cache)",
        "ptr addrspace(1) readonly %ro_cache, ptr addrspace(1) %bc_3_m4, ptr addrspace(1) %bg_3_m4, i32 %nm1_m4, i32 %gen_val_m4)",
        1,
    )

    k6_ir, _, _ = _emit_k6_1sync_512_preld("t_k6p")
    k6_ir = _patch_k6_preld_za_g36(k6_ir)
    m_wm = re.search(r"(  %\S+ = icmp eq i32 )%\S+(, 0\n  br i1 %\S+, label %wm4_sp, label %wm4_ws\n)", k6_ir)
    assert m_wm
    k6_ir = k6_ir[:m_wm.start()] + m_wm.group(1) + "%tid_raw" + m_wm.group(2) + k6_ir[m_wm.end():]

    k5m_ir, _, _ = _emit_tr_k5m_dual1024("t_k5m")
    k5v_ir = _emit_tr_k5v_f4("t_k5v")

    k7_lo, k7_hi = _build_k7_2sm_pair()
    k7_hi = k7_hi.replace("label %bh_c, label %w1_c", "label %bh_c, label %bh_sync", 1)
    i_w1 = k7_hi.index("w1_c:\n")
    i_bs = k7_hi.index("bh_sync:\n", i_w1)
    k7_hi = k7_hi[:i_w1] + k7_hi[i_bs:]
    k7_lo = re.sub(
        r"  %\S+ = icmp eq i32 %\S+, 0\n  br i1 %\S+, label %b0_start, label %b1_go\nb1_go:\n.*?b0_start:\n",
        "  br label %b0_start\nb0_start:\n",
        k7_lo, count=1, flags=re.S,
    )
    k7_lo = _patch_k7_p0pf_za_par16(k7_lo).replace("i32 %gen_want)", "i32 %gen_want, i32 %nb6_k7)", 1)
    k7_hi = _patch_k7_p0pf_za_par16(k7_hi).replace("i32 %gen_want)", "i32 %gen_want, i32 %nb6_k7)", 1)
    tid_k7 = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", k7_lo).group(1)
    i_tc = k7_lo.index("p0_tedc:\n")
    i_pfp = k7_lo.index("p0_pf_pre:\n", i_tc)
    k7_lo = k7_lo[:i_tc] + "p0_tedc:\n  br label %b0_bar\n" + k7_lo[i_pfp:]
    old_br = "  br i1 %b0_is_pf0, label %p0_pf, label %s1_sync\n"
    assert old_br in k7_lo
    k7_lo = k7_lo.replace(old_br, (
        "  br i1 %b0_is_pf0, label %p0_pf, label %p0_ted_chk\n"
        "p0_ted_chk:\n"
        f"  %tro_post = sub i32 {tid_k7}, 608\n"
        "  %ok_ro_post = icmp ult i32 %tro_post, 32\n"
        "  br i1 %ok_ro_post, label %p0_ted_post, label %s1_sync\n"
        "p0_ted_post:\n"
        "  %ro_p64 = zext i32 %tro_post to i64\n"
        "  %ro_g64 = add nuw nsw i64 40, %ro_p64\n"
        "  %ro_gp = getelementptr float, ptr addrspace(1) %ro_acc, i64 %ro_g64\n"
        "  %ro_v = load float, ptr addrspace(1) %ro_gp, align 4\n"
        "  %ro_si = add nuw nsw i32 2848, %tro_post\n"
        "  %ro_sp = getelementptr float, ptr addrspace(3) @global_smem, i32 %ro_si\n"
        "  store float %ro_v, ptr addrspace(3) %ro_sp, align 4\n"
        "  store float 0.000000e+00, ptr addrspace(1) %ro_gp, align 4\n"
        "  br label %s1_sync\n"
    ), 1)
    b1l_ir = _emit_k7_b1_za_par8_half("t_b1l", False)
    b1h_ir = _emit_k7_b1_za_par8_half("t_b1h", True)
    w1_ir  = _emit_sm45_pf_w1_768("t_w1")

    d_pfz, b_pfz = _extract_body_and_decls(pfz_ir, "t_pfz",     "gpfz", "%bid")
    d_k2a, b_k2a = _extract_body_and_decls(k2a_ir, "t_k2a",     "g2a",  "%g2a_tile")
    d_m2,  b_m2  = _extract_body_and_decls(m2_ir,  "t_m2",      "gm2",  "%bid")
    d_k4,  b_k4  = _extract_body_and_decls(k4_ir,  "t_k4",      "gk4",  "%bid")
    d_m4,  b_m4  = _extract_body_and_decls(m4_ir,  "t_m4",      "gm4",  "%bid")
    d_k6,  b_k6  = _extract_body_and_decls(k6_ir,  "t_k6p",     "gk6",  "%gk6_tile")
    d_k5m, b_k5m = _extract_body_and_decls(k5m_ir, "t_k5m",     "g5m",  "%bid")
    d_k5v, b_k5v = _extract_body_and_decls(k5v_ir, "t_k5v",     "g5v",  "%g5v_bid")
    d_k7l, b_k7l = _extract_body_and_decls(k7_lo,  "tr_k7_tmp", "gk7l", "%bid")
    d_k7h, b_k7h = _extract_body_and_decls(k7_hi,  "tr_k7_tmp", "gk7h", "%bid")
    d_b1l, b_b1l = _extract_body_and_decls(b1l_ir, "t_b1l",     "gb1l", "%bid")
    d_b1h, b_b1h = _extract_body_and_decls(b1h_ir, "t_b1h",     "gb1h", "%bid")
    d_w1,  b_w1  = _extract_body_and_decls(w1_ir,  "t_w1",      "gw1",  "%bid")

    b_k6_b = []
    for l in b_k6:
        l = l.replace("tail call i32 @llvm.musa.read.ptx.sreg.tid.x()", "or i32 %gk6_ltid, 0")
        l = l.replace("@global_smem", "%gk6_smp")
        l = re.sub(r"%bg_m4\b", "%bg_3", l)
        l = re.sub(r"%gen_m4\b", "%gen_val", l)
        l = re.sub(r"%P\b", "4", l)
        l = re.sub(r"%n_stripes\b", "1", l)
        l = l.replace("%gk6_tid_raw", "%tid_raw")
        b_k6_b.append(l)

    all_decls = sorted(((d_pfz | d_k2a | d_m2 | d_k4 | d_m4 | d_k6 | d_k5m | d_k5v | d_k7l | d_k7h | d_b1l | d_b1h | d_w1)
                        - {"declare void @llvm.musa.membar.gl() #2"}) | {
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })
    k7_v = {"%K": "2", "%n_stripes": "1", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg",
            "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg", "%gen_want": "%gen_val", "%nb6_k7": "%nb6_g"}
    b1_v = {"%nb6_b1": "%nb6_g", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg",
            "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}
    b_pfz_b = _bind_sub(b_pfz, "gpfz", "%gpfz_tid", {"%bg_pf": "%bg_5"}, {"%gen_val": "%gen_val"}, 1024)
    b_k2a_b = _bind_sub(b_k2a, "g2a",  "%g2a_tid",  {"%bg_pf": "%bg_5"}, {"%gen_val": "%gen_val"}, 384)
    b_m2_b  = _bind_sub(b_m2,  "gm2",  "%gm2_tid",  {}, {}, 768)
    b_k4_b  = _bind_sub(b_k4,  "gk4",  "%gk4_tid",  {}, {"%B": "1", "%N_frame": "%N", "%pe": "%pe_arg", "%pf_w_k4": "%pf_arg"}, 384)
    b_m4_b  = _bind_sub(b_m4,  "gm4",  "%gm4_tid",  {"%bc_3_m4": "%bc_3", "%bg_3_m4": "%bg_3"},
                        {"%N_frame": "%N", "%pe": "%pe_arg", "%nm1_m4": "%nm1", "%gen_val_m4": "%gen_val"}, 768)
    b_k5m_b = _bind_sub(b_k5m, "g5m",  "%g5m_tid",  {}, {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)
    b_k5v_b = _bind_sub(b_k5v, "g5v",  "%g5v_tid",  {}, {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)
    b_k7l_b = _bind_sub(b_k7l, "gk7l", "%gk7l_tid", {"%bar_gen": "%bg_4"}, k7_v, 1024)
    b_k7h_b = _bind_sub(b_k7h, "gk7h", "%gk7h_tid", {"%bar_gen": "%bg_4"}, k7_v, 1024)
    b_b1l_b = _bind_sub(b_b1l, "gb1l", "%gb1l_tid", {}, b1_v, 1024)
    b_b1h_b = _bind_sub(b_b1h, "gb1h", "%gb1h_tid", {}, b1_v, 1024)
    b_w1_b  = _bind_sub(b_w1,  "gw1",  "%gw1_tid",  {"%bg_k6": "%bg_4"},
                        {"%nb6_w1": "%nb6_g", "%gen_w1": "%gen_val", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg",
                         "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)

    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(DIRECT_STEP_ARGS)}) local_unnamed_addr #0 {{",
        "entry:",
        "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %tid_raw = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        f"  %zop_p = getelementptr i32, ptr addrspace(3) @global_smem, i32 {zop_slot}",
        "  %is_t0z = icmp eq i32 %tid_raw, 0",
        "  br i1 %is_t0z, label %init_zop, label %init_sync",
        "init_zop:", "  store i32 0, ptr addrspace(3) %zop_p, align 4", "  br label %init_sync",
        "init_sync:", "  tail call void @llvm.musa.syncthreads.lm()",
        *[f"  %bc_{s} = getelementptr i32, ptr addrspace(1) %bar_cnt, i32 {s}" for s in range(6)],
        *[f"  %bg_{s} = getelementptr i32, ptr addrspace(1) %bar_gen, i32 {s}" for s in range(6)],
        "  %nm1 = add nsw i32 %N, -1",
        "  %e15_g = add nuw nsw i32 %E_half, 15", "  %nb6_g = lshr i32 %e15_g, 4",
        "  %b4_tgt = add nsw i32 %N, 13",
        "  %is_front = icmp ult i32 %bid, 36", "  br i1 %is_front, label %fr_go, label %disp_36",
        "disp_36:", "  %is_36 = icmp eq i32 %bid, 36", "  br i1 %is_36, label %k7l_go, label %disp_k6",
        "disp_k6:", "  %is_k6 = icmp ult i32 %bid, 51", "  br i1 %is_k6, label %k6p_go, label %disp_k7",
        "disp_k7:",
        "  %is_51 = icmp eq i32 %bid, 51", "  br i1 %is_51, label %k7h_go, label %disp_52",
        "disp_52:", "  %is_52 = icmp eq i32 %bid, 52", "  br i1 %is_52, label %w1_go, label %disp_53",
        "disp_53:", "  %is_53 = icmp eq i32 %bid, 53", "  br i1 %is_53, label %b1l_go, label %disp_54",
        "disp_54:", "  %is_54 = icmp eq i32 %bid, 54", "  br i1 %is_54, label %b1h_go, label %all_done",

        "fr_go:",
        "  %fr_e11 = add nuw nsw i32 %E_half, 11", "  %fr_nb2a = udiv i32 %fr_e11, 12",
        "  %fr_d2a = icmp slt i32 %bid, %fr_nb2a", "  br i1 %fr_d2a, label %g2a_lph, label %fr_w2a",
        "g2a_lph:",
        "  %g2a_tile = phi i32 [ %bid, %fr_go ], [ %g2a_tn, %g2a__exit ]",
        "  %g2a_z = load volatile i32, ptr addrspace(3) %zop_p, align 4", "  %g2a_tid = or i32 %tid_raw, %g2a_z",
        "  br label %g2a_entry", *b_k2a_b,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %g2a_tn = add nuw nsw i32 %g2a_tile, 36", "  %g2a_more = icmp slt i32 %g2a_tn, %fr_nb2a",
        "  br i1 %g2a_more, label %g2a_lph, label %g2a_sig",
        "g2a_sig:",
        "  %fr_2cap = icmp slt i32 %fr_nb2a, 36", "  %fr_2act = select i1 %fr_2cap, i32 %fr_nb2a, i32 36",
        "  %fr_2m1 = add nsw i32 %fr_2act, -1",
        *_bar_sig("fr_s2a", "%tid_raw", "%bc_0", "%bg_0", "%fr_2m1", "%gen_val", "fr_w2a"),
        "fr_w2a:",
        "  %fr_dn = icmp slt i32 %bid, %N", "  br i1 %fr_dn, label %fr_m2go, label %fr_idle_k5",
        "fr_m2go:",
        *_bar_wait("fr_w2aw", "%tid_raw", "%bg_0", "%gen_val"),
        "  %gm2_z = load volatile i32, ptr addrspace(3) %zop_p, align 4", "  %gm2_tid = or i32 %tid_raw, %gm2_z",
        "  br label %gm2_entry", *b_m2_b,
        *_bar_sig("fr_sm2", "%tid_raw", "%bc_1", "%bg_1", "%nm1", "%gen_val", "fr_rel"),
        "fr_rel:",
        "  %gzrl = load volatile i32, ptr addrspace(3) %zop_p, align 4", "  %gtid_rl = or i32 %tid_raw, %gzrl",
        *_emit_reloc_lines("%gtid_rl", "grl", need_768_guard=True),
        *_bar_wait("fr_wm2w", "%tid_raw", "%bg_1", "%gen_val"),
        "  %gk4_z = load volatile i32, ptr addrspace(3) %zop_p, align 4", "  %gk4_tid = or i32 %tid_raw, %gk4_z",
        "  br label %gk4_entry", *b_k4_b,
        *_bar_sig("fr_sk4", "%tid_raw", "%bc_2", "%bg_2", "%nm1", "%gen_val", "fr_wk4"),
        "fr_wk4:",
        *_bar_wait("fr_wk4w", "%tid_raw", "%bg_2", "%gen_val"),
        "  %gm4_z = load volatile i32, ptr addrspace(3) %zop_p, align 4", "  %gm4_tid = or i32 %tid_raw, %gm4_z",
        "  br label %gm4_entry", *b_m4_b,
        *_bar_sig("fr_s4", "%tid_raw", "%bc_4", "%bg_4", "%b4_tgt", "%gen_val", "fr_k5_wait"),
        "fr_idle_k5:",
        "  %fr_ik5 = icmp ult i32 %bid, 28", "  br i1 %fr_ik5, label %fr_k5_wait, label %all_done",
        "fr_k5_wait:",
        *_bar_wait("fr_wk5", "%tid_raw", "%bg_3", "%gen_val"),
        "  %fr_is5m = icmp ult i32 %bid, 26", "  br i1 %fr_is5m, label %fr_5m_go, label %fr_5v_c",
        "fr_5m_go:",
        "  %g5m_z = load volatile i32, ptr addrspace(3) %zop_p, align 4", "  %g5m_tid = or i32 %tid_raw, %g5m_z",
        "  br label %g5m_entry", *b_k5m_b, "  br label %all_done",
        "fr_5v_c:",
        "  %fr_is5v = icmp ult i32 %bid, 28", "  br i1 %fr_is5v, label %fr_5v_go, label %all_done",
        "fr_5v_go:",
        "  %g5v_bid = sub nsw i32 %bid, 26",
        "  %g5v_z = load volatile i32, ptr addrspace(3) %zop_p, align 4", "  %g5v_tid = or i32 %tid_raw, %g5v_z",
        "  br label %g5v_entry", *b_k5v_b, "  br label %all_done",

        "k6p_go:",
        *_bar_wait("k6p_wk4", "%tid_raw", "%bg_2", "%gen_val"),
        "  %gk6_sub = lshr i32 %tid_raw, 9",
        "  %gk6_lt0 = and i32 %tid_raw, 511",
        "  %gk6_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gk6_ltid = or i32 %gk6_lt0, %gk6_z",
        "  %gk6_sbo = mul nuw nsw i32 %gk6_sub, 29184",
        "  %gk6_smp = getelementptr i8, ptr addrspace(3) @global_smem, i32 %gk6_sbo",
        "  %gk6_sm0 = sub nsw i32 %bid, 37",
        "  %gk6_sm2 = shl nuw nsw i32 %gk6_sm0, 1",
        "  %gk6_tile = add nuw nsw i32 %gk6_sm2, %gk6_sub",
        "  br label %gk6_entry", *b_k6_b,
        *_bar_sig("k6p_s4", "%tid_raw", "%bc_4", "%bg_4", "%b4_tgt", "%gen_val", "all_done"),

        "k7l_go:",
        "  %gpfz_z = load volatile i32, ptr addrspace(3) %zop_p, align 4", "  %gpfz_tid = or i32 %tid_raw, %gpfz_z",
        "  br label %gpfz_entry", *b_pfz_b,
        "  %gk7l_z = load volatile i32, ptr addrspace(3) %zop_p, align 4", "  %gk7l_tid = or i32 %tid_raw, %gk7l_z",
        "  br label %gk7l_entry", *b_k7l_b, "  br label %all_done",

        "k7h_go:",
        *_bar_wait("k7h_wpf", "%tid_raw", "%bg_5", "%gen_val"),
        "  %gk7h_z = load volatile i32, ptr addrspace(3) %zop_p, align 4", "  %gk7h_tid = or i32 %tid_raw, %gk7h_z",
        "  br label %gk7h_entry", *b_k7h_b, "  br label %all_done",

        "w1_go:",
        *_bar_wait("w1_wpf", "%tid_raw", "%bg_5", "%gen_val"),
        "  %gw1_z = load volatile i32, ptr addrspace(3) %zop_p, align 4", "  %gw1_tid = or i32 %tid_raw, %gw1_z",
        "  br label %gw1_entry", *b_w1_b, "  br label %all_done",

        "b1l_go:", *_b1_preld("pb1l", 122, 0, False, "b1l_w4"),
        "b1l_w4:", *_bar_wait("b1l_wk6", "%tid_raw", "%bg_4", "%gen_val"),
        "  %gb1l_z = load volatile i32, ptr addrspace(3) %zop_p, align 4", "  %gb1l_tid = or i32 %tid_raw, %gb1l_z",
        "  br label %gb1l_entry", *b_b1l_b, "  br label %all_done",

        "b1h_go:", *_b1_preld("pb1h", 122, 488, True, "b1h_w4"),
        "b1h_w4:", *_bar_wait("b1h_wk6", "%tid_raw", "%bg_4", "%gen_val"),
        "  %gb1h_z = load volatile i32, ptr addrspace(3) %zop_p, align 4", "  %gb1h_tid = or i32 %tid_raw, %gb1h_z",
        "  br label %gb1h_entry", *b_b1h_b, "  br label %all_done",

        "all_done:", "  ret void", "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    return narrow_indices_v2("\n".join(lines) + "\n"), 1024, smem_bytes


def _wrap_k6_2x384_fp32(k6_ir: str, pfx: str, tile_var: str, tid_raw: str) -> Tuple[set[str], list[str]]:
    """2 lockstep `384t` FP32 `k6_5cta_v13` sub-CTAs in `bx=1024` (`sub*19456 B`, total `38,912 B <= 50,944 B`)."""
    d6, b6 = _extract_body_and_decls(k6_ir, "t_k6", pfx, tile_var)
    n_s6 = sum(1 for l in b6 if "@llvm.musa.syncthreads.lm()" in l)
    b6_in = []
    for l in b6[1:-1]:
        l = l.replace(f", %{pfx}_entry ]", f", %{pfx}_act ]")
        l = l.replace("tail call i32 @llvm.musa.read.ptx.sreg.tid.x()", f"or i32 %{pfx}_ltid, 0")
        l = l.replace("@global_smem", f"%{pfx}_smp")
        b6_in.append(l)
    wrapped = [
        f"{pfx}_entry:",
        f"  %{pfx}_sub = lshr i32 {tid_raw}, 9",
        f"  %{pfx}_ltid = and i32 {tid_raw}, 511",
        f"  %{pfx}_sbo = mul nuw nsw i32 %{pfx}_sub, 19456",
        f"  %{pfx}_smp = getelementptr i8, ptr addrspace(3) @global_smem, i32 %{pfx}_sbo",
        f"  %{pfx}_tile_ok = icmp slt i32 {tile_var}, %nb_k6",
        f"  %{pfx}_t_ok = icmp ult i32 %{pfx}_ltid, 384",
        f"  %{pfx}_act_ok = and i1 %{pfx}_tile_ok, %{pfx}_t_ok",
        f"  br i1 %{pfx}_act_ok, label %{pfx}_act, label %{pfx}_idl",
        f"{pfx}_idl:",
        *["  tail call void @llvm.musa.syncthreads.lm()" for _ in range(n_s6)],
        f"  br label %{pfx}__exit",
        f"{pfx}_act:",
        *b6_in,
        f"{pfx}__exit:",
    ]
    return d6, wrapped


def emit_tr_k6tc16_k57_v17(fn_name: str = "tr_k6tc16_k57_v4", n_5m: int = 17) -> Tuple[str, int, int]:
    """Balanced `G=56, bx=1024` `G06 N=64` `L2` (`17` SMs `k5m_dual1024`, `2` SMs `k5v -> k7_lo/hi`,
    `37` SMs 1-wave FP32 `k6_2x384` -> `2` SMs `b1_split`, folded `n_stripes = 8`). Covers `1 <= nb_k6 <= 54`."""
    n_k6 = 54 - n_5m
    assert n_k6 >= 27 and n_5m >= 13
    k6_ir, _, _ = emit_tr_k6_tc_h16_5cta_v13("t_k6")
    k6_ir = patch_drop_un2d(k6_ir, min_hits=1)
    k5m_ir, _, sm_m = _emit_tr_k5m_dual1024("t_k5m")
    k5v_ir = _emit_tr_k5v_f4("t_k5v")

    k7_lo, k7_hi = _build_k7_2sm_pair()
    k7_lo = re.sub(
        r"  %\S+ = icmp eq i32 %\S+, 0\n  br i1 %\S+, label %b0_start, label %b1_go\nb1_go:\n.*?b0_start:\n",
        "  br label %b0_start\nb0_start:\n",
        k7_lo, count=1, flags=re.S,
    )
    tid_hi = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", k7_hi).group(1)
    k7_hi = k7_hi.replace("i32 %gen_want)", "i32 %gen_want, ptr addrspace(1) %bg_rz)", 1)
    s1_s = "s1_sync:\n  tail call void @llvm.musa.syncthreads.lm()\n"
    k7_hi = k7_hi.replace(s1_s, s1_s + (
        f"  %rhi_t0 = icmp eq i32 {tid_hi}, 0\n  br i1 %rhi_t0, label %rhi_sig, label %rhi_dn\n"
        f"rhi_sig:\n  %rhi_g = atomicrmw xchg ptr addrspace(1) %bg_rz, i32 %gen_want monotonic, align 4\n  br label %rhi_dn\nrhi_dn:\n"
    ), 1)
    tid_lo = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", k7_lo).group(1)
    k7_lo = k7_lo.replace("i32 %gen_want)", "i32 %gen_want, ptr addrspace(1) %bg_rz)", 1)
    k7_lo = k7_lo.replace("done:\n  ret void", (
        "done:\n"
        f"  %rz_ok = icmp ult i32 {tid_lo}, 64\n  br i1 %rz_ok, label %rz_sp, label %real_done\n"
        "rz_sp:\n  %rz_gv = atomicrmw add ptr addrspace(1) %bg_rz, i32 0 monotonic, align 4\n"
        "  %rz_gok = icmp sge i32 %rz_gv, %gen_want\n  br i1 %rz_gok, label %rz_go, label %rz_sp\n"
        "rz_go:\n"
        f"  %rz_st = lshr i32 {tid_lo}, 3\n  %rz_l = and i32 {tid_lo}, 7\n  %rz_g4 = shl nuw nsw i32 %rz_l, 2\n"
        "  %rz_s64 = zext i32 %rz_st to i64\n  %rz_so = mul nuw nsw i64 %rz_s64, 1232\n  %rz_g64 = zext i32 %rz_g4 to i64\n"
        "  %rz_a0 = add nuw nsw i64 %rz_so, 976\n  %rz_i0 = add nuw nsw i64 %rz_a0, %rz_g64\n"
        "  %rz_p0 = getelementptr float, ptr addrspace(1) %rad_acc, i64 %rz_i0\n"
        "  store <4 x float> zeroinitializer, ptr addrspace(1) %rz_p0, align 16\n"
        "  %rz_a1 = add nuw nsw i64 %rz_so, 1104\n  %rz_i1 = add nuw nsw i64 %rz_a1, %rz_g64\n"
        "  %rz_p1 = getelementptr float, ptr addrspace(1) %rad_acc, i64 %rz_i1\n"
        "  store <4 x float> zeroinitializer, ptr addrspace(1) %rz_p1, align 16\n"
        "  br label %real_done\nreal_done:\n  ret void"
    ), 1)

    b1_ir = _emit_k7_b1_split("t_b1s", 1)
    d5m, b5m = _extract_body_and_decls(k5m_ir, "t_k5m",     "p5m",  "%k5m_tile")
    d5v, b5v = _extract_body_and_decls(k5v_ir, "t_k5v",     "p5v",  "%k5v_id")
    d7l, b7l = _extract_body_and_decls(k7_lo,  "tr_k7_tmp", "pk7l", "%bid")
    d7h, b7h = _extract_body_and_decls(k7_hi,  "tr_k7_tmp", "pk7h", "%bid")
    db1, bb1 = _extract_body_and_decls(b1_ir,  "t_b1s",     "pb1",  "%b1_id")
    b7l = [l.replace("%bg_rz", "%bg1") for l in b7l]
    b7h = [l.replace("%bg_rz", "%bg1") for l in b7h]
    d6, b6 = _wrap_k6_2x384_fp32(k6_ir, "pk6", "%k6_tile", "%tid_raw")

    all_decls = sorted(((d6 | d5m | d5v | d7l | d7h | db1) - {"declare void @llvm.musa.membar.gl() #2"}) | {
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })
    smem_bytes = max(sm_m, 50944)
    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(_L2_ARGS)}) local_unnamed_addr #0 {{",
        "entry:",
        "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %tid_raw = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        "  %bg1 = getelementptr i32, ptr addrspace(1) %bar_gen, i64 1",
        f"  %is_5m = icmp ult i32 %bid, {n_5m}",
        "  br i1 %is_5m, label %lp_5m, label %c_5v",
        "lp_5m:",
        "  %k5m_tile = phi i32 [ %bid, %entry ], [ %k5m_tn, %lp_5m_nxt ]",
        "  br label %p5m_entry", *b5m,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  br label %lp_5m_nxt",
        "lp_5m_nxt:",
        f"  %k5m_tn = add nuw nsw i32 %k5m_tile, {n_5m}",
        "  %k5m_more = icmp slt i32 %k5m_tn, 26",
        "  br i1 %k5m_more, label %lp_5m, label %done",
        "c_5v:",
        f"  %is_5v = icmp ult i32 %bid, {n_5m + 2}",
        "  br i1 %is_5v, label %go_5v, label %go_k6",
        "go_5v:",
        f"  %k5v_id = sub nsw i32 %bid, {n_5m}",
        "  br label %p5v_entry", *b5v,
        "  tail call void @llvm.musa.syncthreads.lm()",
        f"  %is_v0 = icmp eq i32 %bid, {n_5m}",
        "  br i1 %is_v0, label %pk7l_entry, label %pk7h_entry",
        *b7l, "  ret void",
        *b7h, "  ret void",
        "go_k6:",
        f"  %sm_k6 = sub nsw i32 %bid, {n_5m + 2}",
        "  %sub_k6 = lshr i32 %tid_raw, 9",
        f"  %sub_off = mul nuw nsw i32 %sub_k6, {n_k6}",
        "  %k6_tile = add nuw nsw i32 %sm_k6, %sub_off",
        "  br label %pk6_entry", *b6,
        *_bar_sig("k6s", "%tid_raw", "%bar_cnt", "%bar_gen", str(n_k6 - 1), "%gen_want", "k6_post"),
        "k6_post:",
        f"  %b1_id = sub nsw i32 %bid, {n_5m + 2}",
        "  %is_b1 = icmp ult i32 %b1_id, 2",
        "  br i1 %is_b1, label %b1_w, label %done",
        "b1_w:",
        *_bar_wait("b1w", "%tid_raw", "%bar_gen", "%gen_want"),
        "  br label %pb1_entry", *bb1, "  ret void",
        "done:", "  ret void", "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    out = "\n".join(lines) + "\n"
    sig_end = out.index(") local_unnamed_addr")
    out = out[:sig_end] + re.sub(r"%n_stripes\b", "8", out[sig_end:])
    return narrow_indices_v2(out), 1024, smem_bytes


def patch_mlp_wt_p1_no(ir_s: str) -> str:
    """100% bit-exact 1-layer `wT` software pipelining (`P1_NO`: hoists `W[k+1]` loads into `W[k]` slot)."""
    pat0 = re.compile(
        r"(  (%\S+) = getelementptr half, ptr addrspace\(1\) %wT, i64 (%\S+)\n"
        r"  (%\S+) = load <4 x half>, ptr addrspace\(1\) \2, align 8\n"
        r"  (%\S+) = add (?:nuw )?(?:nsw )?i64 \3, 128\n"
        r"  (%\S+) = getelementptr half, ptr addrspace\(1\) %wT, i64 \5\n"
        r"  (%\S+) = load <4 x half>, ptr addrspace\(1\) \6, align 8\n"
        r"  (%\S+) = add (?:nuw )?(?:nsw )?i64 \3, 256\n"
        r"  (%\S+) = getelementptr half, ptr addrspace\(1\) %wT, i64 \8\n"
        r"  (%\S+) = load <4 x half>, ptr addrspace\(1\) \9, align 8\n)"
    )
    m0 = pat0.search(ir_s)
    assert m0, "Layer 0 wT load triple not found"
    base_off = m0.group(3)
    patk = re.compile(
        r"(  (%\S+) = add (?:nuw )?(?:nsw )?i64 (9216|18432|27648|36864|46080), " + re.escape(base_off) + r"\n"
        r"  (%\S+) = getelementptr half, ptr addrspace\(1\) %wT, i64 \2\n"
        r"  (%\S+) = load <4 x half>, ptr addrspace\(1\) \4, align 8\n"
        r"  (%\S+) = add (?:nuw )?(?:nsw )?i64 \2, 128\n"
        r"  (%\S+) = getelementptr half, ptr addrspace\(1\) %wT, i64 \6\n"
        r"  (%\S+) = load <4 x half>, ptr addrspace\(1\) \7, align 8\n"
        r"  (%\S+) = add (?:nuw )?(?:nsw )?i64 \2, 256\n"
        r"  (%\S+) = getelementptr half, ptr addrspace\(1\) %wT, i64 \9\n"
        r"  (%\S+) = load <4 x half>, ptr addrspace\(1\) \10, align 8\n)"
    )
    mks = list(patk.finditer(ir_s))
    assert len(mks) == 5, f"Expected 5 subsequent MLP wT load triples, found {len(mks)}"
    blocks = [m0.group(1)] + [m.group(1) for m in mks]
    starts = [m0.start()] + [m.start() for m in mks]
    ends   = [m0.end()]   + [m.end()   for m in mks]
    slots = [[] for _ in range(6)]
    slots[0] = [blocks[0], blocks[1]]
    for k in range(2, 6):
        slots[k - 1] = [blocks[k]]
    out = ir_s
    for j in range(5, -1, -1):
        out = out[:starts[j]] + "".join(slots[j]) + out[ends[j]:]
    return out


def emit_tr_m2_k4_m4_s16_v17(fn_name: str = "tr_m2_k4_m4_s16") -> Tuple[str, int, int]:
    """`A01` fused `m2 -> k4 -> m4` (`n_ro_str=16`) with 100% bit-exact 1-layer `wT` software pipelining."""
    orig_m2, orig_m4 = _ev16.emit_tr_m2_v12, _ev16.emit_tr_m4_v12

    def _m2_w(fn: str = "t_m2"):
        ir, bx, sm = orig_m2(fn)
        return patch_mlp_wt_p1_no(ir), bx, sm

    def _m4_w(fn: str = "t_m4", n_ro_str: int = 1):
        ir, bx, sm = orig_m4(fn, n_ro_str)
        return patch_mlp_wt_p1_no(ir), bx, sm

    _ev16.emit_tr_m2_v12 = _m2_w
    _ev16.emit_tr_m4_v12 = _m4_w
    try:
        return _ev16.emit_tr_m2_k4_m4_v16(fn_name, with_k2a=False, n_ro_str=16, use_m2_pa2=True, use_minsize=True)
    finally:
        _ev16.emit_tr_m2_v12 = orig_m2
        _ev16.emit_tr_m4_v12 = orig_m4


def _patch_k7_b0_v17_s1_pfab(k7_b0: str) -> Tuple[str, int]:
    """Upgrade `k7_b0` (`K=3, n_stripes=8, n_ro_str=16`): SMEM `PF_A/B` preload + 1-pass `288t` `shfl_sum8` `p0_pf`."""
    s = k7_b0
    tid = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", s).group(1)

    m_h2 = re.search(r"ld_h2:\n  (%\S+) = icmp ult i32 " + re.escape(tid) + r", 768\n  br i1 \1, label %ld_sw_te, label %p0_pf\n", s)
    assert m_h2, "ld_h2 not found"
    s = s[:m_h2.start()] + (
        f"ld_h2:\n  {m_h2.group(1)} = icmp ult i32 {tid}, 736\n"
        f"  br i1 {m_h2.group(1)}, label %ld_sw_te, label %p0_pf\n"
    ) + s[m_h2.end():]

    m_sw = re.search(r"(ld_sw:\n)(.*?)(  br label %ld_te_c\nld_te_c:)", s, re.S)
    assert m_sw, "ld_sw not found"
    sw4 = re.search(r"  (%\S+) = shl (?:nuw )?(?:nsw )?i32 %\S+, 2", m_sw.group(2)).group(1)
    sub_ab = MtgpuIR("plab")
    sub_ab.begin_kernel("plab", [], maxntidx=1024)
    sub_ab._id = 810000
    sw4_64 = sub_ab.zext64(sw4)
    for pf_off, sm_off in ((PF_OFF_A, 12736), (PF_OFF_B, 13168)):
        v4 = sub_ab.ld_g4("%pf", sub_ab.iadd(str(pf_off), sw4_64, "i64"))
        t = "undef"
        for k in range(4):
            nt = sub_ab.tmp("v4")
            sub_ab.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = sub_ab.tmp("sp")
        sub_ab.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {sub_ab.iadd(str(sm_off), sw4)}\n"
                    f"  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")
    sub_ab.end_kernel()
    ab_snip = sub_ab.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    s = s[:m_sw.start(3)] + ab_snip + s[m_sw.start(3):]

    i_bh = s.index("bh_b:\n")
    i_w1c = s.index("w1_c:\n", i_bh)
    bh_seg = s[i_bh:i_w1c]
    bh_seg, na = re.subn(
        rf"  %\S+ = add (?:nuw )?(?:nsw )?i64 {PF_OFF_A}, %\S+\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %pf, i64 %\S+\n"
        r"  (%\S+) = load float, ptr addrspace\(1\) \1, align 4",
        f"  %sma_i = add nuw nsw i32 12736, {tid}\n"
        f"  %sma_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %sma_i\n"
        r"  \2 = load float, ptr addrspace(3) %sma_p, align 4",
        bh_seg, count=1,
    )
    bh_seg, nb = re.subn(
        rf"  %\S+ = add (?:nuw )?(?:nsw )?i64 {PF_OFF_B}, %\S+\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %pf, i64 %\S+\n"
        r"  (%\S+) = load float, ptr addrspace\(1\) \1, align 4",
        f"  %smb_i = add nuw nsw i32 13168, {tid}\n"
        f"  %smb_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %smb_i\n"
        r"  \2 = load float, ptr addrspace(3) %smb_p, align 4",
        bh_seg, count=1,
    )
    assert na == 1 and nb == 1, f"bh_b PF_A/B patch failed: na={na}, nb={nb}"
    s = s[:i_bh] + bh_seg + s[i_w1c:]

    i_pf = s.index("p0_pf:\n")
    i_s1 = s.index("s1_sync:\n", i_pf)
    sub = MtgpuIR("p0pf8")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("p0pf8", [], maxntidx=1024)
    sub._id = 820000
    zero = f32_lit(0.0)
    z4 = [zero, zero, zero, zero]

    def st_g4(ptr, idx64, v4):
        t = "undef"
        for k in range(4):
            nt = sub.tmp("gv")
            sub.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        gp = sub.tmp("gp")
        sub.emit(f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n  store <4 x float> {t}, ptr addrspace(1) {gp}, align 16")

    def st_s4(base_i, v4):
        t = "undef"
        for k in range(4):
            nt = sub.tmp("sv")
            sub.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = sub.tmp("sp")
        sub.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def shfl_sum8(v):
        v = sub.fadd(v, sub.shfl_xor_f32(v, 1))
        v = sub.fadd(v, sub.shfl_xor_f32(v, 2))
        return sub.fadd(v, sub.shfl_xor_f32(v, 4))

    sub.emit("p0_pf:")
    tp = sub.isub(tid, "736")
    g = sub.ilshr(tp, "3")
    l8 = sub.iand(tp, "7")
    bp_hi = sub.icmp("uge", g, "18")
    g_loc = sub.sel(bp_hi, sub.isub(g, "18"), g, "i32")
    bp_loc4 = sub.ishl(g_loc, "2")
    is_l0 = sub.icmp("eq", l8, "0")
    sub.emit(f"  br i1 {is_l0}, label %htv_ld, label %htv_m\nhtv_ld:")
    tv_ld = sub.ld_g4("%pf", sub.iadd(sub.sel(bp_hi, str(PF_OFF_T1), str(PF_OFF_T0), "i64"), sub.zext64(bp_loc4), "i64"))
    sub.emit("  br label %htv_m\nhtv_m:")
    tv4 = []
    for k in range(4):
        p = sub.tmp(f"tvp{k}")
        sub.emit(f"  {p} = phi float [ {tv_ld[k]}, %htv_ld ], [ {zero}, %p0_pf ]")
        tv4.append(p)
    rad_base = sub.sel(bp_hi, "1104", "976", "i32")
    rad_i = sub.iadd(sub.iadd(rad_base, bp_loc4), sub.imul(l8, "1232"))
    rad_i64 = sub.zext64(rad_i)
    v4 = sub.ld_g4("%rad_acc", rad_i64)
    st_g4("%rad_acc", rad_i64, z4)
    bp4 = [shfl_sum8(v4[k]) for k in range(4)]
    sub.emit(f"  br i1 {is_l0}, label %p0_stbp, label %s1_sync\np0_stbp:")
    sm_bp = sub.iadd(sub.sel(bp_hi, "2720", "2592", "i32"), bp_loc4)
    st_s4(sm_bp, bp4)
    bp_p = sub.ilshr(bp_loc4, "3")
    bp_c4 = sub.iand(bp_loc4, "7")
    bl4 = [sub.fmul(sub.fmul(f32_lit(0.1), bp4[k]), sub.fma(sub.fneg(tv4[k]), tv4[k], f32_lit(1.0))) for k in range(4)]
    st_s4(sub.iadd(sub.ishl(bp_p, "4"), sub.iadd(sub.sel(bp_hi, "8", "0", "i32"), bp_c4)), bl4)
    sub.emit("  br label %s1_sync")
    sub.end_kernel()
    pf_snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    s = s[:i_pf] + pf_snip + s[i_s1:]
    return s, 13600 * 4


def emit_tr_k57_v17_k3_r16_ao(fn_name: str = "tr_k57_v11_k3_r16_ao") -> Tuple[str, int, int]:
    """Drop-in 24-arg `tr_k57_v11_k3_r16_ao`: 1-pass `288t` `shfl_sum8` `p0_pf`, SMEM `PF_A/B` preload, const `K=3, ns=8`."""
    k7_ir, _ = _build_k7_v10_ir(3, 16, unroll_te=True)
    k7_b0 = _patch_k7_pf2_bst4_ks4(k7_ir, 3)
    k7_b0 = re.sub(
        r"  %\S+ = icmp eq i32 %\S+, 0\n  br i1 %\S+, label %b0_start, label %b1_go\nb1_go:\n.*?b0_start:\n",
        "  br label %b0_start\nb0_start:\n",
        k7_b0, count=1, flags=re.S,
    )
    k7_b0, k7_sm = _patch_k7_b0_v17_s1_pfab(k7_b0)
    b1_ir = _emit_k7_b1_split("tr_b1s_tmp", 16)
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
        "k5v_ret:", "  ret void",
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
    out = "\n".join(lines) + "\n"
    sig_end = out.index(") local_unnamed_addr")
    body = re.sub(r"%K\b", "3", re.sub(r"%n_stripes\b", "8", out[sig_end:]))
    return narrow_indices_v2(out[:sig_end] + body), 1024, max(k7_sm, sm_m)
