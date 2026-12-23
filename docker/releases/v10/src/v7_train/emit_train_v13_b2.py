#!/usr/bin/env python3
"""Stage-1 v13_b2 Native MTGPU LLVM IR Emitters (100% Self-Contained, Zero-`membar.gl`, Zero-`fence.acq`, 0B Spill).

Provides 6 ablation-verified kernels stacked orthogonally on top of v12 + v13 (`k2a_tc_h16`, `k6_tc_h16_5cta_v13`):
  1. `emit_tr_step_a08_n8_v13`    : 1024t G=56 loop-free, buffer-disjoint, 1-launch/step megakernel for
                                    `K==2, 1<=N<=8, 1<=Eh<=288` (`n_stripes=1`, 89r, 0B spill, every SM <= 27 KB L1I).
  2. `emit_tr_step_g06_n36_v13`   : 1024t G=56 buffer-disjoint, 1-launch/step megakernel for
                                    `K==2, 1<=N<=36, Eh>0` (`n_stripes=8`, 92r, 0B spill).
  3. `emit_tr_m2_k4_m4_v13`       : 768t occ=2 (maxG=112, 75r, 0B spill) fused `m2_v12 -> k4 -> m4_v12` (`s1`/`s16`),
                                    cuts A01 (`N=72/108`) from 4 launches -> 3 launches/step (orthogonal to v13 TC k2a/k6).
  4. `emit_tr_k2a12_m2_k4_m4_v13` : 768t occ=2 (maxG=112, 75r, 0B spill) fused `k2a -> m2_v12 -> k4 -> m4_v12` (`s1`/`s16`),
                                    cuts G06 (`N=64`) from 3 launches -> 2 launches/step.

All 6 kernels use 2-line SMEM Anti-LICM (`load volatile` from `@global_smem` slot + `or %tid_raw`) to eliminate
cross-branch/cross-loop register hoarding on MTGPU `llc` (`mp_31`) with zero local memory spill (`loc=0B`),
zero `membar.gl`, zero `fence.acq`, and zero `readonly`/`writeonly` aliasing UB.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

from mtgpu_ir import MTGPU_DATALAYOUT
from emit_train_part1 import emit_tr_k4_atom_force_v
from emit_train_v5 import _extract_body_and_decls
from emit_train_v10 import _emit_tr_k5v_f4, emit_tr_k6_tc_h16_v10
from emit_train_v11 import emit_tr_k2a_warp32_12p_v11
from emit_train_v12 import (
    _build_k7_k2_v4_ir,
    _emit_tr_k5m_dual1024,
    emit_tr_m2_v12,
    emit_tr_m4_v12,
)

# `k7_v4` uses up to 50,944 B = 12,736 floats of `@global_smem`; slot 12,740 is strictly above all sub-kernel SMEM.
ZOP_SMEM_SLOT = 12740
STEP_SMEM_BYTES = 12768 * 4  # 51,072 B

DIRECT_STEP_ARGS: List[str] = [
    # Workspace (27) — NO readonly/writeonly on any mutable/shared workspace buffer!
    "ptr addrspace(1) %theta", "ptr addrspace(1) %wT", "ptr addrspace(1) %grad",
    "ptr addrspace(1) %adam_m", "ptr addrspace(1) %adam_v",
    "ptr addrspace(1) readonly %mean", "ptr addrspace(1) readonly %inv_std",
    "ptr addrspace(1) %pf", "ptr addrspace(1) %rad_acc", "ptr addrspace(1) %ro_acc",
    "ptr addrspace(1) %scalars", "ptr addrspace(1) %sc_acc", "ptr addrspace(1) %sc_cnt",
    "ptr addrspace(1) %ephi", "ptr addrspace(1) %hec", "ptr addrspace(1) %hec_h",
    "ptr addrspace(1) %moments", "ptr addrspace(1) %desc", "ptr addrspace(1) %desc_dot",
    "ptr addrspace(1) %fc", "ptr addrspace(1) %dfc", "ptr addrspace(1) %dm",
    "ptr addrspace(1) %bm", "ptr addrspace(1) %bmd", "ptr addrspace(1) %y_atom",
    "ptr addrspace(1) %v", "ptr addrspace(1) %ro_cache",
    # Frame geometry & target arrays (27, strictly read-only)
    "ptr addrspace(1) readonly %e_tgts", "ptr addrspace(1) readonly %ltype",
    "ptr addrspace(1) readonly %src", "ptr addrspace(1) readonly %row_ptr",
    "ptr addrspace(1) readonly %rev_e", "ptr addrspace(1) readonly %inv_r",
    "ptr addrspace(1) readonly %u", "ptr addrspace(1) readonly %chi",
    "ptr addrspace(1) readonly %dchi_dr", "ptr addrspace(1) readonly %b2",
    "ptr addrspace(1) readonly %he_e0", "ptr addrspace(1) readonly %he_e1",
    "ptr addrspace(1) readonly %he_p0", "ptr addrspace(1) readonly %he_p1",
    "ptr addrspace(1) readonly %he_src", "ptr addrspace(1) readonly %he_dst",
    "ptr addrspace(1) readonly %he_r", "ptr addrspace(1) readonly %he_inv_r",
    "ptr addrspace(1) readonly %he_u", "ptr addrspace(1) readonly %he_chi",
    "ptr addrspace(1) readonly %he_dchi", "ptr addrspace(1) readonly %he_b2",
    "ptr addrspace(1) readonly %div0", "ptr addrspace(1) readonly %divp",
    "ptr addrspace(1) readonly %inv0", "ptr addrspace(1) readonly %invp",
    "ptr addrspace(1) readonly %f_true",
    # L2 grid barriers & scalar hyperparameters (14 -> total 68 args)
    "ptr addrspace(1) %bar_cnt", "ptr addrspace(1) %bar_gen",
    "i32 %N", "i32 %E", "i32 %E_half", "i32 %gen_val",
    "float %pe_arg", "float %pf_arg", "float %lr_arg",
    "float %b1_arg", "float %b2_arg", "float %ib1_arg", "float %ib2_arg", "float %eps_arg",
]


def _bind_sub(
    body: List[str],
    pfx: str,
    tid_var: str,
    ptr_renames: Dict[str, str],
    val_renames: Dict[str, str],
    guard_nt: int = 1024,
    full_nt: int = 1024,
) -> List[str]:
    lines1: List[str] = []
    for l in body:
        m_t = re.match(r"^  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)\s*$", l)
        if m_t:
            l = f"  {m_t.group(1)} = add i32 {tid_var}, 0"
        else:
            for k, v in ptr_renames.items():
                l = re.sub(rf"{re.escape(k)}\b", v, l)
            for k, v in val_renames.items():
                l = re.sub(rf"{re.escape(k)}\b", v, l)
        lines1.append(l)

    if guard_nt == full_nt:
        return lines1

    n_s = sum(1 for l in lines1 if "@llvm.musa.syncthreads.lm()" in l)
    ent_lbl = lines1[0].rstrip(":")
    exit_lbl = lines1[-1].rstrip(":")
    inner = [l.replace(f", %{ent_lbl} ]", f", %{pfx}_act ]") for l in lines1[1:-1]]
    return [
        f"{ent_lbl}:",
        f"  %{pfx}_gok = icmp ult i32 {tid_var}, {guard_nt}",
        f"  br i1 %{pfx}_gok, label %{pfx}_act, label %{pfx}_idl",
        f"{pfx}_idl:",
        *["  tail call void @llvm.musa.syncthreads.lm()" for _ in range(n_s)],
        f"  br label %{exit_lbl}",
        f"{pfx}_act:",
        *inner,
        f"{exit_lbl}:",
    ]


def _bar_sig(tag: str, tid_v: str, bc: str, bg: str, target_m1: str, gen_v: str, nxt: str) -> List[str]:
    return [
        "  tail call void @llvm.musa.syncthreads.lm()",
        f"  %{tag}_t0 = icmp eq i32 {tid_v}, 0",
        f"  br i1 %{tag}_t0, label %{tag}_s, label %{nxt}",
        f"{tag}_s:",
        f"  %{tag}_o = atomicrmw add ptr addrspace(1) {bc}, i32 1 monotonic, align 4",
        f"  %{tag}_l = icmp eq i32 %{tag}_o, {target_m1}",
        f"  br i1 %{tag}_l, label %{tag}_p, label %{nxt}",
        f"{tag}_p:",
        f"  %{tag}_z = atomicrmw xchg ptr addrspace(1) {bc}, i32 0 monotonic, align 4",
        f"  %{tag}_g = atomicrmw xchg ptr addrspace(1) {bg}, i32 {gen_v} monotonic, align 4",
        f"  br label %{nxt}",
    ]


def _bar_wait(tag: str, tid_v: str, bg: str, gen_v: str) -> List[str]:
    return [
        f"  %{tag}_t0 = icmp eq i32 {tid_v}, 0",
        f"  br i1 %{tag}_t0, label %{tag}_sp, label %{tag}_ws",
        f"{tag}_sp:",
        f"  %{tag}_gv = atomicrmw add ptr addrspace(1) {bg}, i32 0 monotonic, align 4",
        f"  %{tag}_ok = icmp sge i32 %{tag}_gv, {gen_v}",
        f"  br i1 %{tag}_ok, label %{tag}_ws, label %{tag}_sp",
        f"{tag}_ws:",
        "  tail call void @llvm.musa.syncthreads.lm()",
    ]


def _bar_full(tag: str, tid_v: str, bc: str, bg: str, tgt_m1: str, gw: str) -> List[str]:
    return [
        "  tail call void @llvm.musa.syncthreads.lm()",
        f"  %{tag}_t0 = icmp eq i32 {tid_v}, 0",
        f"  br i1 %{tag}_t0, label %{tag}_s, label %{tag}_ws",
        f"{tag}_s:",
        f"  %{tag}_o = atomicrmw add ptr addrspace(1) {bc}, i32 1 monotonic, align 4",
        f"  %{tag}_l = icmp eq i32 %{tag}_o, {tgt_m1}",
        f"  br i1 %{tag}_l, label %{tag}_p, label %{tag}_sp",
        f"{tag}_p:",
        f"  %{tag}_z = atomicrmw xchg ptr addrspace(1) {bc}, i32 0 monotonic, align 4",
        f"  %{tag}_g = atomicrmw xchg ptr addrspace(1) {bg}, i32 {gw} monotonic, align 4",
        f"  br label %{tag}_ws",
        f"{tag}_sp:",
        f"  %{tag}_gv = atomicrmw add ptr addrspace(1) {bg}, i32 0 monotonic, align 4",
        f"  %{tag}_ok = icmp sge i32 %{tag}_gv, {gw}",
        f"  br i1 %{tag}_ok, label %{tag}_ws, label %{tag}_sp",
        f"{tag}_ws:",
        "  tail call void @llvm.musa.syncthreads.lm()",
    ]


def _common_k2_sub_irs():
    k2a_ir, _, _ = emit_tr_k2a_warp32_12p_v11("t_k2a")
    m2_ir,  _, _ = emit_tr_m2_v12("t_m2")
    k4_ir,  _, _ = emit_tr_k4_atom_force_v("t_k4", 384, with_scalars=False)
    m4_ir,  _, _ = emit_tr_m4_v12("t_m4", 1)
    k6_ir,  _, _ = emit_tr_k6_tc_h16_v10("t_k6", use_optsize=True)
    k5m_ir, _, _ = _emit_tr_k5m_dual1024("t_k5m")
    k5v_ir       = _emit_tr_k5v_f4("t_k5v")
    k7_ir,  _    = _build_k7_k2_v4_ir(unroll_te=True)
    k4_ir = re.sub(r"%v_out\b", "%v", k4_ir)
    k4_ir = re.sub(r"%pf\b", "%pf_w_k4", k4_ir)
    return k2a_ir, m2_ir, k4_ir, m4_ir, k6_ir, k5m_ir, k5v_ir, k7_ir


def emit_tr_step_a08_n8_v13(fn_name: str = "tr_step_a08_n8_v13", n_stripes: int = 1) -> Tuple[str, int, int]:
    """1024t G=56 loop-free, buffer-disjoint, zero-`membar.gl` 1-launch/step megakernel for `K==2, 1<=N<=8, 1<=Eh<=288`.

    6 disjoint SM role assignments (every SM stays <= 27 KB L1I; zero buffer overlap across phases on the same SM):
      - SMs  0..1  (2 SMs): `k7_v4` (`n_stripes=1`)
      - SMs  2..9  (8 SMs): `m2_v12` (1 pass) -> `k6_tc_h16` (tiles 0..7, 1 pass)   [m2 ∩ k6 = ∅]
      - SMs 10..17 (8 SMs): `k4_no_sc_384` (1 pass) -> `m4_v12_s1` (1 pass) -> exit
      - SMs 18..43 (26 SMs): `k2a_warp32_12p` (0..25) -> `k5m_dual1024` (0..25)     [k2a ∩ k5m = ∅]
      - SMs 44..45 (2 SMs): `k5v_f4` (0..1)
      - SMs 46..55 (10 SMs): `k6_tc_h16` (tiles 8..17, 1 pass)
    """
    k2a_ir, m2_ir, k4_ir, m4_ir, k6_ir, k5m_ir, k5v_ir, k7_ir = _common_k2_sub_irs()
    d_k2a, b_k2a = _extract_body_and_decls(k2a_ir, "t_k2a", "r2a", "%k5m_bid")
    d_m2,  b_m2  = _extract_body_and_decls(m2_ir,  "t_m2",  "rm2", "%m2_bid")
    d_k4,  b_k4  = _extract_body_and_decls(k4_ir,  "t_k4",  "rk4", "%m4_bid")
    d_m4,  b_m4  = _extract_body_and_decls(m4_ir,  "t_m4",  "rm4", "%m4_bid")
    d_k6,  b_k6a = _extract_body_and_decls(k6_ir,  "t_k6",  "rk6a", "%m2_bid")
    _,     b_k6b = _extract_body_and_decls(k6_ir,  "t_k6",  "rk6b", "%rk6b_bid")
    d_k5m, b_k5m = _extract_body_and_decls(k5m_ir, "t_k5m", "r5m", "%k5m_bid")
    d_k5v, b_k5v = _extract_body_and_decls(k5v_ir, "t_k5v", "r5v", "%k5v_bid")
    d_k7,  b_k7  = _extract_body_and_decls(k7_ir,  "tr_k7_tmp", "rk7", "%bid")

    all_decls = sorted(((d_k2a | d_m2 | d_k4 | d_m4 | d_k6 | d_k5m | d_k5v | d_k7) - {"declare void @llvm.musa.membar.gl() #2"}) | {
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })
    ns = str(n_stripes)
    b_k7_b  = _bind_sub(b_k7,  "rk7",  "%rk7_tid",  {"%bar_gen": "%bg_4"}, {"%K": "2", "%n_stripes": ns, "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg", "%gen_want": "%gen_val"}, 1024)
    b_m2_b  = _bind_sub(b_m2,  "rm2",  "%rm2_tid",  {}, {}, 768)
    b_k6a_b = _bind_sub(b_k6a, "rk6a", "%rk6a_tid", {}, {"%P": "4", "%n_stripes": ns}, 512)
    b_k4_b  = _bind_sub(b_k4,  "rk4",  "%rk4_tid",  {}, {"%B": "1", "%N_frame": "%N", "%pe": "%pe_arg", "%pf_w_k4": "%pf_arg"}, 384)
    b_m4_b  = _bind_sub(b_m4,  "rm4",  "%rm4_tid",  {}, {"%N_frame": "%N", "%pe": "%pe_arg"}, 768)
    b_k2a_b = _bind_sub(b_k2a, "r2a",  "%r2a_tid",  {}, {}, 384)
    b_k5m_b = _bind_sub(b_k5m, "r5m",  "%r5m_tid",  {}, {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)
    b_k5v_b = _bind_sub(b_k5v, "r5v",  "%r5v_tid",  {}, {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)
    b_k6b_b = _bind_sub(b_k6b, "rk6b", "%rk6b_tid", {}, {"%P": "4", "%n_stripes": ns}, 512)

    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(DIRECT_STEP_ARGS)}) local_unnamed_addr #0 {{",
        "entry:",
        "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %tid_raw = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        f"  %zop_p = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ZOP_SMEM_SLOT}",
        "  %is_t0z = icmp eq i32 %tid_raw, 0",
        "  br i1 %is_t0z, label %init_zop, label %init_sync",
        "init_zop:",
        "  store i32 0, ptr addrspace(3) %zop_p, align 4",
        "  br label %init_sync",
        "init_sync:",
        "  tail call void @llvm.musa.syncthreads.lm()",
        *[f"  %bc_{s} = getelementptr i32, ptr addrspace(1) %bar_cnt, i32 {s}" for s in range(5)],
        *[f"  %bg_{s} = getelementptr i32, ptr addrspace(1) %bar_gen, i32 {s}" for s in range(5)],
        "  %nm1 = add nsw i32 %N, -1",
        "  %is_rk7 = icmp ult i32 %bid, 2",
        "  br i1 %is_rk7, label %rk7_go, label %disp_m2",
        "disp_m2:",
        "  %is_rm2 = icmp ult i32 %bid, 10",
        "  br i1 %is_rm2, label %rm2_go, label %disp_m4",
        "disp_m4:",
        "  %is_rm4 = icmp ult i32 %bid, 18",
        "  br i1 %is_rm4, label %rm4_go, label %disp_2a",
        "disp_2a:",
        "  %is_r2a = icmp ult i32 %bid, 44",
        "  br i1 %is_r2a, label %r2a_go, label %disp_5v",
        "disp_5v:",
        "  %is_r5v = icmp ult i32 %bid, 46",
        "  br i1 %is_r5v, label %r5v_go, label %rk6b_go",

        # ROLE 1: SMs 0..1 -> k7_v4
        "rk7_go:",
        *_bar_wait("rk7_wm4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %rk7_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rk7_tid = or i32 %tid_raw, %rk7_z",
        "  br label %rk7_entry", *b_k7_b,
        "  br label %all_done",

        # ROLE 2: SMs 2..9 -> m2 (1 pass) -> k6 (tiles 0..7, 1 pass)
        "rm2_go:",
        "  %m2_bid = sub nsw i32 %bid, 2",
        "  %rm2_act_b = icmp slt i32 %m2_bid, %N",
        "  br i1 %rm2_act_b, label %rm2_do, label %rm2_wm4",
        "rm2_do:",
        *_bar_wait("rm2_w2a", "%tid_raw", "%bg_0", "%gen_val"),
        "  %rm2_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rm2_tid = or i32 %tid_raw, %rm2_z",
        "  br label %rm2_entry", *b_m2_b,
        *_bar_sig("rm2_sm2", "%tid_raw", "%bc_1", "%bg_1", "%nm1", "%gen_val", "rm2_wm4"),
        "rm2_wm4:",
        *_bar_wait("rm2_w4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %rm2_e15 = add nuw nsw i32 %E_half, 15",
        "  %rm2_nb6 = lshr i32 %rm2_e15, 4",
        "  %rm2_dk6 = icmp slt i32 %m2_bid, %rm2_nb6",
        "  br i1 %rm2_dk6, label %rk6a_do, label %all_done",
        "rk6a_do:",
        "  %rk6a_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rk6a_tid = or i32 %tid_raw, %rk6a_z",
        "  br label %rk6a_entry", *b_k6a_b,
        "  %rm2_6m1 = add nsw i32 %rm2_nb6, -1",
        *_bar_sig("rm2_sk6", "%tid_raw", "%bc_4", "%bg_4", "%rm2_6m1", "%gen_val", "all_done"),

        # ROLE 3: SMs 10..17 -> k4 (1 pass) -> m4 (1 pass) -> exit
        "rm4_go:",
        "  %m4_bid = sub nsw i32 %bid, 10",
        "  %rm4_act_b = icmp slt i32 %m4_bid, %N",
        "  br i1 %rm4_act_b, label %rm4_do, label %all_done",
        "rm4_do:",
        *_bar_wait("rm4_wm2", "%tid_raw", "%bg_1", "%gen_val"),
        "  %rk4_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rk4_tid = or i32 %tid_raw, %rk4_z",
        "  br label %rk4_entry", *b_k4_b,
        "  %rm4_is1 = icmp eq i32 %N, 1",
        "  br i1 %rm4_is1, label %rm4_k4dn, label %rm4_bk4",
        "rm4_bk4:",
        *_bar_sig("rm4_sk4", "%tid_raw", "%bc_2", "%bg_2", "%nm1", "%gen_val", "rm4_wk4"),
        "rm4_wk4:",
        *_bar_wait("rm4_wk4w", "%tid_raw", "%bg_2", "%gen_val"),
        "  br label %rm4_k4dn",
        "rm4_k4dn:",
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %rm4_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rm4_tid = or i32 %tid_raw, %rm4_z",
        "  br label %rm4_entry", *b_m4_b,
        *_bar_sig("rm4_sm4", "%tid_raw", "%bc_3", "%bg_3", "%nm1", "%gen_val", "all_done"),

        # ROLE 4: SMs 18..43 -> k2a (1 pass) -> k5m (0..25)
        "r2a_go:",
        "  %k5m_bid = sub nsw i32 %bid, 18",
        "  %r2a_e11 = add nuw nsw i32 %E_half, 11",
        "  %r2a_nb2a = udiv i32 %r2a_e11, 12",
        "  %r2a_d2a = icmp slt i32 %k5m_bid, %r2a_nb2a",
        "  br i1 %r2a_d2a, label %r2a_do, label %r2a_wm4",
        "r2a_do:",
        "  %r2a_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %r2a_tid = or i32 %tid_raw, %r2a_z",
        "  br label %r2a_entry", *b_k2a_b,
        "  %r2a_2m1 = add nsw i32 %r2a_nb2a, -1",
        *_bar_sig("r2a_s2a", "%tid_raw", "%bc_0", "%bg_0", "%r2a_2m1", "%gen_val", "r2a_wm4"),
        "r2a_wm4:",
        *_bar_wait("r2a_w4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %r5m_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %r5m_tid = or i32 %tid_raw, %r5m_z",
        "  br label %r5m_entry", *b_k5m_b,
        "  br label %all_done",

        # ROLE 5: SMs 44..45 -> k5v
        "r5v_go:",
        "  %k5v_bid = sub nsw i32 %bid, 44",
        *_bar_wait("r5v_w4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %r5v_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %r5v_tid = or i32 %tid_raw, %r5v_z",
        "  br label %r5v_entry", *b_k5v_b,
        "  br label %all_done",

        # ROLE 6: SMs 46..55 -> k6 (tiles 8..17, 1 pass)
        "rk6b_go:",
        "  %rk6b_bid = sub nsw i32 %bid, 38",
        *_bar_wait("rk6b_w4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %rk6b_e15 = add nuw nsw i32 %E_half, 15",
        "  %rk6b_nb6 = lshr i32 %rk6b_e15, 4",
        "  %rk6b_dk6 = icmp slt i32 %rk6b_bid, %rk6b_nb6",
        "  br i1 %rk6b_dk6, label %rk6b_do, label %all_done",
        "rk6b_do:",
        "  %rk6b_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rk6b_tid = or i32 %tid_raw, %rk6b_z",
        "  br label %rk6b_entry", *b_k6b_b,
        "  %rk6b_6m1 = add nsw i32 %rk6b_nb6, -1",
        *_bar_sig("rk6b_sk6", "%tid_raw", "%bc_4", "%bg_4", "%rk6b_6m1", "%gen_val", "all_done"),
        "all_done:", "  ret void", "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    return "\n".join(lines) + "\n", 1024, STEP_SMEM_BYTES


def emit_tr_step_g06_n36_v13(fn_name: str = "tr_step_g06_n36_v13", n_stripes: int = 8) -> Tuple[str, int, int]:
    """1024t G=56 buffer-disjoint, zero-`membar.gl` 1-launch/step megakernel for `K==2, 1<=N<=36, Eh>0`.

    - SMs  0..35 (36 SMs): `k2a` (stride 36) -> `m2` (1 pass) -> `k4` (1 pass) -> `m4` (1 pass) -> `k6_tc_h16` (stride 36)
    - SMs 36..37 ( 2 SMs): `k7_v4` (`n_stripes=8`, cold L1D)
    - SMs 38..39 ( 2 SMs): `k5v_f4` (cold L1D)
    - SMs 40..55 (16 SMs): `k5m_dual1024` (stride 16 < 26, cold L1D, hidden behind `k6 -> k7`)
    """
    k2a_ir, m2_ir, k4_ir, m4_ir, k6_ir, k5m_ir, k5v_ir, k7_ir = _common_k2_sub_irs()
    d_k2a, b_k2a = _extract_body_and_decls(k2a_ir, "t_k2a", "g2a", "%g2a_tile")
    d_m2,  b_m2  = _extract_body_and_decls(m2_ir,  "t_m2",  "gm2", "%bid")
    d_k4,  b_k4  = _extract_body_and_decls(k4_ir,  "t_k4",  "gk4", "%bid")
    d_m4,  b_m4  = _extract_body_and_decls(m4_ir,  "t_m4",  "gm4", "%bid")
    d_k6,  b_k6  = _extract_body_and_decls(k6_ir,  "t_k6",  "gk6", "%gk6_tile")
    d_k5m, b_k5m = _extract_body_and_decls(k5m_ir, "t_k5m", "g5m", "%g5m_tile")
    d_k5v, b_k5v = _extract_body_and_decls(k5v_ir, "t_k5v", "g5v", "%g5v_bid")
    d_k7,  b_k7  = _extract_body_and_decls(k7_ir,  "tr_k7_tmp", "gk7", "%gk7_bid")

    all_decls = sorted(((d_k2a | d_m2 | d_k4 | d_m4 | d_k6 | d_k5m | d_k5v | d_k7) - {"declare void @llvm.musa.membar.gl() #2"}) | {
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })
    ns = str(n_stripes)
    b_k2a_b = _bind_sub(b_k2a, "g2a", "%g2a_tid", {}, {}, 384)
    b_m2_b  = _bind_sub(b_m2,  "gm2", "%gm2_tid", {}, {}, 768)
    b_k4_b  = _bind_sub(b_k4,  "gk4", "%gk4_tid", {}, {"%B": "1", "%N_frame": "%N", "%pe": "%pe_arg", "%pf_w_k4": "%pf_arg"}, 384)
    b_m4_b  = _bind_sub(b_m4,  "gm4", "%gm4_tid", {}, {"%N_frame": "%N", "%pe": "%pe_arg"}, 768)
    b_k6_b  = _bind_sub(b_k6,  "gk6", "%gk6_tid", {}, {"%P": "4", "%n_stripes": ns}, 512)
    b_k5m_b = _bind_sub(b_k5m, "g5m", "%g5m_tid", {}, {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)
    b_k5v_b = _bind_sub(b_k5v, "g5v", "%g5v_tid", {}, {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)
    b_k7_b  = _bind_sub(b_k7,  "gk7", "%gk7_tid", {"%bar_gen": "%bg_4"}, {"%K": "2", "%n_stripes": ns, "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg", "%gen_want": "%gen_val"}, 1024)

    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(DIRECT_STEP_ARGS)}) local_unnamed_addr #0 {{",
        "entry:",
        "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %tid_raw = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        f"  %zop_p = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ZOP_SMEM_SLOT}",
        "  %is_t0z = icmp eq i32 %tid_raw, 0",
        "  br i1 %is_t0z, label %init_zop, label %init_sync",
        "init_zop:",
        "  store i32 0, ptr addrspace(3) %zop_p, align 4",
        "  br label %init_sync",
        "init_sync:",
        "  tail call void @llvm.musa.syncthreads.lm()",
        *[f"  %bc_{s} = getelementptr i32, ptr addrspace(1) %bar_cnt, i32 {s}" for s in range(5)],
        *[f"  %bg_{s} = getelementptr i32, ptr addrspace(1) %bar_gen, i32 {s}" for s in range(5)],
        "  %is_front = icmp ult i32 %bid, 36",
        "  br i1 %is_front, label %fr_go, label %disp_tail",
        "disp_tail:",
        "  %is_k7 = icmp ult i32 %bid, 38",
        "  br i1 %is_k7, label %k7_go, label %disp_5v",
        "disp_5v:",
        "  %is_5v = icmp ult i32 %bid, 40",
        "  br i1 %is_5v, label %k5v_go, label %k5m_go",

        # FRONT SMs 0..35: k2a (+36) -> m2 (1 pass) -> k4 (1 pass) -> m4 (1 pass) -> k6 (+36)
        "fr_go:",
        "  %fr_e11 = add nuw nsw i32 %E_half, 11",
        "  %fr_nb2a = udiv i32 %fr_e11, 12",
        "  %fr_d2a = icmp slt i32 %bid, %fr_nb2a",
        "  br i1 %fr_d2a, label %g2a_lph, label %fr_w2a",
        "g2a_lph:",
        "  %g2a_tile = phi i32 [ %bid, %fr_go ], [ %g2a_tn, %g2a__exit ]",
        "  %g2a_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %g2a_tid = or i32 %tid_raw, %g2a_z",
        "  br label %g2a_entry", *b_k2a_b,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %g2a_tn = add nuw nsw i32 %g2a_tile, 36",
        "  %g2a_more = icmp slt i32 %g2a_tn, %fr_nb2a",
        "  br i1 %g2a_more, label %g2a_lph, label %g2a_sig",
        "g2a_sig:",
        "  %fr_2cap = icmp slt i32 %fr_nb2a, 36",
        "  %fr_2act = select i1 %fr_2cap, i32 %fr_nb2a, i32 36",
        "  %fr_2m1 = add nsw i32 %fr_2act, -1",
        *_bar_sig("fr_s2a", "%tid_raw", "%bc_0", "%bg_0", "%fr_2m1", "%gen_val", "fr_w2a"),
        "fr_w2a:",
        "  %fr_dn = icmp slt i32 %bid, %N",
        "  br i1 %fr_dn, label %fr_m2go, label %fr_wm4",
        "fr_m2go:",
        *_bar_wait("fr_w2aw", "%tid_raw", "%bg_0", "%gen_val"),
        "  %gm2_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gm2_tid = or i32 %tid_raw, %gm2_z",
        "  br label %gm2_entry", *b_m2_b,
        "  %fr_nm1 = add nsw i32 %N, -1",
        *_bar_sig("fr_sm2", "%tid_raw", "%bc_1", "%bg_1", "%fr_nm1", "%gen_val", "fr_wm2"),
        "fr_wm2:",
        *_bar_wait("fr_wm2w", "%tid_raw", "%bg_1", "%gen_val"),
        "  %gk4_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gk4_tid = or i32 %tid_raw, %gk4_z",
        "  br label %gk4_entry", *b_k4_b,
        *_bar_sig("fr_sk4", "%tid_raw", "%bc_2", "%bg_2", "%fr_nm1", "%gen_val", "fr_wk4"),
        "fr_wk4:",
        *_bar_wait("fr_wk4w", "%tid_raw", "%bg_2", "%gen_val"),
        "  %gm4_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gm4_tid = or i32 %tid_raw, %gm4_z",
        "  br label %gm4_entry", *b_m4_b,
        *_bar_sig("fr_sm4", "%tid_raw", "%bc_3", "%bg_3", "%fr_nm1", "%gen_val", "fr_wm4"),
        "fr_wm4:",
        *_bar_wait("fr_wm4w", "%tid_raw", "%bg_3", "%gen_val"),
        "  %fr_e15 = add nuw nsw i32 %E_half, 15",
        "  %fr_nb6 = lshr i32 %fr_e15, 4",
        "  %fr_dk6 = icmp slt i32 %bid, %fr_nb6",
        "  br i1 %fr_dk6, label %gk6_lph, label %all_done",
        "gk6_lph:",
        "  %gk6_tile = phi i32 [ %bid, %fr_wm4w_ws ], [ %gk6_tn, %gk6__exit ]",
        "  %gk6_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gk6_tid = or i32 %tid_raw, %gk6_z",
        "  br label %gk6_entry", *b_k6_b,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %gk6_tn = add nuw nsw i32 %gk6_tile, 36",
        "  %gk6_more = icmp slt i32 %gk6_tn, %fr_nb6",
        "  br i1 %gk6_more, label %gk6_lph, label %gk6_sig",
        "gk6_sig:",
        "  %fr_6cap = icmp slt i32 %fr_nb6, 36",
        "  %fr_6act = select i1 %fr_6cap, i32 %fr_nb6, i32 36",
        "  %fr_6m1 = add nsw i32 %fr_6act, -1",
        *_bar_sig("fr_sk6", "%tid_raw", "%bc_4", "%bg_4", "%fr_6m1", "%gen_val", "all_done"),

        # TAIL SMs 36..37: k7_v4
        "k7_go:",
        "  %gk7_bid = sub nsw i32 %bid, 36",
        *_bar_wait("k7_wm4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %gk7_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gk7_tid = or i32 %tid_raw, %gk7_z",
        "  br label %gk7_entry", *b_k7_b,
        "  br label %all_done",

        # TAIL SMs 38..39: k5v_f4
        "k5v_go:",
        "  %g5v_bid = sub nsw i32 %bid, 38",
        *_bar_wait("k5v_wm4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %g5v_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %g5v_tid = or i32 %tid_raw, %g5v_z",
        "  br label %g5v_entry", *b_k5v_b,
        "  br label %all_done",

        # TAIL SMs 40..55: k5m_dual1024 (stride 16 < 26)
        "k5m_go:",
        "  %g5m_b0 = sub nsw i32 %bid, 40",
        *_bar_wait("k5m_wm4", "%tid_raw", "%bg_3", "%gen_val"),
        "  br label %g5m_lph",
        "g5m_lph:",
        "  %g5m_tile = phi i32 [ %g5m_b0, %k5m_wm4_ws ], [ %g5m_tn, %g5m__exit ]",
        "  %g5m_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %g5m_tid = or i32 %tid_raw, %g5m_z",
        "  br label %g5m_entry", *b_k5m_b,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %g5m_tn = add nuw nsw i32 %g5m_tile, 16",
        "  %g5m_more = icmp slt i32 %g5m_tn, 26",
        "  br i1 %g5m_more, label %g5m_lph, label %all_done",

        "all_done:", "  ret void", "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    return "\n".join(lines) + "\n", 1024, STEP_SMEM_BYTES


def emit_tr_m2_k4_m4_v13(
    fn_name: str = "tr_m2_k4_m4_s16",
    with_k2a: bool = False,
    n_ro_str: int = 16,
) -> Tuple[str, int, int]:
    """768t occ=2 (75r, 0B spill, maxG=112) zero-`membar.gl` fused `[k2a ->] m2_v12 -> k4 -> m4_v12` (56 args)."""
    m2_ir, _, m2_sm = emit_tr_m2_v12("t_m2")
    k4_ir, _, k4_sm = emit_tr_k4_atom_force_v("t_k4", 384, with_scalars=False)
    m4_ir, _, m4_sm = emit_tr_m4_v12("t_m4", n_ro_str)
    k4_ir = re.sub(r"%v_out\b", "%v", k4_ir)
    k4_ir = re.sub(r"%pf\b", "%pf_w", k4_ir)

    d_m2, b_m2 = _extract_body_and_decls(m2_ir, "t_m2", "pm2", "%bid")
    d_k4, b_k4 = _extract_body_and_decls(k4_ir, "t_k4", "pk4", "%bid")
    d_m4, b_m4 = _extract_body_and_decls(m4_ir, "t_m4", "pm4", "%bid")

    decls = d_m2 | d_k4 | d_m4
    sm_max = max(m2_sm, k4_sm, m4_sm)
    b_k2a_g: List[str] = []
    if with_k2a:
        k2a_ir, _, k2a_sm = emit_tr_k2a_warp32_12p_v11("t_k2a")
        d_k2a, b_k2a = _extract_body_and_decls(k2a_ir, "t_k2a", "p2a", "%bid")
        decls |= d_k2a
        sm_max = max(sm_max, k2a_sm)
        b_k2a_g = _bind_sub(b_k2a, "p2a", "%tid_2a", {}, {}, guard_nt=384, full_nt=768)

    zop_slot = (sm_max // 4) + 4
    sm_bytes = (zop_slot + 16) * 4

    b_m2_g = _bind_sub(b_m2, "pm2", "%tid_m2", {}, {}, guard_nt=768, full_nt=768)
    b_k4_g = _bind_sub(b_k4, "pk4", "%tid_k4", {}, {}, guard_nt=384, full_nt=768)
    b_m4_g = _bind_sub(b_m4, "pm4", "%tid_m4", {}, {}, guard_nt=768, full_nt=768)

    all_decls = sorted((decls - {"declare void @llvm.musa.membar.gl() #2"}) | {
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })
    args = [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %wT", "ptr addrspace(1) readonly %pf",
        "ptr addrspace(1) readonly %he_e0", "ptr addrspace(1) readonly %he_e1",
        "ptr addrspace(1) readonly %he_p0", "ptr addrspace(1) readonly %he_p1",
        "ptr addrspace(1) readonly %he_r", "ptr addrspace(1) readonly %he_chi", "ptr addrspace(1) readonly %he_dchi",
        "ptr addrspace(1) %ephi", "ptr addrspace(1) writeonly %hec", "ptr addrspace(1) writeonly %hec_h",
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %src",
        "ptr addrspace(1) readonly %rev_e", "ptr addrspace(1) readonly %inv_r",
        "ptr addrspace(1) readonly %u", "ptr addrspace(1) readonly %chi",
        "ptr addrspace(1) readonly %dchi_dr", "ptr addrspace(1) readonly %b2",
        "ptr addrspace(1) readonly %ltype",
        "ptr addrspace(1) readonly %div0", "ptr addrspace(1) readonly %divp",
        "ptr addrspace(1) readonly %inv0", "ptr addrspace(1) readonly %invp",
        "ptr addrspace(1) readonly %mean", "ptr addrspace(1) readonly %inv_std",
        "ptr addrspace(1) readonly %f_true", "ptr addrspace(1) readonly %e_tgts",
        "ptr addrspace(1) %moments", "ptr addrspace(1) %desc", "ptr addrspace(1) %fc",
        "ptr addrspace(1) %y_atom", "ptr addrspace(1) %dm", "ptr addrspace(1) %ro_cache",
        "ptr addrspace(1) %dfc", "ptr addrspace(1) %v",
        "ptr addrspace(1) %sc_acc", "ptr addrspace(1) %sc_cnt", "ptr addrspace(1) %scalars",
        "ptr addrspace(1) writeonly %desc_dot", "ptr addrspace(1) writeonly %bm",
        "ptr addrspace(1) writeonly %bmd", "ptr addrspace(1) %ro_acc",
        "ptr addrspace(1) %bar_cnt", "ptr addrspace(1) %bar_gen",
        "float %pe", "float %pf_w", "i32 %B", "i32 %N_frame", "i32 %N", "i32 %E",
        "i32 %E_half", "i32 %nb_k2a", "i32 %gen_want",
    ]
    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(args)}) local_unnamed_addr #0 {{",
        "entry:",
        "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %tid_raw = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        f"  %zop_p = getelementptr i32, ptr addrspace(3) @global_smem, i32 {zop_slot}",
        "  %is_t0z = icmp eq i32 %tid_raw, 0",
        "  br i1 %is_t0z, label %init_z, label %init_s",
        "init_z:",
        "  store i32 0, ptr addrspace(3) %zop_p, align 4",
        "  br label %init_s",
        "init_s:",
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %bc0 = getelementptr i32, ptr addrspace(1) %bar_cnt, i64 0",
        "  %bg0 = getelementptr i32, ptr addrspace(1) %bar_gen, i64 0",
        "  %bc1 = getelementptr i32, ptr addrspace(1) %bar_cnt, i64 1",
        "  %bg1 = getelementptr i32, ptr addrspace(1) %bar_gen, i64 1",
        "  %bc2 = getelementptr i32, ptr addrspace(1) %bar_cnt, i64 2",
        "  %bg2 = getelementptr i32, ptr addrspace(1) %bar_gen, i64 2",
        "  %nm1 = add nsw i32 %N, -1",
    ]
    if with_k2a:
        lines += [
            "  %do2a = icmp slt i32 %bid, %nb_k2a",
            "  br i1 %do2a, label %s2a_go, label %s2a_wait",
            "s2a_go:",
            "  %z2a = load volatile i32, ptr addrspace(3) %zop_p, align 4",
            "  %tid_2a = or i32 %tid_raw, %z2a",
            "  br label %p2a_entry",
            *b_k2a_g,
            "  %k2m1 = add nsw i32 %nb_k2a, -1",
            *_bar_sig("s2a", "%tid_raw", "%bc0", "%bg0", "%k2m1", "%gen_want", "s2a_wait"),
            "s2a_wait:",
            "  %do_atom = icmp slt i32 %bid, %N",
            "  br i1 %do_atom, label %s2a_wgo, label %done",
            "s2a_wgo:",
            *_bar_wait("w0", "%tid_raw", "%bg0", "%gen_want"),
            "  br label %do_m2",
        ]
    else:
        lines += ["  br label %do_m2"]

    lines += [
        "do_m2:",
        "  %zm2 = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_m2 = or i32 %tid_raw, %zm2",
        "  br label %pm2_entry",
        *b_m2_g,
        *_bar_full("b1", "%tid_raw", "%bc1", "%bg1", "%nm1", "%gen_want"),
        "  %zk4 = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_k4 = or i32 %tid_raw, %zk4",
        "  br label %pk4_entry",
        *b_k4_g,
        *_bar_full("b2", "%tid_raw", "%bc2", "%bg2", "%nm1", "%gen_want"),
        "  %zm4 = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_m4 = or i32 %tid_raw, %zm4",
        "  br label %pm4_entry",
        *b_m4_g,
        "  br label %done",
        "done:",
        "  ret void",
        "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 768}}', "",
    ]
    return "\n".join(lines) + "\n", 768, sm_bytes


def emit_tr_k2a12_m2_k4_m4_v13(fn_name: str = "tr_k2a12_m2_k4_m4_s1", n_ro_str: int = 1) -> Tuple[str, int, int]:
    return emit_tr_m2_k4_m4_v13(fn_name, with_k2a=True, n_ro_str=n_ro_str)
