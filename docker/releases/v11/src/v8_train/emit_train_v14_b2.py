#!/usr/bin/env python3
"""Stage-1 v14_b2 Self-Contained MTGPU LLVM-IR Kernels (MTT S5000 `mp_31`, 100% 0B Spill, 0 UB, 0 membar.gl).

Zero `scratch/` dependencies; offline CPU compiled via `build_train_engine.py` into 9 upgraded Stage-1 `.mubin`s
certified across Gate 1/2/3/4 (49/49 0B spill, 20k stress, full E2E DeepPot/FP64 VAL RMSE, A08 9/9 short-range
dimer repulsion, official `selftest_s5000.py` `"ok": true`, same-GPU +2.08% 3-task GEOMEAN over locked v7):
  1. `emit_tr_step_a08_n8_v14` (`89r, 0B, FL_SB`):
     `A08` (`K=2, N<=8, Eh<=272`) 1-launch/step with `SM 0` `pf1+pf2` (`bg_5`), single-thread `tid==0` `%bg_5` wait
     in `k2a` (12x fewer L2 atomics + zeros all 8 `rad_acc` stripes), dedicated `SM 55` `k7_hi` (waits `bg_3`,
     `p0_ted` stripped), `tr_k6_tc_h16_5cta_v13` (384t), and disjoint `SM 2..9 (m2+k6a)` / `SM 10..17 (k4+m4)`.
  2. `emit_tr_step_g06_n36_v14` (`92r, 0B, FL_HS`):
     `G06 N<=36` 1-launch/step with Zero-Global-Traffic SMEM Relocation (`reloc_anti_licm`, -1,642 global ops/atom)
     and `tr_k6_tc_h16_5cta_v13` (384t).
  3. `emit_tr_k6tc16_k57_v14` (`90r, 0B, 28.42 KB < 32 KB L1I, FL_HS`):
     `G06 N=64` spatial `G=56` tail upgraded to `tr_k6_tc_h16_5cta_v13` (384t).
  4. `emit_tr_m2_k4_m4_v14` (`71r-72r <= 79r, 0B, occ=2, 27,136 B SMEM`):
     Zero-Global-Traffic SMEM Relocation (`reloc_anti_licm`) for `tr_m2_k4_m4_{s1,s16}` and `tr_k2a12_m2_k4_m4_{s1,s16}`.
  5. `emit_tr_k57_v14_k3_split56` (`118r, 0B, FL_NL`):
     `K=3` exact 144-float `p0_pf` `(tid & 127) < 72` mask (skips 44% dead `rad_acc` stripes) + `-disable-machine-licm`.
"""
from __future__ import annotations

import re
from typing import Tuple

from mtgpu_ir import MTGPU_DATALAYOUT, MtgpuIR, f32_lit
from emit_train_part1 import (
    HEC_DG,
    HEC_DRBF,
    HEC_G,
    HEC_RBF,
    OFF_PF_W0,
    OFF_PF_W1,
    OFF_TE,
    PF_OFF_A,
    PF_OFF_B,
    PF_OFF_SC,
    PF_OFF_SH,
    PF_OFF_SW,
    PF_OFF_T0,
    PF_OFF_T1,
    emit_tr_k4_atom_force_v,
)
from emit_train_v5 import _extract_body_and_decls
from emit_train_v10 import _emit_tr_k5v_f4
from emit_train_v11 import _add_optsize, emit_tr_k2a_warp32_12p_v11, emit_tr_k57_v11_k3_split56
from emit_train_v12 import _build_k7_k2_v4_ir, _emit_tr_k5m_dual1024, emit_tr_m2_v12, emit_tr_m4_v12
from emit_train_v13 import emit_tr_k6_tc_h16_5cta_v13
from emit_train_v13_b2 import (
    DIRECT_STEP_ARGS,
    STEP_SMEM_BYTES,
    ZOP_SMEM_SLOT,
    _bar_full,
    _bar_sig,
    _bar_wait,
    _bind_sub,
)


# ==============================================================================
# Part 1: Zero-Global-Traffic SMEM Relocation (`reloc_anti_licm`)
# ==============================================================================

def _patch_m2_v12_smem_stash(m2_ir: str) -> str:
    """Keep `moments[40]`, `ro_cache[80]`, `fc[1,2,4,5,7,8]` (576f), and `dfc[0..69]` (`b0_prescaled`)
    in SMEM instead of writing 766 dead floats/atom to global memory."""
    out = m2_ir
    out, n_mom = re.subn(
        r"  %\S+ = getelementptr float, ptr addrspace\(1\) %moments, i64 %\S+\n"
        r"  store float %\S+, ptr addrspace\(1\) %\S+, align 4\n",
        "", out,
    )
    assert n_mom == 1, f"expected 1 %moments store, got {n_mom}"

    out, n_roc = re.subn(
        r"  %\S+ = icmp ult i32 %\S+, 80\n  br i1 %\S+, label %st_roc, label %pc_start\nst_roc:\n(?:  [^\n]+\n)+?  br label %pc_start\n",
        "  br label %pc_start\n", out, count=1,
    )
    assert n_roc == 1, f"expected 1 st_roc block, got {n_roc}"

    i_l0a = out.index("l0_a:\n")
    i_l0s = out.index("l0_s:\n", i_l0a)
    c_ch = re.search(r"add i32 5612, (%\S+)", out[i_l0a:i_l0s]).group(1)

    def _repl_fc_global_with_smem(ir_s: str, blk: str, slot_off: int, smem_dst: int, tag: str) -> str:
        ib = ir_s.index(f"{blk}:\n")
        ie = ir_s.index("  br label %", ib)
        seg = ir_s[ib:ie]
        pat = (
            rf"  (%\S+) = add (?:nuw nsw )?i64 {slot_off}, %\S+\n"
            r"  (%\S+) = add (?:nuw nsw )?i64 %\S+, \1\n"
            r"(  (%\S+) = getelementptr float, ptr addrspace\(1\) %fc, i64 \2\n"
            r"  store float (%\S+), ptr addrspace\(1\) \4, align 4\n)"
        )
        m = re.search(pat, seg)
        assert m, f"{blk}: fc slot_off={slot_off} store not found"
        val_v = m.group(5)
        repl = (
            f"  %smr_{tag}_i = add nuw nsw i32 {smem_dst}, {c_ch}\n"
            f"  %smr_{tag}_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %smr_{tag}_i\n"
            f"  store float {val_v}, ptr addrspace(3) %smr_{tag}_p, align 4\n"
        )
        return ir_s[:ib] + seg[:m.start(3)] + repl + seg[m.end(3):] + ir_s[ie:]

    out = _repl_fc_global_with_smem(out, "l0_a", 96,  6032, "ds0")
    out = _repl_fc_global_with_smem(out, "b1_a", 192, 6128, "dd0")
    out = _repl_fc_global_with_smem(out, "l1_a", 384, 6224, "ds1")
    out = _repl_fc_global_with_smem(out, "b2_a", 480, 6320, "dd1")
    out = _repl_fc_global_with_smem(out, "l2_a", 672, 6416, "ds2")
    out = _repl_fc_global_with_smem(out, "l2_a", 768, 6512, "dd2")

    i_b0 = out.index("b0_st:\n")
    i_pd = out.index("  br label %pd_s0\n", i_b0)
    seg_b0 = out[i_b0:i_pd]
    old_b0 = (
        "  %nm_p0 = getelementptr float, ptr addrspace(1) %dfc, i64 %nm_a0\n"
        "  store float %ps2_v, ptr addrspace(1) %nm_p0, align 4\n"
    )
    assert old_b0 in seg_b0, "b0_st %dfc store not found"
    new_b0 = (
        f"  %smr_b0_i = add nuw nsw i32 6692, {c_ch}\n"
        "  %smr_b0_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %smr_b0_i\n"
        "  store float %ps2_v, ptr addrspace(3) %smr_b0_p, align 4\n"
    )
    out = out[:i_b0] + seg_b0.replace(old_b0, new_b0, 1) + out[i_pd:]
    return out


def _patch_m4_v12_skip_preloads(m4_ir: str) -> str:
    """Skip `pc_fc` (576f), `pc_roc` (80f), `pc_ist` (180f incl. `b0_prescaled`), and `pc_wa` (40f)
    because all 876 floats stay resident in SMEM[5600..6639] & SMEM[6692..6761] across `k4`."""
    out, nsub = re.subn(
        r"pc_fc:\n(  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 %\S+\n  store float 0x0000000000000000, ptr addrspace\(3\) %\S+, align 4\n).*?pc_ge:",
        r"pc_fc:\n\1  br label %pa_s0\npc_ge:",
        m4_ir, count=1, flags=re.S,
    )
    assert nsub == 1, f"pc_fc patch failed in m4_v12: {nsub}"
    return out


def _emit_reloc_lines(tid_v: str, tag: str, need_768_guard: bool = False) -> list[str]:
    """Register-buffered SMEM relocation `[m2_v12] -> [m4_v12 5600..6639]` (768t, zero aliasing)."""
    hdr = ["  tail call void @llvm.musa.syncthreads.lm()"]
    if need_768_guard:
        hdr += [
            f"  %{tag}_ok768 = icmp ult i32 {tid_v}, 768",
            f"  br i1 %{tag}_ok768, label %{tag}_go, label %{tag}_idl",
            f"{tag}_idl:",
            "  tail call void @llvm.musa.syncthreads.lm()",
            "  tail call void @llvm.musa.syncthreads.lm()",
            f"  br label %{tag}_end",
            f"{tag}_go:",
        ]
    else:
        hdr += [f"  br label %{tag}_go", f"{tag}_go:"]
    return hdr + [
        f"  %{tag}_lt40  = icmp ult i32 {tid_v}, 40",
        f"  %{tag}_lt150 = icmp ult i32 {tid_v}, 150",
        f"  %{tag}_lt230 = icmp ult i32 {tid_v}, 230",
        f"  %{tag}_lt326 = icmp ult i32 {tid_v}, 326",
        f"  %{tag}_so1 = select i1 %{tag}_lt40, i32 5312, i32 5382",
        f"  %{tag}_so2 = select i1 %{tag}_lt230, i32 %{tag}_so1, i32 5670",
        f"  %{tag}_so3 = select i1 %{tag}_lt326, i32 %{tag}_so2, i32 5706",
        f"  %{tag}_srcA = add nuw nsw i32 %{tag}_so3, {tid_v}",
        f"  %{tag}_do1 = select i1 %{tag}_lt150, i32 5600, i32 5642",
        f"  %{tag}_do2 = select i1 %{tag}_lt230, i32 %{tag}_do1, i32 6314",
        f"  %{tag}_do3 = select i1 %{tag}_lt326, i32 %{tag}_do2, i32 5642",
        f"  %{tag}_dstA = add nuw nsw i32 %{tag}_do3, {tid_v}",
        f"  %{tag}_spA = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_srcA",
        f"  %{tag}_vA = load float, ptr addrspace(3) %{tag}_spA, align 4",
        f"  %{tag}_hasB = icmp ult i32 {tid_v}, 134",
        f"  br i1 %{tag}_hasB, label %{tag}_ldB, label %{tag}_mB",
        f"{tag}_ldB:",
        f"  %{tag}_srcB = add nuw nsw i32 6474, {tid_v}",
        f"  %{tag}_spB = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_srcB",
        f"  %{tag}_vB0 = load float, ptr addrspace(3) %{tag}_spB, align 4",
        f"  br label %{tag}_mB",
        f"{tag}_mB:",
        f"  %{tag}_vB = phi float [ %{tag}_vB0, %{tag}_ldB ], [ 0.000000e+00, %{tag}_go ]",
        "  tail call void @llvm.musa.syncthreads.lm()",
        f"  %{tag}_dpA = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_dstA",
        f"  store float %{tag}_vA, ptr addrspace(3) %{tag}_dpA, align 4",
        f"  br i1 %{tag}_hasB, label %{tag}_stB, label %{tag}_dn",
        f"{tag}_stB:",
        f"  %{tag}_dstB = add nuw nsw i32 6410, {tid_v}",
        f"  %{tag}_dpB = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_dstB",
        f"  store float %{tag}_vB, ptr addrspace(3) %{tag}_dpB, align 4",
        f"  br label %{tag}_dn",
        f"{tag}_dn:",
        "  tail call void @llvm.musa.syncthreads.lm()",
        f"  br label %{tag}_end",
        f"{tag}_end:",
    ]


def emit_tr_m2_k4_m4_v14(fn_name: str, with_k2a: bool, n_ro_str: int) -> Tuple[str, int, int]:
    """`occ=2` (`bx=768`, `71r-72r <= 79r`, `0B` spill, `27,136 B <= 32 KB` SMEM) zero-global-traffic
    `[k2a12 ->] m2_v12 -> bar1_sig -> SMEM reloc -> bar1_wait -> k4 -> bar2 -> m4_v12` (56 args)."""
    m2_ir, _, _ = emit_tr_m2_v12("t_m2")
    m2_ir = _patch_m2_v12_smem_stash(m2_ir)
    k4_ir, _, _ = emit_tr_k4_atom_force_v("t_k4", 384, with_scalars=False)
    m4_ir, _, _ = emit_tr_m4_v12("t_m4", n_ro_str)
    m4_ir = _patch_m4_v12_skip_preloads(m4_ir)
    k4_ir = re.sub(r"%pf\b", "%pf_w", re.sub(r"%v_out\b", "%v", k4_ir))

    d_m2, b_m2 = _extract_body_and_decls(m2_ir, "t_m2", "pm2", "%bid")
    d_k4, b_k4 = _extract_body_and_decls(k4_ir, "t_k4", "pk4", "%bid")
    d_m4, b_m4 = _extract_body_and_decls(m4_ir, "t_m4", "pm4", "%bid")

    decls = d_m2 | d_k4 | d_m4
    b_k2a_g = []
    if with_k2a:
        k2a_ir, _, _ = emit_tr_k2a_warp32_12p_v11("t_k2a")
        d_k2a, b_k2a = _extract_body_and_decls(k2a_ir, "t_k2a", "p2a", "%bid")
        decls |= d_k2a
        b_k2a_g = _bind_sub(b_k2a, "p2a", "%tid_2a", {}, {}, guard_nt=384, full_nt=768)

    zop_slot = 6768
    sm_bytes = 6784 * 4  # 27,136 B <= 32,768 B (occ=2!)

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
        "init_z:", "  store i32 0, ptr addrspace(3) %zop_p, align 4", "  br label %init_s",
        "init_s:", "  tail call void @llvm.musa.syncthreads.lm()",
        *[f"  %bc{s} = getelementptr i32, ptr addrspace(1) %bar_cnt, i64 {s}" for s in range(3)],
        *[f"  %bg{s} = getelementptr i32, ptr addrspace(1) %bar_gen, i64 {s}" for s in range(3)],
        "  %nm1 = add nsw i32 %N, -1",
    ]
    if with_k2a:
        lines += [
            "  %do2a = icmp slt i32 %bid, %nb_k2a",
            "  br i1 %do2a, label %s2a_go, label %s2a_wait",
            "s2a_go:",
            "  %z2a = load volatile i32, ptr addrspace(3) %zop_p, align 4",
            "  %tid_2a = or i32 %tid_raw, %z2a",
            "  br label %p2a_entry", *b_k2a_g,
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
        "  br label %pm2_entry", *b_m2_g,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %b1_t0 = icmp eq i32 %tid_raw, 0",
        "  br i1 %b1_t0, label %b1_sig, label %b1_rel",
        "b1_sig:",
        "  %b1_o = atomicrmw add ptr addrspace(1) %bc1, i32 1 monotonic, align 4",
        "  %b1_l = icmp eq i32 %b1_o, %nm1",
        "  br i1 %b1_l, label %b1_p, label %b1_rel",
        "b1_p:",
        "  %b1_z = atomicrmw xchg ptr addrspace(1) %bc1, i32 0 monotonic, align 4",
        "  %b1_g = atomicrmw xchg ptr addrspace(1) %bg1, i32 %gen_want monotonic, align 4",
        "  br label %b1_rel",
        "b1_rel:",
        "  %zrl = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_rl = or i32 %tid_raw, %zrl",
        *_emit_reloc_lines("%tid_rl", "rl", need_768_guard=False),
        *_bar_wait("b1w", "%tid_raw", "%bg1", "%gen_want"),
        "  %zk4 = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_k4 = or i32 %tid_raw, %zk4",
        "  br label %pk4_entry", *b_k4_g,
        *_bar_full("b2", "%tid_raw", "%bc2", "%bg2", "%nm1", "%gen_want"),
        "  %zm4 = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_m4 = or i32 %tid_raw, %zm4",
        "  br label %pm4_entry", *b_m4_g,
        "  br label %done",
        "done:", "  ret void", "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 768}}', "",
    ]
    return "\n".join(lines) + "\n", 768, sm_bytes


# ==============================================================================
# Part 2: `A08` Disjoint `sm0pf` + `tid==0` Wait + Dedicated `SM 55` `k7_hi` + `k6_5cta_v13`
# ==============================================================================

def _strip_k7_pf(k7_ir: str) -> str:
    assert "s3_sync:\n  tail call void @llvm.musa.syncthreads.lm()\n" in k7_ir
    out = k7_ir.replace("label %s3_sync", "label %done")
    i_s3 = out.index("s3_sync:\n")
    i_dn = out.index("done:\n", i_s3)
    return out[:i_s3] + out[i_dn:]


def _strip_k7_p0_zero(k7_ir: str) -> str:
    i_p0 = k7_ir.index("p0_pf:\n")
    i_s1 = k7_ir.index("s1_sync:\n", i_p0)
    seg = k7_ir[i_p0:i_s1]
    seg2, n = re.subn(r"  store <4 x float> %\S+, ptr addrspace\(1\) %\S+, align 16\n", "", seg)
    assert n >= 1
    return k7_ir[:i_p0] + seg2 + k7_ir[i_s1:]


def _make_k7_w0_half(k7_ir: str, is_hi: bool, drop_w1: bool, drop_te: bool) -> str:
    out = k7_ir
    tid_v = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", out).group(1)
    om1 = re.search(r"  (%\S+) = fsub float 0x3FF0000000000000, %b1", out).group(1)
    om2 = re.search(r"  (%\S+) = fsub float 0x3FF0000000000000, %b2", out).group(1)
    lrb = re.search(r"  (%\S+) = fmul float %lr, %inv_bc1", out).group(1)
    if drop_w1:
        out = out.replace("label %bh_c, label %w1_c", "label %bh_c, label %bh_sync", 1)
        i_w1 = out.index("w1_c:\n")
        i_bs = out.index("bh_sync:\n", i_w1)
        out = out[:i_w1] + out[i_bs:]
    i_w0 = out.index("w0_go:\n")
    i_te = out.index("p3_te:\n", i_w0)
    sub = MtgpuIR("w0_1f")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("w0_1f", [], maxntidx=1024)
    sub._id = 550000 if is_hi else 540000
    g32 = sub.ilshr(tid_v, "5")
    r_loc = sub.ilshr(sub.imul(g32, "171"), "9")
    c0 = sub.isub(tid_v, sub.imul(r_loc, "96"))
    els = (0, 1, 0, 1) if is_hi else (0, 0, 1, 1)
    iv_e0 = sub.ld_s(sub.iadd("2560", r_loc))
    iv_e1 = sub.ld_s(sub.iadd("2568", r_loc))
    acc = f32_lit(0.0)
    for p_i in range(4):
        iv = iv_e1 if els[p_i] == 1 else iv_e0
        bh_v = sub.ld_s(sub.iadd(str(256 + p_i * 96), c0))
        acc = sub.fmul(iv, bh_v) if p_i == 0 else sub.fma(iv, bh_v, acc)
    w_off = sub.iadd("768", tid_v) if is_hi else tid_v
    idx64 = sub.iadd(str(OFF_PF_W0), sub.zext64(w_off), "i64")
    old_th = sub.ld_s(sub.iadd(str(3424 + (768 if is_hi else 0)), tid_v))
    old_m  = sub.ld_s(sub.iadd(str(8064 + (768 if is_hi else 0)), tid_v))
    old_v  = sub.ld_s(sub.iadd(str(9600 + (768 if is_hi else 0)), tid_v))
    m_n = sub.fma(om1, acc, sub.fmul("%b1", old_m))
    v_n = sub.fma(om2, sub.fmul(acc, acc), sub.fmul("%b2", old_v))
    sub.st_g("%adam_m", idx64, m_n)
    sub.st_g("%adam_v", idx64, v_n)
    th_n = sub.fsub(old_th, sub.fmul(sub.fmul(lrb, m_n), sub.frcp(sub.fadd(sub.fsqrt(sub.fmul(v_n, "%inv_bc2")), "%eps"))))
    sub.st_g("%theta", idx64, th_n)
    sub.emit("  br label %done")
    sub.end_kernel()
    w0_snip = "w0_go:\n" + sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    out = out[:i_w0] + w0_snip + out[i_te:]
    if drop_te:
        out = out.replace("label %w0_go, label %p3_te", "label %w0_go, label %done", 1)
        i_te2 = out.index("p3_te:\n")
        i_dn = out.index("done:\n", i_te2)
        out = out[:i_te2] + out[i_dn:]
    return out


def _build_k7_2sm_pair() -> Tuple[str, str]:
    k7_ir, _ = _build_k7_k2_v4_ir(unroll_te=True)
    k7_nz = _strip_k7_p0_zero(_strip_k7_pf(k7_ir))
    k7_lo = _make_k7_w0_half(k7_nz, is_hi=False, drop_w1=True, drop_te=False)
    k7_hi = _make_k7_w0_half(k7_nz, is_hi=True, drop_w1=False, drop_te=True)
    k7_hi = re.sub(
        r"  %\S+ = icmp eq i32 %\S+, 0\n  br i1 %\S+, label %b0_start, label %b1_go\nb1_go:\n.*?b0_start:\n",
        "  br label %b0_start\nb0_start:\n", k7_hi, count=1, flags=re.S,
    )
    # Strip redundant `p0_ted` from `k7_hi` (prevents `ro_acc[40..71]` race with `k7_lo`)
    i_tc = k7_hi.index("p0_tedc:\n")
    i_pfp = k7_hi.index("p0_pf_pre:\n", i_tc)
    k7_hi = k7_hi[:i_tc] + "p0_tedc:\n  br label %b0_bar\n" + k7_hi[i_pfp:]
    return k7_lo, k7_hi


def _emit_pfk2_1sm(fn_name: str = "t_pfz", maxntidx: int = 1024) -> str:
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) %theta", "ptr addrspace(1) %pf", "ptr addrspace(1) %rad_acc",
        "ptr addrspace(1) %bg_pf", "i32 %gen_val",
    ], maxntidx=maxntidx)
    tid = ir.tid_x()
    zero = f32_lit(0.0)

    def st_s4(base_i: str, v4: list[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = ir.tmp("sp4")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def ld_s4_v(base_i: str) -> str:
        sp = ir.tmp("lsp4")
        vv = ir.tmp("lsv4")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  {vv} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
        return vv

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '384')}, label %p0_w0, label %p0_c1\np0_w0:")
    o4 = ir.ishl(tid, "2")
    st_s4(o4, ir.ld_g4("%theta", ir.iadd(str(OFF_PF_W0), ir.zext64(o4), "i64")))
    ir.emit("  br label %p0_s\np0_c1:")
    tw1 = ir.isub(tid, "384")
    ir.emit(f"  br i1 {ir.icmp('ult', tw1, '192')}, label %p0_w1, label %p0_c2\np0_w1:")
    w1v = ir.ld_g4("%theta", ir.iadd(str(OFF_PF_W1), ir.zext64(ir.ishl(tw1, "2")), "i64"))
    wr = ir.ilshr(tw1, "2")
    wc0 = ir.ishl(ir.iand(tw1, "3"), "2")
    for k in range(4):
        cc = wc0 if k == 0 else ir.iadd(wc0, str(k))
        ir.st_s(ir.iadd("1536", ir.iadd(ir.imul(cc, "48"), wr)), w1v[k])
    ir.emit("  br label %p0_s\np0_c2:")
    tte = ir.isub(tid, "576")
    ir.emit(f"  br i1 {ir.icmp('ult', tte, '16')}, label %p0_te, label %p0_s\np0_te:")
    ir.st_s(ir.iadd("2304", tte), ir.ld_g("%theta", ir.iadd(str(OFF_TE), ir.zext64(tte), "i64")))
    ir.emit("  br label %p0_s\np0_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '192')}, label %pf1_go, label %pf1_s\npf1_go:")
    pp1 = ir.ilshr(ir.imul(ir.ilshr(tid, "4"), "43691"), "17")
    cc1 = ir.isub(tid, ir.imul(pp1, "48"))
    ei1 = ir.ilshr(pp1, "1")
    ej1 = ir.iand(pp1, "1")
    te_i = ir.iadd("2304", ir.ishl(ei1, "3"))
    te_j = ir.iadd("2304", ir.ishl(ej1, "3"))
    ra, rb = zero, zero
    for k in range(8):
        tik = ir.ld_s(te_i if k == 0 else ir.iadd(te_i, str(k)))
        tjk = ir.ld_s(te_j if k == 0 else ir.iadd(te_j, str(k)))
        ra = ir.fma(tjk, ir.ld_s(ir.iadd(str(768 + k * 96), cc1)), ir.fma(tik, ir.ld_s(ir.iadd(str(k * 96), cc1)), ra))
        rb = ir.fma(tjk, ir.ld_s(ir.iadd(str(768 + k * 96 + 48), cc1)), ir.fma(tik, ir.ld_s(ir.iadd(str(k * 96 + 48), cc1)), rb))
    sa1, _, _ = ir.silu_d_dd(ra)
    sw1 = ir.fmul(sa1, rb)
    ir.st_s(ir.iadd("2320", tid), sw1)
    t64 = ir.zext64(tid)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_A), t64, "i64"), ra)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_B), t64, "i64"), rb)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_SW), t64, "i64"), sw1)
    ir.emit("  br label %pf1_s\npf1_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %pf2_go, label %pf2_s\npf2_go:")
    po2 = ir.ilshr(tid, "2")
    ks2 = ir.iand(tid, "3")
    fp2 = ir.ilshr(po2, "4")
    fo2 = ir.iand(po2, "15")
    k0 = ir.imul(ks2, "12")
    s_off = ir.iadd(ir.iadd("2320", ir.imul(fp2, "48")), k0)
    w_off = ir.iadd(ir.iadd("1536", ir.imul(fo2, "48")), k0)
    acc = "zeroinitializer"
    for o4_i in (0, 4, 8):
        a4 = ld_s4_v(s_off if o4_i == 0 else ir.iadd(s_off, str(o4_i)))
        b4 = ld_s4_v(w_off if o4_i == 0 else ir.iadd(w_off, str(o4_i)))
        nt = ir.tmp("b4")
        ir.emit(f"  {nt} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {a4}, <4 x float> {b4}, <4 x float> {acc})")
        acc = nt
    es = []
    for k in range(4):
        e = ir.tmp("e")
        ir.emit(f"  {e} = extractelement <4 x float> {acc}, i32 {k}")
        es.append(e)
    tot_l = ir.shfl_sum4(ir.fadd(ir.fadd(es[0], es[1]), ir.fadd(es[2], es[3])))
    ir.emit(f"  br i1 {ir.icmp('eq', ks2, '0')}, label %pf2_st, label %pf2_s\npf2_st:")
    tv_n = ir.tanh_ieee(ir.fmul(tot_l, f32_lit(0.1)))
    fp2_8 = ir.ishl(fp2, "3")
    ir.emit(f"  br i1 {ir.icmp('ult', fo2, '8')}, label %pf2_sc, label %pf2_sh\npf2_sc:")
    idx_sc = ir.zext64(ir.iadd(fp2_8, fo2))
    ir.st_g("%pf", ir.iadd(str(PF_OFF_T0), idx_sc, "i64"), tv_n)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_SC), idx_sc, "i64"), ir.fadd(f32_lit(1.0), tv_n))
    ir.emit("  br label %pf2_s\npf2_sh:")
    ch2 = ir.isub(fo2, "8")
    fci2 = ir.ilshr(fp2, "1")
    fcj2 = ir.iand(fp2, "1")
    te_i2 = ir.ld_s(ir.iadd("2304", ir.iadd(ir.ishl(fci2, "3"), ch2)))
    te_j2 = ir.ld_s(ir.iadd("2304", ir.iadd(ir.ishl(fcj2, "3"), ch2)))
    idx_sh = ir.zext64(ir.iadd(fp2_8, ch2))
    ir.st_g("%pf", ir.iadd(str(PF_OFF_T1), idx_sh, "i64"), tv_n)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_SH), idx_sh, "i64"), ir.fadd(ir.fadd(te_i2, te_j2), tv_n))
    ir.emit("  br label %pf2_s\npf2_s:")
    ir.syncthreads()
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %pf_sig, label %pf_dn\npf_sig:")
    ir.emit("  %pf_gs = atomicrmw xchg ptr addrspace(1) %bg_pf, i32 %gen_val monotonic, align 4")
    ir.emit("  br label %pf_dn\npf_dn:")
    ir.end_kernel()
    return ir.finish()


def _emit_k2a_waitpf_t0(fn_name: str = "t_k2a") -> Tuple[str, int, int]:
    """`k2a_warp32_12p` with single-thread (`tid == 0`) `%bg_pf` spin + uniform `syncthreads()` before `s3_wb`,
    plus `bid == 0` zeroing all 8 stripes of `rad_acc[976..1007, 1104..1135]` before `m2/k4/m4/k6`."""
    bx = 384
    smem_bytes = 976 * 4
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
        "ptr addrspace(1) writeonly %hec_h",
        "ptr addrspace(1) %rad_acc", "ptr addrspace(1) %bg_pf", "i32 %E_half", "i32 %gen_val",
    ], maxntidx=bx)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero = f32_lit(0.0)
    hl = ir.ilshr(tid, "5")
    lane = ir.iand(tid, "31")
    ch = ir.sel(ir.icmp("ult", lane, "24"), lane, "0", "i32")
    ch64 = ir.zext64(ch)

    def _st_s4(base_i, v4):
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = ir.tmp("sp4")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def st_gh8(idx64, vals6):
        vf = "undef"
        for k in range(8):
            nt = ir.tmp("v8f")
            ir.emit(f"  {nt} = insertelement <8 x float> {vf}, float {vals6[k] if k < 6 else zero}, i32 {k}")
            vf = nt
        vh = ir.tmp("v8h")
        p = ir.tmp("hp8")
        ir.emit(f"  {vh} = fptrunc <8 x float> {vf} to <8 x half>\n  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}\n  store <8 x half> {vh}, ptr addrspace(1) {p}, align 16")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '244')}, label %lt_th, label %lt_rz_c\nlt_th:")
    t4_0 = ir.ishl(tid, "2")
    _st_s4(t4_0, ir.ld_g4("%theta", ir.zext64(t4_0)))
    ir.emit("  br label %lt_s\nlt_rz_c:")
    rz_t = ir.isub(tid, "256")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('eq', bid, '0'), ir.icmp('ult', rz_t, '64'), 'i1')}, label %lt_rz, label %lt_s\nlt_rz:")
    rz_st = ir.ilshr(rz_t, "3")
    rz_g4 = ir.ishl(ir.iand(rz_t, "7"), "2")
    rz_so = ir.imul(ir.zext64(rz_st), "1232", "i64")
    rz_g464 = ir.zext64(rz_g4)
    rz_p0 = ir.tmp("rzp0")
    rz_p1 = ir.tmp("rzp1")
    ir.emit(f"  {rz_p0} = getelementptr float, ptr addrspace(1) %rad_acc, i64 {ir.iadd(ir.iadd(rz_so, '976', 'i64'), rz_g464, 'i64')}\n  store <4 x float> zeroinitializer, ptr addrspace(1) {rz_p0}, align 16")
    ir.emit(f"  {rz_p1} = getelementptr float, ptr addrspace(1) %rad_acc, i64 {ir.iadd(ir.iadd(rz_so, '1104', 'i64'), rz_g464, 'i64')}\n  store <4 x float> zeroinitializer, ptr addrspace(1) {rz_p1}, align 16")
    ir.emit("  br label %lt_s\nlt_s:")
    ir.syncthreads()

    h = ir.iadd(ir.imul(bid, "12"), hl)
    h_ok = ir.icmp("slt", h, "%E_half")
    ir.emit(f"  br i1 {h_ok}, label %w_go, label %pf_wchk\nw_go:")
    h64 = ir.sext64(h)
    hec_row = ir.imul(h64, "48", "i64")
    hech_row = ir.imul(h64, "192", "i64")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '16')}, label %s1, label %s1_m\ns1:")
    rv = ir.ld_g("%he_r", h64)
    fk = ir.ld_s(lane)
    rf = ir.fmul(rv, fk)
    sf, cf = ir.sincos_ieee(rf)
    is_z = ir.fcmp("oeq", rf, zero)
    srf = ir.sel(is_z, f32_lit(1.0), rf)
    isrf = ir.frcp(srf)
    rb_c = ir.fmul(fk, ir.sel(is_z, f32_lit(1.0), ir.fmul(sf, isrf)))
    drb_c = ir.fmul(ir.fmul(fk, fk), ir.sel(is_z, zero, ir.fmul(ir.fsub(ir.fmul(rf, cf), sf), ir.fmul(isrf, isrf))))
    ir.st_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_RBF), ir.zext64(lane), "i64"), "i64"), rb_c)
    ir.st_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DRBF), ir.zext64(lane), "i64"), "i64"), drb_c)
    ir.emit("  br label %s1_m\ns1_m:")
    rb_v = ir.tmp("rbv")
    drb_v = ir.tmp("drbv")
    ir.emit(f"  {rb_v} = phi float [ {rb_c}, %s1 ], [ {zero}, %w_go ]\n  {drb_v} = phi float [ {drb_c}, %s1 ], [ {zero}, %w_go ]")

    ra, rb_a, rda, rdb = zero, zero, zero, zero
    for k in range(16):
        rbk = ir.shfl_idx_f32(rb_v, str(k))
        drbk = ir.shfl_idx_f32(drb_v, str(k))
        wb_row = ir.iadd(str(16 + k * 48), ch)
        wa = ir.ld_s(wb_row)
        wbv = ir.ld_s(ir.iadd(wb_row, "24"))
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

    g3 = ir.ilshr(ch, "3")
    o3 = ir.iand(ch, "7")
    c0 = ir.ishl(g3, "3")
    gv0, dgv0 = zero, zero
    for u in range(8):
        ck = c0 if u == 0 else ir.iadd(c0, str(u))
        swv = ir.shfl_idx_f32(sw, ck)
        dswv = ir.shfl_idx_f32(dsw, ck)
        wo = ir.ld_s(ir.iadd("784", ir.iadd(ir.ishl(ck, "3"), o3)))
        gv0 = ir.fma(swv, wo, gv0)
        dgv0 = ir.fma(dswv, wo, dgv0)
    gv1 = ir.shfl_idx_f32(gv0, ir.iadd(o3, "8"))
    gv2 = ir.shfl_idx_f32(gv0, ir.iadd(o3, "16"))
    dgv1 = ir.shfl_idx_f32(dgv0, ir.iadd(o3, "8"))
    dgv2 = ir.shfl_idx_f32(dgv0, ir.iadd(o3, "16"))
    gv_c = ir.fadd(ir.fadd(gv0, gv1), gv2)
    dgv_c = ir.fadd(ir.fadd(dgv0, dgv1), dgv2)
    ir.emit("  br label %pf_wchk\npf_wchk:")
    gv = ir.tmp("gvp")
    dgv = ir.tmp("dgvp")
    ir.emit(f"  {gv} = phi float [ {gv_c}, %s3_go ], [ {zero}, %lt_s ]")
    ir.emit(f"  {dgv} = phi float [ {dgv_c}, %s3_go ], [ {zero}, %lt_s ]")
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %pf_sp, label %pf_ws\npf_sp:")
    ir.emit("  %pf_gv = atomicrmw add ptr addrspace(1) %bg_pf, i32 0 monotonic, align 4")
    ir.emit("  %pf_ok = icmp sge i32 %pf_gv, %gen_val")
    ir.emit("  br i1 %pf_ok, label %pf_ws, label %pf_sp\npf_ws:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.iand(h_ok, ir.icmp('ult', lane, '8'), 'i1')}, label %s3_wb, label %done\ns3_wb:")
    h64_2 = ir.sext64(h)
    hec_r2 = ir.imul(h64_2, "48", "i64")
    ir.st_g("%hec", ir.iadd(hec_r2, ch64, "i64"), gv)
    ir.st_g("%hec", ir.iadd(hec_r2, ir.iadd(str(HEC_DG), ch64, "i64"), "i64"), dgv)
    chiv = ir.ld_g("%he_chi", h64_2)
    dchiv = ir.ld_g("%he_dchi", h64_2)
    e0_row = ir.ishl(ir.sext64(ir.ld_g("%he_e0", h64_2, "i32", 4)), "4", "i64")
    p0_8 = ir.ishl(ir.ld_g("%he_p0", h64_2, "i32", 4), "3")
    o_sc0 = ir.iadd(p0_8, ch)
    sc0 = ir.ld_g("%pf", ir.zext64(o_sc0))
    sh0 = ir.ld_g("%pf", ir.zext64(ir.iadd(o_sc0, "128")))
    raw0 = ir.fma(gv, sc0, sh0)
    ir.st_g("%ephi", ir.iadd(e0_row, ch64, "i64"), ir.fmul(raw0, chiv))
    ir.st_g("%ephi", ir.iadd(e0_row, ir.iadd("8", ch64, "i64"), "i64"), ir.fma(ir.fmul(dgv, sc0), chiv, ir.fmul(raw0, dchiv)))
    e1_i = ir.ld_g("%he_e1", h64_2, "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('sge', e1_i, '0')}, label %s3_e1, label %done\ns3_e1:")
    e1_row = ir.ishl(ir.sext64(e1_i), "4", "i64")
    p1_8 = ir.ishl(ir.ld_g("%he_p1", h64_2, "i32", 4), "3")
    o_sc1 = ir.iadd(p1_8, ch)
    sc1 = ir.ld_g("%pf", ir.zext64(o_sc1))
    sh1 = ir.ld_g("%pf", ir.zext64(ir.iadd(o_sc1, "128")))
    raw1 = ir.fma(gv, sc1, sh1)
    ir.st_g("%ephi", ir.iadd(e1_row, ch64, "i64"), ir.fmul(raw1, chiv))
    ir.st_g("%ephi", ir.iadd(e1_row, ir.iadd("8", ch64, "i64"), "i64"), ir.fma(ir.fmul(dgv, sc1), chiv, ir.fmul(raw1, dchiv)))
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return _add_optsize(ir.finish()), bx, smem_bytes


def emit_tr_step_a08_n8_v14(fn_name: str = "tr_step_a08_n8_v13") -> Tuple[str, int, int]:
    """`A08` (`K=2, N<=8, Eh<=272`) 1-launch/step megakernel (`89r, 0B spill, 68 args`):
    SM 0 `pfz + k7_lo` | SM 1 `k7_b1` | SM 2..9 `m2 + k6a` | SM 10..17 `k4 + m4` |
    SM 18..43 `k2a_t0 + k5m` | SM 44..45 `k5v` | SM 46..54 `k6b` | SM 55 dedicated `k7_hi` (`bg_3` wait)."""
    pfz_ir = _emit_pfk2_1sm("t_pfz", 1024)
    k2a_ir, _, _ = _emit_k2a_waitpf_t0("t_k2a")
    m2_ir,  _, _ = emit_tr_m2_v12("t_m2")
    k4_ir,  _, _ = emit_tr_k4_atom_force_v("t_k4", 384, with_scalars=False)
    m4_ir,  _, _ = emit_tr_m4_v12("t_m4", 1)
    k6_ir, k6_bx, _ = emit_tr_k6_tc_h16_5cta_v13("t_k6")
    k5m_ir, _, _ = _emit_tr_k5m_dual1024("t_k5m")
    k5v_ir       = _emit_tr_k5v_f4("t_k5v")
    k7_lo, k7_hi = _build_k7_2sm_pair()
    k4_ir = re.sub(r"%pf\b", "%pf_w_k4", re.sub(r"%v_out\b", "%v", k4_ir))

    d_pfz, b_pfz = _extract_body_and_decls(pfz_ir, "t_pfz", "rpfz", "%bid")
    d_k2a, b_k2a = _extract_body_and_decls(k2a_ir, "t_k2a", "r2a",  "%k5m_bid")
    d_m2,  b_m2  = _extract_body_and_decls(m2_ir,  "t_m2",  "rm2",  "%m2_bid")
    d_k4,  b_k4  = _extract_body_and_decls(k4_ir,  "t_k4",  "rk4",  "%m4_bid")
    d_m4,  b_m4  = _extract_body_and_decls(m4_ir,  "t_m4",  "rm4",  "%m4_bid")
    d_k6,  b_k6a = _extract_body_and_decls(k6_ir,  "t_k6",  "rk6a", "%m2_bid")
    _,     b_k6b = _extract_body_and_decls(k6_ir,  "t_k6",  "rk6b", "%rk6b_bid")
    d_k5m, b_k5m = _extract_body_and_decls(k5m_ir, "t_k5m", "r5m",  "%k5m_bid")
    d_k5v, b_k5v = _extract_body_and_decls(k5v_ir, "t_k5v", "r5v",  "%k5v_bid")
    d_k7l, b_k7l = _extract_body_and_decls(k7_lo,  "tr_k7_tmp", "rk7",  "%bid")
    d_k7h, b_k7h = _extract_body_and_decls(k7_hi,  "tr_k7_tmp", "rk7h", "%bid")

    all_decls = sorted(((d_pfz | d_k2a | d_m2 | d_k4 | d_m4 | d_k6 | d_k5m | d_k5v | d_k7l | d_k7h)
                        - {"declare void @llvm.musa.membar.gl() #2"}) | {
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })
    k7_v = {"%K": "2", "%n_stripes": "1", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg",
            "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg", "%gen_want": "%gen_val"}
    b_pfz_b = _bind_sub(b_pfz, "rpfz", "%rpfz_tid", {"%bg_pf": "%bg_5"}, {"%gen_val": "%gen_val"}, 1024)
    b_k7l_b = _bind_sub(b_k7l, "rk7",  "%rk7_tid",  {"%bar_gen": "%bg_4"}, k7_v, 1024)
    b_k7h_b = _bind_sub(b_k7h, "rk7h", "%rk7h_tid", {"%bar_gen": "%bg_4"}, k7_v, 1024)
    b_m2_b  = _bind_sub(b_m2,  "rm2",  "%rm2_tid",  {}, {}, 768)
    b_k6a_b = _bind_sub(b_k6a, "rk6a", "%rk6a_tid", {}, {"%P": "4", "%n_stripes": "1"}, k6_bx)
    b_k6b_b = _bind_sub(b_k6b, "rk6b", "%rk6b_tid", {}, {"%P": "4", "%n_stripes": "1"}, k6_bx)
    b_k4_b  = _bind_sub(b_k4,  "rk4",  "%rk4_tid",  {}, {"%B": "1", "%N_frame": "%N", "%pe": "%pe_arg", "%pf_w_k4": "%pf_arg"}, 384)
    b_m4_b  = _bind_sub(b_m4,  "rm4",  "%rm4_tid",  {}, {"%N_frame": "%N", "%pe": "%pe_arg"}, 768)
    b_k2a_b = _bind_sub(b_k2a, "r2a",  "%r2a_tid",  {"%bg_pf": "%bg_5"}, {"%gen_val": "%gen_val"}, 384)
    b_k5m_b = _bind_sub(b_k5m, "r5m",  "%r5m_tid",  {}, {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)
    b_k5v_b = _bind_sub(b_k5v, "r5v",  "%r5v_tid",  {}, {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)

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
        "init_zop:", "  store i32 0, ptr addrspace(3) %zop_p, align 4", "  br label %init_sync",
        "init_sync:", "  tail call void @llvm.musa.syncthreads.lm()",
        *[f"  %bc_{s} = getelementptr i32, ptr addrspace(1) %bar_cnt, i32 {s}" for s in range(6)],
        *[f"  %bg_{s} = getelementptr i32, ptr addrspace(1) %bar_gen, i32 {s}" for s in range(6)],
        "  %nm1 = add nsw i32 %N, -1",
        "  %is_rk7 = icmp ult i32 %bid, 2", "  br i1 %is_rk7, label %rk7_go, label %disp_m2",
        "disp_m2:", "  %is_rm2 = icmp ult i32 %bid, 10", "  br i1 %is_rm2, label %rm2_go, label %disp_m4",
        "disp_m4:", "  %is_rm4 = icmp ult i32 %bid, 18", "  br i1 %is_rm4, label %rm4_go, label %disp_2a",
        "disp_2a:", "  %is_r2a = icmp ult i32 %bid, 44", "  br i1 %is_r2a, label %r2a_go, label %disp_5v",
        "disp_5v:", "  %is_r5v = icmp ult i32 %bid, 46", "  br i1 %is_r5v, label %r5v_go, label %disp_hi",
        "disp_hi:", "  %is_55 = icmp eq i32 %bid, 55", "  br i1 %is_55, label %rk7h_go, label %rk6b_go",

        "rk7_go:",
        "  %is_b0p = icmp eq i32 %bid, 0", "  br i1 %is_b0p, label %rpfz_go, label %rk7_w",
        "rpfz_go:",
        "  %rpfz_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rpfz_tid = or i32 %tid_raw, %rpfz_z",
        "  br label %rpfz_entry", *b_pfz_b, "  br label %rk7_w",
        "rk7_w:",
        *_bar_wait("rk7_wm4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %rk7_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rk7_tid = or i32 %tid_raw, %rk7_z",
        "  br label %rk7_entry", *b_k7l_b, "  br label %all_done",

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
        "  br label %r5m_entry", *b_k5m_b, "  br label %all_done",

        "r5v_go:",
        "  %k5v_bid = sub nsw i32 %bid, 44",
        *_bar_wait("r5v_w4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %r5v_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %r5v_tid = or i32 %tid_raw, %r5v_z",
        "  br label %r5v_entry", *b_k5v_b, "  br label %all_done",

        "rk7h_go:",
        *_bar_wait("rk7h_w", "%tid_raw", "%bg_3", "%gen_val"),
        "  %rk7h_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rk7h_tid = or i32 %tid_raw, %rk7h_z",
        "  br label %rk7h_entry", *b_k7h_b, "  br label %all_done",

        "all_done:", "  ret void", "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    return "\n".join(lines) + "\n", 1024, STEP_SMEM_BYTES


# ==============================================================================
# Part 3: `G06` Zero-Global-Traffic `reloc_anti_licm` + `k6_5cta_v13`
# ==============================================================================

def emit_tr_step_g06_n36_v14(fn_name: str = "tr_step_g06_n36_v13") -> Tuple[str, int, int]:
    """`G06 N<=36` 1-launch/step (`92r, 0B spill, 68 args`): `reloc_anti_licm` + `tr_k6_tc_h16_5cta_v13` (384t)."""
    k2a_ir, _, _ = emit_tr_k2a_warp32_12p_v11("t_k2a")
    m2_ir,  _, _ = emit_tr_m2_v12("t_m2")
    m2_ir = _patch_m2_v12_smem_stash(m2_ir)
    k4_ir,  _, _ = emit_tr_k4_atom_force_v("t_k4", 384, with_scalars=False)
    m4_ir,  _, _ = emit_tr_m4_v12("t_m4", 1)
    m4_ir = _patch_m4_v12_skip_preloads(m4_ir)
    k6_ir, k6_bx, _ = emit_tr_k6_tc_h16_5cta_v13("t_k6")
    k5m_ir, _, _ = _emit_tr_k5m_dual1024("t_k5m")
    k5v_ir       = _emit_tr_k5v_f4("t_k5v")
    k7_ir, _     = _build_k7_k2_v4_ir(unroll_te=True)
    k4_ir = re.sub(r"%pf\b", "%pf_w_k4", re.sub(r"%v_out\b", "%v", k4_ir))

    d_k2a, b_k2a = _extract_body_and_decls(k2a_ir, "t_k2a", "g2a",  "%g2a_tile")
    d_m2,  b_m2  = _extract_body_and_decls(m2_ir,  "t_m2",  "gm2",  "%bid")
    d_k4,  b_k4  = _extract_body_and_decls(k4_ir,  "t_k4",  "gk4",  "%bid")
    d_m4,  b_m4  = _extract_body_and_decls(m4_ir,  "t_m4",  "gm4",  "%bid")
    d_k6,  b_k6  = _extract_body_and_decls(k6_ir,  "t_k6",  "gk6",  "%gk6_tile")
    d_k5m, b_k5m = _extract_body_and_decls(k5m_ir, "t_k5m", "g5m",  "%g5m_tile")
    d_k5v, b_k5v = _extract_body_and_decls(k5v_ir, "t_k5v", "g5v",  "%g5v_bid")
    d_k7,  b_k7  = _extract_body_and_decls(k7_ir,  "tr_k7_tmp", "gk7", "%gk7_bid")

    all_decls = sorted(((d_k2a | d_m2 | d_k4 | d_m4 | d_k6 | d_k5m | d_k5v | d_k7)
                        - {"declare void @llvm.musa.membar.gl() #2"}) | {
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })
    b_k2a_b = _bind_sub(b_k2a, "g2a", "%g2a_tid", {}, {}, 384)
    b_m2_b  = _bind_sub(b_m2,  "gm2", "%gm2_tid", {}, {}, 768)
    b_k4_b  = _bind_sub(b_k4,  "gk4", "%gk4_tid", {}, {"%B": "1", "%N_frame": "%N", "%pe": "%pe_arg", "%pf_w_k4": "%pf_arg"}, 384)
    b_m4_b  = _bind_sub(b_m4,  "gm4", "%gm4_tid", {}, {"%N_frame": "%N", "%pe": "%pe_arg"}, 768)
    b_k6_b  = _bind_sub(b_k6,  "gk6", "%gk6_tid", {}, {"%P": "4", "%n_stripes": "8"}, k6_bx)
    b_k5m_b = _bind_sub(b_k5m, "g5m", "%g5m_tid", {}, {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)
    b_k5v_b = _bind_sub(b_k5v, "g5v", "%g5v_tid", {}, {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)
    b_k7_b  = _bind_sub(b_k7,  "gk7", "%gk7_tid", {"%bar_gen": "%bg_4"}, {"%K": "2", "%n_stripes": "8", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg", "%gen_want": "%gen_val"}, 1024)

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
        "init_zop:", "  store i32 0, ptr addrspace(3) %zop_p, align 4", "  br label %init_sync",
        "init_sync:", "  tail call void @llvm.musa.syncthreads.lm()",
        *[f"  %bc_{s} = getelementptr i32, ptr addrspace(1) %bar_cnt, i32 {s}" for s in range(5)],
        *[f"  %bg_{s} = getelementptr i32, ptr addrspace(1) %bar_gen, i32 {s}" for s in range(5)],
        "  %is_front = icmp ult i32 %bid, 36", "  br i1 %is_front, label %fr_go, label %disp_tail",
        "disp_tail:", "  %is_k7 = icmp ult i32 %bid, 38", "  br i1 %is_k7, label %k7_go, label %disp_5v",
        "disp_5v:", "  %is_5v = icmp ult i32 %bid, 40", "  br i1 %is_5v, label %k5v_go, label %k5m_go",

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
        *_bar_sig("fr_sm2", "%tid_raw", "%bc_1", "%bg_1", "%fr_nm1", "%gen_val", "fr_rel"),
        "fr_rel:",
        "  %gzrl = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gtid_rl = or i32 %tid_raw, %gzrl",
        *_emit_reloc_lines("%gtid_rl", "grl", need_768_guard=True),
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

        "k7_go:",
        "  %gk7_bid = sub nsw i32 %bid, 36",
        *_bar_wait("k7_wm4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %gk7_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gk7_tid = or i32 %tid_raw, %gk7_z",
        "  br label %gk7_entry", *b_k7_b, "  br label %all_done",

        "k5v_go:",
        "  %g5v_bid = sub nsw i32 %bid, 38",
        *_bar_wait("k5v_wm4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %g5v_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %g5v_tid = or i32 %tid_raw, %g5v_z",
        "  br label %g5v_entry", *b_k5v_b, "  br label %all_done",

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


def emit_tr_k6tc16_k57_v14(fn_name: str = "tr_k6tc16_k57_v4") -> Tuple[str, int, int]:
    """Spatial `G=56` 1024t `k6_5cta_v13 (384t) + k5m_dual1024 + k5v + k7_v4` (`90r, 0B, 28.42 KB`, 46 args)."""
    k6_ir, k6_bx, k6_sm = emit_tr_k6_tc_h16_5cta_v13("tr_k6_t")
    k7_ir, k7_sm = _build_k7_k2_v4_ir(unroll_te=True)
    k5m_ir, _, sm_m = _emit_tr_k5m_dual1024("tr_k5m_tmp")
    k5v_ir = _emit_tr_k5v_f4("tr_k5v_tmp")

    d6,  b6  = _extract_body_and_decls(k6_ir,  "tr_k6_t",    "pk6",  "%k6_bid")
    d7,  b7  = _extract_body_and_decls(k7_ir,  "tr_k7_tmp",  "pk7",  "%bid")
    d5m, b5m = _extract_body_and_decls(k5m_ir, "tr_k5m_tmp", "pk5m", "%k5_bid")
    d5v, b5v = _extract_body_and_decls(k5v_ir, "tr_k5v_tmp", "pk5v", "%k5v_bid")

    n_s6 = sum(1 for l in b6 if "@llvm.musa.syncthreads.lm()" in l)
    b6_in = [l.replace(", %pk6_entry ]", ", %pk6_act ]") for l in b6[1:-1]]
    b6_g = [
        "pk6_entry:",
        "  %k6_tid = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        f"  %k6_ok = icmp ult i32 %k6_tid, {k6_bx}",
        "  br i1 %k6_ok, label %pk6_act, label %pk6_idl",
        "pk6_idl:",
        *["  tail call void @llvm.musa.syncthreads.lm()" for _ in range(n_s6)],
        "  br label %pk6__exit",
        "pk6_act:",
        *b6_in,
        "pk6__exit:",
    ]
    all_decls = sorted(((d6 | d7 | d5m | d5v) - {"declare void @llvm.musa.membar.gl() #2"}) | {
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })
    smem_max = max(k6_sm, k7_sm, sm_m)
    args = [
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
    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(args)}) local_unnamed_addr #0 {{",
        "entry:",
        "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %is_k7 = icmp slt i32 %bid, 2",
        "  br i1 %is_k7, label %pk7_entry, label %k6_chk",
        "k6_chk:",
        "  %k6_bid = sub nsw i32 55, %bid",
        "  %do_k6 = icmp slt i32 %k6_bid, %nb_k6",
        "  br i1 %do_k6, label %pk6_entry, label %k5_chk",
        *b6_g,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %ta = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        "  %t0a = icmp eq i32 %ta, 0",
        "  br i1 %t0a, label %k6_a0, label %k5_chk",
        "k6_a0:",
        "  %oc = atomicrmw add ptr addrspace(1) %bar_cnt, i32 1 monotonic, align 4",
        "  %tc = add nsw i32 %nb_k6, -1",
        "  %isl = icmp eq i32 %oc, %tc",
        "  br i1 %isl, label %k6_last, label %k5_chk",
        "k6_last:",
        "  %zc = atomicrmw xchg ptr addrspace(1) %bar_cnt, i32 0 monotonic, align 4",
        "  %gs = atomicrmw xchg ptr addrspace(1) %bar_gen, i32 %gen_want monotonic, align 4",
        "  br label %k5_chk",
        *b7, "  ret void",
        "k5_chk:",
        "  %k5_bid = sub nsw i32 %bid, 2",
        "  %is_mat = icmp slt i32 %k5_bid, 26",
        "  br i1 %is_mat, label %pk5m_entry, label %k5v_go",
        *b5m, "  ret void",
        "k5v_go:",
        "  %k5v_bid = sub nsw i32 %k5_bid, 26",
        "  %is_v = icmp slt i32 %k5v_bid, 2",
        "  br i1 %is_v, label %pk5v_entry, label %done",
        *b5v, "  ret void",
        "done:", "  ret void", "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    return "\n".join(lines) + "\n", 1024, smem_max


# ==============================================================================
# Part 4: `A01` `K=3` Exact 144-Float `p0_pf` Mask (`tr_k57_v11_k3_r{1,16}_ao`)
# ==============================================================================

def emit_tr_k57_v14_k3_split56(fn_name: str, n_ro_str: int = 16) -> Tuple[str, int, int]:
    """`tr_k57_v11_k3_r{1,16}_ao` with exact `K=3` (`P=9`) 144-float `p0_pf` mask `(tid & 127) < 72`
    (skips 44% dead `rad_acc` stripes; compile with `-disable-machine-licm`)."""
    ir_s, bx, sm = emit_tr_k57_v11_k3_split56(fn_name, n_ro_str=n_ro_str)
    pat = r"(k7_ld_h2:\n  (%\S+) = icmp ult i32 (%\S+), 768\n  br i1 \2, label %k7_ld_sw_te, label %k7_p0_pf)"
    m = re.search(pat, ir_s)
    assert m, "k7_ld_h2 -> k7_p0_pf not found"
    tid_v = m.group(3)
    repl = (
        f"k7_ld_h2:\n"
        f"  {m.group(2)} = icmp ult i32 {tid_v}, 768\n"
        f"  br i1 {m.group(2)}, label %k7_ld_sw_te, label %k7_p0_pf_chk\n"
        f"k7_p0_pf_chk:\n"
        f"  %k7_pfm = and i32 {tid_v}, 127\n"
        f"  %k7_pfok = icmp ult i32 %k7_pfm, 72\n"
        f"  br i1 %k7_pfok, label %k7_p0_pf, label %k7_s1_sync"
    )
    ir_s = ir_s[:m.start()] + repl + ir_s[m.end():]
    return ir_s, bx, sm
