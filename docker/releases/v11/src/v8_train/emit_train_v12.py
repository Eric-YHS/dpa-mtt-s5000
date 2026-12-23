#!/usr/bin/env python3
"""Stage-1 v12 Native MTGPU LLVM IR Emitters (100% Self-Contained, Offline CPU Compatible).

8 production-verified Stage-1 `v12` kernels (ALL `loc = 0B` spill, `< 31.1 KB` L1I, ZERO `membar.gl`, ZERO UB):
  1. `tr_m2_v12`         (768t, 55r, 20.27 KB, occ=2): Zero-`mv2` producer (`dfc[8,6,4]=bz2d/bz1d/bz0d`, `fc[8,5,2]=w3*dds2/dh1*dds1/dh0*dds0`, `dfc[0..69]=b0_prescaled`).
  2. `tr_m4_v12_s1`      (768t, 70r, 27.05 KB, occ=2): Zero-`mv2` dual (`n_ro=1`, all 6 MLP layers are `mv1`).
  3. `tr_m4_v12_s16`     (768t, 70r, 27.30 KB, occ=2): Zero-`mv2` dual (`n_ro=16`, all 6 MLP layers are `mv1`).
  4. `tr_k2a12_m2_v12`   (768t, 73r, 24.79 KB, occ=2): Loop-free zero-`membar.gl` `k2a_warp32_12p -> L2 bar -> m2_v12`.
  5. `tr_k4_m4_v12_s1`   (768t, 65r, 30.57 KB, occ=2): Loop-free zero-`membar.gl` `k4_no_sc_384 -> L2 bar -> m4_v12_s1` (skips L2 bar when `N==1`).
  6. `tr_k4_m4_v12_s16`  (768t, 66r, 31.07 KB, occ=2): Loop-free zero-`membar.gl` `k4_no_sc_384 -> L2 bar -> m4_v12_s16`.
  7. `tr_k6tc16_k57_v4`  (1024t, 90r, 28.17 KB, occ=1): Pure-Spatial `G=56` fused `k6_tc_h16` (26 dedicated SMs, spillover up to 54) + `k5m_dual1024` (26 SMs) + `k5v` (2 SMs) + early-preload `k7_v4` (with K=2 64f `rad_acc` mask).
  8. `tr_k57_v12_k2_ute` (1024t, 91r, 16.84 KB, occ=1): Standalone `K=2, n_ro=1` `k57` with `unroll_te=True`.
"""
from __future__ import annotations

import re
from typing import Tuple

from mtgpu_ir import MTGPU_DATALAYOUT, MtgpuIR, f32_lit
from emit_train_part1 import (
    OFF_W0,
    OFF_W1,
    OFF_W2,
    PF_OFF_A,
    PF_OFF_B,
    PF_OFF_T0,
    PF_OFF_T1,
    WTH_W0,
    WTH_W0T,
    WTH_W1,
    WTH_W1T,
    WTH_W2,
    WTH_W2T,
    emit_tr_k4_atom_force_v,
)
from emit_train_v5 import _extract_body_and_decls
from emit_train_v8 import _emit_k7_v8_k2
from emit_train_v9 import _patch_k7_smem_mv
from emit_train_v10 import (
    _emit_tr_k5v_f4,
    _patch_k7_fast_ro16,
    _patch_k7_preload_te_mv,
    _patch_k7_static_tbl,
    _patch_k7_unroll_te,
    _patch_k7_unroll_w0,
    _patch_k7_unroll_w1,
    emit_tr_k6_tc_h16_v10,
    emit_tr_m2_v10,
)
from emit_train_v11 import (
    _build_k7_v10_ir,
    _patch_k7_pf2_bst4_ks4,
    _prepare_k5m_1024,
    emit_tr_k2a_warp32_12p_v11,
    emit_tr_m4_v11,
)


# ==============================================================================
# Part 1: Zero-`mv2` Elimination (`tr_m2_v12`, `tr_m4_v12`, `tr_k4_m4_v12`)
# ==============================================================================

def _strip_mv2_b_branch(seg: str, tag: str) -> Tuple[str, str]:
    """Strip the 2nd matmul (`b42b_*` + `xb` SMEM loads + `b` shfl_xor) inside one `mv2` block
    so it becomes a pure `mv1` returning only `rb*_a`. Returns `(patched_seg, var_rb_b_removed)`."""
    lines = seg.splitlines()
    m_b = re.search(
        r"  (%\S*b42b_\d+)_0 = call <4 x float> @llvm\.musa\.fma\.fhff\.bst4\.src012\(<4 x half> %\S+, <4 x float> (%\S+),",
        seg,
    )
    assert m_b, f"{tag}: b42b_0 not found"
    b_pfx = m_b.group(1)

    xb_vars = set(re.findall(
        rf"  {re.escape(b_pfx)}_[012] = call <4 x float> @llvm\.musa\.fma\.fhff\.bst4\.src012\(<4 x half> %\S+, <4 x float> (%\S+),",
        seg,
    ))
    assert len(xb_vars) == 3, f"{tag}: expected 3 xb vars, got {xb_vars}"

    m_fmab = re.search(r"  (%\S+) = fadd float %\S*b42s0_b_\d+, %\S*b42s1_b_\d+", seg)
    assert m_fmab, f"{tag}: fma_b not found"
    fma_b = m_fmab.group(1)

    dead_vars = set(xb_vars)
    for l in lines:
        m_d = re.match(r"  (%\S+) = ", l)
        if not m_d:
            continue
        v = m_d.group(1)
        if ("b42b_" in v) or ("b42e" in v and "_b_" in v) or ("b42s" in v and "_b_" in v) or v == fma_b:
            dead_vars.add(v)

    for l in lines:
        for xv in list(xb_vars):
            m_ld = re.match(rf"  {re.escape(xv)} = load <4 x float>, ptr addrspace\(3\) (%\S+), align 16", l)
            if m_ld:
                dead_vars.add(m_ld.group(1))
    for l in lines:
        m_gp = re.match(r"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 (%\S+)", l)
        if m_gp and m_gp.group(1) in dead_vars:
            dead_vars.add(m_gp.group(2))

    cur_b = fma_b
    for _ in range(3):
        m1 = re.search(rf"  (%\S+) = bitcast float {re.escape(cur_b)} to i32", seg)
        assert m1, f"{tag}: bitcast for {cur_b} not found"
        bc1 = m1.group(1)
        m2 = re.search(rf"  (%\S+) = tail call i32 @llvm\.musa\.shfl\.xor\.sync\.i32\(i32 {re.escape(bc1)},", seg)
        assert m2, f"{tag}: shfl for {bc1} not found"
        shx = m2.group(1)
        m3 = re.search(rf"  (%\S+) = bitcast i32 {re.escape(shx)} to float", seg)
        assert m3, f"{tag}: bitcast2 for {shx} not found"
        bc2 = m3.group(1)
        m4 = re.search(rf"  (%\S+) = fadd float {re.escape(cur_b)}, {re.escape(bc2)}", seg)
        assert m4, f"{tag}: fadd for {cur_b},{bc2} not found"
        nxt_b = m4.group(1)
        dead_vars.update((bc1, shx, bc2, nxt_b))
        cur_b = nxt_b

    out = []
    for l in lines:
        m_d = re.match(r"  (%\S+) = ", l)
        if m_d and m_d.group(1) in dead_vars:
            continue
        out.append(l)
    return "\n".join(out) + ("\n" if seg.endswith("\n") else ""), cur_b


def _patch_m4_body_nomv2(ir_txt: str, pfx: str = "", b0_smem_base: int = 6692) -> str:
    """Transform `m4`'s `{pfx}dl2_a .. {pfx}pd_s0` from 3x `mv2` to 3x `mv1`."""
    # 1. `{pfx}dl2_a`
    i_dl2a = ir_txt.index(f"{pfx}dl2_a:\n")
    i_dl2s = ir_txt.index(f"{pfx}dl2_s:\n", i_dl2a)
    seg_dl2a = ir_txt[i_dl2a:i_dl2s]
    m_bz2 = re.search(
        r"  (%\S+) = fmul float (%\S+), (%\S+)\n"
        r"  (%\S+) = fmul float (%\S+), (%\S+)\n"
        r"  (%\S+) = call float @llvm\.fma\.f32\(float (%\S+), float \1, float \4\)\n"
        r"  (%\S+) = fmul float \8, \6\n",
        seg_dl2a,
    )
    assert m_bz2, f"{pfx}dl2_a bz2 pattern not found"
    _, w3dds2_v, z2d_v, bh2ds2_v, _, _, bz2_v, _, bz2d_v = m_bz2.groups()
    new_bz2 = (
        f"  {bh2ds2_v} = fmul float {m_bz2.group(5)}, {m_bz2.group(6)}\n"
        f"  {bz2_v} = call float @llvm.fma.f32(float {w3dds2_v}, float {z2d_v}, float {bh2ds2_v})\n"
    )
    seg_dl2a = seg_dl2a[:m_bz2.start()] + new_bz2 + seg_dl2a[m_bz2.end():]
    seg_dl2a, n1 = re.subn(
        rf"  %\S+ = add [^\n]+\n  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 %\S+\n"
        rf"  store float {re.escape(bz2d_v)}, ptr addrspace\(3\) \1, align 4\n",
        "", seg_dl2a, count=1,
    )
    seg_dl2a, n2 = re.subn(
        rf"  %\S+ = add i64 768, %\S+\n  %\S+ = add i64 %\S+, %\S+\n"
        rf"  (%\S+) = getelementptr float, ptr addrspace\(1\) %dfc, i64 %\S+\n"
        rf"  store float {re.escape(bz2d_v)}, ptr addrspace\(1\) \1, align 4\n",
        "", seg_dl2a, count=1,
    )
    assert n1 == 1 and n2 == 1, f"{pfx}dl2_a drop bz2d failed ({n1},{n2})"
    ir_txt = ir_txt[:i_dl2a] + seg_dl2a + ir_txt[i_dl2s:]

    # 2. `{pfx}dl2_s`
    i_dl2s = ir_txt.index(f"{pfx}dl2_s:\n")
    i_rb2a = ir_txt.index(f"{pfx}rb2_a:\n", i_dl2s)
    seg_dl2s = ir_txt[i_dl2s:i_rb2a]
    m_phi2 = re.search(rf"  (%\S*bh2dr_\d+) = phi float \[[^\n]+\]\n", seg_dl2s)
    assert m_phi2, f"{pfx}bh2dr phi not found"
    bh2dr_v = m_phi2.group(1)
    seg_dl2s = seg_dl2s.replace(m_phi2.group(0), "", 1)
    seg_dl2s, rb2_b_v = _strip_mv2_b_branch(seg_dl2s, f"{pfx}dl2_s")
    ir_txt = ir_txt[:i_dl2s] + seg_dl2s + ir_txt[i_rb2a:]

    # 3. `{pfx}rb2_a`
    i_rb2a = ir_txt.index(f"{pfx}rb2_a:\n")
    i_rb2s = ir_txt.index(f"{pfx}rb2_s:\n", i_rb2a)
    seg_rb2a = ir_txt[i_rb2a:i_rb2s]
    m_bh1d = re.search(rf"  (%\S+) = fadd float {re.escape(bh2dr_v)}, {re.escape(rb2_b_v)}\n", seg_rb2a)
    assert m_bh1d, f"{pfx}rb2_a bh1d not found"
    bh1d_v = m_bh1d.group(1)
    seg_rb2a = seg_rb2a.replace(m_bh1d.group(0), "", 1)
    m_bz1 = re.search(
        rf"  (%\S+) = fmul float (%\S+), (%\S+)\n"
        rf"  (%\S+) = fmul float (%\S+), (%\S+)\n"
        rf"  (%\S+) = call float @llvm\.fma\.f32\(float {re.escape(bh1d_v)}, float \1, float \4\)\n"
        rf"  (%\S+) = fmul float {re.escape(bh1d_v)}, \6\n",
        seg_rb2a,
    )
    assert m_bz1, f"{pfx}rb2_a bz1 pattern not found"
    _, dh1dds1_v, z1d_v, bh1ds1_v, _, _, bz1_v, bz1d_v = m_bz1.groups()
    new_bz1 = (
        f"  {bh1ds1_v} = fmul float {m_bz1.group(5)}, {m_bz1.group(6)}\n"
        f"  {bz1_v} = call float @llvm.fma.f32(float {dh1dds1_v}, float {z1d_v}, float {bh1ds1_v})\n"
    )
    seg_rb2a = seg_rb2a[:m_bz1.start()] + new_bz1 + seg_rb2a[m_bz1.end():]
    seg_rb2a, n1 = re.subn(
        rf"  %\S+ = add [^\n]+\n  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 %\S+\n"
        rf"  store float {re.escape(bz1d_v)}, ptr addrspace\(3\) \1, align 4\n",
        "", seg_rb2a, count=1,
    )
    seg_rb2a, n2 = re.subn(
        rf"  %\S+ = add i64 576, %\S+\n  %\S+ = add i64 %\S+, %\S+\n"
        rf"  (%\S+) = getelementptr float, ptr addrspace\(1\) %dfc, i64 %\S+\n"
        rf"  store float {re.escape(bz1d_v)}, ptr addrspace\(1\) \1, align 4\n",
        "", seg_rb2a, count=1,
    )
    assert n1 == 1 and n2 == 1, f"{pfx}rb2_a drop bz1d failed ({n1},{n2})"
    ir_txt = ir_txt[:i_rb2a] + seg_rb2a + ir_txt[i_rb2s:]

    # 4. `{pfx}rb2_s`
    i_rb2s = ir_txt.index(f"{pfx}rb2_s:\n")
    i_rb1a = ir_txt.index(f"{pfx}rb1_a:\n", i_rb2s)
    seg_rb2s = ir_txt[i_rb2s:i_rb1a]
    m_phi1 = re.search(rf"  (%\S*bh1dr_\d+) = phi float \[[^\n]+\]\n", seg_rb2s)
    assert m_phi1, f"{pfx}bh1dr phi not found"
    bh1dr_v = m_phi1.group(1)
    seg_rb2s = seg_rb2s.replace(m_phi1.group(0), "", 1)
    seg_rb2s, rb1_b_v = _strip_mv2_b_branch(seg_rb2s, f"{pfx}rb2_s")
    ir_txt = ir_txt[:i_rb2s] + seg_rb2s + ir_txt[i_rb1a:]

    # 5. `{pfx}rb1_a`
    i_rb1a = ir_txt.index(f"{pfx}rb1_a:\n")
    i_rb1s = ir_txt.index(f"{pfx}rb1_s:\n", i_rb1a)
    seg_rb1a = ir_txt[i_rb1a:i_rb1s]
    m_bh0d = re.search(rf"  (%\S+) = fadd float {re.escape(bh1dr_v)}, {re.escape(rb1_b_v)}\n", seg_rb1a)
    assert m_bh0d, f"{pfx}rb1_a bh0d not found"
    bh0d_v = m_bh0d.group(1)
    seg_rb1a = seg_rb1a.replace(m_bh0d.group(0), "", 1)
    m_bz0 = re.search(
        rf"  (%\S+) = fmul float (%\S+), (%\S+)\n"
        rf"  (%\S+) = fmul float (%\S+), (%\S+)\n"
        rf"  (%\S+) = call float @llvm\.fma\.f32\(float {re.escape(bh0d_v)}, float \1, float \4\)\n"
        rf"  (%\S+) = fmul float {re.escape(bh0d_v)}, \6\n",
        seg_rb1a,
    )
    assert m_bz0, f"{pfx}rb1_a bz0 pattern not found"
    _, dh0dds0_v, z0d_v, bh0ds0_v, _, _, bz0_v, bz0d_v = m_bz0.groups()
    new_bz0 = (
        f"  {bh0ds0_v} = fmul float {m_bz0.group(5)}, {m_bz0.group(6)}\n"
        f"  {bz0_v} = call float @llvm.fma.f32(float {dh0dds0_v}, float {z0d_v}, float {bh0ds0_v})\n"
    )
    seg_rb1a = seg_rb1a[:m_bz0.start()] + new_bz0 + seg_rb1a[m_bz0.end():]
    seg_rb1a, n1 = re.subn(
        rf"  %\S+ = add [^\n]+\n  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 %\S+\n"
        rf"  store float {re.escape(bz0d_v)}, ptr addrspace\(3\) \1, align 4\n",
        "", seg_rb1a, count=1,
    )
    seg_rb1a, n2 = re.subn(
        rf"  %\S+ = add i64 384, %\S+\n  %\S+ = add i64 %\S+, %\S+\n"
        rf"  (%\S+) = getelementptr float, ptr addrspace\(1\) %dfc, i64 %\S+\n"
        rf"  store float {re.escape(bz0d_v)}, ptr addrspace\(1\) \1, align 4\n",
        "", seg_rb1a, count=1,
    )
    assert n1 == 1 and n2 == 1, f"{pfx}rb1_a drop bz0d failed ({n1},{n2})"
    ir_txt = ir_txt[:i_rb1a] + seg_rb1a + ir_txt[i_rb1s:]

    # 6. `{pfx}rb1_s` + `{pfx}rb0_st`
    i_rb1s = ir_txt.index(f"{pfx}rb1_s:\n")
    i_rb0st = ir_txt.index(f"{pfx}rb0_st:\n", i_rb1s)
    seg_rb1s = ir_txt[i_rb1s:i_rb0st]
    seg_rb1s, rb0_b_v = _strip_mv2_b_branch(seg_rb1s, f"{pfx}rb1_s")
    ir_txt = ir_txt[:i_rb1s] + seg_rb1s + ir_txt[i_rb0st:]

    i_rb0st = ir_txt.index(f"{pfx}rb0_st:\n")
    i_pds0 = ir_txt.index(f"{pfx}pd_s0:\n", i_rb0st)
    seg_rb0st = ir_txt[i_rb0st:i_pds0]
    m_psb = re.search(rf"  (%\S+) = fmul float {re.escape(rb0_b_v)}, (%\S+)\n", seg_rb0st)
    assert m_psb, f"{pfx}rb0_st ps_vb not found"
    ps_vb = m_psb.group(1)
    cch_v = re.search(r"add nuw nsw i32 5640, (%\S+)", seg_rb0st).group(1)
    repl_psb = (
        f"  %{pfx}b0c_i = add nuw nsw i32 {b0_smem_base}, {cch_v}\n"
        f"  %{pfx}b0c_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %{pfx}b0c_i\n"
        f"  {ps_vb} = load float, ptr addrspace(3) %{pfx}b0c_p, align 4\n"
    )
    seg_rb0st = seg_rb0st.replace(m_psb.group(0), repl_psb, 1)
    ir_txt = ir_txt[:i_rb0st] + seg_rb0st + ir_txt[i_pds0:]
    return ir_txt


def emit_tr_m2_v12(fn_name: str = "tr_m2_v12") -> Tuple[str, int, int]:
    """768t zero-`mv2` producer: emits `dfc[8,6,4]=bz2d/bz1d/bz0d`, `fc[8,5,2]=w3*dds2/dh1*dds1/dh0*dds0`,
    and `dfc[0..69]=b0_prescaled`. Adds `ptr addrspace(1) writeonly %dfc` right after `%ro_cache` (23 args)."""
    ir_txt, bx, sm = emit_tr_m2_v10(fn_name)
    old_sig = "ptr addrspace(1) writeonly %ro_cache, i32 %N, i32 %E"
    new_sig = "ptr addrspace(1) writeonly %ro_cache, ptr addrspace(1) writeonly %dfc, i32 %N, i32 %E"
    assert old_sig in ir_txt
    ir_txt = ir_txt.replace(old_sig, new_sig, 1)

    i_l0a = ir_txt.index("l0_a:\n")
    i_l0s = ir_txt.index("l0_s:\n", i_l0a)
    seg_l0a = ir_txt[i_l0a:i_l0s]
    cch = re.search(r"add i32 5612, (%\S+)", seg_l0a).group(1)
    cch64 = re.search(r"add i64 0, (%\S+)", seg_l0a).group(1)
    a864 = re.search(r"add i64 (%\S+), %\S+\n  %\S+ = getelementptr float, ptr addrspace\(1\) %fc", seg_l0a).group(1)

    m_st2 = re.search(
        r"  %\S+ = add i64 192, %\S+\n  %\S+ = add i64 %\S+, %\S+\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %fc, i64 %\S+\n"
        r"  store float (%\S+), ptr addrspace\(1\) \1, align 4\n",
        seg_l0a,
    )
    assert m_st2, "m2 l0_a slot 2 store not found"
    dds0_v = m_st2.group(2)
    seg_l0a = seg_l0a[:m_st2.start()] + (
        f"  %nm_d0i = add nuw nsw i32 576, {cch}\n"
        f"  %nm_d0p = getelementptr float, ptr addrspace(3) @global_smem, i32 %nm_d0i\n"
        f"  store float {dds0_v}, ptr addrspace(3) %nm_d0p, align 4\n"
    ) + seg_l0a[m_st2.end():]
    ir_txt = ir_txt[:i_l0a] + seg_l0a + ir_txt[i_l0s:]

    i_l1a = ir_txt.index("l1_a:\n")
    i_l1s = ir_txt.index("l1_s:\n", i_l1a)
    seg_l1a = ir_txt[i_l1a:i_l1s]
    m_st5 = re.search(
        r"  %\S+ = add i64 480, %\S+\n  %\S+ = add i64 %\S+, %\S+\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %fc, i64 %\S+\n"
        r"  store float (%\S+), ptr addrspace\(1\) \1, align 4\n",
        seg_l1a,
    )
    assert m_st5, "m2 l1_a slot 5 store not found"
    dds1_v = m_st5.group(2)
    seg_l1a = seg_l1a[:m_st5.start()] + (
        f"  %nm_d1i = add nuw nsw i32 672, {cch}\n"
        f"  %nm_d1p = getelementptr float, ptr addrspace(3) @global_smem, i32 %nm_d1i\n"
        f"  store float {dds1_v}, ptr addrspace(3) %nm_d1p, align 4\n"
    ) + seg_l1a[m_st5.end():]
    ir_txt = ir_txt[:i_l1a] + seg_l1a + ir_txt[i_l1s:]

    i_l2a = ir_txt.index("l2_a:\n")
    i_l2s = ir_txt.index("l2_s:\n", i_l2a)
    seg_l2a = ir_txt[i_l2a:i_l2s]
    w3_v = re.search(r"add i32 5900, %\S+\n  %\S+ = getelementptr[^\n]+\n  (%\S+) = load float", seg_l2a).group(1)
    bz2d_v = re.search(rf"  (%\S+) = fmul float {re.escape(w3_v)}, %\S+\n  %\S+ = getelementptr[^\n]+\n  store float \1, ptr addrspace\(3\)", seg_l2a).group(1)
    m_st8 = re.search(
        r"  (%\S+) = add i64 768, %\S+\n  (%\S+) = add i64 %\S+, \1\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %fc, i64 \2\n"
        r"  store float (%\S+), ptr addrspace\(1\) \3, align 4\n",
        seg_l2a,
    )
    assert m_st8, "m2 l2_a slot 8 store not found"
    idx8_v, _, dds2_v = m_st8.group(2), m_st8.group(3), m_st8.group(4)
    repl_l2 = (
        f"  %nm_w3dd2 = fmul float {w3_v}, {dds2_v}\n"
        + m_st8.group(0).replace(f"store float {dds2_v},", "store float %nm_w3dd2,", 1)
        + f"  %nm_dfc8p = getelementptr float, ptr addrspace(1) %dfc, i64 {idx8_v}\n"
        + f"  store float {bz2d_v}, ptr addrspace(1) %nm_dfc8p, align 4\n"
    )
    seg_l2a = seg_l2a[:m_st8.start()] + repl_l2 + seg_l2a[m_st8.end():]
    ir_txt = ir_txt[:i_l2a] + seg_l2a + ir_txt[i_l2s:]

    i_b2a = ir_txt.index("b2_a:\n")
    i_b2e = ir_txt.index("  br label %b2_s\n", i_b2a)
    seg_b2a = ir_txt[i_b2a:i_b2e]
    dh1_v = re.search(r"  (%\S+) = fadd float %\S+, %\S+", seg_b2a).group(1)
    bz1d_v = re.search(rf"  (%\S+) = fmul float {re.escape(dh1_v)}, %\S+", seg_b2a).group(1)
    extra_b2 = (
        f"  %nm_i6 = add nuw nsw i64 576, {cch64}\n"
        f"  %nm_a6 = add nuw nsw i64 {a864}, %nm_i6\n"
        f"  %nm_p6 = getelementptr float, ptr addrspace(1) %dfc, i64 %nm_a6\n"
        f"  store float {bz1d_v}, ptr addrspace(1) %nm_p6, align 4\n"
        f"  %nm_ld1i = add nuw nsw i32 672, {cch}\n"
        f"  %nm_ld1p = getelementptr float, ptr addrspace(3) @global_smem, i32 %nm_ld1i\n"
        f"  %nm_ld1v = load float, ptr addrspace(3) %nm_ld1p, align 4\n"
        f"  %nm_dh1dd1 = fmul float {dh1_v}, %nm_ld1v\n"
        f"  %nm_i5 = add nuw nsw i64 480, {cch64}\n"
        f"  %nm_a5 = add nuw nsw i64 {a864}, %nm_i5\n"
        f"  %nm_p5 = getelementptr float, ptr addrspace(1) %fc, i64 %nm_a5\n"
        f"  store float %nm_dh1dd1, ptr addrspace(1) %nm_p5, align 4\n"
    )
    ir_txt = ir_txt[:i_b2e] + extra_b2 + ir_txt[i_b2e:]

    i_b1a = ir_txt.index("b1_a:\n")
    i_b1e = ir_txt.index("  br label %b1_s\n", i_b1a)
    seg_b1a = ir_txt[i_b1a:i_b1e]
    dh0_v = re.search(r"  (%\S+) = fadd float %\S+, %\S+", seg_b1a).group(1)
    bz0d_v = re.search(rf"  (%\S+) = fmul float {re.escape(dh0_v)}, %\S+", seg_b1a).group(1)
    extra_b1 = (
        f"  %nm_i4 = add nuw nsw i64 384, {cch64}\n"
        f"  %nm_a4 = add nuw nsw i64 {a864}, %nm_i4\n"
        f"  %nm_p4 = getelementptr float, ptr addrspace(1) %dfc, i64 %nm_a4\n"
        f"  store float {bz0d_v}, ptr addrspace(1) %nm_p4, align 4\n"
        f"  %nm_ld0i = add nuw nsw i32 576, {cch}\n"
        f"  %nm_ld0p = getelementptr float, ptr addrspace(3) @global_smem, i32 %nm_ld0i\n"
        f"  %nm_ld0v = load float, ptr addrspace(3) %nm_ld0p, align 4\n"
        f"  %nm_dh0dd0 = fmul float {dh0_v}, %nm_ld0v\n"
        f"  %nm_i2 = add nuw nsw i64 192, {cch64}\n"
        f"  %nm_a2 = add nuw nsw i64 {a864}, %nm_i2\n"
        f"  %nm_p2 = getelementptr float, ptr addrspace(1) %fc, i64 %nm_a2\n"
        f"  store float %nm_dh0dd0, ptr addrspace(1) %nm_p2, align 4\n"
    )
    ir_txt = ir_txt[:i_b1e] + extra_b1 + ir_txt[i_b1e:]

    i_b0st = ir_txt.index("b0_st:\n")
    i_b0e = ir_txt.index("  br label %pd_s0\n", i_b0st)
    extra_b0 = (
        f"  %nm_a0 = add nuw nsw i64 {a864}, {cch64}\n"
        f"  %nm_p0 = getelementptr float, ptr addrspace(1) %dfc, i64 %nm_a0\n"
        f"  store float %ps2_v, ptr addrspace(1) %nm_p0, align 4\n"
    )
    ir_txt = ir_txt[:i_b0e] + extra_b0 + ir_txt[i_b0e:]
    return ir_txt, bx, sm


def emit_tr_m4_v12(fn_name: str = "tr_m4_v12", n_ro_str: int = 1) -> Tuple[str, int, int]:
    """768t zero-`mv2` dual (`n_ro_str` in {1, 16}, 30 args, `writeonly` stripped from `%dfc`)."""
    ir_txt, bx, _ = emit_tr_m4_v11(fn_name, n_ro_str=n_ro_str)
    assert "ptr addrspace(1) writeonly %dfc" in ir_txt
    ir_txt = ir_txt.replace("ptr addrspace(1) writeonly %dfc", "ptr addrspace(1) %dfc", 1)

    i_pcist = ir_txt.index("pc_ist:\n")
    i_pcwa = ir_txt.index("pc_wa:\n", i_pcist)
    seg_pcist = ir_txt[i_pcist:i_pcwa]
    ct_v = re.search(r"add i32 5640, (%\S+)", seg_pcist).group(1)
    ct64_v = re.search(r"getelementptr float, ptr addrspace\(1\) %inv_std, i64 (%\S+)", seg_pcist).group(1)
    a864_v = re.search(r"add i64 (%\S+), %\S+\n  %\S+ = getelementptr float, ptr addrspace\(1\) %fc", ir_txt[:i_pcist]).group(1)
    m_st_ist = re.search(r"  store float %\S+, ptr addrspace\(3\) %\S+, align 4\n", seg_pcist)
    assert m_st_ist
    preload_b0 = (
        f"  %nm_b0gi = add nuw nsw i64 {a864_v}, {ct64_v}\n"
        f"  %nm_b0gp = getelementptr float, ptr addrspace(1) %dfc, i64 %nm_b0gi\n"
        f"  %nm_b0v = load float, ptr addrspace(1) %nm_b0gp, align 4\n"
        f"  %nm_b0si = add nuw nsw i32 6692, {ct_v}\n"
        f"  %nm_b0sp = getelementptr float, ptr addrspace(3) @global_smem, i32 %nm_b0si\n"
        f"  store float %nm_b0v, ptr addrspace(3) %nm_b0sp, align 4\n"
    )
    seg_pcist = seg_pcist[:m_st_ist.end()] + preload_b0 + seg_pcist[m_st_ist.end():]
    ir_txt = ir_txt[:i_pcist] + seg_pcist + ir_txt[i_pcwa:]
    ir_txt = _patch_m4_body_nomv2(ir_txt, pfx="", b0_smem_base=6692)
    return ir_txt, bx, 6764 * 4


# ==============================================================================
# Part 2: Loop-Free `<31.1 KB` ZERO-`membar.gl` Fused Pairs (`k2a12_m2`, `k4_m4`)
# ==============================================================================

def emit_tr_k2a12_m2_v12(fn_name: str = "tr_k2a12_m2_v12") -> Tuple[str, int, int]:
    """768t loop-free ZERO-`membar.gl` `k2a_warp32_12p (384t) -> L2 bar -> m2_v12 (768t)` (`occ=2 -> max_G=112`, 38 args)."""
    k2a_ir, k2a_bx, k2a_sm = emit_tr_k2a_warp32_12p_v11("tr_k2a_t")
    m2_ir,  m2_bx,  m2_sm  = emit_tr_m2_v12("tr_m2_t")
    assert k2a_bx == 384 and m2_bx == 768
    d1, b1 = _extract_body_and_decls(k2a_ir, "tr_k2a_t", "pk2a", "%bid")
    d2, b2 = _extract_body_and_decls(m2_ir,  "tr_m2_t",  "pm2",  "%bid")
    n_s1 = sum(1 for l in b1 if "@llvm.musa.syncthreads.lm()" in l)
    b1_in = [l.replace(", %pk2a_entry ]", ", %pk2a_act ]") for l in b1[1:-1]]
    b1_g = [
        "pk2a_entry:",
        "  %k2a_tid = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        "  %k2a_ok = icmp ult i32 %k2a_tid, 384",
        "  br i1 %k2a_ok, label %pk2a_act, label %pk2a_idl",
        "pk2a_idl:",
        *["  tail call void @llvm.musa.syncthreads.lm()" for _ in range(n_s1)],
        "  br label %pk2a__exit",
        "pk2a_act:",
        *b1_in,
        "pk2a__exit:",
    ]
    all_decls = sorted(d1 | d2 | {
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
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %u", "ptr addrspace(1) readonly %chi",
        "ptr addrspace(1) readonly %b2", "ptr addrspace(1) readonly %ltype",
        "ptr addrspace(1) readonly %div0", "ptr addrspace(1) readonly %divp",
        "ptr addrspace(1) readonly %inv0", "ptr addrspace(1) readonly %invp",
        "ptr addrspace(1) readonly %mean", "ptr addrspace(1) readonly %inv_std",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %desc",
        "ptr addrspace(1) writeonly %fc", "ptr addrspace(1) writeonly %y_atom",
        "ptr addrspace(1) writeonly %dm", "ptr addrspace(1) writeonly %ro_cache",
        "ptr addrspace(1) writeonly %dfc",
        "ptr addrspace(1) %bar_cnt", "ptr addrspace(1) %bar_gen",
        "i32 %N", "i32 %E", "i32 %E_half", "i32 %nb_k2a", "i32 %gen_want",
    ]
    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(args)}) local_unnamed_addr #0 {{",
        "entry:",
        "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %do1 = icmp slt i32 %bid, %nb_k2a",
        "  br i1 %do1, label %pk2a_entry, label %m2_chk",
        *b1_g,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %ta = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        "  %t0a = icmp eq i32 %ta, 0",
        "  br i1 %t0a, label %bar_a0, label %m2_chk",
        "bar_a0:",
        "  %oc = atomicrmw add ptr addrspace(1) %bar_cnt, i32 1 monotonic, align 4",
        "  %tc = add nsw i32 %nb_k2a, -1",
        "  %isl = icmp eq i32 %oc, %tc",
        "  br i1 %isl, label %bar_last, label %m2_chk",
        "bar_last:",
        "  %zc = atomicrmw xchg ptr addrspace(1) %bar_cnt, i32 0 monotonic, align 4",
        "  %gs = atomicrmw xchg ptr addrspace(1) %bar_gen, i32 %gen_want monotonic, align 4",
        "  br label %m2_chk",
        "m2_chk:",
        "  %do2 = icmp slt i32 %bid, %N",
        "  br i1 %do2, label %bar_wait, label %done",
        "bar_wait:",
        "  %tw = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        "  %t0w = icmp eq i32 %tw, 0",
        "  br i1 %t0w, label %bar_sp, label %bar_ws",
        "bar_sp:",
        "  %gv = atomicrmw add ptr addrspace(1) %bar_gen, i32 0 monotonic, align 4",
        "  %gok = icmp sge i32 %gv, %gen_want",
        "  br i1 %gok, label %bar_ws, label %bar_sp",
        "bar_ws:",
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  br label %pm2_entry",
        *b2,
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
    return "\n".join(lines) + "\n", 768, max(k2a_sm, m2_sm)


def emit_tr_k4_m4_v12(fn_name: str = "tr_k4_m4_v12", n_ro_str: int = 1) -> Tuple[str, int, int]:
    """768t loop-free ZERO-`membar.gl` `k4_no_sc_384 -> L2 bar -> m4_v12` (`occ=2 -> max_G=112`, 40 args, skips bar when `N==1`)."""
    k4_ir, k4_bx, k4_sm = emit_tr_k4_atom_force_v("tr_k4_t", 384, with_scalars=False)
    m4_ir, m4_bx, m4_sm = emit_tr_m4_v12("tr_m4_t", n_ro_str)
    assert k4_bx == 384 and m4_bx == 768

    d1, b1 = _extract_body_and_decls(k4_ir, "tr_k4_t", "pk4", "%bid")
    d2, b2 = _extract_body_and_decls(m4_ir, "tr_m4_t", "pm4", "%bid")
    b1 = [re.sub(r"%v_out\b", "%v", l) for l in b1]

    n_s1 = sum(1 for l in b1 if "@llvm.musa.syncthreads.lm()" in l)
    b1_in = [l.replace(", %pk4_entry ]", ", %pk4_act ]") for l in b1[1:-1]]
    b1_g = [
        "pk4_entry:",
        "  %k4_tid = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        "  %k4_ok = icmp ult i32 %k4_tid, 384",
        "  br i1 %k4_ok, label %pk4_act, label %pk4_idl",
        "pk4_idl:",
        *["  tail call void @llvm.musa.syncthreads.lm()" for _ in range(n_s1)],
        "  br label %pk4__exit",
        "pk4_act:",
        *b1_in,
        "pk4__exit:",
    ]

    all_decls = sorted((d1 | d2) - {"declare void @llvm.musa.membar.gl() #2"} | {
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })
    smem_max = max(k4_sm, m4_sm)
    args = [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %wT",
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %src",
        "ptr addrspace(1) readonly %rev_e", "ptr addrspace(1) readonly %inv_r",
        "ptr addrspace(1) readonly %u", "ptr addrspace(1) readonly %chi",
        "ptr addrspace(1) readonly %dchi_dr", "ptr addrspace(1) readonly %b2",
        "ptr addrspace(1) readonly %ephi", "ptr addrspace(1) readonly %dm",
        "ptr addrspace(1) readonly %f_true", "ptr addrspace(1) readonly %y_atom",
        "ptr addrspace(1) readonly %e_tgts", "ptr addrspace(1) %v",
        "ptr addrspace(1) %sc_acc", "ptr addrspace(1) %sc_cnt", "ptr addrspace(1) %scalars",
        "ptr addrspace(1) readonly %moments", "ptr addrspace(1) readonly %inv0",
        "ptr addrspace(1) readonly %invp", "ptr addrspace(1) readonly %inv_std",
        "ptr addrspace(1) readonly %fc", "ptr addrspace(1) writeonly %desc_dot",
        "ptr addrspace(1) %dfc", "ptr addrspace(1) writeonly %bm",
        "ptr addrspace(1) writeonly %bmd", "ptr addrspace(1) %ro_acc",
        "ptr addrspace(1) readonly %ltype", "ptr addrspace(1) readonly %ro_cache",
        "ptr addrspace(1) %bar_cnt", "ptr addrspace(1) %bar_gen",
        "float %pe", "float %pf", "i32 %B", "i32 %N_frame", "i32 %N", "i32 %E", "i32 %gen_want",
    ]
    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(args)}) local_unnamed_addr #0 {{",
        "entry:",
        "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  br label %pk4_entry",
        *b1_g,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %is1 = icmp eq i32 %N, 1",
        "  br i1 %is1, label %pm4_entry, label %bar_go",
        "bar_go:",
        "  %ta = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        "  %t0a = icmp eq i32 %ta, 0",
        "  br i1 %t0a, label %bar_a0, label %bar_ws",
        "bar_a0:",
        "  %oc = atomicrmw add ptr addrspace(1) %bar_cnt, i32 1 monotonic, align 4",
        "  %tc = add nsw i32 %N, -1",
        "  %isl = icmp eq i32 %oc, %tc",
        "  br i1 %isl, label %bar_last, label %bar_sp",
        "bar_last:",
        "  %zc = atomicrmw xchg ptr addrspace(1) %bar_cnt, i32 0 monotonic, align 4",
        "  %gs = atomicrmw xchg ptr addrspace(1) %bar_gen, i32 %gen_want monotonic, align 4",
        "  br label %bar_ws",
        "bar_sp:",
        "  %gv = atomicrmw add ptr addrspace(1) %bar_gen, i32 0 monotonic, align 4",
        "  %gok = icmp sge i32 %gv, %gen_want",
        "  br i1 %gok, label %bar_ws, label %bar_sp",
        "bar_ws:",
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  br label %pm4_entry",
        *b2,
        "  ret void",
        "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 768}}', "",
    ]
    return "\n".join(lines) + "\n", 768, smem_max


# ==============================================================================
# Part 3: Pure-Spatial `G=56` Fused `tr_k6tc16_k57_v4` + `tr_k57_v12_k2_ute`
# ==============================================================================

def _emit_tr_k5m_dual1024(fn_name: str = "tr_k5m_dual") -> Tuple[str, int, int]:
    """26-block 1024t dual-tile TF32 `k5m` (`sp_k=8`, `pad_a=17`, `50,176 B <= 50,944 B` SMEM):
    Warps 0..15 compute tile `2*bid`, warps 16..31 compute tile `2*bid+1` in parallel."""
    sp_k = 8
    pad_a = 17
    half_sm = sp_k * 512 + sp_k * 16 * pad_a  # 6272 floats
    smem_bytes = 2 * half_sm * 4               # 50,176 B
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
    ], maxntidx=1024)

    tid = ir.tid_x()
    k5b = ir.ctaid_x()
    half = ir.ilshr(tid, "9")
    ltid = ir.iand(tid, "511")
    lwid = ir.ilshr(ltid, "5")
    lane = ir.iand(ltid, "31")
    bid = ir.iadd(ir.ishl(k5b, "1"), half)
    sm_off = ir.sel(ir.icmp("ne", half, "0"), str(half_sm), "0", "i32")
    t_ok = ir.icmp("slt", bid, "51")

    zero = f32_lit(0.0)
    om_b1 = ir.fsub(f32_lit(1.0), "%b1")
    om_b2 = ir.fsub(f32_lit(1.0), "%b2")
    lr_bc1 = ir.fmul("%lr", "%inv_bc1")

    def pack_vi(vals: list[str]) -> str:
        cur = "undef"
        for k, v in enumerate(vals):
            nt = ir.tmp("pv")
            ir.emit(f"  {nt} = insertelement <8 x i32> {cur}, i32 {v}, i32 {k}")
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
        p = ir.tmp("gp2")
        v = ir.tmp("gv2")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(1) {ptr}, i64 {idx64}\n  {v} = load <2 x i32>, ptr addrspace(1) {p}, align 8")
        e0 = ir.tmp("e0"); e1 = ir.tmp("e1")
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
        t0 = ir.tmp("ss0"); t1 = ir.tmp("ss1"); p = ir.tmp("ssp")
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
    tr = ir.tmp("tr"); tc = ir.tmp("tc")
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

    is_kw = ir.iand(t_ok, ir.icmp("ult", lwid, str(sp_k)), "i1")
    ir.emit(f"  br i1 {is_kw}, label %kw_ent, label %sm_s\nkw_ent:")

    t_a = ir.ilshr(lane, "2")
    rg = ir.iand(lane, "3")
    r_loc4 = ir.ishl(rg, "2")
    r_ag4 = ir.iadd(r_base, r_loc4)
    r_ok4 = ir.icmp("slt", r_ag4, R_max)
    ap_col4 = ir.zext64(ir.iadd(p_off, r_ag4))
    ad_col4 = ir.zext64(ir.iadd(pd_off, r_ag4))

    a_sm_base = ir.iadd(sm_off, str(sp_k * 512))
    a_wb = ir.iadd(a_sm_base, ir.imul(lwid, str(16 * pad_a)))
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

    i_init = ir.ishl(lwid, "3")
    i_step = str(sp_k * 8)
    ir.emit("  br label %klp\nklp:")
    i0 = ir.tmp("i0"); i0n = ir.tmp("i0n")
    c0_p = ir.tmp("c0p"); c0_n = ir.tmp("c0n")
    c1_p = ir.tmp("c1p"); c1_n = ir.tmp("c1n")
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
    w_sbase = ir.iadd(sm_off, ir.ishl(lwid, "9"))
    for g in range(4):
        m_i = kb if g == 0 else ir.iadd(kb, str(4 * g))
        row_s = ir.iadd(w_sbase, ir.iadd(ir.ishl(m_i, "5"), n2))
        st_s2(row_s, c0_f[2 * g], c0_f[2 * g + 1])
        st_s2(ir.iadd(row_s, "16"), c1_f[2 * g], c1_f[2 * g + 1])
    ir.emit("  br label %sm_s\nsm_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {t_ok}, label %red_go, label %done\nred_go:")
    fwd_base = ir.sel(is_w0, str(WTH_W0), ir.sel(is_w1, str(WTH_W1), str(WTH_W2), "i32"), "i32")
    trn_base = ir.sel(is_w0, str(WTH_W0T), ir.sel(is_w1, str(WTH_W1T), str(WTH_W2T), "i32"), "i32")
    ty = lwid
    tx = lane
    row = ir.iadd(r_base, ty)
    col = ir.iadd(c_base, tx)
    sm_ltid = ir.iadd(sm_off, ltid)
    vs = [ir.ld_s(sm_ltid if gi == 0 else ir.iadd(sm_ltid, str(gi * 512))) for gi in range(sp_k)]
    while len(vs) > 1:
        vs = [ir.fadd(vs[k], vs[k + 1]) for k in range(0, len(vs), 2)]
    tot = vs[0]
    ok_r = ir.icmp("slt", row, R_max)
    ir.emit(f"  br i1 {ok_r}, label %ad_go_0, label %done\nad_go_0:")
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
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), 1024, smem_bytes


def _build_k7_k2_v4_ir(unroll_te: bool = True) -> Tuple[str, int]:
    """Build K=2 `k7` IR with full early preload (W0/W1/TE/m/v/pf[SW,T0,T1,A,B]/ro_acc) BEFORE `%bar_gen` wait
    + exact K=2 64-float `rad_acc` mask AFTER wait (skips 75% dead traffic)."""
    k7_0, _, _ = _emit_k7_v8_k2("tr_k7_tmp", n_ro_str=1, adam_only=True)
    k7_ir, sm_b = _patch_k7_smem_mv(k7_0, True)
    sm_f = sm_b // 4
    k7_ir = _patch_k7_fast_ro16(k7_ir)
    k7_ir, sm_f = _patch_k7_preload_te_mv(k7_ir, sm_f)
    k7_ir = _patch_k7_static_tbl(k7_ir, 2)
    k7_ir = _patch_k7_unroll_w1(_patch_k7_unroll_w0(k7_ir, 2), 2)
    if unroll_te:
        k7_ir = _patch_k7_unroll_te(k7_ir, 2)
    k7_ir = _patch_k7_pf2_bst4_ks4(k7_ir, 2)

    k7_ir = k7_ir.replace(
        "i32 %n_stripes)",
        "i32 %n_stripes, ptr addrspace(1) %bar_gen, i32 %gen_want)",
        1,
    )

    tid_v = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", k7_ir).group(1)
    P_v = re.search(r"  (%\S+) = mul i32 %K, %K", k7_ir).group(1)

    # Patch 1: `k7_b1` early preload of theta/adam_m/adam_v[0..975] + ro_acc[0..39] BEFORE bar_wait
    m_b1 = re.search(r"(b1_go:\n)(.*?)(b0_start:\n)", k7_ir, re.S)
    assert m_b1, "b1_go..b0_start not found"
    b1_body = m_b1.group(2)
    i_roc = b1_body.index("b1_roc:\n")
    b1_rad_part = b1_body[:i_roc]
    b1_roc_part = b1_body[i_roc:]
    i_rad_lbl = b1_rad_part.index("b1_rad:\n")
    b1_rad_inner = b1_rad_part[i_rad_lbl:]

    b1_rad_inner, n_m = re.subn(
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %adam_m, i64 %\S+\n"
        r"  (%\S+) = load <4 x float>, ptr addrspace\(1\) \1, align 16",
        f"  %b1sm_mi = add nuw nsw i32 976, {tid_v}\n"
        f"  %b1sm_mp = getelementptr float, ptr addrspace(3) @global_smem, i32 %b1sm_mi\n"
        f"  \\2 = load <4 x float>, ptr addrspace(3) %b1sm_mp, align 16",
        b1_rad_inner, count=1,
    )
    b1_rad_inner, n_v = re.subn(
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %adam_v, i64 %\S+\n"
        r"  (%\S+) = load <4 x float>, ptr addrspace\(1\) \1, align 16",
        f"  %b1sm_vi = add nuw nsw i32 1952, {tid_v}\n"
        f"  %b1sm_vp = getelementptr float, ptr addrspace(3) @global_smem, i32 %b1sm_vi\n"
        f"  \\2 = load <4 x float>, ptr addrspace(3) %b1sm_vp, align 16",
        b1_rad_inner, count=1,
    )
    b1_rad_inner, n_t = re.subn(
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %theta, i64 %\S+\n"
        r"  (%\S+) = load <4 x float>, ptr addrspace\(1\) \1, align 16",
        f"  %b1sm_tp = getelementptr float, ptr addrspace(3) @global_smem, i32 {tid_v}\n"
        f"  \\2 = load <4 x float>, ptr addrspace(3) %b1sm_tp, align 16",
        b1_rad_inner, count=1,
    )
    assert n_m == 1 and n_v == 1 and n_t == 1, f"b1 smem patch failed: {n_m},{n_v},{n_t}"

    b1_roc_pre = b1_roc_part.replace("label %done", "label %b1_pre_join")
    sub_b1 = MtgpuIR("b1pre")
    sub_b1.begin_kernel("b1pre", [], maxntidx=1024)
    sub_b1._id = 410000
    sub_b1.emit(f"  br i1 {sub_b1.icmp('ult', tid_v, '244')}, label %b1_pl_th, label %b1_pl_h1\nb1_pl_th:")
    o4 = sub_b1.ishl(tid_v, "2")
    o4_64 = sub_b1.zext64(o4)
    for ptr, sb in (("%theta", 0), ("%adam_m", 976), ("%adam_v", 1952)):
        gp = sub_b1.tmp("gp"); gv = sub_b1.tmp("gv"); sp = sub_b1.tmp("sp")
        sub_b1.emit(
            f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {o4_64}\n"
            f"  {gv} = load <4 x float>, ptr addrspace(1) {gp}, align 16\n"
            f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {o4 if sb == 0 else sub_b1.iadd(str(sb), o4)}\n"
            f"  store <4 x float> {gv}, ptr addrspace(3) {sp}, align 16"
        )
    sub_b1.emit("  br label %b1_pre_join\nb1_pl_h1:")
    sub_b1.emit(f"  br i1 {sub_b1.icmp('uge', tid_v, '976')}, label %b1_roc, label %b1_pre_join")
    sub_b1.end_kernel()
    b1_pre_hdr = sub_b1.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"

    b1_bar_snip = (
        "b1_pre_join:\n"
        f"  %b1_t0 = icmp eq i32 {tid_v}, 0\n"
        "  br i1 %b1_t0, label %b1_sp, label %b1_ws\n"
        "b1_sp:\n"
        "  %b1_gv = atomicrmw add ptr addrspace(1) %bar_gen, i32 0 monotonic, align 4\n"
        "  %b1_ok = icmp sge i32 %b1_gv, %gen_want\n"
        "  br i1 %b1_ok, label %b1_ws, label %b1_sp\n"
        "b1_ws:\n"
        "  tail call void @llvm.musa.syncthreads.lm()\n"
        f"  %b1_dor = icmp ult i32 {tid_v}, 976\n"
        "  br i1 %b1_dor, label %b1_rad, label %done\n"
    )
    new_b1 = "b1_go:\n" + b1_pre_hdr + b1_roc_pre + b1_bar_snip + b1_rad_inner
    k7_ir = k7_ir[:m_b1.start()] + new_b1 + k7_ir[m_b1.start(3):]

    # Patch 2: `k7_b0` early preload of W0/W1/SW/TE/ro_acc/m/v + pf[T0,T1,A,B] BEFORE bar_wait
    m_b0 = re.search(r"(b0_start:\n)(.*?)(p0_pf:\n)(.*?)(s1_sync:\n)", k7_ir, re.S)
    assert m_b0, "b0_start..p0_pf..s1_sync not found"
    b0_lo = m_b0.group(2)
    b0_pf = m_b0.group(4)

    b0_lo_new = b0_lo.replace("label %s1_sync", "label %b0_bar").replace("label %p0_pf", "label %p0_pf_pre", 1)

    sub_b0 = MtgpuIR("b0pre")
    sub_b0.begin_kernel("b0pre", [], maxntidx=1024)
    sub_b0._id = 420000
    t_pf0 = sub_b0.isub(tid_v, "768")
    sub_b0.emit(f"  br i1 {sub_b0.icmp('ult', t_pf0, '64')}, label %pf_pre_c, label %pf_pre_ab_chk\npf_pre_c:")
    hi0 = sub_b0.icmp("uge", t_pf0, "32")
    loc4 = sub_b0.ishl(sub_b0.iand(t_pf0, "31"), "2")
    pp0 = sub_b0.ilshr(loc4, "3")
    sub_b0.emit(f"  br i1 {sub_b0.icmp('slt', pp0, P_v)}, label %pf_pre_ld, label %b0_bar\npf_pre_ld:")
    gp_t = sub_b0.tmp("gpt"); gv_t = sub_b0.tmp("gvt"); sp_t = sub_b0.tmp("spt")
    pf_off = sub_b0.iadd(sub_b0.sel(hi0, str(PF_OFF_T1), str(PF_OFF_T0), "i64"), sub_b0.zext64(loc4), "i64")
    sub_b0.emit(
        f"  {gp_t} = getelementptr float, ptr addrspace(1) %pf, i64 {pf_off}\n"
        f"  {gv_t} = load <4 x float>, ptr addrspace(1) {gp_t}, align 16\n"
        f"  {sp_t} = getelementptr float, ptr addrspace(3) @global_smem, i32 {sub_b0.iadd('256', sub_b0.ishl(t_pf0, '2'))}\n"
        f"  store <4 x float> {gv_t}, ptr addrspace(3) {sp_t}, align 16\n"
        "  br label %b0_bar"
    )
    sub_b0.end_kernel()
    p0_pre_snip = "p0_pf_pre:\n" + sub_b0.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"

    ab_pre_snip = (
        "pf_pre_ab_chk:\n"
        f"  %pab_i = sub i32 {t_pf0}, 64\n"
        "  %pab_ok = icmp ult i32 %pab_i, 96\n"
        "  br i1 %pab_ok, label %pf_pre_ab, label %b0_bar\n"
        "pf_pre_ab:\n"
        "  %pab_isb = icmp uge i32 %pab_i, 48\n"
        "  %pab_loc = select i1 %pab_isb, i32 48, i32 0\n"
        "  %pab_r = sub nuw nsw i32 %pab_i, %pab_loc\n"
        "  %pab_o4 = shl nuw nsw i32 %pab_r, 2\n"
        "  %pab_o64 = zext i32 %pab_o4 to i64\n"
        f"  %pab_gb = select i1 %pab_isb, i64 {PF_OFF_B}, i64 {PF_OFF_A}\n"
        "  %pab_gi = add nuw nsw i64 %pab_gb, %pab_o64\n"
        "  %pab_gp = getelementptr float, ptr addrspace(1) %pf, i64 %pab_gi\n"
        "  %pab_gv = load <4 x float>, ptr addrspace(1) %pab_gp, align 16\n"
        "  %pab_sb = select i1 %pab_isb, i32 832, i32 640\n"
        "  %pab_si = add nuw nsw i32 %pab_sb, %pab_o4\n"
        "  %pab_sp = getelementptr float, ptr addrspace(3) @global_smem, i32 %pab_si\n"
        "  store <4 x float> %pab_gv, ptr addrspace(3) %pab_sp, align 16\n"
        "  br label %b0_bar\n"
    )

    # K=2 exact 64-float `rad_acc` mask: only `tpf in 0..31` and `128..159` (`(tid & 127) < 32`) are live for P=4!
    b0_bar_snip = (
        "b0_bar:\n"
        f"  %b0_t0 = icmp eq i32 {tid_v}, 0\n"
        "  br i1 %b0_t0, label %b0_sp, label %b0_ws\n"
        "b0_sp:\n"
        "  %b0_gv = atomicrmw add ptr addrspace(1) %bar_gen, i32 0 monotonic, align 4\n"
        "  %b0_ok = icmp sge i32 %b0_gv, %gen_want\n"
        "  br i1 %b0_ok, label %b0_ws, label %b0_sp\n"
        "b0_ws:\n"
        "  tail call void @llvm.musa.syncthreads.lm()\n"
        f"  %b0_is_pf0 = icmp uge i32 {tid_v}, 768\n"
        f"  %b0_pfm = and i32 {tid_v}, 127\n"
        "  %b0_pfok = icmp ult i32 %b0_pfm, 32\n"
        "  %b0_is_pf = and i1 %b0_is_pf0, %b0_pfok\n"
        "  br i1 %b0_is_pf, label %p0_pf, label %s1_sync\n"
    )

    bp4_i = re.search(r"  (%\S+) = shl i32 %\S+, 2\n  %\S+ = zext i32 \1 to i64\n  %\S+ = add i64 976,", b0_pf).group(1)
    b0_pf_new, n_tv = re.subn(
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %pf, i64 %\S+\n"
        r"  (%\S+) = load <4 x float>, ptr addrspace\(1\) \1, align 16",
        f"  %tvs_i = add nuw nsw i32 256, {bp4_i}\n"
        f"  %tvs_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %tvs_i\n"
        f"  \\2 = load <4 x float>, ptr addrspace(3) %tvs_p, align 16",
        b0_pf, count=1,
    )
    assert n_tv == 1, f"p0_bl tv4 SMEM replace failed: {n_tv}"

    new_b0 = "b0_start:\n" + b0_lo_new + p0_pre_snip + ab_pre_snip + b0_bar_snip + "p0_pf:\n" + b0_pf_new + "s1_sync:\n"
    k7_ir = k7_ir[:m_b0.start()] + new_b0 + k7_ir[m_b0.end():]

    # In `bh_b:`, read preloaded PF_OFF_A / PF_OFF_B from SMEM[640+tid] & SMEM[832+tid]
    i_bhb = k7_ir.index("bh_b:\n")
    i_w1c = k7_ir.index("w1_c:\n", i_bhb)
    seg_bh = k7_ir[i_bhb:i_w1c]
    seg_bh, n_a = re.subn(
        rf"  (%\S+) = add i64 {PF_OFF_A}, %\S+\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %pf, i64 \1\n"
        r"  (%\S+) = load float, ptr addrspace\(1\) \2, align 4",
        f"  %bha_i = add nuw nsw i32 640, {tid_v}\n"
        f"  %bha_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %bha_i\n"
        f"  \\3 = load float, ptr addrspace(3) %bha_p, align 4",
        seg_bh, count=1,
    )
    seg_bh, n_b = re.subn(
        rf"  (%\S+) = add i64 {PF_OFF_B}, %\S+\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %pf, i64 \1\n"
        r"  (%\S+) = load float, ptr addrspace\(1\) \2, align 4",
        f"  %bhb_i = add nuw nsw i32 832, {tid_v}\n"
        f"  %bhb_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %bhb_i\n"
        f"  \\3 = load float, ptr addrspace(3) %bhb_p, align 4",
        seg_bh, count=1,
    )
    assert n_a == 1 and n_b == 1, f"bh_b A/B smem replace failed: {n_a},{n_b}"
    k7_ir = k7_ir[:i_bhb] + seg_bh + k7_ir[i_w1c:]
    return k7_ir, sm_f * 4


def emit_tr_k6tc16_k57_v4(fn_name: str = "tr_k6tc16_k57_v4") -> Tuple[str, int, int]:
    """Pure-Spatial `G=56` 1024t fused `k6_tc_h16` (26 dedicated SMs, spillover up to 54) + `k5m_dual1024` (26 SMs)
    + `k5v` (2 SMs) + early-preload `k7_v4` (K=2, 46 args)."""
    k6_ir, k6_bx, k6_sm = emit_tr_k6_tc_h16_v10("tr_k6_t", use_optsize=True)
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

    all_decls = sorted(d6 | d7 | d5m | d5v | {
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
        "done:",
        "  ret void",
        "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    return "\n".join(lines) + "\n", 1024, smem_max


def emit_tr_k57_v12_k2_ute(fn_name: str = "tr_k57_v12_k2_ute") -> Tuple[str, int, int]:
    """55-block 1024t standalone `k57` for `K=2, n_ro=1` with `unroll_te=True` (24 args)."""
    k7_ir, k7_sm = _build_k7_v10_ir(2, 1, unroll_te=True)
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
