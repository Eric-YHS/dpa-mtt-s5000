#!/usr/bin/env python3
"""Stage-1 v18 Self-Contained Dual-Track Merged MTGPU Kernels (MTT S5000 `mp_31`, 0B Spill, 0 UB, ZERO C++ Changes).

Merges B2 + `node2` Stage-1 v18 breakthroughs (all 8 upgraded kernels verified 0B local spill, 0 UB, 0 membar.gl,
0 fence.acq, 5/5 clean 2-engine ABBA wins on real B2 silicon):
  1. `emit_tr_step_a08_n8_v18`        (`tr_step_a08_n8_v13`,       89r/0B/92.65KB, 1024t, 37888B):
     Direct L2 `%bm/%bmd` `k6` + `ang44_preld` + `wT P1` + `m2_pa_2grp` + `_pa_ld4` + `k4wb384` + `bar20`
     + `pd2_x1_ld4` + `pb1_a2_const8_ld4` + `drop_un2d` + `narrow_indices_v2`.
  2. `emit_tr_k2a_tc_h16_h4_v18`      (`tr_k2a_tc_h16_h4`,         27r/0B/ 2.73KB,  384t, 14528B):
     Vectorized `s2a` `4 x ld_s2_i` + `4 x st_s2` (align 8) + `narrow_indices_v2`.
  3. `emit_tr_m2_k4_m4_s16_v18`       (`tr_m2_k4_m4_s16`,          61r/0B/39.30KB,  768t, 27136B):
     `patch_m4_pa_2grp` (-49.4% edge loads) + `wT P1` (`m2+m4`) + `_pa_ld4` + `pd2_x1_ld4` + `pb2_w4_post_ld4`
     + `pb1_a2_const8_ld4` + `k4_wb_3t_ld4` + `minsize`.
  4. `emit_tr_k6_tc_h16_5cta_h4_v18`  (`tr_k6_tc_h16_5cta_h4`,     57r/0B/ 8.29KB,  384t, 19264B):
     `patch_k6_5cta_rbf_offload` (`128t x ld_g4`) + `patch_s1_ang_4x4(has_asm_fence=False)` + `narrow_indices_v2`.
  5. `emit_tr_k2a12_m2_k4_m4_s1_pf0_v18` (`tr_k2a12_m2_k4_m4_s1_pf0`, 68r/0B/45.32KB, 768t, 27136B):
     `m2_pa_2grp` + `wT P1` (`m2+m4`) + `_pa_ld4` + `pd2_x1_ld4` + `pb2_w4_post_ld4` + `pb1_a2_const8_ld4` + `minsize`.
  6. `emit_tr_k6tc16_k57_v18`         (`tr_k6tc16_k57_v4`,         92r/0B/24.87KB, 1024t, 50944B):
     `n_5m=15` (`39 k6 : 15 k5m`) + `patch_k6_5cta_rbf_offload` + `patch_s1_ang_4x4(has_asm_fence=False)`.
  7. `emit_tr_step_g06_n36_v18`       (`tr_step_g06_n36_v13`,      89r/0B/75.83KB, 1024t, 58624B):
     `wT P1` (`m2+m4`) + `_pa_ld4` + `pd2_x1_ld4` + `pb2_w4_post_ld4` + `pb1_a2_const8_ld4` + `k4_wb_3t_ld4`.
  8. `tr_k57_v11_k3_r16_ao` reuses `emit_tr_k57_v17_k3_r16_ao` with v18 `llc` flags (`noCC, noBR, FR, PR, L1P, LH, CFAB, LDLMS`).
"""
from __future__ import annotations

import re
from types import FunctionType
from typing import Tuple

from mtgpu_ir import MtgpuIR, f32_lit
from emit_readout_mubin import S3
from emit_train_part1 import HEC_DG, HEC_DRBF, HEC_G, HEC_RBF
from emit_train_v10 import _add_optsize
import emit_train_v15 as ev15
import emit_train_v16 as ev16
import emit_train_v17_b2 as ev17b2

_SYNC = "  tail call void @llvm.musa.syncthreads.lm()\n"


# ==============================================================================
# Part 1: Self-Contained Bit-Exact Vectorization & Scheduling IR Patches
# ==============================================================================

def patch_pa_ld4(m_ir: str) -> str:
    """Vectorize `m2`/`m4` `pa_r1` 8x scalar SMEM loads (`192 + 8*tid`, 16B aligned) -> 2x `load <4 x float>, align 16`."""
    i0 = m_ir.index("pa_r1:\n")
    i1 = m_ir.index("pa_r1_st:\n", i0)
    part = m_ir[i0:i1]
    loads = re.findall(r"^  (%\S+) = load float, ptr addrspace\(3\) (%\S+), align 4$", part, re.M)
    assert len(loads) == 8, f"expected 8 scalar loads in pa_r1, got {len(loads)}"
    for idx, (val, ptr) in enumerate(loads):
        repl = ""
        if idx % 4 == 0:
            repl = f"  %pa_vec{idx // 4} = load <4 x float>, ptr addrspace(3) {ptr}, align 16\n"
        repl += f"  {val} = extractelement <4 x float> %pa_vec{idx // 4}, i32 {idx % 4}"
        old = f"  {val} = load float, ptr addrspace(3) {ptr}, align 4"
        assert part.count(old) == 1
        part = part.replace(old, repl, 1)
    return m_ir[:i0] + part + m_ir[i1:]


def patch_m4_pd2_x1_ld4(ir_s: str) -> str:
    """Replace 28 scalar SMEM loads in `m4` `pd2_x1:` with 7 16B-aligned `<4 x float>` loads (exact IEEE fadd order)."""
    i0 = ir_s.index("pd2_x1:\n")
    i1 = ir_s.index("  br label %done\n", i0)
    blk = ir_s[i0:i1]
    m_shl = re.search(r"  (%\S+) = shl i32 (%\S+), 2\n", blk)
    m_an = re.search(r"  (%\S+) = and i32 %\S+, 3\n", blk)
    assert m_shl and m_an, "pd2_x1 shl/an not found"
    shl_v, an_v = m_shl.group(1), m_an.group(1)

    pat_trip = re.compile(
        r"  %\S+ = add i32 (\d+), " + re.escape(shl_v) + r"\n"
        r"  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 %\S+\n"
        r"  (%\S+) = load float, ptr addrspace\(3\) %\S+, align 4\n"
        r"  %\S+ = add i32 (\d+), " + re.escape(shl_v) + r"\n"
        r"  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 %\S+\n"
        r"  (%\S+) = load float, ptr addrspace\(3\) %\S+, align 4\n"
        r"  (%\S+) = fadd float \2, \4\n"
        r"  %\S+ = add i32 (\d+), " + re.escape(shl_v) + r"\n"
        r"  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 %\S+\n"
        r"  (%\S+) = load float, ptr addrspace\(3\) %\S+, align 4\n"
        r"  (%\S+) = fadd float \5, \7\n"
    )
    trips = list(pat_trip.finditer(blk))
    assert len(trips) == 8, f"expected 8 triples in pd2_x1, got {len(trips)}"
    fa_names = [m.group(8) for m in trips]
    expected_bases = [
        (192, 216, 240), (193, 217, 241), (194, 218, 242), (195, 219, 243),
        (204, 228, 252), (205, 229, 253), (206, 230, 254), (207, 231, 255),
    ]
    for m, exp in zip(trips, expected_bases):
        assert (int(m.group(1)), int(m.group(3)), int(m.group(6))) == exp

    vec_triples = (
        f"  %px1_i192 = add nuw nsw i32 192, {shl_v}\n"
        f"  %px1_p192 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i192\n"
        f"  %px1_v192 = load <4 x float>, ptr addrspace(3) %px1_p192, align 16\n"
        f"  %px1_i216 = add nuw nsw i32 216, {shl_v}\n"
        f"  %px1_p216 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i216\n"
        f"  %px1_v216 = load <4 x float>, ptr addrspace(3) %px1_p216, align 16\n"
        f"  %px1_i240 = add nuw nsw i32 240, {shl_v}\n"
        f"  %px1_p240 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i240\n"
        f"  %px1_v240 = load <4 x float>, ptr addrspace(3) %px1_p240, align 16\n"
        f"  %px1_s0a = fadd <4 x float> %px1_v192, %px1_v216\n"
        f"  %px1_s0  = fadd <4 x float> %px1_s0a, %px1_v240\n"
        f"  {fa_names[0]} = extractelement <4 x float> %px1_s0, i32 0\n"
        f"  {fa_names[1]} = extractelement <4 x float> %px1_s0, i32 1\n"
        f"  {fa_names[2]} = extractelement <4 x float> %px1_s0, i32 2\n"
        f"  {fa_names[3]} = extractelement <4 x float> %px1_s0, i32 3\n"
        f"  %px1_i204 = add nuw nsw i32 204, {shl_v}\n"
        f"  %px1_p204 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i204\n"
        f"  %px1_v204 = load <4 x float>, ptr addrspace(3) %px1_p204, align 16\n"
        f"  %px1_i228 = add nuw nsw i32 228, {shl_v}\n"
        f"  %px1_p228 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i228\n"
        f"  %px1_v228 = load <4 x float>, ptr addrspace(3) %px1_p228, align 16\n"
        f"  %px1_i252 = add nuw nsw i32 252, {shl_v}\n"
        f"  %px1_p252 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i252\n"
        f"  %px1_v252 = load <4 x float>, ptr addrspace(3) %px1_p252, align 16\n"
        f"  %px1_s1a = fadd <4 x float> %px1_v204, %px1_v228\n"
        f"  %px1_s1  = fadd <4 x float> %px1_s1a, %px1_v252\n"
        f"  {fa_names[4]} = extractelement <4 x float> %px1_s1, i32 0\n"
        f"  {fa_names[5]} = extractelement <4 x float> %px1_s1, i32 1\n"
        f"  {fa_names[6]} = extractelement <4 x float> %px1_s1, i32 2\n"
        f"  {fa_names[7]} = extractelement <4 x float> %px1_s1, i32 3\n"
    )
    blk = blk[: trips[0].start()] + vec_triples + blk[trips[-1].end() :]

    pat_56 = re.compile(
        r"  %\S+ = shl i32 " + re.escape(an_v) + r", 2\n"
        r"  %\S+ = add i32 %\S+, (\d)\n"
        r"  %\S+ = add i32 5600, %\S+\n"
        r"  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 %\S+\n"
        r"  (%\S+) = load float, ptr addrspace\(3\) %\S+, align 4\n"
    )
    m56 = list(pat_56.finditer(blk))
    assert len(m56) == 4 and [int(m.group(1)) for m in m56] == [0, 1, 2, 3]
    c_names = [m.group(2) for m in m56]
    vec_56 = (
        f"  %px1_an4 = shl nuw nsw i32 {an_v}, 2\n"
        f"  %px1_i56 = add nuw nsw i32 5600, %px1_an4\n"
        f"  %px1_p56 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i56\n"
        f"  %px1_v56 = load <4 x float>, ptr addrspace(3) %px1_p56, align 16\n"
        f"  {c_names[0]} = extractelement <4 x float> %px1_v56, i32 0\n"
        f"  {c_names[1]} = extractelement <4 x float> %px1_v56, i32 1\n"
        f"  {c_names[2]} = extractelement <4 x float> %px1_v56, i32 2\n"
        f"  {c_names[3]} = extractelement <4 x float> %px1_v56, i32 3\n"
    )
    blk = blk[: m56[0].start()] + vec_56 + blk[m56[-1].end() :]
    return ir_s[:i0] + blk + ir_s[i1:]


def patch_m4_pb2_w4_post_ld4(ir_s: str) -> str:
    """Vectorize 20 scalar SMEM loads (`5804..5813`, `5884..5893`) inside post-`no_b222_T` `pb2_w4:` -> 4 `<4xf32>` + 2 `<2xf32>`."""
    seq = list(range(5804, 5814)) + list(range(5884, 5894))
    pat_str = "".join(
        rf"  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 {idx}\n"
        rf"  (%\S+) = load float, ptr addrspace\(3\) %\S+, align 4\n"
        for idx in seq
    )
    m = re.search(pat_str, ir_s)
    assert m, "pb2_w4 20 loads not found"
    mp = {idx: m.group(k + 1) for k, idx in enumerate(seq)}
    rep = []
    for base in (5804, 5884):
        for off, w, al in ((0, 4, 16), (4, 4, 16), (8, 2, 8)):
            idx = base + off
            rep.append(f"  %pw4_p{idx} = getelementptr float, ptr addrspace(3) @global_smem, i32 {idx}\n")
            rep.append(f"  %pw4_v{idx} = load <{w} x float>, ptr addrspace(3) %pw4_p{idx}, align {al}\n")
            for k in range(w):
                rep.append(f"  {mp[idx + k]} = extractelement <{w} x float> %pw4_v{idx}, i32 {k}\n")
    return ir_s[: m.start()] + "".join(rep) + ir_s[m.end() :]


def patch_pb1_a2_const8_ld4(ir_s: str) -> str:
    """Vectorize 8 contiguous scalar SMEM loads (`5344..5351` in `m2`, `5632..5639` in `m4`) inside `pb1_a2:` -> 2 `<4xf32>`."""
    out = ir_s
    for base, tag in ((5344, "p2a2"), (5632, "p4a2")):
        seq = [base, base + 2, base + 4, base + 6, base + 1, base + 3, base + 5, base + 7]
        pat_str = "".join(
            rf"  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 {idx}\n"
            rf"  (%\S+) = load float, ptr addrspace\(3\) %\S+, align 4\n"
            for idx in seq
        )
        m = re.search(pat_str, out)
        assert m, f"pb1_a2 const8 base={base} not found"
        mp = {idx: m.group(k + 1) for k, idx in enumerate(seq)}
        rep = [
            f"  %{tag}_p0 = getelementptr float, ptr addrspace(3) @global_smem, i32 {base}\n",
            f"  %{tag}_v0 = load <4 x float>, ptr addrspace(3) %{tag}_p0, align 16\n",
            f"  %{tag}_p1 = getelementptr float, ptr addrspace(3) @global_smem, i32 {base + 4}\n",
            f"  %{tag}_v1 = load <4 x float>, ptr addrspace(3) %{tag}_p1, align 16\n",
        ]
        for k in range(4):
            rep.append(f"  {mp[base + k]} = extractelement <4 x float> %{tag}_v0, i32 {k}\n")
        for k in range(4):
            rep.append(f"  {mp[base + 4 + k]} = extractelement <4 x float> %{tag}_v1, i32 {k}\n")
        out = out[: m.start()] + "".join(rep) + out[m.end() :]
    return out


def patch_k4_wb_3t_ld4(k4_ir: str) -> str:
    """Replace 1-thread 36-scalar-load `wb:` in `emit_tr_k4_atom_force_v(384, with_scalars=False)` with 3-thread `<4xf32>` SIMD."""
    m = re.search(
        r"(red_s:\n  tail call void @llvm\.musa\.syncthreads\.lm\(\)\n)"
        r"  %\S+ = icmp eq i32 (%\S+), 0\n"
        r"  br i1 %\S+, label %wb, label %done\n"
        r"wb:\n(.*?)  br label %done\ndone:",
        k4_ir, re.S,
    )
    assert m, "k4 red_s..wb..done not found"
    tid_v = m.group(2)
    wb_body = m.group(3)
    a64_v = re.search(r"  (%\S+) = mul i64 (%\S+), 3\n", wb_body).group(2)
    pf_v = "%pf_w" if "%pf_w" in wb_body else "%pf"
    v_ptr = "%v_out" if "%v_out" in wb_body else "%v"

    new_wb = (
        f"{m.group(1)}"
        f"  %kwb_ok = icmp ult i32 {tid_v}, 3\n"
        f"  br i1 %kwb_ok, label %wb, label %done\n"
        f"wb:\n"
        f"  %kwb_nf = sitofp i32 %N to float\n"
        f"  %kwb_num = fmul float 0xC000000000000000, {pf_v}\n"
        f"  %kwb_den = fmul float 0x4008000000000000, %kwb_nf\n"
        f"  %kwb_sc = fdiv arcp float %kwb_num, %kwb_den\n"
        f"  %kwb_c12 = mul nuw nsw i32 {tid_v}, 12\n"
        f"  %kwb_b0 = add nuw nsw i32 64, %kwb_c12\n"
        f"  %kwb_p0 = getelementptr float, ptr addrspace(3) @global_smem, i32 %kwb_b0\n"
        f"  %kwb_v0 = load <4 x float>, ptr addrspace(3) %kwb_p0, align 16\n"
        f"  %kwb_b1 = add nuw nsw i32 68, %kwb_c12\n"
        f"  %kwb_p1 = getelementptr float, ptr addrspace(3) @global_smem, i32 %kwb_b1\n"
        f"  %kwb_v1 = load <4 x float>, ptr addrspace(3) %kwb_p1, align 16\n"
        f"  %kwb_b2 = add nuw nsw i32 72, %kwb_c12\n"
        f"  %kwb_p2 = getelementptr float, ptr addrspace(3) @global_smem, i32 %kwb_b2\n"
        f"  %kwb_v2 = load <4 x float>, ptr addrspace(3) %kwb_p2, align 16\n"
        f"  %kwb_s01 = fadd <4 x float> %kwb_v0, %kwb_v1\n"
        f"  %kwb_s4  = fadd <4 x float> %kwb_s01, %kwb_v2\n"
        f"  %kwb_e0 = extractelement <4 x float> %kwb_s4, i32 0\n"
        f"  %kwb_e1 = extractelement <4 x float> %kwb_s4, i32 1\n"
        f"  %kwb_e2 = extractelement <4 x float> %kwb_s4, i32 2\n"
        f"  %kwb_e3 = extractelement <4 x float> %kwb_s4, i32 3\n"
        f"  %kwb_s0 = fadd float %kwb_e0, %kwb_e1\n"
        f"  %kwb_s1 = fadd float %kwb_e2, %kwb_e3\n"
        f"  %kwb_f  = fadd float %kwb_s0, %kwb_s1\n"
        f"  %kwb_a3 = mul i64 {a64_v}, 3\n"
        f"  %kwb_c64 = zext i32 {tid_v} to i64\n"
        f"  %kwb_gi = add i64 %kwb_a3, %kwb_c64\n"
        f"  %kwb_fp = getelementptr float, ptr addrspace(1) %f_true, i64 %kwb_gi\n"
        f"  %kwb_ft = load float, ptr addrspace(1) %kwb_fp, align 4\n"
        f"  %kwb_df = fsub float %kwb_f, %kwb_ft\n"
        f"  %kwb_vo = fmul float %kwb_sc, %kwb_df\n"
        f"  %kwb_vp = getelementptr float, ptr addrspace(1) {v_ptr}, i64 %kwb_gi\n"
        f"  store float %kwb_vo, ptr addrspace(1) %kwb_vp, align 4\n"
        f"  br label %done\ndone:"
    )
    return k4_ir[: m.start()] + new_wb + k4_ir[m.end() :]


def patch_k4_fast_wb_base(k4_ir: str, smem_base: int = 384) -> str:
    """Replace `k4` `tid==0` serial 36-load `wb` with 3-thread `3 x ld_s4` (`smem_base=384` for `_emit_k4_a08_preld`)."""
    s = k4_ir
    marker = "red_s:\n" + _SYNC
    i_wb = s.index(marker)
    i_dn = s.index("done:\n", i_wb)
    tid = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", s).group(1)
    atom = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)", s).group(1)
    a64 = re.search(rf"  (%\S+) = sext i32 {re.escape(atom)} to i64", s).group(1)
    pf_var = "%pf_w_k4" if "%pf_w_k4" in s else "%pf_w"
    ir = MtgpuIR("k4wb3b")
    ir.begin_kernel("k4wb3b", [], maxntidx=384)
    ir._id = 987000
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '3')}, label %wb, label %done\nwb:")
    nf = ir.sitofp32("%N")
    v_coef = ir.fdiv_fast(ir.fmul(f32_lit(-2.0), pf_var), ir.fmul(f32_lit(3.0), nf))
    base_c = ir.iadd(str(smem_base), ir.imul(tid, "12"))

    def ld_s4_sum(b_i: str) -> str:
        p = ir.tmp("p4")
        v = ir.tmp("v4")
        ir.emit(
            f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {b_i}\n"
            f"  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16"
        )
        es = [
            (lambda e: (ir.emit(f"  {e} = extractelement <4 x float> {v}, i32 {k}"), e)[1])(ir.tmp("e"))
            for k in range(4)
        ]
        return ir.fadd(ir.fadd(es[0], es[1]), ir.fadd(es[2], es[3]))

    tot = ir.fadd(ir.fadd(ld_s4_sum(base_c), ld_s4_sum(ir.iadd(base_c, "4"))), ld_s4_sum(ir.iadd(base_c, "8")))
    a3 = ir.iadd(ir.imul(a64, "3", "i64"), ir.zext64(tid), "i64")
    df = ir.fsub(tot, ir.ld_g("%f_true", a3))
    ir.st_g("%v", a3, ir.fmul(v_coef, df))
    ir.emit("  br label %done")
    ir.end_kernel()
    wb_snip = ir.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return s[: i_wb + len(marker)] + wb_snip + s[i_dn:]


def _patch_a08_k6_direct_bm(k6_ir: str) -> str:
    """Zero-atomic `k6` reading published `%bm/%bmd` directly from L2 (skips `bms_ld`/`bms_sy` copy & sync)."""
    base = ev15._patch_k6_zero_atomic(k6_ir)
    begin = base.index("  %bms_n10 =")
    end = base.index("bms_sy:\n", begin) + len("bms_sy:\n" + _SYNC)
    original = k6_ir.split("wm4_ws:\n" + _SYNC, 1)[1].split("s2_sync:\n", 1)[0]
    assert original.count("ptr addrspace(1) %bm") == 18 and "  %ic_" in original
    return base[:begin] + original + base[base.index("s2_sync:\n", end) :]


def patch_s1_ang_4x4_preld(ir_s: str, has_asm_fence: bool = False) -> str:
    """Branch-free `4+4` parallel `s1_ang` via `shfl_xor 4` for `_emit_k6_1sync_512_preld` (`A08`)."""
    s = ir_s
    i_go = s.index("s1_go:\n")
    i_ang = s.index("s1_ang:\n", i_go)
    i_m = s.index("s1_m:\n", i_ang)
    pre_go = s[i_go:i_ang]
    seg_ang = s[i_ang:i_m]
    m_br = re.search(r"  (%\S+) = icmp ult i32 (%\S+), 4\n  br i1 \1, label %s1_ang, label %s1_m\n$", pre_go)
    assert m_br
    is_o4, o_v = m_br.group(1), m_br.group(2)
    m_phi = re.search(
        r"s1_m:\n  (%\S+) = phi float \[ (%\S+), %s1_go \], \[ (%\S+), %s1_ang \]\n"
        r"  (%\S+) = phi float \[ (%\S+), %s1_go \], \[ (%\S+), %s1_ang \]\n",
        s[i_m:],
    )
    assert m_phi
    bphi_dst, bphi0, _, bphid_dst, bphid0, _ = m_phi.groups()
    is_s1 = re.search(r"  %\S+ = select i1 (%\S+), float 0xBFF0000000000000, float 0x3FF0000000000000", seg_ang).group(1)
    wid_v = re.search(r"  %\S+ = add (?:nuw )?(?:nsw )?i32 6192, (%\S+)", seg_ang).group(1)
    du40 = re.search(r"  (%\S+) = mul (?:nuw )?(?:nsw )?i64 %\S+, 40", pre_go).group(1)
    m_fin = re.findall(r"  (%\S+) = call float @llvm\.fma\.f32\(float (%\S+), float (%\S+), float (%\S+)\)", seg_ang)[-3:]
    chi_v, chi_dot_v = m_fin[0][1], m_fin[1][1]

    sub = MtgpuIR("p44")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("p44", [], maxntidx=512)
    sub._id = 875000
    sgn = sub.sel(is_s1, f32_lit(-1.0), f32_lit(1.0))
    oc = sub.iand(o_v, "3")
    hi4 = sub.icmp("uge", o_v, "4")
    specs = [
        ("24", "8",  "6304", "6192", "6384", "6240", True),
        ("28", "12", "6320", "6208", "6400", "6256", True),
        ("32", "16", "6336", "6224", "6416", "6272", True),
        ("36", "20", "6352", "6288", "6432", "6368", False),
    ]
    Ae, Be = f32_lit(0.0), f32_lit(0.0)
    for k_t, (ch_hi, ch_lo, sb_hi, sb_lo, sbd_hi, sbd_lo, need_sgn) in enumerate(specs):
        if k_t == 2 and has_asm_fence:
            sub.emit('  call void asm sideeffect "", ""()')
        ch_b = sub.sel(hi4, ch_hi, ch_lo, "i32")
        bv_raw = sub.ld_s(sub.iadd(sub.sel(hi4, sb_hi, sb_lo, "i32"), wid_v))
        bd_raw = sub.ld_s(sub.iadd(sub.sel(hi4, sbd_hi, sbd_lo, "i32"), wid_v))
        bv = sub.sel(hi4, bv_raw, sub.fmul(sgn, bv_raw)) if need_sgn else bv_raw
        bd = sub.sel(hi4, bd_raw, sub.fmul(sgn, bd_raw)) if need_sgn else bd_raw
        ci_off = sub.iadd(du40, sub.zext64(sub.iadd(ch_b, oc)), "i64")
        bmv = sub.ld_g("%bm", ci_off)
        bmdv = sub.ld_g("%bmd", ci_off)
        Ae = sub.fma(bmdv, bd, sub.fmul(bmv, bv)) if k_t == 0 else sub.fma(bmdv, bd, sub.fma(bmv, bv, Ae))
        Be = sub.fmul(bmdv, bv) if k_t == 0 else sub.fma(bmdv, bv, Be)
    Ae_tot = sub.fadd(Ae, sub.shfl_xor_f32(Ae, 4))
    Be_tot = sub.fadd(Be, sub.shfl_xor_f32(Be, 4))
    bphi_a = sub.fma(chi_dot_v, Be_tot, sub.fma(chi_v, Ae_tot, bphi0))
    bphid_a = sub.fma(chi_v, Be_tot, bphid0)
    sub.emit(f"  {bphi_dst} = select i1 {is_o4}, float {bphi_a}, float {bphi0}")
    sub.emit(f"  {bphid_dst} = select i1 {is_o4}, float {bphid_a}, float {bphid0}")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return s[: i_go + m_br.start()] + f"  {is_o4} = icmp ult i32 {o_v}, 4\n" + snip + "  br label %s1_m\ns1_m:\n" + s[i_m + m_phi.end() :]


def patch_s1_ang_4x4(ir_s: str, has_asm_fence: bool = False) -> str:
    """Branch-free `4+4` parallel `s1_ang` via `shfl_xor 4` for `emit_tr_k6_tc_h16_5cta_v13` / `_h4_v15` (`A01 L3` & `G64 L2`)."""
    s = ir_s
    i_go = s.index("s1_go:\n")
    i_ang = s.index("s1_ang:\n", i_go)
    i_m = s.index("s1_m:\n", i_ang)
    pre_go = s[i_go:i_ang]
    seg_ang = s[i_ang:i_m]
    m_br = re.search(r"  (%\S+) = icmp ult i32 (%\S+), 4\n  br i1 \1, label %s1_ang, label %s1_m\n$", pre_go)
    assert m_br
    is_o4, o_v = m_br.group(1), m_br.group(2)
    m_phi = re.search(
        r"s1_m:\n  (%\S+) = phi float \[ (%\S+), %s1_go \], \[ (%\S+), %s1_ang \]\n"
        r"  (%\S+) = phi float \[ (%\S+), %s1_go \], \[ (%\S+), %s1_ang \]\n",
        s[i_m:],
    )
    assert m_phi
    bphi_dst, bphi0, _, bphid_dst, bphid0, _ = m_phi.groups()

    m_ud = re.findall(
        r"  %\S+ = call float @llvm\.fma\.f32\(float (%\S+), float (%\S+), float (%\S+)\)\n  %\S+ = fmul float %\S+, (%\S+)",
        seg_ang,
    )
    assert len(m_ud) >= 3
    nr_dot_old = m_ud[0][0]
    m_fn = re.search(rf"  {re.escape(nr_dot_old)} = fneg float (%\S+)", seg_ang)
    r_dot_v = m_fn.group(1) if m_fn else None
    ux0, dvx, inv_r = m_ud[0][1], m_ud[0][2], m_ud[0][3]
    uy0, dvy = m_ud[1][1], m_ud[1][2]
    uz0, dvz = m_ud[2][1], m_ud[2][2]
    is_s1 = re.search(r"  %\S+ = select i1 (%\S+), float 0xBFF0000000000000, float 0x3FF0000000000000", seg_ang).group(1)
    du40 = re.search(r"  (%\S+) = mul (?:nuw )?(?:nsw )?i64 %\S+, 40", pre_go).group(1)
    b2_loads = re.findall(
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %he_b2, i64 (%\S+)\n  (%\S+) = load float, ptr addrspace\(1\) \1, align 4",
        seg_ang,
    )
    assert len(b2_loads) == 5
    m_fin = re.findall(r"  (%\S+) = call float @llvm\.fma\.f32\(float (%\S+), float (%\S+), float (%\S+)\)", seg_ang)[-3:]
    chi_v, chi_dot_v = m_fin[0][1], m_fin[1][1]
    h64 = b2_loads[0][1]
    Eh64 = re.search(r"  (%\S+) = sext i32 %E_half to i64", s).group(1)

    sub = MtgpuIR("ang44")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("ang44", [], maxntidx=512)
    sub._id = 870000
    s3l = f32_lit(S3)
    nr_dot = sub.fneg(r_dot_v) if r_dot_v else nr_dot_old
    udx0 = sub.fmul(sub.fma(nr_dot, ux0, dvx), inv_r)
    udy0 = sub.fmul(sub.fma(nr_dot, uy0, dvy), inv_r)
    udz0 = sub.fmul(sub.fma(nr_dot, uz0, dvz), inv_r)
    sgn = sub.sel(is_s1, f32_lit(-1.0), f32_lit(1.0))
    oc = sub.iand(o_v, "3")
    hi4 = sub.icmp("uge", o_v, "4")
    eh2 = sub.imul("2", Eh64, "i64")
    eh3 = sub.imul("3", Eh64, "i64")
    eh4 = sub.imul("4", Eh64, "i64")
    b2_0 = sub.ld_g("%he_b2", h64)
    b2_1 = sub.ld_g("%he_b2", sub.iadd(Eh64, h64, "i64"))
    b2_2 = sub.ld_g("%he_b2", sub.iadd(eh2, h64, "i64"))
    b2_3 = sub.ld_g("%he_b2", sub.iadd(eh3, h64, "i64"))
    b2_4 = sub.ld_g("%he_b2", sub.iadd(eh4, h64, "i64"))
    db2_0 = sub.fmul(s3l, sub.fma(udx0, uy0, sub.fmul(ux0, udy0)))
    db2_1 = sub.fmul(s3l, sub.fma(udy0, uz0, sub.fmul(uy0, udz0)))
    db2_2 = sub.fmul(f32_lit(3.0), sub.fmul(uz0, udz0))
    db2_3 = sub.fmul(s3l, sub.fma(udx0, uz0, sub.fmul(ux0, udz0)))
    db2_4 = sub.fmul(s3l, sub.fsub(sub.fmul(ux0, udx0), sub.fmul(uy0, udy0)))

    terms = [
        (sub.sel(hi4, "24", "8",  "i32"), sub.sel(hi4, b2_1, sub.fmul(sgn, ux0)), sub.sel(hi4, db2_1, sub.fmul(sgn, udx0))),
        (sub.sel(hi4, "28", "12", "i32"), sub.sel(hi4, b2_2, sub.fmul(sgn, uy0)), sub.sel(hi4, db2_2, sub.fmul(sgn, udy0))),
        (sub.sel(hi4, "32", "16", "i32"), sub.sel(hi4, b2_3, sub.fmul(sgn, uz0)), sub.sel(hi4, db2_3, sub.fmul(sgn, udz0))),
        (sub.sel(hi4, "36", "20", "i32"), sub.sel(hi4, b2_4, b2_0),               sub.sel(hi4, db2_4, db2_0)),
    ]
    Ae, Be = f32_lit(0.0), f32_lit(0.0)
    for k_t, (ch_b, bv, bdv) in enumerate(terms):
        if k_t == 2 and has_asm_fence:
            sub.emit('  call void asm sideeffect "", ""()')
        ci_off = sub.iadd(du40, sub.zext64(sub.iadd(ch_b, oc)), "i64")
        bmv = sub.ld_g("%bm", ci_off)
        bmdv = sub.ld_g("%bmd", ci_off)
        Ae = sub.fma(bmdv, bdv, sub.fmul(bmv, bv)) if k_t == 0 else sub.fma(bmdv, bdv, sub.fma(bmv, bv, Ae))
        Be = sub.fmul(bmdv, bv) if k_t == 0 else sub.fma(bmdv, bv, Be)
    Ae_tot = sub.fadd(Ae, sub.shfl_xor_f32(Ae, 4))
    Be_tot = sub.fadd(Be, sub.shfl_xor_f32(Be, 4))
    bphi_a = sub.fma(chi_dot_v, Be_tot, sub.fma(chi_v, Ae_tot, bphi0))
    bphid_a = sub.fma(chi_v, Be_tot, bphid0)
    sub.emit(f"  {bphi_dst} = select i1 {is_o4}, float {bphi_a}, float {bphi0}")
    sub.emit(f"  {bphid_dst} = select i1 {is_o4}, float {bphid_a}, float {bphid0}")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return s[: i_go + m_br.start()] + f"  {is_o4} = icmp ult i32 {o_v}, 4\n" + snip + "  br label %s1_m\ns1_m:\n" + s[i_m + m_phi.end() :]


def patch_k6_5cta_rbf_offload(ir_s: str) -> str:
    """Offload `hec[RBF/DRBF]` (`128t x ld_g4`) + `he_r` (`16t`) from `tid 0..255` into idle `pl_th` `tid 256..383`."""
    s = ir_s
    tid = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", s).group(1)
    bH = re.search(r"  (%\S+) = shl (?:nuw )?(?:nsw )?i32 %\S+, 4\n", s).group(1)
    lt = re.search(r"pl_th:\n  (%\S+) = sub i32 " + re.escape(tid) + r", 256\n", s).group(1)

    i_pl = s.index("pl_th:\n")
    i_s1e = s.index("s1_ent:\n", i_pl)
    seg_pl = s[i_pl:i_s1e].replace("label %s1_sync", "label %pl_rbf")

    sub = MtgpuIR("plrb2")
    sub.begin_kernel("plrb2", [], maxntidx=384)
    sub._id = 885500
    zero = f32_lit(0.0)
    sub.emit("pl_rbf:")
    is_drb = sub.icmp("uge", lt, "64")
    idx64 = sub.iand(lt, "63")
    hl = sub.ilshr(idx64, "2")
    g4 = sub.ishl(sub.iand(idx64, "3"), "2")
    h_rb = sub.iadd(bH, hl)
    sm_base = sub.sel(is_drb, "272", "0", "i32")
    is_r_th = sub.iand(sub.icmp("ult", lt, "64"), sub.icmp("eq", g4, "0"), "i1")
    sub.emit(f"  br i1 {sub.icmp('slt', h_rb, '%E_half')}, label %pl_rb_v, label %pl_rb_z\npl_rb_v:")
    h64 = sub.sext64(h_rb)
    hec_r = sub.imul(h64, "48", "i64")
    col_g = sub.iadd(sub.sel(is_drb, str(HEC_DRBF), str(HEC_RBF), "i64"), sub.zext64(g4), "i64")
    v4 = sub.ld_g4("%hec", sub.iadd(hec_r, col_g, "i64"))
    for k in range(4):
        fk_l = g4 if k == 0 else sub.iadd(g4, str(k))
        sub.st_s(sub.iadd(sm_base, sub.iadd(sub.imul(fk_l, "17"), hl)), v4[k])
    sub.emit(f"  br i1 {is_r_th}, label %pl_hr_v, label %s1_sync\npl_hr_v:")
    sub.st_s(sub.iadd("3808", hl), sub.ld_g("%he_r", h64))
    sub.emit("  br label %s1_sync\npl_rb_z:")
    for k in range(4):
        fk_l = g4 if k == 0 else sub.iadd(g4, str(k))
        sub.st_s(sub.iadd(sm_base, sub.iadd(sub.imul(fk_l, "17"), hl)), zero)
    sub.emit(f"  br i1 {is_r_th}, label %pl_hr_z, label %s1_sync\npl_hr_z:")
    sub.st_s(sub.iadd("3808", hl), zero)
    sub.emit("  br label %s1_sync")
    sub.end_kernel()
    pl_snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    s = s[:i_pl] + seg_pl + pl_snip + s[i_s1e:]

    i_v = s.index("s1_val:\n")
    i_strd = s.index("s1_str_d:\n", i_v)
    keep_lines = []
    for line in s[i_v:i_strd].splitlines():
        if "add i64 16," in line or "add i64 32," in line:
            break
        keep_lines.append(line)
    s = s[:i_v] + "\n".join(keep_lines) + "\n  br label %s1_str_d\n" + s[i_strd:]

    i_z = s.index("s1_z:\n")
    i_mrg = s.index("s1_mrg:\n", i_z)
    seg_z = re.sub(r"  store float 0x0000000000000000, ptr addrspace\(3\) %\S+, align 4\n", "", s[i_z:i_mrg])
    return s[:i_z] + seg_z + s[i_mrg:]


def patch_m4_pa_2grp(m4_ir: str) -> str:
    """Replace `m4` 5x128t `pa_mom` (`tid < 640`) with branch-free 2x128t (`tid < 256`, -49.4% edge global loads)."""
    s = m4_ir
    tid = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", s).group(1)
    atom = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)", s).group(1)
    a64 = re.search(rf"  (%\S+) = sext i32 {re.escape(atom)} to i64", s).group(1)
    E64 = re.search(r"  (%\S+) = sext i32 %E to i64", s).group(1)
    i_mom = s.index("pa_mom:\n")
    i_con = s.index("pa_const:\n", i_mom)

    sub = MtgpuIR("m4pa2")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("m4pa2", [], maxntidx=768)
    sub._id = 975000
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    sub.emit("pa_mom:")
    sub.emit(f"  br i1 {sub.icmp('ult', tid, '256')}, label %m4p2_go, label %pa_s0\nm4p2_go:")
    a3_m = sub.imul(a64, "3", "i64")
    vdx_m = sub.ld_g("%v", a3_m)
    vdy_m = sub.ld_g("%v", sub.iadd(a3_m, "1", "i64"))
    vdz_m = sub.ld_g("%v", sub.iadd(a3_m, "2", "i64"))
    eb_m = sub.ld_g("%row_ptr", a64, "i32", 4)
    ee_m = sub.ld_g("%row_ptr", sub.iadd(a64, "1", "i64"), "i32", 4)
    sub.emit(f"  br i1 {sub.icmp('ult', tid, '128')}, label %m4p2_g0, label %m4p2_g1")

    sub.emit("m4p2_g0:")
    es0 = sub.iadd(eb_m, tid)
    sub.emit("  br label %m4g0_lp\nm4g0_lp:")
    e0, e0n = sub.tmp("e0"), sub.tmp("e0n")
    a0p = [sub.tmp(f"a0p{c}") for c in range(22)]
    a0n = [sub.tmp(f"a0n{c}") for c in range(22)]
    sub.emit(f"  {e0} = phi i32 [ {es0}, %m4p2_g0 ], [ {e0n}, %m4g0_b ]")
    for c in range(22):
        sub.emit(f"  {a0p[c]} = phi float [ {zero}, %m4p2_g0 ], [ {a0n[c]}, %m4g0_b ]")
    sub.emit(f"  br i1 {sub.icmp('slt', e0, ee_m)}, label %m4g0_b, label %m4g0_st\nm4g0_b:")
    e64_0 = sub.sext64(e0)
    s3_0 = sub.imul(sub.sext64(sub.ld_g("%src", e64_0, "i32", 4)), "3", "i64")
    dvx0 = sub.fsub(sub.ld_g("%v", s3_0), vdx_m)
    dvy0 = sub.fsub(sub.ld_g("%v", sub.iadd(s3_0, "1", "i64")), vdy_m)
    dvz0 = sub.fsub(sub.ld_g("%v", sub.iadd(s3_0, "2", "i64")), vdz_m)
    ir0 = sub.ld_g("%inv_r", e64_0)
    ux0 = sub.ld_g("%u", e64_0)
    uy0 = sub.ld_g("%u", sub.iadd(E64, e64_0, "i64"))
    uz0 = sub.ld_g("%u", sub.iadd(sub.imul("2", E64, "i64"), e64_0, "i64"))
    rd0 = sub.dot3(ux0, uy0, uz0, dvx0, dvy0, dvz0)
    udx0 = sub.fmul(sub.fma(sub.fneg(rd0), ux0, dvx0), ir0)
    udy0 = sub.fmul(sub.fma(sub.fneg(rd0), uy0, dvy0), ir0)
    udz0 = sub.fmul(sub.fma(sub.fneg(rd0), uz0, dvz0), ir0)
    chi0 = sub.ld_g("%chi", e64_0)
    chid0 = sub.fmul(sub.ld_g("%dchi_dr", e64_0), rd0)
    chi2_0 = sub.fmul(chi0, chi0)
    sub.emit(f"  {a0n[0]} = call float @llvm.fma.f32(float {sub.fmul(f32_lit(2.0), chi0)}, float {chid0}, float {a0p[0]})")
    sub.emit(f"  {a0n[1]} = call float @llvm.fma.f32(float {sub.fmul(f32_lit(4.0), sub.fmul(chi0, chi2_0))}, float {chid0}, float {a0p[1]})")
    ep0 = sub.ishl(e64_0, "4", "i64")
    phi0 = sub.ld_g4("%ephi", ep0)
    dp0_a = sub.ld_g4("%ephi", sub.iadd(ep0, "8", "i64"))
    dp0_b = sub.ld_g4("%ephi", sub.iadd(ep0, "12", "i64"))
    for o in range(4):
        sub.emit(f"  {a0n[2 + o]} = call float @llvm.fma.f32(float {dp0_a[o]}, float {rd0}, float {a0p[2 + o]})")
        sub.emit(f"  {a0n[6 + o]} = call float @llvm.fma.f32(float {dp0_b[o]}, float {rd0}, float {a0p[6 + o]})")
        pco = sub.fmul(phi0[o], chi0)
        pcdo = sub.fma(sub.fmul(dp0_a[o], rd0), chi0, sub.fmul(phi0[o], chid0))
        sub.emit(f"  {a0n[10 + o]} = fadd float {a0p[10 + o]}, {sub.fma(udx0, pco, sub.fmul(ux0, pcdo))}")
        sub.emit(f"  {a0n[14 + o]} = fadd float {a0p[14 + o]}, {sub.fma(udy0, pco, sub.fmul(uy0, pcdo))}")
        sub.emit(f"  {a0n[18 + o]} = fadd float {a0p[18 + o]}, {sub.fma(udz0, pco, sub.fmul(uz0, pcdo))}")
    sub.emit(f"  {e0n} = add nuw nsw i32 {e0}, 128\n  br label %m4g0_lp\nm4g0_st:")
    sb0 = sub.iadd("192", tid)
    for c in range(22):
        sub.st_s(sb0 if c == 0 else sub.iadd(sb0, str(c * 128)), a0p[c])
    sub.emit("  br label %pa_s0")

    sub.emit("m4p2_g1:")
    ln1 = sub.isub(tid, "128")
    es1 = sub.iadd(eb_m, ln1)
    sub.emit("  br label %m4g1_lp\nm4g1_lp:")
    e1, e1n = sub.tmp("e1"), sub.tmp("e1n")
    a1p = [sub.tmp(f"a1p{c}") for c in range(20)]
    a1n = [sub.tmp(f"a1n{c}") for c in range(20)]
    sub.emit(f"  {e1} = phi i32 [ {es1}, %m4p2_g1 ], [ {e1n}, %m4g1_b ]")
    for c in range(20):
        sub.emit(f"  {a1p[c]} = phi float [ {zero}, %m4p2_g1 ], [ {a1n[c]}, %m4g1_b ]")
    sub.emit(f"  br i1 {sub.icmp('slt', e1, ee_m)}, label %m4g1_b, label %m4g1_st\nm4g1_b:")
    e64_1 = sub.sext64(e1)
    s3_1 = sub.imul(sub.sext64(sub.ld_g("%src", e64_1, "i32", 4)), "3", "i64")
    dvx1 = sub.fsub(sub.ld_g("%v", s3_1), vdx_m)
    dvy1 = sub.fsub(sub.ld_g("%v", sub.iadd(s3_1, "1", "i64")), vdy_m)
    dvz1 = sub.fsub(sub.ld_g("%v", sub.iadd(s3_1, "2", "i64")), vdz_m)
    ir1 = sub.ld_g("%inv_r", e64_1)
    ux1 = sub.ld_g("%u", e64_1)
    uy1 = sub.ld_g("%u", sub.iadd(E64, e64_1, "i64"))
    uz1 = sub.ld_g("%u", sub.iadd(sub.imul("2", E64, "i64"), e64_1, "i64"))
    rd1 = sub.dot3(ux1, uy1, uz1, dvx1, dvy1, dvz1)
    udx1 = sub.fmul(sub.fma(sub.fneg(rd1), ux1, dvx1), ir1)
    udy1 = sub.fmul(sub.fma(sub.fneg(rd1), uy1, dvy1), ir1)
    udz1 = sub.fmul(sub.fma(sub.fneg(rd1), uz1, dvz1), ir1)
    chi1 = sub.ld_g("%chi", e64_1)
    chid1 = sub.fmul(sub.ld_g("%dchi_dr", e64_1), rd1)
    ep1 = sub.ishl(e64_1, "4", "i64")
    phi1 = sub.ld_g4("%ephi", ep1)
    dphi1 = sub.ld_g4("%ephi", sub.iadd(ep1, "8", "i64"))
    pco1 = [sub.fmul(phi1[o], chi1) for o in range(4)]
    pcdo1 = [sub.fma(sub.fmul(dphi1[o], rd1), chi1, sub.fmul(phi1[o], chid1)) for o in range(4)]
    un2_1 = sub.fmul(f32_lit(2.0), sub.dot3(ux1, uy1, uz1, udx1, udy1, udz1))
    bvs = [
        (sub.ld_g("%b2", e64_1),                                             sub.fmul(s3l, sub.fma(udx1, uy1, sub.fmul(ux1, udy1)))),
        (sub.ld_g("%b2", sub.iadd(E64, e64_1, "i64")),                       sub.fmul(s3l, sub.fma(udy1, uz1, sub.fmul(uy1, udz1)))),
        (sub.ld_g("%b2", sub.iadd(sub.imul("2", E64, "i64"), e64_1, "i64")), sub.fmul(f32_lit(0.5), sub.fma(f32_lit(6.0), sub.fmul(uz1, udz1), sub.fneg(un2_1)))),
        (sub.ld_g("%b2", sub.iadd(sub.imul("3", E64, "i64"), e64_1, "i64")), sub.fmul(s3l, sub.fma(udx1, uz1, sub.fmul(ux1, udz1)))),
        (sub.ld_g("%b2", sub.iadd(sub.imul("4", E64, "i64"), e64_1, "i64")), sub.fmul(s3l, sub.fsub(sub.fmul(ux1, udx1), sub.fmul(uy1, udy1)))),
    ]
    for m, (bv, bdv) in enumerate(bvs):
        for o in range(4):
            sub.emit(f"  {a1n[m * 4 + o]} = fadd float {a1p[m * 4 + o]}, {sub.fma(bdv, pco1[o], sub.fmul(bv, pcdo1[o]))}")
    sub.emit(f"  {e1n} = add nuw nsw i32 {e1}, 128\n  br label %m4g1_lp\nm4g1_st:")
    sb1 = sub.iadd(str(192 + 22 * 128), ln1)
    for c in range(20):
        sub.st_s(sb1 if c == 0 else sub.iadd(sb1, str(c * 128)), a1p[c])
    sub.emit("  br label %pa_s0")

    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return s[:i_mom] + snip + s[i_con:]


# ==============================================================================
# Part 2: Certified Drop-In Stage-1 v18 Kernels (7 Upgraded Emitters + v17 L4)
# ==============================================================================

def emit_tr_step_a08_n8_v18(fn_name: str = "tr_step_a08_n8_v13") -> Tuple[str, int, int]:
    """`A08` (`K=2, N<=8, Eh<=272`) 1-launch/step (`89r / 0B / 92.65 KB`, 1024t, 37888B)."""
    oa_m2, oa_m4, oa_k4 = ev15.emit_tr_m2_v12, ev15.emit_tr_m4_v12, ev15._emit_k4_a08_preld
    orig_fn = ev15.emit_tr_step_a08_n8_v15

    def _am2(fn: str = "t_m2"):
        s, bx, sm = oa_m2(fn)
        s = ev17b2.patch_mlp_wt_p1_no(s)
        s = ev16.patch_m2_pa_2grp(s)
        s = ev16.patch_m2_sym_ld4(s)
        s = ev16.patch_pb2_tri_lut(s, min_hits=1)
        return patch_pa_ld4(s), bx, sm

    def _am4(fn: str = "t_m4", ns: int = 1):
        s, bx, sm = oa_m4(fn, ns)
        s = patch_m4_pd2_x1_ld4(s)
        s = ev17b2.patch_mlp_wt_p1_no(s)
        s = ev16.patch_m4_sym_ld4(s)
        s = ev16.patch_pb2_tri_lut(s, min_hits=1)
        return patch_pa_ld4(s), bx, sm

    def _ak4(fn: str = "t_k4"):
        s, bx, sm = oa_k4(fn)
        return patch_k4_fast_wb_base(s, 384), bx, sm

    def _ak6(k6_ir: str):
        return patch_s1_ang_4x4_preld(_patch_a08_k6_direct_bm(k6_ir))

    ns = dict(
        orig_fn.__globals__,
        emit_tr_m2_v12=_am2,
        emit_tr_m4_v12=_am4,
        _emit_k4_a08_preld=_ak4,
        _patch_k6_zero_atomic=_ak6,
    )
    ir_a, bx, sm = FunctionType(orig_fn.__code__, ns, orig_fn.__name__, orig_fn.__defaults__)(fn_name)
    ir_a, n_b20 = re.subn(r"(%bar_(?:cnt|gen), i32 )5$", r"\g<1>20", ir_a, flags=re.M)
    assert n_b20 == 2
    ir_a = patch_pb1_a2_const8_ld4(ir_a)
    return ev16.narrow_indices_v2(ev16.patch_drop_un2d(ir_a, min_hits=1)), bx, sm


def emit_tr_k2a_tc_h16_h4_v18(fn_name: str = "tr_k2a_tc_h16_h4") -> Tuple[str, int, int]:
    """`A01 L1` (`27r / 0B / 2.73 KB`, `384t, 14528 B SMEM`): vectorized `s2a` `4 x ld_s2_i` + `4 x st_s2` + `narrow_indices_v2`."""
    H = 16
    bx = 384
    sm_rb = 1232
    sm_drb = 1232 + H * 25
    sm_ab = 1232 + H * 50
    sm_dab = sm_ab + H * 50
    smem_bytes = (sm_dab + H * 50) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32>, <8 x i32>, <8 x i32>, i32, i32, i32) #1")
    ir.decl("declare <4 x i32> @llvm.musa.tfmma.m16n8k8.mma(<4 x i32>, <2 x i32>, <4 x i32>, i32, i32, i32) #1")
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
    wid = ir.ilshr(tid, "5")
    lane = ir.iand(tid, "31")
    zero = f32_lit(0.0)
    bH = ir.imul(bid, str(H))

    def st_s4(base_i: str, v4: list[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = ir.tmp("sp4")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def st_s2(base_i: str, v0: str, v1: str) -> None:
        t0, t1, sp = ir.tmp("s20"), ir.tmp("s21"), ir.tmp("sp2")
        ir.emit(
            f"  {t0} = insertelement <2 x float> undef, float {v0}, i32 0\n"
            f"  {t1} = insertelement <2 x float> {t0}, float {v1}, i32 1\n"
            f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n"
            f"  store <2 x float> {t1}, ptr addrspace(3) {sp}, align 8"
        )

    def ld_s_i32(i: str) -> str:
        p, v = ir.tmp("li"), ir.tmp("lv")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4")
        return v

    def ld_s2_i(base_i: str) -> list[str]:
        sp, v = ir.tmp("l2p"), ir.tmp("l2v")
        ir.emit(f"  {sp} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <2 x i32>, ptr addrspace(3) {sp}, align 8")
        e0, e1 = ir.tmp("l2e0"), ir.tmp("l2e1")
        ir.emit(f"  {e0} = extractelement <2 x i32> {v}, i32 0\n  {e1} = extractelement <2 x i32> {v}, i32 1")
        return [e0, e1]

    def ld_s4_i(base_i: str) -> list[str]:
        sp, v = ir.tmp("l4p"), ir.tmp("l4v")
        ir.emit(f"  {sp} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <4 x i32>, ptr addrspace(3) {sp}, align 4")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <4 x i32> {v}, i32 {k}"), e)[1])(ir.tmp("l4e")) for k in range(4)]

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
        return [(lambda e: (ir.emit(f"  {e} = extractelement <{n} x float> {vf}, i32 {k}"), e)[1])(ir.tmp("ue")) for k in range(n)]

    def st_gh4(idx64: str, vals4: Tuple[str, str, str, str]) -> None:
        vf = "undef"
        for k in range(4):
            nt = ir.tmp("v4f")
            ir.emit(f"  {nt} = insertelement <4 x float> {vf}, float {vals4[k]}, i32 {k}")
            vf = nt
        vh, p = ir.tmp("v4h"), ir.tmp("hp4")
        ir.emit(f"  {vh} = fptrunc <4 x float> {vf} to <4 x half>\n  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}\n  store <4 x half> {vh}, ptr addrspace(1) {p}, align 8")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '244')}, label %pl_th, label %pl_pf_c\npl_th:")
    t4 = ir.ishl(tid, "2")
    st_s4(t4, ir.ld_g4("%theta", ir.zext64(t4)))
    ir.emit("  br label %s1_chk\npl_pf_c:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, '256'), ir.icmp('ult', tid, '320'), 'i1')}, label %pl_pf, label %s1_chk\npl_pf:")
    p4 = ir.ishl(ir.isub(tid, "256"), "2")
    st_s4(ir.iadd("976", p4), ir.ld_g4("%pf", ir.zext64(p4)))
    ir.emit("  br label %s1_chk\ns1_chk:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %s1_go, label %s1_sync\ns1_go:")
    hl1, fk_i = ir.ilshr(tid, "4"), ir.iand(tid, "15")
    h1 = ir.iadd(bH, hl1)
    r_so = ir.iadd(ir.imul(hl1, "17"), fk_i)
    ir.emit(f"  br i1 {ir.icmp('slt', h1, '%E_half')}, label %s1_v, label %s1_z\ns1_v:")
    h1_64 = ir.sext64(h1)
    hec_r1 = ir.imul(h1_64, "48", "i64")
    rv = ir.ld_g("%he_r", h1_64)
    fk = ir.ld_g("%theta", ir.zext64(fk_i))
    rf = ir.fmul(rv, fk)
    sf, cf = ir.sincos_ieee(rf)
    is_z = ir.fcmp("oeq", rf, zero)
    srf = ir.sel(is_z, f32_lit(1.0), rf)
    isrf = ir.frcp(srf)
    sinc = ir.sel(is_z, f32_lit(1.0), ir.fmul(sf, isrf))
    dsinc = ir.sel(is_z, zero, ir.fmul(ir.fsub(ir.fmul(rf, cf), sf), ir.fmul(isrf, isrf)))
    rb_c = ir.fmul(fk, sinc)
    drb_c = ir.fmul(ir.fmul(fk, fk), dsinc)
    ir.st_s(ir.iadd(str(sm_rb), r_so), rb_c)
    ir.st_s(ir.iadd(str(sm_drb), r_so), drb_c)
    ir.st_g("%hec", ir.iadd(hec_r1, ir.iadd(str(HEC_RBF), ir.zext64(fk_i), "i64"), "i64"), rb_c)
    ir.st_g("%hec", ir.iadd(hec_r1, ir.iadd(str(HEC_DRBF), ir.zext64(fk_i), "i64"), "i64"), drb_c)
    ir.emit("  br label %s1_sync\ns1_z:")
    ir.st_s(ir.iadd(str(sm_rb), r_so), zero)
    ir.st_s(ir.iadd(str(sm_drb), r_so), zero)
    ir.emit("  br label %s1_sync\ns1_sync:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', wid, '6')}, label %s2a_go, label %s2a_sync\ns2a_go:")
    is_dr = ir.icmp("uge", wid, "3")
    c_blk = ir.sel(is_dr, ir.isub(wid, "3"), wid, "i32")
    kb_l, nb_l, m0_l, k0_l = ir.ilshr(lane, "3"), ir.iand(lane, "7"), ir.ilshr(lane, "2"), ir.iand(lane, "3")
    dm_l = kb_l
    src_a_base = ir.sel(is_dr, str(sm_drb), str(sm_rb), "i32")
    a_r0 = ir.iadd(src_a_base, ir.iadd(ir.imul(m0_l, "17"), ir.ishl(k0_l, "2")))
    a_r8 = ir.iadd(a_r0, str(8 * 17))
    a_v = pack_vi(ld_s4_i(a_r0) + ld_s4_i(a_r8))
    n2_off = ir.iadd(ir.ishl(c_blk, "4"), ir.ishl(nb_l, "1"))
    b_regs = []
    for j in range(4):
        bo = ir.iadd("16", ir.iadd(ir.imul(ir.iadd(ir.ishl(kb_l, "2"), str(j)), "48"), n2_off))
        b_regs += ld_s2_i(bo)
    out_vi = ir.tmp("tc2")
    ir.emit(f"  {out_vi} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {a_v}, <8 x i32> {pack_vi(b_regs)}, <8 x i32> zeroinitializer, i32 0, i32 0, i32 0)")
    out_f = unpack_vf(out_vi, 8)
    dst_base = ir.sel(is_dr, str(sm_dab), str(sm_ab), "i32")
    for g_i in range(4):
        rg = dm_l if g_i == 0 else ir.iadd(dm_l, str(4 * g_i))
        doff = ir.iadd(dst_base, ir.iadd(ir.imul(rg, "50"), n2_off))
        st_s2(doff, out_f[2 * g_i], out_f[2 * g_i + 1])
    ir.emit("  br label %s2a_sync\ns2a_sync:")
    ir.syncthreads()

    hl2 = ir.ilshr(ir.imul(ir.ilshr(tid, "3"), "43691"), "17")
    ch2 = ir.isub(tid, ir.imul(hl2, "24"))
    h2 = ir.iadd(bH, hl2)
    ir.emit(f"  br i1 {ir.icmp('slt', h2, '%E_half')}, label %s2b_go, label %s2b_sync\ns2b_go:")
    ab_o = ir.iadd(ir.imul(hl2, "50"), ch2)
    ra, rb_a = ir.ld_s(ir.iadd(str(sm_ab), ab_o)), ir.ld_s(ir.iadd(str(sm_ab + 24), ab_o))
    rda, rdb = ir.ld_s(ir.iadd(str(sm_dab), ab_o)), ir.ld_s(ir.iadd(str(sm_dab + 24), ab_o))
    sig = ir.frcp(ir.fadd(f32_lit(1.0), ir.expf_ieee(ir.fneg(ra))))
    sa = ir.fmul(ra, sig)
    dsa = ir.fma(sa, ir.fsub(f32_lit(1.0), sig), sig)
    sw = ir.fmul(sa, rb_a)
    dsw = ir.fma(ir.fmul(dsa, rb_a), rda, ir.fmul(sa, rdb))
    sw_o = ir.iadd(ir.imul(hl2, "25"), ch2)
    ir.st_s(ir.iadd(str(sm_rb), sw_o), sw)
    ir.st_s(ir.iadd(str(sm_drb), sw_o), dsw)
    hech_r2 = ir.imul(ir.sext64(h2), "96", "i64")
    st_gh4(ir.iadd(hech_r2, ir.ishl(ir.zext64(ch2), "2", "i64"), "i64"), (ra, rb_a, rda, rdb))
    ir.emit("  br label %s2b_sync\ns2b_sync:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', wid, '2')}, label %s3t_go, label %s3t_sync\ns3t_go:")
    is_d3 = ir.icmp("eq", wid, "1")
    src_sw = ir.sel(is_d3, str(sm_drb), str(sm_rb), "i32")
    kb_3, nb_3, m0_3, k0_3 = ir.ilshr(lane, "3"), ir.iand(lane, "7"), ir.ilshr(lane, "2"), ir.iand(lane, "3")
    dm_3 = kb_3
    k2_3 = ir.ishl(k0_3, "1")
    a_r0_3 = ir.iadd(src_sw, ir.iadd(ir.imul(m0_3, "25"), k2_3))
    a_r8_3 = ir.iadd(a_r0_3, str(8 * 25))
    cur3 = "zeroinitializer"
    for k_off in (0, 8, 16):
        o0 = a_r0_3 if k_off == 0 else ir.iadd(a_r0_3, str(k_off))
        o8 = a_r8_3 if k_off == 0 else ir.iadd(a_r8_3, str(k_off))
        av3 = pack_vi([ld_s_i32(o0), ld_s_i32(ir.iadd(o0, "1")), ld_s_i32(o8), ld_s_i32(ir.iadd(o8, "1"))])
        bk = ir.iadd("784", ir.iadd(ir.ishl(ir.iadd(str(k_off), ir.ishl(kb_3, "1")), "3"), nb_3))
        bv3 = pack_vi([ld_s_i32(bk), ld_s_i32(ir.iadd(bk, "8"))])
        nx3 = ir.tmp(f"t3_{k_off}")
        ir.emit(f"  {nx3} = call <4 x i32> @llvm.musa.tfmma.m16n8k8.mma(<4 x i32> {av3}, <2 x i32> {bv3}, <4 x i32> {cur3}, i32 0, i32 0, i32 0)")
        cur3 = nx3
    g3_f = unpack_vf(cur3, 4)
    dst_g = ir.sel(is_d3, str(sm_ab + H * 8), str(sm_ab), "i32")
    for g_i in range(4):
        rg = dm_3 if g_i == 0 else ir.iadd(dm_3, str(4 * g_i))
        ir.st_s(ir.iadd(dst_g, ir.iadd(ir.ishl(rg, "3"), nb_3)), g3_f[g_i])
    ir.emit("  br label %s3t_sync\ns3t_sync:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %s3_chk, label %done\ns3_chk:")
    hl3, o3 = ir.ilshr(tid, "3"), ir.iand(tid, "7")
    o3_64 = ir.zext64(o3)
    h3 = ir.iadd(bH, hl3)
    ir.emit(f"  br i1 {ir.icmp('slt', h3, '%E_half')}, label %s3_go, label %done\ns3_go:")
    gv, dgv = ir.ld_s(ir.iadd(str(sm_ab), tid)), ir.ld_s(ir.iadd(str(sm_ab + H * 8), tid))
    h3_64 = ir.sext64(h3)
    hec_r3 = ir.imul(h3_64, "48", "i64")
    ir.st_g("%hec", ir.iadd(hec_r3, o3_64, "i64"), gv)
    ir.st_g("%hec", ir.iadd(hec_r3, ir.iadd(str(HEC_DG), o3_64, "i64"), "i64"), dgv)
    chiv, dchiv = ir.ld_g("%he_chi", h3_64), ir.ld_g("%he_dchi", h3_64)
    e0_i, p0_i = ir.ld_g("%he_e0", h3_64, "i32", 4), ir.ld_g("%he_p0", h3_64, "i32", 4)
    e1_i, p1_i = ir.ld_g("%he_e1", h3_64, "i32", 4), ir.ld_g("%he_p1", h3_64, "i32", 4)
    e0_r, p0_8 = ir.ishl(ir.sext64(e0_i), "4", "i64"), ir.ishl(p0_i, "3")
    sc0, sh0 = ir.ld_s(ir.iadd(ir.iadd("976", p0_8), o3)), ir.ld_s(ir.iadd(ir.iadd("1104", p0_8), o3))
    raw0 = ir.fma(gv, sc0, sh0)
    ir.st_g("%ephi", ir.iadd(e0_r, o3_64, "i64"), ir.fmul(raw0, chiv))
    ir.st_g("%ephi", ir.iadd(e0_r, ir.iadd("8", o3_64, "i64"), "i64"), ir.fma(ir.fmul(dgv, sc0), chiv, ir.fmul(raw0, dchiv)))
    ir.emit(f"  br i1 {ir.icmp('sge', e1_i, '0')}, label %s3_e1, label %done\ns3_e1:")
    e1_r, p1_8 = ir.ishl(ir.sext64(e1_i), "4", "i64"), ir.ishl(p1_i, "3")
    sc1, sh1 = ir.ld_s(ir.iadd(ir.iadd("976", p1_8), o3)), ir.ld_s(ir.iadd(ir.iadd("1104", p1_8), o3))
    raw1 = ir.fma(gv, sc1, sh1)
    ir.st_g("%ephi", ir.iadd(e1_r, o3_64, "i64"), ir.fmul(raw1, chiv))
    ir.st_g("%ephi", ir.iadd(e1_r, ir.iadd("8", o3_64, "i64"), "i64"), ir.fma(ir.fmul(dgv, sc1), chiv, ir.fmul(raw1, dchiv)))
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ev16.narrow_indices_v2(_add_optsize(ir.finish())), bx, smem_bytes


def emit_tr_m2_k4_m4_s16_v18(fn_name: str = "tr_m2_k4_m4_s16") -> Tuple[str, int, int]:
    """`A01 L2` (`61r / 0B / 39.30 KB`, `768t, 27136 B SMEM`): `m4_pa_2grp` + `wT P1` + `pa_ld4` + `pd2_x1/pb2_w4/pb1_a2` + `k4_wb_3t` + `minsize`."""
    orig_m2, orig_m4, orig_k4 = ev16.emit_tr_m2_v12, ev16.emit_tr_m4_v12, ev16.emit_tr_k4_atom_force_v

    def _m2_w(fn="t_m2"):
        ir, bx, sm = orig_m2(fn)
        return ev17b2.patch_mlp_wt_p1_no(patch_pa_ld4(ir)), bx, sm

    def _m4_w(fn="t_m4", n_ro_str=1):
        ir, bx, sm = orig_m4(fn, n_ro_str)
        ir = patch_m4_pd2_x1_ld4(ir)
        ir = patch_m4_pa_2grp(ir)
        ir = patch_pa_ld4(ir)
        return ev17b2.patch_mlp_wt_p1_no(ir), bx, sm

    def _k4_w(fn="t_k4", nt=384, with_scalars=False):
        ir, bx, sm = orig_k4(fn, nt, with_scalars=with_scalars)
        return patch_k4_wb_3t_ld4(ir), bx, sm

    ev16.emit_tr_m2_v12 = _m2_w
    ev16.emit_tr_m4_v12 = _m4_w
    ev16.emit_tr_k4_atom_force_v = _k4_w
    try:
        ir, bx, sm = ev16.emit_tr_m2_k4_m4_v16(fn_name, with_k2a=False, n_ro_str=16, use_m2_pa2=True, use_minsize=True)
    finally:
        ev16.emit_tr_m2_v12, ev16.emit_tr_m4_v12, ev16.emit_tr_k4_atom_force_v = orig_m2, orig_m4, orig_k4
    return patch_pb1_a2_const8_ld4(patch_m4_pb2_w4_post_ld4(ir)), bx, sm


def emit_tr_k6_tc_h16_5cta_h4_v18(fn_name: str = "tr_k6_tc_h16_5cta_h4") -> Tuple[str, int, int]:
    """`A01 L3` (`57r / 0B / 8.29 KB`, `384t, 19264 B SMEM`, 5 CTAs/SM): `rbf_offload` + `ang_4x4` + `narrow_indices_v2`."""
    ir_s, bx, sm = ev15.emit_tr_k6_tc_h16_5cta_h4_v15(fn_name)
    ir_s = patch_s1_ang_4x4(patch_k6_5cta_rbf_offload(ir_s), has_asm_fence=False)
    return ev16.narrow_indices_v2(ir_s), bx, sm


def emit_tr_k2a12_m2_k4_m4_s1_pf0_v18(fn_name: str = "tr_k2a12_m2_k4_m4_s1_pf0") -> Tuple[str, int, int]:
    """`G06 N=64 L1` (`68r / 0B / 45.32 KB`, `768t, 27136 B SMEM`): `m2_pa_2grp` + `wT P1` + `pa_ld4` + `pd2_x1/pb2_w4/pb1_a2` + `minsize`."""
    orig_m2, orig_m4 = ev16.emit_tr_m2_v12, ev16.emit_tr_m4_v12

    def _m2_w(fn="t_m2"):
        ir, bx, sm = orig_m2(fn)
        ir = ev16.patch_m2_pa_2grp(ir)
        return ev17b2.patch_mlp_wt_p1_no(patch_pa_ld4(ir)), bx, sm

    def _m4_w(fn="t_m4", n_ro_str=1):
        ir, bx, sm = orig_m4(fn, n_ro_str)
        ir = patch_m4_pd2_x1_ld4(ir)
        return ev17b2.patch_mlp_wt_p1_no(patch_pa_ld4(ir)), bx, sm

    ev16.emit_tr_m2_v12 = _m2_w
    ev16.emit_tr_m4_v12 = _m4_w
    try:
        ir, bx, sm = ev16.emit_tr_k2a12_m2_k4_m4_s1_pf0_v16(fn_name)
    finally:
        ev16.emit_tr_m2_v12, ev16.emit_tr_m4_v12 = orig_m2, orig_m4
    return ev16._add_minsize(patch_pb1_a2_const8_ld4(patch_m4_pb2_w4_post_ld4(ir))), bx, sm


def emit_tr_k6tc16_k57_v18(fn_name: str = "tr_k6tc16_k57_v4") -> Tuple[str, int, int]:
    """`G06 N=64 L2` (`92r / 0B / 24.87 KB`, `1024t, 50944 B SMEM`): `n_5m=15` (`39 k6 : 15 k5m`) + `rbf_offload` + `ang_4x4`."""
    orig_k6, orig_du = ev17b2.emit_tr_k6_tc_h16_5cta_v13, ev17b2.patch_drop_un2d
    ev17b2.emit_tr_k6_tc_h16_5cta_v13 = lambda fn="t_k6": (
        patch_s1_ang_4x4(patch_k6_5cta_rbf_offload(orig_k6(fn)[0]), has_asm_fence=False),
        384,
        orig_k6(fn)[2],
    )
    ev17b2.patch_drop_un2d = lambda s, min_hits=1: s
    try:
        return ev17b2.emit_tr_k6tc16_k57_v17(fn_name, n_5m=15)
    finally:
        ev17b2.emit_tr_k6_tc_h16_5cta_v13, ev17b2.patch_drop_un2d = orig_k6, orig_du


def emit_tr_step_g06_n36_v18(fn_name: str = "tr_step_g06_n36_v13") -> Tuple[str, int, int]:
    """`G06 N<=36` (`89r / 0B / 75.83 KB`, `1024t, 58624 B SMEM`): `wT P1` + `pa_ld4` + `pd2_x1/pb2_w4/pb1_a2` + `k4_wb_3t`."""
    orig_m2, orig_m4, orig_k4 = ev17b2.emit_tr_m2_v12, ev17b2.emit_tr_m4_v12, ev17b2.emit_tr_k4_atom_force_v

    def _m2_w(fn="t_m2"):
        ir, bx, sm = orig_m2(fn)
        return ev17b2.patch_mlp_wt_p1_no(patch_pa_ld4(ir)), bx, sm

    def _m4_w(fn="t_m4", n_ro_str=1):
        ir, bx, sm = orig_m4(fn, n_ro_str)
        ir = patch_m4_pd2_x1_ld4(ir)
        return ev17b2.patch_mlp_wt_p1_no(patch_pa_ld4(ir)), bx, sm

    def _k4_w(fn="t_k4", nt=384, with_scalars=False):
        ir, bx, sm = orig_k4(fn, nt, with_scalars=with_scalars)
        return patch_k4_wb_3t_ld4(ir), bx, sm

    ev17b2.emit_tr_m2_v12 = _m2_w
    ev17b2.emit_tr_m4_v12 = _m4_w
    ev17b2.emit_tr_k4_atom_force_v = _k4_w
    try:
        ir, bx, sm = ev17b2.emit_tr_step_g06_n36_v17(fn_name)
    finally:
        ev17b2.emit_tr_m2_v12, ev17b2.emit_tr_m4_v12, ev17b2.emit_tr_k4_atom_force_v = orig_m2, orig_m4, orig_k4
    return patch_pb1_a2_const8_ld4(patch_m4_pb2_w4_post_ld4(ir)), bx, sm
