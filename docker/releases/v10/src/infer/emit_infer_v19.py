#!/usr/bin/env python3
"""Stage-2 v19/v20 Self-Contained Pure-CPU MTGPU LLVM 14 IR Emitters (ZERO torch / ZERO scratch deps).

Provides:
1. Rule #4 FP32-only fast-math IR patcher (`patch_fp32_fastmath_safe`, `apply_fastmath_preset`, `audit_fastmath_diff`)
   — strictly isolates FP64 (`double`), verified 0 double lines touched.
2. Vector helpers (`patch_vscale_to_mul_bst4`, `scalarize_bst4_src12`) + compliance `emit_f32_to_f64_ir`.
3. 100% Compliant 6-term exact-FP32 `fp16x6` `rfr` (`pack_w_ffmma32_fp16x6`, `emit_rfr_fp16x6_m32_ir`):
   - `3b/SM` (`88r/0B`, `fmask=0`) & `4b/SM` (`80r/0B`, `fmask=1<<0`) with native M=32 ROF/ROBA,
     zero-`udiv 12` ROBA flush, unrolled dual-part epilogue, interleaved `silu4_pair` & `split3_vec4_pair`,
     and ROF-only fast `rsqrt`.
4. L-scale 2-lane `emit_p1_v20_l_ultra_ir` (`ortho`/`tri`/`xy`/`full`, `apb=64, kway=2, vector=False`).
5. S/G06-M 3-group superkernel `emit_sup_m4_3grp_v20_ir` + M/G06-L fast-math superkernel builders.
6. S-scale `p2s` winners: `emit_p2s_v16_trim_ext_ir` (`A01-S tr192_e32_pfT`) & `emit_p2s_v18_dl_mw_ir` (`A08-S dl128_e64`).
7. Zero-stall bit-exact FP64 integrators: `emit_integ_1p_v19_ir` & `emit_integ_coop_fast_v19_ir`.
"""
from __future__ import annotations

import math
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from mtgpu_ir import MtgpuIR, f32_lit, f64_lit
from emit_infer_v5 import (
    DCHI_COEF,
    INV_RC,
    S3,
    _SUP_30_ARGS,
    _b222_T_ir,
    _emit_const_setup,
    _extract4_v7,
    _shfl_sum_n,
    _shfl_xor_f64,
    _silu_dsilu,
)
from emit_infer_v8 import emit_roba_v8_soa_sram, emit_rof_v8_soa_sram
from emit_infer_v9 import (
    _horner_exp64_deg4,
    _ld_g4_v,
    _ld_s2,
    _ld_s4_v,
    _st_g4,
    _st_s4,
    add_invariant_load_md,
    add_minsize_attr,
    add_optsize_attr,
    emit_sup_m12_16_flex_ir,
    emit_sup_m12_2g_t4_bi32_ir,
    emit_sup_m16_s_k2_ir,
    patch_kill_p1_src012,
    patch_rfr_kill_silu_src012,
    patch_sup_cell_mode,
    patch_sup_i32_sel,
)
from emit_rfr_lowreg import _ROF_FIT_ROB_ARGS, _align4_T_s, _align4_s
from emit_readout_mubin import (
    C_A,
    C_B,
    C_C,
    INV_NEG_S5,
    INV_NEG_S5_S2,
    INV_S2,
    INV_S6,
    S2,
)

VEC4 = "<4 x float>"
I4 = "<4 x i32>"
I8 = "<8 x i32>"
_ONE_F32_HEX = f32_lit(1.0)
_HALF_F32_HEX = f32_lit(0.5)
_NEG_HALF_F32_HEX = f32_lit(-0.5)
_FMF_TOKENS = ("fast", "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc")
_FMF_ORDER = ("nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc")
_F32_TY_RE = r"(?:float|<[248] x float>)"
_SSA_RE = r"%[A-Za-z0-9_.$-]+"

FP16X6_S1 = 2048.0
FP16X6_S2 = 4194304.0
FP16X6_INV1 = 1.0 / 2048.0
FP16X6_NEG_INV1 = -1.0 / 2048.0
_MMA_OP = "llvm.musa.ffmma.m16n16k32.mma"


# ==============================================================================
# PART 1: Rule #4 FP32-Only Fast-Math IR Patcher + Vector IR Helpers
# ==============================================================================
FASTMATH_PRESETS: Dict[str, Dict[str, object]] = {
    "none": dict(fma_contract=False, reassoc=False, arcp_div=False, afn_sfu=False, rsqrt_mode="none"),
    "safe_c": dict(fma_contract=True, reassoc=False, arcp_div=True, afn_sfu=True, rsqrt_mode="rsqrt_afn"),
    "safe_cr": dict(fma_contract=True, reassoc=True, arcp_div=True, afn_sfu=True, rsqrt_mode="rsqrt_afn"),
    "nr1_c": dict(fma_contract=True, reassoc=False, arcp_div=True, afn_sfu=True, rsqrt_mode="rsqrt_nr1"),
    "nr1_cr": dict(fma_contract=True, reassoc=True, arcp_div=True, afn_sfu=True, rsqrt_mode="rsqrt_nr1"),
    "sqrt_c": dict(fma_contract=True, reassoc=False, arcp_div=True, afn_sfu=True, rsqrt_mode="sqrt_afn"),
    "sqrt_cr": dict(fma_contract=True, reassoc=True, arcp_div=True, afn_sfu=True, rsqrt_mode="sqrt_afn"),
}


def _merge_fmf(existing_str: str, add_flags: Sequence[str]) -> str:
    cur = set(existing_str.split())
    if "fast" in cur:
        return "fast"
    cur.update(add_flags)
    return " ".join(f for f in _FMF_ORDER if f in cur)


def _ensure_decl(ir_txt: str, decl_line: str) -> str:
    if decl_line in ir_txt:
        return ir_txt
    m_sym = re.search(r"@llvm\.[A-Za-z0-9_.]+", decl_line)
    if m_sym and re.search(rf"^declare\b[^\n]*{re.escape(m_sym.group(0))}\(", ir_txt, re.M):
        return ir_txt
    idx = ir_txt.find("\ndefine ")
    if idx != -1:
        return ir_txt[: idx + 1] + decl_line + "\n" + ir_txt[idx + 1 :]
    return decl_line + "\n" + ir_txt


def _replace_ssa_whole(text: str, old_var: str, new_var: str) -> str:
    pat = re.compile(re.escape(old_var) + r"(?![A-Za-z0-9_.$-])")
    return pat.sub(new_var, text)


def patch_fp32_fastmath_safe(
    ir_txt: str,
    *,
    fma_contract: bool = True,
    reassoc: bool = False,
    arcp_div: bool = True,
    afn_sfu: bool = True,
    rsqrt_mode: str = "rsqrt_afn",
) -> str:
    """Rule #4 FP32-only fast-math IR patcher (strictly skips ALL `double` / `f64` / `atomicrmw` / `@llvm.musa.*`)."""
    if rsqrt_mode not in ("none", "sqrt_afn", "rsqrt_afn", "rsqrt_nr1"):
        raise ValueError(f"Unsupported rsqrt_mode: {rsqrt_mode}")

    need_fma_decl = False
    if rsqrt_mode in ("rsqrt_afn", "rsqrt_nr1"):
        lines = ir_txt.splitlines()
        re_sqrt = re.compile(
            rf"^(\s+)({_SSA_RE})\s*=\s*(tail\s+)?call(?:\s+(?:{'|'.join(_FMF_TOKENS)}))*\s+float\s+@llvm\.sqrt\.f32\(float\s+([^)]+)\)\s*$"
        )
        re_rcp_of = re.compile(
            rf"^(\s+)({_SSA_RE})\s*=\s*fdiv(?:\s+(?:{'|'.join(_FMF_TOKENS)}))*\s+float\s+{re.escape(_ONE_F32_HEX)},\s*({_SSA_RE})\s*$"
        )
        rcp_by_sq: Dict[str, List[Tuple[int, str]]] = {}
        for idx, ln in enumerate(lines):
            if "double" in ln:
                continue
            m_r = re_rcp_of.match(ln)
            if m_r:
                rcp_by_sq.setdefault(m_r.group(3), []).append((idx, m_r.group(2)))

        del_line_indices = set()
        rename_pairs: List[Tuple[str, str]] = []
        new_lines: List[str] = []
        in_func = False
        for idx, ln in enumerate(lines):
            st = ln.strip()
            if st.startswith("define "):
                in_func = True
            elif st == "}":
                in_func = False
            if idx in del_line_indices:
                continue
            if in_func and "double" not in ln:
                m_s = re_sqrt.match(ln)
                if m_s and m_s.group(2) in rcp_by_sq:
                    indent, sq_var, _, x_arg = m_s.groups()
                    raw_sq = f"{sq_var}_fm_sq"
                    inv_var = f"{sq_var}_fm_ir"
                    mul_flags = _merge_fmf("", (["contract", "reassoc"] if reassoc else ["contract"])) if fma_contract else ""
                    mul_sp = f" {mul_flags}" if mul_flags else ""
                    if rsqrt_mode == "rsqrt_afn":
                        new_lines.append(f"{indent}{raw_sq} = call arcp afn float @llvm.sqrt.f32(float {x_arg})")
                        new_lines.append(f"{indent}{inv_var} = fdiv arcp afn float {_ONE_F32_HEX}, {raw_sq}")
                        new_lines.append(f"{indent}{sq_var} = fmul{mul_sp} float {x_arg}, {inv_var}")
                    else:
                        need_fma_decl = True
                        y0, hx, y02, res = f"{sq_var}_fm_y0", f"{sq_var}_fm_hx", f"{sq_var}_fm_y2", f"{sq_var}_fm_nr"
                        fma_f = "contract " if fma_contract else ""
                        new_lines.append(f"{indent}{raw_sq} = call arcp afn float @llvm.sqrt.f32(float {x_arg})")
                        new_lines.append(f"{indent}{y0} = fdiv arcp afn float {_ONE_F32_HEX}, {raw_sq}")
                        new_lines.append(f"{indent}{hx} = fmul{mul_sp} float {_NEG_HALF_F32_HEX}, {x_arg}")
                        new_lines.append(f"{indent}{y02} = fmul{mul_sp} float {y0}, {y0}")
                        new_lines.append(
                            f"{indent}{res} = call {fma_f}float @llvm.fma.f32(float {hx}, float {y02}, float {_HALF_F32_HEX})"
                        )
                        new_lines.append(
                            f"{indent}{inv_var} = call {fma_f}float @llvm.fma.f32(float {y0}, float {res}, float {y0})"
                        )
                        new_lines.append(f"{indent}{sq_var} = fmul{mul_sp} float {x_arg}, {inv_var}")
                    for r_idx, rcp_var in rcp_by_sq[sq_var]:
                        del_line_indices.add(r_idx)
                        rename_pairs.append((rcp_var, inv_var))
                    continue
            new_lines.append(ln)

        if del_line_indices:
            del_vars = {rv for rv, _ in rename_pairs}
            new_lines = [ln for ln in new_lines if not ((m_r := re_rcp_of.match(ln)) and m_r.group(2) in del_vars)]

        ir_txt = "\n".join(new_lines) + ("\n" if ir_txt.endswith("\n") else "")
        for old_v, new_v in rename_pairs:
            ir_txt = _replace_ssa_whole(ir_txt, old_v, new_v)
        if need_fma_decl:
            ir_txt = _ensure_decl(ir_txt, "declare float @llvm.fma.f32(float, float, float) #1")

    re_bin = re.compile(
        rf"^(\s+{_SSA_RE}\s*=\s*)(fadd|fsub|fmul)\s+((?:(?:{'|'.join(_FMF_TOKENS)})\s+)*)({_F32_TY_RE}\b.*)$"
    )
    re_div = re.compile(
        rf"^(\s+{_SSA_RE}\s*=\s*)(fdiv)\s+((?:(?:{'|'.join(_FMF_TOKENS)})\s+)*)({_F32_TY_RE}\b.*)$"
    )
    re_fma = re.compile(
        rf"^(\s+{_SSA_RE}\s*=\s*(?:tail\s+)?call)\s+((?:(?:{'|'.join(_FMF_TOKENS)})\s+)*)(float\s+@llvm\.fma\.f32\(.*)$"
    )
    re_sfu = re.compile(
        rf"^(\s+{_SSA_RE}\s*=\s*(?:tail\s+)?call)\s+((?:(?:{'|'.join(_FMF_TOKENS)})\s+)*)(float\s+@llvm\.(sqrt|exp2)\.f32\(.*)$"
    )

    bin_add = (["contract"] if fma_contract else []) + (["reassoc"] if reassoc else [])
    div_add = (["arcp", "afn"] if arcp_div else []) + (["contract"] if fma_contract else []) + (["reassoc"] if reassoc else [])
    fma_add = (["contract"] if fma_contract else []) + (["reassoc"] if reassoc else [])

    out_lines: List[str] = []
    in_func = False
    for ln in ir_txt.splitlines():
        st = ln.strip()
        if st.startswith("define "):
            in_func = True
            out_lines.append(ln)
            continue
        if st == "}":
            in_func = False
            out_lines.append(ln)
            continue
        if (
            not in_func
            or "double" in ln
            or "f64" in ln
            or "atomicrmw" in ln
            or "@llvm.musa." in ln
            or st.startswith(";")
            or st.endswith(":")
        ):
            out_lines.append(ln)
            continue

        if bin_add and (m := re_bin.match(ln)):
            pfx, op, cur_f, rest = m.groups()
            out_lines.append(f"{pfx}{op} {_merge_fmf(cur_f, bin_add)} {rest}")
            continue
        if div_add and (m := re_div.match(ln)):
            pfx, op, cur_f, rest = m.groups()
            out_lines.append(f"{pfx}{op} {_merge_fmf(cur_f, div_add)} {rest}")
            continue
        if fma_add and (m := re_fma.match(ln)):
            pfx, cur_f, rest = m.groups()
            out_lines.append(f"{pfx} {_merge_fmf(cur_f, fma_add)} {rest}")
            continue
        if (afn_sfu or rsqrt_mode == "sqrt_afn") and (m := re_sfu.match(ln)):
            pfx, cur_f, rest, kind = m.groups()
            sfu_flags = ["afn"]
            if kind == "sqrt" and (arcp_div or rsqrt_mode == "sqrt_afn"):
                sfu_flags.append("arcp")
            out_lines.append(f"{pfx} {_merge_fmf(cur_f, sfu_flags)} {rest}")
            continue
        out_lines.append(ln)

    return "\n".join(out_lines) + ("\n" if ir_txt.endswith("\n") else "")


def apply_fastmath_preset(ir_txt: str, preset: Optional[str]) -> str:
    if not preset or preset == "none":
        return ir_txt
    if preset not in FASTMATH_PRESETS:
        raise ValueError(f"Unknown fastmath preset {preset}")
    out = patch_fp32_fastmath_safe(ir_txt, **FASTMATH_PRESETS[preset])
    audit_fastmath_diff(ir_txt, out)
    return out


def audit_fastmath_diff(before_ir: str, after_ir: str) -> Dict[str, int]:
    b_dbl = [ln for ln in before_ir.splitlines() if "double" in ln]
    a_dbl = [ln for ln in after_ir.splitlines() if "double" in ln]
    if b_dbl != a_dbl:
        raise AssertionError(f"FP64 touched by fastmath patch! before={len(b_dbl)} after={len(a_dbl)}")
    return {"double_lines_preserved": len(b_dbl)}


def patch_vscale_to_mul_bst4(ir_txt: str) -> str:
    """Replace 3-op splat+fmul `<4 x float>` with 1-op `@llvm.musa.mul.f.bst4.src1` (skipping `%inv_h`)."""
    if "declare <4 x float> @llvm.musa.mul.f.bst4.src1" not in ir_txt:
        ir_txt = ir_txt.replace(
            "declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1",
            "declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1\n"
            "declare <4 x float> @llvm.musa.mul.f.bst4.src1(float, <4 x float>) #1",
            1,
        )
    pat = re.compile(
        r"  (%\w+) = insertelement <4 x float> (?:undef|zeroinitializer), float ([^,\n]+), i32 0\n"
        r"  (%\w+) = shufflevector <4 x float> \1, <4 x float> (?:undef|zeroinitializer), <4 x i32> zeroinitializer\n"
        r"  (%\w+) = fmul(?: [a-z ]+)? <4 x float> \3, (%\w+)\n"
    )

    def _repl(m):
        if m.group(2).strip() == "%inv_h":
            return m.group(0)
        return f"  {m.group(4)} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {m.group(2)}, <4 x float> {m.group(5)})\n"

    out, _ = pat.subn(_repl, ir_txt)
    return out


def scalarize_bst4_src12(ir_txt: str, after_marker: Optional[str] = None) -> str:
    """Scalarize `fma.f.bst4.src12` to 4 scalar FMAs after `after_marker` to cut VGPR pressure on G06-M."""
    if "fma.f.bst4.src12" not in ir_txt:
        return ir_txt
    if "declare float @llvm.fma.f32(float, float, float)" not in ir_txt:
        ir_txt = ir_txt.replace(
            "declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1",
            "declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1\n"
            "declare float @llvm.fma.f32(float, float, float) #1",
            1,
        )
    idx = ir_txt.find(after_marker) if after_marker else 0
    if idx < 0:
        return ir_txt
    head, tail = ir_txt[:idx], ir_txt[idx:]
    pat = re.compile(
        r"^  (%\S+) = call <4 x float> @llvm\.musa\.fma\.f\.bst4\.src12\(float ([^,]+), <4 x float> ([^,]+), <4 x float> ([^)]+)\)$",
        re.M,
    )
    cnt = [0]

    def _repl(m):
        res, s, w, c = m.groups()
        k = cnt[0]
        cnt[0] += 1
        lines = []
        cur = "undef"
        for lane in range(4):
            wl, cl, fl = f"%_sw_{k}_{lane}", f"%_sc_{k}_{lane}", f"%_sf_{k}_{lane}"
            nv = res if lane == 3 else f"%_sv_{k}_{lane}"
            lines += [
                f"  {wl} = extractelement <4 x float> {w}, i32 {lane}",
                f"  {cl} = extractelement <4 x float> {c}, i32 {lane}",
                f"  {fl} = call float @llvm.fma.f32(float {s}, float {wl}, float {cl})",
                f"  {nv} = insertelement <4 x float> {cur}, float {fl}, i32 {lane}",
            ]
            cur = nv
        return "\n".join(lines)

    return head + pat.sub(_repl, tail)


def _apply_opt_attr(ir_txt: str, opt_attr: Optional[str]) -> str:
    if opt_attr == "min":
        return add_minsize_attr(ir_txt)
    if opt_attr == "opt":
        return add_optsize_attr(ir_txt)
    return ir_txt


# ==============================================================================
# PART 2: Compliance Helper `copy_f32_to_f64_nat`
# ==============================================================================
def emit_f32_to_f64_ir(fn_name: str = "copy_f32_to_f64_nat", block_n: int = 128) -> Tuple[str, int, int]:
    ir = MtgpuIR(fn_name)
    ir.begin_kernel(
        fn_name,
        ["ptr addrspace(1) readonly %src", "ptr addrspace(1) writeonly %dst", "i32 %cnt"],
        maxntidx=block_n,
    )
    idx = ir.iadd(ir.imul(ir.ctaid_x(), str(block_n)), ir.tid_x())
    ir.emit(f"  br i1 {ir.icmp('slt', idx, '%cnt')}, label %work, label %done")
    ir.emit("work:")
    i64 = ir.sext64(idx)
    ir.st_g("%dst", i64, ir.fpext(ir.ld_g("%src", i64, "float", 4)), "double", 8)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, 0


# ==============================================================================
# PART 3: 100% Compliant 6-Term Exact-FP32 `fp16x6` `rfr` (`M=32`, `384t`)
# ==============================================================================
def pack_w_ffmma32_fp16x6(W: np.ndarray) -> np.ndarray:
    """Exact 3-slice FP16 decomposition (`S1=2048, S2=4194304`) for 6-term `fp16x6` `ffmma.m16n16k32`."""
    f = np.ascontiguousarray(W, dtype=np.float32)
    w0 = f.astype(np.float16)
    r1 = f - w0.astype(np.float32)
    w1 = (r1 * np.float32(FP16X6_S1)).astype(np.float16)
    r2 = r1 - w1.astype(np.float32) * np.float32(FP16X6_INV1)
    w2 = (r2 * np.float32(FP16X6_S2)).astype(np.float16)
    planes = (w0, w1, w2)
    out_h = np.zeros((6, 3, 3, 32, 16), dtype=np.float16)
    nmap = (0, 2, 1, 3)
    for ni in range(6):
        n0 = ni * 16
        for ki in range(3):
            k0 = ki * 32
            for lane in range(32):
                kb_hi = lane >> 3
                k_par = (lane >> 2) & 1
                nb_grp = lane & 3
                for g in range(4):
                    kv = k0 + kb_hi * 8 + 2 * g + k_par
                    for t in range(4):
                        nv = n0 + nb_grp * 4 + nmap[t]
                        for sl in range(3):
                            out_h[ni, ki, sl, lane, 4 * g + t] = planes[sl][kv, nv]
    return np.ascontiguousarray(out_h.view(np.int32))


def emit_rof_m32_native(
    ir: MtgpuIR,
    tid: str,
    OFF_WA1: int,
    OFF_WA2: int,
    OFF_WP2: int,
    OFF_MEAN: int,
    OFF_ISTD: int,
    OFF_TE: int,
    OFF_BUFA: int,
    OFF_CACHE: int,
    OFF_MOM: int,
    OFF_LT: int,
) -> None:
    """Single-pass native `M=32` zero-bank-conflict SoA ROF (`384t`)."""
    M = 32
    sh_m = "5"
    m_mask = "31"
    zero = f32_lit(0.0)

    def c_idx(la_i, slot):
        if isinstance(slot, int):
            return ir.iadd(str(OFF_CACHE + slot * M), la_i)
        return ir.iadd(str(OFF_CACHE), ir.iadd(ir.ishl(slot, sh_m), la_i))

    def _sel4(c0, c1, c2, v0, v1, v2, v3):
        return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))

    def _bcast4(gb, val, k):
        return ir.shfl_idx_f32(val, gb if k == 0 else ir.iadd(gb, str(k)))

    def _st_d_dyn(la_i, col_i, val):
        nv = ir.fmul(ir.fsub(val, ir.ld_s(ir.iadd(str(OFF_MEAN), col_i))), ir.ld_s(ir.iadd(str(OFF_ISTD), col_i)))
        ir.st_s(ir.iadd(str(OFF_BUFA), ir.iadd(ir.ishl(col_i, sh_m), la_i)), nv)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %rf0_go, label %rf0_s\nrf0_go:")
    is_p = ir.icmp("uge", tid, "32")
    la0 = ir.iand(tid, m_mask)
    dv = ir.fsqrt(ir.fadd(ir.ld_s(ir.iadd(str(OFF_MOM), tid)), f32_lit(0.25)))
    ir.st_s(ir.iadd(str(OFF_CACHE), tid), ir.fdiv(f32_lit(1.0), dv))
    _st_d_dyn(la0, ir.sel(is_p, "61", "60", "i32"), dv)
    ir.emit("  br label %rf0_s\nrf0_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '160')}, label %rf1_a, label %rf1_bc\nrf1_a:")
    m_a = ir.ilshr(tid, sh_m)
    la_a = ir.iand(tid, m_mask)
    invp_a = ir.ld_s(c_idx(la_a, 1))
    m_base_a = ir.iadd(str(OFF_MOM + 22 * M), ir.iadd(ir.ishl(m_a, "7"), la_a))
    xm2_a = [ir.fmul(ir.ld_s(m_base_a if r == 0 else ir.iadd(m_base_a, str(r * M))), invp_a) for r in range(4)]
    a2_a = _align4_s(ir, xm2_a, OFF_WA2)
    wp0_a = [ir.ld_s_const(OFF_WP2 + r * 2) for r in range(4)]
    wp1_a = [ir.ld_s_const(OFF_WP2 + r * 2 + 1) for r in range(4)]
    ir.st_s(c_idx(la_a, ir.iadd("2", m_a)), ir.dot4(a2_a, wp0_a))
    ir.st_s(c_idx(la_a, ir.iadd("7", m_a)), ir.dot4(a2_a, wp1_a))
    m4_a = ir.ishl(m_a, "2")
    for r in range(4):
        ir.st_s(c_idx(la_a, ir.iadd(str(24 + r), m4_a)), xm2_a[r])
        ir.st_s(c_idx(la_a, ir.iadd(str(44 + r), m4_a)), a2_a[r])
    ir.emit("  br label %rf1a_e\nrf1_bc:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '288')}, label %rf1_b, label %rf1a_e\nrf1_b:")
    tb = ir.isub(tid, "160")
    ci_b = ir.ilshr(tb, sh_m)
    la_b = ir.iand(tb, m_mask)
    invp_b = ir.ld_s(c_idx(la_b, 1))
    w1_col = [ir.ld_s(ir.iadd(str(OFF_WA1 + r * 4), ci_b)) for r in range(4)]
    for m_i in range(3):
        mb_i = ir.iadd(str(OFF_MOM + (10 + m_i * 4) * M), la_b)
        v_a1 = ir.dot4([ir.fmul(ir.ld_s(mb_i if r == 0 else ir.iadd(mb_i, str(r * M))), invp_b) for r in range(4)], w1_col)
        ir.st_s(c_idx(la_b, ir.iadd(str(12 + m_i * 4), ci_b)), v_a1)
    ir.emit("  br label %rf1a_e\nrf1a_e:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %rf1_c, label %rf1_te\nrf1_c:")
    ch_c = ir.ilshr(tid, sh_m)
    la_c = ir.iand(tid, m_mask)
    _st_d_dyn(la_c, ch_c, ir.fmul(ir.ld_s(ir.iadd(str(OFF_MOM + 2 * M), tid)), ir.ld_s(c_idx(la_c, 0))))
    ir.emit("  br label %rf1_s\nrf1_te:")
    td = ir.isub(tid, "256")
    ch_t = ir.ilshr(td, sh_m)
    la_d = ir.iand(td, m_mask)
    lt_d = ir.bitcast(ir.ld_s(ir.iadd(str(OFF_LT), la_d)), "float", "i32")
    te_b = ir.ishl(lt_d, "3")
    _st_d_dyn(la_d, ir.iadd("62", ch_t), ir.ld_s(ir.iadd(str(OFF_TE), ir.iadd(te_b, ch_t))))
    _st_d_dyn(la_d, ir.iadd("66", ch_t), ir.ld_s(ir.iadd(str(OFF_TE + 4), ir.iadd(te_b, ch_t))))
    ir.emit("  br label %rf1_s\nrf1_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '320')}, label %rf2_g, label %rf2a_e\nrf2_g:")
    pk = ir.ilshr(tid, sh_m)
    la_g = ir.iand(tid, m_mask)
    i0_g = ir.sel(ir.icmp("ult", pk, "4"), "0", ir.sel(ir.icmp("ult", pk, "7"), "1", ir.sel(ir.icmp("ult", pk, "9"), "2", "3", "i32"), "i32"), "i32")
    j0_g = ir.sel(ir.icmp("ult", pk, "4"), pk, ir.sel(ir.icmp("ult", pk, "7"), ir.isub(pk, "3"), ir.sel(ir.icmp("eq", pk, "7"), "2", "3", "i32"), "i32"), "i32")
    sc_g = ir.sel(ir.icmp("eq", i0_g, j0_g), f32_lit(1.0), f32_lit(S2))
    g1_v = zero
    for m_i in range(3):
        g1_v = ir.fma(ir.ld_s(c_idx(la_g, ir.iadd(str(12 + m_i * 4), i0_g))), ir.ld_s(c_idx(la_g, ir.iadd(str(12 + m_i * 4), j0_g))), g1_v)
    _st_d_dyn(la_g, ir.iadd("8", pk), ir.fmul(sc_g, g1_v))
    g2_v = zero
    for m_i in range(5):
        g2_v = ir.fma(ir.ld_s(c_idx(la_g, ir.iadd(str(44 + m_i * 4), i0_g))), ir.ld_s(c_idx(la_g, ir.iadd(str(44 + m_i * 4), j0_g))), g2_v)
    _st_d_dyn(la_g, ir.iadd("18", pk), ir.fmul(sc_g, g2_v))
    ir.emit("  br label %rf2a_e\nrf2a_e:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %rf2_b2, label %rf2_q\nrf2_b2:")
    ci_2 = ir.ilshr(tid, sh_m)
    la_2 = ir.iand(tid, m_mask)
    c0_2 = ir.icmp("eq", ci_2, "0")
    c1_2 = ir.icmp("eq", ci_2, "1")
    c2_2 = ir.icmp("eq", ci_2, "2")
    pv_s = [ir.ld_s(c_idx(la_2, 2 + m)) for m in range(5)]
    qv_s = [ir.ld_s(c_idx(la_2, 7 + m)) for m in range(5)]
    ub = [_sel4(c0_2, c1_2, c2_2, pv_s[m], pv_s[m], pv_s[m], qv_s[m]) for m in range(5)]
    vb = [_sel4(c0_2, c1_2, c2_2, pv_s[m], pv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    wb = [_sel4(c0_2, c1_2, c2_2, pv_s[m], qv_s[m], qv_s[m], qv_s[m]) for m in range(5)]
    _st_d_dyn(la_2, ir.iadd("48", ci_2), ir.fmul(_sel4(c0_2, c1_2, c2_2, f32_lit(1.0), f32_lit(S3), f32_lit(S3), f32_lit(1.0)), _b222_T_ir(ir, ub, vb, wb)))
    ir.emit("  br label %rf2_s\nrf2_q:")
    tq = ir.isub(tid, "128")
    bi = ir.ilshr(tq, "7")
    t2 = ir.iand(tq, "127")
    la2 = ir.ilshr(t2, "2")
    ci2 = ir.iand(t2, "3")
    gb2 = ir.iand(ir.iand(tq, "31"), "28")
    c0_q = ir.icmp("eq", ci2, "0")
    c1_q = ir.icmp("eq", ci2, "1")
    c2_q = ir.icmp("eq", ci2, "2")
    pb0 = ir.sel(ir.icmp("eq", bi, "0"), "2", "7", "i32")
    pv = [ir.ld_s(c_idx(la2, ir.iadd(pb0, str(k)))) for k in range(5)]
    Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4]))
    Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2])
    Q01 = ir.fmul(f32_lit(INV_S2), pv[0])
    Q12 = ir.fmul(f32_lit(INV_S2), pv[1])
    Q02 = ir.fmul(f32_lit(INV_S2), pv[3])
    ax = ir.ld_s(c_idx(la2, ir.iadd("12", ci2)))
    ay = ir.ld_s(c_idx(la2, ir.iadd("16", ci2)))
    az = ir.ld_s(c_idx(la2, ir.iadd("20", ci2)))
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az)
    qy = ir.dot3(Q01, Q11, Q12, ax, ay, az)
    qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    _st_d_dyn(la2, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci2), ir.dot3(qx, qy, qz, qx, qy, qz))
    c0_v = ir.dot3(ir.ld_s(c_idx(la2, 12)), ir.ld_s(c_idx(la2, 16)), ir.ld_s(c_idx(la2, 20)), qx, qy, qz)
    _st_d_dyn(la2, ir.iadd(ir.iadd("28", bi), ir.ishl(ci2, "1")), ir.fmul(ir.sel(c0_q, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2)), c0_v))
    q1x = _sel4(c0_q, c1_q, c2_q, _bcast4(gb2, qx, 1), _bcast4(gb2, qx, 2), _bcast4(gb2, qx, 3), _bcast4(gb2, qx, 2))
    q1y = _sel4(c0_q, c1_q, c2_q, _bcast4(gb2, qy, 1), _bcast4(gb2, qy, 2), _bcast4(gb2, qy, 3), _bcast4(gb2, qy, 2))
    q1z = _sel4(c0_q, c1_q, c2_q, _bcast4(gb2, qz, 1), _bcast4(gb2, qz, 2), _bcast4(gb2, qz, 3), _bcast4(gb2, qz, 2))
    a1i = ir.sel(ir.icmp("ult", ci2, "3"), "1", "2", "i32")
    c1_v = ir.dot3(ir.ld_s(c_idx(la2, ir.iadd("12", a1i))), ir.ld_s(c_idx(la2, ir.iadd("16", a1i))), ir.ld_s(c_idx(la2, ir.iadd("20", a1i))), q1x, q1y, q1z)
    _st_d_dyn(la2, ir.iadd(ir.iadd("36", bi), ir.ishl(ci2, "1")), ir.fmul(_sel4(c0_q, c1_q, c2_q, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5)), c1_v))
    a2i = ir.sel(c0_q, "2", "3", "i32")
    c2_v = ir.dot3(ir.ld_s(c_idx(la2, ir.iadd("12", a2i))), ir.ld_s(c_idx(la2, ir.iadd("16", a2i))), ir.ld_s(c_idx(la2, ir.iadd("20", a2i))), _bcast4(gb2, qx, 3), _bcast4(gb2, qy, 3), _bcast4(gb2, qz, 3))
    ir.emit(f"  br i1 {ir.icmp('ult', ci2, '2')}, label %rf2_c2s, label %rf2_s\nrf2_c2s:")
    _st_d_dyn(la2, ir.iadd(ir.iadd("44", bi), ir.ishl(ci2, "1")), ir.fmul(ir.sel(c0_q, f32_lit(INV_NEG_S5_S2), f32_lit(INV_NEG_S5)), c2_v))
    ir.emit("  br label %rf2_s\nrf2_s:")
    ir.syncthreads()


def emit_roba_m32_native_stg4(
    ir: MtgpuIR,
    tid_r: str,
    base_n: str,
    OFF_WA1: int,
    OFF_WA2: int,
    OFF_WP2: int,
    OFF_ISTD: int,
    OFF_BUFA: int,
    OFF_CACHE: int,
    OFF_SCR: int,
    OFF_DMST: int,
    OFF_MOM: int,
) -> None:
    """Single-pass native `M=32` zero-bank-conflict SoA ROBA + zero-`udiv 12` 384t 128-bit `st_g4` flush."""
    M = 32
    sh_m = "5"
    m_mask = "31"
    zero = f32_lit(0.0)

    def c_idx(la_i, slot):
        return ir.iadd(str(OFF_CACHE + slot * M), la_i) if isinstance(slot, int) else ir.iadd(str(OFF_CACHE), ir.iadd(ir.ishl(slot, sh_m), la_i))

    def s_idx(la_i, slot):
        return ir.iadd(str(OFF_SCR + slot * M), la_i) if isinstance(slot, int) else ir.iadd(str(OFF_SCR), ir.iadd(ir.ishl(slot, sh_m), la_i))

    def dm_idx(la_i, slot):
        return ir.iadd(str(OFF_DMST + slot * M), la_i) if isinstance(slot, int) else ir.iadd(str(OFF_DMST), ir.iadd(ir.ishl(slot, sh_m), la_i))

    def _ld_msv(la_i, ch_i):
        return ir.ld_s(ir.iadd(str(OFF_MOM), ir.iadd(ir.ishl(ch_i, sh_m), la_i)))

    def _ld_dd(la_i, col):
        return ir.fmul(ir.ld_s(ir.iadd(str(OFF_BUFA + col * M), la_i)), ir.ld_s_const(OFF_ISTD + col))

    def _ld_ddd(la_i, col_i):
        return ir.fmul(ir.ld_s(ir.iadd(str(OFF_BUFA), ir.iadd(ir.ishl(col_i, sh_m), la_i))), ir.ld_s(ir.iadd(str(OFF_ISTD), col_i)))

    def _sel4(c0, c1, c2, v0, v1, v2, v3):
        return ir.sel(c0, v0, ir.sel(c1, v1, ir.sel(c2, v2, v3)))

    def _sel4_i(c0, c1, c2, v0, v1, v2, v3):
        return ir.sel(c0, str(v0), ir.sel(c1, str(v1), ir.sel(c2, str(v2), str(v3), "i32"), "i32"), "i32")

    def _q_to_p(M00, M11, M22, M01, M12, M02):
        return [
            ir.fmul(M01, f32_lit(INV_S2)),
            ir.fmul(M12, f32_lit(INV_S2)),
            ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
            ir.fmul(M02, f32_lit(INV_S2)),
            ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2)),
        ]

    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    g2_cols = ((18, 19, 20, 21), (19, 22, 23, 24), (20, 23, 25, 26), (21, 24, 26, 27))

    ir.emit(f"  br i1 {ir.icmp('ult', tid_r, '128')}, label %rbp_g0, label %rbp_g12\nrbp_g0:")
    la0 = ir.ilshr(tid_r, "2")
    ci0 = ir.iand(tid_r, "3")
    c0_0 = ir.icmp("eq", ci0, "0")
    c1_0 = ir.icmp("eq", ci0, "1")
    c2_0 = ir.icmp("eq", ci0, "2")
    inv0 = ir.ld_s(c_idx(la0, 0))
    s0_a = _ld_msv(la0, ir.iadd("2", ci0))
    dx0_a = _ld_ddd(la0, ci0)
    s0_b = _ld_msv(la0, ir.iadd("6", ci0))
    dx0_b = _ld_ddd(la0, ir.iadd("4", ci0))
    d0_sum = ir.shfl_sum4(ir.fmul(ir.fneg(ir.fma(dx0_b, s0_b, ir.fmul(dx0_a, s0_a))), ir.fmul(inv0, inv0)))
    dm0_v = ir.fmul(ir.fadd(_ld_dd(la0, 60), d0_sum), ir.fmul(f32_lit(0.5), inv0))
    ir.emit(f"  br i1 {c0_0}, label %rbp_dm0, label %rbp_dm0e\nrbp_dm0:")
    ir.st_s(dm_idx(la0, 0), dm0_v)
    ir.st_s(dm_idx(la0, 2), zero)
    ir.st_s(dm_idx(la0, 3), zero)
    for zc in range(44, 48):
        ir.st_s(dm_idx(la0, zc), zero)
    ir.emit("  br label %rbp_dm0e\nrbp_dm0e:")
    ir.st_s(dm_idx(la0, ir.iadd("4", ci0)), ir.fmul(dx0_a, inv0))
    ir.st_s(dm_idx(la0, ir.iadd("8", ci0)), ir.fmul(dx0_b, inv0))
    d1_0 = zero
    d1_1 = zero
    d1_2 = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = _sel4_i(c0_0, c1_0, c2_0, 8 + kt[0], 8 + kt[1], 8 + kt[2], 8 + kt[3])
        sc = _sel4(c0_0, c1_0, c2_0, f32_lit(2.0 if col == 0 else S2), f32_lit(2.0 if col == 1 else S2), f32_lit(2.0 if col == 2 else S2), f32_lit(2.0 if col == 3 else S2))
        sv = ir.fmul(sc, _ld_ddd(la0, cidx))
        d1_0 = ir.fmul(sv, ir.ld_s(c_idx(la0, 12 + col))) if col == 0 else ir.fma(sv, ir.ld_s(c_idx(la0, 12 + col)), d1_0)
        d1_1 = ir.fmul(sv, ir.ld_s(c_idx(la0, 16 + col))) if col == 0 else ir.fma(sv, ir.ld_s(c_idx(la0, 16 + col)), d1_1)
        d1_2 = ir.fmul(sv, ir.ld_s(c_idx(la0, 20 + col))) if col == 0 else ir.fma(sv, ir.ld_s(c_idx(la0, 20 + col)), d1_2)
    ir.st_s(s_idx(la0, ir.iadd("24", ci0)), d1_0)
    ir.st_s(s_idx(la0, ir.iadd("28", ci0)), d1_1)
    ir.st_s(s_idx(la0, ir.iadd("32", ci0)), d1_2)
    ir.emit("  br label %rbp_s1a\nrbp_g12:")
    is_b0 = ir.icmp("ult", tid_r, "256")
    bi = ir.sel(is_b0, "0", "1", "i32")
    t12 = ir.isub(tid_r, ir.sel(is_b0, "128", "256", "i32"))
    la12 = ir.ilshr(t12, "2")
    ci12 = ir.iand(t12, "3")
    c0_12 = ir.icmp("eq", ci12, "0")
    c1_12 = ir.icmp("eq", ci12, "1")
    c2_12 = ir.icmp("eq", ci12, "2")
    cx = zero
    cy = zero
    cz = zero
    for col in range(4):
        kt = tri_cols[col]
        cidx = ir.iadd(bi, _sel4_i(c0_12, c1_12, c2_12, 28 + kt[0] * 2, 28 + kt[1] * 2, 28 + kt[2] * 2, 28 + kt[3] * 2))
        sc = _sel4(
            c0_12, c1_12, c2_12,
            f32_lit(2.0 * INV_NEG_S5 if col == 0 else INV_NEG_S5_S2),
            f32_lit(2.0 * INV_NEG_S5 if col == 1 else INV_NEG_S5_S2),
            f32_lit(2.0 * INV_NEG_S5 if col == 2 else INV_NEG_S5_S2),
            f32_lit(2.0 * INV_NEG_S5 if col == 3 else INV_NEG_S5_S2),
        )
        cmv = ir.fmul(sc, _ld_ddd(la12, cidx))
        cx = ir.fmul(cmv, ir.ld_s(c_idx(la12, 12 + col))) if col == 0 else ir.fma(cmv, ir.ld_s(c_idx(la12, 12 + col)), cx)
        cy = ir.fmul(cmv, ir.ld_s(c_idx(la12, 16 + col))) if col == 0 else ir.fma(cmv, ir.ld_s(c_idx(la12, 16 + col)), cy)
        cz = ir.fmul(cmv, ir.ld_s(c_idx(la12, 20 + col))) if col == 0 else ir.fma(cmv, ir.ld_s(c_idx(la12, 20 + col)), cz)
    pb0 = ir.sel(is_b0, "2", "7", "i32")
    pv2 = ir.ld_s(c_idx(la12, ir.iadd(pb0, "2")))
    pv4 = ir.ld_s(c_idx(la12, ir.iadd(pb0, "4")))
    Q00 = ir.fma(f32_lit(-INV_S6), pv2, ir.fmul(f32_lit(INV_S2), pv4))
    Q11 = ir.fma(f32_lit(-INV_S6), pv2, ir.fmul(f32_lit(-INV_S2), pv4))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv2)
    Q01 = ir.fmul(f32_lit(INV_S2), ir.ld_s(c_idx(la12, pb0)))
    Q12 = ir.fmul(f32_lit(INV_S2), ir.ld_s(c_idx(la12, ir.iadd(pb0, "1"))))
    Q02 = ir.fmul(f32_lit(INV_S2), ir.ld_s(c_idx(la12, ir.iadd(pb0, "3"))))
    ax = ir.ld_s(c_idx(la12, ir.iadd("12", ci12)))
    ay = ir.ld_s(c_idx(la12, ir.iadd("16", ci12)))
    az = ir.ld_s(c_idx(la12, ir.iadd("20", ci12)))
    dqc = ir.fmul(f32_lit(2.0), _ld_ddd(la12, ir.iadd(ir.iadd("52", ir.ishl(bi, "2")), ci12)))
    dqx = ir.fmul(dqc, ir.dot3(Q00, Q01, Q02, ax, ay, az))
    dqy = ir.fmul(dqc, ir.dot3(Q01, Q11, Q12, ax, ay, az))
    dqz = ir.fmul(dqc, ir.dot3(Q02, Q12, Q22, ax, ay, az))
    tx = ir.fadd(dqx, cx)
    ty = ir.fadd(dqy, cy)
    tz = ir.fadd(dqz, cz)
    da_off = ir.sel(is_b0, "36", "48", "i32")
    ir.st_s(s_idx(la12, ir.iadd(da_off, ci12)), ir.dot3(Q00, Q01, Q02, tx, ty, tz))
    ir.st_s(s_idx(la12, ir.iadd(ir.iadd(da_off, "4"), ci12)), ir.dot3(Q01, Q11, Q12, tx, ty, tz))
    ir.st_s(s_idx(la12, ir.iadd(ir.iadd(da_off, "8"), ci12)), ir.dot3(Q02, Q12, Q22, tx, ty, tz))
    ux = ir.fma(f32_lit(0.5), cx, dqx)
    uy = ir.fma(f32_lit(0.5), cy, dqy)
    uz = ir.fma(f32_lit(0.5), cz, dqz)
    q00 = ir.shfl_sum4(ir.fmul(ux, ax))
    q11 = ir.shfl_sum4(ir.fmul(uy, ay))
    q22 = ir.shfl_sum4(ir.fmul(uz, az))
    q01 = ir.shfl_sum4(ir.fma(ux, ay, ir.fmul(uy, ax)))
    q12 = ir.shfl_sum4(ir.fma(uy, az, ir.fmul(uz, ay)))
    q02 = ir.shfl_sum4(ir.fma(ux, az, ir.fmul(uz, ax)))
    dp_b = _q_to_p(q00, q11, q22, q01, q12, q02)
    ir.emit(f"  br i1 {c0_12}, label %rbp_sp, label %rbp_s1a\nrbp_sp:")
    dst_p = ir.sel(is_b0, "1", "6", "i32")
    for k in range(5):
        ir.st_s(s_idx(la12, ir.iadd(dst_p, str(k))), dp_b[k])
    ir.emit("  br label %rbp_s1a\nrbp_s1a:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid_r, '128')}, label %rbp_g3, label %rbp_c4\nrbp_g3:")
    la3 = ir.ilshr(tid_r, "2")
    ki = ir.iand(tid_r, "3")
    is_k0 = ir.icmp("eq", ki, "0")
    is_k1 = ir.icmp("eq", ki, "1")
    u_off = ir.sel(ir.icmp("ult", ki, "2"), "2", "7", "i32")
    v_off = ir.sel(is_k0, "2", "7", "i32")
    u = [ir.ld_s(c_idx(la3, ir.iadd(u_off, str(k)))) for k in range(5)]
    v = [ir.ld_s(c_idx(la3, ir.iadd(v_off, str(k)))) for k in range(5)]
    cp_v = ir.sel(ir.icmp("ult", ki, "3"), ir.fmul(ir.sel(is_k0, f32_lit(3.0), ir.sel(is_k1, f32_lit(2.0 * S3), f32_lit(S3))), _ld_ddd(la3, ir.sel(is_k0, "48", ir.sel(is_k1, "49", "50", "i32"), "i32"))), zero)
    cq_v = ir.sel(ir.icmp("ult", ki, "3"), ir.fmul(ir.sel(is_k0, f32_lit(S3), ir.sel(is_k1, f32_lit(2.0 * S3), f32_lit(3.0))), _ld_ddd(la3, ir.sel(is_k0, "49", ir.sel(is_k1, "50", "51", "i32"), "i32"))), zero)
    ca, cb_c, cc, ncb, ncc = f32_lit(C_A), f32_lit(C_B), f32_lit(C_C), f32_lit(-C_B), f32_lit(-C_C)

    def _emit_b2_m(m_i, gv):
        dp_s = ir.shfl_sum4(ir.fmul(cp_v, gv))
        dq_s = ir.shfl_sum4(ir.fmul(cq_v, gv))
        ir.emit(f"  br i1 {is_k0}, label %b2st_{m_i}, label %b2se_{m_i}\nb2st_{m_i}:")
        ir.st_s(s_idx(la3, 11 + m_i), dp_s)
        ir.st_s(s_idx(la3, 16 + m_i), dq_s)
        ir.emit(f"  br label %b2se_{m_i}\nb2se_{m_i}:")

    _emit_b2_m(0, ir.fma(ncb, ir.fma(u[1], v[3], ir.fmul(u[3], v[1])), ir.fmul(ca, ir.fma(u[0], v[2], ir.fmul(u[2], v[0])))))
    _emit_b2_m(1, ir.fma(cb_c, ir.fsub(ir.fma(u[1], v[4], ir.fmul(u[4], v[1])), ir.fma(u[0], v[3], ir.fmul(u[3], v[0]))), ir.fmul(ncc, ir.fma(u[1], v[2], ir.fmul(u[2], v[1])))))
    _emit_b2_m(2, ir.fma(ncc, ir.fma(u[1], v[1], ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fsub(ir.fma(u[0], v[0], ir.fmul(u[4], v[4])), ir.fmul(u[2], v[2])))))
    _emit_b2_m(3, ir.fma(ncb, ir.fadd(ir.fma(u[3], v[4], ir.fmul(u[4], v[3])), ir.fma(u[0], v[1], ir.fmul(u[1], v[0]))), ir.fmul(ncc, ir.fma(u[2], v[3], ir.fmul(u[3], v[2])))))
    _emit_b2_m(4, ir.fma(cb_c, ir.fsub(ir.fmul(u[1], v[1]), ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fma(u[2], v[4], ir.fmul(u[4], v[2])))))
    ir.emit("  br label %rbp_s1\nrbp_c4:")
    t4 = ir.isub(tid_r, "128")
    ir.emit(f"  br i1 {ir.icmp('ult', t4, '160')}, label %rbp_g4, label %rbp_s1\nrbp_g4:")
    la4 = ir.iand(t4, m_mask)
    m4 = ir.ilshr(t4, sh_m)
    m4_4 = ir.ishl(m4, "2")
    a2v = [ir.ld_s(c_idx(la4, ir.iadd(str(44 + r), m4_4))) for r in range(4)]
    for rk in range(4):
        ck = g2_cols[rk]
        ac = ir.fmul(a2v[0], ir.fmul(f32_lit(2.0 if rk == 0 else S2), _ld_dd(la4, ck[0])))
        for j in range(1, 4):
            ac = ir.fma(a2v[j], ir.fmul(f32_lit(2.0 if rk == j else S2), _ld_dd(la4, ck[j])), ac)
        ir.st_s(s_idx(la4, ir.iadd(str(64 + rk), m4_4)), ac)
    ir.emit("  br label %rbp_s1\nrbp_s1:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid_r, '128')}, label %rbp_p2a, label %rbp_p2bc\nrbp_p2a:")
    la = ir.ilshr(tid_r, "2")
    ci = ir.iand(tid_r, "3")
    invp = ir.ld_s(c_idx(la, 1))
    w1_row = [ir.ld_s(ir.iadd(str(OFF_WA1), ir.iadd(ir.ishl(ci, "2"), str(j)))) for j in range(4)]
    dp1 = zero
    for m in range(3):
        dx1_mc = ir.dot4([ir.fadd(ir.fadd(ir.ld_s(s_idx(la, 24 + m * 4 + j)), ir.ld_s(s_idx(la, 36 + m * 4 + j))), ir.ld_s(s_idx(la, 48 + m * 4 + j))) for j in range(4)], w1_row)
        dp1 = ir.fma(dx1_mc, ir.fmul(_ld_msv(la, ir.iadd(str(10 + m * 4), ci)), invp), dp1)
        ir.st_s(dm_idx(la, ir.iadd(str(12 + m * 4), ci)), ir.fmul(dx1_mc, invp))
    dp1_s = ir.shfl_sum4(dp1)
    ir.emit(f"  br i1 {ir.icmp('eq', ci, '0')}, label %p2a_dp, label %rbp_s2\np2a_dp:")
    ir.st_s(s_idx(la, 84), dp1_s)
    ir.emit("  br label %rbp_s2\nrbp_p2bc:")
    tb = ir.isub(tid_r, "128")
    ir.emit(f"  br i1 {ir.icmp('ult', tb, '160')}, label %rbp_p2b, label %rbp_s2\nrbp_p2b:")
    mb = ir.ilshr(tb, sh_m)
    lab = ir.iand(tb, m_mask)
    mb4 = ir.ishl(mb, "2")
    invpb = ir.ld_s(c_idx(lab, 1))
    dpm = ir.fadd(ir.ld_s(s_idx(lab, ir.iadd("1", mb))), ir.ld_s(s_idx(lab, ir.iadd("11", mb))))
    dqm = ir.fadd(ir.ld_s(s_idx(lab, ir.iadd("6", mb))), ir.ld_s(s_idx(lab, ir.iadd("16", mb))))
    g2m = [ir.ld_s(s_idx(lab, ir.iadd(str(64 + k), mb4))) for k in range(4)]
    da2_m = [ir.fma(dqm, ir.ld_s_const(OFF_WP2 + k * 2 + 1), ir.fma(dpm, ir.ld_s_const(OFF_WP2 + k * 2), g2m[k])) for k in range(4)]
    dx2_m = _align4_T_s(ir, da2_m, OFF_WA2)
    ir.st_s(s_idx(lab, ir.iadd("85", mb)), ir.dot4(dx2_m, [ir.ld_s(c_idx(lab, ir.iadd(str(24 + k), mb4))) for k in range(4)]))
    for k in range(4):
        ir.st_s(dm_idx(lab, ir.iadd(str(24 + k), mb4)), ir.fmul(dx2_m[k], invpb))
    ir.emit("  br label %rbp_s2\nrbp_s2:")
    ir.syncthreads()

    # Zero-`udiv 12` 384t 128-bit `st_g4` flush (`(t * 5462) >> 16 == t // 12` exact for all `0 <= t < 384`!)
    t_f = ir.tid_x()
    la_f = ir.ilshr(ir.imul(t_f, "5462"), "16")
    c4_f = ir.isub(t_f, ir.imul(la_f, "12"))
    ag_f = ir.iadd(base_n, la_f)
    ir.emit(f"  br i1 {ir.icmp('slt', ag_f, '%N')}, label %fl_go, label %fl_dn\nfl_go:")
    ch0 = ir.ishl(c4_f, "2")
    vs = [ir.ld_s(dm_idx(la_f, ch0 if k == 0 else ir.ior(ch0, str(k), "i32"))) for k in range(4)]
    ir.emit(f"  br i1 {ir.icmp('eq', c4_f, '0')}, label %fl_dm1, label %fl_st\nfl_dm1:")
    invp_f = ir.ld_s(c_idx(la_f, 1))
    s_dp = ir.ld_s(s_idx(la_f, 84))
    for k in range(5):
        s_dp = ir.fadd(s_dp, ir.ld_s(s_idx(la_f, 85 + k)))
    dm1_v = ir.fmul(ir.fsub(_ld_dd(la_f, 61), ir.fmul(s_dp, invp_f)), ir.fmul(f32_lit(0.5), invp_f))
    ir.emit("  br label %fl_st\nfl_st:")
    v1_phi = ir.tmp("fl_v1")
    ir.emit(f"  {v1_phi} = phi float [ {vs[1]}, %fl_go ], [ {dm1_v}, %fl_dm1 ]")
    vec = "undef"
    for idx, val in enumerate((vs[0], v1_phi, vs[2], vs[3])):
        nv = ir.tmp(f"fv{idx}")
        ir.emit(f"  {nv} = insertelement {VEC4} {vec}, float {val}, i32 {idx}")
        vec = nv
    go64 = ir.iadd(ir.imul(ir.zext64(ag_f), "48", "i64"), ir.zext64(ch0), "i64")
    gp = ir.tmp("fgp")
    ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) %dm_out, i64 {go64}")
    ir.emit(f"  store {VEC4} {vec}, ptr addrspace(1) {gp}, align 16\n  br label %fl_dn\nfl_dn:")


def emit_rfr_fp16x6_m32_ir(
    fn_name: str,
    *,
    kmode: str = "sw_3acc",
    fmask: int = 0,
    ds0_parts_reg: int = 1,
    interleave_split: bool = True,
    rof_rsqrt: bool = True,
    stripe_panels: bool = False,
    rotate_panels: bool = False,
    striped_weights: bool = False,
    reverse_k: bool = False,
) -> Tuple[str, int, int]:
    """100% Compliant 6-term exact-FP32 `fp16x6` `rfr` (`M=32`, `384t`, `47.2 KB` SMEM).
    - `fmask=0`: `88r/0B/3b/SM` (A01-L champion, `-12.2 us`)
    - `fmask=1<<0`: `80r/0B/4b/SM` (A08-L champion, `-6.9 us`)
    """
    M = 32
    nthreads = 384
    S_H = 48
    OFF_S0 = 0
    OFF_S1 = M * S_H
    OFF_S2 = 2 * M * S_H
    OFF_DS1 = 3 * M * S_H
    OFF_DS0_EX = 7680
    OFF_ROF_BUFA = 4608
    OFF_ROF_BUFB = 6912
    OFF_ROF_MEAN = 8256
    OFF_ROF_TE = 8328
    OFF_ROF_LT = 8392
    OFF_LIVE = 9216 if ds0_parts_reg == 1 else 8448
    OFF_DD = 0
    OFF_ROBA_SCR = 2304
    OFF_ROBA_DMST = 5184
    OFF_CACHE = OFF_LIVE
    OFF_MOMS = OFF_CACHE + 2048
    OFF_WA1 = OFF_MOMS + 704
    OFF_WA2 = OFF_WA1 + 16
    OFF_WP2 = OFF_WA2 + 16
    OFF_ISTD = OFF_WP2 + 8
    smem_bytes = (((OFF_ISTD + 70) * 4 + 15) // 16) * 16

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl(f"declare {I8} @{_MMA_OP}({I8}, {I8}, {I8}, i32, i32, i32) #1")
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl(f"declare {VEC4} @llvm.musa.fma.f.bst4.src012({VEC4}, {VEC4}, {VEC4}) #1")
    ir.decl(f"declare {VEC4} @llvm.musa.fma.f.bst4.src12(float, {VEC4}, {VEC4}) #1")
    ir.decl(f"declare {VEC4} @llvm.musa.mul.f.bst4.src01({VEC4}, {VEC4}) #1")
    ir.decl(f"declare {VEC4} @llvm.musa.mul.f.bst4.src1(float, {VEC4}) #1")
    ir.decl(f"declare {VEC4} @llvm.musa.add.f.bst4.src01({VEC4}, {VEC4}) #1")
    ir.decl(f"declare {VEC4} @llvm.musa.add.f.bst4.src1(float, {VEC4}) #1")
    ir.decl(f"declare {VEC4} @llvm.musa.exp2.f.bst4({VEC4}) #1")
    ir.decl(f"declare {VEC4} @llvm.musa.rcp.f.bst4({VEC4}) #1")

    ir.begin_kernel(fn_name, _ROF_FIT_ROB_ARGS, maxntidx=nthreads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)
    zero = f32_lit(0.0)
    base_n = ir.ishl(bid, "5")
    n64 = ir.sext64("%N")

    for src_ptr, dst, n_el, add_eye in (("%wa1", OFF_WA1, 16, True), ("%wa2", OFF_WA2, 16, True), ("%wp2", OFF_WP2, 8, False)):
        lt, le = ir.lbl("pc"), ir.lbl("pce")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}\n{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(ir.iadd(tid, str(dst)), v)
        ir.emit(f"  br label %{le}\n{le}:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %p_ms, label %p_te_c\np_ms:")
    ir.st_s(ir.iadd(tid, str(OFF_ROF_MEAN)), ir.ld_g("%mean", tid64))
    ir.st_s(ir.iadd(tid, str(OFF_ISTD)), ir.ld_g("%inv_std", tid64))
    ir.emit("  br label %p_te_c\np_te_c:")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, ir.ishl('%K', '3'))}, label %p_te, label %p_lt_c\np_te:")
    ir.st_s(ir.iadd(tid, str(OFF_ROF_TE)), ir.ld_g("%te", tid64))
    ir.emit("  br label %p_lt_c\np_lt_c:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %p_lt, label %p_mom\np_lt:")
    at_lt = ir.iadd(base_n, tid)
    ok_lt = ir.icmp("slt", at_lt, "%N")
    lt_v = ir.sel(ok_lt, ir.ld_g("%ltype", ir.sext64(ir.sel(ok_lt, at_lt, "0", "i32")), "i32", 4), "0", "i32")
    ir.st_s(ir.iadd(str(OFF_ROF_LT), tid), ir.bitcast(lt_v, "i32", "float"))
    ir.emit("  br label %p_mom\np_mom:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '336')}, label %m_go, label %m_dn\nm_go:")
    ch_m = ir.ilshr(tid, "3")
    la4_m = ir.ishl(ir.iand(tid, "7"), "2")
    at4_m = ir.iadd(base_n, la4_m)
    dst_b = ir.iadd(str(OFF_ROF_BUFB), ir.iadd(ir.ishl(ch_m, "5"), la4_m))
    ir.emit(f"  br i1 {ir.icmp('eq', ir.iand('%N', '15'), '0')}, label %m_bt, label %m_sl\nm_bt:")
    ok_bt = ir.icmp("slt", at4_m, "%N")
    bt_go = ir.iadd(
        ir.imul(ir.zext64(ir.ilshr(at4_m, "4")), "672", "i64"),
        ir.zext64(ir.ior(ir.ishl(ch_m, "4"), ir.iand(la4_m, "12"), "i32")),
        "i64",
    )
    vbt, pbt = ir.tmp("vbt"), ir.tmp("pbt")
    ir.emit(f"  {pbt} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.sel(ok_bt, bt_go, '0', 'i64')}")
    ir.emit(f"  {vbt} = load {VEC4}, ptr addrspace(1) {pbt}, align 16")
    vbt_s = ir.sel(ok_bt, vbt, "zeroinitializer", VEC4)
    p_sb = ir.tmp("psb")
    ir.emit(f"  {p_sb} = getelementptr float, ptr addrspace(3) @global_smem, i32 {dst_b}\n  store {VEC4} {vbt_s}, ptr addrspace(3) {p_sb}, align 16")
    ir.emit(f"  br i1 {ir.icmp('ult', ch_m, '22')}, label %m_bt_sv, label %m_dn\nm_bt_sv:")
    p_sv = ir.tmp("psv")
    ir.emit(f"  {p_sv} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_MOMS), ir.iadd(ir.ishl(ch_m, '5'), la4_m))}\n  store {VEC4} {vbt_s}, ptr addrspace(3) {p_sv}, align 16\n  br label %m_dn")
    ir.emit("m_sl:")
    ch_o64 = ir.imul(ir.zext64(ch_m), n64, "i64")
    sv_l = []
    for k in range(4):
        ak = ir.iadd(at4_m, str(k))
        okk = ir.icmp("slt", ak, "%N")
        vk = ir.sel(okk, ir.ld_g("%moments", ir.iadd(ch_o64, ir.zext64(ir.sel(okk, ak, "0", "i32")), "i64")), zero)
        sv_l.append(vk)
        ir.st_s(ir.iadd(dst_b, str(k)), vk)
    ir.emit(f"  br i1 {ir.icmp('ult', ch_m, '22')}, label %m_sl_sv, label %m_dn\nm_sl_sv:")
    sv_b = ir.iadd(str(OFF_MOMS), ir.iadd(ir.ishl(ch_m, "5"), la4_m))
    for k in range(4):
        ir.st_s(ir.iadd(sv_b, str(k)), sv_l[k])
    ir.emit("  br label %m_dn\nm_dn:")
    ir.syncthreads()

    emit_rof_m32_native(
        ir, ir.tid_x(), OFF_WA1, OFF_WA2, OFF_WP2, OFF_ROF_MEAN, OFF_ISTD, OFF_ROF_TE,
        OFF_ROF_BUFA, OFF_CACHE, OFF_ROF_BUFB, OFF_ROF_LT,
    )

    def vfma4(sc: str, a: str, c: str) -> str:
        r = ir.tmp("vf")
        ir.emit(f"  {r} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {sc}, {VEC4} {a}, {VEC4} {c})")
        return r

    def vmul4_s(sc: str, a: str) -> str:
        r = ir.tmp("vm")
        ir.emit(f"  {r} = call {VEC4} @llvm.musa.mul.f.bst4.src1(float {sc}, {VEC4} {a})")
        return r

    def vmul4(a: str, b: str) -> str:
        r = ir.tmp("vmm")
        ir.emit(f"  {r} = call {VEC4} @llvm.musa.mul.f.bst4.src01({VEC4} {a}, {VEC4} {b})")
        return r

    def vadd4(a: str, b: str) -> str:
        r = ir.tmp("vaa")
        ir.emit(f"  {r} = call {VEC4} @llvm.musa.add.f.bst4.src01({VEC4} {a}, {VEC4} {b})")
        return r

    def fence(bit: int) -> None:
        if fmask & (1 << bit):
            ir.emit('  call void asm sideeffect "", ""()')

    def split3_vec4(v4: str):
        h0, e0, r1 = ir.tmp("vh0"), ir.tmp("ve0"), ir.tmp("vr1")
        h1, e1, h2 = ir.tmp("vh1"), ir.tmp("ve1"), ir.tmp("vh2")
        ir.emit(f"  {h0} = fptrunc {VEC4} {v4} to <4 x half>")
        ir.emit(f"  {e0} = fpext <4 x half> {h0} to {VEC4}")
        ir.emit(f"  {r1} = fsub {VEC4} {v4}, {e0}")
        r1s = vmul4_s(f32_lit(FP16X6_S1), r1)
        ir.emit(f"  {h1} = fptrunc {VEC4} {r1s} to <4 x half>")
        ir.emit(f"  {e1} = fpext <4 x half> {h1} to {VEC4}")
        r2 = vfma4(f32_lit(FP16X6_NEG_INV1), e1, r1)
        r2s = vmul4_s(f32_lit(FP16X6_S2), r2)
        ir.emit(f"  {h2} = fptrunc {VEC4} {r2s} to <4 x half>")
        out = []
        for h in (h0, h1, h2):
            bc, w_lo, w_hi = ir.tmp("vbc"), ir.tmp("wlo"), ir.tmp("whi")
            ir.emit(f"  {bc} = bitcast <4 x half> {h} to <2 x i32>")
            ir.emit(f"  {w_lo} = extractelement <2 x i32> {bc}, i32 0")
            ir.emit(f"  {w_hi} = extractelement <2 x i32> {bc}, i32 1")
            out.append((w_lo, w_hi))
        return out[0], out[1], out[2]

    def split3_vec4_pair(va: str, vb: str):
        h0a, h0b = ir.tmp("vh0a"), ir.tmp("vh0b")
        e0a, e0b = ir.tmp("ve0a"), ir.tmp("ve0b")
        r1a, r1b = ir.tmp("vr1a"), ir.tmp("vr1b")
        ir.emit(f"  {h0a} = fptrunc {VEC4} {va} to <4 x half>\n  {h0b} = fptrunc {VEC4} {vb} to <4 x half>")
        ir.emit(f"  {e0a} = fpext <4 x half> {h0a} to {VEC4}\n  {e0b} = fpext <4 x half> {h0b} to {VEC4}")
        ir.emit(f"  {r1a} = fsub {VEC4} {va}, {e0a}\n  {r1b} = fsub {VEC4} {vb}, {e0b}")
        r1sa, r1sb = vmul4_s(f32_lit(FP16X6_S1), r1a), vmul4_s(f32_lit(FP16X6_S1), r1b)
        h1a, h1b = ir.tmp("vh1a"), ir.tmp("vh1b")
        e1a, e1b = ir.tmp("ve1a"), ir.tmp("ve1b")
        ir.emit(f"  {h1a} = fptrunc {VEC4} {r1sa} to <4 x half>\n  {h1b} = fptrunc {VEC4} {r1sb} to <4 x half>")
        ir.emit(f"  {e1a} = fpext <4 x half> {h1a} to {VEC4}\n  {e1b} = fpext <4 x half> {h1b} to {VEC4}")
        r2a = vfma4(f32_lit(FP16X6_NEG_INV1), e1a, r1a)
        r2b = vfma4(f32_lit(FP16X6_NEG_INV1), e1b, r1b)
        r2sa, r2sb = vmul4_s(f32_lit(FP16X6_S2), r2a), vmul4_s(f32_lit(FP16X6_S2), r2b)
        h2a, h2b = ir.tmp("vh2a"), ir.tmp("vh2b")
        ir.emit(f"  {h2a} = fptrunc {VEC4} {r2sa} to <4 x half>\n  {h2b} = fptrunc {VEC4} {r2sb} to <4 x half>")

        def unpack(hs):
            res = []
            for h in hs:
                bc, lo, hi = ir.tmp("vbc"), ir.tmp("wlo"), ir.tmp("whi")
                ir.emit(f"  {bc} = bitcast <4 x half> {h} to <2 x i32>\n  {lo} = extractelement <2 x i32> {bc}, i32 0\n  {hi} = extractelement <2 x i32> {bc}, i32 1")
                res.append((lo, hi))
            return res[0], res[1], res[2]

        return unpack((h0a, h1a, h2a)), unpack((h0b, h1b, h2b))

    tid_sp = ir.tid_x()
    m0_sp = ir.ilshr(ir.imul(tid_sp, "2731"), "16")
    c4_sp = ir.isub(tid_sp, ir.imul(m0_sp, "24"))
    c2_0 = ir.ishl(c4_sp, "1")
    ce_0 = ir.ishl(c4_sp, "2")
    ir.emit("  br label %sp_pre\nsp_pre:\n  br label %sp_lp\nsp_lp:")
    sp_i, sp_in = ir.tmp("spi"), ir.tmp("spin")
    ir.emit(f"  {sp_i} = phi i32 [ 0, %sp_pre ], [ {sp_in}, %sp_nxt ]")
    m_l = ir.iadd(m0_sp, ir.ishl(sp_i, "4"))
    hw0 = ir.iadd(ir.imul(m_l, str(S_H)), c2_0)
    hw1 = ir.iadd(hw0, "1")
    ir.emit(f"  br i1 {ir.icmp('ult', ce_0, '70')}, label %sp_g, label %sp_z\nsp_g:")
    b_o = ir.iadd(str(OFF_ROF_BUFA), m_l)
    f0 = ir.ld_s(ir.iadd(b_o, ir.ishl(ce_0, "5")))
    f1 = ir.ld_s(ir.iadd(b_o, ir.ishl(ir.iadd(ce_0, "1"), "5")))
    ok23 = ir.icmp("ult", ce_0, "68")
    f2 = ir.sel(ok23, ir.ld_s(ir.iadd(b_o, ir.ishl(ir.sel(ok23, ir.iadd(ce_0, "2"), "0", "i32"), "5"))), zero)
    f3 = ir.sel(ok23, ir.ld_s(ir.iadd(b_o, ir.ishl(ir.sel(ok23, ir.iadd(ce_0, "3"), "0", "i32"), "5"))), zero)
    v4 = "undef"
    for k, fv in enumerate((f0, f1, f2, f3)):
        nv = ir.tmp("spx")
        ir.emit(f"  {nv} = insertelement {VEC4} {v4}, float {fv}, i32 {k}")
        v4 = nv
    (s0a, s0b), (s1a, s1b), (s2a, s2b) = split3_vec4(v4)
    ir.st_s(ir.iadd(str(OFF_S0), hw0), s0a, "i32", 4)
    ir.st_s(ir.iadd(str(OFF_S0), hw1), s0b, "i32", 4)
    ir.st_s(ir.iadd(str(OFF_S1), hw0), s1a, "i32", 4)
    ir.st_s(ir.iadd(str(OFF_S1), hw1), s1b, "i32", 4)
    ir.st_s(ir.iadd(str(OFF_S2), hw0), s2a, "i32", 4)
    ir.st_s(ir.iadd(str(OFF_S2), hw1), s2b, "i32", 4)
    ir.emit("  br label %sp_nxt\nsp_z:")
    for base_s in (OFF_S0, OFF_S1, OFF_S2):
        ir.st_s(ir.iadd(str(base_s), hw0), "0", "i32", 4)
        ir.st_s(ir.iadd(str(base_s), hw1), "0", "i32", 4)
    ir.emit("  br label %sp_nxt\nsp_nxt:")
    ir.emit(f"  {sp_in} = add nuw nsw i32 {sp_i}, 1")
    ir.emit(f"  br i1 {ir.icmp('ult', sp_in, '2')}, label %sp_lp, label %sp_done\nsp_done:")
    ir.syncthreads()

    def half_f4(vec: str, start: int) -> str:
        idx_s = ", ".join(f"i32 {i}" for i in range(start, start + 4))
        sub = ir.tmp("sh4")
        ir.emit(f"  {sub} = shufflevector {I8} {vec}, {I8} undef, {I4} <{idx_s}>")
        return ir.bitcast(sub, I4, VEC4)

    def fma_v8_scale(t_v: str, c_v: str) -> str:
        lo = vfma4(f32_lit(FP16X6_INV1), half_f4(t_v, 0), half_f4(c_v, 0))
        hi = vfma4(f32_lit(FP16X6_INV1), half_f4(t_v, 4), half_f4(c_v, 4))
        r8, r8i = ir.tmp("fr8"), ir.tmp("fr8i")
        ir.emit(f"  {r8} = shufflevector {VEC4} {lo}, {VEC4} {hi}, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>")
        ir.emit(f"  {r8i} = bitcast <8 x float> {r8} to {I8}")
        return r8i

    def ld_s4(off: str) -> str:
        p, v = ir.tmp("ls4p"), ir.tmp("ls4v")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off}\n  {v} = load {VEC4}, ptr addrspace(3) {p}, align 16")
        return v

    def st_s4(off: str, v: str) -> None:
        p = ir.tmp("ss4p")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off}\n  store {VEC4} {v}, ptr addrspace(3) {p}, align 16")

    def ld_bias_v4(layer_idx: str, col: str) -> str:
        off = ir.iadd(ir.imul(layer_idx, "96"), col)
        p, v, v4 = ir.tmp("bp"), ir.tmp("bv2"), ir.tmp("bv4")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) %b0, i64 {ir.zext64(off)}")
        ir.emit(f"  {v} = load <2 x float>, ptr addrspace(1) {p}, align 8, !invariant.load !99")
        ir.emit(f"  {v4} = shufflevector <2 x float> {v}, <2 x float> undef, <4 x i32> <i32 0, i32 1, i32 0, i32 1>")
        return v4

    def silu4_pair(v0: str, v1: str):
        args = []
        for v in (v0, v1):
            a = ir.tmp("sla")
            ir.emit(f"  {a} = call {VEC4} @llvm.musa.mul.f.bst4.src1(float {f32_lit(-1.4426950408889634)}, {VEC4} {v})")
            args.append(a)
        exs = []
        for a in args:
            e = ir.tmp("sle")
            ir.emit(f"  {e} = call {VEC4} @llvm.musa.exp2.f.bst4({VEC4} {a})")
            exs.append(e)
        p1s = []
        for e in exs:
            p = ir.tmp("slp")
            ir.emit(f"  {p} = call {VEC4} @llvm.musa.add.f.bst4.src1(float {f32_lit(1.0)}, {VEC4} {e})")
            p1s.append(p)
        sigs = []
        for p in p1s:
            s = ir.tmp("sls")
            ir.emit(f"  {s} = call {VEC4} @llvm.musa.rcp.f.bst4({VEC4} {p})")
            sigs.append(s)
        outs = []
        for v, sig in zip((v0, v1), sigs):
            sv, nsig, om, pr, inn, dsv = [ir.tmp(f"sl{k}") for k in range(6)]
            ir.emit(f"  {sv} = call {VEC4} @llvm.musa.mul.f.bst4.src01({VEC4} {v}, {VEC4} {sig})")
            ir.emit(f"  {nsig} = fneg {VEC4} {sig}")
            ir.emit(f"  {om} = call {VEC4} @llvm.musa.add.f.bst4.src1(float {f32_lit(1.0)}, {VEC4} {nsig})")
            ir.emit(f"  {pr} = call {VEC4} @llvm.musa.mul.f.bst4.src01({VEC4} {v}, {VEC4} {om})")
            ir.emit(f"  {inn} = call {VEC4} @llvm.musa.add.f.bst4.src1(float {f32_lit(1.0)}, {VEC4} {pr})")
            ir.emit(f"  {dsv} = call {VEC4} @llvm.musa.mul.f.bst4.src01({VEC4} {sig}, {VEC4} {inn})")
            outs.append((sv, dsv))
        return outs[0], outs[1]

    ir.emit("  br label %lay_hdr\nlay_hdr:")
    L_p, L_n = ir.tmp("Lp"), ir.tmp("Ln")
    ds0_p0, ds0_n0 = ir.tmp("ds0p0"), ir.tmp("ds0n0")
    ir.emit(f"  {L_p} = phi i32 [ 0, %sp_done ], [ {L_n}, %lay_next ]")
    ir.emit(f"  {ds0_p0} = phi {VEC4} [ zeroinitializer, %sp_done ], [ {ds0_n0}, %lay_next ]")
    if ds0_parts_reg == 0:
        ds0_p1, ds0_n1 = ir.tmp("ds0p1"), ir.tmp("ds0n1")
        ir.emit(f"  {ds0_p1} = phi {VEC4} [ zeroinitializer, %sp_done ], [ {ds0_n1}, %lay_next ]")

    t_k = ir.tid_x()
    wid_k = ir.ilshr(t_k, "5")
    lane_k = ir.iand(t_k, "31")
    is_wr0 = ir.icmp("ult", wid_k, "6")
    wc_k = ir.sel(is_wr0, wid_k, ir.isub(wid_k, "6"), "i32")
    m_base_k = ir.sel(is_wr0, "0", "16", "i32")
    a_src0 = ir.iadd(ir.imul(ir.iadd(m_base_k, ir.ilshr(lane_k, "2")), str(S_H)), ir.ishl(ir.iand(lane_k, "3"), "2"))
    w_base = ir.iadd(ir.imul(L_p, "13824"), ir.iadd(ir.imul(wc_k, "2304"), ir.ishl(lane_k, "3")))

    def ld_a_kt(sm_base: int, xoff: str) -> str:
        o0 = xoff if sm_base == 0 else ir.iadd(str(sm_base), xoff)
        o8 = ir.iadd(o0, str(8 * S_H))
        p0, v0, p8, v8, pk = ir.tmp("ap0"), ir.tmp("av0"), ir.tmp("ap8"), ir.tmp("av8"), ir.tmp("apk")
        ir.emit(f"  {p0} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {o0}\n  {v0} = load {I4}, ptr addrspace(3) {p0}, align 16")
        ir.emit(f"  {p8} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {o8}\n  {v8} = load {I4}, ptr addrspace(3) {p8}, align 16")
        ir.emit(f"  {pk} = shufflevector {I4} {v0}, {I4} {v8}, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>")
        return pk

    def ld_w_kt(woff: str, sl: int) -> str:
        o32 = woff if sl == 0 else ir.iadd(woff, str(sl * 256))
        o64 = ir.zext64(o32)
        p0, v0, p1, v1, pk = ir.tmp("wp0"), ir.tmp("wv0"), ir.tmp("wp1"), ir.tmp("wv1"), ir.tmp("wpk")
        ir.emit(f"  {p0} = getelementptr i32, ptr addrspace(1) %w0, i64 {o64}\n  {v0} = load {I4}, ptr addrspace(1) {p0}, align 16, !invariant.load !99")
        ir.emit(f"  {p1} = getelementptr i32, ptr addrspace(1) %w0, i64 {ir.iadd(o64, '4', 'i64')}\n  {v1} = load {I4}, ptr addrspace(1) {p1}, align 16, !invariant.load !99")
        ir.emit(f"  {pk} = shufflevector {I4} {v0}, {I4} {v1}, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>")
        return pk

    def mma_call(a_v: str, w_v: str, c_v: str, dst: Optional[str] = None) -> str:
        out = dst or ir.tmp("mm")
        ir.emit(f"  {out} = call {I8} @{_MMA_OP}({I8} {a_v}, {I8} {w_v}, {I8} {c_v}, i32 0, i32 0, i32 0)")
        return out

    ir.emit("  br label %k_hdr\nk_hdr:")
    kt_p, kt_n = ir.tmp("ktp"), ir.tmp("ktn")
    c0_p, c0_n = ir.tmp("c0p"), ir.tmp("c0n")
    c1_p, c1_n = ir.tmp("c1p"), ir.tmp("c1n")
    c2_p, c2_n = ir.tmp("c2p"), ir.tmp("c2n")
    ir.emit(f"  {kt_p} = phi i32 [ 0, %lay_hdr ], [ {kt_n}, %k_hdr ]")
    ir.emit(f"  {c0_p} = phi {I8} [ zeroinitializer, %lay_hdr ], [ {c0_n}, %k_hdr ]")
    ir.emit(f"  {c1_p} = phi {I8} [ zeroinitializer, %lay_hdr ], [ {c1_n}, %k_hdr ]")
    ir.emit(f"  {c2_p} = phi {I8} [ zeroinitializer, %lay_hdr ], [ {c2_n}, %k_hdr ]")
    xoff = ir.iadd(a_src0, ir.ishl(kt_p, "4"))
    woff = ir.iadd(w_base, ir.imul(kt_p, "768"))

    if kmode == "sw_3acc_a":
        a0 = ld_a_kt(OFF_S0, xoff)
        w0 = ld_w_kt(woff, 0)
        mma_call(a0, w0, c0_p, dst=c0_n)
        fence(0)
        w1 = ld_w_kt(woff, 1)
        c1_a = mma_call(a0, w1, c1_p)
        fence(1)
        c2_a = mma_call(a0, ld_w_kt(woff, 2), c2_p)
        fence(2)
        a1 = ld_a_kt(OFF_S1, xoff)
        mma_call(a1, w0, c1_a, dst=c1_n)
        fence(3)
        c2_b = mma_call(a1, w1, c2_a)
        fence(4)
        mma_call(ld_a_kt(OFF_S2, xoff), w0, c2_b, dst=c2_n)
    else:
        w0 = ld_w_kt(woff, 0)
        mma_call(ld_a_kt(OFF_S0, xoff), w0, c0_p, dst=c0_n)
        fence(0)
        c1_a = mma_call(ld_a_kt(OFF_S1, xoff), w0, c1_p)
        fence(1)
        c2_a = mma_call(ld_a_kt(OFF_S2, xoff), w0, c2_p)
        fence(2)
        w1 = ld_w_kt(woff, 1)
        mma_call(ld_a_kt(OFF_S0, xoff), w1, c1_a, dst=c1_n)
        fence(3)
        c2_b = mma_call(ld_a_kt(OFF_S1, xoff), w1, c2_a)
        fence(4)
        mma_call(ld_a_kt(OFF_S0, xoff), ld_w_kt(woff, 2), c2_b, dst=c2_n)

    ir.emit(f"  {kt_n} = add nuw nsw i32 {kt_p}, 1")
    ir.emit(f"  br i1 {ir.icmp('ult', kt_n, '3')}, label %k_hdr, label %k_done\nk_done:")
    c0_fin = fma_v8_scale(fma_v8_scale(c2_n, c1_n), c0_n)
    dot0, dot1 = half_f4(c0_fin, 0), half_f4(c0_fin, 4)
    ir.syncthreads()

    t_e = ir.tid_x()
    wid_e = ir.ilshr(t_e, "5")
    lane_e = ir.iand(t_e, "31")
    is_wr0_e = ir.icmp("ult", wid_e, "6")
    wc_e = ir.sel(is_wr0_e, wid_e, ir.isub(wid_e, "6"), "i32")
    m_base_e = ir.sel(is_wr0_e, "0", "16", "i32")
    row0_e = ir.iadd(m_base_e, ir.ilshr(lane_e, "3"))
    row1_e = ir.iadd(row0_e, "8")
    col_e = ir.iadd(ir.ishl(wc_e, "4"), ir.ishl(ir.iand(lane_e, "7"), "1"))
    is_last = ir.icmp("eq", L_p, "5")
    ds1_o0 = ir.iadd(str(OFF_DS1), ir.ishl(t_e, "2"))
    ds1_o1 = ir.iadd(ds1_o0, "1536")
    ds0_sm1 = ir.iadd(str(OFF_DS0_EX), ir.ishl(t_e, "2")) if ds0_parts_reg == 1 else ""

    ir.emit(f"  br i1 {is_last}, label %dd_chk, label %nonfin\nnonfin:")
    ir.emit(f"  br i1 {ir.icmp('ult', L_p, '3')}, label %ep_fwd, label %ep_bwd")
    ir.emit("ep_fwd:")
    bv = ld_bias_v4(L_p, col_e)
    (sv0, dsv0), (sv1, dsv1) = silu4_pair(vadd4(bv, dot0), vadd4(bv, dot1))
    ir.emit(f"  br i1 {ir.icmp('eq', L_p, '2')}, label %ep_head, label %ep_hid")
    ir.emit("ep_head:")
    w3v = ld_bias_v4("3", col_e)
    seed0, seed1 = vmul4(w3v, dsv0), vmul4(w3v, dsv1)
    ir.emit("  br label %ep_save")
    ir.emit("ep_hid:")
    ir.emit(f"  br i1 {ir.icmp('eq', L_p, '0')}, label %ep_h0, label %ep_h1")
    ir.emit("ep_h0:")
    st_s4(ds1_o0, sv0)
    st_s4(ds1_o1, sv1)
    if ds0_parts_reg == 1:
        st_s4(ds0_sm1, dsv1)
    ir.emit("  br label %ep_save")
    ir.emit("ep_h1:")
    h1_0 = vadd4(ld_s4(ds1_o0), sv0)
    st_s4(ds1_o0, dsv0)
    h1_1 = vadd4(ld_s4(ds1_o1), sv1)
    st_s4(ds1_o1, dsv1)
    ir.emit("  br label %ep_save")
    ir.emit("ep_bwd:")
    ir.emit(f"  br i1 {ir.icmp('eq', L_p, '3')}, label %ep_g2, label %ep_g1")
    ir.emit("ep_g2:")
    w3g = ld_bias_v4("3", col_e)
    dh1_0 = vadd4(w3g, dot0)
    dz1_0 = vmul4(dh1_0, ld_s4(ds1_o0))
    st_s4(ds1_o0, dh1_0)
    dh1_1 = vadd4(w3g, dot1)
    dz1_1 = vmul4(dh1_1, ld_s4(ds1_o1))
    st_s4(ds1_o1, dh1_1)
    ir.emit("  br label %ep_save")
    ir.emit("ep_g1:")
    dz0_0 = vmul4(vadd4(ld_s4(ds1_o0), dot0), ds0_p0)
    ds0_1_v = ld_s4(ds0_sm1) if ds0_parts_reg == 1 else ds0_p1
    dz0_1 = vmul4(vadd4(ld_s4(ds1_o1), dot1), ds0_1_v)
    ir.emit("  br label %ep_save")

    ir.emit("ep_save:")
    r0_v, r1_v = ir.tmp("r0v"), ir.tmp("r1v")
    ir.emit(f"  {r0_v} = phi {VEC4} [ {sv0}, %ep_h0 ], [ {h1_0}, %ep_h1 ], [ {seed0}, %ep_head ], [ {dz1_0}, %ep_g2 ], [ {dz0_0}, %ep_g1 ]")
    ir.emit(f"  {r1_v} = phi {VEC4} [ {sv1}, %ep_h0 ], [ {h1_1}, %ep_h1 ], [ {seed1}, %ep_head ], [ {dz1_1}, %ep_g2 ], [ {dz0_1}, %ep_g1 ]")
    ir.emit(f"  {ds0_n0} = phi {VEC4} [ {dsv0}, %ep_h0 ], [ {ds0_p0}, %ep_h1 ], [ {ds0_p0}, %ep_head ], [ {ds0_p0}, %ep_g2 ], [ {ds0_p0}, %ep_g1 ]")
    if ds0_parts_reg == 0:
        ir.emit(f"  {ds0_n1} = phi {VEC4} [ {dsv1}, %ep_h0 ], [ {ds0_p1}, %ep_h1 ], [ {ds0_p1}, %ep_head ], [ {ds0_p1}, %ep_g2 ], [ {ds0_p1}, %ep_g1 ]")

    col_h = ir.ilshr(col_e, "1")
    nb0 = ir.iadd(ir.imul(row0_e, str(S_H)), col_h)
    nb0_4 = ir.iadd(nb0, str(4 * S_H))
    nb1 = ir.iadd(ir.imul(row1_e, str(S_H)), col_h)
    nb1_4 = ir.iadd(nb1, str(4 * S_H))
    if interleave_split:
        ((a0a, a0b), (a1a, a1b), (a2a, a2b)), ((b0a, b0b), (b1a, b1b), (b2a, b2b)) = split3_vec4_pair(r0_v, r1_v)
        for base_s, u0, u1, v0, v1 in ((OFF_S0, a0a, a0b, b0a, b0b), (OFF_S1, a1a, a1b, b1a, b1b), (OFF_S2, a2a, a2b, b2a, b2b)):
            ir.st_s(ir.iadd(str(base_s), nb0), u0, "i32", 4)
            ir.st_s(ir.iadd(str(base_s), nb0_4), u1, "i32", 4)
            ir.st_s(ir.iadd(str(base_s), nb1), v0, "i32", 4)
            ir.st_s(ir.iadd(str(base_s), nb1_4), v1, "i32", 4)
    else:
        for rv, nb, nb4 in ((r0_v, nb0, nb0_4), (r1_v, nb1, nb1_4)):
            (s0a, s0b), (s1a, s1b), (s2a, s2b) = split3_vec4(rv)
            ir.st_s(ir.iadd(str(OFF_S0), nb), s0a, "i32", 4)
            ir.st_s(ir.iadd(str(OFF_S0), nb4), s0b, "i32", 4)
            ir.st_s(ir.iadd(str(OFF_S1), nb), s1a, "i32", 4)
            ir.st_s(ir.iadd(str(OFF_S1), nb4), s1b, "i32", 4)
            ir.st_s(ir.iadd(str(OFF_S2), nb), s2a, "i32", 4)
            ir.st_s(ir.iadd(str(OFF_S2), nb4), s2b, "i32", 4)
    ir.emit("  br label %lay_next\nlay_next:")
    ir.syncthreads()
    ir.emit(f"  {L_n} = add nuw nsw i32 {L_p}, 1\n  br label %lay_hdr")

    ir.emit("dd_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', col_e, '70')}, label %dd_st, label %mlp_done\ndd_st:")
    col0_o = ir.ishl(col_e, "5")
    for dv, orow in ((dot0, row0_e), (dot1, row1_e)):
        dd_off = ir.iadd(str(OFF_DD), ir.iadd(col0_o, orow))
        for j, dlt in ((0, 0), (1, 32), (2, 4), (3, 36)):
            vj = ir.tmp(f"dv{j}")
            ir.emit(f"  {vj} = extractelement {VEC4} {dv}, i32 {j}")
            ir.st_s(dd_off if dlt == 0 else ir.iadd(dd_off, str(dlt)), vj)
    ir.emit("  br label %mlp_done\nmlp_done:")
    ir.syncthreads()

    emit_roba_m32_native_stg4(
        ir, ir.tid_x(), ir.ishl(ir.ctaid_x(), "5"), OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD,
        OFF_DD, OFF_CACHE, OFF_ROBA_SCR, OFF_ROBA_DMST, OFF_MOMS,
    )
    ir.end_kernel()
    ir_txt = add_optsize_attr(ir.finish()) + "\n!99 = !{}\n"
    if rof_rsqrt:
        idx = ir_txt.find("sp_pre:")
        if idx > 0:
            head, tail = ir_txt[:idx], ir_txt[idx:]
            pat_r = re.compile(
                r"  (%\w+) = call float @llvm\.sqrt\.f32\(float (%\w+)\)\n"
                r"  (%\w+) = fdiv(?: arcp)? float 0x3FF0000000000000, \1"
            )
            head = pat_r.sub(
                r"  \1_afn = call arcp afn float @llvm.sqrt.f32(float \2)\n"
                r"  \3 = fdiv arcp afn float 0x3FF0000000000000, \1_afn\n"
                r"  \1 = fmul contract float \2, \3",
                head,
            )
            ir_txt = head + tail
    if stripe_panels:
        prefix, body = ir_txt.split("sp_pre:\n")
        tid_m = re.findall(r"mul i32 (%tid_\d+), 2731$", prefix, re.M)
        step_m = re.findall(r"  (%spi_\d+) = phi i32 .*", body, re.M)
        assert len(tid_m) == 1 and len(step_m) == 1
        tid_s, step_s = tid_m[0], step_m[0]
        before, after = body.split("sp_g:\n")
        rh_m = re.findall(r"  (%ia_\d+) = add i32 %lsr_\d+, (%shl_\d+)", before, re.M)
        q_m = re.findall(r"icmp ult i32 (%shl_\d+), 70", before, re.M)
        w_m = re.findall(r"add i32 %im_\d+, (%shl_\d+)", before, re.M)
        o_m = re.findall(r"  (%ia_\d+) = add i32 %im_\d+, %shl_\d+", before, re.M)
        assert len(rh_m) == 1 and len(q_m) == 1 and len(w_m) == 1 and len(o_m) == 1
        row_s, high_s = rh_m[0]
        quad_s, word_s, off_s = q_m[0], w_m[0], o_m[0]
        prefix = prefix[:prefix.index(f" = mul i32 {tid_s}, 2731")].rsplit("\n", 1)[0]
        head_b = before[:before.index(f"  {high_s} =")]
        cols_s = "%panel"
        extra_rot = ""
        if rotate_panels:
            extra_rot = f"  %group = lshr i32 {row_s}, 2\n  %rotate = and i32 %group, 3\n  %rotated = xor i32 %panel, %rotate\n"
            cols_s = "%rotated"
        layout = (
            f"  {row_s} = and i32 {tid_s}, 31\n"
            f"  %warp = lshr i32 {tid_s}, 5\n"
            f"  %advance = mul i32 {step_s}, 12\n"
            f"  %panel = add i32 %warp, %advance\n"
            f"{extra_rot}"
            f"  {quad_s} = shl i32 {cols_s}, 2\n"
            f"  {word_s} = shl i32 {cols_s}, 1\n"
            f"  %pitch = mul i32 {row_s}, 48\n"
            f"  {off_s} = add i32 %pitch, {word_s}\n"
        )
        rest_b = before[before.index(f"  {off_s} ="):].split("\n", 1)[1]
        ir_txt = prefix + "\n  br label %sp_pre\nsp_pre:\n" + head_b + layout + rest_b + "sp_g:\n" + after
    if striped_weights:
        prefix, loop = ir_txt.split("lay_hdr:\n")
        head_l, body_l = loop.split("k_hdr:\n")
        inner_l, tail_l = body_l.split("k_done:\n")
        sh_m = re.findall(r"  %shl_\d+ = shl i32 %an_\d+, 3$", head_l, re.M)
        assert len(sh_m) == 1
        head_l = head_l.replace(sh_m[0], sh_m[0][:-1] + "2", 1)
        inner_l, cnt_w = re.subn(r"(add i64 %z64_\d+, )4$", r"\g<1>128", inner_l, flags=re.M)
        assert cnt_w == 3
        ir_txt = prefix + "lay_hdr:\n" + head_l + "k_hdr:\n" + inner_l + "k_done:\n" + tail_l
    if reverse_k:
        head_r, core_r = ir_txt.split("k_hdr:\n")
        inner_r, tail_r = core_r.split("k_done:\n")
        parts = re.split(rf"(?m)(^  %\w+ = call <8 x i32> @{re.escape(_MMA_OP)}.*\n)", inner_r)
        first_r = parts[0]
        m_st = re.findall(r"^  %ia_\d+ = add i32 %ia_\d+, 384$", first_r, re.M)
        assert len(m_st) == 1
        st_idx = first_r.index(m_st[0])
        parts[0] = first_r[st_idx:]
        reordered = "".join(parts[2 * idx] + parts[2 * idx + 1] for idx in (2, 1, 0, 3, 4, 5))
        ir_txt = head_r + "k_hdr:\n" + first_r[:st_idx] + reordered + parts[-1] + "k_done:\n" + tail_r
    return ir_txt, nthreads, smem_bytes


# ==============================================================================
# PART 4: L-Scale 2-Lane `p1_v20_l_ultra` (`apb=64`, `128t`, `kway=2`)
# ==============================================================================
_P1_CELL = {
    "ortho": (0, 4, 8),
    "xy": (0, 3, 4, 8),
    "tri": (0, 3, 4, 6, 7, 8),
    "full": tuple(range(9)),
}


def emit_p1_v20_l_ultra_ir(
    fn_name: str = "p1_v20_l_ultra",
    cell_mode: str = "tri",
    no_self: bool = True,
    *,
    kway: int = 2,
    vector: bool = False,
    fastmath: Optional[str] = "safe_c",
) -> Tuple[str, int, int]:
    """2-lane/atom `apb=64` Pass-1 writing dense `[N/16, 42, 16]` moments + active half-list."""
    if kway not in (2, 3, 4) or cell_mode not in _P1_CELL:
        raise ValueError("Unsupported kway or cell_mode")
    apb, block_threads = 64, 128
    act_s_off = 272
    mom_s_off = 336
    smem_bytes = (mom_s_off + (apb // 16) * 672 + 16) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_tbl", "ptr addrspace(1) readonly %pf_tbl",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %act_aos",
        "ptr addrspace(1) writeonly %act_edge", "ptr addrspace(1) writeonly %act_cnt",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid, bid = ir.tid_x(), ir.ctaid_x()
    zero, s3l = f32_lit(0.0), f32_lit(S3)
    nb_m1 = ir.isub("%N_BINS", "1")
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    pf_b = ir.ishl(tid, "2")
    ir.emit(f"  br i1 {ir.icmp('ult', pf_b, pf_len)}, label %pf_cp, label %pf_e\npf_cp:")
    pgp, pv, psp = ir.tmp("pgp"), ir.tmp("pv"), ir.tmp("psp")
    ir.emit(f"  {pgp} = getelementptr float, ptr addrspace(1) %pf_tbl, i64 {ir.zext64(pf_b)}")
    ir.emit(f"  {pv} = load {VEC4}, ptr addrspace(1) {pgp}, align 16")
    ir.emit(f"  {psp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {pf_b}")
    ir.emit(f"  store {VEC4} {pv}, ptr addrspace(3) {psp}, align 16\n  br label %pf_e\npf_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(apb))}, label %za, label %zae\nza:")
    ir.st_s(ir.iadd(str(act_s_off), tid), "0", "i32", 4)
    ir.emit("  br label %zae\nzae:")
    ir.syncthreads()

    la = ir.ilshr(tid, "1")
    lane = ir.iand(tid, "1")
    atom = ir.iadd(ir.ishl(bid, "6"), la)
    ok_init = ir.icmp("slt", atom, "%N")
    sa32 = ir.sel(ok_init, atom, "0", "i32")
    cnt = ir.sel(ok_init, ir.ld_g("%nbr_cnt", ir.zext64(sa32), "i32", 4), "0", "i32")
    rb32 = ir.imul(sa32, "%CAP")
    xi_r, yi_r, zi_r, ti_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(sa32, "2")))
    tiK_r = ir.imul(ir.bitcast(ti_f, "float", "i32"), "%K")
    if vector:
        ir.decl(f"declare {VEC4} @llvm.musa.fma.f.bst4.src12(float, {VEC4}, {VEC4}) #1")
    cell = {index: ir.ld_g("%cell", str(index)) for index in _P1_CELL[cell_mode]}

    def _displace(word, other, center):
        shifts = [ir.sitofp32(ir.isub(ir.iand(ir.ilshr(word, str(bit)), "7"), "3")) for bit in (23, 26, 29)]
        point = list(other)
        for index, value in cell.items():
            axis, component = divmod(index, 3)
            point[component] = ir.fma(shifts[axis], value, point[component])
        return [ir.fsub(coord, ref) for coord, ref in zip(point, center)]

    def nbr_off(k_i32):
        return ir.zext64(ir.iadd(rb32, k_i32))

    def emit_active_body(tag, j_v, tj_f_v, dx_v, dy_v, dz_v, r2_v, cur_a, out_a, pred_skip, next_lbl):
        ir.emit(f"{tag}_eb:")
        r = ir.fsqrt(ir.fadd(r2_v, f32_lit(1e-14)))
        inv_r = ir.frcp(r)
        ux, uy, uz = ir.fmul(dx_v, inv_r), ir.fmul(dy_v, inv_r), ir.fmul(dz_v, inv_r)
        tj = ir.bitcast(tj_f_v, "float", "i32")
        px_h = ir.tmp("px")
        ir.emit(f"  {px_h} = xor i32 {atom}, {j_v}")
        kh_v = ir.tmp("kh")
        ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j_v, atom)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
        cond_cp = kh_v if no_self else ir.ior(ir.icmp("eq", j_v, atom), kh_v, "i1")
        ir.emit(f"  br i1 {cond_cp}, label %{tag}_cp, label %{tag}_cpe\n{tag}_cp:")
        pa, sl = ir.tmp("pac"), ir.tmp("asl")
        ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(act_s_off), la)}")
        ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
        e32 = ir.iadd(rb32, sl)
        ir.st_g("%act_aos", ir.zext64(e32), ir.ior(j_v, ir.ishl(tj, "23"), "i32"), "i32", 4)
        _st_g4(ir, "%act_edge", ir.zext64(ir.ishl(e32, "2")), ux, uy, uz, r)
        ir.emit(f"  br label %{tag}_cpe\n{tag}_cpe:")
        s_env = ir.fmul(r, f32_lit(INV_RC))
        u_env = ir.fsub(f32_lit(1.0), s_env)
        u2 = ir.fmul(u_env, u_env)
        poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
        chi = ir.fmul(ir.fmul(u2, u2), poly)
        chi2 = ir.fmul(chi, chi)
        rf = ir.fmul(r, "%inv_h")
        kb = ir.fptosi32(rf)
        k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
        t = ir.fsub(rf, ir.sitofp32(k_bin))
        pb_b = ir.imul(ir.iadd(tiK_r, tj), "16")
        sb32 = ir.ishl(k_bin, "5")
        upd = [None] * 42
        upd[0] = ir.fadd(cur_a[0], chi2)
        upd[1] = ir.fma(chi2, chi2, cur_a[1])
        for c in range(4, 8):
            c0, c1, c2, c3 = ir.ld_g4("%sp_tbl", ir.zext64(ir.iadd(sb32, str(c * 4))))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
            sc, shv = _ld_s2(ir, ir.iadd(pb_b, str(c * 2)))
            upd[2 + c] = ir.fadd(cur_a[2 + c], ir.fma(gt, sc, ir.fmul(shv, chi)))
        radial = []
        for c in range(4):
            c0, c1, c2, c3 = ir.ld_g4("%sp_tbl", ir.zext64(sb32 if c == 0 else ir.iadd(sb32, str(c * 4))))
            gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
            sc, shv = _ld_s2(ir, pb_b if c == 0 else ir.iadd(pb_b, str(c * 2)))
            p = ir.fma(gt, sc, ir.fmul(shv, chi))
            upd[2 + c] = ir.fadd(cur_a[2 + c], p)
            radial.append(ir.fmul(p, chi))
        ux2, uy2, uz2 = ir.fmul(ux, ux), ir.fmul(uy, uy), ir.fmul(uz, uz)
        basis = (
            ux, uy, uz, ir.fmul(ux, uy), ir.fmul(uy, uz), ir.fma(f32_lit(1.5), uz2, f32_lit(-0.5)),
            ir.fmul(ux, uz), ir.fmul(f32_lit(0.5), ir.fsub(ux2, uy2)),
        )
        quadrupole = [ir.fmul(s3l, value) for value in radial]
        for band, factor in enumerate(basis):
            weights = radial if band in (0, 1, 2, 5) else quadrupole
            offset = 10 + 4 * band
            carry = cur_a[offset : offset + 4]
            upd[offset : offset + 4] = [ir.fma(factor, weight, field) for weight, field in zip(weights, carry)]
        ir.emit(f"  br label %{next_lbl}\n{next_lbl}:")
        for c in range(42):
            ir.emit(f"  {out_a[c]} = phi float [ {cur_a[c]}, %{pred_skip} ], [ {upd[c]}, %{tag}_cpe ]")

    ir.emit(f"  br i1 {ir.icmp('slt', ir.iadd(lane, str(2 * kway - 2)), cnt)}, label %prok, label %tl0\nprok:")
    pk0s = [ir.ld_g("%nbr_aos", nbr_off(lane if s == 0 else ir.iadd(lane, str(s * 2))), "i32", 4) for s in range(kway)]
    ir.emit("  br label %lhk\nlhk:")
    kp, kn = ir.tmp("k"), ir.tmp("kn")
    pkp = [ir.tmp(f"pkp{s}") for s in range(kway)]
    pkn = [ir.tmp(f"pkn{s}") for s in range(kway)]
    a_stages = [[ir.tmp(f"a{s}_{c}") for c in range(42)] for s in range(kway + 1)]
    ir.emit(f"  {kp} = phi i32 [ {lane}, %prok ], [ {kn}, %elk_cont ]")
    for s in range(kway):
        ir.emit(f"  {pkp[s]} = phi i32 [ {pk0s[s]}, %prok ], [ {pkn[s]}, %elk_cont ]")
    for c in range(42):
        ir.emit(f"  {a_stages[0][c]} = phi float [ {zero}, %prok ], [ {a_stages[kway][c]}, %elk_cont ]")
    js = [ir.iand(pk, "8388607") for pk in pkp]
    pos_js = [ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(jv, "2"))) for jv in js]
    kn_v = ir.iadd(kp, str(2 * kway))
    has_nk = ir.icmp("slt", ir.iadd(kn_v, str(2 * kway - 2)), cnt)
    ks_pf = ir.sel(has_nk, kn_v, kp, "i32")
    pkn_v = [ir.ld_g("%nbr_aos", nbr_off(ks_pf if s == 0 else ir.iadd(ks_pf, str(s * 2))), "i32", 4) for s in range(kway)]
    for s in range(kway):
        pred_lbl = "lhk" if s == 0 else f"em_{s - 1}"
        next_lbl = f"em_{s}"
        xj, yj, zj, tj_f = pos_js[s]
        dx, dy, dz = _displace(pkp[s], (xj, yj, zj), (xi_r, yi_r, zi_r))
        r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
        cond = ir.fcmp("olt", r2, f32_lit(36.0)) if no_self else ir.iand(ir.fcmp("ogt", r2, zero), ir.fcmp("olt", r2, f32_lit(36.0)), "i1")
        ir.emit(f"  br i1 {cond}, label %h{s}_eb, label %{next_lbl}")
        emit_active_body(f"h{s}", js[s], tj_f, dx, dy, dz, r2, a_stages[s], a_stages[s + 1], pred_lbl, next_lbl)
    ir.emit(f"  br i1 {has_nk}, label %elk_cont, label %tl_from_k\nelk_cont:")
    ir.emit(f"  {kn} = add i32 {kn_v}, 0")
    for s in range(kway):
        ir.emit(f"  {pkn[s]} = add i32 {pkn_v[s]}, 0")
    ir.emit("  br label %lhk\ntl0:\n  br label %tl_j\ntl_from_k:\n  br label %tl_j\ntl_j:")
    kp_tl = ir.tmp("kptl")
    a_tl = [ir.tmp(f"atl{c}") for c in range(42)]
    ir.emit(f"  {kp_tl} = phi i32 [ {lane}, %tl0 ], [ {kn_v}, %tl_from_k ]")
    for c in range(42):
        ir.emit(f"  {a_tl[c]} = phi float [ {zero}, %tl0 ], [ {a_stages[kway][c]}, %tl_from_k ]")
    ir.emit("  br label %tl_lp\ntl_lp:")
    ktp, ktn = ir.tmp("kt"), ir.tmp("ktn")
    ir.emit(f"  {ktp} = phi i32 [ {kp_tl}, %tl_j ], [ {ktn}, %tl_em ]")
    atp = [ir.tmp(f"atp{c}") for c in range(42)]
    atn = [ir.tmp(f"atn{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {atp[c]} = phi float [ {a_tl[c]}, %tl_j ], [ {atn[c]}, %tl_em ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ktp, cnt)}, label %tl_el, label %ld\ntl_el:")
    pkt = ir.ld_g("%nbr_aos", nbr_off(ktp), "i32", 4)
    jt = ir.iand(pkt, "8388607")
    xjt, yjt, zjt, tjt_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(jt, "2")))
    dxt, dyt, dzt = _displace(pkt, (xjt, yjt, zjt), (xi_r, yi_r, zi_r))
    r2t = ir.dot3(dxt, dyt, dzt, dxt, dyt, dzt)
    condt = ir.fcmp("olt", r2t, f32_lit(36.0)) if no_self else ir.iand(ir.fcmp("ogt", r2t, zero), ir.fcmp("olt", r2t, f32_lit(36.0)), "i1")
    ir.emit(f"  br i1 {condt}, label %ht_eb, label %tl_em")
    emit_active_body("ht", jt, tjt_f, dxt, dyt, dzt, r2t, atp, atn, "tl_el", "tl_em")
    ir.emit(f"  {ktn} = add i32 {ktp}, 2\n  br label %tl_lp\nld:")
    rv = [_shfl_sum_n(ir, atp[c], 2) for c in range(42)]
    ir.syncthreads()
    t_end, b_end = ir.tid_x(), ir.ctaid_x()
    la_e, ln_e = ir.ilshr(t_end, "1"), ir.iand(t_end, "1")
    at_e = ir.iadd(ir.ishl(b_end, "6"), la_e)
    ir.emit(f"  br i1 {ir.icmp('eq', ln_e, '0')}, label %wb_s, label %wb_se\nwb_s:")
    ir.emit(f"  br i1 {ir.icmp('slt', at_e, '%N')}, label %st_ac, label %st_ace\nst_ac:")
    ir.st_g("%act_cnt", ir.zext64(at_e), ir.ld_s(ir.iadd(str(act_s_off), la_e), "i32", 4), "i32", 4)
    ir.emit("  br label %st_ace\nst_ace:")
    sb_o = ir.imul(ir.ilshr(la_e, "4"), "672")
    sa_o = ir.iand(la_e, "15")
    base_s = ir.iadd(str(mom_s_off), ir.iadd(sb_o, sa_o))
    for c in range(42):
        ir.st_s(ir.iadd(base_s, str(c * 16)), rv[c])
    ir.emit("  br label %wb_se\nwb_se:")
    ir.syncthreads()
    n_f4 = 4 * 168
    bb = ir.imul(ir.zext64(b_end), str(n_f4 * 4), "i64")
    for p_i in range(0, n_f4, 128):
        ti_f4 = t_end if p_i == 0 else ir.iadd(t_end, str(p_i))
        if p_i + 128 > n_f4:
            ir.emit(f"  br i1 {ir.icmp('ult', ti_f4, str(n_f4))}, label %gf_{p_i}, label %dn\ngf_{p_i}:")
        q = ir.ishl(ti_f4, "2")
        sp, vv, gp = ir.tmp("sp"), ir.tmp("vv"), ir.tmp("gp")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(q, str(mom_s_off))}")
        ir.emit(f"  {vv} = load {VEC4}, ptr addrspace(3) {sp}, align 16")
        ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.iadd(bb, ir.zext64(q), 'i64')}")
        ir.emit(f"  store {VEC4} {vv}, ptr addrspace(1) {gp}, align 16")
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    ir_txt = add_minsize_attr(add_invariant_load_md(ir.finish()))
    ir_txt = apply_fastmath_preset(ir_txt, fastmath)
    return ir_txt, block_threads, smem_bytes


# ==============================================================================
# PART 5: S/G06-M `sup_m4_3grp` + M/G06-L Fast-Math Superkernel Builders
# ==============================================================================
def _emit_dxyz(ir: MtgpuIR, cf, xj: str, yj: str, zj: str, xi: str, yi: str, zi: str, sxf: str, syf: str, szf: str, cell_mode: str):
    if cell_mode == "ortho":
        return (
            ir.fsub(ir.fma(sxf, cf(0), xj), xi),
            ir.fsub(ir.fma(syf, cf(4), yj), yi),
            ir.fsub(ir.fma(szf, cf(8), zj), zi),
        )
    if cell_mode == "xy":
        return (
            ir.fsub(ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj)), xi),
            ir.fsub(ir.fma(syf, cf(4), yj), yi),
            ir.fsub(ir.fma(szf, cf(8), zj), zi),
        )
    if cell_mode == "tri":
        return (
            ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi),
            ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), yj)), yi),
            ir.fsub(ir.fma(szf, cf(8), zj), zi),
        )
    return (
        ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi),
        ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi),
        ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi),
    )


def _horner4_bst4_vec(ir: MtgpuIR, sb64: str, pb32: str, grp: int, t_val: str, chi_val: str, rev: bool = True) -> str:
    go = grp * 16
    if rev:
        c3 = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb64, str(go + 12), "i64"))
        c2 = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb64, str(go + 8), "i64"))
        h1 = ir.tmp("h1")
        ir.emit(f"  {h1} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {t_val}, {VEC4} {c3}, {VEC4} {c2})")
        c1 = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb64, str(go + 4), "i64"))
        h2 = ir.tmp("h2")
        ir.emit(f"  {h2} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {t_val}, {VEC4} {h1}, {VEC4} {c1})")
        c0 = _ld_g4_v(ir, "%sp_packed", sb64 if go == 0 else ir.iadd(sb64, str(go), "i64"))
        gt = ir.tmp("gt")
        ir.emit(f"  {gt} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {t_val}, {VEC4} {h2}, {VEC4} {c0})")
    else:
        c0 = _ld_g4_v(ir, "%sp_packed", sb64 if go == 0 else ir.iadd(sb64, str(go), "i64"))
        c1 = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb64, str(go + 4), "i64"))
        c2 = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb64, str(go + 8), "i64"))
        c3 = _ld_g4_v(ir, "%sp_packed", ir.iadd(sb64, str(go + 12), "i64"))
        h1, h2, gt = ir.tmp("h1"), ir.tmp("h2"), ir.tmp("gt")
        ir.emit(f"  {h1} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {t_val}, {VEC4} {c3}, {VEC4} {c2})")
        ir.emit(f"  {h2} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {t_val}, {VEC4} {h1}, {VEC4} {c1})")
        ir.emit(f"  {gt} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {t_val}, {VEC4} {h2}, {VEC4} {c0})")
    po = grp * 8
    scv = _ld_s4_v(ir, pb32 if po == 0 else ir.iadd(pb32, str(po)))
    shv = _ld_s4_v(ir, ir.iadd(pb32, str(po + 4)))
    gm, pv = ir.tmp("gm"), ir.tmp("pv")
    ir.emit(f"  {gm} = fmul {VEC4} {gt}, {scv}")
    ir.emit(f"  {pv} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {chi_val}, {VEC4} {shv}, {VEC4} {gm})")
    return pv


def _strip_rf0_sync(ir_lines: List[str], start_idx: int) -> List[str]:
    chunk = "\n".join(ir_lines[start_idx:])
    i_rf0 = chunk.index("rf0_go:\n")
    i_rf0_br = chunk.rindex("br i1 ", 0, i_rf0)
    i_rf0s = chunk.index("rf0_s:\n", i_rf0)
    i_after = chunk.index("\n", chunk.index("syncthreads.lm()", i_rf0s)) + 1
    chunk = chunk[:i_rf0_br] + chunk[i_after:]
    return ir_lines[:start_idx] + chunk.splitlines()


def _patch_sup_trim_roba_g4_m4(ir_txt: str, OFF_BUFA: int, OFF_SCR: int, OFF_CACHE: int, OFF_ISTD: int) -> str:
    M = 4
    sh_m = "2"
    m_mask = "3"
    s2 = math.sqrt(2.0)
    i0 = ir_txt.index("rbp_g4:\n")
    i1 = ir_txt.index("rbp_s1:\n", i0)
    m_t4 = re.search(rf"icmp ult i32 (%[\w]+), {5 * M}", ir_txt[i0 - 320 : i0])
    assert m_t4, "t4 compare before rbp_g4 not found"
    t4_v = m_t4.group(1)

    sub = MtgpuIR("_g4m")
    sub.lines = []
    sub._id = 88500
    sub.emit("rbp_g4:")
    la4 = sub.iand(t4_v, m_mask)
    m4 = sub.ilshr(t4_v, sh_m)
    m4_4 = sub.ishl(m4, "2")
    a2v = [sub.ld_s(sub.iadd(str(OFF_CACHE), sub.iadd(sub.ishl(sub.iadd(str(44 + r), m4_4), sh_m), la4))) for r in range(4)]
    dd = {col: sub.fmul(sub.ld_s(sub.iadd(str(OFF_BUFA + col * M), la4)), sub.ld_s_const(OFF_ISTD + col)) for col in range(18, 28)}
    g2_cols = ((18, 19, 20, 21), (19, 22, 23, 24), (20, 23, 25, 26), (21, 24, 26, 27))
    for rk in range(4):
        ck = g2_cols[rk]
        ac = sub.fmul(a2v[0], sub.fmul(f32_lit(2.0 if rk == 0 else s2), dd[ck[0]]))
        for j in range(1, 4):
            ac = sub.fma(a2v[j], sub.fmul(f32_lit(2.0 if rk == j else s2), dd[ck[j]]), ac)
        sub.st_s(sub.iadd(str(OFF_SCR), sub.iadd(sub.ishl(sub.iadd(str(64 + rk), m4_4), sh_m), la4)), ac)
    sub.emit("  br label %rbp_s1\n")
    return ir_txt[:i0] + "\n".join(sub.lines) + ir_txt[i1:]


def _fold_channels_v20(ir: MtgpuIR, lane: str, values: Sequence[str], lanes: int = 32) -> str:
    """Butterfly XOR reduce-scatter of 8 or 16 channels over 8/16/32 lanes (exact FP32 sum, 5x fewer shfls)."""
    assert len(values) in (8, 16) and lanes in (8, 16, 32) and lanes >= len(values)
    mask = lanes // 2
    vals = list(values)
    while len(vals) > 1:
        bit = ir.icmp("ne", ir.iand(lane, str(mask)), "0")
        half = len(vals) // 2
        vals = [
            ir.fadd(ir.sel(bit, r, l), ir.shfl_xor_f32(ir.sel(bit, l, r), str(mask)))
            for l, r in zip(vals[:half], vals[half:])
        ]
        mask //= 2
    val = vals[0]
    while mask:
        val = ir.fadd(val, ir.shfl_xor_f32(val, str(mask)))
        mask //= 2
    return val


def patch_del_redundant_setup_sync(ir_txt: str) -> str:
    """100% general (all K/N/cell): constant & cell LDS stores write disjoint slots before `p1_lce` barrier."""
    if "z_act_e:\n" not in ir_txt or "p1_lce:\n" not in ir_txt:
        return ir_txt
    prefix, body = ir_txt.split("z_act_e:\n", 1)
    loads, rest = body.split("p1_lce:\n", 1)
    barrier = "  tail call void @llvm.musa.syncthreads.lm()\n"
    if rest.startswith(barrier) and "addrspace(3)" not in re.sub(r"store .*", "", loads) and loads.count(barrier) == 1:
        return prefix + "z_act_e:\n" + loads.replace(barrier, "", 1) + "p1_lce:\n" + rest
    return ir_txt


def emit_sup_m4_3grp_v20_ir(
    fn_name: str = "sup_m4_3grp_v20",
    cell_mode: str = "full",
    no_self: bool = True,
    u72: int = 9,
    u96: int = 12,
    pf_w: int = 1,
    reg_res: bool = False,
    b0_skip9w: bool = False,
    rev_h: bool = True,
    opt_attr: Optional[str] = "min",
    scalarize_mlp: bool = False,
    fastmath: Optional[str] = "safe_c",
    fold_p1: bool = False,
) -> Tuple[str, int, int]:
    """3-Group x 32t/atom `sup_m4` superkernel (`A08-S` / `G06-M` verified winner, exact returned `smem_bytes`!)."""
    M = 4
    n_threads = 384
    stride_buf = 96 * M
    OFF_WA1, OFF_WA2, OFF_WP2 = 256, 272, 288
    OFF_MEAN, OFF_ISTD, OFF_TE = 296, 366, 436
    OFF_CELL, OFF_MOM, OFF_LT, OFF_ACT, OFF_CACHE = 496, 512, 680, 688, 704
    OFF_BUFA = 960
    OFF_BUFB = OFF_BUFA + stride_buf
    OFF_BUF2 = OFF_BUFA + 2 * stride_buf
    smem_bytes = (OFF_BUFA + (3 if reg_res else 4) * stride_buf) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    for d in (
        "declare float @llvm.fma.f32(float, float, float) #1",
        f"declare {VEC4} @llvm.musa.fma.f.bst4.src12(float, {VEC4}, {VEC4}) #1",
        f"declare {VEC4} @llvm.musa.mul.f.bst4.src1(float, {VEC4}) #1",
    ):
        ir.decl(d)
    ir.begin_kernel(fn_name, list(_SUP_30_ARGS) + ["ptr addrspace(1) writeonly %act_edge"], maxntidx=n_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    base_n = ir.ishl(bid, "2")

    def _vadd4(a, b):
        rv = ir.tmp("va4")
        ir.emit(f"  {rv} = fadd {VEC4} {a}, {b}")
        return rv

    def _bst4_fma(sc, vec, acc):
        rv = ir.tmp("bf4")
        ir.emit(f"  {rv} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {sc}, {VEC4} {vec}, {VEC4} {acc})")
        return rv

    def _bst4_mul(sc, vec):
        rv = ir.tmp("bm4")
        ir.emit(f"  {rv} = call {VEC4} @llvm.musa.mul.f.bst4.src1(float {sc}, {VEC4} {vec})")
        return rv

    _emit_const_setup(ir, tid, tid64, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_ACT)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '9')}, label %p1_lc, label %p1_lce\np1_lc:")
    ir.st_s(ir.iadd(str(OFF_CELL), tid), ir.ld_g("%cell", ir.zext64(tid)))
    ir.emit("  br label %p1_lce\np1_lce:")
    ir.syncthreads()

    cf = lambda k: ir.ld_s_const(OFF_CELL + k)
    nb_m1 = ir.isub("%N_BINS", "1")

    # Group 0 (tid 0..127): 32 lanes/atom
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %p1_s0, label %p1_an\np1_s0:")
    la0 = ir.ilshr(tid, "5")
    ln0 = ir.iand(tid, "31")
    at0 = ir.iadd(base_n, la0)
    ok0 = ir.icmp("slt", at0, "%N")
    sa32_0 = ir.sel(ok0, at0, "0", "i32")
    sa64_0 = ir.zext64(sa32_0)
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(sa32_0, "2")))
    ti = ir.bitcast(ti_f, "float", "i32")
    ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %st_lt0, label %st_lt0e\nst_lt0:")
    ir.st_s(ir.iadd(str(OFF_LT), la0), ti_f)
    ir.emit("  br label %st_lt0e\nst_lt0e:")
    cnt0 = ir.sel(ok0, ir.ld_g("%nbr_cnt", sa64_0, "i32", 4), "0", "i32")
    rb0 = ir.imul(sa32_0, "%CAP")
    tiK0 = ir.imul(ti, "%K")
    ir.emit("  br label %s0_hdr\ns0_hdr:")
    k0, k0n = ir.tmp("k0"), ir.tmp("k0n")
    ir.emit(f"  {k0} = phi i32 [ {ln0}, %st_lt0e ], [ {k0n}, %s0_mrg ]")
    sc0p = [ir.tmp(f"sc0p{i}") for i in range(2)]
    sc0n = [ir.tmp(f"sc0n{i}") for i in range(2)]
    vc0p = [ir.tmp(f"vc0p{i}") for i in range(2)]
    vc0n = [ir.tmp(f"vc0n{i}") for i in range(2)]
    for i in range(2):
        ir.emit(f"  {sc0p[i]} = phi float [ {zero}, %st_lt0e ], [ {sc0n[i]}, %s0_mrg ]")
        ir.emit(f"  {vc0p[i]} = phi {VEC4} [ zeroinitializer, %st_lt0e ], [ {vc0n[i]}, %s0_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k0, cnt0)}, label %s0_ld, label %s0_done\ns0_ld:")
    pk0 = ir.ld_g("%nbr_aos", ir.zext64(ir.iadd(rb0, k0)), "i32", 4)
    j0 = ir.iand(pk0, "8388607")
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "29"), "7"), "3"))
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(j0, "2")))
    dx, dy, dz = _emit_dxyz(ir, cf, xj, yj, zj, xi, yi, zi, sxf, syf, szf, cell_mode)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %s0_b, label %s0_mrg\ns0_b:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    tj0 = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("pxh")
    ir.emit(f"  {px_h} = xor i32 {at0}, {j0}")
    kn_h = ir.tmp("knh")
    ir.emit(f"  {kn_h} = xor i1 {ir.icmp('sgt', j0, at0)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    cond_cp = kn_h if no_self else ir.ior(ir.icmp("eq", j0, at0), kn_h, "i1")
    ir.emit(f"  br i1 {cond_cp}, label %s0_cp, label %s0_cpe\ns0_cp:")
    inv_r0 = ir.frcp(r)
    pac, asl = ir.tmp("pac"), ir.tmp("asl")
    ir.emit(f"  {pac} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la0)}")
    ir.emit(f"  {asl} = atomicrmw add ptr addrspace(3) {pac}, i32 1 monotonic")
    e32 = ir.iadd(rb0, asl)
    ir.st_g("%act_aos", ir.zext64(e32), ir.ior(j0, ir.ishl(tj0, "23"), "i32"), "i32", 4)
    _st_g4(ir, "%act_edge", ir.zext64(ir.ishl(e32, "2")), ir.fmul(dx, inv_r0), ir.fmul(dy, inv_r0), ir.fmul(dz, inv_r0), r)
    ir.emit("  br label %s0_cpe\ns0_cpe:")
    s_env = ir.fmul(r, f32_lit(INV_RC))
    u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h")
    kb = ir.fptosi32(rf)
    k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb0 = ir.imul(ir.iadd(tiK0, tj0), "16")
    sb0 = ir.zext64(ir.ishl(k_bin, "5"))
    sc0u = [ir.fadd(sc0p[0], chi2), ir.fma(chi2, chi2, sc0p[1])]
    vc0u = [
        _vadd4(vc0p[0], _horner4_bst4_vec(ir, sb0, pb0, 0, t, chi, rev=rev_h)),
        _vadd4(vc0p[1], _horner4_bst4_vec(ir, sb0, pb0, 1, t, chi, rev=rev_h)),
    ]
    ir.emit("  br label %s0_mrg\ns0_mrg:")
    for i in range(2):
        ir.emit(f"  {sc0n[i]} = phi float [ {sc0p[i]}, %s0_ld ], [ {sc0u[i]}, %s0_cpe ]")
        ir.emit(f"  {vc0n[i]} = phi {VEC4} [ {vc0p[i]}, %s0_ld ], [ {vc0u[i]}, %s0_cpe ]")
    ir.emit(f"  {k0n} = add nuw nsw i32 {k0}, 32\n  br label %s0_hdr\ns0_done:")
    s0_all = [sc0p[0], sc0p[1]] + _extract4_v7(ir, vc0p[0]) + _extract4_v7(ir, vc0p[1])
    if fold_p1:
        radial = _fold_channels_v20(ir, ln0, s0_all[2:], 32)
        r0 = [ir.shfl_sum32(v) for v in s0_all[:2]]
        ir.emit(f"  br i1 {ir.icmp('eq', ir.iand(ln0, '3'), '0')}, label %radial_sw, label %p1_sy\nradial_sw:")
        ir.st_s(ir.iadd(str(OFF_MOM + 2 * M), ir.iadd(ir.iand(ln0, "28"), la0)), radial)
        ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %s0_sw, label %p1_sy\ns0_sw:")
        for c in range(2):
            ir.st_s(ir.iadd(str(OFF_MOM + c * M), la0), r0[c])
    else:
        r0 = [ir.shfl_sum32(v) for v in s0_all]
        ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %s0_sw, label %p1_sy\ns0_sw:")
        for c in range(10):
            ir.st_s(ir.iadd(str(OFF_MOM + c * M), la0), r0[c])
    for idx_m, col_i in ((0, 60), (1, 61)):
        dv = ir.fsqrt(ir.fadd(r0[idx_m], f32_lit(0.25)))
        ir.st_s(ir.iadd(str(OFF_CACHE + idx_m * M), la0), ir.fdiv(f32_lit(1.0), dv))
        nv = ir.fmul(ir.fsub(dv, ir.ld_s_const(OFF_MEAN + col_i)), ir.ld_s_const(OFF_ISTD + col_i))
        ir.st_s(ir.iadd(str(OFF_BUFA + col_i * M), la0), nv)
    ir.st_s(ir.iadd(str(OFF_BUFA + 70 * M), la0), zero)
    ir.st_s(ir.iadd(str(OFF_BUFA + 71 * M), la0), zero)
    ir.emit(f"  br i1 {ok0}, label %s0_ac, label %p1_sy\ns0_ac:")
    ir.st_g("%act_cnt", sa64_0, ir.ld_s(ir.iadd(str(OFF_ACT), la0), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_an:")

    # Groups 1 & 2 (tid 128..383)
    t_an = ir.isub(tid, "128")
    gid = ir.ilshr(t_an, "7")
    is_g0 = ir.icmp("eq", gid, "0")
    t_in = ir.iand(t_an, "127")
    la_a = ir.ilshr(t_in, "5")
    ln_a = ir.iand(t_in, "31")
    at_a = ir.iadd(base_n, la_a)
    ok_a = ir.icmp("slt", at_a, "%N")
    sa32_a = ir.sel(ok_a, at_a, "0", "i32")
    sa64_a = ir.zext64(sa32_a)
    xa, ya, za, tia_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(sa32_a, "2")))
    cnt_a = ir.sel(ok_a, ir.ld_g("%nbr_cnt", sa64_a, "i32", 4), "0", "i32")
    rb_a = ir.imul(sa32_a, "%CAP")
    tiK_a = ir.imul(ir.bitcast(tia_f, "float", "i32"), "%K")
    ir.emit("  br label %an_hdr\nan_hdr:")
    ka, kan = ir.tmp("ka"), ir.tmp("kan")
    ir.emit(f"  {ka} = phi i32 [ {ln_a}, %p1_an ], [ {kan}, %an_mrg ]")
    vap = [ir.tmp(f"vap{i}") for i in range(4)]
    van = [ir.tmp(f"van{i}") for i in range(4)]
    for i in range(4):
        ir.emit(f"  {vap[i]} = phi {VEC4} [ zeroinitializer, %p1_an ], [ {van[i]}, %an_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ka, cnt_a)}, label %an_ld, label %an_done\nan_ld:")
    pka = ir.ld_g("%nbr_aos", ir.zext64(ir.iadd(rb_a, ka)), "i32", 4)
    ja = ir.iand(pka, "8388607")
    sxfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "23"), "7"), "3"))
    syfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "26"), "7"), "3"))
    szfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "29"), "7"), "3"))
    xja, yja, zja, tja_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(ja, "2")))
    dxa, dya, dza = _emit_dxyz(ir, cf, xja, yja, zja, xa, ya, za, sxfa, syfa, szfa, cell_mode)
    r2a = ir.dot3(dxa, dya, dza, dxa, dya, dza)
    ir.emit(f"  br i1 {ir.iand(ir.fcmp('ogt', r2a, zero), ir.fcmp('olt', r2a, f32_lit(36.0)), 'i1')}, label %an_b, label %an_mrg\nan_b:")
    ra = ir.fsqrt(ir.fadd(r2a, f32_lit(1e-14)))
    inv_ra = ir.frcp(ra)
    uxa, uya, uza = ir.fmul(dxa, inv_ra), ir.fmul(dya, inv_ra), ir.fmul(dza, inv_ra)
    s_ea = ir.fmul(ra, f32_lit(INV_RC))
    u_ea = ir.fsub(f32_lit(1.0), s_ea)
    u2a = ir.fmul(u_ea, u_ea)
    polya = ir.fma(s_ea, ir.fma(s_ea, ir.fma(s_ea, ir.fma(s_ea, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chia = ir.fmul(ir.fmul(u2a, u2a), polya)
    rfa = ir.fmul(ra, "%inv_h")
    kba = ir.fptosi32(rfa)
    k_ba = ir.sel(ir.icmp("slt", kba, nb_m1), kba, nb_m1, "i32")
    ta = ir.fsub(rfa, ir.sitofp32(k_ba))
    pba = ir.imul(ir.iadd(tiK_a, ir.bitcast(tja_f, "float", "i32")), "16")
    sba = ir.zext64(ir.ishl(k_ba, "5"))
    p03a = _horner4_bst4_vec(ir, sba, pba, 0, ta, chia, rev=rev_h)
    pca = _bst4_mul(chia, p03a)
    w0 = ir.sel(is_g0, uxa, ir.fmul(s3l, ir.fmul(uya, uza)))
    w1 = ir.sel(is_g0, uya, ir.fma(f32_lit(1.5), ir.fmul(uza, uza), f32_lit(-0.5)))
    w2 = ir.sel(is_g0, uza, ir.fmul(s3l, ir.fmul(uxa, uza)))
    w3 = ir.sel(is_g0, ir.fmul(s3l, ir.fmul(uxa, uya)), ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxa, uxa), ir.fmul(uya, uya))))
    vau = [_bst4_fma(wi, pca, vap[i]) for i, wi in enumerate((w0, w1, w2, w3))]
    ir.emit("  br label %an_mrg\nan_mrg:")
    for i in range(4):
        ir.emit(f"  {van[i]} = phi {VEC4} [ {vap[i]}, %an_ld ], [ {vau[i]}, %an_b ]")
    ir.emit(f"  {kan} = add nuw nsw i32 {ka}, 32\n  br label %an_hdr\nan_done:")
    an_all = []
    for i in range(4):
        an_all.extend(_extract4_v7(ir, vap[i]))
    if fold_p1:
        reduced = _fold_channels_v20(ir, ln_a, an_all, 32)
        ir.emit(f"  br i1 {ir.icmp('eq', ir.iand(ln_a, '1'), '0')}, label %an_sw, label %p1_sy\nan_sw:")
        ch_f = ir.iadd(ir.ishl(gid, "4"), ir.ilshr(ln_a, "1"))
        ir.st_s(ir.iadd(str(OFF_MOM + 10 * M), ir.iadd(ir.ishl(ch_f, "2"), la_a)), reduced)
    else:
        ra_v = [ir.shfl_sum32(v) for v in an_all]
        ir.emit(f"  br i1 {ir.icmp('eq', ln_a, '0')}, label %an_sw, label %p1_sy\nan_sw:")
        base_ch = ir.iadd("10", ir.ishl(gid, "4"))
        for c in range(16):
            ir.st_s(ir.iadd(str(OFF_MOM), ir.iadd(ir.ishl(ir.iadd(base_ch, str(c)), "2"), la_a)), ra_v[c])
    ir.emit("  br label %p1_sy\np1_sy:")
    ir.syncthreads()

    i_pre = len(ir.lines)
    emit_rof_v8_soa_sram(ir, ir.tid_x(), M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_MEAN, OFF_ISTD, OFF_TE, OFF_BUFA, OFF_CACHE, OFF_MOM, OFF_LT)
    ir.lines = _strip_rf0_sync(ir.lines, i_pre)

    # M=4 KS8 MLP + ROBA
    t_m = ir.tid_x()
    mg = ir.iand(t_m, "1")
    ks = ir.iand(ir.ilshr(t_m, "1"), "7")
    cg = ir.ilshr(t_m, "4")
    c_out = ir.iadd(ir.ishl(cg, "2"), ir.ilshr(ks, "1"))
    atom_m = ir.ior(ir.ishl(mg, "1"), ir.iand(ks, "1"))
    my_off = ir.iadd(ir.ishl(c_out, "2"), atom_m)

    def st_my(buf: int, val: str, sync: bool = True):
        ir.st_s(ir.iadd(str(OFF_BUFA + buf * stride_buf), my_off), val)
        if sync:
            ir.syncthreads()

    def ld_my(buf: int):
        return ir.ld_s(ir.iadd(str(OFF_BUFA + buf * stride_buf), my_off))

    def ld_b1(ptr: str):
        return ir.ld_g(ptr, ir.zext64(c_out))

    def mm(tag: str, w_arg: str, K: int, src_buf: int) -> str:
        w_id = ir.ilshr(t_m, "5")
        csub = ir.iand(cg, "1")
        sb_m = OFF_BUFA + src_buf * stride_buf
        chunk = K // 8
        w_lane_off = ir.ishl(ir.iadd(ir.ishl(csub, "3"), ks), "2")
        wb0 = ir.zext64(ir.iadd(ir.imul(w_id, str(chunk * 64)), w_lane_off))
        xoff0 = ir.iadd(str(sb_m), ir.iadd(ir.ishl(ks, "2"), ir.ishl(mg, "1")))
        u_eff = u72 if K == 72 else u96
        assert chunk % u_eff == 0
        n_iters = chunk // u_eff
        wptr0 = ir.tmp(f"{tag}_wp0")
        ir.emit(f"  {wptr0} = getelementptr float, ptr addrspace(1) {w_arg}, i64 {wb0}")

        def ld_wv(bp: str, u_i: int) -> str:
            p = bp if u_i == 0 else ir.tmp("wpg")
            if u_i > 0:
                ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {bp}, i64 {u_i * 64}")
            v = ir.tmp("wpv")
            ir.emit(f"  {v} = load {VEC4}, ptr addrspace(1) {p}, align 16")
            return v

        if n_iters == 1:
            c0v, c1v = "zeroinitializer", "zeroinitializer"
            wbuf = {k: ld_wv(wptr0, k) for k in range(min(pf_w, u_eff))}
            for u in range(u_eff):
                if u + pf_w < u_eff:
                    wbuf[u + pf_w] = ld_wv(wptr0, u + pf_w)
                x0, x1 = _ld_s2(ir, xoff0 if u == 0 else ir.iadd(xoff0, str(u * 32)))
                n0, n1 = ir.tmp("a0"), ir.tmp("a1")
                ir.emit(f"  {n0} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {x0}, {VEC4} {wbuf[u]}, {VEC4} {c0v})")
                ir.emit(f"  {n1} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {x1}, {VEC4} {wbuf[u]}, {VEC4} {c1v})")
                c0v, c1v = n0, n1
            an0, an1 = c0v, c1v
        else:
            ir.emit(f"  br label %{tag}_pre\n{tag}_pre:\n  br label %{tag}_lp\n{tag}_lp:")
            itp, itn = f"%{tag}_it", f"%{tag}_itn"
            wpp, wpn = f"%{tag}_wp", f"%{tag}_wpn"
            xop, xon = f"%{tag}_xo", f"%{tag}_xon"
            ap0, an0 = f"%{tag}_p0", f"%{tag}_n0"
            ap1, an1 = f"%{tag}_p1", f"%{tag}_n1"
            ir.emit(f"  {itp} = phi i32 [ {n_iters}, %{tag}_pre ], [ {itn}, %{tag}_lp ]")
            ir.emit(f"  {wpp} = phi ptr addrspace(1) [ {wptr0}, %{tag}_pre ], [ {wpn}, %{tag}_lp ]")
            ir.emit(f"  {xop} = phi i32 [ {xoff0}, %{tag}_pre ], [ {xon}, %{tag}_lp ]")
            ir.emit(f"  {ap0} = phi {VEC4} [ zeroinitializer, %{tag}_pre ], [ {an0}, %{tag}_lp ]")
            ir.emit(f"  {ap1} = phi {VEC4} [ zeroinitializer, %{tag}_pre ], [ {an1}, %{tag}_lp ]")
            c0v, c1v = ap0, ap1
            wbuf = {k: ld_wv(wpp, k) for k in range(min(pf_w, u_eff))}
            for u in range(u_eff):
                if u + pf_w < u_eff:
                    wbuf[u + pf_w] = ld_wv(wpp, u + pf_w)
                x0, x1 = _ld_s2(ir, xop if u == 0 else ir.iadd(xop, str(u * 32)))
                n0 = an0 if u == u_eff - 1 else ir.tmp("a0")
                n1 = an1 if u == u_eff - 1 else ir.tmp("a1")
                ir.emit(f"  {n0} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {x0}, {VEC4} {wbuf[u]}, {VEC4} {c0v})")
                ir.emit(f"  {n1} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {x1}, {VEC4} {wbuf[u]}, {VEC4} {c1v})")
                c0v, c1v = n0, n1
            ir.emit(f"  {wpn} = getelementptr float, ptr addrspace(1) {wpp}, i64 {u_eff * 64}")
            ir.emit(f"  {xon} = add nuw nsw i32 {xop}, {u_eff * 32}")
            ir.emit(f"  {itn} = add nsw i32 {itp}, -1")
            ir.emit(f"  br i1 {ir.icmp('ne', itn, '0')}, label %{tag}_lp, label %{tag}_rs\n{tag}_rs:")
        e0 = _extract4_v7(ir, an0)
        e1 = _extract4_v7(ir, an1)
        b0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
        b1 = ir.icmp("ne", ir.iand(ir.ilshr(ks, "1"), "1"), "0")
        b2 = ir.icmp("ne", ir.iand(ir.ilshr(ks, "2"), "1"), "0")
        r0_m = [ir.fadd(ir.sel(b0, e1[j], e0[j]), ir.shfl_xor_f32(ir.sel(b0, e0[j], e1[j]), "2")) for j in range(4)]
        p0_m = ir.fadd(ir.sel(b1, r0_m[1], r0_m[0]), ir.shfl_xor_f32(ir.sel(b1, r0_m[0], r0_m[1]), "4"))
        p2_m = ir.fadd(ir.sel(b1, r0_m[3], r0_m[2]), ir.shfl_xor_f32(ir.sel(b1, r0_m[2], r0_m[3]), "4"))
        return ir.fadd(ir.sel(b2, p2_m, p0_m), ir.shfl_xor_f32(ir.sel(b2, p0_m, p2_m), "8"))

    if reg_res:
        z0 = mm("l0", "%w0", 72, 0)
        h0, ds0 = _silu_dsilu(ir, ir.fadd(z0, ld_b1("%b0")))
        st_my(1, h0, True)
        z1 = mm("l1", "%w1", 96, 1)
        s1, ds1 = _silu_dsilu(ir, ir.fadd(z1, ld_b1("%b1")))
        st_my(0, ir.fadd(h0, s1), True)
        z2 = mm("l2", "%w2", 96, 0)
        w3r = ld_b1("%w3")
        st_my(1, ir.fmul(w3r, _silu_dsilu(ir, ir.fadd(z2, ld_b1("%b2")))[1]), True)
        t2 = mm("b2", "%w2T", 96, 1)
        dh1 = ir.fadd(w3r, t2)
        st_my(0, ir.fmul(dh1, ds1), True)
        t1 = mm("b1", "%w1T", 96, 0)
        st_my(1, ir.fmul(ir.fadd(dh1, t1), ds0), True)
    else:
        z0 = mm("l0", "%w0", 72, 0)
        h0, ds0 = _silu_dsilu(ir, ir.fadd(z0, ld_b1("%b0")))
        st_my(1, h0, False)
        st_my(2, ds0, True)
        z1 = mm("l1", "%w1", 96, 1)
        s1, ds1 = _silu_dsilu(ir, ir.fadd(z1, ld_b1("%b1")))
        st_my(0, ir.fadd(ld_my(1), s1), False)
        st_my(3, ds1, True)
        z2 = mm("l2", "%w2", 96, 0)
        st_my(1, ir.fmul(ld_b1("%w3"), _silu_dsilu(ir, ir.fadd(z2, ld_b1("%b2")))[1]), True)
        t2 = mm("b2", "%w2T", 96, 1)
        ds1r = ld_my(3)
        dh1 = ir.fadd(ld_b1("%w3"), t2)
        st_my(3, dh1, False)
        st_my(0, ir.fmul(dh1, ds1r), True)
        t1 = mm("b1", "%w1T", 96, 0)
        st_my(1, ir.fmul(ir.fadd(ld_my(3), t1), ld_my(2)), True)

    if b0_skip9w:
        ir.emit(f"  br i1 {ir.icmp('ult', t_m, '288')}, label %b0_go, label %b0_dn\nb0_go:")
        dd = mm("b0", "%w0T", 96, 1)
        st_my(0, dd, False)
        ir.emit("  br label %b0_dn\nb0_dn:")
        ir.syncthreads()
    else:
        dd = mm("b0", "%w0T", 96, 1)
        st_my(0, dd, True)

    emit_roba_v8_soa_sram(
        ir, ir.tid_x(), base_n, M, OFF_WA1, OFF_WA2, OFF_WP2, OFF_ISTD,
        OFF_BUFA, OFF_CACHE, OFF_BUFB, OFF_BUF2, OFF_MOM,
    )
    ir.end_kernel()
    ir_txt = _patch_sup_trim_roba_g4_m4(ir.finish(), OFF_BUFA, OFF_BUFB, OFF_CACHE, OFF_ISTD)
    ir_txt = _apply_opt_attr(add_invariant_load_md(ir_txt), opt_attr)
    if scalarize_mlp:
        ir_txt = scalarize_bst4_src12(ir_txt, "rf2_s:")
    if fold_p1:
        ir_txt = patch_del_redundant_setup_sync(ir_txt)
    ir_txt = apply_fastmath_preset(ir_txt, fastmath)
    return ir_txt, n_threads, smem_bytes


def build_sup_m12_2g_t4_fm(
    fn_name: str,
    *,
    cell_mode: str = "full",
    no_self: bool = True,
    opt_attr: Optional[str] = "opt",
    fastmath: Optional[str] = "safe_cr",
) -> Tuple[str, int, int]:
    ir_txt, nth, sm = emit_sup_m12_2g_t4_bi32_ir(fn_name, u72=6, u96=6, pf_w=3, pf_x=2, no_self=no_self)
    if cell_mode != "full":
        ir_txt = patch_sup_cell_mode(ir_txt, cell_mode, expect_n=2)
    ir_txt = _apply_opt_attr(add_invariant_load_md(ir_txt), opt_attr)
    return apply_fastmath_preset(ir_txt, fastmath), nth, sm


def build_sup_m12_16_flex_fm(
    fn_name: str,
    *,
    cell_mode: str = "ortho",
    no_self: bool = True,
    opt_attr: Optional[str] = "opt",
    fastmath: Optional[str] = "safe_c",
) -> Tuple[str, int, int]:
    ir_txt, nth, sm = emit_sup_m12_16_flex_ir(fn_name, use_t4=True, u72=6, u96=6, pf_w=3, pf_x=3, no_self=no_self, branch_mlp=True)
    ir_txt = patch_sup_i32_sel(patch_rfr_kill_silu_src012(patch_kill_p1_src012(ir_txt)), "full")
    if cell_mode != "full":
        ir_txt = patch_sup_cell_mode(ir_txt, cell_mode, expect_n=2)
    ir_txt = _apply_opt_attr(add_invariant_load_md(ir_txt), opt_attr)
    return apply_fastmath_preset(ir_txt, fastmath), nth, sm


def build_sup_m16_s_k2_fm(
    fn_name: str,
    *,
    cell_mode: str = "xy",
    no_self: bool = True,
    opt_attr: Optional[str] = "min",
    fastmath: Optional[str] = "none",
) -> Tuple[str, int, int]:
    ir_txt, nth, sm = emit_sup_m16_s_k2_ir(fn_name, no_self=no_self)
    ir_txt = patch_sup_i32_sel(patch_rfr_kill_silu_src012(ir_txt), "full")
    if cell_mode != "full":
        ir_txt = patch_sup_cell_mode(ir_txt, cell_mode, expect_n=2)
    ir_txt = _apply_opt_attr(add_invariant_load_md(ir_txt), opt_attr)
    return apply_fastmath_preset(ir_txt, fastmath), nth, sm


# ==============================================================================
# PART 6: S-Scale `p2s` Winners (`tr192_e32` for A01-S & `dl128_e64` for A08-S)
# ==============================================================================
def emit_p2s_v18_dl_mw_ir(
    fn_name: str,
    e_pairs: int = 64,
    block_threads: int = 128,
    row_i32: bool = True,
    prefetch: bool = False,
    skip_self_br: bool = True,
) -> Tuple[str, int, int]:
    """Zero-SMEM Multi-Warp 2-Lane Symmetric Pass-2 (`A08-S dl128_e64` winner)."""
    lpa = 2 * e_pairs
    assert block_threads % lpa == 0
    apb = block_threads // lpa
    sh_lpa = {16: "4", 32: "5", 64: "6", 128: "7"}[lpa]
    red_w = min(lpa, 32)

    ir = MtgpuIR(fn_name)
    ir.decl(f"declare {VEC4} @llvm.musa.fma.f.bst4.src12(float, {VEC4}, {VEC4}) #1")
    args = [
        "ptr addrspace(1) readonly %ltype", "ptr addrspace(1) readonly %act_aos",
        "ptr addrspace(1) readonly %act_edge", "ptr addrspace(1) readonly %act_cnt",
        "ptr addrspace(1) readonly %sp_t4", "ptr addrspace(1) readonly %pf_t4",
        "ptr addrspace(1) readonly %dm_aos", "ptr addrspace(1) %force",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero32 = f32_lit(0.0)
    s3l = f32_lit(S3)
    la = "0" if apb == 1 else ir.ilshr(tid, sh_lpa)
    lane = tid if apb == 1 else ir.iand(tid, str(lpa - 1))
    ep = ir.ilshr(lane, "1")
    side = ir.iand(lane, "1")
    is_j = ir.icmp("ne", side, "0")
    s_l1 = ir.sel(is_j, f32_lit(-1.0), f32_lit(1.0), "float")
    atom0 = bid if apb == 1 else ir.iadd(ir.imul(bid, str(apb)), la)
    ok0 = ir.icmp("slt", atom0, "%N")
    sa32 = ir.sel(ok0, atom0, "0", "i32")
    ia_g = ir.zext64(ir.imul(sa32, "48"))
    if row_i32:
        ti = ir.ld_g("%ltype", ir.zext64(sa32), "i32", 4)
        cnt = ir.sel(ok0, ir.ld_g("%act_cnt", ir.zext64(sa32), "i32", 4), "0", "i32")
        rb32 = ir.imul(sa32, "%CAP")
    else:
        sa64 = ir.sext64(sa32)
        ti = ir.ld_g("%ltype", sa64, "i32", 4)
        cnt = ir.sel(ok0, ir.ld_g("%act_cnt", sa64, "i32", 4), "0", "i32")
        row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64")

    def bst4(sc_f, v_a, v_c):
        rv = ir.tmp("b4")
        ir.emit(f"  {rv} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {sc_f}, {VEC4} {v_a}, {VEC4} {v_c})")
        return rv

    def vscale(sc_f, v_a):
        s0, sv, rv = ir.tmp("sp0"), ir.tmp("spv"), ir.tmp("vsc")
        ir.emit(f"  {s0} = insertelement {VEC4} undef, float {sc_f}, i32 0")
        ir.emit(f"  {sv} = shufflevector {VEC4} {s0}, {VEC4} undef, <4 x i32> zeroinitializer")
        ir.emit(f"  {rv} = fmul {VEC4} {sv}, {v_a}")
        return rv

    def vmul(a, b):
        rv = ir.tmp("vm")
        ir.emit(f"  {rv} = fmul {VEC4} {a}, {b}")
        return rv

    def hsum4(v):
        e = _extract4_v7(ir, v)
        return ir.fadd(ir.fadd(e[0], e[1]), ir.fadd(e[2], e[3]))

    def ld_pf4(off32):
        return _ld_g4_v(ir, "%pf_t4", ir.zext64(off32))

    if prefetch:
        ir.emit(f"  br i1 {ir.icmp('slt', ep, cnt)}, label %pro, label %ld0\npro:")
        if row_i32:
            e0_32 = ir.iadd(rb32, ep)
            pk0 = ir.ld_g("%act_aos", ir.zext64(e0_32), "i32", 4)
            ae0 = _ld_g4_v(ir, "%act_edge", ir.zext64(ir.ishl(e0_32, "2")))
        else:
            e0_i = ir.iadd(row_base, ir.sext64(ep), "i64")
            pk0 = ir.ld_g("%act_aos", e0_i, "i32", 4)
            ae0 = _ld_g4_v(ir, "%act_edge", ir.ishl(e0_i, "2", "i64"))
        ir.emit("  br label %lh\nlh:")
        k_phi, k_next = ir.tmp("k"), ir.tmp("kn")
        pk_p, pk_n = ir.tmp("pkp"), ir.tmp("pkn")
        ae_p, ae_n = ir.tmp("aep"), ir.tmp("aen")
        ir.emit(f"  {k_phi} = phi i32 [ {ep}, %pro ], [ {k_next}, %eb_cont ]")
        ir.emit(f"  {pk_p} = phi i32 [ {pk0}, %pro ], [ {pk_n}, %eb_cont ]")
        ir.emit(f"  {ae_p} = phi {VEC4} [ {ae0}, %pro ], [ {ae_n}, %eb_cont ]")
    else:
        ir.emit(f"  br i1 {ir.icmp('slt', ep, cnt)}, label %pro, label %ld0\npro:\n  br label %lh\nlh:")
        k_phi, k_next = ir.tmp("k"), ir.tmp("kn")
        ir.emit(f"  {k_phi} = phi i32 [ {ep}, %pro ], [ {k_next}, %eb_cont ]")

    ap = [ir.tmp(f"f{c}") for c in range(3)]
    an = [ir.tmp(f"fn{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {ap[c]} = phi float [ {zero32}, %pro ], [ {an[c]}, %eb_cont ]")

    if not prefetch:
        if row_i32:
            e_32 = ir.iadd(rb32, k_phi)
            pk_p = ir.ld_g("%act_aos", ir.zext64(e_32), "i32", 4)
            ae_p = _ld_g4_v(ir, "%act_edge", ir.zext64(ir.ishl(e_32, "2")))
        else:
            e_i = ir.iadd(row_base, ir.sext64(k_phi), "i64")
            pk_p = ir.ld_g("%act_aos", e_i, "i32", 4)
            ae_p = _ld_g4_v(ir, "%act_edge", ir.ishl(e_i, "2", "i64"))

    ux, uy, uz, r = _extract4_v7(ir, ae_p)
    j = ir.iand(pk_p, "8388607")
    tj = ir.ilshr(pk_p, "23")
    jb_g = ir.zext64(ir.imul(j, "48"))
    dm_g = ir.sel(is_j, jb_g, ia_g, "i64")
    t_a = ir.sel(is_j, tj, ti, "i32")
    t_b = ir.sel(is_j, ti, tj, "i32")
    pb_s = ir.imul(ir.iadd(ir.imul(t_a, "%K"), t_b), "16")
    kn_v = ir.iadd(k_phi, str(e_pairs))
    has_n = ir.icmp("slt", kn_v, cnt)
    if prefetch:
        ksafe = ir.sel(has_n, kn_v, k_phi, "i32")
        if row_i32:
            e_n32 = ir.iadd(rb32, ksafe)
            pk_v = ir.ld_g("%act_aos", ir.zext64(e_n32), "i32", 4)
            ae_v = _ld_g4_v(ir, "%act_edge", ir.zext64(ir.ishl(e_n32, "2")))
        else:
            e_n = ir.iadd(row_base, ir.sext64(ksafe), "i64")
            pk_v = ir.ld_g("%act_aos", e_n, "i32", 4)
            ae_v = _ld_g4_v(ir, "%act_edge", ir.ishl(e_n, "2", "i64"))

    s_env = ir.fmul(r, f32_lit(INV_RC))
    u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env)
    u3 = ir.fmul(u2, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    s2e = ir.fmul(s_env, s_env)
    dchi_dr = ir.fmul(ir.fmul(f32_lit(DCHI_COEF), ir.fmul(s2e, s2e)), u3)
    rf = ir.fmul(r, "%inv_h")
    kb = ir.fptosi32(rf)
    nb1 = ir.isub("%N_BINS", "1")
    k_bin = ir.sel(ir.icmp("slt", kb, nb1), kb, nb1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    sb_base = ir.zext64(ir.ishl(k_bin, "5"))

    d0, dp, _, _ = ir.ld_g4("%dm_aos", dm_g)
    dE_dchi = ir.fma(ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), dp, ir.fmul(ir.fmul(f32_lit(2.0), chi), d0))
    t15 = ir.fmul(f32_lit(1.5), t)
    t2ih = ir.fmul(ir.fmul(f32_lit(2.0), "%inv_h"), t)
    d1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "20", "i64"))
    d2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "24", "i64"))
    d3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "28", "i64"))
    dgt1 = bst4(t2ih, bst4(t15, d3v, d2v), vscale("%inv_h", d1v))
    sc1 = ld_pf4(ir.iadd(pb_s, "8"))
    sh1 = ld_pf4(ir.iadd(pb_s, "12"))
    s0_47 = _ld_g4_v(ir, "%dm_aos", ir.iadd(dm_g, "8", "i64"))
    dE_dr_phi = hsum4(vmul(dgt1, vmul(s0_47, sc1)))
    dE_dchi = ir.fadd(dE_dchi, hsum4(vmul(s0_47, sh1)))

    c0v = _ld_g4_v(ir, "%sp_t4", sb_base)
    c1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "4", "i64"))
    c2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "8", "i64"))
    c3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "12", "i64"))
    gt0 = bst4(t, bst4(t, bst4(t, c3v, c2v), c1v), c0v)
    dgt0 = bst4(t2ih, bst4(t15, c3v, c2v), vscale("%inv_h", c1v))
    sc0 = ld_pf4(pb_s)
    sh0 = ld_pf4(ir.iadd(pb_s, "4"))
    p_v = bst4(chi, sh0, vmul(gt0, sc0))
    dp_v = bst4(dchi_dr, sh0, vmul(dgt0, sc0))
    s0_03 = _ld_g4_v(ir, "%dm_aos", ir.iadd(dm_g, "4", "i64"))
    dE_dr_phi = ir.fadd(dE_dr_phi, hsum4(vmul(s0_03, dp_v)))
    pc_v = vscale(chi, p_v)
    dpc_v = bst4(dchi_dr, p_v, vscale(chi, dp_v))
    dE_dr_s = ir.fma(dE_dchi, dchi_dr, dE_dr_phi)

    ld_r = lambda r_i: _ld_g4_v(ir, "%dm_aos", ir.iadd(dm_g, str(12 + r_i * 4), "i64"))
    sx = ir.fmul(s3l, ux)
    sy = ir.fmul(s3l, uy)
    sz = ir.fmul(s3l, uz)
    nsy = ir.fneg(sy)
    u3z = ir.fmul(f32_lit(3.0), uz)
    lb3 = ir.fmul(sx, uy)
    lb4 = ir.fmul(sy, uz)
    lb5 = ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5))
    lb6 = ir.fmul(sx, uz)
    lb7 = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))

    r0, r1, r2 = ld_r(0), ld_r(1), ld_r(2)
    s_x = ir.fmul(s_l1, hsum4(vmul(r0, pc_v)))
    s_y = ir.fmul(s_l1, hsum4(vmul(r1, pc_v)))
    s_z = ir.fmul(s_l1, hsum4(vmul(r2, pc_v)))
    g_l1 = vscale(s_l1, bst4(ux, r0, bst4(uy, r1, vscale(uz, r2))))

    r3, r4, r5, r6, r7 = ld_r(3), ld_r(4), ld_r(5), ld_r(6), ld_r(7)
    s3_v, s4_v, s5_v, s6_v, s7_v = (hsum4(vmul(rv, pc_v)) for rv in (r3, r4, r5, r6, r7))
    g_rad = bst4(lb3, r3, bst4(lb4, r4, bst4(lb5, r5, bst4(lb6, r6, bst4(lb7, r7, g_l1)))))
    dE_dr_loc = ir.fadd(dE_dr_s, hsum4(vmul(dpc_v, g_rad)))
    gx_loc = ir.fma(sy, s3_v, ir.fma(sz, s6_v, ir.fma(sx, s7_v, s_x)))
    gy_loc = ir.fma(sx, s3_v, ir.fma(sz, s4_v, ir.fma(nsy, s7_v, s_y)))
    gz_loc = ir.fma(sy, s4_v, ir.fma(u3z, s5_v, ir.fma(sx, s6_v, s_z)))

    dE_dr = ir.fadd(dE_dr_loc, ir.shfl_xor_f32(dE_dr_loc, "1"))
    gx_u = ir.fadd(gx_loc, ir.shfl_xor_f32(gx_loc, "1"))
    gy_u = ir.fadd(gy_loc, ir.shfl_xor_f32(gy_loc, "1"))
    gz_u = ir.fadd(gz_loc, ir.shfl_xor_f32(gz_loc, "1"))

    inv_r = ir.frcp(r)
    u_dot_g = ir.dot3(ux, uy, uz, gx_u, gy_u, gz_u)
    ex = ir.fma(ir.fsub(gx_u, ir.fmul(u_dot_g, ux)), inv_r, ir.fmul(dE_dr, ux))
    ey = ir.fma(ir.fsub(gy_u, ir.fmul(u_dot_g, uy)), inv_r, ir.fmul(dE_dr, uy))
    ez = ir.fma(ir.fsub(gz_u, ir.fmul(u_dot_g, uz)), inv_r, ir.fmul(dE_dr, uz))

    if skip_self_br:
        fx_v = ir.sel(is_j, ap[0], ir.fadd(ap[0], ex), "float")
        fy_v = ir.sel(is_j, ap[1], ir.fadd(ap[1], ey), "float")
        fz_v = ir.sel(is_j, ap[2], ir.fadd(ap[2], ez), "float")
        ir.emit(f"  br i1 {is_j}, label %atj, label %atje\natj:")
    else:
        is_ns = ir.icmp("ne", j, atom0)
        do_i = ir.iand(ir.icmp("eq", side, "0"), is_ns, "i1")
        do_at = ir.iand(is_j, is_ns, "i1")
        fx_v = ir.sel(do_i, ir.fadd(ap[0], ex), ap[0], "float")
        fy_v = ir.sel(do_i, ir.fadd(ap[1], ey), ap[1], "float")
        fz_v = ir.sel(do_i, ir.fadd(ap[2], ez), ap[2], "float")
        ir.emit(f"  br i1 {do_at}, label %atj, label %atje\natj:")
    j3 = ir.zext64(ir.imul(j, "3"))
    for c_i, ev in enumerate((ex, ey, ez)):
        p_f = ir.tmp("fj")
        ir.emit(f"  {p_f} = getelementptr float, ptr addrspace(1) %force, i64 {j3 if c_i == 0 else ir.iadd(j3, str(c_i), 'i64')}")
        ir.emit(f"  {ir.tmp('fa')} = atomicrmw fadd ptr addrspace(1) {p_f}, float {ir.fneg(ev)} monotonic")
    ir.emit("  br label %atje\natje:")

    ir.emit(f"  br i1 {has_n}, label %eb_cont, label %ld1\neb_cont:")
    ir.emit(f"  {k_next} = add i32 {kn_v}, 0")
    if prefetch:
        ir.emit(f"  {pk_n} = add i32 {pk_v}, 0\n  {ae_n} = bitcast {VEC4} {ae_v} to {VEC4}")
    for c, fv in enumerate((fx_v, fy_v, fz_v)):
        ir.emit(f"  {an[c]} = fadd float {fv}, {zero32}")
    ir.emit("  br label %lh\nld0:\n  br label %ldone\nld1:\n  br label %ldone\nldone:")

    fin = [ir.tmp(f"fin{c}") for c in range(3)]
    for c, fv in enumerate((fx_v, fy_v, fz_v)):
        ir.emit(f"  {fin[c]} = phi float [ {zero32}, %ld0 ], [ {fv}, %ld1 ]")
    rfx, rfy, rfz = (_shfl_sum_n(ir, fin[c], red_w) for c in range(3))
    t_end = ir.tid_x()
    at_end = ir.ctaid_x() if apb == 1 else ir.iadd(ir.imul(ir.ctaid_x(), str(apb)), ir.ilshr(t_end, sh_lpa))
    ln_w = ir.iand(t_end, str(red_w - 1))
    ir.emit(f"  br i1 {ir.iand(ir.icmp('eq', ln_w, '0'), ir.icmp('slt', at_end, '%N'), 'i1')}, label %wi, label %done\nwi:")
    i3 = ir.zext64(ir.imul(at_end, "3"))
    for c_i, rv in enumerate((rfx, rfy, rfz)):
        p_f = ir.tmp("fi")
        ir.emit(f"  {p_f} = getelementptr float, ptr addrspace(1) %force, i64 {i3 if c_i == 0 else ir.iadd(i3, str(c_i), 'i64')}")
        ir.emit(f"  {ir.tmp('fa')} = atomicrmw fadd ptr addrspace(1) {p_f}, float {rv} monotonic")
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), block_threads, 0


def emit_p2s_v16_trim_ext_ir(
    fn_name: str,
    e_split: int = 32,
    skip_self_br: bool = True,
    row_i32: bool = True,
    block_threads: int = 192,
    prefetch: bool = True,
) -> Tuple[str, int, int]:
    """Extended `p2s_v16_trim` (`A01-S tr192_e32_pfT`, `apb=6, G=96`)."""
    assert e_split in (16, 32, 64) and block_threads % e_split == 0 and block_threads >= 64
    apb = block_threads // e_split
    sh = {16: "4", 32: "5", 64: "6"}[e_split]
    red_w = min(e_split, 32)
    dm_off = 256
    smem_bytes = (dm_off + apb * 44) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl(f"declare {VEC4} @llvm.musa.fma.f.bst4.src12(float, {VEC4}, {VEC4}) #1")
    args = [
        "ptr addrspace(1) readonly %ltype", "ptr addrspace(1) readonly %act_aos",
        "ptr addrspace(1) readonly %act_edge", "ptr addrspace(1) readonly %act_cnt",
        "ptr addrspace(1) readonly %sp_t4", "ptr addrspace(1) readonly %pf_t4",
        "ptr addrspace(1) readonly %dm_aos", "ptr addrspace(1) %force",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero32 = f32_lit(0.0)
    s3l = f32_lit(S3)

    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    pf_b = ir.ishl(tid, "2")
    ir.emit(f"  br i1 {ir.icmp('ult', pf_b, pf_len)}, label %pf.copy, label %pf_e\npf.copy:")
    p_src, p_val, p_dst = ir.tmp("pfs"), ir.tmp("pfv"), ir.tmp("pfd")
    ir.emit(f"  {p_src} = getelementptr float, ptr addrspace(1) %pf_t4, i64 {ir.zext64(pf_b)}")
    ir.emit(f"  {p_val} = load {VEC4}, ptr addrspace(1) {p_src}, align 16")
    ir.emit(f"  {p_dst} = getelementptr float, ptr addrspace(3) @global_smem, i32 {pf_b}")
    ir.emit(f"  store {VEC4} {p_val}, ptr addrspace(3) {p_dst}, align 16\n  br label %pf_e\npf_e:")

    la = "0" if apb == 1 else ir.ilshr(tid, sh)
    lane = tid if apb == 1 else ir.iand(tid, str(e_split - 1))
    atom0 = bid if apb == 1 else ir.iadd(ir.imul(bid, str(apb)), la)
    ok0 = ir.icmp("slt", atom0, "%N")
    sa32 = ir.sel(ok0, atom0, "0", "i32")
    dmi_base = str(dm_off) if apb == 1 else ir.iadd(str(dm_off), ir.imul(la, "44"))
    if row_i32:
        a_dm32 = ir.imul(sa32, "48")
        _dm_off = lambda l4_v: ir.zext64(ir.iadd(a_dm32, l4_v))
    else:
        sa64 = ir.sext64(sa32)
        a_dm_g = ir.imul(sa64, "48", "i64")
        _dm_off = lambda l4_v: ir.iadd(a_dm_g, ir.zext64(l4_v), "i64")
    ir.emit(f"  br i1 {ok0}, label %dmi_go, label %dmi_e\ndmi_go:")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '11')}, label %dmi_g1, label %dmi_e\ndmi_g1:")
    l4 = ir.ishl(lane, "2")
    _st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", _dm_off(l4)))
    ir.emit("  br label %dmi_e\ndmi_e:")
    ir.syncthreads()

    if row_i32:
        ti = ir.ld_g("%ltype", ir.zext64(sa32), "i32", 4)
        cnt = ir.sel(ok0, ir.ld_g("%act_cnt", ir.zext64(sa32), "i32", 4), "0", "i32")
        rb32 = ir.imul(sa32, "%CAP")
    else:
        ti = ir.ld_g("%ltype", sa64, "i32", 4)
        cnt = ir.sel(ok0, ir.ld_g("%act_cnt", sa64, "i32", 4), "0", "i32")
        row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64")

    def bst4(sc_f, v_a, v_c):
        rv = ir.tmp("b4")
        ir.emit(f"  {rv} = call {VEC4} @llvm.musa.fma.f.bst4.src12(float {sc_f}, {VEC4} {v_a}, {VEC4} {v_c})")
        return rv

    def vscale(sc_f, v_a):
        s0, sv, rv = ir.tmp("sp0"), ir.tmp("spv"), ir.tmp("vsc")
        ir.emit(f"  {s0} = insertelement {VEC4} undef, float {sc_f}, i32 0")
        ir.emit(f"  {sv} = shufflevector {VEC4} {s0}, {VEC4} undef, <4 x i32> zeroinitializer")
        ir.emit(f"  {rv} = fmul {VEC4} {sv}, {v_a}")
        return rv

    def vmul(a, b):
        rv = ir.tmp("vm")
        ir.emit(f"  {rv} = fmul {VEC4} {a}, {b}")
        return rv

    def vadd(a, b):
        rv = ir.tmp("va")
        ir.emit(f"  {rv} = fadd {VEC4} {a}, {b}")
        return rv

    def vneg(a):
        rv = ir.tmp("vn")
        ir.emit(f"  {rv} = fneg {VEC4} {a}")
        return rv

    def hsum4(v):
        e = _extract4_v7(ir, v)
        return ir.fadd(ir.fadd(e[0], e[1]), ir.fadd(e[2], e[3]))

    if prefetch:
        ir.emit(f"  br i1 {ir.icmp('slt', lane, cnt)}, label %pro, label %ld0\npro:")
        if row_i32:
            e0_32 = ir.iadd(rb32, lane)
            pk0 = ir.ld_g("%act_aos", ir.zext64(e0_32), "i32", 4)
            ae0 = _ld_g4_v(ir, "%act_edge", ir.zext64(ir.ishl(e0_32, "2")))
        else:
            e0_idx = ir.iadd(row_base, ir.sext64(lane), "i64")
            pk0 = ir.ld_g("%act_aos", e0_idx, "i32", 4)
            ae0 = _ld_g4_v(ir, "%act_edge", ir.ishl(e0_idx, "2", "i64"))
        ir.emit("  br label %lh\nlh:")
        k_phi, k_next = ir.tmp("k"), ir.tmp("kn")
        pk_p, pk_n = ir.tmp("pkp"), ir.tmp("pkn")
        ae_p, ae_n = ir.tmp("aep"), ir.tmp("aen")
        ir.emit(f"  {k_phi} = phi i32 [ {lane}, %pro ], [ {k_next}, %eb_cont ]")
        ir.emit(f"  {pk_p} = phi i32 [ {pk0}, %pro ], [ {pk_n}, %eb_cont ]")
        ir.emit(f"  {ae_p} = phi {VEC4} [ {ae0}, %pro ], [ {ae_n}, %eb_cont ]")
    else:
        ir.emit(f"  br i1 {ir.icmp('slt', lane, cnt)}, label %pro, label %ld0\npro:\n  br label %lh\nlh:")
        k_phi, k_next = ir.tmp("k"), ir.tmp("kn")
        ir.emit(f"  {k_phi} = phi i32 [ {lane}, %pro ], [ {k_next}, %eb_cont ]")

    ap = [ir.tmp(f"f{c}") for c in range(3)]
    an = [ir.tmp(f"fn{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {ap[c]} = phi float [ {zero32}, %pro ], [ {an[c]}, %eb_cont ]")

    if not prefetch:
        if row_i32:
            e_32 = ir.iadd(rb32, k_phi)
            pk_p = ir.ld_g("%act_aos", ir.zext64(e_32), "i32", 4)
            ae_p = _ld_g4_v(ir, "%act_edge", ir.zext64(ir.ishl(e_32, "2")))
        else:
            e_idx = ir.iadd(row_base, ir.sext64(k_phi), "i64")
            pk_p = ir.ld_g("%act_aos", e_idx, "i32", 4)
            ae_p = _ld_g4_v(ir, "%act_edge", ir.ishl(e_idx, "2", "i64"))

    ux, uy, uz, r = _extract4_v7(ir, ae_p)
    j = ir.iand(pk_p, "8388607")
    tj = ir.ilshr(pk_p, "23")
    jb_g = ir.zext64(ir.imul(j, "48"))
    s_env = ir.fmul(r, f32_lit(INV_RC))
    u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env)
    u3 = ir.fmul(u2, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    s2e = ir.fmul(s_env, s_env)
    dchi_dr = ir.fmul(ir.fmul(f32_lit(DCHI_COEF), ir.fmul(s2e, s2e)), u3)
    rf = ir.fmul(r, "%inv_h")
    kb = ir.fptosi32(rf)
    nb1 = ir.isub("%N_BINS", "1")
    k_bin = ir.sel(ir.icmp("slt", kb, nb1), kb, nb1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    tiK = ir.imul(ti, "%K")
    pb_ij = ir.imul(ir.iadd(tiK, tj), "16")
    pb_ji = ir.imul(ir.iadd(ir.imul(tj, "%K"), ti), "16")
    sb_base = ir.zext64(ir.ishl(k_bin, "5"))

    jd0, jdp, _, _ = ir.ld_g4("%dm_aos", jb_g)
    dE_dchi = ir.fma(
        ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ir.fadd(ir.ld_s(ir.iadd(dmi_base, "1")), jdp),
        ir.fmul(ir.fmul(f32_lit(2.0), chi), ir.fadd(ir.ld_s(dmi_base), jd0)),
    )
    t15 = ir.fmul(f32_lit(1.5), t)
    t2ih = ir.fmul(ir.fmul(f32_lit(2.0), "%inv_h"), t)
    d1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "20", "i64"))
    d2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "24", "i64"))
    d3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "28", "i64"))
    dgt1 = bst4(t2ih, bst4(t15, d3v, d2v), vscale("%inv_h", d1v))
    sci1 = _ld_s4_v(ir, ir.iadd(pb_ij, "8"))
    shi1 = _ld_s4_v(ir, ir.iadd(pb_ij, "12"))
    scj1 = _ld_s4_v(ir, ir.iadd(pb_ji, "8"))
    shj1 = _ld_s4_v(ir, ir.iadd(pb_ji, "12"))
    is0_47 = _ld_s4_v(ir, ir.iadd(dmi_base, "8"))
    js0_47 = _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "8", "i64"))
    dE_dr_phi = hsum4(vmul(dgt1, vadd(vmul(is0_47, sci1), vmul(js0_47, scj1))))
    dE_dchi = ir.fadd(dE_dchi, hsum4(vadd(vmul(is0_47, shi1), vmul(js0_47, shj1))))

    c0v = _ld_g4_v(ir, "%sp_t4", sb_base)
    c1v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "4", "i64"))
    c2v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "8", "i64"))
    c3v = _ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "12", "i64"))
    gt0 = bst4(t, bst4(t, bst4(t, c3v, c2v), c1v), c0v)
    dgt0 = bst4(t2ih, bst4(t15, c3v, c2v), vscale("%inv_h", c1v))
    sci0 = _ld_s4_v(ir, pb_ij)
    shi0 = _ld_s4_v(ir, ir.iadd(pb_ij, "4"))
    scj0 = _ld_s4_v(ir, pb_ji)
    shj0 = _ld_s4_v(ir, ir.iadd(pb_ji, "4"))
    pi_v = bst4(chi, shi0, vmul(gt0, sci0))
    dpi_v = bst4(dchi_dr, shi0, vmul(dgt0, sci0))
    pj_v = bst4(chi, shj0, vmul(gt0, scj0))
    dpj_v = bst4(dchi_dr, shj0, vmul(dgt0, scj0))
    is0_03 = _ld_s4_v(ir, ir.iadd(dmi_base, "4"))
    js0_03 = _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "4", "i64"))
    dE_dr_phi = ir.fadd(dE_dr_phi, hsum4(vadd(vmul(is0_03, dpi_v), vmul(js0_03, dpj_v))))
    pic_v = vscale(chi, pi_v)
    dpic_v = bst4(dchi_dr, pi_v, vscale(chi, dpi_v))
    pjc_v = vscale(chi, pj_v)
    dpjc_v = bst4(dchi_dr, pj_v, vscale(chi, dpj_v))
    dE_dr = ir.fma(dE_dchi, dchi_dr, dE_dr_phi)

    kn_v = ir.iadd(k_phi, str(e_split))
    has_n = ir.icmp("slt", kn_v, cnt)
    if prefetch:
        ksafe = ir.sel(has_n, kn_v, k_phi, "i32")
        if row_i32:
            e_n32 = ir.iadd(rb32, ksafe)
            pk_v = ir.ld_g("%act_aos", ir.zext64(e_n32), "i32", 4)
            ae_v = _ld_g4_v(ir, "%act_edge", ir.zext64(ir.ishl(e_n32, "2")))
        else:
            e_n = ir.iadd(row_base, ir.sext64(ksafe), "i64")
            pk_v = ir.ld_g("%act_aos", e_n, "i32", 4)
            ae_v = _ld_g4_v(ir, "%act_edge", ir.ishl(e_n, "2", "i64"))

    def contract_8rows(load_row_fn, l1_neg: bool):
        sx = ir.fmul(s3l, ux)
        sy = ir.fmul(s3l, uy)
        sz = ir.fmul(s3l, uz)
        nsy = ir.fneg(sy)
        u3z = ir.fmul(f32_lit(3.0), uz)
        lb3 = ir.fmul(sx, uy)
        lb4 = ir.fmul(sy, uz)
        lb5 = ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5))
        lb6 = ir.fmul(sx, uz)
        lb7 = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))
        r0, r1, r2 = load_row_fn(0), load_row_fn(1), load_row_fn(2)
        if l1_neg:
            gx, gy, gz = vneg(r0), vneg(r1), vneg(r2)
            ar = bst4(ir.fneg(uz), r2, bst4(ir.fneg(uy), r1, vscale(ir.fneg(ux), r0)))
        else:
            gx, gy, gz = r0, r1, r2
            ar = bst4(uz, r2, bst4(uy, r1, vscale(ux, r0)))
        r3 = load_row_fn(3)
        ar = bst4(lb3, r3, ar)
        gx = bst4(sy, r3, gx)
        gy = bst4(sx, r3, gy)
        r4 = load_row_fn(4)
        ar = bst4(lb4, r4, ar)
        gy = bst4(sz, r4, gy)
        gz = bst4(sy, r4, gz)
        r5 = load_row_fn(5)
        ar = bst4(lb5, r5, ar)
        gz = bst4(u3z, r5, gz)
        r6 = load_row_fn(6)
        ar = bst4(lb6, r6, ar)
        gx = bst4(sz, r6, gx)
        gz = bst4(sx, r6, gz)
        r7 = load_row_fn(7)
        ar = bst4(lb7, r7, ar)
        gx = bst4(sx, r7, gx)
        gy = bst4(nsy, r7, gy)
        return ar, gx, gy, gz

    ar_i, gxi_v, gyi_v, gzi_v = contract_8rows(lambda r_i: _ld_s4_v(ir, ir.iadd(dmi_base, str(12 + r_i * 4))), False)
    ar_j, gxj_v, gyj_v, gzj_v = contract_8rows(lambda r_i: _ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, str(12 + r_i * 4), "i64")), True)
    dE_dr = ir.fadd(dE_dr, hsum4(vadd(vmul(ar_i, dpic_v), vmul(ar_j, dpjc_v))))
    g_ux = hsum4(vadd(vmul(gxi_v, pic_v), vmul(gxj_v, pjc_v)))
    g_uy = hsum4(vadd(vmul(gyi_v, pic_v), vmul(gyj_v, pjc_v)))
    g_uz = hsum4(vadd(vmul(gzi_v, pic_v), vmul(gzj_v, pjc_v)))

    inv_r = ir.frcp(r)
    scale_u = ir.fma(ir.fneg(ir.dot3(g_ux, g_uy, g_uz, ux, uy, uz)), inv_r, dE_dr)
    ex = ir.fma(scale_u, ux, ir.fmul(g_ux, inv_r))
    ey = ir.fma(scale_u, uy, ir.fmul(g_uy, inv_r))
    ez = ir.fma(scale_u, uz, ir.fmul(g_uz, inv_r))
    upd = [ir.fadd(ap[0], ex), ir.fadd(ap[1], ey), ir.fadd(ap[2], ez)]

    j3 = ir.zext64(ir.imul(j, "3"))
    if skip_self_br:
        for sub_c, ev in enumerate((ex, ey, ez)):
            pj_ptr = ir.tmp("pj")
            idx_j = j3 if sub_c == 0 else ir.iadd(j3, str(sub_c), "i64")
            ir.emit(f"  {pj_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_j}")
            ir.emit(f"  %oa_{sub_c} = atomicrmw fadd ptr addrspace(1) {pj_ptr}, float {ir.fneg(ev)} monotonic, align 4")
    else:
        at_chk = ir.ctaid_x() if apb == 1 else ir.iadd(ir.imul(ir.ctaid_x(), str(apb)), ir.ilshr(ir.tid_x(), sh))
        ir.emit(f"  br i1 {ir.icmp('ne', j, at_chk)}, label %atj, label %ate\natj:")
        for sub_c, ev in enumerate((ex, ey, ez)):
            pj_ptr = ir.tmp("pj")
            idx_j = j3 if sub_c == 0 else ir.iadd(j3, str(sub_c), "i64")
            ir.emit(f"  {pj_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_j}")
            ir.emit(f"  %oa_{sub_c} = atomicrmw fadd ptr addrspace(1) {pj_ptr}, float {ir.fneg(ev)} monotonic, align 4")
        ir.emit("  br label %ate\nate:")

    ir.emit(f"  br i1 {has_n}, label %eb_cont, label %ld_pre\neb_cont:")
    ir.emit(f"  {k_next} = add i32 {kn_v}, 0")
    if prefetch:
        ir.emit(f"  {pk_n} = add i32 {pk_v}, 0\n  {ae_n} = fadd {VEC4} {ae_v}, zeroinitializer")
    for c in range(3):
        ir.emit(f"  {an[c]} = fadd float {upd[c]}, {zero32}")
    ir.emit("  br label %lh\nld_pre:\n  br label %ld\nld0:\n  br label %ld\nld:")
    af = [ir.tmp(f"ff{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {af[c]} = phi float [ {zero32}, %ld0 ], [ {upd[c]}, %ld_pre ]")
    s_red = [_shfl_sum_n(ir, af[c], red_w) for c in range(3)]
    t_e, b_e = ir.tid_x(), ir.ctaid_x()
    at_e = b_e if apb == 1 else ir.iadd(ir.imul(b_e, str(apb)), ir.ilshr(t_e, sh))
    ln_w = ir.iand(t_e, str(red_w - 1))
    ir.emit(f"  br i1 {ir.iand(ir.icmp('slt', at_e, '%N'), ir.icmp('eq', ln_w, '0'), 'i1')}, label %sti, label %dn\nsti:")
    fb = ir.zext64(ir.imul(at_e, "3"))
    for c in range(3):
        pi_ptr = ir.tmp("pi")
        idx_i = fb if c == 0 else ir.iadd(fb, str(c), "i64")
        ir.emit(f"  {pi_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_i}")
        ir.emit(f"  %oi_{c} = atomicrmw fadd ptr addrspace(1) {pi_ptr}, float {s_red[c]} monotonic, align 4")
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


# ==============================================================================
# PART 7: Zero-Stall Bit-Exact FP64 Integrators (`integ_1p_v19` & `integ_coop_fast_v19`)
# ==============================================================================
def _estrin_exp64_deg4(ir: MtgpuIR, x: str) -> str:
    """Exact FP64 Estrin degree-4 polynomial for exp(x) (lower serial FMA latency, zero fast-math)."""
    sq = ir.dmul(x, x)
    hi = ir.dfma(f64_lit(1.0 / 24.0), x, f64_lit(1.0 / 6.0))
    lo = ir.dfma(f64_lit(0.5), x, f64_lit(1.0))
    return ir.dfma(ir.dfma(hi, sq, lo), x, f64_lit(1.0))


def emit_integ_1p_v19_ir(
    fn_name: str,
    block_n: int = 256,
    do_skin_check: bool = False,
    clear_reb_pb: bool = True,
    defer_pos_fz: bool = False,
    idle_tail: bool = True,
    early_helper_tid: Optional[int] = None,
) -> Tuple[str, int, int]:
    """23-arg ABI drop-in replacement for `integ_1p_early_prepos` (100% bit-exact FP64, 0B spill!)."""
    assert block_n % 32 == 0 and 64 <= block_n <= 1024
    if early_helper_tid is not None:
        assert 0 < early_helper_tid < block_n
    n_w = block_n // 32
    OFF_SSTEP = 32
    OFF_TAIL = 33
    OFF_NHS = 43
    OFF_CTR = 57
    OFF_REB_I32 = 120
    OFF_EARLY = 64
    smem_bytes = (68 if early_helper_tid is not None else 64) * 8
    exp64_fn = _estrin_exp64_deg4 if early_helper_tid is not None else _horner_exp64_deg4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) %pos", "ptr addrspace(1) writeonly %px64",
            "ptr addrspace(1) writeonly %py64", "ptr addrspace(1) writeonly %pz64",
            "ptr addrspace(1) writeonly %pos_f4", "ptr addrspace(1) readonly %center",
            "ptr addrspace(1) %vel", "ptr addrspace(1) %force",
            "ptr addrspace(1) readonly %inv_mass", "ptr addrspace(1) readonly %mass",
            "ptr addrspace(1) readonly %ltype", "ptr addrspace(1) readonly %pos_ref",
            "ptr addrspace(1) %nh", "ptr addrspace(1) %rebuild",
            "double %ndof", "double %t_target", "double %tdamp", "double %dt",
            "double %half_skin_sq", "double %mvv2e_over_kb", "i32 %w0_end", "i32 %w1_end", "i32 %N",
        ],
        maxntidx=block_n,
    )
    tid = ir.tid_x()
    wid = ir.ilshr(tid, "5")
    lane = ir.iand(tid, "31")
    zero64 = f64_lit(0.0)
    one64 = f64_lit(1.0)
    z0f = f32_lit(0.0)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '14')}, label %pl_nh, label %pl_c\npl_nh:")
    ir.st_s(ir.iadd(str(OFF_NHS), tid), ir.ld_g("%nh", ir.zext64(tid), "double", 8), "double", 8)
    ir.emit("  br label %pl_e\npl_c:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '17')}, label %pl_ctr, label %pl_r\npl_ctr:")
    c_idx = ir.isub(tid, "14")
    ir.st_s(ir.iadd(str(OFF_CTR), c_idx), ir.ld_g("%center", ir.zext64(c_idx), "double", 8), "double", 8)
    ir.emit("  br label %pl_e\npl_r:")
    if clear_reb_pb:
        ir.emit(f"  br i1 {ir.icmp('eq', tid, '17')}, label %pl_rb, label %pl_e\npl_rb:")
        ir.st_s(str(OFF_REB_I32), ir.ld_g("%rebuild", "0", "i32", 4), "i32", 4)
        ir.emit("  br label %pl_e")
    else:
        ir.emit("  br label %pl_e")
    ir.emit("pl_e:")

    if early_helper_tid is not None:
        ir.emit(f"  br i1 {ir.icmp('eq', tid, str(early_helper_tid))}, label %early_nh, label %early_nh_e\nearly_nh:")
        e_inv_td2, e_x1p, e_x2p, e_x3p = [ir.ld_g("%nh", str(idx), "double", 8) for idx in (11, 1, 2, 3)]
        e_dt4 = ir.dmul(f64_lit(0.25), "%dt")
        e_ndt4 = ir.dneg(e_dt4)
        e_x3a = ir.dfma(e_dt4, ir.dsub(ir.dmul(e_x2p, e_x2p), e_inv_td2), e_x3p)
        e_e3 = exp64_fn(ir, ir.dmul(e_ndt4, e_x3a))
        e_x2a = ir.dmul(ir.dfma(e_dt4, ir.dsub(ir.dmul("%ndof", ir.dmul(e_x1p, e_x1p)), e_inv_td2), ir.dmul(e_x2p, e_e3)), e_e3)
        e_e2 = exp64_fn(ir, ir.dmul(e_ndt4, e_x2a))
        for off_e, val_e in enumerate((e_x3a, e_e3, e_x2a, e_e2)):
            ir.st_s(str(OFF_EARLY + off_e), val_e, "double", 8)
        ir.emit("  br label %early_nh_e\nearly_nh_e:")

    ok = ir.icmp("slt", tid, "%N")
    a64 = ir.zext64(tid)
    a3 = ir.imul(a64, "3", "i64")
    a3_1 = ir.iadd(a3, "1", "i64")
    a3_2 = ir.iadd(a3, "2", "i64")
    ir.emit(f"  br i1 {ok}, label %p1_w, label %p1_o\np1_w:")
    lt_v = ir.ld_g("%ltype", a64, "i32", 4)
    lt64 = ir.sext64(lt_v)
    hm_v = ir.ld_g("%inv_mass", lt64, "double", 8)
    m_v = ir.ld_g("%mass", lt64, "double", 8)
    fx_v = ir.fpext(ir.ld_g("%force", a3))
    fy_v = ir.fpext(ir.ld_g("%force", a3_1))
    fz_v = ir.fpext(ir.ld_g("%force", a3_2))
    if not defer_pos_fz:
        ir.st_g("%force", a3, z0f)
        ir.st_g("%force", a3_1, z0f)
        ir.st_g("%force", a3_2, z0f)
        px_e = ir.ld_g("%pos", a3, "double", 8)
        py_e = ir.ld_g("%pos", a3_1, "double", 8)
        pz_e = ir.ld_g("%pos", a3_2, "double", 8)
    hfx = ir.dmul(hm_v, fx_v)
    hfy = ir.dmul(hm_v, fy_v)
    hfz = ir.dmul(hm_v, fz_v)
    vx_v = ir.dadd(ir.ld_g("%vel", a3, "double", 8), hfx)
    vy_v = ir.dadd(ir.ld_g("%vel", a3_1, "double", 8), hfy)
    vz_v = ir.dadd(ir.ld_g("%vel", a3_2, "double", 8), hfz)
    mv_k = ir.dmul(m_v, ir.dfma(vz_v, vz_v, ir.dfma(vy_v, vy_v, ir.dmul(vx_v, vx_v))))
    ir.emit("  br label %p1_m\np1_o:\n  br label %p1_m\np1_m:")
    p_lt, p_vx, p_vy, p_vz, p_hfx, p_hfy, p_hfz, p_mv = [ir.tmp(s) for s in ("plt", "pvx", "pvy", "pvz", "phx", "phy", "phz", "pmv")]
    ir.emit(f"  {p_lt} = phi i32 [ {lt_v}, %p1_w ], [ 0, %p1_o ]")
    ir.emit(f"  {p_vx} = phi double [ {vx_v}, %p1_w ], [ {zero64}, %p1_o ]")
    ir.emit(f"  {p_vy} = phi double [ {vy_v}, %p1_w ], [ {zero64}, %p1_o ]")
    ir.emit(f"  {p_vz} = phi double [ {vz_v}, %p1_w ], [ {zero64}, %p1_o ]")
    ir.emit(f"  {p_hfx} = phi double [ {hfx}, %p1_w ], [ {zero64}, %p1_o ]")
    ir.emit(f"  {p_hfy} = phi double [ {hfy}, %p1_w ], [ {zero64}, %p1_o ]")
    ir.emit(f"  {p_hfz} = phi double [ {hfz}, %p1_w ], [ {zero64}, %p1_o ]")
    ir.emit(f"  {p_mv} = phi double [ {mv_k}, %p1_w ], [ {zero64}, %p1_o ]")
    if not defer_pos_fz:
        ppx0, ppy0, ppz0 = ir.tmp("ppx"), ir.tmp("ppy"), ir.tmp("ppz")
        ir.emit(f"  {ppx0} = phi double [ {px_e}, %p1_w ], [ {zero64}, %p1_o ]")
        ir.emit(f"  {ppy0} = phi double [ {py_e}, %p1_w ], [ {zero64}, %p1_o ]")
        ir.emit(f"  {ppz0} = phi double [ {pz_e}, %p1_w ], [ {zero64}, %p1_o ]")

    wsum = p_mv
    for m in (16, 8, 4, 2, 1):
        wsum = ir.dadd(wsum, _shfl_xor_f64(ir, wsum, m))
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %st_ws, label %ws_sy\nst_ws:")
    ir.st_s(wid, wsum, "double", 8)
    ir.emit("  br label %ws_sy\nws_sy:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %w0_red, label %bg_hi\nw0_red:")
    if n_w == 32:
        wv = ir.ld_s(tid, "double", 8)
    else:
        lt_nw = ir.icmp("ult", tid, str(n_w))
        wv = ir.sel(lt_nw, ir.ld_s(ir.sel(lt_nw, tid, "0", "i32"), "double", 8), zero64, "double")
    p2 = 1
    while p2 < n_w:
        p2 *= 2
    m = p2 // 2
    while m >= 1:
        wv = ir.dadd(wv, _shfl_xor_f64(ir, wv, m))
        m //= 2
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %nh_t0, label %bg_w0\nnh_t0:")
    inv_td2 = ir.ld_s(str(OFF_NHS + 11), "double", 8)
    inv_tt = ir.ld_s(str(OFF_NHS + 12), "double", 8)
    mk_ndof = ir.ld_s(str(OFF_NHS + 13), "double", 8)
    xi1_0 = ir.ld_s(str(OFF_NHS + 1), "double", 8)
    xi2_0 = ir.ld_s(str(OFF_NHS + 2), "double", 8)
    xi3_0 = ir.ld_s(str(OFF_NHS + 3), "double", 8)
    temp0 = ir.dmul(wv, mk_ndof)
    dt2 = ir.dmul(f64_lit(0.5), "%dt")
    dt4 = ir.dmul(f64_lit(0.25), "%dt")
    ndt2 = ir.dneg(dt2)
    ndt4 = ir.dneg(dt4)

    def nh_step(x1p, x2p, x3p, tp):
        if early_helper_tid is not None:
            x3a, e3, x2a, e2 = [ir.ld_s(str(OFF_EARLY + off_e), "double", 8) for off_e in range(4)]
        else:
            x3a = ir.dfma(dt4, ir.dsub(ir.dmul(x2p, x2p), inv_td2), x3p)
            e3 = exp64_fn(ir, ir.dmul(ndt4, x3a))
            x2a = ir.dmul(ir.dfma(dt4, ir.dsub(ir.dmul("%ndof", ir.dmul(x1p, x1p)), inv_td2), ir.dmul(x2p, e3)), e3)
            e2 = exp64_fn(ir, ir.dmul(ndt4, x2a))
        x1a = ir.dmul(ir.dfma(dt4, ir.dmul(ir.dsub(ir.dmul(tp, inv_tt), one64), inv_td2), ir.dmul(x1p, e2)), e2)
        sc = exp64_fn(ir, ir.dmul(ndt2, x1a))
        to = ir.dmul(tp, ir.dmul(sc, sc))
        x1o = ir.dmul(ir.dfma(dt4, ir.dmul(ir.dsub(ir.dmul(to, inv_tt), one64), inv_td2), ir.dmul(x1a, e2)), e2)
        x2o = ir.dmul(ir.dfma(dt4, ir.dsub(ir.dmul("%ndof", ir.dmul(x1o, x1o)), inv_td2), ir.dmul(x2a, e3)), e3)
        x3o = ir.dfma(dt4, ir.dsub(ir.dmul(x2o, x2o), inv_td2), x3a)
        return x1o, x2o, x3o, to, sc

    x1_1, x2_1, x3_1, t_mid, sc1 = nh_step(xi1_0, xi2_0, xi3_0, temp0)
    x3a2 = ir.dfma(dt4, ir.dsub(ir.dmul(x2_1, x2_1), inv_td2), x3_1)
    e3_2 = exp64_fn(ir, ir.dmul(ndt4, x3a2))
    x2a2 = ir.dmul(ir.dfma(dt4, ir.dsub(ir.dmul("%ndof", ir.dmul(x1_1, x1_1)), inv_td2), ir.dmul(x2_1, e3_2)), e3_2)
    e2_2 = exp64_fn(ir, ir.dmul(ndt4, x2a2))
    x1a2 = ir.dmul(ir.dfma(dt4, ir.dmul(ir.dsub(ir.dmul(t_mid, inv_tt), one64), inv_td2), ir.dmul(x1_1, e2_2)), e2_2)
    sc2 = exp64_fn(ir, ir.dmul(ndt2, x1a2))
    s_step = ir.dmul(sc1, sc2)
    ir.st_s(str(OFF_SSTEP), s_step, "double", 8)
    for off_i, v in enumerate((x1a2, e2_2, x2a2, e3_2, x3a2, t_mid, sc1, sc2, inv_td2, inv_tt)):
        ir.st_s(str(OFF_TAIL + off_i), v, "double", 8)
    ir.emit("  br label %nh_sync")

    if defer_pos_fz:
        ir.emit("bg_hi:\n  br label %bg_chk\nbg_w0:\n  br label %bg_chk\nbg_chk:")
        ir.emit(f"  br i1 {ok}, label %bg_do, label %nh_sync\nbg_do:")
        ir.st_g("%force", a3, z0f)
        ir.st_g("%force", a3_1, z0f)
        ir.st_g("%force", a3_2, z0f)
        px_b = ir.ld_g("%pos", a3, "double", 8)
        py_b = ir.ld_g("%pos", a3_1, "double", 8)
        pz_b = ir.ld_g("%pos", a3_2, "double", 8)
        ir.emit("  br label %nh_sync\nnh_sync:")
        ppx, ppy, ppz = ir.tmp("pxm"), ir.tmp("pym"), ir.tmp("pzm")
        ir.emit(f"  {ppx} = phi double [ {px_b}, %bg_do ], [ {zero64}, %nh_t0 ], [ {zero64}, %bg_chk ]")
        ir.emit(f"  {ppy} = phi double [ {py_b}, %bg_do ], [ {zero64}, %nh_t0 ], [ {zero64}, %bg_chk ]")
        ir.emit(f"  {ppz} = phi double [ {pz_b}, %bg_do ], [ {zero64}, %nh_t0 ], [ {zero64}, %bg_chk ]")
    else:
        ir.emit("bg_hi:\n  br label %nh_sync\nbg_w0:\n  br label %nh_sync\nnh_sync:")
        ppx, ppy, ppz = ppx0, ppy0, ppz0

    ir.syncthreads()

    vscale = ir.ld_s(str(OFF_SSTEP), "double", 8)
    cx = ir.ld_s(str(OFF_CTR), "double", 8)
    cy = ir.ld_s(str(OFF_CTR + 1), "double", 8)
    cz = ir.ld_s(str(OFF_CTR + 2), "double", 8)
    ir.emit(f"  br i1 {ok}, label %p3_w, label %p3_e\np3_w:")
    if defer_pos_fz:
        ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %t0_pf, label %t0_pfe\nt0_pf:")
        ir.st_g("%force", a3, z0f)
        ir.st_g("%force", a3_1, z0f)
        ir.st_g("%force", a3_2, z0f)
        px0_t = ir.ld_g("%pos", a3, "double", 8)
        py0_t = ir.ld_g("%pos", a3_1, "double", 8)
        pz0_t = ir.ld_g("%pos", a3_2, "double", 8)
        ir.emit("  br label %t0_pfe\nt0_pfe:")
        px_u, py_u, pz_u = ir.tmp("pxu"), ir.tmp("pyu"), ir.tmp("pzu")
        ir.emit(f"  {px_u} = phi double [ {px0_t}, %t0_pf ], [ {ppx}, %p3_w ]")
        ir.emit(f"  {py_u} = phi double [ {py0_t}, %t0_pf ], [ {ppy}, %p3_w ]")
        ir.emit(f"  {pz_u} = phi double [ {pz0_t}, %t0_pf ], [ {ppz}, %p3_w ]")
    else:
        px_u, py_u, pz_u = ppx, ppy, ppz

    vx3 = ir.dfma(p_vx, vscale, p_hfx)
    vy3 = ir.dfma(p_vy, vscale, p_hfy)
    vz3 = ir.dfma(p_vz, vscale, p_hfz)
    x3 = ir.dfma("%dt", vx3, px_u)
    y3 = ir.dfma("%dt", vy3, py_u)
    z3 = ir.dfma("%dt", vz3, pz_u)
    ir.st_g("%vel", a3, vx3, "double", 8)
    ir.st_g("%vel", a3_1, vy3, "double", 8)
    ir.st_g("%vel", a3_2, vz3, "double", 8)
    ir.st_g("%pos", a3, x3, "double", 8)
    ir.st_g("%pos", a3_1, y3, "double", 8)
    ir.st_g("%pos", a3_2, z3, "double", 8)
    ir.st_g4(
        "%pos_f4", ir.ishl(a64, "2", "i64"),
        ir.fptrunc(ir.dsub(x3, cx)), ir.fptrunc(ir.dsub(y3, cy)), ir.fptrunc(ir.dsub(z3, cz)),
        ir.bitcast(p_lt, "i32", "float"),
    )
    if do_skin_check:
        rx = ir.dsub(x3, ir.ld_g("%pos_ref", a3, "double", 8))
        ry = ir.dsub(y3, ir.ld_g("%pos_ref", a3_1, "double", 8))
        rz = ir.dsub(z3, ir.ld_g("%pos_ref", a3_2, "double", 8))
        d2 = ir.dfma(rz, rz, ir.dfma(ry, ry, ir.dmul(rx, rx)))
        ir.emit(f"  br i1 {ir.fcmp('ogt', d2, '%half_skin_sq', 'double')}, label %p3_r, label %p3_e\np3_r:")
        if early_helper_tid is not None:
            ir.emit(f"  {ir.tmp('rhit')} = atomicrmw or ptr addrspace(1) %rebuild, i32 1 monotonic, align 4")
        else:
            ir.st_g("%rebuild", "0", "1", "i32", 4)
    ir.emit("  br label %p3_e\np3_e:")

    tail_tid = str(block_n - 1) if idle_tail else "0"
    ir.emit(f"  br i1 {ir.icmp('eq', tid, tail_tid)}, label %nh_tail, label %nh_tail_e\nnh_tail:")
    s_step_t = ir.ld_s(str(OFF_SSTEP), "double", 8)
    x1a2_t, e2_2_t, x2a2_t, e3_2_t, x3a2_t, t_mid_t, sc1_t, sc2_t, inv_td2_t, inv_tt_t = [
        ir.ld_s(str(OFF_TAIL + i), "double", 8) for i in range(10)
    ]
    step_f = ir.ld_s(str(OFF_NHS + 7), "double", 8)
    dt4_t = ir.dmul(f64_lit(0.25), "%dt")
    t2_o = ir.dmul(t_mid_t, ir.dmul(sc2_t, sc2_t))
    x1_2 = ir.dmul(ir.dfma(dt4_t, ir.dmul(ir.dsub(ir.dmul(t2_o, inv_tt_t), one64), inv_td2_t), ir.dmul(x1a2_t, e2_2_t)), e2_2_t)
    x2_2 = ir.dmul(ir.dfma(dt4_t, ir.dsub(ir.dmul("%ndof", ir.dmul(x1_2, x1_2)), inv_td2_t), ir.dmul(x2a2_t, e3_2_t)), e3_2_t)
    x3_2 = ir.dfma(dt4_t, ir.dsub(ir.dmul(x2_2, x2_2), inv_td2_t), x3a2_t)
    ir.st_g("%nh", "0", s_step_t, "double", 8)
    ir.st_g("%nh", "1", x1_2, "double", 8)
    ir.st_g("%nh", "2", x2_2, "double", 8)
    ir.st_g("%nh", "3", x3_2, "double", 8)
    ir.st_g("%nh", "7", ir.dadd(step_f, one64), "double", 8)
    ir.st_g("%nh", "8", t_mid_t, "double", 8)
    ir.st_g("%nh", "9", sc1_t, "double", 8)
    ir.st_g("%nh", "10", sc2_t, "double", 8)
    if clear_reb_pb:
        r0_s = ir.ld_s(str(OFF_REB_I32), "i32", 4)
        ir.emit(f"  br i1 {ir.icmp('ne', r0_s, '0')}, label %_pb_clr, label %_pb_dn\n_pb_clr:")
        ir.emit("  store i32 0, ptr addrspace(1) %rebuild, align 4")
        p_rc1 = ir.tmp("prc1")
        ir.emit(f"  {p_rc1} = getelementptr i32, ptr addrspace(1) %rebuild, i64 1")
        rc1_old = ir.tmp("rc1o")
        ir.emit(f"  {rc1_old} = load i32, ptr addrspace(1) {p_rc1}, align 4")
        rc1_new = ir.iadd(rc1_old, "1")
        ir.emit(f"  store i32 {rc1_new}, ptr addrspace(1) {p_rc1}, align 4\n  br label %_pb_dn\n_pb_dn:")
    step_i = ir.dptosi32(step_f)
    ir.emit(f"  br i1 {ir.icmp('sge', step_i, '0')}, label %nw_a, label %nh_tail_e\nnw_a:")
    widx32 = ir.sel(ir.icmp("slt", step_i, "%w0_end"), "4", ir.sel(ir.icmp("slt", step_i, "%w1_end"), "5", "6", "i32"), "i32")
    w_old = ir.ld_s(ir.iadd(str(OFF_NHS), widx32), "double", 8)
    ir.st_g("%nh", ir.zext64(widx32), ir.dadd(w_old, t_mid_t), "double", 8)
    ir.emit("  br label %nh_tail_e\nnh_tail_e:")
    ir.end_kernel()
    return ir.finish(), block_n, smem_bytes


# Standalone fast mailbox cooperative integrator (23-arg `nc` ABI drop-in for `integ_coop_v10_{bn}_nc`!)
_CF_LAYOUT = (
    "e-p:64:64:64:64-p1:64:64:64:64-p2:64:64:64:64-p3:32:32-p4:32:32-"
    "p5:64:64-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128"
)
_CF_GLOBAL, _CF_LOCAL, _CF_SM = "ptr addrspace(1)", "ptr addrspace(3)", "@global_smem"
_CF_MASKS = (16, 8, 4, 2, 1)
_CF_SIGN, _CF_MAG = "-9223372036854775808", "9223372036854775807"


def _cf_lit(value: float) -> str:
    return "0x" + struct.pack(">d", value).hex().upper()


def _cf_fp(value: float) -> str:
    return _cf_lit(struct.unpack(">f", struct.pack(">f", value))[0])


_CF_ZERO, _CF_ONE = _cf_lit(0.0), _cf_lit(1.0)


def _cf_pointers(names: str) -> List[str]:
    attrs = {"+": "", ">": "writeonly "}
    return [f"{_CF_GLOBAL} {attrs.get(n[0], 'readonly ')}%{n.lstrip('+>')}" for n in names.split()]


_CF_WINDOW = ["i32 %w0_end", "i32 %w1_end", "i32 %N"]
_CF_COOP = (
    _cf_pointers("+pos >pos_f4 center +vel +force inv_mass mass ltype pos_ref +ke_blk +nh +done_cnt +gen_flag +rebuild")
    + ["i32 %n_blks", "double %ndof", "double %dt", "double %half_skin_sq"]
    + _CF_WINDOW
)
_CF_COOP_NC = _CF_COOP + _cf_pointers(">cell_cnt") + ["i32 %n_cells"]


class _CfIR:
    def __init__(self, name: str, args: List[str], threads: int, shared: int = 0):
        self.name, self.threads, self.shared = name, threads, shared
        self.declarations: Dict[str, None] = {}
        self.lines = [f"define mtgpu_kernel void @{name}({', '.join(args)}) local_unnamed_addr #0 {{", "entry:"]
        self.serial = 0

    def finish(self) -> Tuple[str, int, int]:
        header = [f'; ModuleID = "{self.name}"', f'target datalayout = "{_CF_LAYOUT}"']
        if self.shared:
            header.append("@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256")
        footer = [
            "  ret void", "}",
            "attributes #0 = { nofree nounwind optsize }",
            "attributes #1 = { nofree nosync nounwind readnone }",
            "attributes #2 = { convergent nounwind }",
            "!musa.annotations = !{!0, !1}",
            f'!0 = !{{ptr @{self.name}, !"kernel", i32 1}}',
            f'!1 = !{{ptr @{self.name}, !"maxntidx", i32 {self.threads}}}', "",
        ]
        return "\n".join(header + list(self.declarations) + self.lines + footer), self.threads, self.shared

    def emit(self, text: str):
        self.lines.append("  " + text)

    def label(self, name: str):
        self.lines.append(name + ":")

    def jump(self, target: str):
        self.emit(f"br label %{target}")

    def branch(self, cond: str, yes: str, no: str):
        self.emit(f"br i1 {cond}, label %{yes}, label %{no}")

    def val(self, expression: str, name: Optional[str] = None) -> str:
        self.serial += 1
        result = name or f"%val{self.serial}"
        self.emit(f"{result} = {expression}")
        return result

    def phi(self, dtype: str, *incoming, name: Optional[str] = None) -> str:
        return self.val("phi " + dtype + " " + ", ".join(f"[ {v}, %{p} ]" for v, p in incoming), name)

    def op(self, code: str, left, right, dtype: str = "i32") -> str:
        return self.val(f"{code} {dtype} {left}, {right}")

    def add(self, left, right, dtype: str = "i32") -> str:
        return self.op("add", left, right, dtype)

    def mul(self, left, right, dtype: str = "i32") -> str:
        return self.op("mul", left, right, dtype)

    def select(self, cond: str, yes, no, dtype: str = "i32") -> str:
        return self.val(f"select i1 {cond}, {dtype} {yes}, {dtype} {no}")

    def wide(self, index) -> str:
        return self.val(f"zext i32 {index} to i64")

    def bits(self, value, source: str, target: str) -> str:
        return self.val(f"bitcast {source} {value} to {target}")

    def ptr(self, base: str, index, dtype: str = "float") -> str:
        space, size = (_CF_LOCAL, "i32") if base == _CF_SM else (_CF_GLOBAL, "i64")
        return self.val(f"getelementptr {dtype}, {space} {base}, {size} {index}")

    def load(self, base: str, index, dtype: str = "float") -> str:
        space = _CF_LOCAL if base == _CF_SM else _CF_GLOBAL
        align = {VEC4: 16, "<2 x float>": 8, "double": 8}.get(dtype, 4)
        addr = self.ptr(base, index, "float" if dtype.startswith("<") else dtype)
        return self.val(f"load {dtype}, {space} {addr}, align {align}")

    def store(self, base: str, index, value, dtype: str = "float"):
        space = _CF_LOCAL if base == _CF_SM else _CF_GLOBAL
        align = {VEC4: 16, "double": 8}.get(dtype, 4)
        addr = self.ptr(base, index, "float" if dtype.startswith("<") else dtype)
        self.emit(f"store {dtype} {value}, {space} {addr}, align {align}")

    def atomic(self, op: str, addr: str, value, dtype: str = "i32", space: str = _CF_GLOBAL) -> str:
        align = 8 if dtype == "i64" else 4
        return self.val(f"atomicrmw {op} {space} {addr}, {dtype} {value} monotonic, align {align}")

    def call(self, name: str, result: str, args=(), attr: int = 1):
        types = ", ".join(dt for dt, _ in args)
        values = ", ".join(f"{dt} {v}" for dt, v in args)
        self.declarations[f"declare {result} @llvm.{name}({types}) #{attr}"] = None
        expr = f"call {result} @llvm.{name}({values})"
        if result == "void":
            self.emit(expr)
            return None
        return self.val(expr)

    def tid(self) -> str:
        return self.call("musa.read.ptx.sreg.tid.x", "i32")

    def bid(self) -> str:
        return self.call("musa.read.ptx.sreg.ctaid.x", "i32")

    def sync(self):
        self.call("musa.syncthreads.lm", "void", attr=2)

    def shfl(self, value: str, mask=None) -> str:
        mode = "idx" if mask is None else "xor"
        return self.call(
            f"musa.shfl.{mode}.sync.i32", "i32",
            [("i32", value), ("i32", mask or 0), ("i32", 12319), ("ptr addrspace(5)", "null")], 2,
        )

    def parts(self, vector: str, dtype: str = VEC4, count: int = 4) -> List[str]:
        return [self.val(f"extractelement {dtype} {vector}, i32 {i}") for i in range(count)]

    def vector(self, fields, dtype: str = VEC4, element: str = "float") -> str:
        res = "zeroinitializer"
        for i, v in enumerate(fields):
            res = self.val(f"insertelement {dtype} {res}, {element} {v}, i32 {i}")
        return res

    def shuffle64(self, value: str, mask=None) -> str:
        pair = "<2 x i32>"
        parts = self.parts(self.bits(value, "double", pair), pair, 2)
        recv = self.vector([self.shfl(p, mask) for p in parts], pair, "i32")
        return self.bits(recv, pair, "double")

    def reduce64(self, value: str, masks=_CF_MASKS) -> str:
        for mask in masks:
            value = self.dadd(value, self.shuffle64(value, mask))
        return value

    def dadd(self, l, r):
        return self.op("fadd", l, r, "double")

    def dsub(self, l, r):
        return self.op("fsub", l, r, "double")

    def dmul(self, l, r):
        return self.op("fmul", l, r, "double")

    def dfma(self, l, r, a):
        return self.call("fma.f64", "double", [("double", l), ("double", r), ("double", a)])


def emit_integ_coop_fast_v19_ir(
    fn_name: str,
    block_n: int = 64,
    do_skin_check: bool = False,
    clear_reb_pb: bool = True,
    *,
    estrin: bool = True,
) -> Tuple[str, int, int]:
    """Private-mailbox cooperative FP64 integrator (`n_blks <= 64`, 23-arg `nc` ABI drop-in!)."""
    assert block_n in (32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 512)
    assert bool(clear_reb_pb) != bool(do_skin_check)
    warps = block_n // 32
    ir = _CfIR(fn_name, _CF_COOP if do_skin_check else _CF_COOP_NC, block_n, 0 if warps == 1 else (warps + 1) * 8)

    def _exp4(arg):
        if estrin:
            sq = ir.dmul(arg, arg)
            hi = ir.dfma(_cf_lit(1 / 24), arg, _cf_lit(1 / 6))
            lo = ir.dfma(_cf_lit(0.5), arg, _CF_ONE)
            return ir.dfma(ir.dfma(hi, sq, lo), arg, _CF_ONE)
        res = _cf_lit(1 / 24)
        for c in (1 / 6, 0.5, 1, 1):
            res = ir.dfma(res, arg, _cf_lit(c))
        return res

    def _chain(xi, inv_td2, dt4):
        f, s, t = xi
        neg4 = ir.val(f"fneg double {dt4}")
        t = ir.dfma(dt4, ir.dsub(ir.dmul(s, s), inv_td2), t)
        drv = ir.dsub(ir.dmul("%ndof", ir.dmul(f, f)), inv_td2)
        e3 = _exp4(ir.dmul(neg4, t))
        s = ir.dmul(ir.dfma(dt4, drv, ir.dmul(s, e3)), e3)
        e2 = _exp4(ir.dmul(neg4, s))
        return f, e2, s, e3, t

    def _link1(f, e2, temp, inv_td2, inv_tt, dt4):
        drv = ir.dmul(ir.dsub(ir.dmul(temp, inv_tt), _CF_ONE), inv_td2)
        return ir.dmul(ir.dfma(dt4, drv, ir.dmul(f, e2)), e2)

    def _reverse(f, e2, s, e3, t, temp, sc, inv_td2, inv_tt, dt4):
        upd = ir.dmul(temp, ir.dmul(sc, sc))
        f = _link1(f, e2, upd, inv_td2, inv_tt, dt4)
        drv = ir.dsub(ir.dmul("%ndof", ir.dmul(f, f)), inv_td2)
        s = ir.dmul(ir.dfma(dt4, drv, ir.dmul(s, e3)), e3)
        t = ir.dfma(dt4, ir.dsub(ir.dmul(s, s), inv_td2), t)
        return (f, s, t), upd

    def _xyz(atom):
        base = ir.wide(ir.mul(atom, 3))
        return (base, ir.add(base, 1, "i64"), ir.add(base, 2, "i64"))

    def _norm2(vec):
        return ir.dfma(vec[2], vec[2], ir.dfma(vec[1], vec[1], ir.dmul(vec[0], vec[0])))

    def _mail_ptr(index):
        return ir.ptr("%ke_blk", ir.wide(index), "i64")

    def _send_slots(slots, value, tag):
        for g, (idx, act) in enumerate(slots):
            s_lbl, d_lbl = f"{tag}.send{g}", f"{tag}.sent{g}"
            ir.branch(act, s_lbl, d_lbl)
            ir.label(s_lbl)
            ir.atomic("xchg", _mail_ptr(idx), value, "i64")
            ir.jump(d_lbl)
            ir.label(d_lbl)

    tid, bid = ir.tid(), ir.bid()
    lane = ir.op("and", tid, 31)
    root = ir.op("icmp eq", bid, 0)
    warp0 = ir.op("icmp ult", tid, 32)
    leader = ir.op("icmp eq", tid, 0)
    upper = ir.add(lane, 32)
    lower_live = ir.op("and", ir.op("icmp ne", lane, 0), ir.op("icmp ult", lane, "%n_blks"), "i1")
    slots = [(lane, lower_live), (upper, ir.op("icmp ult", upper, "%n_blks"))]

    ir.branch(ir.op("and", root, warp0, "i1"), "invalidate", "inputs")
    ir.label("invalidate")
    _send_slots(slots, 0, "reset")
    ir.jump("inputs")
    ir.label("inputs")

    if not do_skin_check:
        cw = 1 if ir.threads > 32 else 0
        owner = ir.op("icmp eq", ir.op("lshr", tid, 5), cw)
        ir.branch(ir.op("and", root, owner, "i1"), "clear.warp", "clear.done")
        ir.label("clear.warp")
        ir.branch(ir.op("icmp eq", lane, 0), "clear.take", "clear.join")
        ir.label("clear.take")
        old_r = ir.atomic("xchg", "%rebuild", 0)
        ir.jump("clear.join")
        ir.label("clear.join")
        flag = ir.shfl(ir.phi("i32", (old_r, "clear.take"), (0, "clear.warp")))
        limit = ir.wide(ir.select(ir.op("icmp ne", flag, 0), "%n_cells", 0))
        lane64 = ir.wide(lane)
        ir.jump("clear.test")
        ir.label("clear.test")
        c_idx = ir.phi("i64", (lane64, "clear.join"), ("%next_cell", "clear.body"))
        ir.branch(ir.op("icmp ult", c_idx, limit, "i64"), "clear.body", "clear.done")
        ir.label("clear.body")
        ir.store("%cell_cnt", c_idx, 0, "i32")
        ir.val(f"add i64 {c_idx}, 32", "%next_cell")
        ir.jump("clear.test")
        ir.label("clear.done")

    atom = ir.add(ir.mul(bid, block_n), tid)
    valid = ir.op("icmp ult", atom, "%N")
    center = [ir.load("%center", i, "double") for i in range(3)]
    ir.branch(valid, "kick", "pad")
    ir.label("kick")
    indices = _xyz(atom)
    sp_k = ir.load("%ltype", ir.wide(atom), "i32")
    forces_k = [ir.load("%force", i) for i in indices]
    vel_k = [ir.load("%vel", i, "double") for i in indices]
    pos_k = [ir.load("%pos", i, "double") for i in indices]
    ref_k = [ir.load("%pos_ref", i, "double") for i in indices] if do_skin_check else []
    kind = ir.wide(sp_k)
    inv_m = ir.load("%inv_mass", kind, "double")
    mass_k = ir.load("%mass", kind, "double")
    imp_k = [ir.dmul(inv_m, ir.val(f"fpext float {f} to double")) for f in forces_k]
    half_k = [ir.dadd(v, d) for v, d in zip(vel_k, imp_k)]
    energy_k = ir.dmul(mass_k, _norm2(half_k))
    state_k = (sp_k, *half_k, *imp_k, *pos_k, *ref_k)
    for i in indices:
        ir.store("%force", i, _cf_fp(0.0))
    ir.jump("local")
    ir.label("pad")
    ir.jump("local")
    ir.label("local")
    energy = ir.phi("double", (energy_k, "kick"), (_CF_ZERO, "pad"))
    species = ir.phi("i32", (state_k[0], "kick"), (0, "pad"))
    state = [species] + [ir.phi("double", (fld, "kick"), (_CF_ZERO, "pad")) for fld in state_k[1:]]

    partial = ir.reduce64(energy)
    if warps == 1:
        local_e = partial
    else:
        ir.branch(ir.op("icmp eq", lane, 0), "save.sum", "sum.sync")
        ir.label("save.sum")
        ir.store(_CF_SM, ir.op("lshr", tid, 5), partial, "double")
        ir.jump("sum.sync")
        ir.label("sum.sync")
        ir.sync()
        ir.branch(warp0, "sum.warp", "scale.sync")
        ir.label("sum.warp")
        if warps == 2:
            local_e = ir.dadd(ir.load(_CF_SM, 0, "double"), ir.load(_CF_SM, 1, "double"))
        else:
            vl = ir.op("icmp ult", lane, warps)
            item = ir.load(_CF_SM, ir.select(vl, lane, 0), "double")
            local_e = ir.reduce64(ir.select(vl, item, _CF_ZERO, "double"), [m for m in _CF_MASKS if m < warps])

    ir.branch(root, "hub", "worker")
    ir.label("worker")
    ir.branch(leader, "offer", "worker.join")
    ir.label("offer")
    addr_w = _mail_ptr(bid)
    payload_w = ir.op("or", ir.bits(local_e, "double", "i64"), _CF_SIGN, "i64")
    ir.jump("submit")
    ir.label("submit")
    ir.atomic("xchg", addr_w, payload_w, "i64")
    ir.jump("wait")
    ir.label("wait")
    rep_w = ir.atomic("add", addr_w, 0, "i64")
    ir.branch(ir.op("icmp slt", rep_w, 0, "i64"), "wait", "check.reply")
    ir.label("check.reply")
    ir.branch(ir.op("icmp eq", rep_w, 0, "i64"), "submit", "received")
    ir.label("received")
    sc_w = ir.bits(rep_w, "i64", "double")
    ir.jump("worker.join")
    ir.label("worker.join")
    ans_w = ir.phi("double", (sc_w, "received"), (_CF_ZERO, "worker"))
    if ir.threads == 32:
        ans_w = ir.shuffle64(ans_w)
    ir.jump("arrived")

    ir.label("hub")
    ir.branch(leader, "nh.head", "gather")
    ir.label("nh.head")
    inv_td2, inv_tt, conv, f0, s0, t0, step0 = [ir.load("%nh", i, "double") for i in (11, 12, 13, 1, 2, 3, 7)]
    dt4 = ir.dmul(_cf_lit(0.25), "%dt")
    prep_v = (inv_td2, inv_tt, conv, step0, dt4, *_chain((f0, s0, t0), inv_td2, dt4))
    ir.jump("gather")
    ir.label("gather")
    prepared = [ir.phi("double", (v, "nh.head"), (_CF_ZERO, "hub")) for v in prep_v]
    terms = []
    for g, (idx, act) in enumerate(slots):
        rd, pl, ht, sk, jn = (f"{p}{g}" for p in ("read", "poll", "hit", "skip", "join"))
        fb = ir.select(leader, local_e, _CF_ZERO, "double") if g == 0 else _CF_ZERO
        ir.branch(act, rd, sk)
        ir.label(rd)
        a_s = _mail_ptr(idx)
        ir.jump(pl)
        ir.label(pl)
        bits_s = ir.atomic("add", a_s, 0, "i64")
        ir.branch(ir.op("icmp slt", bits_s, 0, "i64"), ht, pl)
        ir.label(ht)
        e_s = ir.bits(ir.op("and", bits_s, _CF_MAG, "i64"), "i64", "double")
        ir.jump(jn)
        ir.label(sk)
        ir.jump(jn)
        ir.label(jn)
        terms.append(ir.phi("double", (e_s, ht), (fb, sk)))
    kinetic = ir.reduce64(ir.dadd(*terms))

    ir.branch(leader, "thermostat", "peer")
    ir.label("thermostat")
    p_td2, p_tt, p_cv, p_st, p_dt4, *ch = prepared
    temp_c = ir.dmul(kinetic, p_cv)
    neg2 = ir.dmul(_cf_lit(-0.5), "%dt")
    scales_h = []
    for sw in range(2):
        cf_1, ce_2, cs_2, ce_3, ct_3 = ch
        cf_1 = _link1(cf_1, ce_2, temp_c, p_td2, p_tt, p_dt4)
        sc_sw = _exp4(ir.dmul(neg2, cf_1))
        scales_h.append(sc_sw)
        pend = (cf_1, ce_2, cs_2, ce_3, ct_3, temp_c, sc_sw, p_td2, p_tt, p_dt4)
        if sw == 0:
            xi_1, temp_c = _reverse(*pend)
            ch = _chain(xi_1, p_td2, p_dt4)
    sc_tot = ir.dmul(*scales_h)
    res_h = (p_st, scales_h[0], *pend)
    ir.jump("broadcast")
    ir.label("peer")
    ir.jump("broadcast")
    ir.label("broadcast")
    scale_raw = ir.phi("double", (sc_tot, "thermostat"), (_CF_ZERO, "peer"))
    result_h = [ir.phi("double", (v, "thermostat"), (_CF_ZERO, "peer")) for v in res_h]
    scale_h = ir.shuffle64(scale_raw)

    reply_bits = ir.op("and", ir.bits(scale_h, "double", "i64"), _CF_MAG, "i64")
    _send_slots(slots, reply_bits, "publish")
    ir.branch(leader, "nh.tail", "hub.done")
    ir.label("nh.tail")
    ir.atomic("add", "%gen_flag", 1)
    st_c, fs_c, *pend_c = result_h
    mid_c, ss_c = pend_c[5:7]
    xi_c, _ = _reverse(*pend_c)
    for idx_nh, val_nh in zip((0, 1, 2, 3, 7, 8, 9, 10), (scale_h, *xi_c, ir.dadd(st_c, _CF_ONE), mid_c, fs_c, ss_c)):
        ir.store("%nh", idx_nh, val_nh, "double")
    ir.branch(ir.op("fcmp oge", st_c, _CF_ZERO, "double"), "accumulate", "hub.done")
    ir.label("accumulate")
    ends = [ir.val(f"sitofp i32 %{e} to double") for e in ("w0_end", "w1_end")]
    late_i = ir.select(ir.op("fcmp olt", st_c, ends[1], "double"), 5, 6, "i64")
    w_i = ir.select(ir.op("fcmp olt", st_c, ends[0], "double"), 4, late_i, "i64")
    ir.store("%nh", w_i, ir.dadd(ir.load("%nh", w_i, "double"), mid_c), "double")
    ir.jump("hub.done")
    ir.label("hub.done")
    ir.jump("arrived")

    ir.label("arrived")
    scale = ir.phi("double", (ans_w, "worker.join"), (scale_h, "hub.done"))
    if warps > 1:
        ir.branch(leader, "save.scale", "scale.sync")
        ir.label("save.scale")
        ir.store(_CF_SM, warps, scale, "double")
        ir.jump("scale.sync")
        ir.label("scale.sync")
        ir.sync()
        scale = ir.load(_CF_SM, warps, "double")

    ir.branch(valid, "drift", "done")
    ir.label("drift")
    sp_d, *flds = state
    idx_d = _xyz(atom)
    spd = [ir.dfma(flds[a], scale, flds[a + 3]) for a in range(3)]
    crd = [ir.dfma("%dt", spd[a], flds[a + 6]) for a in range(3)]
    for idx_c, v_c, x_c in zip(idx_d, spd, crd):
        ir.store("%vel", idx_c, v_c, "double")
        ir.store("%pos", idx_c, x_c, "double")
    shifted = [ir.val(f"fptrunc double {ir.dsub(x_c, m_c)} to float") for x_c, m_c in zip(crd, center)]
    packed = ir.vector([*shifted, ir.bits(sp_d, "i32", "float")])
    ir.store("%pos_f4", ir.wide(ir.mul(atom, 4)), packed, VEC4)
    if do_skin_check:
        delta = [ir.dsub(x_c, r_c) for x_c, r_c in zip(crd, flds[9:])]
        ir.branch(ir.op("fcmp ogt", _norm2(delta), "%half_skin_sq", "double"), "drift.hit", "done")
        ir.label("drift.hit")
        ir.atomic("or", "%rebuild", 1)
    ir.jump("done")
    ir.label("done")
    return ir.finish()


# ==============================================================================
# PART 9: Wave 16/17 Verified Winners (`scatter_reg` A08-M `-2.0 us`, `coop_b32` `-0.16..-2.46 us`)
# ==============================================================================
def _w16_scatter_moments(text: str, group: str, family: str) -> str:
    """Butterfly-scatter each channel quartet across 4 lanes during P1 warp reduction."""
    low = (group == "lo")
    start = text.index(f"{group}_done:\n") + len(f"{group}_done:\n")
    end = text.index("lo_ac:\n" if low else "p1_sy:\n", start)
    old = text[start:end]
    phis = text[text.index(f"{group}_hdr:\n"):text.index(f"{group}_ld:\n")]
    acc = re.findall(r"  (%\w+) = phi float ", phis)
    assert len(acc) == (22 if low else 20)
    sw = old[old.index(f"{group}_sw:\n"):]
    col_m = list(re.finditer(rf"add i32 {512 if low else 864}, (%\w+)\n", sw, re.M))
    lane_m = list(re.finditer(rf"icmp eq i32 (%\w+), 0\n  br i1 %\w+, label %{group}_sw,", old, re.M))
    assert len(col_m) == 1 and len(lane_m) == 1
    col, lane = col_m[0].group(1), lane_m[0].group(1)
    ir = MtgpuIR("scatter")
    ir._id = 120000 if low else 125000
    if low:
        ir.emit(old[:old.index(f" = bitcast float {acc[2]} to i32")].rsplit("\n", 1)[0])
        acc = acc[2:]
    step = 8 if (low or family == "m12") else 4
    extra = (not low and family == "flex")
    upper = ir.icmp("ne", ir.iand(lane, str(step)), "0")
    lower = ir.icmp("ne", ir.iand(lane, str(step // 2)), "0")

    def halve(first: str, second: str, bit: str, offset: int) -> str:
        local = ir.sel(bit, second, first)
        remote = ir.sel(bit, first, second)
        return ir.fadd(local, ir.shfl_xor_f32(remote, offset))

    sums = []
    for base in range(0, 20, 4):
        partial = [halve(acc[base + idx], acc[base + idx + 2], upper, step) for idx in (0, 1)]
        val = halve(partial[0], partial[1], lower, step // 2)
        sums.append(_shfl_sum_n(ir, val, step // 2))
    if extra:
        big_m = list(re.finditer(r"select i1 (%\w+), i32 256, i32 192", text, re.M))
        assert len(big_m) == 1
        big = big_m[0].group(1)
        both = [ir.fadd(val, ir.shfl_xor_f32(val, 8)) for val in sums]
        sums = [ir.sel(big, part, total) for part, total in zip(sums, both)]
    owner = ir.icmp("eq", ir.iand(lane, str(step // 2 - 1)), "0")
    if extra:
        owner = ir.iand(owner, ir.icmp("ult", lane, "8"), "i1")
    done_lbl = "lo_norm" if low else "p1_sy"
    ir.emit(f"  br i1 {owner}, label %{group}_scatter, label %{done_lbl}\n{group}_scatter:")
    offset = ir.iadd(col, ir.ishl(ir.ilshr(lane, "2" if step == 8 else "1"), "4"))
    for idx, val in enumerate(sums):
        ir.st_s(ir.iadd(str((544 if low else 864) + 64 * idx), offset), val)
    ir.emit(f"  br label %{done_lbl}")
    if low:
        ir.emit("lo_norm:")
        ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %lo_sw, label %p1_sy")
        st_m = list(re.finditer(r"^  %\w+ = add i32 544, %\w+\n", sw, re.M))
        assert len(st_m) == 1
        ir.emit(sw[:st_m[0].start()].rstrip())
        ir.emit(sw[sw.rindex("  br i1 "):].rstrip())
    return text[:start] + "\n".join(ir.lines) + "\n" + text[end:]


def build_sup_m12_16_flex_scatter_reg_fm(
    fn_name: str,
    cell_mode: str = "ortho",
    no_self: bool = True,
    opt_attr: str = "opt",
    fastmath: Optional[str] = "safe_c",
) -> Tuple[str, int, int]:
    """A08-M 102r/0B(attr=3)/3b `scatter_reg` superkernel (XOR-permuted ks4 weights, register-forwarded residuals, -2.0 us real MD!)."""
    sync_s = "  tail call void @llvm.musa.syncthreads.lm()\n"
    text, threads, smem = emit_sup_m12_16_flex_ir(fn_name, use_t4=True, u72=6, u96=6, pf_w=3, pf_x=3, no_self=no_self, branch_mlp=True)
    text = patch_sup_i32_sel(patch_rfr_kill_silu_src012(patch_kill_p1_src012(text)), "full")
    if cell_mode != "full":
        text = patch_sup_cell_mode(text, cell_mode, expect_n=2)
    for grp in ("lo", "hi"):
        text = _w16_scatter_moments(text, grp, "flex")
    st_m = text.index(sync_s, text.index("rf2_s:\n")) + len(sync_s)
    en_m = text.index(sync_s, text.index("b0_rs:\n")) + len(sync_s)
    body = text[st_m:en_m]
    sel_pat = r"^  (%\w+) = select i1 %\w+, float %\w+, float (%\w+)\n"
    aliases = dict(re.findall(sel_pat, body, re.M))
    assert len(aliases) == 144, f"Expected 144 XOR selects, got {len(aliases)}"
    phases = re.sub(sel_pat, "", body, flags=re.M).split(sync_s)
    assert len(phases) == 7 and not phases[-1]
    st_pat = r"^  store <4 x float> (%\w+), ptr addrspace\(3\) %\w+, align \d+\n"
    ld_pat = r"^  (%\w+) = load <4 x float>, ptr addrspace\(3\) %\w+, align \d+\n"
    saved = {}
    for p_idx, keys in ((0, ("h0", "ds0")), (1, ("h1", "ds1")), (3, ("dh1", "dz1"))):
        f_st, s_st = re.findall(st_pat, phases[p_idx], re.M)
        saved[keys[0]] = f_st
        saved[keys[1]] = s_st
    discard = {saved[k] for k in ("ds0", "ds1", "dh1")}
    for p_idx, keys in ((1, ("h0",)), (3, ("ds1",)), (4, ("dh1", "ds0"))):
        ph = phases[p_idx]
        cut = ph.index("_rs:\n")
        lds = re.findall(ld_pat, ph[cut:], re.M)
        assert len(lds) == len(keys)
        for ld_v, k_nm in zip(lds, keys):
            aliases[ld_v] = saved[k_nm]
        phases[p_idx] = ph[:cut] + re.sub(ld_pat, "", ph[cut:], flags=re.M)
    phases[5] = (
        "  %work5 = icmp ult i32 %tid_1, 288\n"
        "  br i1 %work5, label %do5, label %join5\ndo5:\n"
        + phases[5]
        + "  br label %join5\njoin5:\n"
    )
    body = re.sub(st_pat, lambda m: "" if m.group(1) in discard else m.group(0), sync_s.join(phases), flags=re.M)
    body = re.sub(r"%[\w.]+", lambda m: aliases.get(m.group(0), m.group(0)), body)
    text = text[:st_m] + body + text[en_m:]
    text = text.replace("z_act_e:\n" + sync_s, "z_act_e:\n")
    text = _apply_opt_attr(add_invariant_load_md(text), opt_attr)
    if fastmath:
        text = apply_fastmath_preset(text, fastmath)
    return text, threads, smem


def emit_integ_coop_fast_v19_b32_ir(
    fn_name: str,
    block_n: int = 64,
    do_skin_check: bool = False,
    prezero_cell: bool = True,
    estrin: bool = True,
) -> Tuple[str, int, int]:
    """100% general `%n_blks` bit-exact FP64 cooperative integrator for `n_blks <= 32` (omits dead warp-1 mailbox branches, 77r/0B/24b)."""
    text, threads, shared = emit_integ_coop_fast_v19_ir(fn_name, block_n, do_skin_check, prezero_cell, estrin=estrin)
    text = re.sub(r"  br i1 %\w+, label %(reset\.send1|read1|publish\.send1), label %(\S+)", r"  br label %\2", text)
    assert not re.search(r"\b(?:nnan|ninf|fast|nsz|afn|contract|arcp|reassoc)\b", text)
    return text, threads, shared
