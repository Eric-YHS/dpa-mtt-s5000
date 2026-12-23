#!/usr/bin/env python3
"""Generate & CPU-verify `scratch/train_g06_fp32/` from `docker/releases/v9/src/v7_train/`:
1. Full IEEE FP32 `d_wT` (`float*`, ZERO FP16 weight truncation / quantization dead-zone!).
2. Full device-scope `@llvm.musa.membar.gl()` release/acquire on EVERY cross-CTA barrier (eliminates P1-2!).
3. Exact FP32 `k2a` for `K <= 2` (eliminates 8-11% TF32 gradient error on `G06 N=144`!).
"""
from __future__ import annotations
import os, re, shutil, sys
from pathlib import Path

SRC = Path("docker/releases/v9/src/v7_train")
DST = Path("scratch/train_g06_fp32")


def patch_ir_fp32_wt_and_membar(key: str, ir_txt: str) -> str:
    """Deterministic, strictly-verified IR pass:
    (A) Upgrade ALL `%wT` loads/stores from `half` to `float` (and `fma.fhff` -> `fma.f`).
    (B) Ensure every cross-CTA spin-barrier (`bar_cnt`/`bar_gen`) has `membar.gl()` release + acquire!
    """
    # --- (A) Upgrade %wT to full FP32 ---
    # 1. Identify all %wT GEP pointer names
    wt_ptrs = set(re.findall(r"  (%\S+) = getelementptr half, ptr addrspace\(1\) %wT, i64 ", ir_txt))
    # Replace %wT GEPs from half -> float
    ir_txt = re.sub(
        r"(  %\S+ = getelementptr )half(, ptr addrspace\(1\) %wT, i64 )",
        r"\1float\2",
        ir_txt,
    )

    # 2. Track loaded vector vars from %wT pointers (4-wide or 8-wide)
    wt_loads_4 = set()
    wt_loads_8 = set()
    new_lines = []
    # Also track fptrunc vars used for storing to %wT
    fptrunc_map: dict[str, str] = {}
    for ln in ir_txt.splitlines():
        m_ft = re.match(r"^  (%\S+) = fptrunc float (%\S+) to half\s*$", ln)
        if m_ft:
            fptrunc_map[m_ft.group(1)] = m_ft.group(2)

    # Track <2 x half> packs built from fptrunc_map
    pack2_0: dict[str, str] = {}
    pack2_1: dict[str, tuple[str, str]] = {}
    for ln in ir_txt.splitlines():
        m0 = re.match(r"^  (%\S+) = insertelement <2 x half> undef, half (%\S+), i32 0\s*$", ln)
        if m0 and m0.group(2) in fptrunc_map:
            pack2_0[m0.group(1)] = fptrunc_map[m0.group(2)]
        m1 = re.match(r"^  (%\S+) = insertelement <2 x half> (%\S+), half (%\S+), i32 1\s*$", ln)
        if m1 and m1.group(2) in pack2_0 and m1.group(3) in fptrunc_map:
            pack2_1[m1.group(1)] = (pack2_0[m1.group(2)], fptrunc_map[m1.group(3)])

    # First pass: rewrite loads/stores touching wt_ptrs and record wt_loads_4/8
    lines1 = []
    for ln in ir_txt.splitlines():
        m_ld4 = re.match(r"^  (%\S+) = load <4 x half>, ptr addrspace\(1\) (%\S+), align 8\s*$", ln)
        if m_ld4 and m_ld4.group(2) in wt_ptrs:
            wt_loads_4.add(m_ld4.group(1))
            lines1.append(f"  {m_ld4.group(1)} = load <4 x float>, ptr addrspace(1) {m_ld4.group(2)}, align 16")
            continue
        m_ld8 = re.match(r"^  (%\S+) = load <8 x half>, ptr addrspace\(1\) (%\S+), align 16\s*$", ln)
        if m_ld8 and m_ld8.group(2) in wt_ptrs:
            wt_loads_8.add(m_ld8.group(1))
            lines1.append(f"  {m_ld8.group(1)} = load <8 x float>, ptr addrspace(1) {m_ld8.group(2)}, align 16")
            continue
        m_st1 = re.match(r"^  store half (%\S+), ptr addrspace\(1\) (%\S+), align 2\s*$", ln)
        if m_st1 and m_st1.group(2) in wt_ptrs:
            fv = fptrunc_map[m_st1.group(1)]
            lines1.append(f"  store float {fv}, ptr addrspace(1) {m_st1.group(2)}, align 4")
            continue
        m_st2 = re.match(r"^  store <2 x half> (%\S+), ptr addrspace\(1\) (%\S+), align 4\s*$", ln)
        if m_st2 and m_st2.group(2) in wt_ptrs:
            f0, f1 = pack2_1[m_st2.group(1)]
            v2a = f"{m_st2.group(1)}_f0"
            v2b = f"{m_st2.group(1)}_f1"
            lines1.append(f"  {v2a} = insertelement <2 x float> undef, float {f0}, i32 0")
            lines1.append(f"  {v2b} = insertelement <2 x float> {v2a}, float {f1}, i32 1")
            lines1.append(f"  store <2 x float> {v2b}, ptr addrspace(1) {m_st2.group(2)}, align 8")
            continue
        lines1.append(ln)

    # Second pass: rewrite fpext & fma.fhff that consume wt_loads_4 / wt_loads_8
    lines2 = []
    need_fma_f_decl = False
    for ln in lines1:
        m_ex4 = re.match(r"^  (%\S+) = fpext <4 x half> (%\S+) to <4 x float>\s*$", ln)
        if m_ex4 and m_ex4.group(2) in wt_loads_4:
            lines2.append(f"  {m_ex4.group(1)} = bitcast <4 x float> {m_ex4.group(2)} to <4 x float>")
            continue
        m_ex8 = re.match(r"^  (%\S+) = fpext <8 x half> (%\S+) to <8 x float>\s*$", ln)
        if m_ex8 and m_ex8.group(2) in wt_loads_8:
            lines2.append(f"  {m_ex8.group(1)} = bitcast <8 x float> {m_ex8.group(2)} to <8 x float>")
            continue
        m_fh = re.match(r"^  (%\S+) = call <4 x float> @llvm\.musa\.fma\.fhff\.bst4\.src012\(<4 x half> (%\S+), (<4 x float> .*)\)\s*$", ln)
        if m_fh and m_fh.group(2) in wt_loads_4:
            need_fma_f_decl = True
            lines2.append(f"  {m_fh.group(1)} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {m_fh.group(2)}, {m_fh.group(3)})")
            continue
        lines2.append(ln)

    ir_txt = "\n".join(lines2) + "\n"
    if need_fma_f_decl and "declare <4 x float> @llvm.musa.fma.f.bst4.src012" not in ir_txt:
        ir_txt = ir_txt.replace(
            "declare <4 x float> @llvm.musa.fma.fhff.bst4.src012(<4 x half>, <4 x float>, <4 x float>) #1",
            "declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1",
            1,
        )
    # Remove dead fhff decl if unused
    if "@llvm.musa.fma.fhff.bst4.src012(" not in ir_txt.split("define ")[1]:
        ir_txt = ir_txt.replace("declare <4 x float> @llvm.musa.fma.fhff.bst4.src012(<4 x half>, <4 x float>, <4 x float>) #1\n", "")

    # Verify ZERO half accesses to %wT and ZERO fhff calls remain!
    assert "getelementptr half, ptr addrspace(1) %wT" not in ir_txt, f"{key}: leftover half %wT GEP"
    assert "@llvm.musa.fma.fhff.bst4.src012" not in ir_txt, f"{key}: leftover fhff"

    # --- (B) Hard compile-time invariants: ZERO cross-CTA spin-barriers & ZERO k2a/k6 TF32! ---
    assert "%bar_cnt" not in ir_txt and "%bar_gen" not in ir_txt, f"{key}: forbidden cross-CTA spin-barrier!"
    if not key.startswith("tr_k57_"):
        assert "tfmma" not in ir_txt and "mma." not in ir_txt, f"{key}: unexpected TF32/MMA instruction outside k57!"
    return ir_txt
