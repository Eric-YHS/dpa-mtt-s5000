#!/usr/bin/env python3
"""100% OFFLINE CPU AOT Builder for Stage-1 DPA4C-Nano MTT S5000 Full-Parameter Training Engine (v18_final)!

ZERO GPU, ZERO torch_musa, ZERO Triton needed at build time!
Compiles ALL 52 native MTGPU LLVM IR `.mubin` kernels (v11..v17_b2 + v18_final dual-track B2+node2 merged
8 upgraded kernels: `tr_step_a08_n8_v13`, `tr_k2a_tc_h16_h4`, `tr_m2_k4_m4_s16`, `tr_k6_tc_h16_5cta_h4`,
`tr_k57_v11_k3_r16_ao`, `tr_k2a12_m2_k4_m4_s1_pf0`, `tr_k6tc16_k57_v4`, `tr_step_g06_n36_v13`) via
`/opt/dpa-fast/musa/bin/{llc, ld.lld}` (~17s) with per-kernel real-dataset ablation-verified `llc` flags
(100% 0B local spill, zero `readonly %scalars` / `writeonly %dfc` UB, NO `-mtgpu-use-sl`,
NO `-mtgpu-enable-instr-prefetch`, NO `-mtgpu-enable-srd`, NO `-mtgpu-early-inline-all=0`!)
+ compiles `dpa4c_train_engine.cpp` -> `libdpa4c_train.so`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mtgpu_ir import compile_ir_to_mubin
from emit_train_part1 import (
    emit_tr_k1_pf_fwd,
    emit_tr_k4_atom_force_v,
)
from emit_train_v5 import (
    emit_tr_k2a_v8h,
    emit_tr_m2_p20,
    emit_tr_k4_no_sc_par,
    emit_tr_m4_p20,
)
from emit_train_v6 import (
    emit_tr_k6_2st,
)
from emit_train_v7 import (
    emit_tr_k57_v7,
)
from emit_train_v8 import (
    emit_tr_k2a_warp32_v8,
    emit_tr_k6_2st_768_v8,
)
from emit_train_v9 import (
    emit_tr_k57_v9,
    emit_tr_k6_1st_warp_v9,
)
from emit_train_v10 import (
    emit_tr_k6_tc_h16_v10,
    emit_tr_m2_v10,
)
from emit_train_v11 import (
    emit_tr_k2a_warp32_12p_v11,
    emit_tr_k57_v11_k2_pf2,
    emit_tr_k57_v11_k3_split56,
    emit_tr_k6_1st_256_v11,
    emit_tr_m2k4m4_coop_v11,
    emit_tr_m2k4m4_n1_v11,
    emit_tr_m4_p20_v11,
    emit_tr_m4_v11,
)
from emit_train_v12 import (
    emit_tr_k2a12_m2_v12,
    emit_tr_k4_m4_v12,
    emit_tr_k57_v12_k2_ute,
    emit_tr_k6tc16_k57_v4,
    emit_tr_m2_v12,
    emit_tr_m4_v12,
)
from emit_train_v13 import (
    emit_tr_k2a_tc_h16_v13,
    emit_tr_k6_tc_h16_5cta_v13,
)
from emit_train_v13_b2 import (
    emit_tr_k2a12_m2_k4_m4_v13,
    emit_tr_m2_k4_m4_v13,
    emit_tr_step_a08_n8_v13,
    emit_tr_step_g06_n36_v13,
)
from emit_train_v14_b2 import (
    emit_tr_k57_v14_k3_split56,
    emit_tr_k6tc16_k57_v14,
    emit_tr_m2_k4_m4_v14,
    emit_tr_step_a08_n8_v14,
    emit_tr_step_g06_n36_v14,
)
from emit_train_v15 import (
    emit_tr_k2a_tc_h16_h4_v15,
    emit_tr_k6_tc_h16_5cta_h4_v15,
    emit_tr_step_a08_n8_v15,
)
from emit_train_v16 import (
    emit_tr_k2a12_m2_k4_m4_s1_pf0_v16,
    emit_tr_k2a_tc_h16_h4_v16,
    emit_tr_k57_v16_k3_split56,
    emit_tr_k6_tc_h16_5cta_h4_v16,
    emit_tr_k6tc16_k57_v16,
    emit_tr_m2_k4_m4_v16,
    emit_tr_step_a08_n8_v16,
    emit_tr_step_g06_n36_v16,
)
from emit_train_v17_b2 import (
    emit_tr_k57_v17_k3_r16_ao,
    emit_tr_k6tc16_k57_v17,
    emit_tr_m2_k4_m4_s16_v17,
    emit_tr_step_g06_n36_v17,
)
from emit_train_v18 import (
    emit_tr_k2a12_m2_k4_m4_s1_pf0_v18,
    emit_tr_k2a_tc_h16_h4_v18,
    emit_tr_k6_tc_h16_5cta_h4_v18,
    emit_tr_k6tc16_k57_v18,
    emit_tr_m2_k4_m4_s16_v18,
    emit_tr_step_a08_n8_v18,
    emit_tr_step_g06_n36_v18,
)


def build_all_train_mubins(out_dir: Path) -> Path:
    mubin_dir = out_dir / "train_mubins"
    mubin_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    manifest = {}

    ldt = ("-mtgpu-load-store-opt", "-mtgpu-tiny-offset-hint")
    cf0 = ("-mtgpu-control-flow-mode=0",)
    ilp = ("-mtgpu-enable-max-ilp-scheduling-strategy",)
    mrt = ("-mtgpu-enchanced-minreg-schedule=1",)
    hl  = ("-mtgpu-high-latency-scheduling=1",)
    sb  = ("-mtgpu-enable-sync-use-barrier",)
    pm  = ("-enable-post-misched",)
    nl  = ("-disable-machine-licm",)

    # Stage-1 v18_final explicit raw-flag macros (exact match to 4-Gate-certified `b2_v18_final_g123.py`,
    # compiled with `use_default_flags=False` so per-kernel `noBR`/`noCC` wins are preserved bit-for-bit!)
    v18_no    = ldt + cf0 + nl + ilp
    v18_sb    = v18_no + sb
    v18_hs    = v18_sb + hl
    v18_k2a   = ldt + cf0 + sb + ilp
    v18_cc    = ("-mtgpu-enable-const-calc=1",)
    v18_br    = ("-mtgpu-combine-instr-with-burst=1",)
    v18_fp    = ("-mtgpu-combine-fop-instr=1",)
    v18_lsu   = ("-mtgpu-enable-lsu-imm-offset",)
    v18_l1p   = ("-mtgpu-enable-const-ld-L1-persist",)
    v18_lh    = ("-mtgpu-enable-load-hidden",)
    v18_pr    = ("-mtgpu-enable-postra-sched",)
    v18_fr    = ("-mtgpu-fop-reorder-scheduling",)
    v18_ldlms = ("-mtgpu-enable-ldlms-opt",)
    v18_dce   = ("-mtgpu-dce-in-ra",)
    v18_cfab  = ("-mtgpu-combine-fadd-with-burst",)
    v18_bvap  = ("-mtgpu-boost-vreg-alloc-priority",)
    v18_raw_keys = {
        "tr_step_a08_n8_v13",
        "tr_k2a_tc_h16_h4",
        "tr_m2_k4_m4_s16",
        "tr_k6_tc_h16_5cta_h4",
        "tr_k57_v11_k3_r16_ao",
        "tr_k2a12_m2_k4_m4_s1_pf0",
        "tr_k6tc16_k57_v4",
        "tr_step_g06_n36_v13",
    }

    # (key, emitter, nargs, extra_llc_args) — ALL 52 kernels verified 0B spill & 0 UB on MTT S5000 mp_31!
    specs = [
        ("tr_k1_pf_fwd",          emit_tr_k1_pf_fwd,                                              3,  ()),
        ("tr_k2a_v8h_16p",        lambda n: emit_tr_k2a_v8h(n, 16, True),                        13,  ldt + cf0 + hl + ilp),
        ("tr_k2a_warp32_12p",     emit_tr_k2a_warp32_12p_v11,                                    13,  ldt + cf0 + ilp),
        ("tr_k2a_warp32_24p",     lambda n: emit_tr_k2a_warp32_v8(n, 24, True),                  13,  ldt + cf0 + ilp),
        ("tr_m2_v7",              emit_tr_m2_v10,                                                22,  ldt + cf0 + nl + ilp),
        ("tr_m2_p20_384",         lambda n: emit_tr_m2_p20(n, 384),                              21,  ldt + cf0 + ilp),
        ("tr_k4_atom_force_v",    emit_tr_k4_atom_force_v,                                       23,  ldt + cf0),
        ("tr_k4_no_sc_384",       lambda n: emit_tr_k4_atom_force_v(n, 384, with_scalars=False), 23,  ldt + cf0 + nl + ilp),
        ("tr_k4_no_sc_256",       lambda n: emit_tr_k4_no_sc_par(n, 256),                        23,  ldt + cf0 + ilp),
        ("tr_m4_v9_s1",           lambda n: emit_tr_m4_v11(n,  1),                               30,  ldt + cf0 + mrt),
        ("tr_m4_v9_s16",          lambda n: emit_tr_m4_v11(n, 16),                               30,  ldt + cf0 + mrt),
        ("tr_m4_p20_384",         emit_tr_m4_p20_v11,                                            29,  ldt + cf0 + ilp),
        ("tr_m2k4m4_n1_v9",       emit_tr_m2k4m4_n1_v11,                                         41,  ldt + cf0 + ilp + pm),
        ("tr_m2k4m4_coop_v9",     emit_tr_m2k4m4_coop_v11,                                       43,  ldt + cf0 + ilp + pm),
        ("tr_k6_1st_warp_1",      lambda n: emit_tr_k6_1st_warp_v9(n, 1, 512, 1),                23,  ldt + cf0 + hl + ilp),
        ("tr_k6_1st_256_h1",      lambda n: emit_tr_k6_1st_256_v11(n, 1),                        23,  ldt + cf0 + ilp),
        ("tr_k6_1st_256_h2",      lambda n: emit_tr_k6_1st_256_v11(n, 2),                        23,  ldt + cf0 + ilp),
        ("tr_k6_512_2_u1",        lambda n: emit_tr_k6_2st(n,  2, 1, True),                      23,  ldt + cf0 + nl + ilp + sb),
        ("tr_k6_512_4_u2",        lambda n: emit_tr_k6_2st(n,  4, 2, True),                      23,  ldt + cf0 + nl + ilp + sb),
        ("tr_k6_2st_4",           lambda n: emit_tr_k6_2st(n,  4, 4, True),                      23,  ldt + cf0 + nl + ilp),
        ("tr_k6_2st_768_24",      lambda n: emit_tr_k6_2st_768_v8(n, 24, 4),                     23,  ldt + cf0 + ilp + sb),
        ("tr_k6_2st_20",          lambda n: emit_tr_k6_2st(n, 20, 4, False),                     23,  ldt + cf0 + sb),
        ("tr_k6_tc_h16",          lambda n: emit_tr_k6_tc_h16_v10(n, use_optsize=False),         23,  ldt + cf0 + ilp + sb),
        ("tr_k57_v7_b8",          lambda n: emit_tr_k57_v7(n,  8,  1),                           24,  ldt),
        ("tr_k57_v7_b16",         lambda n: emit_tr_k57_v7(n, 16,  1),                           24,  ldt),
        ("tr_k57_v7_r16",         lambda n: emit_tr_k57_v7(n, 16, 16),                           24,  ldt),
        ("tr_k57_v9_k2_b8_ao",    lambda n: emit_tr_k57_v9(n, "k2",  1,  8),                     24,  ldt + cf0),
        ("tr_k57_v9_k2_b16_ao",   lambda n: emit_tr_k57_v9(n, "k2",  1, 16),                     24,  ldt + cf0),
        ("tr_k57_v9_p16_r1_ao",   lambda n: emit_tr_k57_v9(n, "par", 1, 16),                     24,  ldt + cf0),
        ("tr_k57_v9_p16_r16_ao",  lambda n: emit_tr_k57_v9(n, "par",16, 16),                     24,  ldt + cf0 + mrt),
        ("tr_k57_v11_k2_r1_ao",   emit_tr_k57_v11_k2_pf2,                                        24,  ldt + cf0 + nl + ilp),
        ("tr_k57_v11_k3_r1_ao",   lambda n: emit_tr_k57_v16_k3_split56(n,  1),                   24,  ldt + cf0 + nl + ilp + sb),
        ("tr_k57_v11_k3_r16_ao",  emit_tr_k57_v17_k3_r16_ao,                                     24,  v18_sb + v18_fp + v18_fr + v18_pr + v18_l1p + v18_lh + v18_cfab + v18_ldlms),
        # Stage-1 v12: Zero-mv2 + Loop-Free <31.1KB ZERO-membar.gl Pair Fusion + Pure-Spatial G=56 k6tc16_k57_v18 (n_5m=15)
        ("tr_m2_v12",             emit_tr_m2_v12,                                                23,  ldt + cf0 + nl + ilp),
        ("tr_m4_v12_s1",          lambda n: emit_tr_m4_v12(n,  1),                               30,  ldt + cf0 + mrt),
        ("tr_m4_v12_s16",         lambda n: emit_tr_m4_v12(n, 16),                               30,  ldt + cf0 + mrt),
        ("tr_k2a12_m2_v12",       emit_tr_k2a12_m2_v12,                                          38,  ldt + cf0 + nl + ilp),
        ("tr_k4_m4_v12_s1",       lambda n: emit_tr_k4_m4_v12(n,  1),                            40,  ldt + cf0 + nl + ilp),
        ("tr_k4_m4_v12_s16",      lambda n: emit_tr_k4_m4_v12(n, 16),                            40,  ldt + cf0 + nl + ilp),
        ("tr_k6tc16_k57_v4",      emit_tr_k6tc16_k57_v18,                                        46,  v18_sb + v18_fp + v18_lsu + v18_l1p + v18_lh + v18_ldlms + v18_dce + v18_bvap + v18_cfab),
        ("tr_k57_v12_k2_ute",     emit_tr_k57_v12_k2_ute,                                        24,  ldt + cf0 + nl + ilp),
        # Stage-1 v13: 5-CTA/SM Tensor Core k2a_tc_h16 (30r, Eh>1200) + 5-CTA/SM W0+W1+pad k6_tc_h16_5cta_v13 (61r, Eh>750, K<=3)
        ("tr_k2a_tc_h16",         emit_tr_k2a_tc_h16_v13,                                        13,  ldt + cf0 + sb + ilp),
        ("tr_k6_tc_h16_5cta_v13", emit_tr_k6_tc_h16_5cta_v13,                                    23,  ldt + cf0 + ilp),
        # Stage-1 v18_final: Dual-Track B2 + node2 Merged 8 Kernels (4-Gate Certified on B2)
        ("tr_k2a_tc_h16_h4",          emit_tr_k2a_tc_h16_h4_v18,                                           13,  v18_k2a + v18_cc + v18_br + v18_fp + v18_lsu + v18_pr + v18_l1p + v18_lh),
        ("tr_k6_tc_h16_5cta_h4",      emit_tr_k6_tc_h16_5cta_h4_v18,                                       23,  v18_hs + v18_fp + v18_l1p + v18_lh + v18_ldlms),
        ("tr_step_a08_n8_v13",        emit_tr_step_a08_n8_v18,                                             68,  v18_hs + v18_fp + v18_lsu + v18_l1p + v18_lh + v18_ldlms + v18_dce + v18_bvap),
        ("tr_step_g06_n36_v13",       emit_tr_step_g06_n36_v18,                                            68,  v18_sb + v18_fp + v18_lsu + v18_l1p + v18_lh + v18_ldlms + v18_dce + v18_bvap),
        ("tr_m2_k4_m4_s1",            lambda n: emit_tr_m2_k4_m4_v16(n, False,  1, True,  True),           56,  ldt + cf0 + nl + ilp),
        ("tr_m2_k4_m4_s16",           emit_tr_m2_k4_m4_s16_v18,                                            56,  v18_sb + v18_fp + v18_lh + v18_l1p + v18_ldlms),
        ("tr_k2a12_m2_k4_m4_s1",      lambda n: emit_tr_m2_k4_m4_v16(n, True,   1, False, False),          56,  ldt + cf0 + nl + ilp),
        ("tr_k2a12_m2_k4_m4_s16",     lambda n: emit_tr_m2_k4_m4_v16(n, True,  16, False, False),          56,  ldt + cf0 + nl + ilp),
        ("tr_k2a12_m2_k4_m4_s1_pf0",  emit_tr_k2a12_m2_k4_m4_s1_pf0_v18,                                   56,  v18_sb + v18_cc + v18_fp + v18_lsu + v18_l1p),
    ]

    keep_files = set()
    for key, emitter, nargs, extra_llc in specs:
        for bad in ("-mtgpu-use-sl", "-mtgpu-enable-instr-prefetch", "-mtgpu-enable-srd", "-mtgpu-early-inline-all=0"):
            assert bad not in extra_llc, f"Forbidden llc flag {bad} on {key}"
        ir_txt, nthreads, smem = emitter(key)
        assert nthreads % 32 == 0, f"{key}: nthreads={nthreads}"
        if key in ("tr_m4_v12_s1", "tr_m4_v12_s16", "tr_k4_m4_v12_s1", "tr_k4_m4_v12_s16",
                   "tr_step_a08_n8_v13", "tr_step_g06_n36_v13",
                   "tr_m2_k4_m4_s1", "tr_m2_k4_m4_s16", "tr_k2a12_m2_k4_m4_s1", "tr_k2a12_m2_k4_m4_s16",
                   "tr_k2a12_m2_k4_m4_s1_pf0"):
            assert "readonly %scalars" not in ir_txt, f"UB: readonly %scalars in {key}"
            assert "writeonly %dfc" not in ir_txt, f"UB: writeonly %dfc in {key}"
            assert "writeonly %ro_acc" not in ir_txt, f"UB: writeonly %ro_acc in {key}"
        if key in ("tr_k2a12_m2_v12", "tr_k4_m4_v12_s1", "tr_k4_m4_v12_s16", "tr_k6tc16_k57_v4",
                   "tr_k57_v11_k3_r1_ao", "tr_k57_v11_k3_r16_ao",
                   "tr_k2a_tc_h16_h4", "tr_k6_tc_h16_5cta_h4",
                   "tr_step_a08_n8_v13", "tr_step_g06_n36_v13",
                   "tr_m2_k4_m4_s1", "tr_m2_k4_m4_s16", "tr_k2a12_m2_k4_m4_s1", "tr_k2a12_m2_k4_m4_s16",
                   "tr_k2a12_m2_k4_m4_s1_pf0"):
            assert "call void @llvm.musa.membar.gl" not in ir_txt, f"Unexpected membar.gl call in {key}"
            assert "call void @llvm.musa.fence.acq" not in ir_txt, f"Unexpected fence.acq call in {key}"
        fname = f"{key}.mubin"
        keep_files.add(fname)
        raw = compile_ir_to_mubin(
            ir_txt,
            mubin_dir / fname,
            extra_llc_args=extra_llc,
            use_default_flags=(key not in v18_raw_keys),
        )
        manifest[key] = {
            "file": fname,
            "symbol": key,
            "num_warps": nthreads // 32,
            "shared": int(smem),
            "nargs": int(nargs),
            "native": True,
        }
        print(f"  [TRAIN-V18 OK] {key:25s} warps={nthreads // 32:2d} smem={smem:5d} size={len(raw):6d} B", flush=True)

    for stale in mubin_dir.glob("*.mubin"):
        if stale.name not in keep_files:
            stale.unlink()

    (mubin_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"100% Offline CPU built {len(manifest)} training MTGPU .mubins in {time.perf_counter() - t0:.2f}s!", flush=True)
    return mubin_dir


def compile_cpp_train_engine(out_dir: Path) -> Path:
    cpp_src = HERE / "dpa4c_train_engine.cpp"
    so_out = out_dir / "libdpa4c_train.so"
    gxx = "/opt/ub/bin/g++" if os.path.exists("/opt/ub/bin/g++") else "g++"
    cmd = [
        gxx, "-O3", "-std=c++17", "-shared", "-fPIC",
        "-I/opt/ub-musa/include", "-I/usr/local/musa/include",
        str(cpp_src), "-o", str(so_out),
        "-L/usr/local/musa/lib", "-lmusart", "-ldl",
        "-Wl,-rpath,/usr/local/musa/lib",
    ]
    print("Compiling C++ training engine:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"Built {so_out} ({so_out.stat().st_size} bytes)", flush=True)
    return so_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/dev/shm/work/opt"))
    ap.add_argument("--cpp-only", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.cpp_only:
        build_all_train_mubins(args.out_dir)
    if (HERE / "dpa4c_train_engine.cpp").is_file():
        compile_cpp_train_engine(args.out_dir)


if __name__ == "__main__":
    main()
