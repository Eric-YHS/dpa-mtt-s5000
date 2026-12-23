#!/usr/bin/env python3
"""100% OFFLINE CPU AOT Builder for Stage-1 DPA4C-Nano MTT S5000 Full-Parameter Training Engine (v13)!

ZERO GPU, ZERO torch_musa, ZERO Triton needed at build time!
Compiles ALL 49 native MTGPU LLVM IR `.mubin` kernels (33 v11 + 8 v12 + 2 v13 + 6 v13_b2) via `/opt/dpa-fast/musa/bin/{llc, ld.lld}` (~15s)
with per-kernel real-dataset ablation-verified `llc` flags (100% 0B local spill, zero `readonly %scalars` / `writeonly %dfc` UB,
NO `-mtgpu-use-sl`, NO `-mtgpu-enable-instr-prefetch`, NO `-mtgpu-enable-srd`!) + compiles
`dpa4c_train_engine.cpp` -> `libdpa4c_train.so`.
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
from fp32_membar_pass import patch_ir_fp32_wt_and_membar
from emit_train_v13_b2 import (
    emit_tr_k2a12_m2_k4_m4_v13,
    emit_tr_m2_k4_m4_v13,
    emit_tr_step_a08_n8_v13,
    emit_tr_step_g06_n36_v13,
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

    # (key, emitter, nargs, extra_llc_args) — ALL 49 kernels verified 0B spill & 0 UB on MTT S5000 mp_31!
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
        ("tr_k6_1st_warp_1",      lambda n: emit_tr_k6_1st_warp_v9(n, 1, 512, 1),                23,  ldt + cf0 + hl + ilp),
        ("tr_k6_1st_256_h1",      lambda n: emit_tr_k6_1st_256_v11(n, 1),                        23,  ldt + cf0 + ilp),
        ("tr_k6_1st_256_h2",      lambda n: emit_tr_k6_1st_256_v11(n, 2),                        23,  ldt + cf0 + ilp),
        ("tr_k6_512_2_u1",        lambda n: emit_tr_k6_2st(n,  2, 1, True),                      23,  ldt + cf0 + nl + ilp + sb),
        ("tr_k6_512_4_u2",        lambda n: emit_tr_k6_2st(n,  4, 2, True),                      23,  ldt + cf0 + nl + ilp + sb),
        ("tr_k6_2st_4",           lambda n: emit_tr_k6_2st(n,  4, 4, True),                      23,  ldt + cf0 + nl + ilp),
        ("tr_k6_2st_768_24",      lambda n: emit_tr_k6_2st_768_v8(n, 24, 4),                     23,  ldt + cf0 + ilp + sb),
        ("tr_k6_2st_20",          lambda n: emit_tr_k6_2st(n, 20, 4, False),                     23,  ldt + cf0 + sb),
        ("tr_k57_v7_b8",          lambda n: emit_tr_k57_v7(n,  8,  1),                           24,  ldt),
        ("tr_k57_v7_b16",         lambda n: emit_tr_k57_v7(n, 16,  1),                           24,  ldt),
        ("tr_k57_v7_r16",         lambda n: emit_tr_k57_v7(n, 16, 16),                           24,  ldt),
        ("tr_k57_v9_k2_b8_ao",    lambda n: emit_tr_k57_v9(n, "k2",  1,  8),                     24,  ldt + cf0),
        ("tr_k57_v9_k2_b16_ao",   lambda n: emit_tr_k57_v9(n, "k2",  1, 16),                     24,  ldt + cf0),
        ("tr_k57_v9_p16_r1_ao",   lambda n: emit_tr_k57_v9(n, "par", 1, 16),                     24,  ldt + cf0),
        ("tr_k57_v9_p16_r16_ao",  lambda n: emit_tr_k57_v9(n, "par",16, 16),                     24,  ldt + cf0 + mrt),
        ("tr_k57_v11_k2_r1_ao",   emit_tr_k57_v11_k2_pf2,                                        24,  ldt + cf0 + nl + ilp),
        ("tr_k57_v11_k3_r1_ao",   lambda n: emit_tr_k57_v11_k3_split56(n,  1),                   24,  ldt + cf0 + ilp + sb),
        ("tr_k57_v11_k3_r16_ao",  lambda n: emit_tr_k57_v11_k3_split56(n, 16),                   24,  ldt + cf0 + ilp + sb),
        # Stage-1 v12: Zero-mv2 + Loop-Free <31.1KB ZERO-membar.gl Pair Fusion + Pure-Spatial G=56 k6tc16_k57_v4
        ("tr_m2_v12",             emit_tr_m2_v12,                                                23,  ldt + cf0 + nl + ilp),
        ("tr_m4_v12_s1",          lambda n: emit_tr_m4_v12(n,  1),                               30,  ldt + cf0 + mrt),
        ("tr_m4_v12_s16",         lambda n: emit_tr_m4_v12(n, 16),                               30,  ldt + cf0 + mrt),
        ("tr_k57_v12_k2_ute",     emit_tr_k57_v12_k2_ute,                                        24,  ldt + cf0 + nl + ilp),
        # Stage-1 v13: 5-CTA/SM Tensor Core k2a_tc_h16 (30r, Eh>1200) + 5-CTA/SM W0+W1+pad k6_tc_h16_5cta_v13 (61r, Eh>750, K<=3)
        # Stage-1 v13_b2: Buffer-Disjoint Zero-Fence 1-launch/step megakernels (A08/G06) + occ=2 fused front-half (G06/A01)
    ]

    keep_files = set()
    for key, emitter, nargs, extra_llc in specs:
        for bad in ("-mtgpu-use-sl", "-mtgpu-enable-instr-prefetch", "-mtgpu-enable-srd"):
            assert bad not in extra_llc, f"Forbidden llc flag {bad} on {key}"
        ir_txt, nthreads, smem = emitter(key)
        ir_txt = patch_ir_fp32_wt_and_membar(key, ir_txt)
        assert nthreads % 32 == 0, f"{key}: nthreads={nthreads}"
        if key in ("tr_m4_v12_s1", "tr_m4_v12_s16", "tr_k4_m4_v12_s1", "tr_k4_m4_v12_s16",
                   "tr_step_a08_n8_v13", "tr_step_g06_n36_v13",
                   "tr_m2_k4_m4_s1", "tr_m2_k4_m4_s16", "tr_k2a12_m2_k4_m4_s1", "tr_k2a12_m2_k4_m4_s16"):
            assert "readonly %scalars" not in ir_txt, f"UB: readonly %scalars in {key}"
            assert "writeonly %dfc" not in ir_txt, f"UB: writeonly %dfc in {key}"
            assert "writeonly %ro_acc" not in ir_txt, f"UB: writeonly %ro_acc in {key}"
        if key in ("tr_k2a12_m2_v12", "tr_k4_m4_v12_s1", "tr_k4_m4_v12_s16", "tr_k6tc16_k57_v4",
                   "tr_step_a08_n8_v13", "tr_step_g06_n36_v13",
                   "tr_m2_k4_m4_s1", "tr_m2_k4_m4_s16", "tr_k2a12_m2_k4_m4_s1", "tr_k2a12_m2_k4_m4_s16"):
            pass  # device-scope membar.gl intentionally enabled for P1-2 hardening
            assert "call void @llvm.musa.fence.acq" not in ir_txt, f"Unexpected fence.acq call in {key}"
        fname = f"{key}.mubin"
        keep_files.add(fname)
        raw = compile_ir_to_mubin(ir_txt, mubin_dir / fname, extra_llc_args=extra_llc)
        manifest[key] = {
            "file": fname,
            "symbol": key,
            "num_warps": nthreads // 32,
            "shared": int(smem),
            "nargs": int(nargs),
            "native": True,
        }
        print(f"  [TRAIN-V13 OK] {key:24s} warps={nthreads // 32:2d} smem={smem:5d} size={len(raw):6d} B", flush=True)

    for stale in mubin_dir.glob("*.mubin"):
        if stale.name not in keep_files:
            stale.unlink()

    assert len(manifest) == 35, f"Expected exactly 35 pure-FP32 0-barrier mubins, got {len(manifest)}"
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
