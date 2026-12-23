#!/usr/bin/env python3
"""100% OFFLINE CPU AOT Builder for Stage-2 DPA4C-Nano MTT S5000 Inference Engine!

ZERO GPU, ZERO torch_musa, ZERO Triton needed at build time!
Compiles ALL 39 native MTGPU LLVM IR `.mubin` kernels via `/opt/dpa-fast/musa/bin/{llc, ld.lld}` (~8s)
+ compiles `dpa4c_infer_engine.cpp` -> `libdpa4c_infer.so` via `/opt/ub/bin/g++` (~1.5s).

Usage:
  python3 build_infer_engine.py --out-dir /dev/shm/work/opt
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
from emit_fit_ultra_mubin import (
    emit_fit_ks4_m16_ir,
    emit_fit_ks16_v4_m4_ir,
    emit_fit_ks_shfl_sram_ir,
)
from emit_fit_rob_shfl_mubin import (
    emit_rof_fit_rob_ks_shfl_sram_ir,
    emit_roba_shfl_standalone_ir,
    emit_rof_shfl_standalone_ir,
)
from emit_infer_par import (
    emit_roba_lr_standalone_ir,
)
from emit_infer_v5 import (
    emit_p1_nat_gtilde_ir,
    emit_p2s_gtilde_nostash_ir,
    emit_p2s_v6_ir,
    emit_step2_nh_lb_v2_ir,
    emit_step2_nh_step1_1pass_v2_ir,
)
from emit_infer_v8 import (
    emit_integ_coop_ir,
    emit_p1_v8_wb_ir,
    emit_p2s_v8_cr_ir,
    emit_rfr_m16_v8_soa_ir,
    emit_sup_m16_v8_soa_ir,
    emit_sup_m4_v8_soa_ir,
    emit_sup_m8_v8_soa_ir,
)
from emit_infer_v9 import (
    add_invariant_load_md,
    add_minsize_attr,
    add_optsize_attr,
    emit_cond_nbr_cc2_4_ir,
    emit_cond_nbr_cc2_s4_ir,
    emit_cond_nbr_mask_ir,
    emit_cond_wrap_bin_fast_ir,
    emit_integ_1p_early_prepos_ir,
    emit_integ_1p_pb_ir,
    emit_integ_1p_v10_fast_ir,
    emit_integ_coop_prepos_ir,
    emit_integ_coop_prepos_zcc_ir,
    emit_integ_coop_v10_ir,
    emit_integ_coop_v10_zcc_ir,
    emit_p1_v16_bt_ir,
    emit_p1_v17_lr_ir,
    emit_p1_v18_1p_ir,
    emit_p1_v20_l2a64_ir,
    emit_p1_v26_fi32_ir,
    emit_p1_v29_a32_k2_ir,
    emit_p2s_v18_dl_ir,
    patch_rev_horner,
    patch_sup_cell_mode,
    emit_p2s_v11_jit_ir,
    emit_p2s_v14_dual_bst4_ir,
    emit_p2s_v15_pf_ir,
    emit_p2s_v16_trim_ir,
    emit_rfr_m16_1x4_ks1_ir,
    emit_rfr_v16_vec_silu_ir,
    emit_rfr_v17_fprep_ir,
    emit_sup_m12_16_flex_ir,
    emit_sup_m12_2g_t4_bi32_ir,
    emit_sup_m12_2g_t4_ir,
    emit_sup_m16_s_k2_ir,
    emit_sup_m16_v16_ir,
    emit_sup_m4_v12_stg4_ir,
    patch_kill_p1_src012,
    patch_p2s_vector_film,
    patch_pf_lds2,
    patch_rfr_b0_skip9w,
    patch_rfr_kill_silu_src012,
    patch_rfr_trim_rof_roba,
    patch_sup16_del_rf0_racefree,
    patch_sup16_noself_ir,
    patch_sup4_b0_skip9w,
    patch_sup4_del_rf0_sync,
    patch_sup4_noself_ir,
    patch_sup4_p1_t4,
    patch_sup_i32_sel,
    patch_sup_m12_ha_c3,
    patch_sup_trim_roba_g4,
)
from emit_readout_mubin import emit_readout_bwd_4t_ir, emit_readout_fwd_ir
from emit_pass12_mubin import emit_pass1_ir, emit_pass1_split_ir, emit_pass2_sym_ir
from emit_md_native_mubin import (
    emit_apply_vscale_ir,
    emit_f64_to_f32_ir,
    emit_nh_chain_ir,
    emit_step1_f4_ir,
    emit_step2_ke_ir,
    emit_step2_nh_step1_nospill_ir,
    emit_sync_pos_to_p64_ir,
)
from emit_nbr_cond_mubin import (
    emit_cond_clear_reb_ir,
    emit_cond_nbr_cell_sram_ir,
    emit_cond_nbr_direct_ir,
    emit_cond_wrap_bin_ir,
    emit_cond_zero_i32_ir,
    emit_fp64_sum1_ir,
    emit_fp64_sum2_ir,
)
from emit_infer_v19 import (
    apply_fastmath_preset,
    build_sup_m12_16_flex_fm,
    build_sup_m12_16_flex_scatter_reg_fm,
    build_sup_m12_2g_t4_fm,
    build_sup_m16_s_k2_fm,
    emit_f32_to_f64_ir,
    emit_integ_1p_v19_ir,
    emit_integ_coop_fast_v19_b32_ir,
    emit_integ_coop_fast_v19_ir,
    emit_p1_v20_l_ultra_ir,
    emit_p2s_v16_trim_ext_ir,
    emit_p2s_v18_dl_mw_ir,
    emit_rfr_fp16x6_m32_ir,
    emit_sup_m4_3grp_v20_ir,
    patch_vscale_to_mul_bst4,
    scalarize_bst4_src12,
)
from emit_infer_v21 import (
    emit_v21_integ_coop_b64_ir,
    emit_v21_p1_l_a32_ir,
    emit_v21_p2s_early_ir,
    emit_v21_p2s_simd2p_ir,
    emit_v21_sup_flex_u6p2_ir,
    emit_v21_sup_ks2_pack_ir,
    emit_v21_sup_m12_rot_ir,
    emit_v21_sup_m4_ir,
)
from emit_infer_v22 import (
    audit_v22_ir,
    emit_v22_ks2_xrot_ir,
    emit_v22_p2s_s2p_e8_nmin_ir,
    emit_v22_p2s_trim_e16_r32_ir,
)


def build_all_native_mubins(out_dir: Path) -> Path:
    mubin_dir = out_dir / "mubins"
    mubin_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    manifest = {}

    # Per-kernel verified MTGPU llc scheduling flags (NEVER use -mtgpu-use-sl, -mtgpu-enable-instr-prefetch, or -mtgpu-enable-srd!)
    TINY_EX = ("-mtgpu-tiny-offset-hint",)
    TINY_PM_EX = TINY_EX + ("-enable-post-misched",)
    BAR_LSU_EX = ("-mtgpu-enable-sync-use-barrier", "-mtgpu-enable-lsu-imm-offset")
    LSOPT_EX = ("-mtgpu-load-store-opt",)
    LSOPT_T_EX = ("-mtgpu-load-store-opt", "-mtgpu-tiny-offset-hint")
    LSOPT_T_PM_EX = LSOPT_T_EX + ("-enable-post-misched",)
    LSOPT_R_EX = LSOPT_T_EX + ("-mtgpu-reorder-scheduling",)
    LSOPT_RT_EX = ("-mtgpu-load-store-opt", "-mtgpu-reorder-scheduling", "-mtgpu-sap-reorder-scheduling", "-mtgpu-tiny-offset-hint")
    LS_REORD_EX = ("-mtgpu-load-store-opt", "-mtgpu-reorder-scheduling", "-mtgpu-sap-reorder-scheduling", "-mtgpu-combine-fadd-with-burst")
    LS_REORD_T_EX = LS_REORD_EX + TINY_EX
    LS_REORD_T_PM_EX = LS_REORD_T_EX + ("-enable-post-misched",)
    ALL4_R_EX = LS_REORD_T_PM_EX + BAR_LSU_EX + ("-enable-mtgpu-int64-src2-opt",)
    CF0_EX = ("-mtgpu-control-flow-mode=0",)
    MAX_ILP_EX = ("-mtgpu-enable-max-ilp-scheduling-strategy",)
    I64_EX = ("-enable-mtgpu-int64-src2-opt",)
    FL_NBR_EX = LSOPT_T_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX + I64_EX
    FL_P2S_EX = LS_REORD_T_EX + BAR_LSU_EX + CF0_EX + I64_EX
    FL_P2S_R_EX = LSOPT_R_EX + ("-mtgpu-combine-fadd-with-burst",) + BAR_LSU_EX + CF0_EX + I64_EX
    FL_P2S_V16_PM = LSOPT_T_PM_EX + BAR_LSU_EX + CF0_EX + I64_EX
    FL_P2S_V16_REX = LS_REORD_EX + BAR_LSU_EX + CF0_EX + I64_EX
    FL_I_ILP_EX = LSOPT_T_PM_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX
    L1P_LH_EX = ("-mtgpu-enable-const-ld-L1-persist", "-mtgpu-enable-load-hidden")
    MRT_EX = ("-mtgpu-enchanced-minreg-schedule=1",)
    FL_SUP_V19 = LSOPT_T_PM_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX + I64_EX
    FL_SUP_REO = LS_REORD_T_PM_EX + BAR_LSU_EX + CF0_EX + I64_EX
    FL_P1_W15 = LSOPT_RT_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX + I64_EX
    FL_P2S_L1P = LSOPT_T_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX + I64_EX + L1P_LH_EX
    FL_FP16X6 = LSOPT_T_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX + I64_EX + L1P_LH_EX + MRT_EX
    FL_COOP_FAST_NB = LSOPT_T_PM_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX

    FORBIDDEN_LLC_FLAGS = (
        "-mtgpu-use-sl",
        "-mtgpu-enable-instr-prefetch",
        "-mtgpu-enable-srd",
        "-mtgpu-early-inline-all=0",
    )

    def add_nat(key: str, ir_txt: str, nthreads: int, smem: int, nargs: int, extra_llc: tuple[str, ...] = (), use_br: bool = True):
        assert nthreads % 32 == 0
        for fl_a in extra_llc:
            for bad_fl in FORBIDDEN_LLC_FLAGS:
                assert bad_fl not in fl_a, f"Forbidden llc flag {fl_a} on {key}"
        # Eliminate LLVM UB `writeonly %force` on ANY kernel using `atomicrmw fadd` (including read-only legacy emitters!)
        if "atomicrmw fadd" in ir_txt and "writeonly %force" in ir_txt:
            ir_txt = ir_txt.replace("writeonly %force", "%force")
        fname = f"{key}.mubin"
        if use_br:
            compile_ir_to_mubin(ir_txt, mubin_dir / fname, extra_llc_args=extra_llc, use_default_flags=True)
        else:
            clean = tuple(
                a for a in extra_llc
                if not a.startswith("-mtgpu-combine-fop-instr")
                and not a.startswith("-mtgpu-combine-instr-with-burst")
                and not a.startswith("-mtgpu-enable-const-calc")
            )
            compile_ir_to_mubin(
                ir_txt, mubin_dir / fname,
                extra_llc_args=("-mtgpu-enable-const-calc=1", "-mtgpu-combine-fop-instr=1") + clean,
                use_default_flags=False,
            )
        manifest[key] = {
            "file": fname,
            "symbol": key,
            "num_warps": nthreads // 32,
            "shared": int(smem),
            "nargs": int(nargs),
            "native": True,
        }
        print(f"  [NATIVE OK] {key:26s} warps={nthreads // 32:2d} smem={smem:5d} args={nargs:2d}", flush=True)

    # 1. Fitting MLP (active production & SP/NVE kernels only!)
    for ce in (False, True):
        key = f"fit_ks16_v4_m4_{'e' if ce else 'noe'}"
        ir_txt, nth, sm = emit_fit_ks16_v4_m4_ir(key, compute_e=ce)
        add_nat(key, ir_txt, nth, sm, 17)
        key16 = f"fit_ks4_m16_{'e' if ce else 'noe'}"
        ir_txt, nth, sm = emit_fit_ks4_m16_ir(key16, compute_e=ce)
        add_nat(key16, ir_txt, nth, sm, 17)
    ir_k4mg, nth, sm = emit_fit_ks_shfl_sram_ir("fit_ks4_mg_m16_u3_sram", M=16, K_SPLIT=4, unroll=3, mg_inner=True)
    add_nat("fit_ks4_mg_m16_u3_sram", ir_k4mg, nth, sm, 17)

    # 1b. Stage-2 v17 All-9-Scale Zero-Spill Production Kernels (strict IEEE FP32, guarded no-self & i32, 0 UB!):
    PM_EX = ("-enable-post-misched",)
    for kn, u72, u96, pw, rr, ns, do_drf, do_t4, do_n012, do_b0s, do_inv, i32m, fl in (
        ("sup_m4_ks8_u9_12_g06s_ns", 9, 12, 1, True,  True,  True,  True,  True,  True,  True,  "full", LS_REORD_T_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX),
        ("sup_m4_ks8_u9_12_g06s",    9, 12, 1, True,  False, True,  True,  True,  True,  True,  "full", LS_REORD_T_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX),
        ("sup_m4_ks8_u9_12_a08s",    9, 12, 1, True,  False, True,  True,  True,  False, True,  "full", LS_REORD_T_PM_EX + BAR_LSU_EX + CF0_EX + I64_EX),
        ("sup_m4_ks8_u9_12_ec_ns",   9, 12, 1, False, True,  True,  True,  True,  False, True,  "full", LS_REORD_T_PM_EX + BAR_LSU_EX + CF0_EX + I64_EX),
        ("sup_m4_ks8_u9_12_ec",      9, 12, 1, False, False, True,  True,  True,  False, True,  "full", LS_REORD_T_PM_EX + BAR_LSU_EX + CF0_EX + I64_EX),
        ("sup_m4_ks8_u3_4_rr_ns",    9, 6,  4, True,  True,  True,  False, False, True,  True,  "j",    LSOPT_RT_EX + BAR_LSU_EX + CF0_EX + PM_EX),
        ("sup_m4_ks8_u3_4_rr_ec",    9, 6,  4, True,  False, True,  False, False, True,  True,  "j",    LSOPT_RT_EX + BAR_LSU_EX + CF0_EX + PM_EX),
    ):
        ir_k, nth, sm = emit_sup_m4_v12_stg4_ir(kn, u72=u72, u96=u96, pf_w=pw, reg_res=rr)
        if ns:
            ir_k = patch_sup4_noself_ir(ir_k)
        if do_drf:
            ir_k = patch_sup_trim_roba_g4(patch_sup4_del_rf0_sync(ir_k), 4, 960, 1344, 704, 366)
        if do_t4:
            ir_k = patch_sup4_p1_t4(ir_k)
        if do_n012:
            ir_k = patch_kill_p1_src012(ir_k)
        if do_b0s:
            ir_k = patch_sup4_b0_skip9w(ir_k)
        if i32m != "none":
            ir_k = patch_sup_i32_sel(ir_k, i32m)
        if do_inv:
            ir_k = add_invariant_load_md(ir_k)
        add_nat(kn, add_optsize_attr(ir_k), nth, sm, 31, fl)

    for kn, ns in (("sup_m12_2g_t4_ns", True), ("sup_m12_2g_t4_ec", False)):
        ir_k, nth, sm = build_sup_m12_2g_t4_fm(kn, cell_mode="full", no_self=ns, opt_attr="opt", fastmath="safe_cr")
        add_nat(kn, ir_k, nth, sm, 31, LS_REORD_T_PM_EX + BAR_LSU_EX + CF0_EX + I64_EX)
    for kn, ns in (("sup_m12_16_flex_ns", True), ("sup_m12_16_flex_ec", False)):
        ir_k, nth, sm = emit_sup_m12_16_flex_ir(kn, use_t4=True, u72=6, u96=6, pf_w=3, pf_x=3, no_self=ns, branch_mlp=True)
        ir_k = patch_sup_i32_sel(patch_rfr_kill_silu_src012(patch_kill_p1_src012(ir_k)), "full")  # N<=2688 & N*CAP<256M guarded in C++!
        add_nat(kn, add_minsize_attr(add_invariant_load_md(ir_k)), nth, sm, 31, LSOPT_T_PM_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX + I64_EX)
    for kn, ns in (("sup_m16_ns_4x4_u6_6_ns", True), ("sup_m16_ns_4x4_u6_6_ec", False)):
        ir_k, nth, sm = emit_sup_m16_v16_ir(kn, split_s0=False, u72=6, u96=6, pf_w=3, pf_x=0)
        if ns:
            ir_k = patch_sup16_noself_ir(ir_k)
        ir_k = patch_sup_trim_roba_g4(patch_sup16_del_rf0_racefree(ir_k), 16, 2240, 3776, 1216, 366)
        add_nat(kn, add_optsize_attr(add_invariant_load_md(ir_k)), nth, sm, 31, LS_REORD_T_EX + BAR_LSU_EX + CF0_EX + I64_EX)
    for kn, ns in (("sup_m16_s_k2_ns", True), ("sup_m16_s_k2_ec", False)):
        ir_k, nth, sm = emit_sup_m16_s_k2_ir(kn, no_self=ns)
        ir_k = patch_sup_i32_sel(patch_rfr_kill_silu_src012(ir_k), "full")  # N*CAP<256M guarded in C++!
        add_nat(kn, add_minsize_attr(add_invariant_load_md(ir_k)), nth, sm, 31, LS_REORD_T_PM_EX + BAR_LSU_EX + CF0_EX + I64_EX)
    for kn, ns in (("sup_m16_s_4x4_u3_3_ns", True), ("sup_m16_s_4x4_u3_3_ec", False)):
        ir_k, nth, sm = emit_sup_m16_v16_ir(kn, split_s0=True, u72=3, u96=4, pf_w=2, pf_x=2)
        if ns:
            ir_k = patch_sup16_noself_ir(ir_k)
        ir_k = patch_pf_lds2(patch_sup_trim_roba_g4(patch_sup16_del_rf0_racefree(ir_k), 16, 2240, 3776, 1216, 366))
        add_nat(kn, add_optsize_attr(add_invariant_load_md(ir_k)), nth, sm, 31, LSOPT_T_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX + I64_EX)

    ir_k, nth, sm = emit_rfr_v17_fprep_ir("rfr_v16_bt")
    ir_k = patch_rfr_kill_silu_src012(patch_rfr_b0_skip9w(patch_rfr_trim_rof_roba(ir_k)))
    add_nat("rfr_v16_bt", add_minsize_attr(add_invariant_load_md(ir_k)), nth, sm, 21, LSOPT_T_PM_EX + CF0_EX + BAR_LSU_EX + I64_EX)
    ir_k, nth, sm = emit_rfr_v17_fprep_ir("rfr_v16_bt_bopt")
    ir_k = patch_rfr_kill_silu_src012(patch_rfr_b0_skip9w(patch_rfr_trim_rof_roba(ir_k)))
    add_nat("rfr_v16_bt_bopt", add_minsize_attr(add_invariant_load_md(ir_k)), nth, sm, 21, LSOPT_T_PM_EX + CF0_EX + BAR_LSU_EX + I64_EX)
    ir_k, nth, sm = emit_rfr_v16_vec_silu_ir("rfr_m16_4x4_ks4_u3_3", block_tiled=False)
    add_nat("rfr_m16_4x4_ks4_u3_3", ir_k, nth, sm, 21, LSOPT_T_PM_EX)
    ir_k, nth, sm = emit_rfr_m16_1x4_ks1_ir("rfr_1x4_ks1_u8p2", unroll=8, pf_w=2)
    add_nat("rfr_1x4_ks1_u8p2", ir_k, nth, sm, 21, TINY_EX)

    FL_P1_V20_EX = LSOPT_RT_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX + I64_EX
    # Stage-2 v16 Bit-Exact 149r/0B/6b/SM Software-Pipelined 32-bit Indexed Pass-1 (`A01-L -5.94 us`, `A08-L -5.11 us`!):
    for kn, ns in (("p1_v26_fi32_ns", True), ("p1_v26_fi32_rc", False)):
        ir_k, nth, sm = emit_p1_v26_fi32_ir(kn, no_self=ns, trim_lvl=2)
        add_nat(kn, add_minsize_attr(add_invariant_load_md(ir_k)), nth, sm, 15, FL_P1_V20_EX)
    for kn, vn, ns, use_opt in (
        ("p1_v20_l2a64_vec_ns", True,  True,  True),
        ("p1_v20_l2a64_vec_rc", True,  False, True),
        ("p1_v20_l2a64_str_ns", False, True,  False),
        ("p1_v20_l2a64_str_rc", False, False, False),
    ):
        ir_k, nth, sm = emit_p1_v20_l2a64_ir(kn, lanes=2, apb=64, kway=4, vec_nbr=vn, no_self=ns)
        ir_k = add_invariant_load_md(ir_k)
        if use_opt:
            ir_k = add_optsize_attr(ir_k)
        add_nat(kn, ir_k, nth, sm, 15, FL_P1_V20_EX)
    for kn, ns in (("p1_v16_bt_ns", True), ("p1_v16_bt_rc", False)):
        ir_k, nth, sm = emit_p1_v18_1p_ir(kn, lanes=8, apb=16, no_self=ns)
        add_nat(kn, add_optsize_attr(add_invariant_load_md(ir_k)), nth, sm, 15, FL_P1_V20_EX)
    ir_k, nth, sm = emit_p1_v16_bt_ir("p1_v10_ec_cs_ls", no_self=False, block_tiled=False)
    add_nat("p1_v10_ec_cs_ls", ir_k, nth, sm, 15, ALL4_R_EX)

    for kn, es, noz, nb, bt, vf, fl_p2 in (
        ("p2s_v14_dual_e32_noz", 32, True,  False, 128, True,  FL_P2S_R_EX),
        ("p2s_v14_256_e32_rc",   32, False, False, 256, False, FL_P2S_EX),
        ("p2s_v14_dual_e16_rc",  16, False, False, 128, True,  FL_P2S_R_EX),
        ("p2s_v14_dual_e16_noz", 16, True,  False, 128, True,  FL_P2S_R_EX),
        ("p2s_v14_dual_e16_nb",  16, True,  True,  128, True,  FL_P2S_R_EX),
        ("p2s_v14_dual_e8_rc",   8,  False, False, 128, True,  FL_P2S_EX),
        ("p2s_v14_dual_e8_nb",   8,  True,  True,  128, True,  FL_P2S_EX),
        ("p2s_v14_dual_e4_rc",   4,  False, False, 128, True,  FL_P2S_EX),
        ("p2s_v14_dual_e4_nb",   4,  True,  True,  128, True,  FL_P2S_EX),
    ):
        ir_k, nth, sm = emit_p2s_v14_dual_bst4_ir(kn, e_split=es, noz=noz, skip_self_br=nb, block_threads=bt)
        if vf:
            ir_k = patch_p2s_vector_film(ir_k)
        add_nat(kn, add_optsize_attr(add_invariant_load_md(ir_k)), nth, sm, 13, fl_p2)
    # Stage-2 v15 `i64` fallback Pass-2 for gigantic systems (`N * CAP >= 256M`):
    for kn, nb in (("p2s_v15_pf_e4_nb", True), ("p2s_v15_pf_e4_rc", False)):
        ir_k, nth, sm = emit_p2s_v15_pf_ir(kn, e_split=4, skip_self_br=nb, block_threads=128)
        ir_k = patch_p2s_vector_film(ir_k)
        add_nat(kn, add_optsize_attr(add_invariant_load_md(ir_k)), nth, sm, 13, FL_P2S_EX)
    # Stage-2 v19 All-9-Scale + Thin-Slab Guarded Pass-2 (Rule #4 FP32 fast-math, 0B spill, zero UB!):
    for kn, es, nb, ri32, ilv, fm_p, fl_v16 in (
        ("p2s_v16_trim_e4_nb",  4,  True,  False, True,  "safe_c",  FL_P2S_V16_PM + L1P_LH_EX),
        ("p2s_v16_trim_e4_rc",  4,  False, False, True,  "safe_c",  FL_P2S_V16_PM + L1P_LH_EX),
        ("p2s_v16_trim_e8_nb",  8,  True,  False, True,  "safe_cr", FL_P2S_V16_REX),
        ("p2s_v16_trim_e8_rc",  8,  False, False, True,  "safe_cr", FL_P2S_V16_REX),
        ("p2s_v16_trim_e16_nb", 16, True,  False, True,  "safe_c",  FL_P2S_V16_REX + L1P_LH_EX),
        ("p2s_v16_trim_e16_rc", 16, False, False, True,  "safe_c",  FL_P2S_V16_REX + L1P_LH_EX),
        ("p2s_v16_trim_e32_nb", 32, True,  True,  True,  "safe_cr", FL_P2S_EX),
        ("p2s_v16_trim_e32_rc", 32, False, True,  True,  "safe_cr", FL_P2S_EX),
        ("p2s_v16_b32_e16_nb",  16, True,  True,  True,  "safe_c",  FL_P2S_EX),
        ("p2s_v16_b32_e16_rc",  16, False, True,  True,  "safe_c",  FL_P2S_EX),
    ):
        ir_k, nth, sm = emit_p2s_v16_trim_ir(kn, e_split=es, skip_self_br=nb, row_i32=ri32, block_threads=128, interleave_j=ilv)
        ir_k = apply_fastmath_preset(add_optsize_attr(add_invariant_load_md(ir_k)), fm_p)
        add_nat(kn, ir_k, nth, sm, 13, fl_v16)
    # Safe `!has_t4` fallback Pass-2 kernels (`sp_gtilde` & `pf_packed`, 0B spill):
    ir_k, nth, sm = emit_p2s_v11_jit_ir("p2s_v11_jit_128_e16", e_split=16, use_bst4=False)
    add_nat("p2s_v11_jit_128_e16", ir_k, nth, sm, 13, LSOPT_RT_EX)
    ir_k, nth, sm = emit_p2s_v11_jit_ir("p2s_v11_jit_128_e8", e_split=8, use_bst4=False)
    add_nat("p2s_v11_jit_128_e8", ir_k, nth, sm, 13, LSOPT_T_EX)
    ir_k, nth, sm = emit_p2s_v11_jit_ir("p2s_v11_jit_128_e4", e_split=4, use_bst4=False)
    add_nat("p2s_v11_jit_128_e4", ir_k, nth, sm, 13, LSOPT_EX)

    # 2. Native Zero-Spill Readout Forward & Standalone Low-Reg ROBA (`roba_lr_32` for A01-L/A08-L!)
    for bn in (64, 128):
        key = f"rof_nat_{bn}"
        ir_txt, nth, sm = emit_readout_fwd_ir(key, block_n=bn)
        add_nat(key, ir_txt, nth, sm, 10)
    ir_rfs32, nth, sm = emit_rof_shfl_standalone_ir("rof_shfl_32", block_atoms=32)
    add_nat("rof_shfl_32", ir_rfs32, nth, sm, 10)
    ir_rbl32, nth, sm = emit_roba_lr_standalone_ir("roba_lr_32", block_atoms=32)
    add_nat("roba_lr_32", ir_rbl32, nth, sm, 8)
    ir_rb4, nth, sm = emit_readout_bwd_4t_ir("roba_nat_4t", block_atoms=64)
    add_nat("roba_nat_4t", ir_rb4, nth, sm, 8)

    # 3. Native Pass 1 & Factored `sp_gtilde` Pass 2 (SP/NVE & K>4 fallback kernels):
    for es in (8, 16, 32):
        key1 = f"p1_nat_e{es}_f32"
        ir1, nth1, sm1 = emit_pass1_ir(key1, es, use_f64=False, sp_in_smem=False, compact_act_half=True)
        add_nat(key1, ir1, nth1, sm1, 14)
    for es in (4, 8, 16, 32):
        key2 = f"p2s_gtilde_nostash_e{es}"
        ir2, nth2, sm2 = emit_p2s_gtilde_nostash_ir(key2, es)
        add_nat(key2, ir2, nth2, sm2, 14)

    ir1_64, nth1_64, sm1_64 = emit_pass1_ir("p1_nat_e8_f64", 8, use_f64=True, sp_in_smem=False)
    add_nat("p1_nat_e8_f64", ir1_64, nth1_64, sm1_64, 15)
    for es in (8, 16):
        k2_64 = f"p2s_nat_e{es}_f64_novir"
        ir2, nth2, sm2 = emit_pass2_sym_ir(k2_64, es, use_f64=True, compute_virial=False, sp_in_smem=False)
        add_nat(k2_64, ir2, nth2, sm2, 17)
        k2_64v = f"p2s_nat_e{es}_f64_vir"
        ir2v, nth2v, sm2v = emit_pass2_sym_ir(k2_64v, es, use_f64=True, compute_virial=True, sp_in_smem=False)
        add_nat(k2_64v, ir2v, nth2v, sm2v, 17)

    # 4. Native FP64 MD Integrator + :v5 Warp-Shfl Zero-Spill 1-Pass & 62-reg 2x-Occ Last-Block NH Thermostat
    ir_s1n, nth, sm = emit_step1_f4_ir("nh_step1_nat", is_nvt=True, block_n=128, force_f32=False)
    add_nat("nh_step1_nat", ir_s1n, nth, sm, 16)
    ir_s1nf128, nth, sm = emit_step1_f4_ir("nh_step1_f32f_128", is_nvt=True, block_n=128, force_f32=True)
    add_nat("nh_step1_f32f_128", ir_s1nf128, nth, sm, 16)
    ir_s1nf128_nc, nth, sm = emit_step1_f4_ir("nh_step1_f32f_128_nc", is_nvt=True, block_n=128, force_f32=True, do_skin_check=False)
    add_nat("nh_step1_f32f_128_nc", ir_s1nf128_nc, nth, sm, 16)
    ir_s1nf256, nth, sm = emit_step1_f4_ir("nh_step1_f32f_256", is_nvt=True, block_n=256, force_f32=True)
    add_nat("nh_step1_f32f_256", ir_s1nf256, nth, sm, 16)
    ir_s1nf256_nc, nth, sm = emit_step1_f4_ir("nh_step1_f32f_256_nc", is_nvt=True, block_n=256, force_f32=True, do_skin_check=False)
    add_nat("nh_step1_f32f_256_nc", ir_s1nf256_nc, nth, sm, 16)
    ir_s1v, nth, sm = emit_step1_f4_ir("verlet_step1_nat", is_nvt=False, block_n=128, force_f32=False)
    add_nat("verlet_step1_nat", ir_s1v, nth, sm, 16)
    ir_s2, nth, sm = emit_step2_ke_ir("verlet_step2_nat", block_n=128, force_f32=False)
    add_nat("verlet_step2_nat", ir_s2, nth, sm, 7)
    ir_s2lb128, nth, sm = emit_step2_nh_lb_v2_ir("verlet_step2_nh_lb_v2_128", block_n=128)
    add_nat("verlet_step2_nh_lb_v2_128", ir_s2lb128, nth, sm, 14)
    ir_s2lb256, nth, sm = emit_step2_nh_lb_v2_ir("verlet_step2_nh_lb_v2_256", block_n=256)
    add_nat("verlet_step2_nh_lb_v2_256", ir_s2lb256, nth, sm, 14)
    ir_nh, nth, sm = emit_nh_chain_ir("nh_chain_nat")
    add_nat("nh_chain_nat", ir_nh, nth, sm, 10)
    ir_av, nth, sm = emit_apply_vscale_ir("apply_vscale_nat", block_n=128)
    add_nat("apply_vscale_nat", ir_av, nth, sm, 3)
    ir_fs256, nth, sm = emit_integ_1p_v19_ir("integ_1p_256_v2", block_n=256, do_skin_check=True, clear_reb_pb=False, defer_pos_fz=False, idle_tail=True)
    add_nat("integ_1p_256_v2", add_optsize_attr(ir_fs256), nth, sm, 23, FL_I_ILP_EX)
    ir_fs256_nc, nth, sm = emit_integ_1p_v19_ir("integ_1p_256_nc", block_n=256, do_skin_check=False, clear_reb_pb=True, defer_pos_fz=False, idle_tail=True)
    add_nat("integ_1p_256_nc", add_optsize_attr(ir_fs256_nc), nth, sm, 23, FL_I_ILP_EX)
    ir_fs1024, nth, sm = emit_integ_1p_v19_ir("integ_1p_1024_v2", block_n=1024, do_skin_check=True, clear_reb_pb=False, defer_pos_fz=False, idle_tail=True)
    add_nat("integ_1p_1024_v2", add_optsize_attr(ir_fs1024), nth, sm, 23, FL_I_ILP_EX)
    ir_fs1024_nc, nth, sm = emit_integ_1p_v19_ir("integ_1p_1024_nc", block_n=1024, do_skin_check=False, clear_reb_pb=True, defer_pos_fz=False, idle_tail=True)
    add_nat("integ_1p_1024_nc", add_optsize_attr(ir_fs1024_nc), nth, sm, 23, FL_I_ILP_EX)
    for bn_c in (64, 96, 288, 320, 352, 512):
        kc_sc = f"integ_coop_v10_{bn_c}_sc"
        ir_sc, nth, sm = emit_integ_coop_prepos_ir(kc_sc, block_n=bn_c, do_skin_check=True, clear_reb_pb=False)
        add_nat(kc_sc, add_optsize_attr(ir_sc), nth, sm, 21, FL_I_ILP_EX)
        kc_nc = f"integ_coop_v10_{bn_c}_nc"
        ir_nc, nth, sm = emit_integ_coop_fast_v19_ir(kc_nc, block_n=bn_c, do_skin_check=False, clear_reb_pb=True)
        add_nat(kc_nc, ir_nc, nth, sm, 23, FL_COOP_FAST_NB, use_br=False)
    ir_ns1024, nth, sm = emit_step2_nh_step1_nospill_ir("step2_nh_step1_nospill_1024", block_n=1024)
    add_nat("step2_nh_step1_nospill_1024", ir_ns1024, nth, sm, 23)
    ir_sp64, nth, sm = emit_sync_pos_to_p64_ir("sync_pos_to_p64_nat", block_n=128)
    add_nat("sync_pos_to_p64_nat", ir_sp64, nth, sm, 5)
    ir_cp, nth, sm = emit_f64_to_f32_ir("copy_f64_to_f32_nat", block_n=128)
    add_nat("copy_f64_to_f32_nat", ir_cp, nth, sm, 3)

    # 5. Pass-G7/v12 ZERO-GLOBAL-ATOMIC SRAM-Counter + Cell-Centric SMEM Conditional Neighbor Builders + Deterministic FP64 Reductions!
    ir_z1, nth, sm = emit_cond_zero_i32_ir("cond_zero_i32_nat", block_n=128)
    add_nat("cond_zero_i32_nat", ir_z1, nth, sm, 4, TINY_EX)
    ir_wb, nth, sm = emit_cond_wrap_bin_ir("cond_wrap_bin_nat", do_bin=True, block_n=128)
    add_nat("cond_wrap_bin_nat", ir_wb, nth, sm, 22, TINY_EX)
    ir_wbf, nth, sm = emit_cond_wrap_bin_fast_ir("cond_wrap_bin_f32", block_n=256, grid_stride=False)
    add_nat("cond_wrap_bin_f32", add_optsize_attr(add_invariant_load_md(ir_wbf)), nth, sm, 22, FL_NBR_EX)
    ir_wn, nth, sm = emit_cond_wrap_bin_ir("cond_wrap_nobin_nat", do_bin=False, block_n=128)
    add_nat("cond_wrap_nobin_nat", ir_wn, nth, sm, 22, TINY_EX)
    ir_ns32, nth, sm = emit_cond_nbr_cell_sram_ir("cond_nbr_cell_sram_l32", lanes=32)
    add_nat("cond_nbr_cell_sram_l32", ir_ns32, nth, sm, 17, LSOPT_T_EX)
    ir_ns16, nth, sm = emit_cond_nbr_cell_sram_ir("cond_nbr_cell_sram_l16", lanes=16)
    add_nat("cond_nbr_cell_sram_l16", add_optsize_attr(add_invariant_load_md(ir_ns16)), nth, sm, 17, FL_NBR_EX)
    ir_cc24, nth, sm = emit_cond_nbr_cc2_s4_ir("cond_nbr_cc2_4", block_n=128, lanes_j=4, max_mpc=192)
    add_nat("cond_nbr_cc2_4", add_optsize_attr(add_invariant_load_md(ir_cc24)), nth, sm, 16, FL_NBR_EX)
    ir_cc384, nth, sm = emit_cond_nbr_cc2_s4_ir("cond_nbr_cc2_384_l8", block_n=384, lanes_j=8, max_mpc=192)
    add_nat("cond_nbr_cc2_384_l8", add_optsize_attr(add_invariant_load_md(ir_cc384)), nth, sm, 16, FL_NBR_EX)
    ir_mk4, nth, sm = emit_cond_nbr_mask_ir("cond_nbr_mask_w4", warps=4)
    add_nat("cond_nbr_mask_w4", ir_mk4, nth, sm, 17, FL_NBR_EX)
    ir_nd, nth, sm = emit_cond_nbr_direct_ir("cond_nbr_direct_nat", block_n=128)
    add_nat("cond_nbr_direct_nat", ir_nd, nth, sm, 15, TINY_EX)
    ir_cr, nth, sm = emit_cond_clear_reb_ir("cond_clear_reb_nat")
    add_nat("cond_clear_reb_nat", ir_cr, nth, sm, 2)
    ir_s1_1, nth, sm = emit_fp64_sum1_ir("fp64_sum1_s1_nat", stride=1, block_n=256)
    add_nat("fp64_sum1_s1_nat", ir_s1_1, nth, sm, 4)
    ir_s1_9, nth, sm = emit_fp64_sum1_ir("fp64_sum1_s9_nat", stride=9, block_n=256)
    add_nat("fp64_sum1_s9_nat", ir_s1_9, nth, sm, 4)
    ir_s2_f, nth, sm = emit_fp64_sum2_ir("fp64_sum2_nat")
    add_nat("fp64_sum2_nat", ir_s2_f, nth, sm, 3)

    # Stage-2 v18/v19 New Kernels (v18 13 keys preserved in place + v19/v20 kernels appended AFTER so base 120 GPU VA alignment is 100% preserved!):
    # 1. Guarded Cell-Mode `sup_m4` (Rule #4 FP32 fast-math + 3-group superkernels, automatic `full` fallback for general boxes!):
    for kn, u72, u96, pw, rr, ns, do_t4, do_b0s, i32m, cm, rev_h, use_min, fm_p, use_br_k, fl in (
        ("sup_m4_g06s_xy_ns",     9, 12, 1, True,  True,  True, True,  "full", "xy",    False, False, "sqrt_c", False, LS_REORD_T_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX),
        ("sup_m4_g06s_xy_ec",     9, 12, 1, True,  False, True, True,  "full", "xy",    False, False, "sqrt_c", False, LS_REORD_T_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX),
        ("sup_m4_a01s_tri_opt_ns",9, 12, 1, False, True,  True, False, "full", "tri",   False, False, "safe_c",  True,  LS_REORD_T_PM_EX + BAR_LSU_EX + CF0_EX + I64_EX),
        ("sup_m4_a01s_tri_opt_ec",9, 12, 1, False, False, True, False, "full", "tri",   False, False, "safe_c",  True,  LS_REORD_T_PM_EX + BAR_LSU_EX + CF0_EX + I64_EX),
    ):
        ir_k, nth, sm = emit_sup_m4_v12_stg4_ir(kn, u72=u72, u96=u96, pf_w=pw, reg_res=rr)
        if ns:
            ir_k = patch_sup4_noself_ir(ir_k)
        ir_k = patch_sup_trim_roba_g4(patch_sup4_del_rf0_sync(ir_k), 4, 960, 1344, 704, 366)
        if do_t4:
            ir_k = patch_kill_p1_src012(patch_sup4_p1_t4(ir_k))
            if rev_h:
                ir_k = patch_rev_horner(ir_k)
        if do_b0s:
            ir_k = patch_sup4_b0_skip9w(ir_k)
        ir_k = add_invariant_load_md(patch_sup_cell_mode(patch_sup_i32_sel(ir_k, i32m), cm, expect_n=2))
        ir_k = apply_fastmath_preset(add_minsize_attr(ir_k) if use_min else add_optsize_attr(ir_k), fm_p)
        add_nat(kn, ir_k, nth, sm, 31, fl, use_br=use_br_k)

    # A08-S 3-group ortho + G06-M 3-group xy (Wave 17 verified butterfly fold_p1 + del_sync: A08-S -1.47 us, G06-M -1.93 us!)
    ir_a8s, nth, sm = emit_sup_m4_3grp_v20_ir(
        "sup_m4_a08s_or_ec", cell_mode="ortho", no_self=False, u72=9, u96=12, pf_w=1,
        reg_res=False, b0_skip9w=False, rev_h=True, opt_attr="min", scalarize_mlp=False, fastmath="safe_cr", fold_p1=True,
    )
    add_nat("sup_m4_a08s_or_ec", ir_a8s, nth, sm, 31, FL_SUP_REO, use_br=False)
    for kn, ns in (("sup_m4_gm_t4_xy_ns", True), ("sup_m4_gm_t4_xy_ec", False)):
        # Wave 16/17 verified `-1.47 - 1.93 = -3.40 us` real-MD win on G06-M (`pf_w=3`, mixed scalar/bst4 `l0/b0`, `fold_p1=True`, 78r/0B/4b/SM!)
        ir_gm, nth, sm = emit_sup_m4_3grp_v20_ir(
            kn, cell_mode="xy", no_self=ns, u72=9, u96=6, pf_w=3,
            reg_res=True, b0_skip9w=True, rev_h=True, opt_attr="min", scalarize_mlp=False, fastmath=None, fold_p1=True,
        )
        st_gm = ir_gm.index(" = getelementptr float, ptr addrspace(1) %w1,")
        en_gm = ir_gm.index("b0_go:", st_gm)
        ir_gm = apply_fastmath_preset(scalarize_bst4_src12(ir_gm[:en_gm], ir_gm[st_gm:st_gm + 56]) + ir_gm[en_gm:], "safe_cr")
        add_nat(kn, ir_gm, nth, sm, 31, FL_SUP_REO, use_br=False)

    # 2. SMEM-Overlapped 64t `130r/0B/14b (28w/SM)` Bit-Exact General Pass-1 (fallback for N % 64 != 0):
    for kn, ns in (("p1_v29_a32_k2_sc_ns", True), ("p1_v29_a32_k2_sc_rc", False)):
        ir_k, nth, sm = emit_p1_v29_a32_k2_ir(kn, no_self=ns)
        add_nat(kn, add_optsize_attr(add_invariant_load_md(ir_k)), nth, sm, 15, FL_P1_V20_EX)

    # 3. Zero-SMEM `p2s_v18_dl` for `G06-S` (dl32 + mul.f.bst4 + safe_c) & `A01-S` fallback (dl128_ilp):
    FL_P2S_DL_ILP = LSOPT_T_PM_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX + I64_EX
    for kn, ep, bt, nb, use_min, do_mb, fm_dl, ubr_dl, fl_dl in (
        ("p2s_v18_dl32_e16_nb",  16, 32,  True,  True,  True,  "safe_cr", False, FL_P2S_DL_ILP),
        ("p2s_v18_dl32_e16_rc",  16, 32,  False, True,  True,  "safe_cr", False, FL_P2S_DL_ILP),
        ("p2s_v18_dl128_ilp_nb", 16, 128, True,  False, False, "safe_c",  True,  FL_P2S_DL_ILP),
        ("p2s_v18_dl128_ilp_rc", 16, 128, False, False, False, "safe_c",  True,  FL_P2S_DL_ILP),
    ):
        ir_k, nth, sm = emit_p2s_v18_dl_ir(kn, e_pairs=ep, block_threads=bt, row_i32=True, prefetch=True, skip_self_br=nb)
        if do_mb:
            ir_k = patch_vscale_to_mul_bst4(ir_k)
        ir_k = add_invariant_load_md(ir_k)
        ir_k = apply_fastmath_preset(add_minsize_attr(ir_k) if use_min else add_optsize_attr(ir_k), fm_dl)
        add_nat(kn, ir_k, nth, sm, 13, fl_dl, use_br=ubr_dl)

    # Stage-2 v19/v20 Appended Kernels (100% Compliance Unification + Wave 16 All-9-Scale Winners):
    # A. 100% Unified Compliance Kernels (`p2s_nat_e1_f32_{vir,novir}`, 0B spill, 3.37e-7 exact + `copy_f32_to_f64_nat`):
    for cv, suf in ((True, "vir"), (False, "novir")):
        kn = f"p2s_nat_e1_f32_{suf}"
        ir_k, nth, sm = emit_pass2_sym_ir(kn, 1, use_f64=False, compute_virial=cv, sp_in_smem=False)
        add_nat(kn, ir_k, nth, sm, 14)
    ir_cf, nth, sm = emit_f32_to_f64_ir("copy_f32_to_f64_nat", block_n=128)
    add_nat("copy_f32_to_f64_nat", ir_cf, nth, sm, 3)

    # B. Guarded Cell-Mode M/G06-L Superkernels (keeping original `full`-cell kernels as fallbacks!):
    # A08-M Wave 16/17 verified -2.0 us real-MD `scatter_reg` (`102r/0B(attr=3)/3b`, `dm_RMSE=8.12e-8`, XOR ks4 weights!)
    for kn, ns in (("sup_m12_16_flex_or_ns", True), ("sup_m12_16_flex_or_ec", False)):
        ir_k, nth, sm = build_sup_m12_16_flex_scatter_reg_fm(kn, cell_mode="ortho", no_self=ns, opt_attr="opt", fastmath="safe_c")
        add_nat(kn, ir_k, nth, sm, 31, FL_SUP_V19, use_br=False)
    for kn, ns in (("sup_m16_s_k2_xy_ns", True), ("sup_m16_s_k2_xy_ec", False)):
        ir_k, nth, sm = build_sup_m16_s_k2_fm(kn, cell_mode="xy", no_self=ns, opt_attr="min", fastmath="sqrt_c")
        add_nat(kn, ir_k, nth, sm, 31, LS_REORD_T_PM_EX + BAR_LSU_EX + CF0_EX + I64_EX, use_br=True)

    # C. L-Scale 2-Lane `p1_v20_l_ultra` (`apb=64, kway=2, vector=False, safe_cr, noBR`, guarded cell-mode + full fallback!):
    for cm, tag_c in (("ortho", "or"), ("tri", "tri"), ("full", "full")):
        for ns, suf in ((True, "ns"), (False, "rc")):
            kn = f"p1_v20_l_{tag_c}_{suf}"
            ir_k, nth, sm = emit_p1_v20_l_ultra_ir(kn, cell_mode=cm, no_self=ns, kway=2, vector=False, fastmath="safe_cr")
            add_nat(kn, ir_k, nth, sm, 15, FL_P1_W15, use_br=False)

    # D. L-Scale 100% Compliant 6-Term Exact-FP32 Striped-Weight `fp16x6` `rfr` (`dm_RMSE=0.00e+00`):
    # `3b` (`96r/3b/0B`, A01-L 3 waves) + `4b` (`fmask=7, is0`, `80r/4b/0B`, A08-L 3 waves -> -6.62 us ABBA!)
    FL_FP16X6_NOMRT = LSOPT_T_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX + I64_EX + L1P_LH_EX
    for kn_x6, fm_x6, ispl_x6 in (("rfr_fp16x6_m32_3b", 0, True), ("rfr_fp16x6_m32_4b", 7, False)):
        ir_x6, nth, sm = emit_rfr_fp16x6_m32_ir(
            kn_x6, kmode="sw_3acc", fmask=fm_x6, ds0_parts_reg=1, interleave_split=ispl_x6, rof_rsqrt=True,
            stripe_panels=True, rotate_panels=True, striped_weights=True, reverse_k=True,
        )
        add_nat(kn_x6, ir_x6.replace("optsize", "minsize"), nth, sm, 21, FL_FP16X6_NOMRT, use_br=False)

    # E. S-Scale `p2s` Winners (`A01-S tr192_e32_pfF` apb=6 & `A08-S dl128_e64 safe_cr BR` apb=1):
    for nb, suf in ((True, "nb"), (False, "rc")):
        kn = f"p2s_v19_tr192_e32_{suf}"
        ir_k, nth, sm = emit_p2s_v16_trim_ext_ir(kn, e_split=32, skip_self_br=nb, row_i32=True, block_threads=192, prefetch=False)
        ir_k = apply_fastmath_preset(add_optsize_attr(add_invariant_load_md(patch_vscale_to_mul_bst4(ir_k))), "safe_cr")
        add_nat(kn, ir_k, nth, sm, 13, FL_P2S_L1P, use_br=True)
        kn_dl = f"p2s_v19_dl128_e64_{suf}"
        ir_dl, nth, sm = emit_p2s_v18_dl_mw_ir(kn_dl, e_pairs=64, block_threads=128, row_i32=True, prefetch=False, skip_self_br=nb)
        ir_dl = apply_fastmath_preset(add_optsize_attr(add_invariant_load_md(patch_vscale_to_mul_bst4(ir_dl))), "safe_cr")
        add_nat(kn_dl, ir_dl, nth, sm, 13, FL_P2S_DL_ILP, use_br=True)

    # F. High-density (`rho >= 0.075`, e.g. A01-L/A01-M) non-L1P Pass-2 (`A01-L -1.54 us`, `A01-M -0.23 us`!):
    LH_EX = ("-mtgpu-enable-load-hidden",)
    FL_KS2_PM = LS_REORD_T_PM_EX + BAR_LSU_EX + CF0_EX + I64_EX
    FL_P2S_PMNO_NOL1 = LSOPT_T_EX + BAR_LSU_EX + CF0_EX + I64_EX + LH_EX
    for kn, es, nb, fl_v16 in (
        ("p2s_v16_trim_e4_nol1p_nb",  4,  True,  FL_P2S_V16_PM),
        ("p2s_v16_trim_e4_nol1p_rc",  4,  False, FL_P2S_V16_PM),
    ):
        ir_k, nth, sm = emit_p2s_v16_trim_ir(kn, e_split=es, skip_self_br=nb, row_i32=False, block_threads=128, interleave_j=True)
        ir_k = apply_fastmath_preset(add_optsize_attr(add_invariant_load_md(ir_k)), "safe_c")
        add_nat(kn, ir_k, nth, sm, 13, fl_v16)
    # In-place :v11 A01-M Pass-2 winner (`184r/5b/0B`, `row_i32=True`, `minsize`, no `mul_bst4`, `FL_P2S_PMNO_NOL1`, -0.562 us 3R-ABBA):
    for nb, suf in ((True, "nb"), (False, "rc")):
        kn = f"p2s_v16_trim_e16_nol1p_{suf}"
        ir_k, nth, sm = emit_v22_p2s_trim_e16_r32_ir(kn, skip_self_br=nb)
        audit_v22_ir(kn, ir_k, nth, is_fp64_integ=False)
        add_nat(kn, ir_k, nth, sm, 13, FL_P2S_PMNO_NOL1, use_br=False)

    # G. Wave 16/17 Appended Winners (`G06-M` 64t `p2s_v16_e16a4` `-0.40 us` + `n_blks<=32` FP64 `coop_b32` `-0.16..-2.46 us`):
    for nb, suf in ((True, "nb"), (False, "rc")):
        kn = f"p2s_v16_e16a4_{suf}"
        ir_k, nth, sm = emit_p2s_v16_trim_ir(kn, e_split=16, skip_self_br=nb, row_i32=True, block_threads=64, interleave_j=True)
        ir_k = apply_fastmath_preset(add_optsize_attr(add_invariant_load_md(patch_vscale_to_mul_bst4(ir_k))), "safe_cr")
        add_nat(kn, ir_k, nth, sm, 13, FL_P2S_L1P, use_br=True)
    ir_b32, nth, sm = emit_integ_coop_fast_v19_b32_ir("integ_coop_v10_64_b32_nc", 64, do_skin_check=False, prezero_cell=True, estrin=True)
    add_nat("integ_coop_v10_64_b32_nc", ir_b32, nth, sm, 23, FL_COOP_FAST_NB, use_br=False)
    # 100% general N<=160 spare-warp Estrin FP64 early NH prefix integrator (`G06-S -0.47 us`, `70r/74r / 0B / 8b`!)
    ir_e192_sc, nth, sm = emit_integ_1p_v19_ir("integ_1p_192_e_v2", block_n=192, do_skin_check=True, clear_reb_pb=False, defer_pos_fz=False, idle_tail=True, early_helper_tid=160)
    add_nat("integ_1p_192_e_v2", add_optsize_attr(ir_e192_sc), nth, sm, 23, FL_I_ILP_EX)
    ir_e192_nc, nth, sm = emit_integ_1p_v19_ir("integ_1p_192_e_nc", block_n=192, do_skin_check=False, clear_reb_pb=True, defer_pos_fz=False, idle_tail=True, early_helper_tid=160)
    add_nat("integ_1p_192_e_nc", add_optsize_attr(ir_e192_nc), nth, sm, 23, FL_I_ILP_EX)

    # H. Stage-2 v21 (:v9-rc3) All-9-Scale Pure-FP32 Zero-Spill ABBA Winners (appended AFTER v20):
    # H1. S-Scale & G06-M Packed-468 XOR-Row M=4 Superkernels (`d_sp_t4`, `d_const468_t4`, `d_w_ks8_xor`):
    FL_RT_ILP_L1 = LSOPT_RT_EX + BAR_LSU_EX + CF0_EX + MAX_ILP_EX + I64_EX + L1P_LH_EX
    FL_P2S_REXL = LS_REORD_EX + BAR_LSU_EX + CF0_EX + I64_EX + L1P_LH_EX
    FL_P1_RTL1 = FL_P1_V20_EX + L1P_LH_EX
    # G06-S (`N<=192`, `g<=48` -> 2b/SM 1 wave, `114r/2b/0B`: -0.292 us 10k ABBA!):
    for cm, tag_c in (("xy", "xy"), ("full", "full")):
        for ns, suf in ((True, "ns"), (False, "ec")):
            kn = f"v21_sup_m4_5g_{tag_c}_{suf}"
            ir_k, nth, sm = emit_v21_sup_m4_ir(kn, cell_mode=cm, groups=3, u96=12, pf_w=2, mlp_mode="vec", no_self=ns, fastmath="safe_cr", opt_attr="opt")
            add_nat(kn, ir_k, nth, sm, 31, FL_RT_ILP_L1, use_br=False)
    # A08-S (`N<=400`, `g<=100` -> 2b/SM 1 wave, `114r/2b/0B`: -0.538 us 10k ABBA!) + A01-S (`N<=672`, `84r/3b/0B` `mixed`!):
    for cm, tag_c, u96_k, mlp_k, attr_k in (
        ("ortho", "or",   12, "vec",   "opt"),
        ("tri",   "tri",   6, "mixed", "min"),
        ("full",  "full",  6, "mixed", "min"),
    ):
        for ns, suf in ((True, "ns"), (False, "ec")):
            kn = f"v21_sup_m4_3g_{tag_c}_ilp_{suf}"
            ir_k, nth, sm = emit_v21_sup_m4_ir(kn, cell_mode=cm, groups=3, u96=u96_k, pf_w=2, mlp_mode=mlp_k, no_self=ns, fastmath="safe_cr", opt_attr=attr_k)
            add_nat(kn, ir_k, nth, sm, 31, FL_RT_ILP_L1, use_br=False)
    # G06-M (`N<=1024`, `g=216` -> 4b/SM 1 wave, `66r/4b/0B`, verified globally optimal!):
    for cm, tag_c in (("xy", "xy"), ("full", "full")):
        for ns, suf in ((True, "ns"), (False, "ec")):
            kn = f"v21_sup_m4_3g_{tag_c}_{suf}"
            ir_k, nth, sm = emit_v21_sup_m4_ir(kn, cell_mode=cm, groups=3, u96=6, pf_w=2, mlp_mode="scalar", no_self=ns, fastmath=None, opt_attr="min")
            add_nat(kn, ir_k, nth, sm, 31, FL_SUP_REO, use_br=False)

    # H2. S-Scale & G06-M Pass-2 (`A08-S dl128_e64`, `A01-S s2p_e32`, `G06-M dl128_e16`):
    for nb, suf in ((True, "nb"), (False, "rc")):
        # A08-S (`apb=1`, `0B` SMEM, `136r/7b/SM`):
        kn_a8 = f"p2s_v21_dl128_e64_ub0_{suf}"
        ir_k, nth, sm = emit_p2s_v18_dl_mw_ir(kn_a8, e_pairs=64, block_threads=128, row_i32=True, prefetch=False, skip_self_br=nb)
        ir_k = apply_fastmath_preset(add_optsize_attr(add_invariant_load_md(patch_vscale_to_mul_bst4(ir_k))), "safe_cr")
        add_nat(kn_a8, ir_k, nth, sm, 13, FL_P2S_DL_ILP, use_br=False)
        # A01-S (`apb=4`, `e_split=32`, `207r/4b/0B`, -0.56..-0.70 us stacked ABBA!):
        kn_a1 = f"p2s_v21_s2p_e32_{suf}"
        ir_k, nth, sm = emit_v21_p2s_simd2p_ir(kn_a1, e_split=32, skip_self_br=nb, row_i32=True, block_threads=128, fence_ij=False, preload_j=0, use_mul_bst4=True, fastmath="safe_cr")
        add_nat(kn_a1, ir_k.replace("optsize", "minsize"), nth, sm, 13, FL_P2S_V16_PM + L1P_LH_EX, use_br=False)
        # G06-M (`apb=4`, `0B` SMEM, `136r/7b/SM`, `pf=False`, `optsize`, `safe_cr`):
        kn_gm = f"p2s_v21_dl128_e16_{suf}"
        ir_k, nth, sm = emit_p2s_v18_dl_mw_ir(kn_gm, e_pairs=16, block_threads=128, row_i32=True, prefetch=False, skip_self_br=nb)
        ir_k = apply_fastmath_preset(add_optsize_attr(add_invariant_load_md(patch_vscale_to_mul_bst4(ir_k))), "safe_cr")
        add_nat(kn_gm, ir_k, nth, sm, 13, FL_P2S_DL_ILP, use_br=False)

    # H3. M-Scale & G06-L Packed-468 Superkernels + G06-L SIMD-2Pass Pass-2 + Coop b64:
    # (Dropped regressed `p2s_v21_e16_t128_j1` -> restores exact :v8 `p2s_v16_trim_e16(_nol1p)` on A01-M & A08-M!)
    for cm, tag_c in (("tri", "tri"), ("full", "full")):
        for ns, suf in ((True, "ns"), (False, "ec")):
            kn = f"v21_m12_{tag_c}_rot_{suf}"
            ir_k, nth, sm = emit_v21_sup_m12_rot_ir(kn, cell_mode=cm, no_self=ns)
            add_nat(kn, ir_k, nth, sm, 31, FL_SUP_V19, use_br=False)
    for cm, tag_c in (("ortho", "or"), ("full", "full")):
        for ns, suf in ((True, "ns"), (False, "ec")):
            kn = f"v21_flex_{tag_c}_u6p2_{suf}"
            ir_k, nth, sm = emit_v21_sup_flex_u6p2_ir(kn, cell_mode=cm, no_self=ns)
            add_nat(kn, ir_k, nth, sm, 31, FL_SUP_V19, use_br=False)
    # In-place :v11 G06-L `ks2_xor + ks2_rot` Superkernel (`80r/4b/0B`, `d_w_ks2` XOR-permuted, `opt`, `safe_cr`, `FL_KS2_PM`, `use_br=False`):
    for cm, tag_c in (("xy", "xy"), ("full", "full")):
        for ns, suf in ((True, "ns"), (False, "ec")):
            kn = f"v21_ks2_{tag_c}_pack_{suf}"
            ir_k, nth, sm = emit_v22_ks2_xrot_ir(kn, cell_mode=cm, no_self=ns)
            audit_v22_ir(kn, ir_k, nth, is_fp64_integ=False)
            add_nat(kn, ir_k, nth, sm, 31, FL_KS2_PM, use_br=False)
    for nb, suf in ((True, "nb"), (False, "rc")):
        # In-place :v11 G06-L Pass-2 winner (`204r/4b/0B`, `row_i32=True`, `fastmath=None`, `minsize`, `use_mul_bst4=True`, `FL_P2S_PMNO_NOL1`):
        kn_s8 = f"p2s_v21_s2p_e8_ub0_{suf}"
        ir_k, nth, sm = emit_v22_p2s_s2p_e8_nmin_ir(kn_s8, skip_self_br=nb)
        audit_v22_ir(kn_s8, ir_k, nth, is_fp64_integ=False)
        add_nat(kn_s8, ir_k, nth, sm, 13, FL_P2S_PMNO_NOL1, use_br=False)
    ir_b64, nth, sm = emit_v21_integ_coop_b64_ir("integ_coop_v21_64_b64_nc", mailboxes=64, early=True)
    add_nat("integ_coop_v21_64_b64_nc", ir_b64, nth, sm, 23, FL_COOP_FAST_NB, use_br=False)

    # H4. L-Scale (`A08-L`, `A01-L`) 1-Wave Zero-Tail-Loop Pass-1 (`a32l4`, `96-99r/10b=40w/SM`, 560 blk/wave!):
    #   `A01-L` (486<=560): `FL_SUP_REO + L1P_LH_EX` (`99r/10b/0B`, -8.735 us ABBA!)
    #   `A08-L` (512<=560): `FL_SUP_REO`             (`96r/10b/0B`, -4.534 us ABBA!)
    FL_P1_REO = FL_SUP_REO
    FL_P1_REOL = FL_SUP_REO + L1P_LH_EX
    for cm, tag_c, fl_p1 in (
        ("ortho", "or",   FL_P1_REO),
        ("tri",   "tri",  FL_P1_REOL),
        ("full",  "full", FL_P1_REOL),
    ):
        for ns, suf in ((True, "ns"), (False, "rc")):
            kn = f"p1_v21_l_a32l4_{tag_c}_{suf}"
            ir_k, nth, sm = emit_v21_p1_l_a32_ir(kn, cell_mode=cm, no_self=ns, apb=32, lanes=4, prefetch=True, fastmath="safe_cr", attr_mode="optsize")
            add_nat(kn, ir_k, nth, sm, 15, fl_p1, use_br=False)

    assert len(manifest) == 202, f"Expected exact 202 in-place infer mubins (zero VA shift), got {len(manifest)}"

    keep = {v["file"] for v in manifest.values()}
    for old_mb in mubin_dir.glob("*.mubin"):
        if old_mb.name not in keep:
            old_mb.unlink(missing_ok=True)
    (mubin_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"100% Offline CPU built {len(manifest)} native MTGPU .mubins in {time.perf_counter() - t0:.2f}s!", flush=True)
    return mubin_dir


def compile_cpp_engine(out_dir: Path) -> Path:
    cpp_src = HERE / "dpa4c_infer_engine.cpp"
    so_out = out_dir / "libdpa4c_infer.so"
    gxx = "/opt/ub/bin/g++" if os.path.exists("/opt/ub/bin/g++") else "g++"
    cmd = [
        gxx, "-O3", "-std=c++17", "-shared", "-fPIC",
        "-I/opt/ub-musa/include", "-I/usr/local/musa/include",
        str(cpp_src), "-o", str(so_out),
        "-L/usr/local/musa/lib", "-lmusart", "-ldl",
        "-Wl,-rpath,/usr/local/musa/lib",
    ]
    print("Compiling C++ engine:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"Built {so_out} ({so_out.stat().st_size} bytes)", flush=True)
    return so_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/dev/shm/work/opt"))
    ap.add_argument("--cpp-only", action="store_true")
    ap.add_argument("--native-only", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.cpp_only:
        build_all_native_mubins(args.out_dir)
    if (HERE / "dpa4c_infer_engine.cpp").is_file():
        compile_cpp_engine(args.out_dir)


if __name__ == "__main__":
    main()
