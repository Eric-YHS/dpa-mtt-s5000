#!/usr/bin/env python3
"""Stage-1 v15 Self-Contained MTGPU LLVM-IR Kernels (MTT S5000 `mp_31`, 100% 0B Spill, 0 UB, 0 membar.gl).

Zero `scratch/` dependencies; offline CPU compiled via `build_train_engine.py`:
  1. `emit_tr_step_a08_n8_v15` (`89r, 0B, FL_SB`, 68 args):
     `A08` (`K=2, N<=8, Eh<=272`) 1-launch/step megakernel (`v15l_m2n1_w1_768`):
       - Full 56-SM pure L1I partitioning (`<= 28 KB` per SM path, zero cross-eviction)
       - Idle-window SMEM edge/ephi preloads in `m2`, `k4`, `m4`, `k6`, `k5m`, `b1l`, `b1h`, `sm45_w1`
       - `N==1` fast paths: `k4` skip (after `%bg_0` wait) + `m2` Phase-D skip (`dm` unused)
       - `m4` `novsync` (direct L1D/L2 `%v` reads) + `defer_ro` (hides 40 `%ro_acc` atomics behind `k6`)
       - `k6` 1-sync-post-`bg_3` 512t (`1` warp/edge) + SMEM `%bm/%bmd` + zero-atomic `%grad[bid*1056]`
       - `k5m` `sp_k=1` dual-tile TF32 + `theta/adam_m/adam_v` SMEM preload before `%bg_3`
       - 16-way `shfl_sum16` `k7` `p0_pf`, 2-SM split `b1` (`SM 1` + `SM 44`, `shfl_sum8`), dedicated `SM 45` 768t `PF_W1`
  2. `emit_tr_k2a_tc_h16_h4_v15` (`30r, 0B, LDT+CF0+SB+ILP`, 13 args):
     Tensor Core `H=16` `k2a` writing compact `<4 x half>` `(ra, rb, rda, rdb)` into `%hec_h` (50% HBM BW).
  3. `emit_tr_k6_tc_h16_5cta_h4_v15` (`61r, 0B, LDT+CF0+ILP+HL+SB`, 23 args):
     Paired 5-CTA/SM Tensor Core `k6` reading `<4 x half>` from `%hec_h` with inline `silu_d_dd(ra)`.
"""
from __future__ import annotations

import re
from typing import List, Tuple

from mtgpu_ir import MTGPU_DATALAYOUT, MtgpuIR, f32_lit
from emit_train_part1 import (
    HEC_DG,
    HEC_DRBF,
    HEC_G,
    HEC_RBF,
    OFF_PF_W1,
    OFF_W0,
    OFF_W1,
    OFF_W2,
    OFF_WA1,
    PF_OFF_SW,
    S3,
    WTH_W0,
    WTH_W0T,
    WTH_W1,
    WTH_W1T,
    WTH_W2,
    WTH_W2T,
)
from emit_train_v5 import _extract_body_and_decls
from emit_train_v10 import _add_optsize, _emit_tr_k5v_f4
from emit_train_v12 import emit_tr_m2_v12, emit_tr_m4_v12
from emit_train_v13 import emit_tr_k6_tc_h16_5cta_v13
from emit_train_v13_b2 import (
    DIRECT_STEP_ARGS,
    STEP_SMEM_BYTES,
    ZOP_SMEM_SLOT,
    _bar_sig,
    _bar_wait,
    _bind_sub,
)
from emit_train_v14_b2 import (
    _build_k7_2sm_pair,
    _emit_k2a_waitpf_t0,
    _emit_pfk2_1sm,
)

# Per-tile zero-atomic `%grad` stride for `A08` (`nb6 <= 17 => 17 * 1056 = 17,952 < 28,889` floats).
_ZA_STRIDE = 1056


# ==============================================================================
# Part 1: `A08` (`K=2, N<=8, Eh<=272`) Sub-Kernel Builders & Patches (`v15l`)
# ==============================================================================

def _patch_m2_skip_phd_n1(m2_ir: str) -> str:
    """When `%N == 1`, skip `m2` Phase D (`pd1`/`pd2`, dead `%dm`) while preserving `pd1_s` syncthreads."""
    s = m2_ir
    m1 = re.search(r"  (%\S+) = icmp ult i32 (%\S+), 160\n  br i1 \1, label %pd1, label %pd1_s\n", s)
    assert m1, "pd1 branch not found in m2"
    r1 = (
        f"  {m1.group(1)} = icmp ult i32 {m1.group(2)}, 160\n"
        f"  %m2n1_gt1 = icmp sgt i32 %N, 1\n"
        f"  %m2n1_ok1 = and i1 {m1.group(1)}, %m2n1_gt1\n"
        f"  br i1 %m2n1_ok1, label %pd1, label %pd1_s\n"
    )
    s = s[:m1.start()] + r1 + s[m1.end():]
    m2 = re.search(r"  (%\S+) = icmp ult i32 (%\S+), (\d+)\n  br i1 \1, label %pd2, label %done\n", s)
    assert m2, "pd2 branch not found in m2"
    r2 = (
        f"  {m2.group(1)} = icmp ult i32 {m2.group(2)}, {m2.group(3)}\n"
        f"  %m2n1_ok2 = and i1 {m2.group(1)}, %m2n1_gt1\n"
        f"  br i1 %m2n1_ok2, label %pd2, label %done\n"
    )
    return s[:m2.start()] + r2 + s[m2.end():]


def _patch_m2_edge_preld(m2_ir: str) -> str:
    """Preload `pa_const` (`tid >= 512`) and static `chi/u/b2` (`tid < 128`) before `%bg_0` wait."""
    m = re.search(
        r"(  %\S+ = icmp ult i32 (%\S+), 512\n  br i1 %\S+, label %pa_mom, label %pa_const\n)(pa_mom:\n.*?)(pa_const:\n.*?)(pa_s0:\n)",
        m2_ir, re.S,
    )
    assert m, "m2 pa_mom/pa_const not found"
    hdr = m2_ir[:m.start()]
    tid_v = m.group(2)
    atom_v = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)", hdr).group(1)
    a64_v = re.search(rf"  (%\S+) = sext i32 {re.escape(atom_v)} to i64", hdr).group(1)
    E64_v = re.search(r"  (%\S+) = sext i32 %E to i64", hdr).group(1)
    pa_mom = m.group(3)
    pa_const = m.group(4).replace("label %pa_s0", "label %m2p_wbg0")

    S_CHI = 6784; S_UX = 6912; S_UY = 7040; S_UZ = 7168; S_B2 = 7296
    sub = MtgpuIR("m2pre")
    sub.begin_kernel("m2pre", [], maxntidx=768)
    sub._id = 880000
    eb = sub.ld_g("%row_ptr", a64_v, "i32", 4)
    ee = sub.ld_g("%row_ptr", sub.iadd(a64_v, "1", "i64"), "i32", 4)
    sub.emit(f"  br i1 {sub.icmp('uge', tid_v, '512')}, label %pa_const, label %m2p_ec\nm2p_ec:")
    e0 = sub.iadd(eb, tid_v)
    sub.emit(f"  br i1 {sub.iand(sub.icmp('ult', tid_v, '128'), sub.icmp('slt', e0, ee), 'i1')}, label %m2p_ld, label %m2p_wbg0\nm2p_ld:")
    e0_64 = sub.sext64(e0)
    sub.st_s(sub.iadd(str(S_CHI), tid_v), sub.ld_g("%chi", e0_64))
    sub.st_s(sub.iadd(str(S_UX), tid_v), sub.ld_g("%u", e0_64))
    sub.st_s(sub.iadd(str(S_UY), tid_v), sub.ld_g("%u", sub.iadd(E64_v, e0_64, "i64")))
    sub.st_s(sub.iadd(str(S_UZ), tid_v), sub.ld_g("%u", sub.iadd(sub.imul("2", E64_v, "i64"), e0_64, "i64")))
    for k in range(5):
        sub.st_s(sub.iadd(str(S_B2 + k * 128), tid_v), sub.ld_g("%b2", e0_64 if k == 0 else sub.iadd(sub.imul(str(k), E64_v, "i64"), e0_64, "i64")))
    sub.emit("  br label %m2p_wbg0")
    sub.end_kernel()
    pre_part = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"

    s2 = MtgpuIR("m2pm")
    s2.decl("declare float @llvm.fma.f32(float, float, float) #1")
    s2.begin_kernel("m2pm", [], maxntidx=768)
    s2._id = 890000
    zero = f32_lit(0.0)
    s2.emit("m2p_wbg0:")
    s2.emit(f"  br i1 {s2.icmp('eq', tid_v, '0')}, label %m2p_sp, label %m2p_ws\nm2p_sp:")
    s2.emit("  %m2w_gv = atomicrmw add ptr addrspace(1) %bg_0_m2, i32 0 monotonic, align 4")
    s2.emit("  %m2w_ok = icmp sge i32 %m2w_gv, %gen_val_m2")
    s2.emit("  br i1 %m2w_ok, label %m2p_ws, label %m2p_sp\nm2p_ws:")
    s2.syncthreads()
    s2.emit(f"  br i1 {s2.icmp('ult', tid_v, '512')}, label %pa_mom_chk, label %pa_s0\npa_mom_chk:")
    s2.emit(f"  br i1 {s2.icmp('sle', s2.isub(ee, eb), '128')}, label %pa_fast, label %pa_mom\npa_fast:")
    s2.emit(f"  br i1 {s2.icmp('ult', tid_v, '256')}, label %pf_lo, label %pf_hi\npf_lo:")
    s2.emit(f"  br i1 {s2.icmp('ult', tid_v, '128')}, label %pf_g0, label %pf_g1")
    s2.emit("pf_g0:")
    e0f = s2.iadd(eb, tid_v); sb0 = s2.iadd("192", tid_v)
    s2.emit(f"  br i1 {s2.icmp('slt', e0f, ee)}, label %pf_g0_b, label %pf_g0_z\npf_g0_b:")
    ep0 = s2.ishl(s2.sext64(e0f), "4", "i64")
    ph0 = list(s2.ld_g4("%ephi", ep0)) + list(s2.ld_g4("%ephi", s2.iadd(ep0, "4", "i64")))
    for c in range(8):
        s2.st_s(sb0 if c == 0 else s2.iadd(sb0, str(c * 128)), ph0[c])
    s2.emit("  br label %pa_s0\npf_g0_z:")
    for c in range(8):
        s2.st_s(sb0 if c == 0 else s2.iadd(sb0, str(c * 128)), zero)
    s2.emit("  br label %pa_s0")
    s2.emit("pf_g1:")
    ln1 = s2.isub(tid_v, "128"); e1f = s2.iadd(eb, ln1); sb1 = s2.iadd("1216", ln1)
    s2.emit(f"  br i1 {s2.icmp('slt', e1f, ee)}, label %pf_g1_b, label %pf_g1_z\npf_g1_b:")
    ch1 = s2.ld_s(s2.iadd(str(S_CHI), ln1)); ph1 = s2.ld_g4("%ephi", s2.ishl(s2.sext64(e1f), "4", "i64"))
    u1 = (s2.ld_s(s2.iadd(str(S_UX), ln1)), s2.ld_s(s2.iadd(str(S_UY), ln1)), s2.ld_s(s2.iadd(str(S_UZ), ln1)))
    for o in range(4):
        pc1 = s2.fmul(ph1[o], ch1)
        for mi in range(3):
            s2.st_s(sb1 if (mi == 0 and o == 0) else s2.iadd(sb1, str((mi * 4 + o) * 128)), s2.fmul(u1[mi], pc1))
    s2.emit("  br label %pa_s0\npf_g1_z:")
    for c in range(12):
        s2.st_s(sb1 if c == 0 else s2.iadd(sb1, str(c * 128)), zero)
    s2.emit("  br label %pa_s0\npf_hi:")
    s2.emit(f"  br i1 {s2.icmp('ult', tid_v, '384')}, label %pf_g2, label %pf_g3")
    s2.emit("pf_g2:")
    ln2 = s2.isub(tid_v, "256"); e2f = s2.iadd(eb, ln2); sb2 = s2.iadd("2752", ln2)
    s2.emit(f"  br i1 {s2.icmp('slt', e2f, ee)}, label %pf_g2_b, label %pf_g2_z\npf_g2_b:")
    ch2 = s2.ld_s(s2.iadd(str(S_CHI), ln2)); ph2 = s2.ld_g4("%ephi", s2.ishl(s2.sext64(e2f), "4", "i64"))
    pc2 = [s2.fmul(ph2[o], ch2) for o in range(4)]
    for mi in range(3):
        b2v = s2.ld_s(s2.iadd(str(S_B2 + mi * 128), ln2))
        for o in range(4):
            s2.st_s(sb2 if (mi == 0 and o == 0) else s2.iadd(sb2, str((mi * 4 + o) * 128)), s2.fmul(b2v, pc2[o]))
    s2.emit("  br label %pa_s0\npf_g2_z:")
    for c in range(12):
        s2.st_s(sb2 if c == 0 else s2.iadd(sb2, str(c * 128)), zero)
    s2.emit("  br label %pa_s0")
    s2.emit("pf_g3:")
    ln3 = s2.isub(tid_v, "384"); e3f = s2.iadd(eb, ln3); sb3 = s2.iadd("4288", ln3)
    s2.emit(f"  br i1 {s2.icmp('slt', e3f, ee)}, label %pf_g3_b, label %pf_g3_z\npf_g3_b:")
    ch3 = s2.ld_s(s2.iadd(str(S_CHI), ln3)); ph3 = s2.ld_g4("%ephi", s2.ishl(s2.sext64(e3f), "4", "i64"))
    pc3 = [s2.fmul(ph3[o], ch3) for o in range(4)]
    for mi, mk in enumerate((3, 4)):
        b2v = s2.ld_s(s2.iadd(str(S_B2 + mk * 128), ln3))
        for o in range(4):
            s2.st_s(sb3 if (mi == 0 and o == 0) else s2.iadd(sb3, str((mi * 4 + o) * 128)), s2.fmul(b2v, pc3[o]))
    s2.emit("  br label %pa_s0\npf_g3_z:")
    for c in range(8):
        s2.st_s(sb3 if c == 0 else s2.iadd(sb3, str(c * 128)), zero)
    s2.emit("  br label %pa_s0")
    s2.end_kernel()
    s2_part = s2.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"

    return hdr + pre_part + pa_const + s2_part + pa_mom + "pa_s0:\n" + m2_ir[m.end():]


def _emit_k4_a08_preld(fn_name: str = "t_k4") -> Tuple[str, int, int]:
    """`bx=384` `k4_no_sc` with Stage-0 edge+`%ephi` preload during `m2` + all-atom SMEM `%dm` (`N<=8`)."""
    bx = 384; nw = 12; e_step = 96
    S_DM = 0; S_RED = 384
    S_SRC = 448; S_INVR = 544; S_CHI = 640; S_DCHI = 736
    S_UX = 832; S_UY = 928; S_UZ = 1024; S_B2 = 1120
    S_PHII = 1600; S_PHIJ = 1984; S_DI0 = 2368; S_DJ0 = 2752; S_DI1 = 3136; S_DJ1 = 3520
    smem_bytes = 3904 * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %src",
        "ptr addrspace(1) readonly %rev_e", "ptr addrspace(1) readonly %inv_r",
        "ptr addrspace(1) readonly %u", "ptr addrspace(1) readonly %chi",
        "ptr addrspace(1) readonly %dchi_dr", "ptr addrspace(1) readonly %b2",
        "ptr addrspace(1) readonly %ephi", "ptr addrspace(1) readonly %dm",
        "ptr addrspace(1) readonly %f_true", "ptr addrspace(1) readonly %y_atom",
        "ptr addrspace(1) readonly %e_tgts", "ptr addrspace(1) writeonly %v",
        "ptr addrspace(1) %sc_acc", "ptr addrspace(1) %sc_cnt",
        "ptr addrspace(1) writeonly %scalars",
        "float %pe", "float %pf_w_k4", "i32 %B", "i32 %N_frame", "i32 %N", "i32 %E",
        "ptr addrspace(1) %bg_m2", "i32 %gen_m2",
    ], maxntidx=bx)

    tid = ir.tid_x(); atom = ir.ctaid_x()
    a64 = ir.sext64(atom); E64 = ir.sext64("%E"); zero = f32_lit(0.0); s3l = f32_lit(S3)
    e_loc = ir.ilshr(tid, "2"); o = ir.iand(tid, "3"); o64 = ir.zext64(o)
    is_o0 = ir.icmp("eq", o, "0")

    def st_s_i32(i: str, v: str) -> None:
        p = ir.tmp("si"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  store i32 {v}, ptr addrspace(3) {p}, align 4")

    def ld_s_i32(i: str) -> str:
        p = ir.tmp("li"); v = ir.tmp("lv"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4"); return v

    rb = ir.ld_g("%row_ptr", a64, "i32", 4)
    re_end = ir.ld_g("%row_ptr", ir.iadd(a64, "1", "i64"), "i32", 4)
    e0 = ir.iadd(rb, e_loc)
    ir.emit(f"  br i1 {ir.icmp('slt', e0, re_end)}, label %p0_e, label %p0_inv\np0_e:")
    e0_64 = ir.sext64(e0)
    j0 = ir.ld_g("%src", e0_64, "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('ne', j0, atom)}, label %p0_ok, label %p0_inv\np0_ok:")
    re0_64 = ir.sext64(ir.ld_g("%rev_e", e0_64, "i32", 4))
    ei0 = ir.ishl(e0_64, "4", "i64"); ej0 = ir.ishl(re0_64, "4", "i64")
    ir.st_s(ir.iadd(str(S_PHII), tid), ir.ld_g("%ephi", ir.iadd(ei0, o64, "i64")))
    ir.st_s(ir.iadd(str(S_PHIJ), tid), ir.ld_g("%ephi", ir.iadd(ej0, o64, "i64")))
    ir.st_s(ir.iadd(str(S_DI0), tid), ir.ld_g("%ephi", ir.iadd(ei0, ir.iadd("8", o64, "i64"), "i64")))
    ir.st_s(ir.iadd(str(S_DJ0), tid), ir.ld_g("%ephi", ir.iadd(ej0, ir.iadd("8", o64, "i64"), "i64")))
    ir.st_s(ir.iadd(str(S_DI1), tid), ir.ld_g("%ephi", ir.iadd(ei0, ir.iadd("12", o64, "i64"), "i64")))
    ir.st_s(ir.iadd(str(S_DJ1), tid), ir.ld_g("%ephi", ir.iadd(ej0, ir.iadd("12", o64, "i64"), "i64")))
    ir.emit(f"  br i1 {is_o0}, label %p0_meta, label %p0_wm2\np0_meta:")
    st_s_i32(ir.iadd(str(S_SRC), e_loc), j0)
    ir.st_s(ir.iadd(str(S_INVR), e_loc), ir.ld_g("%inv_r", e0_64))
    ir.st_s(ir.iadd(str(S_CHI), e_loc), ir.ld_g("%chi", e0_64))
    ir.st_s(ir.iadd(str(S_DCHI), e_loc), ir.ld_g("%dchi_dr", e0_64))
    ir.st_s(ir.iadd(str(S_UX), e_loc), ir.ld_g("%u", e0_64))
    ir.st_s(ir.iadd(str(S_UY), e_loc), ir.ld_g("%u", ir.iadd(E64, e0_64, "i64")))
    ir.st_s(ir.iadd(str(S_UZ), e_loc), ir.ld_g("%u", ir.iadd(ir.imul("2", E64, "i64"), e0_64, "i64")))
    for m in range(5):
        ir.st_s(ir.iadd(str(S_B2 + m * 96), e_loc), ir.ld_g("%b2", e0_64 if m == 0 else ir.iadd(ir.imul(str(m), E64, "i64"), e0_64, "i64")))
    ir.emit("  br label %p0_wm2\np0_inv:")
    ir.emit(f"  br i1 {is_o0}, label %p0_invs, label %p0_wm2\np0_invs:")
    st_s_i32(ir.iadd(str(S_SRC), e_loc), "-1")
    ir.emit("  br label %p0_wm2\np0_wm2:")

    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %wm2_sp, label %wm2_ws\nwm2_sp:")
    ir.emit("  %wm2_gv = atomicrmw add ptr addrspace(1) %bg_m2, i32 0 monotonic, align 4")
    ir.emit("  %wm2_ok = icmp sge i32 %wm2_gv, %gen_m2")
    ir.emit("  br i1 %wm2_ok, label %wm2_ws, label %wm2_sp\nwm2_ws:")
    ir.syncthreads()

    n48 = ir.imul("%N", "48")
    ir.emit(f"  br i1 {ir.icmp('slt', tid, n48)}, label %ld_dm_go, label %ld_dm_s\nld_dm_go:")
    ir.st_s(tid, ir.ld_g("%dm", ir.zext64(tid)))
    ir.emit("  br label %ld_dm_s\nld_dm_s:")
    ir.syncthreads()

    dmi_b = ir.imul(atom, "48"); dmi_o = ir.iadd(dmi_b, o)
    j_s = ld_s_i32(ir.iadd(str(S_SRC), e_loc))
    ir.emit(f"  br i1 {ir.icmp('sge', j_s, '0')}, label %p1_go, label %p1_m\np1_go:")
    dmj_b = ir.imul(j_s, "48")
    inv_r = ir.ld_s(ir.iadd(str(S_INVR), e_loc))
    chi = ir.ld_s(ir.iadd(str(S_CHI), e_loc)); dchi = ir.ld_s(ir.iadd(str(S_DCHI), e_loc))
    ux = ir.ld_s(ir.iadd(str(S_UX), e_loc)); uy = ir.ld_s(ir.iadd(str(S_UY), e_loc)); uz = ir.ld_s(ir.iadd(str(S_UZ), e_loc))
    chi2 = ir.fmul(chi, chi)
    dd0_s = ir.fadd(ir.ld_s(dmi_b), ir.ld_s(dmj_b))
    ddp_s = ir.fadd(ir.ld_s(ir.iadd(dmi_b, "1")), ir.ld_s(ir.iadd(dmj_b, "1")))
    dE_dchi = ir.sel(is_o0, ir.fma(ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ddp_s, ir.fmul(ir.fmul(f32_lit(2.0), chi), dd0_s)), zero)
    phi_i = ir.ld_s(ir.iadd(str(S_PHII), tid)); phi_j = ir.ld_s(ir.iadd(str(S_PHIJ), tid))
    dmj_o = ir.iadd(dmj_b, o)
    dai = zero; daj = zero; g_u = []
    for m, um in enumerate((ux, uy, uz)):
        di = ir.ld_s(ir.iadd(dmi_o, str(12 + m * 4))); dj = ir.ld_s(ir.iadd(dmj_o, str(12 + m * 4)))
        dai = ir.fma(um, di, dai); daj = ir.fma(ir.fneg(um), dj, daj)
        g_u.append(ir.fmul(ir.fma(ir.fneg(phi_j), dj, ir.fmul(phi_i, di)), chi))
    g_ux, g_uy, g_uz = g_u
    for m in range(5):
        bm_v = ir.ld_s(ir.iadd(str(S_B2 + m * 96), e_loc))
        di = ir.ld_s(ir.iadd(dmi_o, str(24 + m * 4))); dj = ir.ld_s(ir.iadd(dmj_o, str(24 + m * 4)))
        dai = ir.fma(bm_v, di, dai); daj = ir.fma(bm_v, dj, daj)
        dbm = ir.fmul(ir.fma(phi_j, dj, ir.fmul(phi_i, di)), chi)
        if m == 0:
            c = ir.fmul(s3l, dbm); g_ux = ir.fma(c, uy, g_ux); g_uy = ir.fma(c, ux, g_uy)
        elif m == 1:
            c = ir.fmul(s3l, dbm); g_uy = ir.fma(c, uz, g_uy); g_uz = ir.fma(c, uy, g_uz)
        elif m == 2:
            g_ux = ir.fma(ir.fneg(dbm), ux, g_ux); g_uy = ir.fma(ir.fneg(dbm), uy, g_uy)
            g_uz = ir.fma(ir.fmul(f32_lit(2.0), dbm), uz, g_uz)
        elif m == 3:
            c = ir.fmul(s3l, dbm); g_ux = ir.fma(c, uz, g_ux); g_uz = ir.fma(c, ux, g_uz)
        else:
            c = ir.fmul(s3l, dbm); g_ux = ir.fma(c, ux, g_ux); g_uy = ir.fma(ir.fneg(c), uy, g_uy)
    dE_dchi = ir.fma(phi_j, daj, ir.fma(phi_i, dai, dE_dchi))
    ci_tot = ir.fma(chi, dai, ir.ld_s(ir.iadd(dmi_o, "4")))
    cj_tot = ir.fma(chi, daj, ir.ld_s(ir.iadd(dmj_o, "4")))
    dE_dr_phi = ir.fma(cj_tot, ir.ld_s(ir.iadd(str(S_DJ0), tid)), ir.fmul(ci_tot, ir.ld_s(ir.iadd(str(S_DI0), tid))))
    dE_dr_phi = ir.fma(ir.ld_s(ir.iadd(dmj_o, "8")), ir.ld_s(ir.iadd(str(S_DJ1), tid)), ir.fma(ir.ld_s(ir.iadd(dmi_o, "8")), ir.ld_s(ir.iadd(str(S_DI1), tid)), dE_dr_phi))
    dE_dr = ir.fma(dE_dchi, dchi, dE_dr_phi)
    sc_u = ir.fma(ir.fneg(ir.dot3(g_ux, g_uy, g_uz, ux, uy, uz)), inv_r, dE_dr)
    fx1 = ir.fma(sc_u, ux, ir.fmul(g_ux, inv_r))
    fy1 = ir.fma(sc_u, uy, ir.fmul(g_uy, inv_r))
    fz1 = ir.fma(sc_u, uz, ir.fmul(g_uz, inv_r))
    ir.emit("  br label %p1_m\np1_m:")
    fx0 = ir.tmp("fx0"); fy0 = ir.tmp("fy0"); fz0 = ir.tmp("fz0")
    ir.emit(f"  {fx0} = phi float [ {zero}, %ld_dm_s ], [ {fx1}, %p1_go ]")
    ir.emit(f"  {fy0} = phi float [ {zero}, %ld_dm_s ], [ {fy1}, %p1_go ]")
    ir.emit(f"  {fz0} = phi float [ {zero}, %ld_dm_s ], [ {fz1}, %p1_go ]")

    e_next = ir.iadd(e0, str(e_step))
    ir.emit("  br label %elp\nelp:")
    ep = ir.tmp("e"); en = ir.tmp("en")
    fx = ir.tmp("fx"); fy = ir.tmp("fy"); fz = ir.tmp("fz")
    fxn = ir.tmp("fxn"); fyn = ir.tmp("fyn"); fzn = ir.tmp("fzn")
    ir.emit(f"  {ep} = phi i32 [ {e_next}, %p1_m ], [ {en}, %emerge ]")
    ir.emit(f"  {fx} = phi float [ {fx0}, %p1_m ], [ {fxn}, %emerge ]")
    ir.emit(f"  {fy} = phi float [ {fy0}, %p1_m ], [ {fyn}, %emerge ]")
    ir.emit(f"  {fz} = phi float [ {fz0}, %p1_m ], [ {fzn}, %emerge ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ep, re_end)}, label %ebody, label %red\nebody:")
    e64 = ir.sext64(ep)
    j_i = ir.ld_g("%src", e64, "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('ne', j_i, atom)}, label %ecomp, label %emerge\necomp:")
    re64 = ir.sext64(ir.ld_g("%rev_e", e64, "i32", 4))
    inv_r2 = ir.ld_g("%inv_r", e64)
    chi_2 = ir.ld_g("%chi", e64); dchi_2 = ir.ld_g("%dchi_dr", e64)
    ux2 = ir.ld_g("%u", e64); uy2 = ir.ld_g("%u", ir.iadd(E64, e64, "i64")); uz2 = ir.ld_g("%u", ir.iadd(ir.imul("2", E64, "i64"), e64, "i64"))
    dmj_b2 = ir.imul(j_i, "48"); dmj_o2 = ir.iadd(dmj_b2, o)
    ei_row = ir.ishl(e64, "4", "i64"); ej_row = ir.ishl(re64, "4", "i64")
    chi2_2 = ir.fmul(chi_2, chi_2)
    dd0_2 = ir.fadd(ir.ld_s(dmi_b), ir.ld_s(dmj_b2)); ddp_2 = ir.fadd(ir.ld_s(ir.iadd(dmi_b, "1")), ir.ld_s(ir.iadd(dmj_b2, "1")))
    dE_dchi2 = ir.sel(is_o0, ir.fma(ir.fmul(f32_lit(4.0), ir.fmul(chi_2, chi2_2)), ddp_2, ir.fmul(ir.fmul(f32_lit(2.0), chi_2), dd0_2)), zero)
    phi_i2 = ir.ld_g("%ephi", ir.iadd(ei_row, o64, "i64")); phi_j2 = ir.ld_g("%ephi", ir.iadd(ej_row, o64, "i64"))
    dai2 = zero; daj2 = zero; g_u2 = []
    for m, um in enumerate((ux2, uy2, uz2)):
        di = ir.ld_s(ir.iadd(dmi_o, str(12 + m * 4))); dj = ir.ld_s(ir.iadd(dmj_o2, str(12 + m * 4)))
        dai2 = ir.fma(um, di, dai2); daj2 = ir.fma(ir.fneg(um), dj, daj2)
        g_u2.append(ir.fmul(ir.fma(ir.fneg(phi_j2), dj, ir.fmul(phi_i2, di)), chi_2))
    g_ux2, g_uy2, g_uz2 = g_u2
    for m in range(5):
        bm_v = ir.ld_g("%b2", e64 if m == 0 else ir.iadd(ir.imul(str(m), E64, "i64"), e64, "i64"))
        di = ir.ld_s(ir.iadd(dmi_o, str(24 + m * 4))); dj = ir.ld_s(ir.iadd(dmj_o2, str(24 + m * 4)))
        dai2 = ir.fma(bm_v, di, dai2); daj2 = ir.fma(bm_v, dj, daj2)
        dbm = ir.fmul(ir.fma(phi_j2, dj, ir.fmul(phi_i2, di)), chi_2)
        if m == 0:
            c = ir.fmul(s3l, dbm); g_ux2 = ir.fma(c, uy2, g_ux2); g_uy2 = ir.fma(c, ux2, g_uy2)
        elif m == 1:
            c = ir.fmul(s3l, dbm); g_uy2 = ir.fma(c, uz2, g_uy2); g_uz2 = ir.fma(c, uy2, g_uz2)
        elif m == 2:
            g_ux2 = ir.fma(ir.fneg(dbm), ux2, g_ux2); g_uy2 = ir.fma(ir.fneg(dbm), uy2, g_uy2)
            g_uz2 = ir.fma(ir.fmul(f32_lit(2.0), dbm), uz2, g_uz2)
        elif m == 3:
            c = ir.fmul(s3l, dbm); g_ux2 = ir.fma(c, uz2, g_ux2); g_uz2 = ir.fma(c, ux2, g_uz2)
        else:
            c = ir.fmul(s3l, dbm); g_ux2 = ir.fma(c, ux2, g_ux2); g_uy2 = ir.fma(ir.fneg(c), uy2, g_uy2)
    dE_dchi2 = ir.fma(phi_j2, daj2, ir.fma(phi_i2, dai2, dE_dchi2))
    ci_t2 = ir.fma(chi_2, dai2, ir.ld_s(ir.iadd(dmi_o, "4"))); cj_t2 = ir.fma(chi_2, daj2, ir.ld_s(ir.iadd(dmj_o2, "4")))
    dE_dr_p2 = ir.fma(cj_t2, ir.ld_g("%ephi", ir.iadd(ej_row, ir.iadd("8", o64, "i64"), "i64")), ir.fmul(ci_t2, ir.ld_g("%ephi", ir.iadd(ei_row, ir.iadd("8", o64, "i64"), "i64"))))
    dE_dr_p2 = ir.fma(ir.ld_s(ir.iadd(dmj_o2, "8")), ir.ld_g("%ephi", ir.iadd(ej_row, ir.iadd("12", o64, "i64"), "i64")), ir.fma(ir.ld_s(ir.iadd(dmi_o, "8")), ir.ld_g("%ephi", ir.iadd(ei_row, ir.iadd("12", o64, "i64"), "i64")), dE_dr_p2))
    dE_dr2 = ir.fma(dE_dchi2, dchi_2, dE_dr_p2)
    sc_u2 = ir.fma(ir.fneg(ir.dot3(g_ux2, g_uy2, g_uz2, ux2, uy2, uz2)), inv_r2, dE_dr2)
    fx_u = ir.fadd(fx, ir.fma(sc_u2, ux2, ir.fmul(g_ux2, inv_r2)))
    fy_u = ir.fadd(fy, ir.fma(sc_u2, uy2, ir.fmul(g_uy2, inv_r2)))
    fz_u = ir.fadd(fz, ir.fma(sc_u2, uz2, ir.fmul(g_uz2, inv_r2)))
    ir.emit("  br label %emerge\nemerge:")
    ir.emit(f"  {fxn} = phi float [ {fx}, %ebody ], [ {fx_u}, %ecomp ]")
    ir.emit(f"  {fyn} = phi float [ {fy}, %ebody ], [ {fy_u}, %ecomp ]")
    ir.emit(f"  {fzn} = phi float [ {fz}, %ebody ], [ {fz_u}, %ecomp ]")
    ir.emit(f"  {en} = add i32 {ep}, {e_step}\n  br label %elp\nred:")

    for off in (16, 8, 4, 2, 1):
        fx = ir.fadd(fx, ir.shfl_xor_f32(fx, off))
        fy = ir.fadd(fy, ir.shfl_xor_f32(fy, off))
        fz = ir.fadd(fz, ir.shfl_xor_f32(fz, off))
    lane = ir.iand(tid, "31"); wid = ir.ilshr(tid, "5")
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %w_st, label %red_s\nw_st:")
    ir.st_s(ir.iadd(str(S_RED), wid), fx); ir.st_s(ir.iadd(str(S_RED + nw), wid), fy); ir.st_s(ir.iadd(str(S_RED + 2 * nw), wid), fz)
    ir.emit("  br label %red_s\nred_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %wb, label %done\nwb:")
    nf = ir.sitofp32("%N")
    ax, ay, az = ir.ld_s_const(S_RED), ir.ld_s_const(S_RED + nw), ir.ld_s_const(S_RED + 2 * nw)
    for w_i in range(1, nw):
        ax = ir.fadd(ax, ir.ld_s_const(S_RED + w_i))
        ay = ir.fadd(ay, ir.ld_s_const(S_RED + nw + w_i))
        az = ir.fadd(az, ir.ld_s_const(S_RED + 2 * nw + w_i))
    a3 = ir.imul(a64, "3", "i64")
    dfx = ir.fsub(ax, ir.ld_g("%f_true", a3))
    dfy = ir.fsub(ay, ir.ld_g("%f_true", ir.iadd(a3, "1", "i64")))
    dfz = ir.fsub(az, ir.ld_g("%f_true", ir.iadd(a3, "2", "i64")))
    c_f = ir.fdiv_fast(ir.fmul(f32_lit(-2.0), "%pf_w_k4"), ir.fmul(f32_lit(3.0), nf))
    ir.st_g("%v", a3, ir.fmul(c_f, dfx))
    ir.st_g("%v", ir.iadd(a3, "1", "i64"), ir.fmul(c_f, dfy))
    ir.st_g("%v", ir.iadd(a3, "2", "i64"), ir.fmul(c_f, dfz))
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return _add_optsize(ir.finish()), bx, smem_bytes


def _patch_m4_full_edge_preld(m4_ir: str) -> str:
    """3-stage idle-window SMEM preload for `m4_v12` (static edge arrays -> `%ephi` -> `pa_const`)."""
    m = re.search(
        r"(  %\S+ = icmp ult i32 (%\S+), 640\n  br i1 %\S+, label %pa_mom, label %pa_const\n)(pa_mom:\n.*?)(pa_const:\n.*?)(pa_s0:\n)",
        m4_ir, re.S,
    )
    assert m, "m4 pa_mom/pa_const not found"
    hdr = m4_ir[:m.start()]
    tid_v = m.group(2)
    atom_v = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)", hdr).group(1)
    a64_v = re.search(rf"  (%\S+) = sext i32 {re.escape(atom_v)} to i64", hdr).group(1)
    E64_v = re.search(r"  (%\S+) = sext i32 %E to i64", hdr).group(1)
    pa_const = m.group(4).replace("label %pa_s0", "label %m4p_wbg2")

    S_SRC = 6784; S_INVR = 6912; S_UX = 7040; S_UY = 7168; S_UZ = 7296
    S_CHI = 7424; S_DCHI = 7552; S_B2 = 7680
    S_PHI0 = 8320; S_DPHI0 = 8832; S_DPHI1 = 9344
    S_V = 9856

    sub = MtgpuIR("m4pre")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("m4pre", [], maxntidx=768)
    sub._id = 820000
    zero = f32_lit(0.0); s3l = f32_lit(S3)

    def st_s_i32(i: str, v: str) -> None:
        p = sub.tmp("si"); sub.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  store i32 {v}, ptr addrspace(3) {p}, align 4")

    eb = sub.ld_g("%row_ptr", a64_v, "i32", 4)
    ee = sub.ld_g("%row_ptr", sub.iadd(a64_v, "1", "i64"), "i32", 4)
    e_s0 = sub.iadd(eb, tid_v)
    sub.emit(f"  br i1 {sub.iand(sub.icmp('ult', tid_v, '128'), sub.icmp('slt', e_s0, ee), 'i1')}, label %m4p_s0, label %m4p_w0\nm4p_s0:")
    e_s0_64 = sub.sext64(e_s0)
    st_s_i32(sub.iadd(str(S_SRC), tid_v), sub.ld_g("%src", e_s0_64, "i32", 4))
    sub.st_s(sub.iadd(str(S_INVR), tid_v), sub.ld_g("%inv_r", e_s0_64))
    sub.st_s(sub.iadd(str(S_UX), tid_v), sub.ld_g("%u", e_s0_64))
    sub.st_s(sub.iadd(str(S_UY), tid_v), sub.ld_g("%u", sub.iadd(E64_v, e_s0_64, "i64")))
    sub.st_s(sub.iadd(str(S_UZ), tid_v), sub.ld_g("%u", sub.iadd(sub.imul("2", E64_v, "i64"), e_s0_64, "i64")))
    sub.st_s(sub.iadd(str(S_CHI), tid_v), sub.ld_g("%chi", e_s0_64))
    sub.st_s(sub.iadd(str(S_DCHI), tid_v), sub.ld_g("%dchi_dr", e_s0_64))
    for k in range(5):
        sub.st_s(sub.iadd(str(S_B2 + k * 128), tid_v), sub.ld_g("%b2", e_s0_64 if k == 0 else sub.iadd(sub.imul(str(k), E64_v, "i64"), e_s0_64, "i64")))
    sub.emit("  br label %m4p_w0\nm4p_w0:")

    sub.emit(f"  br i1 {sub.icmp('eq', tid_v, '0')}, label %m4p_w0sp, label %m4p_w0ws\nm4p_w0sp:")
    sub.emit("  %m4w0_gv = atomicrmw add ptr addrspace(1) %bg_0_m4, i32 0 monotonic, align 4")
    sub.emit("  %m4w0_ok = icmp sge i32 %m4w0_gv, %gen_val_m4")
    sub.emit("  br i1 %m4w0_ok, label %m4p_w0ws, label %m4p_w0sp\nm4p_w0ws:")
    sub.syncthreads()

    el1 = sub.ilshr(tid_v, "2"); o1 = sub.iand(tid_v, "3"); o1_64 = sub.zext64(o1)
    e_s1 = sub.iadd(eb, el1)
    sub.emit(f"  br i1 {sub.iand(sub.icmp('ult', tid_v, '512'), sub.icmp('slt', e_s1, ee), 'i1')}, label %m4p_s1, label %m4p_w1\nm4p_s1:")
    ep1 = sub.ishl(sub.sext64(e_s1), "4", "i64")
    sub.st_s(sub.iadd(str(S_PHI0), tid_v), sub.ld_g("%ephi", sub.iadd(ep1, o1_64, "i64")))
    sub.st_s(sub.iadd(str(S_DPHI0), tid_v), sub.ld_g("%ephi", sub.iadd(ep1, sub.iadd("8", o1_64, "i64"), "i64")))
    sub.st_s(sub.iadd(str(S_DPHI1), tid_v), sub.ld_g("%ephi", sub.iadd(ep1, sub.iadd("12", o1_64, "i64"), "i64")))
    sub.emit("  br label %m4p_w1\nm4p_w1:")

    sub.emit(f"  br i1 {sub.icmp('eq', tid_v, '0')}, label %m4p_w1sp, label %m4p_w1ws\nm4p_w1sp:")
    sub.emit("  %m4w1_gv = atomicrmw add ptr addrspace(1) %bg_1_m4, i32 0 monotonic, align 4")
    sub.emit("  %m4w1_ok = icmp sge i32 %m4w1_gv, %gen_val_m4")
    sub.emit("  br i1 %m4w1_ok, label %m4p_w1ws, label %m4p_w1sp\nm4p_w1ws:")
    sub.syncthreads()

    sub.emit(f"  br i1 {sub.icmp('uge', tid_v, '640')}, label %pa_const, label %m4p_wbg2")
    sub.end_kernel()
    pre_part = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"

    s3 = MtgpuIR("m4s3")
    s3.decl("declare float @llvm.fma.f32(float, float, float) #1")
    s3.begin_kernel("m4s3", [], maxntidx=768)
    s3._id = 850000

    def ld_s_i32_3(i: str) -> str:
        p = s3.tmp("li"); v = s3.tmp("lv"); s3.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4"); return v

    def ld_s4_3(i: str) -> List[str]:
        p = s3.tmp("p4"); v = s3.tmp("v4")
        s3.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
        out = []
        for k in range(4):
            e = s3.tmp("e4"); s3.emit(f"  {e} = extractelement <4 x float> {v}, i32 {k}"); out.append(e)
        return out

    s3.emit("m4p_wbg2:")
    s3.emit(f"  br i1 {s3.icmp('eq', tid_v, '0')}, label %m4p_w2sp, label %m4p_w2ws\nm4p_w2sp:")
    s3.emit("  %m4w2_gv = atomicrmw add ptr addrspace(1) %bg_2_m4, i32 0 monotonic, align 4")
    s3.emit("  %m4w2_ok = icmp sge i32 %m4w2_gv, %gen_val_m4")
    s3.emit("  br i1 %m4w2_ok, label %m4p_w2ws, label %m4p_w2sp\nm4p_w2ws:")
    s3.syncthreads()

    n3 = s3.imul("%N", "3")
    s3.emit(f"  br i1 {s3.icmp('slt', tid_v, n3)}, label %m4p_ldv, label %m4p_ldvs\nm4p_ldv:")
    s3.st_s(s3.iadd(str(S_V), tid_v), s3.ld_g("%v", s3.zext64(tid_v)))
    s3.emit("  br label %m4p_ldvs\nm4p_ldvs:")
    s3.syncthreads()

    s3.emit(f"  br i1 {s3.icmp('ult', tid_v, '640')}, label %pa_mom, label %pa_s0\npa_mom:")
    a3_s = s3.iadd(str(S_V), s3.imul(atom_v, "3"))
    vdx_m = s3.ld_s(a3_s); vdy_m = s3.ld_s(s3.iadd(a3_s, "1")); vdz_m = s3.ld_s(s3.iadd(a3_s, "2"))
    s3.emit(f"  br i1 {s3.icmp('ult', tid_v, '128')}, label %pa_g0, label %pa_ang")

    s3.emit("pa_g0:")
    es0 = s3.iadd(eb, tid_v)
    s3.emit(f"  br i1 {s3.icmp('slt', es0, ee)}, label %g0_p0, label %g0_p0m\ng0_p0:")
    s3_0s = s3.iadd(str(S_V), s3.imul(ld_s_i32_3(s3.iadd(str(S_SRC), tid_v)), "3"))
    dvx0 = s3.fsub(s3.ld_s(s3_0s), vdx_m); dvy0 = s3.fsub(s3.ld_s(s3.iadd(s3_0s, "1")), vdy_m); dvz0 = s3.fsub(s3.ld_s(s3.iadd(s3_0s, "2")), vdz_m)
    ux0 = s3.ld_s(s3.iadd(str(S_UX), tid_v)); uy0 = s3.ld_s(s3.iadd(str(S_UY), tid_v)); uz0 = s3.ld_s(s3.iadd(str(S_UZ), tid_v))
    rd0 = s3.dot3(ux0, uy0, uz0, dvx0, dvy0, dvz0)
    chi0 = s3.ld_s(s3.iadd(str(S_CHI), tid_v)); chid0 = s3.fmul(s3.ld_s(s3.iadd(str(S_DCHI), tid_v)), rd0); chi2_0 = s3.fmul(chi0, chi0)
    t4_0 = s3.ishl(tid_v, "2")
    dp0_a = ld_s4_3(s3.iadd(str(S_DPHI0), t4_0)); dp0_b = ld_s4_3(s3.iadd(str(S_DPHI1), t4_0))
    f0_vals = [
        s3.fmul(s3.fmul(f32_lit(2.0), chi0), chid0),
        s3.fmul(s3.fmul(f32_lit(4.0), s3.fmul(chi0, chi2_0)), chid0),
        *[s3.fmul(dp0_a[o], rd0) for o in range(4)],
        *[s3.fmul(dp0_b[o], rd0) for o in range(4)],
    ]
    s3.emit("  br label %g0_p0m\ng0_p0m:")
    ds0_i = [s3.tmp(f"ds0i_{c}") for c in range(10)]
    for c in range(10):
        s3.emit(f"  {ds0_i[c]} = phi float [ {zero}, %pa_g0 ], [ {f0_vals[c]}, %g0_p0 ]")
    es0_n = s3.iadd(es0, "128")
    s3.emit("  br label %pa_g0_lp\npa_g0_lp:")
    e0 = s3.tmp("es0"); e0n = s3.tmp("es0n")
    ds0_p = [s3.tmp(f"ds0_{c}") for c in range(10)]; ds0_n = [s3.tmp(f"ds0n_{c}") for c in range(10)]
    s3.emit(f"  {e0} = phi i32 [ {es0_n}, %g0_p0m ], [ {e0n}, %pa_g0_b ]")
    for c in range(10):
        s3.emit(f"  {ds0_p[c]} = phi float [ {ds0_i[c]}, %g0_p0m ], [ {ds0_n[c]}, %pa_g0_b ]")
    s3.emit(f"  br i1 {s3.icmp('slt', e0, ee)}, label %pa_g0_b, label %pa_g0_st\npa_g0_b:")
    e64_0 = s3.sext64(e0); s3_0g = s3.iadd(str(S_V), s3.imul(s3.ld_g("%src", e64_0, "i32", 4), "3"))
    dvx0g = s3.fsub(s3.ld_s(s3_0g), vdx_m); dvy0g = s3.fsub(s3.ld_s(s3.iadd(s3_0g, "1")), vdy_m); dvz0g = s3.fsub(s3.ld_s(s3.iadd(s3_0g, "2")), vdz_m)
    ux0g = s3.ld_g("%u", e64_0); uy0g = s3.ld_g("%u", s3.iadd(E64_v, e64_0, "i64")); uz0g = s3.ld_g("%u", s3.iadd(s3.imul("2", E64_v, "i64"), e64_0, "i64"))
    rd0g = s3.dot3(ux0g, uy0g, uz0g, dvx0g, dvy0g, dvz0g)
    chi0g = s3.ld_g("%chi", e64_0); chid0g = s3.fmul(s3.ld_g("%dchi_dr", e64_0), rd0g); chi2_0g = s3.fmul(chi0g, chi0g)
    s3.emit(f"  {ds0_n[0]} = call float @llvm.fma.f32(float {s3.fmul(f32_lit(2.0), chi0g)}, float {chid0g}, float {ds0_p[0]})")
    s3.emit(f"  {ds0_n[1]} = call float @llvm.fma.f32(float {s3.fmul(f32_lit(4.0), s3.fmul(chi0g, chi2_0g))}, float {chid0g}, float {ds0_p[1]})")
    ep0g = s3.ishl(e64_0, "4", "i64")
    dp0_ag = s3.ld_g4("%ephi", s3.iadd(ep0g, "8", "i64")); dp0_bg = s3.ld_g4("%ephi", s3.iadd(ep0g, "12", "i64"))
    for o in range(4):
        s3.emit(f"  {ds0_n[2 + o]} = call float @llvm.fma.f32(float {dp0_ag[o]}, float {rd0g}, float {ds0_p[2 + o]})")
    for o in range(4):
        s3.emit(f"  {ds0_n[6 + o]} = call float @llvm.fma.f32(float {dp0_bg[o]}, float {rd0g}, float {ds0_p[6 + o]})")
    s3.emit(f"  {e0n} = add nuw nsw i32 {e0}, 128\n  br label %pa_g0_lp\npa_g0_st:")
    sb0 = s3.iadd("192", tid_v)
    for c in range(10):
        s3.st_s(sb0 if c == 0 else s3.iadd(sb0, str(c * 128)), ds0_p[c])
    s3.emit("  br label %pa_s0")

    s3.emit("pa_ang:")
    t_an = s3.isub(tid_v, "128"); gid = s3.ilshr(t_an, "7"); ln_a = s3.iand(t_an, "127"); es_a = s3.iadd(eb, ln_a)
    is_g0 = s3.icmp("eq", gid, "0"); is_g1 = s3.icmp("eq", gid, "1"); is_g2 = s3.icmp("eq", gid, "2")
    s3.emit(f"  br i1 {s3.icmp('slt', es_a, ee)}, label %an_p0, label %an_p0m\nan_p0:")
    s3_as = s3.iadd(str(S_V), s3.imul(ld_s_i32_3(s3.iadd(str(S_SRC), ln_a)), "3"))
    dvxa = s3.fsub(s3.ld_s(s3_as), vdx_m); dvya = s3.fsub(s3.ld_s(s3.iadd(s3_as, "1")), vdy_m); dvza = s3.fsub(s3.ld_s(s3.iadd(s3_as, "2")), vdz_m)
    ira = s3.ld_s(s3.iadd(str(S_INVR), ln_a))
    uxa = s3.ld_s(s3.iadd(str(S_UX), ln_a)); uya = s3.ld_s(s3.iadd(str(S_UY), ln_a)); uza = s3.ld_s(s3.iadd(str(S_UZ), ln_a))
    rda = s3.dot3(uxa, uya, uza, dvxa, dvya, dvza)
    udxa = s3.fmul(s3.fma(s3.fneg(rda), uxa, dvxa), ira); udya = s3.fmul(s3.fma(s3.fneg(rda), uya, dvya), ira); udza = s3.fmul(s3.fma(s3.fneg(rda), uza, dvza), ira)
    s3.emit(f"  br i1 {is_g0}, label %ag0_0, label %ag0_c1\nag0_0:\n  br label %ag0_m\nag0_c1:")
    s3.emit(f"  br i1 {is_g1}, label %ag0_1, label %ag0_c2\nag0_1:")
    b1_1 = s3.ld_s(s3.iadd(str(S_B2), ln_a)); bd1_1 = s3.fmul(s3l, s3.fma(udxa, uya, s3.fmul(uxa, udya))); s3.emit("  br label %ag0_m\nag0_c2:")
    s3.emit(f"  br i1 {is_g2}, label %ag0_2, label %ag0_3\nag0_2:")
    b2_0 = s3.ld_s(s3.iadd(str(S_B2 + 128), ln_a)); bd2_0 = s3.fmul(s3l, s3.fma(udya, uza, s3.fmul(uya, udza)))
    un2_a = s3.fmul(f32_lit(2.0), s3.dot3(uxa, uya, uza, udxa, udya, udza))
    b2_1 = s3.ld_s(s3.iadd(str(S_B2 + 256), ln_a))
    bd2_1 = s3.fmul(f32_lit(0.5), s3.fma(f32_lit(6.0), s3.fmul(uza, udza), s3.fneg(un2_a))); s3.emit("  br label %ag0_m\nag0_3:")
    b3_0 = s3.ld_s(s3.iadd(str(S_B2 + 384), ln_a)); bd3_0 = s3.fmul(s3l, s3.fma(udxa, uza, s3.fmul(uxa, udza)))
    b3_1 = s3.ld_s(s3.iadd(str(S_B2 + 512), ln_a)); bd3_1 = s3.fmul(s3l, s3.fsub(s3.fmul(uxa, udxa), s3.fmul(uya, udya)))
    s3.emit("  br label %ag0_m\nag0_m:")
    bv0 = s3.tmp("bv0"); bdv0 = s3.tmp("bdv0"); bv1 = s3.tmp("bv1"); bdv1 = s3.tmp("bdv1")
    s3.emit(f"  {bv0}  = phi float [ {uxa}, %ag0_0 ], [ {uza}, %ag0_1 ], [ {b2_0}, %ag0_2 ], [ {b3_0}, %ag0_3 ]")
    s3.emit(f"  {bdv0} = phi float [ {udxa}, %ag0_0 ], [ {udza}, %ag0_1 ], [ {bd2_0}, %ag0_2 ], [ {bd3_0}, %ag0_3 ]")
    s3.emit(f"  {bv1}  = phi float [ {uya}, %ag0_0 ], [ {b1_1}, %ag0_1 ], [ {b2_1}, %ag0_2 ], [ {b3_1}, %ag0_3 ]")
    s3.emit(f"  {bdv1} = phi float [ {udya}, %ag0_0 ], [ {bd1_1}, %ag0_1 ], [ {bd2_1}, %ag0_2 ], [ {bd3_1}, %ag0_3 ]")
    chia = s3.ld_s(s3.iadd(str(S_CHI), ln_a)); chida = s3.fmul(s3.ld_s(s3.iadd(str(S_DCHI), ln_a)), rda)
    ln4 = s3.ishl(ln_a, "2")
    phi_a = ld_s4_3(s3.iadd(str(S_PHI0), ln4)); dphi_a = ld_s4_3(s3.iadd(str(S_DPHI0), ln4))
    fa_vals: List[str] = [""] * 8
    for o in range(4):
        pco = s3.fmul(phi_a[o], chia); pcdo = s3.fma(s3.fmul(dphi_a[o], rda), chia, s3.fmul(phi_a[o], chida))
        fa_vals[o] = s3.fma(bdv0, pco, s3.fmul(bv0, pcdo))
        fa_vals[4 + o] = s3.fma(bdv1, pco, s3.fmul(bv1, pcdo))
    s3.emit("  br label %an_p0m\nan_p0m:")
    da_i = [s3.tmp(f"dai_{c}") for c in range(8)]
    for c in range(8):
        s3.emit(f"  {da_i[c]} = phi float [ {zero}, %pa_ang ], [ {fa_vals[c]}, %ag0_m ]")
    esa_n = s3.iadd(es_a, "128")
    s3.emit("  br label %pa_a_lp\npa_a_lp:")
    ea = s3.tmp("ea"); ean = s3.tmp("ean")
    dap = [s3.tmp(f"dap{c}") for c in range(8)]; dan = [s3.tmp(f"dan{c}") for c in range(8)]
    s3.emit(f"  {ea} = phi i32 [ {esa_n}, %an_p0m ], [ {ean}, %ag_m ]")
    for c in range(8):
        s3.emit(f"  {dap[c]} = phi float [ {da_i[c]}, %an_p0m ], [ {dan[c]}, %ag_m ]")
    s3.emit(f"  br i1 {s3.icmp('slt', ea, ee)}, label %pa_a_b, label %pa_a_st\npa_a_b:")
    ea64 = s3.sext64(ea); s3ag = s3.iadd(str(S_V), s3.imul(s3.ld_g("%src", ea64, "i32", 4), "3"))
    dvxag = s3.fsub(s3.ld_s(s3ag), vdx_m); dvyag = s3.fsub(s3.ld_s(s3.iadd(s3ag, "1")), vdy_m); dvzag = s3.fsub(s3.ld_s(s3.iadd(s3ag, "2")), vdz_m)
    irag = s3.ld_g("%inv_r", ea64); uxag = s3.ld_g("%u", ea64); uyag = s3.ld_g("%u", s3.iadd(E64_v, ea64, "i64")); uzag = s3.ld_g("%u", s3.iadd(s3.imul("2", E64_v, "i64"), ea64, "i64"))
    rdag = s3.dot3(uxag, uyag, uzag, dvxag, dvyag, dvzag)
    udxag = s3.fmul(s3.fma(s3.fneg(rdag), uxag, dvxag), irag); udyag = s3.fmul(s3.fma(s3.fneg(rdag), uyag, dvyag), irag); udzag = s3.fmul(s3.fma(s3.fneg(rdag), uzag, dvzag), irag)
    s3.emit(f"  br i1 {is_g0}, label %ag_0, label %ag_c1\nag_0:\n  br label %ag_m\nag_c1:")
    s3.emit(f"  br i1 {is_g1}, label %ag_1, label %ag_c2\nag_1:")
    b1_1g = s3.ld_g("%b2", ea64); bd1_1g = s3.fmul(s3l, s3.fma(udxag, uyag, s3.fmul(uxag, udyag))); s3.emit("  br label %ag_m\nag_c2:")
    s3.emit(f"  br i1 {is_g2}, label %ag_2, label %ag_3\nag_2:")
    b2_0g = s3.ld_g("%b2", s3.iadd(E64_v, ea64, "i64")); bd2_0g = s3.fmul(s3l, s3.fma(udyag, uzag, s3.fmul(uyag, udzag)))
    un2_ag = s3.fmul(f32_lit(2.0), s3.dot3(uxag, uyag, uzag, udxag, udyag, udzag))
    b2_1g = s3.ld_g("%b2", s3.iadd(s3.imul("2", E64_v, "i64"), ea64, "i64"))
    bd2_1g = s3.fmul(f32_lit(0.5), s3.fma(f32_lit(6.0), s3.fmul(uzag, udzag), s3.fneg(un2_ag))); s3.emit("  br label %ag_m\nag_3:")
    b3_0g = s3.ld_g("%b2", s3.iadd(s3.imul("3", E64_v, "i64"), ea64, "i64")); bd3_0g = s3.fmul(s3l, s3.fma(udxag, uzag, s3.fmul(uxag, udzag)))
    b3_1g = s3.ld_g("%b2", s3.iadd(s3.imul("4", E64_v, "i64"), ea64, "i64")); bd3_1g = s3.fmul(s3l, s3.fsub(s3.fmul(uxag, udxag), s3.fmul(uyag, udyag)))
    s3.emit("  br label %ag_m\nag_m:")
    bv0g = s3.tmp("bv0g"); bdv0g = s3.tmp("bdv0g"); bv1g = s3.tmp("bv1g"); bdv1g = s3.tmp("bdv1g")
    s3.emit(f"  {bv0g}  = phi float [ {uxag}, %ag_0 ], [ {uzag}, %ag_1 ], [ {b2_0g}, %ag_2 ], [ {b3_0g}, %ag_3 ]")
    s3.emit(f"  {bdv0g} = phi float [ {udxag}, %ag_0 ], [ {udzag}, %ag_1 ], [ {bd2_0g}, %ag_2 ], [ {bd3_0g}, %ag_3 ]")
    s3.emit(f"  {bv1g}  = phi float [ {uyag}, %ag_0 ], [ {b1_1g}, %ag_1 ], [ {b2_1g}, %ag_2 ], [ {b3_1g}, %ag_3 ]")
    s3.emit(f"  {bdv1g} = phi float [ {udyag}, %ag_0 ], [ {bd1_1g}, %ag_1 ], [ {bd2_1g}, %ag_2 ], [ {bd3_1g}, %ag_3 ]")
    chiag = s3.ld_g("%chi", ea64); chidag = s3.fmul(s3.ld_g("%dchi_dr", ea64), rdag)
    epag = s3.ishl(ea64, "4", "i64"); phi_ag = s3.ld_g4("%ephi", epag); dphi_ag = s3.ld_g4("%ephi", s3.iadd(epag, "8", "i64"))
    for o in range(4):
        pco = s3.fmul(phi_ag[o], chiag); pcdo = s3.fma(s3.fmul(dphi_ag[o], rdag), chiag, s3.fmul(phi_ag[o], chidag))
        s3.emit(f"  {dan[o]} = fadd float {dap[o]}, {s3.fma(bdv0g, pco, s3.fmul(bv0g, pcdo))}")
        s3.emit(f"  {dan[4 + o]} = fadd float {dap[4 + o]}, {s3.fma(bdv1g, pco, s3.fmul(bv1g, pcdo))}")
    s3.emit(f"  {ean} = add nuw nsw i32 {ea}, 128\n  br label %pa_a_lp\npa_a_st:")
    sb_a = s3.iadd(s3.iadd("1472", s3.ishl(gid, "10")), ln_a)
    for c in range(8):
        s3.st_s(sb_a if c == 0 else s3.iadd(sb_a, str(c * 128)), dap[c])
    s3.emit("  br label %pa_s0")
    s3.end_kernel()
    s3_part = s3.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"

    return hdr + pre_part + pa_const + s3_part + "pa_s0:\n" + m4_ir[m.end():]


def _patch_m4_novsync(m4_pre_ir: str) -> str:
    """Drop `%v` SMEM copy + `m4p_ldvs` sync; read `%v[0..N*3-1]` directly from L1D/L2."""
    s, n1 = re.subn(
        r"  %\S+ = mul i32 %N, 3\n  %\S+ = icmp slt i32 %\S+, %\S+\n  br i1 %\S+, label %m4p_ldv, label %m4p_ldvs\n"
        r"m4p_ldv:\n(?:  [^\n]+\n)+?  br label %m4p_ldvs\nm4p_ldvs:\n  tail call void @llvm\.musa\.syncthreads\.lm\(\)\n",
        "", m4_pre_ir, count=1,
    )
    assert n1 == 1, "m4p_ldv block not found"
    bases = re.findall(r"  (%\S+) = add i32 9856, (%\S+)\n", s)
    assert len(bases) == 5, f"expected 5 S_V bases, got {len(bases)}"
    for bv, mv in bases:
        s = s.replace(f"  {bv} = add i32 9856, {mv}\n", f"  {bv}_64 = sext i32 {mv} to i64\n", 1)
        s, c0 = re.subn(
            rf"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 {re.escape(bv)}\n"
            rf"  (%\S+) = load float, ptr addrspace\(3\) \1, align 4\n",
            f"  \\1 = getelementptr float, ptr addrspace(1) %v, i64 {bv}_64\n"
            f"  \\2 = load float, ptr addrspace(1) \\1, align 4\n", s, count=1,
        )
        assert c0 == 1
        for off in ("1", "2"):
            s, co = re.subn(
                rf"  (%\S+) = add i32 {re.escape(bv)}, {off}\n"
                rf"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 \1\n"
                rf"  (%\S+) = load float, ptr addrspace\(3\) \2, align 4\n",
                f"  \\1 = add i64 {bv}_64, {off}\n"
                f"  \\2 = getelementptr float, ptr addrspace(1) %v, i64 \\1\n"
                f"  \\3 = load float, ptr addrspace(1) \\2, align 4\n", s, count=1,
            )
            assert co == 1, f"failed off={off} for {bv}"
    return s


def _patch_m4_defer_ro(m4_pre_ir: str) -> str:
    """Signal `%bg_3` right after `bm/bmd` writes; defer `%ro_acc` atomics behind `k6` (`%bg_4`)."""
    i_s1 = m4_pre_ir.index("pd1_s:\n")
    i_s1e = m4_pre_ir.index("tail call void @llvm.musa.syncthreads.lm()\n", i_s1) + len("tail call void @llvm.musa.syncthreads.lm()\n")
    head = m4_pre_ir[:i_s1e]
    tail = m4_pre_ir[i_s1e:]
    tid_v = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", head).group(1)

    def grab_blk(lbl: str, nxt_lbl: str) -> str:
        a = tail.index(f"{lbl}:\n")
        b = tail.index(f"{nxt_lbl}:\n", a)
        return tail[a:b]

    blk_pbp1 = grab_blk("pbp_w1",  "pbp_w2").replace("label %done", "label %m4_sig3")
    blk_pbp2 = grab_blk("pbp_w2",  "pd2")
    blk_w2   = grab_blk("pd2_w2",  "pd2_hi").replace("label %done", "label %m4_sig3")
    blk_gwp  = grab_blk("pd2_gwp", "pd2_gw2")
    blk_gw2  = grab_blk("pd2_gw2", "done")
    rest_done = tail[tail.index("done:\n"):]

    new_pd2 = [
        f"  %df_lt32 = icmp ult i32 {tid_v}, 32",
        "  br i1 %df_lt32, label %pd2_w2, label %df_cx1",
        "df_cx1:",
        f"  %df_ge224 = icmp uge i32 {tid_v}, 224",
        f"  %df_lt256 = icmp ult i32 {tid_v}, 256",
        "  %df_isx1 = and i1 %df_ge224, %df_lt256",
        "  br i1 %df_isx1, label %pbp_w1, label %m4_sig3",
        blk_w2.rstrip(),
        blk_pbp1.rstrip(),
        "m4_sig3:",
        "  tail call void @llvm.musa.syncthreads.lm()",
        f"  %m4s3_t0 = icmp eq i32 {tid_v}, 0",
        "  br i1 %m4s3_t0, label %m4s3_s, label %pd2_ro_go",
        "m4s3_s:",
        "  %m4s3_o = atomicrmw add ptr addrspace(1) %bc_3_m4, i32 1 monotonic, align 4",
        "  %m4s3_l = icmp eq i32 %m4s3_o, %nm1_m4",
        "  br i1 %m4s3_l, label %m4s3_p, label %pd2_ro_go",
        "m4s3_p:",
        "  %m4s3_z = atomicrmw xchg ptr addrspace(1) %bc_3_m4, i32 0 monotonic, align 4",
        "  %m4s3_g = atomicrmw xchg ptr addrspace(1) %bg_3_m4, i32 %gen_val_m4 monotonic, align 4",
        "  br label %pd2_ro_go",
        "pd2_ro_go:",
        f"  %ro_ge32 = icmp uge i32 {tid_v}, 32",
        f"  %ro_lt224 = icmp ult i32 {tid_v}, 224",
        "  %ro_islo = and i1 %ro_ge32, %ro_lt224",
        "  br i1 %ro_islo, label %pd2_hi, label %ro_c2",
        "pd2_hi:",
        f"  %ro_lt96 = icmp ult i32 {tid_v}, 96",
        "  br i1 %ro_lt96, label %pd2_gwp, label %pd2_gw2",
        "ro_c2:",
        f"  %ro_ge256 = icmp uge i32 {tid_v}, 256",
        f"  %ro_lt288 = icmp ult i32 {tid_v}, 288",
        "  %ro_isgw1 = and i1 %ro_ge256, %ro_lt288",
        "  br i1 %ro_isgw1, label %pbp_w2, label %done",
        blk_gwp.rstrip(),
        blk_gw2.rstrip(),
        blk_pbp2.rstrip(),
        rest_done,
    ]
    return head + "\n".join(new_pd2)


def _emit_k6_1sync_512_preld(fn_name: str = "t_k6") -> Tuple[str, int, int]:
    """1-sync-post-`%bg_3` 512t (16 warps, 1 warp/edge) full-preloaded `k6_tc_h16`."""
    bx = 512
    STR_RB, STR_V, STR_SW, STR_PF = 17, 50, 17, 34
    S_RB, S_DRB = 0, 272
    S_V, S_VD = 544, 1344
    S_SW, S_DSW = 2144, 2560
    S_PF = 2976
    S_R = 3520; S_FK = 3536; S_IFK = 3552
    S_W0 = 3568; S_W1 = 4336
    S_CA1 = 4528; S_CA2 = 4912; S_CB1 = 5296; S_CB2 = 5680
    S_E1 = 6064; S_SRC = 6080; S_DST = 6096; S_P0 = 6112; S_P1 = 6128
    S_CHI = 6144; S_CHID = 6160; S_RDOT = 6176
    S_UX = 6192; S_UY = 6208; S_UZ = 6224; S_UDX = 6240; S_UDY = 6256; S_UDZ = 6272
    S_B2 = 6288; S_DB2 = 6368
    S_G = 6448; S_DG = 6576; S_SC = 6704
    smem_bytes = 7248 * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32>, <8 x i32>, <8 x i32>, i32, i32, i32) #1")
    ir.decl("declare <4 x i32> @llvm.musa.tfmma.m16n8k8.mma(<4 x i32>, <2 x i32>, <4 x i32>, i32, i32, i32) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %pf",
        "ptr addrspace(1) readonly %he_src", "ptr addrspace(1) readonly %he_dst",
        "ptr addrspace(1) readonly %he_e1", "ptr addrspace(1) readonly %he_p0",
        "ptr addrspace(1) readonly %he_p1", "ptr addrspace(1) readonly %he_r",
        "ptr addrspace(1) readonly %he_inv_r", "ptr addrspace(1) readonly %he_u",
        "ptr addrspace(1) readonly %he_chi", "ptr addrspace(1) readonly %he_dchi",
        "ptr addrspace(1) readonly %he_b2", "ptr addrspace(1) readonly %hec",
        "ptr addrspace(1) readonly %hec_h", "ptr addrspace(1) readonly %v",
        "ptr addrspace(1) readonly %bm", "ptr addrspace(1) readonly %bmd",
        "ptr addrspace(1) %rad_acc", "ptr addrspace(1) %bg_m4",
        "i32 %N", "i32 %E_half", "i32 %P", "i32 %n_stripes", "i32 %gen_m4",
    ], maxntidx=bx)

    tid = ir.tid_x(); bid = ir.ctaid_x()
    wid = ir.ilshr(tid, "5"); lane = ir.iand(tid, "31")
    zero = f32_lit(0.0); Eh64 = ir.sext64("%E_half")
    st_off = ir.imul(ir.zext64(ir.iand(bid, ir.isub("%n_stripes", "1"))), "1232", "i64")
    bH = ir.ishl(bid, "4")

    def st_s_i32(i: str, v: str) -> None:
        p = ir.tmp("si"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  store i32 {v}, ptr addrspace(3) {p}, align 4")

    def ld_s_i32(i: str) -> str:
        p = ir.tmp("li"); v = ir.tmp("lv"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4"); return v

    def st_s4(base_i: str, v4: List[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4"); ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}"); t = nt
        sp = ir.tmp("sp4"); ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def ld_s4_f(base_i: str) -> List[str]:
        sp = ir.tmp("l4f"); v = ir.tmp("l4fv"); ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <4 x float> {v}, i32 {k}"), e)[1])(ir.tmp("f4e")) for k in range(4)]

    def pack_vi(vals: List[str]) -> str:
        cur = "undef"
        for k, v in enumerate(vals):
            nt = ir.tmp("pv"); ir.emit(f"  {nt} = insertelement <{len(vals)} x i32> {cur}, i32 {v}, i32 {k}"); cur = nt
        return cur

    def unpack_vf(vi: str, n: int) -> List[str]:
        vf = ir.tmp("uvf"); ir.emit(f"  {vf} = bitcast <{n} x i32> {vi} to <{n} x float>")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <{n} x float> {vf}, i32 {k}"), e)[1])(ir.tmp("ue")) for k in range(n)]

    def ld_s4_i(base_i: str) -> List[str]:
        sp = ir.tmp("l4p"); v = ir.tmp("l4v"); ir.emit(f"  {sp} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <4 x i32>, ptr addrspace(3) {sp}, align 4")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <4 x i32> {v}, i32 {k}"), e)[1])(ir.tmp("l4e")) for k in range(4)]

    def ld_s2_i(base_i: str) -> List[str]:
        sp = ir.tmp("l2p"); v = ir.tmp("l2v"); ir.emit(f"  {sp} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <2 x i32>, ptr addrspace(3) {sp}, align 8")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <2 x i32> {v}, i32 {k}"), e)[1])(ir.tmp("l2e")) for k in range(2)]

    def ld_gh8(idx64: str) -> List[str]:
        p = ir.tmp("hp8"); vh = ir.tmp("v8h"); vf = ir.tmp("v8f")
        ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}\n  {vh} = load <8 x half>, ptr addrspace(1) {p}, align 16\n  {vf} = fpext <8 x half> {vh} to <8 x float>")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <8 x float> {vf}, i32 {k}"), e)[1])(ir.tmp("h8e")) for k in range(6)]

    def atomic_fadd_rad(idx64: str, val: str) -> None:
        p = ir.tmp("rp"); old = ir.tmp("ro")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) %rad_acc, i64 {ir.iadd(st_off, idx64, 'i64')}\n  {old} = atomicrmw fadd ptr addrspace(1) {p}, float {val} monotonic, align 4")

    # Phase 0 preload (hidden behind `m4`)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '192')}, label %pl_w0, label %pl_c1\npl_w0:")
    t4a = ir.ishl(tid, "2"); st_s4(ir.iadd(str(S_W0), t4a), ir.ld_g4("%theta", ir.zext64(ir.iadd("16", t4a))))
    ir.emit("  br label %pl_geom_c\npl_c1:")
    lt1 = ir.isub(tid, "192")
    ir.emit(f"  br i1 {ir.icmp('ult', lt1, '48')}, label %pl_w1, label %pl_c2\npl_w1:")
    w1t = ir.ishl(lt1, "2"); st_s4(ir.iadd(str(S_W1), w1t), ir.ld_g4("%theta", ir.zext64(ir.iadd("784", w1t))))
    ir.emit("  br label %pl_geom_c\npl_c2:")
    lt2 = ir.isub(tid, "240")
    ir.emit(f"  br i1 {ir.icmp('ult', lt2, '16')}, label %pl_fk, label %pl_geom_c\npl_fk:")
    fkv = ir.ld_g("%theta", ir.zext64(lt2))
    ir.st_s(ir.iadd(str(S_FK), lt2), fkv)
    ir.st_s(ir.iadd(str(S_IFK), lt2), ir.frcp(ir.sel(ir.fcmp("oeq", fkv, zero), f32_lit(1.0), fkv)))
    ir.emit("  br label %pl_geom_c\npl_geom_c:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '16')}, label %pl_edg, label %pl_rb_c\npl_edg:")
    h_e = ir.iadd(bH, tid)
    ir.emit(f"  br i1 {ir.icmp('slt', h_e, '%E_half')}, label %pl_edg_v, label %pl_edg_z\npl_edg_v:")
    he64 = ir.sext64(h_e)
    ir.st_s(ir.iadd(str(S_R), tid), ir.ld_g("%he_r", he64))
    e1v = ir.ld_g("%he_e1", he64, "i32", 4); st_s_i32(ir.iadd(str(S_E1), tid), e1v)
    s0v = ir.ld_g("%he_src", he64, "i32", 4); d0v = ir.ld_g("%he_dst", he64, "i32", 4)
    st_s_i32(ir.iadd(str(S_SRC), tid), s0v); st_s_i32(ir.iadd(str(S_DST), tid), d0v)
    st_s_i32(ir.iadd(str(S_P0), tid), ir.ld_g("%he_p0", he64, "i32", 4))
    st_s_i32(ir.iadd(str(S_P1), tid), ir.ld_g("%he_p1", he64, "i32", 4))
    s3_e = ir.imul(ir.sext64(s0v), "3", "i64"); d3_e = ir.imul(ir.sext64(d0v), "3", "i64")
    dvx = ir.fsub(ir.ld_g("%v", s3_e), ir.ld_g("%v", d3_e))
    dvy = ir.fsub(ir.ld_g("%v", ir.iadd(s3_e, "1", "i64")), ir.ld_g("%v", ir.iadd(d3_e, "1", "i64")))
    dvz = ir.fsub(ir.ld_g("%v", ir.iadd(s3_e, "2", "i64")), ir.ld_g("%v", ir.iadd(d3_e, "2", "i64")))
    invr = ir.ld_g("%he_inv_r", he64)
    ux = ir.ld_g("%he_u", he64); uy = ir.ld_g("%he_u", ir.iadd(Eh64, he64, "i64")); uz = ir.ld_g("%he_u", ir.iadd(ir.imul("2", Eh64, "i64"), he64, "i64"))
    rdot = ir.dot3(ux, uy, uz, dvx, dvy, dvz)
    chi = ir.ld_g("%he_chi", he64); chid = ir.fmul(ir.ld_g("%he_dchi", he64), rdot)
    udx = ir.fmul(ir.fma(ir.fneg(rdot), ux, dvx), invr); udy = ir.fmul(ir.fma(ir.fneg(rdot), uy, dvy), invr); udz = ir.fmul(ir.fma(ir.fneg(rdot), uz, dvz), invr)
    ir.st_s(ir.iadd(str(S_CHI), tid), chi); ir.st_s(ir.iadd(str(S_CHID), tid), chid); ir.st_s(ir.iadd(str(S_RDOT), tid), rdot)
    ir.st_s(ir.iadd(str(S_UX), tid), ux); ir.st_s(ir.iadd(str(S_UY), tid), uy); ir.st_s(ir.iadd(str(S_UZ), tid), uz)
    ir.st_s(ir.iadd(str(S_UDX), tid), udx); ir.st_s(ir.iadd(str(S_UDY), tid), udy); ir.st_s(ir.iadd(str(S_UDZ), tid), udz)
    s3l = f32_lit(S3)
    b2s = [ir.ld_g("%he_b2", he64 if k == 0 else ir.iadd(ir.imul(str(k), Eh64, "i64"), he64, "i64")) for k in range(5)]
    un2d = ir.fmul(f32_lit(2.0), ir.dot3(ux, uy, uz, udx, udy, udz))
    db2s = [
        ir.fmul(s3l, ir.fma(udx, uy, ir.fmul(ux, udy))),
        ir.fmul(s3l, ir.fma(udy, uz, ir.fmul(uy, udz))),
        ir.fmul(f32_lit(0.5), ir.fma(f32_lit(6.0), ir.fmul(uz, udz), ir.fneg(un2d))),
        ir.fmul(s3l, ir.fma(udx, uz, ir.fmul(ux, udz))),
        ir.fmul(s3l, ir.fsub(ir.fmul(ux, udx), ir.fmul(uy, udy))),
    ]
    for k in range(5):
        ir.st_s(ir.iadd(str(S_B2 + k * 16), tid), b2s[k]); ir.st_s(ir.iadd(str(S_DB2 + k * 16), tid), db2s[k])
    ir.emit("  br label %pl_rb_c\npl_edg_z:")
    ir.st_s(ir.iadd(str(S_R), tid), zero); st_s_i32(ir.iadd(str(S_E1), tid), "-1")
    ir.emit("  br label %pl_rb_c\npl_rb_c:")

    h_w = ir.iadd(bH, wid); h_ok = ir.icmp("slt", h_w, "%E_half")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '16')}, label %pl_rb, label %pl_hh_c\npl_rb:")
    t_off0 = ir.iadd(ir.imul(lane, str(STR_RB)), wid)
    ir.emit(f"  br i1 {h_ok}, label %pl_rb_v, label %pl_rb_z\npl_rb_v:")
    hw64 = ir.sext64(h_w); hec_r0 = ir.imul(hw64, "48", "i64")
    ir.st_s(t_off0, ir.ld_g("%hec", ir.iadd(hec_r0, ir.iadd(str(HEC_RBF), ir.zext64(lane), "i64"), "i64")))
    ir.st_s(ir.iadd(str(S_DRB), t_off0), ir.ld_g("%hec", ir.iadd(hec_r0, ir.iadd(str(HEC_DRBF), ir.zext64(lane), "i64"), "i64")))
    is_s1_0 = ir.icmp("uge", lane, "8"); o0 = ir.iand(lane, "7"); sc_idx = ir.iadd(ir.ishl(wid, "4"), lane)
    ir.emit(f"  br i1 {is_s1_0}, label %pl_sc1, label %pl_gdg\npl_gdg:")
    g_off0 = ir.iadd(ir.ishl(wid, "3"), o0); o0_64 = ir.zext64(o0)
    ir.st_s(ir.iadd(str(S_G), g_off0), ir.ld_g("%hec", ir.iadd(hec_r0, ir.iadd(str(HEC_G), o0_64, "i64"), "i64")))
    ir.st_s(ir.iadd(str(S_DG), g_off0), ir.ld_g("%hec", ir.iadd(hec_r0, ir.iadd(str(HEC_DG), o0_64, "i64"), "i64")))
    p0_0 = ir.ld_g("%he_p0", hw64, "i32", 4)
    ir.st_s(ir.iadd(str(S_SC), sc_idx), ir.ld_g("%pf", ir.zext64(ir.iadd(ir.ishl(p0_0, "3"), o0))))
    ir.emit("  br label %pl_hh_c\npl_sc1:")
    e1_0 = ir.ld_g("%he_e1", hw64, "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('sge', e1_0, '0')}, label %pl_sc1v, label %pl_hh_c\npl_sc1v:")
    p1_0 = ir.ld_g("%he_p1", hw64, "i32", 4)
    ir.st_s(ir.iadd(str(S_SC), sc_idx), ir.ld_g("%pf", ir.zext64(ir.iadd(ir.ishl(p1_0, "3"), o0))))
    ir.emit("  br label %pl_hh_c\npl_rb_z:")
    ir.st_s(t_off0, zero); ir.st_s(ir.iadd(str(S_DRB), t_off0), zero)
    ir.emit("  br label %pl_hh_c\npl_hh_c:")

    ir.emit(f"  br i1 {ir.icmp('ult', lane, '24')}, label %pl_hh, label %w_m4_chk\npl_hh:")
    sw_to = ir.iadd(ir.imul(lane, str(STR_SW)), wid)
    ca_ix = ir.iadd(ir.imul(wid, "24"), lane)
    ir.emit(f"  br i1 {h_ok}, label %pl_hh_v, label %pl_hh_z\npl_hh_v:")
    hech_r = ir.imul(ir.sext64(h_w), "192", "i64")
    sw0, dsw0, ca1_0, ca2_0, cb1_0, cb2_0 = ld_gh8(ir.iadd(hech_r, ir.ishl(ir.zext64(lane), "3", "i64"), "i64"))
    ir.st_s(ir.iadd(str(S_SW), sw_to), sw0); ir.st_s(ir.iadd(str(S_DSW), sw_to), dsw0)
    ir.st_s(ir.iadd(str(S_CA1), ca_ix), ca1_0); ir.st_s(ir.iadd(str(S_CA2), ca_ix), ca2_0)
    ir.st_s(ir.iadd(str(S_CB1), ca_ix), cb1_0); ir.st_s(ir.iadd(str(S_CB2), ca_ix), cb2_0)
    ir.emit("  br label %w_m4_chk\npl_hh_z:")
    ir.st_s(ir.iadd(str(S_SW), sw_to), zero); ir.st_s(ir.iadd(str(S_DSW), sw_to), zero)
    ir.emit("  br label %w_m4_chk\nw_m4_chk:")

    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %wm4_sp, label %wm4_ws\nwm4_sp:")
    ir.emit("  %wm4_gv = atomicrmw add ptr addrspace(1) %bg_m4, i32 0 monotonic, align 4")
    ir.emit("  %wm4_ok = icmp sge i32 %wm4_gv, %gen_m4")
    ir.emit("  br i1 %wm4_ok, label %wm4_ws, label %wm4_sp\nwm4_ws:")
    ir.syncthreads()

    pfb1 = ir.iadd(str(S_PF), ir.imul(wid, str(STR_PF)))
    ir.emit(f"  br i1 {h_ok}, label %s12_val, label %s12_z\ns12_val:")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '16')}, label %s1_act, label %s1_mrg\ns1_act:")
    is_s1 = ir.icmp("uge", lane, "8"); o = ir.iand(lane, "7"); o64 = ir.zext64(o)
    e1_i = ld_s_i32(ir.iadd(str(S_E1), wid))
    ir.emit(f"  br i1 {ir.iand(is_s1, ir.icmp('slt', e1_i, '0'), 'i1')}, label %s1_sz, label %s1_go\ns1_go:")
    at_use = ir.sel(is_s1, ld_s_i32(ir.iadd(str(S_SRC), wid)), ld_s_i32(ir.iadd(str(S_DST), wid)), "i32")
    du40 = ir.imul(ir.sext64(at_use), "40", "i64")
    chi = ir.ld_s(ir.iadd(str(S_CHI), wid)); chi_dot = ir.ld_s(ir.iadd(str(S_CHID), wid)); r_dot = ir.ld_s(ir.iadd(str(S_RDOT), wid))
    bphi0 = ir.ld_g("%bm", ir.iadd(du40, o64, "i64")); bphid0 = ir.ld_g("%bmd", ir.iadd(du40, o64, "i64"))
    ir.emit(f"  br i1 {ir.icmp('ult', o, '4')}, label %s1_ang, label %s1_m\ns1_ang:")
    sgn = ir.sel(is_s1, f32_lit(-1.0), f32_lit(1.0)); Ae, Be = zero, zero

    def _acc_ang(ch_base: int, bv: str, bdv: str, ca: str, cb_v: str) -> Tuple[str, str]:
        ci_off = ir.iadd(du40, ir.zext64(ir.iadd(str(ch_base), o)), "i64")
        bmv = ir.ld_g("%bm", ci_off); bmdv = ir.ld_g("%bmd", ci_off)
        return ir.fma(bmdv, bdv, ir.fma(bmv, bv, ca)), ir.fma(bmdv, bv, cb_v)

    Ae, Be = _acc_ang(8,  ir.fmul(sgn, ir.ld_s(ir.iadd(str(S_UX), wid))), ir.fmul(sgn, ir.ld_s(ir.iadd(str(S_UDX), wid))), Ae, Be)
    Ae, Be = _acc_ang(12, ir.fmul(sgn, ir.ld_s(ir.iadd(str(S_UY), wid))), ir.fmul(sgn, ir.ld_s(ir.iadd(str(S_UDY), wid))), Ae, Be)
    Ae, Be = _acc_ang(16, ir.fmul(sgn, ir.ld_s(ir.iadd(str(S_UZ), wid))), ir.fmul(sgn, ir.ld_s(ir.iadd(str(S_UDZ), wid))), Ae, Be)
    ir.emit('  call void asm sideeffect "", ""()')
    for k in range(5):
        Ae, Be = _acc_ang(20 + 4 * k, ir.ld_s(ir.iadd(str(S_B2 + k * 16), wid)), ir.ld_s(ir.iadd(str(S_DB2 + k * 16), wid)), Ae, Be)
    bphi_a = ir.fma(chi_dot, Be, ir.fma(chi, Ae, bphi0)); bphid_a = ir.fma(chi, Be, bphid0)
    ir.emit("  br label %s1_m\ns1_m:")
    bphi = ir.tmp("bp"); bphid = ir.tmp("bpd")
    ir.emit(f"  {bphi} = phi float [ {bphi0}, %s1_go ], [ {bphi_a}, %s1_ang ]\n  {bphid} = phi float [ {bphid0}, %s1_go ], [ {bphid_a}, %s1_ang ]")
    cpr = ir.fma(bphid, chi_dot, ir.fmul(bphi, chi)); cdu = ir.fmul(bphid, ir.fmul(chi, r_dot))
    sc = ir.ld_s(ir.iadd(str(S_SC), ir.iadd(ir.ishl(wid, "4"), lane)))
    bg_g = ir.fmul(cpr, sc); bdg_g = ir.fmul(cdu, sc)
    go_s = ir.iadd(ir.ishl(wid, "3"), o)
    gv = ir.ld_s(ir.iadd(str(S_G), go_s)); dgv = ir.ld_s(ir.iadd(str(S_DG), go_s))
    pf_off = ir.iadd(pfb1, ir.iadd(ir.sel(is_s1, "18", "2", "i32"), o))
    ir.st_s(pf_off, ir.fma(cpr, gv, ir.fmul(cdu, dgv))); ir.st_s(ir.iadd(pf_off, "8"), cpr)
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_stp, label %s1_mrg\ns1_stp:")
    p_use = ir.sel(is_s1, ld_s_i32(ir.iadd(str(S_P1), wid)), ld_s_i32(ir.iadd(str(S_P0), wid)), "i32")
    st_s_i32(ir.iadd(pfb1, ir.sel(is_s1, "1", "0", "i32")), p_use)
    ir.emit("  br label %s1_mrg\ns1_sz:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_szp, label %s1_mrg\ns1_szp:")
    st_s_i32(ir.iadd(pfb1, "1"), "-1")
    ir.emit("  br label %s1_mrg\ns1_mrg:")
    bg_v = ir.tmp("bgv"); bdg_v = ir.tmp("bdgv")
    ir.emit(f"  {bg_v} = phi float [ {zero}, %s12_val ], [ {bg_g}, %s1_m ], [ {bg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ]")
    ir.emit(f"  {bdg_v} = phi float [ {zero}, %s12_val ], [ {bdg_g}, %s1_m ], [ {bdg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ]")
    bg_s = ir.fadd(bg_v, ir.shfl_xor_f32(bg_v, 8)); bdg_s = ir.fadd(bdg_v, ir.shfl_xor_f32(bdg_v, 8))
    bg_arr = [ir.shfl_idx_f32(bg_s, str(oi)) for oi in range(8)]
    bdg_arr = [ir.shfl_idx_f32(bdg_s, str(oi)) for oi in range(8)]
    S_BG_REUSE, S_BDG_REUSE = 6960, 7104
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %st_bg, label %s2_chk\nst_bg:")
    bg_off = ir.iadd(ir.imul(wid, "9"), lane)
    ir.st_s(ir.iadd(str(S_BG_REUSE), bg_off), bg_s); ir.st_s(ir.iadd(str(S_BDG_REUSE), bg_off), bdg_s)
    ir.emit("  br label %s2_chk\ns2_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '24')}, label %s2_goa, label %s2_sync\ns2_goa:")
    w1_s = ir.iadd(str(S_W1), ir.ishl(lane, "3"))
    w1_8 = ld_s4_f(w1_s) + ld_s4_f(ir.iadd(w1_s, "4"))
    bsw, bdsw = zero, zero
    for oi in range(8):
        bsw = ir.fma(bg_arr[oi], w1_8[oi], bsw); bdsw = ir.fma(bdg_arr[oi], w1_8[oi], bdsw)
    ca_ix2 = ir.iadd(ir.imul(wid, "24"), lane)
    ca1 = ir.ld_s(ir.iadd(str(S_CA1), ca_ix2)); ca2 = ir.ld_s(ir.iadd(str(S_CA2), ca_ix2))
    cb1 = ir.ld_s(ir.iadd(str(S_CB1), ca_ix2)); cb2 = ir.ld_s(ir.iadd(str(S_CB2), ca_ix2))
    v_row = ir.iadd(ir.imul(wid, str(STR_V)), lane)
    ir.st_s(ir.iadd(str(S_V), v_row), ir.fma(bdsw, ca2, ir.fmul(bsw, ca1)))
    ir.st_s(ir.iadd(str(S_V + 24), v_row), ir.fma(bdsw, cb2, ir.fmul(bsw, cb1)))
    ir.st_s(ir.iadd(str(S_VD), v_row), ir.fmul(bdsw, ca1)); ir.st_s(ir.iadd(str(S_VD + 24), v_row), ir.fmul(bdsw, cb1))
    ir.emit("  br label %s2_sync\ns12_z:")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '24')}, label %sz24, label %s2_sync\nsz24:")
    v_rowz = ir.iadd(ir.imul(wid, str(STR_V)), lane)
    ir.st_s(ir.iadd(str(S_V), v_rowz), zero); ir.st_s(ir.iadd(str(S_V + 24), v_rowz), zero)
    ir.st_s(ir.iadd(str(S_VD), v_rowz), zero); ir.st_s(ir.iadd(str(S_VD + 24), v_rowz), zero)
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %sz8, label %s2_sync\nsz8:")
    bg_oz = ir.iadd(ir.imul(wid, "9"), lane)
    ir.st_s(ir.iadd(str(S_BG_REUSE), bg_oz), zero); ir.st_s(ir.iadd(str(S_BDG_REUSE), bg_oz), zero)
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %sz0, label %s2_sync\nsz0:")
    st_s_i32(pfb1, "-1"); st_s_i32(ir.iadd(pfb1, "1"), "-1")
    ir.emit("  br label %s2_sync\ns2_sync:")
    ir.syncthreads()

    kb_l = ir.ilshr(lane, "3"); nb_l = ir.iand(lane, "7")
    m0_l = ir.ilshr(lane, "2"); k0_l = ir.iand(lane, "3"); dm_l = kb_l

    ir.emit(f"  br i1 {ir.icmp('ult', wid, '3')}, label %s3_w0, label %s3_c1\ns3_w0:")
    a_r0 = ir.iadd(ir.imul(m0_l, str(STR_RB)), ir.ishl(k0_l, "2")); a_r8 = ir.iadd(a_r0, str(8 * STR_RB))
    a_rbf = pack_vi(ld_s4_i(a_r0) + ld_s4_i(a_r8))
    n2 = ir.iadd(ir.ishl(wid, "4"), ir.ishl(nb_l, "1"))
    b_v_r = []
    for j in range(4):
        bo = ir.iadd(ir.imul(ir.iadd(ir.ishl(kb_l, "2"), str(j)), str(STR_V)), n2)
        b_v_r += ld_s2_i(ir.iadd(str(S_V), bo))
    aw0_1 = ir.tmp("aw01")
    ir.emit(f"  {aw0_1} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {a_rbf}, <8 x i32> {pack_vi(b_v_r)}, <8 x i32> zeroinitializer, i32 0, i32 0, i32 0)")
    a_drb = pack_vi(ld_s4_i(ir.iadd(str(S_DRB), a_r0)) + ld_s4_i(ir.iadd(str(S_DRB), a_r8)))
    b_vd_r = []
    for j in range(4):
        bo = ir.iadd(ir.imul(ir.iadd(ir.ishl(kb_l, "2"), str(j)), str(STR_V)), n2)
        b_vd_r += ld_s2_i(ir.iadd(str(S_VD), bo))
    aw0_2 = ir.tmp("aw02")
    ir.emit(f"  {aw0_2} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {a_drb}, <8 x i32> {pack_vi(b_vd_r)}, <8 x i32> {aw0_1}, i32 0, i32 0, i32 0)")
    w0_f = unpack_vf(aw0_2, 8)
    for g_i in range(4):
        rg = dm_l if g_i == 0 else ir.iadd(dm_l, str(4 * g_i))
        g_off = ir.iadd("16", ir.iadd(ir.imul(ir.zext64(rg), "48", "i64"), ir.zext64(n2), "i64"), "i64")
        atomic_fadd_rad(g_off, w0_f[2 * g_i]); atomic_fadd_rad(ir.iadd(g_off, "1", "i64"), w0_f[2 * g_i + 1])
    ir.emit("  br label %done\ns3_c1:")

    ir.emit(f"  br i1 {ir.icmp('ult', wid, '5')}, label %s3_w1, label %s3_c2\ns3_w1:")
    is_w4 = ir.icmp("eq", wid, "4")
    r_lo = ir.iadd(ir.sel(is_w4, "16", "0", "i32"), m0_l); r_hi = ir.iadd(r_lo, "8"); k2 = ir.ishl(k0_l, "1")

    def ld_sw_a(base_s: int, k_off: int) -> str:
        o_lo = ir.iadd(str(base_s + k_off), ir.iadd(ir.imul(r_lo, str(STR_SW)), k2))
        o_hi = ir.iadd(str(base_s + k_off), ir.iadd(ir.imul(ir.sel(is_w4, "0", r_hi, "i32"), str(STR_SW)), k2))
        return pack_vi([ld_s_i32(o_lo), ld_s_i32(ir.iadd(o_lo, "1")), ir.sel(is_w4, "0", ld_s_i32(o_hi), "i32"), ir.sel(is_w4, "0", ld_s_i32(ir.iadd(o_hi, "1")), "i32")])

    def ld_bg_b(base_s: int, k_off: int) -> str:
        o0 = ir.iadd(str(base_s), ir.iadd(ir.imul(ir.iadd(str(k_off), ir.ishl(kb_l, "1")), "9"), nb_l))
        return pack_vi([ld_s_i32(o0), ld_s_i32(ir.iadd(o0, "9"))])

    cur1 = "zeroinitializer"
    for base_sw, base_bg in ((S_SW, S_BG_REUSE), (S_DSW, S_BDG_REUSE)):
        for k_off in (0, 8):
            nxt = ir.tmp("aw1k")
            ir.emit(f"  {nxt} = call <4 x i32> @llvm.musa.tfmma.m16n8k8.mma(<4 x i32> {ld_sw_a(base_sw, k_off)}, <2 x i32> {ld_bg_b(base_bg, k_off)}, <4 x i32> {cur1}, i32 0, i32 0, i32 0)")
            cur1 = nxt
    w1_f = unpack_vf(cur1, 4); r_b1 = ir.sel(is_w4, "16", "0", "i32")
    for g_i in range(4):
        rg1 = ir.iadd(r_b1, dm_l if g_i == 0 else ir.iadd(dm_l, str(4 * g_i)))
        if g_i >= 2:
            ir.emit(f"  br i1 {ir.icmp('ult', rg1, '24')}, label %wb_w1g{g_i}, label %wb_w1n{g_i}\nwb_w1g{g_i}:")
            atomic_fadd_rad(ir.iadd("784", ir.iadd(ir.imul(ir.zext64(rg1), "8", "i64"), ir.zext64(nb_l), "i64"), "i64"), w1_f[g_i])
            ir.emit(f"  br label %wb_w1n{g_i}\nwb_w1n{g_i}:")
        else:
            atomic_fadd_rad(ir.iadd("784", ir.iadd(ir.imul(ir.zext64(rg1), "8", "i64"), ir.zext64(nb_l), "i64"), "i64"), w1_f[g_i])
    ir.emit("  br label %done\ns3_c2:")

    ir.emit(f"  br i1 {ir.icmp('eq', wid, '5')}, label %s3_df, label %s3_pf_chk\ns3_df:")
    r_0 = ir.ishl(nb_l, "1"); r_1 = ir.iadd(r_0, "1")
    ir.emit("  br label %df_lp\ndf_lp:")
    tt = ir.tmp("tt"); ttn = ir.tmp("ttn"); sp_v = ir.tmp("spv"); sn_v = ir.tmp("snv"); sdp_v = ir.tmp("sdpv"); sdn_v = ir.tmp("sdnv")
    ir.emit(f"  {tt} = phi i32 [ 0, %s3_df ], [ {ttn}, %df_b ]")
    ir.emit(f"  {sp_v} = phi <8 x i32> [ zeroinitializer, %s3_df ], [ {sn_v}, %df_b ]\n  {sdp_v} = phi <8 x i32> [ zeroinitializer, %s3_df ], [ {sdn_v}, %df_b ]")
    ir.emit(f"  br i1 {ir.icmp('ult', tt, '48')}, label %df_b, label %df_e\ndf_b:")
    b_regs = []
    for j in range(4):
        ci = ir.iadd(tt, ir.iadd(ir.ishl(kb_l, "2"), str(j)))
        b_regs.append(ld_s_i32(ir.iadd(str(S_W0), ir.iadd(ir.imul(r_0, "48"), ci))))
        b_regs.append(ld_s_i32(ir.iadd(str(S_W0), ir.iadd(ir.imul(r_1, "48"), ci))))
    wb_v = pack_vi(b_regs); c4 = ir.iadd(tt, ir.ishl(k0_l, "2"))
    vo0 = ir.iadd(ir.imul(m0_l, str(STR_V)), c4); vo8 = ir.iadd(vo0, str(8 * STR_V))
    av = pack_vi(ld_s4_i(ir.iadd(str(S_V), vo0)) + ld_s4_i(ir.iadd(str(S_V), vo8)))
    avd = pack_vi(ld_s4_i(ir.iadd(str(S_VD), vo0)) + ld_s4_i(ir.iadd(str(S_VD), vo8)))
    ir.emit(f"  {sn_v} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {av}, <8 x i32> {wb_v}, <8 x i32> {sp_v}, i32 0, i32 0, i32 0)")
    ir.emit(f"  {sdn_v} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {avd}, <8 x i32> {wb_v}, <8 x i32> {sdp_v}, i32 0, i32 0, i32 0)")
    ir.emit(f"  {ttn} = add nuw nsw i32 {tt}, 16\n  br label %df_lp\ndf_e:")
    sv8 = unpack_vf(sp_v, 8); sdv8 = unpack_vf(sdp_v, 8)
    fk0 = ir.ld_s(ir.iadd(str(S_FK), r_0)); ifk0 = ir.ld_s(ir.iadd(str(S_IFK), r_0))
    fk1 = ir.ld_s(ir.iadd(str(S_FK), r_1)); ifk1 = ir.ld_s(ir.iadd(str(S_IFK), r_1))
    d0c, d1c = zero, zero
    for g_i in range(4):
        hg = dm_l if g_i == 0 else ir.iadd(dm_l, str(4 * g_i))
        rh = ir.ld_s(ir.iadd(str(S_R), hg))
        o_r0 = ir.iadd(ir.imul(r_0, str(STR_RB)), hg); o_r1 = ir.iadd(ir.imul(r_1, str(STR_RB)), hg)
        rb0 = ir.ld_s(o_r0); drb0 = ir.ld_s(ir.iadd(str(S_DRB), o_r0))
        rb1 = ir.ld_s(o_r1); drb1 = ir.ld_s(ir.iadd(str(S_DRB), o_r1))
        d0c = ir.fma(ir.fneg(ir.fmul(fk0, ir.fmul(rh, rb0))), sdv8[2 * g_i], ir.fma(ir.fmul(ir.fma(rh, drb0, rb0), ifk0), sv8[2 * g_i], d0c))
        d1c = ir.fma(ir.fneg(ir.fmul(fk1, ir.fmul(rh, rb1))), sdv8[2 * g_i + 1], ir.fma(ir.fmul(ir.fma(rh, drb1, rb1), ifk1), sv8[2 * g_i + 1], d1c))
    d0s = ir.fadd(d0c, ir.shfl_xor_f32(d0c, 8)); d0s = ir.fadd(d0s, ir.shfl_xor_f32(d0s, 16))
    d1s = ir.fadd(d1c, ir.shfl_xor_f32(d1c, 8)); d1s = ir.fadd(d1s, ir.shfl_xor_f32(d1s, 16))
    ir.emit(f"  br i1 {ir.icmp('eq', kb_l, '0')}, label %df_st, label %done\ndf_st:")
    atomic_fadd_rad(ir.zext64(r_0), d0s); atomic_fadd_rad(ir.zext64(r_1), d1s)
    ir.emit("  br label %done\ns3_pf_chk:")

    pf_t = ir.isub(tid, "192"); pf_lim = ir.ishl("%P", "4")
    ir.emit(f"  br i1 {ir.icmp('slt', pf_t, pf_lim)}, label %pf3_go, label %done\npf3_go:")
    p_me = ir.ilshr(pf_t, "4"); f_me = ir.iand(pf_t, "15"); off_me = ir.iadd("2", f_me)
    acc_pf = zero
    for hl_i in range(16):
        pb = S_PF + hl_i * STR_PF
        p0v = ld_s_i32(str(pb)); p1v = ld_s_i32(str(pb + 1))
        v0 = ir.ld_s(ir.iadd(str(pb), off_me)); v1 = ir.ld_s(ir.iadd(str(pb + 16), off_me))
        acc_pf = ir.fadd(acc_pf, ir.fadd(ir.sel(ir.icmp("eq", p0v, p_me), v0, zero), ir.sel(ir.icmp("eq", p1v, p_me), v1, zero)))
    is_sh = ir.icmp("uge", f_me, "8"); o_pf = ir.iand(f_me, "7")
    rad_pf_i = ir.iadd(ir.sel(is_sh, "1104", "976", "i32"), ir.iadd(ir.ishl(p_me, "3"), o_pf))
    atomic_fadd_rad(ir.zext64(rad_pf_i), acc_pf)
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return _add_optsize(ir.finish()), bx, smem_bytes


def _patch_k6_zero_atomic(k6_ir: str) -> str:
    """Convert `k6` from atomic `%rad_acc` to zero-atomic plain stores into `%grad[bid * 1056]` + SMEM `%bm/%bmd`."""
    s = k6_ir
    bid_v = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)", s).group(1)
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

    tid_v = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", s).group(1)
    S_BM, S_BMD = 7248, 7568
    pre_bm = (
        f"  %bms_n10 = mul nuw nsw i32 %N, 10\n"
        f"  %bms_ok = icmp ult i32 {tid_v}, %bms_n10\n"
        f"  br i1 %bms_ok, label %bms_ld, label %bms_sy\n"
        f"bms_ld:\n"
        f"  %bms_o4 = shl nuw nsw i32 {tid_v}, 2\n"
        f"  %bms_64 = zext i32 %bms_o4 to i64\n"
        f"  %bms_gp0 = getelementptr float, ptr addrspace(1) %bm, i64 %bms_64\n"
        f"  %bms_v0 = load <4 x float>, ptr addrspace(1) %bms_gp0, align 16\n"
        f"  %bms_si0 = add nuw nsw i32 {S_BM}, %bms_o4\n"
        f"  %bms_sp0 = getelementptr float, ptr addrspace(3) @global_smem, i32 %bms_si0\n"
        f"  store <4 x float> %bms_v0, ptr addrspace(3) %bms_sp0, align 16\n"
        f"  %bms_gp1 = getelementptr float, ptr addrspace(1) %bmd, i64 %bms_64\n"
        f"  %bms_v1 = load <4 x float>, ptr addrspace(1) %bms_gp1, align 16\n"
        f"  %bms_si1 = add nuw nsw i32 {S_BMD}, %bms_o4\n"
        f"  %bms_sp1 = getelementptr float, ptr addrspace(3) @global_smem, i32 %bms_si1\n"
        f"  store <4 x float> %bms_v1, ptr addrspace(3) %bms_sp1, align 16\n"
        f"  br label %bms_sy\n"
        f"bms_sy:\n"
        f"  tail call void @llvm.musa.syncthreads.lm()\n"
    )
    m_w = re.search(r"wm4_ws:\n  tail call void @llvm\.musa\.syncthreads\.lm\(\)\n", s)
    assert m_w
    s = s[:m_w.end()] + pre_bm + s[m_w.end():]
    cnt = [0]

    def _rep(m: re.Match) -> str:
        k = cnt[0]; cnt[0] += 1
        base = S_BM if m.group(2) == "%bm" else S_BMD
        idx64, dst = m.group(3), m.group(4)
        return (
            f"  %bm32_{k} = trunc i64 {idx64} to i32\n"
            f"  %bmsi_{k} = add nuw nsw i32 {base}, %bm32_{k}\n"
            f"  %bmsp_{k} = getelementptr float, ptr addrspace(3) @global_smem, i32 %bmsi_{k}\n"
            f"  {dst} = load float, ptr addrspace(3) %bmsp_{k}, align 4\n"
        )

    s = re.sub(
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) (%bm|%bmd), i64 (%\S+)\n"
        r"  (%\S+) = load float, ptr addrspace\(1\) \1, align 4\n",
        _rep, s,
    )
    assert cnt[0] == 18, f"expected 18 bm/bmd loads replaced, got {cnt[0]}"
    return s


def _emit_tr_k5m_a08_sp1(fn_name: str = "t_k5m") -> Tuple[str, int, int]:
    """`A08` (`N<=8`) `sp_k=1` dual-tile TF32 `k5m` with `theta/adam_m/adam_v` SMEM preload before `%bg_m4`."""
    pad_a = 17
    half_sm = 512 + 16 * pad_a  # 784
    S_TH = 2 * half_sm          # 1568
    S_AM = S_TH + 1024          # 2592
    S_AV = S_AM + 1024          # 3616
    smem_bytes = (S_AV + 1024) * 4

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
        "ptr addrspace(1) %bg_m4", "i32 %gen_m4",
    ], maxntidx=1024)

    tid = ir.tid_x(); k5b = ir.ctaid_x()
    half = ir.ilshr(tid, "9"); ltid = ir.iand(tid, "511")
    lwid = ir.ilshr(ltid, "5"); lane = ir.iand(ltid, "31")
    bid = ir.iadd(ir.ishl(k5b, "1"), half)
    sm_off = ir.sel(ir.icmp("ne", half, "0"), str(half_sm), "0", "i32")
    t_ok = ir.icmp("slt", bid, "51")

    zero = f32_lit(0.0)
    om_b1 = ir.fsub(f32_lit(1.0), "%b1"); om_b2 = ir.fsub(f32_lit(1.0), "%b2"); lr_bc1 = ir.fmul("%lr", "%inv_bc1")

    is_w0 = ir.icmp("slt", bid, "15")
    is_w1 = ir.icmp("slt", bid, "33")
    loc = ir.sel(is_w0, bid, ir.sel(is_w1, ir.isub(bid, "15"), ir.isub(bid, "33"), "i32"), "i32")
    tr = ir.ilshr(ir.imul(loc, "11"), "5")
    tc = ir.isub(loc, ir.imul(tr, "3"))
    r_base = ir.ishl(tr, "4"); c_base = ir.ishl(tc, "5")
    R_max = ir.sel(is_w0, "70", "96", "i32")
    g_off = ir.sel(is_w0, str(OFF_W0), ir.sel(is_w1, str(OFF_W1), str(OFF_W2), "i32"), "i32")

    row = ir.iadd(r_base, lwid); col = ir.iadd(c_base, lane)
    ok_r = ir.iand(t_ok, ir.icmp("slt", row, R_max), "i1")
    idx_g = ir.iadd(ir.zext64(g_off), ir.iadd(ir.imul(ir.zext64(row), "96", "i64"), ir.zext64(col), "i64"), "i64")

    ir.emit(f"  br i1 {ok_r}, label %pl_tmv, label %wait_m4\npl_tmv:")
    ir.st_s(ir.iadd(str(S_TH), tid), ir.ld_g("%theta", idx_g))
    ir.st_s(ir.iadd(str(S_AM), tid), ir.ld_g("%adam_m", idx_g))
    ir.st_s(ir.iadd(str(S_AV), tid), ir.ld_g("%adam_v", idx_g))
    ir.emit("  br label %wait_m4\nwait_m4:")
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %wm4_sp, label %wm4_ws\nwm4_sp:")
    ir.emit("  %wm4_gv = atomicrmw add ptr addrspace(1) %bg_m4, i32 0 monotonic, align 4")
    ir.emit("  %wm4_ok = icmp sge i32 %wm4_gv, %gen_m4")
    ir.emit("  br i1 %wm4_ok, label %wm4_ws, label %wm4_sp\nwm4_ws:")
    ir.syncthreads()

    def pack_vi(vals: List[str]) -> str:
        cur = "undef"
        for k, v in enumerate(vals):
            nt = ir.tmp("pv"); ir.emit(f"  {nt} = insertelement <8 x i32> {cur}, i32 {v}, i32 {k}"); cur = nt
        return cur

    def unpack_vf(vi: str) -> List[str]:
        vf = ir.tmp("uvf"); ir.emit(f"  {vf} = bitcast <8 x i32> {vi} to <8 x float>")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <8 x float> {vf}, i32 {k}"), e)[1])(ir.tmp("ue")) for k in range(8)]

    def ld_g2_i(ptr: str, idx64: str) -> Tuple[str, str]:
        p = ir.tmp("gp2"); v = ir.tmp("gv2"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(1) {ptr}, i64 {idx64}\n  {v} = load <2 x i32>, ptr addrspace(1) {p}, align 8")
        e0 = ir.tmp("e0"); e1 = ir.tmp("e1"); ir.emit(f"  {e0} = extractelement <2 x i32> {v}, i32 0\n  {e1} = extractelement <2 x i32> {v}, i32 1"); return e0, e1

    def ld_s4_i(idx_i32: str) -> List[str]:
        p = ir.tmp("ls4p"); v = ir.tmp("ls4v"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {idx_i32}\n  {v} = load <4 x i32>, ptr addrspace(3) {p}, align 4")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <4 x i32> {v}, i32 {k}"), e)[1])(ir.tmp("s4e")) for k in range(4)]

    def st_s2(idx_i32: str, v0: str, v1: str) -> None:
        t0 = ir.tmp("ss0"); t1 = ir.tmp("ss1"); p = ir.tmp("ssp")
        ir.emit(f"  {t0} = insertelement <2 x float> undef, float {v0}, i32 0\n  {t1} = insertelement <2 x float> {t0}, float {v1}, i32 1\n  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {idx_i32}\n  store <2 x float> {t1}, ptr addrspace(3) {p}, align 8")

    ir.emit(f"  br i1 {ir.iand(t_ok, ir.icmp('eq', lwid, '0'), 'i1')}, label %kw_ent, label %sm_s\nkw_ent:")
    p_ptr = ir.sel(is_w0, "%desc", "%fc", "ptr addrspace(1)")
    pd_ptr = ir.sel(is_w0, "%desc_dot", "%dfc", "ptr addrspace(1)")
    p_off = ir.sel(is_w0, "0", ir.sel(is_w1, "0", str(3 * 96), "i32"), "i32")
    pd_off = ir.sel(is_w0, "0", ir.sel(is_w1, "0", str(1 * 96), "i32"), "i32")
    q_off = ir.sel(is_w0, str(3 * 96), ir.sel(is_w1, str(5 * 96), str(7 * 96), "i32"), "i32")
    qd_off = ir.sel(is_w0, str(4 * 96), ir.sel(is_w1, str(6 * 96), str(8 * 96), "i32"), "i32")
    p_stride = ir.sel(is_w0, "72", "864", "i64")

    t_a = ir.ilshr(lane, "2"); rg = ir.iand(lane, "3")
    r_loc4 = ir.ishl(rg, "2"); r_ag4 = ir.iadd(r_base, r_loc4)
    aok = ir.iand(ir.icmp("slt", r_ag4, R_max), ir.icmp("slt", t_a, "%N"), "i1")
    ap_col4 = ir.zext64(ir.iadd(p_off, r_ag4)); ad_col4 = ir.zext64(ir.iadd(pd_off, r_ag4))
    a_wb = ir.iadd(sm_off, "512")
    a_st_p0 = ir.iadd(a_wb, ir.iadd(ir.imul(r_loc4, str(pad_a)), t_a))
    a_st_d0 = ir.iadd(a_st_p0, "8")
    ir.emit(f"  br i1 {aok}, label %ald_go, label %ald_z\nald_go:")
    arow = ir.imul(ir.sext64(t_a), p_stride, "i64")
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

    a_rd0 = ir.iadd(a_wb, ir.iadd(ir.imul(t_a, str(pad_a)), r_loc4))
    A_frag = pack_vi(ld_s4_i(a_rd0) + ld_s4_i(ir.iadd(a_rd0, str(8 * pad_a))))
    kb = ir.ilshr(lane, "3"); nb = ir.iand(lane, "7"); n2 = ir.ishl(nb, "1")
    is_du_b = ir.icmp("uge", kb, "2"); b_t0 = ir.ishl(ir.iand(kb, "1"), "2")
    b_qbase = ir.sel(is_du_b, qd_off, q_off, "i32")
    b_c0_col = ir.zext64(ir.iadd(b_qbase, ir.iadd(c_base, n2)))
    b_c1_col = ir.iadd(b_c0_col, "16", "i64")
    b0_v, b1_v = [], []
    for j in range(4):
        bt = b_t0 if j == 0 else ir.iadd(b_t0, str(j))
        bok = ir.icmp("slt", bt, "%N"); bt_s = ir.sel(bok, bt, "0", "i32")
        row_q = ir.imul(ir.sext64(bt_s), "864", "i64")
        x0, x1 = ld_g2_i("%dfc", ir.iadd(row_q, b_c0_col, "i64"))
        y0, y1 = ld_g2_i("%dfc", ir.iadd(row_q, b_c1_col, "i64"))
        b0_v += [ir.sel(bok, x0, "0", "i32"), ir.sel(bok, x1, "0", "i32")]
        b1_v += [ir.sel(bok, y0, "0", "i32"), ir.sel(bok, y1, "0", "i32")]
    c0_n = ir.tmp("c0n"); c1_n = ir.tmp("c1n")
    ir.emit(f"  {c0_n} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {A_frag}, <8 x i32> {pack_vi(b0_v)}, <8 x i32> zeroinitializer, i32 0, i32 0, i32 0)")
    ir.emit(f"  {c1_n} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {A_frag}, <8 x i32> {pack_vi(b1_v)}, <8 x i32> zeroinitializer, i32 0, i32 0, i32 0)")
    c0_f = unpack_vf(c0_n); c1_f = unpack_vf(c1_n)
    for g in range(4):
        m_i = kb if g == 0 else ir.iadd(kb, str(4 * g))
        row_s = ir.iadd(sm_off, ir.iadd(ir.ishl(m_i, "5"), n2))
        st_s2(row_s, c0_f[2 * g], c0_f[2 * g + 1])
        st_s2(ir.iadd(row_s, "16"), c1_f[2 * g], c1_f[2 * g + 1])
    ir.emit("  br label %sm_s\nsm_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ok_r}, label %ad_go_0, label %done\nad_go_0:")
    tot = ir.ld_s(ir.iadd(sm_off, ltid))
    old_th = ir.ld_s(ir.iadd(str(S_TH), tid))
    old_m  = ir.ld_s(ir.iadd(str(S_AM), tid))
    old_v  = ir.ld_s(ir.iadd(str(S_AV), tid))
    m = ir.fma(om_b1, tot, ir.fmul("%b1", old_m))
    v = ir.fma(om_b2, ir.fmul(tot, tot), ir.fmul("%b2", old_v))
    ir.st_g("%adam_m", idx_g, m); ir.st_g("%adam_v", idx_g, v)
    th_v = ir.fsub(old_th, ir.fmul(ir.fmul(lr_bc1, m), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v, "%inv_bc2")), "%eps"))))
    ir.st_g("%theta", idx_g, th_v)

    fwd_base = ir.sel(is_w0, str(WTH_W0), ir.sel(is_w1, str(WTH_W1), str(WTH_W2), "i32"), "i32")
    trn_base = ir.sel(is_w0, str(WTH_W0T), ir.sel(is_w1, str(WTH_W1T), str(WTH_W2T), "i32"), "i32")
    hv = ir.tmp("hv"); ir.emit(f"  {hv} = fptrunc float {th_v} to half")
    fl = ir.ior(ir.ishl(ir.iand(col, "3"), "3"), ir.iand(ir.ilshr(row, "2"), "7"), "i32")
    floc = ir.iadd(ir.iadd(ir.imul(ir.ilshr(col, "2"), "384"), ir.ishl(ir.ilshr(row, "5"), "7")), ir.iadd(ir.ishl(fl, "2"), ir.iand(row, "3")))
    pf = ir.tmp("pwf"); ir.emit(f"  {pf} = getelementptr half, ptr addrspace(1) %wT, i64 {ir.zext64(ir.iadd(fwd_base, floc))}\n  store half {hv}, ptr addrspace(1) {pf}, align 2")
    tl = ir.ior(ir.ishl(ir.iand(row, "3"), "3"), ir.iand(ir.ilshr(col, "2"), "7"), "i32")
    tloc = ir.iadd(ir.iadd(ir.imul(ir.ilshr(row, "2"), "384"), ir.ishl(ir.ilshr(col, "5"), "7")), ir.iadd(ir.ishl(tl, "2"), ir.iand(col, "3")))
    pt = ir.tmp("pwt"); ir.emit(f"  {pt} = getelementptr half, ptr addrspace(1) %wT, i64 {ir.zext64(ir.iadd(trn_base, tloc))}\n  store half {hv}, ptr addrspace(1) {pt}, align 2")
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return _add_optsize(ir.finish()), 1024, smem_bytes


def _patch_k7_p0pf_za_par16(k7_ir: str) -> str:
    """16-way parallel `p0_pf:` (`tid 768..1023`, 8 converged warps) summing `%grad[s*1056]` + SMEM `tv4`."""
    s = k7_ir.replace("br i1 %b0_is_pf, label %p0_pf", "br i1 %b0_is_pf0, label %p0_pf")
    assert s != k7_ir, "%b0_is_pf branch not found in k7"
    m = re.search(r"p0_pf:\n(.*?)s1_sync:\n", s, re.S)
    assert m, "p0_pf..s1_sync not found"
    tid = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", s).group(1)

    sub = MtgpuIR("p0z16")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("p0z16", [], maxntidx=1024)
    sub._id = 960000

    def st_s4(bi: str, v4: List[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = sub.tmp("v"); sub.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}"); t = nt
        p = sub.tmp("p"); sub.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {bi}\n  store <4 x float> {t}, ptr addrspace(3) {p}, align 16")

    def ld_s4(bi: str) -> List[str]:
        p = sub.tmp("p"); v = sub.tmp("v")
        sub.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {bi}\n  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
        return [(lambda e: (sub.emit(f"  {e} = extractelement <4 x float> {v}, i32 {k}"), e)[1])(sub.tmp("e")) for k in range(4)]

    def shfl_sum16(v: str) -> str:
        for off in (1, 2, 4, 8):
            v = sub.fadd(v, sub.shfl_xor_f32(v, off))
        return v

    t256 = sub.isub(tid, "768")
    j16 = sub.ilshr(t256, "4")
    s16 = sub.iand(t256, "15")
    is_hi = sub.icmp("uge", j16, "8")
    loc4 = sub.ishl(sub.iand(j16, "7"), "2")
    rad_off64 = sub.zext64(sub.iadd(sub.sel(is_hi, "1008", "976", "i32"), loc4))
    sub.emit("  br label %z7_lp\nz7_lp:")
    zs = sub.tmp("zs"); zsn = sub.tmp("zsn"); za = sub.tmp("za"); zan = sub.tmp("zan")
    sub.emit(f"  {zs} = phi i32 [ {s16}, %entry ], [ {zsn}, %z7_b ]\n  {za} = phi <4 x float> [ zeroinitializer, %entry ], [ {zan}, %z7_b ]")
    sub.emit(f"  br i1 {sub.icmp('slt', zs, '%nb6_k7')}, label %z7_b, label %z7_dn\nz7_b:")
    gp = sub.tmp("gp"); gv = sub.tmp("gv")
    gix = sub.iadd(sub.imul(sub.zext64(zs), str(_ZA_STRIDE), "i64"), rad_off64, "i64")
    sub.emit(f"  {gp} = getelementptr float, ptr addrspace(1) %grad, i64 {gix}\n  {gv} = load <4 x float>, ptr addrspace(1) {gp}, align 16\n  {zan} = fadd <4 x float> {za}, {gv}")
    sub.emit(f"  {zsn} = add nuw nsw i32 {zs}, 16\n  br label %z7_lp\nz7_dn:")
    bp4 = [shfl_sum16((lambda e: (sub.emit(f"  {e} = extractelement <4 x float> {za}, i32 {k}"), e)[1])(sub.tmp("be"))) for k in range(4)]
    sub.emit(f"  br i1 {sub.icmp('eq', s16, '0')}, label %z7_wb, label %s1_sync\nz7_wb:")
    st_s4(sub.iadd(sub.sel(is_hi, "2720", "2592", "i32"), loc4), bp4)
    tv4 = ld_s4(sub.iadd(sub.sel(is_hi, "384", "256", "i32"), loc4))
    bl4 = [sub.fmul(sub.fmul(f32_lit(0.1), bp4[k]), sub.fma(sub.fneg(tv4[k]), tv4[k], f32_lit(1.0))) for k in range(4)]
    bp_p = sub.ilshr(loc4, "3"); bp_c4 = sub.iand(loc4, "7")
    st_s4(sub.iadd(sub.ishl(bp_p, "4"), sub.iadd(sub.sel(is_hi, "8", "0", "i32"), bp_c4)), bl4)
    sub.emit("  br label %s1_sync")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0].replace(", %entry ]", ", %p0_pf ]") + "\n"
    return s[:m.start(1)] + snip + s[m.end(1):]


def _emit_k7_b1_za_par8_half(fn_name: str, is_hi_half: bool) -> str:
    """2-SM split zero-atomic `b1` (`shfl_sum8`): `SM 1` (`0..121`) + `SM 44` (`122..243` + `ro_acc[0..39]`)."""
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare float @llvm.sqrt.f32(float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) %theta", "ptr addrspace(1) %grad", "ptr addrspace(1) %ro_acc",
        "ptr addrspace(1) %adam_m", "ptr addrspace(1) %adam_v", "i32 %nb6_b1",
        "float %lr", "float %b1", "float %b2", "float %inv_bc1", "float %inv_bc2", "float %eps",
    ], maxntidx=1024)
    tid = ir.tid_x(); zero = f32_lit(0.0); z4 = [zero] * 4
    om_b1 = ir.fsub(f32_lit(1.0), "%b1"); om_b2 = ir.fsub(f32_lit(1.0), "%b2"); lr_bc1 = ir.fmul("%lr", "%inv_bc1")

    def st_g4(ptr: str, idx64: str, v4: List[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v"); ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}"); t = nt
        p = ir.tmp("p"); ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n  store <4 x float> {t}, ptr addrspace(1) {p}, align 16")

    def ld_s4(base_i: str) -> List[str]:
        p = ir.tmp("sp"); v = ir.tmp("sv"); ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <4 x float> {v}, i32 {k}"), e)[1])(ir.tmp("se")) for k in range(4)]

    def adam4_sm(idx64: str, s_off: str, gs4: List[str]) -> None:
        th = ld_s4(s_off); ms = ld_s4(ir.iadd("1024", s_off)); vs = ld_s4(ir.iadd("2048", s_off))
        mn, vn, tn = [], [], []
        for k in range(4):
            m = ir.fma(om_b1, gs4[k], ir.fmul("%b1", ms[k]))
            v = ir.fma(om_b2, ir.fmul(gs4[k], gs4[k]), ir.fmul("%b2", vs[k]))
            t = ir.fsub(th[k], ir.fmul(ir.fmul(lr_bc1, m), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v, "%inv_bc2")), "%eps"))))
            mn.append(m); vn.append(v); tn.append(t)
        st_g4("%adam_m", idx64, mn); st_g4("%adam_v", idx64, vn); st_g4("%theta", idx64, tn)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '992')}, label %do_rad, label %chk_ro\ndo_rad:")
    g_loc = ir.ilshr(tid, "3"); l8 = ir.iand(tid, "7")
    g_ok = ir.icmp("ult", g_loc, "122")
    g_id = ir.iadd("122", g_loc) if is_hi_half else g_loc
    o4 = ir.ishl(ir.sel(g_ok, g_id, "0", "i32"), "2"); i4 = ir.zext64(o4)
    so4 = ir.ishl(ir.sel(g_ok, g_loc, "0", "i32"), "2")
    ir.emit(f"  br i1 {g_ok}, label %r_lp, label %r_sh\nr_lp:")
    si = ir.tmp("si"); sin = ir.tmp("sin"); av = ir.tmp("av"); avn = ir.tmp("avn")
    ir.emit(f"  {si} = phi i32 [ {l8}, %do_rad ], [ {sin}, %r_b ]\n  {av} = phi <4 x float> [ zeroinitializer, %do_rad ], [ {avn}, %r_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', si, '%nb6_b1')}, label %r_b, label %r_sh\nr_b:")
    gp = ir.tmp("gp"); gv = ir.tmp("gv")
    gix = ir.iadd(ir.imul(ir.zext64(si), str(_ZA_STRIDE), "i64"), i4, "i64")
    ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) %grad, i64 {gix}\n  {gv} = load <4 x float>, ptr addrspace(1) {gp}, align 16\n  {avn} = fadd <4 x float> {av}, {gv}")
    ir.emit(f"  {sin} = add nuw nsw i32 {si}, 8\n  br label %r_lp\nr_sh:")
    av_m = ir.tmp("avm")
    ir.emit(f"  {av_m} = phi <4 x float> [ zeroinitializer, %do_rad ], [ {av}, %r_lp ]")
    gs = []
    for k in range(4):
        ek = ir.tmp(f"ge{k}"); ir.emit(f"  {ek} = extractelement <4 x float> {av_m}, i32 {k}")
        s4 = ir.shfl_sum4(ek)
        gs.append(ir.fadd(s4, ir.shfl_xor_f32(s4, 4)))
    ir.emit(f"  br i1 {ir.iand(g_ok, ir.icmp('eq', l8, '0'), 'i1')}, label %r_wb, label %done\nr_wb:")
    adam4_sm(i4, so4, gs)
    ir.emit("  br label %done\nchk_ro:")
    if is_hi_half:
        tr = ir.isub(tid, "992")
        ir.emit(f"  br i1 {ir.icmp('ult', tr, '10')}, label %do_ro, label %done\ndo_ro:")
        ro4 = ir.ishl(tr, "2"); r4 = ir.zext64(ro4)
        gr = ir.ld_g4("%ro_acc", r4); st_g4("%ro_acc", r4, z4)
        adam4_sm(ir.iadd(str(OFF_WA1), r4, "i64"), ir.iadd("488", ro4), gr)
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return _add_optsize(ir.finish())


def _emit_sm45_pf_w1_768(fn_name: str = "t_w1") -> str:
    """Dedicated `SM 45` 768-thread 1-SFU/thread `PF_W1` Adam (`48x16 = 768` floats, preloads before `%bg_4`)."""
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare float @llvm.sqrt.f32(float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) %theta", "ptr addrspace(1) readonly %pf", "ptr addrspace(1) readonly %grad",
        "ptr addrspace(1) %adam_m", "ptr addrspace(1) %adam_v",
        "ptr addrspace(1) %bg_k6", "i32 %nb6_w1", "i32 %gen_w1",
        "float %lr", "float %b1", "float %b2", "float %inv_bc1", "float %inv_bc2", "float %eps",
    ], maxntidx=1024)
    tid = ir.tid_x()
    om1 = ir.fsub(f32_lit(1.0), "%b1"); om2 = ir.fsub(f32_lit(1.0), "%b2"); lrb = ir.fmul("%lr", "%inv_bc1")

    def st_s4(bi: str, v4: List[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v"); ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}"); t = nt
        p = ir.tmp("sp"); ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {bi}\n  store <4 x float> {t}, ptr addrspace(3) {p}, align 16")

    def ld_s4_v(bi: str) -> str:
        p = ir.tmp("sp"); v = ir.tmp("sv"); ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {bi}\n  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16"); return v

    def shfl_sum16(v: str) -> str:
        for off in (1, 2, 4, 8):
            v = ir.fadd(v, ir.shfl_xor_f32(v, off))
        return v

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '192')}, label %pl_w1, label %pl_c1\npl_w1:")
    t4 = ir.ishl(tid, "2"); w64 = ir.iadd(str(OFF_PF_W1), ir.zext64(t4), "i64")
    st_s4(ir.iadd("320", t4), ir.ld_g4("%theta", w64))
    st_s4(ir.iadd("1088", t4), ir.ld_g4("%adam_m", w64))
    st_s4(ir.iadd("1856", t4), ir.ld_g4("%adam_v", w64))
    ir.emit("  br label %w1_bar\npl_c1:")
    tsw = ir.isub(tid, "192")
    ir.emit(f"  br i1 {ir.icmp('ult', tsw, '48')}, label %pl_sw, label %pl_c2\npl_sw:")
    sw4 = ir.ishl(tsw, "2")
    st_s4(ir.iadd("64", sw4), ir.ld_g4("%pf", ir.iadd(str(PF_OFF_SW), ir.zext64(sw4), "i64")))
    ir.emit("  br label %w1_bar\npl_c2:")
    ttv = ir.isub(tid, "240")
    ir.emit(f"  br i1 {ir.icmp('ult', ttv, '16')}, label %pl_tv, label %w1_bar\npl_tv:")
    tv_hi = ir.icmp("uge", ttv, "8"); tv_l4 = ir.ishl(ir.iand(ttv, "7"), "2")
    st_s4(ir.iadd("256", ir.ishl(ttv, "2")), ir.ld_g4("%pf", ir.iadd(ir.sel(tv_hi, "1920", "1792", "i64"), ir.zext64(tv_l4), "i64")))
    ir.emit("  br label %w1_bar\nw1_bar:")
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %w1_sp, label %w1_ws\nw1_sp:")
    ir.emit("  %w1_gv = atomicrmw add ptr addrspace(1) %bg_k6, i32 0 monotonic, align 4")
    ir.emit("  %w1_ok = icmp sge i32 %w1_gv, %gen_w1")
    ir.emit("  br i1 %w1_ok, label %w1_ws, label %w1_sp\nw1_ws:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %bl_go, label %bl_sy\nbl_go:")
    j16 = ir.ilshr(tid, "4"); s16 = ir.iand(tid, "15")
    is_hi = ir.icmp("uge", j16, "8"); loc4 = ir.ishl(ir.iand(j16, "7"), "2")
    rad_off64 = ir.zext64(ir.iadd(ir.sel(is_hi, "1008", "976", "i32"), loc4))
    ir.emit("  br label %bl_lp\nbl_lp:")
    zs = ir.tmp("zs"); zsn = ir.tmp("zsn"); za = ir.tmp("za"); zan = ir.tmp("zan")
    ir.emit(f"  {zs} = phi i32 [ {s16}, %bl_go ], [ {zsn}, %bl_b ]\n  {za} = phi <4 x float> [ zeroinitializer, %bl_go ], [ {zan}, %bl_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', zs, '%nb6_w1')}, label %bl_b, label %bl_dn\nbl_b:")
    gp = ir.tmp("gp"); gv = ir.tmp("gv")
    gix = ir.iadd(ir.imul(ir.zext64(zs), str(_ZA_STRIDE), "i64"), rad_off64, "i64")
    ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) %grad, i64 {gix}\n  {gv} = load <4 x float>, ptr addrspace(1) {gp}, align 16\n  {zan} = fadd <4 x float> {za}, {gv}")
    ir.emit(f"  {zsn} = add nuw nsw i32 {zs}, 16\n  br label %bl_lp\nbl_dn:")
    bp4 = [shfl_sum16((lambda e: (ir.emit(f"  {e} = extractelement <4 x float> {za}, i32 {k}"), e)[1])(ir.tmp("be"))) for k in range(4)]
    ir.emit(f"  br i1 {ir.icmp('eq', s16, '0')}, label %bl_wb, label %bl_sy\nbl_wb:")
    tv4v = ld_s4_v(ir.iadd("256", ir.ishl(j16, "2")))
    bl4 = []
    for k in range(4):
        tvk = ir.tmp("tvk"); ir.emit(f"  {tvk} = extractelement <4 x float> {tv4v}, i32 {k}")
        bl4.append(ir.fmul(ir.fmul(f32_lit(0.1), bp4[k]), ir.fma(ir.fneg(tvk), tvk, f32_lit(1.0))))
    bp_p = ir.ilshr(loc4, "3"); bp_c4 = ir.iand(loc4, "7")
    st_s4(ir.iadd(ir.ishl(bp_p, "4"), ir.iadd(ir.sel(is_hi, "8", "0", "i32"), bp_c4)), bl4)
    ir.emit("  br label %bl_sy\nbl_sy:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '768')}, label %w1_upd, label %done\nw1_upd:")
    r_w1 = ir.ilshr(tid, "4"); c_w1 = ir.iand(tid, "15")
    acc = f32_lit(0.0)
    for p_i in range(4):
        sw_v = ir.ld_s(ir.iadd(str(64 + p_i * 48), r_w1))
        bl_v = ir.ld_s(ir.iadd(str(p_i * 16), c_w1))
        acc = ir.fmul(sw_v, bl_v) if p_i == 0 else ir.fma(sw_v, bl_v, acc)
    idx64 = ir.iadd(str(OFF_PF_W1), ir.zext64(tid), "i64")
    old_th = ir.ld_s(ir.iadd("320", tid)); old_m = ir.ld_s(ir.iadd("1088", tid)); old_v = ir.ld_s(ir.iadd("1856", tid))
    m_n = ir.fma(om1, acc, ir.fmul("%b1", old_m))
    v_n = ir.fma(om2, ir.fmul(acc, acc), ir.fmul("%b2", old_v))
    ir.st_g("%adam_m", idx64, m_n); ir.st_g("%adam_v", idx64, v_n)
    th_n = ir.fsub(old_th, ir.fmul(ir.fmul(lrb, m_n), ir.frcp(ir.fadd(ir.fsqrt(ir.fmul(v_n, "%inv_bc2")), "%eps"))))
    ir.st_g("%theta", idx64, th_n)
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return _add_optsize(ir.finish())


def emit_tr_step_a08_n8_v15(fn_name: str = "tr_step_a08_n8_v13") -> Tuple[str, int, int]:
    """`A08` (`K=2, N<=8, Eh<=272`) 1-launch/step megakernel (`89r, 0B spill, 68 args`, `v15l_m2n1_w1_768`)."""
    pfz_ir = _emit_pfk2_1sm("t_pfz", 1024)
    k2a_ir, _, _ = _emit_k2a_waitpf_t0("t_k2a")
    k2a_ir, n_rz = re.subn(r"br i1 %\S+, label %lt_rz, label %lt_s", "br label %lt_s", k2a_ir, count=1)
    assert n_rz == 1
    m2_ir, _, _ = emit_tr_m2_v12("t_m2")
    m2_ir = _patch_m2_edge_preld(_patch_m2_skip_phd_n1(m2_ir))
    k4_ir, _, _ = _emit_k4_a08_preld("t_k4")
    m4_ir, _, _ = emit_tr_m4_v12("t_m4", 1)
    m4_ir = _patch_m4_defer_ro(_patch_m4_novsync(_patch_m4_full_edge_preld(m4_ir)))
    k6_ir, k6_bx, _ = _emit_k6_1sync_512_preld("t_k6")
    k6_ir = _patch_k6_zero_atomic(k6_ir)
    k5m_ir, _, _ = _emit_tr_k5m_a08_sp1("t_k5m")
    k5v_ir = _emit_tr_k5v_f4("t_k5v")

    k7_lo, k7_hi = _build_k7_2sm_pair()
    k7_hi = k7_hi.replace("label %bh_c, label %w1_c", "label %bh_c, label %bh_sync", 1)
    i_w1 = k7_hi.index("w1_c:\n"); i_bs = k7_hi.index("bh_sync:\n", i_w1)
    k7_hi = k7_hi[:i_w1] + k7_hi[i_bs:]

    k7_lo = re.sub(
        r"  %\S+ = icmp eq i32 %\S+, 0\n  br i1 %\S+, label %b0_start, label %b1_go\nb1_go:\n.*?b0_start:\n",
        "  br label %b0_start\nb0_start:\n", k7_lo, count=1, flags=re.S,
    )
    k7_lo = _patch_k7_p0pf_za_par16(k7_lo)
    k7_hi = _patch_k7_p0pf_za_par16(k7_hi)

    tid_k7 = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", k7_lo).group(1)
    i_tc = k7_lo.index("p0_tedc:\n"); i_pfp = k7_lo.index("p0_pf_pre:\n", i_tc)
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

    d_pfz, b_pfz = _extract_body_and_decls(pfz_ir, "t_pfz",     "rpfz", "%bid")
    d_k2a, b_k2a = _extract_body_and_decls(k2a_ir, "t_k2a",     "r2a",  "%k5m_bid")
    d_m2,  b_m2  = _extract_body_and_decls(m2_ir,  "t_m2",      "rm2",  "%m2_bid")
    d_k4,  b_k4  = _extract_body_and_decls(k4_ir,  "t_k4",      "rk4",  "%k4_bid")
    d_m4,  b_m4  = _extract_body_and_decls(m4_ir,  "t_m4",      "rm4",  "%m4_bid")
    d_k6,  b_k6a = _extract_body_and_decls(k6_ir,  "t_k6",      "rk6a", "%rk6a_bid")
    _,     b_k6b = _extract_body_and_decls(k6_ir,  "t_k6",      "rk6b", "%k4_bid")
    d_k5m, b_k5m = _extract_body_and_decls(k5m_ir, "t_k5m",     "r5m",  "%k5m_bid")
    d_k5v, b_k5v = _extract_body_and_decls(k5v_ir, "t_k5v",     "r5v",  "%k5v_bid")
    d_k7l, b_k7l = _extract_body_and_decls(k7_lo,  "tr_k7_tmp", "rk7",  "%bid")
    d_k7h, b_k7h = _extract_body_and_decls(k7_hi,  "tr_k7_tmp", "rk7h", "%bid")
    d_b1l, b_b1l = _extract_body_and_decls(b1l_ir, "t_b1l",     "rb1",  "%bid")
    d_b1h, b_b1h = _extract_body_and_decls(b1h_ir, "t_b1h",     "rb1h", "%bid")
    d_w1,  b_w1  = _extract_body_and_decls(w1_ir,  "t_w1",      "rw1",  "%bid")

    all_decls = sorted(((d_pfz | d_k2a | d_m2 | d_k4 | d_m4 | d_k6 | d_k5m | d_k5v | d_k7l | d_k7h | d_b1l | d_b1h | d_w1)
                        - {"declare void @llvm.musa.membar.gl() #2"}) | {
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })
    k7_v = {"%K": "2", "%n_stripes": "1", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg",
            "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg", "%gen_want": "%gen_val"}
    b1_v = {"%nb6_b1": "%nb6_g", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg",
            "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}
    b_pfz_b = _bind_sub(b_pfz, "rpfz", "%rpfz_tid", {"%bg_pf": "%bg_5"}, {"%gen_val": "%gen_val"}, 1024)
    b_k7l_b = [l.replace("%rk7_nb6_k7", "%nb6_g") for l in _bind_sub(b_k7l, "rk7",  "%rk7_tid",  {"%bar_gen": "%bg_4"}, k7_v, 1024)]
    b_k7h_b = [l.replace("%rk7h_nb6_k7", "%nb6_g") for l in _bind_sub(b_k7h, "rk7h", "%rk7h_tid", {"%bar_gen": "%bg_4"}, k7_v, 1024)]
    b_b1l_b = _bind_sub(b_b1l, "rb1",  "%rb1_tid",  {}, b1_v, 1024)
    b_b1h_b = _bind_sub(b_b1h, "rb1h", "%rb1h_tid", {}, b1_v, 1024)
    b_w1_b  = _bind_sub(b_w1,  "rw1",  "%rw1_tid",  {"%bg_k6": "%bg_4"},
                        {"%nb6_w1": "%nb6_g", "%gen_w1": "%gen_val", "%lr": "%lr_arg", "%b1": "%b1_arg",
                         "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)
    b_m2_b  = [l.replace("%rm2_bg_0_m2", "%bg_0").replace("%rm2_gen_val_m2", "%gen_val")
               for l in _bind_sub(b_m2, "rm2", "%rm2_tid", {}, {}, 768)]
    b_k4_b  = _bind_sub(b_k4,  "rk4",  "%rk4_tid",  {"%bg_m2": "%bg_1"},
                        {"%B": "1", "%N_frame": "%N", "%pe": "%pe_arg", "%pf_w_k4": "%pf_arg", "%gen_m2": "%gen_val"}, 384)
    b_m4_b  = [l.replace("%rm4_bg_0_m4", "%bg_0").replace("%rm4_bg_1_m4", "%bg_1").replace("%rm4_bg_2_m4", "%bg_2")
                .replace("%rm4_bc_3_m4", "%bc_3").replace("%rm4_bg_3_m4", "%bg_3")
                .replace("%rm4_nm1_m4", "%nm1").replace("%rm4_gen_val_m4", "%gen_val")
               for l in _bind_sub(b_m4, "rm4", "%rm4_tid", {}, {"%N_frame": "%N", "%pe": "%pe_arg"}, 768)]
    b_k6a_b = _bind_sub(b_k6a, "rk6a", "%rk6a_tid", {"%bg_m4": "%bg_3"}, {"%P": "4", "%n_stripes": "1", "%gen_m4": "%gen_val"}, k6_bx)
    b_k6b_b = _bind_sub(b_k6b, "rk6b", "%rk6b_tid", {"%bg_m4": "%bg_3"}, {"%P": "4", "%n_stripes": "1", "%gen_m4": "%gen_val"}, k6_bx)
    b_k2a_b = _bind_sub(b_k2a, "r2a",  "%r2a_tid",  {"%bg_pf": "%bg_5"}, {"%gen_val": "%gen_val"}, 384)
    b_k5m_b = _bind_sub(b_k5m, "r5m",  "%r5m_tid",  {"%bg_m4": "%bg_3"},
                        {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg",
                         "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg", "%gen_m4": "%gen_val"}, 1024)
    b_k5v_b = _bind_sub(b_k5v, "r5v",  "%r5v_tid",  {},
                        {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg",
                         "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)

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
        "  %eh_15 = add nuw nsw i32 %E_half, 15",
        "  %nb6_g = lshr i32 %eh_15, 4",
        "  %b4_tgt = add nsw i32 %nb6_g, %nm1",
        "  %is_rk7 = icmp ult i32 %bid, 2", "  br i1 %is_rk7, label %rk7_disp, label %disp_m2",
        "disp_m2:", "  %is_rm2 = icmp ult i32 %bid, 10", "  br i1 %is_rm2, label %rm2_go, label %disp_m4",
        "disp_m4:", "  %is_rm4 = icmp ult i32 %bid, 18", "  br i1 %is_rm4, label %rm4_go, label %disp_2a",
        "disp_2a:", "  %is_r2a = icmp ult i32 %bid, 44", "  br i1 %is_r2a, label %r2a_go, label %disp_5v",
        "disp_5v:", "  %is_r5v = icmp ult i32 %bid, 46", "  br i1 %is_r5v, label %r5v_go, label %disp_hi",
        "disp_hi:", "  %is_55 = icmp eq i32 %bid, 55", "  br i1 %is_55, label %rk7h_go, label %rk46_go",

        "r2a_go:",
        "  %k5m_bid = sub nsw i32 %bid, 18",
        "  %r2a_e11 = add nuw nsw i32 %E_half, 11", "  %r2a_m12 = mul nuw nsw i32 %r2a_e11, 2731",
        "  %r2a_nb2a = lshr i32 %r2a_m12, 15", "  %r2a_d2a = icmp slt i32 %k5m_bid, %r2a_nb2a",
        "  br i1 %r2a_d2a, label %r2a_do, label %r2a_wm4",
        "r2a_do:",
        "  %r2a_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %r2a_tid = or i32 %tid_raw, %r2a_z",
        "  br label %r2a_entry", *b_k2a_b,
        "  %r2a_2m1 = add nsw i32 %r2a_nb2a, -1",
        *_bar_sig("r2a_s2a", "%tid_raw", "%bc_0", "%bg_0", "%r2a_2m1", "%gen_val", "r2a_wm4"),
        "r2a_wm4:",
        "  %r5m_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %r5m_tid = or i32 %tid_raw, %r5m_z",
        "  br label %r5m_entry", *b_k5m_b, "  br label %all_done",

        "rm2_go:",
        "  %m2_bid = sub nsw i32 %bid, 2", "  %rm2_act_b = icmp slt i32 %m2_bid, %N",
        "  br i1 %rm2_act_b, label %rm2_do, label %rm2_k6chk",
        "rm2_do:",
        "  %rm2_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rm2_tid = or i32 %tid_raw, %rm2_z",
        "  br label %rm2_entry", *b_m2_b,
        *_bar_sig("rm2_sm2", "%tid_raw", "%bc_1", "%bg_1", "%nm1", "%gen_val", "rm2_k6chk"),
        "rm2_k6chk:",
        "  %rk6a_bid = add nuw nsw i32 %m2_bid, 9",
        "  %rm2_dk6 = icmp slt i32 %rk6a_bid, %nb6_g", "  br i1 %rm2_dk6, label %rm2_wm4, label %all_done",
        "rm2_wm4:",
        *_bar_wait("rm2_wk6p", "%tid_raw", "%bg_2", "%gen_val"),
        "  %rk6a_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rk6a_tid = or i32 %tid_raw, %rk6a_z",
        "  br label %rk6a_entry", *b_k6a_b,
        *_bar_sig("rm2_sk6", "%tid_raw", "%bc_4", "%bg_4", "%b4_tgt", "%gen_val", "all_done"),

        "rm4_go:",
        "  %m4_bid = sub nsw i32 %bid, 10", "  %rm4_act_b = icmp slt i32 %m4_bid, %N",
        "  br i1 %rm4_act_b, label %rm4_do, label %all_done",
        "rm4_do:",
        "  %rm4_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rm4_tid = or i32 %tid_raw, %rm4_z",
        "  br label %rm4_entry", *b_m4_b,
        *_bar_sig("rm4_s4", "%tid_raw", "%bc_4", "%bg_4", "%b4_tgt", "%gen_val", "all_done"),

        "rk46_go:",
        "  %k4_bid = sub nsw i32 %bid, 46", "  %rk4_need = icmp slt i32 %k4_bid, %N",
        "  br i1 %rk4_need, label %rk4_do, label %rk6b_chk",
        "rk4_do:",
        *_bar_wait("rk4_wpre", "%tid_raw", "%bg_0", "%gen_val"),
        "  %rk4_is1 = icmp eq i32 %N, 1",
        "  br i1 %rk4_is1, label %rk4_n1, label %rk4_norm",
        "rk4_n1:",
        "  %rk4_t3 = icmp ult i32 %tid_raw, 3",
        "  br i1 %rk4_t3, label %rk4_n1st, label %rk4_sig",
        "rk4_n1st:",
        "  %rk4_c64 = zext i32 %tid_raw to i64",
        "  %rk4_fp = getelementptr float, ptr addrspace(1) %f_true, i64 %rk4_c64",
        "  %rk4_fv = load float, ptr addrspace(1) %rk4_fp, align 4",
        f"  %rk4_sc = fmul float {f32_lit(-2.0 / 3.0)}, %pf_arg",
        "  %rk4_vv = fmul float %rk4_sc, %rk4_fv",
        "  %rk4_vp = getelementptr float, ptr addrspace(1) %v, i64 %rk4_c64",
        "  store float %rk4_vv, ptr addrspace(1) %rk4_vp, align 4",
        "  br label %rk4_sig",
        "rk4_norm:",
        "  %rk4_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rk4_tid = or i32 %tid_raw, %rk4_z",
        "  br label %rk4_entry", *b_k4_b,
        "  br label %rk4_sig",
        "rk4_sig:",
        *_bar_sig("rk4_sk4", "%tid_raw", "%bc_2", "%bg_2", "%nm1", "%gen_val", "rk6b_chk"),
        "rk6b_chk:",
        "  %rk6b_dk6 = icmp slt i32 %k4_bid, %nb6_g", "  br i1 %rk6b_dk6, label %rk6b_do, label %all_done",
        "rk6b_do:",
        *_bar_wait("rk6b_wk6p", "%tid_raw", "%bg_2", "%gen_val"),
        "  %rk6b_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rk6b_tid = or i32 %tid_raw, %rk6b_z",
        "  br label %rk6b_entry", *b_k6b_b,
        *_bar_sig("rk6b_sk6", "%tid_raw", "%bc_4", "%bg_4", "%b4_tgt", "%gen_val", "all_done"),

        "rk7_disp:",
        "  %is_b0p = icmp eq i32 %bid, 0", "  br i1 %is_b0p, label %rpfz_go, label %rb1_go",
        "rpfz_go:",
        "  %rpfz_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rpfz_tid = or i32 %tid_raw, %rpfz_z",
        "  br label %rpfz_entry", *b_pfz_b,
        "  %rk7_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rk7_tid = or i32 %tid_raw, %rk7_z",
        "  br label %rk7_entry", *b_k7l_b, "  br label %all_done",
        "rb1_go:",
        "  %b1l_ok = icmp ult i32 %tid_raw, 122", "  br i1 %b1l_ok, label %b1l_go, label %b1l_dn", "b1l_go:",
        "  %b1l_o4 = shl nuw nsw i32 %tid_raw, 2", "  %b1l_64 = zext i32 %b1l_o4 to i64",
        "  %b1l_gt = getelementptr float, ptr addrspace(1) %theta, i64 %b1l_64",
        "  %b1l_vt = load <4 x float>, ptr addrspace(1) %b1l_gt, align 16",
        "  %b1l_st = getelementptr float, ptr addrspace(3) @global_smem, i32 %b1l_o4",
        "  store <4 x float> %b1l_vt, ptr addrspace(3) %b1l_st, align 16",
        "  %b1l_gm = getelementptr float, ptr addrspace(1) %adam_m, i64 %b1l_64",
        "  %b1l_vm = load <4 x float>, ptr addrspace(1) %b1l_gm, align 16",
        "  %b1l_im = add nuw nsw i32 1024, %b1l_o4",
        "  %b1l_sm = getelementptr float, ptr addrspace(3) @global_smem, i32 %b1l_im",
        "  store <4 x float> %b1l_vm, ptr addrspace(3) %b1l_sm, align 16",
        "  %b1l_gv = getelementptr float, ptr addrspace(1) %adam_v, i64 %b1l_64",
        "  %b1l_vv = load <4 x float>, ptr addrspace(1) %b1l_gv, align 16",
        "  %b1l_iv = add nuw nsw i32 2048, %b1l_o4",
        "  %b1l_sv = getelementptr float, ptr addrspace(3) @global_smem, i32 %b1l_iv",
        "  store <4 x float> %b1l_vv, ptr addrspace(3) %b1l_sv, align 16",
        "  br label %b1l_dn", "b1l_dn:",
        *_bar_wait("rb1_wk6", "%tid_raw", "%bg_4", "%gen_val"),
        "  %rb1_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rb1_tid = or i32 %tid_raw, %rb1_z",
        "  br label %rb1_entry", *b_b1l_b, "  br label %all_done",

        "r5v_go:",
        "  %k5v_bid = sub nsw i32 %bid, 44",
        *_bar_wait("r5v_w4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %r5v_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %r5v_tid = or i32 %tid_raw, %r5v_z",
        "  br label %r5v_entry", *b_k5v_b,
        "  %r5v_isb1h = icmp eq i32 %k5v_bid, 0",
        "  br i1 %r5v_isb1h, label %rb1h_pre, label %rw1_go",
        "rb1h_pre:",
        "  %b1h_ok = icmp ult i32 %tid_raw, 132", "  br i1 %b1h_ok, label %b1h_go, label %b1h_dn", "b1h_go:",
        "  %b1h_isro = icmp uge i32 %tid_raw, 122", "  %b1h_r0 = sub nuw nsw i32 %tid_raw, 122",
        "  %b1h_g0 = shl nuw nsw i32 %tid_raw, 2", "  %b1h_g1 = add nuw nsw i32 488, %b1h_g0",
        "  %b1h_r4 = shl nuw nsw i32 %b1h_r0, 2", f"  %b1h_g2 = add nuw nsw i32 {OFF_WA1}, %b1h_r4",
        "  %b1h_g = select i1 %b1h_isro, i32 %b1h_g2, i32 %b1h_g1",
        "  %b1h_64 = zext i32 %b1h_g to i64", "  %b1h_so = shl nuw nsw i32 %tid_raw, 2",
        "  %b1h_gt = getelementptr float, ptr addrspace(1) %theta, i64 %b1h_64",
        "  %b1h_vt = load <4 x float>, ptr addrspace(1) %b1h_gt, align 16",
        "  %b1h_st = getelementptr float, ptr addrspace(3) @global_smem, i32 %b1h_so",
        "  store <4 x float> %b1h_vt, ptr addrspace(3) %b1h_st, align 16",
        "  %b1h_gm = getelementptr float, ptr addrspace(1) %adam_m, i64 %b1h_64",
        "  %b1h_vm = load <4 x float>, ptr addrspace(1) %b1h_gm, align 16",
        "  %b1h_im = add nuw nsw i32 1024, %b1h_so",
        "  %b1h_sm = getelementptr float, ptr addrspace(3) @global_smem, i32 %b1h_im",
        "  store <4 x float> %b1h_vm, ptr addrspace(3) %b1h_sm, align 16",
        "  %b1h_gv = getelementptr float, ptr addrspace(1) %adam_v, i64 %b1h_64",
        "  %b1h_vv = load <4 x float>, ptr addrspace(1) %b1h_gv, align 16",
        "  %b1h_iv = add nuw nsw i32 2048, %b1h_so",
        "  %b1h_sv = getelementptr float, ptr addrspace(3) @global_smem, i32 %b1h_iv",
        "  store <4 x float> %b1h_vv, ptr addrspace(3) %b1h_sv, align 16",
        "  br label %b1h_dn", "b1h_dn:",
        *_bar_wait("rb1h_wk6", "%tid_raw", "%bg_4", "%gen_val"),
        "  %rb1h_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rb1h_tid = or i32 %tid_raw, %rb1h_z",
        "  br label %rb1h_entry", *b_b1h_b, "  br label %all_done",
        "rw1_go:",
        "  %rw1_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rw1_tid = or i32 %tid_raw, %rw1_z",
        "  br label %rw1_entry", *b_w1_b, "  br label %all_done",

        "rk7h_go:",
        *_bar_wait("rk7h_w", "%tid_raw", "%bg_5", "%gen_val"),
        "  %rk7h_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %rk7h_tid = or i32 %tid_raw, %rk7h_z",
        "  br label %rk7h_entry", *b_k7h_b, "  br label %all_done",

        "all_done:", "  ret void", "}",
        'attributes #0 = { nounwind "mtgpu-max-num-threads-per-block"="1024" }',
        "attributes #1 = { nounwind readnone }", "attributes #2 = { nounwind convergent }", "",
    ]
    return "\n".join(lines) + "\n", 1024, STEP_SMEM_BYTES


# ==============================================================================
# Part 2: `A01` Paired `<4 x half>` `%hec_h` Tensor Core `k2a` + `k6` (`Eh > 1200, K <= 3`)
# ==============================================================================

def emit_tr_k2a_tc_h16_h4_v15(fn_name: str = "tr_k2a_tc_h16_h4") -> Tuple[str, int, int]:
    """5-CTA/SM Tensor Core `H=16` `k2a` (`30r, 0B spill, 384t, 14,528 B SMEM`) writing `<4 x half>` `(ra, rb, rda, rdb)`."""
    H = 16; bx = 384
    sm_rb  = 1232
    sm_drb = 1232 + H * 25
    sm_ab  = 1232 + H * 50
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

    tid = ir.tid_x(); bid = ir.ctaid_x()
    wid = ir.ilshr(tid, "5"); lane = ir.iand(tid, "31")
    zero = f32_lit(0.0); bH = ir.imul(bid, str(H))

    def st_s4(base_i: str, v4: List[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4"); ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}"); t = nt
        sp = ir.tmp("sp4"); ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def ld_s_i32(i: str) -> str:
        p = ir.tmp("li"); v = ir.tmp("lv"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4"); return v

    def ld_s4_i(base_i: str) -> List[str]:
        sp = ir.tmp("l4p"); v = ir.tmp("l4v"); ir.emit(f"  {sp} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <4 x i32>, ptr addrspace(3) {sp}, align 4")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <4 x i32> {v}, i32 {k}"), e)[1])(ir.tmp("l4e")) for k in range(4)]

    def pack_vi(vals: List[str]) -> str:
        cur = "undef"
        for k, v in enumerate(vals):
            nt = ir.tmp("pv"); ir.emit(f"  {nt} = insertelement <{len(vals)} x i32> {cur}, i32 {v}, i32 {k}"); cur = nt
        return cur

    def unpack_vf(vi: str, n: int) -> List[str]:
        vf = ir.tmp("uvf"); ir.emit(f"  {vf} = bitcast <{n} x i32> {vi} to <{n} x float>")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <{n} x float> {vf}, i32 {k}"), e)[1])(ir.tmp("ue")) for k in range(n)]

    def st_gh4(idx64: str, vals4: Tuple[str, str, str, str]) -> None:
        vf = "undef"
        for k in range(4):
            nt = ir.tmp("v4f"); ir.emit(f"  {nt} = insertelement <4 x float> {vf}, float {vals4[k]}, i32 {k}"); vf = nt
        vh = ir.tmp("v4h"); p = ir.tmp("hp4")
        ir.emit(f"  {vh} = fptrunc <4 x float> {vf} to <4 x half>\n  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}\n  store <4 x half> {vh}, ptr addrspace(1) {p}, align 8")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '244')}, label %pl_th, label %pl_pf_c\npl_th:")
    t4 = ir.ishl(tid, "2"); st_s4(t4, ir.ld_g4("%theta", ir.zext64(t4)))
    ir.emit("  br label %s1_chk\npl_pf_c:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, '256'), ir.icmp('ult', tid, '320'), 'i1')}, label %pl_pf, label %s1_chk\npl_pf:")
    p4 = ir.ishl(ir.isub(tid, "256"), "2"); st_s4(ir.iadd("976", p4), ir.ld_g4("%pf", ir.zext64(p4)))
    ir.emit("  br label %s1_chk\ns1_chk:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %s1_go, label %s1_sync\ns1_go:")
    hl1 = ir.ilshr(tid, "4"); fk_i = ir.iand(tid, "15"); h1 = ir.iadd(bH, hl1)
    r_so = ir.iadd(ir.imul(hl1, "17"), fk_i)
    ir.emit(f"  br i1 {ir.icmp('slt', h1, '%E_half')}, label %s1_v, label %s1_z\ns1_v:")
    h1_64 = ir.sext64(h1); hec_r1 = ir.imul(h1_64, "48", "i64")
    rv = ir.ld_g("%he_r", h1_64); fk = ir.ld_g("%theta", ir.zext64(fk_i))
    rf = ir.fmul(rv, fk); sf, cf = ir.sincos_ieee(rf)
    is_z = ir.fcmp("oeq", rf, zero); srf = ir.sel(is_z, f32_lit(1.0), rf); isrf = ir.frcp(srf)
    sinc = ir.sel(is_z, f32_lit(1.0), ir.fmul(sf, isrf))
    dsinc = ir.sel(is_z, zero, ir.fmul(ir.fsub(ir.fmul(rf, cf), sf), ir.fmul(isrf, isrf)))
    rb_c = ir.fmul(fk, sinc); drb_c = ir.fmul(ir.fmul(fk, fk), dsinc)
    ir.st_s(ir.iadd(str(sm_rb), r_so), rb_c); ir.st_s(ir.iadd(str(sm_drb), r_so), drb_c)
    ir.st_g("%hec", ir.iadd(hec_r1, ir.iadd(str(HEC_RBF), ir.zext64(fk_i), "i64"), "i64"), rb_c)
    ir.st_g("%hec", ir.iadd(hec_r1, ir.iadd(str(HEC_DRBF), ir.zext64(fk_i), "i64"), "i64"), drb_c)
    ir.emit("  br label %s1_sync\ns1_z:")
    ir.st_s(ir.iadd(str(sm_rb), r_so), zero); ir.st_s(ir.iadd(str(sm_drb), r_so), zero)
    ir.emit("  br label %s1_sync\ns1_sync:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', wid, '6')}, label %s2a_go, label %s2a_sync\ns2a_go:")
    is_dr = ir.icmp("uge", wid, "3"); c_blk = ir.sel(is_dr, ir.isub(wid, "3"), wid, "i32")
    kb_l = ir.ilshr(lane, "3"); nb_l = ir.iand(lane, "7"); m0_l = ir.ilshr(lane, "2"); k0_l = ir.iand(lane, "3"); dm_l = kb_l
    src_a_base = ir.sel(is_dr, str(sm_drb), str(sm_rb), "i32")
    a_r0 = ir.iadd(src_a_base, ir.iadd(ir.imul(m0_l, "17"), ir.ishl(k0_l, "2"))); a_r8 = ir.iadd(a_r0, str(8 * 17))
    a_v = pack_vi(ld_s4_i(a_r0) + ld_s4_i(a_r8))
    n2 = ir.iadd(ir.ishl(c_blk, "4"), ir.ishl(nb_l, "1"))
    b_regs = []
    for j in range(4):
        bo = ir.iadd("16", ir.iadd(ir.imul(ir.iadd(ir.ishl(kb_l, "2"), str(j)), "48"), n2))
        b_regs.append(ld_s_i32(bo)); b_regs.append(ld_s_i32(ir.iadd(bo, "1")))
    out_vi = ir.tmp("tc2")
    ir.emit(f"  {out_vi} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {a_v}, <8 x i32> {pack_vi(b_regs)}, <8 x i32> zeroinitializer, i32 0, i32 0, i32 0)")
    out_f = unpack_vf(out_vi, 8)
    dst_base = ir.sel(is_dr, str(sm_dab), str(sm_ab), "i32")
    for g_i in range(4):
        rg = dm_l if g_i == 0 else ir.iadd(dm_l, str(4 * g_i))
        doff = ir.iadd(dst_base, ir.iadd(ir.imul(rg, "50"), n2))
        ir.st_s(doff, out_f[2 * g_i]); ir.st_s(ir.iadd(doff, "1"), out_f[2 * g_i + 1])
    ir.emit("  br label %s2a_sync\ns2a_sync:")
    ir.syncthreads()

    hl2 = ir.ilshr(ir.imul(ir.ilshr(tid, "3"), "43691"), "17")
    ch2 = ir.isub(tid, ir.imul(hl2, "24"))
    h2 = ir.iadd(bH, hl2)
    ir.emit(f"  br i1 {ir.icmp('slt', h2, '%E_half')}, label %s2b0_go, label %s2b0_dn\ns2b0_go:")
    ab_o = ir.iadd(ir.imul(hl2, "50"), ch2)
    ra = ir.ld_s(ir.iadd(str(sm_ab), ab_o)); rb_a = ir.ld_s(ir.iadd(str(sm_ab + 24), ab_o))
    rda = ir.ld_s(ir.iadd(str(sm_dab), ab_o)); rdb = ir.ld_s(ir.iadd(str(sm_dab + 24), ab_o))
    sig = ir.frcp(ir.fadd(f32_lit(1.0), ir.expf_ieee(ir.fneg(ra))))
    sa = ir.fmul(ra, sig)
    dsa = ir.fma(sa, ir.fsub(f32_lit(1.0), sig), sig)
    sw = ir.fmul(sa, rb_a)
    dsw = ir.fma(ir.fmul(dsa, rb_a), rda, ir.fmul(sa, rdb))
    hech_r2 = ir.imul(ir.sext64(h2), "96", "i64")
    st_gh4(ir.iadd(hech_r2, ir.ishl(ir.zext64(ch2), "2", "i64"), "i64"), (ra, rb_a, rda, rdb))
    sw_o = ir.iadd(ir.imul(hl2, "25"), ch2)
    ir.st_s(ir.iadd(str(sm_rb), sw_o), sw); ir.st_s(ir.iadd(str(sm_drb), sw_o), dsw)
    ir.emit("  br label %s2b0_dn\ns2b0_dn:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', wid, '2')}, label %s3t_go, label %s3t_sync\ns3t_go:")
    is_d3 = ir.icmp("eq", wid, "1")
    src_sw = ir.sel(is_d3, str(sm_drb), str(sm_rb), "i32")
    kb_3 = ir.ilshr(lane, "3"); nb_3 = ir.iand(lane, "7"); m0_3 = ir.ilshr(lane, "2"); k0_3 = ir.iand(lane, "3"); dm_3 = kb_3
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
    hl3 = ir.ilshr(tid, "3"); o3 = ir.iand(tid, "7"); o3_64 = ir.zext64(o3); h3 = ir.iadd(bH, hl3)
    ir.emit(f"  br i1 {ir.icmp('slt', h3, '%E_half')}, label %s3_go, label %done\ns3_go:")
    gv = ir.ld_s(ir.iadd(str(sm_ab), tid)); dgv = ir.ld_s(ir.iadd(str(sm_ab + H * 8), tid))
    h3_64 = ir.sext64(h3); hec_r3 = ir.imul(h3_64, "48", "i64")
    ir.st_g("%hec", ir.iadd(hec_r3, o3_64, "i64"), gv)
    ir.st_g("%hec", ir.iadd(hec_r3, ir.iadd(str(HEC_DG), o3_64, "i64"), "i64"), dgv)
    chiv = ir.ld_g("%he_chi", h3_64); dchiv = ir.ld_g("%he_dchi", h3_64)
    e0_r = ir.ishl(ir.sext64(ir.ld_g("%he_e0", h3_64, "i32", 4)), "4", "i64")
    p0_8 = ir.ishl(ir.ld_g("%he_p0", h3_64, "i32", 4), "3")
    sc0 = ir.ld_s(ir.iadd(ir.iadd("976", p0_8), o3)); sh0 = ir.ld_s(ir.iadd(ir.iadd("1104", p0_8), o3))
    raw0 = ir.fma(gv, sc0, sh0)
    ir.st_g("%ephi", ir.iadd(e0_r, o3_64, "i64"), ir.fmul(raw0, chiv))
    ir.st_g("%ephi", ir.iadd(e0_r, ir.iadd("8", o3_64, "i64"), "i64"), ir.fma(ir.fmul(dgv, sc0), chiv, ir.fmul(raw0, dchiv)))
    e1_i = ir.ld_g("%he_e1", h3_64, "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('sge', e1_i, '0')}, label %s3_e1, label %done\ns3_e1:")
    e1_r = ir.ishl(ir.sext64(e1_i), "4", "i64")
    p1_8 = ir.ishl(ir.ld_g("%he_p1", h3_64, "i32", 4), "3")
    sc1 = ir.ld_s(ir.iadd(ir.iadd("976", p1_8), o3)); sh1 = ir.ld_s(ir.iadd(ir.iadd("1104", p1_8), o3))
    raw1 = ir.fma(gv, sc1, sh1)
    ir.st_g("%ephi", ir.iadd(e1_r, o3_64, "i64"), ir.fmul(raw1, chiv))
    ir.st_g("%ephi", ir.iadd(e1_r, ir.iadd("8", o3_64, "i64"), "i64"), ir.fma(ir.fmul(dgv, sc1), chiv, ir.fmul(raw1, dchiv)))
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return _add_optsize(ir.finish()), bx, smem_bytes


def emit_tr_k6_tc_h16_5cta_h4_v15(fn_name: str = "tr_k6_tc_h16_5cta_h4") -> Tuple[str, int, int]:
    """Paired 5-CTA/SM Tensor Core `k6` (`61r, 0B spill, 384t, 19,328 B SMEM`) reading `<4 x half>` `%hec_h`."""
    ir_s, bx, sm = emit_tr_k6_tc_h16_5cta_v13(fn_name)
    i0 = ir_s.index("s2_goa:\n")
    i1 = ir_s.index("s2_za:\n", i0)
    seg = ir_s[i0:i1]
    m = re.search(
        r"  (%\S+) = sext i32 (%\S+) to i64\n"
        r"  (%\S+) = mul i64 \1, 192\n"
        r"  (%\S+) = zext i32 (%\S+) to i64\n"
        r"  (%\S+) = shl i64 \4, 3\n"
        r"  (%\S+) = add i64 \3, \6\n"
        r"  %\S+ = getelementptr half, ptr addrspace\(1\) %hec_h, i64 \7\n"
        r"  (%\S+) = load <8 x half>, ptr addrspace\(1\) %\S+, align 16\n"
        r"  (%\S+) = fpext <8 x half> \8 to <8 x float>\n"
        r"  (%\S+) = extractelement <8 x float> \9, i32 0\n"
        r"  (%\S+) = extractelement <8 x float> \9, i32 1\n"
        r"  (%\S+) = extractelement <8 x float> \9, i32 2\n"
        r"  (%\S+) = extractelement <8 x float> \9, i32 3\n"
        r"  (%\S+) = extractelement <8 x float> \9, i32 4\n"
        r"  (%\S+) = extractelement <8 x float> \9, i32 5\n",
        seg,
    )
    assert m, "ld_gh8 pattern not found in s2_goa"
    h2_v, ch2_v = m.group(2), m.group(5)
    sw2, dsw2, ca1, ca2, cb1, cb2 = m.group(10), m.group(11), m.group(12), m.group(13), m.group(14), m.group(15)
    repl = (
        f"  %h4_h64 = sext i32 {h2_v} to i64\n"
        f"  %h4_row = mul i64 %h4_h64, 96\n"
        f"  %h4_c64 = zext i32 {ch2_v} to i64\n"
        f"  %h4_c4  = shl i64 %h4_c64, 2\n"
        f"  %h4_idx = add i64 %h4_row, %h4_c4\n"
        f"  %h4_p   = getelementptr half, ptr addrspace(1) %hec_h, i64 %h4_idx\n"
        f"  %h4_vh  = load <4 x half>, ptr addrspace(1) %h4_p, align 8\n"
        f"  %h4_vf  = fpext <4 x half> %h4_vh to <4 x float>\n"
        f"  %h4_ra  = extractelement <4 x float> %h4_vf, i32 0\n"
        f"  %h4_rb  = extractelement <4 x float> %h4_vf, i32 1\n"
        f"  %h4_rda = extractelement <4 x float> %h4_vf, i32 2\n"
        f"  %h4_rdb = extractelement <4 x float> %h4_vf, i32 3\n"
        f"  %h4_nra = fneg float %h4_ra\n"
        f"  %h4_el  = fmul float %h4_nra, {f32_lit(1.4426950408889634)}\n"
        f"  %h4_ex  = tail call float @llvm.exp2.f32(float %h4_el)\n"
        f"  %h4_den = fadd float {f32_lit(1.0)}, %h4_ex\n"
        f"  %h4_sig = fdiv fast float {f32_lit(1.0)}, %h4_den\n"
        f"  %h4_oms = fsub float {f32_lit(1.0)}, %h4_sig\n"
        f"  {cb1}   = fmul float %h4_ra, %h4_sig\n"
        f"  %h4_dsa = tail call float @llvm.fma.f32(float {cb1}, float %h4_oms, float %h4_sig)\n"
        f"  %h4_s1s = fmul float %h4_sig, %h4_oms\n"
        f"  %h4_1m2 = fsub float %h4_oms, %h4_sig\n"
        f"  %h4_dd0 = tail call float @llvm.fma.f32(float %h4_ra, float %h4_1m2, float {f32_lit(2.0)})\n"
        f"  %h4_dds = fmul float %h4_s1s, %h4_dd0\n"
        f"  {ca1}   = fmul float %h4_dsa, %h4_rb\n"
        f"  {cb2}   = fmul float %h4_dsa, %h4_rda\n"
        f"  {sw2}   = fmul float {cb1}, %h4_rb\n"
        f"  %h4_sr  = fmul float {cb1}, %h4_rdb\n"
        f"  {dsw2}  = tail call float @llvm.fma.f32(float {ca1}, float %h4_rda, float %h4_sr)\n"
        f"  %h4_d1  = fmul float %h4_dds, %h4_rda\n"
        f"  %h4_d2  = fmul float %h4_dsa, %h4_rdb\n"
        f"  {ca2}   = tail call float @llvm.fma.f32(float %h4_d1, float %h4_rb, float %h4_d2)\n"
    )
    out = ir_s[:i0] + seg[:m.start()] + repl + seg[m.end():] + ir_s[i1:]
    if "declare float @llvm.exp2.f32(float)" not in out:
        out = out.replace(
            "declare float @llvm.fma.f32(float, float, float) #1\n",
            "declare float @llvm.fma.f32(float, float, float) #1\ndeclare float @llvm.exp2.f32(float) #1\n",
            1,
        )
    return out, bx, sm
