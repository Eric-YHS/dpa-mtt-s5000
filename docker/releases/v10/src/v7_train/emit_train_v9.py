#!/usr/bin/env python3
"""Stage-1 v9 Self-Contained MTGPU LLVM-IR Kernels (MTT S5000 `mp_31`, 100% 0B Spill, 50-step e <= 5.7e-6).

100% offline CPU-compiled with ZERO runtime/scratch dependencies:
  1. `emit_tr_m4_v9`: `m4_v7` + coalesced `18t x 128-bit st_g4` `%desc_dot` flush + 6-lane parallel `_b222_T`
     (`pb2_b2_par6`, cuts regs `71r -> 63r` / `76r -> 64r`, `0B` spill!) + 24-lane parallel `m=0,1,2` `pd1_w3`
     (`pd1_w3_par24` + `slim_w3p20`, 3x fewer dot4s & SMEM loads!).
  2. `emit_tr_m2k4m4_n1_v9` & `emit_tr_m2k4m4_coop_v9`: `n1_v8`/`coop_v8` + coalesced `18t x st_g4` `%desc` &
     `%desc_dot` + `fast_reloc` (drops 1 redundant `syncthreads` between `reloc` & `gb1`) + `pb2_b2_par6` +
     `pd1_w3_par24` (`90r/89r, 0B spill`, `A08 -1.24 us`!).
  3. `emit_tr_k6_1st_warp_v9`: 1-barrier 512t `k6` (`H=1`, `52r / 0B spill`), fusing Stage 1+2 into 1 warp via
     `shfl_xor(8)` + `shfl_idx` with ONLY 1 `syncthreads()` total (`A08 -0.53 us` for `Eh <= 150`!).
  4. `emit_tr_k57_v9`: 56-block 1024t `adam_only` fused `k7_smem_mv` (Stage-1 zero-cost SMEM preload of
     `adam_m/v[PF_W0, PF_W1]` into `50,688 B` SMEM, bit-exact `e = 0e+00`, eliminating Stage 2/3 DRAM stalls!)
     + `k5c_hoist_mv` (hoists `adam_m/v/theta` loads before SMEM reduction, `65r / 0B spill`!).
"""
from __future__ import annotations

import re
from typing import Tuple

from mtgpu_ir import MTGPU_DATALAYOUT, MtgpuIR, f32_lit
from emit_readout_mubin import INV_NEG_S5, INV_NEG_S5_S2, INV_S2, INV_S6, S3, _b222_T_ir
from emit_train_part1 import HEC_DG, HEC_DRBF, HEC_G, HEC_RBF, OFF_PF_W0, OFF_PF_W1
from emit_train_v5 import _extract_body_and_decls
from emit_train_v7 import _emit_k5c_sp_bst4, emit_tr_m4_v7
from emit_train_v8 import (
    _emit_k7_v8_k2,
    _emit_k7_v8_par,
    _patch_adam_only,
    emit_tr_m2k4m4_coop_v8,
    emit_tr_m2k4m4_n1_v8,
)


def _patch_coalesced_desc_st4(ir_txt: str, ptr_name: str, tag: str, pfx: str = "") -> str:
    """Replace scattered scalar stores to `%desc` / `%desc_dot` in `{pfx}pb1/{pfx}pb2` with ONE coalesced
    18-thread 128-bit `store <4 x float>` flush of `SMEM[0..71]` right after `{pfx}pb2_s` `syncthreads()`.
    """
    if pfx:
        tid = "%tid"
        seg_s = ir_txt.index(f"{pfx}entry:\n")
        seg_e = ir_txt.index("k4_entry:\n", seg_s) if pfx == "m2_" else len(ir_txt)
        head, seg, tail = ir_txt[:seg_s], ir_txt[seg_s:seg_e], ir_txt[seg_e:]
        a72 = re.search(r"  (%\S+) = mul (?:nuw )?(?:nsw )?i64 %\S+, 72", seg).group(1)
    else:
        head, seg, tail = "", ir_txt, ""
        tid = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", seg).group(1)
        atom = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)", seg).group(1)
        a64 = re.search(rf"  (%\S+) = sext i32 {re.escape(atom)} to i64", seg).group(1)
        a72 = re.search(rf"  (%\S+) = mul (?:nuw )?(?:nsw )?i64 {re.escape(a64)}, 72", seg).group(1)

    seg, n_st = re.subn(
        rf"  (%\S+) = getelementptr float, ptr addrspace\(1\) {re.escape(ptr_name)}, i64 %\S+\n"
        r"  store float (?:%\S+|0x[0-9A-Fa-f]+), ptr addrspace\(1\) \1, align 4\n",
        "",
        seg,
    )
    assert n_st >= 8, f"expected >=8 stores to {ptr_name} ({pfx}), got {n_st}"

    anchor = f"{pfx}pb2_s:\n  tail call void @llvm.musa.syncthreads.lm()\n"
    assert anchor in seg, f"anchor {anchor!r} not found"
    flush = (
        anchor
        + f"  %{tag}_ok = icmp ult i32 {tid}, 18\n"
        + f"  br i1 %{tag}_ok, label %{tag}_go, label %{tag}_dn\n{tag}_go:\n"
        + f"  %{tag}_o4 = shl nuw nsw i32 {tid}, 2\n"
        + f"  %{tag}_sp = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_o4\n"
        + f"  %{tag}_v4 = load <4 x float>, ptr addrspace(3) %{tag}_sp, align 16\n"
        + f"  %{tag}_o64 = zext i32 %{tag}_o4 to i64\n"
        + f"  %{tag}_gi = add nuw nsw i64 {a72}, %{tag}_o64\n"
        + f"  %{tag}_gp = getelementptr float, ptr addrspace(1) {ptr_name}, i64 %{tag}_gi\n"
        + f"  store <4 x float> %{tag}_v4, ptr addrspace(1) %{tag}_gp, align 16\n"
        + f"  br label %{tag}_dn\n{tag}_dn:\n"
    )
    seg = seg.replace(anchor, flush, 1)
    seg = seg.replace(f", %{pfx}pb2_s ]", f", %{tag}_dn ]")
    return head + seg + tail


def _patch_m4_pb2_b2_par6(ir_txt: str, pfx: str = "") -> str:
    """Split 2 sequential `_b222_T_ir` calls in `{pfx}pb2_b2` (`tid 0..3`) across 6 lanes (`tid 0..5`) + 1 `shfl_idx`."""
    pat = (
        rf"({pfx}pb2_w0:\n  %\S+ = icmp ult i32 (%\S+), 4\n"
        rf"  br i1 %\S+, label %{pfx}pb2_b2, label %{pfx}pb2_s\n{pfx}pb2_b2:\n)(.*?)  br label %{pfx}pb2_s\n"
    )
    m = re.search(pat, ir_txt, re.S)
    assert m, f"{pfx}pb2_b2 not found"
    tid = m.group(2)
    assert "%desc_dot" not in m.group(3), "apply _patch_m4_pb2_b2_par6 AFTER _patch_coalesced_desc_st4"
    sub = MtgpuIR("b2p6")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("b2p6", [], maxntidx=768)
    sub._id = 186000
    zero = f32_lit(0.0)
    sub.emit(f"  br i1 {sub.icmp('ult', tid, '6')}, label %{pfx}pb2_b2, label %{pfx}pb2_s\n{pfx}pb2_b2:")
    pv = [sub.ld_s_const(5804 + i) for i in range(5)]
    qv = [sub.ld_s_const(5809 + i) for i in range(5)]
    pd = [sub.ld_s_const(5884 + i) for i in range(5)]
    qd = [sub.ld_s_const(5889 + i) for i in range(5)]
    ic0 = sub.icmp("eq", tid, "0")
    ic1 = sub.icmp("eq", tid, "1")
    ic2 = sub.icmp("eq", tid, "2")
    ic3 = sub.icmp("eq", tid, "3")
    ic4 = sub.icmp("eq", tid, "4")
    ic5 = sub.icmp("eq", tid, "5")
    use_qd = sub.ior(sub.ior(ic2, ic3, "i1"), ic4, "i1")
    use_qb = sub.ior(ic3, ic5, "i1")
    use_pc = sub.ior(ic0, ic4, "i1")
    ta = [sub.sel(use_qd, qd[i], pd[i]) for i in range(5)]
    tb = [sub.sel(use_qb, qv[i], pv[i]) for i in range(5)]
    tc = [sub.sel(use_pc, pv[i], qv[i]) for i in range(5)]
    t_val = _b222_T_ir(sub, ta, tb, tc)
    src_l = sub.sel(sub.ior(ic1, ic2, "i1"), sub.iadd(tid, "3"), "0", "i32")
    t2_v = sub.shfl_idx_f32(t_val, src_l)
    sub.emit(f"  br i1 {sub.icmp('ult', tid, '4')}, label %{pfx}pb2_b2st, label %{pfx}pb2_s\n{pfx}pb2_b2st:")
    is_mid = sub.ior(ic1, ic2, "i1")
    raw_d = sub.fma(
        sub.sel(is_mid, f32_lit(S3), zero),
        t2_v,
        sub.fmul(sub.sel(is_mid, f32_lit(2.0 * S3), f32_lit(3.0)), t_val),
    )
    col = sub.iadd("48", tid)
    val = sub.fmul(raw_d, sub.ld_s(sub.iadd("5640", col)))
    sub.st_s(col, val)
    sub.emit(f"  br label %{pfx}pb2_s")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return ir_txt[:m.start()] + f"{pfx}pb2_w0:\n" + snip + ir_txt[m.end():]


def _patch_m4_pd1_w3_par24(ir_txt: str, pfx: str = "") -> str:
    """Replace `{pfx}pd1_w3` (16-lane 3x serial `m=0..2` loop + `w3p20`) with 24-lane parallel `m=0,1,2`
    + `shfl_idx` gather + `slim_w3p20` (1 single warp, 0 extra barriers, 3x fewer dot4s & SMEM loads)."""
    pat = rf"{pfx}pd1_w3:\n  %\S+ = sub i32 (%\S+), 96\n(.*?){pfx}w3p20_go:\n(.*?)  br label %{pfx}pd1_s\n"
    m = re.search(pat, ir_txt, re.S)
    assert m, f"{pfx}pd1_w3 .. {pfx}w3p20_go not found"
    tid = m.group(1)

    sub = MtgpuIR("p24")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("p24", [], maxntidx=768)
    sub._id = 192000
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)

    def ld_bds_c(is_d: bool, col: int) -> str:
        return sub.ld_s_const((96 if is_d else 0) + col)

    def ld_bds_dyn(is_d: bool, col_i: str) -> str:
        return sub.ld_s(sub.iadd("96", col_i) if is_d else col_i)

    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))

    def load_sym_row_c(c_v: str, is_d: bool, off0: int, diag_sc: str, off_sc: str, step: int = 1, dyn_off: str = "") -> list[str]:
        i0 = sub.icmp("eq", c_v, "0")
        i1 = sub.icmp("eq", c_v, "1")
        i2 = sub.icmp("eq", c_v, "2")
        row = []
        for col in range(4):
            ks_t = tri_cols[col]
            col_idx = sub.sel(
                i0, str(off0 + ks_t[0] * step),
                sub.sel(
                    i1, str(off0 + ks_t[1] * step),
                    sub.sel(i2, str(off0 + ks_t[2] * step), str(off0 + ks_t[3] * step), "i32"),
                    "i32",
                ),
                "i32",
            )
            if dyn_off:
                col_idx = sub.iadd(col_idx, dyn_off)
            sc = sub.sel(
                i0, diag_sc if col == 0 else off_sc,
                sub.sel(
                    i1, diag_sc if col == 1 else off_sc,
                    sub.sel(i2, diag_sc if col == 2 else off_sc, diag_sc if col == 3 else off_sc),
                ),
            )
            row.append(sub.fmul(sc, ld_bds_dyn(is_d, col_idx)))
        return row

    t3 = sub.isub(tid, "96")
    m_raw = sub.ilshr(t3, "3")
    m_s = sub.sel(sub.icmp("ult", t3, "24"), m_raw, "0", "i32")
    pi = sub.iand(t3, "7")
    b_p = sub.ilshr(pi, "2")
    c_p = sub.iand(pi, "3")
    Cm3 = load_sym_row_c(c_p, False, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, b_p)
    Cmd3 = load_sym_row_c(c_p, True, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, b_p)
    dqc = sub.fmul(f32_lit(2.0), ld_bds_dyn(False, sub.iadd("52", pi)))
    dqdc = sub.fmul(f32_lit(2.0), ld_bds_dyn(True, sub.iadd("52", pi)))
    m4 = sub.ishl(m_s, "2")
    a1_m = [sub.ld_s(sub.iadd(str(5792 + j), m4)) for j in range(4)]
    a1d_m = [sub.ld_s(sub.iadd(str(5872 + j), m4)) for j in range(4)]
    p3m = sub.iadd(sub.imul(pi, "3"), m_s)
    qm = sub.ld_s(sub.iadd("5848", p3m))
    qdm = sub.ld_s(sub.iadd("5930", p3m))
    cm = sub.dot4(Cm3, a1_m)
    cdm = sub.dot4(Cmd3, a1_m)
    cmd = sub.dot4(Cmd3, a1d_m)
    wm = sub.fmul(dqdc, qm)
    u_pri = sub.fma(dqdc, qdm, sub.fma(dqc, qm, sub.fma(f32_lit(0.5), cm, cmd)))
    u_du = sub.fma(f32_lit(0.5), cdm, wm)

    is_du = sub.icmp("uge", sub.iand(t3, "15"), "8")
    uvs, wvs = [], []
    for mv in range(3):
        ln_m = pi if mv == 0 else sub.ior(pi, str(mv * 8), "i32")
        up_m = sub.shfl_idx_f32(u_pri, ln_m)
        ud_m = sub.shfl_idx_f32(u_du, ln_m)
        wp_m = sub.shfl_idx_f32(wm, ln_m)
        uvs.append(sub.sel(is_du, ud_m, up_m))
        wvs.append(sub.sel(is_du, zero, wp_m))
    ax3 = sub.ld_s(sub.iadd("5792", c_p))
    ay3 = sub.ld_s(sub.iadd("5796", c_p))
    az3 = sub.ld_s(sub.iadd("5800", c_p))
    adx3 = sub.ld_s(sub.iadd("5872", c_p))
    ady3 = sub.ld_s(sub.iadd("5876", c_p))
    adz3 = sub.ld_s(sub.iadd("5880", c_p))
    s00 = sub.fma(wvs[0], adx3, sub.fmul(uvs[0], ax3))
    s11 = sub.fma(wvs[1], ady3, sub.fmul(uvs[1], ay3))
    s22 = sub.fma(wvs[2], adz3, sub.fmul(uvs[2], az3))
    s01 = sub.fma(wvs[0], ady3, sub.fma(wvs[1], adx3, sub.fma(uvs[0], ay3, sub.fmul(uvs[1], ax3))))
    s12 = sub.fma(wvs[1], adz3, sub.fma(wvs[2], ady3, sub.fma(uvs[1], az3, sub.fmul(uvs[2], ay3))))
    s02 = sub.fma(wvs[0], adz3, sub.fma(wvs[2], adx3, sub.fma(uvs[0], az3, sub.fmul(uvs[2], ax3))))
    S00 = sub.shfl_sum4(s00)
    S11 = sub.shfl_sum4(s11)
    S22 = sub.shfl_sum4(s22)
    S01 = sub.shfl_sum4(s01)
    S12 = sub.shfl_sum4(s12)
    S02 = sub.shfl_sum4(s02)

    t3_ok = sub.icmp("ult", t3, "20")
    t3_c = sub.sel(t3_ok, t3, "0", "i32")
    k4 = sub.ilshr(sub.imul(t3_c, "13"), "6")
    mi = sub.isub(t3_c, sub.imul(k4, "5"))
    src_l = sub.ishl(k4, "2")
    q00 = sub.shfl_idx_f32(S00, src_l)
    q11 = sub.shfl_idx_f32(S11, src_l)
    q22 = sub.shfl_idx_f32(S22, src_l)
    q01 = sub.shfl_idx_f32(S01, src_l)
    q12 = sub.shfl_idx_f32(S12, src_l)
    q02 = sub.shfl_idx_f32(S02, src_l)
    sub.emit(f"  br i1 {t3_ok}, label %{pfx}w3p20_go, label %{pfx}pd1_s\n{pfx}w3p20_go:")
    vp = sub.sel(
        sub.icmp("eq", mi, "0"), sub.fmul(f32_lit(INV_S2), q01),
        sub.sel(
            sub.icmp("eq", mi, "1"), sub.fmul(f32_lit(INV_S2), q12),
            sub.sel(
                sub.icmp("eq", mi, "2"), sub.fmul(f32_lit(INV_S6), sub.fsub(sub.fmul(f32_lit(2.0), q22), sub.fadd(q00, q11))),
                sub.sel(sub.icmp("eq", mi, "3"), sub.fmul(f32_lit(INV_S2), q02), sub.fmul(f32_lit(INV_S2), sub.fsub(q00, q11))),
            ),
        ),
    )
    ppm = sub.ld_s(sub.iadd("6656", mi))
    pqm = sub.ld_s(sub.iadd("6661", mi))
    qqm = sub.ld_s(sub.iadd("6666", mi))
    pdpm = sub.ld_s(sub.iadd("6671", mi))
    pdqm = sub.ld_s(sub.iadd("6676", mi))
    pqdm = sub.ld_s(sub.iadd("6681", mi))
    qqdm = sub.ld_s(sub.iadd("6686", mi))
    db0 = ld_bds_c(False, 48)
    db1 = sub.fmul(s3l, ld_bds_c(False, 49))
    db2 = sub.fmul(s3l, ld_bds_c(False, 50))
    db3 = ld_bds_c(False, 51)
    db0d = ld_bds_c(True, 48)
    db1d = sub.fmul(s3l, ld_bds_c(True, 49))
    db2d = sub.fmul(s3l, ld_bds_c(True, 50))
    db3d = ld_bds_c(True, 51)
    is_du_k = sub.icmp("uge", k4, "2")
    is_q_k = sub.icmp("eq", sub.iand(k4, "1"), "1")
    d0 = sub.sel(is_du_k, db0d, db0)
    d1 = sub.sel(is_du_k, db1d, db1)
    d2 = sub.sel(is_du_k, db2d, db2)
    d3 = sub.sel(is_du_k, db3d, db3)
    c_pp = sub.sel(is_q_k, d1, sub.fmul(f32_lit(3.0), d0))
    c_pq = sub.fmul(f32_lit(2.0), sub.sel(is_q_k, d2, d1))
    c_qq = sub.sel(is_q_k, sub.fmul(f32_lit(3.0), d3), d2)
    base_v = sub.fma(c_qq, qqm, sub.fma(c_pq, pqm, sub.fma(c_pp, ppm, vp)))
    pdq_s = sub.fadd(pdqm, pqdm)
    ce_pp = sub.sel(is_q_k, sub.fmul(f32_lit(2.0), db1d), sub.fmul(f32_lit(6.0), db0d))
    ce_pq = sub.fmul(f32_lit(2.0), sub.sel(is_q_k, db2d, db1d))
    ce_qq = sub.sel(is_q_k, sub.fmul(f32_lit(6.0), db3d), sub.fmul(f32_lit(2.0), db2d))
    ex_v = sub.fma(ce_qq, qqdm, sub.fma(ce_pq, pdq_s, sub.fmul(ce_pp, pdpm)))
    res_bp = sub.sel(is_du_k, base_v, sub.fadd(base_v, ex_v))
    sub.st_s(sub.iadd("480", t3_c), res_bp)
    sub.emit(f"  br label %{pfx}pd1_s")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return ir_txt[:m.start()] + f"{pfx}pd1_w3:\n" + snip + ir_txt[m.end():]


def _patch_coop_fast_reloc(ir_txt: str) -> str:
    """Remove redundant `syncthreads` between `reloc` store and `gb1` L2 spin (`r_dn` -> `%gb1_gt1`)."""
    old = "r_dn:\n  tail call void @llvm.musa.syncthreads.lm()\n  %gb1_gt1"
    assert old in ir_txt, "r_dn -> gb1 sync not found"
    return ir_txt.replace(old, "r_dn:\n  %gb1_gt1", 1)


def emit_tr_m4_v9(fn_name: str = "tr_m4_v9_s1", n_ro_str: int = 1) -> Tuple[str, int, int]:
    """`m4_v7` + `st4_dd` + `pb2_b2_par6` + `pd1_w3_par24` (`63r/64r, 0B spill`)."""
    ir_txt, bx, sm = emit_tr_m4_v7(fn_name, n_ro_str)
    ir_txt = _patch_coalesced_desc_st4(ir_txt, "%desc_dot", "fl_dd", "")
    ir_txt = _patch_m4_pb2_b2_par6(ir_txt, "")
    ir_txt = _patch_m4_pd1_w3_par24(ir_txt, "")
    return ir_txt, bx, sm


def emit_tr_m2k4m4_n1_v9(fn_name: str = "tr_m2k4m4_n1_v9") -> Tuple[str, int, int]:
    """`n1_v8` + coalesced `st4` `%desc` & `%desc_dot` + `pb2_b2_par6` + `pd1_w3_par24` (`90r, 0B spill`)."""
    ir_txt, bx, sm = emit_tr_m2k4m4_n1_v8(fn_name)
    ir_txt = _patch_coalesced_desc_st4(ir_txt, "%desc", "fl_d2", "m2_")
    ir_txt = _patch_coalesced_desc_st4(ir_txt, "%desc_dot", "fl_d4", "m4_")
    ir_txt = _patch_m4_pb2_b2_par6(ir_txt, "m4_")
    ir_txt = _patch_m4_pd1_w3_par24(ir_txt, "m4_")
    return ir_txt, bx, sm


def emit_tr_m2k4m4_coop_v9(fn_name: str = "tr_m2k4m4_coop_v9") -> Tuple[str, int, int]:
    """`coop_v8` + coalesced `st4` `%desc` & `%desc_dot` + `fast_reloc` + `pb2_b2_par6` + `pd1_w3_par24` (`89r, 0B spill`)."""
    ir_txt, bx, sm = emit_tr_m2k4m4_coop_v8(fn_name)
    ir_txt = _patch_coalesced_desc_st4(ir_txt, "%desc", "fl_d2", "m2_")
    ir_txt = _patch_coalesced_desc_st4(ir_txt, "%desc_dot", "fl_d4", "m4_")
    ir_txt = _patch_coop_fast_reloc(ir_txt)
    ir_txt = _patch_m4_pb2_b2_par6(ir_txt, "m4_")
    ir_txt = _patch_m4_pd1_w3_par24(ir_txt, "m4_")
    return ir_txt, bx, sm


def emit_tr_k6_1st_warp_v9(fn_name: str = "tr_k6_1st_warp_1", H: int = 1, bx: int = 512, unroll_h: int = 1) -> Tuple[str, int, int]:
    """1-barrier 512t `k6` (`52r, 0B spill`) for small `Eh <= 150` (`A08`): Stage 1+2 fused in 1 warp per half-edge."""
    assert bx == 512 and H in (1, 2, 4, 8) and H * 32 <= 256 and H % unroll_h == 0
    s12_t = H * 32
    smem_bytes = (1120 + H * 228) * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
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
        "ptr addrspace(1) %rad_acc",
        "i32 %N", "i32 %E_half", "i32 %P", "i32 %n_stripes",
    ], maxntidx=bx)

    tid = ir.tid_x()
    bid = ir.ctaid_x()
    zero = f32_lit(0.0)
    Eh64 = ir.sext64("%E_half")
    bH = ir.imul(bid, str(H))
    st_mask = ir.isub("%n_stripes", "1")
    st_off = ir.imul(ir.zext64(ir.iand(bid, st_mask)), "1232", "i64")

    def st_s_i32(i: str, v: str) -> None:
        p = ir.tmp("si32p")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  store i32 {v}, ptr addrspace(3) {p}, align 4")

    def ld_s_i32(i: str) -> str:
        p = ir.tmp("li32p")
        v = ir.tmp("li32v")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4")
        return v

    def _st_s4(base_i: str, v4: list[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = ir.tmp("sp4")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def ld_gh8(idx64: str) -> list[str]:
        p = ir.tmp("hp8")
        vh = ir.tmp("v8h")
        vf = ir.tmp("v8f")
        ir.emit(
            f"  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}\n"
            f"  {vh} = load <8 x half>, ptr addrspace(1) {p}, align 16\n"
            f"  {vf} = fpext <8 x half> {vh} to <8 x float>"
        )
        out = []
        for k in range(6):
            e = ir.tmp("h8e")
            ir.emit(f"  {e} = extractelement <8 x float> {vf}, i32 {k}")
            out.append(e)
        return out

    def atomic_fadd_rad(idx64: str, val: str) -> None:
        p = ir.tmp("rp")
        old = ir.tmp("ro")
        ir.emit(
            f"  {p} = getelementptr float, ptr addrspace(1) %rad_acc, i64 {ir.iadd(st_off, idx64, 'i64')}\n"
            f"  {old} = atomicrmw fadd ptr addrspace(1) {p}, float {val} monotonic, align 4"
        )

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(s12_t))}, label %w12_ent, label %ld_chk\nw12_ent:")
    hl = ir.ilshr(tid, "5")
    lane = ir.iand(tid, "31")
    hb = ir.iadd("1120", ir.imul(hl, "228"))
    h = ir.iadd(bH, hl)
    ir.emit(f"  br i1 {ir.icmp('slt', h, '%E_half')}, label %w12_val, label %w12_z\nw12_val:")
    h64 = ir.sext64(h)
    hec_row = ir.imul(h64, "48", "i64")
    hech_row = ir.imul(h64, "192", "i64")
    is_l16 = ir.icmp("ult", lane, "16")
    ir.emit(f"  br i1 {is_l16}, label %s1_act, label %s1_mrg\ns1_act:")
    is_s1 = ir.icmp("uge", lane, "8")
    o = ir.iand(lane, "7")
    o64 = ir.zext64(o)
    ir.st_s(ir.iadd(hb, ir.iadd("16", lane)), ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_RBF), ir.zext64(lane), "i64"), "i64")))
    ir.st_s(ir.iadd(hb, ir.iadd("32", lane)), ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DRBF), ir.zext64(lane), "i64"), "i64")))
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %s1_r, label %s1_rc\ns1_r:")
    ir.st_s(ir.iadd(hb, "194"), ir.ld_g("%he_r", h64))
    ir.emit("  br label %s1_rc\ns1_rc:")
    e1_i = ir.ld_g("%he_e1", h64, "i32", 4)
    ir.emit(f"  br i1 {ir.iand(is_s1, ir.icmp('slt', e1_i, '0'), 'i1')}, label %s1_sz, label %s1_go\ns1_go:")
    s0_64 = ir.sext64(ir.ld_g("%he_src", h64, "i32", 4))
    d0_64 = ir.sext64(ir.ld_g("%he_dst", h64, "i32", 4))
    s3_0 = ir.imul(s0_64, "3", "i64")
    d3_0 = ir.imul(d0_64, "3", "i64")
    dvx = ir.fsub(ir.ld_g("%v", s3_0), ir.ld_g("%v", d3_0))
    dvy = ir.fsub(ir.ld_g("%v", ir.iadd(s3_0, "1", "i64")), ir.ld_g("%v", ir.iadd(d3_0, "1", "i64")))
    dvz = ir.fsub(ir.ld_g("%v", ir.iadd(s3_0, "2", "i64")), ir.ld_g("%v", ir.iadd(d3_0, "2", "i64")))
    inv_r = ir.ld_g("%he_inv_r", h64)
    ux0 = ir.ld_g("%he_u", h64)
    uy0 = ir.ld_g("%he_u", ir.iadd(Eh64, h64, "i64"))
    uz0 = ir.ld_g("%he_u", ir.iadd(ir.imul("2", Eh64, "i64"), h64, "i64"))
    r_dot = ir.dot3(ux0, uy0, uz0, dvx, dvy, dvz)
    chi = ir.ld_g("%he_chi", h64)
    chi_dot = ir.fmul(ir.ld_g("%he_dchi", h64), r_dot)
    du40 = ir.imul(ir.sel(is_s1, s0_64, d0_64, "i64"), "40", "i64")
    bphi0 = ir.ld_g("%bm", ir.iadd(du40, o64, "i64"))
    bphid0 = ir.ld_g("%bmd", ir.iadd(du40, o64, "i64"))
    ir.emit(f"  br i1 {ir.icmp('ult', o, '4')}, label %s1_ang, label %s1_m\ns1_ang:")
    udx0 = ir.fmul(ir.fma(ir.fneg(r_dot), ux0, dvx), inv_r)
    udy0 = ir.fmul(ir.fma(ir.fneg(r_dot), uy0, dvy), inv_r)
    udz0 = ir.fmul(ir.fma(ir.fneg(r_dot), uz0, dvz), inv_r)
    sgn = ir.sel(is_s1, f32_lit(-1.0), f32_lit(1.0))
    Ae, Be = zero, zero

    def _acc_ang(ch_base: int, bv: str, bdv: str, cur_a: str, cur_b: str) -> Tuple[str, str]:
        ci_off = ir.iadd(du40, ir.zext64(ir.iadd(str(ch_base), o)), "i64")
        bmv = ir.ld_g("%bm", ci_off)
        bmdv = ir.ld_g("%bmd", ci_off)
        return ir.fma(bmdv, bdv, ir.fma(bmv, bv, cur_a)), ir.fma(bmdv, bv, cur_b)

    Ae, Be = _acc_ang(8, ir.fmul(sgn, ux0), ir.fmul(sgn, udx0), Ae, Be)
    Ae, Be = _acc_ang(12, ir.fmul(sgn, uy0), ir.fmul(sgn, udy0), Ae, Be)
    Ae, Be = _acc_ang(16, ir.fmul(sgn, uz0), ir.fmul(sgn, udz0), Ae, Be)
    s3l = f32_lit(S3)
    Ae, Be = _acc_ang(20, ir.ld_g("%he_b2", h64), ir.fmul(s3l, ir.fma(udx0, uy0, ir.fmul(ux0, udy0))), Ae, Be)
    Ae, Be = _acc_ang(24, ir.ld_g("%he_b2", ir.iadd(Eh64, h64, "i64")), ir.fmul(s3l, ir.fma(udy0, uz0, ir.fmul(uy0, udz0))), Ae, Be)
    un2_d = ir.fmul(f32_lit(2.0), ir.dot3(ux0, uy0, uz0, udx0, udy0, udz0))
    Ae, Be = _acc_ang(28, ir.ld_g("%he_b2", ir.iadd(ir.imul("2", Eh64, "i64"), h64, "i64")), ir.fmul(f32_lit(0.5), ir.fma(f32_lit(6.0), ir.fmul(uz0, udz0), ir.fneg(un2_d))), Ae, Be)
    Ae, Be = _acc_ang(32, ir.ld_g("%he_b2", ir.iadd(ir.imul("3", Eh64, "i64"), h64, "i64")), ir.fmul(s3l, ir.fma(udx0, uz0, ir.fmul(ux0, udz0))), Ae, Be)
    Ae, Be = _acc_ang(36, ir.ld_g("%he_b2", ir.iadd(ir.imul("4", Eh64, "i64"), h64, "i64")), ir.fmul(s3l, ir.fsub(ir.fmul(ux0, udx0), ir.fmul(uy0, udy0))), Ae, Be)
    bphi_a = ir.fma(chi_dot, Be, ir.fma(chi, Ae, bphi0))
    bphid_a = ir.fma(chi, Be, bphid0)
    ir.emit("  br label %s1_m\ns1_m:")
    bphi = ir.tmp("bp")
    bphid = ir.tmp("bpd")
    ir.emit(f"  {bphi} = phi float [ {bphi0}, %s1_go ], [ {bphi_a}, %s1_ang ]\n  {bphid} = phi float [ {bphid0}, %s1_go ], [ {bphid_a}, %s1_ang ]")
    cpr = ir.fma(bphid, chi_dot, ir.fmul(bphi, chi))
    cdu = ir.fmul(bphid, ir.fmul(chi, r_dot))
    p_use = ir.sel(is_s1, ir.ld_g("%he_p1", h64, "i32", 4), ir.ld_g("%he_p0", h64, "i32", 4), "i32")
    sc = ir.ld_g("%pf", ir.zext64(ir.iadd(ir.ishl(p_use, "3"), o)))
    bg_g = ir.fmul(cpr, sc)
    bdg_g = ir.fmul(cdu, sc)
    gv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_G), o64, "i64"), "i64"))
    dgv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DG), o64, "i64"), "i64"))
    pf_off = ir.iadd(hb, ir.iadd(ir.sel(is_s1, "212", "196", "i32"), o))
    ir.st_s(pf_off, ir.fma(cpr, gv, ir.fmul(cdu, dgv)))
    ir.st_s(ir.iadd(pf_off, "8"), cpr)
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_stp, label %s1_mrg\ns1_stp:")
    st_s_i32(ir.iadd(hb, ir.sel(is_s1, "193", "192", "i32")), p_use)
    ir.emit("  br label %s1_mrg\ns1_sz:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_szp, label %s1_mrg\ns1_szp:")
    st_s_i32(ir.iadd(hb, "193"), "-1")
    ir.emit("  br label %s1_mrg\ns1_mrg:")
    bg_v = ir.tmp("bgv")
    bdg_v = ir.tmp("bdgv")
    ir.emit(f"  {bg_v} = phi float [ {zero}, %w12_val ], [ {bg_g}, %s1_m ], [ {bg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ]")
    ir.emit(f"  {bdg_v} = phi float [ {zero}, %w12_val ], [ {bdg_g}, %s1_m ], [ {bdg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ]")
    bg_s = ir.fadd(bg_v, ir.shfl_xor_f32(bg_v, 8))
    bdg_s = ir.fadd(bdg_v, ir.shfl_xor_f32(bdg_v, 8))
    bg_arr = [ir.shfl_idx_f32(bg_s, str(oi)) for oi in range(8)]
    bdg_arr = [ir.shfl_idx_f32(bdg_s, str(oi)) for oi in range(8)]
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %st_bg, label %s2_go_chk\nst_bg:")
    ir.st_s(ir.iadd(hb, lane), bg_s)
    ir.st_s(ir.iadd(hb, ir.iadd("8", lane)), bdg_s)
    ir.emit("  br label %s2_go_chk\ns2_go_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '24')}, label %s2_go, label %s_sync\ns2_go:")
    ch2_64 = ir.zext64(lane)
    w1_off = ir.iadd("784", ir.ishl(ch2_64, "3", "i64"), "i64")
    w1_8 = ir.ld_g4("%theta", w1_off) + ir.ld_g4("%theta", ir.iadd(w1_off, "4", "i64"))
    bsw, bdsw = zero, zero
    for oi in range(8):
        bsw = ir.fma(bg_arr[oi], w1_8[oi], bsw)
        bdsw = ir.fma(bdg_arr[oi], w1_8[oi], bdsw)
    sw2, dsw2, ca1, ca2, cb1, cb2 = ld_gh8(ir.iadd(hech_row, ir.ishl(ch2_64, "3", "i64"), "i64"))
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "144")), sw2)
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "168")), dsw2)
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "48")), ir.fma(bdsw, ca2, ir.fmul(bsw, ca1)))
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "96")), ir.fmul(bdsw, ca1))
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "72")), ir.fma(bdsw, cb2, ir.fmul(bsw, cb1)))
    ir.st_s(ir.iadd(hb, ir.iadd(lane, "120")), ir.fmul(bdsw, cb1))
    ir.emit("  br label %s_sync")

    ir.emit("w12_z:")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '24')}, label %w12_z24, label %s_sync\nw12_z24:")
    for off_z in ("48", "72", "96", "120", "144", "168"):
        ir.st_s(ir.iadd(hb, ir.iadd(lane, off_z)), zero)
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '16')}, label %w12_z16, label %s_sync\nw12_z16:")
    ir.st_s(ir.iadd(hb, lane), zero)
    ir.st_s(ir.iadd(hb, ir.iadd("16", lane)), zero)
    ir.st_s(ir.iadd(hb, ir.iadd("32", lane)), zero)
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %w12_z0, label %s_sync\nw12_z0:")
    ir.st_s(ir.iadd(hb, "194"), zero)
    st_s_i32(ir.iadd(hb, "192"), "-1")
    st_s_i32(ir.iadd(hb, "193"), "-1")
    ir.emit("  br label %s_sync")

    ir.emit("ld_chk:")
    ir.emit(f"  br i1 {ir.icmp('uge', tid, '256')}, label %ld_go, label %s_sync\nld_go:")
    lt = ir.isub(tid, "256")
    ir.emit(f"  br i1 {ir.icmp('ult', lt, '244')}, label %ld_th, label %s_sync\nld_th:")
    t4 = ir.ishl(lt, "2")
    v4 = ir.ld_g4("%theta", ir.zext64(t4))
    _st_s4(t4, v4)
    ir.emit(f"  br i1 {ir.icmp('ult', lt, '4')}, label %ld_invf, label %s_sync\nld_invf:")
    inv4 = [ir.frcp(ir.sel(ir.fcmp("oeq", v4[k], zero), f32_lit(1.0), v4[k])) for k in range(4)]
    _st_s4(ir.iadd("1104", t4), inv4)
    ir.emit("  br label %s_sync\ns_sync:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %w0_ent, label %s3_hi\nw0_ent:")
    w0_r = ir.ilshr(tid, "4")
    w0_c = ir.iand(tid, "15")
    fv_k = ir.ld_s(w0_r)
    inv_fv_k = ir.ld_s(ir.iadd(w0_r, "1104"))
    w0_row = ir.iadd("16", ir.iadd(ir.imul(w0_r, "48"), w0_c))
    w0_s0 = ir.ld_s(w0_row)
    w0_s1 = ir.ld_s(ir.iadd(w0_row, "16"))
    w0_s2 = ir.ld_s(ir.iadd(w0_row, "32"))
    ir.emit("  br label %w0_lp\nw0_lp:")
    wh = ir.tmp("wh")
    whn = ir.tmp("whn")
    w0p = [ir.tmp(f"w0p{j}") for j in range(3)]
    w0n = [ir.tmp(f"w0n{j}") for j in range(3)]
    dfp = ir.tmp("dfp")
    dfn = ir.tmp("dfn")
    ir.emit(f"  {wh} = phi i32 [ 0, %w0_ent ], [ {whn}, %w0_b ]")
    for j in range(3):
        ir.emit(f"  {w0p[j]} = phi float [ {zero}, %w0_ent ], [ {w0n[j]}, %w0_b ]")
    ir.emit(f"  {dfp} = phi float [ {zero}, %w0_ent ], [ {dfn}, %w0_b ]")
    ir.emit(f"  br i1 {ir.icmp('ult', wh, str(H))}, label %w0_b, label %w0_e\nw0_b:")
    w0c = list(w0p)
    dfc = dfp
    hbu_w0 = ir.iadd("1120", ir.imul(wh, "228"))
    for u in range(unroll_h):
        hbu = hbu_w0 if u == 0 else ir.iadd(hbu_w0, str(u * 228))
        rb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("16", w0_r)))
        drb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("32", w0_r)))
        rv_h = ir.ld_s(ir.iadd(hbu, "194"))
        v_b = ir.iadd(hbu, ir.iadd("48", w0_c))
        vd_b = ir.iadd(hbu, ir.iadd("96", w0_c))
        vs = [ir.ld_s(v_b), ir.ld_s(ir.iadd(v_b, "16")), ir.ld_s(ir.iadd(v_b, "32"))]
        vds = [ir.ld_s(vd_b), ir.ld_s(ir.iadd(vd_b, "16")), ir.ld_s(ir.iadd(vd_b, "32"))]
        for j in range(3):
            w0c[j] = ir.fma(drb_h, vds[j], ir.fma(rb_h, vs[j], w0c[j]))
        sv = ir.dot3(w0_s0, w0_s1, w0_s2, vs[0], vs[1], vs[2])
        svd = ir.dot3(w0_s0, w0_s1, w0_s2, vds[0], vds[1], vds[2])
        alpha = ir.fmul(ir.fma(rv_h, drb_h, rb_h), inv_fv_k)
        beta = ir.fmul(fv_k, ir.fmul(rv_h, rb_h))
        dfc = ir.fma(ir.fneg(beta), svd, ir.fma(alpha, sv, dfc))
    for j in range(3):
        ir.emit(f"  {w0n[j]} = fadd float {w0c[j]}, {zero}")
    ir.emit(f"  {dfn} = fadd float {dfc}, {zero}\n  {whn} = add nuw nsw i32 {wh}, {unroll_h}\n  br label %w0_lp\nw0_e:")
    w0_goff = ir.iadd("16", ir.iadd(ir.imul(ir.zext64(w0_r), "48", "i64"), ir.zext64(w0_c), "i64"), "i64")
    for j in range(3):
        atomic_fadd_rad(w0_goff if j == 0 else ir.iadd(w0_goff, str(j * 16), "i64"), w0p[j])
    dfs = ir.fadd(dfp, ir.shfl_xor_f32(dfp, 1))
    dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 2))
    dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 4))
    dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 8))
    ir.emit(f"  br i1 {ir.icmp('eq', w0_c, '0')}, label %df_st, label %done\ndf_st:")
    atomic_fadd_rad(ir.zext64(w0_r), dfs)
    ir.emit("  br label %done")

    ir.emit("s3_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '448')}, label %w1_ent, label %pf3_ent\nw1_ent:")
    t_w1 = ir.isub(tid, "256")
    r1 = ir.ilshr(t_w1, "3")
    o1 = ir.iand(t_w1, "7")
    ir.emit("  br label %w1_lp\nw1_lp:")
    wh1 = ir.tmp("wh1")
    wh1n = ir.tmp("wh1n")
    w1p = ir.tmp("w1p")
    w1n = ir.tmp("w1n")
    ir.emit(f"  {wh1} = phi i32 [ 0, %w1_ent ], [ {wh1n}, %w1_b ]\n  {w1p} = phi float [ {zero}, %w1_ent ], [ {w1n}, %w1_b ]")
    ir.emit(f"  br i1 {ir.icmp('ult', wh1, str(H))}, label %w1_b, label %w1_e\nw1_b:")
    w1c = w1p
    hbu_w1 = ir.iadd("1120", ir.imul(wh1, "228"))
    for u in range(unroll_h):
        hbu1 = hbu_w1 if u == 0 else ir.iadd(hbu_w1, str(u * 228))
        w1c = ir.fma(
            ir.ld_s(ir.iadd(hbu1, ir.iadd("168", r1))), ir.ld_s(ir.iadd(hbu1, ir.iadd("8", o1))),
            ir.fma(ir.ld_s(ir.iadd(hbu1, ir.iadd("144", r1))), ir.ld_s(ir.iadd(hbu1, o1)), w1c),
        )
    ir.emit(f"  {w1n} = fadd float {w1c}, {zero}\n  {wh1n} = add nuw nsw i32 {wh1}, {unroll_h}\n  br label %w1_lp\nw1_e:")
    atomic_fadd_rad(ir.iadd("784", ir.zext64(t_w1), "i64"), w1p)
    ir.emit("  br label %done")

    ir.emit("pf3_ent:")
    t_pf = ir.isub(tid, "448")
    p16 = ir.ishl("%P", "4")
    p8 = ir.ishl("%P", "3")
    ir.emit("  br label %pf3_olp\npf3_olp:")
    idx_p = ir.tmp("idxp")
    idx_pn = ir.tmp("idxpn")
    ir.emit(f"  {idx_p} = phi i32 [ {t_pf}, %pf3_ent ], [ {idx_pn}, %pf3_nx ]")
    ir.emit(f"  br i1 {ir.icmp('slt', idx_p, p16)}, label %pf3_go, label %done\npf3_go:")
    is_sh = ir.icmp("sge", idx_p, p8)
    rem = ir.sel(is_sh, ir.isub(idx_p, p8), idx_p, "i32")
    p_t = ir.ilshr(rem, "3")
    o_t = ir.iand(rem, "7")
    off_p0 = ir.iadd(ir.sel(is_sh, "204", "196", "i32"), o_t)
    off_p1 = ir.iadd(ir.sel(is_sh, "220", "212", "i32"), o_t)
    ir.emit("  br label %pf3_lp\npf3_lp:")
    ph = ir.tmp("ph")
    phn = ir.tmp("phn")
    pfp = ir.tmp("pfp")
    pfn = ir.tmp("pfn")
    ir.emit(f"  {ph} = phi i32 [ 0, %pf3_go ], [ {phn}, %pf3_b ]\n  {pfp} = phi float [ {zero}, %pf3_go ], [ {pfn}, %pf3_b ]")
    ir.emit(f"  br i1 {ir.icmp('ult', ph, str(H))}, label %pf3_b, label %pf3_e\npf3_b:")
    acc_p = pfp
    hbu_p = ir.iadd("1120", ir.imul(ph, "228"))
    for u in range(unroll_h):
        hbp = hbu_p if u == 0 else ir.iadd(hbu_p, str(u * 228))
        m0 = ir.icmp("eq", ld_s_i32(ir.iadd(hbp, "192")), p_t)
        m1 = ir.icmp("eq", ld_s_i32(ir.iadd(hbp, "193")), p_t)
        acc_p = ir.fadd(acc_p, ir.fadd(ir.sel(m0, ir.ld_s(ir.iadd(hbp, off_p0)), zero), ir.sel(m1, ir.ld_s(ir.iadd(hbp, off_p1)), zero)))
    ir.emit(f"  {pfn} = fadd float {acc_p}, {zero}\n  {phn} = add nuw nsw i32 {ph}, {unroll_h}\n  br label %pf3_lp\npf3_e:")
    ir.emit(f"  br i1 {ir.fcmp('one', pfp, zero)}, label %pf3_st, label %pf3_nx\npf3_st:")
    atomic_fadd_rad(ir.iadd("976", ir.zext64(ir.iadd(ir.sel(is_sh, "128", "0", "i32"), rem)), "i64"), pfp)
    ir.emit("  br label %pf3_nx\npf3_nx:")
    ir.emit(f"  {idx_pn} = add nuw nsw i32 {idx_p}, 64\n  br label %pf3_olp\ndone:")
    ir.end_kernel()
    return ir.finish(), bx, smem_bytes


def _patch_k7_smem_mv(ir_txt: str, is_k2: bool) -> Tuple[str, int]:
    """Stage-1 zero-cost SMEM preload of `adam_m/v[PF_W0, PF_W1]` into SMEM[8064..12671] (50,688 B, bit-exact)."""
    out = ir_txt

    def _copy_g4_s4(sub: MtgpuIR, ptr: str, off_const: int, o4: str, s_base: int) -> None:
        idx = sub.iadd(str(off_const), sub.zext64(o4), "i64")
        gp = sub.tmp("gp4")
        gv = sub.tmp("gv4")
        sp = sub.tmp("sp4")
        sub.emit(f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx}")
        sub.emit(f"  {gv} = load <4 x float>, ptr addrspace(1) {gp}, align 16")
        sub.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {sub.iadd(str(s_base), o4)}")
        sub.emit(f"  store <4 x float> {gv}, ptr addrspace(3) {sp}, align 16")

    m0 = re.search(r"(ld_w0:\n  (%\S+) = shl i32 %\S+, 2\n)(.*?)(  br label %s1_sync\nld_h1:)", out, re.S)
    assert m0, "ld_w0 not found"
    sub0 = MtgpuIR("mv0")
    sub0.begin_kernel("mv0", [], maxntidx=1024)
    sub0._id = 188000
    _copy_g4_s4(sub0, "%adam_m", OFF_PF_W0, m0.group(2), 8064)
    _copy_g4_s4(sub0, "%adam_v", OFF_PF_W0, m0.group(2), 9600)
    sub0.end_kernel()
    out = out[:m0.start(4)] + sub0.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + out[m0.start(4):]

    m1 = re.search(r"(ld_w1:\n  %\S+ = sub i32 %\S+, 384\n  (%\S+) = shl i32 %\S+, 2\n)(.*?)(  br label %s1_sync\nld_h2:)", out, re.S)
    assert m1, "ld_w1 not found"
    sub1 = MtgpuIR("mv1")
    sub1.begin_kernel("mv1", [], maxntidx=1024)
    sub1._id = 188500
    _copy_g4_s4(sub1, "%adam_m", OFF_PF_W1, m1.group(2), 11136)
    _copy_g4_s4(sub1, "%adam_v", OFF_PF_W1, m1.group(2), 11904)
    sub1.end_kernel()
    out = out[:m1.start(4)] + sub1.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + out[m1.start(4):]

    mw1 = re.search(r"w1_st:\n(.*?)bh_sync:\n", out, re.S)
    assert mw1, "w1_st not found"
    seg1 = mw1.group(1)
    if is_k2:
        w1_t = re.search(r"add i32 4960, (%\S+)", seg1).group(1)
        seg1, n1m = re.subn(
            r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %adam_m, i64 %\S+\n  (%\S+) = load float, ptr addrspace\(1\) \1, align 4",
            f"  %sm_w1mi = add nuw nsw i32 11136, {w1_t}\n  %sm_w1mp = getelementptr float, ptr addrspace(3) @global_smem, i32 %sm_w1mi\n  \\2 = load float, ptr addrspace(3) %sm_w1mp, align 4",
            seg1, count=1,
        )
        seg1, n1v = re.subn(
            r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %adam_v, i64 %\S+\n  (%\S+) = load float, ptr addrspace\(1\) \1, align 4",
            f"  %sm_w1vi = add nuw nsw i32 11904, {w1_t}\n  %sm_w1vp = getelementptr float, ptr addrspace(3) @global_smem, i32 %sm_w1vi\n  \\2 = load float, ptr addrspace(3) %sm_w1vp, align 4",
            seg1, count=1,
        )
    else:
        w1_o2 = re.search(r"add i32 4960, (%\S+)", seg1).group(1)
        seg1, n1m = re.subn(
            r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %adam_m, i64 %\S+\n  (%\S+) = load <2 x float>, ptr addrspace\(1\) \1, align 8",
            f"  %sm_w1mi = add nuw nsw i32 11136, {w1_o2}\n  %sm_w1mp = getelementptr float, ptr addrspace(3) @global_smem, i32 %sm_w1mi\n  \\2 = load <2 x float>, ptr addrspace(3) %sm_w1mp, align 8",
            seg1, count=1,
        )
        seg1, n1v = re.subn(
            r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %adam_v, i64 %\S+\n  (%\S+) = load <2 x float>, ptr addrspace\(1\) \1, align 8",
            f"  %sm_w1vi = add nuw nsw i32 11904, {w1_o2}\n  %sm_w1vp = getelementptr float, ptr addrspace(3) @global_smem, i32 %sm_w1vi\n  \\2 = load <2 x float>, ptr addrspace(3) %sm_w1vp, align 8",
            seg1, count=1,
        )
    assert n1m == 1 and n1v == 1, f"w1_st replace failed: {n1m},{n1v}"
    out = out[:mw1.start(1)] + seg1 + out[mw1.end(1):]

    mw0 = re.search(r"w0_st:\n(.*?)p3_te:\n", out, re.S)
    assert mw0, "w0_st not found"
    seg0 = mw0.group(1)
    w0_o2 = re.search(r"add i32 3424, (%\S+)", seg0).group(1)
    seg0, n0m = re.subn(
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %adam_m, i64 %\S+\n  (%\S+) = load <2 x float>, ptr addrspace\(1\) \1, align 8",
        f"  %sm_w0mi = add nuw nsw i32 8064, {w0_o2}\n  %sm_w0mp = getelementptr float, ptr addrspace(3) @global_smem, i32 %sm_w0mi\n  \\2 = load <2 x float>, ptr addrspace(3) %sm_w0mp, align 8",
        seg0, count=1,
    )
    seg0, n0v = re.subn(
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %adam_v, i64 %\S+\n  (%\S+) = load <2 x float>, ptr addrspace\(1\) \1, align 8",
        f"  %sm_w0vi = add nuw nsw i32 9600, {w0_o2}\n  %sm_w0vp = getelementptr float, ptr addrspace(3) @global_smem, i32 %sm_w0vi\n  \\2 = load <2 x float>, ptr addrspace(3) %sm_w0vp, align 8",
        seg0, count=1,
    )
    assert n0m == 1 and n0v == 1, f"w0_st replace failed: {n0m},{n0v}"
    out = out[:mw0.start(1)] + seg0 + out[mw0.end(1):]
    return out, 12672 * 4


def _patch_k5c_hoist_mv(k5_ir: str) -> str:
    """In `k5c` `st_ok`, hoist `adam_m`/`adam_v`/`theta` global loads BEFORE the `sp`-way SMEM reduction."""
    i_ok = k5_ir.index("st_ok:\n")
    i_vb = k5_ir.index("\nvec_blk:", i_ok)
    seg = k5_ir[i_ok:i_vb]
    m_am = re.search(
        r"(  (?P<pm>%\S+) = getelementptr float, ptr addrspace\(1\) %adam_m, i64 (?P<ig>%\S+)\n"
        r"  %\S+ = load float, ptr addrspace\(1\) (?P=pm), align 4\n)",
        seg,
    )
    assert m_am, "adam_m load not found in k5c st_ok"
    ig = m_am.group("ig")
    m_av = re.search(
        r"(  (?P<pv>%\S+) = getelementptr float, ptr addrspace\(1\) %adam_v, i64 "
        + re.escape(ig)
        + r"\n  %\S+ = load float, ptr addrspace\(1\) (?P=pv), align 4\n)",
        seg,
    )
    m_th = re.search(
        r"(  (?P<pt>%\S+) = getelementptr float, ptr addrspace\(1\) %theta, i64 "
        + re.escape(ig)
        + r"\n  %\S+ = load float, ptr addrspace\(1\) (?P=pt), align 4\n)",
        seg,
    )
    assert m_av and m_th, "adam_v/theta load not found in k5c st_ok"
    m_ig = re.search(
        r"(  %\S+ = zext i32 %\S+ to i64\n  %\S+ = zext i32 %\S+ to i64\n  %\S+ = mul i64 %\S+, 96\n"
        r"  %\S+ = zext i32 %\S+ to i64\n  %\S+ = add i64 %\S+, %\S+\n  "
        + re.escape(ig)
        + r" = add i64 %\S+, %\S+\n)",
        seg,
    )
    assert m_ig, "idx_g def not found in k5c st_ok"
    hoist = m_ig.group(1) + m_am.group(1) + m_av.group(1) + m_th.group(1)
    for blk in (m_ig.group(1), m_am.group(1), m_av.group(1), m_th.group(1)):
        seg = seg.replace(blk, "", 1)
    seg = seg.replace("st_ok:\n", "st_ok:\n" + hoist, 1)
    return k5_ir[:i_ok] + seg + k5_ir[i_vb:]


def emit_tr_k57_v9(
    fn_name: str = "tr_k57_v9",
    k7_mode: str = "par",
    n_ro_str: int = 1,
    sp: int = 16,
) -> Tuple[str, int, int]:
    """56-block 1024t `adam_only` fused `k7_smem_mv` + `k5c_hoist_mv` (`65r / 0B spill`, `50,688 B` SMEM)."""
    assert k7_mode in ("par", "k2")
    assert n_ro_str in (1, 16)
    assert sp in (8, 16)
    if k7_mode == "k2":
        k7_0, _, _ = _emit_k7_v8_k2("tr_k7_tmp", n_ro_str=n_ro_str, adam_only=True)
        k7_ir, k7_sm = _patch_k7_smem_mv(k7_0, True)
    else:
        k7_0, _, _ = _emit_k7_v8_par("tr_k7_tmp", n_ro_str=n_ro_str, adam_only=True, use_bst4=True)
        k7_ir, k7_sm = _patch_k7_smem_mv(k7_0, False)
    k5_ir, _, k5_sm = _emit_k5c_sp_bst4("tr_k5_tmp", sp)
    k5_ir = _patch_k5c_hoist_mv(_patch_adam_only(k5_ir))

    d7, b7 = _extract_body_and_decls(k7_ir, "tr_k7_tmp", "k7", "%bid")
    d5, b5 = _extract_body_and_decls(k5_ir, "tr_k5_tmp", "k5", "%k5_bid")
    all_decls = sorted(d7 | d5 | {"declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1"})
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
        "  br i1 %is_k7, label %k7_entry, label %k5_go",
        "k5_go:",
        "  %k5_bid = sub nsw i32 %bid, 2",
        "  br label %k5_entry",
        *b7, "  ret void",
        *b5, "  ret void",
        "}", "",
        "attributes #0 = { nofree nounwind }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    return "\n".join(lines) + "\n", 1024, max(k7_sm, k5_sm)
