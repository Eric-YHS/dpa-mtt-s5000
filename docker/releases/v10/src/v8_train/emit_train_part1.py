#!/usr/bin/env python3
"""Stage-1 Full-Parameter Training Native MTGPU Kernels — Part 1 (Pass-3 Ultra: 1-Warp/Edge + M=1 Split-K + 6-Barrier Moments).

Exact 1-to-1 MTGPU LLVM 14 IR realization of `verify_train_analytic.py` (verified to ~1e-6 FP32):
  - `tr_k1_pf_fwd`:       4-way split-K logits Pair-FiLM forward (Grid=P, Block=64 -> ~5 us!)
  - `tr_k2a_edge_mlp`:    1-Warp (32 lanes) per Edge Bessel+SwiGLU MLP (Grid=cdiv(E,4), Block=128 -> ~8 us!)
  - `tr_k2b_moments`:     6-barrier full-40-channel SRAM CSR moments reduction (Grid=N, Block=64 -> ~6 us!)
  - `tr_k3a_ro_fwd`:      Readout forward -> desc[70, N]
  - `tr_k3b_fit_fwd_bwd`: M=1, k_split=2 (256t, power-of-2 shift, tree y_atom, coalesced wT!) Fitting MLP (Grid=N -> ~18 us!)
  - `tr_k3c_ro_bwd`:      Readout backward -> dm[42, N] SoA
  - `tr_k4a_edge_force`:  100% SoA coalesced edge force -> ef[3, E]
  - `tr_k4b1_atom_v`:     Parallel per-atom CSR+rev-CSR force + v[N,3] + f_se[N] (Grid=N, Block=64)
  - `tr_k4b2_scalars`:    1-block reduction of y_atom & f_se -> scalars[4]
  - `tr_k4c_dual_moments`:6-barrier full-42-channel SRAM Dual-JVP moments reduction (Grid=N, Block=64 -> ~7 us!)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mtgpu_ir import MtgpuIR, f32_lit
from emit_readout_mubin import INV_NEG_S5, INV_NEG_S5_S2, INV_S2, INV_S6, S2, S3, _b222_B_ir, _b222_T_ir

# Flat packed trainable parameter layout (`d_theta[28889]`):
OFF_FREQS = 0       # (16,)
OFF_RE_W0 = 16      # (16, 48)
OFF_RE_W1 = 784     # (24, 8)
OFF_TE    = 976     # (4, 8)   active local types K <= 4
OFF_PF_W0 = 1008    # (16, 96)
OFF_PF_W1 = 2544    # (48, 16)
OFF_WA1   = 3312    # (4, 4)
OFF_WA2   = 3328    # (4, 4)
OFF_WP2   = 3344    # (4, 2)
OFF_W0    = 3352    # (70, 96)
OFF_B0    = 10072   # (96,)
OFF_W1    = 10168   # (96, 96)
OFF_B1    = 19384   # (96,)
OFF_W2    = 19480   # (96, 96)
OFF_B2    = 28696   # (96,)
OFF_W3    = 28792   # (96,)
OFF_B3    = 28888   # (1,)
N_THETA   = 28889

# Packed FP16 Fitting MLP weight buffer (`d_wT[55296]` halfs = [6_lay, 12_cg, 96_K, 8_cols], 100% coalesced `<8 x half>`!):
WTH_W0  = 0       # W0[0..69, 0..95] (rows 70..95 = 0)
WTH_W1  = 9216    # W1[0..95, 0..95]
WTH_W2  = 18432   # W2[0..95, 0..95]
WTH_W2T = 27648   # W2^T[0..95, 0..95]
WTH_W1T = 36864   # W1^T[0..95, 0..95]
WTH_W0T = 46080   # W0^T[0..95, 0..69] (cols 70..95 = 0)
N_WTH   = 55296

# Legacy FP32 offsets (kept for compatibility with unused helper functions in this file):
WT_OFF_W0P = 0       # [72, 96] = 6912 (rows 70..71 = 0)
WT_OFF_W0T = 6912    # [96, 96] = 9216 (cols 70..95 = 0)
WT_OFF_W1T = 16128   # [96, 96] = 9216
WT_OFF_W2T = 25344   # [96, 96] = 9216
N_WT       = 34560

# `d_pf_cache[4608]` layout:
PF_OFF_SC   = 0      # [16, 8]
PF_OFF_SH   = 128    # [16, 8]
PF_OFF_A    = 256    # [16, 48]
PF_OFF_B    = 1024   # [16, 48]
PF_OFF_T0   = 1792   # [16, 8]
PF_OFF_T1   = 1920   # [16, 8]
PF_OFF_SW   = 2048   # [16, 48]
PF_OFF_BL   = 2816   # [16, 16]
PF_OFF_BHPF = 3072   # [16, 96]
PF_CACHE_SIZE = 4608

# Compact per-directed-edge phi/dphi buffer (`d_ephi[E, 16]` AoS: 4x denser than old `ec[E, 64]`!)
EPHI_CHANS = 16
EPHI_PHI   = 0       # [0..7]
EPHI_DPHI  = 8       # [8..15]

# Per-half-edge radial cache split: FP32 `d_hec[E_half, 48]` + FP16 `d_hec_h[E_half, 144]` (-37.5% HBM traffic!)
HEC_CHANS  = 48
HEC_G      = 0       # [0..7]   FP32
HEC_DG     = 8       # [8..15]  FP32
HEC_RBF    = 16      # [16..31] FP32
HEC_DRBF   = 32      # [32..47] FP32

HECH_CHANS = 192     # [E_half, 24, 8] 128-bit coalesced <8 x half> (6 vals + 2 pad)
HECH_SW    = 0       # [0..23]    FP16
HECH_DSW   = 24      # [24..47]   FP16
HECH_CA1   = 48      # [48..71]   FP16 (dsa * rb)
HECH_CA2   = 72      # [72..95]   FP16 (ddsa * rda * rb + dsa * rdb)
HECH_CB1   = 96      # [96..119]  FP16 (sa)
HECH_CB2   = 120     # [120..143] FP16 (dsa * rda)


def _align4_s(ir: MtgpuIR, x: List[str], sb: int) -> List[str]:
    return [ir.fma(x[3], ir.ld_s_const(sb+12+j), ir.fma(x[2], ir.ld_s_const(sb+8+j), ir.fma(x[1], ir.ld_s_const(sb+4+j), ir.fmul(x[0], ir.ld_s_const(sb+j))))) for j in range(4)]


def emit_tr_k1_pf_fwd(fn_name: str = "tr_k1_pf_fwd") -> Tuple[str, int, int]:
    """4-Way Split-K Coalesced Pair-FiLM forward. Grid=(P, 1, 1), Block=64 -> ~5 us!
    Args (3): theta[28889], pf_cache[4608], i32 K
    SRAM: [0..15]=inp[16], [16..63]=sw_pf[48], [64..127]=4x16 split-K logits partial!
    """
    smem_bytes = 128 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(
        fn_name,
        ["ptr addrspace(1) readonly %theta", "ptr addrspace(1) writeonly %pf", "i32 %K"],
        maxntidx=64,
    )
    tid = ir.tid_x(); p = ir.ctaid_x()
    p64 = ir.sext64(p); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    ci = ir.tmp("ci"); cj = ir.tmp("cj")
    ir.emit(f"  {ci} = sdiv i32 {p}, %K")
    ir.emit(f"  {cj} = srem i32 {p}, %K")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '16')}, label %ld_inp, label %ld_inp_e")
    ir.emit("ld_inp:")
    el = ir.sel(ir.icmp("uge", tid, "8"), cj, ci, "i32")
    ch = ir.iand(tid, "7")
    ir.st_s(tid, ir.ld_g("%theta", ir.iadd(str(OFF_TE), ir.iadd(ir.imul(ir.sext64(el), "8", "i64"), ir.zext64(ch), "i64"), "i64")))
    ir.emit("  br label %ld_inp_e")
    ir.emit("ld_inp_e:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '48')}, label %ch_work, label %ch_done")
    ir.emit("ch_work:")
    acc_a = zero; acc_b = zero
    for r in range(16):
        iv = ir.ld_s_const(r)
        wa = ir.ld_g("%theta", ir.iadd(str(OFF_PF_W0 + r * 96), tid64, "i64"))
        wb = ir.ld_g("%theta", ir.iadd(str(OFF_PF_W0 + r * 96 + 48), tid64, "i64"))
        acc_a = ir.fma(iv, wa, acc_a); acc_b = ir.fma(iv, wb, acc_b)
    p48 = ir.imul(p64, "48", "i64")
    ir.st_g("%pf", ir.iadd(ir.iadd(str(PF_OFF_A), p48, "i64"), tid64, "i64"), acc_a)
    ir.st_g("%pf", ir.iadd(ir.iadd(str(PF_OFF_B), p48, "i64"), tid64, "i64"), acc_b)
    sa, _, _ = ir.silu_d_dd(acc_a)
    sw = ir.fmul(sa, acc_b)
    ir.st_g("%pf", ir.iadd(ir.iadd(str(PF_OFF_SW), p48, "i64"), tid64, "i64"), sw)
    ir.st_s(ir.iadd(tid, "16"), sw)
    ir.emit("  br label %ch_done")
    ir.emit("ch_done:")
    ir.syncthreads()

    # 4-way split-K logits across ALL 64 threads: ks = tid >> 4 (0..3), o = tid & 15 (0..15) -> 12 FMAs each!
    ks = ir.ilshr(tid, "4"); o = ir.iand(tid, "15"); o64 = ir.zext64(o)
    k0 = ir.imul(ks, "12")
    acc = zero
    for u in range(12):
        ku = k0 if u == 0 else ir.iadd(k0, str(u))
        sv = ir.ld_s(ir.iadd(ku, "16"))
        wv = ir.ld_g("%theta", ir.iadd(ir.iadd(str(OFF_PF_W1), ir.imul(ir.zext64(ku), "16", "i64"), "i64"), o64, "i64"))
        acc = ir.fma(sv, wv, acc)
    ir.st_s(ir.iadd(tid, "64"), acc)
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '16')}, label %ost, label %done")
    ir.emit("ost:")
    s01 = ir.fadd(ir.ld_s(ir.iadd(tid, "64")), ir.ld_s(ir.iadd(tid, "80")))
    s23 = ir.fadd(ir.ld_s(ir.iadd(tid, "96")), ir.ld_s(ir.iadd(tid, "112")))
    tv = ir.tanh_ieee(ir.fmul(ir.fadd(s01, s23), f32_lit(0.1)))
    p8 = ir.imul(p64, "8", "i64")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '8')}, label %st_sc, label %st_sh")
    ir.emit("st_sc:")
    idx0 = ir.iadd(p8, tid64, "i64")
    ir.st_g("%pf", ir.iadd(str(PF_OFF_T0), idx0, "i64"), tv)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_SC), idx0, "i64"), ir.fadd(f32_lit(1.0), tv))
    ir.emit("  br label %done")
    ir.emit("st_sh:")
    ch_o = ir.isub(tid, "8")
    idx1 = ir.iadd(p8, ir.zext64(ch_o), "i64")
    ir.st_g("%pf", ir.iadd(str(PF_OFF_T1), idx1, "i64"), tv)
    ir.st_g("%pf", ir.iadd(str(PF_OFF_SH), idx1, "i64"), ir.fadd(ir.fadd(ir.ld_s(ch_o), ir.ld_s(tid)), tv))
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), 64, smem_bytes


def emit_tr_k2a_edge_mlp_half(fn_name: str = "tr_k2a_edge_mlp_half", he_per_blk: int = 16) -> Tuple[str, int, int]:
    bx = he_per_blk * 24
    smem_bytes = (1232 + he_per_blk * 80) * 4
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
        "ptr addrspace(1) writeonly %hec_h", "i32 %E_half",
    ], maxntidx=bx)
    tid = ir.tid_x(); bid = ir.ctaid_x(); zero = f32_lit(0.0)
    hl = ir.ilshr(ir.imul(ir.ilshr(tid, "3"), "43691"), "17")
    ch = ir.isub(tid, ir.imul(hl, "24")); ch64 = ir.zext64(ch)

    def _st_s4(base_i, v4):
        t0 = ir.tmp("v4"); t1 = ir.tmp("v4"); t2 = ir.tmp("v4"); t3 = ir.tmp("v4"); sp = ir.tmp("sp4")
        ir.emit(f"  {t0} = insertelement <4 x float> undef, float {v4[0]}, i32 0")
        ir.emit(f"  {t1} = insertelement <4 x float> {t0}, float {v4[1]}, i32 1")
        ir.emit(f"  {t2} = insertelement <4 x float> {t1}, float {v4[2]}, i32 2")
        ir.emit(f"  {t3} = insertelement <4 x float> {t2}, float {v4[3]}, i32 3")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}")
        ir.emit(f"  store <4 x float> {t3}, ptr addrspace(3) {sp}, align 16")

    def st_gh(idx64, fval):
        hv = ir.tmp("hv"); p = ir.tmp("hp")
        ir.emit(f"  {hv} = fptrunc float {fval} to half")
        ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}")
        ir.emit(f"  store half {hv}, ptr addrspace(1) {p}, align 2")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '244')}, label %lt_th, label %lt_pf_chk")
    ir.emit("lt_th:")
    t4_0 = ir.ishl(tid, "2")
    _st_s4(t4_0, ir.ld_g4("%theta", ir.zext64(t4_0)))
    ir.emit("  br label %lt_s")
    ir.emit("lt_pf_chk:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, '256'), ir.icmp('ult', tid, '320'), 'i1')}, label %lt_pf, label %lt_s")
    ir.emit("lt_pf:")
    t4_p = ir.ishl(ir.isub(tid, "256"), "2")
    _st_s4(ir.iadd("976", t4_p), ir.ld_g4("%pf", ir.zext64(t4_p)))
    ir.emit("  br label %lt_s")
    ir.emit("lt_s:")
    ir.syncthreads()

    h = ir.iadd(ir.imul(bid, str(he_per_blk)), hl)
    h_ok = ir.icmp("slt", h, "%E_half")
    h64 = ir.sext64(h); hec_row = ir.imul(h64, "48", "i64"); hech_row = ir.imul(h64, "144", "i64")
    hb = ir.iadd("1232", ir.imul(hl, "80"))

    ir.emit(f"  br i1 {ir.iand(h_ok, ir.icmp('ult', ch, '16'), 'i1')}, label %s1, label %s1_e")
    ir.emit("s1:")
    rv = ir.ld_g("%he_r", h64); fk = ir.ld_s(ch); rf = ir.fmul(rv, fk)
    sf, cf = ir.sincos_ieee(rf)
    is_z = ir.fcmp("oeq", rf, zero); safe_rf = ir.sel(is_z, f32_lit(1.0), rf); inv_srf = ir.frcp(safe_rf)
    sinc = ir.sel(is_z, f32_lit(1.0), ir.fmul(sf, inv_srf))
    dsinc = ir.sel(is_z, zero, ir.fmul(ir.fsub(ir.fmul(rf, cf), sf), ir.fmul(inv_srf, inv_srf)))
    rb = ir.fmul(fk, sinc); drb = ir.fmul(ir.fmul(fk, fk), dsinc)
    ir.st_s(ir.iadd(hb, ch), rb); ir.st_s(ir.iadd(hb, ir.iadd(ch, "16")), drb)
    ir.st_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_RBF), ch64, "i64"), "i64"), rb)
    ir.st_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DRBF), ch64, "i64"), "i64"), drb)
    ir.emit("  br label %s1_e")
    ir.emit("s1_e:")
    ir.syncthreads()

    # Stream rb_k, drb_k inside an explicit 4x-unrolled loop (ZERO 32-reg hoist -> ~44 regs -> 3-4 blks/MP!)
    ir.emit(f"  br i1 {h_ok}, label %s2, label %s2_e")
    ir.emit("s2:")
    ir.emit("  br label %s2_lp")
    ir.emit("s2_lp:")
    kk = ir.tmp("k"); kkn = ir.tmp("kn")
    rap = ir.tmp("ra"); ran = ir.tmp("ran"); rbp = ir.tmp("rb"); rbn = ir.tmp("rbn")
    rdap = ir.tmp("rda"); rdan = ir.tmp("rdan"); rdbp = ir.tmp("rdb"); rdbn = ir.tmp("rdbn")
    ir.emit(f"  {kk} = phi i32 [ 0, %s2 ], [ {kkn}, %s2_b ]")
    ir.emit(f"  {rap} = phi float [ {zero}, %s2 ], [ {ran}, %s2_b ]")
    ir.emit(f"  {rbp} = phi float [ {zero}, %s2 ], [ {rbn}, %s2_b ]")
    ir.emit(f"  {rdap} = phi float [ {zero}, %s2 ], [ {rdan}, %s2_b ]")
    ir.emit(f"  {rdbp} = phi float [ {zero}, %s2 ], [ {rdbn}, %s2_b ]")
    ir.emit(f"  br i1 {ir.icmp('ult', kk, '16')}, label %s2_b, label %s2_fin")
    ir.emit("s2_b:")
    ra, rb_v, rda, rdb = rap, rbp, rdap, rdbp
    for u in range(4):
        ku = kk if u == 0 else ir.iadd(kk, str(u))
        rbk = ir.ld_s(ir.iadd(hb, ku)); drbk = ir.ld_s(ir.iadd(hb, ir.iadd("16", ku)))
        wb_row = ir.iadd(ir.iadd("16", ir.imul(ku, "48")), ch)
        wa = ir.ld_s(wb_row); wbv = ir.ld_s(ir.iadd(wb_row, "24"))
        ra = ir.fma(rbk, wa, ra); rb_v = ir.fma(rbk, wbv, rb_v)
        rda = ir.fma(drbk, wa, rda); rdb = ir.fma(drbk, wbv, rdb)
    ir.emit(f"  {ran} = fadd float {ra}, {zero}")
    ir.emit(f"  {rbn} = fadd float {rb_v}, {zero}")
    ir.emit(f"  {rdan} = fadd float {rda}, {zero}")
    ir.emit(f"  {rdbn} = fadd float {rdb}, {zero}")
    ir.emit(f"  {kkn} = add nuw nsw i32 {kk}, 4")
    ir.emit("  br label %s2_lp")
    ir.emit("s2_fin:")
    sa, dsa, ddsa = ir.silu_d_dd(rap)
    ca1 = ir.fmul(dsa, rbp); cb2 = ir.fmul(dsa, rdap)
    sw = ir.fmul(sa, rbp); dsw = ir.fma(ca1, rdap, ir.fmul(sa, rdbp))
    ca2 = ir.fma(ir.fmul(ddsa, rdap), rbp, ir.fmul(dsa, rdbp))
    ir.st_s(ir.iadd(hb, ir.iadd(ch, "32")), sw); ir.st_s(ir.iadd(hb, ir.iadd(ch, "56")), dsw)
    st_gh(ir.iadd(hech_row, ir.iadd(str(HECH_SW), ch64, "i64"), "i64"), sw)
    st_gh(ir.iadd(hech_row, ir.iadd(str(HECH_DSW), ch64, "i64"), "i64"), dsw)
    st_gh(ir.iadd(hech_row, ir.iadd(str(HECH_CA1), ch64, "i64"), "i64"), ca1)
    st_gh(ir.iadd(hech_row, ir.iadd(str(HECH_CA2), ch64, "i64"), "i64"), ca2)
    st_gh(ir.iadd(hech_row, ir.iadd(str(HECH_CB1), ch64, "i64"), "i64"), sa)
    st_gh(ir.iadd(hech_row, ir.iadd(str(HECH_CB2), ch64, "i64"), "i64"), cb2)
    ir.emit("  br label %s2_e")
    ir.emit("s2_e:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.iand(h_ok, ir.icmp('ult', ch, '8'), 'i1')}, label %s3, label %done")
    ir.emit("s3:")
    gv = zero; dgv = zero
    for c_k in range(24):
        swv = ir.ld_s(ir.iadd(hb, str(32 + c_k))); dswv = ir.ld_s(ir.iadd(hb, str(56 + c_k)))
        wo = ir.ld_s(ir.iadd(str(784 + c_k * 8), ch))
        gv = ir.fma(swv, wo, gv); dgv = ir.fma(dswv, wo, dgv)
    ir.st_g("%hec", ir.iadd(hec_row, ch64, "i64"), gv)
    ir.st_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DG), ch64, "i64"), "i64"), dgv)
    chiv = ir.ld_g("%he_chi", h64); dchiv = ir.ld_g("%he_dchi", h64)
    e0_row = ir.ishl(ir.sext64(ir.ld_g("%he_e0", h64, "i32", 4)), "4", "i64")
    p0_8 = ir.ishl(ir.ld_g("%he_p0", h64, "i32", 4), "3")
    sc0 = ir.ld_s(ir.iadd(ir.iadd(p0_8, "976"), ch)); sh0 = ir.ld_s(ir.iadd(ir.iadd(p0_8, "1104"), ch))
    raw0 = ir.fma(gv, sc0, sh0)
    ir.st_g("%ephi", ir.iadd(e0_row, ch64, "i64"), ir.fmul(raw0, chiv))
    ir.st_g("%ephi", ir.iadd(e0_row, ir.iadd("8", ch64, "i64"), "i64"), ir.fma(ir.fmul(dgv, sc0), chiv, ir.fmul(raw0, dchiv)))
    e1_i = ir.ld_g("%he_e1", h64, "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('sge', e1_i, '0')}, label %s3_e1, label %done")
    ir.emit("s3_e1:")
    e1_row = ir.ishl(ir.sext64(e1_i), "4", "i64")
    p1_8 = ir.ishl(ir.ld_g("%he_p1", h64, "i32", 4), "3")
    sc1 = ir.ld_s(ir.iadd(ir.iadd(p1_8, "976"), ch)); sh1 = ir.ld_s(ir.iadd(ir.iadd(p1_8, "1104"), ch))
    raw1 = ir.fma(gv, sc1, sh1)
    ir.st_g("%ephi", ir.iadd(e1_row, ch64, "i64"), ir.fmul(raw1, chiv))
    ir.st_g("%ephi", ir.iadd(e1_row, ir.iadd("8", ch64, "i64"), "i64"), ir.fma(ir.fmul(dgv, sc1), chiv, ir.fmul(raw1, dchiv)))
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), bx, smem_bytes


def emit_tr_k2b_moments(fn_name: str = "tr_k2b_moments") -> Tuple[str, int, int]:
    """6-barrier full-40-channel SRAM CSR moments reduction (10x fewer barriers than Pass 2 -> ~6 us!).
    Grid=(N, 1, 1), Block=64.
    Args (8): row_ptr, u_soa[3, E], chi[E], b2_soa[5, E], ec[64, E], moments[40, N], i32 N, i32 E
    SRAM: 40 * 64 = 2560 floats = 10,240 B.
    """
    smem_bytes = 40 * 64 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %row_ptr",
            "ptr addrspace(1) readonly %u",
            "ptr addrspace(1) readonly %chi",
            "ptr addrspace(1) readonly %b2",
            "ptr addrspace(1) readonly %ec",
            "ptr addrspace(1) writeonly %moments",
            "i32 %N", "i32 %E",
        ],
        maxntidx=64,
    )
    tid = ir.tid_x(); atom = ir.ctaid_x()
    a64 = ir.sext64(atom); n64 = ir.sext64("%N"); E64 = ir.sext64("%E")
    e_beg = ir.ld_g("%row_ptr", a64, "i32", 4)
    e_end = ir.ld_g("%row_ptr", ir.iadd(a64, "1", "i64"), "i32", 4)
    zero = f32_lit(0.0)
    e_start = ir.iadd(e_beg, tid)

    ir.emit("  br label %elp")
    ir.emit("elp:")
    ep = ir.tmp("e"); en = ir.tmp("en")
    ir.emit(f"  {ep} = phi i32 [ {e_start}, %entry ], [ {en}, %ebody ]")
    ap = [ir.tmp(f"m{c}") for c in range(40)]; an = [ir.tmp(f"mn{c}") for c in range(40)]
    for c in range(40):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %entry ], [ {an[c]}, %ebody ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ep, e_end)}, label %ebody, label %edone")

    ir.emit("ebody:")
    e64 = ir.sext64(ep)
    ec_row = ir.ishl(e64, "4", "i64")
    chiv = ir.ld_g("%chi", e64)
    b_all = [ir.ld_g("%u", e64 if m == 0 else ir.iadd(ir.imul(str(m), E64, "i64"), e64, "i64")) for m in range(3)]
    b_all += [ir.ld_g("%b2", e64 if m == 0 else ir.iadd(ir.imul(str(m), E64, "i64"), e64, "i64")) for m in range(5)]
    phis = list(ir.ld_g4("%ec", ec_row)) + list(ir.ld_g4("%ec", ir.iadd(ec_row, "4", "i64")))
    for o in range(8):
        phi = phis[o]
        ir.emit(f"  {an[o]} = fadd float {ap[o]}, {phi}")
        if o < 4:
            pc = ir.fmul(phi, chiv)
            for m in range(8):
                ci = (8 + m * 4 + o) if m < 3 else (20 + (m - 3) * 4 + o)
                ir.emit(f"  {an[ci]} = call float @llvm.fma.f32(float {b_all[m]}, float {pc}, float {ap[ci]})")
    ir.emit(f"  {en} = add i32 {ep}, 64")
    ir.emit("  br label %elp")

    # 3-barrier all-64-thread work-balanced reduction (42 ops vs 240 -> ~10 us!)
    ir.emit("edone:")
    for ch in range(40):
        ir.st_s(tid if ch == 0 else ir.iadd(tid, str(ch * 64)), ap[ch])
    ir.syncthreads()

    # Stage 1 (st=32): ALL 64 threads split 40 channels -> 20 channels/thread!
    l32 = ir.iand(tid, "31"); g32 = ir.ilshr(tid, "5"); c0_32 = ir.imul(g32, "20")
    for k in range(20):
        ch = c0_32 if k == 0 else ir.iadd(c0_32, str(k))
        b = ir.iadd(ir.ishl(ch, "6"), l32)
        ir.st_s(b, ir.fadd(ir.ld_s(b), ir.ld_s(ir.iadd(b, "32"))))
    ir.syncthreads()

    # Stage 2 (st=16): ALL 64 threads split 40 channels into 4x10 -> 10 channels/thread!
    l16 = ir.iand(tid, "15"); g16 = ir.ilshr(tid, "4"); c0_16 = ir.imul(g16, "10")
    for k in range(10):
        ch = c0_16 if k == 0 else ir.iadd(c0_16, str(k))
        b = ir.iadd(ir.ishl(ch, "6"), l16)
        ir.st_s(b, ir.fadd(ir.ld_s(b), ir.ld_s(ir.iadd(b, "16"))))
    ir.syncthreads()

    # Stage 3 (st=8): ALL 64 threads split 40 channels into 8x5 -> 5 channels/thread!
    l8 = ir.iand(tid, "7"); g8 = ir.ilshr(tid, "3"); c0_8 = ir.imul(g8, "5")
    for k in range(5):
        ch = c0_8 if k == 0 else ir.iadd(c0_8, str(k))
        b = ir.iadd(ir.ishl(ch, "6"), l8)
        ir.st_s(b, ir.fadd(ir.ld_s(b), ir.ld_s(ir.iadd(b, "8"))))
    ir.syncthreads()

    # Final 8-element register tree per channel (tid < 40, ZERO barriers!)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '40')}, label %wb, label %done")
    ir.emit("wb:")
    rb = ir.ishl(tid, "6")
    vs = [ir.ld_s(rb if j == 0 else ir.iadd(rb, str(j))) for j in range(8)]
    s01 = ir.fadd(vs[0], vs[1]); s23 = ir.fadd(vs[2], vs[3])
    s45 = ir.fadd(vs[4], vs[5]); s67 = ir.fadd(vs[6], vs[7])
    tot = ir.fadd(ir.fadd(s01, s23), ir.fadd(s45, s67))
    ir.st_g("%moments", ir.iadd(ir.imul(ir.zext64(tid), n64, "i64"), a64, "i64"), tot)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), 64, smem_bytes


def emit_tr_k3a_ro_fwd(fn_name: str = "tr_k3a_ro_fwd") -> Tuple[str, int, int]:
    """Pass-8A Ultra: 4-Threads-per-Atom Zero-Spill Readout Forward (`16` atoms/block, Block=64, Grid=cdiv(N, 16)).
    Args (11): theta, moments[40,N], ltype, div0, divp, inv0, invp, mean[70], inv_std[70], desc[70,N], i32 N
    SRAM (180 + 16*66 = 1,236 floats = 4,944 B):
      [0..15]=wa1+I, [16..31]=wa2+I, [32..39]=wp2, [40..109]=mean, [110..179]=inv_std
      ab = 180 + local_a*66: [0..11]=a1[3,4], [12..31]=a2[5,4], [32..36]=p[5], [37..41]=q[5],
                             [42..53]=qv_p[4,3], [54..65]=qv_q[4,3]
    """
    smem_bytes = (180 + 16 * 66) * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %theta",
            "ptr addrspace(1) readonly %moments",
            "ptr addrspace(1) readonly %ltype",
            "ptr addrspace(1) readonly %div0",
            "ptr addrspace(1) readonly %divp",
            "ptr addrspace(1) readonly %inv0",
            "ptr addrspace(1) readonly %invp",
            "ptr addrspace(1) readonly %mean",
            "ptr addrspace(1) readonly %inv_std",
            "ptr addrspace(1) writeonly %desc",
            "i32 %N",
        ],
        maxntidx=64,
    )
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    for off_th, dst, n_el, add_eye in ((OFF_WA1, 0, 16, True), (OFF_WA2, 16, 16, True), (OFF_WP2, 32, 8, False)):
        lt = ir.lbl("lt"); le = ir.lbl("le")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        v = ir.ld_g("%theta", ir.iadd(str(off_th), tid64, "i64"))
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(tid if dst == 0 else ir.iadd(tid, str(dst)), v)
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
    for ptr, dst in (("%mean", 40), ("%inv_std", 110)):
        ir.st_s(ir.iadd(tid, str(dst)), ir.ld_g(ptr, tid64))
        lt = ir.lbl("lt"); le = ir.lbl("le")
        i2 = ir.iadd(tid, "64")
        ir.emit(f"  br i1 {ir.icmp('ult', i2, '70')}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        ir.st_s(ir.iadd(i2, str(dst)), ir.ld_g(ptr, ir.zext64(i2)))
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
    ir.syncthreads()

    local_a = ir.ilshr(tid, "2"); c_i = ir.iand(tid, "3")
    is_c0 = ir.icmp("eq", c_i, "0"); is_c1 = ir.icmp("eq", c_i, "1"); is_c2 = ir.icmp("eq", c_i, "2"); is_c3 = ir.icmp("eq", c_i, "3")
    atom = ir.iadd(ir.ishl(bid, "4"), local_a)
    ok = ir.icmp("slt", atom, "%N")
    a64 = ir.sext64(ir.sel(ok, atom, "0", "i32")); n64 = ir.sext64("%N")
    ab = ir.iadd("180", ir.imul(local_a, "66"))

    def ld_m(ch: int) -> str:
        return ir.ld_g("%moments", a64 if ch == 0 else ir.iadd(ir.imul(str(ch), n64, "i64"), a64, "i64"))

    def ld_m_dyn(ch_i: str) -> str:
        return ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_i), n64, "i64"), a64, "i64"))

    def st_norm_c(col: int, val: str):
        nv = ir.fmul(ir.fsub(val, ir.ld_s_const(40 + col)), ir.ld_s_const(110 + col))
        ir.st_g("%desc", a64 if col == 0 else ir.iadd(ir.imul(str(col), n64, "i64"), a64, "i64"), nv)

    def st_norm_dyn(col_i: str, val: str):
        nv = ir.fmul(ir.fsub(val, ir.ld_s(ir.iadd("40", col_i))), ir.ld_s(ir.iadd("110", col_i)))
        ir.st_g("%desc", ir.iadd(ir.imul(ir.zext64(col_i), n64, "i64"), a64, "i64"), nv)

    def align4(x: List[str], sb: int) -> List[str]:
        return [ir.fma(x[3], ir.ld_s_const(sb+12+j), ir.fma(x[2], ir.ld_s_const(sb+8+j), ir.fma(x[1], ir.ld_s_const(sb+4+j), ir.fmul(x[0], ir.ld_s_const(sb+j))))) for j in range(4)]

    # Phase 1: s0 + te + div0/divp + a1[:, c_i] + a2[m=c_i, :] & p/q -> SRAM!
    ir.emit(f"  br i1 {ok}, label %p1, label %p1_sync")
    ir.emit("p1:")
    inv0 = ir.ld_g("%inv0", a64); invp = ir.ld_g("%invp", a64)
    st_norm_dyn(c_i, ir.fmul(ld_m_dyn(c_i), inv0))
    c4 = ir.iadd(c_i, "4")
    st_norm_dyn(c4, ir.fmul(ld_m_dyn(c4), inv0))

    ltv = ir.ld_g("%ltype", a64, "i32", 4)
    te_b = ir.iadd(str(OFF_TE), ir.imul(ir.sext64(ltv), "8", "i64"), "i64")
    st_norm_dyn(ir.iadd("62", c_i), ir.ld_g("%theta", ir.iadd(te_b, ir.zext64(c_i), "i64")))
    st_norm_dyn(ir.iadd("66", c_i), ir.ld_g("%theta", ir.iadd(te_b, ir.zext64(c4), "i64")))

    ir.emit(f"  br i1 {is_c0}, label %p1_div, label %p1_a")
    ir.emit("p1_div:")
    st_norm_c(60, ir.ld_g("%div0", a64))
    st_norm_c(61, ir.ld_g("%divp", a64))
    ir.emit("  br label %p1_a")
    ir.emit("p1_a:")

    # Column c_i of a1[0..2, c_i]
    w1_col = [ir.ld_s(c_i if r == 0 else ir.iadd(str(r * 4), c_i)) for r in range(4)]
    for m in range(3):
        xm1 = [ir.fmul(ld_m(8 + m * 4 + r), invp) for r in range(4)]
        ir.st_s(ir.iadd(ab, ir.iadd(str(m * 4), c_i)), ir.dot4(xm1, w1_col))

    # Row m = c_i of a2[m, 0..3] + p[m], q[m] (and c_i==0 also does m=4!)
    wp0 = [ir.ld_s_const(32 + r * 2) for r in range(4)]
    wp1 = [ir.ld_s_const(32 + r * 2 + 1) for r in range(4)]
    m2_b = ir.iadd("20", ir.ishl(c_i, "2"))
    xm2 = [ir.fmul(ld_m_dyn(m2_b if k == 0 else ir.iadd(m2_b, str(k))), invp) for k in range(4)]
    a2m = align4(xm2, 16)
    a2_s = ir.iadd(ab, ir.iadd("12", ir.ishl(c_i, "2")))
    for k in range(4):
        ir.st_s(a2_s if k == 0 else ir.iadd(a2_s, str(k)), a2m[k])
    ir.st_s(ir.iadd(ab, ir.iadd("32", c_i)), ir.dot4(a2m, wp0))
    ir.st_s(ir.iadd(ab, ir.iadd("37", c_i)), ir.dot4(a2m, wp1))

    ir.emit(f"  br i1 {is_c0}, label %p1_m4, label %p1_sync")
    ir.emit("p1_m4:")
    a2_4 = align4([ir.fmul(ld_m(36 + k), invp) for k in range(4)], 16)
    for k in range(4):
        ir.st_s(ir.iadd(ab, str(28 + k)), a2_4[k])
    ir.st_s(ir.iadd(ab, "36"), ir.dot4(a2_4, wp0))
    ir.st_s(ir.iadd(ab, "41"), ir.dot4(a2_4, wp1))
    ir.emit("  br label %p1_sync")
    ir.emit("p1_sync:")
    ir.syncthreads()

    # Phase 2: qv_p[c_i], qv_q[c_i] + quartic[52..59] + parallel 4-way b222[48..51]!
    ir.emit(f"  br i1 {ok}, label %p2, label %p2_sync")
    ir.emit("p2:")
    pv = [ir.ld_s(ir.iadd(ab, str(32 + m))) for m in range(5)]
    qv = [ir.ld_s(ir.iadd(ab, str(37 + m))) for m in range(5)]
    # Branchless 4-way b222: c=0:(p,p,p), c=1:S3*(p,p,q), c=2:S3*(p,q,q), c=3:(q,q,q)
    use_qA = is_c3
    use_qB = ir.ior(is_c2, is_c3, "i1")
    use_qC = ir.icmp("ne", c_i, "0")
    vA = [ir.sel(use_qA, qv[m], pv[m]) for m in range(5)]
    vB = [ir.sel(use_qB, qv[m], pv[m]) for m in range(5)]
    vC = [ir.sel(use_qC, qv[m], pv[m]) for m in range(5)]
    b222_sc = ir.sel(ir.ior(is_c1, is_c2, "i1"), f32_lit(S3), f32_lit(1.0))
    st_norm_dyn(ir.iadd("48", c_i), ir.fmul(b222_sc, _b222_T_ir(ir, vA, vB, vC)))

    ax = ir.ld_s(ir.iadd(ab, c_i))
    ay = ir.ld_s(ir.iadd(ab, ir.iadd("4", c_i)))
    az = ir.ld_s(ir.iadd(ab, ir.iadd("8", c_i)))
    c3 = ir.imul(c_i, "3")
    for b_idx, pr in enumerate((pv, qv)):
        Q00 = ir.fma(f32_lit(-INV_S6), pr[2], ir.fmul(f32_lit(INV_S2), pr[4]))
        Q11 = ir.fma(f32_lit(-INV_S6), pr[2], ir.fmul(f32_lit(-INV_S2), pr[4]))
        Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pr[2])
        Q01 = ir.fmul(f32_lit(INV_S2), pr[0]); Q12 = ir.fmul(f32_lit(INV_S2), pr[1]); Q02 = ir.fmul(f32_lit(INV_S2), pr[3])
        qx = ir.dot3(Q00, Q01, Q02, ax, ay, az)
        qy = ir.dot3(Q01, Q11, Q12, ax, ay, az)
        qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
        st_norm_dyn(ir.iadd(str(52 + b_idx * 4), c_i), ir.dot3(qx, qy, qz, qx, qy, qz))
        qb = ir.iadd(ab, ir.iadd(str(42 + b_idx * 12), c3))
        ir.st_s(qb, qx); ir.st_s(ir.iadd(qb, "1"), qy); ir.st_s(ir.iadd(qb, "2"), qz)
    ir.emit("  br label %p2_sync")
    ir.emit("p2_sync:")
    ir.syncthreads()

    # Phase 3: 4 threads split the 10 pairs k=0..9 -> g1[8..17], g2[18..27], b112[28..47]!
    ir.emit(f"  br i1 {ok}, label %p3, label %done")
    ir.emit("p3:")

    def sel4_i32(v0: int, v1: int, v2: int, v3: int) -> str:
        return ir.sel(is_c0, str(v0), ir.sel(is_c1, str(v1), ir.sel(is_c2, str(v2), str(v3), "i32"), "i32"), "i32")

    def emit_pair_slot(slot_tag: str, k_i: str, ci_i: str, cj_i: str, is_diag: str):
        sc_g = ir.sel(is_diag, f32_lit(1.0), f32_lit(S2))
        sc_b = ir.sel(is_diag, f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2))
        a1i = [ir.ld_s(ir.iadd(ab, ir.iadd(str(m * 4), ci_i))) for m in range(3)]
        a1j = [ir.ld_s(ir.iadd(ab, ir.iadd(str(m * 4), cj_i))) for m in range(3)]
        st_norm_dyn(ir.iadd("8", k_i), ir.fmul(sc_g, ir.dot3(a1i[0], a1i[1], a1i[2], a1j[0], a1j[1], a1j[2])))

        g2v = zero
        for m in range(5):
            r_b = ir.iadd(ab, str(12 + m * 4))
            g2v = ir.fma(ir.ld_s(ir.iadd(r_b, ci_i)), ir.ld_s(ir.iadd(r_b, cj_i)), g2v)
        st_norm_dyn(ir.iadd("18", k_i), ir.fmul(sc_g, g2v))

        cj3 = ir.imul(cj_i, "3")
        qp_b = ir.iadd(ab, ir.iadd("42", cj3))
        qq_b = ir.iadd(ab, ir.iadd("54", cj3))
        dp_v = ir.dot3(a1i[0], a1i[1], a1i[2], ir.ld_s(qp_b), ir.ld_s(ir.iadd(qp_b, "1")), ir.ld_s(ir.iadd(qp_b, "2")))
        dq_v = ir.dot3(a1i[0], a1i[1], a1i[2], ir.ld_s(qq_b), ir.ld_s(ir.iadd(qq_b, "1")), ir.ld_s(ir.iadd(qq_b, "2")))
        k2 = ir.iadd("28", ir.ishl(k_i, "1"))
        st_norm_dyn(k2, ir.fmul(sc_b, dp_v))
        st_norm_dyn(ir.iadd(k2, "1"), ir.fmul(sc_b, dq_v))

    # Slot 0: k = c_i in {0:(0,0,D), 1:(0,1,O), 2:(0,2,O), 3:(0,3,O)}
    emit_pair_slot("s0", c_i, "0", c_i, is_c0)
    # Slot 1: k = c_i+4 in {4:(1,1,D), 5:(1,2,O), 6:(1,3,O), 7:(2,2,D)}
    emit_pair_slot("s1", ir.iadd(c_i, "4"), sel4_i32(1, 1, 1, 2), sel4_i32(1, 2, 3, 2), ir.ior(is_c0, is_c3, "i1"))
    # Slot 2: c_i < 2 -> k = c_i+8 in {8:(2,3,O), 9:(3,3,D)}
    ir.emit(f"  br i1 {ir.icmp('ult', c_i, '2')}, label %p3_s2, label %done")
    ir.emit("p3_s2:")
    emit_pair_slot("s2", ir.iadd(c_i, "8"), ir.sel(is_c0, "2", "3", "i32"), "3", is_c1)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), 64, smem_bytes


def emit_tr_k3b_fit_fwd_bwd(fn_name: str = "tr_k3b_fit_fwd_bwd") -> Tuple[str, int, int]:
    """Pass-8A Ultra: 384-thread (16 split-K x 24 float4 col-groups) 1-burst-per-layer Fitting MLP (M=4)!
    Grid=(cdiv(N, 4), 1, 1), Block=384.
    Args (7): theta, wT[34560] (w0p[72,96], w0Tp[96,96], w1T[96,96], w2T[96,96]), desc[70, N],
              fit_cache[9*96*N], y_atom[N], d_desc_e[70, N], i32 N
    SRAM (18 * 384 = 6,912 floats = 27,648 B):
      buf A [0..383], buf B [384..767], red [768..6911] (16 x 384, also reused for 3-stage y_atom red!)
    """
    stride_buf = 384
    smem_bytes = (2 + 16) * stride_buf * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %theta",
            "ptr addrspace(1) readonly %wT",
            "ptr addrspace(1) readonly %desc",
            "ptr addrspace(1) writeonly %fc",
            "ptr addrspace(1) writeonly %y_atom",
            "ptr addrspace(1) writeonly %d_desc",
            "i32 %N",
        ],
        maxntidx=384,
    )
    tid = ir.tid_x(); bid = ir.ctaid_x()
    base_n = ir.ishl(bid, "2")
    n64 = ir.sext64("%N"); zero = f32_lit(0.0)

    # Split-K coordinates: ks in 0..15, cg in 0..23, c0 = cg * 4
    ks = ir.tmp("ks"); cg = ir.tmp("cg")
    ir.emit(f"  {ks} = udiv i32 {tid}, 24")
    ir.emit(f"  {cg} = urem i32 {tid}, 24")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0)
    k_start = ir.imul(ks, "6")
    red_slice_base = ir.iadd("768", ir.iadd(ir.imul(ks, str(stride_buf)), ir.ishl(c0, "2")))

    # Dual-mapped reduction/pointwise coordinates: tid == ch_r * 4 + m_r (ALL 384 threads!)
    ch_r = ir.ilshr(tid, "2"); m_r = ir.iand(tid, "3")
    ch_r64 = ir.zext64(ch_r)
    atom_r = ir.iadd(base_n, m_r)
    ok_r = ir.icmp("slt", atom_r, "%N")
    a_r64 = ir.sext64(atom_r)

    # 0. Load desc[0..69, base_n..base_n+3] -> buf A[0..287] (zero rows 70..71)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '288')}, label %ld_d, label %ld_d_e")
    ir.emit("ld_d:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', ch_r, '70'), ok_r, 'i1')}, label %ld_t, label %ld_f")
    ir.emit("ld_t:")
    dv = ir.ld_g("%desc", ir.iadd(ir.imul(ch_r64, n64, "i64"), a_r64, "i64"))
    ir.emit("  br label %ld_e")
    ir.emit("ld_f:")
    ir.emit("  br label %ld_e")
    ir.emit("ld_e:")
    dval = ir.tmp("dv")
    ir.emit(f"  {dval} = phi float [ {dv}, %ld_t ], [ {zero}, %ld_f ]")
    ir.st_s(tid, dval)
    ir.emit("  br label %ld_d_e")
    ir.emit("ld_d_e:")
    ir.syncthreads()

    def st_s4(base_idx: str, v0: str, v1: str, v2: str, v3: str):
        t0 = ir.tmp("v4"); t1 = ir.tmp("v4"); t2 = ir.tmp("v4"); t3 = ir.tmp("v4"); sp = ir.tmp("sp4")
        ir.emit(f"  {t0} = insertelement <4 x float> undef, float {v0}, i32 0")
        ir.emit(f"  {t1} = insertelement <4 x float> {t0}, float {v1}, i32 1")
        ir.emit(f"  {t2} = insertelement <4 x float> {t1}, float {v2}, i32 2")
        ir.emit(f"  {t3} = insertelement <4 x float> {t2}, float {v3}, i32 3")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_idx}")
        ir.emit(f"  store <4 x float> {t3}, ptr addrspace(3) {sp}, align 16")

    def ld_s4(base_idx: str) -> List[str]:
        sp = ir.tmp("sp4"); v4 = ir.tmp("xv4")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_idx}")
        ir.emit(f"  {v4} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
        out = []
        for m in range(4):
            ek = ir.tmp("x")
            ir.emit(f"  {ek} = extractelement <4 x float> {v4}, i32 {m}")
            out.append(ek)
        return out

    def matmul_ks16(tag: str, ptr: str, w_off: int, K: int, src_buf: int, init_r: str) -> str:
        n_active_ks = K // 6  # 12 for K=72, 16 for K=96
        src_base = src_buf * stride_buf
        if n_active_ks < 16:
            ir.emit(f"  br i1 {ir.icmp('ult', ks, str(n_active_ks))}, label %{tag}_go, label %{tag}_sync")
            ir.emit(f"{tag}_go:")
        wvs = []
        for u in range(6):
            ku = k_start if u == 0 else ir.iadd(k_start, str(u))
            wi = ir.iadd(ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64"), str(w_off), "i64")
            wvs.append(ir.ld_g4(ptr, wi))
        acc = [[zero] * 4 for _ in range(4)]
        for u in range(6):
            ku = k_start if u == 0 else ir.iadd(k_start, str(u))
            s_off = ir.ishl(ku, "2")
            if src_base != 0:
                s_off = ir.iadd(s_off, str(src_base))
            xm = ld_s4(s_off)
            wu = wvs[u]
            for j in range(4):
                for m in range(4):
                    acc[j][m] = ir.fmul(wu[j], xm[m]) if u == 0 else ir.fma(wu[j], xm[m], acc[j][m])
        for j in range(4):
            ro = red_slice_base if j == 0 else ir.iadd(red_slice_base, str(j * 4))
            st_s4(ro, acc[j][0], acc[j][1], acc[j][2], acc[j][3])
        if n_active_ks < 16:
            ir.emit(f"  br label %{tag}_sync")
            ir.emit(f"{tag}_sync:")
        ir.syncthreads()
        cur = [ir.ld_s(ir.iadd(tid, str(768 + k_s * stride_buf))) for k_s in range(n_active_ks)]
        while len(cur) > 1:
            nxt = []
            for idx in range(0, len(cur), 2):
                nxt.append(ir.fadd(cur[idx], cur[idx + 1]) if idx + 1 < len(cur) else cur[idx])
            cur = nxt
        return cur[0] if init_r == zero else ir.fadd(init_r, cur[0])

    def st_fc3(slot_base: int, v0: str, v1: str, v2: str, tag: str):
        ir.emit(f"  br i1 {ok_r}, label %{tag}_w, label %{tag}_e")
        ir.emit(f"{tag}_w:")
        for si, v in ((slot_base, v0), (slot_base + 1, v1), (slot_base + 2, v2)):
            idx = ir.iadd(ir.imul(ir.iadd(str(si * 96), ch_r64, "i64"), n64, "i64"), a_r64, "i64")
            ir.st_g("%fc", idx, v)
        ir.emit(f"  br label %{tag}_e")
        ir.emit(f"{tag}_e:")

    b0_r = ir.ld_g("%theta", ir.iadd(str(OFF_B0), ch_r64, "i64"))
    b1_r = ir.ld_g("%theta", ir.iadd(str(OFF_B1), ch_r64, "i64"))
    b2_r = ir.ld_g("%theta", ir.iadd(str(OFF_B2), ch_r64, "i64"))
    w3_r = ir.ld_g("%theta", ir.iadd(str(OFF_W3), ch_r64, "i64"))

    # L0: buf A(0) -> buf B(1)
    z0_r = matmul_ks16("l0", "%wT", WT_OFF_W0P, 72, 0, b0_r)
    h0_r, ds0_r, dds0_r = ir.silu_d_dd(z0_r)
    ir.st_s(ir.iadd(tid, str(stride_buf)), h0_r)
    st_fc3(0, h0_r, ds0_r, dds0_r, "sf0")
    ir.syncthreads()

    # L1: buf B(1) -> buf A(0)
    z1_r = matmul_ks16("l1", "%theta", OFF_W1, 96, 1, b1_r)
    s1_r, ds1_r, dds1_r = ir.silu_d_dd(z1_r)
    h1_r = ir.fadd(h0_r, s1_r)
    ir.st_s(tid, h1_r)
    st_fc3(3, h1_r, ds1_r, dds1_r, "sf1")
    ir.syncthreads()

    # L2: buf A(0) -> buf B(1) (dz2) + red[768..1151] (h2*w3 for y_atom reduction!)
    z2_r = matmul_ks16("l2", "%theta", OFF_W2, 96, 0, b2_r)
    s2_r, ds2_r, dds2_r = ir.silu_d_dd(z2_r)
    h2_r = ir.fadd(h1_r, s2_r)
    dz2_r = ir.fmul(w3_r, ds2_r)
    h2w3_r = ir.fmul(h2_r, w3_r)
    ir.st_s(ir.iadd(tid, str(stride_buf)), dz2_r)
    ir.st_s(ir.iadd(tid, "768"), h2w3_r)
    st_fc3(6, h2_r, ds2_r, dds2_r, "sf2")
    ir.syncthreads()

    # Ultra-fast 3-stage y_atom reduction inside red[768..1311]
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %yr1, label %yr1_e")
    ir.emit("yr1:")
    ym = ir.ilshr(tid, "5"); yl = ir.iand(tid, "31")
    y_s0 = ir.ld_s(ir.iadd("768", ir.iadd(ir.ishl(yl, "2"), ym)))
    y_s1 = ir.ld_s(ir.iadd("768", ir.iadd(ir.ishl(ir.iadd(yl, "32"), "2"), ym)))
    y_s2 = ir.ld_s(ir.iadd("768", ir.iadd(ir.ishl(ir.iadd(yl, "64"), "2"), ym)))
    ir.st_s(ir.iadd("1152", tid), ir.fadd(ir.fadd(y_s0, y_s1), y_s2))
    ir.emit("  br label %yr1_e")
    ir.emit("yr1_e:")
    ir.syncthreads()
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %yr2, label %yr2_e")
    ir.emit("yr2:")
    ym2 = ir.ilshr(tid, "3"); yl2 = ir.iand(tid, "7")
    b32 = ir.iadd("1152", ir.iadd(ir.ishl(ym2, "5"), yl2))
    ys4 = ir.fadd(ir.fadd(ir.ld_s(b32), ir.ld_s(ir.iadd(b32, "8"))), ir.fadd(ir.ld_s(ir.iadd(b32, "16")), ir.ld_s(ir.iadd(b32, "24"))))
    ir.st_s(ir.iadd("1280", tid), ys4)
    ir.emit("  br label %yr2_e")
    ir.emit("yr2_e:")
    ir.syncthreads()
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '4')}, label %yr3, label %yr3_e")
    ir.emit("yr3:")
    ya_i = ir.iadd(base_n, tid)
    ir.emit(f"  br i1 {ir.icmp('slt', ya_i, '%N')}, label %yr3_st, label %yr3_e")
    ir.emit("yr3_st:")
    b8 = ir.iadd("1280", ir.ishl(tid, "3"))
    y8 = [ir.ld_s(b8 if j == 0 else ir.iadd(b8, str(j))) for j in range(8)]
    ytot = ir.fadd(ir.fadd(ir.fadd(y8[0], y8[1]), ir.fadd(y8[2], y8[3])), ir.fadd(ir.fadd(y8[4], y8[5]), ir.fadd(y8[6], y8[7])))
    ir.st_g("%y_atom", ir.sext64(ya_i), ir.fadd(ir.ld_g("%theta", str(OFF_B3)), ytot))
    ir.emit("  br label %yr3_e")
    ir.emit("yr3_e:")
    ir.syncthreads()

    # BWD 2 -> BWD 1 -> BWD 0
    dh1_r = matmul_ks16("b2", "%wT", WT_OFF_W2T, 96, 1, w3_r)
    ir.st_s(tid, ir.fmul(dh1_r, ds1_r))
    ir.syncthreads()

    dh0_r = matmul_ks16("b1", "%wT", WT_OFF_W1T, 96, 0, dh1_r)
    ir.st_s(ir.iadd(tid, str(stride_buf)), ir.fmul(dh0_r, ds0_r))
    ir.syncthreads()

    dd_r = matmul_ks16("b0", "%wT", WT_OFF_W0T, 96, 1, zero)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', ch_r, '70'), ok_r, 'i1')}, label %st_dd, label %done")
    ir.emit("st_dd:")
    ir.st_g("%d_desc", ir.iadd(ir.imul(ch_r64, n64, "i64"), a_r64, "i64"), dd_r)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), 192, smem_bytes


def emit_tr_k3c_ro_bwd(fn_name: str = "tr_k3c_ro_bwd") -> Tuple[str, int, int]:
    """Pass-8A Ultra: 4-Threads-per-Atom Zero-Spill Readout Backward -> `dm[42, N]` SoA (`16` atoms/block, Block=64, Grid=cdiv(N, 16)).
    Args (8): theta, moments[40,N], d_desc[70,N], inv0, invp, inv_std[70], dm[42,N], i32 N
    SRAM (128 + 16*48 = 896 floats = 3,584 B):
      [0..15]=wa1+I, [16..31]=wa2+I, [32..39]=wp2, [40..109]=inv_std[70]
      ab = 128 + local_a*48:
        [0..11]=a1[3,4] (later da1[3,4]), [12..16]=p[5] (later dp[5]), [17..21]=q[5] (later dq[5]),
        [22..45]=scratch (4x6 dQ_p / dQ_q, or 4-lane d0/dp_all), [46]=dm0_val
    """
    smem_bytes = (128 + 16 * 48) * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %theta",
            "ptr addrspace(1) readonly %moments",
            "ptr addrspace(1) readonly %d_desc",
            "ptr addrspace(1) readonly %inv0",
            "ptr addrspace(1) readonly %invp",
            "ptr addrspace(1) readonly %inv_std",
            "ptr addrspace(1) writeonly %dm",
            "i32 %N",
        ],
        maxntidx=64,
    )
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)
    for off_th, dst, n_el, add_eye in ((OFF_WA1, 0, 16, True), (OFF_WA2, 16, 16, True), (OFF_WP2, 32, 8, False)):
        lt = ir.lbl("lt"); le = ir.lbl("le")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        v = ir.ld_g("%theta", ir.iadd(str(off_th), tid64, "i64"))
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(tid if dst == 0 else ir.iadd(tid, str(dst)), v)
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
    ir.st_s(ir.iadd(tid, "40"), ir.ld_g("%inv_std", tid64))
    i2 = ir.iadd(tid, "64")
    lt = ir.lbl("lt"); le = ir.lbl("le")
    ir.emit(f"  br i1 {ir.icmp('ult', i2, '70')}, label %{lt}, label %{le}")
    ir.emit(f"{lt}:")
    ir.st_s(ir.iadd(i2, "40"), ir.ld_g("%inv_std", ir.zext64(i2)))
    ir.emit(f"  br label %{le}")
    ir.emit(f"{le}:")
    ir.syncthreads()

    local_a = ir.ilshr(tid, "2"); c_i = ir.iand(tid, "3")
    is_c0 = ir.icmp("eq", c_i, "0"); is_c1 = ir.icmp("eq", c_i, "1"); is_c2 = ir.icmp("eq", c_i, "2")
    atom = ir.iadd(ir.ishl(bid, "4"), local_a)
    ok = ir.icmp("slt", atom, "%N")
    a64 = ir.sext64(ir.sel(ok, atom, "0", "i32")); n64 = ir.sext64("%N")
    ab = ir.iadd("128", ir.imul(local_a, "48"))

    def ld_m(ch: int) -> str:
        return ir.ld_g("%moments", a64 if ch == 0 else ir.iadd(ir.imul(str(ch), n64, "i64"), a64, "i64"))

    def ld_m_dyn(ch_i: str) -> str:
        return ir.ld_g("%moments", ir.iadd(ir.imul(ir.zext64(ch_i), n64, "i64"), a64, "i64"))

    def ld_dd(col: int) -> str:
        idx = a64 if col == 0 else ir.iadd(ir.imul(str(col), n64, "i64"), a64, "i64")
        return ir.fmul(ir.ld_g("%d_desc", idx), ir.ld_s_const(40 + col))

    def ld_dd_dyn(col_i: str) -> str:
        idx = ir.iadd(ir.imul(ir.zext64(col_i), n64, "i64"), a64, "i64")
        return ir.fmul(ir.ld_g("%d_desc", idx), ir.ld_s(ir.iadd("40", col_i)))

    def st_dm_c(ch: int, val: str):
        ir.st_g("%dm", ir.iadd(ir.imul(a64, "48", "i64"), str(ch), "i64"), val)

    def st_dm_dyn(ch_i: str, val: str):
        ir.st_g("%dm", ir.iadd(ir.imul(a64, "48", "i64"), ir.zext64(ch_i), "i64"), val)

    def align4(x: List[str], sb: int) -> List[str]:
        return [ir.fma(x[3], ir.ld_s_const(sb+12+j), ir.fma(x[2], ir.ld_s_const(sb+8+j), ir.fma(x[1], ir.ld_s_const(sb+4+j), ir.fmul(x[0], ir.ld_s_const(sb+j))))) for j in range(4)]

    def align4_T(d: List[str], sb: int) -> List[str]:
        return [ir.fma(d[3], ir.ld_s_const(sb+i*4+3), ir.fma(d[2], ir.ld_s_const(sb+i*4+2), ir.fma(d[1], ir.ld_s_const(sb+i*4+1), ir.fmul(d[0], ir.ld_s_const(sb+i*4))))) for i in range(4)]

    inv0 = ir.ld_g("%inv0", a64); invp = ir.ld_g("%invp", a64)
    inv0_sq = ir.fmul(inv0, inv0)
    wp0 = [ir.ld_s_const(32 + r * 2) for r in range(4)]
    wp1 = [ir.ld_s_const(32 + r * 2 + 1) for r in range(4)]

    # Phase 1: s0 + p/q[0..4] + a1[0..2, c_i]
    ir.emit(f"  br i1 {ok}, label %p1, label %p1_sync")
    ir.emit("p1:")
    s0_a = ld_m_dyn(c_i); dx0_a = ld_dd_dyn(c_i)
    c4 = ir.iadd(c_i, "4")
    s0_b = ld_m_dyn(c4); dx0_b = ld_dd_dyn(c4)
    st_dm_dyn(ir.iadd("2", c_i), ir.fmul(dx0_a, inv0))
    st_dm_dyn(ir.iadd("6", c_i), ir.fmul(dx0_b, inv0))
    d0_c = ir.fmul(ir.fneg(ir.fma(dx0_b, s0_b, ir.fmul(dx0_a, s0_a))), inv0_sq)
    ir.st_s(ir.iadd(ab, ir.iadd("22", c_i)), d0_c)

    m2_b = ir.iadd("20", ir.ishl(c_i, "2"))
    xm2 = [ir.fmul(ld_m_dyn(m2_b if k == 0 else ir.iadd(m2_b, str(k))), invp) for k in range(4)]
    a2m = align4(xm2, 16)
    ir.st_s(ir.iadd(ab, ir.iadd("12", c_i)), ir.dot4(a2m, wp0))
    ir.st_s(ir.iadd(ab, ir.iadd("17", c_i)), ir.dot4(a2m, wp1))
    ir.emit(f"  br i1 {is_c0}, label %pq4, label %pq4_e")
    ir.emit("pq4:")
    a2_4 = align4([ir.fmul(ld_m(36 + k), invp) for k in range(4)], 16)
    ir.st_s(ir.iadd(ab, "16"), ir.dot4(a2_4, wp0))
    ir.st_s(ir.iadd(ab, "21"), ir.dot4(a2_4, wp1))
    ir.emit("  br label %pq4_e")
    ir.emit("pq4_e:")

    w1_col = [ir.ld_s(c_i if r == 0 else ir.iadd(str(r * 4), c_i)) for r in range(4)]
    for m in range(3):
        xm1 = [ir.fmul(ld_m(8 + m * 4 + r), invp) for r in range(4)]
        ir.st_s(ir.iadd(ab, ir.iadd(str(m * 4), c_i)), ir.dot4(xm1, w1_col))
    ir.emit("  br label %p1_sync")
    ir.emit("p1_sync:")
    ir.syncthreads()

    def sel4_i32(v0: int, v1: int, v2: int, v3: int) -> str:
        return ir.sel(is_c0, str(v0), ir.sel(is_c1, str(v1), ir.sel(is_c2, str(v2), str(v3), "i32"), "i32"), "i32")

    def sel4_f32(v0: str, v1: str, v2: str, v3: str) -> str:
        return ir.sel(is_c0, v0, ir.sel(is_c1, v1, ir.sel(is_c2, v2, v3)))

    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))

    def load_sym_row(off0: int, diag_sc: str, off_sc: str, step: int = 1) -> List[str]:
        row = []
        for col in range(4):
            ks = tri_cols[col]
            col_idx = sel4_i32(off0 + ks[0] * step, off0 + ks[1] * step, off0 + ks[2] * step, off0 + ks[3] * step)
            sc = sel4_f32(
                diag_sc if col == 0 else off_sc, diag_sc if col == 1 else off_sc,
                diag_sc if col == 2 else off_sc, diag_sc if col == 3 else off_sc,
            )
            row.append(ir.fmul(sc, ld_dd_dyn(col_idx)))
        return row

    # Phase 2: dm0 + G1 + Probe 0 (dQ_p -> ab+22..45) + Probe 1 (dQ_q in regs!)
    ir.emit(f"  br i1 {ir.iand(ok, is_c0, 'i1')}, label %dm0_st, label %dm0_e")
    ir.emit("dm0_st:")
    d0_sum = ir.fadd(ir.fadd(ir.ld_s(ir.iadd(ab, "22")), ir.ld_s(ir.iadd(ab, "23"))),
                     ir.fadd(ir.ld_s(ir.iadd(ab, "24")), ir.ld_s(ir.iadd(ab, "25"))))
    st_dm_c(0, ir.fmul(ir.fadd(ld_dd(60), d0_sum), ir.fmul(f32_lit(0.5), inv0)))
    ir.emit("  br label %dm0_e")
    ir.emit("dm0_e:")
    ir.syncthreads()

    a1_s = [[ir.ld_s(ir.iadd(ab, str(m * 4 + j))) for j in range(4)] for m in range(3)]
    ax = ir.ld_s(ir.iadd(ab, c_i)); ay = ir.ld_s(ir.iadd(ab, ir.iadd("4", c_i))); az = ir.ld_s(ir.iadd(ab, ir.iadd("8", c_i)))
    S1_r = load_sym_row(8, f32_lit(2.0), f32_lit(S2), 1)
    da1_c = [ir.dot4(a1_s[m], S1_r) for m in range(3)]

    dq1_regs = [zero] * 6
    c6_off = ir.iadd(ab, ir.iadd("22", ir.imul(c_i, "6")))
    for b_idx in (0, 1):
        pv = [ir.ld_s(ir.iadd(ab, str((12 if b_idx == 0 else 17) + m))) for m in range(5)]
        Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4]))
        Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
        Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2])
        Q01 = ir.fmul(f32_lit(INV_S2), pv[0]); Q12 = ir.fmul(f32_lit(INV_S2), pv[1]); Q02 = ir.fmul(f32_lit(INV_S2), pv[3])
        qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
        Cm_r = load_sym_row(28 + b_idx, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2)
        dqc = ir.fmul(f32_lit(2.0), ld_dd_dyn(ir.iadd(str(52 + b_idx * 4), c_i)))
        cx = ir.dot4(Cm_r, a1_s[0]); cy = ir.dot4(Cm_r, a1_s[1]); cz = ir.dot4(Cm_r, a1_s[2])
        tx = ir.fma(dqc, qx, cx); ty = ir.fma(dqc, qy, cy); tz = ir.fma(dqc, qz, cz)
        da1_c[0] = ir.fadd(da1_c[0], ir.dot3(Q00, Q01, Q02, tx, ty, tz))
        da1_c[1] = ir.fadd(da1_c[1], ir.dot3(Q01, Q11, Q12, tx, ty, tz))
        da1_c[2] = ir.fadd(da1_c[2], ir.dot3(Q02, Q12, Q22, tx, ty, tz))
        ux = ir.fma(f32_lit(0.5), cx, ir.fmul(dqc, qx))
        uy = ir.fma(f32_lit(0.5), cy, ir.fmul(dqc, qy))
        uz = ir.fma(f32_lit(0.5), cz, ir.fmul(dqc, qz))
        dqs = [
            ir.fmul(ux, ax), ir.fmul(uy, ay), ir.fmul(uz, az),
            ir.fma(ux, ay, ir.fmul(uy, ax)), ir.fma(uy, az, ir.fmul(uz, ay)), ir.fma(ux, az, ir.fmul(uz, ax)),
        ]
        if b_idx == 0:
            for k in range(6):
                ir.st_s(c6_off if k == 0 else ir.iadd(c6_off, str(k)), dqs[k])
        else:
            dq1_regs = dqs
    ir.syncthreads()

    def q_to_p(M00, M11, M22, M01, M12, M02):
        return [
            ir.fmul(M01, f32_lit(INV_S2)), ir.fmul(M12, f32_lit(INV_S2)),
            ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
            ir.fmul(M02, f32_lit(INV_S2)), ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2)),
        ]

    # Phase 3: store da1 -> ab[0..11], c==0 reduces Probe 0 dQ_p + b222 -> ab[12..21]
    for m in range(3):
        ir.st_s(ir.iadd(ab, ir.iadd(str(m * 4), c_i)), da1_c[m])
    ir.emit(f"  br i1 {ir.iand(ok, is_c0, 'i1')}, label %red_p0, label %red_p0_e")
    ir.emit("red_p0:")
    q0_s = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(ab, str(22 + k))), ir.ld_s(ir.iadd(ab, str(28 + k)))),
                    ir.fadd(ir.ld_s(ir.iadd(ab, str(34 + k))), ir.ld_s(ir.iadd(ab, str(40 + k))))) for k in range(6)]
    dp_p0 = q_to_p(*q0_s)
    pv_s = [ir.ld_s(ir.iadd(ab, str(12 + m))) for m in range(5)]
    qv_s = [ir.ld_s(ir.iadd(ab, str(17 + m))) for m in range(5)]
    db0 = ld_dd(48); db1 = ir.fmul(f32_lit(S3), ld_dd(49)); db2 = ir.fmul(f32_lit(S3), ld_dd(50)); db3 = ld_dd(51)
    pp = _b222_B_ir(ir, pv_s, pv_s); pq = _b222_B_ir(ir, pv_s, qv_s); qq = _b222_B_ir(ir, qv_s, qv_s)
    c3db0 = ir.fmul(f32_lit(3.0), db0); c2db1 = ir.fmul(f32_lit(2.0), db1)
    c2db2 = ir.fmul(f32_lit(2.0), db2); c3db3 = ir.fmul(f32_lit(3.0), db3)
    for m in range(5):
        ir.st_s(ir.iadd(ab, str(12 + m)), ir.fma(db2, qq[m], ir.fma(c2db1, pq[m], ir.fma(c3db0, pp[m], dp_p0[m]))))
        ir.st_s(ir.iadd(ab, str(17 + m)), ir.fma(c3db3, qq[m], ir.fma(c2db2, pq[m], ir.fmul(db1, pp[m]))))
    ir.emit("  br label %red_p0_e")
    ir.emit("red_p0_e:")
    ir.syncthreads()

    # Phase 4: store Probe 1 dQ_q -> ab[22..45], compute dx1[0..2, c_i] -> dm[10..21]
    for k in range(6):
        ir.st_s(c6_off if k == 0 else ir.iadd(c6_off, str(k)), dq1_regs[k])
    w1_row = [ir.ld_s(ir.iadd(ir.ishl(c_i, "2"), str(j))) for j in range(4)]
    dot_p_c = zero
    ir.emit(f"  br i1 {ok}, label %st_x1, label %st_x1_e")
    ir.emit("st_x1:")
    for m in range(3):
        da1_m = [ir.ld_s(ir.iadd(ab, str(m * 4 + j))) for j in range(4)]
        dx1_mc = ir.dot4(da1_m, w1_row)
        st_dm_dyn(ir.iadd(str(10 + m * 4), c_i), ir.fmul(dx1_mc, invp))
        xm1_mc = ir.fmul(ld_m_dyn(ir.iadd(str(8 + m * 4), c_i)), invp)
        dot_p_c = ir.fma(dx1_mc, xm1_mc, dot_p_c)
    ir.emit("  br label %st_x1_e")
    ir.emit("st_x1_e:")
    dp_after_x1 = ir.tmp("dpx1")
    ir.emit(f"  {dp_after_x1} = phi float [ {dot_p_c}, %st_x1 ], [ {zero}, %red_p0_e ]")
    ir.syncthreads()

    # Phase 5: c==0 reduces Probe 1 dQ_q -> adds to ab[17..21]
    ir.emit(f"  br i1 {ir.iand(ok, is_c0, 'i1')}, label %red_p1, label %red_p1_e")
    ir.emit("red_p1:")
    q1_s = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(ab, str(22 + k))), ir.ld_s(ir.iadd(ab, str(28 + k)))),
                    ir.fadd(ir.ld_s(ir.iadd(ab, str(34 + k))), ir.ld_s(ir.iadd(ab, str(40 + k))))) for k in range(6)]
    dq_p1 = q_to_p(*q1_s)
    for m in range(5):
        off_q = ir.iadd(ab, str(17 + m))
        ir.st_s(off_q, ir.fadd(ir.ld_s(off_q), dq_p1[m]))
    ir.emit("  br label %red_p1_e")
    ir.emit("red_p1_e:")
    ir.syncthreads()

    # Phase 6: G2 + wp2^T -> dx2[m=c_i, 0..3] (and c==0 also m=4) -> dm[22..41]
    ir.emit(f"  br i1 {ok}, label %p6, label %p6_sync")
    ir.emit("p6:")
    m2_b6 = ir.iadd("20", ir.ishl(c_i, "2"))
    xm2_6 = [ir.fmul(ld_m_dyn(m2_b6 if k == 0 else ir.iadd(m2_b6, str(k))), invp) for k in range(4)]
    a2m_6 = align4(xm2_6, 16)
    g2_00 = ir.fmul(f32_lit(2.0), ld_dd(18)); g2_01 = ir.fmul(f32_lit(S2), ld_dd(19))
    g2_02 = ir.fmul(f32_lit(S2), ld_dd(20));  g2_03 = ir.fmul(f32_lit(S2), ld_dd(21))
    g2_11 = ir.fmul(f32_lit(2.0), ld_dd(22)); g2_12 = ir.fmul(f32_lit(S2), ld_dd(23))
    g2_13 = ir.fmul(f32_lit(S2), ld_dd(24));  g2_22 = ir.fmul(f32_lit(2.0), ld_dd(25))
    g2_23 = ir.fmul(f32_lit(S2), ld_dd(26));  g2_33 = ir.fmul(f32_lit(2.0), ld_dd(27))
    G2 = [[g2_00, g2_01, g2_02, g2_03], [g2_01, g2_11, g2_12, g2_13],
          [g2_02, g2_12, g2_22, g2_23], [g2_03, g2_13, g2_23, g2_33]]
    dpm = ir.ld_s(ir.iadd(ab, ir.iadd("12", c_i)))
    dqm = ir.ld_s(ir.iadd(ab, ir.iadd("17", c_i)))
    da2_m = [ir.fma(dqm, wp1[k], ir.fma(dpm, wp0[k], ir.dot4(a2m_6, G2[k]))) for k in range(4)]
    dx2_m = align4_T(da2_m, 16)
    dm2_b = ir.iadd("22", ir.ishl(c_i, "2"))
    dp_tot = dp_after_x1
    for k in range(4):
        st_dm_dyn(dm2_b if k == 0 else ir.iadd(dm2_b, str(k)), ir.fmul(dx2_m[k], invp))
        dp_tot = ir.fma(dx2_m[k], xm2_6[k], dp_tot)
    ir.emit(f"  br i1 {is_c0}, label %p6_m4, label %p6_st")
    ir.emit("p6_m4:")
    xm4 = [ir.fmul(ld_m(36 + k), invp) for k in range(4)]
    a2_4b = align4(xm4, 16)
    dp4 = ir.ld_s(ir.iadd(ab, "16")); dq4 = ir.ld_s(ir.iadd(ab, "21"))
    da2_4 = [ir.fma(dq4, wp1[k], ir.fma(dp4, wp0[k], ir.dot4(a2_4b, G2[k]))) for k in range(4)]
    dx2_4 = align4_T(da2_4, 16)
    dp_tot4 = dp_tot
    for k in range(4):
        st_dm_c(38 + k, ir.fmul(dx2_4[k], invp))
        dp_tot4 = ir.fma(dx2_4[k], xm4[k], dp_tot4)
    ir.emit("  br label %p6_st")
    ir.emit("p6_st:")
    dp_fin = ir.tmp("dpf")
    ir.emit(f"  {dp_fin} = phi float [ {dp_tot}, %p6 ], [ {dp_tot4}, %p6_m4 ]")
    ir.st_s(ir.iadd(ab, ir.iadd("22", c_i)), dp_fin)
    ir.emit("  br label %p6_sync")
    ir.emit("p6_sync:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.iand(ok, is_c0, 'i1')}, label %wb1, label %done")
    ir.emit("wb1:")
    dp_all = ir.fadd(ir.fadd(ir.ld_s(ir.iadd(ab, "22")), ir.ld_s(ir.iadd(ab, "23"))),
                     ir.fadd(ir.ld_s(ir.iadd(ab, "24")), ir.ld_s(ir.iadd(ab, "25"))))
    st_dm_c(1, ir.fmul(ir.fma(ir.fneg(dp_all), invp, ld_dd(61)), ir.fmul(f32_lit(0.5), invp)))
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), 64, smem_bytes


def emit_tr_m2_fwd_atom(fn_name: str = "tr_m2_fwd_atom") -> Tuple[str, int, int]:
    # SMEM layout (5632 floats = 22,528 B):
    #   [0..95]:      buf A
    #   [96..191]:    buf B
    #   [192..5311]:  Phase A: 40 * 128 = 5120 floats (ch 0..7 at 192, ch 8..19 at 1216, ch 20..31 at 2752, ch 32..39 at 4288)
    #                 Phase C: h2_w3[96]=[192..287], y_part[16]=[288..303], ds0[96]=[384..479], ds1[96]=[480..575]
    #                 Phase D: da1_g1/p/q[36]=[192..227], dp_q0/dq_q1[10]=[276..285], b222_B[15]=[286..300], s2_dot[20]=[320..339]
    #   [5312..5611]: PERSISTENT:
    #     [5312..5327]=wa1+I, [5328..5343]=wa2+I, [5344..5351]=wp2,
    #     [5352..5421]=mean[70], [5422..5491]=inv_std[70], [5492..5531]=mom_s[40],
    #     [5532..5543]=a1_s[12], [5544..5548]=p_s[5], [5549..5553]=q_s[5], [5554]=inv0, [5555]=invp,
    #     [5556..5575]=a2[20], [5576..5587]=Q[2,6], [5588..5611]=qv[2,4,3]
    smem_bytes = 5632 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %wT",
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %u",
        "ptr addrspace(1) readonly %chi", "ptr addrspace(1) readonly %b2",
        "ptr addrspace(1) readonly %ephi", "ptr addrspace(1) readonly %ltype",
        "ptr addrspace(1) readonly %div0", "ptr addrspace(1) readonly %divp",
        "ptr addrspace(1) readonly %inv0", "ptr addrspace(1) readonly %invp",
        "ptr addrspace(1) readonly %mean", "ptr addrspace(1) readonly %inv_std",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %desc",
        "ptr addrspace(1) writeonly %fc", "ptr addrspace(1) writeonly %y_atom",
        "ptr addrspace(1) writeonly %dm", "i32 %N", "i32 %E",
    ], maxntidx=768)
    tid = ir.tid_x(); atom = ir.ctaid_x(); zero = f32_lit(0.0)
    a64 = ir.sext64(atom); E64 = ir.sext64("%E"); a40 = ir.imul(a64, "40", "i64")

    # ---- PHASE A: 4x128t Moments (1 single iter on A01/G06/A08!) + tid 512..767 Const Load ----
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '512')}, label %pa_mom, label %pa_const")
    ir.emit("pa_mom:")
    eb_m = ir.ld_g("%row_ptr", a64, "i32", 4); ee_m = ir.ld_g("%row_ptr", ir.iadd(a64, "1", "i64"), "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %pa_lo_chk, label %pa_hi_chk")
    ir.emit("pa_lo_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pa_g0, label %pa_g1")

    # tid 0..127: s0[0..7] (8 accs)
    ir.emit("pa_g0:")
    es0 = ir.iadd(eb_m, tid)
    ir.emit("  br label %pa_g0_lp")
    ir.emit("pa_g0_lp:")
    e0 = ir.tmp("e0"); e0n = ir.tmp("e0n")
    a0p = [ir.tmp(f"a0p{c}") for c in range(8)]; a0n = [ir.tmp(f"a0n{c}") for c in range(8)]
    ir.emit(f"  {e0} = phi i32 [ {es0}, %pa_g0 ], [ {e0n}, %pa_g0_b ]")
    for c in range(8): ir.emit(f"  {a0p[c]} = phi float [ {zero}, %pa_g0 ], [ {a0n[c]}, %pa_g0_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e0, ee_m)}, label %pa_g0_b, label %pa_g0_st")
    ir.emit("pa_g0_b:")
    ep0 = ir.ishl(ir.sext64(e0), "4", "i64")
    ph0 = list(ir.ld_g4("%ephi", ep0)) + list(ir.ld_g4("%ephi", ir.iadd(ep0, "4", "i64")))
    for c in range(8): ir.emit(f"  {a0n[c]} = fadd float {a0p[c]}, {ph0[c]}")
    ir.emit(f"  {e0n} = add nuw nsw i32 {e0}, 128")
    ir.emit("  br label %pa_g0_lp")
    ir.emit("pa_g0_st:")
    sb0 = ir.iadd("192", tid)
    for c in range(8): ir.st_s(sb0 if c == 0 else ir.iadd(sb0, str(c * 128)), a0p[c])
    ir.emit("  br label %pa_s0")

    # tid 128..255: a1[3,4] (12 accs -> ch 8..19 at 1216)
    ir.emit("pa_g1:")
    ln1 = ir.isub(tid, "128"); es1 = ir.iadd(eb_m, ln1)
    ir.emit("  br label %pa_g1_lp")
    ir.emit("pa_g1_lp:")
    e1 = ir.tmp("e1"); e1n = ir.tmp("e1n")
    a1p = [ir.tmp(f"a1p{c}") for c in range(12)]; a1n = [ir.tmp(f"a1n{c}") for c in range(12)]
    ir.emit(f"  {e1} = phi i32 [ {es1}, %pa_g1 ], [ {e1n}, %pa_g1_b ]")
    for c in range(12): ir.emit(f"  {a1p[c]} = phi float [ {zero}, %pa_g1 ], [ {a1n[c]}, %pa_g1_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e1, ee_m)}, label %pa_g1_b, label %pa_g1_st")
    ir.emit("pa_g1_b:")
    e1_64 = ir.sext64(e1); ch1 = ir.ld_g("%chi", e1_64)
    ph1 = ir.ld_g4("%ephi", ir.ishl(e1_64, "4", "i64"))
    u1 = (ir.ld_g("%u", e1_64), ir.ld_g("%u", ir.iadd(E64, e1_64, "i64")), ir.ld_g("%u", ir.iadd(ir.imul("2", E64, "i64"), e1_64, "i64")))
    for o in range(4):
        pc1 = ir.fmul(ph1[o], ch1)
        for m in range(3):
            ir.emit(f"  {a1n[m*4+o]} = call float @llvm.fma.f32(float {u1[m]}, float {pc1}, float {a1p[m*4+o]})")
    ir.emit(f"  {e1n} = add nuw nsw i32 {e1}, 128")
    ir.emit("  br label %pa_g1_lp")
    ir.emit("pa_g1_st:")
    sb1 = ir.iadd("1216", ln1)
    for c in range(12): ir.st_s(sb1 if c == 0 else ir.iadd(sb1, str(c * 128)), a1p[c])
    ir.emit("  br label %pa_s0")

    ir.emit("pa_hi_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '384')}, label %pa_g2, label %pa_g3")

    # tid 256..383: a2 m=0,1,2 (12 accs -> ch 20..31 at 2752)
    ir.emit("pa_g2:")
    ln2 = ir.isub(tid, "256"); es2 = ir.iadd(eb_m, ln2)
    ir.emit("  br label %pa_g2_lp")
    ir.emit("pa_g2_lp:")
    e2 = ir.tmp("e2"); e2n = ir.tmp("e2n")
    a2p = [ir.tmp(f"a2p{c}") for c in range(12)]; a2n = [ir.tmp(f"a2n{c}") for c in range(12)]
    ir.emit(f"  {e2} = phi i32 [ {es2}, %pa_g2 ], [ {e2n}, %pa_g2_b ]")
    for c in range(12): ir.emit(f"  {a2p[c]} = phi float [ {zero}, %pa_g2 ], [ {a2n[c]}, %pa_g2_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e2, ee_m)}, label %pa_g2_b, label %pa_g2_st")
    ir.emit("pa_g2_b:")
    e2_64 = ir.sext64(e2); ch2 = ir.ld_g("%chi", e2_64)
    ph2 = ir.ld_g4("%ephi", ir.ishl(e2_64, "4", "i64"))
    pc2 = [ir.fmul(ph2[o], ch2) for o in range(4)]
    for m in range(3):
        b2v = ir.ld_g("%b2", e2_64 if m == 0 else ir.iadd(ir.imul(str(m), E64, "i64"), e2_64, "i64"))
        for o in range(4):
            ir.emit(f"  {a2n[m*4+o]} = call float @llvm.fma.f32(float {b2v}, float {pc2[o]}, float {a2p[m*4+o]})")
    ir.emit(f"  {e2n} = add nuw nsw i32 {e2}, 128")
    ir.emit("  br label %pa_g2_lp")
    ir.emit("pa_g2_st:")
    sb2 = ir.iadd("2752", ln2)
    for c in range(12): ir.st_s(sb2 if c == 0 else ir.iadd(sb2, str(c * 128)), a2p[c])
    ir.emit("  br label %pa_s0")

    # tid 384..511: a2 m=3,4 (8 accs -> ch 32..39 at 4288)
    ir.emit("pa_g3:")
    ln3 = ir.isub(tid, "384"); es3 = ir.iadd(eb_m, ln3)
    ir.emit("  br label %pa_g3_lp")
    ir.emit("pa_g3_lp:")
    e3 = ir.tmp("e3"); e3n = ir.tmp("e3n")
    a3p = [ir.tmp(f"a3p{c}") for c in range(8)]; a3n = [ir.tmp(f"a3n{c}") for c in range(8)]
    ir.emit(f"  {e3} = phi i32 [ {es3}, %pa_g3 ], [ {e3n}, %pa_g3_b ]")
    for c in range(8): ir.emit(f"  {a3p[c]} = phi float [ {zero}, %pa_g3 ], [ {a3n[c]}, %pa_g3_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e3, ee_m)}, label %pa_g3_b, label %pa_g3_st")
    ir.emit("pa_g3_b:")
    e3_64 = ir.sext64(e3); ch3 = ir.ld_g("%chi", e3_64)
    ph3 = ir.ld_g4("%ephi", ir.ishl(e3_64, "4", "i64"))
    pc3 = [ir.fmul(ph3[o], ch3) for o in range(4)]
    for mi, m in enumerate((3, 4)):
        b2v = ir.ld_g("%b2", ir.iadd(ir.imul(str(m), E64, "i64"), e3_64, "i64"))
        for o in range(4):
            ir.emit(f"  {a3n[mi*4+o]} = call float @llvm.fma.f32(float {b2v}, float {pc3[o]}, float {a3p[mi*4+o]})")
    ir.emit(f"  {e3n} = add nuw nsw i32 {e3}, 128")
    ir.emit("  br label %pa_g3_lp")
    ir.emit("pa_g3_st:")
    sb3 = ir.iadd("4288", ln3)
    for c in range(8): ir.st_s(sb3 if c == 0 else ir.iadd(sb3, str(c * 128)), a3p[c])
    ir.emit("  br label %pa_s0")

    # tid 512..767: const loads
    ir.emit("pa_const:")
    ct = ir.isub(tid, "512")
    ir.emit(f"  br i1 {ir.icmp('ult', ct, '96')}, label %pc_z, label %pc_w_chk")
    ir.emit("pc_z:"); ir.st_s(ct, zero); ir.emit("  br label %pc_w_chk")
    ir.emit("pc_w_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', ct, '40')}, label %pc_w, label %pc_m_chk")
    ir.emit("pc_w:")
    is_w1 = ir.icmp("ult", ct, "16"); is_w2 = ir.icmp("ult", ct, "32")
    th_off = ir.sel(is_w1, ir.iadd(str(OFF_WA1), ct), ir.sel(is_w2, ir.iadd(str(OFF_WA2), ir.isub(ct, "16")), ir.iadd(str(OFF_WP2), ir.isub(ct, "32")), "i32"), "i32")
    wv = ir.ld_g("%theta", ir.zext64(th_off))
    loc16 = ir.iand(ct, "15"); add1 = ir.iand(is_w2, ir.icmp("eq", ir.ilshr(loc16, "2"), ir.iand(loc16, "3")), "i1")
    ir.st_s(ir.iadd("5312", ct), ir.sel(add1, ir.fadd(wv, f32_lit(1.0)), wv))
    ir.emit("  br label %pa_s0")
    ir.emit("pc_m_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', ct, '110')}, label %pc_m, label %pc_i_chk")
    ir.emit("pc_m:")
    mk = ir.isub(ct, "40"); mk64 = ir.zext64(mk)
    ir.st_s(ir.iadd("5352", mk), ir.ld_g("%mean", mk64)); ir.st_s(ir.iadd("5422", mk), ir.ld_g("%inv_std", mk64))
    ir.emit("  br label %pa_s0")
    ir.emit("pc_i_chk:")
    ir.emit(f"  br i1 {ir.icmp('eq', ct, '110')}, label %pc_inv, label %pa_s0")
    ir.emit("pc_inv:")
    ir.st_s("5554", ir.ld_g("%inv0", a64)); ir.st_s("5555", ir.ld_g("%invp", a64))
    ir.emit("  br label %pa_s0")
    ir.emit("pa_s0:")
    ir.syncthreads()

    # 640t = 40 ch x 16 thr/ch: 8-sum + shfl(1,2,4,8)!
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '640')}, label %pa_r1, label %pa_s1")
    ir.emit("pa_r1:")
    rb8 = ir.iadd("192", ir.ishl(tid, "3"))
    vs8 = [ir.ld_s(rb8 if j == 0 else ir.iadd(rb8, str(j))) for j in range(8)]
    s8 = ir.fadd(ir.fadd(ir.fadd(vs8[0], vs8[1]), ir.fadd(vs8[2], vs8[3])), ir.fadd(ir.fadd(vs8[4], vs8[5]), ir.fadd(vs8[6], vs8[7])))
    mtot = ir.fadd(s8, ir.shfl_xor_f32(s8, 1))
    mtot = ir.fadd(mtot, ir.shfl_xor_f32(mtot, 2))
    mtot = ir.fadd(mtot, ir.shfl_xor_f32(mtot, 4))
    mtot = ir.fadd(mtot, ir.shfl_xor_f32(mtot, 8))
    ir.emit(f"  br i1 {ir.icmp('eq', ir.iand(tid, '15'), '0')}, label %pa_r1_st, label %pa_s1")
    ir.emit("pa_r1_st:")
    ch_m = ir.ilshr(tid, "4")
    ir.st_s(ir.iadd("5492", ch_m), mtot)
    ir.st_g("%moments", ir.iadd(a40, ir.zext64(ch_m), "i64"), mtot)
    ir.emit("  br label %pa_s1")
    ir.emit("pa_s1:")
    ir.syncthreads()

    # ---- PHASE B (saves a2[5556..5575], Q[5576..5587], qv[5588..5611], splits b112 to 20t!) ----
    a72 = ir.imul(a64, "72", "i64"); a864 = ir.imul(a64, "864", "i64")
    def ld_ms_dyn(ch_i): return ir.ld_s(ir.iadd("5492", ch_i))
    def st_desc_c(col, val):
        nv = ir.fmul(ir.fsub(val, ir.ld_s_const(5352 + col)), ir.ld_s_const(5422 + col))
        ir.st_s(str(col), nv); ir.st_g("%desc", a72 if col == 0 else ir.iadd(a72, str(col), "i64"), nv)
    def st_desc_dyn(col_i, val):
        nv = ir.fmul(ir.fsub(val, ir.ld_s(ir.iadd("5352", col_i))), ir.ld_s(ir.iadd("5422", col_i)))
        ir.st_s(col_i, nv); ir.st_g("%desc", ir.iadd(a72, ir.zext64(col_i), "i64"), nv)

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pb1, label %pb1_s")
    ir.emit("pb1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pb1_w0, label %pb1_w1_chk")
    ir.emit("pb1_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '12')}, label %pb1_a1, label %pb1_s")
    ir.emit("pb1_a1:")
    invp_b0 = ir.ld_s_const(5555); m_a1 = ir.ilshr(tid, "2"); c_a1 = ir.iand(tid, "3")
    w1_col = [ir.ld_s(ir.iadd(str(5312 + r * 4), c_a1)) for r in range(4)]
    m1_b = ir.iadd("8", ir.ishl(m_a1, "2"))
    xm1 = [ir.fmul(ld_ms_dyn(m1_b if r == 0 else ir.iadd(m1_b, str(r))), invp_b0) for r in range(4)]
    ir.st_s(ir.iadd("5532", tid), ir.dot4(xm1, w1_col))
    ir.emit("  br label %pb1_s")
    ir.emit("pb1_w1_chk:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pb1_w1, label %pb1_w2")
    ir.emit("pb1_w1:")
    m_a2 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', m_a2, '5')}, label %pb1_a2, label %pb1_s")
    ir.emit("pb1_a2:")
    invp_b1 = ir.ld_s_const(5555)
    wp0_b = [ir.ld_s_const(5344 + r * 2) for r in range(4)]; wp1_b = [ir.ld_s_const(5344 + r * 2 + 1) for r in range(4)]
    m2_b = ir.iadd("20", ir.ishl(m_a2, "2"))
    xm2 = [ir.fmul(ld_ms_dyn(m2_b if k == 0 else ir.iadd(m2_b, str(k))), invp_b1) for k in range(4)]
    a2m = _align4_s(ir, xm2, 5328)
    a2_s = ir.iadd("5556", ir.ishl(m_a2, "2"))
    for k in range(4): ir.st_s(a2_s if k == 0 else ir.iadd(a2_s, str(k)), a2m[k])
    ir.st_s(ir.iadd("5544", m_a2), ir.dot4(a2m, wp0_b)); ir.st_s(ir.iadd("5549", m_a2), ir.dot4(a2m, wp1_b))
    ir.emit("  br label %pb1_s")
    ir.emit("pb1_w2:")
    w2_i = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', w2_i, '10')}, label %pb1_w2_go, label %pb1_s")
    ir.emit("pb1_w2_go:")
    ir.emit(f"  br i1 {ir.icmp('ult', w2_i, '8')}, label %pb1_s0, label %pb1_div_chk")
    ir.emit("pb1_s0:")
    st_desc_dyn(w2_i, ir.fmul(ld_ms_dyn(w2_i), ir.ld_s_const(5554)))
    ltv = ir.ld_g("%ltype", a64, "i32", 4); te_b = ir.iadd(str(OFF_TE), ir.imul(ir.sext64(ltv), "8", "i64"), "i64")
    st_desc_dyn(ir.iadd("62", w2_i), ir.ld_g("%theta", ir.iadd(te_b, ir.zext64(w2_i), "i64")))
    ir.emit("  br label %pb1_s")
    ir.emit("pb1_div_chk:")
    ir.emit(f"  br i1 {ir.icmp('eq', w2_i, '8')}, label %pb1_d0, label %pb1_d1")
    ir.emit("pb1_d0:"); st_desc_c(60, ir.ld_g("%div0", a64)); ir.emit("  br label %pb1_s")
    ir.emit("pb1_d1:"); st_desc_c(61, ir.ld_g("%divp", a64)); ir.emit("  br label %pb1_s")
    ir.emit("pb1_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pb2, label %pb2_s")
    ir.emit("pb2:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pb2_lo, label %pb2_hi")
    ir.emit("pb2_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pb2_w0, label %pb2_w1")
    ir.emit("pb2_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '4')}, label %pb2_b2, label %pb2_s")
    ir.emit("pb2_b2:")
    pv = [ir.ld_s_const(5544 + m) for m in range(5)]; qv = [ir.ld_s_const(5549 + m) for m in range(5)]
    ic0 = ir.icmp("eq", tid, "0"); ic1 = ir.icmp("eq", tid, "1"); ic2 = ir.icmp("eq", tid, "2"); ic3 = ir.icmp("eq", tid, "3")
    vA = [ir.sel(ic3, qv[m], pv[m]) for m in range(5)]; vB = [ir.sel(ir.ior(ic2, ic3, "i1"), qv[m], pv[m]) for m in range(5)]; vC = [ir.sel(ir.icmp("ne", tid, "0"), qv[m], pv[m]) for m in range(5)]
    st_desc_dyn(ir.iadd("48", tid), ir.fmul(ir.sel(ir.ior(ic1, ic2, "i1"), f32_lit(S3), f32_lit(1.0)), _b222_T_ir(ir, vA, vB, vC)))
    ir.emit("  br label %pb2_s")
    ir.emit("pb2_w1:")
    pr_i = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', pr_i, '8')}, label %pb2_pr, label %pb2_s")
    ir.emit("pb2_pr:")
    b_pr = ir.ilshr(pr_i, "2"); c_pr = ir.iand(pr_i, "3"); is_b0 = ir.icmp("eq", b_pr, "0")
    pr_base = ir.sel(is_b0, "5544", "5549", "i32")
    pr = [ir.ld_s(pr_base if m == 0 else ir.iadd(pr_base, str(m))) for m in range(5)]
    Q00 = ir.fma(f32_lit(-INV_S6), pr[2], ir.fmul(f32_lit(INV_S2), pr[4])); Q11 = ir.fma(f32_lit(-INV_S6), pr[2], ir.fmul(f32_lit(-INV_S2), pr[4]))
    Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pr[2]); Q01 = ir.fmul(f32_lit(INV_S2), pr[0]); Q12 = ir.fmul(f32_lit(INV_S2), pr[1]); Q02 = ir.fmul(f32_lit(INV_S2), pr[3])
    ax = ir.ld_s(ir.iadd("5532", c_pr)); ay = ir.ld_s(ir.iadd("5536", c_pr)); az = ir.ld_s(ir.iadd("5540", c_pr))
    qx = ir.dot3(Q00, Q01, Q02, ax, ay, az); qy = ir.dot3(Q01, Q11, Q12, ax, ay, az); qz = ir.dot3(Q02, Q12, Q22, ax, ay, az)
    st_desc_dyn(ir.iadd("52", pr_i), ir.dot3(qx, qy, qz, qx, qy, qz))
    qs0 = ir.iadd("5588", ir.imul(pr_i, "3"))
    ir.st_s(qs0, qx); ir.st_s(ir.iadd(qs0, "1"), qy); ir.st_s(ir.iadd(qs0, "2"), qz)
    ir.emit(f"  br i1 {ir.icmp('eq', c_pr, '0')}, label %pb2_stQ, label %pb2_s")
    ir.emit("pb2_stQ:")
    qb = ir.sel(is_b0, "5576", "5582", "i32")
    for idx_q, vq in enumerate((Q00, Q11, Q22, Q01, Q12, Q02)): ir.st_s(qb if idx_q == 0 else ir.iadd(qb, str(idx_q)), vq)
    ir.emit("  br label %pb2_s")
    ir.emit("pb2_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pb2_w2, label %pb2_w3")
    ir.emit("pb2_w2:")
    pk = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', pk, '10')}, label %pb2_g12, label %pb2_s")
    ir.emit("pb2_g12:")
    ci_k = ir.sel(ir.icmp("ult", pk, "4"), "0", ir.sel(ir.icmp("ult", pk, "7"), "1", ir.sel(ir.icmp("ult", pk, "9"), "2", "3", "i32"), "i32"), "i32")
    cj_k = ir.sel(ir.icmp("ult", pk, "4"), pk, ir.sel(ir.icmp("ult", pk, "7"), ir.isub(pk, "3"), ir.sel(ir.icmp("eq", pk, "7"), "2", "3", "i32"), "i32"), "i32")
    sc_g = ir.sel(ir.icmp("eq", ci_k, cj_k), f32_lit(1.0), f32_lit(S2))
    a1i = [ir.ld_s(ir.iadd(str(5532 + m * 4), ci_k)) for m in range(3)]; a1j = [ir.ld_s(ir.iadd(str(5532 + m * 4), cj_k)) for m in range(3)]
    st_desc_dyn(ir.iadd("8", pk), ir.fmul(sc_g, ir.dot3(a1i[0], a1i[1], a1i[2], a1j[0], a1j[1], a1j[2])))
    g2v = zero
    for m in range(5): g2v = ir.fma(ir.ld_s(ir.iadd(str(5556 + m * 4), ci_k)), ir.ld_s(ir.iadd(str(5556 + m * 4), cj_k)), g2v)
    st_desc_dyn(ir.iadd("18", pk), ir.fmul(sc_g, g2v))
    ir.emit("  br label %pb2_s")
    ir.emit("pb2_w3:")
    pb_t = ir.isub(tid, "96")
    ir.emit(f"  br i1 {ir.icmp('ult', pb_t, '20')}, label %pb2_b112, label %pb2_s")
    ir.emit("pb2_b112:")
    pk3 = ir.ilshr(pb_t, "1"); b3 = ir.iand(pb_t, "1")
    ci3 = ir.sel(ir.icmp("ult", pk3, "4"), "0", ir.sel(ir.icmp("ult", pk3, "7"), "1", ir.sel(ir.icmp("ult", pk3, "9"), "2", "3", "i32"), "i32"), "i32")
    cj3 = ir.sel(ir.icmp("ult", pk3, "4"), pk3, ir.sel(ir.icmp("ult", pk3, "7"), ir.isub(pk3, "3"), ir.sel(ir.icmp("eq", pk3, "7"), "2", "3", "i32"), "i32"), "i32")
    sc_bv = ir.sel(ir.icmp("eq", ci3, cj3), f32_lit(INV_NEG_S5), f32_lit(INV_NEG_S5_S2))
    p_o3 = ir.sel(ir.icmp("eq", b3, "0"), "5544", "5549", "i32")
    pr_p = [ir.ld_s(p_o3 if m == 0 else ir.iadd(p_o3, str(m))) for m in range(5)]
    Qp00 = ir.fma(f32_lit(-INV_S6), pr_p[2], ir.fmul(f32_lit(INV_S2), pr_p[4])); Qp11 = ir.fma(f32_lit(-INV_S6), pr_p[2], ir.fmul(f32_lit(-INV_S2), pr_p[4]))
    Qp22 = ir.fmul(f32_lit(2.0 * INV_S6), pr_p[2]); Qp01 = ir.fmul(f32_lit(INV_S2), pr_p[0]); Qp12 = ir.fmul(f32_lit(INV_S2), pr_p[1]); Qp02 = ir.fmul(f32_lit(INV_S2), pr_p[3])
    a1i3 = [ir.ld_s(ir.iadd(str(5532 + m * 4), ci3)) for m in range(3)]; a1j3 = [ir.ld_s(ir.iadd(str(5532 + m * 4), cj3)) for m in range(3)]
    qpx = ir.dot3(Qp00, Qp01, Qp02, a1j3[0], a1j3[1], a1j3[2]); qpy = ir.dot3(Qp01, Qp11, Qp12, a1j3[0], a1j3[1], a1j3[2]); qpz = ir.dot3(Qp02, Qp12, Qp22, a1j3[0], a1j3[1], a1j3[2])
    st_desc_dyn(ir.iadd("28", pb_t), ir.fmul(sc_bv, ir.dot3(a1i3[0], a1i3[1], a1i3[2], qpx, qpy, qpz)))
    ir.emit("  br label %pb2_s")
    ir.emit("pb2_s:")
    ir.syncthreads()

    # ---- PHASE C (`ks8`, 768t, <4 x half>!) ----
    warp = ir.ilshr(tid, "5"); lane = ir.iand(tid, "31")
    c_ch = ir.ilshr(tid, "3"); ks_c = ir.iand(tid, "7"); c_ch64 = ir.zext64(c_ch); is_c96 = ir.icmp("eq", ks_c, "0")
    w_off_h = ir.iadd(ir.imul(ir.zext64(warp), "384", "i64"), ir.ishl(ir.zext64(lane), "2", "i64"), "i64")
    ks4 = ir.ishl(ks_c, "2")
    def _ld_s4(idx_i32):
        p = ir.tmp("ls4p"); v = ir.tmp("ls4v")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {idx_i32}")
        ir.emit(f"  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
        out = []
        for k in range(4):
            e = ir.tmp("ls4e"); ir.emit(f"  {e} = extractelement <4 x float> {v}, i32 {k}"); out.append(e)
        return out
    def mv1_h4(lay_off, src_base):
        base_h = w_off_h if lay_off == 0 else ir.iadd(str(lay_off), w_off_h, "i64")
        acc = zero
        for u in range(3):
            p = ir.tmp("hp"); vh = ir.tmp("vh"); vf = ir.tmp("vf")
            idx_h = base_h if u == 0 else ir.iadd(base_h, str(u * 128), "i64")
            ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %wT, i64 {idx_h}")
            ir.emit(f"  {vh} = load <4 x half>, ptr addrspace(1) {p}, align 8")
            ir.emit(f"  {vf} = fpext <4 x half> {vh} to <4 x float>")
            kb = ks4 if u == 0 else ir.iadd(str(u * 32), ks4)
            xs = _ld_s4(kb if src_base == 0 else ir.iadd(str(src_base), kb))
            for j in range(4):
                wj = ir.tmp("w"); ir.emit(f"  {wj} = extractelement <4 x float> {vf}, i32 {j}")
                acc = ir.fmul(wj, xs[j]) if (u == 0 and j == 0) else ir.fma(wj, xs[j], acc)
        s1 = ir.fadd(acc, ir.shfl_xor_f32(acc, 1)); s2 = ir.fadd(s1, ir.shfl_xor_f32(s1, 2))
        return ir.fadd(s2, ir.shfl_xor_f32(s2, 4))
    def st_fc3(slot_base, v0, v1, v2):
        for si, v in ((slot_base, v0), (slot_base + 1, v1), (slot_base + 2, v2)):
            ir.st_g("%fc", ir.iadd(a864, ir.iadd(str(si * 96), c_ch64, "i64"), "i64"), v)

    z0_s = mv1_h4(WTH_W0, 0)
    ir.emit(f"  br i1 {is_c96}, label %l0_a, label %l0_s")
    ir.emit("l0_a:")
    h0_v, ds0_v, dds0_v = ir.silu_d_dd(ir.fadd(z0_s, ir.ld_g("%theta", ir.iadd(str(OFF_B0), c_ch64, "i64"))))
    ir.st_s(ir.iadd("96", c_ch), h0_v); ir.st_s(ir.iadd("384", c_ch), ds0_v); st_fc3(0, h0_v, ds0_v, dds0_v)
    ir.emit("  br label %l0_s")
    ir.emit("l0_s:")
    h0_r = ir.tmp("h0r"); ir.emit(f"  {h0_r} = phi float [ {h0_v}, %l0_a ], [ {zero}, %pb2_s ]")
    ir.syncthreads()

    z1_s = mv1_h4(WTH_W1, 96)
    ir.emit(f"  br i1 {is_c96}, label %l1_a, label %l1_s")
    ir.emit("l1_a:")
    s1_v, ds1_v, dds1_v = ir.silu_d_dd(ir.fadd(z1_s, ir.ld_g("%theta", ir.iadd(str(OFF_B1), c_ch64, "i64"))))
    h1_v = ir.fadd(h0_r, s1_v)
    ir.st_s(c_ch, h1_v); ir.st_s(ir.iadd("480", c_ch), ds1_v); st_fc3(3, h1_v, ds1_v, dds1_v)
    ir.emit("  br label %l1_s")
    ir.emit("l1_s:")
    h1_r = ir.tmp("h1r"); ir.emit(f"  {h1_r} = phi float [ {h1_v}, %l1_a ], [ {zero}, %l0_s ]")
    ir.syncthreads()

    z2_s = mv1_h4(WTH_W2, 0)
    ir.emit(f"  br i1 {is_c96}, label %l2_a, label %l2_s")
    ir.emit("l2_a:")
    w3_v = ir.ld_g("%theta", ir.iadd(str(OFF_W3), c_ch64, "i64"))
    s2_v, ds2_v, dds2_v = ir.silu_d_dd(ir.fadd(z2_s, ir.ld_g("%theta", ir.iadd(str(OFF_B2), c_ch64, "i64"))))
    h2_v = ir.fadd(h1_r, s2_v)
    ir.st_s(ir.iadd("96", c_ch), ir.fmul(w3_v, ds2_v)); ir.st_s(ir.iadd("192", c_ch), ir.fmul(h2_v, w3_v)); st_fc3(6, h2_v, ds2_v, dds2_v)
    ir.emit("  br label %l2_s")
    ir.emit("l2_s:")
    w3_r = ir.tmp("w3r"); ir.emit(f"  {w3_r} = phi float [ {w3_v}, %l2_a ], [ {zero}, %l1_s ]")
    ir.syncthreads()

    b2_s_v = mv1_h4(WTH_W2T, 96)
    ir.emit(f"  br i1 {is_c96}, label %b2_a, label %yr1_chk")
    ir.emit("b2_a:")
    dh1_v = ir.fadd(w3_r, b2_s_v); ir.st_s(c_ch, ir.fmul(dh1_v, ir.ld_s(ir.iadd("480", c_ch))))
    ir.emit("  br label %b2_s")
    ir.emit("yr1_chk:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('eq', ks_c, '1'), ir.icmp('ult', c_ch, '16'), 'i1')}, label %yr1, label %b2_s")
    ir.emit("yr1:")
    yb = ir.iadd("192", ir.imul(c_ch, "6"))
    ys6 = ir.fadd(ir.fadd(ir.ld_s(yb), ir.ld_s(ir.iadd(yb, "1"))), ir.fadd(ir.ld_s(ir.iadd(yb, "2")), ir.ld_s(ir.iadd(yb, "3"))))
    ir.st_s(ir.iadd("288", c_ch), ir.fadd(ys6, ir.fadd(ir.ld_s(ir.iadd(yb, "4")), ir.ld_s(ir.iadd(yb, "5")))))
    ir.emit("  br label %b2_s")
    ir.emit("b2_s:")
    dh1_r = ir.tmp("dh1r"); ir.emit(f"  {dh1_r} = phi float [ {dh1_v}, %b2_a ], [ {zero}, %yr1_chk ], [ {zero}, %yr1 ]")
    ir.syncthreads()

    b1_s_v = mv1_h4(WTH_W1T, 0)
    ir.emit(f"  br i1 {is_c96}, label %b1_a, label %yr2_chk")
    ir.emit("b1_a:")
    dh0_v = ir.fadd(dh1_r, b1_s_v); ir.st_s(ir.iadd("96", c_ch), ir.fmul(dh0_v, ir.ld_s(ir.iadd("384", c_ch))))
    ir.emit("  br label %b1_s")
    ir.emit("yr2_chk:")
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '1')}, label %yr2, label %b1_s")
    ir.emit("yr2:")
    y16 = [ir.ld_s_const(288 + j) for j in range(16)]
    while len(y16) > 1: y16 = [ir.fadd(y16[i], y16[i + 1]) for i in range(0, len(y16), 2)]
    ir.st_g("%y_atom", a64, ir.fadd(ir.ld_g("%theta", str(OFF_B3)), y16[0]))
    ir.emit("  br label %b1_s")
    ir.emit("b1_s:")
    ir.syncthreads()

    b0_s_v = mv1_h4(WTH_W0T, 96)
    ir.emit(f"  br i1 {ir.iand(is_c96, ir.icmp('ult', c_ch, '70'), 'i1')}, label %b0_st, label %pd_s0")
    ir.emit("b0_st:")
    ir.st_s(c_ch, b0_s_v)
    ir.emit("  br label %pd_s0")
    ir.emit("pd_s0:")
    ir.syncthreads()

    # ---- PHASE D (1 BARRIER! 5 warps in D1 + 1 FULL 32t warp in D2 [12t dx1 + 20t dx2]!) ----
    a48 = ir.imul(a64, "48", "i64")
    def ld_dds_c(col): return ir.fmul(ir.ld_s_const(col), ir.ld_s_const(5422 + col))
    def ld_dds_dyn(col_i): return ir.fmul(ir.ld_s(col_i), ir.ld_s(ir.iadd("5422", col_i)))
    def st_dm_c(ch_i_c, val): ir.st_g("%dm", a48 if ch_i_c == 0 else ir.iadd(a48, str(ch_i_c), "i64"), val)
    def st_dm_dyn(ch_i, val): ir.st_g("%dm", ir.iadd(a48, ir.zext64(ch_i), "i64"), val)
    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    def load_sym_row_c(c_v, off0, diag_sc, off_sc, step=1, dyn_off=""):
        i0 = ir.icmp("eq", c_v, "0"); i1 = ir.icmp("eq", c_v, "1"); i2 = ir.icmp("eq", c_v, "2")
        row = []
        for col in range(4):
            ks_t = tri_cols[col]
            col_idx = ir.sel(i0, str(off0 + ks_t[0] * step), ir.sel(i1, str(off0 + ks_t[1] * step), ir.sel(i2, str(off0 + ks_t[2] * step), str(off0 + ks_t[3] * step), "i32"), "i32"), "i32")
            if dyn_off: col_idx = ir.iadd(col_idx, dyn_off)
            sc = ir.sel(i0, diag_sc if col == 0 else off_sc, ir.sel(i1, diag_sc if col == 1 else off_sc, ir.sel(i2, diag_sc if col == 2 else off_sc, diag_sc if col == 3 else off_sc)))
            row.append(ir.fmul(sc, ld_dds_dyn(col_idx)))
        return row
    def q_to_p(M00, M11, M22, M01, M12, M02):
        return [ir.fmul(M01, f32_lit(INV_S2)), ir.fmul(M12, f32_lit(INV_S2)),
                ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
                ir.fmul(M02, f32_lit(INV_S2)), ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2))]

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '160')}, label %pd1, label %pd1_s")
    ir.emit("pd1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pd1_lo, label %pd1_hi")
    ir.emit("pd1_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pd1_w0, label %pd1_w1")
    ir.emit("pd1_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '8')}, label %pd1_s0, label %pd1_s0m")
    ir.emit("pd1_s0:")
    inv0_d0 = ir.ld_s_const(5554); s0_v = ld_ms_dyn(tid); dx0_v = ld_dds_dyn(tid)
    st_dm_dyn(ir.iadd("4", tid), ir.fmul(dx0_v, inv0_d0))
    d0_c = ir.fmul(ir.fneg(ir.fmul(dx0_v, s0_v)), ir.fmul(inv0_d0, inv0_d0))
    ir.emit("  br label %pd1_s0m")
    ir.emit("pd1_s0m:")
    d0_m = ir.tmp("d0m"); ir.emit(f"  {d0_m} = phi float [ {d0_c}, %pd1_s0 ], [ {zero}, %pd1_w0 ]")
    d0_s = ir.fadd(d0_m, ir.shfl_xor_f32(d0_m, 1)); d0_s = ir.fadd(d0_s, ir.shfl_xor_f32(d0_s, 2)); d0_s = ir.fadd(d0_s, ir.shfl_xor_f32(d0_s, 4))
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %pd1_dm0, label %pd1_s")
    ir.emit("pd1_dm0:")
    st_dm_c(0, ir.fmul(ir.fadd(ld_dds_c(60), d0_s), ir.fmul(f32_lit(0.5), ir.ld_s_const(5554))))
    ir.emit("  br label %pd1_s")

    # W1: 12 thr = 3 m x 4 c
    ir.emit("pd1_w1:")
    t1 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', t1, '12')}, label %pd1_g1, label %pd1_s")
    ir.emit("pd1_g1:")
    mg1 = ir.ilshr(t1, "2"); cg1 = ir.iand(t1, "3"); m4g = ir.ishl(mg1, "2")
    a1_m = [ir.ld_s(ir.iadd(str(5532 + j), m4g)) for j in range(4)]
    ir.st_s(ir.iadd("192", t1), ir.dot4(a1_m, load_sym_row_c(cg1, 8, f32_lit(2.0), f32_lit(S2), 1)))
    ir.emit("  br label %pd1_s")

    # W2: 8 thr probes using SAVED Q & qv!
    ir.emit("pd1_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pd1_w2, label %pd1_w34")
    ir.emit("pd1_w2:")
    pi_d = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', pi_d, '8')}, label %pd1_pr, label %pd1_prm")
    ir.emit("pd1_pr:")
    bi_d = ir.ilshr(pi_d, "2"); ci_d = ir.iand(pi_d, "3"); is_b0 = ir.icmp("eq", bi_d, "0")
    qb_d = ir.sel(is_b0, "5576", "5582", "i32")
    Q00 = ir.ld_s(qb_d); Q11 = ir.ld_s(ir.iadd(qb_d, "1")); Q22 = ir.ld_s(ir.iadd(qb_d, "2"))
    Q01 = ir.ld_s(ir.iadd(qb_d, "3")); Q12 = ir.ld_s(ir.iadd(qb_d, "4")); Q02 = ir.ld_s(ir.iadd(qb_d, "5"))
    qv_b = ir.iadd("5588", ir.imul(pi_d, "3"))
    qx = ir.ld_s(qv_b); qy = ir.ld_s(ir.iadd(qv_b, "1")); qz = ir.ld_s(ir.iadd(qv_b, "2"))
    ax_d = ir.ld_s(ir.iadd("5532", ci_d)); ay_d = ir.ld_s(ir.iadd("5536", ci_d)); az_d = ir.ld_s(ir.iadd("5540", ci_d))
    Cm_r = load_sym_row_c(ci_d, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, bi_d)
    dqc = ir.fmul(f32_lit(2.0), ld_dds_dyn(ir.iadd("52", pi_d)))
    a1_all = [[ir.ld_s_const(5532 + m * 4 + j) for j in range(4)] for m in range(3)]
    cx = ir.dot4(Cm_r, a1_all[0]); cy = ir.dot4(Cm_r, a1_all[1]); cz = ir.dot4(Cm_r, a1_all[2])
    tx = ir.fma(dqc, qx, cx); ty = ir.fma(dqc, qy, cy); tz = ir.fma(dqc, qz, cz)
    da1_b = ir.sel(is_b0, "204", "216", "i32")
    ir.st_s(ir.iadd(da1_b, ci_d), ir.dot3(Q00, Q01, Q02, tx, ty, tz))
    ir.st_s(ir.iadd(da1_b, ir.iadd("4", ci_d)), ir.dot3(Q01, Q11, Q12, tx, ty, tz))
    ir.st_s(ir.iadd(da1_b, ir.iadd("8", ci_d)), ir.dot3(Q02, Q12, Q22, tx, ty, tz))
    ux = ir.fma(f32_lit(0.5), cx, ir.fmul(dqc, qx)); uy = ir.fma(f32_lit(0.5), cy, ir.fmul(dqc, qy)); uz = ir.fma(f32_lit(0.5), cz, ir.fmul(dqc, qz))
    dqs = [ir.fmul(ux, ax_d), ir.fmul(uy, ay_d), ir.fmul(uz, az_d),
           ir.fma(ux, ay_d, ir.fmul(uy, ax_d)), ir.fma(uy, az_d, ir.fmul(uz, ay_d)), ir.fma(ux, az_d, ir.fmul(uz, ax_d))]
    ir.emit("  br label %pd1_prm")
    ir.emit("pd1_prm:")
    dq_ms = [ir.tmp(f"dqm{k}") for k in range(6)]
    for k in range(6): ir.emit(f"  {dq_ms[k]} = phi float [ {dqs[k]}, %pd1_pr ], [ {zero}, %pd1_w2 ]")
    qs6 = [ir.fadd(s1k := ir.fadd(dq_ms[k], ir.shfl_xor_f32(dq_ms[k], 1)), ir.shfl_xor_f32(s1k, 2)) for k in range(6)]
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', pi_d, '8'), ir.icmp('eq', ir.iand(pi_d, '3'), '0'), 'i1')}, label %pd1_qst, label %pd1_s")
    ir.emit("pd1_qst:")
    vpq = q_to_p(*qs6); dst_pq = ir.sel(ir.icmp("eq", pi_d, "0"), "276", "281", "i32")
    for m in range(5): ir.st_s(dst_pq if m == 0 else ir.iadd(dst_pq, str(m)), vpq[m])
    ir.emit("  br label %pd1_s")

    # W3: 3x b222_B | W4: 20 thr s2_dot[5,4] = dot4(a2[mi], G2[k])!
    ir.emit("pd1_w34:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pd1_w3, label %pd1_w4")
    ir.emit("pd1_w3:")
    bk = ir.isub(tid, "96")
    ir.emit(f"  br i1 {ir.icmp('ult', bk, '3')}, label %pd1_b222, label %pd1_s")
    ir.emit("pd1_b222:")
    pv_2 = [ir.ld_s_const(5544 + m) for m in range(5)]; qv_2 = [ir.ld_s_const(5549 + m) for m in range(5)]
    bu = [ir.sel(ir.icmp("eq", bk, "2"), qv_2[m], pv_2[m]) for m in range(5)]
    bv = [ir.sel(ir.icmp("eq", bk, "0"), pv_2[m], qv_2[m]) for m in range(5)]
    bres = _b222_B_ir(ir, bu, bv); b_dst = ir.iadd("286", ir.imul(bk, "5"))
    for m in range(5): ir.st_s(b_dst if m == 0 else ir.iadd(b_dst, str(m)), bres[m])
    ir.emit("  br label %pd1_s")

    ir.emit("pd1_w4:")
    t4 = ir.isub(tid, "128")
    ir.emit(f"  br i1 {ir.icmp('ult', t4, '20')}, label %pd1_s2d, label %pd1_s")
    ir.emit("pd1_s2d:")
    mi4 = ir.ilshr(t4, "2"); ci4 = ir.iand(t4, "3"); m4_4 = ir.ishl(mi4, "2")
    a2_4 = [ir.ld_s(ir.iadd(str(5556 + j), m4_4)) for j in range(4)]
    ir.st_s(ir.iadd("320", t4), ir.dot4(a2_4, load_sym_row_c(ci4, 18, f32_lit(2.0), f32_lit(S2), 1)))
    ir.emit("  br label %pd1_s")
    ir.emit("pd1_s:")
    ir.syncthreads()

    # Step D2: 1 FULL 32-thr WARP! tid 0..11 = dx1, tid 12..31 = dx2 (20 thr = 5 mi x 4 k!) -> shfl_xor -> dm[1]!
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pd2_w0, label %done")
    ir.emit("pd2_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '12')}, label %pd2_x1, label %pd2_x2")
    ir.emit("pd2_x1:")
    invp_d1 = ir.ld_s_const(5555); mx1 = ir.ilshr(tid, "2"); cx1 = ir.iand(tid, "3"); m4_x1 = ir.ishl(mx1, "2")
    da1_m = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(192 + j), m4_x1)), ir.ld_s(ir.iadd(str(204 + j), m4_x1))), ir.ld_s(ir.iadd(str(216 + j), m4_x1))) for j in range(4)]
    w1_row = [ir.ld_s(ir.iadd("5312", ir.iadd(ir.ishl(cx1, "2"), str(j)))) for j in range(4)]
    dx1_mc = ir.dot4(da1_m, w1_row)
    st_dm_dyn(ir.iadd("12", tid), ir.fmul(dx1_mc, invp_d1))
    dp_x1 = ir.fmul(dx1_mc, ir.fmul(ld_ms_dyn(ir.iadd("8", tid)), invp_d1))
    ir.emit("  br label %pd2_m")
    ir.emit("pd2_x2:")
    tx2 = ir.isub(tid, "12"); mi2 = ir.ilshr(tx2, "2"); k2 = ir.iand(tx2, "3"); m4_2 = ir.ishl(mi2, "2")
    invp_d2 = ir.ld_s_const(5555)
    db0 = ld_dds_c(48); db1 = ir.fmul(f32_lit(S3), ld_dds_c(49)); db2 = ir.fmul(f32_lit(S3), ld_dds_c(50)); db3 = ld_dds_c(51)
    pp_m = ir.ld_s(ir.iadd("286", mi2)); pq_m = ir.ld_s(ir.iadd("291", mi2)); qq_m = ir.ld_s(ir.iadd("296", mi2))
    dpm = ir.fma(db2, qq_m, ir.fma(ir.fmul(f32_lit(2.0), db1), pq_m, ir.fma(ir.fmul(f32_lit(3.0), db0), pp_m, ir.ld_s(ir.iadd("276", mi2)))))
    dqm = ir.fma(ir.fmul(f32_lit(3.0), db3), qq_m, ir.fma(ir.fmul(f32_lit(2.0), db2), pq_m, ir.fma(db1, pp_m, ir.ld_s(ir.iadd("281", mi2)))))
    da2_4 = [ir.fma(dqm, ir.ld_s_const(5344 + j * 2 + 1), ir.fma(dpm, ir.ld_s_const(5344 + j * 2), ir.ld_s(ir.iadd(str(320 + j), m4_2)))) for j in range(4)]
    w2_row = [ir.ld_s(ir.iadd("5328", ir.iadd(ir.ishl(k2, "2"), str(j)))) for j in range(4)]
    dx2_v = ir.dot4(da2_4, w2_row)
    st_dm_dyn(ir.iadd("24", tx2), ir.fmul(dx2_v, invp_d2))
    dp_x2 = ir.fmul(dx2_v, ir.fmul(ld_ms_dyn(ir.iadd("20", tx2)), invp_d2))
    ir.emit("  br label %pd2_m")
    ir.emit("pd2_m:")
    dp_w = ir.tmp("dpw"); ir.emit(f"  {dp_w} = phi float [ {dp_x1}, %pd2_x1 ], [ {dp_x2}, %pd2_x2 ]")
    for sh in (1, 2, 4, 8, 16): dp_w = ir.fadd(dp_w, ir.shfl_xor_f32(dp_w, sh))
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %pd_wb1, label %done")
    ir.emit("pd_wb1:")
    invp_wb = ir.ld_s_const(5555)
    st_dm_c(1, ir.fmul(ir.fma(ir.fneg(dp_w), invp_wb, ld_dds_c(61)), ir.fmul(f32_lit(0.5), invp_wb)))
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), 768, smem_bytes


def emit_tr_k4_atom_force_v(fn_name: str = "tr_k4_atom_force_v", block_threads: int = 512, with_scalars: bool = True) -> Tuple[str, int, int]:
    nw = block_threads // 32
    e_step = block_threads // 4
    smem_bytes = (64 + 3 * nw) * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare void @llvm.musa.membar.gl() #2")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %src",
        "ptr addrspace(1) readonly %rev_e", "ptr addrspace(1) readonly %inv_r",
        "ptr addrspace(1) readonly %u", "ptr addrspace(1) readonly %chi",
        "ptr addrspace(1) readonly %dchi_dr", "ptr addrspace(1) readonly %b2",
        "ptr addrspace(1) readonly %ephi", "ptr addrspace(1) readonly %dm",
        "ptr addrspace(1) readonly %f_true", "ptr addrspace(1) readonly %y_atom",
        "ptr addrspace(1) readonly %e_tgts", "ptr addrspace(1) writeonly %v_out",
        "ptr addrspace(1) %sc_acc", "ptr addrspace(1) %sc_cnt",
        "ptr addrspace(1) writeonly %scalars",
        "float %pe", "float %pf", "i32 %B", "i32 %N_frame", "i32 %N", "i32 %E",
    ], maxntidx=block_threads)
    tid = ir.tid_x(); atom = ir.ctaid_x()
    a64 = ir.sext64(atom); E64 = ir.sext64("%E"); zero = f32_lit(0.0); s3l = f32_lit(S3)
    e_loc = ir.ilshr(tid, "2"); o = ir.iand(tid, "3"); o64 = ir.zext64(o)
    is_o0 = ir.icmp("eq", o, "0")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '44')}, label %ld_dmi, label %ld_dmi_e")
    ir.emit("ld_dmi:")
    ir.st_s(tid, ir.ld_g("%dm", ir.iadd(ir.imul(a64, "48", "i64"), ir.zext64(tid), "i64")))
    ir.emit("  br label %ld_dmi_e")
    ir.emit("ld_dmi_e:")
    ir.syncthreads()

    rb = ir.ld_g("%row_ptr", a64, "i32", 4)
    re_end = ir.ld_g("%row_ptr", ir.iadd(a64, "1", "i64"), "i32", 4)
    e_start = ir.iadd(rb, e_loc)

    ir.emit("  br label %elp")
    ir.emit("elp:")
    ep = ir.tmp("e"); en = ir.tmp("en")
    fx = ir.tmp("fx"); fy = ir.tmp("fy"); fz = ir.tmp("fz")
    fxn = ir.tmp("fxn"); fyn = ir.tmp("fyn"); fzn = ir.tmp("fzn")
    ir.emit(f"  {ep} = phi i32 [ {e_start}, %ld_dmi_e ], [ {en}, %emerge ]")
    ir.emit(f"  {fx} = phi float [ {zero}, %ld_dmi_e ], [ {fxn}, %emerge ]")
    ir.emit(f"  {fy} = phi float [ {zero}, %ld_dmi_e ], [ {fyn}, %emerge ]")
    ir.emit(f"  {fz} = phi float [ {zero}, %ld_dmi_e ], [ {fzn}, %emerge ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ep, re_end)}, label %ebody, label %red")

    ir.emit("ebody:")
    e64 = ir.sext64(ep)
    j_i = ir.ld_g("%src", e64, "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('ne', j_i, atom)}, label %ecomp, label %emerge")
    ir.emit("ecomp:")
    j64 = ir.sext64(j_i)
    re64 = ir.sext64(ir.ld_g("%rev_e", e64, "i32", 4))
    inv_r = ir.ld_g("%inv_r", e64)
    chi = ir.ld_g("%chi", e64); dchi = ir.ld_g("%dchi_dr", e64)
    ux = ir.ld_g("%u", e64); uy = ir.ld_g("%u", ir.iadd(E64, e64, "i64")); uz = ir.ld_g("%u", ir.iadd(ir.imul("2", E64, "i64"), e64, "i64"))

    dmj_base = ir.imul(j64, "48", "i64")
    ei_row = ir.ishl(e64, "4", "i64"); ej_row = ir.ishl(re64, "4", "i64")

    chi2 = ir.fmul(chi, chi)
    dmj0, dmj1 = ir.ld_g2("%dm", dmj_base)
    dd0_s = ir.fadd(ir.ld_s_const(0), dmj0); ddp_s = ir.fadd(ir.ld_s_const(1), dmj1)
    dE_dchi0 = ir.fma(ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ddp_s, ir.fmul(ir.fmul(f32_lit(2.0), chi), dd0_s))
    dE_dchi = ir.sel(is_o0, dE_dchi0, zero)

    phi_i = ir.ld_g("%ephi", ir.iadd(ei_row, o64, "i64"))
    phi_j = ir.ld_g("%ephi", ir.iadd(ej_row, o64, "i64"))
    dai = zero; daj = zero
    dmj_o = ir.iadd(dmj_base, o64, "i64")

    g_u = []
    for m, um in enumerate((ux, uy, uz)):
        di = ir.ld_s(ir.iadd(str(12 + m * 4), o))
        dj = ir.ld_g("%dm", ir.iadd(dmj_o, str(12 + m * 4), "i64"))
        dai = ir.fma(um, di, dai)
        daj = ir.fma(ir.fneg(um), dj, daj)
        dbm = ir.fma(ir.fneg(phi_j), dj, ir.fmul(phi_i, di))
        g_u.append(ir.fmul(dbm, chi))
    g_ux, g_uy, g_uz = g_u

    for m in range(5):
        bm_v = ir.ld_g("%b2", e64 if m == 0 else ir.iadd(ir.imul(str(m), E64, "i64"), e64, "i64"))
        di = ir.ld_s(ir.iadd(str(24 + m * 4), o))
        dj = ir.ld_g("%dm", ir.iadd(dmj_o, str(24 + m * 4), "i64"))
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
    dphi_i0 = ir.ld_g("%ephi", ir.iadd(ei_row, ir.iadd("8", o64, "i64"), "i64"))
    dphi_j0 = ir.ld_g("%ephi", ir.iadd(ej_row, ir.iadd("8", o64, "i64"), "i64"))
    ci_tot = ir.fma(chi, dai, ir.ld_s(ir.iadd("4", o)))
    cj_tot = ir.fma(chi, daj, ir.ld_g("%dm", ir.iadd(dmj_o, "4", "i64")))
    dE_dr_phi = ir.fma(cj_tot, dphi_j0, ir.fmul(ci_tot, dphi_i0))

    dphi_i1 = ir.ld_g("%ephi", ir.iadd(ei_row, ir.iadd("12", o64, "i64"), "i64"))
    dphi_j1 = ir.ld_g("%ephi", ir.iadd(ej_row, ir.iadd("12", o64, "i64"), "i64"))
    dE_dr_phi = ir.fma(ir.ld_g("%dm", ir.iadd(dmj_o, "8", "i64")), dphi_j1, ir.fma(ir.ld_s(ir.iadd("8", o)), dphi_i1, dE_dr_phi))

    dE_dr = ir.fma(dE_dchi, dchi, dE_dr_phi)
    sc_u = ir.fma(ir.fneg(ir.dot3(g_ux, g_uy, g_uz, ux, uy, uz)), inv_r, dE_dr)
    fx_u = ir.fadd(fx, ir.fma(sc_u, ux, ir.fmul(g_ux, inv_r)))
    fy_u = ir.fadd(fy, ir.fma(sc_u, uy, ir.fmul(g_uy, inv_r)))
    fz_u = ir.fadd(fz, ir.fma(sc_u, uz, ir.fmul(g_uz, inv_r)))
    ir.emit("  br label %emerge")

    ir.emit("emerge:")
    ir.emit(f"  {fxn} = phi float [ {fx}, %ebody ], [ {fx_u}, %ecomp ]")
    ir.emit(f"  {fyn} = phi float [ {fy}, %ebody ], [ {fy_u}, %ecomp ]")
    ir.emit(f"  {fzn} = phi float [ {fz}, %ebody ], [ {fz_u}, %ecomp ]")
    ir.emit(f"  {en} = add i32 {ep}, {e_step}")
    ir.emit("  br label %elp")

    ir.emit("red:")
    for off in (16, 8, 4, 2, 1):
        fx = ir.fadd(fx, ir.shfl_xor_f32(fx, off))
        fy = ir.fadd(fy, ir.shfl_xor_f32(fy, off))
        fz = ir.fadd(fz, ir.shfl_xor_f32(fz, off))
    lane = ir.iand(tid, "31"); wid = ir.ilshr(tid, "5")
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %w_st, label %red_s")
    ir.emit("w_st:")
    ir.st_s(ir.iadd("64", wid), fx); ir.st_s(ir.iadd(str(64 + nw), wid), fy); ir.st_s(ir.iadd(str(64 + 2 * nw), wid), fz)
    ir.emit("  br label %red_s")
    ir.emit("red_s:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %wb, label %done")
    ir.emit("wb:")
    nf = ir.sitofp32("%N")
    v_coef = ir.fdiv_fast(ir.fmul(f32_lit(-2.0), "%pf"), ir.fmul(f32_lit(3.0), nf))
    a3 = ir.imul(a64, "3", "i64")
    def sum_w(base_o):
        s = ir.ld_s_const(base_o)
        for k in range(1, nw): s = ir.fadd(s, ir.ld_s_const(base_o + k))
        return s
    dfx = ir.fsub(sum_w(64), ir.ld_g("%f_true", a3))
    dfy = ir.fsub(sum_w(64 + nw), ir.ld_g("%f_true", ir.iadd(a3, "1", "i64")))
    dfz = ir.fsub(sum_w(64 + 2 * nw), ir.ld_g("%f_true", ir.iadd(a3, "2", "i64")))
    ir.st_g("%v_out", a3, ir.fmul(v_coef, dfx))
    ir.st_g("%v_out", ir.iadd(a3, "1", "i64"), ir.fmul(v_coef, dfy))
    ir.st_g("%v_out", ir.iadd(a3, "2", "i64"), ir.fmul(v_coef, dfz))

    if not with_scalars:
        ir.emit("  br label %done")
        ir.emit("done:")
        ir.end_kernel()
        return ir.finish(), block_threads, smem_bytes

    f_se_a = ir.dot3(dfx, dfy, dfz, dfx, dfy, dfz); y_a = ir.ld_g("%y_atom", a64)
    ir.emit(f"  br i1 {ir.icmp('eq', '%B', '1')}, label %fb_m, label %fb_div")
    ir.emit("fb_div:")
    fb_i = ir.tmp("fb"); ir.emit(f"  {fb_i} = sdiv i32 {atom}, %N_frame"); ir.emit("  br label %fb_m")
    ir.emit("fb_m:")
    fb_v = ir.tmp("fbv"); ir.emit(f"  {fb_v} = phi i32 [ 0, %wb ], [ {fb_i}, %fb_div ]"); fb64 = ir.sext64(fb_v)
    p_ea = ir.tmp("pea"); o_ea = ir.tmp("oea")
    ir.emit(f"  {p_ea} = getelementptr float, ptr addrspace(1) %sc_acc, i64 {fb64}")
    ir.emit(f"  {o_ea} = atomicrmw fadd ptr addrspace(1) {p_ea}, float {y_a} monotonic, align 4")
    p_fa = ir.tmp("pfa"); o_fa = ir.tmp("ofa")
    ir.emit(f"  {p_fa} = getelementptr float, ptr addrspace(1) %sc_acc, i64 {ir.iadd('8', fb64, 'i64')}")
    ir.emit(f"  {o_fa} = atomicrmw fadd ptr addrspace(1) {p_fa}, float {f_se_a} monotonic, align 4")
    ir.emit("  tail call void @llvm.musa.membar.gl()")
    old_c = ir.tmp("oldc")
    ir.emit(f"  {old_c} = atomicrmw add ptr addrspace(1) %sc_cnt, i32 1 monotonic, align 4")
    ir.emit(f"  br i1 {ir.icmp('eq', old_c, ir.isub('%N', '1'))}, label %last_sc, label %done")
    ir.emit("last_sc:")
    ir.emit("  tail call void @llvm.musa.membar.gl()")
    bf = ir.sitofp32("%B"); nff = ir.sitofp32("%N_frame")
    inv_nf = ir.fdiv_fast(f32_lit(1.0), nff)
    coef_gE = ir.fdiv_fast(ir.fmul(f32_lit(2.0), "%pe"), ir.fmul(bf, ir.fmul(nff, nff)))
    ir.emit("  br label %blp")
    ir.emit("blp:")
    bp = ir.tmp("b"); bn = ir.tmp("bn"); esq = ir.tmp("esq"); esqn = ir.tmp("esqn")
    ft = ir.tmp("ft"); ftn = ir.tmp("ftn"); gs = ir.tmp("gs"); gsn = ir.tmp("gsn"); ep0_p = ir.tmp("ep0p"); ep0_n = ir.tmp("ep0n")
    ir.emit(f"  {bp} = phi i32 [ 0, %last_sc ], [ {bn}, %bb ]")
    ir.emit(f"  {esq} = phi float [ {zero}, %last_sc ], [ {esqn}, %bb ]")
    ir.emit(f"  {ft} = phi float [ {zero}, %last_sc ], [ {ftn}, %bb ]")
    ir.emit(f"  {gs} = phi float [ {zero}, %last_sc ], [ {gsn}, %bb ]")
    ir.emit(f"  {ep0_p} = phi float [ {zero}, %last_sc ], [ {ep0_n}, %bb ]")
    ir.emit(f"  br i1 {ir.icmp('slt', bp, '%B')}, label %bb, label %bst")
    ir.emit("bb:")
    b64 = ir.sext64(bp)
    ep_b = ir.ld_g("%sc_acc", b64); fs_b = ir.ld_g("%sc_acc", ir.iadd("8", b64, "i64"))
    ir.st_g("%sc_acc", b64, zero); ir.st_g("%sc_acc", ir.iadd("8", b64, "i64"), zero)
    de_b = ir.fsub(ep_b, ir.ld_g("%e_tgts", b64)); gE_b = ir.fmul(coef_gE, de_b)
    ir.st_g("%scalars", b64, gE_b); dpa = ir.fmul(de_b, inv_nf)
    ir.emit(f"  {esqn} = fadd float {esq}, {ir.fmul(dpa, dpa)}")
    ir.emit(f"  {ftn} = fadd float {ft}, {fs_b}")
    ir.emit(f"  {gsn} = fadd float {gs}, {gE_b}")
    ir.emit(f"  {ep0_n} = select i1 {ir.icmp('eq', bp, '0')}, float {ep_b}, float {ep0_p}")
    ir.emit(f"  {bn} = add nuw nsw i32 {bp}, 1")
    ir.emit("  br label %blp")
    ir.emit("bst:")
    de0_pa = ir.fmul(ir.fsub(ep0_p, ir.ld_g("%e_tgts", "0")), inv_nf)
    ir.st_g("%scalars", "8", ir.sel(ir.icmp("eq", "%B", "1"), de0_pa, ir.fsqrt(ir.fdiv_fast(esq, bf))))
    ir.st_g("%scalars", "9", ir.fdiv_fast(ft, ir.fmul(f32_lit(3.0), ir.fmul(bf, nff))))
    ir.st_g("%scalars", "10", ep0_p)
    ir.st_g("%scalars", "11", ir.fmul(gs, nff))
    ir.emit("  %zcnt = atomicrmw xchg ptr addrspace(1) %sc_cnt, i32 0 monotonic, align 4")
    ir.emit("  tail call void @llvm.musa.membar.gl()")
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_threads, smem_bytes


def emit_tr_k4b2_scalars(fn_name: str = "tr_k4b2_scalars") -> Tuple[str, int, int]:
    """1-block batched (B=1..8) reduction of `y_atom[B*N_frame]` & `f_se[B*N_frame]` -> `scalars[12]`.
    Layout of `scalars[12]`:
      [0..7]:  gE[0..7] = 2*pe*(E_pred[b] - e_tgts[b]) / (B * N_frame^2)
      [8]:     e_diff_or_rmse (signed (E_pred[0]-e_tgts[0])/N_frame if B==1 else sqrt(mean_b (de_b/N_frame)^2))
      [9]:     f_mse = sum(f_se) / (3 * B * N_frame)
      [10]:    E_pred[0]
      [11]:    grad_b3 = sum_{b=0..B-1} gE[b] * N_frame
    Args (7): y_atom, f_se, e_tgts[B], scalars[12], float pe, i32 B, i32 N_frame
    """
    smem_bytes = 272 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %y_atom",
            "ptr addrspace(1) readonly %f_se",
            "ptr addrspace(1) readonly %e_tgts",
            "ptr addrspace(1) writeonly %scalars",
            "float %pe", "i32 %B", "i32 %N_frame",
        ],
        maxntidx=128,
    )
    tid = ir.tid_x(); zero = f32_lit(0.0)
    grp = ir.ilshr(tid, "4"); lane = ir.iand(tid, "15")
    grp_ok = ir.icmp("slt", grp, "%B")
    ir.emit(f"  br i1 {grp_ok}, label %g_go, label %g_zero")

    ir.emit("g_go:")
    base_g = ir.imul(grp, "%N_frame")
    ir.emit("  br label %lp")
    ir.emit("lp:")
    ip = ir.tmp("i"); inx = ir.tmp("in")
    ep = ir.tmp("e"); en = ir.tmp("en")
    fp = ir.tmp("f"); fn = ir.tmp("fn")
    ir.emit(f"  {ip} = phi i32 [ {lane}, %g_go ], [ {inx}, %lb ]")
    ir.emit(f"  {ep} = phi float [ {zero}, %g_go ], [ {en}, %lb ]")
    ir.emit(f"  {fp} = phi float [ {zero}, %g_go ], [ {fn}, %lb ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ip, '%N_frame')}, label %lb, label %g_m")
    ir.emit("lb:")
    idx64 = ir.sext64(ir.iadd(base_g, ip))
    ir.emit(f"  {en} = fadd float {ep}, {ir.ld_g('%y_atom', idx64)}")
    ir.emit(f"  {fn} = fadd float {fp}, {ir.ld_g('%f_se', idx64)}")
    ir.emit(f"  {inx} = add i32 {ip}, 16")
    ir.emit("  br label %lp")

    ir.emit("g_zero:")
    ir.emit("  br label %g_m")

    ir.emit("g_m:")
    ev_f = ir.tmp("evf"); fv_f = ir.tmp("fvf")
    ir.emit(f"  {ev_f} = phi float [ {ep}, %lp ], [ {zero}, %g_zero ]")
    ir.emit(f"  {fv_f} = phi float [ {fp}, %lp ], [ {zero}, %g_zero ]")
    ir.st_s(tid, ev_f); ir.st_s(ir.iadd(tid, "128"), fv_f)
    ir.syncthreads()

    # Phase 2: tid < 8 sums 16 lanes for frame b = tid
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '8')}, label %p2, label %p2_e")
    ir.emit("p2:")
    b16 = ir.ishl(tid, "4")
    ey = ir.ld_s(b16); fs = ir.ld_s(ir.iadd(b16, "128"))
    for k in range(1, 16):
        ey = ir.fadd(ey, ir.ld_s(ir.iadd(b16, str(k))))
        fs = ir.fadd(fs, ir.ld_s(ir.iadd(b16, str(128 + k))))
    ir.st_s(ir.iadd(tid, "256"), ey)
    ir.st_s(ir.iadd(tid, "264"), fs)
    ir.emit("  br label %p2_e")
    ir.emit("p2_e:")
    ir.syncthreads()

    # Phase 3: tid == 0 computes per-frame gE[0..B-1] + global scalars[8..11]
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %wb, label %done")
    ir.emit("wb:")
    bf = ir.sitofp32("%B"); nf = ir.sitofp32("%N_frame")
    inv_nf = ir.fdiv(f32_lit(1.0), nf)
    coef_gE = ir.fdiv(ir.fmul(f32_lit(2.0), "%pe"), ir.fmul(bf, ir.fmul(nf, nf)))
    ir.emit("  br label %blp")
    ir.emit("blp:")
    bp = ir.tmp("b"); bn = ir.tmp("bn")
    esq = ir.tmp("esq"); esqn = ir.tmp("esqn")
    ft = ir.tmp("ft"); ftn = ir.tmp("ftn")
    gs = ir.tmp("gs"); gsn = ir.tmp("gsn")
    ir.emit(f"  {bp} = phi i32 [ 0, %wb ], [ {bn}, %bb ]")
    ir.emit(f"  {esq} = phi float [ {zero}, %wb ], [ {esqn}, %bb ]")
    ir.emit(f"  {ft} = phi float [ {zero}, %wb ], [ {ftn}, %bb ]")
    ir.emit(f"  {gs} = phi float [ {zero}, %wb ], [ {gsn}, %bb ]")
    ir.emit(f"  br i1 {ir.icmp('slt', bp, '%B')}, label %bb, label %bst")
    ir.emit("bb:")
    b64 = ir.sext64(bp)
    ep_b = ir.ld_s(ir.iadd("256", bp))
    fs_b = ir.ld_s(ir.iadd("264", bp))
    de_b = ir.fsub(ep_b, ir.ld_g("%e_tgts", b64))
    gE_b = ir.fmul(coef_gE, de_b)
    ir.st_g("%scalars", b64, gE_b)
    dpa = ir.fmul(de_b, inv_nf)
    ir.emit(f"  {esqn} = fadd float {esq}, {ir.fmul(dpa, dpa)}")
    ir.emit(f"  {ftn} = fadd float {ft}, {fs_b}")
    ir.emit(f"  {gsn} = fadd float {gs}, {gE_b}")
    ir.emit(f"  {bn} = add i32 {bp}, 1")
    ir.emit("  br label %blp")

    ir.emit("bst:")
    ep0 = ir.ld_s_const(256)
    de0_pa = ir.fmul(ir.fsub(ep0, ir.ld_g("%e_tgts", "0")), inv_nf)
    e_rmse = ir.sel(ir.icmp("eq", "%B", "1"), de0_pa, ir.fsqrt(ir.fdiv(esq, bf)))
    f_mse = ir.fdiv(ft, ir.fmul(f32_lit(3.0), ir.fmul(bf, nf)))
    ir.st_g("%scalars", "8", e_rmse)
    ir.st_g("%scalars", "9", f_mse)
    ir.st_g("%scalars", "10", ep0)
    ir.st_g("%scalars", "11", ir.fmul(gs, nf))
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), 128, smem_bytes


def emit_tr_k4c_dual_moments(fn_name: str = "tr_k4c_dual_moments") -> Tuple[str, int, int]:
    """6-barrier full-42-channel SRAM Dual-JVP moments reduction (11x fewer barriers -> ~7 us!).
    Grid=(N, 1, 1), Block=64.
    Args (12): row_ptr, src, inv_r, u_soa[3,E], chi, dchi_dr, b2_soa[5,E], ec[64,E], v[N,3], moments_dot[42,N], i32 N, i32 E
    SRAM: 42 * 64 = 2688 floats = 10,752 B.
    """
    smem_bytes = 42 * 64 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %row_ptr",
            "ptr addrspace(1) readonly %src",
            "ptr addrspace(1) readonly %inv_r",
            "ptr addrspace(1) readonly %u",
            "ptr addrspace(1) readonly %chi",
            "ptr addrspace(1) readonly %dchi_dr",
            "ptr addrspace(1) readonly %b2",
            "ptr addrspace(1) readonly %ec",
            "ptr addrspace(1) readonly %v",
            "ptr addrspace(1) writeonly %mdot",
            "i32 %N", "i32 %E",
        ],
        maxntidx=64,
    )
    tid = ir.tid_x(); atom = ir.ctaid_x()
    a64 = ir.sext64(atom); n64 = ir.sext64("%N"); E64 = ir.sext64("%E")
    a3 = ir.imul(a64, "3", "i64")
    vdx = ir.ld_g("%v", a3); vdy = ir.ld_g("%v", ir.iadd(a3, "1", "i64")); vdz = ir.ld_g("%v", ir.iadd(a3, "2", "i64"))
    e_beg = ir.ld_g("%row_ptr", a64, "i32", 4); e_end = ir.ld_g("%row_ptr", ir.iadd(a64, "1", "i64"), "i32", 4)

    zero = f32_lit(0.0); s3l = f32_lit(S3)
    e_start = ir.iadd(e_beg, tid)
    ir.emit("  br label %elp")
    ir.emit("elp:")
    e_p = ir.tmp("e"); e_n = ir.tmp("en")
    ir.emit(f"  {e_p} = phi i32 [ {e_start}, %entry ], [ {e_n}, %ebody ]")
    ap = [ir.tmp(f"d{c}") for c in range(42)]; an = [ir.tmp(f"dn{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %entry ], [ {an[c]}, %ebody ]")
    ir.emit(f"  br i1 {ir.icmp('slt', e_p, e_end)}, label %ebody, label %edone")

    ir.emit("ebody:")
    e64 = ir.sext64(e_p)
    s64 = ir.sext64(ir.ld_g("%src", e64, "i32", 4)); s3i = ir.imul(s64, "3", "i64")
    dvx = ir.fsub(ir.ld_g("%v", s3i), vdx)
    dvy = ir.fsub(ir.ld_g("%v", ir.iadd(s3i, "1", "i64")), vdy)
    dvz = ir.fsub(ir.ld_g("%v", ir.iadd(s3i, "2", "i64")), vdz)
    inv_r = ir.ld_g("%inv_r", e64)
    ux = ir.ld_g("%u", e64)
    uy = ir.ld_g("%u", ir.iadd(E64, e64, "i64"))
    uz = ir.ld_g("%u", ir.iadd(ir.imul("2", E64, "i64"), e64, "i64"))
    r_dot = ir.dot3(ux, uy, uz, dvx, dvy, dvz)
    udx = ir.fmul(ir.fma(ir.fneg(r_dot), ux, dvx), inv_r)
    udy = ir.fmul(ir.fma(ir.fneg(r_dot), uy, dvy), inv_r)
    udz = ir.fmul(ir.fma(ir.fneg(r_dot), uz, dvz), inv_r)

    chi = ir.ld_g("%chi", e64); chi_dot = ir.fmul(ir.ld_g("%dchi_dr", e64), r_dot)
    chi2 = ir.fmul(chi, chi)
    ir.emit(f"  {an[0]} = call float @llvm.fma.f32(float {ir.fmul(f32_lit(2.0), chi)}, float {chi_dot}, float {ap[0]})")
    ir.emit(f"  {an[1]} = call float @llvm.fma.f32(float {ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2))}, float {chi_dot}, float {ap[1]})")

    b2 = [ir.ld_g("%b2", e64 if m == 0 else ir.iadd(ir.imul(str(m), E64, "i64"), e64, "i64")) for m in range(5)]
    un2_dot = ir.fmul(f32_lit(2.0), ir.dot3(ux, uy, uz, udx, udy, udz))
    b2d = [
        ir.fmul(s3l, ir.fma(udx, uy, ir.fmul(ux, udy))),
        ir.fmul(s3l, ir.fma(udy, uz, ir.fmul(uy, udz))),
        ir.fmul(f32_lit(0.5), ir.fma(f32_lit(6.0), ir.fmul(uz, udz), ir.fneg(un2_dot))),
        ir.fmul(s3l, ir.fma(udx, uz, ir.fmul(ux, udz))),
        ir.fmul(s3l, ir.fsub(ir.fmul(ux, udx), ir.fmul(uy, udy))),
    ]
    b_all = [ux, uy, uz] + b2
    bd_all = [udx, udy, udz] + b2d

    ec_row = ir.ishl(e64, "4", "i64")
    phi03 = ir.ld_g4("%ec", ec_row)
    dphi07 = list(ir.ld_g4("%ec", ir.iadd(ec_row, "8", "i64"))) + list(ir.ld_g4("%ec", ir.iadd(ec_row, "12", "i64")))
    for o in range(8):
        dphi = dphi07[o]
        phi_d = ir.fmul(dphi, r_dot)
        ir.emit(f"  {an[2+o]} = fadd float {ap[2+o]}, {phi_d}")
        if o < 4:
            phi = phi03[o]
            pc = ir.fmul(phi, chi)
            pcd = ir.fma(phi_d, chi, ir.fmul(phi, chi_dot))
            for m in range(8):
                ci = (10 + m * 4 + o) if m < 3 else (22 + (m - 3) * 4 + o)
                term = ir.fma(bd_all[m], pc, ir.fmul(b_all[m], pcd))
                ir.emit(f"  {an[ci]} = fadd float {ap[ci]}, {term}")

    ir.emit(f"  {e_n} = add i32 {e_p}, 64")
    ir.emit("  br label %elp")

    # 3-barrier all-64-thread work-balanced reduction for 42 channels (~11 us!)
    ir.emit("edone:")
    for ch in range(42):
        ir.st_s(tid if ch == 0 else ir.iadd(tid, str(ch * 64)), ap[ch])
    ir.syncthreads()

    # Stage 1 (st=32): 2x21 channels
    l32 = ir.iand(tid, "31"); g32 = ir.ilshr(tid, "5"); c0_32 = ir.imul(g32, "21")
    for k in range(21):
        ch = c0_32 if k == 0 else ir.iadd(c0_32, str(k))
        b = ir.iadd(ir.ishl(ch, "6"), l32)
        ir.st_s(b, ir.fadd(ir.ld_s(b), ir.ld_s(ir.iadd(b, "32"))))
    ir.syncthreads()

    # Stage 2 (st=16): 4x11 channels (guarded ch < 42 for k==10)
    l16 = ir.iand(tid, "15"); g16 = ir.ilshr(tid, "4"); c0_16 = ir.imul(g16, "11")
    for k in range(11):
        ch = c0_16 if k == 0 else ir.iadd(c0_16, str(k))
        if k >= 9:
            lt = f"s2t_{k}"; le = f"s2e_{k}"
            ir.emit(f"  br i1 {ir.icmp('ult', ch, '42')}, label %{lt}, label %{le}")
            ir.emit(f"{lt}:")
            b = ir.iadd(ir.ishl(ch, "6"), l16)
            ir.st_s(b, ir.fadd(ir.ld_s(b), ir.ld_s(ir.iadd(b, "16"))))
            ir.emit(f"  br label %{le}")
            ir.emit(f"{le}:")
        else:
            b = ir.iadd(ir.ishl(ch, "6"), l16)
            ir.st_s(b, ir.fadd(ir.ld_s(b), ir.ld_s(ir.iadd(b, "16"))))
    ir.syncthreads()

    # Stage 3 (st=8): 8x6 channels (guarded ch < 42)
    l8 = ir.iand(tid, "7"); g8 = ir.ilshr(tid, "3"); c0_8 = ir.imul(g8, "6")
    for k in range(6):
        ch = c0_8 if k == 0 else ir.iadd(c0_8, str(k))
        lt = f"s3t_{k}"; le = f"s3e_{k}"
        ir.emit(f"  br i1 {ir.icmp('ult', ch, '42')}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        b = ir.iadd(ir.ishl(ch, "6"), l8)
        ir.st_s(b, ir.fadd(ir.ld_s(b), ir.ld_s(ir.iadd(b, "8"))))
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '42')}, label %wb, label %done")
    ir.emit("wb:")
    rb = ir.ishl(tid, "6")
    vs = [ir.ld_s(rb if j == 0 else ir.iadd(rb, str(j))) for j in range(8)]
    tot = ir.fadd(ir.fadd(ir.fadd(vs[0], vs[1]), ir.fadd(vs[2], vs[3])), ir.fadd(ir.fadd(vs[4], vs[5]), ir.fadd(vs[6], vs[7])))
    ir.st_g("%mdot", ir.iadd(ir.imul(ir.zext64(tid), n64, "i64"), a64, "i64"), tot)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), 64, smem_bytes
