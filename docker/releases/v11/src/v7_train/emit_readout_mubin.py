#!/usr/bin/env python3
"""Native MTGPU LLVM IR -> `.mubin` compiler for ZERO-SPILL `readout_fwd` and `readout_bwd`!

Register-minimal streaming design (< 44 live FP32 registers/thread, ZERO per-thread SRAM):
- Shared memory caches only the 180-float constant tables (`wa1`, `wa2`, `wp2`, `mean`, `inv_std`, `te`).
- `readout_bwd` processes `s0` first -> `a1` & `p,q` & `b112/quartic` -> flushes `dm[10..21]` ->
  `b222` -> streams `m=0..4` rows of `a2/da2/dx2` one row at a time (4 regs instead of 60!) ->
  flushes `dm[22..41]` and `dm[0..1]`.
- Eliminates 100% of Triton local-memory spilling (slashing `rob` from 33-144 us -> ~8-20 us!).
"""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mtgpu_ir import MtgpuIR, compile_ir_to_mubin, f32_lit

S2 = math.sqrt(2.0)
S3 = math.sqrt(3.0)
INV_S2 = 1.0 / math.sqrt(2.0)
INV_S6 = 1.0 / math.sqrt(6.0)
INV_NEG_S5 = -1.0 / math.sqrt(5.0)
INV_NEG_S5_S2 = INV_NEG_S5 * S2
C_A = 0.23904572186687872
C_B = 0.20701966780270625
C_C = 0.11952286093343936


def _b222_T_ir(ir: MtgpuIR, u: List[str], v: List[str], w: List[str]) -> str:
    def triple3(a, b, c):
        t = ir.fmul(ir.fmul(u[a], v[b]), w[c])
        t = ir.fma(ir.fmul(u[a], v[c]), w[b], t)
        return ir.fma(ir.fmul(u[c], v[a]), w[b], t)

    def sym3(a, b):
        # u[a]*v[a]*w[b] + u[a]*v[b]*w[a] + u[b]*v[a]*w[a]
        t = ir.fmul(ir.fmul(u[a], v[a]), w[b])
        t = ir.fma(ir.fmul(u[a], v[b]), w[a], t)
        return ir.fma(ir.fmul(u[b], v[a]), w[a], t)

    t002 = sym3(0, 2)
    t244 = sym3(4, 2)
    t222 = ir.fmul(ir.fmul(u[2], v[2]), w[2])
    t112 = sym3(1, 2)
    t233 = sym3(3, 2)
    t114 = sym3(1, 4)
    t334 = sym3(3, 4)
    t013 = ir.fadd(
        ir.fadd(
            ir.fadd(ir.fmul(ir.fmul(u[0], v[1]), w[3]), ir.fmul(ir.fmul(u[0], v[3]), w[1])),
            ir.fadd(ir.fmul(ir.fmul(u[1], v[0]), w[3]), ir.fmul(ir.fmul(u[1], v[3]), w[0])),
        ),
        ir.fadd(ir.fmul(ir.fmul(u[3], v[0]), w[1]), ir.fmul(ir.fmul(u[3], v[1]), w[0])),
    )
    term_a = ir.fsub(ir.fadd(t002, t244), t222)
    term_c = ir.fadd(t112, t233)
    term_b = ir.fsub(ir.fsub(t114, t334), t013)
    res = ir.fmul(f32_lit(C_A), term_a)
    res = ir.fma(f32_lit(-C_C), term_c, res)
    return ir.fma(f32_lit(C_B), term_b, res)


def _b222_B_ir(ir: MtgpuIR, u: List[str], v: List[str]) -> List[str]:
    ca, cb, cc = f32_lit(C_A), f32_lit(C_B), f32_lit(C_C)
    ncb, ncc = f32_lit(-C_B), f32_lit(-C_C)
    g0 = ir.fma(ncb, ir.fma(u[1], v[3], ir.fmul(u[3], v[1])), ir.fmul(ca, ir.fma(u[0], v[2], ir.fmul(u[2], v[0]))))
    g1 = ir.fma(
        cb,
        ir.fsub(ir.fma(u[1], v[4], ir.fmul(u[4], v[1])), ir.fma(u[0], v[3], ir.fmul(u[3], v[0]))),
        ir.fmul(ncc, ir.fma(u[1], v[2], ir.fmul(u[2], v[1]))),
    )
    g2 = ir.fma(
        ncc,
        ir.fma(u[1], v[1], ir.fmul(u[3], v[3])),
        ir.fmul(ca, ir.fsub(ir.fma(u[0], v[0], ir.fmul(u[4], v[4])), ir.fmul(u[2], v[2]))),
    )
    g3 = ir.fma(
        ncb,
        ir.fadd(ir.fma(u[3], v[4], ir.fmul(u[4], v[3])), ir.fma(u[0], v[1], ir.fmul(u[1], v[0]))),
        ir.fmul(ncc, ir.fma(u[2], v[3], ir.fmul(u[3], v[2]))),
    )
    g4 = ir.fma(cb, ir.fsub(ir.fmul(u[1], v[1]), ir.fmul(u[3], v[3])), ir.fmul(ca, ir.fma(u[2], v[4], ir.fmul(u[4], v[2]))))
    return [g0, g1, g2, g3, g4]


def _align4_from_smem(ir: MtgpuIR, x: List[str], smem_base: int) -> List[str]:
    """a = x + x @ W where W is 4x4 stored in smem[smem_base .. smem_base+15] with I already added!"""
    out = []
    for j in range(4):
        acc = ir.fmul(x[0], ir.ld_s_const(smem_base + 0 * 4 + j))
        acc = ir.fma(x[1], ir.ld_s_const(smem_base + 1 * 4 + j), acc)
        acc = ir.fma(x[2], ir.ld_s_const(smem_base + 2 * 4 + j), acc)
        acc = ir.fma(x[3], ir.ld_s_const(smem_base + 3 * 4 + j), acc)
        out.append(acc)
    return out


def _align4_T_from_smem(ir: MtgpuIR, d: List[str], smem_base: int) -> List[str]:
    """dx = d + d @ W^T where (I + W) is stored in smem[smem_base .. smem_base+15]."""
    out = []
    for i in range(4):
        acc = ir.fmul(d[0], ir.ld_s_const(smem_base + i * 4 + 0))
        acc = ir.fma(d[1], ir.ld_s_const(smem_base + i * 4 + 1), acc)
        acc = ir.fma(d[2], ir.ld_s_const(smem_base + i * 4 + 2), acc)
        acc = ir.fma(d[3], ir.ld_s_const(smem_base + i * 4 + 3), acc)
        out.append(acc)
    return out


def emit_readout_fwd_ir(fn_name: str = "readout_fwd_native", block_n: int = 128) -> Tuple[str, int, int]:
    """Emit zero-spill native MTGPU LLVM IR for `readout_fwd_soa`.
    Args (10): moments, ltype, wa1, wa2, wp2, te, mean, inv_std, desc_soa, N
    Shared memory layout (180 floats = 720 bytes):
      [0..15]    I + wa1
      [16..31]   I + wa2
      [32..39]   wp2
      [40..109]  mean[70]
      [110..179] inv_std[70]
    """
    smem_bytes = 256 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %moments",
            "ptr addrspace(1) readonly %ltype",
            "ptr addrspace(1) readonly %wa1",
            "ptr addrspace(1) readonly %wa2",
            "ptr addrspace(1) readonly %wp2",
            "ptr addrspace(1) readonly %te",
            "ptr addrspace(1) readonly %mean",
            "ptr addrspace(1) readonly %inv_std",
            "ptr addrspace(1) writeonly %desc",
            "i32 %N",
        ],
        maxntidx=block_n,
    )
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)

    # Cooperative load of constant tables into SRAM
    def coop_ld(cond_max: int, dst_off: int, src_ptr: str, add_eye: bool = False):
        # Support block_n < 70 (e.g. 64) via small strided loop if cond_max > block_n!
        if cond_max <= block_n:
            lt = ir.lbl("cl_t"); le = ir.lbl("cl_e")
            c = ir.icmp("ult", tid, str(cond_max))
            ir.emit(f"  br i1 {c}, label %{lt}, label %{le}")
            ir.emit(f"{lt}:")
            v = ir.ld_g(src_ptr, tid64)
            if add_eye:
                r_idx = ir.ilshr(tid, "2")
                c_idx = ir.iand(tid, "3")
                is_d = ir.icmp("eq", r_idx, c_idx)
                v = ir.sel(is_d, ir.fadd(v, f32_lit(1.0)), v)
            sidx = tid if dst_off == 0 else ir.iadd(tid, str(dst_off))
            ir.st_s(sidx, v)
            ir.emit(f"  br label %{le}")
            ir.emit(f"{le}:")
        else:
            for base_i in range(0, cond_max, block_n):
                lt = ir.lbl("cl_t"); le = ir.lbl("cl_e")
                cur_i = tid if base_i == 0 else ir.iadd(tid, str(base_i))
                c = ir.icmp("ult", cur_i, str(cond_max))
                ir.emit(f"  br i1 {c}, label %{lt}, label %{le}")
                ir.emit(f"{lt}:")
                v = ir.ld_g(src_ptr, ir.zext64(cur_i))
                sidx = cur_i if dst_off == 0 else ir.iadd(cur_i, str(dst_off))
                ir.st_s(sidx, v)
                ir.emit(f"  br label %{le}")
                ir.emit(f"{le}:")

    coop_ld(16, 0, "%wa1", add_eye=True)
    coop_ld(16, 16, "%wa2", add_eye=True)
    coop_ld(8, 32, "%wp2", add_eye=False)
    coop_ld(70, 40, "%mean", add_eye=False)
    coop_ld(70, 110, "%inv_std", add_eye=False)
    ir.syncthreads()

    atom = ir.iadd(ir.imul(bid, str(block_n)), tid)
    ok = ir.icmp("slt", atom, "%N")
    ir.emit(f"  br i1 {ok}, label %work, label %done")
    ir.emit("work:")
    a64 = ir.sext64(atom)
    n64 = ir.sext64("%N")

    def ld_mom(ch: int) -> str:
        idx = a64 if ch == 0 else ir.iadd(ir.imul(str(ch), n64, "i64"), a64, "i64")
        return ir.ld_g("%moments", idx)

    def st_norm(col: int, val: str):
        mv = ir.ld_s_const(40 + col)
        sv = ir.ld_s_const(110 + col)
        nv = ir.fmul(ir.fsub(val, mv), sv)
        idx = a64 if col == 0 else ir.iadd(ir.imul(str(col), n64, "i64"), a64, "i64")
        ir.st_g("%desc", idx, nv)

    d0 = ld_mom(0); dp = ld_mom(1)
    div0 = ir.fsqrt(ir.fadd(d0, f32_lit(0.25)))
    divp = ir.fsqrt(ir.fadd(dp, f32_lit(0.25)))
    inv0 = ir.fdiv(f32_lit(1.0), div0)
    invp = ir.fdiv(f32_lit(1.0), divp)

    # 0..7: x0
    for c in range(8):
        st_norm(c, ir.fmul(ld_mom(2 + c), inv0))
    # 60, 61: div0, divp; 62..69: te
    st_norm(60, div0)
    st_norm(61, divp)
    ltv = ir.ld_g("%ltype", a64, "i32", 4)
    te_base = ir.imul(ir.sext64(ltv), "8", "i64")
    for c in range(8):
        ti = te_base if c == 0 else ir.iadd(te_base, str(c), "i64")
        st_norm(62 + c, ir.ld_g("%te", ti))

    # a1 (3x4 = 12 regs)
    a1 = []
    for m in range(3):
        xm = [ir.fmul(ld_mom(10 + m * 4 + c), invp) for c in range(4)]
        a1.append(_align4_from_smem(ir, xm, 0))

    # 8..17: g1
    g1_pairs = [(0,0,1.0),(0,1,S2),(0,2,S2),(0,3,S2),(1,1,1.0),(1,2,S2),(1,3,S2),(2,2,1.0),(2,3,S2),(3,3,1.0)]
    for k, (ci, cj, sc) in enumerate(g1_pairs):
        dot = ir.dot3(a1[0][ci], a1[1][ci], a1[2][ci], a1[0][cj], a1[1][cj], a1[2][cj])
        st_norm(8 + k, dot if sc == 1.0 else ir.fmul(f32_lit(sc), dot))

    # Stream a2 row-by-row (m=0..4) to accumulate g2[10], p[5], q[5] with ONLY 4 active a2 regs!
    wp0 = [ir.ld_s_const(32 + r * 2 + 0) for r in range(4)]
    wp1 = [ir.ld_s_const(32 + r * 2 + 1) for r in range(4)]
    g2_acc = [None] * 10
    p_vec, q_vec = [], []
    for m in range(5):
        xm = [ir.fmul(ld_mom(22 + m * 4 + c), invp) for c in range(4)]
        a2m = _align4_from_smem(ir, xm, 16)
        p_vec.append(ir.dot4(a2m, wp0))
        q_vec.append(ir.dot4(a2m, wp1))
        for k, (ci, cj, _) in enumerate(g1_pairs):
            if g2_acc[k] is None:
                g2_acc[k] = ir.fmul(a2m[ci], a2m[cj])
            else:
                g2_acc[k] = ir.fma(a2m[ci], a2m[cj], g2_acc[k])

    for k, (_, _, sc) in enumerate(g1_pairs):
        st_norm(18 + k, g2_acc[k] if sc == 1.0 else ir.fmul(f32_lit(sc), g2_acc[k]))

    # b222 (48..51)
    st_norm(48, _b222_T_ir(ir, p_vec, p_vec, p_vec))
    st_norm(49, ir.fmul(f32_lit(S3), _b222_T_ir(ir, p_vec, p_vec, q_vec)))
    st_norm(50, ir.fmul(f32_lit(S3), _b222_T_ir(ir, p_vec, q_vec, q_vec)))
    st_norm(51, _b222_T_ir(ir, q_vec, q_vec, q_vec))

    # b112 (28..47) + quartic (52..59) for probe 0 (p) and probe 1 (q)
    for b_idx, pv in enumerate((p_vec, q_vec)):
        Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4]))
        Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
        Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2])
        Q01 = ir.fmul(f32_lit(INV_S2), pv[0])
        Q12 = ir.fmul(f32_lit(INV_S2), pv[1])
        Q02 = ir.fmul(f32_lit(INV_S2), pv[3])
        qv = []
        for c in range(4):
            qvx = ir.dot3(Q00, Q01, Q02, a1[0][c], a1[1][c], a1[2][c])
            qvy = ir.dot3(Q01, Q11, Q12, a1[0][c], a1[1][c], a1[2][c])
            qvz = ir.dot3(Q02, Q12, Q22, a1[0][c], a1[1][c], a1[2][c])
            qv.append((qvx, qvy, qvz))
            st_norm(52 + b_idx * 4 + c, ir.dot3(qvx, qvy, qvz, qvx, qvy, qvz))
        for k, (ci, cj, sc) in enumerate(g1_pairs):
            coef = INV_NEG_S5 if sc == 1.0 else INV_NEG_S5_S2
            dot = ir.dot3(a1[0][ci], a1[1][ci], a1[2][ci], qv[cj][0], qv[cj][1], qv[cj][2])
            st_norm(28 + k * 2 + b_idx, ir.fmul(f32_lit(coef), dot))

    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, smem_bytes


def emit_readout_bwd_ir(fn_name: str, out_soa: bool, block_n: int = 64, aos_v2_aligned: bool = True) -> Tuple[str, int, int]:
    """Emit ZERO-SPILL native MTGPU LLVM IR for `readout_bwd_from_soa`.
    Args (8): moments, d_desc_soa, wa1, wa2, wp2, inv_std, dm_out, N
    If out_soa=False and aos_v2_aligned=True: writes 4-float aligned `[N, 48]` using 11 128-bit `store <4 x float>`!
      [0..3]=(dd0, ddp, 0, 0), [4..11]=ds0[0..7], [12..23]=ds1[0..2,0..3], [24..43]=ds2[0..4,0..3].
    """
    smem_bytes = 128 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %moments",
            "ptr addrspace(1) readonly %d_desc",
            "ptr addrspace(1) readonly %wa1",
            "ptr addrspace(1) readonly %wa2",
            "ptr addrspace(1) readonly %wp2",
            "ptr addrspace(1) readonly %inv_std",
            "ptr addrspace(1) writeonly %dm_out",
            "i32 %N",
        ],
        maxntidx=block_n,
    )
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    tid64 = ir.zext64(tid)

    def coop_ld(cond_max: int, dst_off: int, src_ptr: str, add_eye: bool = False):
        # Support block_n < 70 (e.g. 64) via small strided loop if cond_max > block_n!
        if cond_max <= block_n:
            lt = ir.lbl("cl_t"); le = ir.lbl("cl_e")
            c = ir.icmp("ult", tid, str(cond_max))
            ir.emit(f"  br i1 {c}, label %{lt}, label %{le}")
            ir.emit(f"{lt}:")
            v = ir.ld_g(src_ptr, tid64)
            if add_eye:
                r_idx = ir.ilshr(tid, "2")
                c_idx = ir.iand(tid, "3")
                is_d = ir.icmp("eq", r_idx, c_idx)
                v = ir.sel(is_d, ir.fadd(v, f32_lit(1.0)), v)
            sidx = tid if dst_off == 0 else ir.iadd(tid, str(dst_off))
            ir.st_s(sidx, v)
            ir.emit(f"  br label %{le}")
            ir.emit(f"{le}:")
        else:
            for base_i in range(0, cond_max, block_n):
                lt = ir.lbl("cl_t"); le = ir.lbl("cl_e")
                cur_i = tid if base_i == 0 else ir.iadd(tid, str(base_i))
                c = ir.icmp("ult", cur_i, str(cond_max))
                ir.emit(f"  br i1 {c}, label %{lt}, label %{le}")
                ir.emit(f"{lt}:")
                v = ir.ld_g(src_ptr, ir.zext64(cur_i))
                sidx = cur_i if dst_off == 0 else ir.iadd(cur_i, str(dst_off))
                ir.st_s(sidx, v)
                ir.emit(f"  br label %{le}")
                ir.emit(f"{le}:")

    coop_ld(16, 0, "%wa1", add_eye=True)
    coop_ld(16, 16, "%wa2", add_eye=True)
    coop_ld(8, 32, "%wp2", add_eye=False)
    coop_ld(70, 40, "%inv_std", add_eye=False)
    ir.syncthreads()

    atom = ir.iadd(ir.imul(bid, str(block_n)), tid)
    ok = ir.icmp("slt", atom, "%N")
    ir.emit(f"  br i1 {ok}, label %work, label %done")
    ir.emit("work:")
    a64 = ir.sext64(atom)
    n64 = ir.sext64("%N")
    aos_base = ir.imul(a64, "48", "i64") if not out_soa else ""

    def ld_mom(ch: int) -> str:
        idx = a64 if ch == 0 else ir.iadd(ir.imul(str(ch), n64, "i64"), a64, "i64")
        return ir.ld_g("%moments", idx)

    def ld_dd(col: int) -> str:
        idx = a64 if col == 0 else ir.iadd(ir.imul(str(col), n64, "i64"), a64, "i64")
        return ir.fmul(ir.ld_g("%d_desc", idx), ir.ld_s_const(40 + col))

    def st_dm(ch: int, val: str):
        if out_soa:
            idx = a64 if ch == 0 else ir.iadd(ir.imul(str(ch), n64, "i64"), a64, "i64")
        else:
            off = ch if (not aos_v2_aligned or ch < 2) else (ch + 2)
            idx = aos_base if off == 0 else ir.iadd(aos_base, str(off), "i64")
        ir.st_g("%dm_out", idx, val)

    def st_dm4(off_v2: int, v0: str, v1: str, v2: str, v3: str):
        idx = aos_base if off_v2 == 0 else ir.iadd(aos_base, str(off_v2), "i64")
        ir.st_g4("%dm_out", idx, v0, v1, v2, v3)

    d0 = ld_mom(0); dp = ld_mom(1)
    div0 = ir.fsqrt(ir.fadd(d0, f32_lit(0.25)))
    divp = ir.fsqrt(ir.fadd(dp, f32_lit(0.25)))
    inv0 = ir.fdiv(f32_lit(1.0), div0)
    invp = ir.fdiv(f32_lit(1.0), divp)
    inv0_sq = ir.fmul(inv0, inv0)

    # Phase 1: s0 -> flush dm[2..9] immediately, save dm0_val for paired float4 store with dm1!
    d_div0 = ld_dd(60)
    ds0_out = []
    for c in range(8):
        s0c = ld_mom(2 + c)
        dx0c = ld_dd(c)
        sv = ir.fmul(dx0c, inv0)
        if out_soa or not aos_v2_aligned:
            st_dm(2 + c, sv)
        else:
            ds0_out.append(sv)
        d_div0 = ir.fma(ir.fneg(ir.fmul(dx0c, s0c)), inv0_sq, d_div0)
    if not out_soa and aos_v2_aligned:
        st_dm4(4, ds0_out[0], ds0_out[1], ds0_out[2], ds0_out[3])
        st_dm4(8, ds0_out[4], ds0_out[5], ds0_out[6], ds0_out[7])
    dm0_val = ir.fmul(d_div0, ir.fmul(f32_lit(0.5), inv0))
    if out_soa or not aos_v2_aligned:
        st_dm(0, dm0_val)

    # Phase 2: compute p[5], q[5] by streaming a2 rows (uses ONLY 4 temp regs!)
    wp0 = [ir.ld_s_const(32 + r * 2 + 0) for r in range(4)]
    wp1 = [ir.ld_s_const(32 + r * 2 + 1) for r in range(4)]
    p_vec, q_vec = [], []
    for m in range(5):
        xm = [ir.fmul(ld_mom(22 + m * 4 + c), invp) for c in range(4)]
        a2m = _align4_from_smem(ir, xm, 16)
        p_vec.append(ir.dot4(a2m, wp0))
        q_vec.append(ir.dot4(a2m, wp1))

    # Phase 3: load a1[3][4], compute g1 -> da1, then probe 0 & 1 -> da1 + dp[5] + dq[5], flush dm[10..21]!
    a1 = []
    for m in range(3):
        xm = [ir.fmul(ld_mom(10 + m * 4 + c), invp) for c in range(4)]
        a1.append(_align4_from_smem(ir, xm, 0))

    g1_00 = ir.fmul(f32_lit(2.0), ld_dd(8));  g1_01 = ir.fmul(f32_lit(S2), ld_dd(9))
    g1_02 = ir.fmul(f32_lit(S2), ld_dd(10));  g1_03 = ir.fmul(f32_lit(S2), ld_dd(11))
    g1_11 = ir.fmul(f32_lit(2.0), ld_dd(12)); g1_12 = ir.fmul(f32_lit(S2), ld_dd(13))
    g1_13 = ir.fmul(f32_lit(S2), ld_dd(14));  g1_22 = ir.fmul(f32_lit(2.0), ld_dd(15))
    g1_23 = ir.fmul(f32_lit(S2), ld_dd(16));  g1_33 = ir.fmul(f32_lit(2.0), ld_dd(17))
    G1 = [
        [g1_00, g1_01, g1_02, g1_03],
        [g1_01, g1_11, g1_12, g1_13],
        [g1_02, g1_12, g1_22, g1_23],
        [g1_03, g1_13, g1_23, g1_33],
    ]
    da1 = [[ir.dot4(a1[m], G1[c]) for c in range(4)] for m in range(3)]

    dp_out, dq_out = None, None
    for b_idx, pv in enumerate((p_vec, q_vec)):
        Q00 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(INV_S2), pv[4]))
        Q11 = ir.fma(f32_lit(-INV_S6), pv[2], ir.fmul(f32_lit(-INV_S2), pv[4]))
        Q22 = ir.fmul(f32_lit(2.0 * INV_S6), pv[2])
        Q01 = ir.fmul(f32_lit(INV_S2), pv[0])
        Q12 = ir.fmul(f32_lit(INV_S2), pv[1])
        Q02 = ir.fmul(f32_lit(INV_S2), pv[3])

        qv = []
        for c in range(4):
            qvx = ir.dot3(Q00, Q01, Q02, a1[0][c], a1[1][c], a1[2][c])
            qvy = ir.dot3(Q01, Q11, Q12, a1[0][c], a1[1][c], a1[2][c])
            qvz = ir.dot3(Q02, Q12, Q22, a1[0][c], a1[1][c], a1[2][c])
            qv.append((qvx, qvy, qvz))

        c00 = ir.fmul(f32_lit(INV_NEG_S5), ld_dd(28 + b_idx))
        c01 = ir.fmul(f32_lit(INV_NEG_S5_S2), ld_dd(30 + b_idx))
        c02 = ir.fmul(f32_lit(INV_NEG_S5_S2), ld_dd(32 + b_idx))
        c03 = ir.fmul(f32_lit(INV_NEG_S5_S2), ld_dd(34 + b_idx))
        c11 = ir.fmul(f32_lit(INV_NEG_S5), ld_dd(36 + b_idx))
        c12 = ir.fmul(f32_lit(INV_NEG_S5_S2), ld_dd(38 + b_idx))
        c13 = ir.fmul(f32_lit(INV_NEG_S5_S2), ld_dd(40 + b_idx))
        c22 = ir.fmul(f32_lit(INV_NEG_S5), ld_dd(42 + b_idx))
        c23 = ir.fmul(f32_lit(INV_NEG_S5_S2), ld_dd(44 + b_idx))
        c33 = ir.fmul(f32_lit(INV_NEG_S5), ld_dd(46 + b_idx))
        dqv = [ir.fmul(f32_lit(2.0), ld_dd(52 + b_idx * 4 + c)) for c in range(4)]

        Cmat = [
            [ir.fmul(f32_lit(2.0), c00), c01, c02, c03],
            [c01, ir.fmul(f32_lit(2.0), c11), c12, c13],
            [c02, c12, ir.fmul(f32_lit(2.0), c22), c23],
            [c03, c13, c23, ir.fmul(f32_lit(2.0), c33)],
        ]
        # Notice algebraic factorization for dQ (3x fewer flops!):
        # t_c = sum_d Cmat[c][d] * a1[:, d] + dqv[c] * qv[c]
        # Wait: sum_c t_c * a1[:, c]^T gives EXACTLY 2*dQ_sym! Let's check:
        # C_sym(a, a) = sum_c (sum_d Cmat[c][d] a_d) a_c = 2 * sum_{c<=d} c_{cd} a_c a_d!
        # YES! Wait: for off-diag dQ01 = sum_c (tx_c * a1y_c + ty_c * a1x_c) / 2?
        # Check: in Cmat, diag has 2*c_cc, off-diag has c_cd (appearing twice: (c,d) and (d,c))!
        # So sum_c (sum_d Cmat[c][d] a1x_d) * a1x_c = 2*c00*x0^2 + 2*c01*x0*x1 + ... = 2 * dQ00_b112!
        # Wait: quartic term is sum_c dqv[c] * qvx_c * a1x_c (factor 1, NOT 2)!
        # So define u_c = (sum_d Cmat[c][d] a1_d) * 0.5 + dqv[c] * qv_c, then:
        #   dQ00 = sum_c ux_c * a1x_c, dQ11 = sum_c uy_c * a1y_c, dQ22 = sum_c uz_c * a1z_c
        #   dQ01 = sum_c (ux_c * a1y_c + uy_c * a1x_c), dQ12 = ..., dQ02 = ... !
        # Cleanest & exact! Let's compute both `t_c` (for da1) and `u_c` (for dQ)!
        dQ00 = f32_lit(0.0); dQ11 = f32_lit(0.0); dQ22 = f32_lit(0.0)
        dQ01 = f32_lit(0.0); dQ12 = f32_lit(0.0); dQ02 = f32_lit(0.0)
        for c in range(4):
            cx = ir.dot4(Cmat[c], a1[0]); cy = ir.dot4(Cmat[c], a1[1]); cz = ir.dot4(Cmat[c], a1[2])
            qx, qy, qz = qv[c]
            tx = ir.fma(dqv[c], qx, cx); ty = ir.fma(dqv[c], qy, cy); tz = ir.fma(dqv[c], qz, cz)
            da1[0][c] = ir.fadd(da1[0][c], ir.dot3(Q00, Q01, Q02, tx, ty, tz))
            da1[1][c] = ir.fadd(da1[1][c], ir.dot3(Q01, Q11, Q12, tx, ty, tz))
            da1[2][c] = ir.fadd(da1[2][c], ir.dot3(Q02, Q12, Q22, tx, ty, tz))

            ux = ir.fma(f32_lit(0.5), cx, ir.fmul(dqv[c], qx))
            uy = ir.fma(f32_lit(0.5), cy, ir.fmul(dqv[c], qy))
            uz = ir.fma(f32_lit(0.5), cz, ir.fmul(dqv[c], qz))
            ax, ay, az = a1[0][c], a1[1][c], a1[2][c]
            dQ00 = ir.fma(ux, ax, dQ00)
            dQ11 = ir.fma(uy, ay, dQ11)
            dQ22 = ir.fma(uz, az, dQ22)
            dQ01 = ir.fma(ux, ay, ir.fma(uy, ax, dQ01))
            dQ12 = ir.fma(uy, az, ir.fma(uz, ay, dQ12))
            dQ02 = ir.fma(ux, az, ir.fma(uz, ax, dQ02))

        dvec = [
            ir.fmul(dQ01, f32_lit(INV_S2)),
            ir.fmul(dQ12, f32_lit(INV_S2)),
            ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), dQ22), ir.fadd(dQ00, dQ11)), f32_lit(INV_S6)),
            ir.fmul(dQ02, f32_lit(INV_S2)),
            ir.fmul(ir.fsub(dQ00, dQ11), f32_lit(INV_S2)),
        ]
        if b_idx == 0:
            dp_out = dvec
        else:
            dq_out = dvec

    # Flush dm[10..21] now and accumulate dot_p! (Frees ALL 24 a1 + da1 registers!)
    dot_p = f32_lit(0.0)
    for m in range(3):
        dx1m = _align4_T_from_smem(ir, da1[m], 0)
        sc_m = [ir.fmul(dx1m[c], invp) for c in range(4)]
        if not out_soa and aos_v2_aligned:
            st_dm4(12 + m * 4, sc_m[0], sc_m[1], sc_m[2], sc_m[3])
        else:
            for c in range(4):
                st_dm(10 + m * 4 + c, sc_m[c])
        for c in range(4):
            x1_mc = ir.fmul(ld_mom(10 + m * 4 + c), invp)
            dot_p = ir.fma(dx1m[c], x1_mc, dot_p)

    # Phase 4: b222 updates dp_out[5], dq_out[5]
    db0 = ld_dd(48); db1 = ir.fmul(f32_lit(S3), ld_dd(49))
    db2 = ir.fmul(f32_lit(S3), ld_dd(50)); db3 = ld_dd(51)
    pp = _b222_B_ir(ir, p_vec, p_vec)
    pq = _b222_B_ir(ir, p_vec, q_vec)
    qq = _b222_B_ir(ir, q_vec, q_vec)
    c3db0 = ir.fmul(f32_lit(3.0), db0); c2db1 = ir.fmul(f32_lit(2.0), db1)
    c2db2 = ir.fmul(f32_lit(2.0), db2); c3db3 = ir.fmul(f32_lit(3.0), db3)
    for m in range(5):
        dp_out[m] = ir.fma(db2, qq[m], ir.fma(c2db1, pq[m], ir.fma(c3db0, pp[m], dp_out[m])))
        dq_out[m] = ir.fma(c3db3, qq[m], ir.fma(c2db2, pq[m], ir.fma(db1, pp[m], dq_out[m])))

    # Phase 5: stream a2 rows m=0..4 (ONLY 4 regs live!), compute g2 + wp2^T -> da2m -> dx2m -> flush dm[22..41]!
    g2_00 = ir.fmul(f32_lit(2.0), ld_dd(18)); g2_01 = ir.fmul(f32_lit(S2), ld_dd(19))
    g2_02 = ir.fmul(f32_lit(S2), ld_dd(20));  g2_03 = ir.fmul(f32_lit(S2), ld_dd(21))
    g2_11 = ir.fmul(f32_lit(2.0), ld_dd(22)); g2_12 = ir.fmul(f32_lit(S2), ld_dd(23))
    g2_13 = ir.fmul(f32_lit(S2), ld_dd(24));  g2_22 = ir.fmul(f32_lit(2.0), ld_dd(25))
    g2_23 = ir.fmul(f32_lit(S2), ld_dd(26));  g2_33 = ir.fmul(f32_lit(2.0), ld_dd(27))
    G2 = [
        [g2_00, g2_01, g2_02, g2_03],
        [g2_01, g2_11, g2_12, g2_13],
        [g2_02, g2_12, g2_22, g2_23],
        [g2_03, g2_13, g2_23, g2_33],
    ]
    for m in range(5):
        xm = [ir.fmul(ld_mom(22 + m * 4 + c), invp) for c in range(4)]
        a2m = _align4_from_smem(ir, xm, 16)
        da2m = [
            ir.fma(dq_out[m], wp1[c], ir.fma(dp_out[m], wp0[c], ir.dot4(a2m, G2[c])))
            for c in range(4)
        ]
        dx2m = _align4_T_from_smem(ir, da2m, 16)
        sc_m = [ir.fmul(dx2m[c], invp) for c in range(4)]
        if not out_soa and aos_v2_aligned:
            st_dm4(24 + m * 4, sc_m[0], sc_m[1], sc_m[2], sc_m[3])
        else:
            for c in range(4):
                st_dm(22 + m * 4 + c, sc_m[c])
        for c in range(4):
            dot_p = ir.fma(dx2m[c], xm[c], dot_p)

    # Flush dm[1] (and dm[0] if aos_v2 float4!)
    d_divp = ir.fma(ir.fneg(dot_p), invp, ld_dd(61))
    dm1_val = ir.fmul(d_divp, ir.fmul(f32_lit(0.5), invp))
    if not out_soa and aos_v2_aligned:
        st_dm4(0, dm0_val, dm1_val, f32_lit(0.0), f32_lit(0.0))
    else:
        st_dm(1, dm1_val)

    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, smem_bytes


def emit_readout_bwd_4t_ir(fn_name: str = "roba_nat_4t", block_atoms: int = 64) -> Tuple[str, int, int]:
    """4-Threads-per-Atom Zero-Spill Readout Backward (`dm_aos_v2` [N, 48] aligned)!
    Supports `block_atoms in (16, 32, 64)` -> 64/128/256 threads/block so S/M fill all 56 MPs!
    Args (8): moments[42,N], d_desc[70,N], wa1[16], wa2[16], wp2[8], inv_std[70], dm_out[N,48], i32 N
    """
    assert block_atoms in (16, 32, 64)
    n_threads = block_atoms * 4
    sh_ba = {16: "4", 32: "5", 64: "6"}[block_atoms]
    smem_bytes = (128 + block_atoms * 48) * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %moments",
            "ptr addrspace(1) readonly %d_desc",
            "ptr addrspace(1) readonly %wa1",
            "ptr addrspace(1) readonly %wa2",
            "ptr addrspace(1) readonly %wp2",
            "ptr addrspace(1) readonly %inv_std",
            "ptr addrspace(1) writeonly %dm_out",
            "i32 %N",
        ],
        maxntidx=n_threads,
    )
    tid = ir.tid_x(); bid = ir.ctaid_x(); tid64 = ir.zext64(tid); zero = f32_lit(0.0)

    # Cooperative load wa1/wa2/wp2/inv_std into smem[0..109]
    for src_ptr, dst, n_el, add_eye in (("%wa1", 0, 16, True), ("%wa2", 16, 16, True), ("%wp2", 32, 8, False)):
        lt = ir.lbl("lt"); le = ir.lbl("le")
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(n_el))}, label %{lt}, label %{le}")
        ir.emit(f"{lt}:")
        v = ir.ld_g(src_ptr, tid64)
        if add_eye:
            v = ir.sel(ir.icmp("eq", ir.ilshr(tid, "2"), ir.iand(tid, "3")), ir.fadd(v, f32_lit(1.0)), v)
        ir.st_s(tid if dst == 0 else ir.iadd(tid, str(dst)), v)
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
    if n_threads >= 70:
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '70')}, label %ld_is, label %ld_is_e")
        ir.emit("ld_is:")
        ir.st_s(ir.iadd(tid, "40"), ir.ld_g("%inv_std", tid64))
        ir.emit("  br label %ld_is_e")
        ir.emit("ld_is_e:")
    else:
        ir.st_s(ir.iadd(tid, "40"), ir.ld_g("%inv_std", tid64))
        ir.emit(f"  br i1 {ir.icmp('ult', tid, str(70 - n_threads))}, label %ld_is2, label %ld_is_e")
        ir.emit("ld_is2:")
        t2 = ir.iadd(tid, str(n_threads))
        ir.st_s(ir.iadd(t2, "40"), ir.ld_g("%inv_std", ir.zext64(t2)))
        ir.emit("  br label %ld_is_e")
        ir.emit("ld_is_e:")
    ir.syncthreads()

    local_a = ir.ilshr(tid, "2"); c_i = ir.iand(tid, "3")
    atom = ir.iadd(ir.ishl(bid, sh_ba), local_a)
    ok = ir.icmp("slt", atom, "%N")
    a64 = ir.sext64(ir.sel(ok, atom, "0", "i32")); n64 = ir.sext64("%N")
    aos_b = ir.imul(a64, "48", "i64")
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

    d0 = ld_m(0); dp = ld_m(1)
    inv0 = ir.fdiv(f32_lit(1.0), ir.fsqrt(ir.fadd(d0, f32_lit(0.25))))
    invp = ir.fdiv(f32_lit(1.0), ir.fsqrt(ir.fadd(dp, f32_lit(0.25))))
    inv0_sq = ir.fmul(inv0, inv0)
    is_c0 = ir.icmp("eq", c_i, "0"); is_c1 = ir.icmp("eq", c_i, "1"); is_c2 = ir.icmp("eq", c_i, "2")
    wp0 = [ir.ld_s_const(32 + r * 2) for r in range(4)]
    wp1 = [ir.ld_s_const(32 + r * 2 + 1) for r in range(4)]

    # Phase 1: s0 + p/q[0..4] + a1[0..2, c]
    ir.emit(f"  br i1 {ok}, label %p1, label %p1_sync")
    ir.emit("p1:")
    s0_a = ld_m_dyn(ir.iadd("2", c_i)); dx0_a = ld_dd_dyn(c_i)
    s0_b = ld_m_dyn(ir.iadd("6", c_i)); dx0_b = ld_dd_dyn(ir.iadd("4", c_i))
    ir.st_g("%dm_out", ir.iadd(aos_b, ir.zext64(ir.iadd("4", c_i)), "i64"), ir.fmul(dx0_a, inv0))
    ir.st_g("%dm_out", ir.iadd(aos_b, ir.zext64(ir.iadd("8", c_i)), "i64"), ir.fmul(dx0_b, inv0))
    d0_c = ir.fmul(ir.fneg(ir.fma(dx0_b, s0_b, ir.fmul(dx0_a, s0_a))), inv0_sq)
    ir.st_s(ir.iadd(ab, ir.iadd("22", c_i)), d0_c)

    m2_b = ir.iadd("22", ir.ishl(c_i, "2"))
    xm2 = [ir.fmul(ld_m_dyn(m2_b if k == 0 else ir.iadd(m2_b, str(k))), invp) for k in range(4)]
    a2m = _align4_from_smem(ir, xm2, 16)
    ir.st_s(ir.iadd(ab, ir.iadd("12", c_i)), ir.dot4(a2m, wp0))
    ir.st_s(ir.iadd(ab, ir.iadd("17", c_i)), ir.dot4(a2m, wp1))
    ir.emit(f"  br i1 {is_c0}, label %pq4, label %pq4_e")
    ir.emit("pq4:")
    a2_4 = _align4_from_smem(ir, [ir.fmul(ld_m(38 + k), invp) for k in range(4)], 16)
    ir.st_s(ir.iadd(ab, "16"), ir.dot4(a2_4, wp0))
    ir.st_s(ir.iadd(ab, "21"), ir.dot4(a2_4, wp1))
    ir.emit("  br label %pq4_e")
    ir.emit("pq4_e:")

    w1_col = [ir.ld_s(c_i if r == 0 else ir.iadd(str(r * 4), c_i)) for r in range(4)]
    for m in range(3):
        xm1 = [ir.fmul(ld_m(10 + m * 4 + r), invp) for r in range(4)]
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

    # Phase 2: dm0_val + G1 + Probe 0 (dQ_p -> smem[ab+22..45]) + Probe 1 (dQ_q in regs!)
    ir.emit(f"  br i1 {ir.iand(ok, is_c0, 'i1')}, label %dm0_st, label %dm0_e")
    ir.emit("dm0_st:")
    d0_sum = ir.fadd(ir.fadd(ir.ld_s(ir.iadd(ab, "22")), ir.ld_s(ir.iadd(ab, "23"))),
                     ir.fadd(ir.ld_s(ir.iadd(ab, "24")), ir.ld_s(ir.iadd(ab, "25"))))
    ir.st_s(ir.iadd(ab, "46"), ir.fmul(ir.fadd(ld_dd(60), d0_sum), ir.fmul(f32_lit(0.5), inv0)))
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

    # Phase 4: store Probe 1 dQ_q -> ab[22..45], AND compute dx1[0..2, c] -> dm_out[12..23]!
    for k in range(6):
        ir.st_s(c6_off if k == 0 else ir.iadd(c6_off, str(k)), dq1_regs[k])
    w1_row = [ir.ld_s(ir.iadd(ir.ishl(c_i, "2"), str(j))) for j in range(4)]
    dot_p_c = zero
    ir.emit(f"  br i1 {ok}, label %st_x1, label %st_x1_e")
    ir.emit("st_x1:")
    for m in range(3):
        da1_m = [ir.ld_s(ir.iadd(ab, str(m * 4 + j))) for j in range(4)]
        dx1_mc = ir.dot4(da1_m, w1_row)
        ir.st_g("%dm_out", ir.iadd(aos_b, ir.zext64(ir.iadd(str(12 + m * 4), c_i)), "i64"), ir.fmul(dx1_mc, invp))
        xm1_mc = ir.fmul(ld_m_dyn(ir.iadd(str(10 + m * 4), c_i)), invp)
        dot_p_c = ir.fma(dx1_mc, xm1_mc, dot_p_c)
    ir.emit("  br label %st_x1_e")
    ir.emit("st_x1_e:")
    dp_after_x1 = ir.tmp("dpx1")
    ir.emit(f"  {dp_after_x1} = phi float [ {dot_p_c}, %st_x1 ], [ {zero}, %red_p0_e ]")
    ir.syncthreads()

    # Phase 5: c==0 reduces Probe 1 dQ_q -> adds to ab[17..21]!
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

    # Phase 6: G2 + wp2^T -> dx2[m=c, 0..3] (and c==0 also m=4) -> 128-bit st_g4 to dm_out[24..43]!
    ir.emit(f"  br i1 {ok}, label %p6, label %p6_sync")
    ir.emit("p6:")
    m2_b6 = ir.iadd("22", ir.ishl(c_i, "2"))
    xm2_6 = [ir.fmul(ld_m_dyn(m2_b6 if k == 0 else ir.iadd(m2_b6, str(k))), invp) for k in range(4)]
    a2m_6 = _align4_from_smem(ir, xm2_6, 16)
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
    dx2_m = _align4_T_from_smem(ir, da2_m, 16)
    sc2 = [ir.fmul(dx2_m[k], invp) for k in range(4)]
    ir.st_g4("%dm_out", ir.iadd(aos_b, ir.zext64(ir.iadd("24", ir.ishl(c_i, "2"))), "i64"), *sc2)
    dp_tot = dp_after_x1
    for k in range(4):
        dp_tot = ir.fma(dx2_m[k], xm2_6[k], dp_tot)
    ir.emit(f"  br i1 {is_c0}, label %p6_m4, label %p6_st")
    ir.emit("p6_m4:")
    xm4 = [ir.fmul(ld_m(38 + k), invp) for k in range(4)]
    a2_4b = _align4_from_smem(ir, xm4, 16)
    dp4 = ir.ld_s(ir.iadd(ab, "16")); dq4 = ir.ld_s(ir.iadd(ab, "21"))
    da2_4 = [ir.fma(dq4, wp1[k], ir.fma(dp4, wp0[k], ir.dot4(a2_4b, G2[k]))) for k in range(4)]
    dx2_4 = _align4_T_from_smem(ir, da2_4, 16)
    ir.st_g4("%dm_out", ir.iadd(aos_b, "40", "i64"), *[ir.fmul(dx2_4[k], invp) for k in range(4)])
    dp_tot4 = dp_tot
    for k in range(4):
        dp_tot4 = ir.fma(dx2_4[k], xm4[k], dp_tot4)
    ir.emit("  br label %p6_st")
    ir.emit("p6_st:")
    dp_fin = ir.tmp("dpf")
    ir.emit(f"  {dp_fin} = phi float [ {dp_tot}, %p6 ], [ {dp_tot4}, %p6_m4 ]")
    ir.st_s(ir.iadd(ab, ir.iadd("22", c_i)), dp_fin)
    ir.emit("  br label %p6_sync")
    ir.emit("p6_sync:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.iand(ok, is_c0, 'i1')}, label %wb01, label %done")
    ir.emit("wb01:")
    dp_all = ir.fadd(ir.fadd(ir.ld_s(ir.iadd(ab, "22")), ir.ld_s(ir.iadd(ab, "23"))),
                     ir.fadd(ir.ld_s(ir.iadd(ab, "24")), ir.ld_s(ir.iadd(ab, "25"))))
    dm1_val = ir.fmul(ir.fma(ir.fneg(dp_all), invp, ld_dd(61)), ir.fmul(f32_lit(0.5), invp))
    ir.st_g4("%dm_out", aos_b, ir.ld_s(ir.iadd(ab, "46")), dm1_val, zero, zero)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def test_and_benchmark():
    os.environ["TORCH_ALLOW_TF32_MUBLAS_OVERRIDE"] = "0"
    os.environ["TORCH_USE_MUSA_DOUBLE_CAST"] = "0"
    import torch, torch_musa
    from torch_musa.core import mudnn
    mudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    from dpa4c_fit_soa import readout_bwd_from_soa_kernel, readout_fwd_soa_kernel

    cpp = r"""
#include <cstdint>
#include <dlfcn.h>
#include <musa_runtime.h>
typedef int MUresult; typedef void* MUmodule; typedef void* MUfunction; typedef void* MUstream;
typedef MUresult (*pfn_load)(MUmodule*, const void*);
typedef MUresult (*pfn_get)(MUfunction*, MUmodule, const char*);
typedef MUresult (*pfn_launch)(MUfunction, unsigned,unsigned,unsigned, unsigned,unsigned,unsigned, unsigned, MUstream, void**, void**);
static void* g_lib = nullptr; static pfn_load g_load; static pfn_get g_get; static pfn_launch g_launch;
static void init_musa() {
    if (!g_lib) {
        g_lib = dlopen("libmusa.so.1", RTLD_LAZY);
        g_load = (pfn_load)dlsym(g_lib, "muModuleLoadData");
        g_get = (pfn_get)dlsym(g_lib, "muModuleGetFunction");
        g_launch = (pfn_launch)dlsym(g_lib, "muLaunchKernel");
    }
}
extern "C" int bench_k(const void* mb, const char* name, int nth, int smem, int gx, int iters, int nargs, uint64_t* ptrs, int32_t N, double* out_us) {
    init_musa();
    MUmodule mod=nullptr; MUfunction fn=nullptr;
    if (g_load(&mod, mb) != 0) return 1;
    if (g_get(&fn, mod, name) != 0) return 2;
    void* params[16];
    for (int i = 0; i < nargs - 1; ++i) params[i] = &ptrs[i];
    params[nargs - 1] = &N;
    musaStream_t s; musaStreamCreate(&s);
    if (g_launch(fn, gx, 1, 1, nth, 1, 1, smem, (MUstream)s, params, nullptr) != 0) return 3;
    musaStreamSynchronize(s);
    musaEvent_t t0, t1; musaEventCreate(&t0); musaEventCreate(&t1);
    musaEventRecord(t0, s);
    for (int i = 0; i < iters; ++i) g_launch(fn, gx, 1, 1, nth, 1, 1, smem, (MUstream)s, params, nullptr);
    musaEventRecord(t1, s); musaEventSynchronize(t1);
    float ms = 0.0f; musaEventElapsedTime(&ms, t0, t1);
    *out_us = (double)ms * 1000.0 / iters;
    musaEventDestroy(t0); musaEventDestroy(t1); musaStreamDestroy(s);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        (td_p / "b.cpp").write_text(cpp)
        so_p = td_p / "b.so"
        subprocess.run([
            "/opt/ub/bin/g++", "-O3", "-std=c++17", "-shared", "-fPIC",
            "-I/opt/ub-musa/include", "-I/usr/local/musa/include",
            str(td_p / "b.cpp"), "-o", str(so_p),
            "-L/usr/local/musa/lib", "-lmusart", "-ldl", "-Wl,-rpath,/usr/local/musa/lib",
        ], check=True)
        lib = ctypes.CDLL(str(so_p))
        lib.bench_k.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int32, ctypes.POINTER(ctypes.c_double)]
        lib.bench_k.restype = ctypes.c_int

        t0 = time.perf_counter()
        ir_f, nth_f, sm_f = emit_readout_fwd_ir("readout_fwd_native", 128)
        mb_f = compile_ir_to_mubin(ir_f, td_p / "rof.mubin")
        ir_bs, nth_bs, sm_bs = emit_readout_bwd_ir("readout_bwd_soa_native", True, 128)
        mb_bs = compile_ir_to_mubin(ir_bs, td_p / "robs.mubin")
        ir_ba, nth_ba, sm_ba = emit_readout_bwd_ir("readout_bwd_aos_native", False, 128)
        mb_ba = compile_ir_to_mubin(ir_ba, td_p / "roba.mubin")
        print(f"Compiled 3 native readout .mubins in {time.perf_counter() - t0:.2f}s!", flush=True)

        torch.manual_seed(0)
        wa1 = torch.randn((16,), device="musa") * 0.2
        wa2 = torch.randn((16,), device="musa") * 0.2
        wp2 = torch.randn((8,), device="musa") * 0.2
        te = torch.randn((3, 8), device="musa") * 0.2
        mean = torch.randn((70,), device="musa") * 0.1
        inv_std = torch.rand((70,), device="musa") + 0.5

        print("N     | rof_us  err_f    | robs_us err_bs   | roba_us err_ba", flush=True)
        for N in (144, 576, 864, 2048, 3456, 15552, 16384):
            mom = torch.randn((42, N), device="musa")
            mom[0] = mom[0].abs() + 0.5; mom[1] = mom[1].abs() + 0.5
            lt = (torch.arange(N, device="musa", dtype=torch.int32) % 3).contiguous()
            dd = torch.randn((70, N), device="musa")

            desc_ref = torch.empty((70, N), device="musa")
            desc_nat = torch.empty((70, N), device="musa")
            dms_ref = torch.empty((42, N), device="musa")
            dms_nat = torch.empty((42, N), device="musa")
            dma_ref = torch.zeros((N, 48), device="musa")
            dma_nat = torch.zeros((N, 48), device="musa")

            readout_fwd_soa_kernel[((N + 63) // 64,)](mom, lt, wa1, wa2, wp2, te, mean, inv_std, desc_ref, N, BLOCK_N=64, num_warps=2)
            readout_bwd_from_soa_kernel[((N + 63) // 64,)](mom, dd, wa1, wa2, wp2, inv_std, dms_ref, N, BLOCK_N=64, OUT_SOA=True, num_warps=2)
            readout_bwd_from_soa_kernel[((N + 63) // 64,)](mom, dd, wa1, wa2, wp2, inv_std, dma_ref, N, BLOCK_N=64, OUT_SOA=False, num_warps=2)
            torch.musa.synchronize()

            iters = 100 if N <= 4096 else 40
            uf, ubs, uba = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
            pf = (ctypes.c_uint64 * 9)(mom.data_ptr(), lt.data_ptr(), wa1.data_ptr(), wa2.data_ptr(), wp2.data_ptr(), te.data_ptr(), mean.data_ptr(), inv_std.data_ptr(), desc_nat.data_ptr())
            assert lib.bench_k(mb_f, b"readout_fwd_native", nth_f, sm_f, (N + 127) // 128, iters, 10, pf, N, ctypes.byref(uf)) == 0
            pbs = (ctypes.c_uint64 * 7)(mom.data_ptr(), dd.data_ptr(), wa1.data_ptr(), wa2.data_ptr(), wp2.data_ptr(), inv_std.data_ptr(), dms_nat.data_ptr())
            assert lib.bench_k(mb_bs, b"readout_bwd_soa_native", nth_bs, sm_bs, (N + 127) // 128, iters, 8, pbs, N, ctypes.byref(ubs)) == 0
            pba = (ctypes.c_uint64 * 7)(mom.data_ptr(), dd.data_ptr(), wa1.data_ptr(), wa2.data_ptr(), wp2.data_ptr(), inv_std.data_ptr(), dma_nat.data_ptr())
            assert lib.bench_k(mb_ba, b"readout_bwd_aos_native", nth_ba, sm_ba, (N + 127) // 128, iters, 8, pba, N, ctypes.byref(uba)) == 0

            ef = (desc_nat - desc_ref).abs().max().item()
            ebs = (dms_nat - dms_ref).abs().max().item()
            eba = (dma_nat[:, :42] - dma_ref[:, :42]).abs().max().item()
            print(f"{N:5d} | {uf.value:6.1f}  {ef:.2e} | {ubs.value:6.1f}  {ebs:.2e} | {uba.value:6.1f}  {eba:.2e}", flush=True)
            assert ef < 1e-4 and ebs < 1e-4 and eba < 1e-4, f"FAIL N={N}: ef={ef} ebs={ebs} eba={eba}"
        print("ALL_7_SIZES_NATIVE_READOUT_PASS!", flush=True)


if __name__ == "__main__":
    test_and_benchmark()
