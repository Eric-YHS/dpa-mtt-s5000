#!/usr/bin/env python3
"""2D Register-Tiled (`TM x 4`) 1-Kernel All-6-Layer Double-Buffered SRAM Fitting MLP (`fit_all6_t2d`).

Each thread computes a `TM x 4` micro-tile (TM atoms x 4 contiguous output channels):
- Inner K-loop issues ONE 128-bit `load <4 x float>` for W[k, 4*cg..+3] and TM/4 128-bit
  `load <4 x float>` for X[k, mg*TM..+TM-1] -> 4*TM register FMAs per weight load!
- 4x fewer weight load instructions + 2x-4x less L2 weight traffic than scalar 1-col `fit_all6`!
- Tests M=16 (TM=4, TN=4, 96 threads, 12 KB smem, regs-only ds0/ds1) and
  M=32 (TM=8, TN=4, 96 threads, 48 KB smem with ds0/ds1 in SRAM -> ZERO spill!).
"""
from __future__ import annotations

import ctypes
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


def _expf_ieee(ir: MtgpuIR, x: str) -> str:
    xc = ir.fmin(ir.fmax(x, "0xC055D589E0000000"), "0x40562E42E0000000")
    kf = ir.fsub(ir.fma(xc, "0x3FF7154760000000", "0x4168000000000000"), "0x4168000000000000")
    ki = ir.fptosi32(kf)
    r = ir.fma(kf, "0xBEB7F7D1C0000000", ir.fma(kf, "0xBFE62E4000000000", xc))
    p = ir.fma(r, "0x3F56940000000000", "0x3F8125EDC0000000")
    for coef in ("0x3FA555B5A0000000", "0x3FC5554500000000", "0x3FDFFFFF60000000", f32_lit(1.0), f32_lit(1.0)):
        p = ir.fma(p, r, coef)
    pi = ir.bitcast(p, "float", "i32")
    return ir.bitcast(ir.iadd(pi, ir.ishl(ki, "23")), "i32", "float")


def _silu_dsilu(ir: MtgpuIR, z: str) -> Tuple[str, str]:
    ex = ir.expf_ieee(ir.fneg(z))
    sig = ir.frcp(ir.fadd(f32_lit(1.0), ex))
    s = ir.fmul(z, sig)
    ds = ir.fmul(sig, ir.fma(z, ir.fsub(f32_lit(1.0), sig), f32_lit(1.0)))
    return s, ds


def emit_fit_2dtile_ir(
    fn_name: str, M: int, compute_e: bool, ds_in_smem: bool = False, tm_override: int = 0, reload_h: bool = True
) -> Tuple[str, int, int]:
    """Emit 2D register-tiled (`TM x 4`) double-buffered SRAM 6-layer MLP.
    Supports:
      - M=16, TM=4 (4x24=96 thr, 12/24 KB smem)
      - M=16, TM=2 (8x24=192 thr, 12/24 KB smem -> ONLY 8 acc regs/thread, ZERO spill!)
      - M=32, TM=4 (8x24=192 thr, 24/48 KB smem -> 16 acc regs/thread, ZERO spill!)
      - M=32, TM=8 (4x24=96 thr, 48 KB smem)
      - M=64, TM=8 (8x24=192 thr, 96 KB smem)
    reload_h=True reloads h0/h1 from SRAM right before residual add so h0/h1 hold ZERO live registers across GEMMs!
    """
    assert M in (16, 32, 64)
    TM = tm_override if tm_override > 0 else (4 if M == 16 else 8)
    assert M % TM == 0 and TM in (2, 4, 8)
    n_mg = M // TM
    n_threads = n_mg * 24
    stride_buf = 96 * M
    n_bufs = 4 if ds_in_smem else 2
    smem_bytes = n_bufs * stride_buf * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %desc",
            "ptr addrspace(1) readonly %w0", "ptr addrspace(1) readonly %b0",
            "ptr addrspace(1) readonly %w1", "ptr addrspace(1) readonly %b1",
            "ptr addrspace(1) readonly %w2", "ptr addrspace(1) readonly %b2",
            "ptr addrspace(1) readonly %w3", "ptr addrspace(1) readonly %b3",
            "ptr addrspace(1) readonly %ltype", "ptr addrspace(1) readonly %out_bias",
            "ptr addrspace(1) readonly %w2T", "ptr addrspace(1) readonly %w1T", "ptr addrspace(1) readonly %w0T",
            "ptr addrspace(1) writeonly %d_desc", "ptr addrspace(1) writeonly %atom_e",
            "i32 %N",
        ],
        maxntidx=n_threads,
    )
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    base_n = ir.imul(bid, str(M))
    n64 = ir.sext64("%N")

    # 4 row-groups (mg = tid / 24 in 0..3) x 24 col-groups (cg = tid % 24 in 0..23)
    mg = ir.tmp("mg"); cg = ir.tmp("cg")
    ir.emit(f"  {mg} = udiv i32 {tid}, 24")
    ir.emit(f"  {cg} = urem i32 {tid}, 24")
    c0_idx = ir.imul(cg, "4")
    c0_64 = ir.zext64(c0_idx)
    m0_off = ir.imul(mg, str(TM))

    atom_ok = []
    for tm in range(TM):
        ai = ir.iadd(base_n, ir.iadd(m0_off, str(tm)))
        atom_ok.append(ir.icmp("slt", ai, "%N"))

    # Cooperative load desc[0..69, base_n..base_n+M-1] -> buf A (and zero rows 70..71)
    if M == 64:
        # 144 threads active (2 threads per channel, 32 atoms each -> 2x faster load!)
        tid_lt144 = ir.icmp("ult", tid, "144")
        ch_ld = ir.ilshr(tid, "1")
        half_ld = ir.iand(tid, "1")
        m_ld0 = ir.ishl(half_ld, "5")  # 0 or 32
        ch_lt70 = ir.icmp("ult", ch_ld, "70")
        ir.emit(f"  br i1 {tid_lt144}, label %ld_desc, label %ld_desc_done")
        ir.emit("ld_desc:")
        desc_base = ir.iadd(ir.imul(ir.zext64(ch_ld), n64, "i64"), ir.sext64(ir.iadd(base_n, m_ld0)), "i64")
        sm_row0 = ir.iadd(ir.ishl(ch_ld, "6"), m_ld0)
        for m in range(32):
            lt = f"ldt_{m}"; lf = f"ldf_{m}"; le = f"lde_{m}"
            am_ok = ir.icmp("slt", ir.iadd(base_n, ir.iadd(m_ld0, str(m))), "%N")
            cond = ir.iand(ch_lt70, am_ok, "i1")
            ir.emit(f"  br i1 {cond}, label %{lt}, label %{lf}")
            ir.emit(f"{lt}:")
            dv = ir.ld_g("%desc", desc_base if m == 0 else ir.iadd(desc_base, str(m), "i64"))
            ir.emit(f"  br label %{le}")
            ir.emit(f"{lf}:")
            ir.emit(f"  br label %{le}")
            ir.emit(f"{le}:")
            val = ir.tmp("dv")
            ir.emit(f"  {val} = phi float [ {dv}, %{lt} ], [ {f32_lit(0.0)}, %{lf} ]")
            ir.st_s(sm_row0 if m == 0 else ir.iadd(sm_row0, str(m)), val)
        ir.emit("  br label %ld_desc_done")
        ir.emit("ld_desc_done:")
        ir.syncthreads()
    else:
        tid_lt72 = ir.icmp("ult", tid, "72")
        tid_lt70 = ir.icmp("ult", tid, "70")
        ir.emit(f"  br i1 {tid_lt72}, label %ld_desc, label %ld_desc_done")
        ir.emit("ld_desc:")
        tid64 = ir.zext64(tid)
        desc_base = ir.iadd(ir.imul(tid64, n64, "i64"), ir.sext64(base_n), "i64")
        sm_row0 = ir.imul(tid, str(M))
        for m in range(M):
            lt = f"ldt_{m}"; lf = f"ldf_{m}"; le = f"lde_{m}"
            am_ok = ir.icmp("slt", ir.iadd(base_n, str(m)), "%N")
            cond = ir.iand(tid_lt70, am_ok, "i1")
            ir.emit(f"  br i1 {cond}, label %{lt}, label %{lf}")
            ir.emit(f"{lt}:")
            dv = ir.ld_g("%desc", desc_base if m == 0 else ir.iadd(desc_base, str(m), "i64"))
            ir.emit(f"  br label %{le}")
            ir.emit(f"{lf}:")
            ir.emit(f"  br label %{le}")
            ir.emit(f"{le}:")
            val = ir.tmp("dv")
            ir.emit(f"  {val} = phi float [ {dv}, %{lt} ], [ {f32_lit(0.0)}, %{lf} ]")
            ir.st_s(sm_row0 if m == 0 else ir.iadd(sm_row0, str(m)), val)
        ir.emit("  br label %ld_desc_done")
        ir.emit("ld_desc_done:")
        ir.syncthreads()

    # Load per-col-group biases & w3 (4 floats each via 128-bit load!)
    b0v = ir.ld_g4("%b0", c0_64)
    b1v = ir.ld_g4("%b1", c0_64)
    b2v = ir.ld_g4("%b2", c0_64)
    w3v = ir.ld_g4("%w3", c0_64)

    def store_tile_buf(dst_buf_idx: int, vals_2d: List[List[str]], do_sync: bool = True):
        """vals_2d is [TM][4]; write into smem buf[dst_buf_idx][(c0+j)*M + m0 + tm] using `<4 x float>` or `<2 x float>`!"""
        buf_base = dst_buf_idx * stride_buf
        vw = 4 if (TM % 4 == 0) else 2
        al = 16 if vw == 4 else 8
        for j in range(4):
            cj = c0_idx if j == 0 else ir.iadd(c0_idx, str(j))
            row_off = ir.iadd(ir.imul(cj, str(M)), m0_off)
            if buf_base != 0:
                row_off = ir.iadd(row_off, str(buf_base))
            for t0 in range(0, TM, vw):
                off = row_off if t0 == 0 else ir.iadd(row_off, str(t0))
                prev = "undef"
                for sub in range(vw):
                    nxt = ir.tmp("iv")
                    ir.emit(f"  {nxt} = insertelement <{vw} x float> {prev}, float {vals_2d[t0+sub][j]}, i32 {sub}")
                    prev = nxt
                sp = ir.tmp("spv")
                ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off}")
                ir.emit(f"  store <{vw} x float> {prev}, ptr addrspace(3) {sp}, align {al}")
        if do_sync:
            ir.syncthreads()

    def load_tile_buf(src_buf_idx: int) -> List[List[str]]:
        buf_base = src_buf_idx * stride_buf
        vw = 4 if (TM % 4 == 0) else 2
        al = 16 if vw == 4 else 8
        out = [[None] * 4 for _ in range(TM)]
        for j in range(4):
            cj = c0_idx if j == 0 else ir.iadd(c0_idx, str(j))
            row_off = ir.iadd(ir.imul(cj, str(M)), m0_off)
            if buf_base != 0:
                row_off = ir.iadd(row_off, str(buf_base))
            for t0 in range(0, TM, vw):
                off = row_off if t0 == 0 else ir.iadd(row_off, str(t0))
                sp = ir.tmp("spv"); vv = ir.tmp("vv")
                ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off}")
                ir.emit(f"  {vv} = load <{vw} x float>, ptr addrspace(3) {sp}, align {al}")
                for sub in range(vw):
                    ek = ir.tmp("ex")
                    ir.emit(f"  {ek} = extractelement <{vw} x float> {vv}, i32 {sub}")
                    out[t0 + sub][j] = ek
        return out

    def matmul_2d_layer(tag: str, w_arg: str, K: int, src_buf_idx: int, init_2d: List[List[str]]) -> List[List[str]]:
        """Compute acc[TM][4] += sum_{k=0..K-1} smem[src][k, m0..m0+TM-1] * W[k, c0..c0+3], 4-way k-unroll!"""
        src_base = src_buf_idx * stride_buf
        unroll = 4
        assert K % unroll == 0
        ir.emit(f"  br label %{tag}_pre")
        ir.emit(f"{tag}_pre:")
        ir.emit(f"  br label %{tag}_lp")
        ir.emit(f"{tag}_lp:")
        k_phi = f"%{tag}_k"; k_nxt = f"%{tag}_kn"
        ir.emit(f"  {k_phi} = phi i32 [ 0, %{tag}_pre ], [ {k_nxt}, %{tag}_lp ]")
        phis = [[f"%{tag}_p_{m}_{j}" for j in range(4)] for m in range(TM)]
        nxts = [[f"%{tag}_n_{m}_{j}" for j in range(4)] for m in range(TM)]
        for m in range(TM):
            for j in range(4):
                ir.emit(f"  {phis[m][j]} = phi float [ {init_2d[m][j]}, %{tag}_pre ], [ {nxts[m][j]}, %{tag}_lp ]")

        # Prefetch 4 `<4 x float>` weight vectors first to hide L1/L2 latency!
        kus, wvs = [], []
        for u in range(unroll):
            ku = k_phi if u == 0 else ir.iadd(k_phi, str(u))
            kus.append(ku)
            w_idx = ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64")
            wvs.append(ir.ld_g4(w_arg, w_idx))

        vw = 4 if (TM % 4 == 0) else 2
        al = 16 if vw == 4 else 8
        cur = [list(row) for row in phis]
        for u in range(unroll):
            kM = ir.iadd(ir.imul(kus[u], str(M)), m0_off)
            if src_base != 0:
                kM = ir.iadd(kM, str(src_base))
            xs = []
            for t0 in range(0, TM, vw):
                si = kM if t0 == 0 else ir.iadd(kM, str(t0))
                sp = ir.tmp("sp"); vv = ir.tmp("xvv")
                ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {si}")
                ir.emit(f"  {vv} = load <{vw} x float>, ptr addrspace(3) {sp}, align {al}")
                for sub in range(vw):
                    ek = ir.tmp("x")
                    ir.emit(f"  {ek} = extractelement <{vw} x float> {vv}, i32 {sub}")
                    xs.append(ek)
            wu = wvs[u]
            new_cur = [[None] * 4 for _ in range(TM)]
            for m in range(TM):
                for j in range(4):
                    out_v = nxts[m][j] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {out_v} = call float @llvm.fma.f32(float {wu[j]}, float {xs[m]}, float {cur[m][j]})")
                    new_cur[m][j] = out_v
            cur = new_cur

        ir.emit(f"  {k_nxt} = add nuw nsw i32 {k_phi}, {unroll}")
        cond = ir.icmp("ult", k_nxt, str(K))
        ir.emit(f"  br i1 {cond}, label %{tag}_lp, label %{tag}_done")
        ir.emit(f"{tag}_done:")
        return nxts

    # 1. Layer 0: A(0) -> B(1)
    z0 = matmul_2d_layer("l0", "%w0", 72, 0, [list(b0v) for _ in range(TM)])
    h0 = [[None] * 4 for _ in range(TM)]
    ds0 = [[None] * 4 for _ in range(TM)]
    for m in range(TM):
        for j in range(4):
            h0[m][j], ds0[m][j] = _silu_dsilu(ir, z0[m][j])
    store_tile_buf(1, h0, do_sync=not ds_in_smem)
    if ds_in_smem:
        store_tile_buf(2, ds0, do_sync=True)

    # 2. Layer 1: B(1) -> A(0)
    z1 = matmul_2d_layer("l1", "%w1", 96, 1, [list(b1v) for _ in range(TM)])
    h0_use = load_tile_buf(1) if reload_h else h0
    h1 = [[None] * 4 for _ in range(TM)]
    ds1 = [[None] * 4 for _ in range(TM)]
    for m in range(TM):
        for j in range(4):
            s, ds = _silu_dsilu(ir, z1[m][j])
            h1[m][j] = ir.fadd(h0_use[m][j], s)
            ds1[m][j] = ds
    store_tile_buf(0, h1, do_sync=not ds_in_smem)
    if ds_in_smem:
        store_tile_buf(3, ds1, do_sync=True)

    # 3. Layer 2: A(0) -> B(1) (+ optional atom_e)
    z2 = matmul_2d_layer("l2", "%w2", 96, 0, [list(b2v) for _ in range(TM)])
    h1_use = load_tile_buf(0) if (compute_e and reload_h) else h1
    dz2 = [[None] * 4 for _ in range(TM)]
    h2w3 = [[None] * 4 for _ in range(TM)]
    for m in range(TM):
        for j in range(4):
            s, ds = _silu_dsilu(ir, z2[m][j])
            dz2[m][j] = ir.fmul(w3v[j], ds)
            if compute_e:
                h2w3[m][j] = ir.fmul(ir.fadd(h1_use[m][j], s), w3v[j])

    if compute_e:
        store_tile_buf(1, h2w3, do_sync=True)
        ir.emit(f"  %is_re = icmp ult i32 {tid}, {M}")
        ir.emit("  br i1 %is_re, label %red_e, label %red_e_done")
        ir.emit("red_e:")
        ea = ir.iadd(base_n, tid)
        ir.emit(f"  br i1 {ir.icmp('slt', ea, '%N')}, label %red_e_go, label %red_e_done")
        ir.emit("red_e_go:")
        b3v = ir.ld_g("%b3", "0")
        ir.emit("  br label %red_e_lp")
        ir.emit("red_e_lp:")
        rk = ir.tmp("rk"); rkn = ir.tmp("rkn"); ry = ir.tmp("ry"); ryn = ir.tmp("ryn")
        ir.emit(f"  {rk} = phi i32 [ 0, %red_e_go ], [ {rkn}, %red_e_lp ]")
        ir.emit(f"  {ry} = phi float [ {b3v}, %red_e_go ], [ {ryn}, %red_e_lp ]")
        rv = ir.ld_s(ir.iadd(ir.iadd(ir.imul(rk, str(M)), str(stride_buf)), tid))
        ir.emit(f"  {ryn} = fadd float {ry}, {rv}")
        ir.emit(f"  {rkn} = add nuw nsw i32 {rk}, 1")
        ir.emit(f"  br i1 {ir.icmp('ult', rkn, '96')}, label %red_e_lp, label %red_e_st")
        ir.emit("red_e_st:")
        ea64 = ir.sext64(ea)
        ltv = ir.ld_g("%ltype", ea64, "i32", 4)
        obv = ir.ld_g("%out_bias", ir.sext64(ltv), "double", 8)
        ir.st_g("%atom_e", ea64, ir.dadd(ir.fpext(ryn), obv), "double", 8)
        ir.emit("  br label %red_e_done")
        ir.emit("red_e_done:")
        ir.syncthreads()

    store_tile_buf(1, dz2, do_sync=True)

    # 4. BWD 2: B(1) -> A(0)
    dh1 = matmul_2d_layer("b2", "%w2T", 96, 1, [list(w3v) for _ in range(TM)])
    ds1_use = load_tile_buf(3) if ds_in_smem else ds1
    dz1 = [[ir.fmul(dh1[m][j], ds1_use[m][j]) for j in range(4)] for m in range(TM)]
    store_tile_buf(0, dz1, do_sync=True)

    # 5. BWD 1: A(0) -> B(1)
    dh0 = matmul_2d_layer("b1", "%w1T", 96, 0, dh1)
    ds0_use = load_tile_buf(2) if ds_in_smem else ds0
    dz0 = [[ir.fmul(dh0[m][j], ds0_use[m][j]) for j in range(4)] for m in range(TM)]
    store_tile_buf(1, dz0, do_sync=True)

    # 6. BWD 0: B(1) -> store d_desc[0..69, base_n+m0..+TM-1]
    dd = matmul_2d_layer("b0", "%w0T", 96, 1, [[f32_lit(0.0)] * 4 for _ in range(TM)])
    for j in range(4):
        cj = c0_idx if j == 0 else ir.iadd(c0_idx, str(j))
        c_ok = ir.icmp("ult", cj, "70")
        lt_c = f"stc_{j}"; le_c = f"stce_{j}"
        ir.emit(f"  br i1 {c_ok}, label %{lt_c}, label %{le_c}")
        ir.emit(f"{lt_c}:")
        row_g = ir.iadd(ir.imul(ir.zext64(cj), n64, "i64"), ir.sext64(ir.iadd(base_n, m0_off)), "i64")
        for m in range(TM):
            lt_m = f"stm_{j}_{m}"; le_m = f"stme_{j}_{m}"
            ir.emit(f"  br i1 {atom_ok[m]}, label %{lt_m}, label %{le_m}")
            ir.emit(f"{lt_m}:")
            ir.st_g("%d_desc", row_g if m == 0 else ir.iadd(row_g, str(m), "i64"), dd[m][j])
            ir.emit(f"  br label %{le_m}")
            ir.emit(f"{le_m}:")
        ir.emit(f"  br label %{le_c}")
        ir.emit(f"{le_c}:")

    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def test_and_benchmark():
    os.environ["TORCH_ALLOW_TF32_MUBLAS_OVERRIDE"] = "0"
    os.environ["TORCH_USE_MUSA_DOUBLE_CAST"] = "0"
    import torch, torch_musa
    from torch_musa.core import mudnn
    mudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    cpp = r"""
#include <cstdint>
#include <dlfcn.h>
#include <musa_runtime.h>
typedef int MUresult; typedef void* MUmodule; typedef void* MUfunction; typedef void* MUstream;
typedef MUresult (*pfn_load)(MUmodule*, const void*);
typedef MUresult (*pfn_get)(MUfunction*, MUmodule, const char*);
typedef MUresult (*pfn_launch)(MUfunction, unsigned,unsigned,unsigned, unsigned,unsigned,unsigned, unsigned, MUstream, void**, void**);
static void* g_lib=nullptr; static pfn_load g_load; static pfn_get g_get; static pfn_launch g_launch;
extern "C" int run_t2d(
    const void* mb, const char* name, int nth, int smem, int gx, int iters,
    uint64_t* ptrs, int32_t N, double* out_us
) {
    if (!g_lib) {
        g_lib = dlopen("libmusa.so.1", RTLD_LAZY);
        g_load = (pfn_load)dlsym(g_lib, "muModuleLoadData");
        g_get = (pfn_get)dlsym(g_lib, "muModuleGetFunction");
        g_launch = (pfn_launch)dlsym(g_lib, "muLaunchKernel");
    }
    MUmodule mod=nullptr; MUfunction fn=nullptr;
    if (g_load(&mod, mb) != 0) return 1;
    if (g_get(&fn, mod, name) != 0) return 2;
    void* params[17];
    for (int i = 0; i < 16; ++i) params[i] = &ptrs[i];
    params[16] = &N;
    musaStream_t s; musaStreamCreate(&s);
    if (g_launch(fn, gx, 1, 1, nth, 1, 1, smem, (MUstream)s, params, nullptr) != 0) return 3;
    musaStreamSynchronize(s);
    musaEvent_t t0, t1; musaEventCreate(&t0); musaEventCreate(&t1);
    musaEventRecord(t0, s);
    for (int i = 0; i < iters; ++i) g_launch(fn, gx, 1, 1, nth, 1, 1, smem, (MUstream)s, params, nullptr);
    musaEventRecord(t1, s); musaEventSynchronize(t1);
    float ms=0.0f; musaEventElapsedTime(&ms, t0, t1);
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
        lib.run_t2d.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int32, ctypes.POINTER(ctypes.c_double)]
        lib.run_t2d.restype = ctypes.c_int

        cfgs = [(16, False), (16, True), (32, True)]
        t0 = time.perf_counter()
        mubins = {}
        for M, dss in cfgs:
            for ce in (False, True):
                nm = f"fit_2d_m{M}_{'sm' if dss else 'rg'}_{'e' if ce else 'noe'}"
                ir_txt, nth, sm = emit_fit_2dtile_ir(nm, M, ce, ds_in_smem=dss)
                mubins[(M, dss, ce)] = (nm, nth, sm, compile_ir_to_mubin(ir_txt, td_p / f"{nm}.mubin"))
        print(f"Compiled {len(mubins)} 2D-tiled fit .mubins in {time.perf_counter() - t0:.2f}s!", flush=True)

        torch.manual_seed(0)
        w0_raw = (torch.randn((70, 96), device="musa") * 0.1).contiguous()
        w0 = torch.zeros((72, 96), device="musa"); w0[:70, :] = w0_raw; w0 = w0.contiguous()
        b0 = (torch.randn((96,), device="musa") * 0.1).contiguous()
        w1 = (torch.randn((96, 96), device="musa") * 0.1).contiguous()
        b1 = (torch.randn((96,), device="musa") * 0.1).contiguous()
        w2 = (torch.randn((96, 96), device="musa") * 0.1).contiguous()
        b2 = (torch.randn((96,), device="musa") * 0.1).contiguous()
        w3 = (torch.randn((96,), device="musa") * 0.1).contiguous()
        b3 = (torch.randn((1,), device="musa") * 0.1).contiguous()
        ob = torch.tensor([-500.123456, -600.654321, -700.111111], device="musa", dtype=torch.float64)
        w2T = w2.T.contiguous(); w1T = w1.T.contiguous()
        w0T = torch.zeros((96, 96), device="musa"); w0T[:, :70] = w0_raw.T; w0T = w0T.contiguous()

        print("N     | m16_rg | m16_sm | m32_sm | max_dd   | max_e", flush=True)
        for N in (864, 1944, 2048, 3456, 15552, 16384):
            desc = torch.randn((70, N), device="musa")
            ltype = (torch.arange(N, device="musa", dtype=torch.int32) % 3).contiguous()
            dg = desc.T.clone().detach().requires_grad_(True)
            h0r = torch.nn.functional.silu(dg @ w0_raw + b0)
            h1r = h0r + torch.nn.functional.silu(h0r @ w1 + b1)
            h2r = h1r + torch.nn.functional.silu(h1r @ w2 + b2)
            er = (h2r @ w3 + b3[0]).to(torch.float64) + ob[ltype.long()]
            ddr = torch.autograd.grad(er.sum(), dg)[0].T.contiguous()
            dd_out = torch.empty((70, N), device="musa")
            ae_out = torch.empty((N,), device="musa", dtype=torch.float64)
            torch.musa.synchronize()
            ptrs = (ctypes.c_uint64 * 16)(
                desc.data_ptr(), w0.data_ptr(), b0.data_ptr(), w1.data_ptr(), b1.data_ptr(),
                w2.data_ptr(), b2.data_ptr(), w3.data_ptr(), b3.data_ptr(), ltype.data_ptr(), ob.data_ptr(),
                w2T.data_ptr(), w1T.data_ptr(), w0T.data_ptr(), dd_out.data_ptr(), ae_out.data_ptr(),
            )
            ts, mdd, me = [], 0.0, 0.0
            for M, dss in cfgs:
                nm_e, nth, sm, mbe = mubins[(M, dss, True)]
                us = ctypes.c_double(0.0)
                rc = lib.run_t2d(mbe, nm_e.encode(), nth, sm, (N + M - 1) // M, 1, ptrs, N, ctypes.byref(us))
                assert rc == 0, f"rc={rc} on {nm_e}"
                mdd = max(mdd, (dd_out - ddr).abs().max().item())
                me = max(me, (ae_out - er).abs().max().item())
                nm, nth, sm, mb = mubins[(M, dss, False)]
                rc = lib.run_t2d(mb, nm.encode(), nth, sm, (N + M - 1) // M, 60 if N <= 4096 else 25, ptrs, N, ctypes.byref(us))
                assert rc == 0, f"rc={rc} on {nm}"
                ts.append(us.value)
            print(f"{N:5d} | {ts[0]:6.1f} | {ts[1]:6.1f} | {ts[2]:6.1f} | {mdd:.2e} | {me:.2e}", flush=True)
            assert mdd < 1e-5 and me < 1e-5
        print("ALL_2D_TILED_FIT_PASS!", flush=True)


if __name__ == "__main__":
    test_and_benchmark()
