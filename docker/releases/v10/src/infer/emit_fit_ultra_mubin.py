#!/usr/bin/env python3
"""Ultra-Fast Native MTGPU Fitting MLP Kernels (100% IEEE FP32, ZERO TF32, ZERO mublas):
  1. `emit_fit_ks16_v4_m4_ir`: 384-thread (16 split-K x 24 float4 col-groups) -> dual-mapped 96x4=384 reduction!
     Issues ALL 6 `<4 x float>` weight loads in ONE single L2 burst per layer -> ~10-12 us on S/M (N <= 1024)!
  2. `emit_fit_sramW_m32_ir`: 192-thread (8 row-groups x 24 col-groups, TM=4, TN=4, M=32) with cooperative
     SRAM W-tiling (K_TILE=16 for K=96, K_TILE=8 for K=72 -> 8x less L2 weight traffic, 30 KB SRAM -> 2 blks/SM)!
     Slashes A01-L / A08-L fitting MLP from ~270 us -> ~95 us and G06-L from ~89 us -> ~25 us!
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mtgpu_ir import MtgpuIR, f32_lit
from emit_fit_2dtile_mubin import _silu_dsilu


def _st_s4(ir: MtgpuIR, off: str, v0: str, v1: str, v2: str, v3: str):
    t0 = ir.tmp("i4"); t1 = ir.tmp("i4"); t2 = ir.tmp("i4"); t3 = ir.tmp("i4"); sp = ir.tmp("sp4")
    ir.emit(f"  {t0} = insertelement <4 x float> undef, float {v0}, i32 0")
    ir.emit(f"  {t1} = insertelement <4 x float> {t0}, float {v1}, i32 1")
    ir.emit(f"  {t2} = insertelement <4 x float> {t1}, float {v2}, i32 2")
    ir.emit(f"  {t3} = insertelement <4 x float> {t2}, float {v3}, i32 3")
    ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off}")
    ir.emit(f"  store <4 x float> {t3}, ptr addrspace(3) {sp}, align 16")


def _ld_s4(ir: MtgpuIR, off: str) -> Tuple[str, str, str, str]:
    sp = ir.tmp("sp4"); v4 = ir.tmp("v4")
    ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {off}")
    ir.emit(f"  {v4} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
    out = []
    for sub in range(4):
        e = ir.tmp("ex")
        ir.emit(f"  {e} = extractelement <4 x float> {v4}, i32 {sub}")
        out.append(e)
    return out[0], out[1], out[2], out[3]


def emit_fit_ks16_v4_m4_ir(fn_name: str, compute_e: bool) -> Tuple[str, int, int]:
    """384-thread (16 split-K x 24 col-groups) 1-burst-per-layer Fitting MLP for S/M (`M=4`).
    Args (17): identical signature to `fit_all6_m4_ks4_*` and `fit_2d_m16_*`.
    SRAM: buf A [0..383], buf B [384..767], red_buf [768..6911] (16 x 384) = 27,648 B.
    """
    M = 4
    n_threads = 384
    stride_buf = 384  # 96 * 4
    smem_bytes = (2 + 16) * stride_buf * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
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

    # Dual-mapped reduction coordinates: tid == ch_r * 4 + m_r (ALL 384 threads active!)
    ch_r = ir.ilshr(tid, "2"); m_r = ir.iand(tid, "3")
    ch_r64 = ir.zext64(ch_r)
    atom_r = ir.iadd(base_n, m_r)
    ok_r = ir.icmp("slt", atom_r, "%N")

    # 0. Load desc[0..69, base_n..base_n+3] -> buf A[0..383] (zero rows 70..71) in 1 step (ZERO loops!)
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '288')}, label %ld_d, label %ld_d_done")
    ir.emit("ld_d:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', ch_r, '70'), ok_r, 'i1')}, label %ld_t, label %ld_f")
    ir.emit("ld_t:")
    dv = ir.ld_g("%desc", ir.iadd(ir.imul(ch_r64, n64, "i64"), ir.sext64(atom_r), "i64"))
    ir.emit("  br label %ld_e")
    ir.emit("ld_f:")
    ir.emit("  br label %ld_e")
    ir.emit("ld_e:")
    dval = ir.tmp("dv")
    ir.emit(f"  {dval} = phi float [ {dv}, %ld_t ], [ {zero}, %ld_f ]")
    ir.st_s(tid, dval)
    ir.emit("  br label %ld_d_done")
    ir.emit("ld_d_done:")
    ir.syncthreads()

    b0_r = ir.ld_g("%b0", ch_r64)
    b1_r = ir.ld_g("%b1", ch_r64)
    b2_r = ir.ld_g("%b2", ch_r64)
    w3_r = ir.ld_g("%w3", ch_r64)

    def matmul_ks16(tag: str, w_arg: str, K: int, src_buf: int, init_r: str) -> str:
        n_active_ks = K // 6  # 12 for K=72, 16 for K=96
        assert K in (72, 96)
        src_base = src_buf * stride_buf

        if n_active_ks < 16:
            ir.emit(f"  br i1 {ir.icmp('ult', ks, str(n_active_ks))}, label %{tag}_go, label %{tag}_sync")
            ir.emit(f"{tag}_go:")

        # Issue ALL 6 `<4 x float>` weight loads in ONE burst to hide 100% of L2 latency!
        wvs = []
        for u in range(6):
            ku = k_start if u == 0 else ir.iadd(k_start, str(u))
            w_idx = ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64")
            wvs.append(ir.ld_g4(w_arg, w_idx))

        acc = [[zero] * 4 for _ in range(4)]  # acc[j][m] so j is outer, m=0..3 contiguous for st_s4!
        for u in range(6):
            ku = k_start if u == 0 else ir.iadd(k_start, str(u))
            s_off = ir.ishl(ku, "2")
            if src_base != 0:
                s_off = ir.iadd(s_off, str(src_base))
            xm = _ld_s4(ir, s_off)
            wu = wvs[u]
            for j in range(4):
                for m in range(4):
                    acc[j][m] = ir.fmul(wu[j], xm[m]) if u == 0 else ir.fma(wu[j], xm[m], acc[j][m])

        for j in range(4):
            ro = red_slice_base if j == 0 else ir.iadd(red_slice_base, str(j * 4))
            _st_s4(ir, ro, acc[j][0], acc[j][1], acc[j][2], acc[j][3])

        if n_active_ks < 16:
            ir.emit(f"  br label %{tag}_sync")
            ir.emit(f"{tag}_sync:")
        ir.syncthreads()

        # Dual-mapped zero-bank-conflict reduction across n_active_ks slices (ALL 384 threads!)
        s_vals = [ir.ld_s(ir.iadd(tid, str(768 + k_s * stride_buf))) for k_s in range(n_active_ks)]
        # Balanced tree sum for precision & ILP!
        cur = s_vals
        while len(cur) > 1:
            nxt = []
            for idx in range(0, len(cur), 2):
                if idx + 1 < len(cur):
                    nxt.append(ir.fadd(cur[idx], cur[idx + 1]))
                else:
                    nxt.append(cur[idx])
            cur = nxt
        return cur[0] if init_r == zero else ir.fadd(init_r, cur[0])

    # 1. Layer 0: A(0) -> B(1)
    z0_r = matmul_ks16("l0", "%w0", 72, 0, b0_r)
    h0_r, ds0_r = _silu_dsilu(ir, z0_r)
    ir.st_s(ir.iadd(tid, str(stride_buf)), h0_r)
    ir.syncthreads()

    # 2. Layer 1: B(1) -> A(0)
    z1_r = matmul_ks16("l1", "%w1", 96, 1, b1_r)
    s1_r, ds1_r = _silu_dsilu(ir, z1_r)
    h1_r = ir.fadd(h0_r, s1_r)
    ir.st_s(tid, h1_r)
    ir.syncthreads()

    # 3. Layer 2: A(0) -> B(1) (+ optional atom_e)
    z2_r = matmul_ks16("l2", "%w2", 96, 0, b2_r)
    s2_r, ds2_r = _silu_dsilu(ir, z2_r)
    dz2_r = ir.fmul(w3_r, ds2_r)
    if compute_e:
        ir.st_s(ir.iadd(tid, str(stride_buf)), ir.fmul(ir.fadd(h1_r, s2_r), w3_r))
        ir.syncthreads()
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '4')}, label %re_chk, label %re_done")
        ir.emit("re_chk:")
        ea = ir.iadd(base_n, tid)
        ir.emit(f"  br i1 {ir.icmp('slt', ea, '%N')}, label %re_go, label %re_done")
        ir.emit("re_go:")
        b3v = ir.ld_g("%b3", "0")
        ir.emit("  br label %re_lp")
        ir.emit("re_lp:")
        rk = ir.tmp("rk"); rkn = ir.tmp("rkn"); ry = ir.tmp("ry"); ryn = ir.tmp("ryn")
        ir.emit(f"  {rk} = phi i32 [ 0, %re_go ], [ {rkn}, %re_lp ]")
        ir.emit(f"  {ry} = phi float [ {b3v}, %re_go ], [ {ryn}, %re_lp ]")
        rv = ir.ld_s(ir.iadd(ir.iadd(ir.ishl(rk, "2"), str(stride_buf)), tid))
        ir.emit(f"  {ryn} = fadd float {ry}, {rv}")
        ir.emit(f"  {rkn} = add nuw nsw i32 {rk}, 1")
        ir.emit(f"  br i1 {ir.icmp('ult', rkn, '96')}, label %re_lp, label %re_st")
        ir.emit("re_st:")
        ea64 = ir.sext64(ea)
        obv = ir.ld_g("%out_bias", ir.sext64(ir.ld_g("%ltype", ea64, "i32", 4)), "double", 8)
        ir.st_g("%atom_e", ea64, ir.dadd(ir.fpext(ryn), obv), "double", 8)
        ir.emit("  br label %re_done")
        ir.emit("re_done:")
        ir.syncthreads()

    ir.st_s(ir.iadd(tid, str(stride_buf)), dz2_r)
    ir.syncthreads()

    # 4. BWD 2: B(1) -> A(0)
    dh1_r = matmul_ks16("b2", "%w2T", 96, 1, w3_r)
    ir.st_s(tid, ir.fmul(dh1_r, ds1_r))
    ir.syncthreads()

    # 5. BWD 1: A(0) -> B(1)
    dh0_r = matmul_ks16("b1", "%w1T", 96, 0, dh1_r)
    ir.st_s(ir.iadd(tid, str(stride_buf)), ir.fmul(dh0_r, ds0_r))
    ir.syncthreads()

    # 6. BWD 0: B(1) -> d_desc[0..69, base_n..base_n+3]
    dd_r = matmul_ks16("b0", "%w0T", 96, 1, zero)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', ch_r, '70'), ok_r, 'i1')}, label %st_dd, label %done")
    ir.emit("st_dd:")
    ir.st_g("%d_desc", ir.iadd(ir.imul(ch_r64, n64, "i64"), ir.sext64(atom_r), "i64"), dd_r)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_fit_sramW_m32_ir(fn_name: str, compute_e: bool) -> Tuple[str, int, int]:
    """192-thread (8 row-groups x 24 col-groups, TM=4, TN=4, M=32) Cooperative SRAM W-Tiled Fitting MLP!
    SRAM: buf A [0..3071] (12 KB) + buf B [3072..6143] (12 KB) + W_tile [6144..7679] (16x96 = 6 KB) = 30 KB!
    Args (17): identical signature to `fit_2d_m16_*`.
    """
    M = 32
    TM = 4
    n_threads = 192
    stride_buf = 96 * M  # 3072
    w_smem_base = 2 * stride_buf  # 6144
    smem_bytes = (w_smem_base + 16 * 96) * 4  # 30,720 B

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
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
    tid = ir.tid_x(); bid = ir.ctaid_x()
    base_n = ir.ishl(bid, "5")  # bid * 32
    n64 = ir.sext64("%N"); zero = f32_lit(0.0)

    mg = ir.tmp("mg"); cg = ir.tmp("cg")
    ir.emit(f"  {mg} = udiv i32 {tid}, 24")  # 0..7
    ir.emit(f"  {cg} = urem i32 {tid}, 24")  # 0..23
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0)
    m0 = ir.ishl(mg, "2")
    atom_ok = [ir.icmp("slt", ir.iadd(base_n, ir.iadd(m0, str(tm))), "%N") for tm in range(TM)]

    # 0. Cooperative coalesced load of desc[0..69, base_n..base_n+31] -> buf A (zero rows 70..71)
    # 72 * 32 = 2304 floats = 12 floats/thread across 192 threads!
    for it in range(12):
        lin = tid if it == 0 else ir.iadd(tid, str(it * 192))
        rr = ir.ilshr(lin, "5"); mm = ir.iand(lin, "31")
        am = ir.iadd(base_n, mm)
        lt = f"ldt_{it}"; lf = f"ldf_{it}"; le = f"lde_{it}"
        cond = ir.iand(ir.icmp("ult", rr, "70"), ir.icmp("slt", am, "%N"), "i1")
        ir.emit(f"  br i1 {cond}, label %{lt}, label %{lf}")
        ir.emit(f"{lt}:")
        dv = ir.ld_g("%desc", ir.iadd(ir.imul(ir.zext64(rr), n64, "i64"), ir.sext64(am), "i64"))
        ir.emit(f"  br label %{le}")
        ir.emit(f"{lf}:")
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
        val = ir.tmp("dv")
        ir.emit(f"  {val} = phi float [ {dv}, %{lt} ], [ {zero}, %{lf} ]")
        ir.st_s(lin, val)
    ir.syncthreads()

    b0v = ir.ld_g4("%b0", c0_64)
    b1v = ir.ld_g4("%b1", c0_64)
    b2v = ir.ld_g4("%b2", c0_64)
    w3v = ir.ld_g4("%w3", c0_64)

    def store_tile_buf(dst_buf: int, vals_2d: List[List[str]]):
        buf_base = dst_buf * stride_buf
        for j in range(4):
            cj = c0 if j == 0 else ir.iadd(c0, str(j))
            off = ir.iadd(ir.ishl(cj, "5"), m0)
            if buf_base != 0:
                off = ir.iadd(off, str(buf_base))
            _st_s4(ir, off, vals_2d[0][j], vals_2d[1][j], vals_2d[2][j], vals_2d[3][j])
        ir.syncthreads()

    w_st_off0 = ir.iadd(str(w_smem_base), ir.iadd(ir.imul(mg, "96"), c0))
    w_st_off1 = ir.iadd(str(w_smem_base + 8 * 96), ir.iadd(ir.imul(mg, "96"), c0))

    def matmul_sramW(tag: str, w_arg: str, K: int, src_buf: int, init_2d: List[List[str]]) -> List[List[str]]:
        """Cooperative SRAM W-tiled GEMM: K_TILE=16 (2 ld_g4/thread) for K=96, K_TILE=8 (1 ld_g4/thread) for K=72!"""
        kt = 16 if (K % 16 == 0) else 8
        src_base = src_buf * stride_buf
        ir.emit(f"  br label %{tag}_pre")
        ir.emit(f"{tag}_pre:")
        ir.emit(f"  br label %{tag}_lp")
        ir.emit(f"{tag}_lp:")
        k0 = f"%{tag}_k"; k0n = f"%{tag}_kn"
        ir.emit(f"  {k0} = phi i32 [ 0, %{tag}_pre ], [ {k0n}, %{tag}_lp ]")
        phis = [[f"%{tag}_p_{m}_{j}" for j in range(4)] for m in range(TM)]
        nxts = [[f"%{tag}_n_{m}_{j}" for j in range(4)] for m in range(TM)]
        for m in range(TM):
            for j in range(4):
                ir.emit(f"  {phis[m][j]} = phi float [ {init_2d[m][j]}, %{tag}_pre ], [ {nxts[m][j]}, %{tag}_lp ]")

        # Cooperative 128-bit load of W_tile[kt, 96] into SRAM!
        r0 = ir.iadd(k0, mg)
        w0_v = ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(r0), "96", "i64"), c0_64, "i64"))
        if kt == 16:
            r1 = ir.iadd(r0, "8")
            w1_v = ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(r1), "96", "i64"), c0_64, "i64"))
            _st_s4(ir, w_st_off0, *w0_v)
            _st_s4(ir, w_st_off1, *w1_v)
        else:
            _st_s4(ir, w_st_off0, *w0_v)
        ir.syncthreads()

        # Pure SRAM outer-product loop (ZERO global loads!)
        cur = [list(row) for row in phis]
        for u in range(kt):
            wu = _ld_s4(ir, ir.iadd(str(w_smem_base + u * 96), c0))
            ku = k0 if u == 0 else ir.iadd(k0, str(u))
            x_off = ir.iadd(ir.ishl(ku, "5"), m0)
            if src_base != 0:
                x_off = ir.iadd(x_off, str(src_base))
            xu = _ld_s4(ir, x_off)
            new_cur = [[None] * 4 for _ in range(TM)]
            for m in range(TM):
                for j in range(4):
                    out_v = nxts[m][j] if u == kt - 1 else ir.tmp("am")
                    ir.emit(f"  {out_v} = call float @llvm.fma.f32(float {wu[j]}, float {xu[m]}, float {cur[m][j]})")
                    new_cur[m][j] = out_v
            cur = new_cur

        ir.syncthreads()
        ir.emit(f"  {k0n} = add nuw nsw i32 {k0}, {kt}")
        ir.emit(f"  br i1 {ir.icmp('ult', k0n, str(K))}, label %{tag}_lp, label %{tag}_done")
        ir.emit(f"{tag}_done:")
        return nxts

    # 1. Layer 0: A(0) -> B(1)
    z0 = matmul_sramW("l0", "%w0", 72, 0, [list(b0v) for _ in range(TM)])
    h0 = [[None] * 4 for _ in range(TM)]
    ds0 = [[None] * 4 for _ in range(TM)]
    for m in range(TM):
        for j in range(4):
            h0[m][j], ds0[m][j] = _silu_dsilu(ir, z0[m][j])
    store_tile_buf(1, h0)

    # 2. Layer 1: B(1) -> A(0)
    z1 = matmul_sramW("l1", "%w1", 96, 1, [list(b1v) for _ in range(TM)])
    h1 = [[None] * 4 for _ in range(TM)]
    ds1 = [[None] * 4 for _ in range(TM)]
    for m in range(TM):
        for j in range(4):
            s, ds = _silu_dsilu(ir, z1[m][j])
            h1[m][j] = ir.fadd(h0[m][j], s)
            ds1[m][j] = ds
    store_tile_buf(0, h1)

    # 3. Layer 2: A(0) -> B(1) (+ optional atom_e)
    z2 = matmul_sramW("l2", "%w2", 96, 0, [list(b2v) for _ in range(TM)])
    dz2 = [[None] * 4 for _ in range(TM)]
    h2w3 = [[None] * 4 for _ in range(TM)]
    for m in range(TM):
        for j in range(4):
            s, ds = _silu_dsilu(ir, z2[m][j])
            dz2[m][j] = ir.fmul(w3v[j], ds)
            if compute_e:
                h2w3[m][j] = ir.fmul(ir.fadd(h1[m][j], s), w3v[j])

    if compute_e:
        store_tile_buf(1, h2w3)
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %re_chk, label %re_done")
        ir.emit("re_chk:")
        ea = ir.iadd(base_n, tid)
        ir.emit(f"  br i1 {ir.icmp('slt', ea, '%N')}, label %re_go, label %re_done")
        ir.emit("re_go:")
        b3v = ir.ld_g("%b3", "0")
        ir.emit("  br label %re_lp")
        ir.emit("re_lp:")
        rk = ir.tmp("rk"); rkn = ir.tmp("rkn"); ry = ir.tmp("ry"); ryn = ir.tmp("ryn")
        ir.emit(f"  {rk} = phi i32 [ 0, %re_go ], [ {rkn}, %re_lp ]")
        ir.emit(f"  {ry} = phi float [ {b3v}, %re_go ], [ {ryn}, %re_lp ]")
        rv = ir.ld_s(ir.iadd(ir.iadd(ir.ishl(rk, "5"), str(stride_buf)), tid))
        ir.emit(f"  {ryn} = fadd float {ry}, {rv}")
        ir.emit(f"  {rkn} = add nuw nsw i32 {rk}, 1")
        ir.emit(f"  br i1 {ir.icmp('ult', rkn, '96')}, label %re_lp, label %re_st")
        ir.emit("re_st:")
        ea64 = ir.sext64(ea)
        obv = ir.ld_g("%out_bias", ir.sext64(ir.ld_g("%ltype", ea64, "i32", 4)), "double", 8)
        ir.st_g("%atom_e", ea64, ir.dadd(ir.fpext(ryn), obv), "double", 8)
        ir.emit("  br label %re_done")
        ir.emit("re_done:")
        ir.syncthreads()

    store_tile_buf(1, dz2)

    # 4. BWD 2: B(1) -> A(0)
    dh1 = matmul_sramW("b2", "%w2T", 96, 1, [list(w3v) for _ in range(TM)])
    dz1 = [[ir.fmul(dh1[m][j], ds1[m][j]) for j in range(4)] for m in range(TM)]
    store_tile_buf(0, dz1)

    # 5. BWD 1: A(0) -> B(1)
    dh0 = matmul_sramW("b1", "%w1T", 96, 0, dh1)
    dz0 = [[ir.fmul(dh0[m][j], ds0[m][j]) for j in range(4)] for m in range(TM)]
    store_tile_buf(1, dz0)

    # 6. BWD 0: B(1) -> d_desc[0..69, base_n+m0..+3]
    dd = matmul_sramW("b0", "%w0T", 96, 1, [[zero] * 4 for _ in range(TM)])
    for j in range(4):
        cj = c0 if j == 0 else ir.iadd(c0, str(j))
        lt_c = f"stc_{j}"; le_c = f"stce_{j}"
        ir.emit(f"  br i1 {ir.icmp('ult', cj, '70')}, label %{lt_c}, label %{le_c}")
        ir.emit(f"{lt_c}:")
        row_g = ir.iadd(ir.imul(ir.zext64(cj), n64, "i64"), ir.sext64(ir.iadd(base_n, m0)), "i64")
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


def emit_fit_ks4_m16_ir(fn_name: str, compute_e: bool) -> Tuple[str, int, int]:
    """Dual-Mapped 384-Thread `M=16, TM=4, TN=4, k_split=4` Fitting MLP (30 KB SMEM < 32 KB cliff, ZERO register spill!).
    - GEMM phase: 4 split-K x 4 row-groups x 24 col-groups = 384 threads! 6-way `<4 x float>` weight prefetch!
      `ks=0` writes partial into `buf[dst]` (6 KB), `ks=1..3` write into `red[0..2]` (18 KB) -> 30 KB SMEM total!
    - Reduction + SiLU + Residual phase: 96 channels x 4 atom-groups = 384 threads (ALL 384 active, 128-bit `<4 x float>`!).
      Each thread holds ONLY 12 persistent floats (`h0[4], ds0[4], ds1[4]`) -> ZERO register spill!
    """
    M = 16
    n_threads = 384
    stride_buf = 96 * M  # 1,536 floats = 6 KB
    smem_bytes = 5 * stride_buf * 4  # buf A (0) + buf B (1) + red[0..2] (2..4) = 7,680 floats = 30,720 B (< 32 KB!)

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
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
    tid = ir.tid_x(); bid = ir.ctaid_x()
    base_n = ir.ishl(bid, "4")  # bid * 16
    n64 = ir.sext64("%N"); zero = f32_lit(0.0)

    # GEMM coordinates: ks in 0..3, rem in 0..95, mg in 0..3, cg in 0..23
    ks = ir.tmp("ks"); rem = ir.tmp("rem"); mg = ir.tmp("mg"); cg = ir.tmp("cg")
    ir.emit(f"  {ks} = udiv i32 {tid}, 96")
    ir.emit(f"  {rem} = urem i32 {tid}, 96")
    ir.emit(f"  {mg} = udiv i32 {rem}, 24")
    ir.emit(f"  {cg} = urem i32 {rem}, 24")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0)
    m0 = ir.ishl(mg, "2")  # 0, 4, 8, 12
    is_ks0 = ir.icmp("eq", ks, "0")
    red_k_base = ir.imul(ir.iadd(ks, "1"), str(stride_buf))  # for ks=1..3 -> 2,3,4 * stride_buf

    # Dual-mapped reduction coordinates: ch_r in 0..95, mg_r in 0..3 (m_r = mg_r*4 .. +3)
    ch_r = ir.ilshr(tid, "2"); mg_r = ir.iand(tid, "3")
    ch_r64 = ir.zext64(ch_r)
    m_r0 = ir.ishl(mg_r, "2")
    rm_off = ir.iadd(ir.ishl(ch_r, "4"), m_r0)  # ch_r * 16 + mg_r * 4 (16B aligned!)
    a_ok_r = [ir.icmp("slt", ir.iadd(base_n, ir.iadd(m_r0, str(m))), "%N") for m in range(4)]

    # 0. Cooperative 288-thread load of desc[0..69, base_n..+15] into buf A (zero rows 70..71), ZERO loops!
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '288')}, label %ld_d, label %ld_d_e")
    ir.emit("ld_d:")
    ch_lt70 = ir.icmp("ult", ch_r, "70")
    d_row = ir.iadd(ir.imul(ch_r64, n64, "i64"), ir.sext64(ir.iadd(base_n, m_r0)), "i64")
    dvs = []
    for m in range(4):
        lt = f"ldt_{m}"; lf = f"ldf_{m}"; le = f"lde_{m}"
        ir.emit(f"  br i1 {ir.iand(ch_lt70, a_ok_r[m], 'i1')}, label %{lt}, label %{lf}")
        ir.emit(f"{lt}:")
        dv = ir.ld_g("%desc", d_row if m == 0 else ir.iadd(d_row, str(m), "i64"))
        ir.emit(f"  br label %{le}")
        ir.emit(f"{lf}:")
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
        v = ir.tmp("dv")
        ir.emit(f"  {v} = phi float [ {dv}, %{lt} ], [ {zero}, %{lf} ]")
        dvs.append(v)
    _st_s4(ir, rm_off, dvs[0], dvs[1], dvs[2], dvs[3])
    ir.emit("  br label %ld_d_e")
    ir.emit("ld_d_e:")
    ir.syncthreads()

    b0_r = ir.ld_g("%b0", ch_r64)
    b1_r = ir.ld_g("%b1", ch_r64)
    b2_r = ir.ld_g("%b2", ch_r64)
    w3_r = ir.ld_g("%w3", ch_r64)

    def matmul_ks4(tag: str, w_arg: str, K: int, src_buf: int, dst_buf: int, init_4: List[str]) -> List[str]:
        chunk_k = K // 4  # 18 for K=72, 24 for K=96
        unroll = 6
        assert chunk_k % unroll == 0
        src_base = src_buf * stride_buf
        dst_base = dst_buf * stride_buf
        k_start = ir.imul(ks, str(chunk_k)); k_end = ir.iadd(k_start, str(chunk_k))

        ir.emit(f"  br label %{tag}_pre")
        ir.emit(f"{tag}_pre:")
        ir.emit(f"  br label %{tag}_lp")
        ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ {k_start}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4):
                ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")

        # 6-way `<4 x float>` weight prefetch!
        kus, wvs = [], []
        for u in range(unroll):
            ku = kp if u == 0 else ir.iadd(kp, str(u))
            kus.append(ku)
            wvs.append(ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64")))

        cur = [list(row) for row in ap]
        for u in range(unroll):
            s_off = ir.iadd(ir.ishl(kus[u], "4"), m0)
            if src_base != 0:
                s_off = ir.iadd(s_off, str(src_base))
            xm = _ld_s4(ir, s_off)
            wu = wvs[u]
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an[j][m] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt

        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_st")
        ir.emit(f"{tag}_st:")
        # ks==0 writes to buf[dst_buf], ks==1..3 writes to red[ks-1] (buf 2, 3, 4)!
        slice_base = ir.sel(is_ks0, str(dst_base), red_k_base, "i32")
        for j in range(4):
            cj = c0 if j == 0 else ir.iadd(c0, str(j))
            off = ir.iadd(slice_base, ir.iadd(ir.ishl(cj, "4"), m0))
            _st_s4(ir, off, an[j][0], an[j][1], an[j][2], an[j][3])
        ir.syncthreads()

        # Dual-mapped 384-thread reduction (4 coalesced `<4 x float>` SRAM loads!)
        p0 = _ld_s4(ir, rm_off if dst_base == 0 else ir.iadd(rm_off, str(dst_base)))
        p1 = _ld_s4(ir, ir.iadd(rm_off, str(2 * stride_buf)))
        p2 = _ld_s4(ir, ir.iadd(rm_off, str(3 * stride_buf)))
        p3 = _ld_s4(ir, ir.iadd(rm_off, str(4 * stride_buf)))
        out4 = []
        for m in range(4):
            sm = ir.fadd(ir.fadd(p0[m], p1[m]), ir.fadd(p2[m], p3[m]))
            out4.append(sm if init_4[m] == zero else ir.fadd(init_4[m], sm))
        return out4

    # 1. Layer 0: A(0) -> B(1)
    z0_4 = matmul_ks4("l0", "%w0", 72, 0, 1, [b0_r] * 4)
    h0_4, ds0_4 = [], []
    for m in range(4):
        s, ds = _silu_dsilu(ir, z0_4[m])
        h0_4.append(s); ds0_4.append(ds)
    _st_s4(ir, ir.iadd(rm_off, str(stride_buf)), *h0_4)
    ir.syncthreads()

    # 2. Layer 1: B(1) -> A(0)
    z1_4 = matmul_ks4("l1", "%w1", 96, 1, 0, [b1_r] * 4)
    h1_4, ds1_4 = [], []
    for m in range(4):
        s, ds = _silu_dsilu(ir, z1_4[m])
        h1_4.append(ir.fadd(h0_4[m], s)); ds1_4.append(ds)
    _st_s4(ir, rm_off, *h1_4)
    ir.syncthreads()

    # 3. Layer 2: A(0) -> B(1) (+ optional atom_e)
    z2_4 = matmul_ks4("l2", "%w2", 96, 0, 1, [b2_r] * 4)
    dz2_4 = []
    if compute_e:
        hw_4 = []
        for m in range(4):
            s, ds = _silu_dsilu(ir, z2_4[m])
            dz2_4.append(ir.fmul(w3_r, ds))
            hw_4.append(ir.fmul(ir.fadd(h1_4[m], s), w3_r))
        _st_s4(ir, ir.iadd(rm_off, str(2 * stride_buf)), *hw_4)
        ir.syncthreads()
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '16')}, label %re_go, label %re_done")
        ir.emit("re_go:")
        ea = ir.iadd(base_n, tid)
        ir.emit(f"  br i1 {ir.icmp('slt', ea, '%N')}, label %re_lp0, label %re_done")
        ir.emit("re_lp0:")
        b3v = ir.ld_g("%b3", "0")
        ir.emit("  br label %re_lp")
        ir.emit("re_lp:")
        rk = ir.tmp("rk"); rkn = ir.tmp("rkn"); ry = ir.tmp("ry"); ryn = ir.tmp("ryn")
        ir.emit(f"  {rk} = phi i32 [ 0, %re_lp0 ], [ {rkn}, %re_lp ]")
        ir.emit(f"  {ry} = phi float [ {b3v}, %re_lp0 ], [ {ryn}, %re_lp ]")
        rv = ir.ld_s(ir.iadd(str(2 * stride_buf), ir.iadd(ir.ishl(rk, "4"), tid)))
        ir.emit(f"  {ryn} = fadd float {ry}, {rv}")
        ir.emit(f"  {rkn} = add nuw nsw i32 {rk}, 1")
        ir.emit(f"  br i1 {ir.icmp('ult', rkn, '96')}, label %re_lp, label %re_st")
        ir.emit("re_st:")
        ea64 = ir.sext64(ea)
        obv = ir.ld_g("%out_bias", ir.sext64(ir.ld_g("%ltype", ea64, "i32", 4)), "double", 8)
        ir.st_g("%atom_e", ea64, ir.dadd(ir.fpext(ryn), obv), "double", 8)
        ir.emit("  br label %re_done")
        ir.emit("re_done:")
        ir.syncthreads()
    else:
        for m in range(4):
            _, ds = _silu_dsilu(ir, z2_4[m])
            dz2_4.append(ir.fmul(w3_r, ds))
    _st_s4(ir, ir.iadd(rm_off, str(stride_buf)), *dz2_4)
    ir.syncthreads()

    # 4. BWD 2: B(1) -> A(0)
    dh1_4 = matmul_ks4("b2", "%w2T", 96, 1, 0, [w3_r] * 4)
    _st_s4(ir, rm_off, *[ir.fmul(dh1_4[m], ds1_4[m]) for m in range(4)])
    ir.syncthreads()

    # 5. BWD 1: A(0) -> B(1)
    dh0_4 = matmul_ks4("b1", "%w1T", 96, 0, 1, dh1_4)
    _st_s4(ir, ir.iadd(rm_off, str(stride_buf)), *[ir.fmul(dh0_4[m], ds0_4[m]) for m in range(4)])
    ir.syncthreads()

    # 6. BWD 0: B(1) -> d_desc[0..69, base_n+m_r0..+3]
    dd_4 = matmul_ks4("b0", "%w0T", 96, 1, 0, [zero] * 4)
    ir.emit(f"  br i1 {ir.icmp('ult', ch_r, '70')}, label %st_dd, label %done")
    ir.emit("st_dd:")
    row_g = ir.iadd(ir.imul(ch_r64, n64, "i64"), ir.sext64(ir.iadd(base_n, m_r0)), "i64")
    for m in range(4):
        lt_m = f"sm_{m}"; le_m = f"sme_{m}"
        ir.emit(f"  br i1 {a_ok_r[m]}, label %{lt_m}, label %{le_m}")
        ir.emit(f"{lt_m}:")
        ir.st_g("%d_desc", row_g if m == 0 else ir.iadd(row_g, str(m), "i64"), dd_4[m])
        ir.emit(f"  br label %{le_m}")
        ir.emit(f"{le_m}:")
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_fit_ks2_m16_u6_ir(fn_name: str = "fit_ks2_m16_u6_noe") -> Tuple[str, int, int]:
    """Dual-Mapped 192-Thread (`2 ks x 4 mg x 24 cg`, `TM=4, TN=4`, `M=16`, `unroll=6`, **18,432 B SMEM**!).
    Verified -9.7 us faster than `fit_ks4_m16` on G06-L (60.5 vs 70.2 us) and faster on A08-L (262.2 us)!
    """
    M = 16; n_threads = 192; stride_buf = 96 * M
    smem_bytes = 3 * stride_buf * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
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
    tid = ir.tid_x(); bid = ir.ctaid_x()
    base_n = ir.ishl(bid, "4"); n64 = ir.sext64("%N"); zero = f32_lit(0.0)

    ks = ir.tmp("ks"); rem = ir.tmp("rem"); mg = ir.tmp("mg"); cg = ir.tmp("cg")
    ir.emit(f"  {ks} = udiv i32 {tid}, 96")
    ir.emit(f"  {rem} = urem i32 {tid}, 96")
    ir.emit(f"  {mg} = udiv i32 {rem}, 24")
    ir.emit(f"  {cg} = urem i32 {rem}, 24")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0); m0 = ir.ishl(mg, "2")
    is_ks0 = ir.icmp("eq", ks, "0")

    ch_r = ir.ilshr(tid, "1"); half = ir.iand(tid, "1"); ch_r64 = ir.zext64(ch_r)
    m_r0 = ir.ishl(half, "3")
    rm_off0 = ir.iadd(ir.ishl(ch_r, "4"), m_r0)
    rm_off1 = ir.iadd(rm_off0, "4")
    a_ok = [ir.icmp("slt", ir.iadd(base_n, ir.iadd(m_r0, str(m))), "%N") for m in range(8)]

    ir.emit(f"  br i1 {ir.icmp('ult', ch_r, '72')}, label %ld_d, label %ld_d_e")
    ir.emit("ld_d:")
    ch_lt70 = ir.icmp("ult", ch_r, "70")
    d_row = ir.iadd(ir.imul(ch_r64, n64, "i64"), ir.sext64(ir.iadd(base_n, m_r0)), "i64")
    dvs = []
    for m in range(8):
        lt, lf, le = f"ldt_{m}", f"ldf_{m}", f"lde_{m}"
        ir.emit(f"  br i1 {ir.iand(ch_lt70, a_ok[m], 'i1')}, label %{lt}, label %{lf}")
        ir.emit(f"{lt}:")
        dv = ir.ld_g("%desc", d_row if m == 0 else ir.iadd(d_row, str(m), "i64"))
        ir.emit(f"  br label %{le}")
        ir.emit(f"{lf}:")
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
        v = ir.tmp("dv"); ir.emit(f"  {v} = phi float [ {dv}, %{lt} ], [ {zero}, %{lf} ]")
        dvs.append(v)
    _st_s4(ir, rm_off0, *dvs[:4]); _st_s4(ir, rm_off1, *dvs[4:])
    ir.emit("  br label %ld_d_e")
    ir.emit("ld_d_e:")
    ir.syncthreads()

    b0_r = ir.ld_g("%b0", ch_r64); b1_r = ir.ld_g("%b1", ch_r64)
    b2_r = ir.ld_g("%b2", ch_r64); w3_r = ir.ld_g("%w3", ch_r64)

    def matmul_ks2(tag: str, w_arg: str, K: int, src_buf: int, dst_buf: int, init_8: List[str]) -> List[str]:
        chunk_k = K // 2
        u_step = 6
        sb = src_buf * stride_buf; db = dst_buf * stride_buf
        k_start = ir.imul(ks, str(chunk_k)); k_end = ir.iadd(k_start, str(chunk_k))
        ir.emit(f"  br label %{tag}_pre")
        ir.emit(f"{tag}_pre:")
        ir.emit(f"  br label %{tag}_lp")
        ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ {k_start}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4):
                ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        kus, wvs = [], []
        for u in range(u_step):
            ku = kp if u == 0 else ir.iadd(kp, str(u))
            kus.append(ku)
            wvs.append(ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64")))
        cur = [list(r) for r in ap]
        for u in range(u_step):
            s_off = ir.iadd(ir.ishl(kus[u], "4"), m0)
            if sb != 0: s_off = ir.iadd(s_off, str(sb))
            xm = _ld_s4(ir, s_off); wu = wvs[u]
            nxt = [[None]*4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an[j][m] if u == u_step - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {u_step}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_st")
        ir.emit(f"{tag}_st:")
        slb = ir.sel(is_ks0, str(db), str(2 * stride_buf), "i32")
        for j in range(4):
            cj = c0 if j == 0 else ir.iadd(c0, str(j))
            _st_s4(ir, ir.iadd(slb, ir.iadd(ir.ishl(cj, "4"), m0)), an[j][0], an[j][1], an[j][2], an[j][3])
        ir.syncthreads()
        p0a = _ld_s4(ir, rm_off0 if db == 0 else ir.iadd(rm_off0, str(db)))
        p1a = _ld_s4(ir, ir.iadd(rm_off0, str(2 * stride_buf)))
        p0b = _ld_s4(ir, rm_off1 if db == 0 else ir.iadd(rm_off1, str(db)))
        p1b = _ld_s4(ir, ir.iadd(rm_off1, str(2 * stride_buf)))
        out8 = []
        for m in range(4):
            sm = ir.fadd(p0a[m], p1a[m])
            out8.append(sm if init_8[m] == zero else ir.fadd(init_8[m], sm))
        for m in range(4):
            sm = ir.fadd(p0b[m], p1b[m])
            out8.append(sm if init_8[4 + m] == zero else ir.fadd(init_8[4 + m], sm))
        return out8

    z0 = matmul_ks2("l0", "%w0", 72, 0, 1, [b0_r]*8)
    h0, ds0 = [], []
    for m in range(8): s, ds = _silu_dsilu(ir, z0[m]); h0.append(s); ds0.append(ds)
    _st_s4(ir, ir.iadd(rm_off0, str(stride_buf)), *h0[:4]); _st_s4(ir, ir.iadd(rm_off1, str(stride_buf)), *h0[4:])
    ir.syncthreads()
    z1 = matmul_ks2("l1", "%w1", 96, 1, 0, [b1_r]*8)
    h1, ds1 = [], []
    for m in range(8): s, ds = _silu_dsilu(ir, z1[m]); h1.append(ir.fadd(h0[m], s)); ds1.append(ds)
    _st_s4(ir, rm_off0, *h1[:4]); _st_s4(ir, rm_off1, *h1[4:])
    ir.syncthreads()
    z2 = matmul_ks2("l2", "%w2", 96, 0, 1, [b2_r]*8)
    dz2 = [ir.fmul(w3_r, _silu_dsilu(ir, z2[m])[1]) for m in range(8)]
    _st_s4(ir, ir.iadd(rm_off0, str(stride_buf)), *dz2[:4]); _st_s4(ir, ir.iadd(rm_off1, str(stride_buf)), *dz2[4:])
    ir.syncthreads()
    dh1 = matmul_ks2("b2", "%w2T", 96, 1, 0, [w3_r]*8)
    dz1 = [ir.fmul(dh1[m], ds1[m]) for m in range(8)]
    _st_s4(ir, rm_off0, *dz1[:4]); _st_s4(ir, rm_off1, *dz1[4:])
    ir.syncthreads()
    dh0 = matmul_ks2("b1", "%w1T", 96, 0, 1, dh1)
    dz0 = [ir.fmul(dh0[m], ds0[m]) for m in range(8)]
    _st_s4(ir, ir.iadd(rm_off0, str(stride_buf)), *dz0[:4]); _st_s4(ir, ir.iadd(rm_off1, str(stride_buf)), *dz0[4:])
    ir.syncthreads()
    dd = matmul_ks2("b0", "%w0T", 96, 1, 0, [zero]*8)
    ir.emit(f"  br i1 {ir.icmp('ult', ch_r, '70')}, label %st_dd, label %done")
    ir.emit("st_dd:")
    row_g = ir.iadd(ir.imul(ch_r64, n64, "i64"), ir.sext64(ir.iadd(base_n, m_r0)), "i64")
    for m in range(8):
        ir.emit(f"  br i1 {a_ok[m]}, label %sm_{m}, label %sme_{m}")
        ir.emit(f"sm_{m}:")
        ir.st_g("%d_desc", row_g if m == 0 else ir.iadd(row_g, str(m), "i64"), dd[m])
        ir.emit(f"  br label %sme_{m}")
        ir.emit(f"sme_{m}:")
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_fit_fullW_ir(fn_name: str, M: int = 32, TM: int = 4) -> Tuple[str, int, int]:
    """FULL-W-in-SRAM 2D Register-Tiled 6-Layer Fitting MLP (compute_e=False, 100% IEEE FP32, ZERO inner barriers!).
    Exploits MTT S5000's 192 KB SRAM/MP:
      - M=32, TM=4 (192 thr, 84 KB SMEM -> 2 blks/MP, ~42 regs -> ZERO spill!)
      - M=32, TM=8 ( 96 thr, 84 KB SMEM -> 2 blks/MP, ~64 regs -> 32 FMAs / 3 SRAM loads!)
      - M=64, TM=4 (384 thr, 132 KB SMEM -> 1 blk/MP = 12 warps/MP!)
      - M=64, TM=8 (192 thr, 132 KB SMEM -> 1 blk/MP, 16x less L2 weight traffic!)
    """
    assert M in (32, 64) and TM in (4, 8)
    n_mg = M // TM
    n_threads = n_mg * 24
    sh_m = {32: "5", 64: "6"}[M]
    stride_buf = 96 * M
    w_smem_base = 4 * stride_buf  # bufA(0), bufB(1), ds0(2), ds1(3), W_full(4)
    smem_bytes = (w_smem_base + 96 * 96) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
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
    tid = ir.tid_x(); bid = ir.ctaid_x()
    base_n = ir.ishl(bid, sh_m)
    n64 = ir.sext64("%N"); zero = f32_lit(0.0)

    mg = ir.tmp("mg"); cg = ir.tmp("cg")
    ir.emit(f"  {mg} = udiv i32 {tid}, 24")
    ir.emit(f"  {cg} = urem i32 {tid}, 24")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0)
    m0 = ir.imul(mg, str(TM))
    atom_ok = [ir.icmp("slt", ir.iadd(base_n, ir.iadd(m0, str(tm))), "%N") for tm in range(TM)]

    # 0. Cooperative coalesced load of desc[0..69, base_n..base_n+M-1] -> buf A (zero rows 70..71)
    tot_desc_f = 72 * M
    n_iters_d = (tot_desc_f + n_threads - 1) // n_threads
    for it in range(n_iters_d):
        lin = tid if it == 0 else ir.iadd(tid, str(it * n_threads))
        in_d = ir.icmp("ult", lin, str(tot_desc_f)) if (it + 1) * n_threads > tot_desc_f else None
        rr = ir.ilshr(lin, sh_m); mm = ir.iand(lin, str(M - 1))
        am = ir.iadd(base_n, mm)
        lt = f"ldt_{it}"; lf = f"ldf_{it}"; le = f"lde_{it}"
        cond = ir.iand(ir.icmp("ult", rr, "70"), ir.icmp("slt", am, "%N"), "i1")
        if in_d is not None:
            cond = ir.iand(in_d, cond, "i1")
        ir.emit(f"  br i1 {cond}, label %{lt}, label %{lf}")
        ir.emit(f"{lt}:")
        dv = ir.ld_g("%desc", ir.iadd(ir.imul(ir.zext64(rr), n64, "i64"), ir.sext64(am), "i64"))
        ir.emit(f"  br label %{le}")
        ir.emit(f"{lf}:")
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
        val = ir.tmp("dv")
        ir.emit(f"  {val} = phi float [ {dv}, %{lt} ], [ {zero}, %{lf} ]")
        if in_d is not None:
            ls = f"lds_{it}"; lse = f"ldse_{it}"
            ir.emit(f"  br i1 {in_d}, label %{ls}, label %{lse}")
            ir.emit(f"{ls}:")
            ir.st_s(lin, val)
            ir.emit(f"  br label %{lse}")
            ir.emit(f"{lse}:")
        else:
            ir.st_s(lin, val)

    b0v = ir.ld_g4("%b0", c0_64)
    b1v = ir.ld_g4("%b1", c0_64)
    b2v = ir.ld_g4("%b2", c0_64)
    w3v = ir.ld_g4("%w3", c0_64)

    def store_tile_buf(dst_buf: int, vals_2d: List[List[str]], do_sync: bool = True):
        buf_base = dst_buf * stride_buf
        for j in range(4):
            cj = c0 if j == 0 else ir.iadd(c0, str(j))
            off = ir.iadd(ir.ishl(cj, sh_m), m0)
            if buf_base != 0:
                off = ir.iadd(off, str(buf_base))
            for t0 in range(0, TM, 4):
                o = off if t0 == 0 else ir.iadd(off, str(t0))
                _st_s4(ir, o, vals_2d[t0][j], vals_2d[t0 + 1][j], vals_2d[t0 + 2][j], vals_2d[t0 + 3][j])
        if do_sync:
            ir.syncthreads()

    def load_tile_buf(src_buf: int) -> List[List[str]]:
        buf_base = src_buf * stride_buf
        out = [[None] * 4 for _ in range(TM)]
        for j in range(4):
            cj = c0 if j == 0 else ir.iadd(c0, str(j))
            off = ir.iadd(ir.ishl(cj, sh_m), m0)
            if buf_base != 0:
                off = ir.iadd(off, str(buf_base))
            for t0 in range(0, TM, 4):
                o = off if t0 == 0 else ir.iadd(off, str(t0))
                v0, v1, v2, v3 = _ld_s4(ir, o)
                out[t0][j], out[t0 + 1][j], out[t0 + 2][j], out[t0 + 3][j] = v0, v1, v2, v3
        return out

    def load_full_W_to_smem(tag: str, w_arg: str, K: int):
        """Cooperatively load ENTIRE W[K, 96] into SRAM via contiguous 128-bit ld_g4 + st_s4!"""
        n_vec = K * 24  # 1728 for K=72, 2304 for K=96
        for step in range(0, n_vec, n_threads):
            v_idx = tid if step == 0 else ir.iadd(tid, str(step))
            if step + n_threads <= n_vec:
                f_off = ir.ishl(v_idx, "2")
                wv = ir.ld_g4(w_arg, ir.zext64(f_off))
                _st_s4(ir, ir.iadd(str(w_smem_base), f_off), *wv)
            else:
                lt_w = f"{tag}_wl_{step}"; le_w = f"{tag}_wle_{step}"
                ir.emit(f"  br i1 {ir.icmp('ult', v_idx, str(n_vec))}, label %{lt_w}, label %{le_w}")
                ir.emit(f"{lt_w}:")
                f_off = ir.ishl(v_idx, "2")
                wv = ir.ld_g4(w_arg, ir.zext64(f_off))
                _st_s4(ir, ir.iadd(str(w_smem_base), f_off), *wv)
                ir.emit(f"  br label %{le_w}")
                ir.emit(f"{le_w}:")
        ir.syncthreads()

    def matmul_fullW(tag: str, w_arg: str, K: int, src_buf: int, init_2d: List[List[str]]) -> List[List[str]]:
        load_full_W_to_smem(tag, w_arg, K)
        unroll = 4
        assert K % unroll == 0
        src_base = src_buf * stride_buf
        ir.emit(f"  br label %{tag}_pre")
        ir.emit(f"{tag}_pre:")
        ir.emit(f"  br label %{tag}_lp")
        ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ 0, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{m}_{j}" for j in range(4)] for m in range(TM)]
        an = [[f"%{tag}_n_{m}_{j}" for j in range(4)] for m in range(TM)]
        for m in range(TM):
            for j in range(4):
                ir.emit(f"  {ap[m][j]} = phi float [ {init_2d[m][j]}, %{tag}_pre ], [ {an[m][j]}, %{tag}_lp ]")

        cur = [list(row) for row in ap]
        for u in range(unroll):
            ku = kp if u == 0 else ir.iadd(kp, str(u))
            w_off = ir.iadd(str(w_smem_base), ir.iadd(ir.imul(ku, "96"), c0))
            wu = _ld_s4(ir, w_off)
            x_off = ir.iadd(ir.ishl(ku, sh_m), m0)
            if src_base != 0:
                x_off = ir.iadd(x_off, str(src_base))
            xu = []
            for t0 in range(0, TM, 4):
                xu.extend(_ld_s4(ir, x_off if t0 == 0 else ir.iadd(x_off, str(t0))))
            nxt = [[None] * 4 for _ in range(TM)]
            for m in range(TM):
                for j in range(4):
                    ov = an[m][j] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xu[m]}, float {cur[m][j]})")
                    nxt[m][j] = ov
            cur = nxt

        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, str(K))}, label %{tag}_lp, label %{tag}_done")
        ir.emit(f"{tag}_done:")
        return an

    # 1. Layer 0: desc(0) + W0 -> bufB(1) = h0, buf2 = ds0
    z0 = matmul_fullW("l0", "%w0", 72, 0, [list(b0v) for _ in range(TM)])
    h0 = [[None] * 4 for _ in range(TM)]
    ds0 = [[None] * 4 for _ in range(TM)]
    for m in range(TM):
        for j in range(4):
            h0[m][j], ds0[m][j] = _silu_dsilu(ir, z0[m][j])
    store_tile_buf(1, h0, do_sync=False)
    store_tile_buf(2, ds0, do_sync=True)

    # 2. Layer 1: h0(1) + W1 -> bufA(0) = h1, buf3 = ds1
    z1 = matmul_fullW("l1", "%w1", 96, 1, [list(b1v) for _ in range(TM)])
    h0_r = load_tile_buf(1)
    h1 = [[None] * 4 for _ in range(TM)]
    ds1 = [[None] * 4 for _ in range(TM)]
    for m in range(TM):
        for j in range(4):
            s, ds = _silu_dsilu(ir, z1[m][j])
            h1[m][j] = ir.fadd(h0_r[m][j], s)
            ds1[m][j] = ds
    store_tile_buf(0, h1, do_sync=False)
    store_tile_buf(3, ds1, do_sync=True)

    # 3. Layer 2: h1(0) + W2 -> bufB(1) = dz2
    z2 = matmul_fullW("l2", "%w2", 96, 0, [list(b2v) for _ in range(TM)])
    dz2 = [[ir.fmul(w3v[j], _silu_dsilu(ir, z2[m][j])[1]) for j in range(4)] for m in range(TM)]
    store_tile_buf(1, dz2, do_sync=True)

    # 4. BWD 2: dz2(1) + W2T -> bufA(0) = dz1
    dh1 = matmul_fullW("b2", "%w2T", 96, 1, [list(w3v) for _ in range(TM)])
    ds1_r = load_tile_buf(3)
    dz1 = [[ir.fmul(dh1[m][j], ds1_r[m][j]) for j in range(4)] for m in range(TM)]
    store_tile_buf(0, dz1, do_sync=True)

    # 5. BWD 1: dz1(0) + W1T -> bufB(1) = dz0
    dh0 = matmul_fullW("b1", "%w1T", 96, 0, dh1)
    ds0_r = load_tile_buf(2)
    dz0 = [[ir.fmul(dh0[m][j], ds0_r[m][j]) for j in range(4)] for m in range(TM)]
    store_tile_buf(1, dz0, do_sync=True)

    # 6. BWD 0: dz0(1) + W0T -> global d_desc[0..69, base_n+m0..+TM-1]
    dd = matmul_fullW("b0", "%w0T", 96, 1, [[zero] * 4 for _ in range(TM)])
    for j in range(4):
        cj = c0 if j == 0 else ir.iadd(c0, str(j))
        lt_c = f"stc_{j}"; le_c = f"stce_{j}"
        ir.emit(f"  br i1 {ir.icmp('ult', cj, '70')}, label %{lt_c}, label %{le_c}")
        ir.emit(f"{lt_c}:")
        row_g = ir.iadd(ir.imul(ir.zext64(cj), n64, "i64"), ir.sext64(ir.iadd(base_n, m0)), "i64")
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


def emit_fit_ks_shfl_ir(
    fn_name: str, M: int = 8, K_SPLIT: int = 4, unroll: int = 6, mg_inner: bool = False
) -> Tuple[str, int, int]:
    """ZERO-RED-BUF, 6-BARRIER Warp-Shuffle Reduce-Scatter Fitting MLP (`compute_e=False`, 100% IEEE FP32)!
    Args (17): identical signature to `fit_ks16_v4_m4_noe` / `fit_ks4_m16_noe` / `fit_ks2_m16_u6_noe`.
    - `fit_ks4_shfl_m8_noe`  (M=8,  KS=4, 192 thr,  6 KB SMEM): 45.7 us on A01-M/A08-M (-13 us!)
    - `fit_ks2_shfl_m16_noe` (M=16, KS=2, 192 thr, 12 KB SMEM): 56.7 us on G06-L (-4.2 us!)
    """
    assert M in (8, 16) and K_SPLIT in (2, 4)
    n_mg = M // 4
    n_pairs = n_mg * 24
    n_threads = n_pairs * K_SPLIT
    sh_m = {8: "3", 16: "4"}[M]
    sh_ks = {2: "1", 4: "2"}[K_SPLIT]
    stride_buf = 96 * M
    smem_bytes = 2 * stride_buf * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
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
    tid = ir.tid_x(); bid = ir.ctaid_x()
    base_n = ir.ishl(bid, sh_m)
    n64 = ir.sext64("%N"); zero = f32_lit(0.0)

    if mg_inner:
        sh_mg = {2: "1", 4: "2"}[n_mg]
        mg = ir.iand(tid, str(n_mg - 1))
        ks = ir.iand(ir.ilshr(tid, sh_mg), str(K_SPLIT - 1))
        cg = ir.ilshr(tid, str(int(sh_mg) + int(sh_ks)))
        xor0 = str(n_mg)
        xor1 = str(2 * n_mg)
    else:
        ks = ir.iand(tid, str(K_SPLIT - 1))
        pair_id = ir.ilshr(tid, sh_ks)
        mg = ir.tmp("mg"); cg = ir.tmp("cg")
        ir.emit(f"  {mg} = udiv i32 {pair_id}, 24")
        ir.emit(f"  {cg} = urem i32 {pair_id}, 24")
        xor0 = "1"
        xor1 = "2"
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0)
    m0 = ir.ishl(mg, "2")

    tot_d = 72 * M
    n_it_d = (tot_d + n_threads - 1) // n_threads
    for it in range(n_it_d):
        lin = tid if it == 0 else ir.iadd(tid, str(it * n_threads))
        in_d = ir.icmp("ult", lin, str(tot_d)) if (it + 1) * n_threads > tot_d else None
        rr = ir.ilshr(lin, sh_m); mm = ir.iand(lin, str(M - 1))
        am = ir.iadd(base_n, mm)
        lt = f"ldt_{it}"; lf = f"ldf_{it}"; le = f"lde_{it}"
        cond = ir.iand(ir.icmp("ult", rr, "70"), ir.icmp("slt", am, "%N"), "i1")
        if in_d is not None:
            cond = ir.iand(in_d, cond, "i1")
        ir.emit(f"  br i1 {cond}, label %{lt}, label %{lf}")
        ir.emit(f"{lt}:")
        dv = ir.ld_g("%desc", ir.iadd(ir.imul(ir.zext64(rr), n64, "i64"), ir.sext64(am), "i64"))
        ir.emit(f"  br label %{le}")
        ir.emit(f"{lf}:")
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
        val = ir.tmp("dv")
        ir.emit(f"  {val} = phi float [ {dv}, %{lt} ], [ {zero}, %{lf} ]")
        if in_d is not None:
            ls = f"lds_{it}"; lse = f"ldse_{it}"
            ir.emit(f"  br i1 {in_d}, label %{ls}, label %{lse}")
            ir.emit(f"{ls}:")
            ir.st_s(lin, val)
            ir.emit(f"  br label %{lse}")
            ir.emit(f"{lse}:")
        else:
            ir.st_s(lin, val)
    ir.syncthreads()

    if K_SPLIT == 2:
        my_c0 = ir.iadd(c0, ir.ishl(ks, "1"))
        my_cs = [my_c0, ir.iadd(my_c0, "1")]
    else:
        my_cs = [ir.iadd(c0, ks)]

    b0_my = [ir.ld_g("%b0", ir.zext64(c)) for c in my_cs]
    b1_my = [ir.ld_g("%b1", ir.zext64(c)) for c in my_cs]
    b2_my = [ir.ld_g("%b2", ir.zext64(c)) for c in my_cs]
    w3_my = [ir.ld_g("%w3", ir.zext64(c)) for c in my_cs]

    def st_my_buf(dst_buf: int, vals):
        bb = dst_buf * stride_buf
        for ci, c in enumerate(my_cs):
            off = ir.iadd(ir.ishl(c, sh_m), m0)
            if bb != 0:
                off = ir.iadd(off, str(bb))
            _st_s4(ir, off, vals[ci * 4], vals[ci * 4 + 1], vals[ci * 4 + 2], vals[ci * 4 + 3])
        ir.syncthreads()

    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
    bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0") if K_SPLIT >= 4 else None
    bit2 = ir.icmp("ne", ir.iand(ks, "4"), "0") if K_SPLIT == 8 else None
    is_owner = ir.icmp("eq", ir.iand(ks, "1"), "0") if K_SPLIT == 8 else None

    def matmul_shfl(tag: str, w_arg: str, K: int, src_buf: int, init_flat):
        sb = src_buf * stride_buf
        chunk = K // K_SPLIT
        k_start = ir.imul(ks, str(chunk)); k_end = ir.iadd(k_start, str(chunk))
        ir.emit(f"  br label %{tag}_pre")
        ir.emit(f"{tag}_pre:")
        ir.emit(f"  br label %{tag}_lp")
        ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ {k_start}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4):
                ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        kus, wvs = [], []
        for u in range(unroll):
            ku = kp if u == 0 else ir.iadd(kp, str(u))
            kus.append(ku)
            wvs.append(ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64")))
        cur = [list(r) for r in ap]
        for u in range(unroll):
            x_off = ir.iadd(ir.ishl(kus[u], sh_m), m0)
            if sb != 0:
                x_off = ir.iadd(x_off, str(sb))
            xm = _ld_s4(ir, x_off); wu = wvs[u]
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an[j][m] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_rs")
        ir.emit(f"{tag}_rs:")
        if K_SPLIT == 2:
            out = []
            for m in range(4):
                s0 = ir.sel(bit0, an[0][m], an[2][m]); s1 = ir.sel(bit0, an[1][m], an[3][m])
                k0 = ir.sel(bit0, an[2][m], an[0][m]); k1 = ir.sel(bit0, an[3][m], an[1][m])
                out.append((ir.fadd(k0, ir.shfl_xor_f32(s0, xor0)), ir.fadd(k1, ir.shfl_xor_f32(s1, xor0))))
            flat = [out[m][0] for m in range(4)] + [out[m][1] for m in range(4)]
        else:
            flat = []
            for m in range(4):
                s0 = ir.sel(bit1, an[0][m], an[2][m]); s1 = ir.sel(bit1, an[1][m], an[3][m])
                k0 = ir.sel(bit1, an[2][m], an[0][m]); k1 = ir.sel(bit1, an[3][m], an[1][m])
                t0 = ir.fadd(k0, ir.shfl_xor_f32(s0, xor1)); t1 = ir.fadd(k1, ir.shfl_xor_f32(s1, xor1))
                sf = ir.sel(bit0, t0, t1); kf = ir.sel(bit0, t1, t0)
                flat.append(ir.fadd(kf, ir.shfl_xor_f32(sf, xor0)))
        return [flat[i] if init_flat[i] == zero else ir.fadd(init_flat[i], flat[i]) for i in range(len(flat))]

    def exp4(ps):
        return [p for p in ps for _ in range(4)]

    n_el = len(my_cs) * 4
    z0 = matmul_shfl("l0", "%w0", 72, 0, exp4(b0_my))
    h0, ds0 = [], []
    for v in z0:
        s, ds = _silu_dsilu(ir, v); h0.append(s); ds0.append(ds)
    st_my_buf(1, h0)

    z1 = matmul_shfl("l1", "%w1", 96, 1, exp4(b1_my))
    h1, ds1 = [], []
    for i, v in enumerate(z1):
        s, ds = _silu_dsilu(ir, v); h1.append(ir.fadd(h0[i], s)); ds1.append(ds)
    st_my_buf(0, h1)

    z2 = matmul_shfl("l2", "%w2", 96, 0, exp4(b2_my))
    w3_ex = exp4(w3_my)
    dz2 = [ir.fmul(w3_ex[i], _silu_dsilu(ir, z2[i])[1]) for i in range(n_el)]
    st_my_buf(1, dz2)

    dh1 = matmul_shfl("b2", "%w2T", 96, 1, w3_ex)
    dz1 = [ir.fmul(dh1[i], ds1[i]) for i in range(n_el)]
    st_my_buf(0, dz1)

    dh0 = matmul_shfl("b1", "%w1T", 96, 0, dh1)
    dz0 = [ir.fmul(dh0[i], ds0[i]) for i in range(n_el)]
    st_my_buf(1, dz0)

    dd = matmul_shfl("b0", "%w0T", 96, 1, [zero] * n_el)
    for ci, c in enumerate(my_cs):
        lt_c = f"stc_{ci}"; le_c = f"stce_{ci}"
        ir.emit(f"  br i1 {ir.icmp('ult', c, '70')}, label %{lt_c}, label %{le_c}")
        ir.emit(f"{lt_c}:")
        a_base = ir.iadd(base_n, m0)
        rg = ir.iadd(ir.imul(ir.zext64(c), n64, "i64"), ir.sext64(a_base), "i64")
        lt4 = f"st4_{ci}"; lf4 = f"st4f_{ci}"; le4 = f"st4e_{ci}"
        ir.emit(f"  br i1 {ir.icmp('slt', ir.iadd(a_base, '3'), '%N')}, label %{lt4}, label %{lf4}")
        ir.emit(f"{lt4}:")
        ir.st_g4("%d_desc", rg, dd[ci * 4], dd[ci * 4 + 1], dd[ci * 4 + 2], dd[ci * 4 + 3])
        ir.emit(f"  br label %{le4}")
        ir.emit(f"{lf4}:")
        for m in range(4):
            ltm = f"sm_{ci}_{m}"; lem = f"sme_{ci}_{m}"
            ir.emit(f"  br i1 {ir.icmp('slt', ir.iadd(a_base, str(m)), '%N')}, label %{ltm}, label %{lem}")
            ir.emit(f"{ltm}:")
            ir.st_g("%d_desc", rg if m == 0 else ir.iadd(rg, str(m), "i64"), dd[ci * 4 + m])
            ir.emit(f"  br label %{lem}")
            ir.emit(f"{lem}:")
        ir.emit(f"  br label %{le4}")
        ir.emit(f"{le4}:")
        ir.emit(f"  br label %{le_c}")
        ir.emit(f"{le_c}:")
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_fit_ks2_m16_u6_sram_ir(fn_name: str = "fit_ks2_m16_u6_sram_noe", unroll: int = 6) -> Tuple[str, int, int]:
    """Low-Register `K_SPLIT=2`, `M=16` Fitting MLP (`30,720 B < 32 KB` SMEM, 192 thr, IEEE FP32)!
    Moves `ds0, ds1, h0, dh1` out of live registers into 2 SRAM buffers (`-32` live regs -> +occupancy!),
    slashing A01-L (15552) from 254.5 -> 224.8 us (-30 us!) and A08-L (16384) from 258.5 -> 228.8 us (-30 us!).
    Args (17): identical signature to `fit_ks2_m16_u6_noe`.
    """
    assert 36 % unroll == 0 and 48 % unroll == 0
    M = 16
    n_threads = 192
    stride_buf = 96 * M  # 1536 floats = 6144 B
    # SRAM: bufA(0), bufB(1), red(2), ds0(3), ds1/dh1(4) -> 5 * 6144 = 30,720 B (< 32 KB!)
    smem_bytes = 5 * stride_buf * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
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
    tid = ir.tid_x(); bid = ir.ctaid_x()
    base_n = ir.ishl(bid, "4"); n64 = ir.sext64("%N"); zero = f32_lit(0.0)

    is_ks0 = ir.icmp("ult", tid, "96")
    ks = ir.sel(is_ks0, "0", "1", "i32")
    sub = ir.sel(is_ks0, tid, ir.isub(tid, "96"), "i32")
    mg = ir.tmp("mg"); cg = ir.tmp("cg")
    ir.emit(f"  {mg} = udiv i32 {sub}, 24")
    ir.emit(f"  {cg} = urem i32 {sub}, 24")
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0); m0 = ir.ishl(mg, "2")

    ch_r = ir.ilshr(tid, "1"); half_r = ir.iand(tid, "1")
    ch_r64 = ir.zext64(ch_r); m_r0 = ir.ishl(half_r, "3")
    rm_off0 = ir.iadd(ir.ishl(ch_r, "4"), m_r0)
    rm_off1 = ir.iadd(rm_off0, "4")

    for it in range(6):
        lin = tid if it == 0 else ir.iadd(tid, str(it * 192))
        rr = ir.ilshr(lin, "4"); mm = ir.iand(lin, "15"); am = ir.iadd(base_n, mm)
        lt = f"lt_{it}"; lf = f"lf_{it}"; le = f"le_{it}"
        ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', rr, '70'), ir.icmp('slt', am, '%N'), 'i1')}, label %{lt}, label %{lf}")
        ir.emit(f"{lt}:")
        dv = ir.ld_g("%desc", ir.iadd(ir.imul(ir.zext64(rr), n64, "i64"), ir.sext64(am), "i64"))
        ir.emit(f"  br label %{le}")
        ir.emit(f"{lf}:")
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
        v = ir.tmp("dv")
        ir.emit(f"  {v} = phi float [ {dv}, %{lt} ], [ {zero}, %{lf} ]")
        ir.st_s(lin, v)
    ir.syncthreads()

    def st8(buf: int, vals, sync: bool = True):
        bb = buf * stride_buf
        _st_s4(ir, rm_off0 if bb == 0 else ir.iadd(rm_off0, str(bb)), *vals[:4])
        _st_s4(ir, rm_off1 if bb == 0 else ir.iadd(rm_off1, str(bb)), *vals[4:])
        if sync:
            ir.syncthreads()

    def ld8(buf: int):
        bb = buf * stride_buf
        return list(_ld_s4(ir, rm_off0 if bb == 0 else ir.iadd(rm_off0, str(bb)))) + list(_ld_s4(ir, rm_off1 if bb == 0 else ir.iadd(rm_off1, str(bb))))

    def p8(ptr: str):
        pv = ir.ld_g(ptr, ch_r64)
        return [pv] * 8

    def mm(tag: str, w_arg: str, K: int, src_buf: int, dst_buf: int, init8):
        sb = src_buf * stride_buf; db = dst_buf * stride_buf
        chunk = K // 2
        k_start = ir.imul(ks, str(chunk)); k_end = ir.iadd(k_start, str(chunk))
        ir.emit(f"  br label %{tag}_pre"); ir.emit(f"{tag}_pre:"); ir.emit(f"  br label %{tag}_lp")
        ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ {k_start}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4):
                ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        kus, wvs = [], []
        for u in range(unroll):
            ku = kp if u == 0 else ir.iadd(kp, str(u)); kus.append(ku)
            wvs.append(ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64")))
        cur = [list(r) for r in ap]
        for u in range(unroll):
            x_off = ir.iadd(ir.ishl(kus[u], "4"), m0)
            if sb != 0:
                x_off = ir.iadd(x_off, str(sb))
            xm = _ld_s4(ir, x_off); wu = wvs[u]
            nxt = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for m in range(4):
                    ov = an[j][m] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_st")
        ir.emit(f"{tag}_st:")
        slb = ir.sel(is_ks0, str(db), str(2 * stride_buf), "i32")
        for j in range(4):
            cj = c0 if j == 0 else ir.iadd(c0, str(j))
            _st_s4(ir, ir.iadd(slb, ir.iadd(ir.ishl(cj, "4"), m0)), *an[j])
        ir.syncthreads()
        p0a = _ld_s4(ir, rm_off0 if db == 0 else ir.iadd(rm_off0, str(db)))
        p1a = _ld_s4(ir, ir.iadd(rm_off0, str(2 * stride_buf)))
        p0b = _ld_s4(ir, rm_off1 if db == 0 else ir.iadd(rm_off1, str(db)))
        p1b = _ld_s4(ir, ir.iadd(rm_off1, str(2 * stride_buf)))
        res = []
        for m in range(4):
            sm = ir.fadd(p0a[m], p1a[m]); res.append(sm if init8[m] == zero else ir.fadd(init8[m], sm))
        for m in range(4):
            sm = ir.fadd(p0b[m], p1b[m]); res.append(sm if init8[4 + m] == zero else ir.fadd(init8[4 + m], sm))
        return res

    z0 = mm("l0", "%w0", 72, 0, 1, p8("%b0"))
    h0, ds0 = [], []
    for v in z0:
        s, ds = _silu_dsilu(ir, v); h0.append(s); ds0.append(ds)
    st8(1, h0, sync=False); st8(3, ds0, sync=True)

    z1 = mm("l1", "%w1", 96, 1, 0, p8("%b1"))
    h0_r = ld8(1)
    h1, ds1 = [], []
    for i, v in enumerate(z1):
        s, ds = _silu_dsilu(ir, v); h1.append(ir.fadd(h0_r[i], s)); ds1.append(ds)
    st8(0, h1, sync=False); st8(4, ds1, sync=True)

    z2 = mm("l2", "%w2", 96, 0, 1, p8("%b2"))
    w3_v = p8("%w3")
    dz2 = [ir.fmul(w3_v[i], _silu_dsilu(ir, z2[i])[1]) for i in range(8)]
    st8(1, dz2, sync=True)

    dh1 = mm("b2", "%w2T", 96, 1, 0, p8("%w3"))
    ds1_r = ld8(4)
    dz1 = [ir.fmul(dh1[i], ds1_r[i]) for i in range(8)]
    st8(4, dh1, sync=False); st8(0, dz1, sync=True)

    dh0 = mm("b1", "%w1T", 96, 0, 1, ld8(4))
    ds0_r = ld8(3)
    dz0 = [ir.fmul(dh0[i], ds0_r[i]) for i in range(8)]
    st8(1, dz0, sync=True)

    dd = mm("b0", "%w0T", 96, 1, 0, [zero] * 8)
    ir.emit(f"  br i1 {ir.icmp('ult', ch_r, '70')}, label %st_dd, label %done")
    ir.emit("st_dd:")
    a_base = ir.iadd(base_n, m_r0)
    rg = ir.iadd(ir.imul(ch_r64, n64, "i64"), ir.sext64(a_base), "i64")
    ir.emit(f"  br i1 {ir.icmp('slt', ir.iadd(a_base, '7'), '%N')}, label %st_fast, label %st_tail")
    ir.emit("st_fast:")
    ir.st_g4("%d_desc", rg, *dd[:4])
    ir.st_g4("%d_desc", ir.iadd(rg, "4", "i64"), *dd[4:])
    ir.emit("  br label %done")
    ir.emit("st_tail:")
    for m in range(8):
        ltm = f"sm_{m}"; lem = f"sme_{m}"
        ir.emit(f"  br i1 {ir.icmp('slt', ir.iadd(a_base, str(m)), '%N')}, label %{ltm}, label %{lem}")
        ir.emit(f"{ltm}:")
        ir.st_g("%d_desc", rg if m == 0 else ir.iadd(rg, str(m), "i64"), dd[m])
        ir.emit(f"  br label %{lem}")
        ir.emit(f"{lem}:")
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_fit_ks1_sram_ir(
    fn_name: str, M: int = 32, TM: int = 8, TN: int = 4, unroll: int = 4, mg_inner: bool = False,
    pipe: int = 0
) -> Tuple[str, int, int]:
    """ZERO-Split-K, 6-Barrier-Total Low-Register SRAM Fitting MLP (`compute_e=False`, 100% IEEE FP32)!
    - Moves `ds0, ds1, h0, dh1` into SRAM (ZERO register spill!)
    - Eliminates ALL split-K reduction barriers & partial-sum SRAM traffic (ONLY 6 `syncthreads()` total vs 12!)
    - `M=16, TM=4, TN=4` -> 96 thr, 24 KB SMEM (high occupancy)
    - `M=32, TM=8, TN=4` -> 96 thr, 48 KB SMEM (2x less L2 W traffic, 32 FMAs / 12 loads)
    - `M=32, TM=4, TN=8` -> 96 thr, 48 KB SMEM (2x less L2 W traffic, 32 FMAs / 12 loads)
    - `M=64, TM=8, TN=8` -> 96 thr, 96 KB SMEM (4x less L2 W traffic, 64 FMAs / 16 loads = 4.0 FMAs/float!)
    Args (17): identical signature to `fit_ks2_m16_u6_sram_noe`.
    """
    assert M in (16, 32, 64) and TM in (4, 8) and TN in (4, 8)
    assert 72 % unroll == 0 and 96 % unroll == 0
    n_mg = M // TM
    n_cg = 96 // TN
    n_threads = n_mg * n_cg  # 96 for all 4 configs!
    assert n_threads % 32 == 0
    sh_m = {16: "4", 32: "5", 64: "6"}[M]
    stride_buf = 96 * M
    # SRAM: bufA(0), bufB(1), ds0(2), ds1/dh1(3)
    smem_bytes = 4 * stride_buf * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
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
    tid = ir.tid_x(); bid = ir.ctaid_x()
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); zero = f32_lit(0.0)

    if mg_inner:
        sh_mg = {2: "1", 4: "2", 8: "3", 16: "4"}[n_mg]
        mg = ir.iand(tid, str(n_mg - 1))
        cg = ir.ilshr(tid, sh_mg)
    else:
        mg = ir.tmp("mg"); cg = ir.tmp("cg")
        ir.emit(f"  {mg} = udiv i32 {tid}, {n_cg}")
        ir.emit(f"  {cg} = urem i32 {tid}, {n_cg}")
    c0 = ir.imul(cg, str(TN)); c0_64 = ir.zext64(c0)
    m0 = ir.imul(mg, str(TM))

    # Cooperative coalesced load of desc[0..69, base_n..base_n+M-1] -> buf A (zero rows 70..71)
    tot_d = 72 * M
    assert tot_d % n_threads == 0
    for it in range(tot_d // n_threads):
        lin = tid if it == 0 else ir.iadd(tid, str(it * n_threads))
        rr = ir.ilshr(lin, sh_m); mm = ir.iand(lin, str(M - 1)); am = ir.iadd(base_n, mm)
        lt = f"lt_{it}"; lf = f"lf_{it}"; le = f"le_{it}"
        ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', rr, '70'), ir.icmp('slt', am, '%N'), 'i1')}, label %{lt}, label %{lf}")
        ir.emit(f"{lt}:")
        dv = ir.ld_g("%desc", ir.iadd(ir.imul(ir.zext64(rr), n64, "i64"), ir.sext64(am), "i64"))
        ir.emit(f"  br label %{le}")
        ir.emit(f"{lf}:")
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
        v = ir.tmp("dv")
        ir.emit(f"  {v} = phi float [ {dv}, %{lt} ], [ {zero}, %{lf} ]")
        ir.st_s(lin, v)
    ir.syncthreads()

    def ld_vec_c(ptr: str) -> List[str]:
        out = list(ir.ld_g4(ptr, c0_64))
        if TN == 8:
            out.extend(ir.ld_g4(ptr, ir.iadd(c0_64, "4", "i64")))
        return out

    def st_tile(buf: int, vals_2d: List[List[str]], sync: bool = True):
        bb = buf * stride_buf
        for j in range(TN):
            cj = c0 if j == 0 else ir.iadd(c0, str(j))
            off = ir.iadd(ir.ishl(cj, sh_m), m0)
            if bb != 0:
                off = ir.iadd(off, str(bb))
            for t0 in range(0, TM, 4):
                o = off if t0 == 0 else ir.iadd(off, str(t0))
                _st_s4(ir, o, vals_2d[t0][j], vals_2d[t0 + 1][j], vals_2d[t0 + 2][j], vals_2d[t0 + 3][j])
        if sync:
            ir.syncthreads()

    def ld_tile(buf: int) -> List[List[str]]:
        bb = buf * stride_buf
        out = [[None] * TN for _ in range(TM)]
        for j in range(TN):
            cj = c0 if j == 0 else ir.iadd(c0, str(j))
            off = ir.iadd(ir.ishl(cj, sh_m), m0)
            if bb != 0:
                off = ir.iadd(off, str(bb))
            for t0 in range(0, TM, 4):
                o = off if t0 == 0 else ir.iadd(off, str(t0))
                v0, v1, v2, v3 = _ld_s4(ir, o)
                out[t0][j], out[t0 + 1][j], out[t0 + 2][j], out[t0 + 3][j] = v0, v1, v2, v3
        return out

    def mm(tag: str, w_arg: str, K: int, src_buf: int, init_2d: List[List[str]]) -> List[List[str]]:
        sb = src_buf * stride_buf
        ir.emit(f"  br label %{tag}_pre"); ir.emit(f"{tag}_pre:"); ir.emit(f"  br label %{tag}_lp")
        ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ 0, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{m}_{j}" for j in range(TN)] for m in range(TM)]
        an = [[f"%{tag}_n_{m}_{j}" for j in range(TN)] for m in range(TM)]
        for m in range(TM):
            for j in range(TN):
                ir.emit(f"  {ap[m][j]} = phi float [ {init_2d[m][j]}, %{tag}_pre ], [ {an[m][j]}, %{tag}_lp ]")
        cur = [list(r) for r in ap]
        if pipe > 0 and pipe < unroll:
            def _ld_w(ku_s):
                w_row = ir.iadd(ir.imul(ir.zext64(ku_s), "96", "i64"), c0_64, "i64")
                wu = list(ir.ld_g4(w_arg, w_row))
                if TN == 8:
                    wu.extend(ir.ld_g4(w_arg, ir.iadd(w_row, "4", "i64")))
                return wu
            kus = [kp if u == 0 else ir.iadd(kp, str(u)) for u in range(unroll)]
            wbuf = [_ld_w(kus[u]) for u in range(pipe)]
            for u in range(unroll):
                if u + pipe < unroll:
                    wbuf.append(_ld_w(kus[u + pipe]))
                x_off = ir.iadd(ir.ishl(kus[u], sh_m), m0)
                if sb != 0:
                    x_off = ir.iadd(x_off, str(sb))
                xu = []
                for t0 in range(0, TM, 4):
                    xu.extend(_ld_s4(ir, x_off if t0 == 0 else ir.iadd(x_off, str(t0))))
                wu = wbuf[u]
                nxt = [[None] * TN for _ in range(TM)]
                for m in range(TM):
                    for j in range(TN):
                        ov = an[m][j] if u == unroll - 1 else ir.tmp("am")
                        ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xu[m]}, float {cur[m][j]})")
                        nxt[m][j] = ov
                cur = nxt
        else:
            kus, wvs = [], []
            for u in range(unroll):
                ku = kp if u == 0 else ir.iadd(kp, str(u)); kus.append(ku)
                w_row = ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64")
                wu = list(ir.ld_g4(w_arg, w_row))
                if TN == 8:
                    wu.extend(ir.ld_g4(w_arg, ir.iadd(w_row, "4", "i64")))
                wvs.append(wu)
            for u in range(unroll):
                x_off = ir.iadd(ir.ishl(kus[u], sh_m), m0)
                if sb != 0:
                    x_off = ir.iadd(x_off, str(sb))
                xu = []
                for t0 in range(0, TM, 4):
                    xu.extend(_ld_s4(ir, x_off if t0 == 0 else ir.iadd(x_off, str(t0))))
                wu = wvs[u]
                nxt = [[None] * TN for _ in range(TM)]
                for m in range(TM):
                    for j in range(TN):
                        ov = an[m][j] if u == unroll - 1 else ir.tmp("am")
                        ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xu[m]}, float {cur[m][j]})")
                        nxt[m][j] = ov
                cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, str(K))}, label %{tag}_lp, label %{tag}_done")
        ir.emit(f"{tag}_done:")
        return an

    def st_col(buf: int, j: int, vals_m: List[str]):
        bb = buf * stride_buf
        cj = c0 if j == 0 else ir.iadd(c0, str(j))
        off = ir.iadd(ir.ishl(cj, sh_m), m0)
        if bb != 0:
            off = ir.iadd(off, str(bb))
        for t0 in range(0, TM, 4):
            o = off if t0 == 0 else ir.iadd(off, str(t0))
            _st_s4(ir, o, vals_m[t0], vals_m[t0 + 1], vals_m[t0 + 2], vals_m[t0 + 3])

    def ld_col(buf: int, j: int) -> List[str]:
        bb = buf * stride_buf
        cj = c0 if j == 0 else ir.iadd(c0, str(j))
        off = ir.iadd(ir.ishl(cj, sh_m), m0)
        if bb != 0:
            off = ir.iadd(off, str(bb))
        out = []
        for t0 in range(0, TM, 4):
            out.extend(_ld_s4(ir, off if t0 == 0 else ir.iadd(off, str(t0))))
        return out

    z0 = mm("l0", "%w0", 72, 0, [[zero] * TN for _ in range(TM)])
    b0v = ld_vec_c("%b0")
    for j in range(TN):
        hj, dsj = [], []
        for m in range(TM):
            s, ds = _silu_dsilu(ir, ir.fadd(z0[m][j], b0v[j]))
            hj.append(s); dsj.append(ds)
        st_col(1, j, hj); st_col(2, j, dsj)
    ir.syncthreads()

    z1 = mm("l1", "%w1", 96, 1, [[zero] * TN for _ in range(TM)])
    b1v = ld_vec_c("%b1")
    for j in range(TN):
        h0j = ld_col(1, j); hj, dsj = [], []
        for m in range(TM):
            s, ds = _silu_dsilu(ir, ir.fadd(z1[m][j], b1v[j]))
            hj.append(ir.fadd(h0j[m], s)); dsj.append(ds)
        st_col(0, j, hj); st_col(3, j, dsj)
    ir.syncthreads()

    z2 = mm("l2", "%w2", 96, 0, [[zero] * TN for _ in range(TM)])
    b2v = ld_vec_c("%b2"); w3v = ld_vec_c("%w3")
    for j in range(TN):
        dz2j = [ir.fmul(w3v[j], _silu_dsilu(ir, ir.fadd(z2[m][j], b2v[j]))[1]) for m in range(TM)]
        st_col(1, j, dz2j)
    ir.syncthreads()

    dh1 = mm("b2", "%w2T", 96, 1, [[zero] * TN for _ in range(TM)])
    w3v2 = ld_vec_c("%w3")
    for j in range(TN):
        ds1j = ld_col(3, j)
        dh1j = [ir.fadd(dh1[m][j], w3v2[j]) for m in range(TM)]
        st_col(3, j, dh1j)
        st_col(0, j, [ir.fmul(dh1j[m], ds1j[m]) for m in range(TM)])
    ir.syncthreads()

    dh0 = mm("b1", "%w1T", 96, 0, [[zero] * TN for _ in range(TM)])
    for j in range(TN):
        dh1j = ld_col(3, j); ds0j = ld_col(2, j)
        st_col(1, j, [ir.fmul(ir.fadd(dh0[m][j], dh1j[m]), ds0j[m]) for m in range(TM)])
    ir.syncthreads()

    dd = mm("b0", "%w0T", 96, 1, [[zero] * TN for _ in range(TM)])
    a_base = ir.iadd(base_n, m0)
    full_ok = ir.icmp("slt", ir.iadd(a_base, str(TM - 1)), "%N")
    for j in range(TN):
        cj = c0 if j == 0 else ir.iadd(c0, str(j))
        ir.emit(f"  br i1 {ir.icmp('ult', cj, '70')}, label %stc_{j}, label %stce_{j}")
        ir.emit(f"stc_{j}:")
        rg = ir.iadd(ir.imul(ir.zext64(cj), n64, "i64"), ir.sext64(a_base), "i64")
        ir.emit(f"  br i1 {full_ok}, label %stf_{j}, label %stt_{j}")
        ir.emit(f"stf_{j}:")
        for t0 in range(0, TM, 4):
            o = rg if t0 == 0 else ir.iadd(rg, str(t0), "i64")
            ir.st_g4("%d_desc", o, dd[t0][j], dd[t0 + 1][j], dd[t0 + 2][j], dd[t0 + 3][j])
        ir.emit(f"  br label %stce_{j}")
        ir.emit(f"stt_{j}:")
        for m in range(TM):
            ir.emit(f"  br i1 {ir.icmp('slt', ir.iadd(a_base, str(m)), '%N')}, label %sm_{j}_{m}, label %sme_{j}_{m}")
            ir.emit(f"sm_{j}_{m}:")
            ir.st_g("%d_desc", rg if m == 0 else ir.iadd(rg, str(m), "i64"), dd[m][j])
            ir.emit(f"  br label %sme_{j}_{m}")
            ir.emit(f"sme_{j}_{m}:")
        ir.emit(f"  br label %stce_{j}")
        ir.emit(f"stce_{j}:")

    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_fit_ks_shfl_sram_ir(
    fn_name: str, M: int = 16, K_SPLIT: int = 2, unroll: int = 6, mg_inner: bool = False,
    pipe: int = 0
) -> Tuple[str, int, int]:
    """LOW-REGISTER 6-Barrier Warp-Shuffle Reduce-Scatter Fitting MLP (`compute_e=False`, 100% IEEE FP32)!
    Combines BOTH proven S5000 wins:
      - 6-barrier zero-`red`-buf warp-shuffle (`fit_ks_shfl`)
      - Low-register SRAM storage for `ds0, ds1, h0, dh1` + streamed 1-channel activation (`<= 64` regs!)
      - Supports M in (8, 16, 32), KS in (2, 4), mg_inner=True, and software-pipelined `pipe`!
    Args (17): identical signature to `fit_ks2_m16_u6_sram_noe`.
    """
    assert M in (8, 16, 32) and K_SPLIT in (2, 4, 8)
    assert 72 % (K_SPLIT * unroll) == 0 and 96 % (K_SPLIT * unroll) == 0
    n_mg = M // 4
    n_pairs = n_mg * 24
    n_threads = n_pairs * K_SPLIT  # 192, 384, or 768
    sh_m = {8: "3", 16: "4", 32: "5"}[M]
    sh_ks = {2: "1", 4: "2", 8: "3"}[K_SPLIT]
    stride_buf = 96 * M
    # SRAM: bufA(0), bufB(1), ds0(2), ds1/dh1(3)
    smem_bytes = 4 * stride_buf * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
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
    tid = ir.tid_x(); bid = ir.ctaid_x()
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); zero = f32_lit(0.0)

    if mg_inner:
        sh_mg = {2: "1", 4: "2", 8: "3"}[n_mg]
        mg = ir.iand(tid, str(n_mg - 1))
        ks = ir.iand(ir.ilshr(tid, sh_mg), str(K_SPLIT - 1))
        cg = ir.ilshr(tid, str(int(sh_mg) + int(sh_ks)))
        xor0 = str(n_mg)
        xor1 = str(2 * n_mg)
        xor2 = str(4 * n_mg)
    else:
        ks = ir.iand(tid, str(K_SPLIT - 1))
        pair_id = ir.ilshr(tid, sh_ks)
        mg = ir.tmp("mg"); cg = ir.tmp("cg")
        ir.emit(f"  {mg} = udiv i32 {pair_id}, 24")
        ir.emit(f"  {cg} = urem i32 {pair_id}, 24")
        xor0 = "1"
        xor1 = "2"
        xor2 = "4"
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0)
    m0 = ir.ishl(mg, "2")

    tot_d = 72 * M
    n_it_d = (tot_d + n_threads - 1) // n_threads
    for it in range(n_it_d):
        lin = tid if it == 0 else ir.iadd(tid, str(it * n_threads))
        in_d = ir.icmp("ult", lin, str(tot_d)) if (it + 1) * n_threads > tot_d else None
        rr = ir.ilshr(lin, sh_m); mm = ir.iand(lin, str(M - 1)); am = ir.iadd(base_n, mm)
        lt = f"lt_{it}"; lf = f"lf_{it}"; le = f"le_{it}"
        cond_d = ir.iand(ir.icmp("ult", rr, "70"), ir.icmp("slt", am, "%N"), "i1")
        if in_d is not None:
            cond_d = ir.iand(in_d, cond_d, "i1")
        ir.emit(f"  br i1 {cond_d}, label %{lt}, label %{lf}")
        ir.emit(f"{lt}:")
        dv = ir.ld_g("%desc", ir.iadd(ir.imul(ir.zext64(rr), n64, "i64"), ir.sext64(am), "i64"))
        ir.emit(f"  br label %{le}")
        ir.emit(f"{lf}:")
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
        v = ir.tmp("dv"); ir.emit(f"  {v} = phi float [ {dv}, %{lt} ], [ {zero}, %{lf} ]")
        if in_d is not None:
            ls = f"lds_{it}"; lse = f"ldse_{it}"
            ir.emit(f"  br i1 {in_d}, label %{ls}, label %{lse}")
            ir.emit(f"{ls}:")
            ir.st_s(lin, v)
            ir.emit(f"  br label %{lse}")
            ir.emit(f"{lse}:")
        else:
            ir.st_s(lin, v)
    ir.syncthreads()

    if K_SPLIT == 2:
        my_c0 = ir.iadd(c0, ir.ishl(ks, "1"))
        my_cs = [my_c0, ir.iadd(my_c0, "1")]
    elif K_SPLIT == 4:
        my_cs = [ir.iadd(c0, ks)]
    else:
        my_cs = [ir.iadd(c0, ir.ilshr(ks, "1"))]

    def ld_p(ptr: str) -> List[str]:
        out = []
        for c in my_cs:
            pv = ir.ld_g(ptr, ir.zext64(c))
            out.extend([pv, pv, pv, pv])
        return out

    def st_my(buf: int, vals: List[str], sync: bool = True):
        bb = buf * stride_buf
        for ci, c in enumerate(my_cs):
            off = ir.iadd(ir.ishl(c, sh_m), m0)
            if bb != 0:
                off = ir.iadd(off, str(bb))
            _st_s4(ir, off, vals[ci * 4], vals[ci * 4 + 1], vals[ci * 4 + 2], vals[ci * 4 + 3])
        if sync:
            ir.syncthreads()

    def ld_my(buf: int) -> List[str]:
        bb = buf * stride_buf
        out = []
        for c in my_cs:
            off = ir.iadd(ir.ishl(c, sh_m), m0)
            if bb != 0:
                off = ir.iadd(off, str(bb))
            out.extend(_ld_s4(ir, off))
        return out

    bit0 = ir.icmp("ne", ir.iand(ks, "1"), "0")
    bit1 = ir.icmp("ne", ir.iand(ks, "2"), "0") if K_SPLIT >= 4 else None
    bit2 = ir.icmp("ne", ir.iand(ks, "4"), "0") if K_SPLIT == 8 else None
    is_owner = ir.icmp("eq", ir.iand(ks, "1"), "0") if K_SPLIT == 8 else None

    def mm(tag: str, w_arg: str, K: int, src_buf: int, init_flat: List[str]) -> List[str]:
        sb = src_buf * stride_buf
        chunk = K // K_SPLIT
        k_start = ir.imul(ks, str(chunk)); k_end = ir.iadd(k_start, str(chunk))
        ir.emit(f"  br label %{tag}_pre"); ir.emit(f"{tag}_pre:"); ir.emit(f"  br label %{tag}_lp"); ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ {k_start}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(4)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(4)] for j in range(4)]
        for j in range(4):
            for m in range(4):
                ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        cur = [list(r) for r in ap]
        if pipe > 0 and pipe < unroll:
            kus = [kp if u == 0 else ir.iadd(kp, str(u)) for u in range(unroll)]
            wbuf = [ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(kus[u]), "96", "i64"), c0_64, "i64")) for u in range(pipe)]
            for u in range(unroll):
                if u + pipe < unroll:
                    wbuf.append(ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(kus[u + pipe]), "96", "i64"), c0_64, "i64")))
                x_off = ir.iadd(ir.ishl(kus[u], sh_m), m0)
                if sb != 0:
                    x_off = ir.iadd(x_off, str(sb))
                xm = _ld_s4(ir, x_off); wu = wbuf[u]
                nxt = [[None] * 4 for _ in range(4)]
                for j in range(4):
                    for m in range(4):
                        ov = an[j][m] if u == unroll - 1 else ir.tmp("am")
                        ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                        nxt[j][m] = ov
                cur = nxt
        else:
            kus, wvs = [], []
            for u in range(unroll):
                ku = kp if u == 0 else ir.iadd(kp, str(u)); kus.append(ku)
                wvs.append(ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(ku), "96", "i64"), c0_64, "i64")))
            for u in range(unroll):
                x_off = ir.iadd(ir.ishl(kus[u], sh_m), m0)
                if sb != 0:
                    x_off = ir.iadd(x_off, str(sb))
                xm = _ld_s4(ir, x_off); wu = wvs[u]
                nxt = [[None] * 4 for _ in range(4)]
                for j in range(4):
                    for m in range(4):
                        ov = an[j][m] if u == unroll - 1 else ir.tmp("am")
                        ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                        nxt[j][m] = ov
                cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_rs")
        ir.emit(f"{tag}_rs:")
        if K_SPLIT == 2:
            out = []
            for m in range(4):
                s0 = ir.sel(bit0, an[0][m], an[2][m]); s1 = ir.sel(bit0, an[1][m], an[3][m])
                k0 = ir.sel(bit0, an[2][m], an[0][m]); k1 = ir.sel(bit0, an[3][m], an[1][m])
                out.append((ir.fadd(k0, ir.shfl_xor_f32(s0, xor0)), ir.fadd(k1, ir.shfl_xor_f32(s1, xor0))))
            flat = [out[m][0] for m in range(4)] + [out[m][1] for m in range(4)]
        elif K_SPLIT == 4:
            flat = []
            for m in range(4):
                s0 = ir.sel(bit1, an[0][m], an[2][m]); s1 = ir.sel(bit1, an[1][m], an[3][m])
                k0 = ir.sel(bit1, an[2][m], an[0][m]); k1 = ir.sel(bit1, an[3][m], an[1][m])
                t0 = ir.fadd(k0, ir.shfl_xor_f32(s0, xor1)); t1 = ir.fadd(k1, ir.shfl_xor_f32(s1, xor1))
                sf = ir.sel(bit0, t0, t1); kf = ir.sel(bit0, t1, t0)
                flat.append(ir.fadd(kf, ir.shfl_xor_f32(sf, xor0)))
        else:
            flat = []
            for m in range(4):
                s0 = ir.sel(bit2, an[0][m], an[2][m]); s1 = ir.sel(bit2, an[1][m], an[3][m])
                k0 = ir.sel(bit2, an[2][m], an[0][m]); k1 = ir.sel(bit2, an[3][m], an[1][m])
                t0 = ir.fadd(k0, ir.shfl_xor_f32(s0, xor2)); t1 = ir.fadd(k1, ir.shfl_xor_f32(s1, xor2))
                sf = ir.sel(bit1, t0, t1); kf = ir.sel(bit1, t1, t0)
                u0 = ir.fadd(kf, ir.shfl_xor_f32(sf, xor1))
                flat.append(ir.fadd(u0, ir.shfl_xor_f32(u0, xor0)))
        return [flat[i] if init_flat[i] == zero else ir.fadd(init_flat[i], flat[i]) for i in range(len(flat))]

    def st_my1(buf: int, ci: int, vals4: List[str]):
        bb = buf * stride_buf
        off = ir.iadd(ir.ishl(my_cs[ci], sh_m), m0)
        if bb != 0:
            off = ir.iadd(off, str(bb))
        if is_owner is not None:
            lt = ir.lbl("so"); le = ir.lbl("soe")
            ir.emit(f"  br i1 {is_owner}, label %{lt}, label %{le}")
            ir.emit(f"{lt}:")
            _st_s4(ir, off, vals4[0], vals4[1], vals4[2], vals4[3])
            ir.emit(f"  br label %{le}")
            ir.emit(f"{le}:")
        else:
            _st_s4(ir, off, vals4[0], vals4[1], vals4[2], vals4[3])

    def ld_my1(buf: int, ci: int) -> List[str]:
        bb = buf * stride_buf
        off = ir.iadd(ir.ishl(my_cs[ci], sh_m), m0)
        if bb != 0:
            off = ir.iadd(off, str(bb))
        return list(_ld_s4(ir, off))

    n_el = len(my_cs) * 4
    z0 = mm("l0", "%w0", 72, 0, ld_p("%b0"))
    for ci in range(len(my_cs)):
        hc, dsc = [], []
        for m in range(4):
            s, ds = _silu_dsilu(ir, z0[ci * 4 + m]); hc.append(s); dsc.append(ds)
        st_my1(1, ci, hc); st_my1(2, ci, dsc)
    ir.syncthreads()

    z1 = mm("l1", "%w1", 96, 1, ld_p("%b1"))
    for ci in range(len(my_cs)):
        h0c = ld_my1(1, ci); hc, dsc = [], []
        for m in range(4):
            s, ds = _silu_dsilu(ir, z1[ci * 4 + m]); hc.append(ir.fadd(h0c[m], s)); dsc.append(ds)
        st_my1(0, ci, hc); st_my1(3, ci, dsc)
    ir.syncthreads()

    z2 = mm("l2", "%w2", 96, 0, ld_p("%b2"))
    for ci, c in enumerate(my_cs):
        w3c = ir.ld_g("%w3", ir.zext64(c))
        st_my1(1, ci, [ir.fmul(w3c, _silu_dsilu(ir, z2[ci * 4 + m])[1]) for m in range(4)])
    ir.syncthreads()

    dh1 = mm("b2", "%w2T", 96, 1, ld_p("%w3"))
    for ci in range(len(my_cs)):
        ds1c = ld_my1(3, ci)
        dh1c = dh1[ci * 4 : ci * 4 + 4]
        st_my1(3, ci, dh1c)
        st_my1(0, ci, [ir.fmul(dh1c[m], ds1c[m]) for m in range(4)])
    ir.syncthreads()

    dh0 = mm("b1", "%w1T", 96, 0, ld_my(3))
    for ci in range(len(my_cs)):
        ds0c = ld_my1(2, ci)
        st_my1(1, ci, [ir.fmul(dh0[ci * 4 + m], ds0c[m]) for m in range(4)])
    ir.syncthreads()

    dd = mm("b0", "%w0T", 96, 1, [zero] * n_el)
    a_base = ir.iadd(base_n, m0)
    full4 = ir.icmp("slt", ir.iadd(a_base, "3"), "%N")
    for ci, c in enumerate(my_cs):
        cond_c = ir.icmp("ult", c, "70")
        if is_owner is not None:
            cond_c = ir.iand(is_owner, cond_c, "i1")
        ir.emit(f"  br i1 {cond_c}, label %stc_{ci}, label %stce_{ci}")
        ir.emit(f"stc_{ci}:")
        rg = ir.iadd(ir.imul(ir.zext64(c), n64, "i64"), ir.sext64(a_base), "i64")
        ir.emit(f"  br i1 {full4}, label %st4_{ci}, label %st4f_{ci}")
        ir.emit(f"st4_{ci}:")
        ir.st_g4("%d_desc", rg, dd[ci * 4], dd[ci * 4 + 1], dd[ci * 4 + 2], dd[ci * 4 + 3])
        ir.emit(f"  br label %stce_{ci}")
        ir.emit(f"st4f_{ci}:")
        for m in range(4):
            ir.emit(f"  br i1 {ir.icmp('slt', ir.iadd(a_base, str(m)), '%N')}, label %sm_{ci}_{m}, label %sme_{ci}_{m}")
            ir.emit(f"sm_{ci}_{m}:")
            ir.st_g("%d_desc", rg if m == 0 else ir.iadd(rg, str(m), "i64"), dd[ci * 4 + m])
            ir.emit(f"  br label %sme_{ci}_{m}")
            ir.emit(f"sme_{ci}_{m}:")
        ir.emit(f"  br label %stce_{ci}")
        ir.emit(f"stce_{ci}:")
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes


def emit_fit_high_ai_ir(
    fn_name: str, M: int = 32, TM: int = 8, K_SPLIT: int = 1, unroll: int = 4, pipe: int = 2
) -> Tuple[str, int, int]:
    """High-Arithmetic-Intensity Pure IEEE FP32 Fitting MLP (`TM x 4` tile, `mg`-inner ZERO `udiv/urem`, `pipe`-deep W prefetch)!
    - `M=32, TM=8, K_SPLIT=1`: 96 thr (3 warps), 48 KB SMEM, ZERO `shfl_xor`, 32 FMAs per `ld_g4(W)`, <=64 regs!
    - `M=32, TM=8, K_SPLIT=2`: 192 thr (6 warps), 48 KB SMEM, 16 `shfl_xor`/layer, 32 FMAs per `ld_g4(W)`!
    - `M=16, TM=4, K_SPLIT=1`: 96 thr (3 warps), 24 KB SMEM, ZERO `shfl_xor`, 16 FMAs per `ld_g4(W)`, ~38 regs!
    - `M=16, TM=4, K_SPLIT=2`: 192 thr (6 warps), 24 KB SMEM, 8 `shfl_xor`/layer, ~42 regs!
    Args (17): identical signature to `fit_ks4_mg_m16_u3_sram` (`compute_e=False`).
    """
    assert M in (16, 32, 64) and TM in (4, 8) and M % TM == 0 and K_SPLIT in (1, 2)
    assert 72 % (K_SPLIT * unroll) == 0 and 96 % (K_SPLIT * unroll) == 0
    n_mg = M // TM
    assert n_mg in (2, 4, 8)
    n_threads = n_mg * 24 * K_SPLIT
    sh_m = {16: "4", 32: "5", 64: "6"}[M]
    sh_mg = {2: "1", 4: "2", 8: "3"}[n_mg]
    sh_tm = {4: "2", 8: "3"}[TM]
    n_m4 = TM // 4  # 1 for TM=4, 2 for TM=8
    stride_buf = 96 * M
    smem_bytes = 4 * stride_buf * 4

    ir = MtgpuIR(fn_name); ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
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
    tid = ir.tid_x(); bid = ir.ctaid_x()
    base_n = ir.ishl(bid, sh_m); n64 = ir.sext64("%N"); zero = f32_lit(0.0)

    # 100% bitshift mapping: mg inner (L1 broadcast W + SMEM multicast X, ZERO udiv/urem!)
    mg = ir.iand(tid, str(n_mg - 1))
    if K_SPLIT == 1:
        ks = "0"
        cg = ir.ilshr(tid, sh_mg)
    else:
        ks = ir.iand(ir.ilshr(tid, sh_mg), "1")
        cg = ir.ilshr(tid, str(int(sh_mg) + 1))
    c0 = ir.ishl(cg, "2"); c0_64 = ir.zext64(c0)
    m0 = ir.ishl(mg, sh_tm)

    # All-thread coalesced cooperative load of desc[0..71, base_n..base_n+M-1] -> buf0
    tot_d = 72 * M
    n_it_d = (tot_d + n_threads - 1) // n_threads
    for it in range(n_it_d):
        lin = tid if it == 0 else ir.iadd(tid, str(it * n_threads))
        in_d = ir.icmp("ult", lin, str(tot_d)) if (it + 1) * n_threads > tot_d else None
        rr = ir.ilshr(lin, sh_m); mm = ir.iand(lin, str(M - 1)); am = ir.iadd(base_n, mm)
        lt = f"lt_{it}"; lf = f"lf_{it}"; le = f"le_{it}"
        cond_d = ir.iand(ir.icmp("ult", rr, "70"), ir.icmp("slt", am, "%N"), "i1")
        if in_d is not None:
            cond_d = ir.iand(in_d, cond_d, "i1")
        ir.emit(f"  br i1 {cond_d}, label %{lt}, label %{lf}")
        ir.emit(f"{lt}:")
        dv = ir.ld_g("%desc", ir.iadd(ir.imul(ir.zext64(rr), n64, "i64"), ir.sext64(am), "i64"))
        ir.emit(f"  br label %{le}")
        ir.emit(f"{lf}:")
        ir.emit(f"  br label %{le}")
        ir.emit(f"{le}:")
        v = ir.tmp("dv"); ir.emit(f"  {v} = phi float [ {dv}, %{lt} ], [ {zero}, %{lf} ]")
        if in_d is not None:
            ls = f"lds_{it}"; lse = f"ldse_{it}"
            ir.emit(f"  br i1 {in_d}, label %{ls}, label %{lse}")
            ir.emit(f"{ls}:")
            ir.st_s(lin, v)
            ir.emit(f"  br label %{lse}")
            ir.emit(f"{lse}:")
        else:
            ir.st_s(lin, v)
    ir.syncthreads()

    if K_SPLIT == 1:
        my_cs = [c0 if j == 0 else ir.iadd(c0, str(j)) for j in range(4)]
    else:
        my_c0 = ir.iadd(c0, ir.ishl(ks, "1"))
        my_cs = [my_c0, ir.iadd(my_c0, "1")]
        bit0 = ir.icmp("ne", ks, "0")
        xor0 = str(n_mg)

    n_own = len(my_cs)  # 4 if KS=1 else 2

    def st_my_ch(buf: int, ci: int, vals_tm: List[str]):
        bb = buf * stride_buf
        off0 = ir.iadd(ir.ishl(my_cs[ci], sh_m), m0)
        if bb != 0:
            off0 = ir.iadd(off0, str(bb))
        for p in range(n_m4):
            off = off0 if p == 0 else ir.iadd(off0, str(p * 4))
            _st_s4(ir, off, vals_tm[p * 4], vals_tm[p * 4 + 1], vals_tm[p * 4 + 2], vals_tm[p * 4 + 3])

    def ld_my_ch(buf: int, ci: int) -> List[str]:
        bb = buf * stride_buf
        off0 = ir.iadd(ir.ishl(my_cs[ci], sh_m), m0)
        if bb != 0:
            off0 = ir.iadd(off0, str(bb))
        out = []
        for p in range(n_m4):
            off = off0 if p == 0 else ir.iadd(off0, str(p * 4))
            out.extend(_ld_s4(ir, off))
        return out

    def mm(tag: str, w_arg: str, K: int, src_buf: int) -> List[List[str]]:
        """Returns `out[n_own][TM]` (ZERO init added yet — caller adds bias/res streamed per channel -> lowest regs!)."""
        sb = src_buf * stride_buf
        chunk = K // K_SPLIT
        k_start = "0" if K_SPLIT == 1 else ir.imul(ks, str(chunk))
        k_end = str(K) if K_SPLIT == 1 else ir.iadd(k_start, str(chunk))
        ir.emit(f"  br label %{tag}_pre"); ir.emit(f"{tag}_pre:"); ir.emit(f"  br label %{tag}_lp"); ir.emit(f"{tag}_lp:")
        kp = f"%{tag}_k"; kn = f"%{tag}_kn"
        ir.emit(f"  {kp} = phi i32 [ {k_start}, %{tag}_pre ], [ {kn}, %{tag}_lp ]")
        ap = [[f"%{tag}_p_{j}_{m}" for m in range(TM)] for j in range(4)]
        an = [[f"%{tag}_n_{j}_{m}" for m in range(TM)] for j in range(4)]
        for j in range(4):
            for m in range(TM):
                ir.emit(f"  {ap[j][m]} = phi float [ {zero}, %{tag}_pre ], [ {an[j][m]}, %{tag}_lp ]")
        cur = [list(r) for r in ap]
        kus = [kp if u == 0 else ir.iadd(kp, str(u)) for u in range(unroll)]
        p_depth = min(pipe, unroll) if pipe > 0 else unroll
        wbuf = [ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(kus[u]), "96", "i64"), c0_64, "i64")) for u in range(p_depth)]
        for u in range(unroll):
            if u + p_depth < unroll:
                wbuf.append(ir.ld_g4(w_arg, ir.iadd(ir.imul(ir.zext64(kus[u + p_depth]), "96", "i64"), c0_64, "i64")))
            x_off0 = ir.iadd(ir.ishl(kus[u], sh_m), m0)
            if sb != 0:
                x_off0 = ir.iadd(x_off0, str(sb))
            xm = []
            for p in range(n_m4):
                xm.extend(_ld_s4(ir, x_off0 if p == 0 else ir.iadd(x_off0, str(p * 4))))
            wu = wbuf[u]
            nxt = [[None] * TM for _ in range(4)]
            for j in range(4):
                for m in range(TM):
                    ov = an[j][m] if u == unroll - 1 else ir.tmp("am")
                    ir.emit(f"  {ov} = call float @llvm.fma.f32(float {wu[j]}, float {xm[m]}, float {cur[j][m]})")
                    nxt[j][m] = ov
            cur = nxt
        ir.emit(f"  {kn} = add nuw nsw i32 {kp}, {unroll}")
        ir.emit(f"  br i1 {ir.icmp('ult', kn, k_end)}, label %{tag}_lp, label %{tag}_rs")
        ir.emit(f"{tag}_rs:")
        if K_SPLIT == 1:
            return an
        out0, out1 = [], []
        for m in range(TM):
            s0 = ir.sel(bit0, an[0][m], an[2][m]); s1 = ir.sel(bit0, an[1][m], an[3][m])
            k0 = ir.sel(bit0, an[2][m], an[0][m]); k1 = ir.sel(bit0, an[3][m], an[1][m])
            out0.append(ir.fadd(k0, ir.shfl_xor_f32(s0, xor0)))
            out1.append(ir.fadd(k1, ir.shfl_xor_f32(s1, xor0)))
        return [out0, out1]

    # L0: buf0 -> buf1 (h0) + buf2 (ds0)
    z0 = mm("l0", "%w0", 72, 0)
    for ci in range(n_own):
        bc = ir.ld_g("%b0", ir.zext64(my_cs[ci]))
        hc, dsc = [], []
        for m in range(TM):
            s, ds = _silu_dsilu(ir, ir.fadd(z0[ci][m], bc))
            hc.append(s); dsc.append(ds)
        st_my_ch(1, ci, hc); st_my_ch(2, ci, dsc)
    ir.syncthreads()

    # L1: buf1 -> buf0 (h1 = h0 + s1) + buf3 (ds1)
    z1 = mm("l1", "%w1", 96, 1)
    for ci in range(n_own):
        bc = ir.ld_g("%b1", ir.zext64(my_cs[ci]))
        h0c = ld_my_ch(1, ci)
        hc, dsc = [], []
        for m in range(TM):
            s, ds = _silu_dsilu(ir, ir.fadd(z1[ci][m], bc))
            hc.append(ir.fadd(h0c[m], s)); dsc.append(ds)
        st_my_ch(0, ci, hc); st_my_ch(3, ci, dsc)
    ir.syncthreads()

    # L2: buf0 -> buf1 (dz2 = w3 * ds2)
    z2 = mm("l2", "%w2", 96, 0)
    for ci in range(n_own):
        bc = ir.ld_g("%b2", ir.zext64(my_cs[ci]))
        w3c = ir.ld_g("%w3", ir.zext64(my_cs[ci]))
        st_my_ch(1, ci, [ir.fmul(w3c, _silu_dsilu(ir, ir.fadd(z2[ci][m], bc))[1]) for m in range(TM)])
    ir.syncthreads()

    # B2: buf1 -> buf0 (dz1 = dh1 * ds1) + buf3 (dh1)
    dh1 = mm("b2", "%w2T", 96, 1)
    for ci in range(n_own):
        w3c = ir.ld_g("%w3", ir.zext64(my_cs[ci]))
        ds1c = ld_my_ch(3, ci)
        dh1c = [ir.fadd(w3c, dh1[ci][m]) for m in range(TM)]
        st_my_ch(3, ci, dh1c)
        st_my_ch(0, ci, [ir.fmul(dh1c[m], ds1c[m]) for m in range(TM)])
    ir.syncthreads()

    # B1: buf0 -> buf1 (dz0 = dh0 * ds0)
    dh0 = mm("b1", "%w1T", 96, 0)
    for ci in range(n_own):
        dh1c = ld_my_ch(3, ci)
        ds0c = ld_my_ch(2, ci)
        st_my_ch(1, ci, [ir.fmul(ir.fadd(dh1c[m], dh0[ci][m]), ds0c[m]) for m in range(TM)])
    ir.syncthreads()

    # B0: buf1 -> global d_desc[0..69, base_n+m0..+TM-1]
    dd = mm("b0", "%w0T", 96, 1)
    a_base = ir.iadd(base_n, m0)
    full_tm = ir.icmp("slt", ir.iadd(a_base, str(TM - 1)), "%N")
    for ci in range(n_own):
        c = my_cs[ci]
        ir.emit(f"  br i1 {ir.icmp('ult', c, '70')}, label %stc_{ci}, label %stce_{ci}")
        ir.emit(f"stc_{ci}:")
        rg = ir.iadd(ir.imul(ir.zext64(c), n64, "i64"), ir.sext64(a_base), "i64")
        ir.emit(f"  br i1 {full_tm}, label %st4_{ci}, label %st4f_{ci}")
        ir.emit(f"st4_{ci}:")
        for p in range(n_m4):
            off_g = rg if p == 0 else ir.iadd(rg, str(p * 4), "i64")
            ir.st_g4("%d_desc", off_g, dd[ci][p * 4], dd[ci][p * 4 + 1], dd[ci][p * 4 + 2], dd[ci][p * 4 + 3])
        ir.emit(f"  br label %stce_{ci}")
        ir.emit(f"st4f_{ci}:")
        for m in range(TM):
            ir.emit(f"  br i1 {ir.icmp('slt', ir.iadd(a_base, str(m)), '%N')}, label %sm_{ci}_{m}, label %sme_{ci}_{m}")
            ir.emit(f"sm_{ci}_{m}:")
            ir.st_g("%d_desc", rg if m == 0 else ir.iadd(rg, str(m), "i64"), dd[ci][m])
            ir.emit(f"  br label %sme_{ci}_{m}")
            ir.emit(f"sme_{ci}_{m}:")
        ir.emit(f"  br label %stce_{ci}")
        ir.emit(f"stce_{ci}:")
    ir.end_kernel()
    return ir.finish(), n_threads, smem_bytes
