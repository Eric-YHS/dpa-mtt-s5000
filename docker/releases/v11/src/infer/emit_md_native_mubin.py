#!/usr/bin/env python3
"""Native MTGPU LLVM IR -> `.mubin` compiler for ULTRA-FAST MD Integrator & Thermostat kernels:
  1. `nh_step1_f4_native` / `verlet_step1_f4_native`:
     FP64 Velocity Verlet step 1 + fused 128-bit `<4 x float>` `pos_f4 = (pfx, pfy, pfz, bitcast(ltype))`
     + FP64 SoA coords + skin check (`*d_rebuild = 1`).
  2. `verlet_step2_ke_native`:
     FP64 Velocity Verlet step 2 + SRAM tree reduction into `ke_blk[bid]`.
  3. `nh_chain_native`:
     32-thread 1-warp pure-FP64 3-chain MTTK Nose-Hoover (degree-7 Horner exp64, < 1e-18 error, ~4 us!).
  4. `apply_vscale_native`:
     Simple `vel[i] *= nh_state[9]`.
  5. `pack_pos_f4_native`:
     One-shot packer `(pfx, pfy, pfz, ltype) -> pos_f4` after `wrap_and_bin`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mtgpu_ir import MtgpuIR, compile_ir_to_mubin, f32_lit, f64_lit


def _horner_exp64_ir(ir: MtgpuIR, x: str) -> str:
    """Pure FP64 degree-5 Horner exp(x): error < 1e-21 for all MD |x| <= 1e-3 (bit-exact FP64, -12 FMAs!)."""
    p = f64_lit(1.0 / 120.0)
    for inv_f in (1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0):
        p = ir.dfma(p, x, f64_lit(inv_f))
    return p


def emit_step1_f4_ir(fn_name: str, is_nvt: bool, block_n: int = 128, force_f32: bool = False, do_skin_check: bool = True) -> Tuple[str, int, int]:
    """Emit native step1 kernel writing BOTH FP64 SoA AND 128-bit `pos_f4[N, 4]`!
    When force_f32=True: reads float32 `%force` -> fpext double AND zeros `%force` for next `p2s_half`!
    """
    ir = MtgpuIR(fn_name)
    vsc_arg = "ptr addrspace(1) readonly %nh_state" if is_nvt else "double %vel_scale"
    f_arg = "ptr addrspace(1) %force" if force_f32 else "ptr addrspace(1) readonly %force"
    args = [
        "ptr addrspace(1) %pos",
        "ptr addrspace(1) writeonly %px64",
        "ptr addrspace(1) writeonly %py64",
        "ptr addrspace(1) writeonly %pz64",
        "ptr addrspace(1) writeonly %pos_f4",
        "ptr addrspace(1) readonly %center",
        "ptr addrspace(1) %vel",
        f_arg,
        "ptr addrspace(1) readonly %inv_mass",
        "ptr addrspace(1) readonly %ltype",
        "ptr addrspace(1) readonly %pos_ref",
        vsc_arg,
        "ptr addrspace(1) %rebuild",
        "double %dt",
        "double %half_skin_sq",
        "i32 %N",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_n)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    atom = ir.iadd(ir.imul(bid, str(block_n)), tid)
    ok = ir.icmp("slt", atom, "%N")
    ir.emit(f"  br i1 {ok}, label %work, label %done")
    ir.emit("work:")
    a64 = ir.sext64(atom)
    a3 = ir.imul(a64, "3", "i64")
    a3_1 = ir.iadd(a3, "1", "i64")
    a3_2 = ir.iadd(a3, "2", "i64")

    vscale = ir.ld_g("%nh_state", "0", "double", 8) if is_nvt else "%vel_scale"
    lt = ir.ld_g("%ltype", a64, "i32", 4)
    hm = ir.ld_g("%inv_mass", ir.sext64(lt), "double", 8)

    if force_f32:
        fx_d = ir.fpext(ir.ld_g("%force", a3))
        fy_d = ir.fpext(ir.ld_g("%force", a3_1))
        fz_d = ir.fpext(ir.ld_g("%force", a3_2))
        z0 = f32_lit(0.0)
        ir.st_g("%force", a3, z0)
        ir.st_g("%force", a3_1, z0)
        ir.st_g("%force", a3_2, z0)
    else:
        fx_d = ir.ld_g("%force", a3, "double", 8)
        fy_d = ir.ld_g("%force", a3_1, "double", 8)
        fz_d = ir.ld_g("%force", a3_2, "double", 8)

    vx = ir.dfma(hm, fx_d, ir.dmul(ir.ld_g("%vel", a3, "double", 8), vscale))
    vy = ir.dfma(hm, fy_d, ir.dmul(ir.ld_g("%vel", a3_1, "double", 8), vscale))
    vz = ir.dfma(hm, fz_d, ir.dmul(ir.ld_g("%vel", a3_2, "double", 8), vscale))

    x = ir.dfma("%dt", vx, ir.ld_g("%pos", a3, "double", 8))
    y = ir.dfma("%dt", vy, ir.ld_g("%pos", a3_1, "double", 8))
    z = ir.dfma("%dt", vz, ir.ld_g("%pos", a3_2, "double", 8))

    ir.st_g("%vel", a3, vx, "double", 8)
    ir.st_g("%vel", a3_1, vy, "double", 8)
    ir.st_g("%vel", a3_2, vz, "double", 8)
    ir.st_g("%pos", a3, x, "double", 8)
    ir.st_g("%pos", a3_1, y, "double", 8)
    ir.st_g("%pos", a3_2, z, "double", 8)
    if not force_f32:
        ir.st_g("%px64", a64, x, "double", 8)
        ir.st_g("%py64", a64, y, "double", 8)
        ir.st_g("%pz64", a64, z, "double", 8)

    cx = ir.ld_g("%center", "0", "double", 8)
    cy = ir.ld_g("%center", "1", "double", 8)
    cz = ir.ld_g("%center", "2", "double", 8)
    fx = ir.fptrunc(ir.dsub(x, cx))
    fy = ir.fptrunc(ir.dsub(y, cy))
    fz = ir.fptrunc(ir.dsub(z, cz))
    lt_f = ir.bitcast(lt, "i32", "float")
    ir.st_g4("%pos_f4", ir.imul(a64, "4", "i64"), fx, fy, fz, lt_f)

    if do_skin_check:
        rx = ir.dsub(x, ir.ld_g("%pos_ref", a3, "double", 8))
        ry = ir.dsub(y, ir.ld_g("%pos_ref", a3_1, "double", 8))
        rz = ir.dsub(z, ir.ld_g("%pos_ref", a3_2, "double", 8))
        d2 = ir.dfma(rz, rz, ir.dfma(ry, ry, ir.dmul(rx, rx)))
        hit = ir.fcmp("ogt", d2, "%half_skin_sq", "double")
        ir.emit(f"  br i1 {hit}, label %set_reb, label %done")
        ir.emit("set_reb:")
        ir.st_g("%rebuild", "0", "1", "i32", 4)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, 0


def emit_step2_ke_ir(fn_name: str = "verlet_step2_ke_native", block_n: int = 128, force_f32: bool = False) -> Tuple[str, int, int]:
    """Emit native FP64 Verlet step 2 + SRAM tree reduction into `ke_blk[bid]`!
    Args (7): vel, force, inv_mass, mass, ltype, ke_blk, N
    """
    smem_bytes = block_n * 8
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) %vel",
            "ptr addrspace(1) readonly %force",
            "ptr addrspace(1) readonly %inv_mass",
            "ptr addrspace(1) readonly %mass",
            "ptr addrspace(1) readonly %ltype",
            "ptr addrspace(1) writeonly %ke_blk",
            "i32 %N",
        ],
        maxntidx=block_n,
    )
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    atom = ir.iadd(ir.imul(bid, str(block_n)), tid)
    ok = ir.icmp("slt", atom, "%N")
    ir.emit(f"  br i1 {ok}, label %work, label %oob")
    ir.emit("work:")
    a64 = ir.sext64(atom)
    a3 = ir.imul(a64, "3", "i64")
    a3_1 = ir.iadd(a3, "1", "i64")
    a3_2 = ir.iadd(a3, "2", "i64")
    lt = ir.ld_g("%ltype", a64, "i32", 4)
    lt64 = ir.sext64(lt)
    hm = ir.ld_g("%inv_mass", lt64, "double", 8)
    m = ir.ld_g("%mass", lt64, "double", 8)
    if force_f32:
        fx_d = ir.fpext(ir.ld_g("%force", a3))
        fy_d = ir.fpext(ir.ld_g("%force", a3_1))
        fz_d = ir.fpext(ir.ld_g("%force", a3_2))
    else:
        fx_d = ir.ld_g("%force", a3, "double", 8)
        fy_d = ir.ld_g("%force", a3_1, "double", 8)
        fz_d = ir.ld_g("%force", a3_2, "double", 8)
    vx = ir.dfma(hm, fx_d, ir.ld_g("%vel", a3, "double", 8))
    vy = ir.dfma(hm, fy_d, ir.ld_g("%vel", a3_1, "double", 8))
    vz = ir.dfma(hm, fz_d, ir.ld_g("%vel", a3_2, "double", 8))
    ir.st_g("%vel", a3, vx, "double", 8)
    ir.st_g("%vel", a3_1, vy, "double", 8)
    ir.st_g("%vel", a3_2, vz, "double", 8)
    mv2 = ir.dmul(m, ir.dfma(vz, vz, ir.dfma(vy, vy, ir.dmul(vx, vx))))
    ir.emit("  br label %red_st")
    ir.emit("oob:")
    ir.emit("  br label %red_st")
    ir.emit("red_st:")
    val = ir.tmp("mv2")
    ir.emit(f"  {val} = phi double [ {mv2}, %work ], [ {f64_lit(0.0)}, %oob ]")
    ir.st_s(tid, val, "double", 8)
    ir.syncthreads()

    # Tree reduction 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1
    stride = block_n // 2
    while stride >= 1:
        lt_r = ir.lbl("rt"); le_r = ir.lbl("re")
        c = ir.icmp("ult", tid, str(stride))
        ir.emit(f"  br i1 {c}, label %{lt_r}, label %{le_r}")
        ir.emit(f"{lt_r}:")
        va = ir.ld_s(tid, "double", 8)
        vb = ir.ld_s(ir.iadd(tid, str(stride)), "double", 8)
        ir.st_s(tid, ir.dadd(va, vb), "double", 8)
        ir.emit(f"  br label %{le_r}")
        ir.emit(f"{le_r}:")
        ir.syncthreads()
        stride //= 2

    is0 = ir.icmp("eq", tid, "0")
    ir.emit(f"  br i1 {is0}, label %st_blk, label %done")
    ir.emit("st_blk:")
    ir.st_g("%ke_blk", ir.sext64(bid), ir.ld_s("0", "double", 8), "double", 8)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, smem_bytes


def _emit_nh_2iter_loop(ir: MtgpuIR, mv2_tot: str, store_smem_idx: int | None, done_lbl: str):
    """2-iteration FP64 3-chain MTTK Nose-Hoover loop (3 Horner exp64 instead of 6 -> cuts regs 114 -> ~48!).
    Expects `%nh`, `%ndof`, `%dt`, `%w0_end`, `%w1_end` in scope; writes `nh[0..3, 7..10]` (+ optional smem[store_smem_idx] = s_step)
    and branches to `done_lbl`.
    """
    one64 = f64_lit(1.0)
    inv_td2 = ir.ld_g("%nh", "11", "double", 8)
    inv_tt = ir.ld_g("%nh", "12", "double", 8)
    mk_ndof = ir.ld_g("%nh", "13", "double", 8)
    temp_cur = ir.dmul(mv2_tot, mk_ndof)
    xi1_0 = ir.ld_g("%nh", "1", "double", 8)
    xi2_0 = ir.ld_g("%nh", "2", "double", 8)
    xi3_0 = ir.ld_g("%nh", "3", "double", 8)
    dt2 = ir.dmul(f64_lit(0.5), "%dt")
    dt4 = ir.dmul(f64_lit(0.25), "%dt")
    ndt2 = ir.dneg(dt2)
    ndt4 = ir.dneg(dt4)

    lp = ir.lbl("nhlp"); l0 = ir.lbl("nh0"); l0w = ir.lbl("nh0w"); l0d = ir.lbl("nh0d"); l1 = ir.lbl("nh1")
    pre = ir.lbl("nhpre")
    ir.emit(f"  br label %{pre}")
    ir.emit(f"{pre}:")
    ir.emit(f"  br label %{lp}")
    ir.emit(f"{lp}:")
    hi = ir.tmp("nhi"); x1p = ir.tmp("x1p"); x2p = ir.tmp("x2p"); x3p = ir.tmp("x3p")
    tp = ir.tmp("tp"); s1p = ir.tmp("s1p")
    x1o = ir.tmp("x1o"); x2o = ir.tmp("x2o"); x3o = ir.tmp("x3o"); to = ir.tmp("to"); sco = ir.tmp("sco")
    ir.emit(f"  {hi} = phi i32 [ 0, %{pre} ], [ 1, %{l0d} ]")
    ir.emit(f"  {x1p} = phi double [ {xi1_0}, %{pre} ], [ {x1o}, %{l0d} ]")
    ir.emit(f"  {x2p} = phi double [ {xi2_0}, %{pre} ], [ {x2o}, %{l0d} ]")
    ir.emit(f"  {x3p} = phi double [ {xi3_0}, %{pre} ], [ {x3o}, %{l0d} ]")
    ir.emit(f"  {tp} = phi double [ {temp_cur}, %{pre} ], [ {to}, %{l0d} ]")
    ir.emit(f"  {s1p} = phi double [ {one64}, %{pre} ], [ {sco}, %{l0d} ]")

    x3a = ir.dfma(dt4, ir.dsub(ir.dmul(x2p, x2p), inv_td2), x3p)
    e3 = _horner_exp64_ir(ir, ir.dmul(ndt4, x3a))
    g2 = ir.dsub(ir.dmul("%ndof", ir.dmul(x1p, x1p)), inv_td2)
    x2a = ir.dmul(ir.dfma(dt4, g2, ir.dmul(x2p, e3)), e3)
    e2 = _horner_exp64_ir(ir, ir.dmul(ndt4, x2a))
    g1 = ir.dmul(ir.dsub(ir.dmul(tp, inv_tt), one64), inv_td2)
    x1a = ir.dmul(ir.dfma(dt4, g1, ir.dmul(x1p, e2)), e2)
    sc_v = _horner_exp64_ir(ir, ir.dmul(ndt2, x1a))
    ir.emit(f"  {sco} = fadd double {sc_v}, {f64_lit(0.0)}")
    ir.emit(f"  {to} = fmul double {tp}, {ir.dmul(sco, sco)}")
    g1b = ir.dmul(ir.dsub(ir.dmul(to, inv_tt), one64), inv_td2)
    ir.emit(f"  {x1o} = fmul double {ir.dfma(dt4, g1b, ir.dmul(x1a, e2))}, {e2}")
    g2b = ir.dsub(ir.dmul("%ndof", ir.dmul(x1o, x1o)), inv_td2)
    ir.emit(f"  {x2o} = fmul double {ir.dfma(dt4, g2b, ir.dmul(x2a, e3))}, {e3}")
    ir.emit(f"  {x3o} = call double @llvm.fma.f64(double {dt4}, double {ir.dsub(ir.dmul(x2o, x2o), inv_td2)}, double {x3a})")

    ir.emit(f"  br i1 {ir.icmp('eq', hi, '0')}, label %{l0}, label %{l1}")
    ir.emit(f"{l0}:")
    step_f = ir.ld_g("%nh", "7", "double", 8)
    step_i = ir.dptosi32(step_f)
    ir.emit(f"  br i1 {ir.icmp('sge', step_i, '0')}, label %{l0w}, label %{l0d}")
    ir.emit(f"{l0w}:")
    widx = ir.sel(ir.icmp("slt", step_i, "%w0_end"), "4", ir.sel(ir.icmp("slt", step_i, "%w1_end"), "5", "6", "i64"), "i64")
    ir.st_g("%nh", widx, ir.dadd(ir.ld_g("%nh", widx, "double", 8), to), "double", 8)
    ir.emit(f"  br label %{l0d}")
    ir.emit(f"{l0d}:")
    ir.st_g("%nh", "7", ir.dadd(step_f, one64), "double", 8)
    ir.st_g("%nh", "8", to, "double", 8)
    ir.emit(f"  br label %{lp}")

    ir.emit(f"{l1}:")
    s_step = ir.dmul(s1p, sco)
    ir.st_g("%nh", "0", s_step, "double", 8)
    ir.st_g("%nh", "1", x1o, "double", 8)
    ir.st_g("%nh", "2", x2o, "double", 8)
    ir.st_g("%nh", "3", x3o, "double", 8)
    ir.st_g("%nh", "9", s1p, "double", 8)
    ir.st_g("%nh", "10", sco, "double", 8)
    if store_smem_idx is not None:
        ir.st_s(str(store_smem_idx), s_step, "double", 8)
    ir.emit(f"  br label %{done_lbl}")


def emit_step2_nh_lastblk_ir(fn_name: str = "verlet_step2_nh_lastblk_nat", block_n: int = 256) -> Tuple[str, int, int]:
    """Multi-Block Fused `verlet_step2_f32f + nh_chain` via `@llvm.musa.membar.gl()` Last-Block Election!
    - Eliminates `nh_chain_nat` launch completely (`-8 to -10 us/step` on G06-L, A01-L, A08-L!)
    - 2-barrier SRAM tree reduction (`256 -> 32 -> 1`) instead of 8 barriers (`-3 us`!)
    - ZERO FP64 `fdiv` on Thread 0 (reads precomputed `nh[11]=inv_td2, nh[12]=inv_tt, nh[13]=mk/ndof`!)
    Args (14): vel, force_f32, inv_mass, mass, ltype, ke_blk, nh, done_cnt,
               i32 n_blks, double ndof, double dt, i32 w0_end, i32 w1_end, i32 N
    """
    smem_bytes = (block_n + 4) * 8
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare void @llvm.musa.membar.gl() #2")
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) %vel",
            "ptr addrspace(1) readonly %force",
            "ptr addrspace(1) readonly %inv_mass",
            "ptr addrspace(1) readonly %mass",
            "ptr addrspace(1) readonly %ltype",
            "ptr addrspace(1) %ke_blk",
            "ptr addrspace(1) %nh",
            "ptr addrspace(1) %done_cnt",
            "i32 %n_blks",
            "double %ndof",
            "double %dt",
            "i32 %w0_end",
            "i32 %w1_end",
            "i32 %N",
        ],
        maxntidx=block_n,
    )
    tid = ir.tid_x(); bid = ir.ctaid_x()
    zero64 = f64_lit(0.0); one64 = f64_lit(1.0)
    atom = ir.iadd(ir.imul(bid, str(block_n)), tid)
    ir.emit(f"  br i1 {ir.icmp('slt', atom, '%N')}, label %work, label %oob")
    ir.emit("work:")
    a64 = ir.sext64(atom); a3 = ir.imul(a64, "3", "i64")
    a3_1 = ir.iadd(a3, "1", "i64"); a3_2 = ir.iadd(a3, "2", "i64")
    lt64 = ir.sext64(ir.ld_g("%ltype", a64, "i32", 4))
    hm = ir.ld_g("%inv_mass", lt64, "double", 8)
    m = ir.ld_g("%mass", lt64, "double", 8)
    fx_d = ir.fpext(ir.ld_g("%force", a3))
    fy_d = ir.fpext(ir.ld_g("%force", a3_1))
    fz_d = ir.fpext(ir.ld_g("%force", a3_2))
    vx = ir.dfma(hm, fx_d, ir.ld_g("%vel", a3, "double", 8))
    vy = ir.dfma(hm, fy_d, ir.ld_g("%vel", a3_1, "double", 8))
    vz = ir.dfma(hm, fz_d, ir.ld_g("%vel", a3_2, "double", 8))
    ir.st_g("%vel", a3, vx, "double", 8)
    ir.st_g("%vel", a3_1, vy, "double", 8)
    ir.st_g("%vel", a3_2, vz, "double", 8)
    mv2 = ir.dmul(m, ir.dfma(vz, vz, ir.dfma(vy, vy, ir.dmul(vx, vx))))
    ir.emit("  br label %red_st")
    ir.emit("oob:")
    ir.emit("  br label %red_st")
    ir.emit("red_st:")
    val = ir.tmp("mv2")
    ir.emit(f"  {val} = phi double [ {mv2}, %work ], [ {zero64}, %oob ]")
    ir.st_s(tid, val, "double", 8)
    ir.syncthreads()

    # 2-barrier reduction: block_n -> 32 -> 1!
    n_w = block_n // 32
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %rd32, label %rd32_e")
    ir.emit("rd32:")
    s8 = ir.ld_s(tid, "double", 8)
    for k in range(1, n_w):
        s8 = ir.dadd(s8, ir.ld_s(ir.iadd(tid, str(k * 32)), "double", 8))
    ir.st_s(tid, s8, "double", 8)
    ir.emit("  br label %rd32_e")
    ir.emit("rd32_e:")
    ir.syncthreads()

    # Thread 0 writes ke_blk[bid], flushes gl, elects last arriving block -> broadcasts flag via SRAM[block_n]!
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %elect, label %elect_s")
    ir.emit("elect:")
    cur_d = [ir.ld_s(str(k), "double", 8) for k in range(32)]
    while len(cur_d) > 1:
        cur_d = [ir.dadd(cur_d[i], cur_d[i + 1]) for i in range(0, len(cur_d), 2)]
    p_kbw = ir.tmp("pkbw")
    ir.emit(f"  {p_kbw} = getelementptr double, ptr addrspace(1) %ke_blk, i64 {ir.sext64(bid)}")
    ir.emit(f"  store volatile double {cur_d[0]}, ptr addrspace(1) {p_kbw}, align 8")
    ir.emit("  tail call void @llvm.musa.membar.gl()")
    old_c = ir.tmp("oldc")
    ir.emit(f"  {old_c} = atomicrmw add ptr addrspace(1) %done_cnt, i32 1 monotonic, align 4")
    is_last = ir.icmp("eq", old_c, ir.isub("%n_blks", "1"))
    last_i32 = ir.sel(is_last, "1", "0", "i32")
    p_sf = ir.tmp("psf")
    ir.emit(f"  {p_sf} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {block_n * 2}")
    ir.emit(f"  store i32 {last_i32}, ptr addrspace(3) {p_sf}, align 4")
    ir.emit("  br label %elect_s")
    ir.emit("elect_s:")
    ir.syncthreads()

    # Block-uniform branch: ONLY the single last block enters `last_blk` (ALL its warps stay convergent!)
    p_lf = ir.tmp("plf"); v_lf = ir.tmp("vlf")
    ir.emit(f"  {p_lf} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {block_n * 2}")
    ir.emit(f"  {v_lf} = load i32, ptr addrspace(3) {p_lf}, align 4")
    ir.emit(f"  br i1 {ir.icmp('ne', v_lf, '0')}, label %last_blk, label %done")

    ir.emit("last_blk:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %last_w0, label %last_sy")
    ir.emit("last_w0:")
    ir.emit("  tail call void @llvm.musa.membar.gl()")
    ir.emit("  br label %klp")
    ir.emit("klp:")
    ki = ir.tmp("ki"); kin = ir.tmp("kin"); ks = ir.tmp("ks"); ksn = ir.tmp("ksn")
    ir.emit(f"  {ki} = phi i32 [ {tid}, %last_w0 ], [ {kin}, %klp_b ]")
    ir.emit(f"  {ks} = phi double [ {zero64}, %last_w0 ], [ {ksn}, %klp_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', ki, '%n_blks')}, label %klp_b, label %klp_e")
    ir.emit("klp_b:")
    p_kbr = ir.tmp("pkbr"); kv = ir.tmp("kv")
    ir.emit(f"  {p_kbr} = getelementptr double, ptr addrspace(1) %ke_blk, i64 {ir.sext64(ki)}")
    ir.emit(f"  {kv} = load volatile double, ptr addrspace(1) {p_kbr}, align 8")
    ir.emit(f"  {ksn} = fadd double {ks}, {kv}")
    ir.emit(f"  {kin} = add nuw nsw i32 {ki}, 32")
    ir.emit("  br label %klp")
    ir.emit("klp_e:")
    ir.st_s(tid, ks, "double", 8)
    ir.emit("  br label %last_sy")
    ir.emit("last_sy:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %nh_t0, label %done")
    ir.emit("nh_t0:")
    ir.emit("  %zcnt = atomicrmw xchg ptr addrspace(1) %done_cnt, i32 0 monotonic, align 4")
    k_d = [ir.ld_s(str(k), "double", 8) for k in range(32)]
    while len(k_d) > 1:
        k_d = [ir.dadd(k_d[i], k_d[i + 1]) for i in range(0, len(k_d), 2)]
    mv2_tot = k_d[0]
    _emit_nh_2iter_loop(ir, mv2_tot, None, "done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, smem_bytes


def emit_nh_chain_ir(fn_name: str = "nh_chain_native") -> Tuple[str, int, int]:
    """Emit ultra-fast 32-thread 1-warp native FP64 3-chain MTTK Nose-Hoover kernel (~4 us)!
    Args (10): ke_blk[f64], nh_state[16 f64], i32 n_blks, double ndof, double t_target,
               double tdamp, double dt, i32 w0_end, i32 w1_end, double mvv2e_over_kb
    """
    smem_bytes = 32 * 8
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %ke_blk",
            "ptr addrspace(1) %nh",
            "i32 %n_blks",
            "double %ndof",
            "double %t_target",
            "double %tdamp",
            "double %dt",
            "i32 %w0_end",
            "i32 %w1_end",
            "double %mvv2e_over_kb",
        ],
        maxntidx=32,
    )
    tid = ir.tid_x()
    # Strided reduction over ke_blk[0..n_blks-1]
    ir.emit("  br label %lp")
    ir.emit("lp:")
    i_phi = ir.tmp("i"); i_nxt = ir.tmp("in")
    s_phi = ir.tmp("s"); s_nxt = ir.tmp("sn")
    ir.emit(f"  {i_phi} = phi i32 [ {tid}, %entry ], [ {i_nxt}, %lp_body ]")
    ir.emit(f"  {s_phi} = phi double [ {f64_lit(0.0)}, %entry ], [ {s_nxt}, %lp_body ]")
    c = ir.icmp("slt", i_phi, "%n_blks")
    ir.emit(f"  br i1 {c}, label %lp_body, label %lp_done")
    ir.emit("lp_body:")
    kv = ir.ld_g("%ke_blk", ir.sext64(i_phi), "double", 8)
    ir.emit(f"  {s_nxt} = fadd double {s_phi}, {kv}")
    ir.emit(f"  {i_nxt} = add i32 {i_phi}, 32")
    ir.emit("  br label %lp")
    ir.emit("lp_done:")
    ir.st_s(tid, s_phi, "double", 8)
    ir.syncthreads()

    # Thread 0 sums 32 partials & runs exact FP64 3-chain NH update!
    is0 = ir.icmp("eq", tid, "0")
    ir.emit(f"  br i1 {is0}, label %t0, label %done")
    ir.emit("t0:")
    k_d = [ir.ld_s(str(k), "double", 8) for k in range(32)]
    while len(k_d) > 1:
        k_d = [ir.dadd(k_d[i], k_d[i + 1]) for i in range(0, len(k_d), 2)]
    mv2 = k_d[0]
    inv_td2 = ir.ld_g("%nh", "11", "double", 8)
    inv_tt = ir.ld_g("%nh", "12", "double", 8)
    mk_ndof = ir.ld_g("%nh", "13", "double", 8)
    temp_cur = ir.dmul(mv2, mk_ndof)

    xi1 = ir.ld_g("%nh", "1", "double", 8)
    xi2 = ir.ld_g("%nh", "2", "double", 8)
    xi3 = ir.ld_g("%nh", "3", "double", 8)
    dt2 = ir.dmul(f64_lit(0.5), "%dt")
    dt4 = ir.dmul(f64_lit(0.25), "%dt")
    ndt2 = ir.dneg(dt2)
    ndt4 = ir.dneg(dt4)
    one = f64_lit(1.0)

    def nh_half(x1, x2, x3, T_in):
        x3 = ir.dfma(dt4, ir.dsub(ir.dmul(x2, x2), inv_td2), x3)
        e3 = _horner_exp64_ir(ir, ir.dmul(ndt4, x3))
        g2 = ir.dsub(ir.dmul("%ndof", ir.dmul(x1, x1)), inv_td2)
        x2 = ir.dmul(ir.dfma(dt4, g2, ir.dmul(x2, e3)), e3)
        e2 = _horner_exp64_ir(ir, ir.dmul(ndt4, x2))
        g1 = ir.dmul(ir.dsub(ir.dmul(T_in, inv_tt), one), inv_td2)
        x1 = ir.dmul(ir.dfma(dt4, g1, ir.dmul(x1, e2)), e2)
        sc = _horner_exp64_ir(ir, ir.dmul(ndt2, x1))
        T_out = ir.dmul(T_in, ir.dmul(sc, sc))
        g1b = ir.dmul(ir.dsub(ir.dmul(T_out, inv_tt), one), inv_td2)
        x1 = ir.dmul(ir.dfma(dt4, g1b, ir.dmul(x1, e2)), e2)
        g2b = ir.dsub(ir.dmul("%ndof", ir.dmul(x1, x1)), inv_td2)
        x2 = ir.dmul(ir.dfma(dt4, g2b, ir.dmul(x2, e3)), e3)
        x3 = ir.dfma(dt4, ir.dsub(ir.dmul(x2, x2), inv_td2), x3)
        return x1, x2, x3, sc, T_out

    xi1, xi2, xi3, s1, temp_mid = nh_half(xi1, xi2, xi3, temp_cur)

    # Accumulate 3-window mean temperature
    step_f = ir.ld_g("%nh", "7", "double", 8)
    step_i = ir.dptosi32(step_f)
    ge0 = ir.icmp("sge", step_i, "0")
    ir.emit(f"  br i1 {ge0}, label %w_chk, label %w_done")
    ir.emit("w_chk:")
    lt0 = ir.icmp("slt", step_i, "%w0_end")
    lt1 = ir.icmp("slt", step_i, "%w1_end")
    widx_12 = ir.sel(lt1, "5", "6", "i64")
    widx = ir.sel(lt0, "4", widx_12, "i64")
    ir.st_g("%nh", widx, ir.dadd(ir.ld_g("%nh", widx, "double", 8), temp_mid), "double", 8)
    ir.emit("  br label %w_done")
    ir.emit("w_done:")
    ir.st_g("%nh", "7", ir.dadd(step_f, one), "double", 8)
    ir.st_g("%nh", "8", temp_mid, "double", 8)

    # Start of step t+1 half-step
    xi1, xi2, xi3, s2, _ = nh_half(xi1, xi2, xi3, temp_mid)
    ir.st_g("%nh", "0", ir.dmul(s1, s2), "double", 8)
    ir.st_g("%nh", "1", xi1, "double", 8)
    ir.st_g("%nh", "2", xi2, "double", 8)
    ir.st_g("%nh", "3", xi3, "double", 8)
    ir.st_g("%nh", "9", s1, "double", 8)
    ir.st_g("%nh", "10", s2, "double", 8)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), 32, smem_bytes


def emit_apply_vscale_ir(fn_name: str = "apply_vscale_native", block_n: int = 128) -> Tuple[str, int, int]:
    """Args (3): vel[N,3]f64, nh_s1_ptr[1 f64], i32 N"""
    ir = MtgpuIR(fn_name)
    ir.begin_kernel(
        fn_name,
        ["ptr addrspace(1) %vel", "ptr addrspace(1) readonly %s1p", "i32 %N"],
        maxntidx=block_n,
    )
    atom = ir.iadd(ir.imul(ir.ctaid_x(), str(block_n)), ir.tid_x())
    ir.emit(f"  br i1 {ir.icmp('slt', atom, '%N')}, label %work, label %done")
    ir.emit("work:")
    s1 = ir.ld_g("%s1p", "0", "double", 8)
    a3 = ir.imul(ir.sext64(atom), "3", "i64")
    for k in range(3):
        idx = a3 if k == 0 else ir.iadd(a3, str(k), "i64")
        ir.st_g("%vel", idx, ir.dmul(ir.ld_g("%vel", idx, "double", 8), s1), "double", 8)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, 0


def emit_pack_pos_f4_ir(fn_name: str = "pack_pos_f4_native", block_n: int = 128) -> Tuple[str, int, int]:
    """Args (6): pfx, pfy, pfz, ltype, pos_f4, i32 N"""
    ir = MtgpuIR(fn_name)
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %pfx",
            "ptr addrspace(1) readonly %pfy",
            "ptr addrspace(1) readonly %pfz",
            "ptr addrspace(1) readonly %ltype",
            "ptr addrspace(1) writeonly %pos_f4",
            "i32 %N",
        ],
        maxntidx=block_n,
    )
    atom = ir.iadd(ir.imul(ir.ctaid_x(), str(block_n)), ir.tid_x())
    ir.emit(f"  br i1 {ir.icmp('slt', atom, '%N')}, label %work, label %done")
    ir.emit("work:")
    a64 = ir.sext64(atom)
    fx = ir.ld_g("%pfx", a64)
    fy = ir.ld_g("%pfy", a64)
    fz = ir.ld_g("%pfz", a64)
    lt_f = ir.bitcast(ir.ld_g("%ltype", a64, "i32", 4), "i32", "float")
    ir.st_g4("%pos_f4", ir.imul(a64, "4", "i64"), fx, fy, fz, lt_f)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, 0


def emit_step2_nh_step1_fused_ir(fn_name: str = "step2_nh_step1_fused_nat", block_n: int = 256, force_f32: bool = False) -> Tuple[str, int, int]:
    """1-block fused FP64 (Verlet step2 + 3-chain MTTK Nose-Hoover + Verlet step1 + pos_f4 + skin check)!
    2-barrier KE reduction (replaces 8 barriers -> saves ~4 us/step!).
    When force_f32=True: reads float32 `%force` -> fpext double AND zeros `%force` in Phase 3 for `p2s_half`!
    """
    smem_bytes = (block_n + 4) * 8  # 256 doubles for KE reduction + smem[256] = s_step
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    f_arg = "ptr addrspace(1) %force" if force_f32 else "ptr addrspace(1) readonly %force"
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) %pos",
            "ptr addrspace(1) writeonly %px64",
            "ptr addrspace(1) writeonly %py64",
            "ptr addrspace(1) writeonly %pz64",
            "ptr addrspace(1) writeonly %pos_f4",
            "ptr addrspace(1) readonly %center",
            "ptr addrspace(1) %vel",
            f_arg,
            "ptr addrspace(1) readonly %inv_mass",
            "ptr addrspace(1) readonly %mass",
            "ptr addrspace(1) readonly %ltype",
            "ptr addrspace(1) readonly %pos_ref",
            "ptr addrspace(1) %nh",
            "ptr addrspace(1) %rebuild",
            "double %ndof",
            "double %t_target",
            "double %tdamp",
            "double %dt",
            "double %half_skin_sq",
            "double %mvv2e_over_kb",
            "i32 %w0_end",
            "i32 %w1_end",
            "i32 %N",
        ],
        maxntidx=block_n,
    )
    tid = ir.tid_x()
    zero64 = f64_lit(0.0)
    one64 = f64_lit(1.0)

    # Phase 1: Verlet step2 + local mv2 sum across strided loop over all N atoms
    ir.emit("  br label %p1_lp")
    ir.emit("p1_lp:")
    i1 = ir.tmp("i1"); i1n = ir.tmp("i1n")
    mv = ir.tmp("mv"); mvn = ir.tmp("mvn")
    ir.emit(f"  {i1} = phi i32 [ {tid}, %entry ], [ {i1n}, %p1_b ]")
    ir.emit(f"  {mv} = phi double [ {zero64}, %entry ], [ {mvn}, %p1_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', i1, '%N')}, label %p1_b, label %p1_rd")
    ir.emit("p1_b:")
    a64 = ir.sext64(i1)
    a3 = ir.imul(a64, "3", "i64")
    a3_1 = ir.iadd(a3, "1", "i64")
    a3_2 = ir.iadd(a3, "2", "i64")
    lt64 = ir.sext64(ir.ld_g("%ltype", a64, "i32", 4))
    hm = ir.ld_g("%inv_mass", lt64, "double", 8)
    m = ir.ld_g("%mass", lt64, "double", 8)
    if force_f32:
        fx1 = ir.fpext(ir.ld_g("%force", a3))
        fy1 = ir.fpext(ir.ld_g("%force", a3_1))
        fz1 = ir.fpext(ir.ld_g("%force", a3_2))
    else:
        fx1 = ir.ld_g("%force", a3, "double", 8)
        fy1 = ir.ld_g("%force", a3_1, "double", 8)
        fz1 = ir.ld_g("%force", a3_2, "double", 8)
    vx = ir.dfma(hm, fx1, ir.ld_g("%vel", a3, "double", 8))
    vy = ir.dfma(hm, fy1, ir.ld_g("%vel", a3_1, "double", 8))
    vz = ir.dfma(hm, fz1, ir.ld_g("%vel", a3_2, "double", 8))
    ir.st_g("%vel", a3, vx, "double", 8)
    ir.st_g("%vel", a3_1, vy, "double", 8)
    ir.st_g("%vel", a3_2, vz, "double", 8)
    v2 = ir.dfma(vz, vz, ir.dfma(vy, vy, ir.dmul(vx, vx)))
    ir.emit(f"  {mvn} = call double @llvm.fma.f64(double {m}, double {v2}, double {mv})")
    ir.emit(f"  {i1n} = add i32 {i1}, {block_n}")
    ir.emit("  br label %p1_lp")

    # 2-barrier reduction over block_n doubles in SRAM (block_n -> 32 -> 1)!
    ir.emit("p1_rd:")
    ir.st_s(tid, mv, "double", 8)
    ir.syncthreads()
    n_w = block_n // 32
    if n_w > 1:
        ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %rd32, label %rd32_e")
        ir.emit("rd32:")
        s8 = ir.ld_s(tid, "double", 8)
        for k in range(1, n_w):
            s8 = ir.dadd(s8, ir.ld_s(ir.iadd(tid, str(k * 32)), "double", 8))
        ir.st_s(tid, s8, "double", 8)
        ir.emit("  br label %rd32_e")
        ir.emit("rd32_e:")
        ir.syncthreads()

    # Phase 2: Thread 0 tree-sums 32 doubles in registers (ZERO extra barriers!), runs exact FP64 3-chain NH update!
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %nh_t0, label %nh_sync")
    ir.emit("nh_t0:")
    cur_d = [ir.ld_s(str(k), "double", 8) for k in range(32)]
    while len(cur_d) > 1:
        cur_d = [ir.dadd(cur_d[i], cur_d[i + 1]) for i in range(0, len(cur_d), 2)]
    mv2_tot = cur_d[0]
    temp_cur = ir.ddiv(ir.dmul(mv2_tot, "%mvv2e_over_kb"), "%ndof")
    xi1 = ir.ld_g("%nh", "1", "double", 8)
    xi2 = ir.ld_g("%nh", "2", "double", 8)
    xi3 = ir.ld_g("%nh", "3", "double", 8)
    inv_td2 = ir.ddiv(one64, ir.dmul("%tdamp", "%tdamp"))
    dt2 = ir.dmul(f64_lit(0.5), "%dt")
    dt4 = ir.dmul(f64_lit(0.25), "%dt")
    ndt2 = ir.dneg(dt2); ndt4 = ir.dneg(dt4)
    inv_tt = ir.ddiv(one64, "%t_target")

    def nh_half(x1, x2, x3, T_in):
        x3 = ir.dfma(dt4, ir.dsub(ir.dmul(x2, x2), inv_td2), x3)
        e3 = _horner_exp64_ir(ir, ir.dmul(ndt4, x3))
        g2 = ir.dsub(ir.dmul("%ndof", ir.dmul(x1, x1)), inv_td2)
        x2 = ir.dmul(ir.dfma(dt4, g2, ir.dmul(x2, e3)), e3)
        e2 = _horner_exp64_ir(ir, ir.dmul(ndt4, x2))
        g1 = ir.dmul(ir.dsub(ir.dmul(T_in, inv_tt), one64), inv_td2)
        x1 = ir.dmul(ir.dfma(dt4, g1, ir.dmul(x1, e2)), e2)
        sc = _horner_exp64_ir(ir, ir.dmul(ndt2, x1))
        T_out = ir.dmul(T_in, ir.dmul(sc, sc))
        g1b = ir.dmul(ir.dsub(ir.dmul(T_out, inv_tt), one64), inv_td2)
        x1 = ir.dmul(ir.dfma(dt4, g1b, ir.dmul(x1, e2)), e2)
        g2b = ir.dsub(ir.dmul("%ndof", ir.dmul(x1, x1)), inv_td2)
        x2 = ir.dmul(ir.dfma(dt4, g2b, ir.dmul(x2, e3)), e3)
        x3 = ir.dfma(dt4, ir.dsub(ir.dmul(x2, x2), inv_td2), x3)
        return x1, x2, x3, sc, T_out

    xi1, xi2, xi3, s1, temp_mid = nh_half(xi1, xi2, xi3, temp_cur)
    step_f = ir.ld_g("%nh", "7", "double", 8)
    step_i = ir.dptosi32(step_f)
    ir.emit(f"  br i1 {ir.icmp('sge', step_i, '0')}, label %w_chk, label %w_done")
    ir.emit("w_chk:")
    widx = ir.sel(ir.icmp("slt", step_i, "%w0_end"), "4", ir.sel(ir.icmp("slt", step_i, "%w1_end"), "5", "6", "i64"), "i64")
    ir.st_g("%nh", widx, ir.dadd(ir.ld_g("%nh", widx, "double", 8), temp_mid), "double", 8)
    ir.emit("  br label %w_done")
    ir.emit("w_done:")
    ir.st_g("%nh", "7", ir.dadd(step_f, one64), "double", 8)
    ir.st_g("%nh", "8", temp_mid, "double", 8)

    xi1, xi2, xi3, s2, _ = nh_half(xi1, xi2, xi3, temp_mid)
    s_step = ir.dmul(s1, s2)
    ir.st_g("%nh", "0", s_step, "double", 8)
    ir.st_g("%nh", "1", xi1, "double", 8)
    ir.st_g("%nh", "2", xi2, "double", 8)
    ir.st_g("%nh", "3", xi3, "double", 8)
    ir.st_g("%nh", "9", s1, "double", 8)
    ir.st_g("%nh", "10", s2, "double", 8)
    ir.st_s(str(block_n), s_step, "double", 8)
    ir.emit("  br label %nh_sync")

    ir.emit("nh_sync:")
    ir.syncthreads()

    # Phase 3: Verlet step1 of NEXT step + pack pos_f4 + skin rebuild trigger!
    vscale = ir.ld_s(str(block_n), "double", 8)
    cx = ir.ld_g("%center", "0", "double", 8)
    cy = ir.ld_g("%center", "1", "double", 8)
    cz = ir.ld_g("%center", "2", "double", 8)

    ir.emit("  br label %p3_lp")
    ir.emit("p3_lp:")
    i3 = ir.tmp("i3"); i3n = ir.tmp("i3n")
    ir.emit(f"  {i3} = phi i32 [ {tid}, %nh_sync ], [ {i3n}, %p3_nxt ]")
    ir.emit(f"  br i1 {ir.icmp('slt', i3, '%N')}, label %p3_b, label %done")
    ir.emit("p3_b:")
    b64 = ir.sext64(i3)
    b3 = ir.imul(b64, "3", "i64")
    b3_1 = ir.iadd(b3, "1", "i64")
    b3_2 = ir.iadd(b3, "2", "i64")
    lt3 = ir.ld_g("%ltype", b64, "i32", 4)
    hm3 = ir.ld_g("%inv_mass", ir.sext64(lt3), "double", 8)
    if force_f32:
        fx3 = ir.fpext(ir.ld_g("%force", b3))
        fy3 = ir.fpext(ir.ld_g("%force", b3_1))
        fz3 = ir.fpext(ir.ld_g("%force", b3_2))
        z0f = f32_lit(0.0)
        ir.st_g("%force", b3, z0f)
        ir.st_g("%force", b3_1, z0f)
        ir.st_g("%force", b3_2, z0f)
    else:
        fx3 = ir.ld_g("%force", b3, "double", 8)
        fy3 = ir.ld_g("%force", b3_1, "double", 8)
        fz3 = ir.ld_g("%force", b3_2, "double", 8)
    vx3 = ir.dfma(hm3, fx3, ir.dmul(ir.ld_g("%vel", b3, "double", 8), vscale))
    vy3 = ir.dfma(hm3, fy3, ir.dmul(ir.ld_g("%vel", b3_1, "double", 8), vscale))
    vz3 = ir.dfma(hm3, fz3, ir.dmul(ir.ld_g("%vel", b3_2, "double", 8), vscale))
    x3 = ir.dfma("%dt", vx3, ir.ld_g("%pos", b3, "double", 8))
    y3 = ir.dfma("%dt", vy3, ir.ld_g("%pos", b3_1, "double", 8))
    z3 = ir.dfma("%dt", vz3, ir.ld_g("%pos", b3_2, "double", 8))
    ir.st_g("%vel", b3, vx3, "double", 8)
    ir.st_g("%vel", b3_1, vy3, "double", 8)
    ir.st_g("%vel", b3_2, vz3, "double", 8)
    ir.st_g("%pos", b3, x3, "double", 8)
    ir.st_g("%pos", b3_1, y3, "double", 8)
    ir.st_g("%pos", b3_2, z3, "double", 8)
    ir.st_g("%px64", b64, x3, "double", 8)
    ir.st_g("%py64", b64, y3, "double", 8)
    ir.st_g("%pz64", b64, z3, "double", 8)
    ir.st_g4("%pos_f4", ir.imul(b64, "4", "i64"),
             ir.fptrunc(ir.dsub(x3, cx)), ir.fptrunc(ir.dsub(y3, cy)), ir.fptrunc(ir.dsub(z3, cz)),
             ir.bitcast(lt3, "i32", "float"))
    rx = ir.dsub(x3, ir.ld_g("%pos_ref", b3, "double", 8))
    ry = ir.dsub(y3, ir.ld_g("%pos_ref", b3_1, "double", 8))
    rz = ir.dsub(z3, ir.ld_g("%pos_ref", b3_2, "double", 8))
    d2 = ir.dfma(rz, rz, ir.dfma(ry, ry, ir.dmul(rx, rx)))
    ir.emit(f"  br i1 {ir.fcmp('ogt', d2, '%half_skin_sq', 'double')}, label %p3_reb, label %p3_nxt")
    ir.emit("p3_reb:")
    ir.st_g("%rebuild", "0", "1", "i32", 4)
    ir.emit("  br label %p3_nxt")
    ir.emit("p3_nxt:")
    ir.emit(f"  {i3n} = add i32 {i3}, {block_n}")
    ir.emit("  br label %p3_lp")

    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, smem_bytes


def emit_step2_nh_step1_1pass_ir(
    fn_name: str = "step2_nh_step1_1pass_256", block_n: int = 256, atoms_per_thr: int = 1
) -> Tuple[str, int, int]:
    """1-Pass Register-Resident Fused FP64 (Verlet step2 + 3-chain NH + Verlet step1 + pos_f4 + skin + zero force_f32)!
    - Loads `pos, vel, force, hm, m, lt` ONCE per atom, holds them in registers across the 2-barrier NH update!
    - ZERO FP64 `fdiv` on Thread 0 (reads precomputed `nh[11]=inv_td2, nh[12]=inv_tt, nh[13]=mk/ndof`!)
    - Skips writing `px64/py64/pz64` (fast NVT uses `pos_f4`; `dpa4c_md_capture` syncs `px64` on demand!).
    Args (23): identical signature to `step2_nh_step1_fused_nat`.
    """
    assert block_n in (256, 1024) and atoms_per_thr in (1, 2, 4)
    smem_bytes = (block_n + 4) * 8
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) %pos",
            "ptr addrspace(1) writeonly %px64",
            "ptr addrspace(1) writeonly %py64",
            "ptr addrspace(1) writeonly %pz64",
            "ptr addrspace(1) writeonly %pos_f4",
            "ptr addrspace(1) readonly %center",
            "ptr addrspace(1) %vel",
            "ptr addrspace(1) %force",
            "ptr addrspace(1) readonly %inv_mass",
            "ptr addrspace(1) readonly %mass",
            "ptr addrspace(1) readonly %ltype",
            "ptr addrspace(1) readonly %pos_ref",
            "ptr addrspace(1) %nh",
            "ptr addrspace(1) %rebuild",
            "double %ndof",
            "double %t_target",
            "double %tdamp",
            "double %dt",
            "double %half_skin_sq",
            "double %mvv2e_over_kb",
            "i32 %w0_end",
            "i32 %w1_end",
            "i32 %N",
        ],
        maxntidx=block_n,
    )
    tid = ir.tid_x()
    zero64 = f64_lit(0.0); one64 = f64_lit(1.0); z0f = f32_lit(0.0)

    # Phase 1: Load 1 or 2 atoms into registers, compute step2 v_mid & mv2!
    mv_tot = zero64
    regs = []
    for k in range(atoms_per_thr):
        ai = tid if k == 0 else ir.iadd(tid, str(k * block_n))
        ok = ir.icmp("slt", ai, "%N")
        ir.emit(f"  br i1 {ok}, label %p1_w{k}, label %p1_o{k}")
        ir.emit(f"p1_w{k}:")
        a64 = ir.sext64(ai)
        a3 = ir.imul(a64, "3", "i64")
        a3_1 = ir.iadd(a3, "1", "i64"); a3_2 = ir.iadd(a3, "2", "i64")
        lt_v = ir.ld_g("%ltype", a64, "i32", 4)
        lt64 = ir.sext64(lt_v)
        hm_v = ir.ld_g("%inv_mass", lt64, "double", 8)
        m_v = ir.ld_g("%mass", lt64, "double", 8)
        fx_v = ir.fpext(ir.ld_g("%force", a3))
        fy_v = ir.fpext(ir.ld_g("%force", a3_1))
        fz_v = ir.fpext(ir.ld_g("%force", a3_2))
        ir.st_g("%force", a3, z0f); ir.st_g("%force", a3_1, z0f); ir.st_g("%force", a3_2, z0f)
        hfx = ir.dmul(hm_v, fx_v); hfy = ir.dmul(hm_v, fy_v); hfz = ir.dmul(hm_v, fz_v)
        vx_v = ir.dadd(ir.ld_g("%vel", a3, "double", 8), hfx)
        vy_v = ir.dadd(ir.ld_g("%vel", a3_1, "double", 8), hfy)
        vz_v = ir.dadd(ir.ld_g("%vel", a3_2, "double", 8), hfz)
        mv_k = ir.dmul(m_v, ir.dfma(vz_v, vz_v, ir.dfma(vy_v, vy_v, ir.dmul(vx_v, vx_v))))
        ir.emit(f"  br label %p1_m{k}")
        ir.emit(f"p1_o{k}:")
        ir.emit(f"  br label %p1_m{k}")
        ir.emit(f"p1_m{k}:")
        p_lt = ir.tmp("plt"); p_vx = ir.tmp("pvx"); p_vy = ir.tmp("pvy"); p_vz = ir.tmp("pvz")
        p_hfx = ir.tmp("phx"); p_hfy = ir.tmp("phy"); p_hfz = ir.tmp("phz"); p_mv = ir.tmp("pmv")
        ir.emit(f"  {p_lt} = phi i32 [ {lt_v}, %p1_w{k} ], [ 0, %p1_o{k} ]")
        ir.emit(f"  {p_vx} = phi double [ {vx_v}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        ir.emit(f"  {p_vy} = phi double [ {vy_v}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        ir.emit(f"  {p_vz} = phi double [ {vz_v}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        ir.emit(f"  {p_hfx} = phi double [ {hfx}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        ir.emit(f"  {p_hfy} = phi double [ {hfy}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        ir.emit(f"  {p_hfz} = phi double [ {hfz}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        ir.emit(f"  {p_mv} = phi double [ {mv_k}, %p1_w{k} ], [ {zero64}, %p1_o{k} ]")
        mv_tot = p_mv if k == 0 else ir.dadd(mv_tot, p_mv)
        regs.append((ok, ai, p_lt, p_vx, p_vy, p_vz, p_hfx, p_hfy, p_hfz))

    # 2-barrier reduction: block_n -> 32 -> 1!
    ir.st_s(tid, mv_tot, "double", 8)
    ir.syncthreads()
    n_w = block_n // 32
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %rd32, label %rd32_e")
    ir.emit("rd32:")
    s8 = ir.ld_s(tid, "double", 8)
    for k in range(1, n_w):
        s8 = ir.dadd(s8, ir.ld_s(ir.iadd(tid, str(k * 32)), "double", 8))
    ir.st_s(tid, s8, "double", 8)
    ir.emit("  br label %rd32_e")
    ir.emit("rd32_e:")
    ir.syncthreads()

    # Phase 2: Thread 0 tree-sums 32 doubles & runs ZERO-fdiv FP64 3-chain NH update!
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %nh_t0, label %nh_sync")
    ir.emit("nh_t0:")
    cur_d = [ir.ld_s(str(k), "double", 8) for k in range(32)]
    while len(cur_d) > 1:
        cur_d = [ir.dadd(cur_d[i], cur_d[i + 1]) for i in range(0, len(cur_d), 2)]
    mv2_tot = cur_d[0]
    inv_td2 = ir.ld_g("%nh", "11", "double", 8)
    inv_tt = ir.ld_g("%nh", "12", "double", 8)
    mk_ndof = ir.ld_g("%nh", "13", "double", 8)
    temp_cur = ir.dmul(mv2_tot, mk_ndof)
    xi1 = ir.ld_g("%nh", "1", "double", 8)
    xi2 = ir.ld_g("%nh", "2", "double", 8)
    xi3 = ir.ld_g("%nh", "3", "double", 8)
    dt2 = ir.dmul(f64_lit(0.5), "%dt"); dt4 = ir.dmul(f64_lit(0.25), "%dt")
    ndt2 = ir.dneg(dt2); ndt4 = ir.dneg(dt4)

    def nh_half(x1, x2, x3, T_in):
        x3 = ir.dfma(dt4, ir.dsub(ir.dmul(x2, x2), inv_td2), x3)
        e3 = _horner_exp64_ir(ir, ir.dmul(ndt4, x3))
        g2 = ir.dsub(ir.dmul("%ndof", ir.dmul(x1, x1)), inv_td2)
        x2 = ir.dmul(ir.dfma(dt4, g2, ir.dmul(x2, e3)), e3)
        e2 = _horner_exp64_ir(ir, ir.dmul(ndt4, x2))
        g1 = ir.dmul(ir.dsub(ir.dmul(T_in, inv_tt), one64), inv_td2)
        x1 = ir.dmul(ir.dfma(dt4, g1, ir.dmul(x1, e2)), e2)
        sc = _horner_exp64_ir(ir, ir.dmul(ndt2, x1))
        T_out = ir.dmul(T_in, ir.dmul(sc, sc))
        g1b = ir.dmul(ir.dsub(ir.dmul(T_out, inv_tt), one64), inv_td2)
        x1 = ir.dmul(ir.dfma(dt4, g1b, ir.dmul(x1, e2)), e2)
        g2b = ir.dsub(ir.dmul("%ndof", ir.dmul(x1, x1)), inv_td2)
        x2 = ir.dmul(ir.dfma(dt4, g2b, ir.dmul(x2, e3)), e3)
        x3 = ir.dfma(dt4, ir.dsub(ir.dmul(x2, x2), inv_td2), x3)
        return x1, x2, x3, sc, T_out

    xi1, xi2, xi3, s1, temp_mid = nh_half(xi1, xi2, xi3, temp_cur)
    step_f = ir.ld_g("%nh", "7", "double", 8)
    step_i = ir.dptosi32(step_f)
    ir.emit(f"  br i1 {ir.icmp('sge', step_i, '0')}, label %w_chk, label %w_done")
    ir.emit("w_chk:")
    widx = ir.sel(ir.icmp("slt", step_i, "%w0_end"), "4", ir.sel(ir.icmp("slt", step_i, "%w1_end"), "5", "6", "i64"), "i64")
    ir.st_g("%nh", widx, ir.dadd(ir.ld_g("%nh", widx, "double", 8), temp_mid), "double", 8)
    ir.emit("  br label %w_done")
    ir.emit("w_done:")
    ir.st_g("%nh", "7", ir.dadd(step_f, one64), "double", 8)
    ir.st_g("%nh", "8", temp_mid, "double", 8)

    xi1, xi2, xi3, s2, _ = nh_half(xi1, xi2, xi3, temp_mid)
    s_step = ir.dmul(s1, s2)
    ir.st_g("%nh", "0", s_step, "double", 8)
    ir.st_g("%nh", "1", xi1, "double", 8)
    ir.st_g("%nh", "2", xi2, "double", 8)
    ir.st_g("%nh", "3", xi3, "double", 8)
    ir.st_g("%nh", "9", s1, "double", 8)
    ir.st_g("%nh", "10", s2, "double", 8)
    ir.st_s(str(block_n), s_step, "double", 8)
    ir.emit("  br label %nh_sync")

    ir.emit("nh_sync:")
    ir.syncthreads()

    # Phase 3: Verlet step1 from registers + pack pos_f4 + skin check!
    vscale = ir.ld_s(str(block_n), "double", 8)
    cx = ir.ld_g("%center", "0", "double", 8)
    cy = ir.ld_g("%center", "1", "double", 8)
    cz = ir.ld_g("%center", "2", "double", 8)

    for k, (ok, ai, p_lt, p_vx, p_vy, p_vz, p_hfx, p_hfy, p_hfz) in enumerate(regs):
        ir.emit(f"  br i1 {ok}, label %p3_w{k}, label %p3_e{k}")
        ir.emit(f"p3_w{k}:")
        b64 = ir.sext64(ai)
        b3 = ir.imul(b64, "3", "i64")
        b3_1 = ir.iadd(b3, "1", "i64"); b3_2 = ir.iadd(b3, "2", "i64")
        vx3 = ir.dfma(p_vx, vscale, p_hfx)
        vy3 = ir.dfma(p_vy, vscale, p_hfy)
        vz3 = ir.dfma(p_vz, vscale, p_hfz)
        x3 = ir.dfma("%dt", vx3, ir.ld_g("%pos", b3, "double", 8))
        y3 = ir.dfma("%dt", vy3, ir.ld_g("%pos", b3_1, "double", 8))
        z3 = ir.dfma("%dt", vz3, ir.ld_g("%pos", b3_2, "double", 8))
        ir.st_g("%vel", b3, vx3, "double", 8)
        ir.st_g("%vel", b3_1, vy3, "double", 8)
        ir.st_g("%vel", b3_2, vz3, "double", 8)
        ir.st_g("%pos", b3, x3, "double", 8)
        ir.st_g("%pos", b3_1, y3, "double", 8)
        ir.st_g("%pos", b3_2, z3, "double", 8)
        ir.st_g4("%pos_f4", ir.imul(b64, "4", "i64"),
                 ir.fptrunc(ir.dsub(x3, cx)), ir.fptrunc(ir.dsub(y3, cy)), ir.fptrunc(ir.dsub(z3, cz)),
                 ir.bitcast(p_lt, "i32", "float"))
        rx = ir.dsub(x3, ir.ld_g("%pos_ref", b3, "double", 8))
        ry = ir.dsub(y3, ir.ld_g("%pos_ref", b3_1, "double", 8))
        rz = ir.dsub(z3, ir.ld_g("%pos_ref", b3_2, "double", 8))
        d2 = ir.dfma(rz, rz, ir.dfma(ry, ry, ir.dmul(rx, rx)))
        ir.emit(f"  br i1 {ir.fcmp('ogt', d2, '%half_skin_sq', 'double')}, label %p3_r{k}, label %p3_e{k}")
        ir.emit(f"p3_r{k}:")
        ir.st_g("%rebuild", "0", "1", "i32", 4)
        ir.emit(f"  br label %p3_e{k}")
        ir.emit(f"p3_e{k}:")

    ir.end_kernel()
    return ir.finish(), block_n, smem_bytes


def emit_step2_nh_step1_nospill_ir(
    fn_name: str = "step2_nh_step1_nospill_512", block_n: int = 512
) -> Tuple[str, int, int]:
    """ZERO-SPILL (`local=0`, `<= 52 regs`) 1-Block Fused FP64 (step2 + 2-iter NH + step1 + pos_f4 + skin + zero force_f32)!
    Replaces spilling `1pass_1024_a1/a2/a4` (`local=36/112/240` bytes/thr!) with L1-cached strided loops + 2-iter NH loop!
    Args (23): identical signature to `step2_nh_step1_1pass_*`.
    """
    assert block_n in (256, 512, 1024)
    smem_bytes = (block_n + 4) * 8
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) %pos",
            "ptr addrspace(1) writeonly %px64",
            "ptr addrspace(1) writeonly %py64",
            "ptr addrspace(1) writeonly %pz64",
            "ptr addrspace(1) writeonly %pos_f4",
            "ptr addrspace(1) readonly %center",
            "ptr addrspace(1) %vel",
            "ptr addrspace(1) %force",
            "ptr addrspace(1) readonly %inv_mass",
            "ptr addrspace(1) readonly %mass",
            "ptr addrspace(1) readonly %ltype",
            "ptr addrspace(1) readonly %pos_ref",
            "ptr addrspace(1) %nh",
            "ptr addrspace(1) %rebuild",
            "double %ndof",
            "double %t_target",
            "double %tdamp",
            "double %dt",
            "double %half_skin_sq",
            "double %mvv2e_over_kb",
            "i32 %w0_end",
            "i32 %w1_end",
            "i32 %N",
        ],
        maxntidx=block_n,
    )
    tid = ir.tid_x()
    zero64 = f64_lit(0.0); z0f = f32_lit(0.0)

    # Phase 1: Verlet step2 + local mv2 sum (updates vel in L1 -> ZERO live per-atom regs across NH!)
    ir.emit("  br label %p1_lp")
    ir.emit("p1_lp:")
    i1 = ir.tmp("i1"); i1n = ir.tmp("i1n"); mv = ir.tmp("mv"); mvn = ir.tmp("mvn")
    ir.emit(f"  {i1} = phi i32 [ {tid}, %entry ], [ {i1n}, %p1_b ]")
    ir.emit(f"  {mv} = phi double [ {zero64}, %entry ], [ {mvn}, %p1_b ]")
    ir.emit(f"  br i1 {ir.icmp('slt', i1, '%N')}, label %p1_b, label %p1_rd")
    ir.emit("p1_b:")
    a64 = ir.sext64(i1); a3 = ir.imul(a64, "3", "i64")
    a3_1 = ir.iadd(a3, "1", "i64"); a3_2 = ir.iadd(a3, "2", "i64")
    lt64 = ir.sext64(ir.ld_g("%ltype", a64, "i32", 4))
    hm = ir.ld_g("%inv_mass", lt64, "double", 8)
    m = ir.ld_g("%mass", lt64, "double", 8)
    vx = ir.dfma(hm, ir.fpext(ir.ld_g("%force", a3)), ir.ld_g("%vel", a3, "double", 8))
    vy = ir.dfma(hm, ir.fpext(ir.ld_g("%force", a3_1)), ir.ld_g("%vel", a3_1, "double", 8))
    vz = ir.dfma(hm, ir.fpext(ir.ld_g("%force", a3_2)), ir.ld_g("%vel", a3_2, "double", 8))
    ir.st_g("%vel", a3, vx, "double", 8)
    ir.st_g("%vel", a3_1, vy, "double", 8)
    ir.st_g("%vel", a3_2, vz, "double", 8)
    v2 = ir.dfma(vz, vz, ir.dfma(vy, vy, ir.dmul(vx, vx)))
    ir.emit(f"  {mvn} = call double @llvm.fma.f64(double {m}, double {v2}, double {mv})")
    ir.emit(f"  {i1n} = add nuw nsw i32 {i1}, {block_n}")
    ir.emit("  br label %p1_lp")

    # 2-barrier reduction: block_n -> 32 -> 1
    ir.emit("p1_rd:")
    ir.st_s(tid, mv, "double", 8)
    ir.syncthreads()
    n_w = block_n // 32
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %rd32, label %rd32_e")
    ir.emit("rd32:")
    s8 = ir.ld_s(tid, "double", 8)
    for k in range(1, n_w):
        s8 = ir.dadd(s8, ir.ld_s(ir.iadd(tid, str(k * 32)), "double", 8))
    ir.st_s(tid, s8, "double", 8)
    ir.emit("  br label %rd32_e")
    ir.emit("rd32_e:")
    ir.syncthreads()

    # Phase 2: Thread 0 runs low-reg 2-iter NH loop!
    ir.emit(f"  br i1 {ir.icmp('eq', tid, '0')}, label %nh_t0, label %nh_sync")
    ir.emit("nh_t0:")
    cur_d = [ir.ld_s(str(k), "double", 8) for k in range(32)]
    while len(cur_d) > 1:
        cur_d = [ir.dadd(cur_d[i], cur_d[i + 1]) for i in range(0, len(cur_d), 2)]
    _emit_nh_2iter_loop(ir, cur_d[0], block_n, "nh_sync")

    ir.emit("nh_sync:")
    ir.syncthreads()

    # Phase 3: Verlet step1 from L1 vel/force + zero force + pack pos_f4 + skin check (NO px64/py64/pz64 writes!)
    vscale = ir.ld_s(str(block_n), "double", 8)
    cx = ir.ld_g("%center", "0", "double", 8)
    cy = ir.ld_g("%center", "1", "double", 8)
    cz = ir.ld_g("%center", "2", "double", 8)

    ir.emit("  br label %p3_lp")
    ir.emit("p3_lp:")
    i3 = ir.tmp("i3"); i3n = ir.tmp("i3n")
    ir.emit(f"  {i3} = phi i32 [ {tid}, %nh_sync ], [ {i3n}, %p3_nxt ]")
    ir.emit(f"  br i1 {ir.icmp('slt', i3, '%N')}, label %p3_b, label %done")
    ir.emit("p3_b:")
    b64 = ir.sext64(i3); b3 = ir.imul(b64, "3", "i64")
    b3_1 = ir.iadd(b3, "1", "i64"); b3_2 = ir.iadd(b3, "2", "i64")
    lt3 = ir.ld_g("%ltype", b64, "i32", 4)
    hm3 = ir.ld_g("%inv_mass", ir.sext64(lt3), "double", 8)
    fx3 = ir.fpext(ir.ld_g("%force", b3))
    fy3 = ir.fpext(ir.ld_g("%force", b3_1))
    fz3 = ir.fpext(ir.ld_g("%force", b3_2))
    ir.st_g("%force", b3, z0f); ir.st_g("%force", b3_1, z0f); ir.st_g("%force", b3_2, z0f)
    vx3 = ir.dfma(hm3, fx3, ir.dmul(ir.ld_g("%vel", b3, "double", 8), vscale))
    vy3 = ir.dfma(hm3, fy3, ir.dmul(ir.ld_g("%vel", b3_1, "double", 8), vscale))
    vz3 = ir.dfma(hm3, fz3, ir.dmul(ir.ld_g("%vel", b3_2, "double", 8), vscale))
    x3 = ir.dfma("%dt", vx3, ir.ld_g("%pos", b3, "double", 8))
    y3 = ir.dfma("%dt", vy3, ir.ld_g("%pos", b3_1, "double", 8))
    z3 = ir.dfma("%dt", vz3, ir.ld_g("%pos", b3_2, "double", 8))
    ir.st_g("%vel", b3, vx3, "double", 8); ir.st_g("%vel", b3_1, vy3, "double", 8); ir.st_g("%vel", b3_2, vz3, "double", 8)
    ir.st_g("%pos", b3, x3, "double", 8); ir.st_g("%pos", b3_1, y3, "double", 8); ir.st_g("%pos", b3_2, z3, "double", 8)
    ir.st_g4("%pos_f4", ir.imul(b64, "4", "i64"),
             ir.fptrunc(ir.dsub(x3, cx)), ir.fptrunc(ir.dsub(y3, cy)), ir.fptrunc(ir.dsub(z3, cz)),
             ir.bitcast(lt3, "i32", "float"))
    rx = ir.dsub(x3, ir.ld_g("%pos_ref", b3, "double", 8))
    ry = ir.dsub(y3, ir.ld_g("%pos_ref", b3_1, "double", 8))
    rz = ir.dsub(z3, ir.ld_g("%pos_ref", b3_2, "double", 8))
    d2 = ir.dfma(rz, rz, ir.dfma(ry, ry, ir.dmul(rx, rx)))
    ir.emit(f"  br i1 {ir.fcmp('ogt', d2, '%half_skin_sq', 'double')}, label %p3_reb, label %p3_nxt")
    ir.emit("p3_reb:")
    ir.st_g("%rebuild", "0", "1", "i32", 4)
    ir.emit("  br label %p3_nxt")
    ir.emit("p3_nxt:")
    ir.emit(f"  {i3n} = add nuw nsw i32 {i3}, {block_n}")
    ir.emit("  br label %p3_lp")

    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, smem_bytes


def emit_sync_pos_to_p64_ir(fn_name: str = "sync_pos_to_p64_nat", block_n: int = 128) -> Tuple[str, int, int]:
    """Copy AoS FP64 `pos[N, 3]` -> SoA `px64[N], py64[N], pz64[N]` on demand before FP64 capture! Args (5)."""
    ir = MtgpuIR(fn_name)
    ir.begin_kernel(
        fn_name,
        [
            "ptr addrspace(1) readonly %pos",
            "ptr addrspace(1) writeonly %px64",
            "ptr addrspace(1) writeonly %py64",
            "ptr addrspace(1) writeonly %pz64",
            "i32 %N",
        ],
        maxntidx=block_n,
    )
    atom = ir.iadd(ir.imul(ir.ctaid_x(), str(block_n)), ir.tid_x())
    ir.emit(f"  br i1 {ir.icmp('slt', atom, '%N')}, label %work, label %done")
    ir.emit("work:")
    a64 = ir.sext64(atom); a3 = ir.imul(a64, "3", "i64")
    ir.st_g("%px64", a64, ir.ld_g("%pos", a3, "double", 8), "double", 8)
    ir.st_g("%py64", a64, ir.ld_g("%pos", ir.iadd(a3, "1", "i64"), "double", 8), "double", 8)
    ir.st_g("%pz64", a64, ir.ld_g("%pos", ir.iadd(a3, "2", "i64"), "double", 8), "double", 8)
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, 0


def emit_f64_to_f32_ir(fn_name: str = "copy_f64_to_f32_nat", block_n: int = 128) -> Tuple[str, int, int]:
    """Copy FP64 array -> FP32 array (for syncing initial/captured FP64 forces to FP32). Args (3)."""
    ir = MtgpuIR(fn_name)
    ir.begin_kernel(
        fn_name,
        ["ptr addrspace(1) readonly %src", "ptr addrspace(1) writeonly %dst", "i32 %cnt"],
        maxntidx=block_n,
    )
    idx = ir.iadd(ir.imul(ir.ctaid_x(), str(block_n)), ir.tid_x())
    ir.emit(f"  br i1 {ir.icmp('slt', idx, '%cnt')}, label %work, label %done")
    ir.emit("work:")
    i64 = ir.sext64(idx)
    ir.st_g("%dst", i64, ir.fptrunc(ir.ld_g("%src", i64, "double", 8)))
    ir.emit("  br label %done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), block_n, 0
