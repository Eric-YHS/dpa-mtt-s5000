#!/usr/bin/env python3
"""Stage-1 v6 Production MTGPU LLVM IR Emitters for DPA4C-Nano MTT S5000 Training Engine.

100% self-contained (zero dependency on `scratch/`), 0B local memory spill across all kernels:
  1. `emit_tr_m2_v6`:       `m2_p21` + `b0_st` inv_std prescale + 3x `_b222_B` hidden in `pb2` Warp 4 (52r, 0B spill)
  2. `emit_tr_m4_bp4s`:     `m4_p21` + `rb0_st` inv_std prescale + single-pass `bp4` SMEM[480..499] (80r, 0B spill)
  3. `emit_tr_m4_w3p20`:    `m4_bp4s` + 7x `_b222_B` hidden in `pb2` Warp 4 + 20-lane parallel `bp4` in `pd1_w3`
                            (eliminates entire `pbp_s` stage & barrier, 80r, 0B spill)
  4. `emit_tr_k6_2st`:      2-barrier 512t `k6` (eliminates Stage 0 & `lt_sync`, direct L1 `pf[sc]` load + parallel
                            `theta[0..975]` / `inv_f[0..15]` preload, 59r, 0B spill)
  5. `emit_tr_k6_2st_256`:  2-barrier 256t (8-warp, 2x occupancy) `k6` for small/medium `Eh` (`H in {2, 4}`, 59r/75r, 0B spill)
  6. `emit_tr_m2k4m4_n1`:   1-block zero-`gbar` SMEM-persistent fused `m2_v6 -> k4(768t) -> m4_w3p20` for `N == 1, B == 1`
                            (eliminates 2 kernel launches, global `ro_cache` round-trip, and `m4` `pa_const` reloads)
"""
from __future__ import annotations

import re
from typing import Tuple

from mtgpu_ir import MTGPU_DATALAYOUT, MtgpuIR, f32_lit
from emit_readout_mubin import (
    INV_NEG_S5,
    INV_NEG_S5_S2,
    INV_S2,
    INV_S6,
    S2,
    S3,
    _b222_B_ir,
)
from emit_train_part1 import (
    HEC_DG,
    HEC_DRBF,
    HEC_G,
    HEC_RBF,
    emit_tr_k4_atom_force_v,
)
from emit_train_v5 import (
    _extract_body_and_decls,
    emit_tr_m2_p21,
    emit_tr_m4_p21,
)


def _patch_m2_prescale(ir_txt: str) -> str:
    """Multiply `b0_s_v` by `inv_std[c_ch]` once at `b0_st` and remove redundant Phase D `inv_std` loads/fmuls."""
    m = re.search(
        r"b0_st:\n  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 (%\S+)\n  store float (%\S+), ptr addrspace\(3\) \1, align 4\n",
        ir_txt,
    )
    assert m, "b0_st not found in m2_p21"
    p0, cch, val = m.groups()
    repl = (
        f"b0_st:\n"
        f"  %ps2_i = add nuw nsw i32 5422, {cch}\n"
        f"  %ps2_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %ps2_i\n"
        f"  %ps2_is = load float, ptr addrspace(3) %ps2_p, align 4\n"
        f"  %ps2_v = fmul float {val}, %ps2_is\n"
        f"  {p0} = getelementptr float, ptr addrspace(3) @global_smem, i32 {cch}\n"
        f"  store float %ps2_v, ptr addrspace(3) {p0}, align 4\n"
    )
    ir_txt = ir_txt[:m.start()] + repl + ir_txt[m.end():]
    p_pd = ir_txt.index("pd_s0:\n")
    head, tail = ir_txt[:p_pd], ir_txt[p_pd:]
    tail = re.sub(
        r"  (%\S+) = add i32 5422, (%\S+|\d+)\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 \1\n"
        r"  (%\S+) = load float, ptr addrspace\(3\) \3, align 4\n"
        r"  (%\S+) = fmul float (%\S+), \4\n",
        r"  \5 = fadd float \6, 0x0000000000000000\n",
        tail,
    )
    tail = re.sub(
        r"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 (54[2-8]\d|549[01])\n"
        r"  (%\S+) = load float, ptr addrspace\(3\) \1, align 4\n"
        r"  (%\S+) = fmul float (%\S+), \3\n",
        r"  \4 = fadd float \5, 0x0000000000000000\n",
        tail,
    )
    return head + tail


def emit_tr_m2_v6(fn_name: str = "tr_m2_v6") -> Tuple[str, int, int]:
    """`m2_p21` + `b0_st` prescale + move 3x `_b222_B` from `pd1_w3` into idle Warp 4 (`tid 128..130`) of `pb2` (SMEM[6016..6030])."""
    ir_txt, bx, _ = emit_tr_m2_p21(fn_name)
    ir_txt = _patch_m2_prescale(ir_txt)
    smem_bytes = 6032 * 4  # +16 floats (64B) for persistent _b222_B[6016..6030]

    sub = MtgpuIR("m2b2")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("m2b2", [], maxntidx=768)
    sub._id = 90000
    bk = sub.isub("%tid_pb2b", "128")
    sub.emit(f"  br i1 {sub.icmp('ult', bk, '3')}, label %pb2_b3, label %pb2_s\npb2_b3:")
    p_s = [sub.ld_s_const(5544 + m) for m in range(5)]
    q_s = [sub.ld_s_const(5549 + m) for m in range(5)]
    bu = [sub.sel(sub.icmp("eq", bk, "2"), q_s[m], p_s[m]) for m in range(5)]
    bv = [sub.sel(sub.icmp("eq", bk, "0"), p_s[m], q_s[m]) for m in range(5)]
    rb_b = _b222_B_ir(sub, bu, bv)
    bo_b = sub.iadd("6016", sub.imul(bk, "5"))
    for m in range(5):
        sub.st_s(bo_b if m == 0 else sub.iadd(bo_b, str(m)), rb_b[m])
    sub.emit("  br label %pb2_s")
    sub.end_kernel()
    b2_snip = "\n".join(sub.finish().split("entry:\n")[1].split("\n  ret void")[0].splitlines())

    tid_v = [l.split("=")[0].strip() for l in ir_txt.splitlines() if "= tail call" in l and "sreg.tid.x()" in l][0]
    b2_snip = b2_snip.replace("%tid_pb2b", tid_v)

    lines = ir_txt.splitlines()
    patched_pb2 = False
    for i, l in enumerate(lines):
        if "label %pb2, label %pb2_s" in l:
            assert f"icmp ult i32 {tid_v}, 128" in lines[i - 1], f"unexpected pb2 chk: {lines[i-1]}"
            lines[i - 1] = lines[i - 1].replace("128", "160")
            patched_pb2 = True
            break
    assert patched_pb2

    patched_hi = False
    for i, l in enumerate(lines):
        if l.strip() == "pb2_w3:":
            lines[i] = (
                f"pb2_w3:\n"
                f"  %pb2_isw3 = icmp ult i32 {tid_v}, 128\n"
                f"  br i1 %pb2_isw3, label %pb2_w3_go, label %pb2_w4\n"
                f"pb2_w4:\n{b2_snip}\npb2_w3_go:"
            )
            patched_hi = True
            break
    assert patched_hi

    patched_pd1 = False
    for i, l in enumerate(lines):
        if l.strip() == "pd1_w3:":
            j = i + 1
            while j < len(lines) and lines[j].strip() != "pd1_w4:":
                j += 1
            lines[i:j] = ["pd1_w3:", "  br label %pd1_s"]
            patched_pd1 = True
            break
    assert patched_pd1

    ir_out = "\n".join(lines) + "\n"
    idx_x2 = ir_out.index("pd2_x2:")
    head, tail = ir_out[:idx_x2], ir_out[idx_x2:]
    for old_o, new_o in (("286", "6016"), ("291", "6021"), ("296", "6026")):
        assert f"add i32 {old_o}," in tail, f"missing offset {old_o} in pd2_x2"
        tail = tail.replace(f"add i32 {old_o},", f"add i32 {new_o},")
    return head + tail, bx, smem_bytes


def emit_tr_m4_bp4s(fn_name: str = "tr_m4_bp4s") -> Tuple[str, int, int]:
    """Optimized 768t `m4` with `rb0_st` prescale + single-pass `bp4` in SMEM[480..499] (80r, 0B spill)."""
    smem_bytes = 6656 * 4
    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %wT",
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %src",
        "ptr addrspace(1) readonly %inv_r", "ptr addrspace(1) readonly %u",
        "ptr addrspace(1) readonly %chi", "ptr addrspace(1) readonly %dchi_dr",
        "ptr addrspace(1) readonly %b2", "ptr addrspace(1) readonly %ephi",
        "ptr addrspace(1) readonly %v", "ptr addrspace(1) readonly %moments",
        "ptr addrspace(1) readonly %inv0", "ptr addrspace(1) readonly %invp",
        "ptr addrspace(1) readonly %inv_std", "ptr addrspace(1) readonly %fc",
        "ptr addrspace(1) readonly %scalars", "ptr addrspace(1) writeonly %desc_dot",
        "ptr addrspace(1) writeonly %dfc", "ptr addrspace(1) writeonly %bm",
        "ptr addrspace(1) writeonly %bmd", "ptr addrspace(1) %ro_acc",
        "ptr addrspace(1) readonly %ltype", "i32 %N", "i32 %E", "i32 %N_frame",
        "ptr addrspace(1) readonly %y_atom", "ptr addrspace(1) readonly %e_tgts", "float %pe",
        "ptr addrspace(1) readonly %ro_cache",
    ], maxntidx=768)

    base_ir, _, _ = emit_tr_m4_p21("tr_m4_base")
    p_ent = base_ir.index("entry:\n") + len("entry:\n")
    p_cut = base_ir.index("pd_s0:\n  tail call void @llvm.musa.syncthreads.lm()\n") + len("pd_s0:\n  tail call void @llvm.musa.syncthreads.lm()\n")
    prefix_ir = base_ir[p_ent:p_cut]

    tid = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", prefix_ir).group(1)
    atom = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)", prefix_ir).group(1)
    a64 = re.search(rf"  (%\S+) = sext i32 {re.escape(atom)} to i64", prefix_ir).group(1)
    a40 = re.search(rf"  (%\S+) = mul (?:nuw )?(?:nsw )?i64 {re.escape(a64)}, 40", prefix_ir).group(1)

    m_rb0 = re.search(
        r"rb0_st:\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 (%\S+)\n"
        r"  store float (%\S+), ptr addrspace\(3\) \1, align 4\n"
        r"  (%\S+) = add (?:nuw nsw )?i32 96, \2\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(3\) @global_smem, i32 \4\n"
        r"  store float (%\S+), ptr addrspace\(3\) \5, align 4\n",
        prefix_ir,
    )
    assert m_rb0, "rb0_st pattern not found in m4_p21"
    p0, cch, va, i1, p1, vb = m_rb0.groups()
    repl_rb0 = (
        f"rb0_st:\n"
        f"  %ps_i = add nuw nsw i32 5640, {cch}\n"
        f"  %ps_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %ps_i\n"
        f"  %ps_is = load float, ptr addrspace(3) %ps_p, align 4\n"
        f"  %ps_va = fmul float {va}, %ps_is\n"
        f"  %ps_vb = fmul float {vb}, %ps_is\n"
        f"  {p0} = getelementptr float, ptr addrspace(3) @global_smem, i32 {cch}\n"
        f"  store float %ps_va, ptr addrspace(3) {p0}, align 4\n"
        f"  {i1} = add nuw nsw i32 96, {cch}\n"
        f"  {p1} = getelementptr float, ptr addrspace(3) @global_smem, i32 {i1}\n"
        f"  store float %ps_vb, ptr addrspace(3) {p1}, align 4\n"
    )
    prefix_ir = prefix_ir[:m_rb0.start()] + repl_rb0 + prefix_ir[m_rb0.end():]

    ir._id = 50000
    ir.emit(prefix_ir.rstrip("\n"))

    zero = f32_lit(0.0); s3l = f32_lit(S3)
    def ld_ms_dyn(ch_i): return ir.ld_s(ir.iadd("5710", ch_i))
    def ld_mds_dyn(ch_i): return ir.ld_s(ir.iadd("5750", ch_i))
    def ld_bds_c(is_d, col): return ir.ld_s_const((96 if is_d else 0) + col)
    def ld_bds_dyn(is_d, col_i): return ir.ld_s(ir.iadd("96", col_i) if is_d else col_i)

    def st_roag_dyn(ch_i, val):
        p = ir.tmp("rop"); old = ir.tmp("roo")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) %ro_acc, i64 {ir.zext64(ch_i)}\n  {old} = atomicrmw fadd ptr addrspace(1) {p}, float {val} monotonic, align 4")

    def st_bm_dyn(ptr, ch_i, val): ir.st_g(ptr, ir.iadd(a40, ir.zext64(ch_i), "i64"), val)
    tri_cols = ((0, 1, 2, 3), (1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    def load_sym_row_c(c_v, is_d, off0, diag_sc, off_sc, step=1, dyn_off=""):
        i0 = ir.icmp("eq", c_v, "0"); i1 = ir.icmp("eq", c_v, "1"); i2 = ir.icmp("eq", c_v, "2")
        row = []
        for col in range(4):
            ks_t = tri_cols[col]
            col_idx = ir.sel(i0, str(off0 + ks_t[0] * step), ir.sel(i1, str(off0 + ks_t[1] * step), ir.sel(i2, str(off0 + ks_t[2] * step), str(off0 + ks_t[3] * step), "i32"), "i32"), "i32")
            if dyn_off: col_idx = ir.iadd(col_idx, dyn_off)
            sc = ir.sel(i0, diag_sc if col == 0 else off_sc, ir.sel(i1, diag_sc if col == 1 else off_sc, ir.sel(i2, diag_sc if col == 2 else off_sc, diag_sc if col == 3 else off_sc)))
            row.append(ir.fmul(sc, ld_bds_dyn(is_d, col_idx)))
        return row
    def q_to_p(M00, M11, M22, M01, M12, M02):
        return [ir.fmul(M01, f32_lit(INV_S2)), ir.fmul(M12, f32_lit(INV_S2)),
                ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
                ir.fmul(M02, f32_lit(INV_S2)), ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2))]

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '192')}, label %pd1, label %pd1_s\npd1:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pd1_lo, label %pd1_hi\npd1_lo:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pd1_w01, label %pd1_w2\npd1_w01:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pd1_w0, label %pd1_w1")

    ir.emit("pd1_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '8')}, label %pd1_s0, label %pd1_s\npd1_s0:")
    inv0_d0 = ir.ld_s_const(5814); inv0_dd0 = ir.ld_s_const(5894)
    lt_m4 = ir.ld_g("%ltype", a64, "i32", 4)
    st_roag_dyn(ir.iadd("40", ir.iadd(ir.ishl(lt_m4, "3"), tid)), ld_bds_dyn(False, ir.iadd("62", tid)))
    bx0 = ld_bds_dyn(False, tid); bx0d = ld_bds_dyn(True, tid)
    st_bm_dyn("%bm", tid, ir.fma(bx0, inv0_d0, ir.fmul(bx0d, inv0_dd0))); st_bm_dyn("%bmd", tid, ir.fmul(bx0d, inv0_d0))
    ir.emit("  br label %pd1_s")

    ir.emit("pd1_w1:")
    t1 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', t1, '12')}, label %pd1_g1, label %pd1_s\npd1_g1:")
    mg1 = ir.ilshr(t1, "2"); cg1 = ir.iand(t1, "3"); m4g = ir.ishl(mg1, "2")
    a1_m = [ir.ld_s(ir.iadd(str(5792 + j), m4g)) for j in range(4)]; a1d_m = [ir.ld_s(ir.iadd(str(5872 + j), m4g)) for j in range(4)]
    S1_r = load_sym_row_c(cg1, False, 8, f32_lit(2.0), f32_lit(S2), 1); S1d_r = load_sym_row_c(cg1, True, 8, f32_lit(2.0), f32_lit(S2), 1)
    ir.st_s(ir.iadd("192", t1), ir.fadd(ir.dot4(a1_m, S1_r), ir.dot4(a1d_m, S1d_r))); ir.st_s(ir.iadd("204", t1), ir.dot4(a1_m, S1d_r))
    ir.emit("  br label %pd1_s")

    ir.emit("pd1_w2:")
    t2 = ir.isub(tid, "64"); t2_ok = ir.icmp("ult", t2, "24")
    t2s = ir.sel(t2_ok, t2, "0", "i32")
    pi_d = ir.ilshr(ir.imul(t2s, "11"), "5"); m_d = ir.isub(t2s, ir.imul(pi_d, "3"))
    bi_d = ir.ilshr(pi_d, "2"); ci_d = ir.iand(pi_d, "3"); is_b0_2 = ir.icmp("eq", bi_d, "0")
    Cm_r = load_sym_row_c(ci_d, False, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, bi_d)
    Cmd_r = load_sym_row_c(ci_d, True, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, bi_d)
    dqc = ir.fmul(f32_lit(2.0), ld_bds_dyn(False, ir.iadd("52", pi_d))); dqdc = ir.fmul(f32_lit(2.0), ld_bds_dyn(True, ir.iadd("52", pi_d)))
    qm = ir.ld_s(ir.iadd("5848", t2s)); qdm = ir.ld_s(ir.iadd("5930", t2s)); m4p = ir.ishl(m_d, "2")
    a1_r = [ir.ld_s(ir.iadd(str(5792 + j), m4p)) for j in range(4)]; a1d_r = [ir.ld_s(ir.iadd(str(5872 + j), m4p)) for j in range(4)]
    cm_v = ir.dot4(Cm_r, a1_r); cdm_v = ir.dot4(Cmd_r, a1_r); cmd_v = ir.dot4(Cmd_r, a1d_r)
    tv_my = ir.fma(dqdc, qdm, ir.fma(dqc, qm, ir.fadd(cm_v, cmd_v)))
    tdv_my = ir.fma(dqdc, qm, cdm_v)
    p3_lane = ir.imul(pi_d, "3")
    tx_v = ir.shfl_idx_f32(tv_my, p3_lane); ty_v = ir.shfl_idx_f32(tv_my, ir.iadd(p3_lane, "1")); tz_v = ir.shfl_idx_f32(tv_my, ir.iadd(p3_lane, "2"))
    tdx_v = ir.shfl_idx_f32(tdv_my, p3_lane); tdy_v = ir.shfl_idx_f32(tdv_my, ir.iadd(p3_lane, "1")); tdz_v = ir.shfl_idx_f32(tdv_my, ir.iadd(p3_lane, "2"))
    ir.emit(f"  br i1 {t2_ok}, label %pd1_w2st, label %pd1_s\npd1_w2st:")
    qb2 = ir.sel(is_b0_2, "5836", "5842", "i32"); qdb2 = ir.sel(is_b0_2, "5918", "5924", "i32")
    is_m0 = ir.icmp("eq", m_d, "0"); is_m1 = ir.icmp("eq", m_d, "1")
    o0 = ir.sel(is_m0, "0", ir.sel(is_m1, "3", "5", "i32"), "i32")
    o1 = ir.sel(is_m0, "3", ir.sel(is_m1, "1", "4", "i32"), "i32")
    o2 = ir.sel(is_m0, "5", ir.sel(is_m1, "4", "2", "i32"), "i32")
    qr0 = ir.ld_s(ir.iadd(qb2, o0)); qr1 = ir.ld_s(ir.iadd(qb2, o1)); qr2 = ir.ld_s(ir.iadd(qb2, o2))
    qdr0 = ir.ld_s(ir.iadd(qdb2, o0)); qdr1 = ir.ld_s(ir.iadd(qdb2, o1)); qdr2 = ir.ld_s(ir.iadd(qdb2, o2))
    mc_o = ir.iadd(ir.ishl(m_d, "2"), ci_d)
    ir.st_s(ir.iadd(ir.sel(is_b0_2, "216", "240", "i32"), mc_o), ir.fadd(ir.dot3(qr0, qr1, qr2, tx_v, ty_v, tz_v), ir.dot3(qdr0, qdr1, qdr2, tdx_v, tdy_v, tdz_v)))
    ir.st_s(ir.iadd(ir.sel(is_b0_2, "228", "252", "i32"), mc_o), ir.dot3(qr0, qr1, qr2, tdx_v, tdy_v, tdz_v))
    ir.emit("  br label %pd1_s")

    ir.emit("pd1_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %pd1_w3, label %pd1_w45")

    ir.emit("pd1_w3:")
    t3 = ir.isub(tid, "96"); t3s = ir.iand(t3, "15")
    is_du3 = ir.icmp("uge", t3s, "8"); b3_q = ir.iand(ir.ilshr(t3s, "2"), "1"); c3_q = ir.iand(t3s, "3")
    pi3_q = ir.iadd(ir.ishl(b3_q, "2"), c3_q)
    Cm3 = load_sym_row_c(c3_q, False, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, b3_q)
    Cmd3 = load_sym_row_c(c3_q, True, 28, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2), 2, b3_q)
    dqc3 = ir.fmul(f32_lit(2.0), ld_bds_dyn(False, ir.iadd("52", pi3_q))); dqdc3 = ir.fmul(f32_lit(2.0), ld_bds_dyn(True, ir.iadd("52", pi3_q)))
    p3_q = ir.imul(pi3_q, "3")
    uvs = []; wvs = []
    for m in range(3):
        a1_m3 = [ir.ld_s_const(5792 + m * 4 + j) for j in range(4)]
        a1d_m3 = [ir.ld_s_const(5872 + m * 4 + j) for j in range(4)]
        qm3 = ir.ld_s(ir.iadd("5848", p3_q if m == 0 else ir.iadd(p3_q, str(m))))
        qdm3 = ir.ld_s(ir.iadd("5930", p3_q if m == 0 else ir.iadd(p3_q, str(m))))
        cm3 = ir.dot4(Cm3, a1_m3); cdm3 = ir.dot4(Cmd3, a1_m3); cmd3 = ir.dot4(Cmd3, a1d_m3)
        wm3 = ir.fmul(dqdc3, qm3)
        u_pri = ir.fma(dqdc3, qdm3, ir.fma(dqc3, qm3, ir.fma(f32_lit(0.5), cm3, cmd3)))
        u_du = ir.fma(f32_lit(0.5), cdm3, wm3)
        uvs.append(ir.sel(is_du3, u_du, u_pri))
        wvs.append(ir.sel(is_du3, zero, wm3))
    ax3 = ir.ld_s(ir.iadd("5792", c3_q)); ay3 = ir.ld_s(ir.iadd("5796", c3_q)); az3 = ir.ld_s(ir.iadd("5800", c3_q))
    adx3 = ir.ld_s(ir.iadd("5872", c3_q)); ady3 = ir.ld_s(ir.iadd("5876", c3_q)); adz3 = ir.ld_s(ir.iadd("5880", c3_q))
    s00 = ir.fma(wvs[0], adx3, ir.fmul(uvs[0], ax3)); s11 = ir.fma(wvs[1], ady3, ir.fmul(uvs[1], ay3)); s22 = ir.fma(wvs[2], adz3, ir.fmul(uvs[2], az3))
    s01 = ir.fma(wvs[0], ady3, ir.fma(wvs[1], adx3, ir.fma(uvs[0], ay3, ir.fmul(uvs[1], ax3))))
    s12 = ir.fma(wvs[1], adz3, ir.fma(wvs[2], ady3, ir.fma(uvs[1], az3, ir.fmul(uvs[2], ay3))))
    s02 = ir.fma(wvs[0], adz3, ir.fma(wvs[2], adx3, ir.fma(uvs[0], az3, ir.fmul(uvs[2], ax3))))
    S00 = ir.shfl_sum4(s00); S11 = ir.shfl_sum4(s11); S22 = ir.shfl_sum4(s22)
    S01 = ir.shfl_sum4(s01); S12 = ir.shfl_sum4(s12); S02 = ir.shfl_sum4(s02)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('ult', t3, '16'), ir.icmp('eq', c3_q, '0'), 'i1')}, label %pd1_w3st, label %pd1_s\npd1_w3st:")
    vp5 = q_to_p(S00, S11, S22, S01, S12, S02)
    vp_dst = ir.iadd("460", ir.imul(ir.ilshr(t3, "2"), "5"))
    for m in range(5): ir.st_s(vp_dst if m == 0 else ir.iadd(vp_dst, str(m)), vp5[m])
    ir.emit("  br label %pd1_s")

    ir.emit("pd1_w45:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '160')}, label %pd1_w4, label %pd1_w5\npd1_w4:")
    bk = ir.isub(tid, "128")
    ir.emit(f"  br i1 {ir.icmp('ult', bk, '7')}, label %pd1_b7, label %pd1_s\npd1_b7:")
    p_s = [ir.ld_s_const(5804 + m) for m in range(5)]; q_s = [ir.ld_s_const(5809 + m) for m in range(5)]
    pd_s = [ir.ld_s_const(5884 + m) for m in range(5)]; qd_s = [ir.ld_s_const(5889 + m) for m in range(5)]
    bu = [ir.sel(ir.ior(ir.icmp("eq", bk, "3"), ir.icmp("eq", bk, "4"), "i1"), pd_s[m], ir.sel(ir.ior(ir.icmp("eq", bk, "2"), ir.icmp("eq", bk, "6"), "i1"), q_s[m], p_s[m])) for m in range(5)]
    bv = [ir.sel(ir.icmp("uge", bk, "5"), qd_s[m], ir.sel(ir.ior(ir.icmp("eq", bk, "0"), ir.icmp("eq", bk, "3"), "i1"), p_s[m], q_s[m])) for m in range(5)]
    res_b = _b222_B_ir(ir, bu, bv); b_dst = ir.iadd("384", ir.imul(bk, "5"))
    for m in range(5): ir.st_s(b_dst if m == 0 else ir.iadd(b_dst, str(m)), res_b[m])
    ir.emit("  br label %pd1_s\npd1_w5:")
    t5 = ir.isub(tid, "160")
    ir.emit(f"  br i1 {ir.icmp('ult', t5, '20')}, label %pd1_s2d, label %pd1_s\npd1_s2d:")
    mi5 = ir.ilshr(t5, "2"); ci5 = ir.iand(t5, "3"); m4_5 = ir.ishl(mi5, "2")
    a2_5 = [ir.ld_s(ir.iadd(str(5816 + j), m4_5)) for j in range(4)]; a2d_5 = [ir.ld_s(ir.iadd(str(5898 + j), m4_5)) for j in range(4)]
    S2_5 = load_sym_row_c(ci5, False, 18, f32_lit(2.0), f32_lit(S2), 1); S2d_5 = load_sym_row_c(ci5, True, 18, f32_lit(2.0), f32_lit(S2), 1)
    ir.st_s(ir.iadd("420", t5), ir.fadd(ir.dot4(a2_5, S2_5), ir.dot4(a2d_5, S2d_5))); ir.st_s(ir.iadd("440", t5), ir.dot4(a2_5, S2d_5))
    ir.emit("  br label %pd1_s")

    ir.emit("pd1_s:")
    ir.syncthreads()

    def compute_bp4(mi_i):
        ppm = ir.ld_s(ir.iadd("384", mi_i)); pqm = ir.ld_s(ir.iadd("389", mi_i)); qqm = ir.ld_s(ir.iadd("394", mi_i))
        pdpm = ir.ld_s(ir.iadd("399", mi_i)); pdqm = ir.ld_s(ir.iadd("404", mi_i)); pqdm = ir.ld_s(ir.iadd("409", mi_i)); qqdm = ir.ld_s(ir.iadd("414", mi_i))
        db0 = ld_bds_c(False, 48); db1 = ir.fmul(s3l, ld_bds_c(False, 49)); db2 = ir.fmul(s3l, ld_bds_c(False, 50)); db3 = ld_bds_c(False, 51)
        db0d = ld_bds_c(True, 48); db1d = ir.fmul(s3l, ld_bds_c(True, 49)); db2d = ir.fmul(s3l, ld_bds_c(True, 50)); db3d = ld_bds_c(True, 51)
        pdq_s = ir.fadd(pdqm, pqdm)
        ex_p = ir.fma(ir.fmul(f32_lit(2.0), db2d), qqdm, ir.fma(ir.fmul(f32_lit(2.0), db1d), pdq_s, ir.fmul(ir.fmul(f32_lit(6.0), db0d), pdpm)))
        ex_q = ir.fma(ir.fmul(f32_lit(6.0), db3d), qqdm, ir.fma(ir.fmul(f32_lit(2.0), db2d), pdq_s, ir.fmul(ir.fmul(f32_lit(2.0), db1d), pdpm)))
        bp  = ir.fadd(ir.fma(db2, qqm, ir.fma(ir.fmul(f32_lit(2.0), db1), pqm, ir.fma(ir.fmul(f32_lit(3.0), db0), ppm, ir.ld_s(ir.iadd("460", mi_i))))), ex_p)
        bq  = ir.fadd(ir.fma(ir.fmul(f32_lit(3.0), db3), qqm, ir.fma(ir.fmul(f32_lit(2.0), db2), pqm, ir.fma(db1, ppm, ir.ld_s(ir.iadd("465", mi_i))))), ex_q)
        bpd = ir.fma(db2d, qqm, ir.fma(ir.fmul(f32_lit(2.0), db1d), pqm, ir.fma(ir.fmul(f32_lit(3.0), db0d), ppm, ir.ld_s(ir.iadd("470", mi_i)))))
        bqd = ir.fma(ir.fmul(f32_lit(3.0), db3d), qqm, ir.fma(ir.fmul(f32_lit(2.0), db2d), pqm, ir.fma(db1d, ppm, ir.ld_s(ir.iadd("475", mi_i)))))
        return bp, bq, bpd, bqd

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pbp, label %pbp_s\npbp:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pbp_w0, label %pbp_w12\npbp_w0:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '5')}, label %pbp_go, label %pbp_s\npbp_go:")
    bp_s, bq_s, bpd_s, bqd_s = compute_bp4(tid)
    ir.st_s(ir.iadd("480", tid), bp_s); ir.st_s(ir.iadd("485", tid), bq_s)
    ir.st_s(ir.iadd("490", tid), bpd_s); ir.st_s(ir.iadd("495", tid), bqd_s)
    ir.emit("  br label %pbp_s\npbp_w12:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '64')}, label %pbp_w1, label %pbp_w2\npbp_w1:")
    tx1 = ir.isub(tid, "32")
    ir.emit(f"  br i1 {ir.icmp('ult', tx1, '12')}, label %pd2_x1, label %pbp_s\npd2_x1:")
    invp_x1 = ir.ld_s_const(5815); invp_dx1 = ir.ld_s_const(5895)
    mx1 = ir.ilshr(tx1, "2"); cx1 = ir.iand(tx1, "3"); m4x = ir.ishl(mx1, "2")
    bm_v = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(192 + j), m4x)), ir.ld_s(ir.iadd(str(216 + j), m4x))), ir.ld_s(ir.iadd(str(240 + j), m4x))) for j in range(4)]
    bmd_v = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(204 + j), m4x)), ir.ld_s(ir.iadd(str(228 + j), m4x))), ir.ld_s(ir.iadd(str(252 + j), m4x))) for j in range(4)]
    w_row_c = [ir.ld_s(ir.iadd("5600", ir.iadd(ir.ishl(cx1, "2"), str(j)))) for j in range(4)]
    bx1 = ir.dot4(bm_v, w_row_c); bx1d = ir.dot4(bmd_v, w_row_c); ch_o = ir.iadd("8", tx1)
    st_bm_dyn("%bm", ch_o, ir.fma(bx1, invp_x1, ir.fmul(bx1d, invp_dx1))); st_bm_dyn("%bmd", ch_o, ir.fmul(bx1d, invp_x1))
    ir.emit("  br label %pbp_s\npbp_w2:")
    rc = ir.isub(tid, "64")
    ir.emit(f"  br i1 {ir.icmp('ult', rc, '16')}, label %pd2_gw1, label %pbp_s\npd2_gw1:")
    invp_gw = ir.ld_s_const(5815); invp_dgw = ir.ld_s_const(5895); r_g = ir.ilshr(rc, "2"); c_g = ir.iand(rc, "3")
    xr = [ir.fmul(ld_ms_dyn(ir.iadd(str(8 + m * 4), r_g)), invp_gw) for m in range(3)]
    xdr = [ir.fma(ld_mds_dyn(ir.iadd(str(10 + m * 4), r_g)), invp_gw, ir.fmul(ld_ms_dyn(ir.iadd(str(8 + m * 4), r_g)), invp_dgw)) for m in range(3)]
    b1_c = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(192 + m * 4), c_g)), ir.ld_s(ir.iadd(str(216 + m * 4), c_g))), ir.ld_s(ir.iadd(str(240 + m * 4), c_g))) for m in range(3)]
    b1d_c = [ir.fadd(ir.fadd(ir.ld_s(ir.iadd(str(204 + m * 4), c_g)), ir.ld_s(ir.iadd(str(228 + m * 4), c_g))), ir.ld_s(ir.iadd(str(252 + m * 4), c_g))) for m in range(3)]
    st_roag_dyn(rc, ir.fadd(ir.dot3(xr[0], xr[1], xr[2], b1_c[0], b1_c[1], b1_c[2]), ir.dot3(xdr[0], xdr[1], xdr[2], b1d_c[0], b1d_c[1], b1d_c[2])))
    ir.emit("  br label %pbp_s\npbp_s:")
    ir.syncthreads()

    def get_bp4(mi_i):
        return ir.ld_s(ir.iadd("480", mi_i)), ir.ld_s(ir.iadd("485", mi_i)), ir.ld_s(ir.iadd("490", mi_i)), ir.ld_s(ir.iadd("495", mi_i))

    def shfl_sum8(v):
        v = ir.fadd(v, ir.shfl_xor_f32(v, 1)); v = ir.fadd(v, ir.shfl_xor_f32(v, 2)); return ir.fadd(v, ir.shfl_xor_f32(v, 4))

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '224')}, label %pd2, label %done\npd2:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '32')}, label %pd2_w2, label %pd2_hi")
    ir.emit("pd2_w2:")
    t2x_ok = ir.icmp("ult", tid, "20"); t2xs = ir.sel(t2x_ok, tid, "0", "i32")
    mi3 = ir.ilshr(t2xs, "2"); ci3 = ir.iand(t2xs, "3")
    bp3, bq3, bpd3, bqd3 = get_bp4(mi3)
    wp0_3 = ir.ld_s(ir.iadd("5632", ir.ishl(ci3, "1"))); wp1_3 = ir.ld_s(ir.iadd("5633", ir.ishl(ci3, "1")))
    ba2_my = ir.fma(bq3, wp1_3, ir.fma(bp3, wp0_3, ir.ld_s(ir.iadd("420", t2xs))))
    ba2d_my = ir.fma(bqd3, wp1_3, ir.fma(bpd3, wp0_3, ir.ld_s(ir.iadd("440", t2xs))))
    gb4 = ir.iand(t2xs, "28")
    ba2_r = [ir.shfl_idx_f32(ba2_my, gb4 if j == 0 else ir.iadd(gb4, str(j))) for j in range(4)]
    ba2d_r = [ir.shfl_idx_f32(ba2d_my, gb4 if j == 0 else ir.iadd(gb4, str(j))) for j in range(4)]
    ir.emit(f"  br i1 {t2x_ok}, label %pd2_x2st, label %done\npd2_x2st:")
    w2_r = [ir.ld_s(ir.iadd("5616", ir.iadd(ir.ishl(ci3, "2"), str(j)))) for j in range(4)]
    bx2_v = ir.dot4(ba2_r, w2_r); bx2d_v = ir.dot4(ba2d_r, w2_r)
    invp_4 = ir.ld_s_const(5815); invp_d4 = ir.ld_s_const(5895); ch2_4 = ir.iadd("20", tid)
    st_bm_dyn("%bm", ch2_4, ir.fma(bx2_v, invp_4, ir.fmul(bx2d_v, invp_d4))); st_bm_dyn("%bmd", ch2_4, ir.fmul(bx2d_v, invp_4))
    ir.emit("  br label %done\npd2_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '96')}, label %pd2_gwp, label %pd2_gw2\npd2_gwp:")
    tgwp = ir.isub(tid, "32"); twp = ir.ilshr(tgwp, "3"); mi_p = ir.iand(tgwp, "7")
    mp_ok = ir.icmp("ult", mi_p, "5"); mp_s = ir.sel(mp_ok, mi_p, "0", "i32")
    c_wp = ir.ilshr(twp, "1"); b_wp = ir.iand(twp, "1"); is_bw0 = ir.icmp("eq", b_wp, "0")
    bp_p, bq_p, bpd_p, bqd_p = get_bp4(mp_s)
    b_sel = ir.sel(is_bw0, bp_p, bq_p); bd_sel = ir.sel(is_bw0, bpd_p, bqd_p)
    m4_p = ir.ishl(mp_s, "2")
    a2_v = ir.ld_s(ir.iadd("5816", ir.iadd(m4_p, c_wp))); a2d_v = ir.ld_s(ir.iadd("5898", ir.iadd(m4_p, c_wp)))
    term_p = ir.sel(mp_ok, ir.fma(a2d_v, bd_sel, ir.fmul(a2_v, b_sel)), zero)
    sum_p = shfl_sum8(term_p)
    ir.emit(f"  br i1 {ir.icmp('eq', mi_p, '0')}, label %pd2_gwp_st, label %done\npd2_gwp_st:")
    st_roag_dyn(ir.iadd("32", twp), sum_p); ir.emit("  br label %done\npd2_gw2:")
    tgw2 = ir.isub(tid, "96"); tg2 = ir.ilshr(tgw2, "3"); mi_2 = ir.iand(tgw2, "7")
    m2_ok = ir.icmp("ult", mi_2, "5"); m2_s = ir.sel(m2_ok, mi_2, "0", "i32")
    r2 = ir.ilshr(tg2, "2"); c2 = ir.iand(tg2, "3")
    invp_g2 = ir.ld_s_const(5815); invp_dg2 = ir.ld_s_const(5895)
    wp0_g = ir.ld_s(ir.iadd("5632", ir.ishl(c2, "1"))); wp1_g = ir.ld_s(ir.iadd("5633", ir.ishl(c2, "1")))
    bp_2, bq_2, bpd_2, bqd_2 = get_bp4(m2_s)
    m4_2 = ir.ishl(m2_s, "2")
    xm_v = ir.fmul(ld_ms_dyn(ir.iadd("20", ir.iadd(m4_2, r2))), invp_g2)
    xdm_v = ir.fma(ld_mds_dyn(ir.iadd("22", ir.iadd(m4_2, r2))), invp_g2, ir.fmul(ld_ms_dyn(ir.iadd("20", ir.iadd(m4_2, r2))), invp_dg2))
    ba2_mc = ir.fma(bq_2, wp1_g, ir.fma(bp_2, wp0_g, ir.ld_s(ir.iadd("420", ir.iadd(m4_2, c2)))))
    ba2d_mc = ir.fma(bqd_2, wp1_g, ir.fma(bpd_2, wp0_g, ir.ld_s(ir.iadd("440", ir.iadd(m4_2, c2)))))
    term_2 = ir.sel(m2_ok, ir.fma(xdm_v, ba2d_mc, ir.fmul(xm_v, ba2_mc)), zero)
    sum_2 = shfl_sum8(term_2)
    ir.emit(f"  br i1 {ir.icmp('eq', mi_2, '0')}, label %pd2_gw2_st, label %done\npd2_gw2_st:")
    st_roag_dyn(ir.iadd("16", tg2), sum_2); ir.emit("  br label %done\ndone:")
    ir.end_kernel()

    # Merge declarations from base_ir (which prefix_ir uses) into the finished module
    out_ir = ir.finish()
    base_decls = set(l for l in base_ir.splitlines() if l.startswith("declare "))
    cur_decls = set(l for l in out_ir.splitlines() if l.startswith("declare "))
    missing = sorted(base_decls - cur_decls)
    if missing:
        anchor = "define mtgpu_kernel"
        out_ir = out_ir.replace(anchor, "\n".join(missing) + "\n\n" + anchor, 1)
    return out_ir, 768, smem_bytes


def emit_tr_m4_w3p20(fn_name: str = "tr_m4_w3p20") -> Tuple[str, int, int]:
    """`m4_bp4s` + 7x `_b222_B` hidden in `pb2` Warp 4 (SMEM[6656..6690]) + 20-lane parallel `bp4` in `pd1_w3` (zero `pbp_s` barrier!)."""
    ir_txt, bx, _ = emit_tr_m4_bp4s(fn_name)
    smem_bytes = 6692 * 4
    tid_v = [l.split("=")[0].strip() for l in ir_txt.splitlines() if "= tail call" in l and "sreg.tid.x()" in l][0]

    sub = MtgpuIR("m4p20_b7")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("m4p20_b7", [], maxntidx=768)
    sub._id = 80000
    bk = sub.isub(tid_v, "128")
    sub.emit(f"  br i1 {sub.icmp('ult', bk, '7')}, label %pb2_b7, label %pb2_s\npb2_b7:")
    p_s = [sub.ld_s_const(5804 + m) for m in range(5)]; q_s = [sub.ld_s_const(5809 + m) for m in range(5)]
    pd_s = [sub.ld_s_const(5884 + m) for m in range(5)]; qd_s = [sub.ld_s_const(5889 + m) for m in range(5)]
    bu = [sub.sel(sub.ior(sub.icmp("eq", bk, "3"), sub.icmp("eq", bk, "4"), "i1"), pd_s[m], sub.sel(sub.ior(sub.icmp("eq", bk, "2"), sub.icmp("eq", bk, "6"), "i1"), q_s[m], p_s[m])) for m in range(5)]
    bv = [sub.sel(sub.icmp("uge", bk, "5"), qd_s[m], sub.sel(sub.ior(sub.icmp("eq", bk, "0"), sub.icmp("eq", bk, "3"), "i1"), p_s[m], q_s[m])) for m in range(5)]
    res_b = _b222_B_ir(sub, bu, bv)
    b_dst = sub.iadd("6656", sub.imul(bk, "5"))
    for m in range(5): sub.st_s(b_dst if m == 0 else sub.iadd(b_dst, str(m)), res_b[m])
    sub.emit("  br label %pb2_s")
    sub.end_kernel()
    b7_snip = "\n".join(sub.finish().split("entry:\n")[1].split("\n  ret void")[0].splitlines())

    lines = ir_txt.splitlines()
    for i, l in enumerate(lines):
        if "label %pb2, label %pb2_s" in l:
            lines[i - 1] = lines[i - 1].replace("128", "160"); break
    for i, l in enumerate(lines):
        if l.strip() == "pb2_w3:":
            lines[i] = f"pb2_w3:\n  %pb2_isw3 = icmp ult i32 {tid_v}, 128\n  br i1 %pb2_isw3, label %pb2_w3_go, label %pb2_w4\npb2_w4:\n{b7_snip}\npb2_w3_go:"; break

    i_w3 = next(i for i, l in enumerate(lines) if l.strip() == "pd1_w3:")
    i_w3st = next(i for i in range(i_w3, len(lines)) if lines[i].strip() == "pd1_w3st:")
    i_w3end = next(i for i in range(i_w3st, len(lines)) if lines[i].strip() == "br label %pd1_s")
    t3_var = lines[i_w3 + 1].split("=")[0].strip()

    s6_vars = []
    for k in range(i_w3, i_w3st):
        if "shfl.xor.sync.i32" in lines[k] and ", i32 2," in lines[k]:
            assert "fadd float" in lines[k + 2], f"unexpected line after shfl: {lines[k+2]}"
            s6_vars.append(lines[k + 2].split("=")[0].strip())
    assert len(s6_vars) == 6, f"expected 6 shfl_sum4 results in pd1_w3, got {len(s6_vars)}"
    S00, S11, S22, S01, S12, S02 = s6_vars

    sub2 = MtgpuIR("m4p20_w3")
    sub2.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub2.begin_kernel("m4p20_w3", [], maxntidx=768)
    sub2._id = 86000
    t3_ok = sub2.icmp("ult", t3_var, "20")
    t3_c = sub2.sel(t3_ok, t3_var, "0", "i32")
    k4 = sub2.ilshr(sub2.imul(t3_c, "13"), "6")
    mi = sub2.isub(t3_c, sub2.imul(k4, "5"))
    src_lane = sub2.ishl(k4, "2")
    q00 = sub2.shfl_idx_f32(S00, src_lane); q11 = sub2.shfl_idx_f32(S11, src_lane); q22 = sub2.shfl_idx_f32(S22, src_lane)
    q01 = sub2.shfl_idx_f32(S01, src_lane); q12 = sub2.shfl_idx_f32(S12, src_lane); q02 = sub2.shfl_idx_f32(S02, src_lane)
    sub2.emit(f"  br i1 {t3_ok}, label %w3p20_go, label %pd1_s\nw3p20_go:")
    p0 = sub2.fmul(f32_lit(INV_S2), q01)
    p1 = sub2.fmul(f32_lit(INV_S2), q12)
    p2 = sub2.fmul(f32_lit(INV_S6), sub2.fsub(sub2.fsub(sub2.fmul(f32_lit(2.0), q22), q00), q11))
    p3 = sub2.fmul(f32_lit(INV_S2), q02)
    p4 = sub2.fmul(f32_lit(INV_S2), sub2.fsub(q00, q11))
    vp_m = sub2.sel(sub2.icmp("eq", mi, "0"), p0,
           sub2.sel(sub2.icmp("eq", mi, "1"), p1,
           sub2.sel(sub2.icmp("eq", mi, "2"), p2,
           sub2.sel(sub2.icmp("eq", mi, "3"), p3, p4))))
    s3l = f32_lit(S3)
    db0 = sub2.ld_s_const(48); db1 = sub2.fmul(s3l, sub2.ld_s_const(49)); db2 = sub2.fmul(s3l, sub2.ld_s_const(50)); db3 = sub2.ld_s_const(51)
    db0d = sub2.ld_s_const(96 + 48); db1d = sub2.fmul(s3l, sub2.ld_s_const(96 + 49)); db2d = sub2.fmul(s3l, sub2.ld_s_const(96 + 50)); db3d = sub2.ld_s_const(96 + 51)
    ppm = sub2.ld_s(sub2.iadd("6656", mi)); pqm = sub2.ld_s(sub2.iadd("6661", mi)); qqm = sub2.ld_s(sub2.iadd("6666", mi))
    pdpm = sub2.ld_s(sub2.iadd("6671", mi)); pdqm = sub2.ld_s(sub2.iadd("6676", mi)); pqdm = sub2.ld_s(sub2.iadd("6681", mi)); qqdm = sub2.ld_s(sub2.iadd("6686", mi))
    pdq_s = sub2.fadd(pdqm, pqdm)
    ex_p = sub2.fma(sub2.fmul(f32_lit(2.0), db2d), qqdm, sub2.fma(sub2.fmul(f32_lit(2.0), db1d), pdq_s, sub2.fmul(sub2.fmul(f32_lit(6.0), db0d), pdpm)))
    ex_q = sub2.fma(sub2.fmul(f32_lit(6.0), db3d), qqdm, sub2.fma(sub2.fmul(f32_lit(2.0), db2d), pdq_s, sub2.fmul(sub2.fmul(f32_lit(2.0), db1d), pdpm)))
    add_p = sub2.fadd(sub2.fma(db2, qqm, sub2.fma(sub2.fmul(f32_lit(2.0), db1), pqm, sub2.fmul(sub2.fmul(f32_lit(3.0), db0), ppm))), ex_p)
    add_q = sub2.fadd(sub2.fma(sub2.fmul(f32_lit(3.0), db3), qqm, sub2.fma(sub2.fmul(f32_lit(2.0), db2), pqm, sub2.fmul(db1, ppm))), ex_q)
    add_pd = sub2.fma(db2d, qqm, sub2.fma(sub2.fmul(f32_lit(2.0), db1d), pqm, sub2.fmul(sub2.fmul(f32_lit(3.0), db0d), ppm)))
    add_qd = sub2.fma(sub2.fmul(f32_lit(3.0), db3d), qqm, sub2.fma(sub2.fmul(f32_lit(2.0), db2d), pqm, sub2.fmul(db1d, ppm)))
    add_v = sub2.sel(sub2.icmp("eq", k4, "0"), add_p, sub2.sel(sub2.icmp("eq", k4, "1"), add_q, sub2.sel(sub2.icmp("eq", k4, "2"), add_pd, add_qd)))
    sub2.st_s(sub2.iadd("480", t3_c), sub2.fadd(vp_m, add_v))
    sub2.emit("  br label %pd1_s")
    sub2.end_kernel()
    w3p_snip = "\n".join(sub2.finish().split("entry:\n")[1].split("\n  ret void")[0].splitlines())

    i_after_s02 = next(k for k in range(i_w3, i_w3st) if lines[k].strip().startswith(f"{S02} =")) + 1
    lines[i_after_s02 : i_w3end + 1] = w3p_snip.splitlines()

    i_w4 = next(i for i, l in enumerate(lines) if l.strip() == "pd1_w4:")
    i_w5 = next(i for i in range(i_w4 + 1, len(lines)) if lines[i].strip() == "pd1_w5:")
    lines[i_w4:i_w5] = ["pd1_w4:", "  br label %pd1_s"]

    i_pd1s = next(i for i, l in enumerate(lines) if l.strip() == "pd1_s:")
    i_pbps = next(i for i in range(i_pd1s + 1, len(lines)) if lines[i].strip() == "pbp_s:")
    i_pw1 = next(i for i in range(i_pd1s, i_pbps) if lines[i].strip() == "pbp_w1:")
    i_pw2 = next(i for i in range(i_pw1, i_pbps) if lines[i].strip() == "pbp_w2:")
    pw1_blk = [l.replace("br label %pbp_s", "br label %done").replace(", label %pbp_s", ", label %done") for l in lines[i_pw1:i_pw2]]
    pw1_blk[1] = pw1_blk[1].replace(", 32", ", 224")
    pw2_blk = [l.replace("br label %pbp_s", "br label %done").replace(", label %pbp_s", ", label %done") for l in lines[i_pw2:i_pbps]]
    pw2_blk[1] = pw2_blk[1].replace(", 64", ", 256")
    i_pd2_br = next(i for i in range(i_pbps, len(lines)) if "label %pd2, label %done" in lines[i])
    dispatch = [
        f"  %pd2_is_lo = icmp ult i32 {tid_v}, 224",
        "  br i1 %pd2_is_lo, label %pd2, label %pd2_hi_x1",
        "pd2_hi_x1:",
        f"  %pd2_is_x1 = icmp ult i32 {tid_v}, 256",
        "  br i1 %pd2_is_x1, label %pbp_w1, label %pd2_hi_gw1",
        "pd2_hi_gw1:",
        f"  %pd2_is_gw1 = icmp ult i32 {tid_v}, 288",
        "  br i1 %pd2_is_gw1, label %pbp_w2, label %done",
        *pw1_blk,
        *pw2_blk,
    ]
    lines[i_pd1s + 2 : i_pd2_br + 1] = dispatch
    return "\n".join(lines) + "\n", bx, smem_bytes


def emit_tr_k6_2st(fn_name: str, H: int, unroll_h: int = 4, pf_in_s2: bool = False) -> Tuple[str, int, int]:
    """2-Barrier 512t `k6` (ZERO Stage 0 / ZERO `lt_sync`, 59r, 0B spill)."""
    bx = 512
    assert H * 24 <= bx
    s2_t = H * 24
    pf_base = ((s2_t + 31) // 32) * 32
    if pf_in_s2:
        assert bx - pf_base >= 128
    smem_bytes = (1120 + H * 228) * 4
    ir = MtgpuIR(fn_name); ir.need_smem()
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
    tid = ir.tid_x(); bid = ir.ctaid_x(); zero = f32_lit(0.0)
    Eh64 = ir.sext64("%E_half"); bH = ir.imul(bid, str(H))
    st_mask = ir.isub("%n_stripes", "1")
    stripe_off64 = ir.imul(ir.zext64(ir.iand(bid, st_mask)), "1232", "i64")

    def st_s_i32(i, v):
        p = ir.tmp("si32p"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  store i32 {v}, ptr addrspace(3) {p}, align 4")
    def ld_s_i32(i):
        p = ir.tmp("li32p"); v = ir.tmp("li32v"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4"); return v
    def ld_gh8(idx64):
        p = ir.tmp("hp8"); vh = ir.tmp("vh8"); vf = ir.tmp("vf8")
        ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}\n  {vh} = load <8 x half>, ptr addrspace(1) {p}, align 16\n  {vf} = fpext <8 x half> {vh} to <8 x float>")
        out = []
        for k in range(6):
            e = ir.tmp("e8"); ir.emit(f"  {e} = extractelement <8 x float> {vf}, i32 {k}"); out.append(e)
        return out
    def _st_s4(base_i, v4):
        t = "undef"
        for k in range(4): nt = ir.tmp("v4"); ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}"); t = nt
        sp = ir.tmp("sp4"); ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")
    def atomic_fadd_rad(idx64, val):
        p = ir.tmp("rap"); old = ir.tmp("rao"); sidx = ir.iadd(stripe_off64, idx64, "i64")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) %rad_acc, i64 {sidx}\n  {old} = atomicrmw fadd ptr addrspace(1) {p}, float {val} monotonic, align 4")

    s1_t = H * 16
    ld_base = 256 if s1_t <= 256 else 320
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(s1_t))}, label %s1_enter, label %s1_ld_chk\ns1_enter:")
    hl = ir.ilshr(tid, "4"); lane = ir.iand(tid, "15"); lane64 = ir.zext64(lane)
    is_s1 = ir.icmp("uge", lane, "8"); o = ir.iand(lane, "7"); o64 = ir.zext64(o)
    hb = ir.iadd("1120", ir.imul(hl, "228")); h = ir.iadd(bH, hl); h64 = ir.sext64(h); hec_row = ir.imul(h64, "48", "i64")
    ir.emit(f"  br i1 {ir.icmp('slt', h, '%E_half')}, label %s1, label %s1_z\ns1:")
    ir.st_s(ir.iadd(hb, ir.iadd("16", lane)), ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_RBF), lane64, "i64"), "i64")))
    ir.st_s(ir.iadd(hb, ir.iadd("32", lane)), ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DRBF), lane64, "i64"), "i64")))
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %s1_str, label %s1_stre\ns1_str:")
    ir.st_s(ir.iadd(hb, "194"), ir.ld_g("%he_r", h64)); ir.emit("  br label %s1_stre\ns1_stre:")
    e1_i = ir.ld_g("%he_e1", h64, "i32", 4)
    ir.emit(f"  br i1 {ir.ior(ir.icmp('ult', lane, '8'), ir.icmp('sge', e1_i, '0'), 'i1')}, label %s1_go, label %s1_sz\ns1_go:")
    s0_64 = ir.sext64(ir.ld_g("%he_src", h64, "i32", 4)); d0_64 = ir.sext64(ir.ld_g("%he_dst", h64, "i32", 4))
    s3i = ir.imul(s0_64, "3", "i64"); d3i = ir.imul(d0_64, "3", "i64")
    dvx = ir.fsub(ir.ld_g("%v", s3i), ir.ld_g("%v", d3i)); dvy = ir.fsub(ir.ld_g("%v", ir.iadd(s3i, "1", "i64")), ir.ld_g("%v", ir.iadd(d3i, "1", "i64"))); dvz = ir.fsub(ir.ld_g("%v", ir.iadd(s3i, "2", "i64")), ir.ld_g("%v", ir.iadd(d3i, "2", "i64")))
    inv_r = ir.ld_g("%he_inv_r", h64); ux0 = ir.ld_g("%he_u", h64); uy0 = ir.ld_g("%he_u", ir.iadd(Eh64, h64, "i64")); uz0 = ir.ld_g("%he_u", ir.iadd(ir.imul("2", Eh64, "i64"), h64, "i64"))
    r_dot = ir.dot3(ux0, uy0, uz0, dvx, dvy, dvz); chi = ir.ld_g("%he_chi", h64); chi_dot = ir.fmul(ir.ld_g("%he_dchi", h64), r_dot)
    du40 = ir.imul(ir.sel(is_s1, s0_64, d0_64, "i64"), "40", "i64")
    bphi0 = ir.ld_g("%bm", ir.iadd(du40, o64, "i64")); bphid0 = ir.ld_g("%bmd", ir.iadd(du40, o64, "i64"))
    ir.emit(f"  br i1 {ir.icmp('ult', o, '4')}, label %s1_ang, label %s1_m\ns1_ang:")
    udx0 = ir.fmul(ir.fma(ir.fneg(r_dot), ux0, dvx), inv_r); udy0 = ir.fmul(ir.fma(ir.fneg(r_dot), uy0, dvy), inv_r); udz0 = ir.fmul(ir.fma(ir.fneg(r_dot), uz0, dvz), inv_r)
    sgn = ir.sel(is_s1, f32_lit(-1.0), f32_lit(1.0)); Ae = zero; Be = zero
    def _acc_ang(ch_base, bv, bdv, cur_a, cur_b):
        ci_off = ir.iadd(du40, ir.zext64(ir.iadd(str(ch_base), o)), "i64"); bmv = ir.ld_g("%bm", ci_off); bmdv = ir.ld_g("%bmd", ci_off)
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
    bphi_a = ir.fma(chi_dot, Be, ir.fma(chi, Ae, bphi0)); bphid_a = ir.fma(chi, Be, bphid0)
    ir.emit("  br label %s1_m\ns1_m:")
    bphi = ir.tmp("bp"); bphid = ir.tmp("bpd")
    ir.emit(f"  {bphi} = phi float [ {bphi0}, %s1_go ], [ {bphi_a}, %s1_ang ]\n  {bphid} = phi float [ {bphid0}, %s1_go ], [ {bphid_a}, %s1_ang ]")
    cpr = ir.fma(bphid, chi_dot, ir.fmul(bphi, chi)); cdu = ir.fmul(bphid, ir.fmul(chi, r_dot))
    p_use = ir.sel(is_s1, ir.ld_g("%he_p1", h64, "i32", 4), ir.ld_g("%he_p0", h64, "i32", 4), "i32")
    sc = ir.ld_g("%pf", ir.zext64(ir.iadd(ir.ishl(p_use, "3"), o)))
    bg_g = ir.fmul(cpr, sc); bdg_g = ir.fmul(cdu, sc)
    gv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_G), o64, "i64"), "i64")); dgv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DG), o64, "i64"), "i64"))
    pf_off = ir.iadd(hb, ir.iadd(ir.sel(is_s1, "212", "196", "i32"), o))
    ir.st_s(pf_off, ir.fma(cpr, gv, ir.fmul(cdu, dgv))); ir.st_s(ir.iadd(pf_off, "8"), cpr)
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_stp, label %s1_shfl\ns1_stp:")
    st_s_i32(ir.iadd(hb, ir.sel(is_s1, "193", "192", "i32")), p_use); ir.emit("  br label %s1_shfl\ns1_sz:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_szp, label %s1_shfl\ns1_szp:")
    st_s_i32(ir.iadd(hb, "193"), "-1"); ir.emit("  br label %s1_shfl\ns1_z:")
    ir.st_s(ir.iadd(hb, ir.iadd("16", lane)), zero); ir.st_s(ir.iadd(hb, ir.iadd("32", lane)), zero)
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %s1_zst, label %s1_zp_c\ns1_zst:")
    ir.st_s(ir.iadd(hb, "194"), zero); ir.emit("  br label %s1_zp_c\ns1_zp_c:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_zp, label %s1_shfl\ns1_zp:")
    st_s_i32(ir.iadd(hb, ir.sel(is_s1, "193", "192", "i32")), "-1"); ir.emit("  br label %s1_shfl\ns1_shfl:")
    bg_v = ir.tmp("bgv"); bdg_v = ir.tmp("bdgv")
    ir.emit(f"  {bg_v} = phi float [ {bg_g}, %s1_m ], [ {bg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ], [ {zero}, %s1_zp_c ], [ {zero}, %s1_zp ]")
    ir.emit(f"  {bdg_v} = phi float [ {bdg_g}, %s1_m ], [ {bdg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ], [ {zero}, %s1_zp_c ], [ {zero}, %s1_zp ]")
    bg_s = ir.fadd(bg_v, ir.shfl_xor_f32(bg_v, 8)); bdg_s = ir.fadd(bdg_v, ir.shfl_xor_f32(bdg_v, 8))
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %s1_stbg, label %s1_sync\ns1_stbg:")
    ir.st_s(ir.iadd(hb, lane), bg_s); ir.st_s(ir.iadd(hb, ir.iadd("8", lane)), bdg_s); ir.emit("  br label %s1_sync")

    ir.emit("s1_ld_chk:")
    ir.emit(f"  br i1 {ir.icmp('uge', tid, str(ld_base))}, label %s1_ld, label %s1_sync\ns1_ld:")
    lt = ir.isub(tid, str(ld_base))
    if ld_base == 256:
        ir.emit(f"  br i1 {ir.icmp('ult', lt, '244')}, label %ld_th, label %s1_sync\nld_th:")
        t4 = ir.ishl(lt, "2"); v4 = ir.ld_g4("%theta", ir.zext64(t4)); _st_s4(t4, v4)
        ir.emit(f"  br i1 {ir.icmp('ult', lt, '4')}, label %ld_invf, label %s1_sync\nld_invf:")
        inv4 = [ir.frcp(ir.sel(ir.fcmp("oeq", v4[k], zero), f32_lit(1.0), v4[k])) for k in range(4)]
        _st_s4(ir.iadd("1104", t4), inv4)
        ir.emit("  br label %s1_sync")
    else:
        t4 = ir.ishl(lt, "2"); v4 = ir.ld_g4("%theta", ir.zext64(t4)); _st_s4(t4, v4)
        ir.emit(f"  br i1 {ir.icmp('ult', lt, '52')}, label %ld_th2, label %s1_sync\nld_th2:")
        t4_2 = ir.ishl(ir.iadd(lt, "192"), "2"); _st_s4(t4_2, ir.ld_g4("%theta", ir.zext64(t4_2)))
        ir.emit(f"  br i1 {ir.icmp('ult', lt, '4')}, label %ld_invf, label %s1_sync\nld_invf:")
        inv4 = [ir.frcp(ir.sel(ir.fcmp("oeq", v4[k], zero), f32_lit(1.0), v4[k])) for k in range(4)]
        _st_s4(ir.iadd("1104", t4), inv4)
        ir.emit("  br label %s1_sync")
    ir.emit("s1_sync:")
    ir.syncthreads()

    def emit_pf_loop(tag: str, loc_tid: str, stride: int, end_lbl: str):
        p16 = ir.ishl("%P", "4"); p8 = ir.ishl("%P", "3")
        ir.emit(f"  br label %{tag}_lp\n{tag}_lp:")
        idx_p = ir.tmp(f"{tag}_i"); idx_n = ir.tmp(f"{tag}_in")
        ir.emit(f"  {idx_p} = phi i32 [ {loc_tid}, %{tag}_ent ], [ {idx_n}, %{tag}_nx ]")
        ir.emit(f"  br i1 {ir.icmp('slt', idx_p, p16)}, label %{tag}_go, label %{end_lbl}\n{tag}_go:")
        is_sh = ir.icmp("sge", idx_p, p8); rem = ir.sel(is_sh, ir.isub(idx_p, p8), idx_p, "i32")
        p_t = ir.ilshr(rem, "3"); o_t = ir.iand(rem, "7")
        off_p0 = ir.iadd(ir.sel(is_sh, "204", "196", "i32"), o_t); off_p1 = ir.iadd(ir.sel(is_sh, "220", "212", "i32"), o_t)
        if H <= unroll_h:
            pf_fin = zero
            for u in range(H):
                hbp = str(1120 + u * 228)
                m0 = ir.icmp("eq", ld_s_i32(str(1120 + u * 228 + 192)), p_t); m1 = ir.icmp("eq", ld_s_i32(str(1120 + u * 228 + 193)), p_t)
                pf_fin = ir.fadd(pf_fin, ir.fadd(ir.sel(m0, ir.ld_s(ir.iadd(hbp, off_p0)), zero), ir.sel(m1, ir.ld_s(ir.iadd(hbp, off_p1)), zero)))
        else:
            ir.emit(f"  br label %{tag}_hlp\n{tag}_hlp:")
            ph = ir.tmp("ph"); phn = ir.tmp("phn"); pfp = ir.tmp("pfp"); pfn = ir.tmp("pfn")
            ir.emit(f"  {ph} = phi i32 [ 0, %{tag}_go ], [ {phn}, %{tag}_hb ]\n  {pfp} = phi float [ {zero}, %{tag}_go ], [ {pfn}, %{tag}_hb ]")
            ir.emit(f"  br i1 {ir.icmp('ult', ph, str(H))}, label %{tag}_hb, label %{tag}_he\n{tag}_hb:")
            acc_p = pfp; hbu_p = ir.iadd("1120", ir.imul(ph, "228"))
            for u in range(unroll_h):
                hbp = hbu_p if u == 0 else ir.iadd(hbu_p, str(u * 228))
                m0 = ir.icmp("eq", ld_s_i32(ir.iadd(hbp, "192")), p_t); m1 = ir.icmp("eq", ld_s_i32(ir.iadd(hbp, "193")), p_t)
                acc_p = ir.fadd(acc_p, ir.fadd(ir.sel(m0, ir.ld_s(ir.iadd(hbp, off_p0)), zero), ir.sel(m1, ir.ld_s(ir.iadd(hbp, off_p1)), zero)))
            ir.emit(f"  {pfn} = fadd float {acc_p}, {zero}\n  {phn} = add nuw nsw i32 {ph}, {unroll_h}\n  br label %{tag}_hlp\n{tag}_he:")
            pf_fin = pfp
        ir.emit(f"  br i1 {ir.fcmp('one', pf_fin, zero)}, label %{tag}_st, label %{tag}_nx\n{tag}_st:")
        rad_off = ir.iadd("976", ir.zext64(ir.iadd(ir.sel(is_sh, "128", "0", "i32"), rem)), "i64")
        atomic_fadd_rad(rad_off, pf_fin)
        ir.emit(f"  br label %{tag}_nx\n{tag}_nx:")
        ir.emit(f"  {idx_n} = add nuw nsw i32 {idx_p}, {stride}\n  br label %{tag}_lp")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(s2_t))}, label %s2_enter, label %{'pf2_chk' if pf_in_s2 else 's2_e'}\ns2_enter:")
    hl2 = ir.ilshr(ir.imul(ir.ilshr(tid, "3"), "43691"), "17"); ch2 = ir.isub(tid, ir.imul(hl2, "24")); ch2_64 = ir.zext64(ch2)
    hb2 = ir.iadd("1120", ir.imul(hl2, "228")); h2 = ir.iadd(bH, hl2)
    ir.emit(f"  br i1 {ir.icmp('slt', h2, '%E_half')}, label %s2_go, label %s2_z\ns2_go:")
    hech_row2 = ir.imul(ir.sext64(h2), "192", "i64"); bsw = zero; bdsw = zero; w1_b = ir.iadd("784", ir.ishl(ch2, "3"))
    for oi in range(8):
        wo = ir.ld_s(w1_b if oi == 0 else ir.iadd(w1_b, str(oi)))
        bsw = ir.fma(ir.ld_s(hb2 if oi == 0 else ir.iadd(hb2, str(oi))), wo, bsw)
        bdsw = ir.fma(ir.ld_s(ir.iadd(hb2, str(8 + oi))), wo, bdsw)
    sw2, dsw2, ca1, ca2, cb1, cb2 = ld_gh8(ir.iadd(hech_row2, ir.ishl(ch2_64, "3", "i64"), "i64"))
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "144")), sw2); ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "168")), dsw2)
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "48")), ir.fma(bdsw, ca2, ir.fmul(bsw, ca1))); ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "96")), ir.fmul(bdsw, ca1))
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "72")), ir.fma(bdsw, cb2, ir.fmul(bsw, cb1))); ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "120")), ir.fmul(bdsw, cb1))
    ir.emit("  br label %s2_e\ns2_z:")
    for off_z in ("48", "72", "96", "120", "144", "168"): ir.st_s(ir.iadd(hb2, ir.iadd(ch2, off_z)), zero)
    ir.emit("  br label %s2_e")
    if pf_in_s2:
        ir.emit("pf2_chk:")
        ir.emit(f"  br i1 {ir.icmp('uge', tid, str(pf_base))}, label %pf2_ent, label %s2_e\npf2_ent:")
        emit_pf_loop("pf2", ir.isub(tid, str(pf_base)), bx - pf_base, "s2_e")
    ir.emit("s2_e:"); ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %w0_ent, label %s3_hi\nw0_ent:")
    w0_r = ir.ilshr(tid, "4"); w0_c = ir.iand(tid, "15")
    fv_k = ir.ld_s(w0_r); inv_fv_k = ir.ld_s(ir.iadd(w0_r, "1104"))
    w0_row = ir.iadd("16", ir.iadd(ir.imul(w0_r, "48"), w0_c))
    w0_s0 = ir.ld_s(w0_row); w0_s1 = ir.ld_s(ir.iadd(w0_row, "16")); w0_s2 = ir.ld_s(ir.iadd(w0_row, "32"))
    if H <= unroll_h:
        w0_fins = [zero, zero, zero]; df_fin = zero
        for u in range(H):
            hbu = str(1120 + u * 228)
            rb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("16", w0_r))); drb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("32", w0_r)))
            rv_h = ir.ld_s_const(1120 + u * 228 + 194)
            v_b = ir.iadd(hbu, ir.iadd("48", w0_c)); vd_b = ir.iadd(hbu, ir.iadd("96", w0_c))
            vs = [ir.ld_s(v_b), ir.ld_s(ir.iadd(v_b, "16")), ir.ld_s(ir.iadd(v_b, "32"))]
            vds = [ir.ld_s(vd_b), ir.ld_s(ir.iadd(vd_b, "16")), ir.ld_s(ir.iadd(vd_b, "32"))]
            for j in range(3): w0_fins[j] = ir.fma(drb_h, vds[j], ir.fma(rb_h, vs[j], w0_fins[j]))
            sv = ir.dot3(w0_s0, w0_s1, w0_s2, vs[0], vs[1], vs[2]); svd = ir.dot3(w0_s0, w0_s1, w0_s2, vds[0], vds[1], vds[2])
            alpha = ir.fmul(ir.fma(rv_h, drb_h, rb_h), inv_fv_k); beta = ir.fmul(fv_k, ir.fmul(rv_h, rb_h))
            df_fin = ir.fma(ir.fneg(beta), svd, ir.fma(alpha, sv, df_fin))
    else:
        ir.emit("  br label %w0_lp\nw0_lp:")
        wh = ir.tmp("wh"); whn = ir.tmp("whn")
        w0p = [ir.tmp(f"w0p{j}") for j in range(3)]; w0n = [ir.tmp(f"w0n{j}") for j in range(3)]
        dfp = ir.tmp("dfp"); dfn = ir.tmp("dfn")
        ir.emit(f"  {wh} = phi i32 [ 0, %w0_ent ], [ {whn}, %w0_b ]")
        for j in range(3): ir.emit(f"  {w0p[j]} = phi float [ {zero}, %w0_ent ], [ {w0n[j]}, %w0_b ]")
        ir.emit(f"  {dfp} = phi float [ {zero}, %w0_ent ], [ {dfn}, %w0_b ]")
        ir.emit(f"  br i1 {ir.icmp('ult', wh, str(H))}, label %w0_b, label %w0_e\nw0_b:")
        w0c = list(w0p); dfc = dfp; hbu_w0 = ir.iadd("1120", ir.imul(wh, "228"))
        for u in range(unroll_h):
            hbu = hbu_w0 if u == 0 else ir.iadd(hbu_w0, str(u * 228))
            rb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("16", w0_r))); drb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("32", w0_r)))
            rv_h = ir.ld_s(ir.iadd(hbu, "194"))
            v_b = ir.iadd(hbu, ir.iadd("48", w0_c)); vd_b = ir.iadd(hbu, ir.iadd("96", w0_c))
            vs = [ir.ld_s(v_b), ir.ld_s(ir.iadd(v_b, "16")), ir.ld_s(ir.iadd(v_b, "32"))]
            vds = [ir.ld_s(vd_b), ir.ld_s(ir.iadd(vd_b, "16")), ir.ld_s(ir.iadd(vd_b, "32"))]
            for j in range(3): w0c[j] = ir.fma(drb_h, vds[j], ir.fma(rb_h, vs[j], w0c[j]))
            sv = ir.dot3(w0_s0, w0_s1, w0_s2, vs[0], vs[1], vs[2]); svd = ir.dot3(w0_s0, w0_s1, w0_s2, vds[0], vds[1], vds[2])
            alpha = ir.fmul(ir.fma(rv_h, drb_h, rb_h), inv_fv_k); beta = ir.fmul(fv_k, ir.fmul(rv_h, rb_h))
            dfc = ir.fma(ir.fneg(beta), svd, ir.fma(alpha, sv, dfc))
        for j in range(3): ir.emit(f"  {w0n[j]} = fadd float {w0c[j]}, {zero}")
        ir.emit(f"  {dfn} = fadd float {dfc}, {zero}\n  {whn} = add nuw nsw i32 {wh}, {unroll_h}\n  br label %w0_lp\nw0_e:")
        w0_fins = w0p; df_fin = dfp
    w0_goff = ir.iadd("16", ir.iadd(ir.imul(ir.zext64(w0_r), "48", "i64"), ir.zext64(w0_c), "i64"), "i64")
    for j in range(3): atomic_fadd_rad(w0_goff if j == 0 else ir.iadd(w0_goff, str(j * 16), "i64"), w0_fins[j])
    dfs = ir.fadd(df_fin, ir.shfl_xor_f32(df_fin, 1)); dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 2))
    dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 4)); dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 8))
    ir.emit(f"  br i1 {ir.icmp('eq', w0_c, '0')}, label %df_st, label %done\ndf_st:")
    atomic_fadd_rad(ir.zext64(w0_r), dfs); ir.emit("  br label %done")

    ir.emit("s3_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '448')}, label %w1_go, label %{'done' if pf_in_s2 else 'pf3_ent'}\nw1_go:")
    t_w1 = ir.isub(tid, "256"); t_w1_64 = ir.zext64(t_w1); r1 = ir.ilshr(t_w1, "3"); o1 = ir.iand(t_w1, "7")
    if H <= unroll_h:
        w1_fin = zero
        for u in range(H):
            hbu1 = str(1120 + u * 228)
            w1_fin = ir.fma(ir.ld_s(ir.iadd(hbu1, ir.iadd("168", r1))), ir.ld_s(ir.iadd(hbu1, ir.iadd("8", o1))),
                            ir.fma(ir.ld_s(ir.iadd(hbu1, ir.iadd("144", r1))), ir.ld_s(ir.iadd(hbu1, o1)), w1_fin))
    else:
        ir.emit("  br label %w1_lp\nw1_lp:")
        wh1 = ir.tmp("wh1"); wh1n = ir.tmp("wh1n"); w1p = ir.tmp("w1p"); w1n = ir.tmp("w1n")
        ir.emit(f"  {wh1} = phi i32 [ 0, %w1_go ], [ {wh1n}, %w1_b ]\n  {w1p} = phi float [ {zero}, %w1_go ], [ {w1n}, %w1_b ]")
        ir.emit(f"  br i1 {ir.icmp('ult', wh1, str(H))}, label %w1_b, label %w1_e\nw1_b:")
        w1c = w1p; hbu_w1 = ir.iadd("1120", ir.imul(wh1, "228"))
        for u in range(unroll_h):
            hbu1 = hbu_w1 if u == 0 else ir.iadd(hbu_w1, str(u * 228))
            w1c = ir.fma(ir.ld_s(ir.iadd(hbu1, ir.iadd("168", r1))), ir.ld_s(ir.iadd(hbu1, ir.iadd("8", o1))),
                         ir.fma(ir.ld_s(ir.iadd(hbu1, ir.iadd("144", r1))), ir.ld_s(ir.iadd(hbu1, o1)), w1c))
        ir.emit(f"  {w1n} = fadd float {w1c}, {zero}\n  {wh1n} = add nuw nsw i32 {wh1}, {unroll_h}\n  br label %w1_lp\nw1_e:")
        w1_fin = w1p
    atomic_fadd_rad(ir.iadd("784", t_w1_64, "i64"), w1_fin); ir.emit("  br label %done")
    if not pf_in_s2:
        ir.emit("pf3_ent:")
        emit_pf_loop("pf3", ir.isub(tid, "448"), 64, "done")
    ir.emit("done:")
    ir.end_kernel()
    return ir.finish(), bx, smem_bytes


def emit_tr_k6_2st_256(fn_name: str, H: int) -> Tuple[str, int, int]:
    """2-Barrier 256t (8-warp, 2x occupancy) `k6` for small/medium `Eh` (`H in {2, 4}`, 59r/75r, 0B spill)."""
    bx = 256
    assert H in (2, 4)
    s1_t = H * 16; s2_t = H * 24
    smem_bytes = (1120 + H * 228) * 4
    ir = MtgpuIR(fn_name); ir.need_smem()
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
    tid = ir.tid_x(); bid = ir.ctaid_x(); zero = f32_lit(0.0)
    Eh64 = ir.sext64("%E_half"); bH = ir.imul(bid, str(H))
    st_mask = ir.isub("%n_stripes", "1")
    stripe_off64 = ir.imul(ir.zext64(ir.iand(bid, st_mask)), "1232", "i64")

    def st_s_i32(i, v):
        p = ir.tmp("si32p"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  store i32 {v}, ptr addrspace(3) {p}, align 4")
    def ld_s_i32(i):
        p = ir.tmp("li32p"); v = ir.tmp("li32v"); ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4"); return v
    def ld_gh8(idx64):
        p = ir.tmp("hp8"); vh = ir.tmp("vh8"); vf = ir.tmp("vf8")
        ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}\n  {vh} = load <8 x half>, ptr addrspace(1) {p}, align 16\n  {vf} = fpext <8 x half> {vh} to <8 x float>")
        out = []
        for k in range(6):
            e = ir.tmp("e8"); ir.emit(f"  {e} = extractelement <8 x float> {vf}, i32 {k}"); out.append(e)
        return out
    def _st_s4(base_i, v4):
        t = "undef"
        for k in range(4): nt = ir.tmp("v4"); ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}"); t = nt
        sp = ir.tmp("sp4"); ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")
    def atomic_fadd_rad(idx64, val):
        p = ir.tmp("rap"); old = ir.tmp("rao"); sidx = ir.iadd(stripe_off64, idx64, "i64")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) %rad_acc, i64 {sidx}\n  {old} = atomicrmw fadd ptr addrspace(1) {p}, float {val} monotonic, align 4")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(s1_t))}, label %s1_enter, label %s1_ld_chk\ns1_enter:")
    hl = ir.ilshr(tid, "4"); lane = ir.iand(tid, "15"); lane64 = ir.zext64(lane)
    is_s1 = ir.icmp("uge", lane, "8"); o = ir.iand(lane, "7"); o64 = ir.zext64(o)
    hb = ir.iadd("1120", ir.imul(hl, "228")); h = ir.iadd(bH, hl); h64 = ir.sext64(h); hec_row = ir.imul(h64, "48", "i64")
    ir.emit(f"  br i1 {ir.icmp('slt', h, '%E_half')}, label %s1, label %s1_z\ns1:")
    ir.st_s(ir.iadd(hb, ir.iadd("16", lane)), ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_RBF), lane64, "i64"), "i64")))
    ir.st_s(ir.iadd(hb, ir.iadd("32", lane)), ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DRBF), lane64, "i64"), "i64")))
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %s1_str, label %s1_stre\ns1_str:")
    ir.st_s(ir.iadd(hb, "194"), ir.ld_g("%he_r", h64)); ir.emit("  br label %s1_stre\ns1_stre:")
    e1_i = ir.ld_g("%he_e1", h64, "i32", 4)
    ir.emit(f"  br i1 {ir.ior(ir.icmp('ult', lane, '8'), ir.icmp('sge', e1_i, '0'), 'i1')}, label %s1_go, label %s1_sz\ns1_go:")
    s0_64 = ir.sext64(ir.ld_g("%he_src", h64, "i32", 4)); d0_64 = ir.sext64(ir.ld_g("%he_dst", h64, "i32", 4))
    s3i = ir.imul(s0_64, "3", "i64"); d3i = ir.imul(d0_64, "3", "i64")
    dvx = ir.fsub(ir.ld_g("%v", s3i), ir.ld_g("%v", d3i)); dvy = ir.fsub(ir.ld_g("%v", ir.iadd(s3i, "1", "i64")), ir.ld_g("%v", ir.iadd(d3i, "1", "i64"))); dvz = ir.fsub(ir.ld_g("%v", ir.iadd(s3i, "2", "i64")), ir.ld_g("%v", ir.iadd(d3i, "2", "i64")))
    inv_r = ir.ld_g("%he_inv_r", h64); ux0 = ir.ld_g("%he_u", h64); uy0 = ir.ld_g("%he_u", ir.iadd(Eh64, h64, "i64")); uz0 = ir.ld_g("%he_u", ir.iadd(ir.imul("2", Eh64, "i64"), h64, "i64"))
    r_dot = ir.dot3(ux0, uy0, uz0, dvx, dvy, dvz); chi = ir.ld_g("%he_chi", h64); chi_dot = ir.fmul(ir.ld_g("%he_dchi", h64), r_dot)
    du40 = ir.imul(ir.sel(is_s1, s0_64, d0_64, "i64"), "40", "i64")
    bphi0 = ir.ld_g("%bm", ir.iadd(du40, o64, "i64")); bphid0 = ir.ld_g("%bmd", ir.iadd(du40, o64, "i64"))
    ir.emit(f"  br i1 {ir.icmp('ult', o, '4')}, label %s1_ang, label %s1_m\ns1_ang:")
    udx0 = ir.fmul(ir.fma(ir.fneg(r_dot), ux0, dvx), inv_r); udy0 = ir.fmul(ir.fma(ir.fneg(r_dot), uy0, dvy), inv_r); udz0 = ir.fmul(ir.fma(ir.fneg(r_dot), uz0, dvz), inv_r)
    sgn = ir.sel(is_s1, f32_lit(-1.0), f32_lit(1.0)); Ae = zero; Be = zero
    def _acc_ang(ch_base, bv, bdv, cur_a, cur_b):
        ci_off = ir.iadd(du40, ir.zext64(ir.iadd(str(ch_base), o)), "i64"); bmv = ir.ld_g("%bm", ci_off); bmdv = ir.ld_g("%bmd", ci_off)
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
    bphi_a = ir.fma(chi_dot, Be, ir.fma(chi, Ae, bphi0)); bphid_a = ir.fma(chi, Be, bphid0)
    ir.emit("  br label %s1_m\ns1_m:")
    bphi = ir.tmp("bp"); bphid = ir.tmp("bpd")
    ir.emit(f"  {bphi} = phi float [ {bphi0}, %s1_go ], [ {bphi_a}, %s1_ang ]\n  {bphid} = phi float [ {bphid0}, %s1_go ], [ {bphid_a}, %s1_ang ]")
    cpr = ir.fma(bphid, chi_dot, ir.fmul(bphi, chi)); cdu = ir.fmul(bphid, ir.fmul(chi, r_dot))
    p_use = ir.sel(is_s1, ir.ld_g("%he_p1", h64, "i32", 4), ir.ld_g("%he_p0", h64, "i32", 4), "i32")
    sc = ir.ld_g("%pf", ir.zext64(ir.iadd(ir.ishl(p_use, "3"), o)))
    bg_g = ir.fmul(cpr, sc); bdg_g = ir.fmul(cdu, sc)
    gv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_G), o64, "i64"), "i64")); dgv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DG), o64, "i64"), "i64"))
    pf_off = ir.iadd(hb, ir.iadd(ir.sel(is_s1, "212", "196", "i32"), o))
    ir.st_s(pf_off, ir.fma(cpr, gv, ir.fmul(cdu, dgv))); ir.st_s(ir.iadd(pf_off, "8"), cpr)
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_stp, label %s1_shfl\ns1_stp:")
    st_s_i32(ir.iadd(hb, ir.sel(is_s1, "193", "192", "i32")), p_use); ir.emit("  br label %s1_shfl\ns1_sz:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_szp, label %s1_shfl\ns1_szp:")
    st_s_i32(ir.iadd(hb, "193"), "-1"); ir.emit("  br label %s1_shfl\ns1_z:")
    ir.st_s(ir.iadd(hb, ir.iadd("16", lane)), zero); ir.st_s(ir.iadd(hb, ir.iadd("32", lane)), zero)
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %s1_zst, label %s1_zp_c\ns1_zst:")
    ir.st_s(ir.iadd(hb, "194"), zero); ir.emit("  br label %s1_zp_c\ns1_zp_c:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_zp, label %s1_shfl\ns1_zp:")
    st_s_i32(ir.iadd(hb, ir.sel(is_s1, "193", "192", "i32")), "-1"); ir.emit("  br label %s1_shfl\ns1_shfl:")
    bg_v = ir.tmp("bgv"); bdg_v = ir.tmp("bdgv")
    ir.emit(f"  {bg_v} = phi float [ {bg_g}, %s1_m ], [ {bg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ], [ {zero}, %s1_zp_c ], [ {zero}, %s1_zp ]")
    ir.emit(f"  {bdg_v} = phi float [ {bdg_g}, %s1_m ], [ {bdg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ], [ {zero}, %s1_zp_c ], [ {zero}, %s1_zp ]")
    bg_s = ir.fadd(bg_v, ir.shfl_xor_f32(bg_v, 8)); bdg_s = ir.fadd(bdg_v, ir.shfl_xor_f32(bdg_v, 8))
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %s1_stbg, label %s1_sync\ns1_stbg:")
    ir.st_s(ir.iadd(hb, lane), bg_s); ir.st_s(ir.iadd(hb, ir.iadd("8", lane)), bdg_s); ir.emit("  br label %s1_sync")

    ir.emit("s1_ld_chk:")
    ir.emit(f"  br i1 {ir.icmp('uge', tid, '128')}, label %s1_ld, label %s1_sync\ns1_ld:")
    lt = ir.isub(tid, "128")
    t4 = ir.ishl(lt, "2"); v4 = ir.ld_g4("%theta", ir.zext64(t4)); _st_s4(t4, v4)
    ir.emit(f"  br i1 {ir.icmp('ult', lt, '116')}, label %ld_th2, label %s1_sync\nld_th2:")
    t4_2 = ir.ishl(ir.iadd(lt, "128"), "2"); _st_s4(t4_2, ir.ld_g4("%theta", ir.zext64(t4_2)))
    ir.emit(f"  br i1 {ir.icmp('ult', lt, '4')}, label %ld_invf, label %s1_sync\nld_invf:")
    inv4 = [ir.frcp(ir.sel(ir.fcmp("oeq", v4[k], zero), f32_lit(1.0), v4[k])) for k in range(4)]
    _st_s4(ir.iadd("1104", t4), inv4); ir.emit("  br label %s1_sync\ns1_sync:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(s2_t))}, label %s2_enter, label %pf2_chk\ns2_enter:")
    hl2 = ir.ilshr(ir.imul(ir.ilshr(tid, "3"), "43691"), "17"); ch2 = ir.isub(tid, ir.imul(hl2, "24")); ch2_64 = ir.zext64(ch2)
    hb2 = ir.iadd("1120", ir.imul(hl2, "228")); h2 = ir.iadd(bH, hl2)
    ir.emit(f"  br i1 {ir.icmp('slt', h2, '%E_half')}, label %s2_go, label %s2_z\ns2_go:")
    hech_row2 = ir.imul(ir.sext64(h2), "192", "i64"); bsw = zero; bdsw = zero; w1_b = ir.iadd("784", ir.ishl(ch2, "3"))
    for oi in range(8):
        wo = ir.ld_s(w1_b if oi == 0 else ir.iadd(w1_b, str(oi)))
        bsw = ir.fma(ir.ld_s(hb2 if oi == 0 else ir.iadd(hb2, str(oi))), wo, bsw)
        bdsw = ir.fma(ir.ld_s(ir.iadd(hb2, str(8 + oi))), wo, bdsw)
    sw2, dsw2, ca1, ca2, cb1, cb2 = ld_gh8(ir.iadd(hech_row2, ir.ishl(ch2_64, "3", "i64"), "i64"))
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "144")), sw2); ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "168")), dsw2)
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "48")), ir.fma(bdsw, ca2, ir.fmul(bsw, ca1))); ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "96")), ir.fmul(bdsw, ca1))
    ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "72")), ir.fma(bdsw, cb2, ir.fmul(bsw, cb1))); ir.st_s(ir.iadd(hb2, ir.iadd(ch2, "120")), ir.fmul(bdsw, cb1))
    ir.emit("  br label %s2_e\ns2_z:")
    for off_z in ("48", "72", "96", "120", "144", "168"): ir.st_s(ir.iadd(hb2, ir.iadd(ch2, off_z)), zero)
    ir.emit("  br label %s2_e\npf2_chk:")
    ir.emit(f"  br i1 {ir.icmp('uge', tid, '192')}, label %pf2_ent, label %s2_e\npf2_ent:")
    loc_p = ir.isub(tid, "192"); p16 = ir.ishl("%P", "4"); p8 = ir.ishl("%P", "3")
    ir.emit("  br label %pf2_lp\npf2_lp:")
    idx_p = ir.tmp("pi"); idx_n = ir.tmp("pin")
    ir.emit(f"  {idx_p} = phi i32 [ {loc_p}, %pf2_ent ], [ {idx_n}, %pf2_nx ]")
    ir.emit(f"  br i1 {ir.icmp('slt', idx_p, p16)}, label %pf2_go, label %s2_e\npf2_go:")
    is_sh = ir.icmp("sge", idx_p, p8); rem = ir.sel(is_sh, ir.isub(idx_p, p8), idx_p, "i32")
    p_t = ir.ilshr(rem, "3"); o_t = ir.iand(rem, "7")
    off_p0 = ir.iadd(ir.sel(is_sh, "204", "196", "i32"), o_t); off_p1 = ir.iadd(ir.sel(is_sh, "220", "212", "i32"), o_t)
    pf_fin = zero
    for u in range(H):
        hbp = str(1120 + u * 228)
        m0 = ir.icmp("eq", ld_s_i32(str(1120 + u * 228 + 192)), p_t); m1 = ir.icmp("eq", ld_s_i32(str(1120 + u * 228 + 193)), p_t)
        pf_fin = ir.fadd(pf_fin, ir.fadd(ir.sel(m0, ir.ld_s(ir.iadd(hbp, off_p0)), zero), ir.sel(m1, ir.ld_s(ir.iadd(hbp, off_p1)), zero)))
    ir.emit(f"  br i1 {ir.fcmp('one', pf_fin, zero)}, label %pf2_st, label %pf2_nx\npf2_st:")
    atomic_fadd_rad(ir.iadd("976", ir.zext64(ir.iadd(ir.sel(is_sh, "128", "0", "i32"), rem)), "i64"), pf_fin)
    ir.emit("  br label %pf2_nx\npf2_nx:")
    ir.emit(f"  {idx_n} = add nuw nsw i32 {idx_p}, 64\n  br label %pf2_lp\ns2_e:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %w0_ent, label %s3_hi\nw0_ent:")
    w0_r = ir.ilshr(tid, "3"); w0_c = ir.iand(tid, "7")
    fv_k = ir.ld_s(w0_r); inv_fv_k = ir.ld_s(ir.iadd(w0_r, "1104"))
    w0_row = ir.iadd("16", ir.iadd(ir.imul(w0_r, "48"), w0_c))
    w0_s = [ir.ld_s(w0_row if j == 0 else ir.iadd(w0_row, str(j * 8))) for j in range(6)]
    w0_fins = [zero] * 6; df_fin = zero
    for u in range(H):
        hbu = str(1120 + u * 228)
        rb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("16", w0_r))); drb_h = ir.ld_s(ir.iadd(hbu, ir.iadd("32", w0_r)))
        rv_h = ir.ld_s_const(1120 + u * 228 + 194)
        v_b = ir.iadd(hbu, ir.iadd("48", w0_c)); vd_b = ir.iadd(hbu, ir.iadd("96", w0_c))
        sv = zero; svd = zero
        for j in range(6):
            vj = ir.ld_s(v_b if j == 0 else ir.iadd(v_b, str(j * 8)))
            vdj = ir.ld_s(vd_b if j == 0 else ir.iadd(vd_b, str(j * 8)))
            w0_fins[j] = ir.fma(drb_h, vdj, ir.fma(rb_h, vj, w0_fins[j]))
            sv = ir.fma(w0_s[j], vj, sv); svd = ir.fma(w0_s[j], vdj, svd)
        alpha = ir.fmul(ir.fma(rv_h, drb_h, rb_h), inv_fv_k); beta = ir.fmul(fv_k, ir.fmul(rv_h, rb_h))
        df_fin = ir.fma(ir.fneg(beta), svd, ir.fma(alpha, sv, df_fin))
    w0_goff = ir.iadd("16", ir.iadd(ir.imul(ir.zext64(w0_r), "48", "i64"), ir.zext64(w0_c), "i64"), "i64")
    for j in range(6): atomic_fadd_rad(w0_goff if j == 0 else ir.iadd(w0_goff, str(j * 8), "i64"), w0_fins[j])
    dfs = ir.fadd(df_fin, ir.shfl_xor_f32(df_fin, 1)); dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 2)); dfs = ir.fadd(dfs, ir.shfl_xor_f32(dfs, 4))
    ir.emit(f"  br i1 {ir.icmp('eq', w0_c, '0')}, label %df_st, label %done\ndf_st:")
    atomic_fadd_rad(ir.zext64(w0_r), dfs); ir.emit("  br label %done")

    ir.emit("s3_hi:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '224')}, label %w1_go, label %done\nw1_go:")
    t_w1 = ir.isub(tid, "128")
    for half_i in (0, 1):
        tw = t_w1 if half_i == 0 else ir.iadd(t_w1, "96")
        r1 = ir.ilshr(tw, "3"); o1 = ir.iand(tw, "7")
        w1_fin = zero
        for u in range(H):
            hbu1 = str(1120 + u * 228)
            w1_fin = ir.fma(ir.ld_s(ir.iadd(hbu1, ir.iadd("168", r1))), ir.ld_s(ir.iadd(hbu1, ir.iadd("8", o1))),
                            ir.fma(ir.ld_s(ir.iadd(hbu1, ir.iadd("144", r1))), ir.ld_s(ir.iadd(hbu1, o1)), w1_fin))
        atomic_fadd_rad(ir.iadd("784", ir.zext64(tw), "i64"), w1_fin)
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return ir.finish(), bx, smem_bytes


M2K4M4_N1_ARGS = [
    "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %wT",
    "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %src",
    "ptr addrspace(1) readonly %rev_e", "ptr addrspace(1) readonly %inv_r",
    "ptr addrspace(1) readonly %u", "ptr addrspace(1) readonly %chi",
    "ptr addrspace(1) readonly %dchi_dr", "ptr addrspace(1) readonly %b2",
    "ptr addrspace(1) readonly %ephi", "ptr addrspace(1) readonly %ltype",
    "ptr addrspace(1) readonly %div0", "ptr addrspace(1) readonly %divp",
    "ptr addrspace(1) readonly %inv0", "ptr addrspace(1) readonly %invp",
    "ptr addrspace(1) readonly %mean", "ptr addrspace(1) readonly %inv_std",
    "ptr addrspace(1) %moments", "ptr addrspace(1) writeonly %desc",
    "ptr addrspace(1) %fc", "ptr addrspace(1) %y_atom",
    "ptr addrspace(1) %dm", "ptr addrspace(1) %ro_cache",
    "ptr addrspace(1) readonly %f_true", "ptr addrspace(1) readonly %e_tgts",
    "ptr addrspace(1) %v", "ptr addrspace(1) %sc_acc",
    "ptr addrspace(1) %sc_cnt", "ptr addrspace(1) %scalars",
    "ptr addrspace(1) writeonly %desc_dot", "ptr addrspace(1) writeonly %dfc",
    "ptr addrspace(1) writeonly %bm", "ptr addrspace(1) writeonly %bmd",
    "ptr addrspace(1) %ro_acc",
    "float %pe", "float %pf", "i32 %B", "i32 %N_frame", "i32 %N", "i32 %E",
]


def emit_tr_m2k4m4_n1(fn_name: str = "tr_m2k4m4_n1") -> Tuple[str, int, int]:
    """1-Block (`N == 1, B == 1, !need_scalars`) zero-`gbar` SMEM-persistent fused `m2_v6 -> k4(768t) -> m4_w3p20`.
    Eliminates 2 kernel launches, global `ro_cache` write/read, and `m4` `pa_const` global loads!
    """
    m2_ir, _, _ = emit_tr_m2_v6("tr_m2_tmp")
    k4_ir, _, _ = emit_tr_k4_atom_force_v("tr_k4_tmp", 768, with_scalars=False)
    m4_ir, _, _ = emit_tr_m4_w3p20("tr_m4_tmp")

    # 1. Remove `%ro_cache` global store from m2_v6
    m2_ir = re.sub(
        r"  %\S+ = icmp ult i32 %\S+, 80\n  br i1 %\S+, label %st_roc, label %pc_start\nst_roc:\n(?:  [^\n]+\n)+?  br label %pc_start\n",
        "  br label %pc_start\n",
        m2_ir, count=1,
    )
    # 2. Stash ds0..dds2 from m2_v6 Phase C into SMEM[6032..6607] (above m2_v6's _b222_B[6016..6030]!)
    m_cch = re.search(r"l0_a:.*?add (?:nuw nsw )?i32 5612, (%\S+)", m2_ir, re.S)
    c_ch_v = m_cch.group(1)

    def _stash_fc_slot(ir_s: str, blk_lbl: str, dst_a: int, dst_b: int) -> str:
        idx_b = ir_s.index(f"{blk_lbl}:\n")
        idx_e = ir_s.index("  br label %", idx_b)
        seg = ir_s[idx_b:idx_e]
        stores = re.findall(r"  store float (%\S+), ptr addrspace\(1\) (%\S+), align 4", seg)
        assert len(stores) == 3, f"{blk_lbl}: expected 3 global stores, got {len(stores)}"
        ds_val, dds_val = stores[1][0], stores[2][0]
        extra = (
            f"  %stf_{dst_a} = add nuw nsw i32 {dst_a}, {c_ch_v}\n"
            f"  %stp_{dst_a} = getelementptr float, ptr addrspace(3) @global_smem, i32 %stf_{dst_a}\n"
            f"  store float {ds_val}, ptr addrspace(3) %stp_{dst_a}, align 4\n"
            f"  %stf_{dst_b} = add nuw nsw i32 {dst_b}, {c_ch_v}\n"
            f"  %stp_{dst_b} = getelementptr float, ptr addrspace(3) @global_smem, i32 %stf_{dst_b}\n"
            f"  store float {dds_val}, ptr addrspace(3) %stp_{dst_b}, align 4\n"
        )
        return ir_s[:idx_e] + extra + ir_s[idx_e:]

    m2_ir = _stash_fc_slot(m2_ir, "l0_a", 6032, 6128)
    m2_ir = _stash_fc_slot(m2_ir, "l1_a", 6224, 6320)
    m2_ir = _stash_fc_slot(m2_ir, "l2_a", 6416, 6512)

    # 3. Skip redundant `pc_fc/pc_roc/pc_ist/pc_wa` global loads in m4_w3p20 (already resident in SMEM[5600..6639]!)
    m4_ir, nsub = re.subn(
        r"pc_fc:\n(  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 %\S+\n  store float 0x0000000000000000, ptr addrspace\(3\) %\S+, align 4\n).*?pc_ge:",
        r"pc_fc:\n\1  br label %pa_s0\npc_ge:",
        m4_ir, count=1, flags=re.S,
    )
    assert nsub == 1, "pc_fc patch failed in m4_w3p20"

    d2, b2 = _extract_body_and_decls(m2_ir, "tr_m2_tmp", "m2", "%bid")
    d4k, b4k = _extract_body_and_decls(k4_ir, "tr_k4_tmp", "k4", "%bid")
    b4k = [ln.replace("%v_out", "%v") for ln in b4k]
    d4m, b4m = _extract_body_and_decls(m4_ir, "tr_m4_tmp", "m4", "%bid")
    all_decls = sorted(d2 | d4k | d4m | {
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare void @llvm.musa.membar.gl() #2",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })

    # Register-buffered SMEM relocation `[m2_v6] -> [m4_w3p20 5600..6639]` (zero aliasing!):
    #   t in 0..39:    5312+t -> 5600+t (wa[40])
    #   t in 40..149:  5382+t -> 5600+t (inv_std[70] + mom[40])
    #   t in 150..229: 5382+t -> 5642+t (ro_cache[80])
    #   t in 230..325: 5670+t -> 6314+t (w3[96])
    #   t in 326..767: 5706+t -> 5642+t (ds0..ds2[0..441]: 6032..6473 -> 5968..6409)
    #   Batch B (t < 134): 6474+t -> 6410+t (6474..6607 -> 6410..6543)
    reloc = [
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %r_lt40  = icmp ult i32 %tid, 40",
        "  %r_lt150 = icmp ult i32 %tid, 150",
        "  %r_lt230 = icmp ult i32 %tid, 230",
        "  %r_lt326 = icmp ult i32 %tid, 326",
        "  %r_so1 = select i1 %r_lt40, i32 5312, i32 5382",
        "  %r_so2 = select i1 %r_lt230, i32 %r_so1, i32 5670",
        "  %r_so3 = select i1 %r_lt326, i32 %r_so2, i32 5706",
        "  %r_srcA = add nuw nsw i32 %r_so3, %tid",
        "  %r_do1 = select i1 %r_lt150, i32 5600, i32 5642",
        "  %r_do2 = select i1 %r_lt230, i32 %r_do1, i32 6314",
        "  %r_do3 = select i1 %r_lt326, i32 %r_do2, i32 5642",
        "  %r_dstA = add nuw nsw i32 %r_do3, %tid",
        "  %r_spA = getelementptr float, ptr addrspace(3) @global_smem, i32 %r_srcA",
        "  %r_vA = load float, ptr addrspace(3) %r_spA, align 4",
        "  %r_hasB = icmp ult i32 %tid, 134",
        "  br i1 %r_hasB, label %r_ldB, label %r_mB",
        "r_ldB:",
        "  %r_srcB = add nuw nsw i32 6474, %tid",
        "  %r_spB = getelementptr float, ptr addrspace(3) @global_smem, i32 %r_srcB",
        "  %r_vB0 = load float, ptr addrspace(3) %r_spB, align 4",
        "  br label %r_mB",
        "r_mB:",
        "  %r_vB = phi float [ %r_vB0, %r_ldB ], [ 0.000000e+00, %m2__exit ]",
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %r_dpA = getelementptr float, ptr addrspace(3) @global_smem, i32 %r_dstA",
        "  store float %r_vA, ptr addrspace(3) %r_dpA, align 4",
        "  br i1 %r_hasB, label %r_stB, label %r_dn",
        "r_stB:",
        "  %r_dstB = add nuw nsw i32 6410, %tid",
        "  %r_dpB = getelementptr float, ptr addrspace(3) @global_smem, i32 %r_dstB",
        "  store float %r_vB, ptr addrspace(3) %r_dpB, align 4",
        "  br label %r_dn",
        "r_dn:",
        "  tail call void @llvm.musa.syncthreads.lm()",
    ]

    smem_bytes = 6692 * 4
    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(M2K4M4_N1_ARGS)}) local_unnamed_addr #0 {{",
        "entry:",
        "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %tid = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        "  br label %m2_entry",
        *b2,
        *reloc,
        "  br label %k4_entry",
        *b4k,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  br label %m4_entry",
        *b4m,
        "  ret void",
        "}", "",
        "attributes #0 = { nofree nounwind }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 768}}', "",
    ]
    return "\n".join(lines) + "\n", 768, smem_bytes
