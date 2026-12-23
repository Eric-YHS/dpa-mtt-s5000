"""Stage-2 v22 (:v11) MTT S5000 Pure-FP32 + Exact-FP64 Native MTGPU IR Emitters.

100% white-box, self-contained, zero external scratch dependencies.
Strict compliance:
  - Pure IEEE FP32 force path (zero fp16x3, zero TF32, zero AMP, zero DOUBLE_CAST)
  - Exact FP64 coordinates, energy, virial, and Nosé-Hoover / Velocity-Verlet integrator (zero fastmath!)
  - Runtime N, CAP, K (1..4), N_BINS (256), rcut = 6.0 A
  - Every superkernel / Pass-2 emits both fast-cell & `full`-cell and both `_ns`/`_nb` & thin-slab `_ec`/`_rc` variants
  - Zero `writeonly %force` UB on `atomicrmw fadd` kernels
"""
from __future__ import annotations

import inspect
import re

import emit_infer_v9 as v9
import emit_infer_v19 as v19
import emit_infer_v21 as v21

_FASTMATH_ANY_RE = re.compile(r"(?<![%A-Za-z0-9_.$-])(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\b")
_FORBIDDEN_FP32_RE = re.compile(
    r"(?<![%A-Za-z0-9_.$-])(?:half|bfloat|double|fast|nnan|ninf|nsz|tf32|fp16)\b"
)


def audit_v22_ir(fn_name: str, ir_txt: str, nthreads: int, *, is_fp64_integ: bool = False) -> None:
    """Strict compile-time compliance audit for Stage-2 v22 (:v11) kernels."""
    if "atomicrmw fadd" in ir_txt and "writeonly %force" in ir_txt:
        raise AssertionError(f"[{fn_name}] LLVM UB: `writeonly %force` on `atomicrmw fadd` kernel")
    if "writeonly %force" in ir_txt:
        raise AssertionError(f"[{fn_name}] forbidden `writeonly %force` attribute")
    def_pat = f"define mtgpu_kernel void @{fn_name}("
    if ir_txt.count(def_pat) != 1:
        raise AssertionError(f"[{fn_name}] missing unique definition `{def_pat}`")
    if f'!{{ptr @{fn_name}, !"maxntidx", i32 {nthreads}}}' not in ir_txt:
        raise AssertionError(f"[{fn_name}] mismatched maxntidx={nthreads}")
    body_s = ir_txt.index(def_pat)
    body_e = ir_txt.index("\n}\n", body_s)
    body = ir_txt[body_s:body_e]
    if is_fp64_integ:
        m_fm = _FASTMATH_ANY_RE.search(body)
        if m_fm:
            raise AssertionError(f"[{fn_name}] FP64 integrator must have zero fastmath, found {m_fm.group(0)!r}")
        if re.search(r"(?<![%A-Za-z0-9_.$-])(?:half|bfloat|tf32|fp16)\b", body):
            raise AssertionError(f"[{fn_name}] unexpected half/bfloat/tf32/fp16 in FP64 integrator")
    else:
        m_bad = _FORBIDDEN_FP32_RE.search(body)
        if m_bad:
            raise AssertionError(f"[{fn_name}] forbidden token {m_bad.group(0)!r} in pure-FP32 kernel")


# =============================================================================
# 1. G06-L `ks2_xor + ks2_rot` Superkernel (`v22_ks2_{xy,full}_xrot_{ns,ec}`, 80r/4b/0B)
# =============================================================================

def _make_ks2_xrot_mlp():
    """Patch `v9.emit_2x4_ks2_mlp_ba` with `dh1/ds1` register forwarding + `ks2_xor` + odd-row SMEM rotation."""
    src = inspect.getsource(v9.emit_2x4_ks2_mlp_ba)
    src = v21._once(src, "st_my4(0, vadd_v(ld_my4(1), s1), False)", "st_my4(0, vadd_v(h0, s1), False)")
    src = v21._once(src, "st_my4(3, ds1, True)", "ir.syncthreads()")
    src = v21._once(src, "ds1r = ld_my4(3); st_my4(3, dh1, False)", "ds1r = ds1")
    src = v21._once(src, "vadd_v(ld_my4(3), t1)", "vadd_v(dh1, t1)")
    src = v21._splice(
        src,
        "            s0 = ir.fadd(ir.sel(b_sel",
        "            c0s.append",
        '            s0 = ir.fadd(e[0], ir.shfl_xor_f32(e[2], "8"))\n'
        '            s1 = ir.fadd(e[1], ir.shfl_xor_f32(e[3], "8"))\n',
    )
    src = v21._once(src, '    b_sel = ir.icmp("ne", ks, "0")', "")
    src = v21._once(
        src,
        "    def st_my4(buf, v4, sync=True):",
        '    odd_store = rotate_rows(ir, my_base, "1", 1)\n'
        '    hidden_read = rotate_rows(ir, x_base, ks, 1)\n'
        '    def st_my4(buf, v4, sync=True, final=False):',
    )
    src = v21._once(
        src,
        "ir.iadd(str(bo + M), my_base), e[2]",
        "ir.iadd(str(bo + M), my_base if final else odd_store), e[2]",
    )
    src = v21._once(
        src,
        "b0, b1 = ld_s2v(ir.iadd(str(bo + M), my_base))",
        "b0, b1 = ld_s2v(ir.iadd(str(bo + M), odd_store))",
    )
    src = v21._once(
        src,
        "src_buf * stride_buf), x_base)",
        'src_buf * stride_buf), x_base if tag == "l0" else hidden_read)',
    )
    final_s = 'st_my4(0, mm("b0", "%w0T", 96, 1), False)'
    v21._require(src.count(final_s) == 2, f"expected 2 ks2 b0 store sites, got {src.count(final_s)}")
    src = src.replace(final_s, final_s[:-1] + ", final=True)")
    return v21._specialize(v9.emit_2x4_ks2_mlp_ba, src, rotate_rows=v21._rotate_rows)


def emit_v22_ks2_xrot_ir(fn_name: str, cell_mode: str = "full", no_self: bool = False) -> tuple[str, int, int]:
    """Emit G06-L :v11 winner `v22_ks2_{xy,full}_xrot_{ns,ec}` (`80r/4b/0B`, `d_w_ks2_xor`, `opt`, `safe_cr`)."""
    v21._require(cell_mode in ("xy", "full"), f"bad cell_mode {cell_mode}")
    ir0, nth, sm = v9.emit_sup_m16_v16_ir(fn_name, split_s0=True, u72=3, u96=4, pf_w=2, pf_x=2)
    if no_self:
        ir0 = v9.patch_sup16_noself_ir(ir0)
    ir0 = v9.patch_pf_lds2(v9.patch_sup_trim_roba_g4(v9.patch_sup16_del_rf0_racefree(ir0), 16, 2240, 3776, 1216, 366))

    i_lce = ir0.index("p1_lce:\n")
    i_p1_s = ir0.index("\n", ir0.index("syncthreads.lm()", i_lce)) + 1
    i_p1_sy = ir0.index("p1_sy:\n", i_p1_s)
    i_p1_e = ir0.index("\n", ir0.index("syncthreads.lm()", i_p1_sy)) + 1
    p1_txt, decls = v21._emit_g06l_3grp_vec_p1(no_self=no_self)
    ir0 = ir0[:i_p1_s] + p1_txt + ir0[i_p1_e:]
    for d in sorted(decls):
        if d not in ir0:
            ir0 = ir0.replace("define ", d + "\ndefine ", 1)

    i_rf = ir0.index("rf2_s:")
    i_s = ir0.index("\n", ir0.index("syncthreads", i_rf)) + 1
    i_b0 = ir0.index("b0_rs:")
    i_e = ir0.index("\n", ir0.index("syncthreads", i_b0)) + 1
    mlp_fn = _make_ks2_xrot_mlp()
    ir0 = ir0[:i_s] + mlp_fn(u72=6, u96=8, pf_w=3, pf_x=2, b0_skip=True, OFF_BUFA=2240) + ir0[i_e:]

    ir0 = v9.patch_sup_i32_sel(v9.patch_rfr_kill_silu_src012(ir0), "full")
    ir0 = v21._setup_m16_packed(ir0, packed=True)
    ir0 = v9.patch_sup_cell_mode(ir0, cell_mode, expect_n=2)
    st = ir0.index(" = getelementptr float, ptr addrspace(1) %w1,")
    en = ir0.index("b0_go:", st)
    ir0 = ir0[:st] + v19.scalarize_bst4_src12(ir0[st:en]) + ir0[en:]
    ir0 = v19._apply_opt_attr(v9.add_invariant_load_md(ir0), "opt")
    ir0 = v19.apply_fastmath_preset(ir0, "safe_cr")
    audit_v22_ir(fn_name, ir0, nth, is_fp64_integ=False)
    return ir0, nth, sm


# =============================================================================
# 2. G06-L & A01-M Pass-2 Winners (`p2s_v22_s2p_e8_nmin`, `p2s_v22_trim_e16_r32`)
# =============================================================================

def emit_v22_p2s_s2p_e8_nmin_ir(fn_name: str, skip_self_br: bool = True) -> tuple[str, int, int]:
    """Emit G06-L :v11 Pass-2 winner `p2s_v22_s2p_e8_nmin_{nb,rc}` (`204r/4b/0B`, `row_i32=True`, `fastmath=None`, `minsize`)."""
    ir0, nth, sm = v21.emit_v21_p2s_simd2p_ir(
        fn_name,
        e_split=8,
        skip_self_br=skip_self_br,
        row_i32=True,
        block_threads=128,
        fence_ij=False,
        preload_j=0,
        use_mul_bst4=True,
        fastmath=None,
    )
    v21._require("optsize" in ir0, f"{fn_name}: expected optsize anchor before minsize swap")
    ir0 = ir0.replace("optsize", "minsize")
    v21._require("minsize" in ir0 and "optsize" not in ir0, f"{fn_name}: optsize -> minsize swap failed")
    audit_v22_ir(fn_name, ir0, nth, is_fp64_integ=False)
    return ir0, nth, sm


def emit_v22_p2s_trim_e16_r32_ir(fn_name: str, skip_self_br: bool = True) -> tuple[str, int, int]:
    """Emit A01-M :v11 Pass-2 winner `p2s_v22_trim_e16_r32_{nb,rc}` (`184r/5b/0B`, `row_i32=True`, `minsize`, no `mul_bst4`)."""
    ir0, nth, sm = v9.emit_p2s_v16_trim_ir(
        fn_name,
        e_split=16,
        skip_self_br=skip_self_br,
        row_i32=True,
        block_threads=128,
        interleave_j=True,
    )
    ir0 = v9.add_minsize_attr(v9.add_invariant_load_md(ir0))
    v21._require("minsize" in ir0 and "@llvm.musa.mul.f.bst4.src1" not in ir0, f"{fn_name}: unexpected attr/mul_bst4")
    audit_v22_ir(fn_name, ir0, nth, is_fp64_integ=False)
    return ir0, nth, sm


# =============================================================================
# 3. Exact-FP64 Estrin + Spare-Warp Early-NH Integrators (A01-M, G06-S, A08-S)
# =============================================================================

def emit_v22_integ_coop_64_b32_nc_ir(fn_name: str = "integ_coop_v21_64_b32_nc") -> tuple[str, int, int]:
    """Emit A01-M :v11 FP64 exact cooperative integrator (`64t`, `mailboxes=32`, `early=True`, `77r/24b/0B`, 0 fastmath)."""
    fn = v19.emit_integ_coop_fast_v19_ir
    source = inspect.getsource(fn)
    source = v21._once(source, "(warps + 1) * 8", "(warps + 5) * 8")
    source = v21._once(
        source,
        'slots = [(lane, lower_live), (upper, ir.op("icmp ult", upper, "%n_blks"))]',
        "slots = [(lane, lower_live)]",
    )
    source = v21._once(source, "ir.dadd(*terms)", "terms[0]")
    anchor = '    ir.branch(ir.op("and", root, warp0, "i1"), "invalidate", "inputs")'
    early_ir = (
        '    owner = ir.op("icmp eq", tid, early_tid)\n'
        '    ir.branch(ir.op("and", root, owner, "i1"), "nh.prefix", "nh.resume")\n'
        '    ir.label("nh.prefix")\n'
        '    inv0, x1, x2, x3 = [ir.load("%nh", slot, "double") for slot in (11, 1, 2, 3)]\n'
        '    quarter = ir.dmul(_cf_lit(0.25), "%dt")\n'
        '    for slot, value in enumerate(_chain((x1, x2, x3), inv0, quarter)[1:], 3):\n'
        '        ir.store(_CF_SM, slot, value, "double")\n'
        '    ir.jump("nh.resume")\n'
        '    ir.label("nh.resume")\n'
    )
    source = v21._once(source, anchor, early_ir + anchor)
    source = v21._splice(
        source,
        "    inv_td2, inv_tt, conv, f0, s0, t0, step0 = ",
        '    ir.jump("gather")',
        '    inv_td2, inv_tt, conv, f0, step0 = [ir.load("%nh", slot, "double") for slot in (11, 12, 13, 1, 7)]\n'
        '    dt4 = ir.dmul(_cf_lit(0.25), "%dt")\n'
        '    prep_v = (inv_td2, inv_tt, conv, step0, dt4, f0, *(ir.load(_CF_SM, slot, "double") for slot in range(3, 7)))\n',
    )
    ir0, nth, sm = v21._specialize(fn, source, early_tid=32)(
        fn_name, 64, do_skin_check=False, clear_reb_pb=True, estrin=True
    )
    audit_v22_ir(fn_name, ir0, nth, is_fp64_integ=True)
    return ir0, nth, sm


def emit_v22_integ_1p_e_ir(
    fn_name: str,
    block_n: int,
    do_skin_check: bool,
    clear_reb_pb: bool,
    early_helper_tid: int,
) -> tuple[str, int, int]:
    """Emit G06-S (`192t`) & A08-S (`288t`) exact-FP64 Estrin + spare-warp early-NH 1-pass integrator (`optsize`, 0 fastmath)."""
    src = inspect.getsource(v19.emit_integ_1p_v19_ir)
    src = v21._once(
        src,
        "exp64_fn = _estrin_exp64_deg4 if early_helper_tid is not None else _horner_exp64_deg4",
        "exp64_fn = _estrin_exp64_deg4",
    )
    fn = v21._specialize(v19.emit_integ_1p_v19_ir, src)
    ir0, nth, sm = fn(
        fn_name,
        block_n=block_n,
        do_skin_check=do_skin_check,
        clear_reb_pb=clear_reb_pb,
        defer_pos_fz=False,
        idle_tail=True,
        early_helper_tid=early_helper_tid,
    )
    ir0 = v9.add_optsize_attr(ir0)
    audit_v22_ir(fn_name, ir0, nth, is_fp64_integ=True)
    return ir0, nth, sm
