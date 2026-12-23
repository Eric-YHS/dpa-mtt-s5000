"""Stage-2 v21 (:v9) MTT S5000 Pure-FP32 Native MTGPU IR Emitters.

100% white-box, self-contained, zero external scratch dependencies.
Strict compliance:
  - Pure IEEE FP32 force path (zero fp16x3, zero TF32, zero AMP, zero DOUBLE_CAST)
  - Exact FP64 coordinates, energy, virial, and Nosé-Hoover / Velocity-Verlet integrator
  - Runtime N, CAP, K (1..4), N_BINS (256), rcut = 6.0 A
  - Every kernel emits both fast-cell & general `full`-cell and both `_ns`/`_nb` & thin-slab `_ec`/`_rc` variants
  - Zero `writeonly %force` UB on atomicrmw fadd kernels
"""
from __future__ import annotations

import inspect
import re

import emit_infer_v9 as v9
import emit_infer_v19 as v19
from emit_infer_v5 import INV_RC, S3, _shfl_sum_n
from mtgpu_ir import MtgpuIR, f32_lit

CONST468_FLOATS = 436 + 4 * 8  # 256 pf + 16 wa1+I + 16 wa2+I + 8 wp2 + 70 mean + 70 inv_std + 32 te
FLEX_GRID = 56 * 3             # 168 CTAs (3 CTAs/SM x 56 SMs)
_SYNC_LM = "  tail call void @llvm.musa.syncthreads.lm()\n"
_VEC4 = "<4 x float>"


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _once(text: str, old: str, new: str) -> str:
    cnt = text.count(old)
    _require(cnt == 1, f"expected unique anchor (got {cnt}): {old[:80]!r}")
    return text.replace(old, new, 1)


def _section(text: str, begin: str, end: str, new: str) -> str:
    start = text.index(begin)
    stop = text.index(end, start + len(begin))
    return text[:start] + new + text[stop:]


def _splice(text: str, start: str, end: str, replacement: str, after: str = "") -> str:
    begin = text.index(start, text.index(after) if after else 0)
    return text[:begin] + replacement + text[text.index(end, begin):]


def _specialize(fn, source: str | None = None, **bindings):
    scope = dict(fn.__globals__, **bindings)
    exec(compile(source or inspect.getsource(fn), f"<v21:{fn.__name__}>", "exec"), scope)
    return scope[fn.__name__]


# =============================================================================
# 1. M=4 S-Scale & G06-M Superkernels (5-group & 3-group, XOR-row ks8, packed 468B const)
# =============================================================================

def _fold_five_m4(source: str) -> str:
    source = _section(source, "    r0 = [ir.shfl_sum32(a0p", "        ir.st_s(ir.iadd(str(OFF_MOM + c * M), la0)", r'''    radial = fold(ir, ln0, a0p[2:], 32)
    r0 = [ir.shfl_sum32(value) for value in a0p[:2]]
    active = ir.icmp('eq', ir.iand(ln0, '3'), '0')
    ir.emit(f"  br i1 {active}, label %radial_sw, label %p1_sy\nradial_sw:")
    ir.st_s(ir.iadd(str(OFF_MOM + 2 * M), ir.iadd(ir.iand(ln0, '28'), la0)), radial)
    ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %s0_sw, label %p1_sy\ns0_sw:")
    for c in range(2):
''')
    return _section(source, "    ra_v = [_shfl_sum_n(", '    ir.emit("  br label %p1_sy', r'''    angular = fold(ir, ln_a, aap, 16)
    active = ir.icmp('eq', ir.iand(ln_a, '1'), '0')
    ir.emit(f"  br i1 {active}, label %an_sw, label %p1_sy\nan_sw:")
    channel = ir.iadd(ir.ishl(grp, '3'), ir.ilshr(ln_a, '1'))
    ir.st_s(ir.iadd(str(OFF_MOM + 10 * M), ir.iadd(ir.ishl(channel, '2'), la_a)), angular)
''')


def _xor4_m4(source: str, rotate_rows: bool) -> str:
    anchor = source.index("        e1 = _extract4_v7(ir, an1)")
    source = source[:anchor] + _section(source[anchor:], "        b0 = ir.icmp(", "    if reg_res:", '''        if rotate_rows and tag != 'l0':
            rows = [ir.fadd(left, ir.shfl_xor_f32(right, '2')) for left, right in zip(e0, e1)]
        else:
            odd = ir.icmp('ne', ir.iand(ks, '1'), '0')
            rows = [ir.fadd(ir.sel(odd, right, left), ir.shfl_xor_f32(ir.sel(odd, left, right), '2'))
                    for left, right in zip(e0, e1)]
        low = ir.fadd(rows[0], ir.shfl_xor_f32(rows[1], '4'))
        high = ir.fadd(rows[2], ir.shfl_xor_f32(rows[3], '4'))
        return ir.fadd(low, ir.shfl_xor_f32(high, '8'))

''')
    if rotate_rows:
        source = _section(source, "    def st_my(", "    def ld_my(", '''    swizzle = ir.tmp('sm_row')
    ir.emit(f"  {swizzle} = xor i32 {my_off}, {ir.iand(c_out, '1')}")

    def st_my(buf, val, sync=True, final=False):
        ir.st_s(ir.iadd(str(OFF_BUFA + buf * stride_buf), my_off if final else swizzle), val)
        if sync:
            ir.syncthreads()

''')
        source, count = re.subn(r"st_my\(0, dd, (True|False)\)", r"st_my(0, dd, \1, final=True)", source)
        _require(count == 2, f"expected 2 final st_my(0, dd, ...) sites, got {count}")
    return source


def _packed_setup_m4(text: str) -> str:
    """Copy 468-float table via 117 float4 loads + 9-float cell & 4-int act_cnt zero in parallel."""
    tid = re.search(r"^  (%\w+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", text, re.M)[1]
    begin = re.search(r"^  %\w+ = mul i32 %K, %K$", text, re.M).start()
    end = text.index("p1_lce:\n", begin)
    old = text[begin:end]
    _require(
        all(tok in old for tok in ("%wa1,", "%wa2,", "%wp2,", "%te,", "%mean,", "%inv_std,",
                                   "%cell,", "z_act:", "add i32 688,", "add i32 496,")),
        "m4 constant SMEM layout mismatch",
    )
    _require(text[end:].startswith("p1_lce:\n" + _SYNC_LM), "missing p1_lce syncthreads")
    dims = "".join(re.findall(r"^  %\w+ = (?:sext i32 %CAP to i64|sub i32 %N_BINS, 1)\n", old, re.M))
    return text[:begin] + dims + f"""  %sm_copy = icmp ult i32 {tid}, {CONST468_FLOATS // 4}
  br i1 %sm_copy, label %sm_const, label %sm_aux
sm_const:
  %sm_offset = shl i32 {tid}, 2
  %sm_idx = zext i32 %sm_offset to i64
  %sm_src = getelementptr float, ptr addrspace(1) %pf_packed, i64 %sm_idx
  %sm_values = load <4 x float>, ptr addrspace(1) %sm_src, align 16
  %sm_dst = getelementptr float, ptr addrspace(3) @global_smem, i32 %sm_offset
  store <4 x float> %sm_values, ptr addrspace(3) %sm_dst, align 16
  br label %p1_lce
sm_aux:
  %sm_lane = sub i32 {tid}, 128
  %sm_cell = icmp ult i32 %sm_lane, 9
  br i1 %sm_cell, label %sm_load, label %p1_lce
sm_load:
  %sm_coord = zext i32 %sm_lane to i64
  %sm_in = getelementptr float, ptr addrspace(1) %cell, i64 %sm_coord
  %sm_value = load float, ptr addrspace(1) %sm_in, align 4
  %sm_cidx = add i32 %sm_lane, 496
  %sm_out = getelementptr float, ptr addrspace(3) @global_smem, i32 %sm_cidx
  store float %sm_value, ptr addrspace(3) %sm_out, align 4
  %sm_zero = icmp ult i32 %sm_lane, 4
  br i1 %sm_zero, label %sm_clear, label %p1_lce
sm_clear:
  %sm_aidx = add i32 %sm_lane, 688
  %sm_act = getelementptr i32, ptr addrspace(3) @global_smem, i32 %sm_aidx
  store i32 0, ptr addrspace(3) %sm_act, align 4
  br label %p1_lce
""" + text[end:]


def emit_v21_sup_m4_ir(
    fn_name: str,
    cell_mode: str = "full",
    groups: int = 3,
    u96: int = 6,
    pf_w: int = 2,
    mlp_mode: str = "scalar",
    no_self: bool = False,
    rotate_rows: bool = True,
    fastmath: str | None = None,
    opt_attr: str | None = None,
) -> tuple[str, int, int]:
    """Emit Stage-2 v21 M=4 superkernel (`d_sp_t4`, `d_const468_t4`, `d_w_ks8_xor`)."""
    _require(cell_mode in ("xy", "ortho", "tri", "full"), f"bad cell_mode {cell_mode}")
    _require(groups in (3, 5), f"bad groups {groups}")
    common = dict(u96=u96, pf_w=pf_w, reg_res=True)
    if groups == 3:
        base = v19.emit_sup_m4_3grp_v20_ir
        emit = _specialize(base, _xor4_m4(inspect.getsource(base), rotate_rows), rotate_rows=rotate_rows)
        text, threads, shared = emit(
            fn_name, cell_mode=cell_mode, no_self=no_self,
            b0_skip9w=True, fold_p1=True, fastmath=None, **common,
        )
    else:
        base = v9.emit_sup_m4_5grp_ks8_2x4_bst4_ir
        source = _xor4_m4(_fold_five_m4(inspect.getsource(base)), rotate_rows)
        inner = _specialize(base, source, rotate_rows=rotate_rows, fold=v19._fold_channels_v20)
        outer = v9.emit_sup_m4_v12_stg4_ir
        emit = _specialize(outer, inspect.getsource(outer), emit_sup_m4_5grp_ks8_2x4_bst4_ir=inner)
        text, threads, shared = emit(fn_name, **common)
        if no_self:
            text = v9.patch_sup4_noself_ir(text)
        text = v9.patch_sup_trim_roba_g4(v9.patch_sup4_del_rf0_sync(text), 4, 960, 1344, 704, 366)
        text = v9.patch_kill_p1_src012(v9.patch_sup4_p1_t4(text))
        text = v9.patch_sup_i32_sel(v9.patch_sup4_b0_skip9w(text), "full")
        text = v9.patch_sup_cell_mode(text, cell_mode, expect_n=2)
        text = v9.add_optsize_attr(v9.add_invariant_load_md(text))

    if mlp_mode == "mixed":
        start = text.index(" = getelementptr float, ptr addrspace(1) %w1,")
        end = text.index("b0_go:" if groups == 3 else "b0_sk_go:", start)
        text = text[:start] + v19.scalarize_bst4_src12(text[start:end]) + text[end:]
    elif mlp_mode == "scalar":
        text = v19.scalarize_bst4_src12(text, "rf2_s:")
    else:
        _require(mlp_mode == "vec", f"bad mlp_mode {mlp_mode}")

    text = _packed_setup_m4(text).replace("fdiv arcp float", "fdiv float")
    if opt_attr == "min":
        text = text.replace("optsize", "minsize")
    elif opt_attr == "opt":
        text = text.replace("minsize", "optsize")
    if fastmath and fastmath != "none":
        text = v19.apply_fastmath_preset(text, fastmath)
    return text, threads, shared


# =============================================================================
# 2. M=12 / Flex / M=16 (A01-M, A08-M, G06-L) Superkernels + Early-Prefetch P2S + Coop b64
# =============================================================================

def _setup_m16_packed(text: str, packed: bool = True) -> str:
    prefix, rest = text.split("z_act_e:\n")
    aux, rest = rest.split("p1_lce:\n")
    _require(aux.startswith(_SYNC_LM) and rest.startswith(_SYNC_LM) and aux.count(_SYNC_LM) == 1,
             "m16 init barrier mismatch")
    aux = aux[len(_SYNC_LM):]
    _require(not re.search(r"load .*addrspace\(3\)|atomicrmw", aux), "m16 init LDS dependency")
    if not packed:
        return prefix + "z_act_e:\n" + aux + "p1_lce:\n" + rest
    first, = re.finditer(r"^  %\w+ = mul i32 %K, %K$", prefix, re.M)
    _require("l_pf:" in prefix[first.start():] and "l_te_e:" in prefix and "z_act:" in prefix,
             "m16 const table layout mismatch")
    copy = f"""  %pack.live = icmp ult i32 %tid_1, {CONST468_FLOATS // 4}
  br i1 %pack.live, label %pack.copy, label %pack.end
pack.copy:
  %pack.off = shl i32 %tid_1, 2
  %pack.idx = zext i32 %pack.off to i64
  %pack.src = getelementptr float, ptr addrspace(1) %pf_packed, i64 %pack.idx
  %pack.vec = load <4 x float>, ptr addrspace(1) %pack.src, align 16
  %pack.dst = getelementptr float, ptr addrspace(3) @global_smem, i32 %pack.off
  store <4 x float> %pack.vec, ptr addrspace(3) %pack.dst, align 16
  br label %pack.end
pack.end:
  %pack.atom = sub i32 %tid_1, 320
  %pack.clear = icmp ult i32 %pack.atom, 16
  br i1 %pack.clear, label %z_act, label %z_act_e
z_act:
  %pack.slot = add i32 %pack.atom, 1200
  %pack.cnt = getelementptr i32, ptr addrspace(3) @global_smem, i32 %pack.slot
  store i32 0, ptr addrspace(3) %pack.cnt, align 4
  br label %z_act_e
z_act_e:
  %pack.pad = sub i32 %tid_1, 128
  %pack.cell = sub i32 %tid_1, 352
"""
    cell_test, = re.finditer(r"^  %\w+ = icmp ult i32 %tid_1, 9$", aux, re.M)
    pad, cell = aux[:cell_test.start()], aux[cell_test.start():]
    _require("i64 %z64_3" not in cell and "p1_lc:" in cell, "m16 cell load tid mismatch")
    return (prefix[:first.start()] + copy + pad.replace("%tid_1", "%pack.pad") +
            cell.replace("%tid_1", "%pack.cell") + "p1_lce:\n" + rest)


def _fold_store_m16(ir, lane, column, values, first, width, lanes):
    _require(len(values) % width == 0 and lanes in (8, 16) and width in (8, 16) and lanes >= width,
             "fold_store width mismatch")
    channel = lane if lanes == width else ir.ilshr(lane, "1")
    address = ir.iadd(ir.ishl(channel, "4"), column)
    for offset in range(0, len(values), width):
        value = v19._fold_channels_v20(ir, lane, values[offset:offset + width], lanes)
        if lanes != width:
            write, done = ir.lbl("scatter"), ir.lbl("resume")
            live = ir.icmp("eq", ir.iand(lane, "1"), "0")
            ir.emit(f"  br i1 {live}, label %{write}, label %{done}\n{write}:")
        ir.st_s(ir.iadd(str(512 + (first + offset) * 16), address), value)
        if lanes != width:
            ir.emit(f"  br label %{done}\n{done}:")


def _flex_hi(ir, lane, column, values, big):
    partial = [v19._fold_channels_v20(ir, lane, values[start:start + 8], 8) for start in (0, 8)]
    partial.extend(v9._shfl_sum_n(ir, val, 8) for val in values[16:])
    ir.emit(f"  br i1 {big}, label %hi_join, label %hi_pair\nhi_pair:")
    merged = [ir.fadd(val, ir.shfl_xor_f32(val, "8")) for val in partial]
    ir.emit("  br label %hi_join\nhi_join:")
    reduced = []
    for single, pair in zip(partial, merged):
        out = ir.tmp("folded")
        ir.emit(f"  {out} = phi float [ {single}, %hi_done ], [ {pair}, %hi_pair ]")
        reduced.append(out)
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %hi_put, label %p1_sy\nhi_put:")
    address = ir.iadd(ir.ishl(lane, "4"), column)
    for index, value in enumerate(reduced[:2]):
        ir.st_s(ir.iadd(str(512 + (22 + 8 * index) * 16), address), value)
    return reduced[2:]


def _rotate_rows(ir, row, split, shift: int):
    rotated = ir.tmp("rot")
    ir.emit(f"  {rotated} = xor i32 {row}, {ir.ishl(split, str(shift))}")
    return rotated


def _ks4_xor_source(source: str, flex: bool, rotate: bool, forward: bool) -> str:
    source = _splice(source, "            p0 = ir.fadd(ir.sel(b0,", "        return pack", '''            p0 = ir.fadd(e[0], ir.shfl_xor_f32(e[1], "4"))
            p2 = ir.fadd(e[2], ir.shfl_xor_f32(e[3], "4"))
            out_r.append(ir.fadd(p0, ir.shfl_xor_f32(p2, "8")))
''')
    if rotate:
        source = _once(source, "def st_my_v(buf: int, vec: str, sync: bool = True):",
                       "def st_my_v(buf: int, vec: str, sync: bool = True, final=False):")
        if flex:
            source = _once(source, '        _, _, _, _, m0, c_out = _idx()\n        p = ir.tmp("vsm")',
                           '''        _, _, ks, _, m0, c_out = _idx()
        if not final:
            m0 = rotate_rows(ir, m0, ks, 2)
        p = ir.tmp("vsm")''')
            source = _once(source, '        xoff0 = ir.iadd(str(sb_m), ir.iadd(ir.ishl(ks, "4"), m0))',
                           '''        if tag != "l0":
            m0 = rotate_rows(ir, m0, ks, 2)
        xoff0 = ir.iadd(str(sb_m), ir.iadd(ir.ishl(ks, "4"), m0))''')
            _require(forward, "flex rotation requires register forwarding")
        else:
            source = _once(source, "    def pack_r(vals):", '''    h_store = rotate_rows(ir, h_my, ks0, 2)
    h_read = rotate_rows(ir, h_xb, ks0, 2)
    def pack_r(vals):''')
            source = _once(source, "xoff0 = ir.iadd(str(sb_m), h_xb)",
                           'xoff0 = ir.iadd(str(sb_m), h_xb if tag == "l0" else h_read)')
            source = _once(source, 'h_my)}")\n        ir.emit(f"  store',
                           'h_my if final else h_store)}")\n        ir.emit(f"  store')
            source = _once(source, 'h_my)}")\n        ir.emit(f"  {v} = load',
                           'h_store)}")\n        ir.emit(f"  {v} = load')
            source = _once(source, 'st_my_v(0, mm("b0", "%w0T", 96, 1), False)',
                           'st_my_v(0, mm("b0", "%w0T", 96, 1), False, final=True)')
    if forward:
        for old, new in [
            ("st_my_v(1, h0, False)", "st_my_v(1, h0, True)"),
            ("st_my_v(2, ds0, True)", ""),
            ("ld_my_v(1)", "h0"),
            ("st_my_v(0, vadd_v(h0, s1), False)", "st_my_v(0, vadd_v(h0, s1), True)"),
            ("st_my_v(3, ds1, True)", ""),
            ("ds1r = ld_my_v(3)", "ds1r = ds1"),
            ("st_my_v(3, dh1, False)", ""),
            ("ld_my_v(3)", "dh1"),
            ("ld_my_v(2)", "ds0"),
        ]:
            source = _once(source, old + ("; " if not flex and old == "st_my_v(3, dh1, False)" else ""), new)
    if flex:
        source = _splice(source, '    dd = mm("b0"', "    emit_roba_v8", '''    ir.emit(f"  br i1 {ir.icmp('ult', tid, '288')}, label %b0_go, label %b0_dn\\nb0_go:")
    dd = mm("b0", "%w0T", 96, 1)
    st_my_v(0, dd, False, final=True)
    ir.emit("  br label %b0_dn\\nb0_dn:")
    ir.syncthreads()

''')
    return source


def emit_v21_sup_m12_rot_ir(fn_name: str, cell_mode: str = "full", no_self: bool = False) -> tuple[str, int, int]:
    """Emit A01-M winner `v21_m12_{tri,full}_rot_{ns,ec}` (`m12_all_pw2_v19`: forward + fold_p1 + true_ns + i32_sel)."""
    _require(cell_mode in ("tri", "xy", "ortho", "full"), f"bad cell_mode {cell_mode}")
    fn = v9.emit_sup_m12_2g_t4_bi32_ir
    src = inspect.getsource(fn)
    if no_self:
        src = _once(
            src,
            "ir.emit(f\"  br i1 {ir.iand(ir.fcmp('ogt', r2, zero), ir.fcmp('olt', r2, f32_lit(36.0)), 'i1')}, label %{g}s_b, label %{g}_mrg\\n{g}s_b:\")",
            "ir.emit(f\"  br i1 {ir.fcmp('olt', r2, f32_lit(36.0))}, label %{g}s_b, label %{g}_mrg\\n{g}s_b:\")",
        )
    old_red = """        reds = [_shfl_sum_n(ir, ap[c], 16) for c in range(n_acc)]
        ir.emit(f"  br i1 {ir.icmp('eq', ln_g, '0')}, label %{g}_sw, label %p1_sy\\n{g}_sw:")
        if is_lo:
            d0 = ir.fsqrt(ir.fadd(reds[0], f32_lit(0.25)))
            d1 = ir.fsqrt(ir.fadd(reds[1], f32_lit(0.25)))
            ir.st_s(ir.iadd(str(OFF_MOM), col_g), d0)
            ir.st_s(ir.iadd(str(OFF_CACHE), col_g), ir.fdiv(f32_lit(1.0), d0))
            ir.st_s(ir.iadd(str(OFF_MOM + M_STR), col_g), d1)
            ir.st_s(ir.iadd(str(OFF_CACHE + M_STR), col_g), ir.fdiv(f32_lit(1.0), d1))
            for c in range(2, 22):
                ir.st_s(ir.iadd(str(OFF_MOM + c * M_STR), col_g), reds[c])
            ir.emit(f"  br i1 {ok_g}, label %lo_ac, label %p1_sy\\nlo_ac:")
            ir.st_g("%act_cnt", sa64, ir.ld_s(ir.iadd(str(OFF_ACT), col_g), "i32", 4), "i32", 4)
        else:
            for c in range(20):
                ir.st_s(ir.iadd(str(OFF_MOM + (22 + c) * M_STR), col_g), reds[c])"""
    new_red = """        if is_lo:
            scatter(ir, ln_g, col_g, ap[6:], 6, 16, 16)
            reds = [_shfl_sum_n(ir, ap[c], 16) for c in range(6)]
            ir.emit(f"  br i1 {ir.icmp('eq', ln_g, '0')}, label %{g}_sw, label %p1_sy\\n{g}_sw:")
            d0 = ir.fsqrt(ir.fadd(reds[0], f32_lit(0.25)))
            d1 = ir.fsqrt(ir.fadd(reds[1], f32_lit(0.25)))
            ir.st_s(ir.iadd(str(OFF_MOM), col_g), d0)
            ir.st_s(ir.iadd(str(OFF_CACHE), col_g), ir.fdiv(f32_lit(1.0), d0))
            ir.st_s(ir.iadd(str(OFF_MOM + M_STR), col_g), d1)
            ir.st_s(ir.iadd(str(OFF_CACHE + M_STR), col_g), ir.fdiv(f32_lit(1.0), d1))
            for c in range(2, 6):
                ir.st_s(ir.iadd(str(OFF_MOM + c * M_STR), col_g), reds[c])
            ir.emit(f"  br i1 {ok_g}, label %lo_ac, label %p1_sy\\nlo_ac:")
            ir.st_g("%act_cnt", sa64, ir.ld_s(ir.iadd(str(OFF_ACT), col_g), "i32", 4), "i32", 4)
        else:
            scatter(ir, ln_g, col_g, ap[:16], 22, 16, 16)
            reds = [_shfl_sum_n(ir, ap[16 + k], 16) for k in range(4)]
            ir.emit(f"  br i1 {ir.icmp('eq', ln_g, '0')}, label %{g}_sw, label %p1_sy\\n{g}_sw:")
            for k in range(4):
                ir.st_s(ir.iadd(str(OFF_MOM + (38 + k) * M_STR), col_g), reds[k])"""
    src = _once(src, old_red, new_red)
    mlp = _specialize(
        v9.patch_sup_m12_ha_c3,
        _ks4_xor_source(inspect.getsource(v9.patch_sup_m12_ha_c3), flex=False, rotate=True, forward=True),
        rotate_rows=_rotate_rows,
    )
    emit = _specialize(fn, src, patch_sup_m12_ha_c3=mlp, scatter=_fold_store_m16)
    text, threads, shared = emit(fn_name, u72=6, u96=6, pf_w=2, pf_x=2, no_self=no_self)
    text = v9.patch_sup_i32_sel(text, "full")
    text = _setup_m16_packed(text, packed=True)
    text = v9.patch_sup_cell_mode(text, cell_mode, expect_n=2)
    text = v19._apply_opt_attr(v9.add_invariant_load_md(text), "opt")
    text = v19.apply_fastmath_preset(text, "safe_cr")
    return text, threads, shared


def emit_v21_sup_flex_u6p2_ir(fn_name: str, cell_mode: str = "full", no_self: bool = False) -> tuple[str, int, int]:
    """Emit A08-M winner `v21_flex_{or,full}_u6p2_{ns,ec}` (`d_sp_t4`, `d_const468_t4`, `d_w_ks4_xor`, grid<=168, N<=2688)."""
    _require(cell_mode in ("ortho", "xy", "tri", "full"), f"bad cell_mode {cell_mode}")
    fn = v9.emit_sup_m12_16_flex_ir
    source = _ks4_xor_source(inspect.getsource(fn), flex=True, rotate=True, forward=True)
    source = _once(source, "    r_lo = [_shfl_sum_n(ir, ap[c], 16) for c in range(22)]", """    scatter(ir, ln_lo, col_lo, ap[6:], 6, 16, 16)
    r_lo = [_shfl_sum_n(ir, value, 16) for value in ap[:6]]""")
    source = _once(source, "for c in range(2, 22):", "for c in range(2, 6):")
    source = _splice(source, "    r_hi8 = ", '    ir.emit("  br label %p1_sy', """    tail = flex_hi(ir, ln_hi, col_hi, ah, is_big)
    ir.emit(f"  br i1 {ir.icmp('eq', ln_hi, '0')}, label %hi_sw, label %p1_sy\\nhi_sw:")
    for index, value in enumerate(tail):
        ir.st_s(ir.iadd(str(OFF_MOM + (38 + index) * M_STR), col_hi), value)
""")
    emit = _specialize(fn, source, scatter=_fold_store_m16, flex_hi=_flex_hi, rotate_rows=_rotate_rows)
    text, threads, shared = emit(
        fn_name, use_t4=True, u72=6, u96=6, pf_w=2, pf_x=2, no_self=no_self, branch_mlp=True,
    )
    text = v9.patch_sup_i32_sel(v9.patch_rfr_kill_silu_src012(v9.patch_kill_p1_src012(text)), "full")
    text = _setup_m16_packed(text, packed=True)
    text = v9.patch_sup_cell_mode(text, cell_mode, expect_n=2)
    text = v19._apply_opt_attr(v9.add_invariant_load_md(text), "opt")
    text = v19.apply_fastmath_preset(text, "safe_c")
    return text, threads, shared


def _g06l_horner4_vec(ir, sb64, pb32, grp: int, t_val: str, chi_val: str) -> str:
    go = grp * 16
    c3 = v9._ld_g4_v(ir, "%sp_packed", ir.iadd(sb64, str(go + 12), "i64"))
    c2 = v9._ld_g4_v(ir, "%sp_packed", ir.iadd(sb64, str(go + 8), "i64"))
    h1 = ir.tmp("h1")
    ir.emit(f"  {h1} = call {_VEC4} @llvm.musa.fma.f.bst4.src12(float {t_val}, {_VEC4} {c3}, {_VEC4} {c2})")
    c1 = v9._ld_g4_v(ir, "%sp_packed", ir.iadd(sb64, str(go + 4), "i64"))
    h2 = ir.tmp("h2")
    ir.emit(f"  {h2} = call {_VEC4} @llvm.musa.fma.f.bst4.src12(float {t_val}, {_VEC4} {h1}, {_VEC4} {c1})")
    c0 = v9._ld_g4_v(ir, "%sp_packed", sb64 if go == 0 else ir.iadd(sb64, str(go), "i64"))
    gt = ir.tmp("gt")
    ir.emit(f"  {gt} = call {_VEC4} @llvm.musa.fma.f.bst4.src12(float {t_val}, {_VEC4} {h2}, {_VEC4} {c0})")
    po = grp * 8
    scv = v9._ld_s4_v(ir, pb32 if po == 0 else ir.iadd(pb32, str(po)))
    gm = ir.tmp("gm")
    ir.emit(f"  {gm} = fmul {_VEC4} {gt}, {scv}")
    shv = v9._ld_s4_v(ir, ir.iadd(pb32, str(po + 4)))
    pv = ir.tmp("pv")
    ir.emit(f"  {pv} = call {_VEC4} @llvm.musa.fma.f.bst4.src12(float {chi_val}, {_VEC4} {shv}, {_VEC4} {gm})")
    return pv


def _emit_g06l_3grp_vec_p1(no_self: bool) -> tuple[str, set[str]]:
    """3-Group (`128t + 2x128t = 384t`) `<4 x float>` `d_sp_t4` P1 with `_ec`/`_ns` support (`80r/4b/0B`)."""
    M = 16
    OFF_CELL, OFF_MOM, OFF_LT, OFF_ACT, OFF_CACHE = 496, 512, 1184, 1200, 1216
    ir = MtgpuIR("_g3vp1")
    ir.lines = []
    ir._id = 68000
    zero, s3l = f32_lit(0.0), f32_lit(S3)
    tid = ir.tid_x()
    bid = ir.ctaid_x()
    base_n = ir.ishl(bid, "4")
    cf = lambda k: ir.ld_s_const(OFF_CELL + k)

    # Group 0 (tid 0..127): 16 atoms x 8 lanes -> d0, d1, s0[0..7] + active half-list compaction
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %p1_g0, label %p1_g12\np1_g0:")
    la0 = ir.ilshr(tid, "3")
    ln0 = ir.iand(tid, "7")
    at0 = ir.iadd(base_n, la0)
    ok0 = ir.icmp("slt", at0, "%N")
    sa32_0 = ir.sel(ok0, at0, "0", "i32")
    sa64_0 = ir.zext64(sa32_0)
    xi, yi, zi, ti_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(sa32_0, "2")))
    cnt0 = ir.sel(ok0, ir.ld_g("%nbr_cnt", sa64_0, "i32", 4), "0", "i32")
    rb0 = ir.imul(sa32_0, "%CAP")
    tiK0 = ir.imul(ir.bitcast(ti_f, "float", "i32"), "%K")
    nb_m1 = ir.isub("%N_BINS", "1")
    ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %st_lt, label %st_lte\nst_lt:")
    ir.st_s(ir.iadd(str(OFF_LT), la0), ti_f)
    ir.emit("  br label %st_lte\nst_lte:\n  br label %g0_hdr\ng0_hdr:")
    k0p, k0n = ir.tmp("k0"), ir.tmp("k0n")
    d0p, d0n = ir.tmp("d0p"), ir.tmp("d0n")
    d1p, d1n = ir.tmp("d1p"), ir.tmp("d1n")
    v0p, v0n = ir.tmp("v0p"), ir.tmp("v0n")
    v1p, v1n = ir.tmp("v1p"), ir.tmp("v1n")
    ir.emit(f"  {k0p} = phi i32 [ {ln0}, %st_lte ], [ {k0n}, %g0_mrg ]")
    ir.emit(f"  {d0p} = phi float [ {zero}, %st_lte ], [ {d0n}, %g0_mrg ]")
    ir.emit(f"  {d1p} = phi float [ {zero}, %st_lte ], [ {d1n}, %g0_mrg ]")
    ir.emit(f"  {v0p} = phi {_VEC4} [ zeroinitializer, %st_lte ], [ {v0n}, %g0_mrg ]")
    ir.emit(f"  {v1p} = phi {_VEC4} [ zeroinitializer, %st_lte ], [ {v1n}, %g0_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', k0p, cnt0)}, label %g0_ld, label %g0_done\ng0_ld:")
    pk0 = ir.ld_g("%nbr_aos", ir.zext64(ir.iadd(rb0, k0p)), "i32", 4)
    j0 = ir.iand(pk0, "8388607")
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(j0, "2")))
    sxf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "23"), "7"), "3"))
    syf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "26"), "7"), "3"))
    szf = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pk0, "29"), "7"), "3"))
    dx = ir.fsub(ir.fma(szf, cf(6), ir.fma(syf, cf(3), ir.fma(sxf, cf(0), xj))), xi)
    dy = ir.fsub(ir.fma(szf, cf(7), ir.fma(syf, cf(4), ir.fma(sxf, cf(1), yj))), yi)
    dz = ir.fsub(ir.fma(szf, cf(8), ir.fma(syf, cf(5), ir.fma(sxf, cf(2), zj))), zi)
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    c0_r2 = ir.fcmp("olt", r2, f32_lit(36.0)) if no_self else ir.iand(ir.fcmp("ogt", r2, zero), ir.fcmp("olt", r2, f32_lit(36.0)), "i1")
    ir.emit(f"  br i1 {c0_r2}, label %g0_b, label %g0_mrg\ng0_b:")
    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux, uy, uz = ir.fmul(dx, inv_r), ir.fmul(dy, inv_r), ir.fmul(dz, inv_r)
    tj = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("px")
    ir.emit(f"  {px_h} = xor i32 {at0}, {j0}")
    kh_v = ir.tmp("kh")
    ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', j0, at0)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    cond_cp = kh_v if no_self else ir.ior(ir.icmp("eq", j0, at0), kh_v, "i1")
    ir.emit(f"  br i1 {cond_cp}, label %g0_cp, label %g0_cpe\ng0_cp:")
    pa, sl = ir.tmp("pac"), ir.tmp("asl")
    ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(OFF_ACT), la0)}")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
    e32 = ir.iadd(rb0, sl)
    ir.st_g("%act_aos", ir.zext64(e32), ir.ior(j0, ir.ishl(tj, "23"), "i32"), "i32", 4)
    v9._st_g4(ir, "%act_edge", ir.zext64(ir.ishl(e32, "2")), ux, uy, uz, r)
    ir.emit("  br label %g0_cpe\ng0_cpe:")
    s_env = ir.fmul(r, f32_lit(INV_RC))
    u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h")
    kb = ir.fptosi32(rf)
    k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb = ir.imul(ir.iadd(tiK0, tj), "16")
    sb = ir.zext64(ir.ishl(k_bin, "5"))
    ud0 = ir.fadd(d0p, chi2)
    ud1 = ir.fma(chi2, chi2, d1p)
    p03v = _g06l_horner4_vec(ir, sb, pb, 0, t, chi)
    uv0 = ir.tmp("uv0")
    ir.emit(f"  {uv0} = fadd {_VEC4} {v0p}, {p03v}")
    p47v = _g06l_horner4_vec(ir, sb, pb, 1, t, chi)
    uv1 = ir.tmp("uv1")
    ir.emit(f"  {uv1} = fadd {_VEC4} {v1p}, {p47v}")
    ir.emit("  br label %g0_mrg\ng0_mrg:")
    ir.emit(f"  {d0n} = phi float [ {d0p}, %g0_ld ], [ {ud0}, %g0_cpe ]")
    ir.emit(f"  {d1n} = phi float [ {d1p}, %g0_ld ], [ {ud1}, %g0_cpe ]")
    ir.emit(f"  {v0n} = phi {_VEC4} [ {v0p}, %g0_ld ], [ {uv0}, %g0_cpe ]")
    ir.emit(f"  {v1n} = phi {_VEC4} [ {v1p}, %g0_ld ], [ {uv1}, %g0_cpe ]")
    ir.emit(f"  {k0n} = add nuw nsw i32 {k0p}, 8\n  br label %g0_hdr\ng0_done:")
    s0_all = list(v9._extract4_v7(ir, v0p)) + list(v9._extract4_v7(ir, v1p))
    _fold_store_m16(ir, ln0, la0, s0_all, 2, 8, 8)
    r0 = _shfl_sum_n(ir, d0p, 8)
    r1 = _shfl_sum_n(ir, d1p, 8)
    ir.emit(f"  br i1 {ir.icmp('eq', ln0, '0')}, label %g0_sw, label %p1_sy\ng0_sw:")
    d0v = ir.fsqrt(ir.fadd(r0, f32_lit(0.25)))
    d1v = ir.fsqrt(ir.fadd(r1, f32_lit(0.25)))
    ir.st_s(ir.iadd(str(OFF_MOM), la0), d0v)
    ir.st_s(ir.iadd(str(OFF_CACHE), la0), ir.fdiv(f32_lit(1.0), d0v))
    ir.st_s(ir.iadd(str(OFF_MOM + M), la0), d1v)
    ir.st_s(ir.iadd(str(OFF_CACHE + M), la0), ir.fdiv(f32_lit(1.0), d1v))
    ir.emit(f"  br i1 {ok0}, label %g0_ac, label %p1_sy\ng0_ac:")
    ir.st_g("%act_cnt", sa64_0, ir.ld_s(ir.iadd(str(OFF_ACT), la0), "i32", 4), "i32", 4)
    ir.emit("  br label %p1_sy\np1_g12:")

    # Groups 1 & 2 unified (tid 128..383): 2 x 128t = 16 atoms x 8 lanes, 4 <4 x float> accumulators
    ta = ir.isub(tid, "128")
    is_g2 = ir.icmp("uge", tid, "256")
    tg = ir.iand(ta, "127")
    la = ir.ilshr(tg, "3")
    ln = ir.iand(tg, "7")
    at = ir.iadd(base_n, la)
    ok = ir.icmp("slt", at, "%N")
    sa32 = ir.sel(ok, at, "0", "i32")
    sa64 = ir.zext64(sa32)
    xa, ya, za, tia_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(sa32, "2")))
    cnta = ir.sel(ok, ir.ld_g("%nbr_cnt", sa64, "i32", 4), "0", "i32")
    rba = ir.imul(sa32, "%CAP")
    tiKa = ir.imul(ir.bitcast(tia_f, "float", "i32"), "%K")
    nb_m1a = ir.isub("%N_BINS", "1")
    ir.emit("  br label %an_hdr\nan_hdr:")
    kap, kan = ir.tmp("ka"), ir.tmp("kan")
    bp = [ir.tmp(f"vp{i}") for i in range(4)]
    bn = [ir.tmp(f"vn{i}") for i in range(4)]
    ir.emit(f"  {kap} = phi i32 [ {ln}, %p1_g12 ], [ {kan}, %an_mrg ]")
    for i in range(4):
        ir.emit(f"  {bp[i]} = phi {_VEC4} [ zeroinitializer, %p1_g12 ], [ {bn[i]}, %an_mrg ]")
    ir.emit(f"  br i1 {ir.icmp('slt', kap, cnta)}, label %an_ld, label %an_done\nan_ld:")
    pka = ir.ld_g("%nbr_aos", ir.zext64(ir.iadd(rba, kap)), "i32", 4)
    ja = ir.iand(pka, "8388607")
    xja, yja, zja, tja_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(ja, "2")))
    sxfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "23"), "7"), "3"))
    syfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "26"), "7"), "3"))
    szfa = ir.sitofp32(ir.isub(ir.iand(ir.ilshr(pka, "29"), "7"), "3"))
    dxa = ir.fsub(ir.fma(szfa, cf(6), ir.fma(syfa, cf(3), ir.fma(sxfa, cf(0), xja))), xa)
    dya = ir.fsub(ir.fma(szfa, cf(7), ir.fma(syfa, cf(4), ir.fma(sxfa, cf(1), yja))), ya)
    dza = ir.fsub(ir.fma(szfa, cf(8), ir.fma(syfa, cf(5), ir.fma(sxfa, cf(2), zja))), za)
    r2a = ir.dot3(dxa, dya, dza, dxa, dya, dza)
    ca_r2 = ir.fcmp("olt", r2a, f32_lit(36.0)) if no_self else ir.iand(ir.fcmp("ogt", r2a, zero), ir.fcmp("olt", r2a, f32_lit(36.0)), "i1")
    ir.emit(f"  br i1 {ca_r2}, label %an_b, label %an_mrg\nan_b:")
    ra = ir.fsqrt(ir.fadd(r2a, f32_lit(1e-14)))
    ira = ir.frcp(ra)
    uxa, uya, uza = ir.fmul(dxa, ira), ir.fmul(dya, ira), ir.fmul(dza, ira)
    tja = ir.bitcast(tja_f, "float", "i32")
    s_ea = ir.fmul(ra, f32_lit(INV_RC))
    u_ea = ir.fsub(f32_lit(1.0), s_ea)
    u2a = ir.fmul(u_ea, u_ea)
    polya = ir.fma(s_ea, ir.fma(s_ea, ir.fma(s_ea, ir.fma(s_ea, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chia = ir.fmul(ir.fmul(u2a, u2a), polya)
    rfa = ir.fmul(ra, "%inv_h")
    kba = ir.fptosi32(rfa)
    k_bina = ir.sel(ir.icmp("slt", kba, nb_m1a), kba, nb_m1a, "i32")
    ta_f = ir.fsub(rfa, ir.sitofp32(k_bina))
    pba = ir.imul(ir.iadd(tiKa, tja), "16")
    sba = ir.zext64(ir.ishl(k_bina, "5"))
    p03a = _g06l_horner4_vec(ir, sba, pba, 0, ta_f, chia)
    pcs_v = ir.tmp("pcsv")
    ir.emit(f"  {pcs_v} = call {_VEC4} @llvm.musa.mul.f.bst4.src1(float {chia}, {_VEC4} {p03a})")
    ir.emit(f"  br i1 {is_g2}, label %ag2, label %ag1\nag1:")
    u1 = []
    for i, fac in enumerate((uxa, uya, uza, ir.fmul(s3l, ir.fmul(uxa, uya)))):
        uv = ir.tmp(f"u1_{i}")
        ir.emit(f"  {uv} = call {_VEC4} @llvm.musa.fma.f.bst4.src12(float {fac}, {_VEC4} {pcs_v}, {_VEC4} {bp[i]})")
        u1.append(uv)
    ir.emit("  br label %an_mrg\nag2:")
    u2 = []
    for i, fac in enumerate((
        ir.fmul(s3l, ir.fmul(uya, uza)),
        ir.fma(f32_lit(1.5), ir.fmul(uza, uza), f32_lit(-0.5)),
        ir.fmul(s3l, ir.fmul(uxa, uza)),
        ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(uxa, uxa), ir.fmul(uya, uya))),
    )):
        uv = ir.tmp(f"u2_{i}")
        ir.emit(f"  {uv} = call {_VEC4} @llvm.musa.fma.f.bst4.src12(float {fac}, {_VEC4} {pcs_v}, {_VEC4} {bp[i]})")
        u2.append(uv)
    ir.emit("  br label %an_mrg\nan_mrg:")
    for i in range(4):
        ir.emit(f"  {bn[i]} = phi {_VEC4} [ {bp[i]}, %an_ld ], [ {u1[i]}, %ag1 ], [ {u2[i]}, %ag2 ]")
    ir.emit(f"  {kan} = add nuw nsw i32 {kap}, 8\n  br label %an_hdr\nan_done:")
    all16 = []
    for i in range(4):
        all16.extend(v9._extract4_v7(ir, bp[i]))
    c_base = ir.sel(is_g2, "26", "10", "i32")
    for off in (0, 8):
        s_f = v19._fold_channels_v20(ir, ln, all16[off:off + 8], 8)
        ch = ir.iadd(c_base, ir.iadd(str(off), ln))
        ir.st_s(ir.iadd(str(OFF_MOM), ir.iadd(ir.ishl(ch, "4"), la)), s_f)
    ir.emit("  br label %p1_sy\np1_sy:")
    ir.syncthreads()
    return "\n".join(ir.lines) + "\n", ir.decls


def emit_v21_sup_ks2_pack_ir(fn_name: str, cell_mode: str = "full", no_self: bool = False) -> tuple[str, int, int]:
    """Emit G06-L winner `v21_ks2_{xy,full}_pack_{ns,ec}` (`80r/4b/0B`: 3-group `<4 x float>` `d_sp_t4` P1 + `dh1` + mixed `ks2`)."""
    _require(cell_mode in ("xy", "ortho", "tri", "full"), f"bad cell_mode {cell_mode}")
    ir0, nth, sm = v9.emit_sup_m16_v16_ir(fn_name, split_s0=True, u72=3, u96=4, pf_w=2, pf_x=2)
    if no_self:
        ir0 = v9.patch_sup16_noself_ir(ir0)
    ir0 = v9.patch_pf_lds2(v9.patch_sup_trim_roba_g4(v9.patch_sup16_del_rf0_racefree(ir0), 16, 2240, 3776, 1216, 366))
    i_lce = ir0.index("p1_lce:\n")
    i_p1_s = ir0.index("\n", ir0.index("syncthreads.lm()", i_lce)) + 1
    i_p1_sy = ir0.index("p1_sy:\n", i_p1_s)
    i_p1_e = ir0.index("\n", ir0.index("syncthreads.lm()", i_p1_sy)) + 1
    p1_txt, decls = _emit_g06l_3grp_vec_p1(no_self=no_self)
    ir0 = ir0[:i_p1_s] + p1_txt + ir0[i_p1_e:]
    for d in sorted(decls):
        if d not in ir0:
            ir0 = ir0.replace("define ", d + "\ndefine ", 1)
    i_rf = ir0.index("rf2_s:")
    i_s = ir0.index("\n", ir0.index("syncthreads", i_rf)) + 1
    i_b0 = ir0.index("b0_rs:")
    i_e = ir0.index("\n", ir0.index("syncthreads", i_b0)) + 1
    mlp_src = inspect.getsource(v9.emit_2x4_ks2_mlp_ba)
    mlp_src = _once(mlp_src, "st_my4(0, vadd_v(ld_my4(1), s1), False)", "st_my4(0, vadd_v(h0, s1), False)")
    mlp_src = _once(mlp_src, "st_my4(3, ds1, True)", "ir.syncthreads()")
    mlp_src = _once(mlp_src, "ds1r = ld_my4(3); st_my4(3, dh1, False)", "ds1r = ds1")
    mlp_src = _once(mlp_src, "vadd_v(ld_my4(3), t1)", "vadd_v(dh1, t1)")
    mlp_fn = _specialize(v9.emit_2x4_ks2_mlp_ba, mlp_src)
    ir0 = ir0[:i_s] + mlp_fn(u72=6, u96=8, pf_w=3, pf_x=2, b0_skip=True, OFF_BUFA=2240) + ir0[i_e:]
    ir0 = v9.patch_sup_i32_sel(v9.patch_rfr_kill_silu_src012(ir0), "full")
    ir0 = _setup_m16_packed(ir0, packed=True)
    ir0 = v9.patch_sup_cell_mode(ir0, cell_mode, expect_n=2)
    st = ir0.index(" = getelementptr float, ptr addrspace(1) %w1,")
    en = ir0.index("b0_go:", st)
    ir0 = ir0[:st] + v19.scalarize_bst4_src12(ir0[st:en]) + ir0[en:]
    ir0 = v19._apply_opt_attr(v9.add_invariant_load_md(ir0), "opt")
    ir0 = v19.apply_fastmath_preset(ir0, "safe_cr")
    return ir0, nth, sm


def emit_v21_p2s_early_ir(
    fn_name: str,
    e_split: int = 16,
    block_threads: int = 128,
    interleave_j: bool = True,
    skip_self_br: bool = True,
    fastmath: str = "safe_cr",
) -> tuple[str, int, int]:
    """Emit A08-M early-prefetch Pass-2 (`v9_p2_e16_t128_j1_br1`, both `_nb` and `_rc`)."""
    fn = v9.emit_p2s_v16_trim_ir
    source = inspect.getsource(fn)
    start = source.index("    kn_v = ir.iadd(k_phi, str(e_split))")
    end = source.index("    def contract_8rows", start)
    target = source.index("    ux, uy, uz, r = _extract4_v7(ir, ae_p)")
    source = source[:target] + source[start:end] + source[target:start] + source[end:]
    emit = _specialize(fn, source)
    text, threads, shared = emit(
        fn_name, e_split=e_split, skip_self_br=skip_self_br, row_i32=True,
        block_threads=block_threads, interleave_j=interleave_j,
    )
    text = v19.patch_vscale_to_mul_bst4(text)
    text = v9.add_optsize_attr(v9.add_invariant_load_md(text))
    text = v19.apply_fastmath_preset(text, fastmath)
    return text, threads, shared


def emit_v21_integ_coop_b64_ir(fn_name: str, mailboxes: int = 64, early: bool = True) -> tuple[str, int, int]:
    """Emit FP64 exact cooperative integrator with early NH chain prefix on spare warp (`n_blks <= mailboxes`)."""
    fn = v19.emit_integ_coop_fast_v19_ir
    source = inspect.getsource(fn)
    source = _once(source, "(warps + 1) * 8", "(warps + 5) * 8")
    if mailboxes == 32:
        source = _once(source, 'slots = [(lane, lower_live), (upper, ir.op("icmp ult", upper, "%n_blks"))]',
                       "slots = [(lane, lower_live)]")
        source = _once(source, "ir.dadd(*terms)", "ir.dadd(terms[0], _CF_ZERO)")
    anchor = '    ir.branch(ir.op("and", root, warp0, "i1"), "invalidate", "inputs")'
    early_ir = '''    owner = ir.op("icmp eq", tid, early_tid)
    ir.branch(ir.op("and", root, owner, "i1"), "nh.prefix", "nh.resume")
    ir.label("nh.prefix")
    inv0, x1, x2, x3 = [ir.load("%nh", slot, "double") for slot in (11, 1, 2, 3)]
    quarter = ir.dmul(_cf_lit(0.25), "%dt")
    for slot, value in enumerate(_chain((x1, x2, x3), inv0, quarter)[1:], 3):
        ir.store(_CF_SM, slot, value, "double")
    ir.jump("nh.resume")
    ir.label("nh.resume")
'''
    source = _once(source, anchor, early_ir + anchor)
    source = _splice(source, "    inv_td2, inv_tt, conv, f0, s0, t0, step0 = ", '    ir.jump("gather")', '''    inv_td2, inv_tt, conv, f0, step0 = [ir.load("%nh", slot, "double") for slot in (11, 12, 13, 1, 7)]
    dt4 = ir.dmul(_cf_lit(0.25), "%dt")
    prep_v = (inv_td2, inv_tt, conv, step0, dt4, f0, *(ir.load(_CF_SM, slot, "double") for slot in range(3, 7)))
''')
    return _specialize(fn, source, early_tid=32 if early else 0)(
        fn_name, 64, do_skin_check=False, clear_reb_pb=True, estrin=True,
    )


# =============================================================================
# 3. 4-Wide SIMD `bst4` Two-Pass i-before-j Pass-2 (`A01-M -3.50 us`, `G06-L -0.70 us`)
# =============================================================================

def emit_v21_p2s_simd2p_ir(
    fn_name: str,
    e_split: int = 16,
    skip_self_br: bool = True,
    row_i32: bool = False,
    block_threads: int = 128,
    fence_ij: bool = False,
    preload_j: int = 0,
    use_mul_bst4: bool = True,
    fastmath: str = "safe_c",
) -> tuple[str, int, int]:
    """4-wide SIMD `bst4` Pass-2 that contracts side-i (SMEM) into 4 scalars before loading side-j,
    cutting 24 live registers and boosting occupancy to 7b/SM with 0B spill!"""
    _require(e_split in (4, 8, 16, 32) and block_threads == 128, "p2s_simd2p requires 128t, e_split in {4,8,16,32}")
    apb = block_threads // e_split
    sh = {4: "2", 8: "3", 16: "4", 32: "5"}[e_split]
    dm_off = 256
    smem_bytes = (dm_off + apb * 44) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
    if use_mul_bst4:
        ir.decl("declare <4 x float> @llvm.musa.mul.f.bst4.src1(float, <4 x float>) #1")
    args = [
        "ptr addrspace(1) readonly %ltype", "ptr addrspace(1) readonly %act_aos",
        "ptr addrspace(1) readonly %act_edge", "ptr addrspace(1) readonly %act_cnt",
        "ptr addrspace(1) readonly %sp_t4", "ptr addrspace(1) readonly %pf_t4",
        "ptr addrspace(1) readonly %dm_aos", "ptr addrspace(1) %force",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid, bid = ir.tid_x(), ir.ctaid_x()
    zero32, s3l = f32_lit(0.0), f32_lit(S3)

    # K <= 4 -> pf_len <= 256 floats -> 64 float4s <= 128 threads
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    pf_b = ir.ishl(tid, "2")
    ir.emit(f"  br i1 {ir.icmp('ult', pf_b, pf_len)}, label %pf.copy, label %pf_e\npf.copy:")
    p_src, p_val, p_dst = ir.tmp("pfs"), ir.tmp("pfv"), ir.tmp("pfd")
    ir.emit(f"  {p_src} = getelementptr float, ptr addrspace(1) %pf_t4, i64 {ir.zext64(pf_b)}")
    ir.emit(f"  {p_val} = load <4 x float>, ptr addrspace(1) {p_src}, align 16")
    ir.emit(f"  {p_dst} = getelementptr float, ptr addrspace(3) @global_smem, i32 {pf_b}")
    ir.emit(f"  store <4 x float> {p_val}, ptr addrspace(3) {p_dst}, align 16\n  br label %pf_e\npf_e:")

    la = ir.ilshr(tid, sh)
    lane = ir.iand(tid, str(e_split - 1))
    atom0 = ir.iadd(ir.imul(bid, str(apb)), la)
    ok0 = ir.icmp("slt", atom0, "%N")
    sa32 = ir.sel(ok0, atom0, "0", "i32")
    dmi_base = ir.iadd(str(dm_off), ir.imul(la, "44"))
    if row_i32:
        a_dm32 = ir.imul(sa32, "48")
        _dm_off = lambda l4_v: ir.zext64(ir.iadd(a_dm32, l4_v))
    else:
        sa64 = ir.sext64(sa32)
        a_dm_g = ir.imul(sa64, "48", "i64")
        _dm_off = lambda l4_v: ir.iadd(a_dm_g, ir.zext64(l4_v), "i64")
    ir.emit(f"  br i1 {ok0}, label %dmi_go, label %dmi_e\ndmi_go:")
    if e_split >= 16:
        ir.emit(f"  br i1 {ir.icmp('ult', lane, '11')}, label %dmi_g1, label %dmi_e\ndmi_g1:")
        l4 = ir.ishl(lane, "2")
        v9._st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", _dm_off(l4)))
    elif e_split == 8:
        l4_0 = ir.ishl(lane, "2")
        v9._st_s4(ir, ir.iadd(dmi_base, l4_0), *ir.ld_g4("%dm_aos", _dm_off(l4_0)))
        ir.emit(f"  br i1 {ir.icmp('ult', lane, '3')}, label %dmi_g2, label %dmi_e\ndmi_g2:")
        l4_1 = ir.ishl(ir.iadd(lane, "8"), "2")
        v9._st_s4(ir, ir.iadd(dmi_base, l4_1), *ir.ld_g4("%dm_aos", _dm_off(l4_1)))
    else:
        for rep in range(3):
            if rep == 2:
                ir.emit(f"  br i1 {ir.icmp('ult', lane, '3')}, label %dmi_g2, label %dmi_e\ndmi_g2:")
            l4 = ir.ishl(lane if rep == 0 else ir.iadd(lane, str(rep * 4)), "2")
            v9._st_s4(ir, ir.iadd(dmi_base, l4), *ir.ld_g4("%dm_aos", _dm_off(l4)))
    ir.emit("  br label %dmi_e\ndmi_e:")
    ir.syncthreads()

    if row_i32:
        ti = ir.ld_g("%ltype", ir.zext64(sa32), "i32", 4)
        cnt = ir.sel(ok0, ir.ld_g("%act_cnt", ir.zext64(sa32), "i32", 4), "0", "i32")
        rb32 = ir.imul(sa32, "%CAP")
    else:
        ti = ir.ld_g("%ltype", sa64, "i32", 4)
        cnt = ir.sel(ok0, ir.ld_g("%act_cnt", sa64, "i32", 4), "0", "i32")
        row_base = ir.imul(sa64, ir.sext64("%CAP"), "i64")

    def bst4(sc_f, v_a, v_c):
        rv = ir.tmp("b4")
        ir.emit(f"  {rv} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {sc_f}, <4 x float> {v_a}, <4 x float> {v_c})")
        return rv

    def vscale(sc_f, v_a):
        if use_mul_bst4:
            rv = ir.tmp("vsc")
            ir.emit(f"  {rv} = call <4 x float> @llvm.musa.mul.f.bst4.src1(float {sc_f}, <4 x float> {v_a})")
            return rv
        s0, sv, rv = ir.tmp("sp0"), ir.tmp("spv"), ir.tmp("vsc")
        ir.emit(f"  {s0} = insertelement <4 x float> undef, float {sc_f}, i32 0\n  {sv} = shufflevector <4 x float> {s0}, <4 x float> undef, <4 x i32> zeroinitializer\n  {rv} = fmul <4 x float> {sv}, {v_a}")
        return rv

    def vmul(a, b):
        rv = ir.tmp("vm"); ir.emit(f"  {rv} = fmul <4 x float> {a}, {b}"); return rv

    def vadd(a, b):
        rv = ir.tmp("va"); ir.emit(f"  {rv} = fadd <4 x float> {a}, {b}"); return rv

    def vneg(a):
        rv = ir.tmp("vn"); ir.emit(f"  {rv} = fneg <4 x float> {a}"); return rv

    def hsum4(v):
        e = v9._extract4_v7(ir, v); return ir.fadd(ir.fadd(e[0], e[1]), ir.fadd(e[2], e[3]))

    ir.emit(f"  br i1 {ir.icmp('slt', lane, cnt)}, label %pro, label %ld0\npro:")
    if row_i32:
        e0_32 = ir.iadd(rb32, lane)
        pk0 = ir.ld_g("%act_aos", ir.zext64(e0_32), "i32", 4)
        ae0 = v9._ld_g4_v(ir, "%act_edge", ir.zext64(ir.ishl(e0_32, "2")))
    else:
        e0_idx = ir.iadd(row_base, ir.sext64(lane), "i64")
        pk0 = ir.ld_g("%act_aos", e0_idx, "i32", 4)
        ae0 = v9._ld_g4_v(ir, "%act_edge", ir.ishl(e0_idx, "2", "i64"))
    ir.emit("  br label %lh\nlh:")
    k_phi, k_next = ir.tmp("k"), ir.tmp("kn")
    pk_p, pk_n = ir.tmp("pkp"), ir.tmp("pkn")
    ae_p, ae_n = ir.tmp("aep"), ir.tmp("aen")
    ir.emit(f"  {k_phi} = phi i32 [ {lane}, %pro ], [ {k_next}, %eb_cont ]")
    ir.emit(f"  {pk_p} = phi i32 [ {pk0}, %pro ], [ {pk_n}, %eb_cont ]")
    ir.emit(f"  {ae_p} = phi <4 x float> [ {ae0}, %pro ], [ {ae_n}, %eb_cont ]")
    ap = [ir.tmp(f"f{c}") for c in range(3)]
    an = [ir.tmp(f"fn{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {ap[c]} = phi float [ {zero32}, %pro ], [ {an[c]}, %eb_cont ]")

    ux, uy, uz, r = v9._extract4_v7(ir, ae_p)
    j = ir.iand(pk_p, "8388607")
    tj = ir.ilshr(pk_p, "23")
    jb_g = ir.zext64(ir.imul(j, "48"))
    s_env = ir.fmul(r, f32_lit(v9.INV_RC))
    u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env)
    u3 = ir.fmul(u2, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    s2e = ir.fmul(s_env, s_env)
    dchi_dr = ir.fmul(ir.fmul(f32_lit(v9.DCHI_COEF), ir.fmul(s2e, s2e)), u3)
    rf = ir.fmul(r, "%inv_h")
    kb = ir.fptosi32(rf)
    nb1 = ir.isub("%N_BINS", "1")
    k_bin = ir.sel(ir.icmp("slt", kb, nb1), kb, nb1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    tiK = ir.imul(ti, "%K")
    pb_ij = ir.imul(ir.iadd(tiK, tj), "16")
    pb_ji = ir.imul(ir.iadd(ir.imul(tj, "%K"), ti), "16")
    sb_base = ir.zext64(ir.ishl(k_bin, "5"))

    jd0, jdp, _, _ = ir.ld_g4("%dm_aos", jb_g)
    dE_dchi = ir.fma(
        ir.fmul(f32_lit(4.0), ir.fmul(chi, chi2)), ir.fadd(ir.ld_s(ir.iadd(dmi_base, "1")), jdp),
        ir.fmul(ir.fmul(f32_lit(2.0), chi), ir.fadd(ir.ld_s(dmi_base), jd0)),
    )
    t15 = ir.fmul(f32_lit(1.5), t)
    t2ih = ir.fmul(ir.fmul(f32_lit(2.0), "%inv_h"), t)
    d1v = v9._ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "20", "i64"))
    d2v = v9._ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "24", "i64"))
    d3v = v9._ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "28", "i64"))
    dgt1 = bst4(t2ih, bst4(t15, d3v, d2v), vscale("%inv_h", d1v))
    sci1 = v9._ld_s4_v(ir, ir.iadd(pb_ij, "8"))
    shi1 = v9._ld_s4_v(ir, ir.iadd(pb_ij, "12"))
    scj1 = v9._ld_s4_v(ir, ir.iadd(pb_ji, "8"))
    shj1 = v9._ld_s4_v(ir, ir.iadd(pb_ji, "12"))
    is0_47 = v9._ld_s4_v(ir, ir.iadd(dmi_base, "8"))
    js0_47 = v9._ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "8", "i64"))
    dE_dr_phi = hsum4(vmul(dgt1, vadd(vmul(is0_47, sci1), vmul(js0_47, scj1))))
    dE_dchi = ir.fadd(dE_dchi, hsum4(vadd(vmul(is0_47, shi1), vmul(js0_47, shj1))))

    c0v = v9._ld_g4_v(ir, "%sp_t4", sb_base)
    c1v = v9._ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "4", "i64"))
    c2v = v9._ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "8", "i64"))
    c3v = v9._ld_g4_v(ir, "%sp_t4", ir.iadd(sb_base, "12", "i64"))
    gt0 = bst4(t, bst4(t, bst4(t, c3v, c2v), c1v), c0v)
    dgt0 = bst4(t2ih, bst4(t15, c3v, c2v), vscale("%inv_h", c1v))
    sci0 = v9._ld_s4_v(ir, pb_ij)
    shi0 = v9._ld_s4_v(ir, ir.iadd(pb_ij, "4"))
    scj0 = v9._ld_s4_v(ir, pb_ji)
    shj0 = v9._ld_s4_v(ir, ir.iadd(pb_ji, "4"))
    pi_v = bst4(chi, shi0, vmul(gt0, sci0))
    dpi_v = bst4(dchi_dr, shi0, vmul(dgt0, sci0))
    pj_v = bst4(chi, shj0, vmul(gt0, scj0))
    dpj_v = bst4(dchi_dr, shj0, vmul(dgt0, scj0))
    is0_03 = v9._ld_s4_v(ir, ir.iadd(dmi_base, "4"))
    js0_03 = v9._ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, "4", "i64"))
    dE_dr_phi = ir.fadd(dE_dr_phi, hsum4(vadd(vmul(is0_03, dpi_v), vmul(js0_03, dpj_v))))
    pic_v = vscale(chi, pi_v)
    dpic_v = bst4(dchi_dr, pi_v, vscale(chi, dpi_v))
    pjc_v = vscale(chi, pj_v)
    dpjc_v = bst4(dchi_dr, pj_v, vscale(chi, dpj_v))
    dE_dr = ir.fma(dE_dchi, dchi_dr, dE_dr_phi)

    kn_v = ir.iadd(k_phi, str(e_split))
    has_n = ir.icmp("slt", kn_v, cnt)
    ksafe = ir.sel(has_n, kn_v, k_phi, "i32")
    if row_i32:
        e_n32 = ir.iadd(rb32, ksafe)
        pk_v = ir.ld_g("%act_aos", ir.zext64(e_n32), "i32", 4)
        ae_v = v9._ld_g4_v(ir, "%act_edge", ir.zext64(ir.ishl(e_n32, "2")))
    else:
        e_n = ir.iadd(row_base, ir.sext64(ksafe), "i64")
        pk_v = ir.ld_g("%act_aos", e_n, "i32", 4)
        ae_v = v9._ld_g4_v(ir, "%act_edge", ir.ishl(e_n, "2", "i64"))

    sx = ir.fmul(s3l, ux); sy = ir.fmul(s3l, uy); sz = ir.fmul(s3l, uz); nsy = ir.fneg(sy)
    u3z = ir.fmul(f32_lit(3.0), uz)
    lb3 = ir.fmul(sx, uy); lb4 = ir.fmul(sy, uz)
    lb5 = ir.fma(f32_lit(1.5), ir.fmul(uz, uz), f32_lit(-0.5))
    lb6 = ir.fmul(sx, uz); lb7 = ir.fmul(f32_lit(0.5 * S3), ir.fsub(ir.fmul(ux, ux), ir.fmul(uy, uy)))

    ld_i = lambda r_i: v9._ld_s4_v(ir, ir.iadd(dmi_base, str(12 + r_i * 4)))
    ld_j = lambda r_i: v9._ld_g4_v(ir, "%dm_aos", ir.iadd(jb_g, str(12 + r_i * 4), "i64"))
    pre_rj = [ld_j(k) for k in range(preload_j)]

    # Side i (SMEM) contracted immediately -> kills ar_i/gxi/gyi/gzi/pic_v/dpic_v live ranges
    ri0, ri1, ri2 = ld_i(0), ld_i(1), ld_i(2)
    gxi, gyi, gzi = ri0, ri1, ri2
    ari = bst4(uz, ri2, bst4(uy, ri1, vscale(ux, ri0)))
    ri3 = ld_i(3); ari = bst4(lb3, ri3, ari); gxi = bst4(sy, ri3, gxi); gyi = bst4(sx, ri3, gyi)
    ri4 = ld_i(4); ari = bst4(lb4, ri4, ari); gyi = bst4(sz, ri4, gyi); gzi = bst4(sy, ri4, gzi)
    ri5 = ld_i(5); ari = bst4(lb5, ri5, ari); gzi = bst4(u3z, ri5, gzi)
    ri6 = ld_i(6); ari = bst4(lb6, ri6, ari); gxi = bst4(sz, ri6, gxi); gzi = bst4(sx, ri6, gzi)
    ri7 = ld_i(7); ari = bst4(lb7, ri7, ari); gxi = bst4(sx, ri7, gxi); gyi = bst4(nsy, ri7, gyi)
    dE_dr = ir.fadd(dE_dr, hsum4(vmul(ari, dpic_v)))
    g_ux = hsum4(vmul(gxi, pic_v))
    g_uy = hsum4(vmul(gyi, pic_v))
    g_uz = hsum4(vmul(gzi, pic_v))

    if fence_ij:
        ir.emit('  call void asm sideeffect "", ""()')

    def get_rj(k):
        return pre_rj[k] if k < preload_j else ld_j(k)

    rj0, rj1, rj2 = get_rj(0), get_rj(1), get_rj(2)
    gxj, gyj, gzj = vneg(rj0), vneg(rj1), vneg(rj2)
    arj = bst4(ir.fneg(uz), rj2, bst4(ir.fneg(uy), rj1, vscale(ir.fneg(ux), rj0)))
    rj3 = get_rj(3); arj = bst4(lb3, rj3, arj); gxj = bst4(sy, rj3, gxj); gyj = bst4(sx, rj3, gyj)
    rj4 = get_rj(4); arj = bst4(lb4, rj4, arj); gyj = bst4(sz, rj4, gyj); gzj = bst4(sy, rj4, gzj)
    rj5 = get_rj(5); arj = bst4(lb5, rj5, arj); gzj = bst4(u3z, rj5, gzj)
    rj6 = get_rj(6); arj = bst4(lb6, rj6, arj); gxj = bst4(sz, rj6, gxj); gzj = bst4(sx, rj6, gzj)
    rj7 = get_rj(7); arj = bst4(lb7, rj7, arj); gxj = bst4(sx, rj7, gxj); gyj = bst4(nsy, rj7, gyj)
    dE_dr = ir.fadd(dE_dr, hsum4(vmul(arj, dpjc_v)))
    g_ux = ir.fadd(g_ux, hsum4(vmul(gxj, pjc_v)))
    g_uy = ir.fadd(g_uy, hsum4(vmul(gyj, pjc_v)))
    g_uz = ir.fadd(g_uz, hsum4(vmul(gzj, pjc_v)))

    inv_r = ir.frcp(r)
    scale_u = ir.fma(ir.fneg(ir.dot3(g_ux, g_uy, g_uz, ux, uy, uz)), inv_r, dE_dr)
    ex = ir.fma(scale_u, ux, ir.fmul(g_ux, inv_r))
    ey = ir.fma(scale_u, uy, ir.fmul(g_uy, inv_r))
    ez = ir.fma(scale_u, uz, ir.fmul(g_uz, inv_r))
    upd = [ir.fadd(ap[0], ex), ir.fadd(ap[1], ey), ir.fadd(ap[2], ez)]

    j3 = ir.zext64(ir.imul(j, "3"))
    if skip_self_br:
        for sub_c, ev in enumerate((ex, ey, ez)):
            pj_ptr = ir.tmp("pj")
            idx_j = j3 if sub_c == 0 else ir.iadd(j3, str(sub_c), "i64")
            ir.emit(f"  {pj_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_j}")
            ir.emit(f"  %oa_{sub_c} = atomicrmw fadd ptr addrspace(1) {pj_ptr}, float {ir.fneg(ev)} monotonic, align 4")
    else:
        at_chk = ir.iadd(ir.imul(ir.ctaid_x(), str(apb)), ir.ilshr(ir.tid_x(), sh))
        ir.emit(f"  br i1 {ir.icmp('ne', j, at_chk)}, label %atj, label %ate\natj:")
        for sub_c, ev in enumerate((ex, ey, ez)):
            pj_ptr = ir.tmp("pj")
            idx_j = j3 if sub_c == 0 else ir.iadd(j3, str(sub_c), "i64")
            ir.emit(f"  {pj_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_j}")
            ir.emit(f"  %oa_{sub_c} = atomicrmw fadd ptr addrspace(1) {pj_ptr}, float {ir.fneg(ev)} monotonic, align 4")
        ir.emit("  br label %ate\nate:")

    ir.emit("  br label %eb_cont\neb_cont:")
    ir.emit(f"  {k_next} = add i32 {k_phi}, {e_split}")
    ir.emit(f"  {pk_n} = or i32 {pk_v}, 0\n  {ae_n} = fadd <4 x float> {ae_v}, zeroinitializer")
    for c in range(3):
        ir.emit(f"  {an[c]} = fadd float {upd[c]}, 0x0000000000000000")
    ir.emit(f"  br i1 {has_n}, label %lh, label %ld\nld0:\n  br label %ld\nld:")
    fv = [ir.tmp(f"fv{c}") for c in range(3)]
    for c in range(3):
        ir.emit(f"  {fv[c]} = phi float [ {zero32}, %ld0 ], [ {upd[c]}, %eb_cont ]")
    cur = fv
    off_s = e_split >> 1
    while off_s >= 1:
        cur = [ir.fadd(cur[c], ir.shfl_xor_f32(cur[c], off_s)) for c in range(3)]
        off_s >>= 1
    tid_e = ir.tid_x()
    la_e, ln_e = ir.ilshr(tid_e, sh), ir.iand(tid_e, str(e_split - 1))
    at_e = ir.iadd(ir.imul(ir.ctaid_x(), str(apb)), la_e)
    ir.emit(f"  br i1 {ir.iand(ir.icmp('slt', at_e, '%N'), ir.icmp('eq', ln_e, '0'), 'i1')}, label %wb, label %done\nwb:")
    a3 = ir.zext64(ir.imul(at_e, "3"))
    for c in range(3):
        pi_ptr = ir.tmp("pi")
        idx_i = a3 if c == 0 else ir.iadd(a3, str(c), "i64")
        ir.emit(f"  {pi_ptr} = getelementptr float, ptr addrspace(1) %force, i64 {idx_i}")
        ir.emit(f"  %oi_{c} = atomicrmw fadd ptr addrspace(1) {pi_ptr}, float {cur[c]} monotonic, align 4")
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    text = v19.apply_fastmath_preset(v9.add_optsize_attr(v9.add_invariant_load_md(ir.finish())), fastmath)
    return text, block_threads, smem_bytes


# =============================================================================
# 4. L-Scale Zero-Tail-Loop Pass-1 (`apb=32, l=2, 64t, 123r/0B/16b=32w/SM`)
# =============================================================================

def emit_v21_p1_l_a32_ir(
    fn_name: str,
    cell_mode: str = "full",
    no_self: bool = True,
    apb: int = 32,
    lanes: int = 2,
    prefetch: bool = True,
    fastmath: str = "safe_cr",
    attr_mode: str = "minsize",
) -> tuple[str, int, int]:
    """Single-body, zero-tail-loop L-scale Pass-1 (3x smaller L1I, 123r/16b=32w/SM).
    Requires `(N & 31) == 0`, `K <= 4`, and `N * CAP < 256M` (all guarded in C++)."""
    _require(cell_mode in ("ortho", "tri", "full"), f"bad cell_mode {cell_mode}")
    block_threads = apb * lanes
    _require(block_threads in (64, 128, 256) and apb in (16, 32, 64) and lanes in (2, 4, 8), "bad p1 config")
    lane_sh = {2: "1", 4: "2", 8: "3"}[lanes]
    apb_sh = {16: "4", 32: "5", 64: "6"}[apb]
    act_s_off = 272
    mom_s_off = 336
    smem_bytes = (mom_s_off + (apb // 16) * 672 + 16) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    args = [
        "ptr addrspace(1) readonly %pos_f4", "ptr addrspace(1) readonly %nbr_aos",
        "ptr addrspace(1) readonly %nbr_cnt", "ptr addrspace(1) readonly %cell",
        "ptr addrspace(1) readonly %sp_tbl", "ptr addrspace(1) readonly %pf_tbl",
        "ptr addrspace(1) writeonly %moments", "ptr addrspace(1) writeonly %act_aos",
        "ptr addrspace(1) writeonly %act_edge", "ptr addrspace(1) writeonly %act_cnt",
        "i32 %N", "i32 %CAP", "i32 %K", "i32 %N_BINS", "float %inv_h",
    ]
    ir.begin_kernel(fn_name, args, maxntidx=block_threads)
    tid, bid = ir.tid_x(), ir.ctaid_x()
    zero, s3l = f32_lit(0.0), f32_lit(S3)
    nb_m1 = ir.isub("%N_BINS", "1")
    # K <= 4 -> pf_len <= 256 floats -> 64 float4s <= block_threads (64/128/256)
    pf_len = ir.imul(ir.imul("%K", "%K"), "16")
    pf_b = ir.ishl(tid, "2")
    ir.emit(f"  br i1 {ir.icmp('ult', pf_b, pf_len)}, label %pf_cp, label %pf_e\npf_cp:")
    pgp, pv, psp = ir.tmp("pgp"), ir.tmp("pv"), ir.tmp("psp")
    ir.emit(f"  {pgp} = getelementptr float, ptr addrspace(1) %pf_tbl, i64 {ir.zext64(pf_b)}")
    ir.emit(f"  {pv} = load {_VEC4}, ptr addrspace(1) {pgp}, align 16")
    ir.emit(f"  {psp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {pf_b}")
    ir.emit(f"  store {_VEC4} {pv}, ptr addrspace(3) {psp}, align 16\n  br label %pf_e\npf_e:")
    ir.emit(f"  br i1 {ir.icmp('ult', tid, str(apb))}, label %za, label %zae\nza:")
    ir.st_s(ir.iadd(str(act_s_off), tid), "0", "i32", 4)
    ir.emit("  br label %zae\nzae:")
    ir.syncthreads()

    la = ir.ilshr(tid, lane_sh)
    lane = ir.iand(tid, str(lanes - 1))
    atom = ir.iadd(ir.ishl(bid, apb_sh), la)
    ok_init = ir.icmp("slt", atom, "%N")
    sa32 = ir.sel(ok_init, atom, "0", "i32")
    cnt = ir.sel(ok_init, ir.ld_g("%nbr_cnt", ir.zext64(sa32), "i32", 4), "0", "i32")
    rb32 = ir.imul(sa32, "%CAP")
    xi_r, yi_r, zi_r, ti_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(sa32, "2")))
    tiK_r = ir.imul(ir.bitcast(ti_f, "float", "i32"), "%K")
    cell = {index: ir.ld_g("%cell", str(index)) for index in v19._P1_CELL[cell_mode]}

    def _displace(word, other, center):
        shifts = [ir.sitofp32(ir.isub(ir.iand(ir.ilshr(word, str(bit)), "7"), "3")) for bit in (23, 26, 29)]
        point = list(other)
        for index, value in cell.items():
            axis, component = divmod(index, 3)
            point[component] = ir.fma(shifts[axis], value, point[component])
        return [ir.fsub(coord, ref) for coord, ref in zip(point, center)]

    def nbr_off(k_i32):
        return ir.zext64(ir.iadd(rb32, k_i32))

    ir.emit(f"  br i1 {ir.icmp('slt', lane, cnt)}, label %pro, label %ld0\npro:")
    if prefetch:
        pk0 = ir.ld_g("%nbr_aos", nbr_off(lane), "i32", 4)
    ir.emit("  br label %lh\nlh:")
    kp, kn = ir.tmp("k"), ir.tmp("kn")
    ir.emit(f"  {kp} = phi i32 [ {lane}, %pro ], [ {kn}, %em ]")
    if prefetch:
        pkp, pkn = ir.tmp("pkp"), ir.tmp("pkn")
        ir.emit(f"  {pkp} = phi i32 [ {pk0}, %pro ], [ {pkn}, %em ]")
    ap = [ir.tmp(f"ap{c}") for c in range(42)]
    an = [ir.tmp(f"an{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {ap[c]} = phi float [ {zero}, %pro ], [ {an[c]}, %em ]")

    if not prefetch:
        pkp = ir.ld_g("%nbr_aos", nbr_off(kp), "i32", 4)
    jv = ir.iand(pkp, "8388607")
    xj, yj, zj, tj_f = ir.ld_g4("%pos_f4", ir.zext64(ir.ishl(jv, "2")))
    kn_v = ir.iadd(kp, str(lanes))
    has_n = ir.icmp("slt", kn_v, cnt)
    if prefetch:
        ks_pf = ir.sel(has_n, kn_v, kp, "i32")
        pkn_v = ir.ld_g("%nbr_aos", nbr_off(ks_pf), "i32", 4)

    dx, dy, dz = _displace(pkp, (xj, yj, zj), (xi_r, yi_r, zi_r))
    r2 = ir.dot3(dx, dy, dz, dx, dy, dz)
    cond = ir.fcmp("olt", r2, f32_lit(36.0)) if no_self else ir.iand(ir.fcmp("ogt", r2, zero), ir.fcmp("olt", r2, f32_lit(36.0)), "i1")
    ir.emit(f"  br i1 {cond}, label %eb, label %em\neb:")

    r = ir.fsqrt(ir.fadd(r2, f32_lit(1e-14)))
    inv_r = ir.frcp(r)
    ux, uy, uz = ir.fmul(dx, inv_r), ir.fmul(dy, inv_r), ir.fmul(dz, inv_r)
    tj = ir.bitcast(tj_f, "float", "i32")
    px_h = ir.tmp("px"); ir.emit(f"  {px_h} = xor i32 {atom}, {jv}")
    kh_v = ir.tmp("kh"); ir.emit(f"  {kh_v} = xor i1 {ir.icmp('sgt', jv, atom)}, {ir.icmp('ne', ir.iand(px_h, '1'), '0')}")
    cond_cp = kh_v if no_self else ir.ior(ir.icmp("eq", jv, atom), kh_v, "i1")
    ir.emit(f"  br i1 {cond_cp}, label %cp, label %cpe\ncp:")
    pa, sl = ir.tmp("pac"), ir.tmp("asl")
    ir.emit(f"  {pa} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {ir.iadd(str(act_s_off), la)}")
    ir.emit(f"  {sl} = atomicrmw add ptr addrspace(3) {pa}, i32 1 monotonic")
    e32 = ir.iadd(rb32, sl)
    ir.st_g("%act_aos", ir.zext64(e32), ir.ior(jv, ir.ishl(tj, "23"), "i32"), "i32", 4)
    v9._st_g4(ir, "%act_edge", ir.zext64(ir.ishl(e32, "2")), ux, uy, uz, r)
    ir.emit("  br label %cpe\ncpe:")

    s_env = ir.fmul(r, f32_lit(INV_RC))
    u_env = ir.fsub(f32_lit(1.0), s_env)
    u2 = ir.fmul(u_env, u_env)
    poly = ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, ir.fma(s_env, f32_lit(35.0), f32_lit(20.0)), f32_lit(10.0)), f32_lit(4.0)), f32_lit(1.0))
    chi = ir.fmul(ir.fmul(u2, u2), poly)
    chi2 = ir.fmul(chi, chi)
    rf = ir.fmul(r, "%inv_h")
    kb = ir.fptosi32(rf)
    k_bin = ir.sel(ir.icmp("slt", kb, nb_m1), kb, nb_m1, "i32")
    t = ir.fsub(rf, ir.sitofp32(k_bin))
    pb_b = ir.imul(ir.iadd(tiK_r, tj), "16")
    sb32 = ir.ishl(k_bin, "5")
    upd = [None] * 42
    upd[0] = ir.fadd(ap[0], chi2)
    upd[1] = ir.fma(chi2, chi2, ap[1])
    for c in range(4, 8):
        c0, c1, c2, c3 = ir.ld_g4("%sp_tbl", ir.zext64(ir.iadd(sb32, str(c * 4))))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        sc, shv = v9._ld_s2(ir, ir.iadd(pb_b, str(c * 2)))
        upd[2 + c] = ir.fadd(ap[2 + c], ir.fma(gt, sc, ir.fmul(shv, chi)))
    radial = []
    for c in range(4):
        c0, c1, c2, c3 = ir.ld_g4("%sp_tbl", ir.zext64(sb32 if c == 0 else ir.iadd(sb32, str(c * 4))))
        gt = ir.fma(t, ir.fma(t, ir.fma(t, c3, c2), c1), c0)
        sc, shv = v9._ld_s2(ir, pb_b if c == 0 else ir.iadd(pb_b, str(c * 2)))
        p = ir.fma(gt, sc, ir.fmul(shv, chi))
        upd[2 + c] = ir.fadd(ap[2 + c], p)
        radial.append(ir.fmul(p, chi))
    ux2, uy2, uz2 = ir.fmul(ux, ux), ir.fmul(uy, uy), ir.fmul(uz, uz)
    basis = (
        ux, uy, uz, ir.fmul(ux, uy), ir.fmul(uy, uz), ir.fma(f32_lit(1.5), uz2, f32_lit(-0.5)),
        ir.fmul(ux, uz), ir.fmul(f32_lit(0.5), ir.fsub(ux2, uy2)),
    )
    quadrupole = [ir.fmul(s3l, value) for value in radial]
    for band, factor in enumerate(basis):
        weights = radial if band in (0, 1, 2, 5) else quadrupole
        offset = 10 + 4 * band
        carry = ap[offset:offset + 4]
        upd[offset:offset + 4] = [ir.fma(factor, weight, field) for weight, field in zip(weights, carry)]
    ir.emit("  br label %em\nem:")
    for c in range(42):
        ir.emit(f"  {an[c]} = phi float [ {ap[c]}, %lh ], [ {upd[c]}, %cpe ]")
    ir.emit(f"  {kn} = add i32 {kn_v}, 0")
    if prefetch:
        ir.emit(f"  {pkn} = add i32 {pkn_v}, 0")
    ir.emit(f"  br i1 {has_n}, label %lh, label %ld\nld0:\n  br label %ld\nld:")
    fv = [ir.tmp(f"fv{c}") for c in range(42)]
    for c in range(42):
        ir.emit(f"  {fv[c]} = phi float [ {zero}, %ld0 ], [ {an[c]}, %em ]")

    rv = [_shfl_sum_n(ir, fv[c], lanes) for c in range(42)]
    ir.syncthreads()
    t_end, b_end = ir.tid_x(), ir.ctaid_x()
    la_e, ln_e = ir.ilshr(t_end, lane_sh), ir.iand(t_end, str(lanes - 1))
    at_e = ir.iadd(ir.ishl(b_end, apb_sh), la_e)
    ir.emit(f"  br i1 {ir.icmp('eq', ln_e, '0')}, label %wb_s, label %wb_se\nwb_s:")
    ir.emit(f"  br i1 {ir.icmp('slt', at_e, '%N')}, label %st_ac, label %st_ace\nst_ac:")
    ir.st_g("%act_cnt", ir.zext64(at_e), ir.ld_s(ir.iadd(str(act_s_off), la_e), "i32", 4), "i32", 4)
    ir.emit("  br label %st_ace\nst_ace:")
    sb_o = ir.imul(ir.ilshr(la_e, "4"), "672")
    sa_o = ir.iand(la_e, "15")
    base_s = ir.iadd(str(mom_s_off), ir.iadd(sb_o, sa_o))
    for c in range(42):
        ir.st_s(ir.iadd(base_s, str(c * 16)), rv[c])
    ir.emit("  br label %wb_se\nwb_se:")
    ir.syncthreads()
    n_f4 = (apb // 16) * 168
    bb = ir.imul(ir.zext64(b_end), str(n_f4 * 4), "i64")
    for p_i in range(0, n_f4, block_threads):
        ti_f4 = t_end if p_i == 0 else ir.iadd(t_end, str(p_i))
        if p_i + block_threads > n_f4:
            ir.emit(f"  br i1 {ir.icmp('ult', ti_f4, str(n_f4))}, label %gf_{p_i}, label %dn\ngf_{p_i}:")
        q = ir.ishl(ti_f4, "2")
        sp, vv, gp = ir.tmp("sp"), ir.tmp("vv"), ir.tmp("gp")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {ir.iadd(q, str(mom_s_off))}")
        ir.emit(f"  {vv} = load {_VEC4}, ptr addrspace(3) {sp}, align 16")
        ir.emit(f"  {gp} = getelementptr float, ptr addrspace(1) %moments, i64 {ir.iadd(bb, ir.zext64(q), 'i64')}")
        ir.emit(f"  store {_VEC4} {vv}, ptr addrspace(1) {gp}, align 16")
    ir.emit("  br label %dn\ndn:")
    ir.end_kernel()
    ir_txt = v9.add_invariant_load_md(ir.finish())
    ir_txt = v9.add_minsize_attr(ir_txt) if attr_mode == "minsize" else v9.add_optsize_attr(ir_txt)
    ir_txt = v19.apply_fastmath_preset(ir_txt, fastmath)
    return ir_txt, block_threads, smem_bytes
