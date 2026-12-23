#!/usr/bin/env python3
"""Stage-1 v16 Self-Contained MTGPU LLVM-IR Kernels (MTT S5000 `mp_31`, 100% 0B Spill, 0 UB, 0 membar.gl).

Zero `scratch/` dependencies; offline CPU compiled via `build_train_engine.py`:
  1. `narrow_indices_v2`: Rebuilds bounded affine element indices in `i32` (including `select i1 ..., i64` and `sub i64`)
     with single `zext i32 -> i64` + trailing `+imm` preserved for `-mtgpu-tiny-offset-hint` LSU offset folding.
  2. Readout + PA upgrades (`patch_m2_sym_ld4`, `patch_m2_no_b222_T`, `patch_m4_sym_ld4`, `patch_m4_no_b222_T`,
     `patch_pb2_tri_lut`, `patch_m2_pa_2grp`, `patch_drop_un2d`):
     - Pre-expands symmetric 4x4 readout matrices (`S1/S2/Cm0/Cm1` & duals) into 16B-aligned SMEM for 128-bit `ld_s4`.
     - Eliminates all 3 `_b222_T_ir` blocks in `m2`/`m4` `pb2_w0` via `pb2_w4`'s `_b222_B` vectors + warp shuffle.
     - Replaces 6-select `ci_k/cj_k` triangular index trees with 2-op 20-bit `R_BITS/C_BITS` LUT.
     - Merges `m2` `PA` (`4x128t -> 2x128t`, -50% `ephi/chi` loads) on `tr_m2_k4_m4_{s1,s16}`.
     - Drops mathematically zero `un2_d = 2*dot(u, u_dot)` (`u . u_dot == 0`) in `m4` and `k6`.
  3. Upgraded kernels (all verified 0B spill, 0 UB, 0 membar.gl, 0 fence.acq):
     - `emit_tr_k2a_tc_h16_h4_v16`       (`27r /  2.7 KB`, `FL_K2A`)
     - `emit_tr_k6_tc_h16_5cta_h4_v16`   (`57r /  8.5 KB`, `FL_HS`)
     - `emit_tr_m2_k4_m4_v16`            (`65r / 40.3 KB`, `occ=2`, `FL_NO`, for `s1/s16` and `k2a12` `s1/s16`)
     - `emit_tr_k2a12_m2_k4_m4_s1_pf0_v16` (`68r / 47.6 KB`, `occ=2`, `FL_NO`, `K==2` `G06 N=64` `pf@t0` on `bid==nb_k2a`)
     - `emit_tr_k6tc16_k57_v16`          (`88r / 22.4 KB`, `FL_HS`, `strip_pk7_pf` + `n_stripes=8` + `drop_un2d` + `narrow_v2`)
     - `emit_tr_step_g06_n36_v16`        (`97r / 78.4 KB`, `FL_HS`, `G36_za5sm`: zero-atomic `k6` into `%grad[tile*1056]`, `Eh<=432` guard, 5-SM `k7`, `sm36pf@t0`, 1-wave `k5m`)
     - `emit_tr_step_a08_n8_v16`         (`89r / 98.5 KB`, `FL_SB`, `v15l` + `sym_ld4` + `pb2_lut` + `drop_un2d` + `narrow_v2`)
     - `emit_tr_k57_v16_k3_split56`      (`119r / 18.1 KB`, `FL_SB`, `v14` + `narrow_v2`)
"""
from __future__ import annotations

import re
from typing import Tuple

from mtgpu_ir import MTGPU_DATALAYOUT, MtgpuIR, f32_lit
from emit_readout_mubin import INV_NEG_S5, INV_NEG_S5_S2, INV_S2, INV_S6, S2, S3, _b222_B_ir
from emit_train_part1 import OFF_WA1, emit_tr_k4_atom_force_v
from emit_train_v5 import _extract_body_and_decls
from emit_train_v10 import _emit_tr_k5v_f4
from emit_train_v11 import _add_minsize, emit_tr_k2a_warp32_12p_v11
from emit_train_v12 import _emit_tr_k5m_dual1024, emit_tr_m2_v12, emit_tr_m4_v12
from emit_train_v13 import emit_tr_k6_tc_h16_5cta_v13
from emit_train_v13_b2 import (
    DIRECT_STEP_ARGS,
    STEP_SMEM_BYTES,
    ZOP_SMEM_SLOT,
    _bar_full,
    _bar_sig,
    _bar_wait,
    _bind_sub,
)
from emit_train_v14_b2 import (
    _build_k7_2sm_pair,
    _emit_k2a_waitpf_t0,
    _emit_pfk2_1sm,
    _emit_reloc_lines,
    _patch_m2_v12_smem_stash,
    _patch_m4_v12_skip_preloads,
    emit_tr_k57_v14_k3_split56,
    emit_tr_k6tc16_k57_v14,
)
import emit_train_v15 as ev15
from emit_train_v15 import (
    _ZA_STRIDE,
    _emit_k7_b1_za_par8_half,
    _emit_sm45_pf_w1_768,
    _patch_k7_p0pf_za_par16,
    emit_tr_k2a_tc_h16_h4_v15,
    emit_tr_k6_tc_h16_5cta_h4_v15,
)

# 20-bit triangular index lookup tables for k in 0..9 -> (r, c) with 0 <= r <= c < 4
_R_BITS = str(sum(r << (2 * k) for k, r in enumerate([0, 0, 0, 0, 1, 1, 1, 2, 2, 3])))
_C_BITS = str(sum(c << (2 * k) for k, c in enumerate([0, 1, 2, 3, 1, 2, 3, 2, 3, 3])))


# ==============================================================================
# Part 1: Universal `mp_31` IR Transforms (`narrow_indices_v2`, `drop_un2d`, `pb2_lut`)
# ==============================================================================

def narrow_indices_v2(text: str) -> str:
    """Rebuild bounded affine global element indices in `i32` (incl. `select i1 ..., i64` and `sub i64`),
    followed by single `zext i32 -> i64` and trailing `+imm` preserved for LSU imm-offset folding."""
    aliases, expanded, cache, output = {}, {}, {}, []
    for line in text.splitlines():
        if line.endswith(":"):
            cache.clear()
        cast = re.fullmatch(r"  (%\w+) = [zs]ext i32 (%\w+) to i64", line)
        expr = re.fullmatch(r"  (%\w+) = (add|sub|mul|shl) (?:nuw |nsw )*i64 ([%\w]+), ([%\w]+)", line)
        sel64 = re.fullmatch(r"  (%\w+) = select i1 (%\w+), i64 ([%\w]+), i64 ([%\w]+)", line)
        if cast:
            aliases[cast[1]] = (cast[2], 0)
        if expr:
            name, op, lhs, rhs = expr.groups()
            if lhs.isdecimal() and op not in ("shl", "sub"):
                lhs, rhs = rhs, lhs
            if lhs in aliases and (rhs in aliases or (rhs.isdecimal() and int(rhs) < 2**31)):
                left, off = aliases[lhs]
                if op == "add" and rhs.isdecimal():
                    aliases[name] = left, off + int(rhs)
                elif op == "sub" and rhs.isdecimal() and off >= int(rhs):
                    aliases[name] = left, off - int(rhs)
                elif op in ("add", "sub") or (rhs.isdecimal() and (op != "shl" or int(rhs) < 31)):
                    right, delta = aliases.get(rhs, (rhs, 0))
                    if op == "mul":
                        off *= int(rhs)
                    elif op == "shl":
                        off <<= int(rhs)
                    elif op == "sub":
                        delta = -delta
                    if 0 <= off + delta < 2**31:
                        aliases[name] = name + "_ix", off + delta
                        expanded[name] = f"  {name}_ix = {op} i32 {left}, {right}"
        if sel64:
            name, cond, t_v, f_v = sel64.groups()
            t_ok = (t_v in aliases and aliases[t_v][1] == 0) or (t_v.isdecimal() and int(t_v) < 2**31)
            f_ok = (f_v in aliases and aliases[f_v][1] == 0) or (f_v.isdecimal() and int(f_v) < 2**31)
            if t_ok and f_ok:
                tv32 = aliases[t_v][0] if t_v in aliases else t_v
                fv32 = aliases[f_v][0] if f_v in aliases else f_v
                aliases[name] = (name + "_ix", 0)
                expanded[name] = f"  {name}_ix = select i1 {cond}, i32 {tv32}, i32 {fv32}"
        gep = re.fullmatch(r"(  %\w+ = getelementptr (?:inbounds )?.+, ptr addrspace\(1\) %\w+, i64 )(%\w+)", line)
        if gep and gep[2] in aliases:
            base, offset = aliases[gep[2]]
            if base not in cache:
                wide = f"%wide_{len(output)}"
                output.append(f"  {wide} = zext i32 {base} to i64")
                cache[base] = wide
            index = cache[base]
            if offset:
                index = f"%imm_{len(output)}"
                output.append(f"  {index} = add i64 {cache[base]}, {offset}")
            line = gep[1] + index
        output.append(line)
        if expr and expr[1] in expanded:
            output.append(expanded[expr[1]])
        if sel64 and sel64[1] in expanded:
            output.append(expanded[sel64[1]])
    live = set()
    pure = re.compile(r"  (%\w+) = (?:sext|zext|mul|shl|add|sub|select) (?:nuw |nsw )*(?:i(?:32|64)|i1 )")
    for line in output:
        if not pure.match(line):
            live.update(re.findall(r"%\w+", line))
    kept = []
    for line in reversed(output):
        match = pure.match(line)
        if match:
            if match[1] not in live:
                continue
            live.update(re.findall(r"%\w+", line[match.end():]))
        kept.append(line)
    return "\n".join(reversed(kept)) + "\n"


def patch_drop_un2d(ir_s: str, min_hits: int = 1) -> str:
    """Drop mathematically zero `un2_d = 2 * dot3(u, u_dot) == 0` in `b2_dot[2] = 0.5*(6*uz*udz - un2_d) = 3*uz*udz`."""
    out, n = re.subn(
        r"  (%\S+) = fmul float (%\S+), (%\S+)\n"
        r"  (%\S+) = fneg float (%\S+)\n"
        r"  (%\S+) = call float @llvm\.fma\.f32\(float 0x4018000000000000, float \1, float \4\)\n"
        r"  (%\S+) = fmul float 0x3FE0000000000000, \6\n",
        r"  \1 = fmul float \2, \3\n  \7 = fmul float 0x4008000000000000, \1\n",
        ir_s,
    )
    assert n >= min_hits, f"patch_drop_un2d matched {n} < {min_hits}"
    return out


def patch_pb2_tri_lut(ir_s: str, min_hits: int = 2) -> str:
    """Replace 6-select `ci_k/cj_k` triangular index trees (`pb2_g12` & `pb2_b112`) with 2-op 20-bit LUT."""
    pat = re.compile(
        r"  %\S+ = icmp ult i32 (%\S+), 4\n"
        r"  %\S+ = icmp ult i32 \1, 7\n"
        r"  %\S+ = icmp ult i32 \1, 9\n"
        r"  %\S+ = select i1 %\S+, i32 2, i32 3\n"
        r"  %\S+ = select i1 %\S+, i32 1, i32 %\S+\n"
        r"  (%\S+) = select i1 %\S+, i32 0, i32 %\S+\n"
        r"  %\S+ = icmp ult i32 \1, 4\n"
        r"  %\S+ = icmp ult i32 \1, 7\n"
        r"  %\S+ = sub i32 \1, 3\n"
        r"  %\S+ = icmp eq i32 \1, 7\n"
        r"  %\S+ = select i1 %\S+, i32 2, i32 3\n"
        r"  %\S+ = select i1 %\S+, i32 %\S+, i32 %\S+\n"
        r"  (%\S+) = select i1 %\S+, i32 \1, i32 %\S+\n"
    )
    cnt = [0]

    def repl(m: re.Match) -> str:
        k = cnt[0]
        cnt[0] += 1
        pk, ci, cj = m.group(1), m.group(2), m.group(3)
        return (
            f"  %tl_sh_{k} = shl nuw nsw i32 {pk}, 1\n"
            f"  %tl_rs_{k} = lshr i32 {_R_BITS}, %tl_sh_{k}\n"
            f"  {ci} = and i32 %tl_rs_{k}, 3\n"
            f"  %tl_cs_{k} = lshr i32 {_C_BITS}, %tl_sh_{k}\n"
            f"  {cj} = and i32 %tl_cs_{k}, 3\n"
        )

    out = pat.sub(repl, ir_s)
    assert cnt[0] >= min_hits, f"patch_pb2_tri_lut matched {cnt[0]} < {min_hits}"
    return out


# ==============================================================================
# Part 2: Readout `sym_ld4`, `no_b222_T`, and `m2` 2-Group `PA`
# ==============================================================================

def _ld_s4_f(ir: MtgpuIR, base_i: str) -> list[str]:
    p = ir.tmp("s4p")
    v = ir.tmp("s4v")
    ir.emit(f"  {p} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}")
    ir.emit(f"  {v} = load <4 x float>, ptr addrspace(3) {p}, align 16")
    out = []
    for k in range(4):
        e = ir.tmp("s4e")
        ir.emit(f"  {e} = extractelement <4 x float> {v}, i32 {k}")
        out.append(e)
    return out


def _dot5(ir: MtgpuIR, a: list[str], b: list[str]) -> str:
    acc = ir.fmul(a[0], b[0])
    for k in range(1, 5):
        acc = ir.fma(a[k], b[k], acc)
    return acc


def _q_to_p(ir: MtgpuIR, M00: str, M11: str, M22: str, M01: str, M12: str, M02: str) -> list[str]:
    return [
        ir.fmul(M01, f32_lit(INV_S2)),
        ir.fmul(M12, f32_lit(INV_S2)),
        ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
        ir.fmul(M02, f32_lit(INV_S2)),
        ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2)),
    ]


def patch_m2_no_b222_T(m2_ir: str) -> str:
    """Eliminate `_b222_T_ir` from `m2` `pb2_w0` by computing `desc[48..51]` from `pb2_w4`'s `B(p,p)/B(q,q)`."""
    s = m2_ir
    tid = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", s).group(1)
    a72 = re.search(r"  (%\S+) = mul (?:nuw )?(?:nsw )?i64 %\S+, 72", s).group(1)
    i_w0 = s.index("pb2_w0:\n")
    i_w1 = s.index("pb2_w1:\n", i_w0)
    s = s[:i_w0] + "pb2_w0:\n  br label %pb2_s\n" + s[i_w1:]
    i_w4 = s.index("pb2_w4:\n")
    i_w3g = s.index("pb2_w3_go:\n", i_w4)
    sub = MtgpuIR("m2b2t")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("m2b2t", [], maxntidx=768)
    sub._id = 905000
    sub.emit("pb2_w4:")
    bk = sub.isub(tid, "128")
    sub.emit(f"  br i1 {sub.icmp('ult', bk, '3')}, label %pb2_b3, label %pb2_s\npb2_b3:")
    p_s = [sub.ld_s_const(5544 + m) for m in range(5)]
    q_s = [sub.ld_s_const(5549 + m) for m in range(5)]
    bu = [sub.sel(sub.icmp("eq", bk, "2"), q_s[m], p_s[m]) for m in range(5)]
    bv = [sub.sel(sub.icmp("eq", bk, "0"), p_s[m], q_s[m]) for m in range(5)]
    rb_b = _b222_B_ir(sub, bu, bv)
    bo_b = sub.iadd("6016", sub.imul(bk, "5"))
    for m in range(5):
        sub.st_s(bo_b if m == 0 else sub.iadd(bo_b, str(m)), rb_b[m])
    sub.emit(f"  br i1 {sub.icmp('ne', bk, '1')}, label %pb2_t4, label %pb2_s\npb2_t4:")
    is_b2 = sub.icmp("eq", bk, "2")
    va = _dot5(sub, rb_b, p_s)
    vb = _dot5(sub, rb_b, q_s)
    va_s = sub.sel(is_b2, sub.fmul(f32_lit(S3), va), va)
    vb_s = sub.sel(is_b2, vb, sub.fmul(f32_lit(S3), vb))
    ca = sub.sel(is_b2, "50", "48", "i32")
    cb = sub.sel(is_b2, "51", "49", "i32")
    for col_i, val in ((ca, va_s), (cb, vb_s)):
        nv = sub.fmul(sub.fsub(val, sub.ld_s(sub.iadd("5352", col_i))), sub.ld_s(sub.iadd("5422", col_i)))
        sub.st_s(col_i, nv)
        sub.st_g("%desc", sub.iadd(a72, sub.zext64(col_i), "i64"), nv)
    sub.emit("  br label %pb2_s")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return s[:i_w4] + snip + s[i_w3g:]


def patch_m4_no_b222_T(m4_ir: str) -> str:
    """Eliminate both `_b222_T_ir` blocks from `m4` `pb2_w0` via `pb2_w4`'s `B(p,p)/B(p,q)/B(q,q)` + warp shuffle."""
    s = m4_ir
    tid = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", s).group(1)
    atom = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)", s).group(1)
    a64 = re.search(rf"  (%\S+) = sext i32 {re.escape(atom)} to i64", s).group(1)
    a72 = re.search(rf"  (%\S+) = mul (?:nuw )?(?:nsw )?i64 {re.escape(a64)}, 72", s).group(1)
    i_w0 = s.index("pb2_w0:\n")
    i_w1 = s.index("pb2_w1:\n", i_w0)
    s = s[:i_w0] + "pb2_w0:\n  br label %pb2_s\n" + s[i_w1:]
    i_w4 = s.index("pb2_w4:\n")
    i_w3g = s.index("pb2_w3_go:\n", i_w4)
    sub = MtgpuIR("m4b2t")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("m4b2t", [], maxntidx=768)
    sub._id = 908000
    sub.emit("pb2_w4:")
    bk = sub.isub(tid, "128")
    bk_ok = sub.icmp("ult", bk, "7")
    bks = sub.sel(bk_ok, bk, "0", "i32")
    p_s = [sub.ld_s_const(5804 + m) for m in range(5)]
    q_s = [sub.ld_s_const(5809 + m) for m in range(5)]
    pd_s = [sub.ld_s_const(5884 + m) for m in range(5)]
    qd_s = [sub.ld_s_const(5889 + m) for m in range(5)]
    bu = [
        sub.sel(
            sub.ior(sub.icmp("eq", bks, "3"), sub.icmp("eq", bks, "4"), "i1"),
            pd_s[m],
            sub.sel(sub.ior(sub.icmp("eq", bks, "2"), sub.icmp("eq", bks, "6"), "i1"), q_s[m], p_s[m]),
        )
        for m in range(5)
    ]
    bv = [
        sub.sel(
            sub.icmp("uge", bks, "5"),
            qd_s[m],
            sub.sel(sub.ior(sub.icmp("eq", bks, "0"), sub.icmp("eq", bks, "3"), "i1"), p_s[m], q_s[m]),
        )
        for m in range(5)
    ]
    res_b = _b222_B_ir(sub, bu, bv)
    vp_dot = _dot5(sub, res_b, pd_s)
    vq_dot = _dot5(sub, res_b, qd_s)
    t0q = sub.shfl_idx_f32(vq_dot, "0")
    t1p = sub.shfl_idx_f32(vp_dot, "1")
    t1q = sub.shfl_idx_f32(vq_dot, "1")
    t2p = sub.shfl_idx_f32(vp_dot, "2")
    t2q = sub.shfl_idx_f32(vq_dot, "2")
    sub.emit(f"  br i1 {bk_ok}, label %pb2_b7, label %pb2_s\npb2_b7:")
    b_dst = sub.iadd("6656", sub.imul(bk, "5"))
    for m in range(5):
        sub.st_s(b_dst if m == 0 else sub.iadd(b_dst, str(m)), res_b[m])
    sub.emit(f"  br i1 {sub.icmp('ult', bk, '4')}, label %pb2_t4, label %pb2_s\npb2_t4:")
    dd0 = sub.fmul(f32_lit(3.0), vp_dot)
    dd1 = sub.fmul(f32_lit(S3), sub.fma(f32_lit(2.0), t1p, t0q))
    dd2 = sub.fmul(f32_lit(S3), sub.fma(f32_lit(2.0), t1q, t2p))
    dd3 = sub.fmul(f32_lit(3.0), t2q)
    ddv = sub.sel(
        sub.icmp("eq", bk, "0"),
        dd0,
        sub.sel(sub.icmp("eq", bk, "1"), dd1, sub.sel(sub.icmp("eq", bk, "2"), dd2, dd3)),
    )
    col_i = sub.iadd("48", bk)
    nv = sub.fmul(ddv, sub.ld_s(sub.iadd("5640", col_i)))
    sub.st_s(col_i, nv)
    sub.st_g("%desc_dot", sub.iadd(a72, sub.zext64(col_i), "i64"), nv)
    sub.emit("  br label %pb2_s")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return s[:i_w4] + snip + s[i_w3g:]


def patch_m2_sym_ld4(m2_ir: str) -> str:
    """Pre-expand `S1, S2, Cm0, Cm1` into 16B-aligned SMEM[352..415] during `b0_st` for 128-bit `ld_s4`."""
    s = m2_ir
    i_b0 = s.index("b0_st:\n")
    i_pds0 = s.index("  br label %pd_s0\n", i_b0)
    cch = re.search(r"add nuw nsw i32 5422, (%\S+)", s[i_b0:i_pds0]).group(1)

    sub = MtgpuIR("m2sym_exp")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("m2sym_exp", [], maxntidx=768)
    sub._id = 910000
    u = sub.isub(cch, "8")
    sub.emit(f"  br i1 {sub.icmp('ult', u, '40')}, label %b0_sym, label %pd_s0\nb0_sym:")
    is_s1 = sub.icmp("ult", u, "10")
    is_lt20 = sub.icmp("ult", u, "20")
    u10 = sub.isub(u, "10")
    u20 = sub.isub(u, "20")
    k_v = sub.sel(is_s1, u, sub.sel(is_lt20, u10, sub.ilshr(u20, "1"), "i32"), "i32")
    sh = sub.ishl(k_v, "1")
    r_v = sub.iand(sub.ilshr(_R_BITS, sh), "3")
    c_v = sub.iand(sub.ilshr(_C_BITS, sh), "3")
    is_d = sub.icmp("eq", r_v, c_v)
    sc_s = sub.sel(is_d, f32_lit(2.0), f32_lit(S2))
    sc_c = sub.sel(is_d, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2))
    sv = sub.fmul("%ps2_v", sub.sel(is_lt20, sc_s, sc_c))
    cm_b = sub.sel(sub.icmp("eq", sub.iand(u20, "1"), "0"), "384", "400", "i32")
    base = sub.sel(is_s1, "352", sub.sel(is_lt20, "368", cm_b, "i32"), "i32")
    o_rc = sub.ior(sub.ishl(r_v, "2"), c_v)
    o_cr = sub.ior(sub.ishl(c_v, "2"), r_v)
    sub.st_s(sub.iadd(base, o_rc), sv)
    sub.st_s(sub.iadd(base, o_cr), sv)
    sub.emit("  br label %pd_s0")
    sub.end_kernel()
    exp_snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    s = s[:i_pds0] + exp_snip + s[i_pds0 + len("  br label %pd_s0\n"):]

    i_w1 = s.index("pd1_w1:\n")
    i_g1 = s.index("pd1_g1:\n", i_w1)
    i_g1e = s.index("  br label %pd1_s\n", i_g1) + len("  br label %pd1_s\n")
    t1 = re.search(r"  (%\S+) = sub i32 %\S+, 32", s[i_w1:i_g1]).group(1)
    sb1 = MtgpuIR("m2g1")
    sb1.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sb1.begin_kernel("m2g1", [], maxntidx=768)
    sb1._id = 911000
    sb1.emit("pd1_g1:")
    mg1 = sb1.ilshr(t1, "2")
    cg1 = sb1.iand(t1, "3")
    a1_m = _ld_s4_f(sb1, sb1.iadd("5532", sb1.ishl(mg1, "2")))
    S1_r = _ld_s4_f(sb1, sb1.iadd("352", sb1.ishl(cg1, "2")))
    sb1.st_s(sb1.iadd("192", t1), sb1.dot4(a1_m, S1_r))
    sb1.emit("  br label %pd1_s")
    sb1.end_kernel()
    s = s[:i_g1] + sb1.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + s[i_g1e:]

    i_w2 = s.index("pd1_w2:\n")
    i_pr = s.index("pd1_pr:\n", i_w2)
    i_prm = s.index("pd1_prm:\n", i_pr)
    t2 = re.search(r"  (%\S+) = sub i32 %\S+, 64", s[i_w2:i_pr]).group(1)
    dqs_vars = re.findall(r"phi float \[ (%\S+), %pd1_pr \]", s[i_prm:s.index("pd1_qst:\n", i_prm)])
    assert len(dqs_vars) == 6
    sb2 = MtgpuIR("m2pr")
    sb2.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sb2.begin_kernel("m2pr", [], maxntidx=768)
    sb2._id = 912000
    sb2.emit("pd1_pr:")
    b_d = sb2.ilshr(t2, "2")
    c_d = sb2.iand(t2, "3")
    is_b0d = sb2.icmp("eq", b_d, "0")
    qb_d = sb2.sel(is_b0d, "5576", "5582", "i32")
    Q00, Q11, Q22, Q01, Q12, Q02 = [sb2.ld_s(qb_d if k == 0 else sb2.iadd(qb_d, str(k))) for k in range(6)]
    qs_d = sb2.iadd("5588", sb2.imul(t2, "3"))
    qx = sb2.ld_s(qs_d)
    qy = sb2.ld_s(sb2.iadd(qs_d, "1"))
    qz = sb2.ld_s(sb2.iadd(qs_d, "2"))
    ax = sb2.ld_s(sb2.iadd("5532", c_d))
    ay = sb2.ld_s(sb2.iadd("5536", c_d))
    az = sb2.ld_s(sb2.iadd("5540", c_d))
    Cm_r = _ld_s4_f(sb2, sb2.iadd("384", sb2.ishl(t2, "2")))
    dqc = sb2.fmul(f32_lit(2.0), sb2.ld_s(sb2.iadd("52", t2)))
    cx = sb2.dot4(Cm_r, _ld_s4_f(sb2, "5532"))
    cy = sb2.dot4(Cm_r, _ld_s4_f(sb2, "5536"))
    cz = sb2.dot4(Cm_r, _ld_s4_f(sb2, "5540"))
    tx = sb2.fma(dqc, qx, cx)
    ty = sb2.fma(dqc, qy, cy)
    tz = sb2.fma(dqc, qz, cz)
    bo_d = sb2.sel(is_b0d, "204", "216", "i32")
    sb2.st_s(sb2.iadd(bo_d, c_d), sb2.dot3(Q00, Q01, Q02, tx, ty, tz))
    sb2.st_s(sb2.iadd(sb2.iadd(bo_d, "4"), c_d), sb2.dot3(Q01, Q11, Q12, tx, ty, tz))
    sb2.st_s(sb2.iadd(sb2.iadd(bo_d, "8"), c_d), sb2.dot3(Q02, Q12, Q22, tx, ty, tz))
    ux = sb2.fma(f32_lit(0.5), cx, sb2.fmul(dqc, qx))
    uy = sb2.fma(f32_lit(0.5), cy, sb2.fmul(dqc, qy))
    uz = sb2.fma(f32_lit(0.5), cz, sb2.fmul(dqc, qz))
    dqs_n = [
        sb2.fmul(ux, ax),
        sb2.fmul(uy, ay),
        sb2.fmul(uz, az),
        sb2.fma(ux, ay, sb2.fmul(uy, ax)),
        sb2.fma(uy, az, sb2.fmul(uz, ay)),
        sb2.fma(ux, az, sb2.fmul(uz, ax)),
    ]
    for old_v, new_v in zip(dqs_vars, dqs_n):
        sb2.emit(f"  {old_v} = fadd float {new_v}, 0x0000000000000000")
    sb2.emit("  br label %pd1_prm")
    sb2.end_kernel()
    s = s[:i_pr] + sb2.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + s[i_prm:]

    i_w4 = s.index("pd1_w4:\n")
    i_s2 = s.index("pd1_s2:\n", i_w4)
    i_s2e = s.index("  br label %pd1_s\n", i_s2) + len("  br label %pd1_s\n")
    t4 = re.search(r"  (%\S+) = sub i32 %\S+, 128", s[i_w4:i_s2]).group(1)
    sb4 = MtgpuIR("m2s2")
    sb4.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sb4.begin_kernel("m2s2", [], maxntidx=768)
    sb4._id = 914000
    sb4.emit("pd1_s2:")
    mi4 = sb4.ilshr(t4, "2")
    ci4 = sb4.iand(t4, "3")
    a2_4 = _ld_s4_f(sb4, sb4.iadd("5556", sb4.ishl(mi4, "2")))
    S2_r = _ld_s4_f(sb4, sb4.iadd("368", sb4.ishl(ci4, "2")))
    sb4.st_s(sb4.iadd("320", t4), sb4.dot4(a2_4, S2_r))
    sb4.emit("  br label %pd1_s")
    sb4.end_kernel()
    return s[:i_s2] + sb4.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + s[i_s2e:]


def patch_m4_sym_ld4(m4_ir: str) -> str:
    """Pre-expand `S1, S1d, S2, S2d, Cm0, Cm1, Cmd0, Cmd1` into 16B-aligned SMEM[272..399] during `rb0_st`."""
    s = m4_ir
    i_rb0 = s.index("rb0_st:\n")
    i_pds0 = s.index("  br label %pd_s0\n", i_rb0)
    cch = re.search(r"add nuw nsw i32 5640, (%\S+)", s[i_rb0:i_pds0]).group(1)

    sub = MtgpuIR("m4sym_exp")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("m4sym_exp", [], maxntidx=768)
    sub._id = 920000
    u = sub.isub(cch, "8")
    sub.emit(f"  br i1 {sub.icmp('ult', u, '40')}, label %rb0_sym, label %pd_s0\nrb0_sym:")
    is_s1 = sub.icmp("ult", u, "10")
    is_lt20 = sub.icmp("ult", u, "20")
    u10 = sub.isub(u, "10")
    u20 = sub.isub(u, "20")
    k_v = sub.sel(is_s1, u, sub.sel(is_lt20, u10, sub.ilshr(u20, "1"), "i32"), "i32")
    sh = sub.ishl(k_v, "1")
    r_v = sub.iand(sub.ilshr(_R_BITS, sh), "3")
    c_v = sub.iand(sub.ilshr(_C_BITS, sh), "3")
    is_d = sub.icmp("eq", r_v, c_v)
    sc_s = sub.sel(is_d, f32_lit(2.0), f32_lit(S2))
    sc_c = sub.sel(is_d, f32_lit(2.0 * INV_NEG_S5), f32_lit(INV_NEG_S5_S2))
    sc = sub.sel(is_lt20, sc_s, sc_c)
    sva = sub.fmul("%ps_va", sc)
    svb = sub.fmul("%ps_vb", sc)
    cm_b = sub.sel(sub.icmp("eq", sub.iand(u20, "1"), "0"), "336", "352", "i32")
    base_a = sub.sel(is_s1, "272", sub.sel(is_lt20, "304", cm_b, "i32"), "i32")
    base_b = sub.iadd(base_a, sub.sel(is_lt20, "16", "32", "i32"))
    o_rc = sub.ior(sub.ishl(r_v, "2"), c_v)
    o_cr = sub.ior(sub.ishl(c_v, "2"), r_v)
    sub.st_s(sub.iadd(base_a, o_rc), sva)
    sub.st_s(sub.iadd(base_a, o_cr), sva)
    sub.st_s(sub.iadd(base_b, o_rc), svb)
    sub.st_s(sub.iadd(base_b, o_cr), svb)
    sub.emit("  br label %pd_s0")
    sub.end_kernel()
    exp_snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    s = s[:i_pds0] + exp_snip + s[i_pds0 + len("  br label %pd_s0\n"):]

    i_w1 = s.index("pd1_w1:\n")
    i_g1 = s.index("pd1_g1:\n", i_w1)
    i_g1e = s.index("  br label %pd1_s\n", i_g1) + len("  br label %pd1_s\n")
    t1 = re.search(r"  (%\S+) = sub i32 %\S+, 32", s[i_w1:i_g1]).group(1)
    sb1 = MtgpuIR("m4g1")
    sb1.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sb1.begin_kernel("m4g1", [], maxntidx=768)
    sb1._id = 921000
    sb1.emit("pd1_g1:")
    mg1 = sb1.ilshr(t1, "2")
    cg1 = sb1.iand(t1, "3")
    m4g = sb1.ishl(mg1, "2")
    c4g = sb1.ishl(cg1, "2")
    a1_m = _ld_s4_f(sb1, sb1.iadd("5792", m4g))
    a1d_m = _ld_s4_f(sb1, sb1.iadd("5872", m4g))
    S1_r = _ld_s4_f(sb1, sb1.iadd("272", c4g))
    S1d_r = _ld_s4_f(sb1, sb1.iadd("288", c4g))
    sb1.st_s(sb1.iadd("192", t1), sb1.fadd(sb1.dot4(a1_m, S1_r), sb1.dot4(a1d_m, S1d_r)))
    sb1.st_s(sb1.iadd("204", t1), sb1.dot4(a1_m, S1d_r))
    sb1.emit("  br label %pd1_s")
    sb1.end_kernel()
    s = s[:i_g1] + sb1.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + s[i_g1e:]

    tid = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", s).group(1)
    i_w2 = s.index("pd1_w2:\n")
    i_w2st = s.index("pd1_w2st:\n", i_w2)
    i_w2e = s.index("  br label %pd1_s\n", i_w2st) + len("  br label %pd1_s\n")
    sb2 = MtgpuIR("m4w2")
    sb2.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sb2.begin_kernel("m4w2", [], maxntidx=768)
    sb2._id = 922000
    sb2.emit("pd1_w2:")
    t2 = sb2.isub(tid, "64")
    t2_ok = sb2.icmp("ult", t2, "24")
    t2s = sb2.sel(t2_ok, t2, "0", "i32")
    pi_d = sb2.ilshr(sb2.imul(t2s, "11"), "5")
    m_d = sb2.isub(t2s, sb2.imul(pi_d, "3"))
    bi_d = sb2.ilshr(pi_d, "2")
    ci_d = sb2.iand(pi_d, "3")
    is_b0_2 = sb2.icmp("eq", bi_d, "0")
    pi4 = sb2.ishl(pi_d, "2")
    Cm_r = _ld_s4_f(sb2, sb2.iadd("336", pi4))
    Cmd_r = _ld_s4_f(sb2, sb2.iadd("368", pi4))
    dqc = sb2.fmul(f32_lit(2.0), sb2.ld_s(sb2.iadd("52", pi_d)))
    dqdc = sb2.fmul(f32_lit(2.0), sb2.ld_s(sb2.iadd("148", pi_d)))
    qm = sb2.ld_s(sb2.iadd("5848", t2s))
    qdm = sb2.ld_s(sb2.iadd("5930", t2s))
    m4p = sb2.ishl(m_d, "2")
    a1_r = _ld_s4_f(sb2, sb2.iadd("5792", m4p))
    a1d_r = _ld_s4_f(sb2, sb2.iadd("5872", m4p))
    cm_v = sb2.dot4(Cm_r, a1_r)
    cdm_v = sb2.dot4(Cmd_r, a1_r)
    cmd_v = sb2.dot4(Cmd_r, a1d_r)
    tv_my = sb2.fma(dqdc, qdm, sb2.fma(dqc, qm, sb2.fadd(cm_v, cmd_v)))
    tdv_my = sb2.fma(dqdc, qm, cdm_v)
    p3_lane = sb2.imul(pi_d, "3")
    tx_v = sb2.shfl_idx_f32(tv_my, p3_lane)
    ty_v = sb2.shfl_idx_f32(tv_my, sb2.iadd(p3_lane, "1"))
    tz_v = sb2.shfl_idx_f32(tv_my, sb2.iadd(p3_lane, "2"))
    tdx_v = sb2.shfl_idx_f32(tdv_my, p3_lane)
    tdy_v = sb2.shfl_idx_f32(tdv_my, sb2.iadd(p3_lane, "1"))
    tdz_v = sb2.shfl_idx_f32(tdv_my, sb2.iadd(p3_lane, "2"))
    sb2.emit(f"  br i1 {t2_ok}, label %pd1_w2st, label %pd1_s\npd1_w2st:")
    qb2 = sb2.sel(is_b0_2, "5836", "5842", "i32")
    qdb2 = sb2.sel(is_b0_2, "5918", "5924", "i32")
    is_m0 = sb2.icmp("eq", m_d, "0")
    is_m1 = sb2.icmp("eq", m_d, "1")
    o0 = sb2.sel(is_m0, "0", sb2.sel(is_m1, "3", "5", "i32"), "i32")
    o1 = sb2.sel(is_m0, "3", sb2.sel(is_m1, "1", "4", "i32"), "i32")
    o2 = sb2.sel(is_m0, "5", sb2.sel(is_m1, "4", "2", "i32"), "i32")
    qr0 = sb2.ld_s(sb2.iadd(qb2, o0))
    qr1 = sb2.ld_s(sb2.iadd(qb2, o1))
    qr2 = sb2.ld_s(sb2.iadd(qb2, o2))
    qdr0 = sb2.ld_s(sb2.iadd(qdb2, o0))
    qdr1 = sb2.ld_s(sb2.iadd(qdb2, o1))
    qdr2 = sb2.ld_s(sb2.iadd(qdb2, o2))
    mc_o = sb2.iadd(sb2.ishl(m_d, "2"), ci_d)
    sb2.st_s(sb2.iadd(sb2.sel(is_b0_2, "216", "240", "i32"), mc_o), sb2.fadd(sb2.dot3(qr0, qr1, qr2, tx_v, ty_v, tz_v), sb2.dot3(qdr0, qdr1, qdr2, tdx_v, tdy_v, tdz_v)))
    sb2.st_s(sb2.iadd(sb2.sel(is_b0_2, "228", "252", "i32"), mc_o), sb2.dot3(qr0, qr1, qr2, tdx_v, tdy_v, tdz_v))
    sb2.emit("  br label %pd1_s")
    sb2.end_kernel()
    s = s[:i_w2] + sb2.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + s[i_w2e:]

    i_w3 = s.index("pd1_w3:\n")
    i_w45 = s.index("pd1_w45:\n", i_w3)
    sb3 = MtgpuIR("m4w3")
    sb3.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sb3.begin_kernel("m4w3", [], maxntidx=768)
    sb3._id = 923000
    zero = f32_lit(0.0)
    sb3.emit("pd1_w3:")
    t3 = sb3.isub(tid, "96")
    t3s = sb3.iand(t3, "15")
    is_du3 = sb3.icmp("uge", t3s, "8")
    pi3_q = sb3.iand(t3s, "7")
    c3_q = sb3.iand(t3s, "3")
    pi3_4 = sb3.ishl(pi3_q, "2")
    Cm3 = _ld_s4_f(sb3, sb3.iadd("336", pi3_4))
    Cmd3 = _ld_s4_f(sb3, sb3.iadd("368", pi3_4))
    dqc3 = sb3.fmul(f32_lit(2.0), sb3.ld_s(sb3.iadd("52", pi3_q)))
    dqdc3 = sb3.fmul(f32_lit(2.0), sb3.ld_s(sb3.iadd("148", pi3_q)))
    p3_q = sb3.imul(pi3_q, "3")
    uvs, wvs = [], []
    for m in range(3):
        a1_m3 = _ld_s4_f(sb3, str(5792 + m * 4))
        a1d_m3 = _ld_s4_f(sb3, str(5872 + m * 4))
        qm3 = sb3.ld_s(sb3.iadd("5848", p3_q if m == 0 else sb3.iadd(p3_q, str(m))))
        qdm3 = sb3.ld_s(sb3.iadd("5930", p3_q if m == 0 else sb3.iadd(p3_q, str(m))))
        cm3 = sb3.dot4(Cm3, a1_m3)
        cdm3 = sb3.dot4(Cmd3, a1_m3)
        cmd3 = sb3.dot4(Cmd3, a1d_m3)
        wm3 = sb3.fmul(dqdc3, qm3)
        u_pri = sb3.fma(dqdc3, qdm3, sb3.fma(dqc3, qm3, sb3.fma(f32_lit(0.5), cm3, cmd3)))
        u_du = sb3.fma(f32_lit(0.5), cdm3, wm3)
        uvs.append(sb3.sel(is_du3, u_du, u_pri))
        wvs.append(sb3.sel(is_du3, zero, wm3))
    ax3 = sb3.ld_s(sb3.iadd("5792", c3_q))
    ay3 = sb3.ld_s(sb3.iadd("5796", c3_q))
    az3 = sb3.ld_s(sb3.iadd("5800", c3_q))
    adx3 = sb3.ld_s(sb3.iadd("5872", c3_q))
    ady3 = sb3.ld_s(sb3.iadd("5876", c3_q))
    adz3 = sb3.ld_s(sb3.iadd("5880", c3_q))
    s00 = sb3.fma(wvs[0], adx3, sb3.fmul(uvs[0], ax3))
    s11 = sb3.fma(wvs[1], ady3, sb3.fmul(uvs[1], ay3))
    s22 = sb3.fma(wvs[2], adz3, sb3.fmul(uvs[2], az3))
    s01 = sb3.fma(wvs[0], ady3, sb3.fma(wvs[1], adx3, sb3.fma(uvs[0], ay3, sb3.fmul(uvs[1], ax3))))
    s12 = sb3.fma(wvs[1], adz3, sb3.fma(wvs[2], ady3, sb3.fma(uvs[1], az3, sb3.fmul(uvs[2], ay3))))
    s02 = sb3.fma(wvs[0], adz3, sb3.fma(wvs[2], adx3, sb3.fma(uvs[0], az3, sb3.fmul(uvs[2], ax3))))
    S00 = sb3.shfl_sum4(s00)
    S11 = sb3.shfl_sum4(s11)
    S22 = sb3.shfl_sum4(s22)
    S01 = sb3.shfl_sum4(s01)
    S12 = sb3.shfl_sum4(s12)
    S02 = sb3.shfl_sum4(s02)
    t3_ok = sb3.icmp("ult", t3, "20")
    t3_c = sb3.sel(t3_ok, t3, "0", "i32")
    k4 = sb3.ilshr(sb3.imul(t3_c, "13"), "6")
    mi = sb3.isub(t3_c, sb3.imul(k4, "5"))
    src_lane = sb3.ishl(k4, "2")
    q00 = sb3.shfl_idx_f32(S00, src_lane)
    q11 = sb3.shfl_idx_f32(S11, src_lane)
    q22 = sb3.shfl_idx_f32(S22, src_lane)
    q01 = sb3.shfl_idx_f32(S01, src_lane)
    q12 = sb3.shfl_idx_f32(S12, src_lane)
    q02 = sb3.shfl_idx_f32(S02, src_lane)
    sb3.emit(f"  br i1 {t3_ok}, label %w3p20_go, label %pd1_s\nw3p20_go:")
    p0, p1, p2, p3, p4 = _q_to_p(sb3, q00, q11, q22, q01, q12, q02)
    vp_m = sb3.sel(
        sb3.icmp("eq", mi, "0"),
        p0,
        sb3.sel(sb3.icmp("eq", mi, "1"), p1, sb3.sel(sb3.icmp("eq", mi, "2"), p2, sb3.sel(sb3.icmp("eq", mi, "3"), p3, p4))),
    )
    sb3.st_s(sb3.iadd("500", t3_c), vp_m)
    sb3.emit("  br label %pd1_s")
    sb3.end_kernel()
    s = s[:i_w3] + sb3.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + s[i_w45:]

    i_w5 = s.index("pd1_w5:\n")
    i_s2d = s.index("pd1_s2d:\n", i_w5)
    i_s2de = s.index("  br label %pd1_s\n", i_s2d) + len("  br label %pd1_s\n")
    t5 = re.search(r"  (%\S+) = sub i32 %\S+, 160", s[i_w5:i_s2d]).group(1)
    sb5 = MtgpuIR("m4s2d")
    sb5.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sb5.begin_kernel("m4s2d", [], maxntidx=768)
    sb5._id = 925000
    sb5.emit("pd1_s2d:")
    mi5 = sb5.ilshr(t5, "2")
    ci5 = sb5.iand(t5, "3")
    m4_5 = sb5.ishl(mi5, "2")
    c4_5 = sb5.ishl(ci5, "2")
    a2_5 = _ld_s4_f(sb5, sb5.iadd("5816", m4_5))
    a2d_5 = [sb5.ld_s(sb5.iadd(str(5898 + j), m4_5)) for j in range(4)]
    S2_5 = _ld_s4_f(sb5, sb5.iadd("304", c4_5))
    S2d_5 = _ld_s4_f(sb5, sb5.iadd("320", c4_5))
    sb5.st_s(sb5.iadd("420", t5), sb5.fadd(sb5.dot4(a2_5, S2_5), sb5.dot4(a2d_5, S2d_5)))
    sb5.st_s(sb5.iadd("440", t5), sb5.dot4(a2_5, S2d_5))
    sb5.emit("  br label %pd1_s")
    sb5.end_kernel()
    return s[:i_s2d] + sb5.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + s[i_s2de:]


def patch_m2_pa_2grp(m2_ir: str) -> str:
    """Replace `m2` 4x128t `pa_mom` (`tid < 512`) with 2x128t (`tid < 256`, -50% `ephi/chi` loads, -0.8 KB)."""
    s = m2_ir
    tid = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", s).group(1)
    atom = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)", s).group(1)
    a64 = re.search(rf"  (%\S+) = sext i32 {re.escape(atom)} to i64", s).group(1)
    E64 = re.search(r"  (%\S+) = sext i32 %E to i64", s).group(1)
    i_mom = s.index("pa_mom:\n")
    i_con = s.index("pa_const:\n", i_mom)
    sub = MtgpuIR("m2pa2")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("m2pa2", [], maxntidx=768)
    sub._id = 970000
    zero = f32_lit(0.0)
    sub.emit("pa_mom:")
    sub.emit(f"  br i1 {sub.icmp('ult', tid, '256')}, label %pa2_go, label %pa_s0\npa2_go:")
    eb = sub.ld_g("%row_ptr", a64, "i32", 4)
    ee = sub.ld_g("%row_ptr", sub.iadd(a64, "1", "i64"), "i32", 4)
    sub.emit(f"  br i1 {sub.icmp('ult', tid, '128')}, label %pa_g01, label %pa_g23")

    sub.emit("pa_g01:")
    es0 = sub.iadd(eb, tid)
    sub.emit("  br label %p01_lp\np01_lp:")
    e0 = sub.tmp("e0")
    e0n = sub.tmp("e0n")
    a0p = [sub.tmp(f"a0p{c}") for c in range(20)]
    a0n = [sub.tmp(f"a0n{c}") for c in range(20)]
    sub.emit(f"  {e0} = phi i32 [ {es0}, %pa_g01 ], [ {e0n}, %p01_b ]")
    for c in range(20):
        sub.emit(f"  {a0p[c]} = phi float [ {zero}, %pa_g01 ], [ {a0n[c]}, %p01_b ]")
    sub.emit(f"  br i1 {sub.icmp('slt', e0, ee)}, label %p01_b, label %p01_st\np01_b:")
    e0_64 = sub.sext64(e0)
    ep0 = sub.ishl(e0_64, "4", "i64")
    ph0 = list(sub.ld_g4("%ephi", ep0)) + list(sub.ld_g4("%ephi", sub.iadd(ep0, "4", "i64")))
    ch0 = sub.ld_g("%chi", e0_64)
    u0 = (
        sub.ld_g("%u", e0_64),
        sub.ld_g("%u", sub.iadd(E64, e0_64, "i64")),
        sub.ld_g("%u", sub.iadd(sub.imul("2", E64, "i64"), e0_64, "i64")),
    )
    for c in range(8):
        sub.emit(f"  {a0n[c]} = fadd float {a0p[c]}, {ph0[c]}")
    for o in range(4):
        pc = sub.fmul(ph0[o], ch0)
        for m in range(3):
            sub.emit(f"  {a0n[8 + m * 4 + o]} = call float @llvm.fma.f32(float {u0[m]}, float {pc}, float {a0p[8 + m * 4 + o]})")
    sub.emit(f"  {e0n} = add nuw nsw i32 {e0}, 128\n  br label %p01_lp\np01_st:")
    sb0 = sub.iadd("192", tid)
    for c in range(20):
        sub.st_s(sb0 if c == 0 else sub.iadd(sb0, str(c * 128)), a0p[c])
    sub.emit("  br label %pa_s0")

    sub.emit("pa_g23:")
    ln1 = sub.isub(tid, "128")
    es1 = sub.iadd(eb, ln1)
    sub.emit("  br label %p23_lp\np23_lp:")
    e1 = sub.tmp("e1")
    e1n = sub.tmp("e1n")
    a1p = [sub.tmp(f"a1p{c}") for c in range(20)]
    a1n = [sub.tmp(f"a1n{c}") for c in range(20)]
    sub.emit(f"  {e1} = phi i32 [ {es1}, %pa_g23 ], [ {e1n}, %p23_b ]")
    for c in range(20):
        sub.emit(f"  {a1p[c]} = phi float [ {zero}, %pa_g23 ], [ {a1n[c]}, %p23_b ]")
    sub.emit(f"  br i1 {sub.icmp('slt', e1, ee)}, label %p23_b, label %p23_st\np23_b:")
    e1_64 = sub.sext64(e1)
    ch1 = sub.ld_g("%chi", e1_64)
    ph1 = sub.ld_g4("%ephi", sub.ishl(e1_64, "4", "i64"))
    pc1 = [sub.fmul(ph1[o], ch1) for o in range(4)]
    for m in range(5):
        b2v = sub.ld_g("%b2", e1_64 if m == 0 else sub.iadd(sub.imul(str(m), E64, "i64"), e1_64, "i64"))
        for o in range(4):
            sub.emit(f"  {a1n[m * 4 + o]} = call float @llvm.fma.f32(float {b2v}, float {pc1[o]}, float {a1p[m * 4 + o]})")
    sub.emit(f"  {e1n} = add nuw nsw i32 {e1}, 128\n  br label %p23_lp\np23_st:")
    sb1 = sub.iadd("2752", ln1)
    for c in range(20):
        sub.st_s(sb1 if c == 0 else sub.iadd(sb1, str(c * 128)), a1p[c])
    sub.emit("  br label %pa_s0")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return s[:i_mom] + snip + s[i_con:]


def _patch_k6_5cta_zero_atomic(k6_ir: str) -> str:
    """Convert `tr_k6_tc_h16_5cta_v13` from atomic `%rad_acc` to zero-atomic plain stores into `%grad[tile*1056]`."""
    s = k6_ir
    bid_v = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)", s).group(1)
    s, n_st = re.subn(
        r"  (%\S+) = mul i64 %\S+, 1232\n",
        f"  %za_b64 = zext i32 {bid_v} to i64\n  \\1 = mul nuw nsw i64 %za_b64, {_ZA_STRIDE}\n",
        s, count=1,
    )
    assert n_st == 1
    s, n_pfc = re.subn(r"  br i1 %\S+, label %pf_st, label %done\n", "  br label %pf_st\n", s, count=1)
    assert n_pfc == 1
    s, n_sh = re.subn(r"select i1 (%\S+), i32 128, i32 0", r"select i1 \1, i32 32, i32 0", s, count=1)
    assert n_sh == 1
    s = s.replace("ptr addrspace(1) %rad_acc", "ptr addrspace(1) %grad")
    s, n_at = re.subn(
        r"  %\S+ = atomicrmw fadd ptr addrspace\(1\) (%\S+), float (%\S+) monotonic, align 4",
        r"  store float \2, ptr addrspace(1) \1, align 4",
        s,
    )
    assert n_at >= 10
    return s


# ==============================================================================
# Part 3: Production Stage-1 `v16` Kernel Emitters
# ==============================================================================

def emit_tr_k2a_tc_h16_h4_v16(fn_name: str = "tr_k2a_tc_h16_h4") -> Tuple[str, int, int]:
    """Paired `<4 x half>` TC `k2a` (`27r, 0B, 2.7 KB`, `FL_K2A`) with `narrow_indices_v2`."""
    ir_s, bx, sm = emit_tr_k2a_tc_h16_h4_v15(fn_name)
    return narrow_indices_v2(ir_s), bx, sm


def emit_tr_k6_tc_h16_5cta_h4_v16(fn_name: str = "tr_k6_tc_h16_5cta_h4") -> Tuple[str, int, int]:
    """Paired 5-CTA/SM `<4 x half>` TC `k6` (`57r, 0B, 8.5 KB`, `FL_HS`) with `drop_un2d` + `narrow_indices_v2`."""
    ir_s, bx, sm = emit_tr_k6_tc_h16_5cta_h4_v15(fn_name)
    return narrow_indices_v2(patch_drop_un2d(ir_s, min_hits=1)), bx, sm


def emit_tr_k57_v16_k3_split56(fn_name: str, n_ro_str: int = 16) -> Tuple[str, int, int]:
    """`A01` `K=3` split-56 `k57` (`119r, 0B, FL_SB`) with `narrow_indices_v2`."""
    ir_s, bx, sm = emit_tr_k57_v14_k3_split56(fn_name, n_ro_str=n_ro_str)
    return narrow_indices_v2(ir_s), bx, sm


def emit_tr_m2_k4_m4_v16(
    fn_name: str,
    with_k2a: bool = False,
    n_ro_str: int = 16,
    use_m2_pa2: bool = True,
    use_minsize: bool = True,
) -> Tuple[str, int, int]:
    """`occ=2` (`<= 79r`, 0B spill, `27,136 B` SMEM, 56 args) fused `[k2a ->] m2 -> reloc -> k4 -> m4`
    with `sym_ld4 + no_b222_T + pb2_lut + drop_un2d + narrow_v2` (and `m2_pa2 + minsize` for standalone `m2_k4_m4`)."""
    m2_ir, _, _ = emit_tr_m2_v12("t_m2")
    m2_ir = _patch_m2_v12_smem_stash(m2_ir)
    if use_m2_pa2:
        m2_ir = patch_m2_pa_2grp(m2_ir)
    m2_ir = patch_pb2_tri_lut(patch_m2_no_b222_T(patch_m2_sym_ld4(m2_ir)), min_hits=1)

    k4_ir, _, _ = emit_tr_k4_atom_force_v("t_k4", 384, with_scalars=False)
    k4_ir = re.sub(r"%pf\b", "%pf_w", re.sub(r"%v_out\b", "%v", k4_ir))

    m4_ir, _, _ = emit_tr_m4_v12("t_m4", n_ro_str)
    m4_ir = _patch_m4_v12_skip_preloads(m4_ir)
    m4_ir = patch_drop_un2d(patch_pb2_tri_lut(patch_m4_no_b222_T(patch_m4_sym_ld4(m4_ir)), min_hits=1), min_hits=1)

    d_m2, b_m2 = _extract_body_and_decls(m2_ir, "t_m2", "pm2", "%bid")
    d_k4, b_k4 = _extract_body_and_decls(k4_ir, "t_k4", "pk4", "%bid")
    d_m4, b_m4 = _extract_body_and_decls(m4_ir, "t_m4", "pm4", "%bid")
    decls = d_m2 | d_k4 | d_m4
    b_k2a_g = []
    if with_k2a:
        k2a_ir, _, _ = emit_tr_k2a_warp32_12p_v11("t_k2a")
        d_k2a, b_k2a = _extract_body_and_decls(k2a_ir, "t_k2a", "p2a", "%bid")
        decls |= d_k2a
        b_k2a_g = _bind_sub(b_k2a, "p2a", "%tid_2a", {}, {}, guard_nt=384, full_nt=768)

    b_m2_g = _bind_sub(b_m2, "pm2", "%tid_m2", {}, {}, guard_nt=768, full_nt=768)
    b_k4_g = _bind_sub(b_k4, "pk4", "%tid_k4", {}, {}, guard_nt=384, full_nt=768)
    b_m4_g = _bind_sub(b_m4, "pm4", "%tid_m4", {}, {}, guard_nt=768, full_nt=768)

    all_decls = sorted((decls - {"declare void @llvm.musa.membar.gl() #2"}) | {
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })
    args = [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %wT", "ptr addrspace(1) readonly %pf",
        "ptr addrspace(1) readonly %he_e0", "ptr addrspace(1) readonly %he_e1",
        "ptr addrspace(1) readonly %he_p0", "ptr addrspace(1) readonly %he_p1",
        "ptr addrspace(1) readonly %he_r", "ptr addrspace(1) readonly %he_chi", "ptr addrspace(1) readonly %he_dchi",
        "ptr addrspace(1) %ephi", "ptr addrspace(1) writeonly %hec", "ptr addrspace(1) writeonly %hec_h",
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %src",
        "ptr addrspace(1) readonly %rev_e", "ptr addrspace(1) readonly %inv_r",
        "ptr addrspace(1) readonly %u", "ptr addrspace(1) readonly %chi",
        "ptr addrspace(1) readonly %dchi_dr", "ptr addrspace(1) readonly %b2",
        "ptr addrspace(1) readonly %ltype",
        "ptr addrspace(1) readonly %div0", "ptr addrspace(1) readonly %divp",
        "ptr addrspace(1) readonly %inv0", "ptr addrspace(1) readonly %invp",
        "ptr addrspace(1) readonly %mean", "ptr addrspace(1) readonly %inv_std",
        "ptr addrspace(1) readonly %f_true", "ptr addrspace(1) readonly %e_tgts",
        "ptr addrspace(1) %moments", "ptr addrspace(1) %desc", "ptr addrspace(1) %fc",
        "ptr addrspace(1) %y_atom", "ptr addrspace(1) %dm", "ptr addrspace(1) %ro_cache",
        "ptr addrspace(1) %dfc", "ptr addrspace(1) %v",
        "ptr addrspace(1) %sc_acc", "ptr addrspace(1) %sc_cnt", "ptr addrspace(1) %scalars",
        "ptr addrspace(1) writeonly %desc_dot", "ptr addrspace(1) writeonly %bm",
        "ptr addrspace(1) writeonly %bmd", "ptr addrspace(1) %ro_acc",
        "ptr addrspace(1) %bar_cnt", "ptr addrspace(1) %bar_gen",
        "float %pe", "float %pf_w", "i32 %B", "i32 %N_frame", "i32 %N", "i32 %E",
        "i32 %E_half", "i32 %nb_k2a", "i32 %gen_want",
    ]
    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(args)}) local_unnamed_addr #0 {{",
        "entry:",
        "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %tid_raw = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        "  %zop_p = getelementptr i32, ptr addrspace(3) @global_smem, i32 6768",
        "  %is_t0z = icmp eq i32 %tid_raw, 0",
        "  br i1 %is_t0z, label %init_z, label %init_s",
        "init_z:", "  store i32 0, ptr addrspace(3) %zop_p, align 4", "  br label %init_s",
        "init_s:", "  tail call void @llvm.musa.syncthreads.lm()",
        *[f"  %bc{s} = getelementptr i32, ptr addrspace(1) %bar_cnt, i64 {s}" for s in range(3)],
        *[f"  %bg{s} = getelementptr i32, ptr addrspace(1) %bar_gen, i64 {s}" for s in range(3)],
        "  %nm1 = add nsw i32 %N, -1",
    ]
    if with_k2a:
        lines += [
            "  %do2a = icmp slt i32 %bid, %nb_k2a",
            "  br i1 %do2a, label %s2a_go, label %s2a_wait",
            "s2a_go:",
            "  %z2a = load volatile i32, ptr addrspace(3) %zop_p, align 4",
            "  %tid_2a = or i32 %tid_raw, %z2a",
            "  br label %p2a_entry", *b_k2a_g,
            "  %k2m1 = add nsw i32 %nb_k2a, -1",
            *_bar_sig("s2a", "%tid_raw", "%bc0", "%bg0", "%k2m1", "%gen_want", "s2a_wait"),
            "s2a_wait:",
            "  %do_atom = icmp slt i32 %bid, %N",
            "  br i1 %do_atom, label %s2a_wgo, label %done",
            "s2a_wgo:",
            *_bar_wait("w0", "%tid_raw", "%bg0", "%gen_want"),
        ]
    else:
        lines += [
            "  %do_atom = icmp slt i32 %bid, %N",
            "  br i1 %do_atom, label %m2_go, label %done",
            "m2_go:",
        ]
    lines += [
        "  %zm2 = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_m2 = or i32 %tid_raw, %zm2",
        "  br label %pm2_entry", *b_m2_g,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %b1_t0 = icmp eq i32 %tid_raw, 0",
        "  br i1 %b1_t0, label %b1_sig, label %b1_rel",
        "b1_sig:",
        "  %b1_o = atomicrmw add ptr addrspace(1) %bc1, i32 1 monotonic, align 4",
        "  %b1_l = icmp eq i32 %b1_o, %nm1",
        "  br i1 %b1_l, label %b1_p, label %b1_rel",
        "b1_p:",
        "  %b1_z = atomicrmw xchg ptr addrspace(1) %bc1, i32 0 monotonic, align 4",
        "  %b1_g = atomicrmw xchg ptr addrspace(1) %bg1, i32 %gen_want monotonic, align 4",
        "  br label %b1_rel",
        "b1_rel:",
        "  %zrl = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_rl = or i32 %tid_raw, %zrl",
        *_emit_reloc_lines("%tid_rl", "rl", need_768_guard=False),
        *_bar_wait("b1w", "%tid_raw", "%bg1", "%gen_want"),
        "  %zk4 = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_k4 = or i32 %tid_raw, %zk4",
        "  br label %pk4_entry", *b_k4_g,
        *_bar_full("b2", "%tid_raw", "%bc2", "%bg2", "%nm1", "%gen_want"),
        "  %zm4 = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_m4 = or i32 %tid_raw, %zm4",
        "  br label %pm4_entry", *b_m4_g,
        "  br label %done",
        "done:", "  ret void", "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 768}}', "",
    ]
    out = narrow_indices_v2("\n".join(lines) + "\n")
    if use_minsize and not with_k2a:
        out = _add_minsize(out)
    return out, 768, 27136


def emit_tr_k2a12_m2_k4_m4_s1_pf0_v16(fn_name: str = "tr_k2a12_m2_k4_m4_s1_pf0") -> Tuple[str, int, int]:
    """`K==2` `G06 N=64` fused front (`68r <= 79r, 0B, occ=2, 47.6 KB, FL_NO, 56 args`):
    `bid == nb_k2a` computes fresh `pf1+pf2` at `t=0` (`%bg3 = %bar_gen[3]`, caller launches `gx = max(N, nb_k2a+1) <= 112`),
    while `bid < nb_k2a` overlaps `k2a` (`lt_rz` stripped since `k7` zeros all 8 `rad_acc` stripes), plus
    `sym_ld4 + no_b222_T + pb2_lut + drop_un2d + narrow_v2`."""
    pfz_ir = _emit_pfk2_1sm("t_pfz", 768)
    k2a_ir, _, _ = _emit_k2a_waitpf_t0("t_k2a")
    k2a_ir = k2a_ir.replace("ptr addrspace(1) %rad_acc, ", "", 1)
    i_rzc = k2a_ir.index("lt_rz_c:\n")
    i_lts = k2a_ir.index("lt_s:\n", i_rzc)
    k2a_ir = k2a_ir[:i_rzc] + "lt_rz_c:\n  br label %lt_s\n" + k2a_ir[i_lts:]

    m2_ir, _, _ = emit_tr_m2_v12("t_m2")
    m2_ir = patch_pb2_tri_lut(patch_m2_no_b222_T(patch_m2_sym_ld4(_patch_m2_v12_smem_stash(m2_ir))), min_hits=1)
    k4_ir, _, _ = emit_tr_k4_atom_force_v("t_k4", 384, with_scalars=False)
    k4_ir = re.sub(r"%pf\b", "%pf_w", re.sub(r"%v_out\b", "%v", k4_ir))
    m4_ir, _, _ = emit_tr_m4_v12("t_m4", 1)
    m4_ir = patch_drop_un2d(patch_pb2_tri_lut(patch_m4_no_b222_T(patch_m4_sym_ld4(_patch_m4_v12_skip_preloads(m4_ir))), min_hits=1), min_hits=1)

    d_pfz, b_pfz = _extract_body_and_decls(pfz_ir, "t_pfz", "ppfz", "%bid")
    d_k2a, b_k2a = _extract_body_and_decls(k2a_ir, "t_k2a", "p2a",  "%bid")
    d_m2,  b_m2  = _extract_body_and_decls(m2_ir,  "t_m2",  "pm2",  "%bid")
    d_k4,  b_k4  = _extract_body_and_decls(k4_ir,  "t_k4",  "pk4",  "%bid")
    d_m4,  b_m4  = _extract_body_and_decls(m4_ir,  "t_m4",  "pm4",  "%bid")

    b_pfz_g = _bind_sub(b_pfz, "ppfz", "%tid_pf", {"%bg_pf": "%bg3"}, {"%gen_val": "%gen_want"}, guard_nt=768, full_nt=768)
    b_k2a_g = _bind_sub(b_k2a, "p2a",  "%tid_2a", {"%bg_pf": "%bg3"}, {"%gen_val": "%gen_want"}, guard_nt=384, full_nt=768)
    b_m2_g  = _bind_sub(b_m2,  "pm2",  "%tid_m2", {}, {}, guard_nt=768, full_nt=768)
    b_k4_g  = _bind_sub(b_k4,  "pk4",  "%tid_k4", {}, {}, guard_nt=384, full_nt=768)
    b_m4_g  = _bind_sub(b_m4,  "pm4",  "%tid_m4", {}, {}, guard_nt=768, full_nt=768)

    all_decls = sorted(((d_pfz | d_k2a | d_m2 | d_k4 | d_m4) - {"declare void @llvm.musa.membar.gl() #2"}) | {
        "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
        "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
        "declare void @llvm.musa.syncthreads.lm() #2",
    })
    args = [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %wT", "ptr addrspace(1) %pf",
        "ptr addrspace(1) readonly %he_e0", "ptr addrspace(1) readonly %he_e1",
        "ptr addrspace(1) readonly %he_p0", "ptr addrspace(1) readonly %he_p1",
        "ptr addrspace(1) readonly %he_r", "ptr addrspace(1) readonly %he_chi", "ptr addrspace(1) readonly %he_dchi",
        "ptr addrspace(1) %ephi", "ptr addrspace(1) writeonly %hec", "ptr addrspace(1) writeonly %hec_h",
        "ptr addrspace(1) readonly %row_ptr", "ptr addrspace(1) readonly %src",
        "ptr addrspace(1) readonly %rev_e", "ptr addrspace(1) readonly %inv_r",
        "ptr addrspace(1) readonly %u", "ptr addrspace(1) readonly %chi",
        "ptr addrspace(1) readonly %dchi_dr", "ptr addrspace(1) readonly %b2",
        "ptr addrspace(1) readonly %ltype",
        "ptr addrspace(1) readonly %div0", "ptr addrspace(1) readonly %divp",
        "ptr addrspace(1) readonly %inv0", "ptr addrspace(1) readonly %invp",
        "ptr addrspace(1) readonly %mean", "ptr addrspace(1) readonly %inv_std",
        "ptr addrspace(1) readonly %f_true", "ptr addrspace(1) readonly %e_tgts",
        "ptr addrspace(1) %moments", "ptr addrspace(1) %desc", "ptr addrspace(1) %fc",
        "ptr addrspace(1) %y_atom", "ptr addrspace(1) %dm", "ptr addrspace(1) %ro_cache",
        "ptr addrspace(1) %dfc", "ptr addrspace(1) %v",
        "ptr addrspace(1) %sc_acc", "ptr addrspace(1) %sc_cnt", "ptr addrspace(1) %scalars",
        "ptr addrspace(1) writeonly %desc_dot", "ptr addrspace(1) writeonly %bm",
        "ptr addrspace(1) writeonly %bmd", "ptr addrspace(1) %ro_acc",
        "ptr addrspace(1) %bar_cnt", "ptr addrspace(1) %bar_gen",
        "float %pe", "float %pf_w", "i32 %B", "i32 %N_frame", "i32 %N", "i32 %E",
        "i32 %E_half", "i32 %nb_k2a", "i32 %gen_want",
    ]
    lines = [
        f'; ModuleID = "{fn_name}"', MTGPU_DATALAYOUT, "",
        "@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256", "",
        *all_decls, "",
        f"define mtgpu_kernel void @{fn_name}({', '.join(args)}) local_unnamed_addr #0 {{",
        "entry:",
        "  %bid = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()",
        "  %tid_raw = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()",
        "  %zop_p = getelementptr i32, ptr addrspace(3) @global_smem, i32 6768",
        "  %is_t0z = icmp eq i32 %tid_raw, 0",
        "  br i1 %is_t0z, label %init_z, label %init_s",
        "init_z:", "  store i32 0, ptr addrspace(3) %zop_p, align 4", "  br label %init_s",
        "init_s:", "  tail call void @llvm.musa.syncthreads.lm()",
        *[f"  %bc{s} = getelementptr i32, ptr addrspace(1) %bar_cnt, i64 {s}" for s in range(4)],
        *[f"  %bg{s} = getelementptr i32, ptr addrspace(1) %bar_gen, i64 {s}" for s in range(4)],
        "  %nm1 = add nsw i32 %N, -1",
        "  %do2a = icmp slt i32 %bid, %nb_k2a",
        "  br i1 %do2a, label %s2a_go, label %pf_chk",
        "pf_chk:",
        "  %is_pf = icmp eq i32 %bid, %nb_k2a",
        "  br i1 %is_pf, label %pf_go, label %s2a_wait",
        "pf_go:",
        "  %zpf = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_pf = or i32 %tid_raw, %zpf",
        "  br label %ppfz_entry", *b_pfz_g,
        "  br label %s2a_wait",
        "s2a_go:",
        "  %z2a = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_2a = or i32 %tid_raw, %z2a",
        "  br label %p2a_entry", *b_k2a_g,
        "  %k2m1 = add nsw i32 %nb_k2a, -1",
        *_bar_sig("s2a", "%tid_raw", "%bc0", "%bg0", "%k2m1", "%gen_want", "s2a_wait"),
        "s2a_wait:",
        "  %do_atom = icmp slt i32 %bid, %N",
        "  br i1 %do_atom, label %s2a_wgo, label %done",
        "s2a_wgo:",
        *_bar_wait("w0", "%tid_raw", "%bg0", "%gen_want"),
        "  %zm2 = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_m2 = or i32 %tid_raw, %zm2",
        "  br label %pm2_entry", *b_m2_g,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %b1_t0 = icmp eq i32 %tid_raw, 0",
        "  br i1 %b1_t0, label %b1_sig, label %b1_rel",
        "b1_sig:",
        "  %b1_o = atomicrmw add ptr addrspace(1) %bc1, i32 1 monotonic, align 4",
        "  %b1_l = icmp eq i32 %b1_o, %nm1",
        "  br i1 %b1_l, label %b1_p, label %b1_rel",
        "b1_p:",
        "  %b1_z = atomicrmw xchg ptr addrspace(1) %bc1, i32 0 monotonic, align 4",
        "  %b1_g = atomicrmw xchg ptr addrspace(1) %bg1, i32 %gen_want monotonic, align 4",
        "  br label %b1_rel",
        "b1_rel:",
        "  %zrl = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_rl = or i32 %tid_raw, %zrl",
        *_emit_reloc_lines("%tid_rl", "rl", need_768_guard=False),
        *_bar_wait("b1w", "%tid_raw", "%bg1", "%gen_want"),
        "  %zk4 = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_k4 = or i32 %tid_raw, %zk4",
        "  br label %pk4_entry", *b_k4_g,
        *_bar_full("b2", "%tid_raw", "%bc2", "%bg2", "%nm1", "%gen_want"),
        "  %zm4 = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %tid_m4 = or i32 %tid_raw, %zm4",
        "  br label %pm4_entry", *b_m4_g,
        "  br label %done",
        "done:", "  ret void", "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 768}}', "",
    ]
    return narrow_indices_v2("\n".join(lines) + "\n"), 768, 27136


def emit_tr_k6tc16_k57_v16(fn_name: str = "tr_k6tc16_k57_v4") -> Tuple[str, int, int]:
    """`G06 N=64` spatial `G=56` tail (`88r, 0B, 22.4 KB`, `FL_HS`, 46 args):
    strips end-of-step `pk7` `pf1+pf2` recompute (caller marks `pf_valid = false`), folds `n_stripes = 8`
    (2x lower `rad_acc` atomic contention; C++ also passes `n_str = 8`), plus `drop_un2d` + `narrow_v2`."""
    ir_s, bx, sm = emit_tr_k6tc16_k57_v14(fn_name)
    anc = "pk7_s3_sync:\n  tail call void @llvm.musa.syncthreads.lm()\n"
    assert anc in ir_s
    i0 = ir_s.index(anc)
    i1 = ir_s.index("pk7_done:\n", i0)
    ir_s = ir_s[:i0] + "pk7_s3_sync:\n  br label %pk7_done\n" + ir_s[i1:]
    sig_end = ir_s.index(") local_unnamed_addr")
    ir_s = ir_s[:sig_end] + re.sub(r"%n_stripes\b", "8", ir_s[sig_end:])
    return narrow_indices_v2(patch_drop_un2d(ir_s, min_hits=1)), bx, sm


def emit_tr_step_g06_n36_v16(fn_name: str = "tr_step_g06_n36_v13") -> Tuple[str, int, int]:
    """`G06 N<=36, Eh<=432` 1-launch/step megakernel (`97r, 0B, 78.4 KB`, `FL_HS`, 68 args):
    - `SM 0..35`: `k2a` (waits `%bg_5`) -> `m2(sym+nob2t)` -> `reloc` -> `k4` -> `m4(sym+nob2t+noun2d)` -> `%bg_3`
      -> ZERO-ATOMIC `k6` (`%grad[tile*1056]`, `nb6 <= 27`, `drop_un2d`) + 1-wave `k5m` tiles `16..25` on `SM 26..35`!
    - `SM 36`: `pf @ t=0` (`%bg_5`) -> wait `%bg_3` -> `k7_lo` (`bh + w0[0..767] + te`, 16-way `shfl_sum16`)
    - `SM 37`: `t=0` preload `theta/m/v[0..487]` -> wait `%bg_4` -> `b1_lo` (`shfl_sum8`)
    - `SM 38`: wait `%bg_3` -> `k5v_0` -> wait `%bg_4` -> `768t` `PF_W1`
    - `SM 39`: wait `%bg_3` -> `k5v_1` -> preload `theta/m/v[488..975, WA1]` -> wait `%bg_4` -> `b1_hi`
    - `SM 40`: wait `%bg_3` -> `k5m` tile `0` -> wait `%bg_4` -> `k7_hi` (`bh + w0[768..1535]`, 16-way `shfl_sum16`)
    - `SM 41..55`: wait `%bg_3` -> `k5m` tiles `1..15`!
    Caller MUST enforce `f.N <= 36 && f.E_half <= 432` and mark `pf_valid = false` after launch."""
    pfz_ir = _emit_pfk2_1sm("t_pfz", 1024)
    k2a_ir, _, _ = _emit_k2a_waitpf_t0("t_k2a")
    k2a_ir, n_rz = re.subn(r"br i1 %\S+, label %lt_rz, label %lt_s", "br label %lt_s", k2a_ir, count=1)
    assert n_rz == 1

    m2_ir, _, _ = emit_tr_m2_v12("t_m2")
    m2_ir = patch_m2_no_b222_T(patch_m2_sym_ld4(_patch_m2_v12_smem_stash(m2_ir)))
    k4_ir, _, _ = emit_tr_k4_atom_force_v("t_k4", 384, with_scalars=False)
    k4_ir = re.sub(r"%pf\b", "%pf_w_k4", re.sub(r"%v_out\b", "%v", k4_ir))
    m4_ir, _, _ = emit_tr_m4_v12("t_m4", 1)
    m4_ir = patch_m4_no_b222_T(patch_m4_sym_ld4(_patch_m4_v12_skip_preloads(m4_ir)))

    k6_ir, k6_bx, _ = emit_tr_k6_tc_h16_5cta_v13("t_k6")
    k6_ir = _patch_k6_5cta_zero_atomic(k6_ir)
    k5m_ir, _, _ = _emit_tr_k5m_dual1024("t_k5m")
    k5v_ir = _emit_tr_k5v_f4("t_k5v")

    k7_lo, k7_hi = _build_k7_2sm_pair()
    k7_hi = k7_hi.replace("label %bh_c, label %w1_c", "label %bh_c, label %bh_sync", 1)
    i_w1 = k7_hi.index("w1_c:\n")
    i_bs = k7_hi.index("bh_sync:\n", i_w1)
    k7_hi = k7_hi[:i_w1] + k7_hi[i_bs:]
    k7_lo = re.sub(
        r"  %\S+ = icmp eq i32 %\S+, 0\n  br i1 %\S+, label %b0_start, label %b1_go\nb1_go:\n.*?b0_start:\n",
        "  br label %b0_start\nb0_start:\n", k7_lo, count=1, flags=re.S,
    )
    k7_lo = _patch_k7_p0pf_za_par16(k7_lo).replace("i32 %gen_want)", "i32 %gen_want, i32 %nb6_k7)", 1)
    k7_hi = _patch_k7_p0pf_za_par16(k7_hi).replace("i32 %gen_want)", "i32 %gen_want, i32 %nb6_k7)", 1)
    b1l_ir = _emit_k7_b1_za_par8_half("t_b1l", False)
    b1h_ir = _emit_k7_b1_za_par8_half("t_b1h", True)
    w1_ir = _emit_sm45_pf_w1_768("t_w1")

    d_pfz, b_pfz = _extract_body_and_decls(pfz_ir, "t_pfz",     "gpfz", "%bid")
    d_k2a, b_k2a = _extract_body_and_decls(k2a_ir, "t_k2a",     "g2a",  "%g2a_tile")
    d_m2,  b_m2  = _extract_body_and_decls(m2_ir,  "t_m2",      "gm2",  "%bid")
    d_k4,  b_k4  = _extract_body_and_decls(k4_ir,  "t_k4",      "gk4",  "%bid")
    d_m4,  b_m4  = _extract_body_and_decls(m4_ir,  "t_m4",      "gm4",  "%bid")
    d_k6,  b_k6  = _extract_body_and_decls(k6_ir,  "t_k6",      "gk6",  "%gk6_tile")
    d_k5m, b_k5m = _extract_body_and_decls(k5m_ir, "t_k5m",     "g5m",  "%g5m_tile")
    d_k5v, b_k5v = _extract_body_and_decls(k5v_ir, "t_k5v",     "g5v",  "%g5v_bid")
    d_k7l, b_k7l = _extract_body_and_decls(k7_lo,  "tr_k7_tmp", "gk7l", "%bid")
    d_k7h, b_k7h = _extract_body_and_decls(k7_hi,  "tr_k7_tmp", "gk7h", "%bid")
    d_b1l, b_b1l = _extract_body_and_decls(b1l_ir, "t_b1l",     "gb1l", "%bid")
    d_b1h, b_b1h = _extract_body_and_decls(b1h_ir, "t_b1h",     "gb1h", "%bid")
    d_w1,  b_w1  = _extract_body_and_decls(w1_ir,  "t_w1",      "gw1",  "%bid")

    all_decls = sorted(
        ((d_pfz | d_k2a | d_m2 | d_k4 | d_m4 | d_k6 | d_k5m | d_k5v | d_k7l | d_k7h | d_b1l | d_b1h | d_w1)
         - {"declare void @llvm.musa.membar.gl() #2"})
        | {
            "declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1",
            "declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1",
            "declare void @llvm.musa.syncthreads.lm() #2",
        }
    )
    k7_v = {
        "%K": "2", "%n_stripes": "1", "%do_adam": "1",
        "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg",
        "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg",
        "%gen_want": "%gen_val", "%nb6_k7": "%nb6_g",
    }
    b1_v = {
        "%nb6_b1": "%nb6_g", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg",
        "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg",
    }
    b_pfz_b = _bind_sub(b_pfz, "gpfz", "%gpfz_tid", {"%bg_pf": "%bg_5"}, {"%gen_val": "%gen_val"}, 1024)
    b_k2a_b = _bind_sub(b_k2a, "g2a",  "%g2a_tid",  {"%bg_pf": "%bg_5"}, {"%gen_val": "%gen_val"}, 384)
    b_m2_b  = _bind_sub(b_m2,  "gm2",  "%gm2_tid",  {}, {}, 768)
    b_k4_b  = _bind_sub(b_k4,  "gk4",  "%gk4_tid",  {}, {"%B": "1", "%N_frame": "%N", "%pe": "%pe_arg", "%pf_w_k4": "%pf_arg"}, 384)
    b_m4_b  = _bind_sub(b_m4,  "gm4",  "%gm4_tid",  {}, {"%N_frame": "%N", "%pe": "%pe_arg"}, 768)
    b_k6_b  = _bind_sub(b_k6,  "gk6",  "%gk6_tid",  {}, {"%P": "4", "%n_stripes": "1"}, k6_bx)
    b_k5m_b = _bind_sub(b_k5m, "g5m",  "%g5m_tid",  {}, {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)
    b_k5v_b = _bind_sub(b_k5v, "g5v",  "%g5v_tid",  {}, {"%N_frame": "%N", "%do_adam": "1", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg", "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024)
    b_k7l_b = _bind_sub(b_k7l, "gk7l", "%gk7l_tid", {"%bar_gen": "%bg_4"}, k7_v, 1024)
    b_k7h_b = _bind_sub(b_k7h, "gk7h", "%gk7h_tid", {"%bar_gen": "%bg_4"}, k7_v, 1024)
    b_b1l_b = _bind_sub(b_b1l, "gb1l", "%gb1l_tid", {}, b1_v, 1024)
    b_b1h_b = _bind_sub(b_b1h, "gb1h", "%gb1h_tid", {}, b1_v, 1024)
    b_w1_b  = _bind_sub(
        b_w1, "gw1", "%gw1_tid", {"%bg_k6": "%bg_4"},
        {"%nb6_w1": "%nb6_g", "%gen_w1": "%gen_val", "%lr": "%lr_arg", "%b1": "%b1_arg", "%b2": "%b2_arg",
         "%inv_bc1": "%ib1_arg", "%inv_bc2": "%ib2_arg", "%eps": "%eps_arg"}, 1024,
    )

    def _b1_preld(tag: str, n_grp: int, base_off: int, with_ro: bool, nxt_lbl: str) -> list[str]:
        out = [
            f"  %{tag}_ok = icmp ult i32 %tid_raw, {n_grp}",
            f"  br i1 %{tag}_ok, label %{tag}_ld, label %{tag}_ro_c" if with_ro else f"  br i1 %{tag}_ok, label %{tag}_ld, label %{nxt_lbl}",
            f"{tag}_ld:",
            f"  %{tag}_o4 = shl nuw nsw i32 %tid_raw, 2",
            f"  %{tag}_g32 = add nuw nsw i32 {base_off}, %{tag}_o4",
            f"  %{tag}_g64 = zext i32 %{tag}_g32 to i64",
            f"  %{tag}_tp = getelementptr float, ptr addrspace(1) %theta, i64 %{tag}_g64",
            f"  %{tag}_tv = load <4 x float>, ptr addrspace(1) %{tag}_tp, align 16",
            f"  %{tag}_mp = getelementptr float, ptr addrspace(1) %adam_m, i64 %{tag}_g64",
            f"  %{tag}_mv = load <4 x float>, ptr addrspace(1) %{tag}_mp, align 16",
            f"  %{tag}_vp = getelementptr float, ptr addrspace(1) %adam_v, i64 %{tag}_g64",
            f"  %{tag}_vv = load <4 x float>, ptr addrspace(1) %{tag}_vp, align 16",
            f"  %{tag}_sp0 = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_o4",
            f"  store <4 x float> %{tag}_tv, ptr addrspace(3) %{tag}_sp0, align 16",
            f"  %{tag}_si1 = add nuw nsw i32 1024, %{tag}_o4",
            f"  %{tag}_sp1 = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_si1",
            f"  store <4 x float> %{tag}_mv, ptr addrspace(3) %{tag}_sp1, align 16",
            f"  %{tag}_si2 = add nuw nsw i32 2048, %{tag}_o4",
            f"  %{tag}_sp2 = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_si2",
            f"  store <4 x float> %{tag}_vv, ptr addrspace(3) %{tag}_sp2, align 16",
            f"  br label %{nxt_lbl}",
        ]
        if with_ro:
            out += [
                f"{tag}_ro_c:",
                f"  %{tag}_rt = sub i32 %tid_raw, {n_grp}",
                f"  %{tag}_rok = icmp ult i32 %{tag}_rt, 10",
                f"  br i1 %{tag}_rok, label %{tag}_rld, label %{nxt_lbl}",
                f"{tag}_rld:",
                f"  %{tag}_ro4 = shl nuw nsw i32 %{tag}_rt, 2",
                f"  %{tag}_r64 = zext i32 %{tag}_ro4 to i64",
                f"  %{tag}_ra64 = add nuw nsw i64 {OFF_WA1}, %{tag}_r64",
                f"  %{tag}_rtp = getelementptr float, ptr addrspace(1) %theta, i64 %{tag}_ra64",
                f"  %{tag}_rtv = load <4 x float>, ptr addrspace(1) %{tag}_rtp, align 16",
                f"  %{tag}_rmp = getelementptr float, ptr addrspace(1) %adam_m, i64 %{tag}_ra64",
                f"  %{tag}_rmv = load <4 x float>, ptr addrspace(1) %{tag}_rmp, align 16",
                f"  %{tag}_rvp = getelementptr float, ptr addrspace(1) %adam_v, i64 %{tag}_ra64",
                f"  %{tag}_rvv = load <4 x float>, ptr addrspace(1) %{tag}_rvp, align 16",
                f"  %{tag}_rs0 = add nuw nsw i32 488, %{tag}_ro4",
                f"  %{tag}_rsp0 = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_rs0",
                f"  store <4 x float> %{tag}_rtv, ptr addrspace(3) %{tag}_rsp0, align 16",
                f"  %{tag}_rs1 = add nuw nsw i32 1512, %{tag}_ro4",
                f"  %{tag}_rsp1 = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_rs1",
                f"  store <4 x float> %{tag}_rmv, ptr addrspace(3) %{tag}_rsp1, align 16",
                f"  %{tag}_rs2 = add nuw nsw i32 2536, %{tag}_ro4",
                f"  %{tag}_rsp2 = getelementptr float, ptr addrspace(3) @global_smem, i32 %{tag}_rs2",
                f"  store <4 x float> %{tag}_rvv, ptr addrspace(3) %{tag}_rsp2, align 16",
                f"  br label %{nxt_lbl}",
            ]
        return out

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
        "  %e15_g = add nuw nsw i32 %E_half, 15",
        "  %nb6_g = lshr i32 %e15_g, 4",
        "  %is_front = icmp ult i32 %bid, 36", "  br i1 %is_front, label %fr_go, label %disp_tail",
        "disp_tail:",
        "  %is_36 = icmp eq i32 %bid, 36", "  br i1 %is_36, label %k7l_go, label %disp_37",
        "disp_37:",
        "  %is_37 = icmp eq i32 %bid, 37", "  br i1 %is_37, label %b1l_go, label %disp_5v",
        "disp_5v:",
        "  %is_5v = icmp ult i32 %bid, 40", "  br i1 %is_5v, label %k5v_go, label %k5m_go",

        "fr_go:",
        "  %fr_e11 = add nuw nsw i32 %E_half, 11",
        "  %fr_nb2a = udiv i32 %fr_e11, 12",
        "  %fr_d2a = icmp slt i32 %bid, %fr_nb2a",
        "  br i1 %fr_d2a, label %g2a_lph, label %fr_w2a",
        "g2a_lph:",
        "  %g2a_tile = phi i32 [ %bid, %fr_go ], [ %g2a_tn, %g2a__exit ]",
        "  %g2a_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %g2a_tid = or i32 %tid_raw, %g2a_z",
        "  br label %g2a_entry", *b_k2a_b,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %g2a_tn = add nuw nsw i32 %g2a_tile, 36",
        "  %g2a_more = icmp slt i32 %g2a_tn, %fr_nb2a",
        "  br i1 %g2a_more, label %g2a_lph, label %g2a_sig",
        "g2a_sig:",
        "  %fr_2cap = icmp slt i32 %fr_nb2a, 36",
        "  %fr_2act = select i1 %fr_2cap, i32 %fr_nb2a, i32 36",
        "  %fr_2m1 = add nsw i32 %fr_2act, -1",
        *_bar_sig("fr_s2a", "%tid_raw", "%bc_0", "%bg_0", "%fr_2m1", "%gen_val", "fr_w2a"),
        "fr_w2a:",
        "  %fr_dn = icmp slt i32 %bid, %N",
        "  br i1 %fr_dn, label %fr_m2go, label %fr_wm4",
        "fr_m2go:",
        *_bar_wait("fr_w2aw", "%tid_raw", "%bg_0", "%gen_val"),
        "  %gm2_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gm2_tid = or i32 %tid_raw, %gm2_z",
        "  br label %gm2_entry", *b_m2_b,
        "  %fr_nm1 = add nsw i32 %N, -1",
        *_bar_sig("fr_sm2", "%tid_raw", "%bc_1", "%bg_1", "%fr_nm1", "%gen_val", "fr_rel"),
        "fr_rel:",
        "  %gzrl = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gtid_rl = or i32 %tid_raw, %gzrl",
        *_emit_reloc_lines("%gtid_rl", "grl", need_768_guard=True),
        *_bar_wait("fr_wm2w", "%tid_raw", "%bg_1", "%gen_val"),
        "  %gk4_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gk4_tid = or i32 %tid_raw, %gk4_z",
        "  br label %gk4_entry", *b_k4_b,
        *_bar_sig("fr_sk4", "%tid_raw", "%bc_2", "%bg_2", "%fr_nm1", "%gen_val", "fr_wk4"),
        "fr_wk4:",
        *_bar_wait("fr_wk4w", "%tid_raw", "%bg_2", "%gen_val"),
        "  %gm4_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gm4_tid = or i32 %tid_raw, %gm4_z",
        "  br label %gm4_entry", *b_m4_b,
        *_bar_sig("fr_sm4", "%tid_raw", "%bc_3", "%bg_3", "%fr_nm1", "%gen_val", "fr_wm4"),
        "fr_wm4:",
        *_bar_wait("fr_wm4w", "%tid_raw", "%bg_3", "%gen_val"),
        "  %fr_dk6 = icmp slt i32 %bid, %nb6_g",
        "  br i1 %fr_dk6, label %gk6_lph, label %fr_k5m_chk",
        "gk6_lph:",
        "  %gk6_tile = phi i32 [ %bid, %fr_wm4w_ws ], [ %gk6_tn, %gk6__exit ]",
        "  %gk6_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gk6_tid = or i32 %tid_raw, %gk6_z",
        "  br label %gk6_entry", *b_k6_b,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %gk6_tn = add nuw nsw i32 %gk6_tile, 36",
        "  %gk6_more = icmp slt i32 %gk6_tn, %nb6_g",
        "  br i1 %gk6_more, label %gk6_lph, label %gk6_sig",
        "gk6_sig:",
        "  %fr_6cap = icmp slt i32 %nb6_g, 36",
        "  %fr_6act = select i1 %fr_6cap, i32 %nb6_g, i32 36",
        "  %fr_6m1 = add nsw i32 %fr_6act, -1",
        *_bar_sig("fr_sk6", "%tid_raw", "%bc_4", "%bg_4", "%fr_6m1", "%gen_val", "fr_k5m_chk"),
        "fr_k5m_chk:",
        "  %fr_k5ok = icmp uge i32 %bid, 26",
        "  br i1 %fr_k5ok, label %fr_k5go, label %all_done",
        "fr_k5go:",
        "  %fr_k5t = sub nuw nsw i32 %bid, 10",
        "  br label %g5m_lph",

        "k7l_go:",
        "  %gpfz_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gpfz_tid = or i32 %tid_raw, %gpfz_z",
        "  br label %gpfz_entry", *b_pfz_b,
        *_bar_wait("k7l_wm4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %gk7l_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gk7l_tid = or i32 %tid_raw, %gk7l_z",
        "  br label %gk7l_entry", *b_k7l_b, "  br label %all_done",

        "b1l_go:",
        *_b1_preld("pb1l", 122, 0, False, "b1l_w4"),
        "b1l_w4:",
        *_bar_wait("b1l_wk6", "%tid_raw", "%bg_4", "%gen_val"),
        "  %gb1l_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gb1l_tid = or i32 %tid_raw, %gb1l_z",
        "  br label %gb1l_entry", *b_b1l_b, "  br label %all_done",

        "k5v_go:",
        "  %g5v_bid = sub nsw i32 %bid, 38",
        *_bar_wait("k5v_wm4", "%tid_raw", "%bg_3", "%gen_val"),
        "  %g5v_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %g5v_tid = or i32 %tid_raw, %g5v_z",
        "  br label %g5v_entry", *b_k5v_b,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %is_sm38 = icmp eq i32 %bid, 38",
        "  br i1 %is_sm38, label %w1_go, label %b1h_go",
        "w1_go:",
        "  %gw1_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gw1_tid = or i32 %tid_raw, %gw1_z",
        "  br label %gw1_entry", *b_w1_b, "  br label %all_done",
        "b1h_go:",
        *_b1_preld("pb1h", 122, 488, True, "b1h_w4"),
        "b1h_w4:",
        *_bar_wait("b1h_wk6", "%tid_raw", "%bg_4", "%gen_val"),
        "  %gb1h_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gb1h_tid = or i32 %tid_raw, %gb1h_z",
        "  br label %gb1h_entry", *b_b1h_b, "  br label %all_done",

        "k5m_go:",
        "  %g5m_b0 = sub nsw i32 %bid, 40",
        *_bar_wait("k5m_wm4", "%tid_raw", "%bg_3", "%gen_val"),
        "  br label %g5m_lph",
        "g5m_lph:",
        "  %g5m_tile = phi i32 [ %g5m_b0, %k5m_wm4_ws ], [ %fr_k5t, %fr_k5go ]",
        "  %g5m_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %g5m_tid = or i32 %tid_raw, %g5m_z",
        "  br label %g5m_entry", *b_k5m_b,
        "  tail call void @llvm.musa.syncthreads.lm()",
        "  %is_sm40 = icmp eq i32 %bid, 40",
        "  br i1 %is_sm40, label %k7h_go, label %all_done",
        "k7h_go:",
        "  %gk7h_z = load volatile i32, ptr addrspace(3) %zop_p, align 4",
        "  %gk7h_tid = or i32 %tid_raw, %gk7h_z",
        "  br label %gk7h_entry", *b_k7h_b, "  br label %all_done",

        "all_done:", "  ret void", "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    return narrow_indices_v2(patch_drop_un2d("\n".join(lines) + "\n", min_hits=2)), 1024, STEP_SMEM_BYTES


def emit_tr_step_a08_n8_v16(fn_name: str = "tr_step_a08_n8_v13") -> Tuple[str, int, int]:
    """`A08` (`K=2, N<=8, Eh<=272`) 1-launch/step (`89r, 0B, 98.5 KB`, `FL_SB`, 68 args):
    `v15l` upgraded with `sym_ld4` + `pb2_lut` + `drop_un2d` (`m4 + k6a + k6b`) + `narrow_v2`."""
    orig_m2, orig_m4 = ev15.emit_tr_m2_v12, ev15.emit_tr_m4_v12

    def _m2_w(fn: str = "t_m2"):
        ir_s, bx, sm = orig_m2(fn)
        return patch_pb2_tri_lut(patch_m2_sym_ld4(ir_s), min_hits=1), bx, sm

    def _m4_w(fn: str = "t_m4", n_ro_str: int = 1):
        ir_s, bx, sm = orig_m4(fn, n_ro_str)
        return patch_pb2_tri_lut(patch_m4_sym_ld4(ir_s), min_hits=1), bx, sm

    ev15.emit_tr_m2_v12 = _m2_w
    ev15.emit_tr_m4_v12 = _m4_w
    try:
        ir_s, bx, sm = ev15.emit_tr_step_a08_n8_v15(fn_name)
    finally:
        ev15.emit_tr_m2_v12 = orig_m2
        ev15.emit_tr_m4_v12 = orig_m4
    return narrow_indices_v2(patch_drop_un2d(ir_s, min_hits=2)), bx, sm
