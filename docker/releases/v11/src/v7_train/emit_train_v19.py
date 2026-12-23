#!/usr/bin/env python3
"""Stage-1 `:v11` (`v19`) Self-Contained Production MTGPU LLVM-IR Emitters (`v7_train` only).

100% offline CPU-compatible, ZERO imports outside `v7_train/`, ZERO cross-CTA spin-barriers,
100% IEEE FP32 `d_wT`, ZERO `k2a`/`k6` TF32, ZERO local spill (`mp_31` B2 dual-GPU ABBA verified:
G06 `60.38 -> 53.87 us` [-10.79%] on GPU 1, `61.70 -> 54.03 us` [-12.42%] on GPU 2,
Step-0 17-tensor PyTorch FP32 grad `<= 2.42e-4`, 50-step theta parity `<= 1.9e-5`).

Exports 8 B2-verified production emitters (`D3_combo` locked `v12_n_max=112`):
  1. `emit_tr_m2_v12_v19`        (768t, 23 args, 24128 B, 48r/occ=3): bit-exact FP32 IR patches + `narrow_indices_v2` + `optsize`.
  2. `emit_tr_m4_v12_v19`        (768t, 30 args, 27056 B, 60r/occ=2): `s1`/`s16` bit-exact FP32 IR patches + `drop_un2d` + `narrow_indices_v2` + `optsize`.
  3. `emit_tr_k4_no_sc_384_v19`  (384t, 23 args,   400 B): 3-thread SIMD `wb` + `narrow_indices_v2`.
  4. `emit_tr_k4_no_sc_128_v19`  (128t, 23 args,   304 B): 1-pass `E <= 32*N` parallel `k4` + `narrow_indices_v2`.
  5. `emit_tr_k2a_warp32_12p_v19`(384t, 13 args,  4928 B): pure FP32 12p `k2a` + `narrow_indices_v2` + `optsize`.
  6. `emit_tr_k6_fp32_bst4_h8`   (256t, 23 args, 15104 B): 0-TF32 pure IEEE FP32 1-barrier `fma.f.bst4` `k6` (`H=8`, `n_str=8`).
  7. `emit_tr_k57_v19_k2_split56`(1024t, 24 args, 52480 B): 56-SM split `k57` (`K=2, n_ro=1`), `PF_A/B` SMEM preload,
                                 1-pass `128t shfl_sum8` (dynamic `n_stripes in {4,8}`), `k5m` 0 dead `fptrunc` + SMEM `<4 x float>` FP32 `%wT`.
"""
from __future__ import annotations

import re
from typing import List, Tuple

from mtgpu_ir import MTGPU_DATALAYOUT, MtgpuIR, f32_lit
from emit_readout_mubin import INV_NEG_S5, INV_NEG_S5_S2, INV_S2, INV_S6, S2, S3, _b222_B_ir
from emit_train_part1 import (
    HEC_DG,
    HEC_DRBF,
    HEC_G,
    HEC_RBF,
    PF_OFF_A,
    PF_OFF_B,
    PF_OFF_T0,
    PF_OFF_T1,
    WTH_W0,
    WTH_W0T,
    WTH_W1,
    WTH_W1T,
    WTH_W2,
    WTH_W2T,
    emit_tr_k4_atom_force_v,
)
from emit_train_v5 import _extract_body_and_decls, emit_tr_k4_no_sc_par
from emit_train_v10 import _emit_tr_k5c_tc_v2, _emit_tr_k5v_f4
from emit_train_v11 import (
    _build_k7_v10_ir,
    _emit_k7_b1_split,
    _patch_k7_pf2_bst4_ks4,
    emit_tr_k2a_warp32_12p_v11,
)
from emit_train_v12 import emit_tr_m2_v12, emit_tr_m4_v12
from fp32_membar_pass import patch_ir_fp32_wt_and_membar

# 20-bit triangular index LUTs for k in 0..9 -> (r, c) with 0 <= r <= c < 4
_R_BITS = str(sum(r << (2 * k) for k, r in enumerate([0, 0, 0, 0, 1, 1, 1, 2, 2, 3])))
_C_BITS = str(sum(c << (2 * k) for k, c in enumerate([0, 1, 2, 3, 1, 2, 3, 2, 3, 3])))


# ==============================================================================
# Part 1: Self-Contained Bit-Exact FP32 IR Transforms (Zero External Deps)
# ==============================================================================

def _set_size_attr(ir_txt: str, size_attr: str) -> str:
    assert size_attr in ("none", "optsize", "minsize")
    repl = (
        "attributes #0 = { nofree nounwind }"
        if size_attr == "none"
        else "attributes #0 = { nofree nounwind optsize }"
        if size_attr == "optsize"
        else "attributes #0 = { nofree nounwind minsize optsize }"
    )
    return re.sub(r"attributes #0 = \{[^}]*\}", repl, ir_txt, count=1)


def _ld_s4_f(ir: MtgpuIR, base_i: str) -> List[str]:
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


def _dot5(ir: MtgpuIR, a: List[str], b: List[str]) -> str:
    acc = ir.fmul(a[0], b[0])
    for k in range(1, 5):
        acc = ir.fma(a[k], b[k], acc)
    return acc


def _q_to_p(ir: MtgpuIR, M00: str, M11: str, M22: str, M01: str, M12: str, M02: str) -> List[str]:
    return [
        ir.fmul(M01, f32_lit(INV_S2)),
        ir.fmul(M12, f32_lit(INV_S2)),
        ir.fmul(ir.fsub(ir.fmul(f32_lit(2.0), M22), ir.fadd(M00, M11)), f32_lit(INV_S6)),
        ir.fmul(M02, f32_lit(INV_S2)),
        ir.fmul(ir.fsub(M00, M11), f32_lit(INV_S2)),
    ]


def narrow_indices_v2(text: str) -> str:
    """Rebuild bounded affine global element indices in `i32` with single `zext i32 -> i64` + trailing `+imm`."""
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


def _patch_drop_un2d(ir_s: str, min_hits: int = 1) -> str:
    out, n = re.subn(
        r"  (%\S+) = fmul float (%\S+), (%\S+)\n"
        r"  (%\S+) = fneg float (%\S+)\n"
        r"  (%\S+) = call float @llvm\.fma\.f32\(float 0x4018000000000000, float \1, float \4\)\n"
        r"  (%\S+) = fmul float 0x3FE0000000000000, \6\n",
        r"  \1 = fmul float \2, \3\n  \7 = fmul float 0x4008000000000000, \1\n",
        ir_s,
    )
    assert n >= min_hits, f"_patch_drop_un2d matched {n} < {min_hits}"
    return out


def _patch_pb2_tri_lut(ir_s: str, min_hits: int = 1) -> str:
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
    assert cnt[0] >= min_hits, f"_patch_pb2_tri_lut matched {cnt[0]} < {min_hits}"
    return out


def _patch_pa_ld4(m_ir: str) -> str:
    i0 = m_ir.index("pa_r1:\n")
    i1 = m_ir.index("pa_r1_st:\n", i0)
    part = m_ir[i0:i1]
    loads = re.findall(r"^  (%\S+) = load float, ptr addrspace\(3\) (%\S+), align 4$", part, re.M)
    assert len(loads) == 8, f"expected 8 scalar loads in pa_r1, got {len(loads)}"
    for idx, (val, ptr) in enumerate(loads):
        repl = ""
        if idx % 4 == 0:
            repl = f"  %pa_vec{idx // 4} = load <4 x float>, ptr addrspace(3) {ptr}, align 16\n"
        repl += f"  {val} = extractelement <4 x float> %pa_vec{idx // 4}, i32 {idx % 4}"
        old = f"  {val} = load float, ptr addrspace(3) {ptr}, align 4"
        assert part.count(old) == 1
        part = part.replace(old, repl, 1)
    return m_ir[:i0] + part + m_ir[i1:]


def _patch_pb1_a2_const8_single(ir_s: str, base: int, tag: str) -> str:
    seq = [base, base + 2, base + 4, base + 6, base + 1, base + 3, base + 5, base + 7]
    pat_str = "".join(
        rf"  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 {idx}\n"
        rf"  (%\S+) = load float, ptr addrspace\(3\) %\S+, align 4\n"
        for idx in seq
    )
    m = re.search(pat_str, ir_s)
    assert m, f"pb1_a2 const8 base={base} ({tag}) not found"
    mp = {idx: m.group(k + 1) for k, idx in enumerate(seq)}
    rep = [
        f"  %{tag}_p0 = getelementptr float, ptr addrspace(3) @global_smem, i32 {base}\n",
        f"  %{tag}_v0 = load <4 x float>, ptr addrspace(3) %{tag}_p0, align 16\n",
        f"  %{tag}_p1 = getelementptr float, ptr addrspace(3) @global_smem, i32 {base + 4}\n",
        f"  %{tag}_v1 = load <4 x float>, ptr addrspace(3) %{tag}_p1, align 16\n",
    ]
    for k in range(4):
        rep.append(f"  {mp[base + k]} = extractelement <4 x float> %{tag}_v0, i32 {k}\n")
    for k in range(4):
        rep.append(f"  {mp[base + 4 + k]} = extractelement <4 x float> %{tag}_v1, i32 {k}\n")
    return ir_s[: m.start()] + "".join(rep) + ir_s[m.end() :]


def _patch_m2_no_b222_T(m2_ir: str) -> str:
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
    has_st4d = "st4d" in s
    for col_i, val in ((ca, va_s), (cb, vb_s)):
        nv = sub.fmul(sub.fsub(val, sub.ld_s(sub.iadd("5352", col_i))), sub.ld_s(sub.iadd("5422", col_i)))
        sub.st_s(col_i, nv)
        if not has_st4d:
            sub.st_g("%desc", sub.iadd(a72, sub.zext64(col_i), "i64"), nv)
    sub.emit("  br label %pb2_s")
    sub.end_kernel()
    snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return s[:i_w4] + snip + s[i_w3g:]


def _patch_m4_no_b222_T(m4_ir: str) -> str:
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
        sub.icmp("eq", bk, "0"), dd0,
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


def _patch_m4_pb2_w4_post_ld4(ir_s: str) -> str:
    seq = list(range(5804, 5814)) + list(range(5884, 5894))
    pat_str = "".join(
        rf"  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 {idx}\n"
        rf"  (%\S+) = load float, ptr addrspace\(3\) %\S+, align 4\n"
        for idx in seq
    )
    m = re.search(pat_str, ir_s)
    assert m, "pb2_w4 20 loads not found"
    mp = {idx: m.group(k + 1) for k, idx in enumerate(seq)}
    rep = []
    for base in (5804, 5884):
        for off, w, al in ((0, 4, 16), (4, 4, 16), (8, 2, 8)):
            idx = base + off
            rep.append(f"  %pw4_p{idx} = getelementptr float, ptr addrspace(3) @global_smem, i32 {idx}\n")
            rep.append(f"  %pw4_v{idx} = load <{w} x float>, ptr addrspace(3) %pw4_p{idx}, align {al}\n")
            for k in range(w):
                rep.append(f"  {mp[idx + k]} = extractelement <{w} x float> %pw4_v{idx}, i32 {k}\n")
    return ir_s[: m.start()] + "".join(rep) + ir_s[m.end() :]


def _patch_m2_sym_ld4(m2_ir: str) -> str:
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
    qx, qy, qz = sb2.ld_s(qs_d), sb2.ld_s(sb2.iadd(qs_d, "1")), sb2.ld_s(sb2.iadd(qs_d, "2"))
    ax, ay, az = sb2.ld_s(sb2.iadd("5532", c_d)), sb2.ld_s(sb2.iadd("5536", c_d)), sb2.ld_s(sb2.iadd("5540", c_d))
    Cm_r = _ld_s4_f(sb2, sb2.iadd("384", sb2.ishl(t2, "2")))
    dqc = sb2.fmul(f32_lit(2.0), sb2.ld_s(sb2.iadd("52", t2)))
    cx = sb2.dot4(Cm_r, _ld_s4_f(sb2, "5532"))
    cy = sb2.dot4(Cm_r, _ld_s4_f(sb2, "5536"))
    cz = sb2.dot4(Cm_r, _ld_s4_f(sb2, "5540"))
    tx, ty, tz = sb2.fma(dqc, qx, cx), sb2.fma(dqc, qy, cy), sb2.fma(dqc, qz, cz)
    bo_d = sb2.sel(is_b0d, "204", "216", "i32")
    sb2.st_s(sb2.iadd(bo_d, c_d), sb2.dot3(Q00, Q01, Q02, tx, ty, tz))
    sb2.st_s(sb2.iadd(sb2.iadd(bo_d, "4"), c_d), sb2.dot3(Q01, Q11, Q12, tx, ty, tz))
    sb2.st_s(sb2.iadd(sb2.iadd(bo_d, "8"), c_d), sb2.dot3(Q02, Q12, Q22, tx, ty, tz))
    ux = sb2.fma(f32_lit(0.5), cx, sb2.fmul(dqc, qx))
    uy = sb2.fma(f32_lit(0.5), cy, sb2.fmul(dqc, qy))
    uz = sb2.fma(f32_lit(0.5), cz, sb2.fmul(dqc, qz))
    dqs_n = [
        sb2.fmul(ux, ax), sb2.fmul(uy, ay), sb2.fmul(uz, az),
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
    mi4, ci4 = sb4.ilshr(t4, "2"), sb4.iand(t4, "3")
    a2_4 = _ld_s4_f(sb4, sb4.iadd("5556", sb4.ishl(mi4, "2")))
    S2_r = _ld_s4_f(sb4, sb4.iadd("368", sb4.ishl(ci4, "2")))
    sb4.st_s(sb4.iadd("320", t4), sb4.dot4(a2_4, S2_r))
    sb4.emit("  br label %pd1_s")
    sb4.end_kernel()
    return s[:i_s2] + sb4.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + s[i_s2e:]


def _patch_m4_sym_ld4(m4_ir: str) -> str:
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
    sva, svb = sub.fmul("%ps_va", sc), sub.fmul("%ps_vb", sc)
    cm_b = sub.sel(sub.icmp("eq", sub.iand(u20, "1"), "0"), "336", "352", "i32")
    base_a = sub.sel(is_s1, "272", sub.sel(is_lt20, "304", cm_b, "i32"), "i32")
    base_b = sub.iadd(base_a, sub.sel(is_lt20, "16", "32", "i32"))
    o_rc, o_cr = sub.ior(sub.ishl(r_v, "2"), c_v), sub.ior(sub.ishl(c_v, "2"), r_v)
    sub.st_s(sub.iadd(base_a, o_rc), sva)
    sub.st_s(sub.iadd(base_a, o_cr), sva)
    sub.st_s(sub.iadd(base_b, o_rc), svb)
    sub.st_s(sub.iadd(base_b, o_cr), svb)
    sub.emit("  br label %pd_s0")
    sub.end_kernel()
    s = s[:i_pds0] + sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + s[i_pds0 + len("  br label %pd_s0\n"):]

    i_w1 = s.index("pd1_w1:\n")
    i_g1 = s.index("pd1_g1:\n", i_w1)
    i_g1e = s.index("  br label %pd1_s\n", i_g1) + len("  br label %pd1_s\n")
    t1 = re.search(r"  (%\S+) = sub i32 %\S+, 32", s[i_w1:i_g1]).group(1)
    sb1 = MtgpuIR("m4g1")
    sb1.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sb1.begin_kernel("m4g1", [], maxntidx=768)
    sb1._id = 921000
    sb1.emit("pd1_g1:")
    mg1, cg1 = sb1.ilshr(t1, "2"), sb1.iand(t1, "3")
    m4g, c4g = sb1.ishl(mg1, "2"), sb1.ishl(cg1, "2")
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
    bi_d, ci_d = sb2.ilshr(pi_d, "2"), sb2.iand(pi_d, "3")
    is_b0_2 = sb2.icmp("eq", bi_d, "0")
    pi4 = sb2.ishl(pi_d, "2")
    Cm_r = _ld_s4_f(sb2, sb2.iadd("336", pi4))
    Cmd_r = _ld_s4_f(sb2, sb2.iadd("368", pi4))
    dqc = sb2.fmul(f32_lit(2.0), sb2.ld_s(sb2.iadd("52", pi_d)))
    dqdc = sb2.fmul(f32_lit(2.0), sb2.ld_s(sb2.iadd("148", pi_d)))
    qm, qdm = sb2.ld_s(sb2.iadd("5848", t2s)), sb2.ld_s(sb2.iadd("5930", t2s))
    m4p = sb2.ishl(m_d, "2")
    a1_r = _ld_s4_f(sb2, sb2.iadd("5792", m4p))
    a1d_r = _ld_s4_f(sb2, sb2.iadd("5872", m4p))
    cm_v, cdm_v, cmd_v = sb2.dot4(Cm_r, a1_r), sb2.dot4(Cmd_r, a1_r), sb2.dot4(Cmd_r, a1d_r)
    tv_my = sb2.fma(dqdc, qdm, sb2.fma(dqc, qm, sb2.fadd(cm_v, cmd_v)))
    tdv_my = sb2.fma(dqdc, qm, cdm_v)
    p3_lane = sb2.imul(pi_d, "3")
    tx_v, ty_v, tz_v = sb2.shfl_idx_f32(tv_my, p3_lane), sb2.shfl_idx_f32(tv_my, sb2.iadd(p3_lane, "1")), sb2.shfl_idx_f32(tv_my, sb2.iadd(p3_lane, "2"))
    tdx_v, tdy_v, tdz_v = sb2.shfl_idx_f32(tdv_my, p3_lane), sb2.shfl_idx_f32(tdv_my, sb2.iadd(p3_lane, "1")), sb2.shfl_idx_f32(tdv_my, sb2.iadd(p3_lane, "2"))
    sb2.emit(f"  br i1 {t2_ok}, label %pd1_w2st, label %pd1_s\npd1_w2st:")
    qb2 = sb2.sel(is_b0_2, "5836", "5842", "i32")
    qdb2 = sb2.sel(is_b0_2, "5918", "5924", "i32")
    is_m0, is_m1 = sb2.icmp("eq", m_d, "0"), sb2.icmp("eq", m_d, "1")
    o0 = sb2.sel(is_m0, "0", sb2.sel(is_m1, "3", "5", "i32"), "i32")
    o1 = sb2.sel(is_m0, "3", sb2.sel(is_m1, "1", "4", "i32"), "i32")
    o2 = sb2.sel(is_m0, "5", sb2.sel(is_m1, "4", "2", "i32"), "i32")
    qr0, qr1, qr2 = sb2.ld_s(sb2.iadd(qb2, o0)), sb2.ld_s(sb2.iadd(qb2, o1)), sb2.ld_s(sb2.iadd(qb2, o2))
    qdr0, qdr1, qdr2 = sb2.ld_s(sb2.iadd(qdb2, o0)), sb2.ld_s(sb2.iadd(qdb2, o1)), sb2.ld_s(sb2.iadd(qdb2, o2))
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
    pi3_q, c3_q = sb3.iand(t3s, "7"), sb3.iand(t3s, "3")
    pi3_4 = sb3.ishl(pi3_q, "2")
    Cm3, Cmd3 = _ld_s4_f(sb3, sb3.iadd("336", pi3_4)), _ld_s4_f(sb3, sb3.iadd("368", pi3_4))
    dqc3 = sb3.fmul(f32_lit(2.0), sb3.ld_s(sb3.iadd("52", pi3_q)))
    dqdc3 = sb3.fmul(f32_lit(2.0), sb3.ld_s(sb3.iadd("148", pi3_q)))
    p3_q = sb3.imul(pi3_q, "3")
    uvs, wvs = [], []
    for m in range(3):
        a1_m3, a1d_m3 = _ld_s4_f(sb3, str(5792 + m * 4)), _ld_s4_f(sb3, str(5872 + m * 4))
        qm3 = sb3.ld_s(sb3.iadd("5848", p3_q if m == 0 else sb3.iadd(p3_q, str(m))))
        qdm3 = sb3.ld_s(sb3.iadd("5930", p3_q if m == 0 else sb3.iadd(p3_q, str(m))))
        cm3, cdm3, cmd3 = sb3.dot4(Cm3, a1_m3), sb3.dot4(Cmd3, a1_m3), sb3.dot4(Cmd3, a1d_m3)
        wm3 = sb3.fmul(dqdc3, qm3)
        u_pri = sb3.fma(dqdc3, qdm3, sb3.fma(dqc3, qm3, sb3.fma(f32_lit(0.5), cm3, cmd3)))
        u_du = sb3.fma(f32_lit(0.5), cdm3, wm3)
        uvs.append(sb3.sel(is_du3, u_du, u_pri))
        wvs.append(sb3.sel(is_du3, zero, wm3))
    ax3, ay3, az3 = sb3.ld_s(sb3.iadd("5792", c3_q)), sb3.ld_s(sb3.iadd("5796", c3_q)), sb3.ld_s(sb3.iadd("5800", c3_q))
    adx3, ady3, adz3 = sb3.ld_s(sb3.iadd("5872", c3_q)), sb3.ld_s(sb3.iadd("5876", c3_q)), sb3.ld_s(sb3.iadd("5880", c3_q))
    s00 = sb3.fma(wvs[0], adx3, sb3.fmul(uvs[0], ax3))
    s11 = sb3.fma(wvs[1], ady3, sb3.fmul(uvs[1], ay3))
    s22 = sb3.fma(wvs[2], adz3, sb3.fmul(uvs[2], az3))
    s01 = sb3.fma(wvs[0], ady3, sb3.fma(wvs[1], adx3, sb3.fma(uvs[0], ay3, sb3.fmul(uvs[1], ax3))))
    s12 = sb3.fma(wvs[1], adz3, sb3.fma(wvs[2], ady3, sb3.fma(uvs[1], az3, sb3.fmul(uvs[2], ay3))))
    s02 = sb3.fma(wvs[0], adz3, sb3.fma(wvs[2], adx3, sb3.fma(uvs[0], az3, sb3.fmul(uvs[2], ax3))))
    S00, S11, S22 = sb3.shfl_sum4(s00), sb3.shfl_sum4(s11), sb3.shfl_sum4(s22)
    S01, S12, S02 = sb3.shfl_sum4(s01), sb3.shfl_sum4(s12), sb3.shfl_sum4(s02)
    t3_ok = sb3.icmp("ult", t3, "20")
    t3_c = sb3.sel(t3_ok, t3, "0", "i32")
    k4 = sb3.ilshr(sb3.imul(t3_c, "13"), "6")
    mi = sb3.isub(t3_c, sb3.imul(k4, "5"))
    src_lane = sb3.ishl(k4, "2")
    q00, q11, q22 = sb3.shfl_idx_f32(S00, src_lane), sb3.shfl_idx_f32(S11, src_lane), sb3.shfl_idx_f32(S22, src_lane)
    q01, q12, q02 = sb3.shfl_idx_f32(S01, src_lane), sb3.shfl_idx_f32(S12, src_lane), sb3.shfl_idx_f32(S02, src_lane)
    sb3.emit(f"  br i1 {t3_ok}, label %w3p20_go, label %pd1_s\nw3p20_go:")
    p0, p1, p2, p3, p4 = _q_to_p(sb3, q00, q11, q22, q01, q12, q02)
    vp_m = sb3.sel(
        sb3.icmp("eq", mi, "0"), p0,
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
    mi5, ci5 = sb5.ilshr(t5, "2"), sb5.iand(t5, "3")
    m4_5, c4_5 = sb5.ishl(mi5, "2"), sb5.ishl(ci5, "2")
    a2_5 = _ld_s4_f(sb5, sb5.iadd("5816", m4_5))
    a2d_5 = [sb5.ld_s(sb5.iadd(str(5898 + j), m4_5)) for j in range(4)]
    S2_5 = _ld_s4_f(sb5, sb5.iadd("304", c4_5))
    S2d_5 = _ld_s4_f(sb5, sb5.iadd("320", c4_5))
    sb5.st_s(sb5.iadd("420", t5), sb5.fadd(sb5.dot4(a2_5, S2_5), sb5.dot4(a2d_5, S2d_5)))
    sb5.st_s(sb5.iadd("440", t5), sb5.dot4(a2_5, S2d_5))
    sb5.emit("  br label %pd1_s")
    sb5.end_kernel()
    return s[:i_s2d] + sb5.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + s[i_s2de:]


def _patch_m2_pa_2grp(m2_ir: str) -> str:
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
    e0, e0n = sub.tmp("e0"), sub.tmp("e0n")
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
    e1, e1n = sub.tmp("e1"), sub.tmp("e1n")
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
    return s[:i_mom] + sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + s[i_con:]


def _patch_m4_pa_2grp(m4_ir: str) -> str:
    s = m4_ir
    tid = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", s).group(1)
    atom = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.ctaid\.x\(\)", s).group(1)
    a64 = re.search(rf"  (%\S+) = sext i32 {re.escape(atom)} to i64", s).group(1)
    E64 = re.search(r"  (%\S+) = sext i32 %E to i64", s).group(1)
    i_mom = s.index("pa_mom:\n")
    i_con = s.index("pa_const:\n", i_mom)

    sub = MtgpuIR("m4pa2")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("m4pa2", [], maxntidx=768)
    sub._id = 975000
    zero = f32_lit(0.0)
    s3l = f32_lit(S3)
    sub.emit("pa_mom:")
    sub.emit(f"  br i1 {sub.icmp('ult', tid, '256')}, label %m4p2_go, label %pa_s0\nm4p2_go:")
    a3_m = sub.imul(a64, "3", "i64")
    vdx_m = sub.ld_g("%v", a3_m)
    vdy_m = sub.ld_g("%v", sub.iadd(a3_m, "1", "i64"))
    vdz_m = sub.ld_g("%v", sub.iadd(a3_m, "2", "i64"))
    eb_m = sub.ld_g("%row_ptr", a64, "i32", 4)
    ee_m = sub.ld_g("%row_ptr", sub.iadd(a64, "1", "i64"), "i32", 4)
    sub.emit(f"  br i1 {sub.icmp('ult', tid, '128')}, label %m4p2_g0, label %m4p2_g1")

    sub.emit("m4p2_g0:")
    es0 = sub.iadd(eb_m, tid)
    sub.emit("  br label %m4g0_lp\nm4g0_lp:")
    e0, e0n = sub.tmp("e0"), sub.tmp("e0n")
    a0p = [sub.tmp(f"a0p{c}") for c in range(22)]
    a0n = [sub.tmp(f"a0n{c}") for c in range(22)]
    sub.emit(f"  {e0} = phi i32 [ {es0}, %m4p2_g0 ], [ {e0n}, %m4g0_b ]")
    for c in range(22):
        sub.emit(f"  {a0p[c]} = phi float [ {zero}, %m4p2_g0 ], [ {a0n[c]}, %m4g0_b ]")
    sub.emit(f"  br i1 {sub.icmp('slt', e0, ee_m)}, label %m4g0_b, label %m4g0_st\nm4g0_b:")
    e64_0 = sub.sext64(e0)
    s3_0 = sub.imul(sub.sext64(sub.ld_g("%src", e64_0, "i32", 4)), "3", "i64")
    dvx0 = sub.fsub(sub.ld_g("%v", s3_0), vdx_m)
    dvy0 = sub.fsub(sub.ld_g("%v", sub.iadd(s3_0, "1", "i64")), vdy_m)
    dvz0 = sub.fsub(sub.ld_g("%v", sub.iadd(s3_0, "2", "i64")), vdz_m)
    ir0 = sub.ld_g("%inv_r", e64_0)
    ux0 = sub.ld_g("%u", e64_0)
    uy0 = sub.ld_g("%u", sub.iadd(E64, e64_0, "i64"))
    uz0 = sub.ld_g("%u", sub.iadd(sub.imul("2", E64, "i64"), e64_0, "i64"))
    rd0 = sub.dot3(ux0, uy0, uz0, dvx0, dvy0, dvz0)
    udx0 = sub.fmul(sub.fma(sub.fneg(rd0), ux0, dvx0), ir0)
    udy0 = sub.fmul(sub.fma(sub.fneg(rd0), uy0, dvy0), ir0)
    udz0 = sub.fmul(sub.fma(sub.fneg(rd0), uz0, dvz0), ir0)
    chi0 = sub.ld_g("%chi", e64_0)
    chid0 = sub.fmul(sub.ld_g("%dchi_dr", e64_0), rd0)
    chi2_0 = sub.fmul(chi0, chi0)
    sub.emit(f"  {a0n[0]} = call float @llvm.fma.f32(float {sub.fmul(f32_lit(2.0), chi0)}, float {chid0}, float {a0p[0]})")
    sub.emit(f"  {a0n[1]} = call float @llvm.fma.f32(float {sub.fmul(f32_lit(4.0), sub.fmul(chi0, chi2_0))}, float {chid0}, float {a0p[1]})")
    ep0 = sub.ishl(e64_0, "4", "i64")
    phi0 = sub.ld_g4("%ephi", ep0)
    dp0_a = sub.ld_g4("%ephi", sub.iadd(ep0, "8", "i64"))
    dp0_b = sub.ld_g4("%ephi", sub.iadd(ep0, "12", "i64"))
    for o in range(4):
        sub.emit(f"  {a0n[2 + o]} = call float @llvm.fma.f32(float {dp0_a[o]}, float {rd0}, float {a0p[2 + o]})")
        sub.emit(f"  {a0n[6 + o]} = call float @llvm.fma.f32(float {dp0_b[o]}, float {rd0}, float {a0p[6 + o]})")
        pco = sub.fmul(phi0[o], chi0)
        pcdo = sub.fma(sub.fmul(dp0_a[o], rd0), chi0, sub.fmul(phi0[o], chid0))
        sub.emit(f"  {a0n[10 + o]} = fadd float {a0p[10 + o]}, {sub.fma(udx0, pco, sub.fmul(ux0, pcdo))}")
        sub.emit(f"  {a0n[14 + o]} = fadd float {a0p[14 + o]}, {sub.fma(udy0, pco, sub.fmul(uy0, pcdo))}")
        sub.emit(f"  {a0n[18 + o]} = fadd float {a0p[18 + o]}, {sub.fma(udz0, pco, sub.fmul(uz0, pcdo))}")
    sub.emit(f"  {e0n} = add nuw nsw i32 {e0}, 128\n  br label %m4g0_lp\nm4g0_st:")
    sb0 = sub.iadd("192", tid)
    for c in range(22):
        sub.st_s(sb0 if c == 0 else sub.iadd(sb0, str(c * 128)), a0p[c])
    sub.emit("  br label %pa_s0")

    sub.emit("m4p2_g1:")
    ln1 = sub.isub(tid, "128")
    es1 = sub.iadd(eb_m, ln1)
    sub.emit("  br label %m4g1_lp\nm4g1_lp:")
    e1, e1n = sub.tmp("e1"), sub.tmp("e1n")
    a1p = [sub.tmp(f"a1p{c}") for c in range(20)]
    a1n = [sub.tmp(f"a1n{c}") for c in range(20)]
    sub.emit(f"  {e1} = phi i32 [ {es1}, %m4p2_g1 ], [ {e1n}, %m4g1_b ]")
    for c in range(20):
        sub.emit(f"  {a1p[c]} = phi float [ {zero}, %m4p2_g1 ], [ {a1n[c]}, %m4g1_b ]")
    sub.emit(f"  br i1 {sub.icmp('slt', e1, ee_m)}, label %m4g1_b, label %m4g1_st\nm4g1_b:")
    e64_1 = sub.sext64(e1)
    s3_1 = sub.imul(sub.sext64(sub.ld_g("%src", e64_1, "i32", 4)), "3", "i64")
    dvx1 = sub.fsub(sub.ld_g("%v", s3_1), vdx_m)
    dvy1 = sub.fsub(sub.ld_g("%v", sub.iadd(s3_1, "1", "i64")), vdy_m)
    dvz1 = sub.fsub(sub.ld_g("%v", sub.iadd(s3_1, "2", "i64")), vdz_m)
    ir1 = sub.ld_g("%inv_r", e64_1)
    ux1 = sub.ld_g("%u", e64_1)
    uy1 = sub.ld_g("%u", sub.iadd(E64, e64_1, "i64"))
    uz1 = sub.ld_g("%u", sub.iadd(sub.imul("2", E64, "i64"), e64_1, "i64"))
    rd1 = sub.dot3(ux1, uy1, uz1, dvx1, dvy1, dvz1)
    udx1 = sub.fmul(sub.fma(sub.fneg(rd1), ux1, dvx1), ir1)
    udy1 = sub.fmul(sub.fma(sub.fneg(rd1), uy1, dvy1), ir1)
    udz1 = sub.fmul(sub.fma(sub.fneg(rd1), uz1, dvz1), ir1)
    chi1 = sub.ld_g("%chi", e64_1)
    chid1 = sub.fmul(sub.ld_g("%dchi_dr", e64_1), rd1)
    ep1 = sub.ishl(e64_1, "4", "i64")
    phi1 = sub.ld_g4("%ephi", ep1)
    dphi1 = sub.ld_g4("%ephi", sub.iadd(ep1, "8", "i64"))
    pco1 = [sub.fmul(phi1[o], chi1) for o in range(4)]
    pcdo1 = [sub.fma(sub.fmul(dphi1[o], rd1), chi1, sub.fmul(phi1[o], chid1)) for o in range(4)]
    un2_1 = sub.fmul(f32_lit(2.0), sub.dot3(ux1, uy1, uz1, udx1, udy1, udz1))
    bvs = [
        (sub.ld_g("%b2", e64_1),                                             sub.fmul(s3l, sub.fma(udx1, uy1, sub.fmul(ux1, udy1)))),
        (sub.ld_g("%b2", sub.iadd(E64, e64_1, "i64")),                       sub.fmul(s3l, sub.fma(udy1, uz1, sub.fmul(uy1, udz1)))),
        (sub.ld_g("%b2", sub.iadd(sub.imul("2", E64, "i64"), e64_1, "i64")), sub.fmul(f32_lit(0.5), sub.fma(f32_lit(6.0), sub.fmul(uz1, udz1), sub.fneg(un2_1)))),
        (sub.ld_g("%b2", sub.iadd(sub.imul("3", E64, "i64"), e64_1, "i64")), sub.fmul(s3l, sub.fma(udx1, uz1, sub.fmul(ux1, udz1)))),
        (sub.ld_g("%b2", sub.iadd(sub.imul("4", E64, "i64"), e64_1, "i64")), sub.fmul(s3l, sub.fsub(sub.fmul(ux1, udx1), sub.fmul(uy1, udy1)))),
    ]
    for m, (bv, bdv) in enumerate(bvs):
        for o in range(4):
            sub.emit(f"  {a1n[m * 4 + o]} = fadd float {a1p[m * 4 + o]}, {sub.fma(bdv, pco1[o], sub.fmul(bv, pcdo1[o]))}")
    sub.emit(f"  {e1n} = add nuw nsw i32 {e1}, 128\n  br label %m4g1_lp\nm4g1_st:")
    sb1 = sub.iadd(str(192 + 22 * 128), ln1)
    for c in range(20):
        sub.st_s(sb1 if c == 0 else sub.iadd(sb1, str(c * 128)), a1p[c])
    sub.emit("  br label %pa_s0")
    sub.end_kernel()
    return s[:i_mom] + sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n" + s[i_con:]


def _patch_m4_pd2_x1_ld4(ir_s: str) -> str:
    i0 = ir_s.index("pd2_x1:\n")
    i1 = ir_s.index("  br label %done\n", i0)
    blk = ir_s[i0:i1]
    m_shl = re.search(r"  (%\S+) = shl i32 (%\S+), 2\n", blk)
    m_an = re.search(r"  (%\S+) = and i32 %\S+, 3\n", blk)
    assert m_shl and m_an, "pd2_x1 shl/an not found"
    shl_v, an_v = m_shl.group(1), m_an.group(1)

    pat_trip = re.compile(
        r"  %\S+ = add i32 (\d+), " + re.escape(shl_v) + r"\n"
        r"  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 %\S+\n"
        r"  (%\S+) = load float, ptr addrspace\(3\) %\S+, align 4\n"
        r"  %\S+ = add i32 (\d+), " + re.escape(shl_v) + r"\n"
        r"  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 %\S+\n"
        r"  (%\S+) = load float, ptr addrspace\(3\) %\S+, align 4\n"
        r"  (%\S+) = fadd float \2, \4\n"
        r"  %\S+ = add i32 (\d+), " + re.escape(shl_v) + r"\n"
        r"  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 %\S+\n"
        r"  (%\S+) = load float, ptr addrspace\(3\) %\S+, align 4\n"
        r"  (%\S+) = fadd float \5, \7\n"
    )
    trips = list(pat_trip.finditer(blk))
    assert len(trips) == 8, f"expected 8 triples in pd2_x1, got {len(trips)}"
    fa_names = [m.group(8) for m in trips]
    expected_bases = [
        (192, 216, 240), (193, 217, 241), (194, 218, 242), (195, 219, 243),
        (204, 228, 252), (205, 229, 253), (206, 230, 254), (207, 231, 255),
    ]
    for m, exp in zip(trips, expected_bases):
        assert (int(m.group(1)), int(m.group(3)), int(m.group(6))) == exp

    vec_triples = (
        f"  %px1_i192 = add nuw nsw i32 192, {shl_v}\n"
        f"  %px1_p192 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i192\n"
        f"  %px1_v192 = load <4 x float>, ptr addrspace(3) %px1_p192, align 16\n"
        f"  %px1_i216 = add nuw nsw i32 216, {shl_v}\n"
        f"  %px1_p216 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i216\n"
        f"  %px1_v216 = load <4 x float>, ptr addrspace(3) %px1_p216, align 16\n"
        f"  %px1_i240 = add nuw nsw i32 240, {shl_v}\n"
        f"  %px1_p240 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i240\n"
        f"  %px1_v240 = load <4 x float>, ptr addrspace(3) %px1_p240, align 16\n"
        f"  %px1_s0a = fadd <4 x float> %px1_v192, %px1_v216\n"
        f"  %px1_s0 = fadd <4 x float> %px1_s0a, %px1_v240\n"
        f"  {fa_names[0]} = extractelement <4 x float> %px1_s0, i32 0\n"
        f"  {fa_names[1]} = extractelement <4 x float> %px1_s0, i32 1\n"
        f"  {fa_names[2]} = extractelement <4 x float> %px1_s0, i32 2\n"
        f"  {fa_names[3]} = extractelement <4 x float> %px1_s0, i32 3\n"
        f"  %px1_i204 = add nuw nsw i32 204, {shl_v}\n"
        f"  %px1_p204 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i204\n"
        f"  %px1_v204 = load <4 x float>, ptr addrspace(3) %px1_p204, align 16\n"
        f"  %px1_i228 = add nuw nsw i32 228, {shl_v}\n"
        f"  %px1_p228 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i228\n"
        f"  %px1_v228 = load <4 x float>, ptr addrspace(3) %px1_p228, align 16\n"
        f"  %px1_i252 = add nuw nsw i32 252, {shl_v}\n"
        f"  %px1_p252 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i252\n"
        f"  %px1_v252 = load <4 x float>, ptr addrspace(3) %px1_p252, align 16\n"
        f"  %px1_s1a = fadd <4 x float> %px1_v204, %px1_v228\n"
        f"  %px1_s1 = fadd <4 x float> %px1_s1a, %px1_v252\n"
        f"  {fa_names[4]} = extractelement <4 x float> %px1_s1, i32 0\n"
        f"  {fa_names[5]} = extractelement <4 x float> %px1_s1, i32 1\n"
        f"  {fa_names[6]} = extractelement <4 x float> %px1_s1, i32 2\n"
        f"  {fa_names[7]} = extractelement <4 x float> %px1_s1, i32 3\n"
    )
    blk = blk[: trips[0].start()] + vec_triples + blk[trips[-1].end() :]

    pat_56 = re.compile(
        r"  %\S+ = shl i32 " + re.escape(an_v) + r", 2\n"
        r"  %\S+ = add i32 %\S+, (\d)\n"
        r"  %\S+ = add i32 5600, %\S+\n"
        r"  %\S+ = getelementptr float, ptr addrspace\(3\) @global_smem, i32 %\S+\n"
        r"  (%\S+) = load float, ptr addrspace\(3\) %\S+, align 4\n"
    )
    m56 = list(pat_56.finditer(blk))
    assert len(m56) == 4 and [int(m.group(1)) for m in m56] == [0, 1, 2, 3]
    c_names = [m.group(2) for m in m56]
    vec_56 = (
        f"  %px1_an4 = shl nuw nsw i32 {an_v}, 2\n"
        f"  %px1_i56 = add nuw nsw i32 5600, %px1_an4\n"
        f"  %px1_p56 = getelementptr float, ptr addrspace(3) @global_smem, i32 %px1_i56\n"
        f"  %px1_v56 = load <4 x float>, ptr addrspace(3) %px1_p56, align 16\n"
        f"  {c_names[0]} = extractelement <4 x float> %px1_v56, i32 0\n"
        f"  {c_names[1]} = extractelement <4 x float> %px1_v56, i32 1\n"
        f"  {c_names[2]} = extractelement <4 x float> %px1_v56, i32 2\n"
        f"  {c_names[3]} = extractelement <4 x float> %px1_v56, i32 3\n"
    )
    blk = blk[: m56[0].start()] + vec_56 + blk[m56[-1].end() :]
    return ir_s[:i0] + blk + ir_s[i1:]


def _patch_k4_wb_3t_ld4(k4_ir: str) -> str:
    m = re.search(
        r"(red_s:\n  tail call void @llvm\.musa\.syncthreads\.lm\(\)\n)"
        r"  %\S+ = icmp eq i32 (%\S+), 0\n"
        r"  br i1 %\S+, label %wb, label %done\n"
        r"wb:\n(.*?)  br label %done\ndone:",
        k4_ir, re.S,
    )
    assert m, "k4 red_s..wb..done not found"
    tid_v, wb_body = m.group(2), m.group(3)
    a64_v = re.search(r"  (%\S+) = mul i64 (%\S+), 3\n", wb_body).group(2)
    pf_v = "%pf_w" if "%pf_w" in wb_body else "%pf"
    v_ptr = "%v_out" if "%v_out" in wb_body else "%v"

    new_wb = (
        f"{m.group(1)}"
        f"  %kwb_ok = icmp ult i32 {tid_v}, 3\n"
        f"  br i1 %kwb_ok, label %wb, label %done\n"
        f"wb:\n"
        f"  %kwb_nf = sitofp i32 %N to float\n"
        f"  %kwb_num = fmul float 0xC000000000000000, {pf_v}\n"
        f"  %kwb_den = fmul float 0x4008000000000000, %kwb_nf\n"
        f"  %kwb_sc = fdiv arcp float %kwb_num, %kwb_den\n"
        f"  %kwb_c12 = mul nuw nsw i32 {tid_v}, 12\n"
        f"  %kwb_b0 = add nuw nsw i32 64, %kwb_c12\n"
        f"  %kwb_p0 = getelementptr float, ptr addrspace(3) @global_smem, i32 %kwb_b0\n"
        f"  %kwb_v0 = load <4 x float>, ptr addrspace(3) %kwb_p0, align 16\n"
        f"  %kwb_b1 = add nuw nsw i32 68, %kwb_c12\n"
        f"  %kwb_p1 = getelementptr float, ptr addrspace(3) @global_smem, i32 %kwb_b1\n"
        f"  %kwb_v1 = load <4 x float>, ptr addrspace(3) %kwb_p1, align 16\n"
        f"  %kwb_b2 = add nuw nsw i32 72, %kwb_c12\n"
        f"  %kwb_p2 = getelementptr float, ptr addrspace(3) @global_smem, i32 %kwb_b2\n"
        f"  %kwb_v2 = load <4 x float>, ptr addrspace(3) %kwb_p2, align 16\n"
        f"  %kwb_s01 = fadd <4 x float> %kwb_v0, %kwb_v1\n"
        f"  %kwb_s4 = fadd <4 x float> %kwb_s01, %kwb_v2\n"
        f"  %kwb_e0 = extractelement <4 x float> %kwb_s4, i32 0\n"
        f"  %kwb_e1 = extractelement <4 x float> %kwb_s4, i32 1\n"
        f"  %kwb_e2 = extractelement <4 x float> %kwb_s4, i32 2\n"
        f"  %kwb_e3 = extractelement <4 x float> %kwb_s4, i32 3\n"
        f"  %kwb_s0 = fadd float %kwb_e0, %kwb_e1\n"
        f"  %kwb_s1 = fadd float %kwb_e2, %kwb_e3\n"
        f"  %kwb_f = fadd float %kwb_s0, %kwb_s1\n"
        f"  %kwb_a3 = mul i64 {a64_v}, 3\n"
        f"  %kwb_c64 = zext i32 {tid_v} to i64\n"
        f"  %kwb_gi = add i64 %kwb_a3, %kwb_c64\n"
        f"  %kwb_fp = getelementptr float, ptr addrspace(1) %f_true, i64 %kwb_gi\n"
        f"  %kwb_ft = load float, ptr addrspace(1) %kwb_fp, align 4\n"
        f"  %kwb_df = fsub float %kwb_f, %kwb_ft\n"
        f"  %kwb_vo = fmul float %kwb_sc, %kwb_df\n"
        f"  %kwb_vp = getelementptr float, ptr addrspace(1) {v_ptr}, i64 %kwb_gi\n"
        f"  store float %kwb_vo, ptr addrspace(1) %kwb_vp, align 4\n"
        f"  br label %done\ndone:"
    )
    return k4_ir[: m.start()] + new_wb + k4_ir[m.end() :]


# ==============================================================================
# Part 2: Production Emitters (m2, m4, k4_384, k4_128, k2a_12p)
# ==============================================================================

def emit_tr_m2_v12_v19(fn_name: str = "tr_m2_v12") -> Tuple[str, int, int]:
    """768t 23-arg `m2_v12` + bit-exact FP32 patches + `narrow_indices_v2` + `optsize` (`48r/occ=3`, 0B spill)."""
    ir_s, bx, sm = emit_tr_m2_v12(fn_name)
    ir_s = _patch_m2_pa_2grp(ir_s)
    ir_s = _patch_pa_ld4(ir_s)
    ir_s = _patch_m2_sym_ld4(ir_s)
    ir_s = _patch_m2_no_b222_T(ir_s)
    ir_s = _patch_pb2_tri_lut(ir_s, min_hits=1)
    ir_s = _patch_pb1_a2_const8_single(ir_s, 5344, "p2a2")
    ir_s = patch_ir_fp32_wt_and_membar(fn_name, ir_s)
    ir_s = narrow_indices_v2(ir_s)
    ir_s = _set_size_attr(ir_s, "optsize")
    return ir_s, bx, sm


def emit_tr_m4_v12_v19(fn_name: str = "tr_m4_v12_s1", n_ro_str: int = 1) -> Tuple[str, int, int]:
    """768t 30-arg `m4_v12` (`s1`/`s16`) + bit-exact FP32 patches + `drop_un2d` + `narrow_indices_v2` + `optsize` (`60r/occ=2`)."""
    ir_s, bx, sm = emit_tr_m4_v12(fn_name, n_ro_str=n_ro_str)
    ir_s = _patch_m4_pa_2grp(ir_s)
    ir_s = _patch_pa_ld4(ir_s)
    ir_s = _patch_m4_pd2_x1_ld4(ir_s)
    ir_s = _patch_m4_sym_ld4(ir_s)
    ir_s = _patch_m4_no_b222_T(ir_s)
    ir_s = _patch_m4_pb2_w4_post_ld4(ir_s)
    ir_s = _patch_pb2_tri_lut(ir_s, min_hits=1)
    ir_s = _patch_pb1_a2_const8_single(ir_s, 5632, "p4a2")
    ir_s = _patch_drop_un2d(ir_s, min_hits=1)
    ir_s = patch_ir_fp32_wt_and_membar(fn_name, ir_s)
    ir_s = narrow_indices_v2(ir_s)
    ir_s = _set_size_attr(ir_s, "optsize")
    return ir_s, bx, sm


def emit_tr_k4_no_sc_384_v19(fn_name: str = "tr_k4_no_sc_384") -> Tuple[str, int, int]:
    """384t 23-arg `k4_no_sc_384` + 3-thread SIMD `wb` + `narrow_indices_v2`."""
    ir_s, bx, sm = emit_tr_k4_atom_force_v(fn_name, 384, with_scalars=False)
    ir_s = _patch_k4_wb_3t_ld4(ir_s)
    ir_s = patch_ir_fp32_wt_and_membar(fn_name, ir_s)
    ir_s = narrow_indices_v2(ir_s)
    return ir_s, bx, sm


def emit_tr_k4_no_sc_128_v19(fn_name: str = "tr_k4_no_sc_128") -> Tuple[str, int, int]:
    """128t 23-arg 1-pass `E <= 32*N` parallel `k4` (3-thread `wb` built into `emit_tr_k4_no_sc_par`) + `narrow_indices_v2`."""
    ir_s, bx, sm = emit_tr_k4_no_sc_par(fn_name, 128)
    ir_s = patch_ir_fp32_wt_and_membar(fn_name, ir_s)
    ir_s = narrow_indices_v2(ir_s)
    return ir_s, bx, sm


def emit_tr_k2a_warp32_12p_v19(fn_name: str = "tr_k2a_warp32_12p") -> Tuple[str, int, int]:
    """384t 13-arg pure-FP32 12p `k2a` + `narrow_indices_v2` + `optsize` (`67r/occ=4`, 0 TF32)."""
    ir_s, bx, sm = emit_tr_k2a_warp32_12p_v11(fn_name)
    ir_s = patch_ir_fp32_wt_and_membar(fn_name, ir_s)
    ir_s = narrow_indices_v2(ir_s)
    return ir_s, bx, sm


# ==============================================================================
# Part 3: Pure IEEE FP32 Single-Barrier `fma.f.bst4` `k6` (`H=8`, `0` TF32)
# ==============================================================================

def emit_tr_k6_fp32_bst4_h8(fn_name: str = "tr_k6_fp32_bst4_h8") -> Tuple[str, int, int]:
    """256t (`H=8`, `H_st=12`, `15,104 B` SMEM) 0-TF32 pure IEEE FP32 single-barrier `fma.f.bst4` `k6` (`186r/occ=2`)."""
    H = 8
    bx = 256
    nh = 2
    H_st = 12  # 16B aligned & gcd(12, 32) == 4 -> zero 8-lane bank conflicts

    SM_W0    = 0
    SM_RB    = 768
    SM_DRB   = SM_RB + 16 * H_st
    SM_ALPHA = SM_DRB + 16 * H_st
    SM_NBETA = SM_ALPHA + 16 * H_st
    SM_V     = SM_NBETA + 16 * H_st
    SM_VD    = SM_V + 48 * H_st
    SM_SW    = SM_VD + 48 * H_st
    SM_DSW   = SM_SW + 24 * H_st
    SM_BG    = SM_DSW + 24 * H_st
    SM_BDG   = SM_BG + 8 * H_st
    SM_PF    = SM_BDG + 8 * H_st
    smem_bytes = (((SM_PF + H * 36) + 63) & ~63) * 4  # 15,104 B

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float>, <4 x float>, <4 x float>) #1")
    ir.decl("declare <4 x float> @llvm.musa.fma.f.bst4.src12(float, <4 x float>, <4 x float>) #1")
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
    wid = ir.ilshr(tid, "5")
    lane = ir.iand(tid, "31")
    zero = f32_lit(0.0)
    Eh64 = ir.sext64("%E_half")
    st_mask = ir.isub("%n_stripes", "1")
    st_off = ir.imul(ir.zext64(ir.iand(bid, st_mask)), "1232", "i64")
    bH = ir.imul(bid, str(H))

    def st_s_i32(i: str, v: str) -> None:
        p = ir.tmp("si32p")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  store i32 {v}, ptr addrspace(3) {p}, align 4")

    def ld_s_i32(i: str) -> str:
        p = ir.tmp("li32p")
        v = ir.tmp("li32v")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4")
        return v

    def st_s4(base_i: str, v4: List[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = ir.tmp("sp4")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def ld_s4_v(base_i: str) -> str:
        sp = ir.tmp("ls4p")
        v = ir.tmp("ls4v")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
        return v

    def bst4_012(a4: str, b4: str, c4: str) -> str:
        r = ir.tmp("b4")
        ir.emit(f"  {r} = call <4 x float> @llvm.musa.fma.f.bst4.src012(<4 x float> {a4}, <4 x float> {b4}, <4 x float> {c4})")
        return r

    def bst4_12(sa: str, b4: str, c4: str) -> str:
        r = ir.tmp("b4s")
        ir.emit(f"  {r} = call <4 x float> @llvm.musa.fma.f.bst4.src12(float {sa}, <4 x float> {b4}, <4 x float> {c4})")
        return r

    def hsum4(v4: str) -> str:
        es = []
        for k in range(4):
            e = ir.tmp("he")
            ir.emit(f"  {e} = extractelement <4 x float> {v4}, i32 {k}")
            es.append(e)
        return ir.fadd(ir.fadd(es[0], es[1]), ir.fadd(es[2], es[3]))

    def ld_gh8(idx64: str) -> List[str]:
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

    # Stage 1+2 fused (1 warp = 1 half-edge); idle lanes 16..31 preload W0[16..783] -> SMEM[0..767]
    hl = wid
    h = ir.iadd(bH, hl)
    pfb = ir.iadd(str(SM_PF), ir.imul(hl, "36"))
    ir.emit(f"  br i1 {ir.icmp('uge', lane, '16')}, label %pl_w0_c, label %w12_chk\npl_w0_c:")
    lt_i = ir.iadd(ir.ishl(hl, "4"), ir.isub(lane, "16"))
    t4a = ir.ishl(lt_i, "2")
    st_s4(t4a, ir.ld_g4("%theta", ir.iadd("16", ir.zext64(t4a), "i64")))
    ir.emit(f"  br i1 {ir.icmp('ult', lt_i, '64')}, label %pl_w0_b, label %w12_chk\npl_w0_b:")
    t4b = ir.iadd("512", t4a)
    st_s4(t4b, ir.ld_g4("%theta", ir.iadd("16", ir.zext64(t4b), "i64")))
    ir.emit("  br label %w12_chk\nw12_chk:")

    ir.emit(f"  br i1 {ir.icmp('slt', h, '%E_half')}, label %w12_val, label %w12_z\nw12_val:")
    h64 = ir.sext64(h)
    hec_row = ir.imul(h64, "48", "i64")
    hech_row = ir.imul(h64, "192", "i64")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '16')}, label %s1_act, label %s1_mrg\ns1_act:")
    is_s1 = ir.icmp("uge", lane, "8")
    o = ir.iand(lane, "7")
    o64 = ir.zext64(o)

    rb_v1 = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_RBF), ir.zext64(lane), "i64"), "i64"))
    drb_v1 = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DRBF), ir.zext64(lane), "i64"), "i64"))
    rh_v = ir.ld_g("%he_r", h64)
    fk_v = ir.ld_g("%theta", ir.zext64(lane))
    inv_fk = ir.frcp(ir.sel(ir.fcmp("oeq", fk_v, zero), f32_lit(1.0), fk_v))
    t_off = ir.iadd(ir.imul(lane, str(H_st)), hl)
    ir.st_s(ir.iadd(str(SM_RB), t_off), rb_v1)
    ir.st_s(ir.iadd(str(SM_DRB), t_off), drb_v1)
    ir.st_s(ir.iadd(str(SM_ALPHA), t_off), ir.fmul(ir.fma(rh_v, drb_v1, rb_v1), inv_fk))
    ir.st_s(ir.iadd(str(SM_NBETA), t_off), ir.fneg(ir.fmul(fk_v, ir.fmul(rh_v, rb_v1))))

    e1_i = ir.ld_g("%he_e1", h64, "i32", 4)
    ir.emit(f"  br i1 {ir.iand(is_s1, ir.icmp('slt', e1_i, '0'), 'i1')}, label %s1_sz, label %s1_go\ns1_go:")
    s0_64 = ir.sext64(ir.ld_g("%he_src", h64, "i32", 4))
    d0_64 = ir.sext64(ir.ld_g("%he_dst", h64, "i32", 4))
    s3_0, d3_0 = ir.imul(s0_64, "3", "i64"), ir.imul(d0_64, "3", "i64")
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

    s3l = f32_lit(S3)
    nr_dot = ir.fneg(r_dot)
    udx0 = ir.fmul(ir.fma(nr_dot, ux0, dvx), inv_r)
    udy0 = ir.fmul(ir.fma(nr_dot, uy0, dvy), inv_r)
    udz0 = ir.fmul(ir.fma(nr_dot, uz0, dvz), inv_r)
    sgn = ir.sel(is_s1, f32_lit(-1.0), f32_lit(1.0))
    is_o4 = ir.icmp("ult", o, "4")
    oc = ir.iand(o, "3")
    hi4 = ir.icmp("uge", o, "4")
    eh2, eh3, eh4 = ir.imul("2", Eh64, "i64"), ir.imul("3", Eh64, "i64"), ir.imul("4", Eh64, "i64")
    b2_0 = ir.ld_g("%he_b2", h64)
    b2_1 = ir.ld_g("%he_b2", ir.iadd(Eh64, h64, "i64"))
    b2_2 = ir.ld_g("%he_b2", ir.iadd(eh2, h64, "i64"))
    b2_3 = ir.ld_g("%he_b2", ir.iadd(eh3, h64, "i64"))
    b2_4 = ir.ld_g("%he_b2", ir.iadd(eh4, h64, "i64"))
    db2_0 = ir.fmul(s3l, ir.fma(udx0, uy0, ir.fmul(ux0, udy0)))
    db2_1 = ir.fmul(s3l, ir.fma(udy0, uz0, ir.fmul(uy0, udz0)))
    db2_2 = ir.fmul(f32_lit(3.0), ir.fmul(uz0, udz0))
    db2_3 = ir.fmul(s3l, ir.fma(udx0, uz0, ir.fmul(ux0, udz0)))
    db2_4 = ir.fmul(s3l, ir.fsub(ir.fmul(ux0, udx0), ir.fmul(uy0, udy0)))
    ang_terms = [
        (ir.sel(hi4, "24", "8",  "i32"), ir.sel(hi4, b2_1, ir.fmul(sgn, ux0)), ir.sel(hi4, db2_1, ir.fmul(sgn, udx0))),
        (ir.sel(hi4, "28", "12", "i32"), ir.sel(hi4, b2_2, ir.fmul(sgn, uy0)), ir.sel(hi4, db2_2, ir.fmul(sgn, udy0))),
        (ir.sel(hi4, "32", "16", "i32"), ir.sel(hi4, b2_3, ir.fmul(sgn, uz0)), ir.sel(hi4, db2_3, ir.fmul(sgn, udz0))),
        (ir.sel(hi4, "36", "20", "i32"), ir.sel(hi4, b2_4, b2_0),              ir.sel(hi4, db2_4, db2_0)),
    ]
    Ae, Be = zero, zero
    for kt, (ch_b, bv, bdv) in enumerate(ang_terms):
        ci_off = ir.iadd(du40, ir.zext64(ir.iadd(ch_b, oc)), "i64")
        bmv = ir.ld_g("%bm", ci_off)
        bmdv = ir.ld_g("%bmd", ci_off)
        Ae = ir.fma(bmdv, bdv, ir.fmul(bmv, bv)) if kt == 0 else ir.fma(bmdv, bdv, ir.fma(bmv, bv, Ae))
        Be = ir.fmul(bmdv, bv) if kt == 0 else ir.fma(bmdv, bv, Be)
    Ae_tot = ir.fadd(Ae, ir.shfl_xor_f32(Ae, 4))
    Be_tot = ir.fadd(Be, ir.shfl_xor_f32(Be, 4))
    bphi_a = ir.fma(chi_dot, Be_tot, ir.fma(chi, Ae_tot, bphi0))
    bphid_a = ir.fma(chi, Be_tot, bphid0)
    bphi = ir.sel(is_o4, bphi_a, bphi0)
    bphid = ir.sel(is_o4, bphid_a, bphid0)

    cpr = ir.fma(bphid, chi_dot, ir.fmul(bphi, chi))
    cdu = ir.fmul(bphid, ir.fmul(chi, r_dot))
    p_use = ir.sel(is_s1, ir.ld_g("%he_p1", h64, "i32", 4), ir.ld_g("%he_p0", h64, "i32", 4), "i32")
    sc = ir.ld_g("%pf", ir.zext64(ir.iadd(ir.ishl(p_use, "3"), o)))
    bg_g, bdg_g = ir.fmul(cpr, sc), ir.fmul(cdu, sc)
    gv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_G), o64, "i64"), "i64"))
    dgv = ir.ld_g("%hec", ir.iadd(hec_row, ir.iadd(str(HEC_DG), o64, "i64"), "i64"))
    pf_off = ir.iadd(pfb, ir.iadd(ir.sel(is_s1, "20", "4", "i32"), o))
    ir.st_s(pf_off, ir.fma(cpr, gv, ir.fmul(cdu, dgv)))
    ir.st_s(ir.iadd(pf_off, "8"), cpr)
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_stp, label %s1_mrg\ns1_stp:")
    st_s_i32(ir.iadd(pfb, ir.sel(is_s1, "1", "0", "i32")), p_use)
    ir.emit("  br label %s1_mrg\ns1_sz:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_szp, label %s1_mrg\ns1_szp:")
    st_s_i32(ir.iadd(pfb, "1"), "-1")
    ir.emit("  br label %s1_mrg\ns1_mrg:")

    bg_v, bdg_v = ir.tmp("bgv"), ir.tmp("bdgv")
    ir.emit(
        f"  {bg_v} = phi float [ {zero}, %w12_val ], [ {bg_g}, %s1_go ], [ {bg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ]\n"
        f"  {bdg_v} = phi float [ {zero}, %w12_val ], [ {bdg_g}, %s1_go ], [ {bdg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ]"
    )
    bg_s = ir.fadd(bg_v, ir.shfl_xor_f32(bg_v, 8))
    bdg_s = ir.fadd(bdg_v, ir.shfl_xor_f32(bdg_v, 8))
    bg_arr = [ir.shfl_idx_f32(bg_s, str(oi)) for oi in range(8)]
    bdg_arr = [ir.shfl_idx_f32(bdg_s, str(oi)) for oi in range(8)]

    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %st_bg, label %s2_go_chk\nst_bg:")
    bg_off = ir.iadd(ir.imul(lane, str(H_st)), hl)
    ir.st_s(ir.iadd(str(SM_BG), bg_off), bg_s)
    ir.st_s(ir.iadd(str(SM_BDG), bg_off), bdg_s)
    ir.emit("  br label %s2_go_chk\ns2_go_chk:")

    ir.emit(f"  br i1 {ir.icmp('ult', lane, '24')}, label %s2_go, label %s12_sync\ns2_go:")
    ch2_64 = ir.zext64(lane)
    w1_goff = ir.iadd("784", ir.ishl(ch2_64, "3", "i64"), "i64")
    w1_8 = ir.ld_g4("%theta", w1_goff) + ir.ld_g4("%theta", ir.iadd(w1_goff, "4", "i64"))
    bsw, bdsw = zero, zero
    for oi in range(8):
        bsw = ir.fma(bg_arr[oi], w1_8[oi], bsw)
        bdsw = ir.fma(bdg_arr[oi], w1_8[oi], bdsw)
    sw2, dsw2, ca1, ca2, cb1, cb2 = ld_gh8(ir.iadd(hech_row, ir.ishl(ch2_64, "3", "i64"), "i64"))
    ch_off = ir.iadd(ir.imul(lane, str(H_st)), hl)
    ch_off24 = ir.iadd(ch_off, str(24 * H_st))
    ir.st_s(ir.iadd(str(SM_SW), ch_off), sw2)
    ir.st_s(ir.iadd(str(SM_DSW), ch_off), dsw2)
    ir.st_s(ir.iadd(str(SM_V), ch_off), ir.fma(bdsw, ca2, ir.fmul(bsw, ca1)))
    ir.st_s(ir.iadd(str(SM_V), ch_off24), ir.fma(bdsw, cb2, ir.fmul(bsw, cb1)))
    ir.st_s(ir.iadd(str(SM_VD), ch_off), ir.fmul(bdsw, ca1))
    ir.st_s(ir.iadd(str(SM_VD), ch_off24), ir.fmul(bdsw, cb1))
    ir.emit("  br label %s12_sync")

    ir.emit("w12_z:")
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '24')}, label %wz24, label %s12_sync\nwz24:")
    ch_oz = ir.iadd(ir.imul(lane, str(H_st)), hl)
    ch_oz24 = ir.iadd(ch_oz, str(24 * H_st))
    ir.st_s(ir.iadd(str(SM_SW), ch_oz), zero)
    ir.st_s(ir.iadd(str(SM_DSW), ch_oz), zero)
    ir.st_s(ir.iadd(str(SM_V), ch_oz), zero)
    ir.st_s(ir.iadd(str(SM_V), ch_oz24), zero)
    ir.st_s(ir.iadd(str(SM_VD), ch_oz), zero)
    ir.st_s(ir.iadd(str(SM_VD), ch_oz24), zero)
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '16')}, label %wz16, label %s12_sync\nwz16:")
    ir.st_s(ir.iadd(str(SM_RB), ch_oz), zero)
    ir.st_s(ir.iadd(str(SM_DRB), ch_oz), zero)
    ir.st_s(ir.iadd(str(SM_ALPHA), ch_oz), zero)
    ir.st_s(ir.iadd(str(SM_NBETA), ch_oz), zero)
    ir.emit(f"  br i1 {ir.icmp('ult', lane, '8')}, label %wz8, label %s12_sync\nwz8:")
    ir.st_s(ir.iadd(str(SM_BG), ch_oz), zero)
    ir.st_s(ir.iadd(str(SM_BDG), ch_oz), zero)
    ir.emit(f"  br i1 {ir.icmp('eq', lane, '0')}, label %wz0, label %s12_sync\nwz0:")
    st_s_i32(pfb, "-1")
    st_s_i32(ir.iadd(pfb, "1"), "-1")
    ir.emit("  br label %s12_sync\ns12_sync:")
    ir.syncthreads()

    # Stage 3: tid 0..127 -> W0+df (ncol=6, c_step=8), tid 128..223 -> W1 (2 rows/t), tid 224..255 -> pf3
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %s3_w0df, label %s3_c1\ns3_w0df:")
    r_w0 = ir.ilshr(tid, "3")
    c0_w0 = ir.iand(tid, "7")
    r_hst = ir.imul(r_w0, str(H_st))
    r_48 = ir.imul(r_w0, "48")
    c_list = [c0_w0 if j == 0 else ir.iadd(c0_w0, str(j * 8)) for j in range(6)]
    c_hst = [ir.imul(cv, str(H_st)) for cv in c_list]
    w0_s = [ir.ld_s(ir.iadd(r_48, cv)) for cv in c_list]
    w0_acc = ["zeroinitializer"] * 6
    df_acc = "zeroinitializer"
    for u in range(nh):
        u4 = u * 4
        rb_u = ld_s4_v(ir.iadd(str(SM_RB + u4), r_hst))
        drb_u = ld_s4_v(ir.iadd(str(SM_DRB + u4), r_hst))
        sv_u = "zeroinitializer"
        svd_u = "zeroinitializer"
        for j in range(6):
            vv = ld_s4_v(ir.iadd(str(SM_V + u4), c_hst[j]))
            vdv = ld_s4_v(ir.iadd(str(SM_VD + u4), c_hst[j]))
            w0_acc[j] = bst4_012(rb_u, vv, w0_acc[j])
            w0_acc[j] = bst4_012(drb_u, vdv, w0_acc[j])
            sv_u = bst4_12(w0_s[j], vv, sv_u)
            svd_u = bst4_12(w0_s[j], vdv, svd_u)
        al_u = ld_s4_v(ir.iadd(str(SM_ALPHA + u4), r_hst))
        nb_u = ld_s4_v(ir.iadd(str(SM_NBETA + u4), r_hst))
        df_acc = bst4_012(al_u, sv_u, df_acc)
        df_acc = bst4_012(nb_u, svd_u, df_acc)

    r_48_64 = ir.imul(ir.zext64(r_w0), "48", "i64")
    for j in range(6):
        g_off = ir.iadd("16", ir.iadd(r_48_64, ir.zext64(c_list[j]), "i64"), "i64")
        atomic_fadd_rad(g_off, hsum4(w0_acc[j]))

    df_s = hsum4(df_acc)
    df_s = ir.fadd(df_s, ir.shfl_xor_f32(df_s, 1))
    df_s = ir.fadd(df_s, ir.shfl_xor_f32(df_s, 2))
    df_s = ir.fadd(df_s, ir.shfl_xor_f32(df_s, 4))
    ir.emit(f"  br i1 {ir.icmp('eq', c0_w0, '0')}, label %s3_df_st, label %done\ns3_df_st:")
    atomic_fadd_rad(ir.zext64(r_w0), df_s)
    ir.emit("  br label %done\ns3_c1:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '224')}, label %s3_w1, label %s3_pf_chk\ns3_w1:")
    tw1 = ir.isub(tid, "128")
    r1_0, o1 = ir.ilshr(tw1, "3"), ir.iand(tw1, "7")
    o1_hst = ir.imul(o1, str(H_st))
    r1_list = [r1_0, ir.iadd(r1_0, "12")]
    r1_hst = [ir.imul(rv, str(H_st)) for rv in r1_list]
    w1_acc = ["zeroinitializer", "zeroinitializer"]
    for u in range(nh):
        u4 = u * 4
        bg_u = ld_s4_v(ir.iadd(str(SM_BG + u4), o1_hst))
        bdg_u = ld_s4_v(ir.iadd(str(SM_BDG + u4), o1_hst))
        for j in range(2):
            sw_u = ld_s4_v(ir.iadd(str(SM_SW + u4), r1_hst[j]))
            dsw_u = ld_s4_v(ir.iadd(str(SM_DSW + u4), r1_hst[j]))
            w1_acc[j] = bst4_012(sw_u, bg_u, w1_acc[j])
            w1_acc[j] = bst4_012(dsw_u, bdg_u, w1_acc[j])
    o1_64 = ir.zext64(o1)
    for j in range(2):
        idx_w1 = ir.iadd("784", ir.iadd(ir.ishl(ir.zext64(r1_list[j]), "3", "i64"), o1_64, "i64"), "i64")
        atomic_fadd_rad(idx_w1, hsum4(w1_acc[j]))
    ir.emit("  br label %done\ns3_pf_chk:")

    t_pf = ir.isub(tid, "224")
    p8, p16 = ir.ishl("%P", "3"), ir.ishl("%P", "4")
    ir.emit("  br label %pf_lp\npf_lp:")
    idx_p, idx_n = ir.tmp("pfi"), ir.tmp("pfn")
    ir.emit(f"  {idx_p} = phi i32 [ {t_pf}, %s3_pf_chk ], [ {idx_n}, %pf_nx ]")
    ir.emit(f"  br i1 {ir.icmp('slt', idx_p, p16)}, label %pf_b, label %done\npf_b:")
    is_sh = ir.icmp("sge", idx_p, p8)
    rem = ir.sel(is_sh, ir.isub(idx_p, p8), idx_p, "i32")
    p_t, o_t = ir.ilshr(rem, "3"), ir.iand(rem, "7")
    off_p0 = ir.iadd(ir.sel(is_sh, "12", "4", "i32"), o_t)
    off_p1 = ir.iadd(ir.sel(is_sh, "28", "20", "i32"), o_t)
    pf_acc = zero
    for u in range(H):
        hbp = SM_PF + u * 36
        m0p = ir.icmp("eq", ld_s_i32(str(hbp)), p_t)
        m1p = ir.icmp("eq", ld_s_i32(str(hbp + 1)), p_t)
        v0p = ir.sel(m0p, ir.ld_s(ir.iadd(str(hbp), off_p0)), zero)
        v1p = ir.sel(m1p, ir.ld_s(ir.iadd(str(hbp), off_p1)), zero)
        pf_acc = ir.fadd(pf_acc, ir.fadd(v0p, v1p))
    ir.emit(f"  br i1 {ir.fcmp('one', pf_acc, zero)}, label %pf_st, label %pf_nx\npf_st:")
    atomic_fadd_rad(ir.iadd("976", ir.zext64(ir.iadd(ir.sel(is_sh, "128", "0", "i32"), rem)), "i64"), pf_acc)
    ir.emit("  br label %pf_nx\npf_nx:")
    ir.emit(f"  {idx_n} = add nuw nsw i32 {idx_p}, 32\n  br label %pf_lp\ndone:")
    ir.end_kernel()

    ir_s = ir.finish()
    ir_s = patch_ir_fp32_wt_and_membar(fn_name, ir_s)
    ir_s = narrow_indices_v2(ir_s)
    return ir_s, bx, smem_bytes


# ==============================================================================
# Part 4: 56-SM Split `tr_k57_v19_k2_split56` (`K=2, n_ro=1`, FP32 `%wT` `<4xf32>`)
# ==============================================================================

def _patch_k7_b0_k2_v19_pfab_p0pf(k7_b0: str, k7_sm_bytes: int) -> Tuple[str, int]:
    s = k7_b0
    tid = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", s).group(1)
    sm_pf_a = ((k7_sm_bytes // 4) + 3) & ~3
    sm_pf_b = sm_pf_a + 192
    new_sm_bytes = (((sm_pf_b + 192) + 63) & ~63) * 4
    assert new_sm_bytes <= 65536

    m_sw = re.search(r"(ld_sw:\n)(.*?)(  br label %ld_te_c\nld_te_c:)", s, re.S)
    assert m_sw
    sw4 = re.search(r"  (%\S+) = shl (?:nuw )?(?:nsw )?i32 %\S+, 2", m_sw.group(2)).group(1)
    sub_ab = MtgpuIR("plab_k2")
    sub_ab.begin_kernel("plab_k2", [], maxntidx=1024)
    sub_ab._id = 830000
    sw4_64 = sub_ab.zext64(sw4)
    for pf_off, sm_off in ((PF_OFF_A, sm_pf_a), (PF_OFF_B, sm_pf_b)):
        v4 = sub_ab.ld_g4("%pf", sub_ab.iadd(str(pf_off), sw4_64, "i64"))
        t = "undef"
        for k in range(4):
            nt = sub_ab.tmp("v4")
            sub_ab.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = sub_ab.tmp("sp")
        sub_ab.emit(
            f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {sub_ab.iadd(str(sm_off), sw4)}\n"
            f"  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16"
        )
    sub_ab.end_kernel()
    ab_snip = sub_ab.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    s = s[: m_sw.start(3)] + ab_snip + s[m_sw.start(3) :]

    i_bh = s.index("bh_b:\n")
    i_w1c = s.index("w1_c:\n", i_bh)
    bh_seg = s[i_bh:i_w1c]
    bh_seg, na = re.subn(
        rf"  %\S+ = add (?:nuw )?(?:nsw )?i64 {PF_OFF_A}, %\S+\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %pf, i64 %\S+\n"
        r"  (%\S+) = load float, ptr addrspace\(1\) \1, align 4",
        f"  %sma_i = add nuw nsw i32 {sm_pf_a}, {tid}\n"
        f"  %sma_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %sma_i\n"
        r"  \2 = load float, ptr addrspace(3) %sma_p, align 4",
        bh_seg, count=1,
    )
    bh_seg, nb = re.subn(
        rf"  %\S+ = add (?:nuw )?(?:nsw )?i64 {PF_OFF_B}, %\S+\n"
        r"  (%\S+) = getelementptr float, ptr addrspace\(1\) %pf, i64 %\S+\n"
        r"  (%\S+) = load float, ptr addrspace\(1\) \1, align 4",
        f"  %smb_i = add nuw nsw i32 {sm_pf_b}, {tid}\n"
        f"  %smb_p = getelementptr float, ptr addrspace(3) @global_smem, i32 %smb_i\n"
        r"  \2 = load float, ptr addrspace(3) %smb_p, align 4",
        bh_seg, count=1,
    )
    assert na == 1 and nb == 1
    s = s[:i_bh] + bh_seg + s[i_w1c:]

    i_pf = s.index("p0_pf:\n")
    i_s1 = s.index("s1_sync:\n", i_pf)
    sub = MtgpuIR("p0pf_k2")
    sub.decl("declare float @llvm.fma.f32(float, float, float) #1")
    sub.begin_kernel("p0pf_k2", [], maxntidx=1024)
    sub._id = 840000
    zero = f32_lit(0.0)
    z4 = [zero, zero, zero, zero]

    def st_g4(ptr: str, idx64: str, v4: List[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = sub.tmp("gv")
            sub.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        gp = sub.tmp("gp")
        sub.emit(f"  {gp} = getelementptr float, ptr addrspace(1) {ptr}, i64 {idx64}\n  store <4 x float> {t}, ptr addrspace(1) {gp}, align 16")

    def st_s4(base_i: str, v4: List[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = sub.tmp("sv")
            sub.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = sub.tmp("sp")
        sub.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def shfl_sum8(v: str) -> str:
        v = sub.fadd(v, sub.shfl_xor_f32(v, 1))
        v = sub.fadd(v, sub.shfl_xor_f32(v, 2))
        return sub.fadd(v, sub.shfl_xor_f32(v, 4))

    sub.emit("p0_pf:")
    tp = sub.isub(tid, "768")
    sub.emit(f"  br i1 {sub.icmp('ult', tp, '128')}, label %p0_act, label %s1_sync\np0_act:")
    g, l8 = sub.ilshr(tp, "3"), sub.iand(tp, "7")
    bp_hi = sub.icmp("uge", g, "8")
    g_loc = sub.sel(bp_hi, sub.isub(g, "8"), g, "i32")
    bp_loc4 = sub.ishl(g_loc, "2")
    is_l0 = sub.icmp("eq", l8, "0")
    sub.emit(f"  br i1 {is_l0}, label %htv_ld, label %htv_m\nhtv_ld:")
    tv_ld = sub.ld_g4(
        "%pf",
        sub.iadd(sub.sel(bp_hi, str(PF_OFF_T1), str(PF_OFF_T0), "i64"), sub.zext64(bp_loc4), "i64"),
    )
    sub.emit("  br label %htv_m\nhtv_m:")
    tv4 = []
    for k in range(4):
        p = sub.tmp(f"tvp{k}")
        sub.emit(f"  {p} = phi float [ {tv_ld[k]}, %htv_ld ], [ {zero}, %p0_act ]")
        tv4.append(p)
    s_ok = sub.icmp("slt", l8, "%n_stripes")
    sub.emit(f"  br i1 {s_ok}, label %p0_ld, label %p0_mr\np0_ld:")
    rad_base = sub.sel(bp_hi, "1104", "976", "i32")
    rad_i64 = sub.zext64(sub.iadd(sub.iadd(rad_base, bp_loc4), sub.imul(l8, "1232")))
    v4_ld = sub.ld_g4("%rad_acc", rad_i64)
    st_g4("%rad_acc", rad_i64, z4)
    sub.emit("  br label %p0_mr\np0_mr:")
    v4_p = []
    for k in range(4):
        vp = sub.tmp(f"vp{k}")
        sub.emit(f"  {vp} = phi float [ {v4_ld[k]}, %p0_ld ], [ {zero}, %htv_m ]")
        v4_p.append(vp)
    bp4 = [shfl_sum8(v4_p[k]) for k in range(4)]
    sub.emit(f"  br i1 {is_l0}, label %p0_stbp, label %s1_sync\np0_stbp:")
    st_s4(sub.iadd(sub.sel(bp_hi, "2720", "2592", "i32"), bp_loc4), bp4)
    bp_p, bp_c4 = sub.ilshr(bp_loc4, "3"), sub.iand(bp_loc4, "7")
    bl4 = [
        sub.fmul(sub.fmul(f32_lit(0.1), bp4[k]), sub.fma(sub.fneg(tv4[k]), tv4[k], f32_lit(1.0)))
        for k in range(4)
    ]
    st_s4(sub.iadd(sub.ishl(bp_p, "4"), sub.iadd(sub.sel(bp_hi, "8", "0", "i32"), bp_c4)), bl4)
    sub.emit("  br label %s1_sync")
    sub.end_kernel()
    pf_snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"
    return s[:i_pf] + pf_snip + s[i_s1:], new_sm_bytes


def _prepare_k5m_1024_fp32_wt4() -> Tuple[str, int]:
    k5m_ir, _, sm_m = _emit_tr_k5c_tc_v2("tr_k5m_tmp", sp_k=16, pad_a=17)
    tid_m = re.search(r"  (%\S+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)", k5m_ir).group(1)
    m_sm = re.search(r"sm_s:\n  tail call void @llvm\.musa\.syncthreads\.lm\(\)\n", k5m_ir)
    assert m_sm
    i_sm = m_sm.end()
    tail = k5m_ir[i_sm:]

    m_fb = re.search(
        r"  (%\S+) = select i1 (%\S+), i32 " + str(WTH_W1) + r", i32 " + str(WTH_W2) + r"\n"
        r"  (%\S+) = select i1 (%\S+), i32 " + str(WTH_W0) + r", i32 \1\n",
        tail,
    )
    assert m_fb
    is_w1, is_w0 = m_fb.group(2), m_fb.group(4)

    m_rc = re.search(
        r"  %\S+ = lshr i32 " + re.escape(tid_m) + r", 5\n"
        r"  %\S+ = and i32 " + re.escape(tid_m) + r", 31\n"
        r"  (%\S+) = add i32 (%\S+), %\S+\n"
        r"  (%\S+) = add i32 (%\S+), %\S+\n",
        tail,
    )
    assert m_rc
    r_base, c_base = m_rc.group(2), m_rc.group(4)

    m_ok = re.search(r"  (%\S+) = icmp slt i32 " + re.escape(m_rc.group(1)) + r", (%\S+)\n", tail)
    assert m_ok
    R_max = m_ok.group(2)

    m_hv = re.search(r"  (%\S+) = fptrunc float (%\S+) to half\n", tail)
    assert m_hv
    th_v = m_hv.group(2)
    i_hv = tail.index(m_hv.group(0))
    i_done = tail.index("done:\n", i_hv)

    pre_hv = tail[:i_hv]
    i_ty = pre_hv.index(f"  {m_rc.group(0).splitlines()[0].strip()}")
    base_sel_blk = pre_hv[:i_ty]
    lo_work_blk = pre_hv[i_ty:]

    fwd_base = m_fb.group(3)
    m_tb = re.search(
        r"  (%\S+) = select i1 " + re.escape(is_w1) + r", i32 " + str(WTH_W1T) + r", i32 " + str(WTH_W2T) + r"\n"
        r"  (%\S+) = select i1 " + re.escape(is_w0) + r", i32 " + str(WTH_W0T) + r", i32 \1\n",
        base_sel_blk,
    )
    assert m_tb
    trn_base = m_tb.group(2)

    sub = MtgpuIR("k5m_wt4")
    sub.begin_kernel("k5m_wt4", [], maxntidx=1024)
    sub._id = 850000
    zero = f32_lit(0.0)
    sub.st_s(sub.iadd("8192", tid_m), th_v)
    sub.emit("  br label %wt_sync\nad_z_0:")
    sub.st_s(sub.iadd("8192", tid_m), zero)
    sub.emit("  br label %wt_sync\nwt_sync:")
    sub.syncthreads()

    sub.emit(f"  br i1 {sub.icmp('ult', tid_m, '128')}, label %wt_fwd_c, label %wt_trn_chk\nwt_fwd_c:")
    r4 = sub.ishl(sub.ilshr(tid_m, "5"), "2")
    tx_f = sub.iand(tid_m, "31")
    row_g = sub.iadd(r_base, r4)
    sub.emit(f"  br i1 {sub.icmp('slt', row_g, R_max)}, label %wt_fwd_go, label %done\nwt_fwd_go:")
    col_f = sub.iadd(c_base, tx_f)
    sm_f0 = sub.iadd("8192", sub.iadd(sub.ishl(r4, "5"), tx_f))
    fv = [sub.ld_s(sm_f0 if k == 0 else sub.iadd(sm_f0, str(k * 32))) for k in range(4)]
    vec_f = "undef"
    for k in range(4):
        nt = sub.tmp("vf")
        sub.emit(f"  {nt} = insertelement <4 x float> {vec_f}, float {fv[k]}, i32 {k}")
        vec_f = nt
    fl = sub.ior(sub.ishl(sub.iand(col_f, "3"), "3"), sub.iand(sub.ilshr(row_g, "2"), "7"), "i32")
    floc = sub.iadd(
        sub.iadd(sub.imul(sub.ilshr(col_f, "2"), "384"), sub.ishl(sub.ilshr(row_g, "5"), "7")),
        sub.ishl(fl, "2"),
    )
    pf4 = sub.tmp("pwf4")
    sub.emit(
        f"  {pf4} = getelementptr float, ptr addrspace(1) %wT, i64 {sub.zext64(sub.iadd(fwd_base, floc))}\n"
        f"  store <4 x float> {vec_f}, ptr addrspace(1) {pf4}, align 16\n"
        f"  br label %done"
    )

    sub.emit("wt_trn_chk:")
    sub.emit(f"  br i1 {sub.icmp('ult', tid_m, '256')}, label %wt_trn_c, label %done\nwt_trn_c:")
    t2 = sub.isub(tid_m, "128")
    ty_t, c4_t = sub.ilshr(t2, "3"), sub.ishl(sub.iand(t2, "7"), "2")
    row_t = sub.iadd(r_base, ty_t)
    sub.emit(f"  br i1 {sub.icmp('slt', row_t, R_max)}, label %wt_trn_go, label %done\nwt_trn_go:")
    col_g = sub.iadd(c_base, c4_t)
    sm_t = sub.iadd("8192", sub.iadd(sub.ishl(ty_t, "5"), c4_t))
    ps4, vt4 = sub.tmp("pst4"), sub.tmp("vt4")
    sub.emit(
        f"  {ps4} = getelementptr float, ptr addrspace(3) @global_smem, i32 {sm_t}\n"
        f"  {vt4} = load <4 x float>, ptr addrspace(3) {ps4}, align 16"
    )
    tl = sub.ior(sub.ishl(sub.iand(row_t, "3"), "3"), sub.iand(sub.ilshr(col_g, "2"), "7"), "i32")
    tloc = sub.iadd(
        sub.iadd(sub.imul(sub.ilshr(row_t, "2"), "384"), sub.ishl(sub.ilshr(col_g, "5"), "7")),
        sub.ishl(tl, "2"),
    )
    pt4 = sub.tmp("pwt4")
    sub.emit(
        f"  {pt4} = getelementptr float, ptr addrspace(1) %wT, i64 {sub.zext64(sub.iadd(trn_base, tloc))}\n"
        f"  store <4 x float> {vt4}, ptr addrspace(1) {pt4}, align 16\n"
        f"  br label %done"
    )
    sub.end_kernel()
    wt_snip = sub.finish().split("entry:\n")[1].split("\n  ret void")[0] + "\n"

    new_tail = (
        base_sel_blk
        + f"  %k5m_lo = icmp ult i32 {tid_m}, 512\n"
        + "  br i1 %k5m_lo, label %sm_lo, label %wt_sync\n"
        + "sm_lo:\n"
        + lo_work_blk
        + wt_snip
        + tail[i_done:]
    )
    out = (k5m_ir[:i_sm] + new_tail).replace('!"maxntidx", i32 512', '!"maxntidx", i32 1024')
    assert "fptrunc float" not in out, "dead fptrunc remained in k5m_fp32_wt4!"
    return out, sm_m


def emit_tr_k57_v19_k2_split56(fn_name: str = "tr_k57_v19_k2_split56") -> Tuple[str, int, int]:
    """56-block 1024t 24-arg `k57` (`K=2, n_ro=1`, `52,480 B` SMEM, `89r/occ=1`, 0B spill, 0 dead `fptrunc`):
      - `bid=0`: `k7_b0` (`unroll_te=True`, `pf2_bst4_ks4`, `PF_A/B` SMEM preload, 1-pass `128t shfl_sum8` dynamic `n_stripes`).
      - `bid=1, 55`: `k7_b1_split(n_ro_str=1)` (wakes idle 56th SM).
      - `bid=2..52`: `k5m_fp32_wt4` (1024t, SMEM-coalesced `<4 x float>` FP32 `%wT` writeback, 0 `fptrunc`).
      - `bid=53..54`: `k5v_f4`.
    """
    k7_ir, k7_sm0 = _build_k7_v10_ir(2, 1, unroll_te=True)
    k7_b0 = _patch_k7_pf2_bst4_ks4(k7_ir, 2)
    k7_b0 = re.sub(
        r"  %\S+ = icmp eq i32 %\S+, 0\n  br i1 %\S+, label %b0_start, label %b1_go\nb1_go:\n.*?b0_start:\n",
        "  br label %b0_start\nb0_start:\n",
        k7_b0, count=1, flags=re.S,
    )
    k7_b0, k7_sm = _patch_k7_b0_k2_v19_pfab_p0pf(k7_b0, k7_sm0)
    b1_ir = _emit_k7_b1_split("tr_b1s_tmp", n_ro_str=1)
    k5m_ir, sm_m = _prepare_k5m_1024_fp32_wt4()
    k5v_ir = _emit_tr_k5v_f4("tr_k5v_tmp")

    d7, b7 = _extract_body_and_decls(k7_b0, "tr_k7_tmp", "k7", "%bid")
    db1, bb1 = _extract_body_and_decls(b1_ir, "tr_b1s_tmp", "b1s", "%b1_id")
    d5m, b5m = _extract_body_and_decls(k5m_ir, "tr_k5m_tmp", "k5m", "%k5_bid")
    d5v, b5v = _extract_body_and_decls(k5v_ir, "tr_k5v_tmp", "k5v", "%k5v_bid")
    b7 = [re.sub(r"%K\b", "2", ln) for ln in b7]
    all_decls = sorted(d7 | db1 | d5m | d5v | {"declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1"})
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
        "  %is_b0 = icmp eq i32 %bid, 0",
        "  br i1 %is_b0, label %k7_entry, label %chk_b1",
        "chk_b1:",
        "  %is_b1a = icmp eq i32 %bid, 1",
        "  %is_b1b = icmp eq i32 %bid, 55",
        "  %is_b1 = or i1 %is_b1a, %is_b1b",
        "  %b1_id = select i1 %is_b1b, i32 1, i32 0",
        "  br i1 %is_b1, label %b1s_entry, label %k5_chk",
        "k5_chk:",
        "  %k5_bid = sub nsw i32 %bid, 2",
        "  %is_mat = icmp slt i32 %k5_bid, 51",
        "  br i1 %is_mat, label %k5m_entry, label %k5v_go",
        "k5v_go:",
        "  %k5v_bid = sub nsw i32 %k5_bid, 51",
        "  %k5v_ok = icmp slt i32 %k5v_bid, 2",
        "  br i1 %k5v_ok, label %k5v_entry, label %k5v_ret",
        "k5v_ret:",
        "  ret void",
        *b7, "  ret void",
        *bb1, "  ret void",
        *b5m, "  ret void",
        *b5v, "  ret void",
        "}", "",
        "attributes #0 = { nofree nounwind optsize }",
        "attributes #1 = { nofree nosync nounwind readnone }",
        "attributes #2 = { convergent nounwind }", "",
        "!musa.annotations = !{!0, !1}",
        f'!0 = !{{ptr @{fn_name}, !"kernel", i32 1}}',
        f'!1 = !{{ptr @{fn_name}, !"maxntidx", i32 1024}}', "",
    ]
    ir_s = "\n".join(lines) + "\n"
    ir_s = patch_ir_fp32_wt_and_membar(fn_name, ir_s)
    ir_s = narrow_indices_v2(ir_s)
    assert "fptrunc float" not in ir_s, f"{fn_name}: dead fptrunc remained!"
    return ir_s, 1024, max(k7_sm, sm_m)
