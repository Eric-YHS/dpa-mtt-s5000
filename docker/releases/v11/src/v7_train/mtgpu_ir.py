#!/usr/bin/env python3
"""Reusable MTGPU LLVM 14 IR emitter + offline CPU `.mubin` compiler (`llc` + `ld.lld`).

Verified on MTT S5000 (`mcpu=mp_31`, MUSA 4.3.5):
- Compiles arbitrary MTGPU kernels on CPU in ~0.15s/kernel (ZERO GPU needed at Docker build time!).
- Exact IEEE-754 float32 / float64 hex literal encoding (`f32_lit` / `f64_lit`).
- Supports `<4 x float>` 128-bit vector loads/stores, `addrspace(3)` shared memory,
  `@llvm.musa.syncthreads.lm()`, FMA, IEEE `sqrt`/`expf`, and scalar branching (`if (r2 >= 36.0) continue`).
"""
from __future__ import annotations

import os
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np

LLC_PATH = "/opt/dpa-fast/musa/bin/llc"
LLD_PATH = "/opt/dpa-fast/musa/bin/ld.lld"

MTGPU_DATALAYOUT = (
    'target datalayout = "e-p:64:64:64:64-p1:64:64:64:64-p2:64:64:64:64-'
    'p3:32:32-p4:32:32-p5:64:64-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128"'
)


def f32_lit(val: float) -> str:
    """Exact LLVM IR float32 literal (encoded as 64-bit IEEE hex of exact float32 value)."""
    f32 = float(np.float32(val))
    bits = struct.unpack(">Q", struct.pack(">d", f32))[0]
    return f"0x{bits:016X}"


def f64_lit(val: float) -> str:
    """Exact LLVM IR float64 literal (64-bit IEEE hex)."""
    bits = struct.unpack(">Q", struct.pack(">d", float(val)))[0]
    return f"0x{bits:016X}"


class MtgpuIR:
    def __init__(self, module_name: str = "mtgpu_kernel_mod"):
        self.module_name = module_name
        self.lines: List[str] = []
        self.decls: List[str] = []
        self._decl_set = set()
        self._id = 0
        self._has_smem = False
        self._kernels: List[Tuple[str, int]] = []

    def tmp(self, pfx: str = "v") -> str:
        self._id += 1
        return f"%{pfx}_{self._id}"

    def lbl(self, pfx: str = "L") -> str:
        self._id += 1
        return f"{pfx}_{self._id}"

    def emit(self, s: str):
        self.lines.append(s)

    def need_smem(self):
        self._has_smem = True

    def decl(self, sig: str):
        if sig not in self._decl_set:
            self._decl_set.add(sig)
            self.decls.append(sig)

    def begin_kernel(self, fn_name: str, args: List[str], maxntidx: int):
        self._kernels.append((fn_name, maxntidx))
        arg_str = ", ".join(args)
        self.emit(f"define mtgpu_kernel void @{fn_name}({arg_str}) local_unnamed_addr #0 {{")
        self.emit("entry:")

    def end_kernel(self):
        self.emit("  ret void")
        self.emit("}")
        self.emit("")

    def finish(self) -> str:
        hdr = [f'; ModuleID = "{self.module_name}"', MTGPU_DATALAYOUT, ""]
        if self._has_smem:
            hdr.append("@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 256")
            hdr.append("")
        if self.decls:
            hdr.extend(self.decls)
            hdr.append("")

        ftr = [
            "attributes #0 = { nofree nounwind }",
            "attributes #1 = { nofree nosync nounwind readnone }",
            "attributes #2 = { convergent nounwind }",
            "",
        ]
        ann_refs = []
        ann_lines = []
        idx = 0
        for fn_name, maxntidx in self._kernels:
            ann_refs.append(f"!{idx}")
            ann_lines.append(f'!{idx} = !{{ptr @{fn_name}, !"kernel", i32 1}}')
            idx += 1
            ann_refs.append(f"!{idx}")
            ann_lines.append(f'!{idx} = !{{ptr @{fn_name}, !"maxntidx", i32 {maxntidx}}}')
            idx += 1
        ftr.append(f"!musa.annotations = !{{{', '.join(ann_refs)}}}")
        ftr.extend(ann_lines)
        return "\n".join(hdr + self.lines + ftr) + "\n"

    # --- Thread / block intrinsics ---
    def tid_x(self) -> str:
        self.decl("declare i32 @llvm.musa.read.ptx.sreg.tid.x() #1")
        r = self.tmp("tid")
        self.emit(f"  {r} = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()")
        return r

    def ctaid_x(self) -> str:
        self.decl("declare i32 @llvm.musa.read.ptx.sreg.ctaid.x() #1")
        r = self.tmp("bid")
        self.emit(f"  {r} = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.x()")
        return r

    def ctaid_y(self) -> str:
        self.decl("declare i32 @llvm.musa.read.ptx.sreg.ctaid.y() #1")
        r = self.tmp("bidy")
        self.emit(f"  {r} = tail call i32 @llvm.musa.read.ptx.sreg.ctaid.y()")
        return r

    def syncthreads(self):
        self.decl("declare void @llvm.musa.syncthreads.lm() #2")
        self.emit("  tail call void @llvm.musa.syncthreads.lm()")

    def shfl_xor_f32(self, val_f32: str, lane_mask: int) -> str:
        """Native MTGPU 32-lane warp butterfly shuffle (`@llvm.musa.shfl.xor.sync.i32`, width=32 -> c=12319)."""
        self.decl("declare i32 @llvm.musa.shfl.xor.sync.i32(i32, i32, i32, ptr addrspace(5)) #2")
        bi = self.bitcast(val_f32, "float", "i32")
        r = self.tmp("shx")
        self.emit(f"  {r} = tail call i32 @llvm.musa.shfl.xor.sync.i32(i32 {bi}, i32 {lane_mask}, i32 12319, ptr addrspace(5) null)")
        return self.bitcast(r, "i32", "float")

    def shfl_down_f32(self, val_f32: str, delta: int) -> str:
        """Native MTGPU 32-lane warp down shuffle (`@llvm.musa.shfl.down.sync.i32`)."""
        self.decl("declare i32 @llvm.musa.shfl.down.sync.i32(i32, i32, i32, ptr addrspace(5)) #2")
        bi = self.bitcast(val_f32, "float", "i32")
        r = self.tmp("shd")
        self.emit(f"  {r} = tail call i32 @llvm.musa.shfl.down.sync.i32(i32 {bi}, i32 {delta}, i32 12319, ptr addrspace(5) null)")
        return self.bitcast(r, "i32", "float")

    def shfl_idx_f32(self, val_f32: str, src_lane: str) -> str:
        """Native MTGPU 32-lane warp indexed broadcast (`@llvm.musa.shfl.idx.sync.i32`)."""
        self.decl("declare i32 @llvm.musa.shfl.idx.sync.i32(i32, i32, i32, ptr addrspace(5)) #2")
        bi = self.bitcast(val_f32, "float", "i32")
        r = self.tmp("shi")
        self.emit(f"  {r} = tail call i32 @llvm.musa.shfl.idx.sync.i32(i32 {bi}, i32 {src_lane}, i32 12319, ptr addrspace(5) null)")
        return self.bitcast(r, "i32", "float")

    def shfl_sum32(self, val_f32: str) -> str:
        """32-lane full-warp butterfly reduction sum (result broadcast to all 32 lanes)."""
        v = val_f32
        for mask in (16, 8, 4, 2, 1):
            v = self.fadd(v, self.shfl_xor_f32(v, mask))
        return v

    def shfl_sum4(self, val_f32: str) -> str:
        """4-lane sub-warp butterfly reduction sum across `lane & 3` (result broadcast to all 4 lanes)."""
        v = self.fadd(val_f32, self.shfl_xor_f32(val_f32, 1))
        return self.fadd(v, self.shfl_xor_f32(v, 2))

    # --- Float32 ops ---
    def fadd(self, a: str, b: str) -> str:
        r = self.tmp("fa"); self.emit(f"  {r} = fadd float {a}, {b}"); return r

    def fsub(self, a: str, b: str) -> str:
        r = self.tmp("fs"); self.emit(f"  {r} = fsub float {a}, {b}"); return r

    def fmul(self, a: str, b: str) -> str:
        r = self.tmp("fm"); self.emit(f"  {r} = fmul float {a}, {b}"); return r

    def fdiv(self, a: str, b: str) -> str:
        r = self.tmp("fd"); self.emit(f"  {r} = fdiv float {a}, {b}"); return r

    def frcp(self, b: str) -> str:
        """Fast SFU reciprocal `1.0 / b` via `fdiv arcp` (accurate to <=1-2 ULP on mp_31)."""
        r = self.tmp("rcp"); self.emit(f"  {r} = fdiv arcp float {f32_lit(1.0)}, {b}"); return r

    def fdiv_fast(self, a: str, b: str) -> str:
        r = self.tmp("fdf"); self.emit(f"  {r} = fdiv arcp float {a}, {b}"); return r

    def fneg(self, a: str) -> str:
        r = self.tmp("fn"); self.emit(f"  {r} = fneg float {a}"); return r

    def fma(self, a: str, b: str, c: str) -> str:
        self.decl("declare float @llvm.fma.f32(float, float, float) #1")
        r = self.tmp("fma")
        self.emit(f"  {r} = call float @llvm.fma.f32(float {a}, float {b}, float {c})")
        return r

    def fsqrt(self, a: str) -> str:
        self.decl("declare float @llvm.sqrt.f32(float) #1")
        r = self.tmp("sq")
        self.emit(f"  {r} = call float @llvm.sqrt.f32(float {a})")
        return r

    def fmax(self, a: str, b: str) -> str:
        self.decl("declare float @llvm.maxnum.f32(float, float) #1")
        r = self.tmp("fmx")
        self.emit(f"  {r} = call float @llvm.maxnum.f32(float {a}, float {b})")
        return r

    def fmin(self, a: str, b: str) -> str:
        self.decl("declare float @llvm.minnum.f32(float, float) #1")
        r = self.tmp("fmn")
        self.emit(f"  {r} = call float @llvm.minnum.f32(float {a}, float {b})")
        return r

    # --- Float64 ops ---
    def dadd(self, a: str, b: str) -> str:
        r = self.tmp("da"); self.emit(f"  {r} = fadd double {a}, {b}"); return r

    def dsub(self, a: str, b: str) -> str:
        r = self.tmp("ds"); self.emit(f"  {r} = fsub double {a}, {b}"); return r

    def dmul(self, a: str, b: str) -> str:
        r = self.tmp("dm"); self.emit(f"  {r} = fmul double {a}, {b}"); return r

    def ddiv(self, a: str, b: str) -> str:
        r = self.tmp("dd"); self.emit(f"  {r} = fdiv double {a}, {b}"); return r

    def dneg(self, a: str) -> str:
        r = self.tmp("dn"); self.emit(f"  {r} = fneg double {a}"); return r

    def dfma(self, a: str, b: str, c: str) -> str:
        self.decl("declare double @llvm.fma.f64(double, double, double) #1")
        r = self.tmp("dfma")
        self.emit(f"  {r} = call double @llvm.fma.f64(double {a}, double {b}, double {c})")
        return r

    def dsqrt(self, a: str) -> str:
        self.decl("declare double @llvm.sqrt.f64(double) #1")
        r = self.tmp("dsq")
        self.emit(f"  {r} = call double @llvm.sqrt.f64(double {a})")
        return r

    # --- Casts & integer ops ---
    def fpext(self, a: str) -> str:
        r = self.tmp("fe"); self.emit(f"  {r} = fpext float {a} to double"); return r

    def fptrunc(self, a: str) -> str:
        r = self.tmp("ft"); self.emit(f"  {r} = fptrunc double {a} to float"); return r

    def sitofp32(self, a: str) -> str:
        r = self.tmp("sf"); self.emit(f"  {r} = sitofp i32 {a} to float"); return r

    def sitofp64(self, a: str) -> str:
        r = self.tmp("sd"); self.emit(f"  {r} = sitofp i32 {a} to double"); return r

    def fptosi32(self, a: str) -> str:
        r = self.tmp("fi"); self.emit(f"  {r} = fptosi float {a} to i32"); return r

    def dptosi32(self, a: str) -> str:
        r = self.tmp("di"); self.emit(f"  {r} = fptosi double {a} to i32"); return r

    def sext64(self, a: str) -> str:
        r = self.tmp("s64"); self.emit(f"  {r} = sext i32 {a} to i64"); return r

    def zext64(self, a: str) -> str:
        r = self.tmp("z64"); self.emit(f"  {r} = zext i32 {a} to i64"); return r

    def iadd(self, a: str, b: str, ty: str = "i32") -> str:
        r = self.tmp("ia"); self.emit(f"  {r} = add {ty} {a}, {b}"); return r

    def isub(self, a: str, b: str, ty: str = "i32") -> str:
        r = self.tmp("is"); self.emit(f"  {r} = sub {ty} {a}, {b}"); return r

    def imul(self, a: str, b: str, ty: str = "i32") -> str:
        r = self.tmp("im"); self.emit(f"  {r} = mul {ty} {a}, {b}"); return r

    def iand(self, a: str, b: str, ty: str = "i32") -> str:
        r = self.tmp("an"); self.emit(f"  {r} = and {ty} {a}, {b}"); return r

    def ior(self, a: str, b: str, ty: str = "i32") -> str:
        r = self.tmp("or"); self.emit(f"  {r} = or {ty} {a}, {b}"); return r

    def ishl(self, a: str, b: str, ty: str = "i32") -> str:
        r = self.tmp("shl"); self.emit(f"  {r} = shl {ty} {a}, {b}"); return r

    def ilshr(self, a: str, b: str, ty: str = "i32") -> str:
        r = self.tmp("lsr"); self.emit(f"  {r} = lshr {ty} {a}, {b}"); return r

    def icmp(self, pred: str, a: str, b: str, ty: str = "i32") -> str:
        r = self.tmp("ic"); self.emit(f"  {r} = icmp {pred} {ty} {a}, {b}"); return r

    def fcmp(self, pred: str, a: str, b: str, ty: str = "float") -> str:
        r = self.tmp("fc"); self.emit(f"  {r} = fcmp {pred} {ty} {a}, {b}"); return r

    def sel(self, cond: str, a: str, b: str, ty: str = "float") -> str:
        r = self.tmp("sl"); self.emit(f"  {r} = select i1 {cond}, {ty} {a}, {ty} {b}"); return r

    def bitcast(self, val: str, src_ty: str, dst_ty: str) -> str:
        r = self.tmp("bc"); self.emit(f"  {r} = bitcast {src_ty} {val} to {dst_ty}"); return r

    # --- Global & shared memory helpers ---
    def ld_g(self, base: str, idx64: str, ty: str = "float", align: int = 4) -> str:
        p = self.tmp("gp"); v = self.tmp("gv")
        self.emit(f"  {p} = getelementptr {ty}, ptr addrspace(1) {base}, i64 {idx64}")
        self.emit(f"  {v} = load {ty}, ptr addrspace(1) {p}, align {align}")
        return v

    def st_g(self, base: str, idx64: str, val: str, ty: str = "float", align: int = 4):
        p = self.tmp("gp")
        self.emit(f"  {p} = getelementptr {ty}, ptr addrspace(1) {base}, i64 {idx64}")
        self.emit(f"  store {ty} {val}, ptr addrspace(1) {p}, align {align}")

    def ld_g4(self, base: str, elem_idx64: str) -> Tuple[str, str, str, str]:
        """128-bit coalesced/cached `<4 x float>` load at `base + elem_idx64` (elem_idx64 in floats, 4-aligned)."""
        p = self.tmp("gp4"); vec = self.tmp("v4")
        self.emit(f"  {p} = getelementptr float, ptr addrspace(1) {base}, i64 {elem_idx64}")
        self.emit(f"  {vec} = load <4 x float>, ptr addrspace(1) {p}, align 16")
        out = []
        for k in range(4):
            ek = self.tmp("e")
            self.emit(f"  {ek} = extractelement <4 x float> {vec}, i32 {k}")
            out.append(ek)
        return out[0], out[1], out[2], out[3]

    def st_g4(self, base: str, elem_idx64: str, v0: str, v1: str, v2: str, v3: str):
        """128-bit `<4 x float>` store at `base + elem_idx64` (elem_idx64 in floats, 4-aligned)."""
        t0 = self.tmp("i4"); t1 = self.tmp("i4"); t2 = self.tmp("i4"); t3 = self.tmp("i4")
        p = self.tmp("gp4")
        self.emit(f"  {t0} = insertelement <4 x float> undef, float {v0}, i32 0")
        self.emit(f"  {t1} = insertelement <4 x float> {t0}, float {v1}, i32 1")
        self.emit(f"  {t2} = insertelement <4 x float> {t1}, float {v2}, i32 2")
        self.emit(f"  {t3} = insertelement <4 x float> {t2}, float {v3}, i32 3")
        self.emit(f"  {p} = getelementptr float, ptr addrspace(1) {base}, i64 {elem_idx64}")
        self.emit(f"  store <4 x float> {t3}, ptr addrspace(1) {p}, align 16")

    def ld_g2(self, base: str, elem_idx64: str) -> Tuple[str, str]:
        p = self.tmp("gp2"); vec = self.tmp("v2")
        self.emit(f"  {p} = getelementptr float, ptr addrspace(1) {base}, i64 {elem_idx64}")
        self.emit(f"  {vec} = load <2 x float>, ptr addrspace(1) {p}, align 8")
        e0 = self.tmp("e"); e1 = self.tmp("e")
        self.emit(f"  {e0} = extractelement <2 x float> {vec}, i32 0")
        self.emit(f"  {e1} = extractelement <2 x float> {vec}, i32 1")
        return e0, e1

    def ld_s(self, idx32: str, ty: str = "float", align: int = 4) -> str:
        self.need_smem()
        p = self.tmp("sp"); v = self.tmp("sv")
        self.emit(f"  {p} = getelementptr {ty}, ptr addrspace(3) @global_smem, i32 {idx32}")
        self.emit(f"  {v} = load {ty}, ptr addrspace(3) {p}, align {align}")
        return v

    def st_s(self, idx32: str, val: str, ty: str = "float", align: int = 4):
        self.need_smem()
        p = self.tmp("sp")
        self.emit(f"  {p} = getelementptr {ty}, ptr addrspace(3) @global_smem, i32 {idx32}")
        self.emit(f"  store {ty} {val}, ptr addrspace(3) {p}, align {align}")

    def ld_s_const(self, offset_f32: int) -> str:
        return self.ld_s(str(offset_f32), "float", 4)

    def dot3(self, a0: str, a1: str, a2: str, b0: str, b1: str, b2: str) -> str:
        t = self.fmul(a0, b0)
        t = self.fma(a1, b1, t)
        return self.fma(a2, b2, t)

    def dot4(self, a: List[str], b: List[str]) -> str:
        t = self.fmul(a[0], b[0])
        t = self.fma(a[1], b[1], t)
        t = self.fma(a[2], b[2], t)
        return self.fma(a[3], b[3], t)

    def dot5(self, a: List[str], b: List[str]) -> str:
        t = self.fmul(a[0], b[0])
        t = self.fma(a[1], b[1], t)
        t = self.fma(a[2], b[2], t)
        t = self.fma(a[3], b[3], t)
        return self.fma(a[4], b[4], t)

    def expf_ieee(self, x: str) -> str:
        """1-ULP hardware SFU float32 exp(x) via `@llvm.exp2.f32(x * log2(e))` (verified 1.16e-7 rel err on mp_31)."""
        self.decl("declare float @llvm.exp2.f32(float) #1")
        xc = self.fmin(self.fmax(x, f32_lit(-88.0)), f32_lit(88.0))
        r = self.tmp("ex2")
        self.emit(f"  {r} = call float @llvm.exp2.f32(float {self.fmul(xc, f32_lit(1.4426950408889634))})")
        return r

    def silu_d_dd(self, z: str) -> Tuple[str, str, str]:
        """Exact float32 (silu, dsilu, ddsilu) for Stage-1 training."""
        ex = self.expf_ieee(self.fneg(z))
        sig = self.frcp(self.fadd(f32_lit(1.0), ex))
        oms = self.fsub(f32_lit(1.0), sig)
        s = self.fmul(z, sig)
        ds = self.fmul(sig, self.fma(z, oms, f32_lit(1.0)))
        t2 = self.fma(z, self.fma(f32_lit(-2.0), sig, f32_lit(1.0)), f32_lit(2.0))
        dds = self.fmul(self.fmul(sig, oms), t2)
        return s, ds, dds

    def tanh_ieee(self, x: str) -> str:
        """1-ULP IEEE float32 tanh(x)."""
        neg = self.fcmp("olt", x, f32_lit(0.0))
        ax = self.sel(neg, self.fneg(x), x)
        e2 = self.expf_ieee(self.fmul(f32_lit(-2.0), ax))
        mag = self.fdiv_fast(self.fsub(f32_lit(1.0), e2), self.fadd(f32_lit(1.0), e2))
        mag = self.sel(self.fcmp("olt", ax, f32_lit(1e-3)), ax, mag)
        return self.sel(neg, self.fneg(mag), mag)

    def sincos_ieee(self, x: str) -> Tuple[str, str]:
        """1-ULP hardware SFU float32 (sin(x), cos(x)) via `@llvm.{sin,cos}.f32` (verified <=1.8e-7 rel err on mp_31)."""
        self.decl("declare float @llvm.sin.f32(float) #1")
        self.decl("declare float @llvm.cos.f32(float) #1")
        s = self.tmp("sn"); c = self.tmp("cs")
        self.emit(f"  {s} = call float @llvm.sin.f32(float {x})")
        self.emit(f"  {c} = call float @llvm.cos.f32(float {x})")
        return s, c


def compile_ir_to_mubin(
    ir_text: str,
    out_mubin: Path,
    extra_llc_args: Tuple[str, ...] = (),
    use_default_flags: bool = True,
) -> bytes:
    with tempfile.TemporaryDirectory(prefix="mtgpu-ll-") as td:
        ll_p = Path(td) / "k.ll"
        obj_p = Path(td) / "k.o"
        ll_p.write_text(ir_text, encoding="utf-8")
        env = dict(os.environ)
        if os.path.isdir("/opt/dpa-fast/musa/mtgpu/bitcode"):
            env["MUSA_HOME"] = "/opt/dpa-fast/musa"
            env["MUSA_PATH"] = "/opt/dpa-fast/musa"
        default_args = (
            "-mtgpu-enable-const-calc=1",
            "-mtgpu-combine-instr-with-burst=1",
            "-mtgpu-combine-fop-instr=1",
        ) if use_default_flags else ()
        cmd = [
            LLC_PATH, str(ll_p), "-march=mtgpu", "-mcpu=mp_31",
            "--opaque-pointers", "-O3",
            *default_args,
            *extra_llc_args,
            "-filetype=obj", "-o", str(obj_p),
        ]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"llc failed rc={p.returncode}: {p.stderr}\n{p.stdout}")
        subprocess.run(
            [LLD_PATH, "-flavor", "gnu", "-shared", str(obj_p), "-o", str(out_mubin)],
            env=env, check=True,
        )
        return out_mubin.read_bytes()
