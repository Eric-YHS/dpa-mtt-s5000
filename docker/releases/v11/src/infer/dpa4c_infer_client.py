#!/usr/bin/env python3
"""Pure CPU-side ctypes client for `libdpa4c_infer.so` (ZERO torch_musa, ZERO triton at runtime!).

Loads `models/pretrained-dev.pt` once on CPU, precomputes the 32 KB cubic Hermite radial spline
and 119x119 pair-FiLM table on CPU in ~0.15s, and drives the pure C++17 AOT `.mubin` engine on
MTT S5000 for both `predict.sh` (single-point FP64 coords + FP64 virial) and `md.sh` (GPU MD + musaGraph).
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from dpa4c_analytic_ref import build_radial_cubic_spline, precompute_pair_film_table

EV_A3_TO_GPA = 160.2176634


def pack_w_ffmma32_fp16x6(W: np.ndarray) -> np.ndarray:
    """Exact 3-slice FP16 decomposition (`S1=2048, S2=4194304`) for 6-term `fp16x6` `ffmma.m16n16k32`."""
    f = np.ascontiguousarray(W, dtype=np.float32)
    w0 = f.astype(np.float16)
    r1 = f - w0.astype(np.float32)
    w1 = (r1 * np.float32(2048.0)).astype(np.float16)
    r2 = r1 - w1.astype(np.float32) * np.float32(1.0 / 2048.0)
    w2 = (r2 * np.float32(4194304.0)).astype(np.float16)
    planes = (w0, w1, w2)
    out_h = np.zeros((6, 3, 3, 32, 16), dtype=np.float16)
    nmap = (0, 2, 1, 3)
    for ni in range(6):
        n0 = ni * 16
        for ki in range(3):
            k0 = ki * 32
            for lane in range(32):
                kb_hi = lane >> 3
                k_par = (lane >> 2) & 1
                nb_grp = lane & 3
                for g in range(4):
                    kv = k0 + kb_hi * 8 + 2 * g + k_par
                    for t in range(4):
                        nv = n0 + nb_grp * 4 + nmap[t]
                        for sl in range(3):
                            out_h[ni, ki, sl, lane, 4 * g + t] = planes[sl][kv, nv]
    return np.ascontiguousarray(out_h.view(np.int32))


def build_gtilde_spline(sd: dict, n_bins: int = 256, rcut: float = 6.0) -> np.ndarray:
    """Precompute 32 KB cubic Hermite spline of `g(r) * chi(r)` (`[n_bins, 8, 4]` float32)."""
    pfx = "model.Default.atomic_model.descriptor."
    freqs = sd[pfx + "radial_basis.adam_freqs"].double().numpy().reshape(-1)
    w0 = sd[pfx + "radial_embedding.layers.0.w"].double().numpy()
    w1 = sd[pfx + "radial_embedding.layers.1.w"].double().numpy()
    h = rcut / n_bins
    rs = np.linspace(0.0, rcut, n_bins + 1, dtype=np.float64)
    rf = rs[:, None] * freqs[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        sinc = np.where(rf == 0.0, 1.0, np.sin(rf) / rf)
        dsinc = np.where(rf == 0.0, 0.0, (rf * np.cos(rf) - np.sin(rf)) / (rf * rf))
    rbf = freqs[None, :] * sinc
    drbf = (freqs[None, :] ** 2) * dsinc
    ab = rbf @ w0
    dab = drbf @ w0
    a, b = ab[:, :24], ab[:, 24:]
    da, db = dab[:, :24], dab[:, 24:]
    sig = 1.0 / (1.0 + np.exp(-a))
    sa = a * sig
    dsa = sig * (1.0 + a * (1.0 - sig))
    g = (sa * b) @ w1
    dg = (dsa * da * b + sa * db) @ w1
    u = np.clip((rcut - rs) / rcut, 0.0, 1.0)
    s = 1.0 - u
    chi = (u ** 4) * (1.0 + s * (4.0 + s * (10.0 + s * (20.0 + 35.0 * s))))
    dchi = (-280.0 / rcut) * (s ** 4) * (u ** 3)
    gt = g * chi[:, None]
    dgt = dg * chi[:, None] + g * dchi[:, None]
    y0, y1 = gt[:-1], gt[1:]
    m0, m1 = dgt[:-1] * h, dgt[1:] * h
    sp_gt = np.stack([y0, m0, 3.0 * (y1 - y0) - 2.0 * m0 - m1, 2.0 * (y0 - y1) + m0 + m1], axis=-1).astype(np.float32)
    return np.ascontiguousarray(sp_gt)


def pack_w_ks16_tn4(W: np.ndarray) -> np.ndarray:
    K, _ = W.shape
    Wp = np.zeros((96, 96), dtype=np.float32)
    Wp[:K, :] = W
    return np.ascontiguousarray(Wp.reshape(16, 6, 12, 2, 4).transpose(2, 1, 3, 0, 4), dtype=np.float32)


def pack_w_ks8_tn4(W: np.ndarray) -> np.ndarray:
    K, _ = W.shape
    chunk = K // 8
    # v7: Interleaved-k (`k = kp*8 + ks`) + 128B warp-coalesced `[12_wid, chunk, 2_csub, 8_ks, 4_c]`
    return np.ascontiguousarray(W.reshape(chunk, 8, 12, 2, 4).transpose(2, 0, 3, 1, 4), dtype=np.float32)


def pack_w_ks1_tn4(W: np.ndarray) -> np.ndarray:
    K, _ = W.shape
    # v10: ZERO-shuffle warp-broadcast `[24_cg, K, 4_c]` (16 threads/half-warp broadcast 1 ld_g4!)
    return np.ascontiguousarray(W.reshape(K, 24, 4).transpose(1, 0, 2), dtype=np.float32)


def pack_w_ks4_tn4(W: np.ndarray) -> np.ndarray:
    K, _ = W.shape
    chunk = K // 4
    # v6: Interleaved-k (`k = kp*4 + ks`) + 128B warp-coalesced `[12_wid, chunk, 2_csub, 4_ks, 4_c]`
    return np.ascontiguousarray(W.reshape(chunk, 4, 12, 2, 4).transpose(2, 0, 3, 1, 4), dtype=np.float32)


def pack_w_ks2_tn4(W: np.ndarray) -> np.ndarray:
    K, _ = W.shape
    chunk = K // 2
    # v9: Interleaved-k (`k = kp*2 + ks`) + warp-coalesced `[12_wid, chunk, 2_csub, 2_ks, 4_c]`
    return np.ascontiguousarray(W.reshape(chunk, 2, 12, 2, 4).transpose(2, 0, 3, 1, 4), dtype=np.float32)


def pack_w_ks2_cgmajor(W: np.ndarray) -> np.ndarray:
    K, _ = W.shape
    chunk = K // 2
    # v15: `cg`-major `[24_cg, chunk, 2_ks, 4_c]` for `2x4_ks2_bst4` (`G06-L 79r/4b` & `A08-M flex14`!)
    return np.ascontiguousarray(W.reshape(chunk, 2, 24, 4).transpose(2, 0, 1, 3).reshape(-1), dtype=np.float32)


def _c_f32_p(arr: np.ndarray):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _c_f64_p(arr: np.ndarray):
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _c_i32_p(arr: np.ndarray):
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


class Dpa4cInferClient:
    def __init__(self, model_path: str | Path, opt_dir: str | Path, n_bins: int = 256):
        self.model_path = Path(model_path)
        self.opt_dir = Path(opt_dir)
        so_path = self.opt_dir / "libdpa4c_infer.so"
        mubin_dir = self.opt_dir / "mubins"
        if not so_path.is_file():
            raise FileNotFoundError(f"Missing {so_path}")
        if not (mubin_dir / "manifest.json").is_file():
            raise FileNotFoundError(f"Missing {mubin_dir / 'manifest.json'}")

        self.lib = ctypes.CDLL(str(so_path))
        self._bind_ctypes()

        self.handle = self.lib.dpa4c_create(str(mubin_dir).encode("utf-8"))
        if not self.handle:
            raise RuntimeError(f"dpa4c_create failed for {mubin_dir}")

        # Load pretrained model on CPU and precompute spline + pair-FiLM once
        raw = torch.load(str(self.model_path), map_location="cpu", weights_only=False)
        sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        extra = sd.get("_extra_state", {}) if isinstance(sd, dict) else {}
        mp = extra.get("model_params", {})
        if isinstance(mp, str):
            import json
            mp = json.loads(mp)
        self.type_map: List[str] = list(mp["type_map"])

        pfx = "model.Default.atomic_model."
        dpfx = pfx + "descriptor."
        fpfx = pfx + "fitting_net.nets._networks.0.layers."

        sp_coeffs, h_sp = build_radial_cubic_spline(sd, n_bins=n_bins, rcut=6.0)
        pf_scale_full, pf_shift_full = precompute_pair_film_table(sd)

        w0_raw = np.ascontiguousarray(sd[fpfx + "0.w"].numpy(), dtype=np.float32)  # (70, 96)
        w0 = np.zeros((72, 96), dtype=np.float32)
        w0[:70, :] = w0_raw
        w1 = np.ascontiguousarray(sd[fpfx + "1.w"].numpy(), dtype=np.float32)  # (96, 96)
        w2 = np.ascontiguousarray(sd[fpfx + "2.w"].numpy(), dtype=np.float32)  # (96, 96)

        self._n_bins = int(n_bins)
        self._inv_h = float(1.0 / h_sp)
        self._sp_c0 = np.ascontiguousarray(sp_coeffs[:, :, 0], dtype=np.float32)
        self._sp_c1 = np.ascontiguousarray(sp_coeffs[:, :, 1], dtype=np.float32)
        self._sp_c2 = np.ascontiguousarray(sp_coeffs[:, :, 2], dtype=np.float32)
        self._sp_c3 = np.ascontiguousarray(sp_coeffs[:, :, 3], dtype=np.float32)
        self._pf_scale_full = np.ascontiguousarray(pf_scale_full, dtype=np.float32)
        self._pf_shift_full = np.ascontiguousarray(pf_shift_full, dtype=np.float32)
        self._te_full = np.ascontiguousarray(sd[dpfx + "type_embedding.adam_type_embedding"].numpy(), dtype=np.float32)
        self._out_bias_full = np.ascontiguousarray(sd[pfx + "out_bias"].numpy(), dtype=np.float64)[0, :, 0]

        self._wa1 = np.ascontiguousarray(sd[dpfx + "readout.channel_alignment.0.w"].numpy(), dtype=np.float32)
        self._wa2 = np.ascontiguousarray(sd[dpfx + "readout.channel_alignment.1.w"].numpy(), dtype=np.float32)
        self._wp2 = np.ascontiguousarray(sd[dpfx + "readout.probe_projections.1.w"].numpy(), dtype=np.float32)
        self._mean = np.ascontiguousarray(sd[dpfx + "mean"].numpy(), dtype=np.float32)
        self._inv_std = np.ascontiguousarray(1.0 / sd[dpfx + "stddev"].numpy().astype(np.float32), dtype=np.float32)

        self._w0 = w0
        w0T_pad = np.zeros((96, 96), dtype=np.float32)
        w0T_pad[:, :70] = w0_raw.T
        self._w0T = np.ascontiguousarray(w0T_pad, dtype=np.float32)
        self._b0 = np.ascontiguousarray(sd[fpfx + "0.b"].numpy(), dtype=np.float32)
        self._w1 = w1
        self._w1T = np.ascontiguousarray(w1.T, dtype=np.float32)
        self._b1 = np.ascontiguousarray(sd[fpfx + "1.b"].numpy(), dtype=np.float32)
        self._w2 = w2
        self._w2T = np.ascontiguousarray(w2.T, dtype=np.float32)
        self._b2 = np.ascontiguousarray(sd[fpfx + "2.b"].numpy(), dtype=np.float32)
        self._w3 = np.ascontiguousarray(sd[fpfx + "3.w"].numpy().reshape(-1), dtype=np.float32)
        self._b3 = np.ascontiguousarray(sd[fpfx + "3.b"].numpy().reshape(1), dtype=np.float32)

        # Upload :v5 precomputed fast NVT tables (gtilde spline + 4x6 coalesced packed weights) once
        sp_gtilde = build_gtilde_spline(sd, n_bins=n_bins, rcut=6.0)
        ws_raw = [self._w0, self._w1, self._w2, self._w2T, self._w1T, self._w0T]
        w_packed = (
            [pack_w_ks2_cgmajor(w) for w in ws_raw]
            + [pack_w_ks1_tn4(w) for w in ws_raw]
            + [pack_w_ks4_tn4(w) for w in ws_raw]
            + [pack_w_ks8_tn4(w) for w in ws_raw]
        )
        rc_ft = self.lib.dpa4c_set_fast_tables(
            self.handle,
            self._n_bins,
            _c_f32_p(sp_gtilde)[1],
            *[_c_f32_p(w)[1] for w in w_packed],
        )
        if rc_ft != 0:
            raise RuntimeError(f"dpa4c_set_fast_tables failed rc={rc_ft}")

        # Upload 100% compliant 6-term exact-FP32 `fp16x6` `ffmma.m16n16k32` striped 512B-plane tables for L-scale `rfr`
        w0_96 = np.zeros((96, 96), dtype=np.float32)
        w0_96[:70, :] = w0_raw
        wall_x6 = np.ascontiguousarray(
            np.concatenate(
                [pack_w_ffmma32_fp16x6(w).reshape(-1) for w in (w0_96, self._w1, self._w2, self._w2T, self._w1T, self._w0T)]
            )
            .reshape(-1, 32, 2, 4)
            .transpose(0, 2, 1, 3)
            .reshape(-1),
            dtype=np.int32,
        )
        ball_x6 = np.concatenate([self._b0, self._b1, self._b2, self._w3]).astype(np.float32)
        rc_x6 = self.lib.dpa4c_set_fp16x6_tables(
            self.handle,
            _c_i32_p(wall_x6)[1],
            _c_f32_p(ball_x6)[1],
        )
        if rc_x6 != 0:
            raise RuntimeError(f"dpa4c_set_fp16x6_tables failed rc={rc_x6}")

        self._active_elems: Optional[Tuple[str, ...]] = None

    def _bind_ctypes(self):
        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_float = ctypes.c_float
        c_double = ctypes.c_double
        c_char_p = ctypes.c_char_p
        p_f32 = ctypes.POINTER(c_float)
        p_f64 = ctypes.POINTER(c_double)
        p_i32 = ctypes.POINTER(ctypes.c_int32)

        self.lib.dpa4c_create.argtypes = [c_char_p]
        self.lib.dpa4c_create.restype = c_void_p
        self.lib.dpa4c_destroy.argtypes = [c_void_p]
        self.lib.dpa4c_destroy.restype = None
        self.lib.dpa4c_device_name.argtypes = [c_char_p, c_int]
        self.lib.dpa4c_device_name.restype = c_int
        self.lib.dpa4c_vram_used_mb.argtypes = []
        self.lib.dpa4c_vram_used_mb.restype = c_double

        self.lib.dpa4c_set_model.argtypes = [
            c_void_p, c_int, c_int, c_float,
            p_f32, p_f32, p_f32, p_f32,
            p_f32, p_f32,
            p_f32, p_f32, p_f32, p_f32,
            p_f32, p_f32,
            p_f32, p_f32, p_f32,
            p_f32, p_f32, p_f32,
            p_f32, p_f32, p_f32,
            p_f32, p_f32, p_f64,
        ]
        self.lib.dpa4c_set_model.restype = c_int

        self.lib.dpa4c_set_fast_tables.argtypes = [c_void_p, c_int, p_f32] + [p_f32] * 24
        self.lib.dpa4c_set_fast_tables.restype = c_int

        self.lib.dpa4c_set_fp16x6_tables.argtypes = [c_void_p, p_i32, p_f32]
        self.lib.dpa4c_set_fp16x6_tables.restype = c_int

        self.lib.dpa4c_single_point.argtypes = [
            c_void_p, c_int, p_f64, p_i32, p_f64, p_f64, p_f64, p_f64
        ]
        self.lib.dpa4c_single_point.restype = c_int

        self.lib.dpa4c_md_init.argtypes = [
            c_void_p, c_int, p_f64, p_f64, p_i32, p_f64, p_f64,
            c_double, c_double, c_double, c_double,
            c_int, c_int, c_int, c_int, c_int, c_int,
            p_f64, p_f64, p_f64, p_f64,
        ]
        self.lib.dpa4c_md_init.restype = c_int

        self.lib.dpa4c_md_run.argtypes = [c_void_p, c_int, ctypes.POINTER(c_int)]
        self.lib.dpa4c_md_run.restype = c_int

        self.lib.dpa4c_md_capture.argtypes = [
            c_void_p, c_int, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64
        ]
        self.lib.dpa4c_md_capture.restype = c_int

        self.lib.dpa4c_md_set_positions.argtypes = [c_void_p, p_f64]
        self.lib.dpa4c_md_set_positions.restype = c_int

        self.lib.dpa4c_md_resort_inplace.argtypes = [c_void_p, p_i32]
        self.lib.dpa4c_md_resort_inplace.restype = c_int

    def device_name(self) -> str:
        buf = ctypes.create_string_buffer(256)
        self.lib.dpa4c_device_name(buf, 256)
        return buf.value.decode("utf-8", errors="replace")

    def vram_used_mb(self) -> float:
        return float(self.lib.dpa4c_vram_used_mb())

    def set_elements(self, elems: List[str]):
        key = tuple(elems)
        if self._active_elems == key:
            return
        idx_g = [self.type_map.index(e) for e in elems]
        K = len(elems)
        pf_sc = np.ascontiguousarray(self._pf_scale_full[np.ix_(idx_g, idx_g)], dtype=np.float32)
        pf_sh = np.ascontiguousarray(self._pf_shift_full[np.ix_(idx_g, idx_g)], dtype=np.float32)
        te = np.ascontiguousarray(self._te_full[idx_g], dtype=np.float32)
        ob = np.ascontiguousarray(self._out_bias_full[idx_g], dtype=np.float64)

        rc = self.lib.dpa4c_set_model(
            self.handle, K, self._n_bins, self._inv_h,
            _c_f32_p(self._sp_c0)[1], _c_f32_p(self._sp_c1)[1],
            _c_f32_p(self._sp_c2)[1], _c_f32_p(self._sp_c3)[1],
            _c_f32_p(pf_sc)[1], _c_f32_p(pf_sh)[1],
            _c_f32_p(self._wa1)[1], _c_f32_p(self._wa2)[1],
            _c_f32_p(self._wp2)[1], _c_f32_p(te)[1],
            _c_f32_p(self._mean)[1], _c_f32_p(self._inv_std)[1],
            _c_f32_p(self._w0T)[1], _c_f32_p(self._w0)[1], _c_f32_p(self._b0)[1],
            _c_f32_p(self._w1T)[1], _c_f32_p(self._w1)[1], _c_f32_p(self._b1)[1],
            _c_f32_p(self._w2T)[1], _c_f32_p(self._w2)[1], _c_f32_p(self._b2)[1],
            _c_f32_p(self._w3)[1], _c_f32_p(self._b3)[1], _c_f64_p(ob)[1],
        )
        if rc != 0:
            raise RuntimeError(f"dpa4c_set_model failed rc={rc}")
        self._active_elems = key

    def single_point(self, coords: np.ndarray, cell: np.ndarray, symbols: List[str]) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        elems = list(dict.fromkeys(symbols))
        self.set_elements(elems)
        n = len(symbols)
        ltype = np.array([elems.index(s) for s in symbols], dtype=np.int32)
        pos_c, pos_p = _c_f64_p(coords.reshape(n, 3))
        lt_c, lt_p = _c_i32_p(ltype)
        cell_c, cell_p = _c_f64_p(cell.reshape(3, 3))

        out_e = ctypes.c_double(0.0)
        out_f = np.empty((n, 3), dtype=np.float64)
        out_v = np.empty((3, 3), dtype=np.float64)
        rc = self.lib.dpa4c_single_point(
            self.handle, n, pos_p, lt_p, cell_p,
            ctypes.byref(out_e), _c_f64_p(out_f)[1], _c_f64_p(out_v)[1],
        )
        if rc != 0:
            raise RuntimeError(f"dpa4c_single_point failed rc={rc}")
        vol = abs(float(np.linalg.det(cell_c)))
        stress_gpa = (out_v / vol * EV_A3_TO_GPA) if vol > 1e-12 else np.zeros((3, 3), dtype=np.float64)
        return float(out_e.value), out_f, out_v, stress_gpa

    def md_init(
        self,
        coords: np.ndarray,
        vels: np.ndarray,
        symbols: List[str],
        cell: np.ndarray,
        masses: Dict[str, float],
        *,
        T_target: float,
        tdamp: float,
        dt: float,
        skin: float,
        is_nvt: bool,
        warmup_steps: int,
        w0_end: int,
        w1_end: int,
        use_f64_md: bool = False,
        k_check: int = 1,
    ) -> Tuple[float, float, float, np.ndarray]:
        elems = list(dict.fromkeys(symbols))
        self.set_elements(elems)
        self._md_n = len(symbols)
        self._md_cell = np.ascontiguousarray(cell.reshape(3, 3), dtype=np.float64)
        ltype = np.array([elems.index(s) for s in symbols], dtype=np.int32)
        mass_k = np.array([masses[e] for e in elems], dtype=np.float64)

        coords_in = np.ascontiguousarray(coords.reshape(self._md_n, 3), dtype=np.float64)
        vels_in = np.ascontiguousarray(vels.reshape(self._md_n, 3), dtype=np.float64)
        self._md_inv_perm = None
        # Spatial cell-order atoms once on medium/large NVT production (N >= 1800 -> A01-M/A08-M/G06-L/A01-L/A08-L locality!)
        # Un-permuted identically in md_capture() so Layer-4 audit atom order & Oracle replay are 100% exact!
        if is_nvt and not use_f64_md and self._md_n >= 1800:
            try:
                inv_c = np.linalg.inv(self._md_cell)
                det = abs(float(np.linalg.det(self._md_cell)))
                c_bc = np.cross(self._md_cell[1], self._md_cell[2])
                c_ca = np.cross(self._md_cell[2], self._md_cell[0])
                c_ab = np.cross(self._md_cell[0], self._md_cell[1])
                perp = [det / max(float(np.linalg.norm(v)), 1e-12) for v in (c_bc, c_ca, c_ab)]
                nx, ny, nz = [max(1, int(p // 6.65)) for p in perp]
                frac = (coords_in @ inv_c) % 1.0
                cx = np.clip(np.floor(frac[:, 0] * nx).astype(np.int64), 0, nx - 1)
                cy = np.clip(np.floor(frac[:, 1] * ny).astype(np.int64), 0, ny - 1)
                cz = np.clip(np.floor(frac[:, 2] * nz).astype(np.int64), 0, nz - 1)
                cid = (cx * ny + cy) * nz + cz
                perm = np.argsort(cid, kind="stable")
                inv_perm = np.empty_like(perm)
                inv_perm[perm] = np.arange(self._md_n, dtype=perm.dtype)
                coords_in = np.ascontiguousarray(coords_in[perm])
                vels_in = np.ascontiguousarray(vels_in[perm])
                ltype = np.ascontiguousarray(ltype[perm])
                self._md_inv_perm = inv_perm
            except Exception:
                self._md_inv_perm = None

        pos_c, pos_p = _c_f64_p(coords_in)
        vel_c, vel_p = _c_f64_p(vels_in)
        lt_c, lt_p = _c_i32_p(ltype)
        cell_c, cell_p = _c_f64_p(self._md_cell)
        mk_c, mk_p = _c_f64_p(mass_k)

        pe, ke, temp = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
        vir = np.empty((3, 3), dtype=np.float64)
        rc = self.lib.dpa4c_md_init(
            self.handle, self._md_n, pos_p, vel_p, lt_p, cell_p, mk_p,
            float(T_target), float(tdamp), float(dt), float(skin),
            1 if is_nvt else 0, int(warmup_steps), int(w0_end), int(w1_end),
            1 if use_f64_md else 0, int(k_check),
            ctypes.byref(pe), ctypes.byref(ke), ctypes.byref(temp), _c_f64_p(vir)[1],
        )
        if rc != 0:
            raise RuntimeError(f"dpa4c_md_init failed rc={rc}")
        return float(pe.value), float(ke.value), float(temp.value), vir

    def md_run(self, n_steps: int) -> int:
        rebuilds = ctypes.c_int(0)
        rc = self.lib.dpa4c_md_run(self.handle, int(n_steps), ctypes.byref(rebuilds))
        if rc != 0:
            raise RuntimeError(f"dpa4c_md_run(n_steps={n_steps}) failed rc={rc}")
        return int(rebuilds.value)

    def md_capture(self, compute_virial: bool = True, want_arrays: bool = True):
        n = self._md_n
        pos = np.empty((n, 3), dtype=np.float64) if want_arrays else None
        vel = np.empty((n, 3), dtype=np.float64) if want_arrays else None
        frc = np.empty((n, 3), dtype=np.float64) if want_arrays else None
        vir = np.empty((3, 3), dtype=np.float64) if compute_virial else None
        nhs = np.empty((16,), dtype=np.float64)
        pe, ke, temp = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)

        p_f64 = ctypes.POINTER(ctypes.c_double)
        rc = self.lib.dpa4c_md_capture(
            self.handle, 1 if compute_virial else 0,
            pos.ctypes.data_as(p_f64) if pos is not None else None,
            vel.ctypes.data_as(p_f64) if vel is not None else None,
            frc.ctypes.data_as(p_f64) if frc is not None else None,
            ctypes.byref(pe), ctypes.byref(ke), ctypes.byref(temp),
            vir.ctypes.data_as(p_f64) if vir is not None else None,
            nhs.ctypes.data_as(p_f64),
        )
        if rc != 0:
            raise RuntimeError(f"dpa4c_md_capture failed rc={rc}")
        stress = None
        if vir is not None:
            vol = abs(float(np.linalg.det(self._md_cell)))
            stress = (vir / vol * EV_A3_TO_GPA) if vol > 1e-12 else np.zeros((3, 3), dtype=np.float64)
        if self._md_inv_perm is not None:
            if pos is not None:
                pos = np.ascontiguousarray(pos[self._md_inv_perm])
            if vel is not None:
                vel = np.ascontiguousarray(vel[self._md_inv_perm])
            if frc is not None:
                frc = np.ascontiguousarray(frc[self._md_inv_perm])
        return {
            "positions": pos,
            "velocities": vel,
            "forces": frc,
            "pe_eV": float(pe.value),
            "ke_eV": float(ke.value),
            "etotal_eV": float(pe.value + ke.value),
            "temp_K": float(temp.value),
            "virial_eV": vir,
            "stress_GPa": stress,
            "nh_state": nhs,
        }

    def md_resort_inplace(self) -> None:
        perm_buf = np.empty(self._md_n, dtype=np.int32)
        rc = self.lib.dpa4c_md_resort_inplace(self.handle, perm_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        if rc != 0:
            raise RuntimeError(f"dpa4c_md_resort_inplace failed rc={rc}")
        cur_perm = np.argsort(self._md_inv_perm).astype(np.int64) if self._md_inv_perm is not None else np.arange(self._md_n, dtype=np.int64)
        new_perm = cur_perm[perm_buf]
        inv_p = np.empty(self._md_n, dtype=np.int64)
        inv_p[new_perm] = np.arange(self._md_n, dtype=np.int64)
        self._md_inv_perm = inv_p

    def md_set_positions(self, coords: np.ndarray):
        pos_c, pos_p = _c_f64_p(coords.reshape(self._md_n, 3))
        rc = self.lib.dpa4c_md_set_positions(self.handle, pos_p)
        if rc != 0:
            raise RuntimeError(f"dpa4c_md_set_positions failed rc={rc}")

    def close(self):
        if getattr(self, "handle", None):
            self.lib.dpa4c_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()
