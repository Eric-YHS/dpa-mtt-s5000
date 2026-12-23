#!/usr/bin/env python3
"""Pure ctypes client + parameter packer/unpacker for Stage-1 `libdpa4c_train.so`.

Handles:
  - Packing all 17 trainable parameter tensors of DPA4C-Nano into flat `theta[28889]` (K <= 4 active elements)
  - Unpacking updated `theta[28889]` + `out_bias` back into a standard DeepMD `model.ckpt.pt`
    (updating BOTH `_networks` and `_module_networks` + `_extra_state['train_infos']`)
  - Least-squares `change_out_bias` matching DeepMD `--finetune`
  - Driving `libdpa4c_train.so` for validation, gradient verification, profiling, and zero-sync training chunks
"""
from __future__ import annotations

import copy
import ctypes
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# Flat packed trainable parameter layout (`d_theta[28889]`, matches emit_train_part1.py & dpa4c_train_engine.cpp)
OFF_FREQS = 0       # (16,)
OFF_RE_W0 = 16      # (16, 48)
OFF_RE_W1 = 784     # (24, 8)
OFF_TE    = 976     # (4, 8)   active local types K <= 4
OFF_PF_W0 = 1008    # (16, 96)
OFF_PF_W1 = 2544    # (48, 16)
OFF_WA1   = 3312    # (4, 4)
OFF_WA2   = 3328    # (4, 4)
OFF_WP2   = 3344    # (4, 2)
OFF_W0    = 3352    # (70, 96)
OFF_B0    = 10072   # (96,)
OFF_W1    = 10168   # (96, 96)
OFF_B1    = 19384   # (96,)
OFF_W2    = 19480   # (96, 96)
OFF_B2    = 28696   # (96,)
OFF_W3    = 28792   # (96,)
OFF_B3    = 28888   # (1,)
N_THETA   = 28889

PFX = "model.Default.atomic_model."
DPFX = PFX + "descriptor."
FPFX_NET = PFX + "fitting_net.nets._networks.0.layers."
FPFX_MOD = PFX + "fitting_net.nets._module_networks.0.layers."


def _f32_p(arr: np.ndarray):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _i32_p(arr: np.ndarray):
    a = np.ascontiguousarray(arr, dtype=np.int32)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def pack_theta_from_sd(sd: dict, active_gtypes: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack all 17 trainable parameter tensors from DeepMD state_dict into flat float32 `theta[28889]`."""
    K = len(active_gtypes)
    assert 1 <= K <= 4, f"Expected 1..4 active elements, got K={K}"
    th = np.zeros(N_THETA, dtype=np.float32)

    th[OFF_FREQS : OFF_FREQS + 16]   = sd[DPFX + "radial_basis.adam_freqs"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    th[OFF_RE_W0 : OFF_RE_W0 + 768]  = sd[DPFX + "radial_embedding.layers.0.w"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    th[OFF_RE_W1 : OFF_RE_W1 + 192]  = sd[DPFX + "radial_embedding.layers.1.w"].detach().cpu().numpy().astype(np.float32).reshape(-1)

    te_full = sd[DPFX + "type_embedding.adam_type_embedding"].detach().cpu().numpy().astype(np.float32)
    te_loc = np.zeros((4, 8), dtype=np.float32)
    for li, gt in enumerate(active_gtypes):
        te_loc[li] = te_full[gt]
    th[OFF_TE : OFF_TE + 32]         = te_loc.reshape(-1)

    th[OFF_PF_W0 : OFF_PF_W0 + 1536] = sd[DPFX + "pair_film.network.layers.0.w"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    th[OFF_PF_W1 : OFF_PF_W1 + 768]  = sd[DPFX + "pair_film.network.layers.1.w"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    th[OFF_WA1   : OFF_WA1   + 16]   = sd[DPFX + "readout.channel_alignment.0.w"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    th[OFF_WA2   : OFF_WA2   + 16]   = sd[DPFX + "readout.channel_alignment.1.w"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    th[OFF_WP2   : OFF_WP2   + 8]    = sd[DPFX + "readout.probe_projections.1.w"].detach().cpu().numpy().astype(np.float32).reshape(-1)

    th[OFF_W0 : OFF_W0 + 6720]       = sd[FPFX_NET + "0.w"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    th[OFF_B0 : OFF_B0 + 96]         = sd[FPFX_NET + "0.b"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    th[OFF_W1 : OFF_W1 + 9216]       = sd[FPFX_NET + "1.w"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    th[OFF_B1 : OFF_B1 + 96]         = sd[FPFX_NET + "1.b"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    th[OFF_W2 : OFF_W2 + 9216]       = sd[FPFX_NET + "2.w"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    th[OFF_B2 : OFF_B2 + 96]         = sd[FPFX_NET + "2.b"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    th[OFF_W3 : OFF_W3 + 96]         = sd[FPFX_NET + "3.w"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    th[OFF_B3 : OFF_B3 + 1]          = sd[FPFX_NET + "3.b"].detach().cpu().numpy().astype(np.float32).reshape(-1)

    mean = np.ascontiguousarray(sd[DPFX + "mean"].detach().cpu().numpy(), dtype=np.float32).reshape(70)
    inv_std = np.ascontiguousarray(1.0 / sd[DPFX + "stddev"].detach().cpu().numpy().astype(np.float32), dtype=np.float32).reshape(70)
    return th, mean, inv_std


def unpack_theta_to_list(th: np.ndarray, active_gtypes: List[int], n_types_full: int = 119) -> List[np.ndarray]:
    """Unpack flat `th[28889]` (or `grad[28889]`) into the exact 17-tensor list matching `verify_train_analytic.py`."""
    te_full = np.zeros((n_types_full, 8), dtype=np.float32)
    te_loc = th[OFF_TE : OFF_TE + 32].reshape(4, 8)
    for li, gt in enumerate(active_gtypes):
        te_full[gt] = te_loc[li]
    return [
        th[OFF_FREQS : OFF_FREQS + 16].reshape(1, 16),
        th[OFF_RE_W0 : OFF_RE_W0 + 768].reshape(16, 48),
        th[OFF_RE_W1 : OFF_RE_W1 + 192].reshape(24, 8),
        te_full,
        th[OFF_PF_W0 : OFF_PF_W0 + 1536].reshape(16, 96),
        th[OFF_PF_W1 : OFF_PF_W1 + 768].reshape(48, 16),
        th[OFF_WA1   : OFF_WA1   + 16].reshape(4, 4),
        th[OFF_WA2   : OFF_WA2   + 16].reshape(4, 4),
        th[OFF_WP2   : OFF_WP2   + 8].reshape(4, 2),
        th[OFF_W0    : OFF_W0    + 6720].reshape(70, 96),
        th[OFF_B0    : OFF_B0    + 96].reshape(96,),
        th[OFF_W1    : OFF_W1    + 9216].reshape(96, 96),
        th[OFF_B1    : OFF_B1    + 96].reshape(96,),
        th[OFF_W2    : OFF_W2    + 9216].reshape(96, 96),
        th[OFF_B2    : OFF_B2    + 96].reshape(96,),
        th[OFF_W3    : OFF_W3    + 96].reshape(96, 1),
        th[OFF_B3    : OFF_B3    + 1].reshape(1,),
    ]


def save_deepmd_checkpoint(
    pretrained_ckpt: dict,
    theta: np.ndarray,
    active_gtypes: List[int],
    out_bias_full: np.ndarray,
    out_path: Path,
    step: int,
    last_lr: float = 0.0,
) -> None:
    """Write updated parameters + out_bias to a standard DeepMD `model.ckpt.pt` ready for `dp --pt-expt freeze`."""
    ckpt = copy.deepcopy(pretrained_ckpt)
    sd = ckpt["model"]

    # Update out_bias (float64 [1, 118, 1])
    ob = sd[PFX + "out_bias"].clone()
    ob[0, :, 0] = torch.from_numpy(np.asarray(out_bias_full, dtype=np.float64))
    sd[PFX + "out_bias"] = ob

    # Update all 9 descriptor tensors
    sd[DPFX + "radial_basis.adam_freqs"] = torch.from_numpy(theta[OFF_FREQS : OFF_FREQS + 16].reshape(1, 16).copy())
    sd[DPFX + "radial_embedding.layers.0.w"] = torch.from_numpy(theta[OFF_RE_W0 : OFF_RE_W0 + 768].reshape(16, 48).copy())
    sd[DPFX + "radial_embedding.layers.1.w"] = torch.from_numpy(theta[OFF_RE_W1 : OFF_RE_W1 + 192].reshape(24, 8).copy())

    te = sd[DPFX + "type_embedding.adam_type_embedding"].clone()
    te_loc = theta[OFF_TE : OFF_TE + 32].reshape(4, 8)
    for li, gt in enumerate(active_gtypes):
        te[gt] = torch.from_numpy(te_loc[li].copy())
    sd[DPFX + "type_embedding.adam_type_embedding"] = te

    sd[DPFX + "pair_film.network.layers.0.w"] = torch.from_numpy(theta[OFF_PF_W0 : OFF_PF_W0 + 1536].reshape(16, 96).copy())
    sd[DPFX + "pair_film.network.layers.1.w"] = torch.from_numpy(theta[OFF_PF_W1 : OFF_PF_W1 + 768].reshape(48, 16).copy())
    sd[DPFX + "readout.channel_alignment.0.w"] = torch.from_numpy(theta[OFF_WA1 : OFF_WA1 + 16].reshape(4, 4).copy())
    sd[DPFX + "readout.channel_alignment.1.w"] = torch.from_numpy(theta[OFF_WA2 : OFF_WA2 + 16].reshape(4, 4).copy())
    sd[DPFX + "readout.probe_projections.1.w"] = torch.from_numpy(theta[OFF_WP2 : OFF_WP2 + 8].reshape(4, 2).copy())

    # Update all 8 fitting net tensors in BOTH _networks AND _module_networks!
    fit_map = [
        ("0.w", theta[OFF_W0 : OFF_W0 + 6720].reshape(70, 96)),
        ("0.b", theta[OFF_B0 : OFF_B0 + 96].reshape(96,)),
        ("1.w", theta[OFF_W1 : OFF_W1 + 9216].reshape(96, 96)),
        ("1.b", theta[OFF_B1 : OFF_B1 + 96].reshape(96,)),
        ("2.w", theta[OFF_W2 : OFF_W2 + 9216].reshape(96, 96)),
        ("2.b", theta[OFF_B2 : OFF_B2 + 96].reshape(96,)),
        ("3.w", theta[OFF_W3 : OFF_W3 + 96].reshape(96, 1)),
        ("3.b", theta[OFF_B3 : OFF_B3 + 1].reshape(1,)),
    ]
    for suf, arr in fit_map:
        t = torch.from_numpy(arr.copy())
        if (FPFX_NET + suf) in sd:
            sd[FPFX_NET + suf] = t.clone()
        if (FPFX_MOD + suf) in sd:
            sd[FPFX_MOD + suf] = t.clone()

    extra = sd.setdefault("_extra_state", {})
    extra["train_infos"] = {"lr": float(last_lr), "step": int(step)}
    torch.save(ckpt, str(out_path))


class Dpa4cTrainClient:
    def __init__(self, opt_dir: str | Path):
        self.opt_dir = Path(opt_dir)
        so_path = self.opt_dir / "libdpa4c_train.so"
        mubin_dir = self.opt_dir / "train_mubins"
        if not so_path.is_file():
            raise FileNotFoundError(f"Missing {so_path}")
        if not (mubin_dir / "manifest.json").is_file():
            raise FileNotFoundError(f"Missing {mubin_dir / 'manifest.json'}")

        self.lib = ctypes.CDLL(str(so_path))
        self._bind()
        self.handle = self.lib.dpa4c_train_create(str(mubin_dir).encode("utf-8"))
        if not self.handle:
            raise RuntimeError(f"dpa4c_train_create failed for {mubin_dir}")

    def _bind(self):
        L = self.lib
        c_vp = ctypes.c_void_p
        c_fp = ctypes.POINTER(ctypes.c_float)
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int32)

        L.dpa4c_train_create.argtypes = [ctypes.c_char_p]
        L.dpa4c_train_create.restype = c_vp
        L.dpa4c_train_destroy.argtypes = [c_vp]
        L.dpa4c_train_destroy.restype = None

        L.dpa4c_train_set_model.argtypes = [c_vp, ctypes.c_int, c_fp, c_fp, c_fp]
        L.dpa4c_train_set_model.restype = ctypes.c_int
        L.dpa4c_train_reset_adam.argtypes = [c_vp]
        L.dpa4c_train_reset_adam.restype = ctypes.c_int

        L.dpa4c_train_add_frame.argtypes = [
            c_vp, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip,
            c_fp, c_fp, c_fp, c_fp, c_fp, c_fp,
            c_fp, c_fp, c_fp, c_fp, c_fp,
        ]
        L.dpa4c_train_add_frame.restype = ctypes.c_int

        L.dpa4c_train_update_frame_etgt.argtypes = [c_vp, ctypes.c_int, ctypes.c_float]
        L.dpa4c_train_update_frame_etgt.restype = ctypes.c_int

        L.dpa4c_train_make_batch.argtypes = [c_vp, ctypes.c_int, c_ip]
        L.dpa4c_train_make_batch.restype = ctypes.c_int

        L.dpa4c_train_clear_host_cache.argtypes = [c_vp]
        L.dpa4c_train_clear_host_cache.restype = ctypes.c_int

        L.dpa4c_train_add_frame_raw.argtypes = [
            c_vp, ctypes.c_int, ctypes.c_float, ctypes.c_double,
            c_ip, c_dp, c_dp, c_fp,
        ]
        L.dpa4c_train_add_frame_raw.restype = ctypes.c_int

        L.dpa4c_train_eval_frame.argtypes = [c_vp, ctypes.c_int, ctypes.c_float, ctypes.c_float, c_fp]
        L.dpa4c_train_eval_frame.restype = ctypes.c_int

        L.dpa4c_train_step_grads.argtypes = [c_vp, ctypes.c_int, ctypes.c_float, ctypes.c_float, c_fp, c_fp]
        L.dpa4c_train_step_grads.restype = ctypes.c_int

        L.dpa4c_train_profile_step.argtypes = [c_vp, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, c_dp]
        L.dpa4c_train_profile_step.restype = ctypes.c_int

        L.dpa4c_train_run_chunk.argtypes = [
            c_vp, ctypes.c_int, c_ip, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, c_fp, c_fp, c_dp, c_dp, c_dp,
        ]
        L.dpa4c_train_run_chunk.restype = ctypes.c_int

        L.dpa4c_train_run_chunk_pers.argtypes = [
            c_vp, ctypes.c_int, c_ip, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_fp, c_fp, c_dp, c_dp, c_dp,
        ]
        L.dpa4c_train_run_chunk_pers.restype = ctypes.c_int

        L.dpa4c_train_get_theta.argtypes = [c_vp, c_fp]
        L.dpa4c_train_get_theta.restype = ctypes.c_int

    def close(self):
        if getattr(self, "handle", None):
            self.lib.dpa4c_train_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def set_model(self, K: int, theta: np.ndarray, mean: np.ndarray, inv_std: np.ndarray):
        a0, p0 = _f32_p(theta)
        a1, p1 = _f32_p(mean)
        a2, p2 = _f32_p(inv_std)
        rc = self.lib.dpa4c_train_set_model(self.handle, int(K), p0, p1, p2)
        if rc != 0:
            raise RuntimeError(f"dpa4c_train_set_model failed rc={rc}")

    def add_frame(self, fr: Dict[str, np.ndarray]) -> int:
        N = int(fr["N"]); E = int(fr["E"]); e_tgt = float(fr["e_target_net"])
        u_soa = np.ascontiguousarray(fr["u"].T, dtype=np.float32) if E > 0 else np.empty((0,), dtype=np.float32)
        b2_soa = np.ascontiguousarray(fr["b2"].T, dtype=np.float32) if E > 0 else np.empty((0,), dtype=np.float32)
        arrs = [
            _i32_p(fr["ltype"]), _i32_p(fr["src"]), _i32_p(fr["dst"]),
            _i32_p(fr["pair_idx"]), _i32_p(fr["row_ptr"]), _i32_p(fr["col_ptr"]),
            _i32_p(fr["src_edge_idx"]),
            _f32_p(fr["r"]), _f32_p(fr["inv_r"]), _f32_p(u_soa),
            _f32_p(fr["chi"]), _f32_p(fr["dchi_dr"]), _f32_p(b2_soa),
            _f32_p(fr["div0"]), _f32_p(fr["divp"]), _f32_p(fr["inv0"]), _f32_p(fr["invp"]),
            _f32_p(fr["f_true"]),
        ]
        fid = self.lib.dpa4c_train_add_frame(
            self.handle, N, E, ctypes.c_float(e_tgt),
            *(p for _, p in arrs),
        )
        if fid < 0:
            raise RuntimeError(f"dpa4c_train_add_frame failed rc={fid}")
        return int(fid)

    def update_frame_etgt(self, fid: int, e_target_net: float):
        rc = self.lib.dpa4c_train_update_frame_etgt(self.handle, int(fid), ctypes.c_float(e_target_net))
        if rc != 0:
            raise RuntimeError(f"update_frame_etgt failed rc={rc}")

    def make_batch(self, fids: List[int] | np.ndarray) -> int:
        arr, ptr = _i32_p(np.asarray(fids, dtype=np.int32).reshape(-1))
        fid = self.lib.dpa4c_train_make_batch(self.handle, int(len(arr)), ptr)
        if fid < 0:
            raise RuntimeError(f"dpa4c_train_make_batch failed rc={fid}")
        return int(fid)

    def clear_host_cache(self):
        self.lib.dpa4c_train_clear_host_cache(self.handle)

    def add_frame_raw(
        self,
        ltype: np.ndarray,
        pos: np.ndarray,
        cell: np.ndarray,
        e_target_net: float,
        f_true: np.ndarray,
        rcut: float = 6.0,
    ) -> int:
        lt_a, lt_p = _i32_p(ltype)
        pos_a = np.ascontiguousarray(pos, dtype=np.float64)
        cell_a = np.ascontiguousarray(cell, dtype=np.float64)
        ft_a, ft_p = _f32_p(f_true)
        fid = self.lib.dpa4c_train_add_frame_raw(
            self.handle, int(len(lt_a)), ctypes.c_float(e_target_net), ctypes.c_double(rcut),
            lt_p,
            pos_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cell_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ft_p,
        )
        if fid < 0:
            raise RuntimeError(f"dpa4c_train_add_frame_raw failed rc={fid}")
        return int(fid)

    def eval_frame(self, fid: int, pe: float = 1.0, pf: float = 1.0) -> np.ndarray:
        sc = np.zeros(4, dtype=np.float32)
        _, p_sc = _f32_p(sc)
        rc = self.lib.dpa4c_train_eval_frame(self.handle, int(fid), ctypes.c_float(pe), ctypes.c_float(pf), p_sc)
        if rc != 0:
            raise RuntimeError(f"eval_frame failed rc={rc}")
        return sc

    def step_grads(self, fid: int, pe: float, pf: float) -> Tuple[np.ndarray, np.ndarray]:
        g = np.zeros(N_THETA, dtype=np.float32)
        sc = np.zeros(4, dtype=np.float32)
        _, pg = _f32_p(g)
        _, psc = _f32_p(sc)
        rc = self.lib.dpa4c_train_step_grads(self.handle, int(fid), ctypes.c_float(pe), ctypes.c_float(pf), pg, psc)
        if rc != 0:
            raise RuntimeError(f"step_grads failed rc={rc}")
        return g, sc

    def profile_step(self, fid: int, pe: float, pf: float, lr: float = 1e-3) -> np.ndarray:
        us = np.zeros(10, dtype=np.float64)
        rc = self.lib.dpa4c_train_profile_step(
            self.handle, int(fid), ctypes.c_float(pe), ctypes.c_float(pf), ctypes.c_float(lr),
            us.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"profile_step failed rc={rc}")
        return us

    def run_chunk(
        self,
        frame_ids: np.ndarray,
        start_step: int,
        decay_steps: int,
        start_lr: float,
        decay_rate: float,
        start_pref_e: float,
        limit_pref_e: float,
        start_pref_f: float,
        limit_pref_f: float,
        val_fid: int = -1,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        fids_a, fids_p = _i32_p(frame_ids)
        trn_sc = np.zeros(4, dtype=np.float32)
        val_sc = np.zeros(4, dtype=np.float32)
        last_lr = ctypes.c_double(0.0)
        last_pe = ctypes.c_double(0.0)
        last_pf = ctypes.c_double(0.0)
        rc = self.lib.dpa4c_train_run_chunk(
            self.handle, int(len(fids_a)), fids_p, int(start_step), int(decay_steps),
            ctypes.c_double(start_lr), ctypes.c_double(decay_rate),
            ctypes.c_double(start_pref_e), ctypes.c_double(limit_pref_e),
            ctypes.c_double(start_pref_f), ctypes.c_double(limit_pref_f),
            ctypes.c_float(beta1), ctypes.c_float(beta2), ctypes.c_float(eps),
            int(val_fid),
            trn_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            val_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(last_lr), ctypes.byref(last_pe), ctypes.byref(last_pf),
        )
        if rc != 0:
            raise RuntimeError(f"run_chunk failed rc={rc}")
        return trn_sc, val_sc, float(last_lr.value), float(last_pe.value), float(last_pf.value)

    def run_chunk_pers(
        self,
        frame_ids: np.ndarray,
        start_step: int,
        decay_steps: int,
        start_lr: float,
        decay_rate: float,
        start_pref_e: float,
        limit_pref_e: float,
        start_pref_f: float,
        limit_pref_f: float,
        val_fid: int = -1,
        G_grid: int = 56,
        G_fit: int = 28,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        fids_a, fids_p = _i32_p(frame_ids)
        trn_sc = np.zeros(4, dtype=np.float32)
        val_sc = np.zeros(4, dtype=np.float32)
        last_lr = ctypes.c_double(0.0)
        last_pe = ctypes.c_double(0.0)
        last_pf = ctypes.c_double(0.0)
        rc = self.lib.dpa4c_train_run_chunk_pers(
            self.handle, int(len(fids_a)), fids_p, int(start_step), int(decay_steps),
            ctypes.c_double(start_lr), ctypes.c_double(decay_rate),
            ctypes.c_double(start_pref_e), ctypes.c_double(limit_pref_e),
            ctypes.c_double(start_pref_f), ctypes.c_double(limit_pref_f),
            ctypes.c_float(beta1), ctypes.c_float(beta2), ctypes.c_float(eps),
            int(val_fid), int(G_grid), int(G_fit),
            trn_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            val_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(last_lr), ctypes.byref(last_pe), ctypes.byref(last_pf),
        )
        if rc != 0:
            raise RuntimeError(f"run_chunk_pers failed rc={rc}")
        return trn_sc, val_sc, float(last_lr.value), float(last_pe.value), float(last_pf.value)

    def get_theta(self) -> np.ndarray:
        th = np.zeros(N_THETA, dtype=np.float32)
        _, p = _f32_p(th)
        rc = self.lib.dpa4c_train_get_theta(self.handle, p)
        if rc != 0:
            raise RuntimeError(f"get_theta failed rc={rc}")
        return th
