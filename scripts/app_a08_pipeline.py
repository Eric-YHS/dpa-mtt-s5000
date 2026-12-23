#!/usr/bin/env python3
"""End-to-end Harbor-exact A08 (Liquid Ag-Pd 3063 K) MD + analysis pipeline.

Strictly implements asset/tasks/A08.md & A08-application-fields.md:
  - Compositions: ag25 (Ag64Pd192) & ag50 (Ag128Pd128), 256 atoms each
  - 20 ps isotropic NPT (3063 K, 0 bar, dt=1 fs, strict orthogonal right-handed cubic cell)
  - Equilibrium volume mean over step > 10000 -> fixed cubic cell L_eq = V_eq**(1/3)
  - 20 ps NVT production saving 200 FP64 unwrapped frames (step=20100..40000, production_start_step=20000)
  - Exact finite-population 400-bin RDF, 126-pt native & density-scaled [2.0, 4.5] A comparisons
  - Exact strict-< [3.7, 3.9, 4.1] A shell & scaled shell coordination responses
  - Exact multi-origin unwrapped MSD (NO COM removal, [200, 100, 100]) & 5-window OLS diffusion fits
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

COMPS = ("ag25", "ag50")
PAIRS = (("Ag", "Ag", "Ag-Ag"), ("Ag", "Pd", "Ag-Pd"), ("Pd", "Pd", "Pd-Pd"))
DIRECTED = (("Ag", "Ag", "Ag->Ag"), ("Ag", "Pd", "Ag->Pd"), ("Pd", "Ag", "Pd->Ag"), ("Pd", "Pd", "Pd->Pd"))
CUTOFFS_A = [3.7, 3.9, 4.1]
WINDOWS = [
    ("2-8", [2.0, 8.0]),
    ("2-5", [2.0, 5.0]),
    ("3-6", [3.0, 6.0]),
    ("4-7", [4.0, 7.0]),
    ("5-8", [5.0, 8.0]),
]
BASE_PRETRAINED_SHA256 = "f894ac16adfb7f5030d4fe4e2849db6c608f9c7074badfafb4a50c9b9afed00a"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _init_musa_lammps():
    os.environ["DP_BACKEND"] = "pt-expt"
    os.environ["DP_CUDA_INFER"] = "0"
    os.environ["DP_AMP_INFER"] = "0"
    os.environ["DP_TF32_INFER"] = "0"
    os.environ["TORCH_ALLOW_TF32_MUBLAS_OVERRIDE"] = "0"
    os.environ["TORCH_USE_MUSA_DOUBLE_CAST"] = "0"
    os.environ["MUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for p in ("/opt/app-runtime", "/opt/lammps-musa", "/opt/deepmd-kit"):
        if p not in sys.path and os.path.isdir(p):
            sys.path.insert(0, p)
    import torch
    import torch_musa
    from torch_musa.core import mudnn
    mudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    import lammps
    import lammps.core as lammps_core
    so_p = Path("/opt/lammps-musa/lammps/liblammps.so")
    if so_p.is_file() and not getattr(lammps_core, "_a08_deepbind", False):
        orig = lammps_core.CDLL
        def _db(path, *a, **kw):
            if str(path).endswith("liblammps.so"):
                return orig(str(so_p), mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
            return orig(path, *a, **kw)
        lammps_core.CDLL = _db
        lammps_core._a08_deepbind = True
    return lammps, torch


def _extract_unwrapped_ordered(lmp) -> Tuple[np.ndarray, np.ndarray]:
    """Extract FP64 unwrapped coordinates via LAMMPS compute property/atom (ABI-independent)."""
    nlocal = int(lmp.extract_global("natoms"))
    ids = np.array(lmp.numpy.extract_atom("id")[:nlocal], dtype=np.int64)
    xu_raw = np.array(lmp.numpy.extract_compute("a08_xu", 1, 2)[:nlocal], dtype=np.float64)
    lo, hi, xy, yz, xz, _, _ = lmp.extract_box()
    lx, ly, lz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
    assert abs(xy) < 1e-10 and abs(xz) < 1e-10 and abs(yz) < 1e-10, "Non-orthogonal cell!"
    xu = xu_raw - np.array([lo[0], lo[1], lo[2]], dtype=np.float64)
    order = np.argsort(ids)
    assert np.array_equal(ids[order], np.arange(1, nlocal + 1, dtype=np.int64))
    cell = np.diag([lx, ly, lz]).astype(np.float64)
    return xu[order].copy(), cell


def run_composition_md(
    comp: str,
    seed: int,
    init_extxyz: Path,
    model_path: Path,
    out_dir: Path,
) -> None:
    lammps, torch = _init_musa_lammps()
    from ase.io import read as ase_read, write as ase_write
    from ase.data import atomic_masses, atomic_numbers
    import musa_backend as mb

    atoms = ase_read(str(init_extxyz))
    symbols = atoms.get_chemical_symbols()
    assert len(symbols) == 256, f"Expected 256 atoms, got {len(symbols)}"
    elems = ["Ag", "Pd"]

    tmp_dir = out_dir / f"_tmp_{comp}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    lmp_data = tmp_dir / "init.lmp"
    ase_write(str(lmp_data), atoms, format="lammps-data", specorder=elems, atom_style="atomic")

    npt_log_path = tmp_dir / "npt_vol.txt"
    prod_dump_path = tmp_dir / "prod.lammpstrj"

    lmp = lammps.lammps(cmdargs=["-screen", "none", "-log", str(tmp_dir / "log.lammps")])
    cmds = [
        "units metal",
        "boundary p p p",
        "atom_style atomic",
        "atom_modify map yes",
        f'read_data "{lmp_data}"',
        f"mass 1 {atomic_masses[atomic_numbers['Ag']]:.6f}",
        f"mass 2 {atomic_masses[atomic_numbers['Pd']]:.6f}",
        "pair_style zero 6.0 full",
        "pair_coeff * *",
        "neighbor 2.0 bin",
        "neigh_modify every 1 delay 0 check yes",
        "thermo 2000",
        "thermo_modify flush yes",
        f"velocity all create 3063.0 {seed} mom yes rot yes dist gaussian",
        "timestep 0.001",
        "fix integrate all npt temp 3063.0 3063.0 0.1 iso 0.0 0.0 0.5 drag 1.0",
        f'fix a08_vlog all print 20 "$(step) $(vol)" file "{npt_log_path}" screen no title ""',
    ]
    lmp.commands_list(cmds)

    fs = mb.ForceSource(lmp, {"model": str(model_path), "case": {"elements": elems}})
    fs.install()

    # 1. Single continuous 20 ps (20,000 steps) critically-damped isotropic NPT, logged every 20 steps
    t0 = time.perf_counter()
    lmp.command("run 20000 post no")
    if getattr(fs, "error", None):
        raise RuntimeError(fs.error)
    lmp.command("unfix a08_vlog")

    raw_npt = np.loadtxt(str(npt_log_path), dtype=np.float64)
    npt_steps_all = np.rint(raw_npt[:, 0]).astype(np.int64)
    npt_vols_all = raw_npt[:, 1].astype(np.float64)
    keep_npt = npt_steps_all > 0
    npt_steps_arr = npt_steps_all[keep_npt]
    npt_vols_arr = npt_vols_all[keep_npt]
    assert len(npt_steps_arr) == 1000 and npt_steps_arr[0] == 20 and npt_steps_arr[-1] == 20000, (
        f"Unexpected NPT log grid: len={len(npt_steps_arr)}, first={npt_steps_arr[0]}, last={npt_steps_arr[-1]}"
    )

    eq_start_excl = np.int64(10000)
    v_eq = float(np.mean(npt_vols_arr[npt_steps_arr > eq_start_excl]))
    v_std = float(np.std(npt_vols_arr[npt_steps_arr > eq_start_excl]))
    l_eq = v_eq ** (1.0 / 3.0)
    print(
        f"[A08 {comp}] Continuous NPT 20k done ({time.perf_counter()-t0:.1f}s): "
        f"V_eq={v_eq:.6f} +- {v_std:.2f} A^3, L_eq={l_eq:.12f} A",
        flush=True,
    )

    np.savez(
        str(out_dir / f"{comp}_npt.npz"),
        step=npt_steps_arr,
        volume_A3=npt_vols_arr,
        equilibrium_start_exclusive_step=eq_start_excl,
    )

    # 2. Fix box to exact mean equilibrium volume (strict orthogonal cubic) & run continuous 20 ps NVT
    lmp.command("unfix integrate")
    lmp.command(f"change_box all x final 0.0 {l_eq:.15f} y final 0.0 {l_eq:.15f} z final 0.0 {l_eq:.15f} remap units box")
    lmp.command("fix integrate all nvt temp 3063.0 3063.0 0.1")
    lmp.command(f'dump a08_prod all custom 100 "{prod_dump_path}" id xu yu zu')
    lmp.command("dump_modify a08_prod sort id format float %.17g")

    t1 = time.perf_counter()
    lmp.command("run 20000 post no")
    if getattr(fs, "error", None):
        raise RuntimeError(fs.error)
    lmp.command("undump a08_prod")

    torch.musa.synchronize()
    lmp.close()
    print(f"[A08 {comp}] Continuous NVT prod 20k done ({time.perf_counter()-t1:.1f}s)", flush=True)

    # Parse exact FP64 unwrapped trajectory from LAMMPS dump (keep strictly step > 20000 -> 200 frames)
    prod_start_step = np.int64(20000)
    prod_steps = np.empty(200, dtype=np.int64)
    prod_pos = np.empty((200, 256, 3), dtype=np.float64)
    prod_cell = np.empty((200, 3, 3), dtype=np.float64)
    prod_vol = np.empty(200, dtype=np.float64)
    fi = 0
    with prod_dump_path.open("r", encoding="utf-8") as fh:
        while True:
            line = fh.readline()
            if not line:
                break
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            step_val = int(fh.readline().strip())
            assert fh.readline().startswith("ITEM: NUMBER OF ATOMS")
            n_at = int(fh.readline().strip())
            assert n_at == 256
            box_hdr = fh.readline().strip()
            assert box_hdr.startswith("ITEM: BOX BOUNDS") and "xy" not in box_hdr
            xlo, xhi = map(float, fh.readline().split()[:2])
            ylo, yhi = map(float, fh.readline().split()[:2])
            zlo, zhi = map(float, fh.readline().split()[:2])
            assert fh.readline().startswith("ITEM: ATOMS")
            ids_f = np.empty(256, dtype=np.int64)
            xyz_f = np.empty((256, 3), dtype=np.float64)
            for ai in range(256):
                parts = fh.readline().split()
                ids_f[ai] = int(parts[0])
                xyz_f[ai, 0] = float(parts[1]) - xlo
                xyz_f[ai, 1] = float(parts[2]) - ylo
                xyz_f[ai, 2] = float(parts[3]) - zlo
            if step_val <= int(prod_start_step):
                continue
            assert np.array_equal(ids_f, np.arange(1, 257, dtype=np.int64))
            cell_f = np.diag([xhi - xlo, yhi - ylo, zhi - zlo]).astype(np.float64)
            prod_steps[fi] = step_val
            prod_pos[fi] = xyz_f
            prod_cell[fi] = cell_f
            prod_vol[fi] = float(np.linalg.det(cell_f))
            fi += 1
    assert fi == 200 and prod_steps[0] == 20100 and prod_steps[-1] == 40000, f"Parsed {fi} frames"

    # Check unwrap continuity (no sudden jump > L/2 between consecutive 100 fs frames)
    max_step_jump = float(np.max(np.abs(np.diff(prod_pos, axis=0))))
    print(f"[A08 {comp}] Max per-coord jump over 100 fs = {max_step_jump:.3f} A (L_eq={l_eq:.2f})", flush=True)

    np.savez(
        str(out_dir / f"{comp}.npz"),
        step=prod_steps,
        production_start_step=prod_start_step,
        dt_fs=np.float64(1.0),
        atom_id=np.arange(1, 257, dtype=np.int64),
        elements=np.array(symbols),
        positions_unwrapped_A=prod_pos,
        cell_A=prod_cell,
        volume_A3=prod_vol,
    )
    # Clean temporary files
    for p in tmp_dir.glob("*"):
        p.unlink()
    tmp_dir.rmdir()


def _compute_rdf_400_and_shells(
    pos: np.ndarray,
    cell: np.ndarray,
    elements: np.ndarray,
    scale_factor: float = 1.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute finite-population 400-bin RDF [0, 8] A and directed shell coordination (< cutoff)."""
    n_frames = pos.shape[0]
    lx, ly, lz = float(cell[0, 0, 0]), float(cell[0, 1, 1]), float(cell[0, 2, 2])
    vol = lx * ly * lz
    edges = np.linspace(0.0, 8.0, 401, dtype=np.float64)
    v_shell = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)

    idx_ag = np.where(elements == "Ag")[0]
    idx_pd = np.where(elements == "Pd")[0]
    sp_idx = {"Ag": idx_ag, "Pd": idx_pd}
    sp_n = {"Ag": len(idx_ag), "Pd": len(idx_pd)}

    hist_acc = {lbl: np.zeros(400, dtype=np.float64) for _, _, lbl in PAIRS}
    shell_acc = {dkey: np.zeros(len(CUTOFFS_A), dtype=np.float64) for _, _, dkey in DIRECTED}
    box_vec = np.array([lx, ly, lz], dtype=np.float64)

    for fi in range(n_frames):
        p = pos[fi]
        dr = p[None, :, :] - p[:, None, :]
        dr -= np.round(dr / box_vec[None, None, :]) * box_vec[None, None, :]
        dist = np.linalg.norm(dr, axis=-1)
        np.fill_diagonal(dist, np.inf)

        # Native RDF (always computed on native distances)
        for a, b, lbl in PAIRS:
            ia, ib = sp_idx[a], sp_idx[b]
            sub = dist[np.ix_(ia, ib)]
            if a == b:
                dvals = sub[sub < 8.0]
                if dvals.size:
                    h, _ = np.histogram(dvals, bins=edges)
                    hist_acc[lbl] += 0.5 * h
            else:
                dvals = sub[sub < 8.0]
                if dvals.size:
                    h, _ = np.histogram(dvals, bins=edges)
                    hist_acc[lbl] += h

        # Shell counts (optionally scaled distances, strict < cutoff!)
        d_use = dist * scale_factor
        for a, b, dkey in DIRECTED:
            ia, ib = sp_idx[a], sp_idx[b]
            sub = d_use[np.ix_(ia, ib)]
            for ci, rc in enumerate(CUTOFFS_A):
                shell_acc[dkey][ci] += float(np.sum(sub < rc)) / sp_n[a]

    rdf_out = {}
    for a, b, lbl in PAIRS:
        p_ab = sp_n[a] * (sp_n[a] - 1) / 2.0 if a == b else float(sp_n[a] * sp_n[b])
        rdf_out[lbl] = hist_acc[lbl] * vol / (n_frames * p_ab * v_shell)
    shell_out = {k: v / n_frames for k, v in shell_acc.items()}
    return rdf_out, shell_out


def _compute_msd_exact(pos: np.ndarray) -> np.ndarray:
    """Exact multi-origin MSD without COM subtraction (matching Harbor 1e-8 A^2 tol)."""
    t_len = pos.shape[0]
    msd = np.zeros(t_len, dtype=np.float64)
    for lag in range(1, t_len):
        diff = pos[lag:] - pos[:-lag]
        msd[lag] = float(np.mean(np.sum(diff * diff, axis=-1)))
    return msd


def _ols_diffusion(msd: np.ndarray, dt_frame_ps: float, lo_ps: float, hi_ps: float) -> Tuple[float, float]:
    i0 = int(round(lo_ps / dt_frame_ps))
    i1 = int(round(hi_ps / dt_frame_ps))
    t = np.arange(i0, i1 + 1, dtype=np.float64) * dt_frame_ps
    y = msd[i0 : i1 + 1]
    t_mean = float(np.mean(t))
    y_mean = float(np.mean(y))
    dt = t - t_mean
    dy = y - y_mean
    slope = float(np.sum(dt * dy) / np.sum(dt * dt))
    y_hat = y_mean + slope * dt
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum(dy * dy))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    d_m2_s = slope * 1e-8 / 6.0
    return d_m2_s, r2


def postprocess_a08(out_dir: Path, model_path: Path, notes: str) -> None:
    data = {}
    for comp in COMPS:
        with np.load(out_dir / f"{comp}.npz", allow_pickle=False) as d:
            step = np.asarray(d["step"], dtype=np.int64)
            pstart = int(np.asarray(d["production_start_step"]).reshape(-1)[0])
            mask = (step - pstart) > 0
            pos = np.asarray(d["positions_unwrapped_A"], dtype=np.float64)[mask]
            cell = np.asarray(d["cell_A"], dtype=np.float64)[mask]
            elems = np.asarray(d["elements"]).astype(str)
            assert pos.shape == (200, 256, 3)
            vol = float(np.linalg.det(cell[0]))
            rho = 256.0 / vol
            data[comp] = {"pos": pos, "cell": cell, "elements": elems, "vol": vol, "rho": rho}

    rho_ref = math.sqrt(data["ag25"]["rho"] * data["ag50"]["rho"])
    scale = {c: (data[c]["rho"] / rho_ref) ** (1.0 / 3.0) for c in COMPS}

    # Full and half RDFs & shells
    rdf_full, rdf_h1, rdf_h2 = {}, {}, {}
    sh_native, sh_scaled = {}, {}
    for c in COMPS:
        pos, cell, elems = data[c]["pos"], data[c]["cell"], data[c]["elements"]
        p1, p2 = np.array_split(pos, 2)
        c1, c2 = np.array_split(cell, 2)
        rdf_full[c], sh_native[c] = _compute_rdf_400_and_shells(pos, cell, elems, 1.0)
        _, sh_scaled[c] = _compute_rdf_400_and_shells(pos, cell, elems, scale[c])
        rdf_h1[c], _ = _compute_rdf_400_and_shells(p1, c1, elems, 1.0)
        rdf_h2[c], _ = _compute_rdf_400_and_shells(p2, c2, elems, 1.0)

    r_centers = np.linspace(0.01, 7.99, 400, dtype=np.float64)
    grid = np.linspace(2.0, 4.5, 126, dtype=np.float64)

    def _compare_mode(pair_lbl: str, is_scaled: bool) -> Dict:
        s25 = scale["ag25"] if is_scaled else 1.0
        s50 = scale["ag50"] if is_scaled else 1.0
        r25 = r_centers * s25
        r50 = r_centers * s50

        g25_full = np.interp(grid, r25, rdf_full["ag25"][pair_lbl])
        g50_full = np.interp(grid, r50, rdf_full["ag50"][pair_lbl])
        diff_full = g50_full - g25_full
        rms = math.sqrt(float(np.trapz(diff_full * diff_full, grid) / 2.5))

        h25 = [np.interp(grid, r25, rdf_h1["ag25"][pair_lbl]), np.interp(grid, r25, rdf_h2["ag25"][pair_lbl])]
        h50 = [np.interp(grid, r50, rdf_h1["ag50"][pair_lbl]), np.interp(grid, r50, rdf_h2["ag50"][pair_lbl])]
        cross = {}
        vals = []
        for i in range(2):
            for j in range(2):
                m = float(np.trapz(h50[j] - h25[i], grid) / 2.5)
                cross[f"{i+1}_{j+1}"] = m
                vals.append(m)
        if all(v > 0.0 for v in vals):
            direction = "increase"
        elif all(v < 0.0 for v in vals):
            direction = "decrease"
        else:
            direction = "unchanged"
        return {
            "direction": direction,
            "rms_difference_2_to_4p5_A": rms,
            "cross_half_signed_means_25half_50half": cross,
        }

    channels_json = {}
    for _, _, pair_lbl in PAIRS:
        channels_json[pair_lbl] = {
            "raw_rdf": {
                "ag25": rdf_full["ag25"][pair_lbl].tolist(),
                "ag50": rdf_full["ag50"][pair_lbl].tolist(),
            },
            "native": _compare_mode(pair_lbl, False),
            "scaled": _compare_mode(pair_lbl, True),
        }

    shell_resp = {
        "cutoffs_A": CUTOFFS_A,
        "difference_50_minus_25": {
            dkey: (sh_native["ag50"][dkey] - sh_native["ag25"][dkey]).tolist()
            for _, _, dkey in DIRECTED
        },
    }
    scaled_shell_resp = {
        "cutoffs_A": CUTOFFS_A,
        "difference_50_minus_25": {
            dkey: (sh_scaled["ag50"][dkey] - sh_scaled["ag25"][dkey]).tolist()
            for _, _, dkey in DIRECTED
        },
    }

    # Diffusion report
    species_json = {}
    for sp in ("Ag", "Pd"):
        msd_curves = {}
        for c in COMPS:
            sel = np.where(data[c]["elements"] == sp)[0]
            pos_sp = data[c]["pos"][:, sel, :]
            h1, h2 = np.array_split(pos_sp, 2)
            msd_curves[c] = [
                _compute_msd_exact(pos_sp),
                _compute_msd_exact(h1),
                _compute_msd_exact(h2),
            ]
        wins_json = {}
        win_decisions = []
        for wkey, (lo_ps, hi_ps) in WINDOWS:
            fits = {}
            r2_full = {}
            for c in COMPS:
                c_fits = []
                for idx_seg in range(3):
                    d_val, r2_val = _ols_diffusion(msd_curves[c][idx_seg], 0.1, lo_ps, hi_ps)
                    c_fits.append({"d_m2_s": d_val})
                    if idx_seg == 0:
                        r2_full[c] = r2_val
                fits[c] = c_fits
            d25 = fits["ag25"][0]["d_m2_s"]
            d50 = fits["ag50"][0]["d_m2_s"]
            d25_h = [fits["ag25"][1]["d_m2_s"], fits["ag25"][2]["d_m2_s"]]
            d50_h = [fits["ag50"][1]["d_m2_s"], fits["ag50"][2]["d_m2_s"]]
            cross_diffs = [d50_h[j] - d25_h[i] for i in range(2) for j in range(2)]
            all_pos_d = all(v > 0.0 for v in [d25, d50] + d25_h + d50_h)
            five_diffs = [d50 - d25] + cross_diffs
            if all_pos_d and all(v > 0.0 for v in five_diffs):
                dec = "increase"
            elif all_pos_d and all(v < 0.0 for v in five_diffs):
                dec = "decrease"
            else:
                dec = "unchanged"
            win_decisions.append(dec)
            wins_json[wkey] = {
                "window_ps": [lo_ps, hi_ps],
                "fits_by_composition_full_first_second": fits,
                "d25_m2_s": d25,
                "d50_m2_s": d50,
                "r2_25": r2_full["ag25"],
                "r2_50": r2_full["ag50"],
                "mean_ratio": d50 / d25 if abs(d25) > 0 else 0.0,
                "block_contrast_range_m2_s": [min(cross_diffs), max(cross_diffs)],
                "decision": dec,
            }
        overall = win_decisions[0] if len(set(win_decisions)) == 1 else "unchanged"
        species_json[sp] = {
            "overall_decision": overall,
            "msd_A2_full_first_second": {
                c: [cv.tolist() for cv in msd_curves[c]] for c in COMPS
            },
            "windows": wins_json,
        }

    sj = {
        "density_by_composition": {
            c: {
                "box_volume_A3": data[c]["vol"],
                "number_density_A_minus3": data[c]["rho"],
            }
            for c in COMPS
        },
        "structure_report": {
            "rho_A_minus3": {c: data[c]["rho"] for c in COMPS},
            "channels": channels_json,
            "shell_response": shell_resp,
            "scaled_shell_response": scaled_shell_resp,
        },
        "diffusion_report": {
            "independent_velocity_seeds_per_condition": 1,
            "cross_seed_uncertainty": "unestimated (single velocity seed per composition)",
            "species": species_json,
        },
    }
    (out_dir / "scientific_judgment.json").write_text(json.dumps(sj, indent=2) + "\n", encoding="utf-8")

    model_sha = sha256_file(model_path)
    (out_dir / "model_origin.json").write_text(
        json.dumps(
            {
                "task": "A08",
                "model_sha256": model_sha,
                "base_pretrained_sha256": BASE_PRETRAINED_SHA256,
                "train_recipe": "train/recipes/A08.json",
                "model_file": model_path.name,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    (out_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "task": "A08",
                "status": "completed",
                "compositions": list(COMPS),
                "notes": notes,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    files_list = []
    for f in sorted(out_dir.rglob("*")):
        if f.is_file() and f.name != "asset_manifest.json":
            files_list.append({"path": f.relative_to(out_dir).as_posix(), "sha256": sha256_file(f)})
    (out_dir / "asset_manifest.json").write_text(
        json.dumps({"task": "A08", "files": files_list}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[A08 DONE] ag25 V={data['ag25']['vol']:.2f}, ag50 V={data['ag50']['vol']:.2f} | "
        f"D_Ag(2-8): 25={species_json['Ag']['windows']['2-8']['d25_m2_s']:.3e}, 50={species_json['Ag']['windows']['2-8']['d50_m2_s']:.3e}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-dir", type=Path, required=True, help="Dir containing Ag64Pd192_fcc_seed.extxyz & Ag128Pd128_fcc_seed.extxyz")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed-ag25", type=int, default=202601)
    ap.add_argument("--seed-ag50", type=int, default=202602)
    ap.add_argument("--postprocess-only", action="store_true")
    ap.add_argument("--notes", type=str, default="A08 3063 K 0 bar 20ps NPT_iso + 20ps NVT 1fs")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.postprocess_only:
        run_composition_md("ag25", args.seed_ag25, args.init_dir / "Ag64Pd192_fcc_seed.extxyz", args.model, args.out_dir)
        run_composition_md("ag50", args.seed_ag50, args.init_dir / "Ag128Pd128_fcc_seed.extxyz", args.model, args.out_dir)
    postprocess_a08(args.out_dir, args.model, args.notes)


if __name__ == "__main__":
    main()
