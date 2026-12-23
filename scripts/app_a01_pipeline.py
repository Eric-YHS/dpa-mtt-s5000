#!/usr/bin/env python3
"""End-to-end Harbor-exact A01 (Liquid CrCoNi 2684 K) MD + analysis pipeline.

Strictly implements asset/tasks/A01.md & A01-application-fields.md:
  - 3 independent velocity seeds (101, 202, 303), 72-atom CrCoNi_frame505_72.extxyz
  - Isotropic NPT (2684 K, 0 bar, dt=3 fs), 5000 equil + 20000 prod, dump every 10 steps (2000 frames)
  - Exact finite-population pRDF (175 bins 0.01..3.49 A, P_aa=N_a(N_a-1)/2=276, P_ab=576, 5 blocks)
  - Exact PCG64 stratified permutation test (seed=314159, draws=999, r_c=3.5 stable-sorted 3x24 strata)
  - Exact Holm-Bonferroni over 27 ordered pairs & "two consecutive 1000-frame halves"
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SPECIES_ORDER = ["Cr", "Co", "Ni"]
SP_TO_IDX = {s: i for i, s in enumerate(SPECIES_ORDER)}
SHELLS_A = [3.3, 3.5, 3.7]
PRDF_PAIRS = [
    ("Cr", "Cr", "CrCr"),
    ("Cr", "Co", "CrCo"),
    ("Cr", "Ni", "CrNi"),
    ("Co", "Co", "CoCo"),
    ("Co", "Ni", "CoNi"),
    ("Ni", "Ni", "NiNi"),
]
SEEDS_DEFAULT = [101, 202, 303]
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
    if so_p.is_file() and not getattr(lammps_core, "_a01_deepbind", False):
        orig = lammps_core.CDLL
        def _db(path, *a, **kw):
            if str(path).endswith("liblammps.so"):
                return orig(str(so_p), mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
            return orig(path, *a, **kw)
        lammps_core.CDLL = _db
        lammps_core._a01_deepbind = True
    return lammps, torch


def run_seed_md(
    seed: int,
    init_extxyz: Path,
    model_path: Path,
    model_sha: str,
    run_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    lammps, torch = _init_musa_lammps()
    from ase.io import read as ase_read, write as ase_write
    from ase.data import atomic_masses, atomic_numbers
    import musa_backend as mb

    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"a01_seed_{seed}"
    condition_id = f"A01_2684K_0bar_npt_s{seed}"

    atoms = ase_read(str(init_extxyz))
    symbols = atoms.get_chemical_symbols()
    assert len(symbols) == 72, f"Expected 72 atoms, got {len(symbols)}"
    elems = list(dict.fromkeys(symbols))

    lmp_data = run_dir / "init.lmp"
    ase_write(str(lmp_data), atoms, format="lammps-data", specorder=elems, atom_style="atomic")

    lmp = lammps.lammps(cmdargs=["-screen", "none", "-log", str(run_dir / "log.lammps")])
    cmds = [
        "units metal",
        "boundary p p p",
        "atom_style atomic",
        "atom_modify map yes",
        "box tilt large",
        f'read_data "{lmp_data}"',
    ]
    for idx, el in enumerate(elems, 1):
        cmds.append(f"mass {idx} {atomic_masses[atomic_numbers[el]]:.6f}")
    cmds += [
        "pair_style zero 6.0 full",
        "pair_coeff * *",
        "neighbor 2.0 bin",
        "neigh_modify every 1 delay 0 check yes",
        "thermo 1000",
        "thermo_modify flush yes",
        f"velocity all create 2684.0 {seed} mom yes rot yes dist gaussian",
        "timestep 0.003",
        "fix integrate all npt temp 2684.0 2684.0 0.3 iso 0.0 0.0 1.5",
    ]
    lmp.commands_list(cmds)

    fs = mb.ForceSource(lmp, {"model": str(model_path), "case": {"elements": elems}})
    fs.install()

    t0 = time.perf_counter()
    lmp.command("run 5000 post no")
    if getattr(fs, "error", None):
        raise RuntimeError(fs.error)
    torch.musa.synchronize()
    print(f"[A01 seed={seed}] Equil 5000 steps done in {time.perf_counter()-t0:.1f}s, T={lmp.get_thermo('temp'):.1f} K", flush=True)

    n_frames = 2000
    frames_pos = np.empty((n_frames, 72, 3), dtype=np.float64)
    frames_cell = np.empty((n_frames, 3, 3), dtype=np.float64)
    traj_path = run_dir / "trajectory_sample.extxyz"

    t1 = time.perf_counter()
    with traj_path.open("w", encoding="utf-8", newline="\n") as fh:
        for fi in range(n_frames):
            lmp.command("run 10 pre no post no")
            if getattr(fs, "error", None):
                raise RuntimeError(fs.error)
            step_abs = 5010 + fi * 10
            prod_step = (fi + 1) * 10
            nlocal = int(lmp.extract_global("natoms"))
            ids = np.array(lmp.numpy.extract_atom("id")[:nlocal], dtype=np.int64)
            x = np.array(lmp.numpy.extract_atom("x")[:nlocal], dtype=np.float64)
            order = np.argsort(ids)
            lo, hi, xy, yz, xz, _, _ = lmp.extract_box()
            cell = np.array(
                [
                    [hi[0] - lo[0], 0.0, 0.0],
                    [xy, hi[1] - lo[1], 0.0],
                    [xz, yz, hi[2] - lo[2]],
                ],
                dtype=np.float64,
            )
            assert np.linalg.det(cell) > 0.0, f"Non-right-handed cell at step {step_abs}"
            pos = x[order] - np.array(lo, dtype=np.float64)
            # Wrap into primary cell for clean representation
            inv_c = np.linalg.inv(cell)
            frac = pos @ inv_c
            frac -= np.floor(frac)
            pos = frac @ cell

            frames_pos[fi] = pos
            frames_cell[fi] = cell

            lat_flat = " ".join(f"{v:.12f}" for v in cell.reshape(9))
            fh.write("72\n")
            fh.write(
                f'Lattice="{lat_flat}" Properties=species:S:1:pos:R:3 pbc="T T T" '
                f'step={step_abs} production_step={prod_step} '
                f'run_id="{run_id}" model_sha256="{model_sha}" condition_id="{condition_id}"\n'
            )
            for ai in range(72):
                fh.write(f"{symbols[ai]} {pos[ai,0]:.12f} {pos[ai,1]:.12f} {pos[ai,2]:.12f}\n")
            if (fi + 1) % 500 == 0:
                print(f"[A01 seed={seed}] Prod {fi+1}/{n_frames} ({time.perf_counter()-t1:.1f}s)", flush=True)

    torch.musa.synchronize()
    lmp.close()
    # Remove temporary init.lmp & log.lammps? Keep clean or remove large logs
    return frames_pos, frames_cell, symbols


def load_extxyz_frames(traj_path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    from ase.io import read as ase_read
    atoms_list = ase_read(str(traj_path), index=":")
    symbols = atoms_list[0].get_chemical_symbols()
    pos = np.stack([a.get_positions().astype(np.float64) for a in atoms_list], axis=0)
    cell = np.stack([a.get_cell().array.astype(np.float64) for a in atoms_list], axis=0)
    return pos, cell, symbols


def compute_all_periodic_images_and_analyze_seed(
    frames_pos: np.ndarray,
    frames_cell: np.ndarray,
    symbols: List[str],
    seed: int,
    run_dir: Path,
    model_sha: str,
    null_seed: int = 314159,
    null_draws: int = 999,
) -> Dict:
    """Compute prdf.csv (175 bins) + exact block coordination/alpha/segment_alpha/stratified_p."""
    n_frames, n_atoms, _ = frames_pos.shape
    assert n_frames == 2000 and n_atoms == 72
    labels = np.array([SP_TO_IDX[s] for s in symbols], dtype=np.int64)
    sp_idx = {sp: np.where(labels == SP_TO_IDX[sp])[0] for sp in SPECIES_ORDER}
    counts_sp = {sp: len(sp_idx[sp]) for sp in SPECIES_ORDER}

    # Precompute 27 periodic shifts (-1, 0, 1)^3
    shifts = np.array(
        [[ix, iy, iz] for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)],
        dtype=np.float64,
    )  # (27, 3)
    zero_shift_idx = 13  # (0, 0, 0)

    # pRDF bins: 175 bins [0, 3.5] width 0.02 -> centers 0.01..3.49
    edges = np.linspace(0.0, 3.5, 176, dtype=np.float64)
    r_centers = 0.5 * (edges[:-1] + edges[1:])
    v_shell = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)

    # Per-block (5 blocks of 400 frames) pRDF accumulation
    prdf_block = {code: np.zeros((5, 175), dtype=np.float64) for _, _, code in PRDF_PAIRS}

    # Exact adjacency count tensors for fast exact permutation testing:
    # adj_block[blk, s, i, j] = count of periodic images of j within d <= r_c[s] of i (excl self image)
    adj_block = np.zeros((5, 3, n_atoms, n_atoms), dtype=np.int64)
    adj_half = np.zeros((2, 3, n_atoms, n_atoms), dtype=np.int64)

    diag_mask = np.eye(n_atoms, dtype=bool)
    max_rc = max(SHELLS_A)

    for fi in range(n_frames):
        blk = fi // 400
        half = fi // 1000
        pos = frames_pos[fi]
        cell = frames_cell[fi]
        vol = abs(float(np.linalg.det(cell)))
        inv_cell = np.linalg.inv(cell)
        # Wrap positions to [0, 1) first so 3x3x3 shifts cover all periodic images up to r_max
        frac = pos @ inv_cell
        frac -= np.floor(frac)
        pos_w = frac @ cell
        # Minimum image base diff: df in [-0.5, 0.5)
        df0 = frac[None, :, :] - frac[:, None, :]  # (N, N, 3) vector i -> j
        df0 -= np.round(df0)
        # Shift vectors in Cartesian: (27, 3)
        shift_cart = shifts @ cell  # (27, 3)
        dr0 = df0 @ cell  # (N, N, 3)

        # Evaluate only shifts that could possibly bring any pair within max_rc
        # For 72-atom CrCoNi (L ~ 9.6 A), shift (0,0,0) alone usually covers <= 3.7 A,
        # but checking all 27 shifts ensures 100% periodic-image exactness even for skewed cells.
        # Pairwise distances across needed shifts:
        # Collect counts per (i, j) for each shell AND accumulate pRDF
        for sh_idx in range(27):
            dr = dr0 + shift_cart[sh_idx]  # (N, N, 3)
            dist2 = np.sum(dr * dr, axis=-1)
            if sh_idx == zero_shift_idx:
                dist2[diag_mask] = 1e9
            if float(np.min(dist2)) > max_rc * max_rc:
                continue
            dist = np.sqrt(dist2)
            # Update shell adjacency matrices (closed interval d <= r_c)
            for si, rc in enumerate(SHELLS_A):
                hit = dist <= rc
                if np.any(hit):
                    adj_block[blk, si] += hit
                    adj_half[half, si] += hit
            # Update pRDF (r < 3.5)
            for a, b, code in PRDF_PAIRS:
                ia, ib = sp_idx[a], sp_idx[b]
                sub = dist[np.ix_(ia, ib)]
                if a == b:
                    # Ordered pairs in shell / 2 == unordered pairs in shell
                    dvals = sub[sub < 3.5]
                    if dvals.size:
                        hist, _ = np.histogram(dvals, bins=edges)
                        p_ab = counts_sp[a] * (counts_sp[a] - 1) / 2.0
                        prdf_block[code][blk] += (hist * 0.5) * vol / (p_ab * v_shell)
                else:
                    dvals = sub[sub < 3.5]
                    if dvals.size:
                        hist, _ = np.histogram(dvals, bins=edges)
                        p_ab = float(counts_sp[a] * counts_sp[b])
                        prdf_block[code][blk] += hist * vol / (p_ab * v_shell)

    for code in prdf_block:
        prdf_block[code] /= 400.0

    # Write runs/<seed>/prdf.csv
    run_id = f"a01_seed_{seed}"
    condition_id = f"A01_2684K_0bar_npt_s{seed}"
    prdf_path = run_dir / "prdf.csv"
    cols = ["condition_id", "r_A", "n_blocks"]
    for _, _, code in PRDF_PAIRS:
        cols.extend([f"g_{code}", f"g_{code}_sem"])

    with prdf_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for bi in range(175):
            row = [condition_id, f"{r_centers[bi]:.2f}", 5]
            for _, _, code in PRDF_PAIRS:
                vals = prdf_block[code][:, bi]
                mean_v = float(np.mean(vals))
                sem_v = float(np.std(vals, ddof=1) / math.sqrt(5.0))
                row.extend([f"{mean_v:.10f}", f"{sem_v:.10f}"])
            w.writerow(row)

    # Exact Warren-Cowley probabilities for 72 atoms (24 each)
    p_rand = np.full((3, 3), 24.0 / 71.0, dtype=np.float64)
    np.fill_diagonal(p_rand, 23.0 / 71.0)

    def _alpha_from_counts(nab: np.ndarray) -> np.ndarray:
        # nab: (..., 3, 3)
        tot = np.sum(nab, axis=-1, keepdims=True)
        prob = nab / tot
        return 1.0 - prob / p_rand

    def _counts_for_labels(adj_tensor: np.ndarray, lbl: np.ndarray) -> np.ndarray:
        # adj_tensor: (..., N, N), lbl: (N,) in {0,1,2} -> (..., 3, 3)
        onehot = np.eye(3, dtype=np.float64)[lbl]  # (N, 3)
        # einsum '...ij,ia,jb->...ab'
        return np.einsum("...ij,ia,jb->...ab", adj_tensor.astype(np.float64), onehot, onehot)

    nab_block = _counts_for_labels(adj_block, labels)  # (5, 3, 3, 3)
    coord_by_block = nab_block / (24.0 * 400.0)
    alpha_by_block = _alpha_from_counts(nab_block)

    nab_half = _counts_for_labels(adj_half, labels)  # (2, 3, 3, 3)
    segment_alpha = _alpha_from_counts(nab_half)

    # Stratified null model permutation test (exact Harbor spec §2.1)
    # Stratify ONLY on main shell r_c = 3.5 A (index 1) across all 2000 frames
    total_deg_35 = np.sum(adj_block[:, 1, :, :], axis=(0, 2))  # (72,)
    order_deg = np.argsort(total_deg_35, kind="mergesort")
    strata = [order_deg[0:24], order_deg[24:48], order_deg[48:72]]

    obs_stat = np.mean(alpha_by_block, axis=0)  # (3, 3, 3)
    rng = np.random.default_rng(null_seed)
    null_stats = np.empty((null_draws, 3, 3, 3), dtype=np.float64)
    adj_block_f = adj_block.astype(np.float64)

    for dk in range(null_draws):
        perm_lbl = labels.copy()
        for grp in strata:
            perm_lbl[grp] = rng.permutation(labels[grp])
        oh = np.eye(3, dtype=np.float64)[perm_lbl]
        nab_k = np.einsum("ksij,ia,jb->ksab", adj_block_f, oh, oh)
        alpha_k = _alpha_from_counts(nab_k)
        null_stats[dk] = np.mean(alpha_k, axis=0)

    center = np.mean(null_stats, axis=0)  # (3, 3, 3)
    extreme = np.sum(np.abs(null_stats - center[None, ...]) >= np.abs(obs_stat - center)[None, ...], axis=0)
    stratified_p = (1.0 + extreme) / float(null_draws + 1)

    # Write per-seed metadata JSONs
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "seed": int(seed),
                "task": "A01",
                "status": "completed",
                "n_atoms": 72,
                "equil_steps": 5000,
                "prod_steps": 20000,
                "sample_interval_steps": 10,
                "n_frames": 2000,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    (run_dir / "model_origin.json").write_text(
        json.dumps(
            {
                "task": "A01",
                "frozen_sha256": model_sha,
                "base_pretrained_sha256": BASE_PRETRAINED_SHA256,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    (run_dir / "simulation_conditions.json").write_text(
        json.dumps(
            {
                "condition_id": condition_id,
                "velocity_seed": int(seed),
                "temperature_K": 2684.0,
                "pressure_bar": 0.0,
                "ensemble": "NPT_iso",
                "timestep_fs": 3.0,
                "equilibration_steps": 5000,
                "production_steps": 20000,
                "sample_interval_steps": 10,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    return {
        "null_test": {"seed": int(null_seed), "draws": int(null_draws)},
        "coordination_by_block": coord_by_block.tolist(),
        "alpha_by_block": alpha_by_block.tolist(),
        "segment_alpha": segment_alpha.tolist(),
        "stratified_p": stratified_p.tolist(),
        "_mean_alpha": obs_stat,
        "_stratified_p": stratified_p,
    }


def holm_bonferroni_27(p_3x3x3: np.ndarray) -> np.ndarray:
    flat = p_3x3x3.reshape(27).astype(np.float64)
    idx = np.argsort(flat, kind="mergesort")
    p_sorted = flat[idx]
    m = 27
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for k in range(m):
        val = (m - k) * p_sorted[k]
        if val > running_max:
            running_max = val
        adj_sorted[k] = min(1.0, running_max)
    out = np.empty(m, dtype=np.float64)
    out[idx] = adj_sorted
    return out.reshape(3, 3, 3)


def _strict_sign(arr: np.ndarray) -> np.ndarray:
    out = np.zeros(arr.shape, dtype=np.int64)
    out[arr > 0.0] = 1
    out[arr < 0.0] = -1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-extxyz", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs=3, default=SEEDS_DEFAULT)
    ap.add_argument("--postprocess-only", action="store_true")
    ap.add_argument("--notes", type=str, default="A01 2684 K 0 bar isotropic NPT 3 fs 5000+20000 steps")
    args = ap.parse_args()

    seeds = sorted(args.seeds)
    assert len(set(seeds)) == 3
    model_sha = sha256_file(args.model)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs_json = {}
    mean_alphas = []
    adj_p_list = []

    for seed in seeds:
        run_dir = args.out_dir / "runs" / str(seed)
        traj_p = run_dir / "trajectory_sample.extxyz"
        if args.postprocess_only or (traj_p.is_file() and traj_p.stat().st_size > 5_000_000):
            print(f"[A01 seed={seed}] Reusing existing trajectory {traj_p}", flush=True)
            frames_pos, frames_cell, symbols = load_extxyz_frames(traj_p)
        else:
            frames_pos, frames_cell, symbols = run_seed_md(seed, args.init_extxyz, args.model, model_sha, run_dir)
            # Remove auxiliary init/log files so submission stays lightweight & clean
            for aux in ("init.lmp", "log.lammps"):
                p_aux = run_dir / aux
                if p_aux.is_file():
                    p_aux.unlink()
        res = compute_all_periodic_images_and_analyze_seed(frames_pos, frames_cell, symbols, seed, run_dir, model_sha)
        mean_alphas.append(res.pop("_mean_alpha"))
        sp_arr = res.pop("_stratified_p")
        adj_p_list.append(holm_bonferroni_27(sp_arr))
        runs_json[str(seed)] = res

    mean_alphas_arr = np.stack(mean_alphas, axis=0)  # (3, 3, 3, 3)
    adj_p_arr = np.stack(adj_p_list, axis=0)  # (3, 3, 3, 3)
    resolved_arr = adj_p_arr <= 0.05

    seed_signs = _strict_sign(mean_alphas_arr)  # (3, 3, 3, 3)
    consistent_nonzero = (
        (seed_signs[0] != 0)
        & (seed_signs[0] == seed_signs[1])
        & (seed_signs[1] == seed_signs[2])
    )
    pooled_dir = _strict_sign(np.mean(mean_alphas_arr, axis=0))
    loro_dirs = np.stack(
        [
            _strict_sign(np.mean(np.delete(mean_alphas_arr, i, axis=0), axis=0))
            for i in range(3)
        ],
        axis=0,
    )
    dir_sensitive = np.any(loro_dirs != pooled_dir[None, ...], axis=0)

    sj = {
        "seed_order": seeds,
        "shell_boundaries_A": SHELLS_A,
        "element_order": SPECIES_ORDER,
        "block_sensitivity": {
            "segments": "two consecutive 1000-frame halves",
        },
        "runs": runs_json,
        "cross_run": {
            "seeds": seeds,
            "multiplicity_method": "holm",
            "adjusted_p_by_seed": adj_p_arr.tolist(),
            "resolved_by_run": resolved_arr.tolist(),
            "consistent_nonzero_direction": consistent_nonzero.tolist(),
            "pooled_direction": pooled_dir.tolist(),
            "leave_one_run_out_direction": loro_dirs.tolist(),
            "direction_sensitive_to_omission": dir_sensitive.tolist(),
        },
    }
    (args.out_dir / "scientific_judgment.json").write_text(
        json.dumps(sj, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "model_origin.json").write_text(
        json.dumps(
            {
                "task": "A01",
                "model_sha256": model_sha,
                "base_pretrained_sha256": BASE_PRETRAINED_SHA256,
                "train_recipe": "train/recipes/A01.json",
                "model_file": args.model.name,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "task": "A01",
                "status": "completed",
                "seeds": seeds,
                "notes": args.notes,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    # Build asset_manifest.json covering all delivered files under out_dir
    files_list = []
    for f in sorted(args.out_dir.rglob("*")):
        if f.is_file() and f.name != "asset_manifest.json":
            rel = f.relative_to(args.out_dir).as_posix()
            files_list.append({"path": rel, "sha256": sha256_file(f)})
    (args.out_dir / "asset_manifest.json").write_text(
        json.dumps({"task": "A01", "files": files_list}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[A01 DONE] Wrote {len(files_list)} files to {args.out_dir}, model_sha256={model_sha}")


if __name__ == "__main__":
    main()
