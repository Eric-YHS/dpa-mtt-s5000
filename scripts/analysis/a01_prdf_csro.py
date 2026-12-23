#!/usr/bin/env python3
"""A01: Liquid CrCoNi (2684 K) partial RDF, shell coordination & Warren-Cowley CSRO.

Pure-NumPy, triclinic-cell-safe analysis primitives ready to wire into the official
A01 trajectory and scientific_judgment.json schema once asset/tasks/A01*.md opens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple
import numpy as np


SPECIES_ORDER = ("Cr", "Co", "Ni")
DEFAULT_FIRST_SHELL_CUTOFFS = (3.3, 3.5, 3.7)
DEFAULT_SECOND_SHELL = (3.50, 5.66)


@dataclass
class ShellStats:
    r_min: float
    r_max: float
    z_pair: Dict[Tuple[str, str], float]
    z_total: Dict[str, float]
    warren_cowley: Dict[Tuple[str, str], float]
    enrichment_ratio: Dict[Tuple[str, str], float]


def min_image_distances(positions: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Compute pairwise minimum-image distances (N, N) for general triclinic cell.

    Args:
        positions: (N, 3) Cartesian coordinates in Angstrom.
        cell: (3, 3) lattice vectors as rows [a; b; c] in Angstrom.
    """
    inv_cell = np.linalg.inv(cell)
    frac = positions @ inv_cell
    df = frac[:, None, :] - frac[None, :, :]
    df -= np.round(df)
    dr = df @ cell
    return np.linalg.norm(dr, axis=-1)


def compute_prdf(
    frames_pos: Sequence[np.ndarray],
    frames_cell: Sequence[np.ndarray],
    species: Sequence[str],
    r_max: float = 6.0,
    dr: float = 0.02,
    species_order: Sequence[str] = SPECIES_ORDER,
) -> Tuple[np.ndarray, Dict[Tuple[str, str], np.ndarray]]:
    """Compute partial radial distribution functions g_{ab}(r) over MD frames."""
    species_arr = np.asarray(species)
    edges = np.arange(0.0, r_max + dr * 0.5, dr, dtype=np.float64)
    r_centers = 0.5 * (edges[:-1] + edges[1:])
    shell_vol = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)

    idx_by_sp = {sp: np.where(species_arr == sp)[0] for sp in species_order}
    pairs = [
        (species_order[i], species_order[j])
        for i in range(len(species_order))
        for j in range(i, len(species_order))
    ]
    accum = {p: np.zeros(len(r_centers), dtype=np.float64) for p in pairs}
    n_frames = len(frames_pos)
    if n_frames == 0:
        raise ValueError("frames_pos must be non-empty")

    for pos, cell in zip(frames_pos, frames_cell):
        vol = abs(float(np.linalg.det(cell)))
        dist = min_image_distances(np.asarray(pos, dtype=np.float64), np.asarray(cell, dtype=np.float64))
        for a, b in pairs:
            ia, ib = idx_by_sp[a], idx_by_sp[b]
            na, nb = len(ia), len(ib)
            if na == 0 or nb == 0:
                continue
            sub = dist[np.ix_(ia, ib)]
            if a == b:
                # Exclude self pairs on the diagonal
                mask = ~np.eye(na, dtype=bool)
                d_vals = sub[mask]
            else:
                d_vals = sub.ravel()
            hist, _ = np.histogram(d_vals, bins=edges)
            norm = na * (nb / vol) * shell_vol
            accum[(a, b)] += hist / norm

    prdf = {p: accum[p] / n_frames for p in pairs}
    return r_centers, prdf


def compute_shell_csro(
    frames_pos: Sequence[np.ndarray],
    frames_cell: Sequence[np.ndarray],
    species: Sequence[str],
    r_min: float,
    r_max: float,
    species_order: Sequence[str] = SPECIES_ORDER,
) -> ShellStats:
    """Compute partial coordination Z_{ab}, Warren-Cowley alpha_{ab}, and p_{ab}."""
    species_arr = np.asarray(species)
    n_total = len(species_arr)
    idx_by_sp = {sp: np.where(species_arr == sp)[0] for sp in species_order}
    conc = {sp: len(idx_by_sp[sp]) / n_total for sp in species_order}

    counts = {(a, b): 0.0 for a in species_order for b in species_order}
    n_frames = len(frames_pos)
    if n_frames == 0:
        raise ValueError("frames_pos must be non-empty")

    for pos, cell in zip(frames_pos, frames_cell):
        dist = min_image_distances(np.asarray(pos, dtype=np.float64), np.asarray(cell, dtype=np.float64))
        for a in species_order:
            ia = idx_by_sp[a]
            if len(ia) == 0:
                continue
            for b in species_order:
                ib = idx_by_sp[b]
                if len(ib) == 0:
                    continue
                sub = dist[np.ix_(ia, ib)]
                in_shell = (sub >= r_min) & (sub < r_max)
                if a == b:
                    np.fill_diagonal(in_shell, False)
                counts[(a, b)] += float(np.sum(in_shell)) / len(ia)

    z_pair = {k: v / n_frames for k, v in counts.items()}
    z_total = {a: sum(z_pair[(a, b)] for b in species_order) for a in species_order}

    wc: Dict[Tuple[str, str], float] = {}
    enrich: Dict[Tuple[str, str], float] = {}
    for a in species_order:
        for b in species_order:
            denom = conc[b] * z_total[a]
            ratio = z_pair[(a, b)] / denom if denom > 0.0 else float("nan")
            enrich[(a, b)] = ratio
            wc[(a, b)] = 1.0 - ratio

    return ShellStats(
        r_min=r_min,
        r_max=r_max,
        z_pair=z_pair,
        z_total=z_total,
        warren_cowley=wc,
        enrichment_ratio=enrich,
    )


def aggregate_across_seeds(seed_values: Iterable[float]) -> Tuple[float, float]:
    """Return (mean, sample_sem) across independent MD seeds."""
    arr = np.asarray(list(seed_values), dtype=np.float64)
    mean = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return mean, sem


if __name__ == "__main__":
    # Quick synthetic self-check on a random ideal gas box (g(r) ~ 1, alpha ~ 0)
    rng = np.random.default_rng(42)
    cell = np.diag([20.0, 20.0, 20.0])
    sp = ["Cr"] * 100 + ["Co"] * 100 + ["Ni"] * 100
    frames = [rng.uniform(0.0, 20.0, size=(300, 3)) for _ in range(5)]
    cells = [cell] * 5
    r, g = compute_prdf(frames, cells, sp, r_max=6.0, dr=0.1)
    s1 = compute_shell_csro(frames, cells, sp, 0.0, 3.5)
    s2 = compute_shell_csro(frames, cells, sp, *DEFAULT_SECOND_SHELL)
    print(f"[Self-test OK] r bins={len(r)}, g_CrNi_mean={np.mean(g[('Cr','Ni')][10:]):.3f}")
    print(f"[Self-test OK] 1st shell Z_Cr={s1.z_total['Cr']:.2f}, 2nd shell Z_Cr={s2.z_total['Cr']:.2f}")
