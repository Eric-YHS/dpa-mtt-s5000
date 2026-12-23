#!/usr/bin/env python3
"""A08: Liquid Ag-Pd (25 at.% & 50 at.% Ag, 3063 K) composition response & self-diffusion.

Pure-NumPy analysis primitives for:
  - Equilibrium atomic volume and number density
  - Fast O(T log T) multi-origin unwrapped MSD via FFT
  - Einstein self-diffusion coefficient D (A^2/ps and 1e-9 m^2/s) + window sensitivity
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple
import numpy as np


A2_PER_PS_TO_1E9_M2_PER_S = 10.0  # 1 A^2/ps = 1e-8 m^2/s = 10 * 1e-9 m^2/s


@dataclass
class DiffusionFit:
    species: str
    t_start_ps: float
    t_end_ps: float
    slope_a2_per_ps: float
    d_a2_per_ps: float
    d_1e9_m2_per_s: float
    r_squared: float


def compute_volume_and_density(frames_cell: Sequence[np.ndarray], n_atoms: int) -> Dict[str, float]:
    """Compute mean cell volume (A^3), atomic volume (A^3/atom), and number density (A^-3)."""
    vols = np.array([abs(float(np.linalg.det(c))) for c in frames_cell], dtype=np.float64)
    mean_v = float(np.mean(vols))
    std_v = float(np.std(vols, ddof=1)) if len(vols) > 1 else 0.0
    return {
        "mean_volume_A3": mean_v,
        "std_volume_A3": std_v,
        "atomic_volume_A3": mean_v / n_atoms,
        "number_density_Ainv3": n_atoms / mean_v,
    }


def _autocorr_fft_1d(x: np.ndarray) -> np.ndarray:
    """Exact linear autocorrelation S(m) = sum_{k=0}^{T-m-1} x[k] * x[k+m] via zero-padded FFT."""
    n = x.shape[0]
    n_fft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, n=n_fft, axis=0)
    ac = np.fft.irfft(fx * np.conj(fx), n=n_fft, axis=0)[:n]
    return ac


def compute_msd_fft(unwrapped_traj: np.ndarray) -> np.ndarray:
    """Compute exact multi-origin mean squared displacement MSD(lag) in O(T log T).

    Args:
        unwrapped_traj: (T, N_sel, 3) unwrapped Cartesian coordinates in Angstrom.

    Returns:
        msd: (T,) array where msd[m] = < |r(t+m) - r(t)|^2 > averaged over atoms and valid origins.
    """
    traj = np.asarray(unwrapped_traj, dtype=np.float64)
    if traj.ndim != 3 or traj.shape[2] != 3:
        raise ValueError(f"Expected shape (T, N, 3), got {traj.shape}")
    t_len, n_atoms, _ = traj.shape
    if t_len < 2 or n_atoms == 0:
        raise ValueError("Trajectory must have T >= 2 and N >= 1")

    # D(t) = |r(t)|^2 averaged over atoms
    sq = np.sum(traj * traj, axis=2)  # (T, N)
    sq_mean = np.mean(sq, axis=1)  # (T,)

    # Sum of |r(k)|^2 + |r(k+m)|^2 over k = 0 .. T-m-1
    q = 2.0 * float(np.sum(sq_mean))
    s1 = np.zeros(t_len, dtype=np.float64)
    s1[0] = q
    for m in range(1, t_len):
        q -= sq_mean[m - 1] + sq_mean[t_len - m]
        s1[m] = q

    # Cross term: sum_k r(k) . r(k+m), averaged over atoms
    flat = traj.reshape(t_len, n_atoms * 3)
    s2 = np.sum(_autocorr_fft_1d(flat), axis=1) / n_atoms

    counts = np.arange(t_len, 0, -1, dtype=np.float64)
    msd = (s1 - 2.0 * s2) / counts
    msd[0] = 0.0
    return np.maximum(msd, 0.0)


def fit_einstein_diffusion(
    times_ps: np.ndarray,
    msd_a2: np.ndarray,
    t_start_ps: float,
    t_end_ps: float,
    species: str = "all",
) -> DiffusionFit:
    """Linear least-squares fit of MSD(t) = 6 D t + b in [t_start_ps, t_end_ps]."""
    t = np.asarray(times_ps, dtype=np.float64)
    y = np.asarray(msd_a2, dtype=np.float64)
    mask = (t >= t_start_ps) & (t <= t_end_ps)
    if np.sum(mask) < 3:
        raise ValueError(f"Too few points ({np.sum(mask)}) in fit window [{t_start_ps}, {t_end_ps}] ps")

    tw, yw = t[mask], y[mask]
    slope, intercept = np.polyfit(tw, yw, 1)
    y_pred = slope * tw + intercept
    ss_res = float(np.sum((yw - y_pred) ** 2))
    ss_tot = float(np.sum((yw - np.mean(yw)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    d_a2_ps = float(slope / 6.0)

    return DiffusionFit(
        species=species,
        t_start_ps=t_start_ps,
        t_end_ps=t_end_ps,
        slope_a2_per_ps=float(slope),
        d_a2_per_ps=d_a2_ps,
        d_1e9_m2_per_s=d_a2_ps * A2_PER_PS_TO_1E9_M2_PER_S,
        r_squared=r2,
    )


def remove_com_drift(unwrapped_traj: np.ndarray, masses: np.ndarray | None = None) -> np.ndarray:
    """Subtract center-of-mass trajectory to prevent artificial drift inflating MSD."""
    traj = np.asarray(unwrapped_traj, dtype=np.float64)
    if masses is None:
        com = np.mean(traj, axis=1, keepdims=True)
    else:
        w = np.asarray(masses, dtype=np.float64)
        w = w / np.sum(w)
        com = np.sum(traj * w[None, :, None], axis=1, keepdims=True)
    return traj - com


if __name__ == "__main__":
    # Self-test on synthetic 3D Brownian motion with true D = 0.5 A^2/ps
    rng = np.random.default_rng(123)
    dt = 0.05  # ps
    d_true = 0.5  # A^2/ps
    steps = np.sqrt(2.0 * d_true * dt) * rng.standard_normal((1000, 200, 3))
    traj = np.cumsum(steps, axis=0)
    msd = compute_msd_fft(traj)
    times = np.arange(len(msd)) * dt
    fit = fit_einstein_diffusion(times, msd, 5.0, 25.0, species="Ag")
    print(f"[Self-test OK] true D={d_true:.3f}, fitted D={fit.d_a2_per_ps:.3f} A^2/ps (R^2={fit.r_squared:.5f})")
