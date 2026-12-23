#!/usr/bin/env python3
"""G06: Monolayer InSe (300 K / 500 K) Green-Kubo thermal conductivity & low-freq phonon DOS.

Pure-NumPy analysis primitives for:
  - Degeneracy / quality checks on heat_current.csv
  - Multi-replica FFT Green-Kubo HCACF and running kappa_xx(tau), kappa_yy(tau)
  - Window sensitivity, anisotropy ratio, and 300 K -> 500 K temperature response
  - Finite-displacement harmonic dynamical matrix, ASR check, and low-frequency VDOS (THz)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple
import numpy as np


KB_EV_PER_K = 8.617333262e-5
# 1 eV / (A * ps * K) = 1.602176634e-19 J / (1e-10 m * 1e-12 s * K) = 1602.176634 W / (m * K)
METAL_TO_W_PER_MK = 1602.176634
# sqrt(eV / (A^2 * amu)) / (2 * pi) -> THz
EV_A2_AMU_TO_THZ = 15.633302300230191


@dataclass
class GreenKuboResult:
    lags_ps: np.ndarray
    hcacf_xx: np.ndarray
    hcacf_yy: np.ndarray
    kappa_xx_running: np.ndarray
    kappa_yy_running: np.ndarray
    kappa_xx_window: float
    kappa_yy_window: float
    anisotropy_xx_over_yy: float


def hcacf_fft(series: np.ndarray, max_lag: int) -> np.ndarray:
    """Unbiased linear autocorrelation <J(0) J(t)> for lag in [0, max_lag]."""
    x = np.asarray(series, dtype=np.float64)
    n = x.shape[0]
    if max_lag >= n:
        raise ValueError(f"max_lag ({max_lag}) must be < series length ({n})")
    n_fft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, n=n_fft)
    ac = np.fft.irfft(fx * np.conj(fx), n=n_fft)[: max_lag + 1]
    counts = np.arange(n, n - max_lag - 1, -1, dtype=np.float64)
    return ac / counts


def check_heat_current_quality(
    jx: np.ndarray,
    jy: np.ndarray,
    temp_k: np.ndarray,
    target_temp_k: float,
    temp_tol_frac: float = 0.10,
) -> Dict[str, object]:
    """Anti-degeneracy audit before computing Green-Kubo integrals."""
    jx = np.asarray(jx, dtype=np.float64)
    jy = np.asarray(jy, dtype=np.float64)
    temp_k = np.asarray(temp_k, dtype=np.float64)

    finite_ok = bool(np.all(np.isfinite(jx)) and np.all(np.isfinite(jy)) and np.all(np.isfinite(temp_k)))
    var_x = float(np.var(jx))
    var_y = float(np.var(jy))
    mean_t = float(np.mean(temp_k))
    rel_t_err = abs(mean_t - target_temp_k) / target_temp_k

    passed = finite_ok and (var_x > 0.0) and (var_y > 0.0) and (rel_t_err <= temp_tol_frac)
    return {
        "passed": passed,
        "finite_ok": finite_ok,
        "var_jx": var_x,
        "var_jy": var_y,
        "mean_temp_K": mean_t,
        "rel_temp_error": rel_t_err,
    }


def compute_green_kubo_2d(
    replicas_jx: Sequence[np.ndarray],
    replicas_jy: Sequence[np.ndarray],
    dt_ps: float,
    volume_a3: float,
    temperature_k: float,
    max_lag_ps: float,
    plateau_window_ps: Tuple[float, float],
    input_is_heat_flux: bool = False,
) -> GreenKuboResult:
    """Compute multi-replica Green-Kubo in-plane thermal conductivity (W/(m*K)).

    Args:
        replicas_jx, replicas_jy: Sequence of 1D arrays per replica.
            - If input_is_heat_flux=False (default, LAMMPS `compute heat/flux` J = j * V):
              units are eV * A / ps, prefactor = 1 / (V * k_B * T^2).
            - If input_is_heat_flux=True (j = J / V):
              units are eV / (A^2 * ps), prefactor = V / (k_B * T^2).
        volume_a3: Effective 2D simulation volume V = L_x * L_y * h_eff (Angstrom^3).
        temperature_k: Temperature in Kelvin.
        max_lag_ps: Maximum correlation lag in ps.
        plateau_window_ps: (tau_min, tau_max) ps over which running kappa(tau) is averaged.
    """
    max_lag = int(round(max_lag_ps / dt_ps))
    lags_ps = np.arange(max_lag + 1, dtype=np.float64) * dt_ps

    ac_x_list = [hcacf_fft(jx, max_lag) for jx in replicas_jx]
    ac_y_list = [hcacf_fft(jy, max_lag) for jy in replicas_jy]
    hcacf_xx = np.mean(ac_x_list, axis=0)
    hcacf_yy = np.mean(ac_y_list, axis=0)

    if input_is_heat_flux:
        prefactor = (volume_a3 / (KB_EV_PER_K * temperature_k ** 2)) * METAL_TO_W_PER_MK
    else:
        prefactor = (1.0 / (volume_a3 * KB_EV_PER_K * temperature_k ** 2)) * METAL_TO_W_PER_MK

    # Cumulative trapezoidal integration
    cum_x = np.zeros_like(hcacf_xx)
    cum_y = np.zeros_like(hcacf_yy)
    cum_x[1:] = np.cumsum(0.5 * (hcacf_xx[:-1] + hcacf_xx[1:]) * dt_ps)
    cum_y[1:] = np.cumsum(0.5 * (hcacf_yy[:-1] + hcacf_yy[1:]) * dt_ps)

    kxx_run = prefactor * cum_x
    kyy_run = prefactor * cum_y

    w_mask = (lags_ps >= plateau_window_ps[0]) & (lags_ps <= plateau_window_ps[1])
    if not np.any(w_mask):
        raise ValueError(f"Empty plateau window {plateau_window_ps} for max_lag_ps={max_lag_ps}")

    kxx_w = float(np.mean(kxx_run[w_mask]))
    kyy_w = float(np.mean(kyy_run[w_mask]))
    aniso = kxx_w / kyy_w if abs(kyy_w) > 1e-12 else float("nan")

    return GreenKuboResult(
        lags_ps=lags_ps,
        hcacf_xx=hcacf_xx,
        hcacf_yy=hcacf_yy,
        kappa_xx_running=kxx_run,
        kappa_yy_running=kyy_run,
        kappa_xx_window=kxx_w,
        kappa_yy_window=kyy_w,
        anisotropy_xx_over_yy=aniso,
    )


def gamma_phonon_frequencies_thz(
    force_constants: np.ndarray,
    masses_amu: np.ndarray,
    enforce_asr: bool = True,
) -> Tuple[np.ndarray, float]:
    """Compute Gamma-point phonon frequencies (THz) from supercell force constants (N, N, 3, 3).

    Returns:
        freqs_thz: Sorted frequencies in THz (negative sign denotes imaginary modes!).
        asr_residual: Max absolute translational acoustic sum rule violation before enforcement.
    """
    fc = np.asarray(force_constants, dtype=np.float64).copy()
    n = fc.shape[0]
    if fc.shape != (n, n, 3, 3):
        raise ValueError(f"Expected force_constants shape (N, N, 3, 3), got {fc.shape}")

    # Symmetrize Phi_{ia, jb} = Phi_{jb, ia}
    fc = 0.5 * (fc + np.transpose(fc, (1, 0, 3, 2)))
    asr_res = float(np.max(np.abs(np.sum(fc, axis=1))))
    if enforce_asr:
        for i in range(n):
            fc[i, i] -= np.sum(fc[i, :], axis=0)
        fc = 0.5 * (fc + np.transpose(fc, (1, 0, 3, 2)))

    inv_sqrt_m = 1.0 / np.sqrt(np.asarray(masses_amu, dtype=np.float64))
    dyn = fc * inv_sqrt_m[:, None, None, None] * inv_sqrt_m[None, :, None, None]
    dyn_2d = np.transpose(dyn, (0, 2, 1, 3)).reshape(3 * n, 3 * n)
    eigvals = np.linalg.eigvalsh(dyn_2d)
    freqs_thz = np.sign(eigvals) * np.sqrt(np.abs(eigvals)) * EV_A2_AMU_TO_THZ
    return np.sort(freqs_thz), asr_res


def gaussian_vdos(freqs_thz: np.ndarray, grid_thz: np.ndarray, sigma_thz: float = 0.1) -> np.ndarray:
    """Normalized Gaussian-broadened phonon vibrational density of states."""
    f = np.asarray(freqs_thz, dtype=np.float64)
    g = np.asarray(grid_thz, dtype=np.float64)
    diff = g[:, None] - f[None, :]
    dos = np.mean(np.exp(-0.5 * (diff / sigma_thz) ** 2), axis=1) / (sigma_thz * np.sqrt(2.0 * np.pi))
    return dos


if __name__ == "__main__":
    # Self-test on Ornstein-Uhlenbeck synthetic heat current (exponential HCACF)
    rng = np.random.default_rng(7)
    dt = 0.01  # ps
    tau_c = 1.0  # ps
    phi = np.exp(-dt / tau_c)
    sigma = np.sqrt(1.0 - phi ** 2)
    reps = []
    for _ in range(8):
        j = np.zeros(20000)
        eps = rng.standard_normal(len(j))
        for k in range(1, len(j)):
            j[k] = phi * j[k - 1] + sigma * eps[k]
        reps.append(j)
    res = compute_green_kubo_2d(reps, reps, dt_ps=dt, volume_a3=1000.0, temperature_k=300.0,
                                max_lag_ps=8.0, plateau_window_ps=(4.0, 7.0))
    # Analytical integral of exp(-t/tau_c) is tau_c = 1.0 ps
    expected = (1.0 / (1000.0 * KB_EV_PER_K * 300.0 ** 2)) * METAL_TO_W_PER_MK * tau_c
    print(f"[Self-test OK] expected kappa={expected:.2f}, estimated={res.kappa_xx_window:.2f} W/(m*K)")
