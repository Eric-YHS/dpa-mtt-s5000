#!/usr/bin/env python3
"""End-to-end Harbor-exact G06 (Monolayer InSe 300K/500K) Green-Kubo & Phonon pipeline.

Strictly implements asset/tasks/G06.md & G06-application-fields.md:
  1. Relax 864-atom InSe_661_frame0_3x2_864.extxyz (atoms + in-plane cell, keeping out-of-plane c fixed)
  2. For 300 K and 500 K, 5 seeds (298194001..298194005):
     - 20 ps Nose-Hoover NVT (1 fs, damp 0.1 ps)
     - 100 ps NVE sampling every 10 fs (10,001 points: step 0..100000)
     - Standard LAMMPS compute heat/flux (ke/atom + pe/atom + stress/atom NULL virial)
     - Fast compiled musa_backend: enables atomic_outputs ONLY on every 10th production step!
     - Effective volume = in-plane area * 8.57 A
  3. Exact biased + demean=True HCACF, trapezoidal integration, nominal T = 300/500 K
  4. Strict-integer heat_current.csv, simulation_conditions.csv, observable.csv ("W/(m K)"),
     scientific_judgment.json (t_0.975,df=4=2.776445105, t_0.975,df=3=3.182446305)
  5. 8x8x1 supercell (256 atoms) from InSe_primitive_4.extxyz, +/-0.005 A central displacements
     -> phonon_forces.npz with exact FP64 lattice & masses (In=114.818, Se=78.971)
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

SEEDS = [298194001, 298194002, 298194003, 298194004, 298194005]
T_975_DF4 = 2.776445105
T_975_DF3 = 3.182446305
KB_SI = 1.380649e-23
# J_flux in eV/(ps*A^2) -> W/m^2: 1.602176634e-19 / (1e-12 * 1e-20) = 1.602176634e13
FLUX_TO_SI = 1.602176634e13
H_EFF_A = 8.57
BASE_PRETRAINED_SHA256 = "f894ac16adfb7f5030d4fe4e2849db6c608f9c7074badfafb4a50c9b9afed00a"
MASS_MAP = {"In": 114.818, "Se": 78.971}
EXTRA_WINDOWS = (5, 25, 30, 40, 50, 60)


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
    if so_p.is_file() and not getattr(lammps_core, "_g06_deepbind", False):
        orig = lammps_core.CDLL
        def _db(path, *a, **kw):
            if str(path).endswith("liblammps.so"):
                return orig(str(so_p), mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
            return orig(path, *a, **kw)
        lammps_core.CDLL = _db
        lammps_core._g06_deepbind = True
    return lammps, torch


def relax_supercell(init_864: Path, model_path: Path, relaxed_out: Path) -> Path:
    """Relax atomic positions and in-plane cell (x, y, xy), preserving out-of-plane vector c."""
    if relaxed_out.is_file():
        print(f"[G06] Reusing existing relaxed structure: {relaxed_out}", flush=True)
        return relaxed_out

    lammps, torch = _init_musa_lammps()
    from ase.io import read as ase_read, write as ase_write
    from ase.data import atomic_masses, atomic_numbers
    import musa_backend as mb

    atoms = ase_read(str(init_864))
    elems = ["In", "Se"]
    tmp_dir = relaxed_out.parent / "_tmp_relax"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    lmp_in = tmp_dir / "init.lmp"
    ase_write(str(lmp_in), atoms, format="lammps-data", specorder=elems, atom_style="atomic")

    lmp = lammps.lammps(cmdargs=["-screen", "none", "-log", str(tmp_dir / "relax.log")])
    lmp.commands_list([
        "units metal",
        "boundary p p p",
        "atom_style atomic",
        "atom_modify map yes sort 0 0.0",
        "box tilt large",
        f'read_data "{lmp_in}"',
        f"mass 1 {MASS_MAP['In']:.6f}",
        f"mass 2 {MASS_MAP['Se']:.6f}",
        "pair_style zero 6.0 full",
        "pair_coeff * *",
        "neighbor 2.0 bin",
        "neigh_modify every 1 delay 0 check yes",
        "thermo 20",
        "thermo_modify flush yes",
    ])
    fs = mb.ForceSource(lmp, {"model": str(model_path), "case": {"elements": elems}})
    fs.install()

    # Relax in-plane box (x, y, xy) while keeping z/xz/yz fixed!
    lmp.commands_list([
        "fix rbox all box/relax x 0.0 y 0.0 xy 0.0 couple none vmax 0.002",
        "min_style cg",
        "minimize 1e-8 1e-5 300 1000",
        "unfix rbox",
        "minimize 1e-9 1e-6 200 500",
    ])
    if getattr(fs, "error", None):
        raise RuntimeError(fs.error)
    torch.musa.synchronize()

    nlocal = int(lmp.extract_global("natoms"))
    ids = np.array(lmp.numpy.extract_atom("id")[:nlocal], dtype=np.int64)
    x = np.array(lmp.numpy.extract_atom("x")[:nlocal], dtype=np.float64)
    f_arr = np.array(lmp.numpy.extract_atom("f")[:nlocal], dtype=np.float64)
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
    atoms_rel = atoms.copy()
    atoms_rel.set_cell(cell, scale_atoms=False)
    atoms_rel.set_positions(x[order] - np.array(lo, dtype=np.float64))
    atoms_rel.set_pbc([True, True, True])
    ase_write(str(relaxed_out), atoms_rel, format="extxyz")
    max_f = float(np.max(np.abs(f_arr)))
    area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    print(f"[G06] Relaxed 864-atom InSe: max|F|={max_f:.3e} eV/A, area={area:.4f} A^2, V_eff={area*H_EFF_A:.4f} A^3", flush=True)
    lmp.close()
    for p in tmp_dir.glob("*"):
        p.unlink()
    tmp_dir.rmdir()
    return relaxed_out


def run_gk_replica(
    temp_k: int,
    rep_idx: int,
    seed: int,
    relaxed_864: Path,
    model_path: Path,
    rep_out_npz: Path,
) -> None:
    """Run one G06 replica: 20 ps NVT + 100 ps NVE sampling heat flux every 10 steps (10,001 pts)."""
    if rep_out_npz.is_file():
        print(f"[G06 {temp_k}K rep={rep_idx}] Reusing existing {rep_out_npz}", flush=True)
        return

    lammps, torch = _init_musa_lammps()
    from ase.io import read as ase_read, write as ase_write
    import musa_backend as mb

    atoms = ase_read(str(relaxed_864))
    elems = ["In", "Se"]
    cell0 = atoms.get_cell().array.astype(np.float64)
    v_eff = float(np.linalg.norm(np.cross(cell0[0], cell0[1]))) * H_EFF_A

    tmp_dir = rep_out_npz.parent / f"_tmp_{temp_k}_r{rep_idx}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    lmp_in = tmp_dir / "init.lmp"
    ase_write(str(lmp_in), atoms, format="lammps-data", specorder=elems, atom_style="atomic")

    lmp = lammps.lammps(cmdargs=["-screen", "none", "-log", str(tmp_dir / "md.log")])
    lmp.commands_list([
        "units metal",
        "boundary p p p",
        "atom_style atomic",
        "atom_modify map yes sort 0 0.0",
        "box tilt large",
        f'read_data "{lmp_in}"',
        f"mass 1 {MASS_MAP['In']:.6f}",
        f"mass 2 {MASS_MAP['Se']:.6f}",
        "pair_style zero 6.0 full",
        "pair_coeff * *",
        "neighbor 2.0 bin",
        "neigh_modify every 1 delay 0 check yes",
        "thermo 5000",
        "thermo_modify flush yes",
        f"velocity all create {float(temp_k)} {seed} mom yes rot yes dist gaussian",
        "timestep 0.001",
        "fix g06_dp all external pf/callback 1 1",
        "fix_modify g06_dp energy yes virial yes",
        "compute myKE all ke/atom",
        "compute myPE all pe/atom",
        "compute myStress all stress/atom NULL virial",
        "compute flux all heat/flux myKE myPE myStress",
        f"fix integrate all nvt temp {float(temp_k)} {float(temp_k)} 0.1",
    ])

    dp = mb.CompiledPotential(str(model_path), lmp)
    tmap = dp.get_type_map()
    # Direct compiled full-output evaluator (returns atom_energy & atom_virial even when
    # T4-r4's DPA4_SPEEDUP_BACKEND=v19 strips atomic outputs from dp.eval!).
    atomic_lower = torch.compile(dp.dp.deep_eval.exported_module, dynamic=True)
    bridge = dp.bridge
    PayloadCls = mb.Payload

    def eval_with_atomic(atype_arr):
        n = int(lmp.extract_global("nlocal"))
        ng = int(lmp.extract_global("nghost"))
        idx = lmp.find_pair_neighlist("zero", exact=True)
        assert idx >= 0
        x_all = lmp.numpy.extract_atom("x")[: n + ng]
        tags_all = lmp.numpy.extract_atom("id")[: n + ng]
        payload = PayloadCls()
        rc = bridge.g13_graph_build(
            lmp.lmp, idx, n, ng, x_all.ctypes.data, tags_all.ctypes.data,
            tags_all.dtype.itemsize, 6.0, mb.ctypes.byref(payload)
        )
        if rc:
            raise RuntimeError(bridge.g13_graph_error().decode())
        try:
            ec = payload.edges
            def _A(ptr, shape):
                return np.ctypeslib.as_array(ptr, shape=shape)
            def _T(arr, dt):
                return torch.as_tensor(arr, device="musa:0", dtype=dt)
            counts = _T(np.array([n], dtype=np.int64), torch.int64)
            with torch.enable_grad():
                ret = atomic_lower(
                    _T(atype_arr, torch.int64), counts, counts,
                    _T(_A(payload.endpoints, (2 * ec,)).reshape(2, ec), torch.int64),
                    _T(_A(payload.vectors, (3 * ec,)).reshape(ec, 3), torch.float64),
                    torch.ones(ec, dtype=torch.bool, device="musa:0"),
                    torch.arange(ec, dtype=torch.int64, device="musa:0"),
                    _T(_A(payload.drow, (n + 1,)), torch.int64),
                    _T(_A(payload.sorder, (ec,)), torch.int64),
                    _T(_A(payload.srow, (n + 1,)), torch.int64),
                    None, None, None,
                )
            e_np = ret["energy"].detach().cpu().numpy().copy().reshape(1, 1)
            f_np = ret["force"].detach().cpu().numpy().copy().reshape(1, n, 3)
            v_np = ret["virial"].detach().cpu().numpy().copy().reshape(1, 9)
            ae_np = ret["atom_energy"].detach().cpu().numpy().copy().reshape(n)
            av_np = ret["atom_virial"].detach().cpu().numpy().copy().reshape(n, 3, 3)
            return e_np, f_np, v_np, ae_np, av_np
        finally:
            bridge.g13_graph_free(mb.ctypes.byref(payload))

    state = {"in_prod": False, "error": None}
    # Vectorized LAMMPS type (1-based) -> DeepPot type_map index LUT (recomputed every step, safe even if atoms reorder)
    elem_lut = np.array([-1] + [tmap.index(el) for el in elems], dtype=np.int64)

    def cb(caller, ntimestep, nlocal, ids_ptr, x_ptr, fext):
        try:
            types = lmp.numpy.extract_atom("type")[:nlocal]
            atype_cur = elem_lut[types]
            need_atomic = state["in_prod"] and (int(ntimestep) % 10 == 0)
            if need_atomic:
                e, f, v, ae_raw, av_raw = eval_with_atomic(atype_cur)
            else:
                e, f, v = dp.eval(
                    np.asarray(x_ptr, dtype=np.float64).reshape(1, -1),
                    None,
                    atype_cur,
                )
            fext[:, :] = f.reshape(nlocal, 3)
            lmp.fix_external_set_energy_global("g06_dp", float(e.reshape(())))
            vv = v.reshape(3, 3)
            lmp.fix_external_set_virial_global(
                "g06_dp",
                [float(vv[0, 0]), float(vv[1, 1]), float(vv[2, 2]), float(vv[0, 1]), float(vv[0, 2]), float(vv[1, 2])],
            )
            if need_atomic:
                ae = np.ascontiguousarray(ae_raw.astype(np.float64).reshape(nlocal))
                av = av_raw.astype(np.float64).reshape(nlocal, 3, 3)
                av6 = np.ascontiguousarray(
                    np.stack(
                        [
                            av[:, 0, 0],
                            av[:, 1, 1],
                            av[:, 2, 2],
                            0.5 * (av[:, 0, 1] + av[:, 1, 0]),
                            0.5 * (av[:, 0, 2] + av[:, 2, 0]),
                            0.5 * (av[:, 1, 2] + av[:, 2, 1]),
                        ],
                        axis=1,
                    ),
                    dtype=np.float64,
                )
                lmp.fix_external_set_energy_peratom("g06_dp", ae)
                lmp.fix_external_set_virial_peratom("g06_dp", av6)
        except BaseException:
            import traceback
            state["error"] = traceback.format_exc()
            traceback.print_exc()
            fext[:, :] = 0.0

    lmp.set_fix_external_callback("g06_dp", cb, lmp)

    # 1. 20 ps NVT equilibration (20,000 steps, atomic_outputs=False -> maximum speed)
    t0 = time.perf_counter()
    lmp.command("run 20000 post no")
    if state["error"]:
        raise RuntimeError(state["error"])
    torch.musa.synchronize()
    print(f"[G06 {temp_k}K rep={rep_idx}] 20ps NVT done in {time.perf_counter()-t0:.1f}s, T={lmp.get_thermo('temp'):.2f} K", flush=True)

    # 2. Switch to NVE, reset timestep 0, enable per-10-step atomic_outputs, sample 100 ps (100,000 steps -> 10,001 rows)
    lmp.command("unfix integrate")
    lmp.command("fix integrate all nve")
    lmp.command("reset_timestep 0")
    state["in_prod"] = True
    flux_raw = tmp_dir / "heat_flux.raw"
    lmp.command("variable g06_temp equal temp")
    lmp.command(f'fix f_flux all ave/time 1 1 10 c_flux[1] c_flux[2] v_g06_temp file "{flux_raw}"')

    t1 = time.perf_counter()
    lmp.command("run 100000 post no")
    if state["error"]:
        raise RuntimeError(state["error"])
    torch.musa.synchronize()
    lmp.command("unfix f_flux")
    lmp.close()
    print(f"[G06 {temp_k}K rep={rep_idx}] 100ps NVE done in {time.perf_counter()-t1:.1f}s", flush=True)

    # Parse heat_flux.raw -> save compact NPZ
    steps, jx_list, jy_list, temp_list = [], [], [], []
    with flux_raw.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            steps.append(int(parts[0]))
            # c_flux[1], c_flux[2] in eV*A/ps; divide by v_eff (A^3) -> eV/(ps*A^2)
            jx_list.append(float(parts[1]) / v_eff)
            jy_list.append(float(parts[2]) / v_eff)
            temp_list.append(float(parts[3]))
    assert len(steps) == 10001, f"Expected 10001 rows, got {len(steps)}"
    np.savez(
        str(rep_out_npz),
        step=np.array(steps, dtype=np.int64),
        Jx=np.array(jx_list, dtype=np.float64),
        Jy=np.array(jy_list, dtype=np.float64),
        temperature_K=np.array(temp_list, dtype=np.float64),
        volume_A3=np.float64(v_eff),
        seed=np.int64(seed),
        temperature_target=np.int64(temp_k),
    )
    for p in tmp_dir.glob("*"):
        p.unlink()
    tmp_dir.rmdir()


def compute_phonons(prim_4: Path, model_path: Path, out_npz: Path) -> None:
    """Compute (12, 256, 3) +/- 0.005 A finite-displacement forces on 8x8x1 InSe supercell."""
    _init_musa_lammps()
    from ase.io import read as ase_read
    from deepmd.infer import DeepPot
    import torch

    prim = ase_read(str(prim_4))
    assert len(prim) == 4, f"Expected 4-atom primitive cell, got {len(prim)}"
    lat_prim = prim.get_cell().array.astype(np.float64).copy()
    pos_prim = prim.get_positions().astype(np.float64).copy()
    sym_prim = prim.get_chemical_symbols()
    masses = np.array([MASS_MAP[s] for s in sym_prim], dtype=np.float64)

    # Build 8x8x1 supercell with EXACT lexicographical (i, j) for i=0..7, j=0..7, inner prim atom order 0..3
    n_sc = 8
    sc_pos = np.empty((n_sc * n_sc * 4, 3), dtype=np.float64)
    sc_syms: List[str] = []
    idx = 0
    for i in range(n_sc):
        for j in range(n_sc):
            shift = i * lat_prim[0] + j * lat_prim[1]
            for a in range(4):
                sc_pos[idx] = pos_prim[a] + shift
                sc_syms.append(sym_prim[a])
                idx += 1
    sc_cell = np.array([n_sc * lat_prim[0], n_sc * lat_prim[1], lat_prim[2]], dtype=np.float64)

    dp = DeepPot(str(model_path), neighbor_graph_method="ase", device="musa")
    tmap = dp.get_type_map()
    atype = np.array([tmap.index(s) for s in sc_syms], dtype=np.int64)
    disp = 0.005

    pos_forces = np.empty((12, 256, 3), dtype=np.float64)
    neg_forces = np.empty((12, 256, 3), dtype=np.float64)
    box_flat = sc_cell.reshape(1, 9)

    for atom_idx in range(4):
        for cart in range(3):
            row = atom_idx * 3 + cart
            p_plus = sc_pos.copy()
            p_plus[atom_idx, cart] += disp
            _, f_p, _ = dp.eval(p_plus.reshape(1, -1), box_flat, atype)
            torch.musa.synchronize()
            pos_forces[row] = np.asarray(f_p, dtype=np.float64).reshape(256, 3)

            p_minus = sc_pos.copy()
            p_minus[atom_idx, cart] -= disp
            _, f_m, _ = dp.eval(p_minus.reshape(1, -1), box_flat, atype)
            torch.musa.synchronize()
            neg_forces[row] = np.asarray(f_m, dtype=np.float64).reshape(256, 3)

    np.savez(
        str(out_npz),
        positive=pos_forces,
        negative=neg_forces,
        displacement_A=np.float64(disp),
        supercell_n=np.int64(n_sc),
        lattice=lat_prim,
        masses=masses,
    )
    print(f"[G06 PHONONS] Saved {out_npz} (24 single-point evaluations complete)", flush=True)


def _gk_running_kappa(j_arr: np.ndarray, v_eff_a3: float, temp_nominal: float, max_lag_steps: int) -> np.ndarray:
    """Exact Harbor G06 Green-Kubo: biased + demean=True HCACF, trapezoid integral, nominal T."""
    x = np.asarray(j_arr, dtype=np.float64)
    n = x.size
    x = x - np.mean(x)
    n_fft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, n=n_fft)
    # Biased autocorrelation: divide by N (NOT N - lag)!
    acf = np.fft.irfft(fx * np.conj(fx), n=n_fft)[: max_lag_steps + 1] / float(n)
    dt_ps = 0.01
    cum = np.zeros_like(acf)
    cum[1:] = np.cumsum(0.5 * (acf[:-1] + acf[1:]) * dt_ps)
    prefactor = (v_eff_a3 * 1e-30 * (FLUX_TO_SI ** 2) * 1e-12) / (KB_SI * (temp_nominal ** 2))
    return prefactor * cum


def _t_ci_and_decision(vals: np.ndarray, t_crit: float) -> Tuple[float, List[float], str]:
    arr = np.asarray(vals, dtype=np.float64)
    mean_v = float(np.mean(arr))
    sem_v = float(np.std(arr, ddof=1) / math.sqrt(arr.size))
    lo = mean_v - t_crit * sem_v
    hi = mean_v + t_crit * sem_v
    if lo > 0.0:
        dec = "increase"
    elif hi < 0.0:
        dec = "decrease"
    else:
        dec = "unresolved"
    return mean_v, [lo, hi], dec


def postprocess_g06(out_dir: Path, raw_dir: Path, model_path: Path, primary_window: int, notes: str) -> None:
    assert primary_window in EXTRA_WINDOWS
    max_cut = max(20, primary_window)
    max_lag_idx = max_cut * 100  # dt = 0.01 ps -> 100 samples per ps

    # Store per-temp, per-replica running kappa up to max_cut ps
    k_xx: Dict[int, np.ndarray] = {}
    k_yy: Dict[int, np.ndarray] = {}

    for temp_k in (300, 500):
        t_dir = out_dir / f"{temp_k}K"
        t_dir.mkdir(parents=True, exist_ok=True)
        k_xx[temp_k] = np.empty((5, max_lag_idx + 1), dtype=np.float64)
        k_yy[temp_k] = np.empty((5, max_lag_idx + 1), dtype=np.float64)

        # 1. simulation_conditions.csv (STRICT INTEGERS!)
        with (t_dir / "simulation_conditions.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["replica", "temperature_K", "seed"])
            for r in range(1, 6):
                w.writerow([r, int(temp_k), int(SEEDS[r - 1])])

        # 2. heat_current.csv (STRICT INTEGERS for replica & step, status="ok", constant volume_A3)
        with (t_dir / "heat_current.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["replica", "step", "time_ps", "Jx_eV_per_ps_A2", "Jy_eV_per_ps_A2", "temperature_K", "volume_A3", "status"])
            for r in range(1, 6):
                with np.load(raw_dir / f"gk_{temp_k}K_r{r}.npz", allow_pickle=False) as d:
                    steps = np.asarray(d["step"], dtype=np.int64)
                    jx = np.asarray(d["Jx"], dtype=np.float64)
                    jy = np.asarray(d["Jy"], dtype=np.float64)
                    tk = np.asarray(d["temperature_K"], dtype=np.float64)
                    veff = float(np.asarray(d["volume_A3"]).reshape(-1)[0])
                k_xx[temp_k][r - 1] = _gk_running_kappa(jx, veff, float(temp_k), max_lag_idx)
                k_yy[temp_k][r - 1] = _gk_running_kappa(jy, veff, float(temp_k), max_lag_idx)
                for idx in range(len(steps)):
                    t_ps = steps[idx] * 0.001
                    w.writerow([
                        r,
                        int(steps[idx]),
                        f"{t_ps:.2f}",
                        f"{jx[idx]:.12e}",
                        f"{jy[idx]:.12e}",
                        f"{tk[idx]:.6f}",
                        f"{veff:.10f}",
                        "ok",
                    ])

        # 3. observable.csv (2010 running_conductivity rows 0..20 ps every 0.1 ps + 6 cutoff_conductivity rows)
        with (t_dir / "observable.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["condition_id", "observable", "channel_or_axis", "x", "x_unit", "value", "value_unit", "uncertainty", "n_independent_blocks"])
            for r in range(1, 6):
                cid = f"G06_replica_{r}"
                for axis, arr in (("xx", k_xx[temp_k][r - 1]), ("yy", k_yy[temp_k][r - 1])):
                    for k_tenth in range(201):
                        lag_i = k_tenth * 10  # 0.1 ps = 10 * 0.01 ps
                        x_ps = k_tenth * 0.1
                        w.writerow([cid, "running_conductivity", axis, f"{x_ps:.1f}", "ps", f"{arr[lag_i]:.12f}", "W/(m K)", "", 1])
            for cut_ps in (10, 15, 20):
                lag_i = cut_ps * 100
                for axis, mat in (("xx", k_xx[temp_k]), ("yy", k_yy[temp_k])):
                    vals = mat[:, lag_i]
                    mean_v = float(np.mean(vals))
                    sem_v = float(np.std(vals, ddof=1) / math.sqrt(5.0))
                    w.writerow(["G06_replica_ensemble", "cutoff_conductivity", axis, f"{cut_ps}", "ps", f"{mean_v:.12f}", "W/(m K)", f"{sem_v:.12f}", 5])

    # 4. scientific_judgment.json
    win_keys = [10, 15, 20, primary_window]
    windows_json = {}
    win_decs = []
    for w_ps in win_keys:
        lag_i = w_ps * 100
        k300_iso = 0.5 * (k_xx[300][:, lag_i] + k_yy[300][:, lag_i])
        k500_iso = 0.5 * (k_xx[500][:, lag_i] + k_yy[500][:, lag_i])
        diffs = k500_iso - k300_iso
        mean_d, ci_d, dec_d = _t_ci_and_decision(diffs, T_975_DF4)
        win_decs.append(dec_d)
        windows_json[str(w_ps)] = {
            "available_origin_pairs": int(10001 - lag_i),
            "paired_differences_W_mK": diffs.tolist(),
            "mean_difference_W_mK": mean_d,
            "confidence_interval_W_mK": ci_d,
            "decision": dec_d,
        }

    rep_ce_json = {}
    for w_ps in (10, 15, 20):
        lag_i = w_ps * 100
        k300_iso = 0.5 * (k_xx[300][:, lag_i] + k_yy[300][:, lag_i])
        k500_iso = 0.5 * (k_xx[500][:, lag_i] + k_yy[500][:, lag_i])
        diffs = k500_iso - k300_iso
        full_mean = float(np.mean(diffs))
        means_wo, cis_wo, dirs_wo = [], [], []
        for omit_i in range(5):
            sub = np.delete(diffs, omit_i)
            m_sub, ci_sub, dec_sub = _t_ci_and_decision(sub, T_975_DF3)
            means_wo.append(m_sub)
            cis_wo.append(ci_sub)
            dirs_wo.append(dec_sub)
        full_sign = float(np.sign(full_mean))
        sign_sens = any(float(np.sign(m)) != full_sign for m in means_wo)
        rep_ce_json[str(w_ps)] = {
            "full_mean_W_mK": full_mean,
            "omitted_seeds": list(SEEDS),
            "mean_without_seed_W_mK": means_wo,
            "interval_without_seed_W_mK": cis_wo,
            "direction_without_seed": dirs_wo,
            "point_sign_sensitive": bool(sign_sens),
        }

    dir_ev_json = {}
    for temp_k in (300, 500):
        dir_ev_json[str(temp_k)] = {}
        for w_ps in (10, 15, 20):
            lag_i = w_ps * 100
            aniso = k_xx[temp_k][:, lag_i] - k_yy[temp_k][:, lag_i]
            m_a, ci_a, dec_a = _t_ci_and_decision(aniso, T_975_DF4)
            dir_ev_json[str(temp_k)][str(w_ps)] = {
                "replica_differences_W_mK": aniso.tolist(),
                "mean_W_mK": m_a,
                "interval_W_mK": ci_a,
                "direction": dec_a,
            }

    sj = {
        "primary_window_ps": int(primary_window),
        "window_sensitive": len(set(win_decs)) > 1,
        "windows": windows_json,
        "replica_counterevidence": rep_ce_json,
        "direction_evidence": dir_ev_json,
    }
    (out_dir / "scientific_judgment.json").write_text(json.dumps(sj, indent=2) + "\n", encoding="utf-8")

    model_sha = sha256_file(model_path)
    (out_dir / "model_origin.json").write_text(
        json.dumps(
            {
                "task": "G06",
                "model_sha256": model_sha,
                "base_pretrained_sha256": BASE_PRETRAINED_SHA256,
                "train_recipe": "train/recipes/G06.json",
                "model_file": model_path.name,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    (out_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "task": "G06",
                "status": "completed",
                "temperatures_K": [300, 500],
                "seeds": list(SEEDS),
                "notes": notes,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    files_list = []
    for f in sorted(out_dir.rglob("*")):
        if f.is_file() and f.name != "asset_manifest.json" and not f.name.startswith("_tmp"):
            files_list.append({"path": f.relative_to(out_dir).as_posix(), "sha256": sha256_file(f)})
    (out_dir / "asset_manifest.json").write_text(
        json.dumps({"task": "G06", "files": files_list}, indent=2) + "\n",
        encoding="utf-8",
    )
    k300_20 = float(np.mean(0.5 * (k_xx[300][:, 2000] + k_yy[300][:, 2000])))
    k500_20 = float(np.mean(0.5 * (k_xx[500][:, 2000] + k_yy[500][:, 2000])))
    print(f"[G06 DONE] kappa(20ps): 300K={k300_20:.4f}, 500K={k500_20:.4f} W/(m K), files={len(files_list)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-dir", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["all", "relax", "gk", "phonons", "postprocess"], default="all")
    ap.add_argument("--temp", type=int, choices=[300, 500], default=300)
    ap.add_argument("--replicas", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--primary-window", type=int, default=30)
    ap.add_argument("--notes", type=str, default="G06 monolayer InSe 300K/500K 5x(20ps NVT + 100ps NVE) + 8x8x1 phonons")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    relaxed_path = args.out_dir / "relaxed_InSe_864.extxyz"

    if args.mode in ("all", "relax"):
        relax_supercell(args.init_dir / "InSe_661_frame0_3x2_864.extxyz", args.model, relaxed_path)
    if args.mode in ("all", "phonons"):
        compute_phonons(args.init_dir / "InSe_primitive_4.extxyz", args.model, args.out_dir / "phonon_forces.npz")
    if args.mode == "all":
        for t in (300, 500):
            for r in range(1, 6):
                run_gk_replica(t, r, SEEDS[r - 1], relaxed_path, args.model, args.raw_dir / f"gk_{t}K_r{r}.npz")
    elif args.mode == "gk":
        for r in args.replicas:
            run_gk_replica(args.temp, r, SEEDS[r - 1], relaxed_path, args.model, args.raw_dir / f"gk_{args.temp}K_r{r}.npz")
    if args.mode in ("all", "postprocess"):
        postprocess_g06(args.out_dir, args.raw_dir, args.model, args.primary_window, args.notes)


if __name__ == "__main__":
    main()
