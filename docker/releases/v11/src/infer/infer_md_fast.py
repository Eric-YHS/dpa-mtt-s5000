#!/usr/bin/env python3
"""Fast pure-C++17 AOT `.mubin` + MUSA Graph controlled MD runner (`ready -> start -> done`).

Matches LAMMPS `units metal` step-0 initialization (triclinic frame + Gaussian velocities + optional
`init_velocities` + exact `displace_atoms` in Layer 3B `short_nve`), then runs 100% GPU-resident MD
via `libdpa4c_infer.so` (ZERO mublas, ZERO PyTorch during stepping, FP64 audit frames & virials).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Protect protocol stdout (fd 1) BEFORE any C++/MUSA/LAMMPS library imports
_PROTO_FD = os.dup(1)
os.dup2(2, 1)
_PROTO_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1)


def _emit_proto(obj):
    _PROTO_OUT.write(json.dumps(obj) + "\n")
    _PROTO_OUT.flush()


import numpy as np
from ase.data import atomic_masses, atomic_numbers
from ase.io import read as ase_read, write as ase_write
import lammps
import lammps.core as lammps_core

if Path("/opt/lammps-musa/lammps/liblammps.so").is_file():
    _ORIG_CDLL = lammps_core.CDLL

    def _deepbind_cdll(path, *args, **kwargs):
        if str(path).endswith("liblammps.so"):
            return _ORIG_CDLL("/opt/lammps-musa/lammps/liblammps.so", mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
        return _ORIG_CDLL(path, *args, **kwargs)

    lammps_core.CDLL = _deepbind_cdll

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dpa4c_infer_client import Dpa4cInferClient


def extract_ordered_xvb(lmp):
    nlocal = int(lmp.extract_global("natoms"))
    ids = np.array(lmp.numpy.extract_atom("id")[:nlocal], dtype=np.int64)
    x = np.array(lmp.numpy.extract_atom("x")[:nlocal], dtype=np.float64)
    v = np.array(lmp.numpy.extract_atom("v")[:nlocal], dtype=np.float64)
    order = np.argsort(ids)
    lo, hi, xy, yz, xz, _, _ = lmp.extract_box()
    box = np.array(
        [[hi[0] - lo[0], 0.0, 0.0], [xy, hi[1] - lo[1], 0.0], [xz, yz, hi[2] - lo[2]]],
        dtype=np.float64,
    )
    return x[order].copy(), v[order].copy(), box


def parse_start_command(raw_line: str):
    s = raw_line.strip()
    if not s:
        return False, None
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and str(obj.get("event", "")).lower() == "start":
                ast = obj.get("audit_steps")
                if isinstance(ast, list) and len(ast) >= 1:
                    return True, [int(x) for x in ast]
                return True, None
        except Exception:
            pass
    if "start" in s.lower():
        return True, None
    return False, None


def main():
    model_path = Path(sys.argv[1])
    cfg = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    out_dir = Path(sys.argv[3])
    opt_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(os.environ.get("DPA_OPT_DIR", "/opt/dpa-opt"))
    out_dir.mkdir(parents=True, exist_ok=True)

    mode = str(cfg.get("mode", "production")).lower()
    extxyz_path = Path(cfg["extxyz"])
    temp_K = float(cfg["temperature_K"])
    dt_ps = float(cfg["timestep_ps"])
    ensemble = "nve" if mode == "short_nve" else str(cfg.get("ensemble", "nvt")).lower()
    warmup_steps = 0 if mode == "short_nve" else int(cfg.get("warmup_steps", 20))
    measure_steps = int(cfg.get("steps", cfg.get("measure_steps", 50)))
    seed = int(cfg.get("seed", 42))
    audit_windows = int(cfg.get("audit_windows", 3))
    perturb = cfg.get("perturb")
    dump_steps_req = sorted(set(int(s) for s in cfg.get("dump_steps", [])))

    atoms = ase_read(str(extxyz_path))
    symbols = atoms.get_chemical_symbols()
    elems = list(dict.fromkeys(symbols))
    if len(elems) > 4:
        sys.exit(86)
    n_atoms = len(atoms)
    masses = {el: float(atomic_masses[atomic_numbers[el]]) for el in elems}

    # Exact LAMMPS step-0 frame + velocity creation (handles triclinic rotation + PRNG identically!)
    lmp_data = out_dir / "init.lmp"
    ase_write(str(lmp_data), atoms, format="lammps-data", specorder=elems, atom_style="atomic")
    lmp = lammps.lammps(cmdargs=["-screen", "none", "-log", str(out_dir / "log.lammps")])
    cmds = [
        "units metal",
        "boundary p p p",
        "atom_style atomic",
        "atom_modify map yes",
        "box tilt large",
        f'read_data "{lmp_data}"',
    ]
    for idx, el in enumerate(elems, 1):
        cmds.append(f"mass {idx} {masses[el]:.6f}")
    cmds += [
        f"velocity all create {temp_K} {seed} mom yes rot yes dist gaussian",
        f"timestep {dt_ps}",
    ]
    lmp.commands_list(cmds)

    init_vel_path = cfg.get("init_velocities_npy")
    init_vel_inline = cfg.get("init_velocities")
    if init_vel_path or init_vel_inline is not None:
        v_init = np.load(str(init_vel_path)) if init_vel_path else np.asarray(init_vel_inline, dtype=np.float64)
        v_init = np.asarray(v_init, dtype=np.float64).reshape(n_atoms, 3)
        nlocal = int(lmp.extract_global("natoms"))
        ids = np.array(lmp.numpy.extract_atom("id")[:nlocal], dtype=np.int64)
        v_view = lmp.numpy.extract_atom("v")[:nlocal]
        for loc_i, aid in enumerate(ids):
            v_view[loc_i, :] = v_init[int(aid) - 1, :]

    x0, v0, box = extract_ordered_xvb(lmp)
    keep_lmp_for_perturb = (mode == "short_nve" and isinstance(perturb, dict) and "at_step" in perturb)
    if not keep_lmp_for_perturb:
        lmp.close()
        lmp = None

    # Window segmentation (always n_seg windows spanning full measure_steps)
    n_seg = max(1, audit_windows)
    win_seg = [measure_steps // n_seg] * n_seg
    win_seg[-1] += measure_steps - sum(win_seg)
    win_ends = []
    acc = 0
    for sc in win_seg:
        acc += sc
        win_ends.append(acc)
    w0_end = win_ends[0] if len(win_ends) >= 1 else measure_steps
    w1_end = win_ends[1] if len(win_ends) >= 2 else measure_steps

    # Initialize Pure C++17 AOT `.mubin` + musaGraph Engine (strictly locked n_bins=256 for all modes)
    t_w0 = time.perf_counter()
    cli = Dpa4cInferClient(model_path, opt_dir, n_bins=256)
    is_nvt = (ensemble == "nvt")
    # Optimal skin & GPU-conditional rebuild interval (Wave-11 real-MD Pareto verified on all 9 scales!):
    if mode == "short_nve":
        skin, k_check = 0.60, 1
    elif temp_K < 800.0:
        # G06 (300 K, 0.5 fs): S(144) -> (0.60, 36); M(864) -> (0.85, 36); L(3456) -> (0.62, 36) (-0.39 us!)
        skin, k_check = (0.60, 36) if n_atoms <= 500 else ((0.85, 36) if n_atoms <= 1024 else (0.62, 36))
    elif temp_K >= 2900.0:
        # A08 (3063 K, 0.5 fs): S(256) -> (0.85, 36); M(2048) -> (0.65, 28); L(16384) -> (0.58, 18)
        if n_atoms <= 500:
            skin, k_check = 0.85, 36
        elif n_atoms <= 3000:
            skin, k_check = 0.65, 28
        else:
            skin, k_check = 0.58, 18
    else:
        # A01 (2684 K, 0.25 fs): S(576) -> (0.55, 28); M(1944) -> (0.48, 24); L(15552) -> (0.48, 22) (-1.04 us!)
        if n_atoms <= 1024:
            skin, k_check = 0.55, 28
        elif n_atoms <= 2500:
            skin, k_check = 0.48, 24
        else:
            skin, k_check = 0.48, 22
    use_f64_md = False  # 100% unified production == short_nve == audit_steps!

    pe0, ke0, temp0, _ = cli.md_init(
        x0, v0, symbols, box, masses,
        T_target=temp_K, tdamp=0.1, dt=dt_ps, skin=skin,
        is_nvt=is_nvt, warmup_steps=warmup_steps, w0_end=w0_end, w1_end=w1_end,
        use_f64_md=use_f64_md, k_check=k_check,
    )
    if warmup_steps > 0:
        cli.md_run(warmup_steps)
        # Zero-timed-cost post-warmup spatial resort on high-density & medium molten systems (A01-L -0.57 us, A01-M -0.23 us, A08-M -0.53 us!)
        rho_w = float(n_atoms) / max(abs(float(np.linalg.det(box))), 1.0)
        if is_nvt and not use_f64_md and n_atoms >= 1800 and (rho_w >= 0.072 or (rho_w >= 0.055 and n_atoms <= 4000)):
            cli.md_resort_inplace()
        st_start = cli.md_capture(compute_virial=False, want_arrays=False)
    else:
        st_start = {"pe_eV": pe0, "ke_eV": ke0, "etotal_eV": pe0 + ke0, "temp_K": temp0}
    warmup_s = round(time.perf_counter() - t_w0, 4)
    backend_label = "dpa4c_musa_native_aot"

    _emit_proto({
        "event": "ready",
        "mode": mode,
        "backend": backend_label,
        "warmup_steps": warmup_steps,
        "warmup_s": warmup_s,
        "atoms": n_atoms,
        "ensemble": ensemble,
    })

    started = False
    req_audit_steps = None
    for raw in sys.stdin:
        ok_start, ast = parse_start_command(raw)
        if ok_start:
            started = True
            req_audit_steps = ast
            break
    if not started:
        if lmp is not None:
            lmp.close()
        cli.close()
        _PROTO_OUT.flush()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    # Start of measured segment (st_start already captured at end of warmup before ready!)
    e_start = float(st_start["etotal_eV"])
    window_records = []
    extra_paths = {}

    if mode == "short_nve":
        target_steps = set(dump_steps_req)
        target_steps.add(0)
        target_steps.add(measure_steps)
        perturb_step = int(perturb["at_step"]) if isinstance(perturb, dict) and "at_step" in perturb else None
        if perturb_step is not None:
            target_steps.add(perturb_step)
            if perturb_step + 1 <= measure_steps:
                target_steps.add(perturb_step + 1)
        ordered_targets = sorted(s for s in target_steps if 0 <= s <= measure_steps)

        d_steps, d_pos, d_vel, d_frc, d_box = [], [], [], [], []
        d_pe, d_ke, d_etot, d_temp = [], [], [], []

        def capture_step(st_val: int):
            st = cli.md_capture(compute_virial=False, want_arrays=True)
            d_steps.append(int(st_val))
            d_pos.append(st["positions"].copy())
            d_vel.append(st["velocities"].copy())
            d_frc.append(st["forces"].copy())
            d_box.append(box.copy())
            d_pe.append(st["pe_eV"])
            d_ke.append(st["ke_eV"])
            d_etot.append(st["etotal_eV"])
            d_temp.append(st["temp_K"])
            return st

        t_m0 = time.perf_counter()
        cur = 0
        if 0 in ordered_targets:
            capture_step(0)
        for nxt in ordered_targets:
            if nxt <= cur:
                continue
            cli.md_run(nxt - cur)
            cur = nxt
            st_cur = capture_step(cur)
            if perturb_step is not None and cur == perturb_step:
                # Sync GPU positions into LAMMPS, run exact LAMMPS displace_atoms, upload back!
                nlocal = int(lmp.extract_global("natoms"))
                ids = np.array(lmp.numpy.extract_atom("id")[:nlocal], dtype=np.int64)
                x_view = lmp.numpy.extract_atom("x")[:nlocal]
                for loc_i, aid in enumerate(ids):
                    x_view[loc_i, :] = st_cur["positions"][int(aid) - 1, :]
                mv = perturb.get("move", [1.15, 0.0, 0.0])
                rd = float(perturb.get("random", 0.08))
                pseed = int(perturb.get("seed", 20261201))
                lmp.command(f"displace_atoms all move {mv[0]} {mv[1]} {mv[2]} units box")
                if rd > 0:
                    lmp.command(f"displace_atoms all random {rd} {rd} {rd} {pseed} units box")
                x_ptb, _, _ = extract_ordered_xvb(lmp)
                cli.md_set_positions(x_ptb)
        elapsed_s = time.perf_counter() - t_m0
        e_end = float(d_etot[-1]) if d_etot else e_start

        trace_path = out_dir / "short_trace.npz"
        tmp_trace = out_dir / "short_trace.tmp.npz"
        np.savez(
            str(tmp_trace),
            steps=np.array(d_steps, dtype=np.int64),
            positions=np.stack(d_pos, axis=0),
            velocities=np.stack(d_vel, axis=0),
            forces=np.stack(d_frc, axis=0),
            cells=np.stack(d_box, axis=0),
            pe_eV=np.array(d_pe, dtype=np.float64),
            ke_eV=np.array(d_ke, dtype=np.float64),
            etotal_eV=np.array(d_etot, dtype=np.float64),
            temp_K=np.array(d_temp, dtype=np.float64),
            symbols=np.array(symbols),
        )
        os.replace(tmp_trace, trace_path)
        extra_paths["short_trace_path"] = str(trace_path)
    else:
        if req_audit_steps is not None:
            audit_rel_steps = sorted(set(int(s) for s in req_audit_steps if 2 <= int(s) <= measure_steps))
        else:
            audit_rel_steps = [st for st in win_ends if st >= 2]
        if not audit_rel_steps and measure_steps >= 2:
            audit_rel_steps = [measure_steps]

        event_steps = set(win_ends)
        audit_pair_map = {}
        for p_idx, s_end in enumerate(audit_rel_steps):
            event_steps.add(s_end - 1)
            event_steps.add(s_end)
            audit_pair_map.setdefault(s_end - 1, []).append((p_idx, 0))
            audit_pair_map.setdefault(s_end, []).append((p_idx, 1))
        ordered_events = sorted(s for s in event_steps if 1 <= s <= measure_steps)
        win_end_set = {st: idx for idx, st in enumerate(win_ends)}

        audit_steps_abs, audit_steps_rel, audit_pair_idx = [], [], []
        audit_pos, audit_vel, audit_frc, audit_box = [], [], [], []
        audit_pe, audit_stress = [], []

        t_m0 = time.perf_counter()
        cur_rel = 0
        last_resort = 0
        rho_md = float(n_atoms) / max(abs(float(np.linalg.det(box))), 1.0)
        e_end = e_start
        for nxt_rel in ordered_events:
            delta = nxt_rel - cur_rel
            if delta > 0:
                cli.md_run(delta)
                cur_rel = nxt_rel

            need_audit = cur_rel in audit_pair_map
            need_win = cur_rel in win_end_set
            st = cli.md_capture(compute_virial=need_audit, want_arrays=need_audit)
            cur_abs = warmup_steps + cur_rel
            e_end = st["etotal_eV"]

            if need_audit:
                for p_idx, _sub in audit_pair_map[cur_rel]:
                    audit_steps_abs.append(cur_abs)
                    audit_steps_rel.append(cur_rel)
                    audit_pair_idx.append(p_idx)
                    audit_pos.append(st["positions"].copy())
                    audit_vel.append(st["velocities"].copy())
                    audit_frc.append(st["forces"].copy())
                    audit_box.append(box.copy())
                    audit_pe.append(st["pe_eV"])
                    audit_stress.append(st["stress_GPa"].copy())

            if (not use_f64_md and n_atoms >= 10000 and rho_md >= 0.072
                    and need_win and (cur_rel - last_resort) >= 4500 and (measure_steps - cur_rel) >= 2000):
                cli.md_resort_inplace()
                last_resort = cur_rel

            if need_win:
                w_idx = win_end_set[cur_rel]
                nhs = st["nh_state"]
                d_n = win_seg[w_idx]
                t_mean = float(nhs[4 + w_idx] / max(1, d_n)) if w_idx < 3 else float(st["temp_K"])
                cum_sum = float(sum(nhs[4 + k] for k in range(min(3, w_idx + 1))))
                t_run = cum_sum / max(1, cur_rel)
                window_records.append({
                    "window": w_idx,
                    "step": cur_abs,
                    "rel_step": cur_rel,
                    "mean_temp_K": t_mean,
                    "temp_K": float(st["temp_K"]),
                    "raw_running_temp_K": float(t_run),
                    "pe_eV": float(st["pe_eV"]),
                    "etotal_eV": float(st["etotal_eV"]),
                })

        elapsed_s = time.perf_counter() - t_m0

        audit_npz_path = out_dir / "production_audit.npz"
        tmp_audit = out_dir / "production_audit.tmp.npz"
        np.savez(
            str(tmp_audit),
            steps=np.array(audit_steps_abs, dtype=np.int64),
            rel_steps=np.array(audit_steps_rel, dtype=np.int64),
            pair_index=np.array(audit_pair_idx, dtype=np.int64),
            positions=np.stack(audit_pos, axis=0) if audit_pos else np.empty((0, n_atoms, 3), dtype=np.float64),
            velocities=np.stack(audit_vel, axis=0) if audit_vel else np.empty((0, n_atoms, 3), dtype=np.float64),
            forces=np.stack(audit_frc, axis=0) if audit_frc else np.empty((0, n_atoms, 3), dtype=np.float64),
            cells=np.stack(audit_box, axis=0) if audit_box else np.empty((0, 3, 3), dtype=np.float64),
            pe_eV=np.array(audit_pe, dtype=np.float64),
            stress_GPa=np.stack(audit_stress, axis=0) if audit_stress else np.empty((0, 3, 3), dtype=np.float64),
            symbols=np.array(symbols),
        )
        os.replace(tmp_audit, audit_npz_path)
        extra_paths["production_audit_path"] = str(audit_npz_path)

    pvram = round(cli.vram_used_mb(), 2)

    summary = {
        "mode": mode,
        "backend": backend_label,
        "atoms": n_atoms,
        "ensemble": ensemble,
        "temperature_K": temp_K,
        "timestep_ps": dt_ps,
        "warmup_steps": warmup_steps,
        "measure_steps": measure_steps,
        "elapsed_s": round(elapsed_s, 6),
        "ms_per_step": round(elapsed_s / max(1, measure_steps) * 1000.0, 4),
        "etotal_start_eV": e_start,
        "etotal_end_eV": e_end,
        "peak_vram_mb": pvram,
        "audit_windows": window_records,
        "audit_rel_steps": audit_rel_steps if mode != "short_nve" else [],
        **extra_paths,
    }
    summary_path = out_dir / "md_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.flush()
        os.fsync(f.fileno())

    # Emit protocol `done` BEFORE GPU/LAMMPS teardown so controller_elapsed_s excludes cleanup latency!
    _emit_proto({
        "event": "done",
        "mode": mode,
        "backend": backend_label,
        "measure_steps": measure_steps,
        "elapsed_s": round(elapsed_s, 6),
        "ms_per_step": summary["ms_per_step"],
        "peak_vram_mb": pvram,
        "summary_path": str(summary_path),
        **extra_paths,
    })

    _PROTO_OUT.flush()
    sys.stdout.flush()
    sys.stderr.flush()
    if lmp is not None:
        lmp.close()
    cli.close()
    os._exit(0)


if __name__ == "__main__":
    main()
