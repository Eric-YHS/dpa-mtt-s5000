#!/usr/bin/env bash
# dpa-submission/v1 controlled MD entrypoint (`ready` -> `start` -> `done`, RC5.3)
# Supports both:
#   - mode: "production" (default): timed NVT production with exact 3-window mean temperature
#     and dynamic consecutive 2-step `(t-1, t)` audit dumps (`production_audit.npz`: E/F/Stress/V/X)
#     for independent Oracle replay & thermostat-agnostic kinematic consistency verification.
#   - mode: "short_nve": black-box short-range physics & dynamics verification with optional
#     perturbation (`perturb`, dynamic skin rebuild via `pre no`) and ordered step dumps (`short_trace.npz`).
#
# Invocation:
#   bash infer/md.sh --controlled-production --model <MODEL_PT> --config <CONFIG_JSON> --output <OUT_DIR>
set -euo pipefail

CONTROLLED=0
MODEL=""
CONFIG=""
OUT_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --controlled-production) CONTROLLED=1; shift ;;
    --model) MODEL="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --output) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$CONTROLLED" -ne 1 || -z "$MODEL" || -z "$CONFIG" || -z "$OUT_DIR" ]]; then
  echo "Usage: md.sh --controlled-production --model <MODEL_PT> --config <CONFIG_JSON> --output <OUT_DIR>" >&2
  exit 2
fi

export DP_BACKEND=pt-expt
export DP_CUDA_INFER=0
export DP_AMP_INFER=0
export DP_TF32_INFER=0
export TORCH_ALLOW_TF32_MUBLAS_OVERRIDE=0
export TORCH_USE_MUSA_DOUBLE_CAST=0
export NVIDIA_TF32_OVERRIDE=0
export MUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-6}"
export PYTHONPATH="/opt/app-runtime:/opt/deepmd-kit:${PYTHONPATH:-}"
if [[ -d "/opt/lammps-musa/lib" ]]; then
  export LD_LIBRARY_PATH="/opt/lammps-musa/lib:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="/opt/lammps-musa:${PYTHONPATH}"
fi

PYTHON_BIN="${DPA_PYTHON_BIN:-python3}"
mkdir -p "$OUT_DIR"

OPT_DIR="${DPA_OPT_DIR:-/opt/dpa-opt}"
if [[ -f "${OPT_DIR}/libdpa4c_infer.so" && -f "${OPT_DIR}/infer_md_fast.py" ]]; then
  rc=0
  "$PYTHON_BIN" -u "${OPT_DIR}/infer_md_fast.py" "$MODEL" "$CONFIG" "$OUT_DIR" "$OPT_DIR" || rc=$?
  if [[ "$rc" -ne 86 ]]; then
    exit "$rc"
  fi
fi

TMP_PY="$(mktemp /tmp/dpa_md_XXXXXX)"
trap 'rm -f "$TMP_PY"' EXIT
cat > "$TMP_PY" <<'PYEOF'
import json, os, sys, time
from pathlib import Path

# Protect protocol stdout (fd 1) from any Python/C++/MUSA/LAMMPS stdout noise
_PROTO_FD = os.dup(1)
os.dup2(2, 1)
_PROTO_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1)


def _emit_proto(obj):
    _PROTO_OUT.write(json.dumps(obj) + "\n")
    _PROTO_OUT.flush()


# Immediately unlink temp runner script to prevent /tmp leaks even under SIGKILL
try:
    os.unlink(__file__)
except OSError:
    pass

import numpy as np
import torch
from ase.io import read as ase_read, write as ase_write
from ase.data import atomic_masses, atomic_numbers
import lammps
import lammps.core as lammps_core

# Critical S5000 fix: isolate MPICH inside liblammps.so from torch_musa OpenMPI symbols
if Path("/opt/lammps-musa/lammps/liblammps.so").is_file():
    _ORIG_CDLL = lammps_core.CDLL
    def _deepbind_cdll(path, *args, **kwargs):
        if str(path).endswith("liblammps.so"):
            return _ORIG_CDLL("/opt/lammps-musa/lammps/liblammps.so", mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
        return _ORIG_CDLL(path, *args, **kwargs)
    lammps_core.CDLL = _deepbind_cdll

device = "cpu"
try:
    import torch_musa
    from torch_musa.core import mudnn
    mudnn.allow_tf32 = False
    if torch.musa.is_available():
        device = "musa"
except Exception:
    if torch.cuda.is_available():
        device = "cuda"

torch.backends.cuda.matmul.allow_tf32 = False
if hasattr(torch.backends, "cudnn"):
    torch.backends.cudnn.allow_tf32 = False

BAR_TO_GPA = 1e-4


def sync_dev():
    if device == "musa":
        torch.musa.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def reset_peak_mem():
    if device == "musa":
        torch.musa.reset_peak_memory_stats()
    elif device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak_mem_mb() -> float:
    if device == "musa":
        return round(torch.musa.max_memory_allocated() / (1024 * 1024), 2)
    if device == "cuda":
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    return 0.0


def extract_ordered_state(lmp):
    nlocal = int(lmp.extract_global("natoms"))
    ids = np.array(lmp.numpy.extract_atom("id")[:nlocal], dtype=np.int64)
    x = np.array(lmp.numpy.extract_atom("x")[:nlocal], dtype=np.float64)
    v = np.array(lmp.numpy.extract_atom("v")[:nlocal], dtype=np.float64)
    f = np.array(lmp.numpy.extract_atom("f")[:nlocal], dtype=np.float64)
    order = np.argsort(ids)
    lo, hi, xy, yz, xz, _, _ = lmp.extract_box()
    box = np.array(
        [[hi[0] - lo[0], 0.0, 0.0], [xy, hi[1] - lo[1], 0.0], [xz, yz, hi[2] - lo[2]]],
        dtype=np.float64,
    )
    return x[order].copy(), v[order].copy(), f[order].copy(), box


def extract_virial_stress_gpa(lmp) -> np.ndarray:
    """Extract pure virial stress tensor (3x3, GPa) matching DeepPot `virial_eV / vol * 160.2176634`."""
    # LAMMPS compute pressure NULL virial returns [xx, yy, zz, xy, xz, yz] in bars
    # (P_virial = W / V * nktv2p, 1 bar = 1e-4 GPa).
    vec = np.asarray(lmp.numpy.extract_compute("rc3_pvir", 0, 1), dtype=np.float64).reshape(6)
    s = vec * BAR_TO_GPA
    return np.array(
        [
            [s[0], s[3], s[4]],
            [s[3], s[1], s[5]],
            [s[4], s[5], s[2]],
        ],
        dtype=np.float64,
    )


def parse_start_command(raw_line: str):
    """Accept either JSON `{"event":"start","audit_steps":[s1,s2,s3]}` or plain `"start"`."""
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


model_path = Path(sys.argv[1])
cfg = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
out_dir = Path(sys.argv[3])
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
n_atoms = len(atoms)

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
    cmds.append(f"mass {idx} {atomic_masses[atomic_numbers[el]]:.6f}")
cmds += [
    "pair_style zero 6.0 full",
    "pair_coeff * *",
    "neighbor 2.0 bin",
    "neigh_modify every 1 delay 0 check yes",
    "compute rc3_pvir all pressure NULL virial",
    f"velocity all create {temp_K} {seed} mom yes rot yes dist gaussian",
    f"timestep {dt_ps}",
]
if ensemble == "nve":
    cmds.append("fix integrate all nve")
else:
    cmds.append(f"fix integrate all nvt temp {temp_K} {temp_K} 0.1")

# Register running-average temperature fix BEFORE `run 0` so LAMMPS invokes fix->setup() cleanly.
# Every-step running average enables exact zero-overhead window means over arbitrary step intervals
# without recreating fixes under `run ... pre no`.
if mode != "short_nve":
    cmds += [
        "variable rc3_temp equal temp",
        "fix rc3_tavg all ave/time 1 1 1 v_rc3_temp ave running",
    ]
lmp.commands_list(cmds)

# Optional explicit initial velocity array in LAMMPS box frame (decouples step32 from LAMMPS CPU PRNG when provided;
# note: ase_write rotates non-lower-triangular triclinic cells into LAMMPS lower-triangular frame).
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

use_bridge = (
    device == "musa"
    and os.environ.get("DPA_USE_ASE_FALLBACK", "0") != "1"
    and Path("/opt/app-runtime/musa_backend.py").is_file()
    and Path("/opt/app-runtime/lammps_graph_bridge.so").is_file()
)
backend_label = f"ase_deeppot_{device}"
fs = None
if use_bridge:
    import musa_backend as mb
    fs = mb.ForceSource(lmp, {"model": str(model_path), "case": {"elements": elems}})
    fs.install()
    backend_label = "lammps_graph_bridge"
else:
    from deepmd.infer import DeepPot
    dp = DeepPot(str(model_path), neighbor_graph_method="ase", device=device)
    tmap = dp.get_type_map()
    lmp.command("fix dpext all external pf/callback 1 1")
    lmp.command("fix_modify dpext energy yes virial yes")
    def cb(caller, ntimestep, nlocal, ids_ptr, x_ptr, fext):
        pos = np.asarray(x_ptr, dtype=np.float64).reshape(1, -1)
        types = lmp.numpy.extract_atom("type")[:nlocal]
        atype = np.array([tmap.index(elems[int(t) - 1]) for t in types], dtype=np.int64)
        lo, hi, xy, yz, xz, _, _ = lmp.extract_box()
        box = np.array([
            hi[0] - lo[0], 0.0, 0.0,
            xy, hi[1] - lo[1], 0.0,
            xz, yz, hi[2] - lo[2],
        ], dtype=np.float64).reshape(1, 9)
        e, f, v = dp.eval(pos, box, atype)
        sync_dev()
        fext[:, :] = np.asarray(f, dtype=np.float64).reshape(nlocal, 3)
        lmp.fix_external_set_energy_global("dpext", float(np.asarray(e).reshape(-1)[0]))
        v_arr = np.asarray(v, dtype=np.float64).reshape(3, 3)
        lmp.fix_external_set_virial_global(
            "dpext",
            [v_arr[0, 0], v_arr[1, 1], v_arr[2, 2], v_arr[0, 1], v_arr[0, 2], v_arr[1, 2]],
        )
    lmp.set_fix_external_callback("dpext", cb, lmp)

# 1. Warmup phase (before `ready`)
reset_peak_mem()
t_w0 = time.perf_counter()
lmp.command("run 0")
if fs and getattr(fs, "error", None):
    raise RuntimeError(fs.error)
if warmup_steps > 0:
    lmp.command(f"run {warmup_steps} pre no post no")
    if fs and getattr(fs, "error", None):
        raise RuntimeError(fs.error)
    sync_dev()
warmup_s = round(time.perf_counter() - t_w0, 4)

# 2. Emit `ready` and wait for `start` from controller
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
    lmp.close()
    _PROTO_OUT.flush()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

e_start = float(lmp.get_thermo("etotal"))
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
        x, v, f, b = extract_ordered_state(lmp)
        d_steps.append(int(st_val))
        d_pos.append(x)
        d_vel.append(v)
        d_frc.append(f)
        d_box.append(b)
        d_pe.append(float(lmp.get_thermo("pe")))
        d_ke.append(float(lmp.get_thermo("ke")))
        d_etot.append(float(lmp.get_thermo("etotal")))
        d_temp.append(float(lmp.get_thermo("temp")))

    t_m0 = time.perf_counter()
    cur = 0
    if 0 in ordered_targets:
        capture_step(0)
    for nxt in ordered_targets:
        if nxt <= cur:
            continue
        delta = nxt - cur
        # Always use `pre no` (including immediately after `displace_atoms`) so dynamic neighbor-list
        # skin rebuild is genuinely exercised by Layer 3B rather than bypassed by `pre yes`.
        lmp.command(f"run {delta} pre no post no")
        if fs and getattr(fs, "error", None):
            raise RuntimeError(fs.error)
        sync_dev()
        cur = nxt
        capture_step(cur)
        if perturb_step is not None and cur == perturb_step:
            mv = perturb.get("move", [1.15, 0.0, 0.0])
            rd = float(perturb.get("random", 0.08))
            pseed = int(perturb.get("seed", 20261201))
            lmp.command(f"displace_atoms all move {mv[0]} {mv[1]} {mv[2]} units box")
            if rd > 0:
                lmp.command(f"displace_atoms all random {rd} {rd} {rd} {pseed} units box")
    elapsed_s = time.perf_counter() - t_m0
    e_end = float(lmp.get_thermo("etotal"))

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
    # Controlled production:
    #  - Exact every-step per-window mean temperature derived from running average `rc3_tavg`
    #  - Dynamic audit steps (received via `start` JSON or defaulting to 3 equal-window end steps)
    #  - Each audit point captures consecutive 2 steps `(s_k - 1, s_k)` with full E/F/Stress/V/X
    n_seg = max(1, audit_windows)
    if req_audit_steps is not None:
        audit_rel_steps = sorted(set(int(s) for s in req_audit_steps if 2 <= int(s) <= measure_steps))
    else:
        seg_steps = [measure_steps // n_seg] * n_seg
        seg_steps[-1] += measure_steps - sum(seg_steps)
        acc = 0
        audit_rel_steps = []
        for sc in seg_steps:
            acc += sc
            if acc >= 2:
                audit_rel_steps.append(acc)
    if not audit_rel_steps and measure_steps >= 2:
        audit_rel_steps = [measure_steps]

    # Window end steps (always 3 windows spanning the full measure_steps)
    win_seg = [measure_steps // n_seg] * n_seg
    win_seg[-1] += measure_steps - sum(win_seg)
    win_ends = []
    acc = 0
    for sc in win_seg:
        acc += sc
        win_ends.append(acc)

    # Build ordered event schedule: each audit point needs (s-1, s); each window end needs mean_temp
    event_steps = set(win_ends)
    audit_pair_map = {}
    for p_idx, s_end in enumerate(audit_rel_steps):
        event_steps.add(s_end - 1)
        event_steps.add(s_end)
        audit_pair_map.setdefault(s_end - 1, []).append((p_idx, 0))
        audit_pair_map.setdefault(s_end, []).append((p_idx, 1))
    ordered_events = sorted(s for s in event_steps if 1 <= s <= measure_steps)

    audit_steps_abs, audit_steps_rel, audit_pair_idx = [], [], []
    audit_pos, audit_vel, audit_frc, audit_box = [], [], [], []
    audit_pe, audit_stress = [], []

    def read_running_temp_sum():
        cur_abs = int(lmp.get_thermo("step"))
        t_run = float(lmp.extract_fix("rc3_tavg", 0, 0))
        # fix ave/time 1 1 1 ave running registered before `run 0` accumulates steps 0..cur_abs (cur_abs + 1 samples)
        return cur_abs, t_run, t_run * (cur_abs + 1)

    t_m0 = time.perf_counter()
    prev_abs, prev_trun, prev_tsum = read_running_temp_sum()
    win_start_abs = prev_abs
    win_start_tsum = prev_tsum
    win_end_set = {st: idx for idx, st in enumerate(win_ends)}

    cur_rel = 0
    for nxt_rel in ordered_events:
        delta = nxt_rel - cur_rel
        if delta > 0:
            lmp.command(f"run {delta} pre no post no")
            if fs and getattr(fs, "error", None):
                raise RuntimeError(fs.error)
            sync_dev()
            cur_rel = nxt_rel

        cur_abs = int(lmp.get_thermo("step"))
        if cur_rel in audit_pair_map:
            x_f, v_f, f_f, b_f = extract_ordered_state(lmp)
            s_gpa = extract_virial_stress_gpa(lmp)
            pe_val = float(lmp.get_thermo("pe"))
            for p_idx, _sub in audit_pair_map[cur_rel]:
                audit_steps_abs.append(cur_abs)
                audit_steps_rel.append(cur_rel)
                audit_pair_idx.append(p_idx)
                audit_pos.append(x_f.copy())
                audit_vel.append(v_f.copy())
                audit_frc.append(f_f.copy())
                audit_box.append(b_f.copy())
                audit_pe.append(pe_val)
                audit_stress.append(s_gpa.copy())

        if cur_rel in win_end_set:
            w_idx = win_end_set[cur_rel]
            now_abs, now_trun, now_tsum = read_running_temp_sum()
            d_n = now_abs - win_start_abs
            if d_n > 0 and np.isfinite(now_trun) and now_trun > 0 and np.isfinite(win_start_tsum):
                t_mean = (now_tsum - win_start_tsum) / float(d_n)
            else:
                t_mean = float(lmp.get_thermo("temp"))
            win_start_abs = now_abs
            win_start_tsum = now_tsum
            window_records.append({
                "window": w_idx,
                "step": now_abs,
                "rel_step": cur_rel,
                "mean_temp_K": float(t_mean),
                "temp_K": float(lmp.get_thermo("temp")),
                "raw_running_temp_K": float(now_trun),
                "pe_eV": float(lmp.get_thermo("pe")),
                "etotal_eV": float(lmp.get_thermo("etotal")),
            })

    elapsed_s = time.perf_counter() - t_m0
    e_end = float(lmp.get_thermo("etotal"))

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

pvram = peak_mem_mb()
lmp.close()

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
os._exit(0)
PYEOF
"$PYTHON_BIN" -u "$TMP_PY" "$MODEL" "$CONFIG" "$OUT_DIR"
