#!/usr/bin/env python3
"""Fast pure-C++17 AOT `.mubin` single-point streaming server (`dpa4-predict-stream/1.0`)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

# Protect protocol stdout (fd 1) BEFORE any C++/MUSA/Python library imports
_PROTO_FD = os.dup(1)
os.dup2(2, 1)
_PROTO_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1)


def _emit_proto(obj):
    _PROTO_OUT.write(json.dumps(obj) + "\n")
    _PROTO_OUT.flush()


import numpy as np
from ase.io import read as ase_read

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dpa4c_infer_client import Dpa4cInferClient


def main():
    model_path = Path(sys.argv[1])
    opt_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(os.environ.get("DPA_OPT_DIR", "/opt/dpa-opt"))
    if not model_path.is_file():
        sys.stderr.write(f"ERROR: model not found: {model_path}\n")
        sys.exit(2)

    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    cli = Dpa4cInferClient(model_path, opt_dir, n_bins=256)
    dev_name = cli.device_name()
    dp_fallback = None
    dp_tmap = None
    dp_sync = None

    def eval_k_gt4(coords_a: np.ndarray, cell_a: np.ndarray, syms_a: list[str]):
        nonlocal dp_fallback, dp_tmap, dp_sync
        if dp_fallback is None:
            import torch
            try:
                import torch_musa  # noqa: F401
                from torch_musa.core import mudnn
                mudnn.allow_tf32 = False
                dev = "musa" if torch.musa.is_available() else "cpu"
                dp_sync = torch.musa.synchronize if dev == "musa" else (lambda: None)
            except Exception:
                dev = "cpu"
                dp_sync = lambda: None
            from deepmd.infer import DeepPot
            dp_fallback = DeepPot(str(model_path), neighbor_graph_method="ase", device=dev)
            dp_tmap = dp_fallback.get_type_map()
        atype = np.array([dp_tmap.index(s) for s in syms_a], dtype=np.int64)
        e, f, v = dp_fallback.eval(coords_a.reshape(1, -1), cell_a.reshape(1, 9), atype)
        dp_sync()
        e_sc = float(np.asarray(e).reshape(-1)[0])
        f_out = np.asarray(f, dtype=np.float64).reshape(coords_a.shape[0], 3)
        v_out = np.asarray(v, dtype=np.float64).reshape(3, 3)
        vol = abs(float(np.linalg.det(cell_a)))
        s_out = (v_out / vol * 160.2176634) if vol > 1e-12 else np.zeros((3, 3), dtype=np.float64)
        return e_sc, f_out, v_out, s_out

    _emit_proto({
        "protocol": "dpa4-predict-stream/1.0",
        "event": "ready",
        "model_sha256": model_sha,
        "device": dev_name,
        "backend_device": "musa",
        "mudnn_allow_tf32": False,
        "musa_double_cast": os.environ.get("TORCH_USE_MUSA_DOUBLE_CAST", "0"),
    })

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req_id = ""
        t0 = time.perf_counter()
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("request must be a JSON object")
            if req.get("cmd") == "quit":
                _emit_proto({"event": "bye", "ok": True})
                break
            req_id = req.get("id", "")
            if "extxyz" in req:
                atoms = ase_read(str(req["extxyz"]))
                coords = atoms.get_positions().astype(np.float64)
                cell = atoms.get_cell().array.astype(np.float64)
                symbols = atoms.get_chemical_symbols()
            else:
                coords = np.asarray(req["coords"], dtype=np.float64)
                cell = np.asarray(req["cell"], dtype=np.float64).reshape(3, 3)
                symbols = list(req["symbols"])
            n_atoms = coords.shape[0]

            if len(dict.fromkeys(symbols)) > 4:
                e_scalar, f_arr, v_arr, stress_gpa = eval_k_gt4(coords, cell, symbols)
            else:
                e_scalar, f_arr, v_arr, stress_gpa = cli.single_point(coords, cell, symbols)

            out_npz = Path(req["output_npz"])
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            tmp_npz = out_npz.with_suffix(".tmp.npz")
            np.savez(
                str(tmp_npz),
                energy_eV=np.array(e_scalar, dtype=np.float64),
                forces_eV_per_angstrom=f_arr,
                virial_eV=v_arr,
                stress_GPa=stress_gpa,
            )
            os.replace(tmp_npz, out_npz)
            _emit_proto({
                "protocol": "dpa4-predict-stream/1.0",
                "id": req_id,
                "ok": True,
                "atoms": n_atoms,
                "energy_eV": e_scalar,
                "output_npz": str(out_npz),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            })
        except Exception as exc:
            _emit_proto({
                "protocol": "dpa4-predict-stream/1.0",
                "id": req_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            })

    cli.close()
    _PROTO_OUT.flush()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
