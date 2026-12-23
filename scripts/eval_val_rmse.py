#!/usr/bin/env python3
"""Evaluate a trained DPA4C model.ckpt.pt on official DeepMD validation systems (E_RMSE, F_RMSE)."""
import argparse, os, sys
from pathlib import Path
import numpy as np

os.environ["DP_BACKEND"] = "pt-expt"
os.environ["TORCH_ALLOW_TF32_MUBLAS_OVERRIDE"] = "0"
os.environ["TORCH_USE_MUSA_DOUBLE_CAST"] = "0"
for p in ("/opt/app-runtime", "/opt/deepmd-kit"):
    if p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

import torch
import torch_musa
from torch_musa.core import mudnn
mudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
from deepmd.infer import DeepPot


def find_val_systems(data_dir: Path):
    for base in (data_dir / "validation", data_dir / "data" / "validation"):
        if base.is_dir():
            return sorted(p for p in base.iterdir() if p.is_dir() and (p / "type.raw").is_file())
    raise RuntimeError(f"No validation systems under {data_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()

    dp = DeepPot(str(args.model), neighbor_graph_method="ase", device="musa")
    tmap = dp.get_type_map()
    val_sys = find_val_systems(args.data)

    e_errs_atom = []
    f_errs = []
    for sdir in val_sys:
        raw_types = np.loadtxt(sdir / "type.raw", dtype=int)
        if raw_types.ndim == 0:
            raw_types = raw_types.reshape(1)
        tm_file = sdir / "type_map.raw"
        if tm_file.is_file():
            local_tmap = [ln.strip() for ln in tm_file.read_text().splitlines() if ln.strip()]
            atype = np.array([tmap.index(local_tmap[t]) for t in raw_types], dtype=np.int64)
        else:
            atype = raw_types.astype(np.int64)
        natoms = len(atype)
        for set_dir in sorted(sdir.glob("set.*")):
            coord = np.load(set_dir / "coord.npy").astype(np.float64)
            box = np.load(set_dir / "box.npy").astype(np.float64)
            ener = np.load(set_dir / "energy.npy").astype(np.float64).reshape(-1)
            force = np.load(set_dir / "force.npy").astype(np.float64).reshape(-1, natoms, 3)
            for i in range(coord.shape[0]):
                e_p, f_p, _ = dp.eval(coord[i : i + 1], box[i : i + 1], atype)
                torch.musa.synchronize()
                e_pred = float(np.asarray(e_p).reshape(-1)[0])
                f_pred = np.asarray(f_p, dtype=np.float64).reshape(natoms, 3)
                e_errs_atom.append((e_pred - ener[i]) / natoms)
                f_errs.append((f_pred - force[i]).reshape(-1))
    e_arr = np.array(e_errs_atom, dtype=np.float64)
    f_arr = np.concatenate(f_errs)
    e_rmse = float(np.sqrt(np.mean(e_arr ** 2)))
    f_rmse = float(np.sqrt(np.mean(f_arr ** 2)))
    print(f"VAL_EVAL model={args.model} n_frames={len(e_arr)} E_RMSE={e_rmse*1000:.3f} meV/atom F_RMSE={f_rmse*1000:.3f} meV/A", flush=True)


if __name__ == "__main__":
    main()
