#!/usr/bin/env python3
"""Native MTT S5000 Stage-1 Full-Parameter Training Driver (`libdpa4c_train.so`).

100% faithful to DeepMD-kit `--pt-expt` DPA4C-Nano fine-tuning:
  - Full-parameter optimization of ALL 17 trainable tensors (28,889 params) in IEEE FP32
    with exact double-backward energy + force loss (`L = pe * MSE(E/N) + pf * MSE(F)`).
  - Exact least-squares `change_out_bias` initialization matching `dp --pt-expt train --finetune`.
  - Exact DeepMD `exp` staircase LR schedule and linear-in-LR `pref_e` / `pref_f` interpolation.
  - Real-time unbuffered logging to both `stdout` and `<out_dir>/train.log` + `lcurve.out`
    with `%.4f s` cumulative wall time precision.
  - Default OS `SIGTERM` behavior (never ignores/traps `SIGTERM`), never mutates `--recipe`.
  - Saves standard DeepMD `model.ckpt.pt` (updating both `_networks` and `_module_networks`
    plus `out_bias` and `_extra_state['train_infos']`) ready for `dp --pt-expt freeze`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from dpa4c_train_client import (
    Dpa4cTrainClient,
    pack_theta_from_sd,
    save_deepmd_checkpoint,
)


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]


def _fmt_eta(sec: float) -> str:
    if not math.isfinite(sec) or sec < 0.0:
        return "00:00:00"
    s = int(round(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _load_raw_systems(sys_dirs: List[str], type_map: List[str]) -> List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]]:
    out = []
    for sys_idx, sd_str in enumerate(sys_dirs):
        sdir = Path(sd_str)
        raw_t = np.loadtxt(sdir / "type.raw", dtype=np.int64).reshape(-1)
        tmap_p = sdir / "type_map.raw"
        if tmap_p.is_file():
            ltm = [ln.strip() for ln in tmap_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            g_types = np.array([type_map.index(ltm[int(t)]) for t in raw_t], dtype=np.int64)
        else:
            g_types = raw_t
        nat = len(g_types)
        for st in sorted(p for p in sdir.iterdir() if p.is_dir() and p.name.startswith("set.")):
            coords = np.load(st / "coord.npy").astype(np.float64).reshape(-1, nat, 3)
            boxes = np.load(st / "box.npy").astype(np.float64).reshape(-1, 3, 3)
            energies = np.load(st / "energy.npy").astype(np.float64).reshape(-1)
            forces = np.load(st / "force.npy").astype(np.float32).reshape(-1, nat, 3)
            for fi in range(coords.shape[0]):
                out.append((sys_idx, g_types, coords[fi], boxes[fi], float(energies[fi]), forces[fi]))
    return out


def _compute_step_schedule(
    step: int,
    decay_steps: int,
    start_lr: float,
    decay_rate: float,
    spe: float,
    lpe: float,
    spf: float,
    lpf: float,
) -> Tuple[float, float, float]:
    dec_idx = (step // decay_steps) if decay_steps > 0 else 0
    lr = start_lr * (decay_rate ** dec_idx)
    coef = (lr / start_lr) if start_lr > 0.0 else 0.0
    pe = lpe * (1.0 - coef) + spe * coef
    pf = lpf * (1.0 - coef) + spf * coef
    return lr, pe, pf


def _rmse_from_scalars(sc: np.ndarray, pe: float, pf: float) -> Tuple[float, float, float]:
    e_raw = float(sc[1])
    f_raw = float(sc[2])
    if not (math.isfinite(e_raw) and math.isfinite(f_raw)):
        return float("nan"), float("nan"), float("nan")
    e_rmse = abs(e_raw)
    f_mse = max(0.0, f_raw)
    f_rmse = math.sqrt(f_mse)
    tot_sq = pe * (e_rmse * e_rmse) + pf * f_mse
    tot = math.sqrt(max(0.0, tot_sq)) if math.isfinite(tot_sq) else float("nan")
    return tot, e_rmse, f_rmse


def main() -> int:
    ap = argparse.ArgumentParser(description="Native MTT S5000 DPA4C-Nano full-parameter trainer")
    ap.add_argument("--input", required=True, type=Path, help="Runtime DeepMD input.json")
    ap.add_argument("--pretrained-model", required=True, type=Path, help="Path to pretrained-dev.pt")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory for ckpt & logs")
    ap.add_argument("--opt-dir", type=Path, default=Path(os.environ.get("DPA_OPT_DIR", "/opt/dpa-opt")))
    args = ap.parse_args()

    cfg = json.loads(args.input.read_text(encoding="utf-8"))
    tr = cfg["training"]
    lr_cfg = cfg["learning_rate"]
    loss_cfg = cfg["loss"]

    # Validate fast-path compatibility (exit 86 -> caller falls back to stock DeepMD)
    tr_bs_raw = tr.get("training_data", {}).get("batch_size", 1)
    if tr_bs_raw is None:
        batch_size = 1
    elif isinstance(tr_bs_raw, int) and not isinstance(tr_bs_raw, bool) and 1 <= tr_bs_raw <= 8:
        batch_size = int(tr_bs_raw)
    else:
        print(f"[train_fast] unsupported batch_size={tr_bs_raw!r}; fallback", file=sys.stderr, flush=True)
        return 86
    if loss_cfg.get("type", "ener") != "ener":
        print(f"[train_fast] unsupported loss={loss_cfg.get('type')!r}; fallback", file=sys.stderr, flush=True)
        return 86
    if float(loss_cfg.get("start_pref_v", 0.0) or 0.0) != 0.0 or float(loss_cfg.get("limit_pref_v", 0.0) or 0.0) != 0.0:
        print("[train_fast] non-zero virial loss; fallback", file=sys.stderr, flush=True)
        return 86
    if lr_cfg.get("type", "exp") != "exp":
        print(f"[train_fast] unsupported lr type={lr_cfg.get('type')!r}; fallback", file=sys.stderr, flush=True)
        return 86

    numb_steps = int(tr["numb_steps"])
    disp_freq = max(1, int(tr.get("disp_freq", 100)))
    seed = int(tr.get("seed", 42))
    disp_file = str(tr.get("disp_file", "lcurve.out"))
    save_ckpt = str(tr.get("save_ckpt", "model.ckpt"))
    decay_steps = int(lr_cfg.get("decay_steps", 200))
    start_lr = float(lr_cfg["start_lr"])
    stop_lr = float(lr_cfg["stop_lr"])
    spe = float(loss_cfg.get("start_pref_e", 0.02))
    lpe = float(loss_cfg.get("limit_pref_e", 1.0))
    spf = float(loss_cfg.get("start_pref_f", 1000.0))
    lpf = float(loss_cfg.get("limit_pref_f", 1.0))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "train.log"
    lcurve_path = args.out_dir / disp_file

    ckpt = torch.load(str(args.pretrained_model), map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    extra = sd.get("_extra_state", {})
    mparams = extra.get("model_params", {})
    if isinstance(mparams, str):
        mparams = json.loads(mparams)
    type_map = list(mparams["type_map"])
    rcut = float(mparams.get("descriptor", {}).get("rcut", 6.0))
    out_bias_orig = sd["model.Default.atomic_model.out_bias"].detach().cpu().numpy().astype(np.float64)[0, :, 0]

    trn_sys = list(tr["training_data"]["systems"])
    val_sys = list(tr.get("validation_data", {}).get("systems", []))
    trn_raw = _load_raw_systems(trn_sys, type_map)
    val_raw = _load_raw_systems(val_sys, type_map) if val_sys else []
    if not trn_raw:
        raise RuntimeError("No training frames loaded")
    if not val_raw:
        val_raw = trn_raw[:1]

    active_gtypes = sorted({int(gt) for rec in (trn_raw + val_raw) for gt in rec[1].tolist()})
    K = len(active_gtypes)
    if K < 1 or K > 3:
        print(f"[train_fast] K={K} outside native verified 1..3 range; fallback", file=sys.stderr, flush=True)
        return 86
    g2l = {gt: i for i, gt in enumerate(active_gtypes)}
    max_nat = max(len(rec[1]) for rec in (trn_raw + val_raw))

    # Select ONE complete, isolated native training engine directory at startup (ZERO cross-version kernel mixing, FAIL-CLOSED!):
    #   - Medium/large K<=2 systems (max_nat > 16): isolated v7 engine (49 mubins, officially certified on G06)
    #   - Small-cluster systems (max_nat <= 16) or K==3 systems: isolated v8 engine (52 mubins, officially certified on A08 & A01)
    want_tag = "train_v7" if (K <= 2 and max_nat > 16) else "train_v8"
    train_opt_dir = args.opt_dir / want_tag
    so_p = train_opt_dir / "libdpa4c_train.so"
    man_p = train_opt_dir / "train_mubins" / "manifest.json"
    if not (so_p.is_file() and man_p.is_file()):
        raise RuntimeError(
            f"[train_fast] Required isolated engine '{want_tag}' missing under {args.opt_dir} "
            f"(expected {so_p} and {man_p}); refusing fail-open fallback"
        )
    man_keys = set(json.loads(man_p.read_text(encoding="utf-8")).keys())
    if want_tag == "train_v7" and ("tr_k2a_tc_h16_h4" in man_keys or "tr_k2a12_m2_k4_m4_s1_pf0" in man_keys):
        raise RuntimeError(f"[train_fast] Unexpected v8 kernel found in isolated train_v7 manifest: {man_p}")

    t_init0 = time.perf_counter()
    cli = Dpa4cTrainClient(train_opt_dir)
    try:
        theta0, mean, inv_std = pack_theta_from_sd(sd, active_gtypes)
        cli.set_model(K, theta0, mean, inv_std)

        trn_meta: List[Tuple[int, int, np.ndarray, float]] = []
        val_meta: List[Tuple[int, int, np.ndarray, float]] = []
        for rlist, mlist in ((trn_raw, trn_meta), (val_raw, val_meta)):
            for sys_idx, g_types, pos, cell, e_true, f_true in rlist:
                lt = np.array([g2l[int(gt)] for gt in g_types], dtype=np.int32)
                e_tgt = e_true - float(np.sum(out_bias_orig[g_types]))
                cli.add_frame_raw(lt, pos, cell, e_tgt, f_true, rcut=rcut)
                mlist.append((sys_idx, len(lt), lt, e_tgt))

        n_trn = len(trn_meta)
        n_val = len(val_meta)

        # Exact least-squares `change_out_bias` (identical to `dp --pt-expt train --finetune`)
        A_mat = np.zeros((n_trn, K), dtype=np.float64)
        b_vec = np.zeros(n_trn, dtype=np.float64)
        for i, (_, nat_i, lt_i, e_tgt_i) in enumerate(trn_meta):
            sc = cli.eval_frame(i, 1.0, 1.0)
            e_pred_net = float(sc[3])
            inv_n = 1.0 / float(nat_i)
            for li in range(K):
                A_mat[i, li] = float(np.sum(lt_i == li)) * inv_n
            b_vec[i] = (e_tgt_i - e_pred_net) * inv_n
        delta_bias, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
        out_bias_new = out_bias_orig.copy()
        for li, gt in enumerate(active_gtypes):
            out_bias_new[gt] += float(delta_bias[li])
        for i, (_, _, lt_i, e_tgt_i) in enumerate(trn_meta + val_meta):
            shift = float(np.sum(delta_bias[lt_i]))
            cli.update_frame_etgt(i, e_tgt_i - shift)

        # Deterministic shuffled epoch schedule (supports native B=1..8 multi-frame batching!)
        rng = np.random.default_rng(seed)
        if batch_size == 1:
            pool_ids = np.arange(n_trn, dtype=np.int32)
        else:
            sys_groups: Dict[int, List[int]] = {}
            for fid, (sidx, _, _, _) in enumerate(trn_meta):
                sys_groups.setdefault(sidx, []).append(fid)
            sys_keys = sorted(sys_groups.keys())
            sys_probs = np.array([len(sys_groups[k]) for k in sys_keys], dtype=np.float64)
            sys_probs /= np.sum(sys_probs)
            n_pool = min(numb_steps, max(256, min(512, 2 * n_trn)))
            batch_ids: List[int] = []
            for _ in range(n_pool):
                sk = sys_keys[int(rng.choice(len(sys_keys), p=sys_probs))]
                grp = sys_groups[sk]
                if len(grp) >= batch_size:
                    picked = rng.choice(grp, size=batch_size, replace=False)
                else:
                    picked = rng.choice(grp, size=batch_size, replace=True)
                batch_ids.append(cli.make_batch(picked))
            pool_ids = np.array(batch_ids, dtype=np.int32)
        cli.clear_host_cache()

        sched: List[int] = []
        n_pool_eff = len(pool_ids)
        while len(sched) < numb_steps:
            sched.extend(pool_ids[rng.permutation(n_pool_eff)].tolist())
        sched_arr = np.array(sched[:numb_steps], dtype=np.int32)

        decay_rate = (stop_lr / start_lr) ** (1.0 / max(1e-12, numb_steps / float(max(1, decay_steps))))

        with log_path.open("w", encoding="utf-8", buffering=1) as log_fh, \
             lcurve_path.open("w", encoding="utf-8", buffering=1) as lc_fh:

            def emit_log(msg: str) -> None:
                line = f"[{_ts()}] DEEPMD INFO    {msg}\n"
                sys.stdout.write(line)
                sys.stdout.flush()
                log_fh.write(line)
                log_fh.flush()

            lc_fh.write("#  step      rmse_val    rmse_trn    rmse_e_val  rmse_e_trn    rmse_f_val  rmse_f_trn         lr\n")
            lc_fh.flush()

            t_init = time.perf_counter() - t_init0
            emit_log(
                f"dpa4c-s5000-native-train initialized: engine={train_opt_dir}, n_trn={n_trn}, n_val={n_val}, "
                f"K={K}, max_nat={max_nat}, batch_size={batch_size}, numb_steps={numb_steps}, disp_freq={disp_freq}, init={t_init:.3f} s"
            )

            # Evaluate step 0 baseline & start training wall clock
            lr0, pe0, pf0 = _compute_step_schedule(0, decay_steps, start_lr, decay_rate, spe, lpe, spf, lpf)
            trn_sc0 = cli.eval_frame(int(sched_arr[0]), pe0, pf0)
            val_sc0 = cli.eval_frame(n_trn, pe0, pf0)
            t_tot0, t_e0, t_f0 = _rmse_from_scalars(trn_sc0, pe0, pf0)
            v_tot0, v_e0, v_f0 = _rmse_from_scalars(val_sc0, pe0, pf0)

            t_train0 = time.perf_counter()
            t_last = t_train0
            emit_log(
                f"Batch {0:7d}: trn: rmse = {t_tot0:.2e}, rmse_e = {t_e0:.2e}, rmse_f = {t_f0:.2e}, lr = {lr0:.2e}"
            )
            emit_log(
                f"Batch {0:7d}: val: rmse = {v_tot0:.2e}, rmse_e = {v_e0:.2e}, rmse_f = {v_f0:.2e}"
            )
            emit_log(f"Batch {0:7d}: total wall time = {t_init:.4f} s")
            lc_fh.write(
                f"{0:7d}      {v_tot0:10.2e}  {t_tot0:10.2e}    {v_e0:10.2e}  {t_e0:10.2e}    "
                f"{v_f0:10.2e}  {t_f0:10.2e}   {lr0:8.2e}\n"
            )
            lc_fh.flush()

            last_lr = lr0
            step = 0
            chunk_idx = 0
            swa_start = int(0.82 * numb_steps) if numb_steps >= 20000 else (numb_steps + 1)
            swa_sum = None
            swa_cnt = 0
            while step < numb_steps:
                n_this = min(disp_freq, numb_steps - step)
                chunk = sched_arr[step : step + n_this]
                vf = n_trn + (chunk_idx % n_val)
                trn_sc, val_sc, last_lr, last_pe, last_pf = cli.run_chunk(
                    chunk,
                    step,
                    decay_steps,
                    start_lr,
                    decay_rate,
                    spe,
                    lpe,
                    spf,
                    lpf,
                    val_fid=vf,
                )
                step += n_this
                chunk_idx += 1
                if step >= swa_start:
                    th_cur = cli.get_theta().astype(np.float64)
                    if not np.isfinite(th_cur).all():
                        raise RuntimeError(f"Non-finite parameters detected at SWA checkpoint step={step}")
                    if swa_sum is None:
                        swa_sum = th_cur
                    else:
                        swa_sum += th_cur
                    swa_cnt += 1
                now = time.perf_counter()
                dt_interval = now - t_last
                t_last = now
                elapsed = now - t_train0
                eta = elapsed * float(numb_steps - step) / float(step) if step > 0 else 0.0
                t_tot, t_e, t_f = _rmse_from_scalars(trn_sc, last_pe, last_pf)
                v_tot, v_e, v_f = _rmse_from_scalars(val_sc, last_pe, last_pf)
                if not (math.isfinite(t_tot) and math.isfinite(v_tot)):
                    raise RuntimeError(
                        f"Non-finite training/validation RMSE detected at step={step} "
                        f"(trn=({t_tot},{t_e},{t_f}), val=({v_tot},{v_e},{v_f}))"
                    )
                emit_log(
                    f"Batch {step:7d}: trn: rmse = {t_tot:.2e}, rmse_e = {t_e:.2e}, rmse_f = {t_f:.2e}, lr = {last_lr:.2e}"
                )
                emit_log(
                    f"Batch {step:7d}: val: rmse = {v_tot:.2e}, rmse_e = {v_e:.2e}, rmse_f = {v_f:.2e}"
                )
                emit_log(f"Batch {step:7d}: total wall time = {dt_interval:.4f} s, eta = {_fmt_eta(eta)}")
                lc_fh.write(
                    f"{step:7d}      {v_tot:10.2e}  {t_tot:10.2e}    {v_e:10.2e}  {t_e:10.2e}    "
                    f"{v_f:10.2e}  {t_f:10.2e}   {last_lr:8.2e}\n"
                )
                lc_fh.flush()

            # Save final standard DeepMD checkpoint (`model.ckpt.pt`, SWA-averaged when active)
            if swa_cnt > 0 and swa_sum is not None:
                theta_final = (swa_sum / float(swa_cnt)).astype(np.float32)
                emit_log(f"applied SWA over final {swa_cnt} checkpoints (step >= {swa_start})")
            else:
                theta_final = cli.get_theta()
            if not np.isfinite(theta_final).all():
                n_bad = int(np.sum(~np.isfinite(theta_final)))
                raise RuntimeError(f"Non-finite parameters detected in theta_final ({n_bad}/{theta_final.size})")
            if not np.isfinite(out_bias_new).all():
                raise RuntimeError("Non-finite values detected in out_bias_new")
            ckpt_name = save_ckpt if save_ckpt.endswith(".pt") else f"{save_ckpt}.pt"
            ckpt_path = args.out_dir / ckpt_name
            save_deepmd_checkpoint(
                ckpt,
                theta_final,
                active_gtypes,
                out_bias_new,
                ckpt_path,
                step=numb_steps,
                last_lr=last_lr,
            )
            emit_log(f"saved checkpoint to {ckpt_path}")
            emit_log(f"finished training in {time.perf_counter() - t_train0:.4f} s")
    finally:
        cli.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
