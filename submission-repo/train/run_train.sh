#!/usr/bin/env bash
# dpa-submission/v1 standard training entrypoint (ga-20261211-r3)
# Invocation:
#   bash train/run_train.sh --task <A01|A08|G06> --recipe <RECIPE_JSON> --data <DATA_DIR> --output <OUT_DIR>
# Optional: --pretrained-model <MODEL_PT> (defaults to $DPA_PRETRAINED_MODEL or <DATA_DIR>/pretrained-dev.pt)
set -euo pipefail
export PYTHONUNBUFFERED=1

TASK=""
RECIPE=""
DATA_DIR=""
OUT_DIR=""
PRETRAINED_MODEL="${DPA_PRETRAINED_MODEL:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --task) TASK="$2"; shift 2 ;;
    --recipe) RECIPE="$2"; shift 2 ;;
    --data) DATA_DIR="$2"; shift 2 ;;
    --output) OUT_DIR="$2"; shift 2 ;;
    --pretrained-model) PRETRAINED_MODEL="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$TASK" || -z "$RECIPE" || -z "$DATA_DIR" || -z "$OUT_DIR" ]]; then
  echo "Usage: run_train.sh --task <A01|A08|G06> --recipe <RECIPE_JSON> --data <DATA_DIR> --output <OUT_DIR>" >&2
  exit 2
fi

if [[ -z "$PRETRAINED_MODEL" ]]; then
  for cand in "$DATA_DIR/pretrained-dev.pt" "$DATA_DIR/models/pretrained-dev.pt" "$(dirname "$DATA_DIR")/pretrained-dev.pt" "/dev/shm/dpa-data/models/pretrained-dev.pt"; do
    if [[ -f "$cand" ]]; then
      PRETRAINED_MODEL="$cand"
      break
    fi
  done
fi

if [[ -z "$PRETRAINED_MODEL" || ! -f "$PRETRAINED_MODEL" ]]; then
  echo "ERROR: pretrained model not found (set DPA_PRETRAINED_MODEL or place pretrained-dev.pt in --data)" >&2
  exit 2
fi

# Strip platform-injected unrelated runtime vars rejected by musa_dp.py
for v in $(env | awk -F= '/^(SGLANG_|VLLM_|DEEP_EP_)/{print $1}'); do
  unset "$v" || true
done

# Default conservative S5000 MUSA settings (contestants may customize precision flags for training
# provided final trained models pass hidden test-A/B accuracy gates)
export TORCH_ALLOW_TF32_MUBLAS_OVERRIDE="${TORCH_ALLOW_TF32_MUBLAS_OVERRIDE:-0}"
export TORCH_USE_MUSA_DOUBLE_CAST="${TORCH_USE_MUSA_DOUBLE_CAST:-0}"
export MUBLAS_WORKSPACE_CONFIG="${MUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export DP_BACKEND=pt-expt
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-6}"

mkdir -p "$OUT_DIR"

# Canonicalize all path arguments to absolute paths BEFORE `cd "$OUT_DIR"`
_abspath() {
  python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).resolve())' "$1"
}
OUT_DIR="$(_abspath "$OUT_DIR")"
RECIPE="$(_abspath "$RECIPE")"
DATA_DIR="$(_abspath "$DATA_DIR")"
PRETRAINED_MODEL="$(_abspath "$PRETRAINED_MODEL")"

# Materialize runtime DeepMD input.json:
#  1) Strip non-DeepMD top-level metadata keys (schema_version, task, notes)
#  2) Extract full 118-element dpa4c model_params from pretrained-dev.pt
#  3) Bind training_data.systems and validation_data.systems from DATA_DIR
RUNTIME_INPUT="$OUT_DIR/input.json"
python3 - "$RECIPE" "$PRETRAINED_MODEL" "$DATA_DIR" "$RUNTIME_INPUT" <<'PY'
import json, sys
from pathlib import Path
import torch

recipe_p, pt_p, data_p, out_p = (
    Path(sys.argv[1]).resolve(),
    Path(sys.argv[2]).resolve(),
    Path(sys.argv[3]).resolve(),
    Path(sys.argv[4]).resolve(),
)
cfg = json.loads(recipe_p.read_text(encoding="utf-8"))
for meta_k in ("schema_version", "task", "notes", "description"):
    cfg.pop(meta_k, None)

ckpt = torch.load(str(pt_p), map_location="cpu", weights_only=False)
extra = ckpt.get("model", {}).get("_extra_state", {}) if isinstance(ckpt, dict) else {}
if not extra and isinstance(ckpt, dict):
    extra = ckpt.get("_extra_state", {})
model_params = extra.get("model_params")
if isinstance(model_params, str):
    model_params = json.loads(model_params)
if not model_params:
    raise RuntimeError(f"Could not extract model_params from {pt_p}")
cfg["model"] = model_params

# Locate DeepMD systems under data_p/{train,validation} or data_p/data/{train,validation}
def find_systems(sub: str):
    for base in (data_p / sub, data_p / "data" / sub):
        if base.is_dir():
            sys_dirs = sorted(str(p.resolve()) for p in base.iterdir() if p.is_dir() and (p / "type.raw").is_file())
            if sys_dirs:
                return sys_dirs
    raise RuntimeError(f"No DeepMD system directories found for {sub} under {data_p}")

cfg.setdefault("training", {})
cfg["training"].setdefault("training_data", {})["systems"] = find_systems("train")
cfg["training"].setdefault("validation_data", {})["systems"] = find_systems("validation")
Path(out_p).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
PY

cd "$OUT_DIR"
# Ensure MUSA training runtime paths are always visible with /opt/dpa-training/bin FIRST,
# even if a contestant runs `pip install -e /opt/deepmd-kit` or overrides ENV PYTHONPATH.
# IMPORTANT: Do NOT prepend /opt/dpa-fast/zero-router before /opt/dpa-training/bin; otherwise
# `import musa_runtime` bypasses /opt/dpa-fast/fast_bootstrap.py and compile2_hook, causing
# `dp --pt-expt freeze` (torch.export) to crash on ordered_indexadd_runtime.py.
# Always invoke deepmd.main via Python + explicit os._exit(0) after flushing logs so editable-installed
# deepmd-kit cannot hit torch_musa atexit segfaults (exit 139) and skip freeze.
export PYTHONPATH="/opt/dpa-training/bin:/opt/dpa-training/norm_fma:/opt/dpa-training/fp64_binary:/opt/dpa-training/indexadd:/opt/dpa-training/ordered_mm:/opt/dpa-training/deps:/opt/dpa/runtime:/opt/dpa/extensions:/opt/dpa/bin:/opt/app-runtime:/opt/deepmd-kit:${PYTHONPATH:-}"

OPT_DIR="${DPA_OPT_DIR:-/opt/dpa-opt}"
FAST_RC=86
if [[ -f "${OPT_DIR}/libdpa4c_train.so" && -f "${OPT_DIR}/train_fast.py" ]]; then
  set +e
  python3 -u "${OPT_DIR}/train_fast.py" \
    --input "$RUNTIME_INPUT" \
    --pretrained-model "$PRETRAINED_MODEL" \
    --out-dir "$OUT_DIR" \
    --opt-dir "$OPT_DIR"
  FAST_RC=$?
  set -e
  if [[ "$FAST_RC" -ne 0 && "$FAST_RC" -ne 86 ]]; then
    exit "$FAST_RC"
  fi
fi

if [[ "$FAST_RC" -eq 86 ]]; then
python3 -u - "$RUNTIME_INPUT" "$PRETRAINED_MODEL" <<'DPPY' 2>&1 | tee "$OUT_DIR/train.log"
import os, sys, torch, torch_musa
try:
    from musa_runtime import install, install_training_policy
    install(require_device=True)
    try:
        from native_seed import seed_from_input
        seed_from_input(sys.argv[1])
    except Exception as e:
        print(f"[run_train] native_seed note: {e}", file=sys.stderr, flush=True)
    install_training_policy()
except Exception as e:
    print(f"[run_train] musa_runtime note: {e}", file=sys.stderr, flush=True)
from deepmd.main import main
sys.argv = ["dp", "--pt-expt", "train", sys.argv[1], "--finetune", sys.argv[2], "--skip-neighbor-stat"]
main(sys.argv[1:])
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
DPPY
fi

# Export frozen model (dp --pt-expt freeze -o frozen.pth writes frozen.pt2).
# Fail-closed: do NOT swallow freeze errors with `|| true`.
CKPT_FILE=""
if [[ -f "$OUT_DIR/model.ckpt.pt" ]]; then
  CKPT_FILE="$OUT_DIR/model.ckpt.pt"
else
  CKPT_FILE="$(ls -t "$OUT_DIR"/model.ckpt*.pt 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "$CKPT_FILE" ]]; then
  echo "ERROR: training finished without producing model.ckpt*.pt in $OUT_DIR" >&2
  exit 1
fi

python3 -u - "$CKPT_FILE" "$OUT_DIR/frozen.pth" <<'FZPY'
import os, sys, torch, torch_musa
try:
    from musa_runtime import install
    install(require_device=True)
except Exception:
    pass
from deepmd.main import main
sys.argv = ["dp", "--pt-expt", "freeze", "-c", sys.argv[1], "-o", sys.argv[2]]
main(sys.argv[1:])
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
FZPY
if [[ ! -f "$OUT_DIR/frozen.pt2" ]]; then
  echo "ERROR: freeze completed without producing frozen.pt2 (required by dpa-submission/v1)" >&2
  exit 1
fi
