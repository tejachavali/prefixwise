#!/usr/bin/env bash
# Stage 1: reproduce the BIO-4 numbers of the UW-Madison DB blog post
# (2026-12-14, "specialized inference speedups") on ONE H100 SXM, without
# Prefixwise. Runs stock vLLM, Quail, and 8-questions-per-prompt packing.
#
# Pod: 1x H100 SXM 80GB, image nvidia/cuda:13.0.1-devel-ubuntu24.04 (the base
# of Quail's own GPU image), >= 80 GB disk. Run as root from a checkout of
# this branch:   bash experiments/quailb/run_gpu.sh
# Output: $WORK/quailb_stage1_results.tgz  (aggregate numbers, shareable)
#         $WORK/quailb_stage1_raw_PRIVATE.tgz (contains QUAIL-B text: never publish)
set -uo pipefail

QUAIL_COMMIT=1a9964cf3068a6269987a814ba025e4921940791   # last Quail commit on 2026-12-14; pins vllm==0.29.0
MODEL_REV=96b30dc13593a244a5e59e84687309f53c375cfa       # Qwen/Qwen3-4B-FP8, as Quail's model spec pins
UV_VERSION=0.12.13                                       # Quail's GPU image
WORK=${WORK:-/workspace/qb}
HERE=$(cd "$(dirname "$0")" && pwd)
RES=$WORK/results
mkdir -p "$RES"
exec > >(tee -a "$RES/run_gpu.log") 2>&1
step() { echo; echo "=== $(date -u +%FT%TZ) $*"; }

step "0. GPU check"
nvidia-smi
NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$NAME" in *H100*HBM3*|*H100*SXM*) ;; *) echo "STOP: need an H100 SXM, got '$NAME'"; exit 1;; esac
[ "$(nvidia-smi -L | wc -l)" -ge 1 ] || exit 1

step "1. install (pinned)"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git curl build-essential pkg-config >/dev/null
command -v uv >/dev/null || curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | sh
export PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH
command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
[ -d "$WORK/quail" ] || git clone -q https://github.com/fsdatalab/quail "$WORK/quail"
cd "$WORK/quail" && git checkout -q "$QUAIL_COMMIT" || exit 1
# Quail's documented install: locked deps (vllm 0.29.0) + its Rust planner
tools/build.sh --group dev || { echo "STOP: Quail install failed"; exit 1; }
# Quail's GPU image installs this so vLLM's processes load its tokenizer and step trace
uv pip install -q --python .venv/bin/python quail/deploy/vllm_plugin
PY=$WORK/quail/.venv/bin/python
export PYTHONPATH=$WORK/quail
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       VLLM_LOGGING_LEVEL=WARNING HF_HUB_ENABLE_HF_TRANSFER=1
$PY -c "import torch, vllm, quail; assert torch.cuda.is_available(); print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)" \
  | tee "$RES/versions.txt" || { echo "STOP: torch/vLLM cannot see the GPU"; exit 1; }
git rev-parse HEAD >> "$RES/versions.txt"; uv pip freeze --python "$PY" > "$RES/pip_freeze.txt"

step "2. model weights (not timed)"
$PY -c "from quail.specs.files import resolve_model_path as r; print(r('Qwen/Qwen3-4B-FP8', '$MODEL_REV'))"

# run NAME CMD...: one run with nvidia-smi logging; a failed run does not stop the others
run() {
  local name=$1; shift; local dir=$RES/$name; mkdir -p "$dir"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used --format=csv -lms 1000 > "$dir/smi.csv" &
  local smi=$!
  timeout 45m "$@" > "$dir/log.txt" 2>&1; local rc=$?
  kill $smi; tail -5 "$dir/log.txt"; echo "[$name] exit $rc"
  [ -f "$dir/window.json" ] && cat "$dir/window.json"
}
QB=($PY "$HERE/run_quailb.py" --sf 0.1 --only BIO-4 --model qwen3-4b-fp8 --device h100-sxm)

step "3. stock vLLM (timed; records requests for the replays)"
run stock_vllm env QB_OUT="$RES/stock_vllm" QB_RECORD=1 "${QB[@]}" --backend stock_vllm --output-dir "$RES/stock_vllm/quailb"

step "4. Quail"
run quail env QB_OUT="$RES/quail" "${QB[@]}" --backend quail --output-dir "$RES/quail/quailb"

step "5. paired replay of stock vLLM's requests, unpacked (control)"
run replay_pack1 $PY "$HERE/pack_replay.py" --requests "$RES/stock_vllm/requests.pkl" --pack 1 --out "$RES/replay_pack1"

step "6. paired replay, 8 join questions per prompt"
run replay_pack8 $PY "$HERE/pack_replay.py" --requests "$RES/stock_vllm/requests.pkl" --pack 8 --out "$RES/replay_pack8"

step "7. stock vLLM again with KV events + scheduler step trace (ground truth for stage 2; not the timed number)"
mkdir -p "$RES/stock_vllm_kv"
$PY "$HERE/kv_sub.py" tcp://127.0.0.1:5557 "$RES/stock_vllm_kv/kv_events.bin" > "$RES/stock_vllm_kv/kv_sub.json" &
SUB=$!
run stock_vllm_kv env QB_OUT="$RES/stock_vllm_kv" QB_KV_EVENTS='tcp://*:5557' \
  QUAIL_VLLM_STEP_TRACE="$RES/stock_vllm_kv/steps.jsonl" "${QB[@]}" --backend stock_vllm --output-dir "$RES/stock_vllm_kv/quailb"
sleep 5; kill -TERM $SUB; wait $SUB; cat "$RES/stock_vllm_kv/kv_sub.json"

step "8. summary and pass/fail"
$PY "$HERE/gpu_summary.py" "$RES"
cd "$WORK"
# requests.pkl, KV events (token ids) and quail-b outputs hold benchmark text: private tarball only
tar czf quailb_stage1_raw_PRIVATE.tgz results
tar czf quailb_stage1_results.tgz --exclude='*.pkl' --exclude='kv_events.bin' --exclude='quailb' \
  --exclude='log.txt' --exclude='run_gpu.log' --exclude='steps.jsonl' results
ls -lh "$WORK"/*.tgz
step "done"
