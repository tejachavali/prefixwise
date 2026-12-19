#!/usr/bin/env bash
# AgentX through Prefixwise on ONE 80 GB GPU on RunPod: the Colab pipeline check (agentx_colab.ipynb) as a script.
# Pod: 1x H100 or A100 80GB, RunPod's PyTorch template (a CUDA "devel" image: FlashInfer needs nvcc to compile),
# container disk 50 GB, volume 150 GB at /workspace (venvs + model + caches). In the pod's web terminal:
#   curl -sLO https://raw.githubusercontent.com/tejachavali/prefixwise/claude/agentx-dryrun/experiments/agentx_dryrun/runpod_single_gpu.sh
#   nohup bash runpod_single_gpu.sh >/dev/null 2>&1 &      # keeps running if the browser closes
#   tail -f /workspace/agentx-single/run.log
# Result: /workspace/agentx-single-results.tar.gz (download it from Jupyter's file browser).
# The pod removes itself KEEP_MINUTES after the run ends (default 60, time to download), and in any case after
# MAX_HOURS (default 3), so a hang cannot run up the bill. No keys needed: the model and dataset are public.
set -uo pipefail
MODEL="Qwen/Qwen3-4B-Instruct-2507"   # full attention, native context 262,144 (so --full-attention is right)
CONC="${CONC:-2}"; ENTRIES="${ENTRIES:-8}"
# Eviction pressure (check 2): cap SGLang's KV pool, e.g. MAX_TOTAL_TOKENS=200000 CONC=4 ENTRIES=12.
POOL_ARGS=(); [ -n "${MAX_TOTAL_TOKENS:-}" ] && POOL_ARGS=(--max-total-tokens "$MAX_TOTAL_TOKENS")
PW_REF="${PW_REF:-claude/agentx-dryrun}"         # clone: the AgentX analysis script lives here
# Prefixwise itself: this clone by default; PW_INSTALL installs another build instead (e.g. a fix branch, pinned):
#   PW_INSTALL="prefixwise[engines] @ git+https://github.com/tejachavali/prefixwise@<commit>"
MAX_HOURS="${MAX_HOURS:-3}"; KEEP_MINUTES="${KEEP_MINUTES:-60}"
W="${W:-/workspace}"; OUT="$W/agentx-single"
PW_SPEC=(-e "$W/prefixwise[engines]"); [ -n "${PW_INSTALL:-}" ] && PW_SPEC=("$PW_INSTALL")
export HF_HOME="$W/hf"
mkdir -p "$OUT"; exec > >(tee -a "$OUT/run.log") 2>&1

remove_pod() {
  echo "removing pod at $(date -u +%FT%TZ)"
  pkill -f "[p]refixwise serve"; pkill -f "[s]glang.launch_server"
  if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then runpodctl remove pod "$RUNPOD_POD_ID"
  else echo "runpodctl or RUNPOD_POD_ID missing: TERMINATE THE POD BY HAND"; fi
}
( sleep $((MAX_HOURS*3600)); echo "MAX_HOURS reached"; remove_pod ) &
step() { echo; echo "== $* ($(date -u +%T) UTC)"; }
finish() {
  pkill -f "[p]refixwise serve"; sleep 5   # flush the ledger before packing it
  tar czf "$W/agentx-single-results.tar.gz" -C "$W" agentx-single
  echo "RESULTS: $W/agentx-single-results.tar.gz. Pod removes itself in $KEEP_MINUTES minutes."
  sleep $((KEEP_MINUTES*60)); remove_pod; exit "${1:-0}"
}
fail() { echo "STOPPED: $*"; df -h "$W" | tail -1; du -sh "$W"/* 2>/dev/null; finish 1; }

step environment
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
[ "${MEM:-0}" -ge 70000 ] 2>/dev/null || fail "need an 80 GB GPU (got '${MEM:-none}' MiB)"
command -v nvcc >/dev/null || fail "no nvcc: use RunPod's PyTorch template (CUDA devel image)"
# Venvs (torch, FlashInfer), the model and caches all go on $W: a 50 GB volume ran out mid-download.
FREE_GB=$(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9); df -h "$W" | tail -1
[ "${FREE_GB:-0}" -ge "${MIN_FREE_GB:-80}" ] || fail "only ${FREE_GB:-?} GB free on $W: make the volume 150 GB (MIN_FREE_GB=0 skips this)"
CONTEXT=262144

step "install: SGLang 0.5.23 + Prefixwise in a Python 3.12 venv, AgentX in its own (the Colab-proven stack)"
pip install -q uv || fail "uv install"
rm -rf "$W/prefixwise"; git clone -q --depth 1 -b "$PW_REF" https://github.com/tejachavali/prefixwise "$W/prefixwise" || fail "clone"
uv venv -q -p 3.12 "$W/sg312" && uv pip install -q --python "$W/sg312/bin/python" --prerelease=allow \
  --only-binary outlines_core "sglang==0.5.23" "${PW_SPEC[@]}" ninja || fail "SGLang/Prefixwise install"
uv venv -q -p 3.12 "$W/ax" && uv pip install -q --python "$W/ax/bin/python" "agentx-harness==1.0.14" || fail "AgentX install"
"$W/sg312/bin/python" -c "import sglang; print('sglang', sglang.__version__)"; "$W/sg312/bin/prefixwise" --version
echo "Prefixwise from: ${PW_INSTALL:-$PW_REF clone}"
uv pip show --python "$W/ax/bin/python" agentx-harness | head -2

step "start SGLang (cache report + KV events; the first start compiles FlashInfer kernels)"
PATH="$W/sg312/bin:$PATH" nohup "$W/sg312/bin/python" -m sglang.launch_server --model-path "$MODEL" --port 30000 \
  --context-length "$CONTEXT" --mem-fraction-static 0.85 --enable-metrics --enable-cache-report \
  --kv-events-config '{"publisher": "zmq", "endpoint": "tcp://*:5557"}' "${POOL_ARGS[@]}" > "$OUT/sglang.log" 2>&1 &
SG=$!
for _ in $(seq 240); do
  kill -0 "$SG" 2>/dev/null || fail "SGLang exited (see sglang.log)"
  curl -sf -o /dev/null http://127.0.0.1:30000/health && break; sleep 5
done
curl -sf -o /dev/null http://127.0.0.1:30000/health || fail "SGLang not healthy after 20 minutes"
POOL=$(grep -oP 'max_total_num_tokens=\K[0-9]+' "$OUT/sglang.log" | tail -1)
[ -n "$POOL" ] || fail "no max_total_num_tokens in sglang.log"
MAXCTX=$(( (POOL < CONTEXT ? POOL : CONTEXT) - 8192 ))   # traces whose peak fits the model and the cache
echo "KV cache tokens: $POOL -> AgentX --max-context-length $MAXCTX"

step "start Prefixwise"
nohup "$W/sg312/bin/prefixwise" serve --port 8200 --upstream http://127.0.0.1:30000 --engine sglang --kv-events auto \
  --full-attention --ledger "$OUT/agentx.db" > "$OUT/prefixwise.log" 2>&1 &
for _ in $(seq 24); do curl -sf -o /dev/null http://127.0.0.1:8200/metrics && break; sleep 5; done
sleep 3; head -9 "$OUT/prefixwise.log"
grep -q "KV events: tcp://" "$OUT/prefixwise.log" && echo "CHECK 1 PASS: KV events subscribed" \
  || fail "CHECK 1 FAIL: KV events not subscribed"

step "AgentX through Prefixwise (about an hour)"
AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true AIPERF_HTTP_TCP_USER_TIMEOUT=900000 "$W/ax/bin/agentx" profile \
  --url http://127.0.0.1:8200 --server-metrics http://127.0.0.1:30000/metrics \
  --endpoint /v1/chat/completions --model "$MODEL" --tokenizer "$MODEL" \
  --concurrency "$CONC" --num-dataset-entries "$ENTRIES" --max-context-length "$MAXCTX" \
  --public-dataset semianalysis_cc_traces_weka_062126 --output-artifact-dir "$OUT/agentx-out" > "$OUT/agentx.log" 2>&1
echo "agentx exit code $?"; tail -30 "$OUT/agentx.log"
grep -h "weka trace selection" "$OUT/agentx-out/logs/aiperf.log"

step "checks 2-4"
pkill -f "[p]refixwise serve"; sleep 5   # flush the ledger before reading it
echo "CHECK 4 - sglang: lines in AgentX's metrics export: $(grep -o '"sglang:' "$OUT/agentx-out/server_metrics_export.json" 2>/dev/null | wc -l)"
"$W/sg312/bin/prefixwise" report --ledger "$OUT/agentx.db" > "$OUT/report.txt" 2>&1; head -60 "$OUT/report.txt"
"$W/sg312/bin/python" "$W/prefixwise/experiments/agentx_dryrun/analyze.py" "$OUT/agentx.db" "$OUT/agentx-out" \
  > "$OUT/analyze.txt" 2>&1; head -80 "$OUT/analyze.txt"
echo "CHECK 2: evicted verdicts marked confirmed in report/analyze. CHECK 3: one session per AgentX agent, no 'default'."
"$W/sg312/bin/python" - "$OUT/agentx.db" <<'EOF'
import collections, sqlite3, sys
rows = sqlite3.connect(sys.argv[1]).execute("select cause, evidence from entries where cause='evicted'").fetchall()
print("CHECK 2 - evicted verdicts:", len(rows))
print("  evidence:", collections.Counter((e or "")[:70] for _, e in rows).most_common(5))
EOF
grep -ciE "evict" "$OUT/sglang.log" | sed 's/^/SGLang log lines mentioning evict: /'
finish 0
