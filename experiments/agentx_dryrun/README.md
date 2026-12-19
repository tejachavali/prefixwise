# AgentX through Prefixwise: CPU dry run and GPU recipe

[AgentX](https://inferencex.semianalysis.com/infx/agentx) (`agentx-harness`, built on NVIDIA's AIPerf) replays
393 anonymised Claude Code sessions (`semianalysisai/cc-traces-weka-062126` on Hugging Face, Apache-2.0)
against an OpenAI-compatible server. Prompts are synthetic tokens rebuilt from chained hashes of 64-token
blocks, so request lengths, prefix reuse, subagent fan-out and timing are real and the text is not.

This directory checks, on CPU, everything a GPU run needs: AgentX -> `prefixwise serve` -> a stand-in engine.

| file | what |
|---|---|
| `standin.py` | `benchmarks/upstream.py` with an engine-like prefix cache: one LRU of chained-hash 64-token blocks across sessions (`STANDIN_CACHE_BLOCKS`), so `cached_tokens` means "leading blocks still held". Optional request log and body dump |
| `replay.py` | proxy overhead at AgentX sizes: replays dumped AgentX conversations direct and through the proxy, binned by prompt size |
| `analyze.py` | sessions, linking and causes from the ledger, joined with AgentX's `profile_export.jsonl` |
| `evidence.py` | the run record's derived numbers (first-request outliers, tails, ledger `overhead_ms` by size, peak RSS) |
| `runs/` | run records |

Tests: `python -m pytest tests/test_agentx_dryrun.py`.

## What AgentX sends, and the one switch Prefixwise needs

AgentX 1.0.14 (`--scenario agentx`, the default) sends `X-Request-ID` and `X-Correlation-ID` per request, one
correlation id per agent (each subagent has its own), and no body ids. Prefixwise does not read
`X-Correlation-ID`, so without a switch every request lands in one session, `default`.
AIPerf's own transport switch adds `X-Session-ID` with the correlation id, which Prefixwise reads (and forwards
unchanged, for routers):

```bash
export AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true
```

(`--session-header X-Prefixwise-Session-Id` also works but renames the correlation header instead of adding one.)

## CPU dry run (what `runs/` did)

```bash
python -m venv .venv-agx && .venv-agx/bin/pip install 'agentx-harness==1.0.14'
STANDIN_CACHE_BLOCKS=1000000 STANDIN_DUMP=dump python experiments/agentx_dryrun/standin.py 8100 &   # mkdir dump first
prefixwise serve --port 8200 --upstream http://127.0.0.1:8100 --engine sglang --ledger agentx.db &
AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true .venv-agx/bin/agentx profile \
  --url http://localhost:8200 --endpoint /v1/chat/completions --model qwen-standin \
  --tokenizer Qwen/Qwen2.5-0.5B-Instruct --concurrency 16 \
  --public-dataset semianalysis_cc_traces_weka_062126 --num-dataset-entries 32 \
  --output-artifact-dir ./agentx-out --ui none --benchmark-duration 900
python experiments/agentx_dryrun/analyze.py agentx.db ./agentx-out
# overhead: restart a fresh stand-in (same cache size, no dump) and a fresh proxy, then
python experiments/agentx_dryrun/replay.py dump --direct 8100 --proxy 8200 --concurrency 1 --bytes-per-token 3.76
python experiments/agentx_dryrun/replay.py dump --direct 8100 --proxy 8200 --concurrency 16 --bytes-per-token 3.76
```

`--num-dataset-entries 32`: all 393 traces were killed for memory on a 16 GB machine while AgentX built the
prompts. The scenario forces a benchmark of at least 900 s and replays the traces' own delays.

## GPU recipe

On the GPU host (SGLang >= 0.5.20 for session-stamped KV events; Prefixwise with the `engines` extra):

```bash
pip install 'prefixwise[engines]' 'agentx-harness==1.0.14'
python -m sglang.launch_server --model-path $MODEL --port 30000 --enable-cache-report \
  --kv-events-config '{"publisher": "zmq", "endpoint": "tcp://*:5557"}'
prefixwise serve --port 8200 --upstream http://127.0.0.1:30000 --engine sglang --kv-events auto \
  --full-attention --ledger agentx.db       # --full-attention only for a model with no sliding-window/Mamba layers
AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true agentx profile \
  --url http://localhost:8200 --endpoint /v1/chat/completions --model $MODEL --tokenizer $MODEL \
  --concurrency 16 --public-dataset semianalysis_cc_traces_weka_062126 --output-artifact-dir ./agentx-out
python experiments/agentx_dryrun/analyze.py agentx.db ./agentx-out
```

Check before trusting the run:
- Prefixwise's startup banner says `engine: sglang` and that KV events are subscribed (not "inferred").
- `--enable-cache-report` is on, or every turn reads as a miss.
- `analyze.py` reports one session per AgentX agent (`main` and `subagent` counts match AgentX's export);
  a single `default` session means the `X-Session-ID` switch is missing.
- No `--enable-session-radix-cache` (Prefixwise then keeps evictions inferred).
- For the overhead comparison, run the same command once with `--url http://localhost:30000`.

What the dry run could not check: the stand-in is not SGLang, so `/server_info` detection, the body
`session_id` Prefixwise adds for SGLang, and KV-event confirmation of evictions were not exercised.
