# AgentX dry run through Prefixwise, CPU only: 2026-12-19

Run by Claude in a cloud container: 4 CPUs, 16 GB RAM, Linux 6.18 x86_64, Python 3.13.18. Prefixwise 0.19.0
at 69b303a (`src/` unchanged). agentx-harness 1.0.14 (AIPerf inside), transformers 5.24.1, tokenizers 0.23.3,
datasets 5.2.0. Tokenizer `Qwen/Qwen2.5-0.5B-Instruct` (small, public). No GPU, no paid API calls. The stand-in
engine is `standin.py` (benchmarks/upstream.py with a shared LRU prefix cache of 64-token blocks, 4 bytes per
token). Labels: **ran** = measured here; **read** = from code or docs; **unverified** = not checked.

## Reductions

- **32 of 393 traces** (`--num-dataset-entries 32`; P1 used 16). With all 393, the kernel killed AgentX's
  dataset process for memory while it built the prompts (16 GB machine) (ran).
- The full dataset, not `_256k`. The scenario forces `--benchmark-duration` >= 900 s and the traces' own delays,
  so each run is ~15 min of profiling after a warmup.
- AgentX starts each trajectory at a random 25-75% point (`agentx` scenario default) and warms up 10 requests per
  lane; warmup requests pass through the proxy too and are in the ledgers.

## Commands (ran)

```bash
python -m venv $V && $V/bin/pip install 'agentx-harness==1.0.14'
# P0: AgentX straight at the stand-in, request headers logged
STANDIN_LOG=direct-headers.jsonl python experiments/agentx_dryrun/standin.py 8100 &
$V/bin/agentx profile --url http://localhost:8100 --endpoint /v1/chat/completions --model qwen-standin \
  --tokenizer Qwen/Qwen2.5-0.5B-Instruct --concurrency 16 --public-dataset semianalysis_cc_traces_weka_062126 \
  --num-dataset-entries 16 --output-artifact-dir agx-direct-probe --ui none --benchmark-duration 900   # stopped after 235 requests
# P1: through the proxy, AgentX as shipped (stopped after 270 requests; same stand-in as P0)
prefixwise serve --port 8200 --upstream http://127.0.0.1:8100 --engine sglang --ledger probe.db &
$V/bin/agentx profile --url http://localhost:8200 --endpoint /v1/chat/completions --model qwen-standin \
  --tokenizer Qwen/Qwen2.5-0.5B-Instruct --concurrency 16 --public-dataset semianalysis_cc_traces_weka_062126 \
  --num-dataset-entries 16 --output-artifact-dir agx-p1 --ui none --benchmark-duration 900
# P2: + AgentX's X-Session-ID switch; stand-in cache 16,384 blocks (~1M tokens): cache pressure
STANDIN_LOG=p2-forwarded.jsonl python experiments/agentx_dryrun/standin.py 8100 &
prefixwise serve --port 8200 --upstream http://127.0.0.1:8100 --engine sglang --ledger p2.db &
AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true $V/bin/agentx profile --url http://localhost:8200 \
  --endpoint /v1/chat/completions --model qwen-standin --tokenizer Qwen/Qwen2.5-0.5B-Instruct --concurrency 16 \
  --public-dataset semianalysis_cc_traces_weka_062126 --num-dataset-entries 32 --output-artifact-dir agx-p2 \
  --ui none --benchmark-duration 900
# P3: same, stand-in cache 1,000,000 blocks (~64M tokens, never full here), bodies dumped for replay
STANDIN_CACHE_BLOCKS=1000000 STANDIN_DUMP=p3-dump python experiments/agentx_dryrun/standin.py 8100 &
prefixwise serve --port 8200 --upstream http://127.0.0.1:8100 --engine sglang --ledger p3.db &
AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true $V/bin/agentx profile --url http://localhost:8200 \
  --endpoint /v1/chat/completions --model qwen-standin --tokenizer Qwen/Qwen2.5-0.5B-Instruct --concurrency 16 \
  --public-dataset semianalysis_cc_traces_weka_062126 --num-dataset-entries 32 --output-artifact-dir agx-p3 \
  --ui none --benchmark-duration 900
python experiments/agentx_dryrun/analyze.py p3.db agx-p3
# Overhead: fresh stand-in (1M blocks) and proxy for each
python experiments/agentx_dryrun/replay.py p3-dump --direct 8100 --proxy 8200 --concurrency 1  --conversations 100 --bytes-per-token 3.76
python experiments/agentx_dryrun/replay.py p3-dump --direct 8100 --proxy 8200 --concurrency 16 --conversations 100 --bytes-per-token 3.76
# proxy RSS, next to each run: every 5 s (P2, P3), 2 s (replay c=1), 1 s (replay c=16)
while pgrep -f 'prefixwise serve' >/dev/null; do echo $(date +%s) $(ps -o rss= -p $(pgrep -f 'prefixwise serve' | head -1)); sleep 5; done > p3-rss.log
python3 experiments/agentx_dryrun/evidence.py RUNS_DIR   # the derived numbers below; script and output at the end
curl -sSL https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/resolve/main/README.md   # licence
curl -sS https://huggingface.co/api/datasets/semianalysisai/cc-traces-weka-062126                        # gated/private
```

3.76 bytes per token: the last body of 8 dumped conversations (9.7 KB to 2.4 MB) through Qwen2.5's chat template,
3.67-4.02 each (ran; script and output at the end). One manual request sits in P2's ledger (session `reser-test`,
sent by hand to check whether the proxy re-serializes bodies: it does, 77 bytes in, 80 forwarded).

## 1. Session identity

**What AgentX sends (ran, P0, 235 requests):** headers `X-Request-ID` (per request) and `X-Correlation-ID`
(per agent), plus `User-Agent: aiperf/1.0.14`, `Accept`, `Content-Type`. Body keys: `model`, `messages`,
`stream`, `stream_options`, `max_completion_tokens`, `ignore_eos`. No body session/conversation/subagent id,
no `tools`, no system message. Each subagent gets its own correlation id (43 ids over 16 traces); AgentX's
export records `agent_depth` and `root_correlation_id`, but no parent id is sent. The `agentx` scenario turns
off `X-Session-Affinity` ("1.0.x keeps 1.0.9's request headers", read: `inferencex_agentx_mvp.py`).

**As-is, Prefixwise picks up nothing (ran, P1):** it does not read `X-Correlation-ID` (read: `proxy.py`
`_prepare`, and `x-session-affinity` is only in the Dynamo header list). All 270 requests landed in one session,
`default`, so unrelated conversations were compared with each other: 24 later requests read as `first_write`
("a new conversation"), 17 `unknown`, 107 `evicted`.

**Smallest harness-side fix (ran, P2/P3):** `AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true`, an AIPerf
transport setting, adds `X-Session-ID` = the correlation id. Prefixwise reads it (the generic client key) and
forwards it unchanged; it drops `X-Correlation-ID` and replaces `X-Request-ID` with its own (ran: P2's forwarded
headers). `--session-header X-Prefixwise-Session-Id` would also work but renames the correlation header
(read, not run).

## 2. Linking (ran, P3; P2 matches apart from the one manual `reser-test` row)

873 requests, 61 sessions = AgentX's 61 agents (24 main, 37 subagent; every ledger session matched an AgentX
correlation id, none merged). Each session's first request: 50 `first_write`, 11 `none`; the 11 are all subagents
(`agent_depth` 1). Ten read 16.6-27.6K tokens (a prefix shared with their parent or siblings) and one read
607,680 of 607,696 from the stand-in, which Prefixwise says ("first request in this session, yet it read ...
from an entry written before it"). 812 later requests were
compared with the previous turn of their own session; 9 of them were `first_write` "a new conversation in this
session": by hand (3caf9beb/4ac5c1e2, 41794aff), the trace's turn 0 is a ~700-token request and turn 1 starts a
43K/33K-token conversation whose opening message differs (AgentX's own export, printed at the end). That is the
source trace, not a linking error.
Spot checks (output below): main sessions and subagents each read the previous turn's whole prefix back, turn
after turn ("the cache served all of the reusable prefix (59392 of 59467 tokens ...)").

## 3. Verdicts on synthetic traffic

| cause | P3, ample cache | P2, ~1M-token cache | meaningful here? |
|---|---:|---:|---|
| none | 791 (90.6%) | 589 (67.2%) | yes: the stand-in served the previous turn's prefix |
| first_write | 59 (6.8%) | 61 (7.0%, one is `reser-test`) | yes: each replay's first request (AgentX's first-turn cache-bust `[rid:...]` marker makes it cold), plus trace turn-0 jumps |
| evicted (inferred) | 0 | 192 (21.9%) | yes: engine-side; the stand-in's LRU really dropped those blocks (16 lanes of 50-650K tokens against 1M) |
| history_edit | 23 (2.6%) | 35 (4.0%) | **artefact for "why"**: the rebuilt hash blocks of an earlier message changed, because the original session changed something there; the synthetic tokens cannot say what |

Prompt-side causes are structurally limited: bodies carry no `tools` and no system message (tool definitions and
the system prompt are flattened into synthetic text in the first user message), so `tool_*`, `system_edit`,
`volatile_system` and the cache-key causes cannot occur. A `history_edit` here is real as a prefix break (the
stand-in's cached tokens drop to the divergence point; 315,929 tokens recomputed in P3) but says nothing about
what was edited. Cached share: P3 92.8% of prompt tokens; AgentX's own "theoretical prefix cache hit" 96.75%.

## 4. Proxy overhead

Added latency = proxy minus direct for the same body (ran, `replay.py`, all 873 P3 requests, 61 conversations,
streaming, stand-in answers at once). Tokens = body bytes / 3.76.

| size bin (tokens) | n | direct p50 | added p50, c=1 | p90 | p99 | added p50, c=16 | p90 | p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| <44K (p50 27K) | 82 | 2.1 ms | 11.3 ms | 63 | 88 | 691 ms | 1,175 | 1,824 |
| 44-180K (p50 107K; AgentX p50 ~88K) | 660 | 4.6 ms | 17.5 ms | 40 | 177 | 498 ms | 1,052 | 1,735 |
| 180-470K (p50 295K; ~272K) | 76 | 11.3 ms | 37.2 ms | 74 | 508 | 977 ms | 1,913 | 2,606 |
| >=470K (p50 656K; ~675K) | 55 | 22.7 ms | 81.5 ms | 125 | 1,198 | 1,606 ms | 3,087 | 5,056 |

- **Concurrency 1:** at ~107K tokens, p50 17.5 ms, in line with the docs' 11.6-22.7 ms at 120K. The docs say
  nothing past 120K: 37 ms at ~295K and 81 ms at ~656K. The docs' 2K figure was not compared: AgentX sends few
  requests that small (smallest bin p50 27K).
- The bins are wide; their medians (27K, 107K, 295K, 656K) are the sizes to compare with AgentX's
  p50/p90/p99 of ~88K/272K/675K, not the bin edges.
- **The tail is each session's first large request.** The 5 worst were turn 0 or 1 (927-1,237 ms at 508-704K
  tokens). Turn-0 p50 is 64 ms against 18 ms for later turns. In process (`PrefixwiseProxy.handle`, no HTTP),
  one cold 2.6 MB body took 1,244 ms, 86% in `re.Pattern.subn` (masking volatile values, `fingerprint.py:200`, read);
  a 377 KB body took 75 ms cold and 7 ms on the next turns (ran). Later turns reuse the previous turn's fingerprints.
- **Concurrency 16 with no think time saturates the one proxy process.** 873 paired requests in 47.1 s wall (`time`); the added
  hundreds of ms are queueing, a throughput ceiling (~18 req/s at a 110K-token mean on 4 shared CPUs), not
  per-request cost.
- **Under AgentX's real pacing** (P3, 16 lanes, AgentX on the same 4 CPUs), the ledger's own `overhead_ms` was
  p50 16 ms / p99 871 ms at 44-180K, and p50 126 ms / p99 3.4 s at >=470K. This contradicts the docs' "costs
  almost nothing" for AgentX-sized prompts: the median holds, the cold first request and concurrency do not.
- **Peak RSS** of `prefixwise serve` (sampled): 228 MB (P2), 263 MB (P3), 75 MB (replay c=1), 254 MB (replay c=16).

## 5. Licence (read, Hugging Face card of `semianalysisai/cc-traces-weka-062126`, fetched 2026-12-19)

The card's metadata says `license: apache-2.0`; the API lists the dataset as public, not gated. The card has no
use restrictions, terms or attribution text beyond that. Quoted: "WekaTrace corpus derived from SemiAnalysis
Claude Code proxy traces." Filters include "Non-image rows only (image content excluded at source)". The harness
is Apache-2.0 (author NVIDIA, SemiAnalysis copyright in `agentx_cli.py`) (read: wheel metadata).

## What this shows and does not

Shows: the header switch and session linking work at AgentX scale; verdicts on this traffic are first writes,
full reuse, real LRU evictions and unexplainable `history_edit`; proxy overhead by size up to ~700K tokens on
these 4 CPUs. Does not show: SGLang detection, the body `session_id` Prefixwise adds for SGLang, KV-event
confirmation (the stand-in is not SGLang, so `--kv-events auto` was not run); real token counts (the stand-in
counts bytes / 4); the other 361 traces; the GPU's own latency, next to which the proxy's time is measured.

## Output (ran)

### P0 request headers (first request), AgentX straight at the stand-in
```
{
 "headers": {
  "Host": "localhost:8100",
  "User-Agent": "aiperf/1.0.14",
  "X-Request-ID": "ade6d006-0910-4f13-b934-79e8500f11ea",
  "X-Correlation-ID": "be0f0339-4f53-49b9-9748-687f6fd1717a",
  "Accept": "text/event-stream",
  "Content-Type": "application/json",
  "Content-Length": "218664"
 },
 "body_keys": [
  "ignore_eos",
  "max_completion_tokens",
  "messages",
  "model",
  "stream",
  "stream_options"
 ],
 "extra": {
  "model": "qwen-standin",
  "stream": true,
  "max_completion_tokens": 1,
  "ignore_eos": true,
  "stream_options": {
   "include_usage": true
  }
 }
}
```

### analyze.py, p1
```
requests=270 sessions=1 (by AgentX role: {'unmatched': 1})
first request of a session: 1 -> causes {'first_write': 1}
later requests compared with a previous turn: 269; of them still first_write: 24

causes, all requests:
  evicted                     107   39.6%
  none                        101   37.4%
  first_write                  25    9.3%
  history_edit                 20    7.4%
  unknown                      17    6.3%

causes, requests after a session's first:
  evicted                     107   39.8%
  none                        101   37.5%
  first_write                  24    8.9%
  history_edit                 20    7.4%
  unknown                      17    6.3%

prompt tokens 43697851, cached 9354752 (21.4%)

spot check: the 0 longest main-agent sessions and 0 subagents
```

### analyze.py, p2
```
requests=877 sessions=62 (by AgentX role: {'main': 24, 'subagent': 37, 'unmatched': 1})
first request of a session: 62 -> causes {'first_write': 51, 'none': 11}
later requests compared with a previous turn: 815; of them still first_write: 10

causes, all requests:
  none                        589   67.2%
  evicted                     192   21.9%
  first_write                  61    7.0%
  history_edit                 35    4.0%

causes, requests after a session's first:
  none                        578   70.9%
  evicted                     192   23.6%
  history_edit                 35    4.3%
  first_write                  10    1.2%

prompt tokens 121351172, cached 64362240 (53.0%)

spot check: the 1 longest main-agent sessions and 1 subagents

 session 3caf9beb (main), 94 requests
   #   88 first_write        prompt=    707 cached=      0  no prior request in session
   #  100 first_write        prompt=  43490 cached=      0  a new conversation in this session (its opening message is not the previous request's): only the tools and sys
   #  109 evicted            prompt=  43648 cached=      0  inferred: one self-hosted engine, prefix unchanged but not reused. Usually the engine evicted it (GPU memory f
   #  126 evicted            prompt=  45795 cached=      0  inferred: one self-hosted engine, prefix unchanged but not reused. Usually the engine evicted it (GPU memory f
   #  132 evicted            prompt=  51468 cached=      0  inferred: one self-hosted engine, prefix unchanged but not reused. Usually the engine evicted it (GPU memory f
   #  139 none               prompt=  59467 cached=  51392  the cache served all of the reusable prefix (51392 of 51468 tokens; reads are reported in whole cache blocks)
   #  225 evicted            prompt=  60279 cached=      0  inferred: one self-hosted engine, prefix unchanged but not reused. Usually the engine evicted it (GPU memory f
   #  226 none               prompt=  61669 cached=  60224  the cache served all of the reusable prefix (60224 of 60279 tokens; reads are reported in whole cache blocks)
   #  227 none               prompt=  68844 cached=  61632  the cache served all of the reusable prefix (61632 of 61669 tokens; reads are reported in whole cache blocks)
   #  228 none               prompt=  71664 cached=  68800  the cache served all of the reusable prefix (68800 of 68844 tokens; reads are reported in whole cache blocks)
   #  229 none               prompt=  73894 cached=  71616  the cache served all of the reusable prefix (71616 of 71664 tokens; reads are reported in whole cache blocks)
   #  230 none               prompt=  79669 cached=  73856  the cache served all of the reusable prefix (73856 of 73894 tokens; reads are reported in whole cache blocks)

 session b2627577 (subagent, root 16357621), 149 requests
   #    7 first_write        prompt=  94247 cached=      0  no prior request in session
   #   29 history_edit       prompt=  94286 cached=   1472  previous message blocks rewritten (not a prefix of this turn) without a compaction event
   #  343 evicted            prompt=  94924 cached=      0  inferred: one self-hosted engine, prefix unchanged but not reused. Usually the engine evicted it (GPU memory f
   #  348 none               prompt=  99011 cached=  94848  the cache served all of the reusable prefix (94848 of 94924 tokens; reads are reported in whole cache blocks)
   #  354 none               prompt=  99292 cached=  98944  the cache served all of the reusable prefix (98944 of 99011 tokens; reads are reported in whole cache blocks)
   #  361 evicted            prompt=  99439 cached=      0  inferred: one self-hosted engine, prefix unchanged but not reused. Usually the engine evicted it (GPU memory f
   #  367 none               prompt= 101938 cached=  99392  the cache served all of the reusable prefix (99392 of 99439 tokens; reads are reported in whole cache blocks)
   #  374 none               prompt= 102196 cached= 101888  the cache served all of the reusable prefix (101888 of 101938 tokens; reads are reported in whole cache blocks
   #  378 none               prompt= 103165 cached= 102144  the cache served all of the reusable prefix (102144 of 102196 tokens; reads are reported in whole cache blocks
   #  381 none               prompt= 105468 cached= 103104  the cache served all of the reusable prefix (103104 of 103165 tokens; reads are reported in whole cache blocks
   #  388 none               prompt= 105807 cached= 105408  the cache served all of the reusable prefix (105408 of 105468 tokens; reads are reported in whole cache blocks
   #  393 none               prompt= 107435 cached= 105728  the cache served all of the reusable prefix (105728 of 105807 tokens; reads are reported in whole cache blocks
```

### analyze.py, p3
```
requests=873 sessions=61 (by AgentX role: {'main': 24, 'subagent': 37})
first request of a session: 61 -> causes {'first_write': 50, 'none': 11}
later requests compared with a previous turn: 812; of them still first_write: 9

causes, all requests:
  none                        791   90.6%
  first_write                  59    6.8%
  history_edit                 23    2.6%

causes, requests after a session's first:
  none                        780   96.1%
  history_edit                 23    2.8%
  first_write                   9    1.1%

prompt tokens 120346892, cached 111623488 (92.8%)

spot check: the 2 longest main-agent sessions and 2 subagents

 session 4ac5c1e2 (main), 94 requests
   #   85 first_write        prompt=    707 cached=      0  no prior request in session
   #   94 first_write        prompt=  43490 cached=      0  a new conversation in this session (its opening message is not the previous request's): only the tools and sys
   #  102 none               prompt=  43648 cached=  43456  the cache served all of the reusable prefix (43456 of 43490 tokens; reads are reported in whole cache blocks)
   #  119 none               prompt=  45795 cached=  43584  the cache served all of the reusable prefix (43584 of 43648 tokens; reads are reported in whole cache blocks)
   #  128 none               prompt=  51468 cached=  45760  the cache served all of the reusable prefix (45760 of 45795 tokens; reads are reported in whole cache blocks)
   #  135 none               prompt=  59467 cached=  51392  the cache served all of the reusable prefix (51392 of 51468 tokens; reads are reported in whole cache blocks)
   #  225 none               prompt=  60279 cached=  59392  the cache served all of the reusable prefix (59392 of 59467 tokens; reads are reported in whole cache blocks)
   #  226 none               prompt=  61669 cached=  60224  the cache served all of the reusable prefix (60224 of 60279 tokens; reads are reported in whole cache blocks)
   #  227 none               prompt=  68844 cached=  61632  the cache served all of the reusable prefix (61632 of 61669 tokens; reads are reported in whole cache blocks)
   #  228 none               prompt=  71664 cached=  68800  the cache served all of the reusable prefix (68800 of 68844 tokens; reads are reported in whole cache blocks)
   #  229 none               prompt=  73894 cached=  71616  the cache served all of the reusable prefix (71616 of 71664 tokens; reads are reported in whole cache blocks)
   #  230 none               prompt=  79669 cached=  73856  the cache served all of the reusable prefix (73856 of 73894 tokens; reads are reported in whole cache blocks)

 session 41794aff (main), 32 requests
   #  178 first_write        prompt=    721 cached=      0  no prior request in session
   #  179 first_write        prompt=  32773 cached=      0  a new conversation in this session (its opening message is not the previous request's): only the tools and sys
   #  181 none               prompt=  33461 cached=  32704  the cache served all of the reusable prefix (32704 of 32773 tokens; reads are reported in whole cache blocks)
   #  182 none               prompt=  42914 cached=  33408  the cache served all of the reusable prefix (33408 of 33461 tokens; reads are reported in whole cache blocks)
   #  183 none               prompt=  43796 cached=  42880  the cache served all of the reusable prefix (42880 of 42914 tokens; reads are reported in whole cache blocks)
   #  199 none               prompt=  43303 cached=  43264  history_edit seen, but the cache served all of the reusable prefix (43264 of 43303 tokens; reads are reported 
   #  380 none               prompt=  63957 cached=  43264  the cache served all of the reusable prefix (43264 of 43303 tokens; reads are reported in whole cache blocks)
   #  383 none               prompt=  64378 cached=  63872  the cache served all of the reusable prefix (63872 of 63957 tokens; reads are reported in whole cache blocks)
   #  415 none               prompt=  64438 cached=  64320  the cache served all of the reusable prefix (64320 of 64378 tokens; reads are reported in whole cache blocks)
   #  721 none               prompt=  65048 cached=  64384  the cache served all of the reusable prefix (64384 of 64438 tokens; reads are reported in whole cache blocks)
   #  723 none               prompt=  71179 cached=  64960  the cache served all of the reusable prefix (64960 of 65048 tokens; reads are reported in whole cache blocks)
   #  728 none               prompt=  71819 cached=  71104  the cache served all of the reusable prefix (71104 of 71179 tokens; reads are reported in whole cache blocks)

 session 7a091b49 (subagent, root cb8d3f3c), 149 requests
   #    7 first_write        prompt=  94247 cached=      0  no prior request in session
   #   30 none               prompt=  94286 cached=  94144  history_edit seen, but the cache served all of the reusable prefix (94144 of 94247 tokens; reads are reported 
   #  347 none               prompt=  94924 cached=  94208  the cache served all of the reusable prefix (94208 of 94286 tokens; reads are reported in whole cache blocks)
   #  354 none               prompt=  99011 cached=  94848  the cache served all of the reusable prefix (94848 of 94924 tokens; reads are reported in whole cache blocks)
   #  365 none               prompt=  99292 cached=  98944  the cache served all of the reusable prefix (98944 of 99011 tokens; reads are reported in whole cache blocks)
   #  373 none               prompt=  99439 cached=  99200  the cache served all of the reusable prefix (99200 of 99292 tokens; reads are reported in whole cache blocks)
   #  378 none               prompt= 101938 cached=  99392  the cache served all of the reusable prefix (99392 of 99439 tokens; reads are reported in whole cache blocks)
   #  385 none               prompt= 102196 cached= 101888  the cache served all of the reusable prefix (101888 of 101938 tokens; reads are reported in whole cache blocks
   #  391 none               prompt= 103165 cached= 102144  the cache served all of the reusable prefix (102144 of 102196 tokens; reads are reported in whole cache blocks
   #  394 none               prompt= 105468 cached= 103104  the cache served all of the reusable prefix (103104 of 103165 tokens; reads are reported in whole cache blocks
   #  400 none               prompt= 105807 cached= 105408  the cache served all of the reusable prefix (105408 of 105468 tokens; reads are reported in whole cache blocks
   #  406 none               prompt= 107435 cached= 105728  the cache served all of the reusable prefix (105728 of 105807 tokens; reads are reported in whole cache blocks

 session 71154ea7 (subagent, root 414c213e), 40 requests
   #  445 none               prompt=  24378 cached=  23168  first request in this session, yet it read 23,168 of its 24,378 prompt tokens from an entry written before it
   #  462 none               prompt=  28433 cached=  24320  the cache served all of the reusable prefix (24320 of 24378 tokens; reads are reported in whole cache blocks)
   #  465 none               prompt=  30836 cached=  28352  the cache served all of the reusable prefix (28352 of 28433 tokens; reads are reported in whole cache blocks)
   #  479 none               prompt=  39323 cached=  30784  the cache served all of the reusable prefix (30784 of 30836 tokens; reads are reported in whole cache blocks)
   #  482 none               prompt=  43286 cached=  39232  the cache served all of the reusable prefix (39232 of 39323 tokens; reads are reported in whole cache blocks)
   #  485 none               prompt=  57805 cached=  43200  the cache served all of the reusable prefix (43200 of 43286 tokens; reads are reported in whole cache blocks)
   #  487 none               prompt=  61958 cached=  57728  the cache served all of the reusable prefix (57728 of 57805 tokens; reads are reported in whole cache blocks)
   #  491 none               prompt=  65666 cached=  61888  the cache served all of the reusable prefix (61888 of 61958 tokens; reads are reported in whole cache blocks)
   #  494 none               prompt=  66283 cached=  65600  the cache served all of the reusable prefix (65600 of 65666 tokens; reads are reported in whole cache blocks)
   #  496 none               prompt=  66881 cached=  66240  the cache served all of the reusable prefix (66240 of 66283 tokens; reads are reported in whole cache blocks)
   #  501 none               prompt=  68959 cached=  66816  the cache served all of the reusable prefix (66816 of 66881 tokens; reads are reported in whole cache blocks)
   #  504 none               prompt=  70927 cached=  68864  the cache served all of the reusable prefix (68864 of 68959 tokens; reads are reported in whole cache blocks)
```

### replay.py, c1 (wall 47.4 s; `conversations=100` echoes the flag in the version that ran, 61 were loaded)
```
concurrency=1 conversations=100 requests=873
bin                          n  tok p50  direct p50  added p50      p90      p99
<44K                        82    27169      2.09 ms    11.26 ms  63.39 ms   87.9 ms
44K-180K (p50 ~88K)        660   107389       4.6 ms    17.45 ms  40.22 ms 176.73 ms
180K-470K (p90 ~272K)       76   294760     11.26 ms    37.21 ms  74.26 ms 508.11 ms
>=470K (p99 ~675K)          55   655536     22.74 ms    81.46 ms 125.39 ms 1197.79 ms
all                        873   109609      4.73 ms    19.33 ms  71.49 ms 244.47 ms
```

### replay.py, c16 (wall 47.1 s; `conversations=100` echoes the flag in the version that ran, 61 were loaded)
```
concurrency=16 conversations=100 requests=873
bin                          n  tok p50  direct p50  added p50      p90      p99
<44K                        82    27169      3.42 ms   691.35 ms 1174.94 ms 1824.41 ms
44K-180K (p50 ~88K)        660   107389      5.89 ms   497.72 ms 1051.96 ms 1734.66 ms
180K-470K (p90 ~272K)       76   294760     12.99 ms   977.38 ms 1912.93 ms 2606.21 ms
>=470K (p99 ~675K)          55   655536     26.71 ms  1606.08 ms 3087.44 ms 5055.97 ms
all                        873   109609       6.5 ms   535.53 ms 1360.63 ms 2684.38 ms
```

### AgentX summary, p2 (rich tables, lines cut at 140 characters)
```
                                           NVIDIA AIPerf | LLM Metrics: Effective                                           
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━┓
┃                                    Metric ┃       avg ┃  min ┃           max ┃          p99 ┃   p90 ┃   p50 ┃        std ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━┩
│          Effective Concurrency (requests) │      0.03 │ 0.00 │         10.00 │         1.00 │  0.00 │  0.00 │       0.25 │
│  Effective Decode Throughput (tokens/sec) │     14.06 │ 0.00 │    547,417.01 │         0.00 │  0.00 │  0.00 │   1,643.99 │
│ Effective Prefill Throughput (tokens/sec) │ 94,010.86 │ 0.00 │ 11,990,454.72 │ 4,924,441.00 │  0.00 │  0.00 │ 705,080.23 │
│   Effective Decode Concurrency (requests) │      0.00 │ 0.00 │          6.00 │         0.00 │  0.00 │  0.00 │       0.08 │
│  Effective Prefill Concurrency (requests) │      0.02 │ 0.00 │         10.00 │         1.00 │  0.00 │  0.00 │       0.20 │
│   Effective Total Throughput (tokens/sec) │ 94,024.92 │ 0.00 │ 11,990,454.72 │ 4,924,441.00 │  0.00 │  0.00 │ 705,083.16 │
│      Effective Decode Throughput Per User │     13.87 │ 0.00 │    547,417.01 │         0.00 │  0.00 │  0.00 │   1,641.88 │
│                         (tokens/sec/user) │           │      │               │              │       │       │            │
│     Effective Prefill Throughput Per User │ 90,398.29 │ 0.00 │  8,092,197.93 │ 4,887,087.47 │  0.00 │  0.00 │ 686,948.44 │
│                         (tokens/sec/user) │           │      │               │              │       │       │            │
│                 Tokens In Flight (tokens) │  5,103.73 │ 0.00 │  2,025,126.00 │   122,540.00 │  0.00 │  0.00 │  62,326.98 │
│         Effective Latency (CO-aware) (ms) │     36.31 │ 6.60 │        875.46 │       313.09 │ 51.80 │ 22.63 │      68.43 │
└───────────────────────────────────────────┴───────────┴──────┴───────────────┴──────────────┴───────┴───────┴────────────┘
                                                    NVIDIA AIPerf | LLM Metrics: Active                                                     
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┓
┃                            Metric ┃          avg ┃       min ┃           max ┃          p99 ┃          p90 ┃          p50 ┃          std ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━┩
│          Active Decode Throughput │    10,582.12 │      0.00 │    547,417.01 │   240,323.80 │     2,231.97 │        83.33 │    43,841.94 │
│                      (tokens/sec) │              │           │               │              │              │              │              │
│         Active Prefill Throughput │ 4,576,149.67 │ 26,050.56 │ 11,990,454.72 │ 7,993,530.64 │ 6,720,849.64 │ 4,898,348.04 │ 1,920,459.90 │
│                      (tokens/sec) │              │           │               │              │              │              │              │
│ Active Decode Throughput Per User │    10,440.49 │      0.00 │    547,417.01 │   240,323.80 │     1,607.96 │        46.09 │    43,824.40 │
│                 (tokens/sec/user) │              │           │               │              │              │              │              │
│     Active Prefill Throughput Per │ 4,400,301.39 │ 26,050.56 │  8,092,197.93 │ 7,790,264.79 │ 6,593,878.41 │ 4,862,891.22 │ 2,001,406.99 │
│                              User │              │           │               │              │              │              │              │
│                 (tokens/sec/user) │              │           │               │              │              │              │              │
│           Active Total Throughput │ 4,514,606.54 │    285.16 │ 11,990,454.72 │ 7,993,530.64 │ 6,720,157.02 │ 4,887,400.32 │ 1,978,155.82 │
│                      (tokens/sec) │              │           │               │              │              │              │              │
└───────────────────────────────────┴──────────────┴───────────┴───────────────┴──────────────┴──────────────┴──────────────┴──────────────┘
                                                 NVIDIA AIPerf | LLM Metrics: Usage                                                 
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━┓
┃                                  Metric ┃           avg ┃    min ┃        max ┃        p99 ┃        p90 ┃        p50 ┃       std ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━┩
│            Usage Prompt Tokens (tokens) │    121,044.17 │ 271.00 │ 645,597.00 │ 636,045.98 │ 169,081.80 │ 103,165.00 │ 98,678.22 │
│ Usage Prompt Cache Read Tokens (tokens) │     86,907.06 │   0.00 │ 638,720.00 │ 445,143.04 │ 143,820.80 │  90,176.00 │ 69,125.80 │
│        Usage Completion Tokens (tokens) │         20.00 │  20.00 │      20.00 │      20.00 │      20.00 │      20.00 │      0.00 │
│      Total Usage Prompt Tokens (tokens) │ 84,609,873.00 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│    Total Usage Prompt Cache Read Tokens │ 60,748,032.00 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│                                (tokens) │               │        │            │            │            │            │           │
│       Overall Usage Prompt Cache Read % │         71.80 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│                                     (%) │               │        │            │            │            │            │           │
│  Total Usage Completion Tokens (tokens) │     13,980.00 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
└─────────────────────────────────────────┴───────────────┴────────┴────────────┴────────────┴────────────┴────────────┴───────────┘
                                                      NVIDIA AIPerf | LLM Metrics                                                       
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━┓
┃                                         Metric ┃        avg ┃    min ┃        max ┃        p99 ┃        p90 ┃        p50 ┃       std ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━┩
│                       Time to First Token (ms) │      31.32 │   5.11 │     805.63 │     200.16 │      45.36 │      20.62 │     55.93 │
│                      Time to Second Token (ms) │       0.22 │   0.00 │      40.52 │       3.47 │       0.08 │       0.00 │      2.19 │
│                Time to First Output Token (ms) │      31.32 │   5.11 │     805.63 │     200.16 │      45.36 │      20.62 │     55.93 │
│                           Request Latency (ms) │      34.03 │   5.18 │     869.15 │     279.01 │      49.18 │      20.80 │     67.04 │
│                           Decode Duration (ms) │       2.71 │   0.00 │     441.69 │      64.49 │       0.19 │       0.09 │     22.99 │
│                      Full Decode Duration (ms) │       3.23 │   0.18 │     454.41 │      68.63 │       0.58 │       0.31 │     25.04 │
│                       Inter Token Latency (ms) │       0.14 │   0.00 │      23.25 │       3.39 │       0.01 │       0.00 │      1.21 │
│              Full-Response Inter Token Latency │       0.17 │   0.01 │      23.92 │       3.61 │       0.03 │       0.02 │      1.32 │
│                                           (ms) │            │        │            │            │            │            │           │
│               Output Token Throughput Per User │ 186,610.92 │  43.02 │ 357,371.25 │ 330,745.93 │ 269,995.67 │ 196,544.99 │ 74,173.44 │
│                              (tokens/sec/user) │            │        │            │            │            │            │           │
│  E2E Output Token Throughput (tokens/sec/user) │     972.71 │  23.01 │   3,863.97 │   2,324.19 │   1,426.93 │     961.61 │    457.81 │
│ Full-Response Output Token Throughput Per User │  58,304.63 │  41.81 │ 107,400.46 │  95,957.63 │  78,481.98 │  61,245.48 │ 20,142.19 │
│                              (tokens/sec/user) │            │        │            │            │            │            │           │
│                Output Sequence Length (tokens) │      20.00 │  20.00 │      20.00 │      20.00 │      20.00 │      20.00 │      0.00 │
│                 Input Sequence Length (tokens) │ 121,044.17 │ 271.00 │ 645,597.00 │ 636,045.98 │ 169,081.80 │ 103,165.00 │ 98,678.22 │
│           Output Token Throughput (tokens/sec) │      15.53 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│            Input Token Throughput (tokens/sec) │  94,010.86 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│              Request Throughput (requests/sec) │       0.78 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│                         Request Error Rate (%) │       0.00 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│                       Request Count (requests) │     699.00 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│               Theoretical Prefix Cache Hit (%) │      96.77 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
```

### AgentX summary, p3 (rich tables, lines cut at 140 characters)
```
                                           NVIDIA AIPerf | LLM Metrics: Effective                                           
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━┓
┃                                    Metric ┃       avg ┃  min ┃           max ┃          p99 ┃   p90 ┃   p50 ┃        std ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━┩
│          Effective Concurrency (requests) │      0.02 │ 0.00 │         10.00 │         1.00 │  0.00 │  0.00 │       0.24 │
│  Effective Decode Throughput (tokens/sec) │     13.79 │ 0.00 │    434,436.95 │         0.00 │  0.00 │  0.00 │   1,666.06 │
│ Effective Prefill Throughput (tokens/sec) │ 92,868.62 │ 0.00 │ 12,056,072.76 │ 5,104,238.84 │  0.00 │  0.00 │ 707,497.15 │
│   Effective Decode Concurrency (requests) │      0.00 │ 0.00 │          6.00 │         0.00 │  0.00 │  0.00 │       0.08 │
│  Effective Prefill Concurrency (requests) │      0.02 │ 0.00 │         10.00 │         1.00 │  0.00 │  0.00 │       0.20 │
│   Effective Total Throughput (tokens/sec) │ 92,882.41 │ 0.00 │ 12,056,072.76 │ 5,104,238.84 │  0.00 │  0.00 │ 707,500.14 │
│      Effective Decode Throughput Per User │     13.63 │ 0.00 │    434,436.95 │         0.00 │  0.00 │  0.00 │   1,665.00 │
│                         (tokens/sec/user) │           │      │               │              │       │       │            │
│     Effective Prefill Throughput Per User │ 89,435.91 │ 0.00 │  7,786,850.40 │ 5,014,217.35 │  0.00 │  0.00 │ 689,301.03 │
│                         (tokens/sec/user) │           │      │               │              │       │       │            │
│                 Tokens In Flight (tokens) │  4,726.58 │ 0.00 │  2,029,379.00 │   117,150.00 │  0.00 │  0.00 │  60,130.73 │
│         Effective Latency (CO-aware) (ms) │     34.07 │ 6.21 │        744.05 │       278.79 │ 45.76 │ 22.61 │      61.66 │
└───────────────────────────────────────────┴───────────┴──────┴───────────────┴──────────────┴───────┴───────┴────────────┘
                                                    NVIDIA AIPerf | LLM Metrics: Active                                                     
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┓
┃                            Metric ┃          avg ┃       min ┃           max ┃          p99 ┃          p90 ┃          p50 ┃          std ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━┩
│          Active Decode Throughput │    13,001.45 │      0.00 │    434,436.95 │   259,704.76 │     3,819.20 │       131.16 │    49,484.96 │
│                      (tokens/sec) │              │           │               │              │              │              │              │
│         Active Prefill Throughput │ 4,733,241.10 │ 19,506.42 │ 12,056,072.76 │ 7,786,850.40 │ 6,677,654.23 │ 5,122,901.98 │ 1,883,527.44 │
│                      (tokens/sec) │              │           │               │              │              │              │              │
│ Active Decode Throughput Per User │    12,855.69 │      0.00 │    434,436.95 │   259,704.76 │     3,586.61 │        63.13 │    49,499.01 │
│                 (tokens/sec/user) │              │           │               │              │              │              │              │
│     Active Prefill Throughput Per │ 4,558,285.88 │ 19,506.42 │  7,786,850.40 │ 7,670,127.93 │ 6,564,397.10 │ 5,040,163.11 │ 1,961,118.89 │
│                              User │              │           │               │              │              │              │              │
│                 (tokens/sec/user) │              │           │               │              │              │              │              │
│           Active Total Throughput │ 4,680,734.14 │    395.81 │ 12,056,072.76 │ 7,786,850.40 │ 6,640,750.66 │ 5,105,842.52 │ 1,936,653.08 │
│                      (tokens/sec) │              │           │               │              │              │              │              │
└───────────────────────────────────┴──────────────┴───────────┴───────────────┴──────────────┴──────────────┴──────────────┴──────────────┘
                                                 NVIDIA AIPerf | LLM Metrics: Usage                                                 
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━┓
┃                                  Metric ┃           avg ┃    min ┃        max ┃        p99 ┃        p90 ┃        p50 ┃       std ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━┩
│            Usage Prompt Tokens (tokens) │    120,088.88 │ 271.00 │ 645,597.00 │ 636,101.45 │ 167,759.50 │ 103,026.50 │ 97,652.20 │
│ Usage Prompt Cache Read Tokens (tokens) │    115,931.77 │   0.00 │ 643,328.00 │ 630,230.40 │ 164,544.00 │ 101,088.00 │ 98,456.75 │
│        Usage Completion Tokens (tokens) │         20.00 │  20.00 │      20.00 │      20.00 │      20.00 │      20.00 │      0.00 │
│      Total Usage Prompt Tokens (tokens) │ 83,581,862.00 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│    Total Usage Prompt Cache Read Tokens │ 80,688,512.00 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│                                (tokens) │               │        │            │            │            │            │           │
│       Overall Usage Prompt Cache Read % │         96.54 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│                                     (%) │               │        │            │            │            │            │           │
│  Total Usage Completion Tokens (tokens) │     13,920.00 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
└─────────────────────────────────────────┴───────────────┴────────┴────────────┴────────────┴────────────┴────────────┴───────────┘
                                                      NVIDIA AIPerf | LLM Metrics                                                       
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━┓
┃                                         Metric ┃        avg ┃    min ┃        max ┃        p99 ┃        p90 ┃        p50 ┃       std ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━┩
│                       Time to First Token (ms) │      29.45 │   4.56 │     721.31 │     170.34 │      40.28 │      20.51 │     48.64 │
│                      Time to Second Token (ms) │       0.09 │   0.00 │      10.27 │       1.74 │       0.08 │       0.00 │      0.72 │
│                Time to First Output Token (ms) │      29.45 │   4.56 │     721.31 │     170.34 │      40.28 │      20.51 │     48.64 │
│                           Request Latency (ms) │      31.93 │   4.67 │     739.11 │     258.25 │      43.37 │      20.75 │     60.38 │
│                           Decode Duration (ms) │       2.48 │   0.00 │     399.67 │      68.93 │       0.18 │       0.09 │     22.07 │
│                      Full Decode Duration (ms) │       2.93 │   0.19 │     427.98 │      75.67 │       0.49 │       0.30 │     23.66 │
│                       Inter Token Latency (ms) │       0.13 │   0.00 │      21.04 │       3.63 │       0.01 │       0.00 │      1.16 │
│              Full-Response Inter Token Latency │       0.15 │   0.01 │      22.53 │       3.98 │       0.03 │       0.02 │      1.25 │
│                                           (ms) │            │        │            │            │            │            │           │
│               Output Token Throughput Per User │ 197,031.90 │  47.54 │ 355,598.81 │ 333,710.34 │ 279,850.73 │ 208,724.69 │ 76,136.89 │
│                              (tokens/sec/user) │            │        │            │            │            │            │           │
│  E2E Output Token Throughput (tokens/sec/user) │   1,011.43 │  27.06 │   4,281.89 │   2,308.62 │   1,551.05 │     963.98 │    470.41 │
│ Full-Response Output Token Throughput Per User │  62,113.98 │  44.39 │ 102,567.42 │  95,408.06 │  84,902.93 │  63,946.59 │ 20,503.87 │
│                              (tokens/sec/user) │            │        │            │            │            │            │           │
│                Output Sequence Length (tokens) │      20.00 │  20.00 │      20.00 │      20.00 │      20.00 │      20.00 │      0.00 │
│                 Input Sequence Length (tokens) │ 120,088.88 │ 271.00 │ 645,597.00 │ 636,101.45 │ 167,759.50 │ 103,026.50 │ 97,652.20 │
│           Output Token Throughput (tokens/sec) │      15.47 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│            Input Token Throughput (tokens/sec) │  92,868.62 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│              Request Throughput (requests/sec) │       0.77 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│                         Request Error Rate (%) │       0.00 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│                       Request Count (requests) │     696.00 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
│               Theoretical Prefix Cache Hit (%) │      96.75 │    N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
```

### evidence.py: the derived numbers (ran)

`python3 experiments/agentx_dryrun/evidence.py RUNS_DIR` (the committed file; its output matches the run's byte for byte).

```
== P3: each session's first request that is not first_write, and later first_write
  FIRST 20 8185ae6e-7337-4c19-afc7-dda220e54742 none 25113 24640 first request in this session, yet it read 24,640 of its 25,113 prompt tokens from an entr
  FIRST 21 f46caeea-3b5e-4ffa-a58e-ceea1021a0ee none 17126 16640 first request in this session, yet it read 16,640 of its 17,126 prompt tokens from an entr
  FIRST 25 e674934a-8fa9-4b5c-be21-eae4b8799e30 none 24441 23424 first request in this session, yet it read 23,424 of its 24,441 prompt tokens from an entr
  FIRST 27 6fb0e4e5-311d-4823-ae50-92bceff00fce none 25111 24640 first request in this session, yet it read 24,640 of its 25,111 prompt tokens from an entr
  FIRST 28 9e56793f-9a94-4ba2-b882-b3dda6bfc653 none 24375 23424 first request in this session, yet it read 23,424 of its 24,375 prompt tokens from an entr
  FIRST 33 0f747707-63c9-4649-b5ce-7416fb6dcb25 none 25071 24640 first request in this session, yet it read 24,640 of its 25,071 prompt tokens from an entr
  FIRST 55 30310678-ca24-4abb-987e-ba0efa1bb526 none 607696 607680 first request in this session, yet it read 607,680 of its 607,696 prompt tokens from an en
  LATER 71 92ac890d-3cc5-4634-aac8-235f5d8e1b53 first_write 39216 0 a new conversation in this session (its opening message is not the previous request's): on
  LATER 87 b399c69c-ee31-400b-a329-338a76f5a8f3 first_write 17848 0 a new conversation in this session (its opening message is not the previous request's): on
  LATER 94 4ac5c1e2-d385-4694-a498-29c5d1b100e2 first_write 43490 0 a new conversation in this session (its opening message is not the previous request's): on
  LATER 154 a9490fd0-fa33-4543-847f-315c4adad719 first_write 42149 0 a new conversation in this session (its opening message is not the previous request's): on
  LATER 179 41794aff-6ddd-4e16-8194-9d82f981080c first_write 32773 0 a new conversation in this session (its opening message is not the previous request's): on
  LATER 180 b6cd45a5-525f-48da-aac6-10dada543c16 first_write 47613 0 a new conversation in this session (its opening message is not the previous request's): on
  LATER 237 4c7ef08b-935a-4fd7-916d-5c6c0a2f4110 first_write 57091 0 a new conversation in this session (its opening message is not the previous request's): on
  LATER 361 132973da-0842-4d16-8953-6a367ea70818 first_write 92060 0 a new conversation in this session (its opening message is not the previous request's): on
  FIRST 445 71154ea7-6cca-4af8-85a0-d5e79485f07e none 24378 23168 first request in this session, yet it read 23,168 of its 24,378 prompt tokens from an entr
  FIRST 518 70343dc5-6054-450d-bb9b-b80f833054d8 none 24156 23168 first request in this session, yet it read 23,168 of its 24,156 prompt tokens from an entr
  FIRST 561 b9836701-2824-4dc6-89ab-dabc42eba9fe none 27908 27584 first request in this session, yet it read 27,584 of its 27,908 prompt tokens from an entr
  FIRST 567 7fc6f723-43d3-4bdf-9828-3ceca62e6362 none 27964 27584 first request in this session, yet it read 27,584 of its 27,964 prompt tokens from an entr
  LATER 693 b2b0db94-94b2-4d69-b5a4-eebb8c5f0536 first_write 5640 64 a new conversation in this session (its opening message is not the previous request's): on
== P3 by hand: AgentX's export for two sessions whose turn 1 is a later first_write
  4ac5c1e2 [('warmup', 'weka_main', 0, 707), ('warmup', 'weka_main', 1, 43490), ('warmup', 'weka_main', 2, 43648), ('warmup', 'weka_main', 3, 45795)]
  41794aff [('profiling', 'weka_main', 0, 721), ('profiling', 'weka_main', 1, 32773), ('profiling', 'weka_main', 2, 33461), ('profiling', 'weka_main', 3, 42914)]
== P2: sessions not matched to AgentX
  [('reser-test', 1, 200)]
== replay c=1: the 6 largest added latencies, and turn 0 vs later
  f8ce6c67 turn=0 tokens=704412 direct=21.7 ms added=1236.6 ms
  30310678 turn=0 tokens=646485 direct=22.7 ms added=1164.8 ms
  ac0d1d81 turn=1 tokens=649704 direct=23.3 ms added=1122.7 ms
  d0259994 turn=1 tokens=693844 direct=22.0 ms added=1080.7 ms
  866dcd59 turn=0 tokens=508452 direct=24.3 ms added=927.0 ms
  e8a71770 turn=1 tokens=437676 direct=15.4 ms added=659.3 ms
  turn 0: n=61 added p50=64.2 ms; later: n=812 p50=18.5 ms
== ledger overhead_ms (Prefixwise's own time) by size; tokens = stand-in prompt_tokens * 4 / 3.76
  p3
    <44K       n=  82 p50=   13.8 p90=  117.6 p99=  696.4 ms
    44K-180K   n= 660 p50=   16.2 p90=  135.3 p99=  871.1 ms
    180K-470K  n=  76 p50=  115.6 p90=  915.3 p99= 1904.3 ms
    >=470K     n=  55 p50=  126.2 p90= 1492.8 p99= 3406.4 ms
    all        n= 873 p50=   17.9 p90=  239.2 p99= 1548.0 ms
  replay-c1
    <44K       n=  82 p50=   10.7 p90=   48.9 p99=   68.6 ms
    44K-180K   n= 660 p50=   18.2 p90=   40.0 p99=  216.8 ms
    180K-470K  n=  76 p50=   41.4 p90=   78.6 p99=  619.5 ms
    >=470K     n=  55 p50=  103.3 p90=  459.2 p99= 1211.7 ms
    all        n= 873 p50=   19.5 p90=   72.4 p99=  317.4 ms
  replay-c16
    <44K       n=  82 p50=   67.8 p90=  169.4 p99=  362.4 ms
    44K-180K   n= 660 p50=  139.4 p90=  362.6 p99=  886.4 ms
    180K-470K  n=  76 p50=  401.9 p90= 1509.7 p99= 2285.9 ms
    >=470K     n=  55 p50=  447.4 p90= 3219.9 p99= 5200.6 ms
    all        n= 873 p50=  150.9 p90=  482.4 p99= 2300.7 ms
== peak RSS of prefixwise serve (KB), from `ps -o rss=` samples
  p2-rss.log           samples= 267 peak=228312
  p3-rss.log           samples= 239 peak=263212
  replay-c1-rss.log    samples=  43 peak=74848
  replay-c16-rss.log   samples= 237 peak=254028
```

### In-process cold-request timing (ran)

```python
# python - p3-dump/f8ce6c67-....jsonl   (from the repo root)
import sys, json, cProfile, pstats, time
sys.path.insert(0, "benchmarks")
from bench import _fake_answer
from prefixwise.proxy import PrefixwiseProxy
def mk():
    px = PrefixwiseProxy(ledger_path=":memory:", mock=False, upstream_url="http://bench.invalid", fixes=(),
                         engine="", kv_events="", otel="", collector_url="")
    px._forward = lambda provider, body, request_id, session_id, client_headers, api="chat": (200, _fake_answer(provider, request_id))
    return px
bodies = [json.loads(l)["body"] for l in open(sys.argv[1], "rb")][:3]
px = mk()
for i, b in enumerate(bodies):
    t = time.perf_counter(); px.handle("openai", b, {"x-session-id": "s"}); print(i, len(json.dumps(b)), round((time.perf_counter()-t)*1000,1), "ms")
pr = cProfile.Profile(); pr.enable(); mk().handle("openai", bodies[0], {"x-session-id": "s"}); pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(6)
```

```
0 2648592 1244.1 ms
         833 function calls (817 primitive calls) in 1.224 seconds
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        6    1.053    0.176    1.053    0.176 {method 'subn' of 're.Pattern' objects}
       10    0.061    0.006    0.061    0.006 {method 'replace' of 'str' objects}
        4    0.042    0.010    0.042    0.010 /usr/local/lib/python3.13/json/encoder.py:207(iterencode)
        1    0.025    0.025    0.025    0.025 {method 'findall' of 're.Pattern' objects}
        8    0.012    0.001    0.012    0.001 {built-in method _hashlib.openssl_sha256}
```

The same script on the largest file by size (`ls -S`; its first four turns, 377-396 KB bodies): 74.5, 7.6, 6.5,
6.7 ms. The 2.6 MB conversation's dump held one turn only, so a warm 2.6 MB turn was not timed in process.

### Bytes per token (ran, in the AgentX venv)

```python
import json, glob
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
tot_b = tot_t = 0
for f in sorted(glob.glob("p3-dump/*.jsonl"))[:8]:
    d = json.loads(open(f, "rb").readlines()[-1]); body = json.dumps(d["body"]).encode()
    n = len(t(t.apply_chat_template(d["body"]["messages"], tokenize=False, add_generation_prompt=True))["input_ids"])
    tot_b += len(body); tot_t += n; print(len(body), n, round(len(body) / n, 2))
print("bytes/token overall", round(tot_b / tot_t, 3))
```

```
289781 77616 3.73
9695 2418 4.01
2430785 645318 3.77
100286 27294 3.67
439561 117999 3.73
9686 2411 4.02
1251313 332667 3.76
142852 38249 3.73
bytes/token overall 3.757
```

## Addendum: server metrics through Prefixwise (ran, 2026-12-19)

InferenceX's recipes set `AIPERF_REQUIRED_SERVER_METRIC_PREFIX='sglang:'`. That variable is not in
agentx-harness 1.0.14 (read: no match in the wheel). InferenceX's own wrapper reads it and checks after the run
(read: `inferencex-e2e/infx/bench/agentic/run.py`, `_check_server_metrics`, InferenceX commit bfb8b36). The
check needs non-empty `server_metrics_export.json` and `.csv`, and the bytes `"sglang:` in the JSON. The wrapper
passes `AIPERF_SERVER_METRICS_URLS` (comma-separated) to `agentx profile --server-metrics` (`replay.py`,
`replay_argv`). AIPerf always also scrapes `--url` + `/metrics` (help text, and "Discovered 1 endpoints" below).

Setup: `standin.py 8100` (now with a `/metrics` in SGLang's `sglang:` naming) and
`prefixwise serve --port 8200 --upstream http://127.0.0.1:8100 --engine sglang`. Plain `aiperf profile` from the
AgentX venv (synthetic prompts, 40 requests), since the `agentx` scenario's 900 s minimum adds nothing to a
metrics test; the scrape code is the same. I did not run InferenceX's check function itself (running code from
the cloned repo was not allowed here); the grep below applies the same rule.

```bash
curl -sS http://127.0.0.1:8200/metrics | head -3; curl -sS http://127.0.0.1:8200/metrics | grep -c '^sglang:'
aiperf profile --url http://localhost:8200 --endpoint /v1/chat/completions --model qwen-standin \
  --tokenizer Qwen/Qwen2.5-0.5B-Instruct --streaming --concurrency 4 --request-count 40 --output-artifact-dir m1 --ui none
aiperf profile ... (same) --server-metrics http://127.0.0.1:8100/metrics --output-artifact-dir m2
for m in m1 m2; do echo "$m json=$(stat -c%s $m/server_metrics_export.json) csv=$(stat -c%s $m/server_metrics_export.csv) \
  has_\"sglang:=$(grep -c '"sglang:' $m/server_metrics_export.json) has_prefixwise_=$(grep -c 'prefixwise_' $m/server_metrics_export.json)"; \
  grep -o '"http://[^"]*metrics"' $m/server_metrics_export.json | sort -u; done
```

```
HTTP/1.0 200 OK   Content-Type: text/plain; version=0.0.4; charset=utf-8
# HELP prefixwise_ingest_concurrent_total Turns sent before the compared turn ended (unknown).
0                                   <- lines starting with sglang: on Prefixwise's /metrics
m1: Server Metrics: Discovered 1 endpoints: ['http://localhost:8200/metrics']   Server metrics enabled - 1/1 endpoint(s) reachable.
m2: Server Metrics: Discovered 1 endpoints: ['http://localhost:8200/metrics']   Server metrics enabled - 2/2 endpoint(s) reachable.
m1 json=10901 csv=3358 has_"sglang:=0 has_prefixwise_=15
"http://localhost:8200/metrics"
m2 json=13882 csv=3896 has_"sglang:=2 has_prefixwise_=15
"http://127.0.0.1:8100/metrics"
"http://localhost:8200/metrics"
```

So Prefixwise answers `/metrics` with its own page; it neither proxies it nor returns 404. Run as is, AIPerf
scrapes only that page and the prefix check fails (m1). Adding `--server-metrics <engine>/metrics` passes it,
with both endpoints in the export (m2). The GPU recipe in the README uses this.
