# QUAIL-B BIO-4: stage 1 reproduction (no Prefixwise)

Goal: reproduce the BIO-4 numbers from the UW-Madison Database Group post
[Specialized inference speedups](https://database.cs.wisc.edu/blog/2026-12-14_specialized-inference-speedups.html)
(2026-12-14) on one H100 SXM. Stage 1 does not use Prefixwise.

## What BIO-4 does

BIO-4 is a query from [QUAIL-B](https://github.com/fsdatalab/quail-bench), plan
`quail_b/plans/BIO-4.json`. At scale factor 0.1 it reads 500 BioDEX medical reports and
1,127 reaction terms. The terms table is used twice, under the aliases `n` and `c`.

1. Three LLM filters, each answering TRUE or FALSE:
   - Does the report describe a serious or life-threatening adverse event? (500 reports)
   - Is the reaction neurological? (1,127 terms)
   - Is the reaction cardiovascular? (1,127 terms)
2. Join 1 pairs every serious report with every neurological term. Join 2 pairs every
   report that matched in join 1 with every cardiovascular term. Each pair is one
   request. The report (about 4,000 tokens) goes first as DOCUMENT 0, then the question
   *"Does the medical report in DOCUMENT 0 describe the reaction in DOCUMENT 1 as
   something the patient experienced?"*, then the term as DOCUMENT 1. The answer is one
   token, TRUE or FALSE.

Almost all of each join prompt is the report. Requests that share a report differ only
in a few tokens at the end, so a prefix cache could skip most of the work.

## Expected numbers (from the post)

The post gives no model, vLLM version, or GPU count; it names only an H100. We assume
Quail's setup: Qwen/Qwen3-4B-FP8 with BF16 KV cache on one H100 SXM, vLLM 0.29.0 (the
version Quail pinned on 2026-12-14). These are our assumptions, not the authors'.

| System | Runtime | GPU idle | GPU utilization | Source |
|---|---|---|---|---|
| Stock vLLM (Quail's `stock_vllm`) | 587.3 s | 377 s (376.9 s) | 36% | Fig. 1, Fig. 2 |
| Quail | 107.1 s | < 1 s (0.7 s) | 99% | Fig. 1, Fig. 2 |
| Stock vLLM, paired replay | 567.6 s | 355 s (192 s + 163 s) | 37% | Fig. 5 |
| 8 questions per prompt, paired replay | 268.7 s | 35 s (27 s + 8 s) | 87% | Fig. 5 |
| Kalypso | 1,093.3 s | 851 s | 22% | Fig. 1 (skipped: no public code) |

The workload numbers in the post: 248,198 join requests of about 3,965 tokens, about
14 tokens that differ between requests sharing a report, and a KV cache of about
480,000 tokens (about 118 of the 500 reports). Required FLOPs are 8.258 × 10^16 for
stock vLLM and 5.353 × 10^16 for Quail. The post says stock vLLM "recomputes report
prefixes" (Fig. 2).

The post explains neither why the paired-replay stock run (567.6 s) is shorter than
the main one (587.3 s), nor its method beyond this: one profiled run, with CUPTI kernel
intervals for GPU busy time, and runtimes within about 3% of an unprofiled run.

## CPU results (`build_requests.py`, output in `runs/2026-12-20-cpu-counts.json`)

Inputs: the published SF 0.1 corpus `c_e380e53469a6a62de83a452fbc51a73e`
(`reports.parquet`, `terms.parquet` from `s3://quail-bench`, the same id at quail-b
`3f2d926`, which Quail pins, and at `37c3c6f`), and the Qwen3-4B-FP8 tokenizer at
`96b30dc`. The prompt text is our reconstruction of Quail's Rust lowering, so token
counts can be off by a few tokens per request.

| Check | Result | Post |
|---|---|---|
| Reports | 500 ✅ | 500 |
| Terms | 1,127 ✅ | 1,127 |
| Mean report tokens (all 500) | 4,066 | "about 4,000" ✅ |
| Reports per 480k KV tokens | 116.5 | about 118 ✅ |
| Join suffix tokens (label + term + answer cue + chat end) | 22.3 | 14 vary (term part only) |
| **Join requests** | **not computable on CPU** | 248,198 ❌ |

**The join count does not match, and it cannot be matched on CPU.** The number of join
requests depends on the answers of the three filters and of join 1. Those answers come
from the model running on the GPU. QUAIL-B publishes reference labels only from
Qwen3-32B-FP8. With those labels the plan has 319 serious reports, 505 neurological
terms, 394 cardiovascular terms, and 304 reports that match in join 1. That gives
161,095 + 119,776 = **280,871** requests of about 3,789 tokens, not 248,198 of about
3,965.

The post's count fits the 4B model's own answers. 248,198 = 2 × 193 × 643. If every
serious report matches at least one neurological term (304 of 319 do with the 32B
labels), the count is R × (N + C). That gives 386 serious reports and 643 terms in
total, or 193 and 1,286. We cannot tell which. The GPU run records the real prompts
and checks the count exactly (`gpu_summary.py`, `join_requests_ok`).

**Request order in stock vLLM** (Quail `quail/baselines/execution.py` at `1a9964cf`):
filters first, then joins, one `LLM.generate` call per filter stage and per join.
Filters run one operator at a time. Joins use anchor = reports (the longer documents)
and anchor-major order: all of report 1's terms, then report 2's, and so on. (Quail
switches to suffix-major only when every anchor prefix fits in the KV cache at once;
hundreds of 4.1k-token reports do not fit in 480k tokens, and the GPU run records the
order used.) Join 1 is
sent as one call, then join 2 as one call. Join semantics are "full", so join 2 sees
only the reports that matched in join 1. Prompts are sent as text, and vLLM tokenizes
them.

**Theoretical prefix reuse** (with the 32B-label plan, our token estimates): the join
prompts total 1,064,113,171 tokens. Computing each report prefix once per join, plus
every suffix, takes 8,596,867 tokens. The other 99.2% could be served from cache. A
report prefix is about 4.1k tokens, so one report fits in the 480k-token cache many
times over. In theory anchor-major order should hit the cache on every request after
the first for each report. The post's FLOP numbers show stock vLLM recomputing anyway.
A likely cause, not yet verified: one `generate` call queues all requests at once (up
to 4,096 running sequences), so many requests for the same report are scheduled before
its prefix blocks are cached. Join 2 could also reuse join 1's prefixes (the prefix
text is identical), but only for about the last 118 reports still in cache. The KV
events from the GPU run will show what actually happened.

## GPU run (`run_gpu.sh`)

One script, run on a fresh pod. It does the following:

1. Installs Quail at `1a9964cf` with Quail's documented installer (`tools/build.sh
   --group dev`: the locked dependencies, including vllm 0.29.0, and its Rust planner),
   plus Quail's vLLM plugin package.
2. Runs, each with `nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used --format=csv -lms 1000`:
   - `stock_vllm`: Quail's runner `bench.quailb --backend stock_vllm`, wrapped by
     `run_quailb.py`. The wrapper records every filter and join call (prompts, pairs,
     answers), the time window, and vLLM's KV capacity.
   - `quail`: `bench.quailb --backend quail`.
   - `replay_pack1` and `replay_pack8` (`pack_replay.py`): replay stock vLLM's recorded
     requests on vLLM with Quail's tuned settings, either unpacked or with 8 join
     questions per prompt. The blog's packing script is not public, so this is our
     version. It reports agreement with the stock answers.
   - `stock_vllm_kv`: stock vLLM again, with KV cache events (`kv_events_config`,
     ZMQ publisher, written to `kv_events.bin` by `kv_sub.py`) and Quail's scheduler
     step trace. It runs separately because publishing events can slow the timed run.
3. `gpu_summary.py` reports, per run: runtime, GPU busy and idle seconds, utilization,
   KV cache tokens, mean power and peak memory. It also reports the join request count,
   the mean join prompt tokens and the request order, and gives pass or fail.
4. Writes two tarballs. `quailb_stage1_results.tgz` holds the aggregate numbers.
   `quailb_stage1_raw_PRIVATE.tgz` adds the recorded prompts and KV events. Those
   contain QUAIL-B text: keep them private and never publish them.

**Pass/fail.** Runtime must be within ±15% of the post's. GPU utilization must be within
±10 percentage points. The join request count must be exactly 248,198. The mean join
prompt must be 3,965 tokens ±2%. The KV cache must be 480,000 tokens ±5%. GPU busy time
comes from nvidia-smi's 1-second utilization over the reported runtime window. That is
coarser than the post's CUPTI measure, so read utilization as approximate.

**Budget (estimate).** About 30 min for install and model download (longer if the Rust
planner has to compile). Then about 13 min for stock vLLM (587 s plus boot), about
12 min for Quail (107 s plus kernel warm-up), about 12 + 7 min for the two replays, and
about 13 min for the KV-event run. That is about 90 min in total; plan for 2 h. Each
run is capped at 45 min. At about $3/h for an H100 SXM (an estimate; check the current
RunPod price), that is about $6.

### Message for Teja to send Muse

> Hi Muse, could you run one job on RunPod for me?
> - Pod: 1× H100 **SXM** 80GB (not PCIe), container image `nvidia/cuda:13.0.1-devel-ubuntu24.04`, at least 80 GB disk. Budget: 2 hours, stop the pod when done.
> - In the pod, as root:
>   ```
>   git clone -b claude/quailb-repro https://github.com/tejachavali/prefixwise /workspace/prefixwise
>   bash /workspace/prefixwise/experiments/quailb/run_gpu.sh
>   ```
> - It installs everything, runs 5 benchmark runs (~90 min), and ends by printing a pass/fail summary.
> - Please send me back both files it makes: `/workspace/qb/quailb_stage1_results.tgz` and `/workspace/qb/quailb_stage1_raw_PRIVATE.tgz`. The second one is private: don't share or upload it anywhere public.
> - If it prints `STOP:` at the start (wrong GPU, install failure), stop the pod and send me the log `/workspace/qb/results/run_gpu.log`.

## What later stages need from stage 1

Stage 1 saves the following for stage 2: stock vLLM's KV cache events (block stored and
removed, with token ids), the scheduler step trace (tokens per step, preemptions, KV
use), and the exact request list with per-request answers. This lets stage 2 compare
Prefixwise's causes against ground truth. Stage 1 does nothing else for later stages.

## Files

| File | Runs on | Purpose |
|---|---|---|
| `build_requests.py` | CPU | Counts and token estimates from the corpus; `runs/2026-12-20-cpu-counts.json` is its output |
| `run_gpu.sh` | GPU pod | The whole stage-1 run |
| `run_quailb.py` | GPU pod | Quail's `bench.quailb` plus recording hooks |
| `pack_replay.py` | GPU pod | Paired replay, unpacked or k questions per prompt |
| `kv_sub.py` | GPU pod | Writes vLLM KV-event messages to a file |
| `gpu_summary.py` | GPU pod | Busy/idle from nvidia-smi, checks, pass/fail |
| `tests/test_quailb.py` | CPU | Self-checks (run by CI with the rest of `tests/`) |

QUAIL-B has no license file. We run it and publish aggregate numbers only. No QUAIL-B
data is in this directory.
