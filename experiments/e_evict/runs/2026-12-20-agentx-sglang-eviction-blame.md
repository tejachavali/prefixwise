# Eviction blame on the AgentX traces under memory pressure (SGLang 0.5.23, 2026-12-20)

**Setup.** One A100 80GB PCIe (RunPod). SGLang 0.5.23, Qwen/Qwen3-4B-Instruct-2507, page size 1, KV pool
200,000 tokens, KV events on `tcp://127.0.0.1:5557`. AgentX harness 1.0.14 (aiperf) on the public dataset
`semianalysisai/cc-traces-weka-062126` (Apache-2.0): 12 traces, concurrency 4, `--max-context-length 191808`,
about one hour. Prefixwise in front of SGLang (a debug build of PR #396). The engine's KV-event stream was
recorded from when SGLang was healthy to the end of the run (1,558 messages, 1,681 stores, 1,326 removals, all
GPU tier, 214 MB gzipped; kept privately: it holds block hashes and token ids of the traces' synthetic text).

**Command.** `prefixwise evictions kv_events.jsonl.gz` (this branch), 22 s on one CPU.

**Output.**

```
10,901,378 prompt tokens computed in 4393 s; 9,514,010 (87%) computed again blocks the engine had evicted.
Evicted blocks were needed again after median 47 s (10% within 14 s, 90% within 165 s).
Who evicted (the session whose blocks came next):
  841d7a13-…: 2,311,655 tokens evicted (22%)
  787cc7b2-…: 1,906,534 tokens evicted (18%)
  54719d62-…: 1,526,398 tokens evicted (14%)
  bdf2dd73-…: 1,291,560 tokens evicted (12%)
  e6cbaa33-…: 940,177 tokens evicted (9%)
An offload tier that keeps evicted blocks for a while (a prediction: restoring costs time, measure before relying on it):
    30 s: would catch 30% of what was computed again, needs about 73,116 tokens of space
    60 s: would catch 60% of what was computed again, needs about 146,231 tokens of space
   120 s: would catch 85% of what was computed again, needs about 292,463 tokens of space
   300 s: would catch 96% of what was computed again, needs about 731,157 tokens of space
   600 s: would catch 100% of what was computed again, needs about 1,462,314 tokens of space
The working set is larger than GPU memory and no session dominates: an offload tier keeping evicted blocks 120 s
(about 292,463 tokens of space) would have caught 85% of what was computed again. Or add KV memory.
```

**Cross-checks.** The ledger of the same run: 17,467,322 prompt tokens, 39.3% served from cache, 121 turns
`evicted` (confirmed from KV events). Computed tokens from the stream (10.9M) match the ledger's uncached tokens
(17.47M − 6.86M = 10.61M) within 3%. An independent first-pass script gave the same 87% and 47 s.

**Limits.** Each removal is charged to the session of the next store (by order; the events name no request).
The offload figures are a prediction: E8 (the same run with SGLang's HiCache) measures what a tier really
recovers once restore time is paid. The stress-test memory (200K tokens for four ~73K-token conversations) is
chosen to cause evictions; it is not a production fleet.
