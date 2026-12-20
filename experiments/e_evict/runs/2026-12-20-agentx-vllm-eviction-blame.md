# Eviction blame on the AgentX traces under memory pressure (vLLM 0.33.0, 2026-12-20)

**Setup.** The E2 run (`2026-12-20-agentx-vllm-e2.md` on PR #396): one A100 80GB PCIe, vLLM 0.33.0,
Qwen/Qwen3-4B-Instruct-2507, `--block-size 16 --num-gpu-blocks-override 12500` (200,000 KV tokens), KV events in
the "full" report mode, AgentX 1.0.14, 12 traces, concurrency 4, 3,609 s. The stream was recorded from when vLLM
was healthy to the end (39,356 event batches, 655,762 BlockRemoved events, 2.46 GB gzipped; kept privately).
The same traces, memory and load as the SGLang record (`2026-12-20-agentx-sglang-eviction-blame.md`); only the
engine changed.

**Command.** `prefixwise evictions kv_events.jsonl.gz` (branch `claude/eviction-blame`): 2 min 52 s wall clock,
104 MB peak memory, on 4 vCPUs of an AMD EPYC 9D25 with 7.8 GB RAM.

**Output.**

```
10,692,160 prompt tokens computed in 4421 s; 9,320,336 (87%) computed again blocks the engine had evicted.
Evicted blocks were needed again after median 50 s (10% within 14 s, 90% within 139 s).
Who evicted (the session whose blocks came next):
  1ec58414-…: 2,067,536 tokens evicted (20%)
  e62a16ec-…: 1,891,040 tokens evicted (18%)
  a1182f32-…: 1,598,336 tokens evicted (15%)
  db2575d9-…: 1,222,496 tokens evicted (12%)
  9ae0b473-…: 1,033,008 tokens evicted (10%)
Shared prefixes (blocks more than one session used): 2% of evictions.
An offload tier that keeps evicted blocks for a while (a prediction: restoring costs time, measure before relying on it):
    30 s: would catch 29% of what was computed again, needs about 71,201 tokens of space
    60 s: would catch 60% of what was computed again, needs about 142,401 tokens of space
   120 s: would catch 86% of what was computed again, needs about 284,802 tokens of space
   300 s: would catch 96% of what was computed again, needs about 712,005 tokens of space
   600 s: would catch 100% of what was computed again, needs about 1,424,010 tokens of space
The working set is larger than GPU memory and no session dominates: an offload tier keeping evicted blocks 120 s
(about 284,802 tokens of space) would have caught 86% of what was computed again. Or add KV memory.
```

**Against SGLang (same traffic).**

| | SGLang 0.5.23 | vLLM 0.33.0 |
|---|---:|---:|
| Computed tokens | 10,901,378 | 10,692,160 |
| Computed again after eviction | 87% | 87% |
| Reuse time p10 / p50 / p90 | 14 / 47 / 165 s | 14 / 50 / 139 s |
| 120 s offload: catches / space | 85% / 292,463 | 86% / 284,802 |
| Top evicting session | 22% | 20% |
| Evictions hitting shared prefixes | not reported | 2% |
| Command time / peak memory | 22 s / ~1.0 GB | 172 s / 104 MB |

The two engines evict by different policies and report events differently (SGLang batches removals, page size
1; vLLM sends one event per removed 16-token block), yet the loss and the recommendation agree within a few
points: here the traffic's working set, not the engine, decides what is lost. Cross-check: computed tokens
from the stream (10.69M) against the ledger's uncached tokens (17,072,867 − 6,611,216 = 10.46M), within 2.2%.
Memory follows distinct blocks (SGLang's page size of 1 makes ~16 times more of them); time follows events.

**Limits.** As in the SGLang record: removals are charged by order, and the offload figures are a prediction
for E8 to measure.
