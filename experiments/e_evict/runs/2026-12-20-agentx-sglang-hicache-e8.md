# E8: does the offload tier eviction blame recommends recover what it predicts? (SGLang HiCache, 2026-12-20)

**Question.** `prefixwise evictions` on the SGLang pressure run (`2026-12-20-agentx-sglang-eviction-blame.md`)
said an offload tier keeping evicted blocks 120 s, about 292K tokens of space, would have caught 85% of what
the engine computed again. Does a real tier of that size?

**Setup.** As the SGLang pressure run (A100 80GB PCIe, SGLang 0.5.23, Qwen/Qwen3-4B-Instruct-2507,
`--max-total-tokens 200000`, page size 1, AgentX 1.0.14, 12 traces, concurrency 4) plus
`--enable-hierarchical-cache --hicache-ratio 1.5` (write-through, kernel I/O, page-first layout). SGLang's log:
"Allocating kv hierarchical KV host pool: 300001 tokens, 44.24 GB host memory", `hicache_attached=True`.
Prefixwise at 2a2f570 (PR #396). One run; a different pod of the same GPU class. Run by Muse; the numbers below
were re-checked here from the run's ledger.

**Result (ledger, warmup included in both runs).**

| | No tier (2f861b9 run) | HiCache, 300K-token host pool |
|---|---:|---:|
| Requests | 248 | 338 |
| Prompt tokens | 18,241,430 | 26,540,631 |
| Served from cache | 37.4% | 78.4% |
| Evicted turns (tier missed too) | 140 | 47 |
| Turns restored from host | — | 127 |
| Avoidable (`history_edit`) | 0 | 59,519 tokens (0.2%), 3 turns |

**Same work.** The first 248 requests of the tier run carry 18,172,258 prompt tokens over the same 16
sessions (0.4% from the baseline's 18,241,430). Uncached tokens: 11,425,220 → 3,889,468 (−66%); uncached on
evicted turns: 10,097,404 → 2,218,043 (**−78%**, against the 85% predicted).

**AgentX's own export (profiling phase only, from Muse's analysis, not re-checked here).** 204 → 294 requests
completed in the hour (+44%); time to first token p50 37.2 s → 7.1 s, p95 110.8 s → 95.6 s; GPU board energy
per request 1.43 → 0.93 Wh (host power not measured).

**Prediction score.**
- The tool's figure read as the host pool's size held: a 300K-token pool caught 78% where it predicted 85% for
  292K. The shortfall fits a closed loop: faster turns sent sessions deeper, and the run's own recording asks
  for ~381K for the same hold.
- The prediction written before the run did not hold. It assumed write-through leaves the host pool minus GPU
  memory (here 100K tokens) for evicted blocks, and predicted ~40% caught and ~60% from cache; the run got 78%
  and 78%. Read the tool's space figure as the host pool size, not as space on top of GPU memory, until the
  second size (ratio 2.5) shows where the curve flattens.

**Open.** Restored turns waited a median 32.4 s for the first token against 0.6 s for GPU hits (n = 119 and
130, matched to AgentX's export by exact usage), while moving a median 56K tokens (~7.7 GB) over PCIe should
take well under a second: most of the wait looks like queueing, which a scheduling policy might recover; this
run cannot separate the two. The 3 `history_edit` turns are edits that sat behind evictions before (cost
nothing more then); with the prefix kept, the edit is the binding cause again. Ratio 2.5 timed out at startup
(20-minute health wait; no requests served) and needs a rerun. `evictions` on a tier run counts restored blocks
as computed (it says so): use the ledger.
