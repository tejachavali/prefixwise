# AgentX pressure run on vLLM: an edit behind an eviction (E2, PR #396, 2026-12-20)

**Setup.** One A100 80GB PCIe (RunPod). vLLM 0.33.0, Qwen/Qwen3-4B-Instruct-2507, `--block-size 16
--num-gpu-blocks-override 12500` (KV pool 200,000 tokens), KV events on `tcp://127.0.0.1:5557`, Prefixwise at
2f861b9 (this branch before the capacity-loss commit) in front. AgentX harness 1.0.14 (aiperf) on
`semianalysisai/cc-traces-weka-062126` (Apache-2.0): 12 traces, concurrency 4, `--max-context-length 191808`,
3,609 s. The same setup as the SGLang reruns, with only the engine changed.

**Result (from the run's ledger).**

| cause | turns | prompt tokens | served from cache | avoidable |
|---|---:|---:|---:|---:|
| evicted (confirmed by the removed block) | 120 | 10,142,850 | 1,068,272 | 0 |
| none | 99 | 6,228,327 | 5,542,928 | 0 |
| first_write | 15 | 701,690 | 16 | 0 |
| failed (client disconnected) | 1 | 0 | 0 | 0 |

234 requests, 17,072,867 prompt tokens, 38.7% from cache (AgentX's theoretical prefix hit: 95.90%). No
`history_edit` and no avoidable tokens; 10 of the 120 evictions had an edit after them that cost nothing more
(the `EvictedAhead` verdict). Evicted turns computed 9,074,578 tokens, 53% of prompt tokens: capacity, not
prompt waste. All 120 evictions carry the confirming evidence; vLLM's own log mentions eviction 0 times.

**Against SGLang (same traces and pool, 2f861b9).** 248 requests, 37.4% from cache, 140 evicted (60% of
follow-ups), 11 edits behind an eviction, 0 avoidable. The verdict holds on both engines.

**KV-event volume.** vLLM sent 39,356 event batches in the hour against SGLang's 1,558: one BlockRemoved per
block (655,762) where SGLang batches them (median 8,192 hashes per event), and 76.0M stored hashes against
10.9M, which the "full" report mode explains in part (it reports reused blocks as stored too). Recorded as
base64 in JSONL, 2.46 GB gzipped against 214 MB. Counts from the run operator's parse of the stream, not
re-checked here.

**Deviation.** The two Python version gates ran just after AgentX started; both printed `0.33.0` and
`2f861b9 OK`, and the startup lines and CHECK 1 had passed before it. The venv was installed on the container
disk after the network volume failed with a stale file handle; nothing measured runs from it.
