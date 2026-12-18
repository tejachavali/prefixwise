# Run 1: fingerprint ablation on E5's generated set, mock: 2026-12-18

Run by Claude in a cloud container (4 CPUs, Linux 6.18 x86_64, Python 3.13.18) on branch `claude/paper-revision-group1` at d9cff83 (Prefixwise 0.19.0; `src/` identical to main at 69b303a). CPU only: mock caches, no engine, no API calls. Every proportion has a 95% Wilson interval in brackets (percent). Run twice (at d6b7ae1 and d9cff83) with identical output.

```
python3 experiments/e5_revision/e5_revision.py ablation
```

Traffic: E5's generated set, seed 1, 150 conversations of 10 turns, change rate 0.35: the same 1,500
requests and 441 injected changes as `e5_scale.py --mock --limit 150 --turns 10 --seed 1` (the `full`
arm reproduces that run's verdicts turn for turn: `tests/test_e5_revision.py::test_e5_set_reproduces_e5_scale_turn_for_turn`).
Mock: e5_scale's per-session prefix cache (16-token blocks, 4 characters a token, no KV events, so no
block size is known and the served-all tolerance is 128 tokens, capped at an eighth of the prefix).
Modes: `full` (the product's three hashes); `raw` (every hash replaced by the raw one); `canonical`
(every hash replaced by the canonical one: no masked hash). The unspaced hash, which decides no cause, is
dropped in both ablations. Applied by replacing `Fingerprinter.fingerprint_block` in memory for the run.

"Seen, nothing lost": verdict `none` with the injected kind kept as a secondary cause (the mock served
the whole reusable prefix to within the tolerance). "Missed": any other verdict that is not a change cause.

```
# Run 1: fingerprint ablation on E5's generated set (seed 1, 150 conversations)

## full

1500 requests, 0 errors

| kind | n | named | as another cause | seen, nothing lost | missed | verdicts |
|---|---:|---|---|---|---|---|
| history_edit | 67 | 62/67 [83.7, 96.8] | 0/67 [0.0, 5.4] | 5/67 [3.2, 16.3] | 0/67 [0.0, 5.4] | history_edit 62, none 5 |
| system_edit | 91 | 91/91 [95.9, 100.0] | 0/91 [0.0, 4.1] | 0/91 [0.0, 4.1] | 0/91 [0.0, 4.1] | system_edit 91 |
| tool_catalog_change | 75 | 75/75 [95.1, 100.0] | 0/75 [0.0, 4.9] | 0/75 [0.0, 4.9] | 0/75 [0.0, 4.9] | tool_catalog_change 75 |
| tool_reserialize | 85 | 85/85 [95.7, 100.0] | 0/85 [0.0, 4.3] | 0/85 [0.0, 4.3] | 0/85 [0.0, 4.3] | tool_reserialize 85 |
| tool_result_mutation | 54 | 39/54 [59.1, 82.4] | 0/54 [0.0, 6.6] | 15/54 [17.6, 40.9] | 0/54 [0.0, 6.6] | none 15, tool_result_mutation 39 |
| volatile_system | 69 | 69/69 [94.7, 100.0] | 0/69 [0.0, 5.3] | 0/69 [0.0, 5.3] | 0/69 [0.0, 5.3] | volatile_system 69 |
| **all** | 441 | 421/441 [93.1, 97.0] | 0/441 [0.0, 0.9] | 20/441 [3.0, 6.9] | 0/441 [0.0, 0.9] | |

False alarms on append-only turns (a change or waste cause): 0/909 [0.0, 0.4]

## raw

1500 requests, 0 errors

| kind | n | named | as another cause | seen, nothing lost | missed | verdicts |
|---|---:|---|---|---|---|---|
| history_edit | 67 | 62/67 [83.7, 96.8] | 0/67 [0.0, 5.4] | 5/67 [3.2, 16.3] | 0/67 [0.0, 5.4] | history_edit 62, none 5 |
| system_edit | 91 | 91/91 [95.9, 100.0] | 0/91 [0.0, 4.1] | 0/91 [0.0, 4.1] | 0/91 [0.0, 4.1] | system_edit 91 |
| tool_catalog_change | 75 | 75/75 [95.1, 100.0] | 0/75 [0.0, 4.9] | 0/75 [0.0, 4.9] | 0/75 [0.0, 4.9] | tool_catalog_change 75 |
| tool_reserialize | 85 | 85/85 [95.7, 100.0] | 0/85 [0.0, 4.3] | 0/85 [0.0, 4.3] | 0/85 [0.0, 4.3] | tool_reserialize 85 |
| tool_result_mutation | 54 | 39/54 [59.1, 82.4] | 0/54 [0.0, 6.6] | 15/54 [17.6, 40.9] | 0/54 [0.0, 6.6] | none 15, tool_result_mutation 39 |
| volatile_system | 69 | 0/69 [0.0, 5.3] | 69/69 [94.7, 100.0] | 0/69 [0.0, 5.3] | 0/69 [0.0, 5.3] | system_edit 69 |
| **all** | 441 | 352/441 [75.8, 83.3] | 69/441 [12.6, 19.3] | 20/441 [3.0, 6.9] | 0/441 [0.0, 0.9] | |

False alarms on append-only turns (a change or waste cause): 0/909 [0.0, 0.4]

## canonical

1500 requests, 0 errors

| kind | n | named | as another cause | seen, nothing lost | missed | verdicts |
|---|---:|---|---|---|---|---|
| history_edit | 67 | 62/67 [83.7, 96.8] | 0/67 [0.0, 5.4] | 5/67 [3.2, 16.3] | 0/67 [0.0, 5.4] | history_edit 62, none 5 |
| system_edit | 91 | 91/91 [95.9, 100.0] | 0/91 [0.0, 4.1] | 0/91 [0.0, 4.1] | 0/91 [0.0, 4.1] | system_edit 91 |
| tool_catalog_change | 75 | 75/75 [95.1, 100.0] | 0/75 [0.0, 4.9] | 0/75 [0.0, 4.9] | 0/75 [0.0, 4.9] | tool_catalog_change 75 |
| tool_reserialize | 85 | 85/85 [95.7, 100.0] | 0/85 [0.0, 4.3] | 0/85 [0.0, 4.3] | 0/85 [0.0, 4.3] | tool_reserialize 85 |
| tool_result_mutation | 54 | 39/54 [59.1, 82.4] | 0/54 [0.0, 6.6] | 15/54 [17.6, 40.9] | 0/54 [0.0, 6.6] | none 15, tool_result_mutation 39 |
| volatile_system | 69 | 0/69 [0.0, 5.3] | 69/69 [94.7, 100.0] | 0/69 [0.0, 5.3] | 0/69 [0.0, 5.3] | system_edit 69 |
| **all** | 441 | 352/441 [75.8, 83.3] | 69/441 [12.6, 19.3] | 20/441 [3.0, 6.9] | 0/441 [0.0, 0.9] | |

False alarms on append-only turns (a change or waste cause): 0/909 [0.0, 0.4]
```

## Reading (ran)

- **The masked hash is what names `volatile_system`.** Without it (raw-only or canonical-only), all 69 of 69
  timestamp changes are named `system_edit` [94.7, 100]. Named overall drops from 421/441 to 352/441. The
  expectation "canonical-only misnames volatile_system" holds.
- **The expectation "raw-only misnames tool_reserialize" does not hold on this set:** 85/85 named in all
  three modes. E5's `tool_reserialize` is a reorder of whole tools. Each tool's raw bytes are unchanged, so the
  multiset of raw hashes already matches. The canonical hash is never decisive on E5's traffic. A key-order
  reserialization *inside* a tool is where it matters: run 2's cosmetic control (raw-only names it
  `tool_catalog_change` 15/15).
- **Next to the paper (section 6.1, table 6):** table 6 reports the generated set as 441/441 named on vLLM; the
  paper quotes the mock only for the section-level baseline. On the mock the same 441 changes give 421 named
  and 20 "seen, nothing lost"
  (15 tool results, 5 history edits near the end of the prompt). The difference is the tolerance: 128
  tokens with no block size known (the mock) against block + 16 with KV events (vLLM). The e5_scale
  README's mock paragraph (80 conversations, 232 changes) is a different, smaller run.
- No false alarm in any mode: 0/909 [0.0, 0.4].

## What this does not show

The ablation is on generated conversations against a mock, with the injector and classifier written by
the same project. It shows which hash decides which of E5's kinds. It does not show how often each kind
occurs in real traffic, or that real tool reserializations are reorders rather than key-order or
whitespace changes.
