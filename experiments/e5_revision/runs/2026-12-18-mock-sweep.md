# Run 3: threshold sensitivity, mock: 2026-12-18

Run by Claude in a cloud container (4 CPUs, Linux 6.18 x86_64, Python 3.13.18) on branch `claude/paper-revision-group1` at d9cff83 (Prefixwise 0.19.0; `src/` identical to main at 69b303a). CPU only: mock caches, no engine, no API calls. Every proportion has a 95% Wilson interval in brackets (percent). Run at d6b7ae1 and again at d9cff83; the rows for the four other constants are identical between the two, and at d6b7ae1 `half_read` moved both half rules together (since split in two).

```
python3 experiments/e5_revision/e5_revision.py sweep
```

All four traffic sets of runs 1 and 2 (5,004 requests, 759 changes, 3,696 append-only turns), with full
fingerprints and one constant moved at a time, the others at their defaults. Each value is compared with the
default run request by request. A constant is moved in memory for its run (an attribute, or the one line of
the rule recompiled from the product's own source with the literal replaced; `patch_source` asserts the line
occurs exactly once), then restored. Every default row moves 0 verdicts, so the patched code at the default
value behaves the same as the product.

- `retry_window`: rule 9's 60 s (`classifier.classify`).
- `half_read`: the paper's half-read rule, half the shorter of the two prompts (`classify` rule 6, and the
  collector's same test for a request sent before the compared turn finished).
- `own_half`: half of the request's *own* prompt (no previous turn, a new conversation in a lane, an
  earlier point of a conversation: `HIT_SHARE`, `own_read`). The paper does not state it separately.
- `served_all_unit`: the served-all tolerance when no block size is known (`READ_GRANULARITY`, 128). The
  mock has no KV events, so this is the one that applies here.
- `lookback`: Anthropic's 20 positions (`details.LOOKBACK_POSITIONS`, claim at +2).
- `lane_threads`: conversations remembered per lane (`collector.LANE_THREADS`, 64).

```
# Run 3: threshold sensitivity (full fingerprints; one constant moved at a time)

Traffic: e5 1500 requests, pairs 1500 requests, cosmetic 750 requests, capped 1254 requests

## retry_window (default 60)

| value | verdicts changed | details changed | changes named | false alarms | transitions |
|---|---:|---:|---|---|---|
| 15 | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
| 30 | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
| 45 | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
| 60 (default) | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
| 90 | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
| 120 | 2 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | evicted→retry_replay 2 |

## half_read (default 0.5)

| value | verdicts changed | details changed | changes named | false alarms | transitions |
|---|---:|---:|---|---|---|
| 0.3 | 74 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | evicted→none 74 |
| 0.4 | 25 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | evicted→none 25 |
| 0.5 (default) | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
| 0.6 | 7 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | none→evicted 7 |
| 0.7 | 8 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | none→evicted 8 |

## own_half (default 0.5)

| value | verdicts changed | details changed | changes named | false alarms | transitions |
|---|---:|---:|---|---|---|
| 0.3 | 51 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | first_write→none 51 |
| 0.4 | 40 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | first_write→none 40 |
| 0.5 (default) | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
| 0.6 | 55 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | none→first_write 55 |
| 0.7 | 66 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | none→first_write 66 |

## served_all_unit (default 128)

| value | verdicts changed | details changed | changes named | false alarms | transitions |
|---|---:|---:|---|---|---|
| 0 | 25 of 5004 | 0 | 749/759 [97.6, 99.3] | 0/3696 [0.0, 0.1] | none→tool_result_mutation 18; none→history_edit 7 |
| 16 | 25 of 5004 | 0 | 749/759 [97.6, 99.3] | 0/3696 [0.0, 0.1] | none→tool_result_mutation 18; none→history_edit 7 |
| 32 | 25 of 5004 | 0 | 749/759 [97.6, 99.3] | 0/3696 [0.0, 0.1] | none→tool_result_mutation 18; none→history_edit 7 |
| 64 | 25 of 5004 | 0 | 749/759 [97.6, 99.3] | 0/3696 [0.0, 0.1] | none→tool_result_mutation 18; none→history_edit 7 |
| 128 (default) | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
| 256 | 4 of 5004 | 0 | 720/759 [93.1, 96.2] | 0/3696 [0.0, 0.1] | history_edit→none 3; tool_result_mutation→none 1 |

## lookback (default 20)

| value | verdicts changed | details changed | changes named | false alarms | transitions |
|---|---:|---:|---|---|---|
| 10 | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
| 15 | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
| 20 (default) | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
| 25 | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
| 30 | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |

## lane_threads (default 64)

| value | verdicts changed | details changed | changes named | false alarms | transitions |
|---|---:|---:|---|---|---|
| 2 | 325 of 5004 | 0 | 658/759 [84.1, 88.9] | 11/3696 [0.2, 0.5] | evicted→first_write 243; system_edit→first_write 14; volatile_system→first_write 12; tool_catalog_change→first_write 11; evicted→tool_catalog_change 10; tool_reserialize→first_write 9 |
| 4 | 305 of 5004 | 0 | 676/759 [86.6, 91.1] | 11/3696 [0.2, 0.5] | evicted→first_write 241; tool_catalog_change→first_write 10; evicted→tool_catalog_change 10; system_edit→first_write 8; volatile_system→first_write 7; tool_reserialize→first_write 6 |
| 8 | 205 of 5004 | 0 | 700/759 [90.1, 93.9] | 5/3696 [0.1, 0.3] | evicted→first_write 172; evicted→tool_catalog_change 5; tool_catalog_change→first_write 4; none→first_write 4; system_edit→first_write 4; tool_result_mutation→first_write 3 |
| 12 | 8 of 5004 | 0 | 722/759 [93.4, 96.4] | 0/3696 [0.0, 0.1] | evicted→first_write 6; tool_result_mutation→first_write 1; tool_catalog_change→first_write 1 |
| 16 | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
| 64 (default) | 0 of 5004 | 0 | 724/759 [93.7, 96.7] | 0/3696 [0.0, 0.1] | - |
```

Changed verdicts by set: every change is in the capped set, except `served_all_unit`: at 0–64 it moves
E5 20, cosmetic 2, capped 3; at 256 it moves E5 3, cosmetic 1.

## Reading (ran)

- **No constant moves a verdict on E5's own traffic except the served-all tolerance.** At any value from 0 to
  64 tokens, the 20 E5 changes reported as "seen, nothing lost" become named (421 → 441 of 441). That is the
  vLLM table-6 figure, so the mock/vLLM gap in run 1 is this constant alone. At 256, 3 more are absorbed.
  No false alarm appears at any value (0/3,696).
- **Paper vs code (read):** the paper (4.4) gives the tolerance as "a vLLM block of 16 tokens". The code uses
  block + 16 (`GENERATION_TAIL`) = 32 tokens when the engine's events give the block size, and 128 when they
  do not, capped at an eighth of the prefix. The paper (4.1) also says "the last eight conversations of a lane
  are remembered". The code remembers 64 (`PREFIXWISE_LANE_THREADS`), and 8 is only the floor under the
  lane's block budget. Both sentences describe something other than the code that produced table 6.
- **Lane size matters once a session interleaves more conversations than it remembers.** With 12 per session,
  8 (the paper's figure) changes 205 verdicts, names 700/759 instead of 724, and raises 5 false alarms (a
  forgotten conversation compared with another one's turn, named `tool_catalog_change`). At 12 and above,
  almost nothing changes. At 64 nothing in this traffic is forgotten.
- **The two half rules move only verdicts on misses with no change** (`evicted` ↔ `none`, `first_write` ↔
  `none`). They do not move change verdicts or false alarms. Every move is in the capped set, where the mock
  reads partial prefixes shared between conversations.
- **Not exercised (a property of this traffic, not evidence of insensitivity):**
  - `lookback` applies only to Anthropic requests with `cache_control`, and this traffic is OpenAI-shaped
    behind an engine: 0 verdicts and 0 details at every value.
  - `retry_window` moves 2 verdicts, at 120 s only. A resend in this traffic misses only after an eviction,
    and that comes later than 60 s (see run 2).

  An Anthropic-shaped mock with breakpoints, and retries that miss soon after the first request, would be
  needed to test either.

## What this does not show

Sensitivity on generated traffic against mock caches. Which constants matter depends on traffic shape
(conversations per session, retry timing, providers). Real traces, Anthropic traffic and an engine's block
size are not covered.
