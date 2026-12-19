# E5 revision: ablation, harder injections, thresholds, a third-party baseline

Answers four questions a reviewer asks of E5 (the paper's section 6.1): which fingerprint does the work,
what happens on cases harder than one change per turn, how much the fixed constants matter, and how a
tool someone else wrote does on the same requests. CPU only: every run is against a mock cache, never an
engine or a paid API. Product code is not changed. The ablation and the threshold values are applied in
memory by the harness and undone after each run (`fingerprints`, `threshold` in `e5_revision.py`); the
tests check the product's code objects are restored.

```
python3 experiments/e5_revision/e5_revision.py ablation   # run 1
python3 experiments/e5_revision/e5_revision.py hard       # run 2
python3 experiments/e5_revision/e5_revision.py sweep      # run 3
<venv with prefixcash==0.2.1>/bin/python experiments/e5_revision/e5_revision.py baseline   # run 4
python3 experiments/e5_revision/e5_revision.py canonical  # run 5
python3 -m pytest tests/test_e5_revision.py
```

Traffic is drawn in advance from fixed seeds, so every mode and every threshold value sees the same
requests:

- **E5 set** (seed 1): exactly what `e5_scale.py --mock --limit 150 --turns 10 --seed 1` sends (a test
  checks it turn for turn): 1,500 requests, 441 injected changes, against e5_scale's per-session mock.
- **pairs** (seed 2): the 30 ordered pairs of E5's six kinds, 5 conversations each, both changes in one
  turn. Expected: the cause of the change first in prefix order as an engine renders it (system, tools,
  then the conversation by position); in one block, the stronger (a wording edit over a timestamp, a
  catalog change over a reorder). The other change is expected as a secondary cause.
- **cosmetic** (seed 3): a cosmetic and a real change in the same block (system: timestamp + a sentence;
  a tool: keys reordered + description edited; a user message or a tool result: whitespace + an edit), and
  a cosmetic-only control (one tool's keys reordered). 15 each.
- **capped** (seed 4): 120 conversations, 12 to a session, interleaved at random against a shared mock
  cache capped at 100,000 tokens (LRU, whole prompts), with E5's kinds at 8% of turns and the same
  request sent again at 5%.
- **re-serializations** (seed 5): true re-serializations that change bytes but not content (key order,
  whitespace, NFD, reversed `required` / `enum`), in a tool, the system prompt, an earlier message and the
  whole body, 30 conversations each, scored per fingerprint mode; "invisible" (no hash differs and the mock's
  prompt did not change) is told from "missed" (run 5).

## Run 4 mapping (written before the baseline was run)

prefixcash compares the prompt text of consecutive calls in a session word by word and reports the first
diverging word and what it looks like (`dynamic_*` or `high_entropy` for a value, else `content_change`),
plus `cache_miss_despite_shared_prefix` when usage shows no read at all. It has no blocks or sections, so
the section is read from where its reported break falls in the prompt it was given (its own output,
`shared_prefix_words`). Then:

| prefixcash | mapped to |
|---|---|
| no finding | `none` |
| only `cache_miss_despite_shared_prefix` | an unexplained miss (no change cause) |
| break in the system prompt, a dynamic kind | `volatile_system` |
| break in the system prompt, otherwise | `system_edit` |
| break in the tools | right section, kind unresolved (it cannot tell a reorder from a catalog change) |
| break in a user or assistant message | `history_edit` |
| break in a tool message | `tool_result_mutation` |
| a break that falls in no segment (did not occur) | unlocated |

Two inputs, both reported: **as shipped**, the prompt its own LiteLLM callback logs
(`prompt_from_messages`: the messages, no tools); and **with tools**, the system prompt, the tools as JSON,
then the messages, in the order the mock renders them (the most favourable input we could give it).
Scored: named (mapped cause = the injected kind), right section only, `none`, agreement with Prefixwise's
verdict, and change causes given to append-only turns.

Run records (2026-12-18): `runs/2026-12-18-mock-ablation.md` (run 1), `runs/2026-12-18-mock-hard.md`
(run 2), `runs/2026-12-18-mock-sweep.md` (run 3), `runs/2026-12-18-mock-prefixcash.md` (run 4), `runs/2026-12-18-mock-canonical.md` (run 5). The
`unlocated` row was added after the run, for completeness; no request mapped to it.
