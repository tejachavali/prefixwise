# Run 4: prefixcash on the same request bodies, mock: 2026-12-18

Run by Claude in a cloud container (4 CPUs, Linux 6.18 x86_64, Python 3.13.18) on branch `claude/paper-revision-group1` at d9cff83 (Prefixwise 0.19.0; `src/` identical to main at 69b303a). CPU only: mock caches, no engine, no API calls. Every proportion has a 95% Wilson interval in brackets (percent). Run twice (at d6b7ae1 and d9cff83) with identical output.

```
python3 -m venv <scratch>/pcenv && <scratch>/pcenv/bin/pip install prefixcash==0.2.1   # click 8.5.1, rich 15.0.0, textual 1.0.0
<scratch>/pcenv/bin/python experiments/e5_revision/e5_revision.py baseline
```

**Checks before running (read):** prefixcash 0.2.1 is the current release on PyPI (releases 0.2.0 and 0.2.1,
checked 2026-12-18), the version the paper cites. Licence MIT (the wheel's `licenses/LICENSE`, and the PyPI
classifier). It runs offline: pure Python, and no network calls in its diagnosis path (`diagnose/`,
`integrations/importers.py`, read). Its documented input is a JSONL log of calls with usage and either
`messages` or a `prompt` (`diagnose_log`), which is what the harness writes from the saved request bodies,
with the usage the mock returned. Its LiteLLM callback logs `prompt_from_messages(messages)`, which drops the
`tools` field.

**Mapping**, committed in d6b7ae1 before the baseline was first run: see the README ("Run 4 mapping").
prefixcash reports, per consecutive pair of calls in a session, the first diverging word and what the next 6
words look like: a dynamic value (`dynamic_*`, `high_entropy`), otherwise `content_change`. The section is
read from where its break falls in the prompt it was given. Two inputs: **as shipped** (its own rendering of
the messages) and **with tools** (system, tools as JSON, messages: the mock's order, the most favourable input).
Same traffic as runs 1 and 2: E5's set, pairs, cosmetic and capped. "Agrees with Prefixwise" compares the
mapped verdict with Prefixwise's on the same request.

```
# Run 4: prefixcash 0.2.1 on the same request bodies

## e5/as shipped

| kind | n | prefixcash names it | right section only (tools) | prefixcash: none | agrees with Prefixwise |
|---|---:|---|---|---|---|
| history_edit | 67 | 67/67 [94.6, 100.0] | 0/67 [0.0, 5.4] | 0/67 [0.0, 5.4] | 62/67 [83.7, 96.8] |
| system_edit | 91 | 91/91 [95.9, 100.0] | 0/91 [0.0, 4.1] | 0/91 [0.0, 4.1] | 91/91 [95.9, 100.0] |
| tool_catalog_change | 75 | 0/75 [0.0, 4.9] | 0/75 [0.0, 4.9] | 75/75 [95.1, 100.0] | 0/75 [0.0, 4.9] |
| tool_reserialize | 85 | 0/85 [0.0, 4.3] | 0/85 [0.0, 4.3] | 85/85 [95.7, 100.0] | 0/85 [0.0, 4.3] |
| tool_result_mutation | 54 | 54/54 [93.4, 100.0] | 0/54 [0.0, 6.6] | 0/54 [0.0, 6.6] | 39/54 [59.1, 82.4] |
| volatile_system | 69 | 69/69 [94.7, 100.0] | 0/69 [0.0, 5.3] | 0/69 [0.0, 5.3] | 69/69 [94.7, 100.0] |

Append-only turns given a change cause: 0/909 [0.0, 0.4]; given only cache_miss_despite_shared_prefix: 0/909 [0.0, 0.4]

## e5/with tools

| kind | n | prefixcash names it | right section only (tools) | prefixcash: none | agrees with Prefixwise |
|---|---:|---|---|---|---|
| history_edit | 67 | 67/67 [94.6, 100.0] | 0/67 [0.0, 5.4] | 0/67 [0.0, 5.4] | 62/67 [83.7, 96.8] |
| system_edit | 91 | 91/91 [95.9, 100.0] | 0/91 [0.0, 4.1] | 0/91 [0.0, 4.1] | 91/91 [95.9, 100.0] |
| tool_catalog_change | 75 | 0/75 [0.0, 4.9] | 75/75 [95.1, 100.0] | 0/75 [0.0, 4.9] | 0/75 [0.0, 4.9] |
| tool_reserialize | 85 | 0/85 [0.0, 4.3] | 85/85 [95.7, 100.0] | 0/85 [0.0, 4.3] | 0/85 [0.0, 4.3] |
| tool_result_mutation | 54 | 54/54 [93.4, 100.0] | 0/54 [0.0, 6.6] | 0/54 [0.0, 6.6] | 39/54 [59.1, 82.4] |
| volatile_system | 69 | 69/69 [94.7, 100.0] | 0/69 [0.0, 5.3] | 0/69 [0.0, 5.3] | 69/69 [94.7, 100.0] |

Append-only turns given a change cause: 0/909 [0.0, 0.4]; given only cache_miss_despite_shared_prefix: 0/909 [0.0, 0.4]

## pairs/as shipped

| kind | n | prefixcash names it | right section only (tools) | prefixcash: none | agrees with Prefixwise |
|---|---:|---|---|---|---|
| history_edit | 6 | 6/6 [61.0, 100.0] | 0/6 [0.0, 39.0] | 0/6 [0.0, 39.0] | 6/6 [61.0, 100.0] |
| system_edit | 50 | 50/50 [92.9, 100.0] | 0/50 [0.0, 7.1] | 0/50 [0.0, 7.1] | 46/50 [81.2, 96.8] |
| tool_catalog_change | 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 10/30 [19.2, 51.2] | 0/30 [0.0, 11.4] |
| tool_reserialize | 20 | 0/20 [0.0, 16.1] | 0/20 [0.0, 16.1] | 0/20 [0.0, 16.1] | 0/20 [0.0, 16.1] |
| tool_result_mutation | 4 | 4/4 [51.0, 100.0] | 0/4 [0.0, 49.0] | 0/4 [0.0, 49.0] | 4/4 [51.0, 100.0] |
| volatile_system | 40 | 40/40 [91.2, 100.0] | 0/40 [0.0, 8.8] | 0/40 [0.0, 8.8] | 40/40 [91.2, 100.0] |

Append-only turns given a change cause: 0/1200 [0.0, 0.3]; given only cache_miss_despite_shared_prefix: 0/1200 [0.0, 0.3]

## pairs/with tools

| kind | n | prefixcash names it | right section only (tools) | prefixcash: none | agrees with Prefixwise |
|---|---:|---|---|---|---|
| history_edit | 6 | 6/6 [61.0, 100.0] | 0/6 [0.0, 39.0] | 0/6 [0.0, 39.0] | 6/6 [61.0, 100.0] |
| system_edit | 50 | 50/50 [92.9, 100.0] | 0/50 [0.0, 7.1] | 0/50 [0.0, 7.1] | 46/50 [81.2, 96.8] |
| tool_catalog_change | 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] |
| tool_reserialize | 20 | 0/20 [0.0, 16.1] | 20/20 [83.9, 100.0] | 0/20 [0.0, 16.1] | 0/20 [0.0, 16.1] |
| tool_result_mutation | 4 | 4/4 [51.0, 100.0] | 0/4 [0.0, 49.0] | 0/4 [0.0, 49.0] | 4/4 [51.0, 100.0] |
| volatile_system | 40 | 40/40 [91.2, 100.0] | 0/40 [0.0, 8.8] | 0/40 [0.0, 8.8] | 40/40 [91.2, 100.0] |

Append-only turns given a change cause: 0/1200 [0.0, 0.3]; given only cache_miss_despite_shared_prefix: 0/1200 [0.0, 0.3]

## cosmetic/as shipped

| kind | n | prefixcash names it | right section only (tools) | prefixcash: none | agrees with Prefixwise |
|---|---:|---|---|---|---|
| history_edit | 15 | 15/15 [79.6, 100.0] | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] | 13/15 [62.1, 96.3] |
| system_edit | 15 | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] |
| tool_catalog_change | 15 | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] | 15/15 [79.6, 100.0] | 0/15 [0.0, 20.4] |
| tool_reserialize | 15 | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] | 15/15 [79.6, 100.0] | 0/15 [0.0, 20.4] |
| tool_result_mutation | 15 | 15/15 [79.6, 100.0] | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] | 15/15 [79.6, 100.0] |

Append-only turns given a change cause: 0/600 [0.0, 0.6]; given only cache_miss_despite_shared_prefix: 0/600 [0.0, 0.6]

## cosmetic/with tools

| kind | n | prefixcash names it | right section only (tools) | prefixcash: none | agrees with Prefixwise |
|---|---:|---|---|---|---|
| history_edit | 15 | 15/15 [79.6, 100.0] | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] | 13/15 [62.1, 96.3] |
| system_edit | 15 | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] |
| tool_catalog_change | 15 | 0/15 [0.0, 20.4] | 15/15 [79.6, 100.0] | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] |
| tool_reserialize | 15 | 0/15 [0.0, 20.4] | 15/15 [79.6, 100.0] | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] |
| tool_result_mutation | 15 | 15/15 [79.6, 100.0] | 0/15 [0.0, 20.4] | 0/15 [0.0, 20.4] | 15/15 [79.6, 100.0] |

Append-only turns given a change cause: 0/600 [0.0, 0.6]; given only cache_miss_despite_shared_prefix: 0/600 [0.0, 0.6]

## capped/as shipped

| kind | n | prefixcash names it | right section only (tools) | prefixcash: none | agrees with Prefixwise |
|---|---:|---|---|---|---|
| history_edit | 11 | 0/11 [0.0, 25.9] | 0/11 [0.0, 25.9] | 0/11 [0.0, 25.9] | 0/11 [0.0, 25.9] |
| system_edit | 18 | 18/18 [82.4, 100.0] | 0/18 [0.0, 17.6] | 0/18 [0.0, 17.6] | 18/18 [82.4, 100.0] |
| tool_catalog_change | 22 | 0/22 [0.0, 14.9] | 0/22 [0.0, 14.9] | 0/22 [0.0, 14.9] | 0/22 [0.0, 14.9] |
| tool_reserialize | 14 | 0/14 [0.0, 21.5] | 0/14 [0.0, 21.5] | 3/14 [7.6, 47.6] | 0/14 [0.0, 21.5] |
| tool_result_mutation | 11 | 1/11 [1.6, 37.7] | 0/11 [0.0, 25.9] | 0/11 [0.0, 25.9] | 0/11 [0.0, 25.9] |
| volatile_system | 17 | 6/17 [17.3, 58.7] | 0/17 [0.0, 18.4] | 0/17 [0.0, 18.4] | 6/17 [17.3, 58.7] |

Append-only turns given a change cause: 862/987 [85.1, 89.3]; given only cache_miss_despite_shared_prefix: 0/987 [0.0, 0.4]

## capped/with tools

| kind | n | prefixcash names it | right section only (tools) | prefixcash: none | agrees with Prefixwise |
|---|---:|---|---|---|---|
| history_edit | 11 | 0/11 [0.0, 25.9] | 0/11 [0.0, 25.9] | 0/11 [0.0, 25.9] | 0/11 [0.0, 25.9] |
| system_edit | 18 | 18/18 [82.4, 100.0] | 0/18 [0.0, 17.6] | 0/18 [0.0, 17.6] | 18/18 [82.4, 100.0] |
| tool_catalog_change | 22 | 0/22 [0.0, 14.9] | 0/22 [0.0, 14.9] | 0/22 [0.0, 14.9] | 0/22 [0.0, 14.9] |
| tool_reserialize | 14 | 0/14 [0.0, 21.5] | 3/14 [7.6, 47.6] | 0/14 [0.0, 21.5] | 0/14 [0.0, 21.5] |
| tool_result_mutation | 11 | 1/11 [1.6, 37.7] | 1/11 [1.6, 37.7] | 0/11 [0.0, 25.9] | 0/11 [0.0, 25.9] |
| volatile_system | 17 | 6/17 [17.3, 58.7] | 0/17 [0.0, 18.4] | 0/17 [0.0, 18.4] | 6/17 [17.3, 58.7] |

Append-only turns given a change cause: 862/987 [85.1, 89.3]; given only cache_miss_despite_shared_prefix: 0/987 [0.0, 0.4]
```

Where prefixcash's mapped verdict was not the injected kind (from the saved per-request results):

- e5, with tools: tool_catalog_change → right section only 75, tool_reserialize → right section only 85.
- pairs, as shipped: the tools change is invisible, so the other change of the pair is named (40), or nothing (10).
- cosmetic, with tools: timestamp + inserted sentence → `volatile_system` 15 (its 6-word window after the break
  finds the timestamp; its own rule reports `content_change` only when no dynamic value is found);
  tool kinds → right section only 30.
- capped, with tools: append-only turns given a change cause 862 of 987 (`system_edit` 461, `volatile_system` 378,
  tools 23). A session here holds 12 interleaved conversations, and prefixcash compares each call with the
  session's previous call, whichever conversation that was.

## Reading (ran)

- **On E5's own traffic, a word-level diff names 4 of the 6 kinds exactly**, given the tools:
  volatile_system 69/69, system_edit 91/91, history_edit 67/67, tool_result_mutation 54/54 (each [≥93.4, 100]).
  On history_edit and tool_result_mutation it names *more* than Prefixwise (67 vs 62, 54 vs 39), because it
  does not weigh the edit against usage. Prefixwise says `none` (seen, nothing lost) when the cache served the
  whole prefix. This weakens the paper's implicit case that E5's six kinds need three fingerprints.
  On this synthetic traffic only the tools kinds do: prefixcash puts all 160 in the right section but cannot
  tell a reorder (waste) from a catalog change (not waste). As shipped it never sees tools (160/160 `none`).
- **Where it fails, it fails for structural reasons, not tuning:**
  - no tools in what it logs;
  - no reorder vs. catalog distinction;
  - a timestamp near a real edit wins (0/15 system_edit on the cosmetic set);
  - one sequence per session, so interleaved conversations raise false alarms on 862/987 [85.1, 89.3]
    append-only turns, against Prefixwise's 0/987.
- **No false alarms on single-conversation sessions:** 0/909, 0/1,200 and 0/600.
- The paper's related work says prefixcash's documentation shows "no published evaluation of the verdicts".
  This is now one, on the paper's own traffic: a revision should report it, including the kinds where the
  simpler tool does as well.

## What this does not show

prefixcash was built for logs of hosted-API calls. It was not tuned for this traffic, and the mapping from
its word-level findings to six causes is ours. A different mapping would move the tools row (e.g. calling every
tools break a reorder would score 85/160 on E5). Its other features (hit-rate measurement, fix replay) are not
evaluated. Same mock and generated traffic caveats as runs 1 and 2.
