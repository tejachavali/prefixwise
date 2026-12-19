# Run 5: true re-serializations, the canonical hash's own cases, mock: 2026-12-18

Run by Claude in a cloud container (4 CPUs, Linux 6.18 x86_64, Python 3.13.18) on branch
`claude/paper-revision-group1` at fa27603 (Prefixwise 0.19.0; `src/` identical to main at 69b303a). CPU only: e5_scale's
per-session mock cache, no engine, no API calls. Run twice at fa27603 with byte-identical output (an earlier pair
of runs, before "invisible" was split from "missed" below, gave the same verdicts). Every proportion has a 95%
Wilson interval in brackets (percent).

```
python3 experiments/e5_revision/e5_revision.py canonical
python3 -m pytest tests/test_e5_revision.py      # 31 passed
```

**Why this run.** Run 1 found the canonical hash never decisive on E5's traffic: E5's `tool_reserialize` reorders
whole tools, which the multiset of raw hashes already matches. This run injects re-serializations that change
bytes but not content, so the canonical hash has something to do.

**Traffic** (`reser_events`, seed 5): 17 (location, kind) cells x 30 generated conversations x 10 turns = 5,100
requests, 510 injected. The conversations are E5's generated ones. Each also carries, in its system prompt and every
user message, the text ` CONFIG={json schema with "required" and "enum"} END Résumé café, naïve rôle.` (NFC, no
digits, so the masked hash hides nothing in it). Each tool has the same accented words in its description and a
`mode` property with an `enum`. At one random turn (3 to 9) one kind is applied. From then on the client keeps
sending it that way (a serializer changed), so later turns are append-only again.

| kind | tools (one tool) | system prompt (a string) | message (an earlier user message) | body |
|---|---|---|---|---|
| object_key_order | | the system message's keys reversed | the message's keys reversed | |
| key_order (a) | the tool's keys reversed at every depth | the embedded JSON's keys reversed | same | |
| whitespace (b) | (inside the body kind) | the embedded JSON re-indented (`indent=2`) | same | |
| nfd (c) | the description in NFD | the whole text in NFD | same | |
| required (d) | `required` reversed | in the embedded JSON | same | |
| enum (d) | `enum` reversed | in the embedded JSON | same | |
| separators (b) | | | | the whole request written with `indent=2`, `\uXXXX` escapes, other separators, then parsed back with `json.loads` as the edge does |

**Modes.** These are run 1's ablation switch, unchanged (`fingerprints()`, which replaces `Fingerprinter.fingerprint_block` in memory): `full`, `raw` (every hash := raw), `canonical` (every hash := canonical).

**Expected cause, set before the run** (`RESER_EXPECTED`):
- **tools:** `tool_reserialize`, which is its definition.
- **message:** `history_edit`, the taxonomy's only cause for a rewritten earlier message.
- **system prompt:** the taxonomy has **no** cause for a re-serialized system prompt. `volatile_system` claims a date or number changed; `system_edit` claims the wording did. Any change cause there therefore counts as "another cause", and the verdict column shows which one.
- **body:** `none`.

**Scoring** (`reser_outcome`):
- *invisible*: no hash the mode keeps differs between the injected body and the same turn without the injection, and the mock's rendered prompt did not change either. This is the correct outcome for a no-op.
- *missed*: no hash differs but the mock's prompt did (a change the cache saw and the product cannot), or a verdict that is not a change cause.
- *seen, nothing lost*: verdict `none`, with a change cause kept as secondary or the mock prompt unchanged.
- *hashes that differ*: per mode, which of raw, canonical, masked and unspaced differ in any block. This is computed by the product's own `Fingerprinter` on `proxy.extract_blocks`.

## Output (ran)

```
# Run 5: true re-serializations, three fingerprint modes (seed 5, 30 conversations per kind)

5100 requests, 510 injected

## full

0 errors

| location | kind | n | mock prompt changed | hashes that differ | named | as another cause | seen, nothing lost | missed | invisible | verdicts |
|---|---|---:|---|---|---|---|---|---|---|---|
| tools | key_order | 30 | 30/30 | raw 30 | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | tool_reserialize 30 |
| tools | nfd | 30 | 30/30 | raw 30 | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | tool_reserialize 30 |
| tools | required | 30 | 30/30 | raw 30 | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | tool_reserialize 30 |
| tools | enum | 30 | 30/30 | raw,canonical,masked,unspaced 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | tool_catalog_change 30 |
| system | object_key_order | 30 | 0/30 | - 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | none 30 |
| system | key_order | 30 | 30/30 | raw,canonical,masked,unspaced 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | system_edit 30 |
| system | whitespace | 30 | 30/30 | raw,canonical,masked 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | system_edit 30 |
| system | nfd | 30 | 30/30 | raw 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | volatile_system 30 |
| system | required | 30 | 30/30 | raw,canonical,masked,unspaced 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | system_edit 30 |
| system | enum | 30 | 30/30 | raw,canonical,masked,unspaced 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | system_edit 30 |
| message | object_key_order | 30 | 0/30 | raw 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | none 30 |
| message | key_order | 30 | 30/30 | raw,canonical,masked,unspaced 30 | 24/30 [62.7, 90.5] | 0/30 [0.0, 11.4] | 6/30 [9.5, 37.3] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 24, none 6 |
| message | whitespace | 30 | 30/30 | raw,canonical,masked 30 | 23/30 [59.1, 88.2] | 0/30 [0.0, 11.4] | 7/30 [11.8, 40.9] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 23, none 7 |
| message | nfd | 30 | 30/30 | raw 30 | 24/30 [62.7, 90.5] | 0/30 [0.0, 11.4] | 6/30 [9.5, 37.3] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 24, none 6 |
| message | required | 30 | 30/30 | raw,canonical,masked,unspaced 30 | 25/30 [66.4, 92.7] | 0/30 [0.0, 11.4] | 5/30 [7.3, 33.6] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 25, none 5 |
| message | enum | 30 | 30/30 | raw,canonical,masked,unspaced 30 | 21/30 [52.1, 83.3] | 0/30 [0.0, 11.4] | 9/30 [16.7, 47.9] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 21, none 9 |
| body | separators | 30 | 0/30 | - 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | none 30 |

False alarms on append-only turns (a change or waste cause): 0/4080 [0.0, 0.1]

## raw

0 errors

| location | kind | n | mock prompt changed | hashes that differ | named | as another cause | seen, nothing lost | missed | invisible | verdicts |
|---|---|---:|---|---|---|---|---|---|---|---|
| tools | key_order | 30 | 30/30 | raw 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | tool_catalog_change 30 |
| tools | nfd | 30 | 30/30 | raw 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | tool_catalog_change 30 |
| tools | required | 30 | 30/30 | raw 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | tool_catalog_change 30 |
| tools | enum | 30 | 30/30 | raw 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | tool_catalog_change 30 |
| system | object_key_order | 30 | 0/30 | - 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | none 30 |
| system | key_order | 30 | 30/30 | raw 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | system_edit 30 |
| system | whitespace | 30 | 30/30 | raw 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | system_edit 30 |
| system | nfd | 30 | 30/30 | raw 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | system_edit 30 |
| system | required | 30 | 30/30 | raw 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | system_edit 30 |
| system | enum | 30 | 30/30 | raw 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | system_edit 30 |
| message | object_key_order | 30 | 0/30 | raw 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | none 30 |
| message | key_order | 30 | 30/30 | raw 30 | 24/30 [62.7, 90.5] | 0/30 [0.0, 11.4] | 6/30 [9.5, 37.3] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 24, none 6 |
| message | whitespace | 30 | 30/30 | raw 30 | 23/30 [59.1, 88.2] | 0/30 [0.0, 11.4] | 7/30 [11.8, 40.9] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 23, none 7 |
| message | nfd | 30 | 30/30 | raw 30 | 24/30 [62.7, 90.5] | 0/30 [0.0, 11.4] | 6/30 [9.5, 37.3] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 24, none 6 |
| message | required | 30 | 30/30 | raw 30 | 25/30 [66.4, 92.7] | 0/30 [0.0, 11.4] | 5/30 [7.3, 33.6] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 25, none 5 |
| message | enum | 30 | 30/30 | raw 30 | 21/30 [52.1, 83.3] | 0/30 [0.0, 11.4] | 9/30 [16.7, 47.9] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 21, none 9 |
| body | separators | 30 | 0/30 | - 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | none 30 |

False alarms on append-only turns (a change or waste cause): 0/4080 [0.0, 0.1]

## canonical

0 errors

| location | kind | n | mock prompt changed | hashes that differ | named | as another cause | seen, nothing lost | missed | invisible | verdicts |
|---|---|---:|---|---|---|---|---|---|---|---|
| tools | key_order | 30 | 30/30 | - 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | evicted 29, none 1 |
| tools | nfd | 30 | 30/30 | - 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | evicted 29, none 1 |
| tools | required | 30 | 30/30 | - 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | evicted 29, none 1 |
| tools | enum | 30 | 30/30 | canonical 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | tool_catalog_change 30 |
| system | object_key_order | 30 | 0/30 | - 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | none 30 |
| system | key_order | 30 | 30/30 | canonical 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | system_edit 30 |
| system | whitespace | 30 | 30/30 | canonical 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | system_edit 30 |
| system | nfd | 30 | 30/30 | - 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | evicted 30 |
| system | required | 30 | 30/30 | canonical 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | system_edit 30 |
| system | enum | 30 | 30/30 | canonical 30 | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | system_edit 30 |
| message | object_key_order | 30 | 0/30 | - 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | none 30 |
| message | key_order | 30 | 30/30 | canonical 30 | 24/30 [62.7, 90.5] | 0/30 [0.0, 11.4] | 6/30 [9.5, 37.3] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 24, none 6 |
| message | whitespace | 30 | 30/30 | canonical 30 | 23/30 [59.1, 88.2] | 0/30 [0.0, 11.4] | 7/30 [11.8, 40.9] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 23, none 7 |
| message | nfd | 30 | 30/30 | - 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | none 26, evicted 4 |
| message | required | 30 | 30/30 | canonical 30 | 25/30 [66.4, 92.7] | 0/30 [0.0, 11.4] | 5/30 [7.3, 33.6] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 25, none 5 |
| message | enum | 30 | 30/30 | canonical 30 | 21/30 [52.1, 83.3] | 0/30 [0.0, 11.4] | 9/30 [16.7, 47.9] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | history_edit 21, none 9 |
| body | separators | 30 | 0/30 | - 30 | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | none 30 |

False alarms on append-only turns (a change or waste cause): 0/4080 [0.0, 0.1]
```

## Which changes reach which hash (read, then confirmed by the "hashes that differ" column: ran)

- **Separators and indentation between JSON tokens, and `\uXXXX` escapes in strings, never reach any hash.** Every edge parses the
  body first (`proxy.py:3816` `json.loads(self._read_body())`, `asgi.py:257` `json.loads(body)`). The raw hash is
  then `json.dumps` of the *parsed* value (`fingerprint.py:390`), not the bytes on the wire. 30/30 invisible in
  every mode. This is correct: an engine also renders from the parsed request. The same holds for whitespace or
  key order between a tool's JSON tokens, so the canonical hash's "fixed separators" never has work to do on the
  request path.
- **The system message's own key order never reaches any hash.** The system block is the message's `content` only
  (`proxy.py:251`). 30/30 invisible in every mode, and the mock did not change either.
- **Tool key order, tool NFD and a tool's `required` order reach the raw hash only.** The raw hash keeps dict order
  and code points (`fingerprint.py:390`). The canonical hash sorts keys and applies NFC (`fingerprint.py:380-381`),
  and `schema_sets` sorts `required` for tools only (`fingerprint.py:615`, `:341`).
- **`enum` order reaches every hash.** `enum` is kept as a literal on purpose (`fingerprint.py:311-314`: order can
  mean something). So it is a `tool_catalog_change` in every mode, not a re-serialization.
- **Inside a string, NFD reaches the raw hash only, because NFC is applied to the whole canonical text** (`fingerprint.py:381`).
  JSON carried as text (its key order, indentation, `required` or `enum` order) is opaque content: raw, canonical and
  masked all differ. Unspaced is equal only for the re-indent, which gets the `whitespace_only` detail.
- **A message's own key order reaches the raw hash only** (the block is the whole message dict, `proxy.py:254`). The
  mock renders messages with sorted keys, so nothing was lost: 30/30 `none` with `history_edit` kept as secondary.

## Reading (ran)

- **The canonical hash is decisive for tool re-serializations inside a tool.** Key order, NFD in a description and
  `required` order: `full` names `tool_reserialize` 30/30 each [88.6, 100]. `raw` calls all 90 `tool_catalog_change`.
  This is the first E5 traffic on which raw-only and full disagree on a tool kind. It confirms run 2's cosmetic control
  at a larger n and for two more kinds.
- **Canonical-only is worse than raw-only there, not equal to full.** The same 90 tool changes are *invisible* to
  canonical-only while the mock missed: 87 `evicted` and 3 `none`, scored missed. NFD in the system prompt goes
  the same way (30/30 `evicted`). So did NFD in a message: 26 `none`, 4 `evicted`. All 30 of those were
  scored missed, including the 26 `none` (the mock's prompt changed). The canonical hash is useful only *beside*
  raw. Its job is to say "the bytes changed and the content did not", and it needs raw to see the first half.
- **Outside the tools, the canonical hash is never decisive.** For every system and message kind, `raw` and
  `canonical` give the same verdict as `full` or a worse one. In messages, `full`'s verdicts equal `raw`'s row for
  row, because `classifier._same` requires raw equality as well (`classifier.py:350`). In the system prompt,
  `full` differs from `raw` only on NFD, and through the **masked** hash, not the canonical one:
  NFD leaves masked equal, so the verdict is `volatile_system` 30/30, with the evidence "only volatile values
  differ" (`classifier.py:758`). That evidence is false: no date, time or number changed. Raw-only says `system_edit`.
  Both are wrong, because the taxonomy has no cause for a re-serialized system prompt.
- **What the paper and docs say the canonical form catches, against what it decides here:**
  - **Key order:** decides only in tools. In messages, raw decides.
  - **Fixed separators:** decides nothing, because the edge parses the body before any hash.
  - **NFC:** decides in tools. In the system prompt it turns a no-op into `volatile_system` through masked. In messages it decides nothing.
  - **Sorted `required`:** decides in tools.
  - **`enum`:** not normalised, by design.
- Message kinds: 21-25/30 named `history_edit`; the rest `none` with `history_edit` kept as secondary. This is the same
  tolerance effect as run 1: a change near the end of the prompt, within 128 tokens, counts as served-all.
- No false alarm in any mode: 0/4080 [0.0, 0.1].

## What this does not show

- **The injector, the expected causes and the classifier come from the same project, and the cache is a mock.** The mock renders tools with
  `json.dumps` (key order and `\u` escapes kept) and messages with sorted keys. Whether a real engine's chat template
  keeps a tool's key order (a template that sorts keys would make tool key order a no-op) is **unverified** here.
- **The run does not show how often any of these kinds happens in real traffic.**
- **Whitespace inside a tool's own string fields (a description) was not injected.** By the documented design that is
  content (a different prompt), not a re-serialization.
- **Some outcomes are design decisions rather than misses.** `enum` read as `tool_catalog_change` and JSON-in-a-string read as an edit both follow the documented design. A different
  choice of "expected" would move those cells from "another cause" to "named".
