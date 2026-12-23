# Specs: `prefixwise check` and `prefixwise serve --optimize`

Status: `prefixwise check` **built** (0.9, 2026-11-08, as amended below); `--optimize` **built** (0.10.5: the flag and the proven set, and `auto_breakpoints`, proven by E4 live on 2026-11-09 and in the set since; section 2.3 still proposed). Both keep the core guarantee: the prompt itself is
never stored or sent anywhere; only block hashes, counts and Prefixwise's verdicts are.

## 1. `prefixwise check`: a CI gate for cache regressions

**Built as amended (2026-11-08 review):**
- Default `--fail-on` is `tool_reserialize,volatile_system,breakpoint_misplaced,tool_result_mutation`
  (mutating an earlier turn's tool output is always a code bug); `--strict` adds `history_edit`,
  `system_edit`, `param_rendered`, which a scenario that edits history or switches a parameter on
  purpose will trip, so they are not default.
- `--allow FILE` keys on `(scenario, cause, divergence_role)`, not session and turn (test session
  ids change run to run). The scenario is `X-Prefixwise-Session-Id` when the agent sends one; under
  pytest the bundled plugin (`prefixwise.pytest_plugin`, a `pytest11` entry point, inert unless
  `PREFIXWISE_CHECK` and `PREFIXWISE_URL` are set) posts each test's node id to
  `POST /api/v1/check/scenario`, so requests without a session id are recorded under the test.
- The baseline is a small JSON summary, not a ledger on the CI runner: `prefixwise export
  --baseline` writes `.prefixwise-baseline.json` (per model `turns_per_month`,
  `eligible_turns_per_month`, `mean_reusable_tokens`; counts only), and `check` auto-detects it in
  the working directory when `--baseline` is not given.
- The projection's denominator is eligible turns: `affected eligible turns / eligible turns in the
  run` (first turns excluded) x the baseline's `eligible_turns_per_month` x `mean_reusable_tokens` x
  `PriceTable.miss_rate`; first turns and model switches are not eligible (the rate a miss pays above a hit per token). Without a baseline, tokens.
- **Multi-turn mock driver.** An agent test that runs one turn tests nothing (`first_write`). The
  mock answers a user turn that offers tools with a call to the first function tool (arguments are
  placeholders by type for the schema's required properties; Anthropic `tool_use`, chat
  `tool_calls`, Responses `function_call`, streamed too), so the loop runs a second turn, the one
  the gate judges; the turn after a tool call gets text, however the agent rendered the result (a
  plain user message included), so one tool call at a time and never a loop the mock drives.
  `tool_choice` is honoured (none: no call; a forced tool: that one). The agent has to accept
  placeholder arguments. A run with no turn that had a previous turn warns: `0 cache-eligible
  multi-turn sequences observed`.
- **Sub-second clocks.** Against a fast mock, turn 1 and turn 2 are milliseconds apart, so a
  per-second timestamp never changes. `check` holds each conversation's first mock response for
  `--first-turn-delay` seconds (1.1) so `int(time.time())` and `%S` stamps do change; a date or
  time the fingerprinter's masks find in a system prompt that did not change within the run is a
  `WARN` naming the scenario (a per-minute or per-day stamp would cost a miss per change in
  production; a fixed cutoff date is to be ignored).
- Exit codes: 2 when a gated cause is found and not allowed, else 1 when the command exited
  non-zero or no request got a verdict (the gate checked nothing; `--allow-empty` makes that a
  pass), else 0. With `--json` the command's own stdout goes to stderr so stdout is the report.
- The Action pins the version from its own tag (`@v0.10.0` installs `prefixwise==0.10.0`; a moving
  `@v0.10` installs the latest).

**Problem.** The costly cache regressions are code changes: a tool list built from a set (order
drifts, `tool_reserialize`), a timestamp added to the system prompt (`volatile_system`), a
`cache_control` marker moved or dropped (`breakpoint_misplaced`). They pass every functional test
and show up weeks later on the bill.

**What exists.** `prefixwise explain FILE... --fail-on-waste` already exits 2 on waste in saved
request bodies (`cli.py:501`). `prefixwise run --mock -- <cmd>` already runs any agent against a
mock provider and classifies every turn. Every ledger row already has `divergence_role` and
`divergence_index` (the first changed block). `check` packages these as a gate.

**Command.**

```bash
prefixwise check -- pytest tests/agent_scenarios   # run the agent's scenarios through a mock proxy
prefixwise check --bodies runs/*.jsonl             # or judge saved trajectories (explain's format)
```

| option | meaning |
|---|---|
| `--fail-on CAUSES` | default `tool_reserialize,volatile_system,breakpoint_misplaced`; any cause name |
| `--allow FILE` | known, accepted findings (session, turn, cause), so a gate can be adopted on old code |
| `--baseline LEDGER` | a production ledger, for the dollar projection below |
| `--json` | machine-readable report |

**How it works.** Within one run, each turn is compared with the previous turn of its own
conversation, exactly as in production, so a regression shows up as a cause **inside a single
run**: no comparison with the base branch, and no prompt stored between runs. The mock provider
returns synthetic usage; the three gated causes are decided from the request alone (block hashes,
markers), so they do not depend on it.

**Output** (one line per finding, then a total):

```
FAIL tool_reserialize  scenario=refactor_task turn=3  first changed block: tools[2]
     the same tools were sent in a different order (canonical hashes equal, raw bytes differ)
     projected: ~$1,940/month (prod: 412k turns/month on claude-sonnet-5-5, 18% of turns affected)
     fix: send tools in a fixed order; or prefixwise serve --fix canonical_tools (proven)
```

**Dollar projection** (an estimate, labelled as one): with `--baseline`,
`affected share of turns in the run x production turns per month on that model x mean reusable
prefix tokens per turn x (rate paid for those tokens on a miss, the cache-write rate where they are written again - cache-read price)`, from `pricing.py` and the ledger. Without
a baseline, report tokens only. Never invent a price (the pricing rule).

**Exit codes:** 0 pass, 2 a gated cause found (not in `--allow`), 1 the run itself failed or no
request got a verdict (unless `--allow-empty`).

**GitHub Action** (composite, in this repo as `action.yml`):

```yaml
- uses: tejachavali/prefixwise@v0.10
  with:
    command: pytest tests/agent_scenarios
    fail-on: tool_reserialize,volatile_system,breakpoint_misplaced
```

It installs the pinned version, runs `prefixwise check`, writes the report to the job summary, annotates the
failing tests and keeps one pull request comment.

**The pull request comment (v1, 2026-12-22, `tools/action_comment.py`):**
- One comment, found by its marker and by its author (`github-actions[bot]`), updated in place. No pull request, or no
  permission: the job summary only. It never changes the job's result.
- Verdict: a regression is a cause on more turns of a scenario than its own growth explains, when both
  runs are complete and the mock refused as many requests in each. A turn has one cause, so a
  cause that another could be hiding is neither new nor gone. Anything less certain is "not determined", with the
  reason listed; an incomplete run is never a pass.
- Dollars only from the production baseline (the mock's token counts are placeholders). The cost table needs both runs
  complete, the same scenarios with the same turns on the same models in the same order, and a price for every model.
  A partial figure is `-`.
- The comment is its own step, so the step that runs the pull request's code does not hold the token.
- The job's result is `prefixwise check`'s exit code by default. `fail-on: never`, set by hand, makes the check pass
  whatever it finds.
- Seams tested: `prefixwise check --json`, the script against a stand-in for GitHub's comments API, and the Action's
  step run in bash.

**Tests.** Scenario pairs that must fail (tools from a set, a date in the system prompt, a marker
removed) and must pass (append-only turns, a legitimate tool added); the allow-list; exit codes;
a run that crashes is exit 1, never a pass.

## 2. `prefixwise serve --optimize`: opt-in auto-heal

**Contract** (as for today's `--fix canonical_tools`, `fixes.py`): off by default; each transform
is named, applied only when asked, recorded in the row's `fixes` column and in an
`X-Prefixwise-Fixes` response header; never applied by `prefixwise.wrap` or the LiteLLM callback
(they record what was already sent); undone on the spot if the provider rejects the request; and
shipped as "proven" only after an E4 replay shows realised savings of at least half the
prediction with task success flat. `--optimize` turns on the proven set; `--fix NAME` stays for
each one.

### 2.1 Canonical tools: exists, proven

`canonical_tools` sorts tools by name and every key inside them. It eliminates
`tool_reserialize`; E4 (2026-11-06) realised 99.9% (Anthropic) and 97.5% (vLLM) of the predicted
savings with task success flat. It is the first member of `--optimize` (`PROVEN_FIXES`, `fixes.py`;
`prefixwise serve --optimize`, `prefixwise run --optimize`, `PREFIXWISE_OPTIMIZE=1` for the
middleware, or `optimize` in any fix list).

*Not* extended to the other JSON a client sends (`tool_choice`, `response_format`, `text.format`):
the provider parses those into a structure, so wrapper key order never reaches the rendered prompt,
and the one order that does reach it, a schema's `properties` (OpenAI emits keys in that order),
is the one a rewrite must not touch. Prefixwise's own comparison agrees: a parameter is recorded as
a digest of its canonical JSON (`param_fingerprint`), so a key reorder is no change and no cause
would ever recommend such a fix. Built then dropped on these grounds on 2026-11-09.

### 2.2 Automatic `cache_control` placement: not lossless for the bill (built 0.10.5, proven 2026-11-09)

Adding or moving a breakpoint changes what the user pays: a 5-minute cache write costs 1.25x
input, a 1-hour write 2x, and a write pays off only if it is read about 1.4 times
(`reuse_adjusted_reads`, `ledger.py`). So this is an opt-in policy, not a silent rewrite:

- Only for Anthropic requests that carry **no** marker (the client's own markers are never moved),
  at most 4 in total (the API's limit).
- Place them where agents reuse: the end of tools + system (shared by every turn), and the latest
  user turn (the rolling conversation point); a third before long tool-result runs when a turn is
  more than 20 blocks past the previous marker (the case `lookback_exceeded` detects).
- Only when the prefix is above the model's minimum cacheable size and the session has had at
  least one earlier turn within the TTL (a one-shot request would pay for a write it never reads).
- Records the predicted break-even and, after the session, the realised reads, so `prefixwise
  fixes` can show whether the policy paid.

As built (`auto_breakpoints`, `fixes.py`; applied in `PrefixwiseProxy.prepare`), with three
corrections to the plan above. Marker 1 goes on the last **system** block, which covers the tools
before it (on the last tool only when there is no system): a marker on the last tool would leave
the system prompt uncached. Marker 2 goes on the last block of the last message. Marker 3 goes on
the last block of the previous user turn, where the previous request's marker 2 sat, and only when
more than 20 blocks follow it; that is what lets Anthropic's lookback find the earlier entry. The
"earlier turn within the TTL" guard is keyed on the edge's own `prefix_seen` map (the same tools
and system prompt completed on this edge within the TTL, from this session or another), because
with a remote collector the edge has no session history; a new session whose prefix another
session just wrote gets markers from its first turn. The minimum-prefix guard estimates tokens at
four characters each; an over-count only places a marker Anthropic ignores at no cost. Markers sit
inside blocks, so a provider 400 that names `cache_control` resends the client's body as it was
(not the field-by-field undo the injected ids use) and, on the second such 400, stops placing
them. `prefixwise fixes` lists the rows it rewrote under "Already active" and says whether the markers
paid: over those rows, the writes the placed markers caused against the reads they enabled (Anthropic
serves no read without a marker), the reads' saving (0.9 per token) against the writes' surcharge (0.25
per token; the placed markers are 5-minute ones), a model from Anthropic's multipliers, not a bill. Reads
of entries another client's own markers wrote count, and reads of these writes by such a client do not.

**Proven 2026-11-09** ([run](../../experiments/e4/runs/2026-11-09-auto-breakpoints-live.md)): on Anthropic Haiku 5.5,
a client with no `cache_control`, 60 paired requests: 106.8% of predicted savings realised, prompt-side cost
down 85.6% with the write surcharge included, task success flat, no marker rejected. It is in `PROVEN_FIXES`,
so `--optimize` turns it on. The limits are the run's: one model, multi-turn sessions seconds apart,
Anthropic's own API. Not exercised live: the resend when an upstream rejects the markers (any 400 or 422 on a
request that carries them is resent as the client sent it; unit tests), and traffic minutes apart (the guard).
Never placed for a self-hosted engine behind `/v1/messages`, which caches prefixes itself.

### 2.3 Volatile values in the system prompt: warn by default

Moving a timestamp out of the system prompt changes what the model reads, so it is not lossless
(`fixes.py` says so today). Default: **detect and warn**. When the masked hash of the system prompt
is stable but the raw hash changes turn to turn (the same test that names `volatile_system`), the
proxy adds `X-Prefixwise-Advice: volatile-system` and the report names the block. An experimental
`relocate_volatile` transform, behind its own flag, would move only spans that match the masking
patterns (ISO dates, times, UUIDs) from the system prompt to a short note at the start of the
latest user turn; it ships only after an E4 run shows task success unchanged on real tasks.

### Tests and evidence

Each transform: byte-level unit tests (input to output), a proxy test that the rewrite is
recorded and undone on a provider 400, and an E4 run before it joins `--optimize`.
