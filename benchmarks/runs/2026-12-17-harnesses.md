# Cache-friendliness by agent harness

`python benchmarks/harnesses.py`, Prefixwise 0.19.0. Each trace imported with `prefixwise import`, its rows scored by `prefixwise check`'s arithmetic. **A tool, not a ranking:** read each row against its trace's provenance.

| harness | version (from the trace) | trace | requests | hit rate | avoidable misses | score | unexplained | top causes (uncached tokens) |
|---|---|---|---:|---:|---:|---:|---:|---|
| Claude Code | 0.0.0-fixture | `benchmarks/traces/claude-code-fixture/projects` | 8 | 55.1% | 0 of 4 | 0.0% | 5.1% | `ttl_expired` 21.1k (not counted), `first_write` 20.1k, `unknown` 6.3k |
| Codex | 0.0.0-fixture | `benchmarks/traces/codex-fixture` | 6 | 48.1% | 1 of 3 | 19.7% | 0.0% | `tool_reserialize` 13.0k (counted), `first_write` 12.0k, `compaction_rewrite` 6.0k |
| any harness, through a gateway | fixture-agent/0.0.0-fixture | `benchmarks/traces/gateway-fixture/requests.jsonl` | 4 | 47.5% | 1 of 2 | 24.2% | 0.0% | `volatile_system` 3.4k (counted), `first_write` 3.0k |

- **score:** avoidable tokens / prompt tokens, lower is better (`score.avoidable_share` in `prefixwise check --json`). Never counted: `evicted`, `routing_miss`, `ttl_expired`, a legitimate change (first write, model switch, new tools, compaction), and a miss nothing explains.
- **unexplained:** uncached tokens of `unknown` misses / prompt tokens. Claude Code's and Codex's logs hold no prompts, so a waste they do not record shows here, not in the score.
- **avoidable misses:** misses with avoidable tokens, of all misses (any cause but `none`).

Provenance:

- `benchmarks/traces/claude-code-fixture/projects`: synthetic fixture (benchmarks/traces/build.py): one session: hits, an expiry after an idle hour, a compaction, one miss the log does not explain
- `benchmarks/traces/codex-fixture`: synthetic fixture (benchmarks/traces/build.py): one thread: hits, the same dynamic tools sent in another order, a compaction
- `benchmarks/traces/gateway-fixture/requests.jsonl`: synthetic fixture (benchmarks/traces/build.py): one OpenAI chat conversation from a gateway's request log: hits, a time written into the system prompt
