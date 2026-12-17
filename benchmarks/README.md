# Benchmarks

`bench.py` measures what Prefixwise costs you in production: added latency,
throughput, memory, behaviour over time, and what happens when things break.
No API keys and no network: the real `prefixwise serve` runs as its own process
in front of a fake model API (`upstream.py`, a third process), with an on-disk
ledger, and is driven with realistic agent sessions: a long system prompt and
eight tools, then one turn (user message, assistant reply) appended per request.

```bash
python benchmarks/bench.py --quick                 # ~3 minutes
python benchmarks/bench.py                         # ~10 minutes
python benchmarks/bench.py --soak 1800             # with a 30-minute soak
python benchmarks/bench.py --only faults           # one part
```

It writes `benchmarks/runs/<date>-<host>.md` (tables) and `.json` (every
sample), and exits non-zero if any request errored or any fault case failed.
CI runs the fault suite on every push.

| part | what it measures | pass means |
|---|---|---|
| overhead | proxy latency minus direct latency to the same upstream, same request, at 2k, 30k and 120k-token prompts, streaming and not, OpenAI and Anthropic shapes; also time to first byte | small next to model latency |
| throughput | requests/s and p50/p99 at concurrency 1-128, with an instant upstream (the proxy's own ceiling) and a 300 ms one | 0 errors, every request in the ledger |
| memory | RSS over 6,000 sessions, with the default session cap and a cap of 1,000 | RSS plateaus at the cap |
| soak | mixed traffic for a fixed time: both providers, a third streamed, sessions of 5-25 turns, task outcomes posted; RSS, threads and fds sampled | 0 errors, RSS flat once warm, no thread or fd growth |
| faults | upstream 500 / 429 / dropped connection / HTML body / no usage / slow / drop mid-stream; client invalid JSON / non-object / oversize / disconnect mid-stream / 300 idle or half-sent sockets | the right status, and the proxy healthy after each |

What it does not measure: real provider latency (the overhead is additive, so
it carries over), or the classifier's accuracy. Accuracy is E1:
`experiments/e1_open` (vLLM, injected causes) and `experiments/e1_hosted`
(agreement with Anthropic's own diagnostics).

Results are machine-dependent; the fake upstream and the load generator share
the CPUs with the proxy, so throughput figures are a floor.

## Cache-friendliness by harness

`harnesses.py` is a different question: not what Prefixwise costs, but how
cache-friendly an agent harness's prompts are, from its own logs. Each trace is
imported with the real `prefixwise import` (claude-code, codex or gateway) into
a ledger of its own, and its rows are scored with `prefixwise check`'s
arithmetic, so the table says what `check --json` would say of the same
requests (`score`, docs/DATA.md).

```bash
python benchmarks/harnesses.py                                        # the pinned traces in traces/
python benchmarks/harnesses.py --trace mine=claude-code:~/.claude/projects   # your own logs
python benchmarks/harnesses.py --out benchmarks/runs/<date>-harnesses.md     # and the .json beside it
python benchmarks/traces/build.py                                     # rewrite the pinned traces
```

| column | means |
|---|---|
| version | the harness's version as the trace says it (Claude Code's `version`, Codex's `cli_version`, a gateway log's User-Agent) |
| hit rate | cached tokens / prompt tokens |
| avoidable misses | misses with avoidable tokens, of all misses (any cause but `none`) |
| score | avoidable tokens / prompt tokens, lower is better; `evicted`, `routing_miss`, `ttl_expired`, legitimate changes and unexplained misses never count |
| unexplained | uncached tokens of `unknown` misses / prompt tokens: what the score cannot see |
| top causes | the misses' causes by uncached tokens, marked counted or not counted |

What a trace can show depends on its format. A gateway's request log holds the
prompts, so every cause the proxy names can be named; Claude Code's and Codex's
logs hold usage and what changed, not the prompts, so a waste they do not record
is `unknown` there, and a score of 0 beside a large unexplained share says the
evidence was thin, not that the prompts were clean.

The pinned traces (`traces/*/`, each with a `trace.json` naming its harness,
source and provenance) are synthetic fixtures written by `traces/build.py`, one
per log format, with a known cause or two each: they test the import path
offline and show every kind of row, not how harnesses compare. The output holds
no hostname, user name or absolute path (a trace outside the repository is
shown by its folder's name), and the same traces and version give the same
bytes ([record](runs/2026-12-17-harnesses.md)).

### On public data: `--dataset finding-the-right-fit`

```bash
python benchmarks/harnesses.py --dataset finding-the-right-fit                 # download, check, cache, compare
python benchmarks/harnesses.py --dataset finding-the-right-fit --dataset-file F --out benchmarks/runs/<date>-finding-the-right-fit.md
python benchmarks/harnesses.py --dataset finding-the-right-fit@REV --sha256 HEX   # another revision
```

[yixuanli97/finding-the-right-fit](https://huggingface.co/datasets/yixuanli97/finding-the-right-fit)
at revision `92ffbd7daf5ce7bc4b1e996e962a46ca52876820`, from Li et al. 2026, *Finding the Right Fit: Model-Harness Interactions across Agent Tasks*, arXiv preprint [arXiv:2610.00917](https://arxiv.org/abs/2610.00917).
License: CC BY-NC 4.0 (non-commercial; analysis only, not for training). It has one scored
run per task of Claude Code 2.1.251 with Claude Opus 5, Codex 0.150.1 with
GPT-6 Astra, and OpenHands (Software Agent SDK 1.44.1), DeepSeek Harness, PI and
openJiuwen with five models, on TUA-Bench, ALE-CLI and Terminal-Bench 4.
`results/task_level.tsv` is fetched at revision
`92ffbd7daf5ce7bc4b1e996e962a46ca52876820` with the standard library; its
columns are checked and its SHA-256 must be
`83e9ad5c50cd71cd517bfe975ef8030babee49bfdadeba48eeee0952d1ca0b0d`, or nothing
is compared. It is downloaded only when `--dataset` is given (never by default,
never by the tests, which use a hand-made file in the same columns), each run
prints its license and that running it accepts those terms, and it is cached in
`~/.cache/prefixwise-benchmarks` (`--cache DIR`, never inside the repository).
Neither the file nor any row or per-task value of it is committed: the record
holds aggregates computed here only.

For each model, every harness the file has for it is compared on the tasks all
of them ran with usage recorded (runs with 0 input tokens or empty cells are
dropped, and the runs they leave out are counted by harness, benchmark and reason); then each
pair on the tasks both ran, with how many tasks each cached the larger share
of. Columns: runs, cached share (cached / input tokens, pooled and the median
run), uncached tokens, cost (the dataset's, at OpenRouter prices; marked not
comparable where some runs are unpriced, as 118 of Codex's are), and the
cached share per benchmark.

What it shows ([record](runs/2026-12-17-finding-the-right-fit.md); data:
finding-the-right-fit at `92ffbd7d`, Li et al. 2026, *Finding the Right Fit: Model-Harness Interactions across Agent Tasks*, arXiv preprint [arXiv:2610.00917](https://arxiv.org/abs/2610.00917), CC BY-NC 4.0 (non-commercial; analysis only, not for training)), on the same tasks with
the same model: Claude Code cached 81.4% of its input against
OpenHands' 70.3% with Claude Opus 5 (271 tasks; median run 92.4% and 62.7%;
251.3M and 540.1M uncached tokens), and Codex 68.7% against OpenHands' 54.4%
with GPT-6 Astra (280 tasks; median run 82.8% and 48.3%). openJiuwen cached
97% or more with every model, which is worth checking against how it counts
cached tokens before reading it as a result.

What it cannot show: usage is each run's total, not each model call's, and
there are no prompts, so no cause is named and no score is given, only the
cached share; one run per task, so run-to-run spread is unknown; the models
were called through OpenRouter, whose routing can itself cost hits; each
harness is at the one version the dataset ran. A table to read, not a ranking.
