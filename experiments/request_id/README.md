# Request ID placement in multi-turn prompts

How much of the previous prompt can vLLM reuse if a request ID changes on every
turn? Replay the recorded history with the same ID in two positions.

| Layout | First | Second | Third | Last |
| --- | --- | --- | --- | --- |
| A | System | Request ID | History | Probe |
| B | System | History | Request ID | Probe |

Both layouts end with `Reply with only the word OK.` The ID is a user message.
It changes on each turn in one condition and stays fixed in the control. Each
call uses the recorded history up to that point. Generated replies never enter
later prompts.

- [CPU results on 99 trajectories](runs/2027-01-01-cpu.md)
- [Single-trajectory T4 pipeline check](runs/2027-01-01-t4.md)
- [BF16 results on 99 trajectories with an A10](runs/2027-01-02-a10.md)

## Prepare and verify the inputs

Run these commands from this directory on Linux with Python 3.12. Keep traces,
responses and per-request files private. Use a fresh directory for each run.

```sh
set -eu
umask 077
work=$(mktemp -d)
python prepare_traces.py --pilot 100 --out "$work/sample100.jsonl"
sed '23d' "$work/sample100.jsonl" > "$work/sample99.jsonl"
python preflight.py "$work/sample99.jsonl" "$work/sample100.jsonl"
head -n 1 "$work/sample99.jsonl" > "$work/pilot1.jsonl"
```

The first 100 [NVIDIA Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/tree/ff9795fd83e47a856aacbbe8c3775ba5ec3100c8)
rows come from `v2.0/sweagent`. Row 23 reached 71,020 input tokens, so exclude
the entire trajectory. Keep the other rows in order. If the public revision
changes, use a preserved copy of the pinned data. Both file digests must match
before replay.

Set `MODEL_DIR` to a local snapshot of [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c).
With Transformers 4.57.3 or 5.20.2 and Jinja2 installed, run the golden
checks on all 100 rows, including the excluded one.

```sh
python test_protocol_golden.py "$MODEL_DIR" "$work/sample100.jsonl"
```

## Reproduce the T4 pilot

Start vLLM 0.33.0 in a separate terminal on a dedicated GPU with the same
`MODEL_DIR`. Keep the development server on loopback. The client clears the
server's prefix cache before each eight-turn layout.

```sh
VLLM_SERVER_DEV_MODE=1 vllm serve "$MODEL_DIR" \
    --host 127.0.0.1 --port 8000 --served-model-name qwen3-4b \
    --dtype float16 --max-model-len 8192 --block-size 16 \
    --enable-prefix-caching --enable-prompt-tokens-details \
    --enable-per-request-metrics
```

Back in the client terminal, run the first trajectory with two repetitions.

```sh
python replay.py --base-url http://127.0.0.1:8000 \
    --sample "$work/pilot1.jsonl" --tokenizer "$MODEL_DIR" \
    --outdir "$work/pilot" --reps 2
```

Check that all 64 requests have complete timings and cache counters, all
eight first turns have zero cached tokens, and both policies have 16 pairs
each. The two warmup requests are separate. Keep `records.jsonl`, `calls.csv`
and `pairs.csv` local. Only share aggregate results.

## Reproduce the 99-trajectory BF16 run

After the input checks, use a dedicated BF16 GPU. Start the server as
above with `--dtype bfloat16 --max-model-len 32768` in place of
`--dtype float16 --max-model-len 8192`. Keep the other flags unchanged.
Run the client with the same pinned tokenizer.

```sh
python replay.py --base-url http://127.0.0.1:8000 \
    --sample "$work/sample99.jsonl" --tokenizer "$MODEL_DIR" \
    --outdir "$work/full" --reps 4
```

Use a fresh directory for each experiment. Reuse it only to resume the same
run with identical inputs and settings. Check for 12,672 unique completed
requests, 1,584 cold first turns with zero cached tokens and 6,336 pairs.
Verify client TTFT, engine TTFT, queue time and cached tokens on every call.

If a request fails, the client exits nonzero and reports how many turn pairs
are missing or invalid and how many pairs are unusable after group checks.
One failed turn invalidates the entire eight-turn comparison because later
turns depend on the cache history. Inspect `calls.csv` and resume using the
same command. A failed run does not write new aggregate files.

`summary.json` pools the pairs for each turn and for turns 2–8.
`trajectories.csv` contains one numeric row per trajectory, numbered from
1 in sample order, with both ID policies side by side. Each metric is the
median of 28 follow-up pairs (turns 2–8 across four repetitions). Compute
the percentage saved on each pair before taking the median.

To verify the [reported result](runs/2027-01-02-a10.md#results-by-trajectory)
from the [published table](runs/2027-01-02-a10-trajectories.csv), run this
from the experiment directory. No model or GPU is needed.

```sh
python - <<'PY'
import csv
from statistics import median

with open('runs/2027-01-02-a10-trajectories.csv', newline='') as f:
    rows = list(csv.DictReader(f))
assert [int(r['trajectory']) for r in rows] == list(range(1, 100))
for policy in ('changing', 'fixed'):
    gains = [float(r[f'{policy}_ttft_gain_pct']) for r in rows]
    print(f'{policy}: {median(gains):.2f}%')
PY
```
