# Where did a generation call spend its time?

`prefixwise observe --app checkout --verbose` shows reported generation timings for a registered export. `diagnose` adds a test to try if the same phase took longer on every call with both timings. These are observations, not a diagnosis of scheduler, network or GPU behavior. There is no generation section without an explicit timing on a candidate call.

## What the reader accepts

Use a ledger JSON Lines export (one row per call), or OTLP JSON spans with `gen_ai.operation.name` set to `chat`, `generate_content` or `text_completion`. The reader accepts the following optional fields. It does not add columns to the ledger or generate these measurements for you.

| Measurement | OTLP span attribute | Ledger JSON key | Meaning |
| --- | --- | --- | --- |
| Initial queue wait | `prefixwise.queue_wait_ns` | `queue_wait_ns` | Time waiting for initial scheduling, before the first token. Not later pauses. |
| Time to first token | `prefixwise.first_token_ns` | `first_token_ns` | Request start to the first actual output token of this sequence. Includes initial queue wait. |
| Time to first chunk | `gen_ai.response.time_to_first_chunk` | `first_chunk_ns` | Request issuance to receipt of the first streaming chunk, which may contain no tokens or several. |
| Decode | `prefixwise.decode_ns` | `decode_ns` | Elapsed time from the first to the last output token of one sequence, including any stalls between them. Not engine busy time. |
| Output count | `gen_ai.usage.output_tokens` | `completion_tokens` | Number of tokens in that sequence, including the first. Not a timing by itself. |

The OTLP [first-chunk attribute](https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/#gen-ai-response-time-to-first-chunk) is a nonnegative `doubleValue` in **seconds**, converted to the nearest nanosecond. The other timing fields are Prefixwise opt-ins: nonnegative integer **nanoseconds** below 2⁶³, using `intValue` in OTLP (e.g. `{"intValue":"30000000"}`). Counts use nonnegative integers below 10¹⁵. Omit unknown values. Zero is a measurement, not a substitute for missing data.

Only supply timings for the same call, inside its span or ledger upstream latency if recorded. Do not use a batch's first token for individual calls, or a first byte, line, event, chunk, `ttft_ms` or `completion_start_time` as evidence of a token. No conversion from gateway fields, histogram buckets or total latency is attempted.

**Only report decode for a single sequence.** If usage is present, its count must cover exactly the tokens timed. For example, omit decode if the count combines choices, includes hidden reasoning outside the measured interval, or counts speculative tokens that were not accepted. A reported OTLP `gen_ai.request.choice.count` other than one invalidates decode. The reader cannot otherwise verify the boundaries or split aggregate counts.

## Reading the comparison

For example, a ledger row could include this fragment in addition to its ordinary fields:

```json
{"queue_wait_ns":10000000,"first_token_ns":30000000,"first_chunk_ns":5000000,"decode_ns":80000000,"completion_tokens":5}
```

The first chunk arrived at 5 ms and the first token at 30 ms. Queueing accounts for 10 ms **within** those 30 ms. Decode took 80 ms across four intervals, or 20 ms per token after the first. Each call contributes at most one such average, rounded to the nearest nanosecond. It is not a distribution of individual token gaps. There is no average without a count of at least two. Zero tokens contradict a first-token or decode measurement; one token permits only a zero-length decode.

In `--json`, `observations.generation.metrics` gives nearest-rank p50, p95 and p99 in nanoseconds, plus `samples`, `missing` (including unavailable averages) and `invalid` for each metric. A missing percentile is `null`. `paired` compares time to first token with decode **on the same calls** and counts ties separately. It does not subtract percentiles or treat the first chunk as the first token.

- `calls` counts ledger rows or innermost generation spans, not enclosing model calls that could report the same work. `excluded` counts failed calls, spans with dropped attributes and calls with malformed total timing. Missing total timing alone does not erase explicit measurements.
- Malformed values and contradictory measurements are invalid. For example, queue wait cannot exceed time to first token, and time to first token plus decode cannot exceed a measured total. A missing or zero ledger `latency_ms` is not a measured total.
- Ambiguous identities or parent links suppress the section for the file. Only linked ancestry can identify nested duplicates; unrelated spans are not matched by timestamps or text.
