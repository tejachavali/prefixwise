# Read saved trace exports locally

```python
from prefixwise.export_readers import load_bytes

# raw is a bounded bytes object from the chosen export.
result = load_bytes(raw, format="langfuse")  # or format="openinference"
for step in result["records"]:
    print(step["kind"], step["parent"], step["duration_ns"], step["failed"])
```

Both formats return `source`, `records`, a trace count (`traces`) and counts of `gaps`. These are observations, not a diagnosis or cache verdict. The result omits prompts, responses, display names, raw errors, IDs and absolute clocks. **Explicit model names may be sensitive.** Records stay in file order; `parent` is a zero-based index or `None`. Check `gaps` before interpreting links. `duration_ns` measures elapsed time; `siblings_start_ns` is relative to a containing parent. Missing measurements stay `None`.

Use UTF-8 JSON, up to 8 MiB and 20,000 steps. Malformed input raises `prefixwise.trace_file.TraceFileError`.

## Langfuse

Supply one complete JSON object from a single project and environment:

- A v3 trace with `id` and an `observations` array of objects. Each observation must have an `id` and `type`; `traceId` must match the enclosing trace if present.
- A complete v2 observations response with `data` and `meta` only. Include `traceId`, `projectId`, `parentObservationId`, `startTime` and `endTime` on each observation. `meta` must be empty or contain only null `cursor` or `comment` fields. A final page cannot prove that earlier pages were included. Do not pass a partial export.

Links use `parentObservationId` within the same trace, never `isRootObservation`, names or timestamps. A trace may have several top-level observations. They remain separate, with no invented parent. A missing parent leaves that link unknown; duplicate IDs or cycles leave the affected trace unjoined.

Use `startTime` and `endTime` with a `Z` or `±HH:MM` offset and at most nine fractional digits. Explicit times at or before the Unix epoch are valid. Partial, invalid or reversed intervals have no duration. An `ERROR` level sets `failed=True`; `DEBUG`, `DEFAULT` and `WARNING` set it to `False` (not proof of success). Missing or null levels stay unknown. `statusMessage` is not used. Observation names are display labels, so `tool` stays `None`.

`GENERATION` maps to `LLM` / `model_call`. Only generations and embeddings retain an explicit `model`. Only v3 generations with `usage.unit="TOKENS"` and supported `usageDetails` buckets supply counts:

- `input` plus optional `input_cached_tokens` gives `prompt_tokens`; the latter alone gives `cached_tokens`.
- `output` plus optional `output_reasoning_tokens` gives `output_tokens`. A part without its base is not a total.
- `total` gives `total_tokens`. `cache_write_tokens` stays unknown. Explicit detail zeros count; legacy `usage` zeros may be defaults. Nonzero legacy amounts constrain partial and complete sums but never fill missing details.

Unrecognized buckets, unspecified units and v2 observations supply no token counts. No cache verdict or custom metadata is imported.

## OpenInference

Supply a UTF-8 OTLP JSON `resourceSpans` document or one per line, using standard hex IDs. A single nonempty JSON array of those documents is also accepted. Within an array, use either all hex IDs or all canonical padded protobuf JSON base64 IDs (16 bytes for a trace, 8 for a span or parent). Use one organization per export. At least one span must carry `openinference.span.kind`. Unmarked wrappers retain links, timing and status but have unknown kind, model and usage. Put organization labels on resources or spans, not on instrumentation scopes. Custom and GenAI attributes are not OpenInference measurements.

The `kind` field preserves `LLM`, `AGENT`, `CHAIN`, `TOOL`, `EMBEDDING`, `RETRIEVER`, `RERANKER`, `GUARDRAIL` and `EVALUATOR`; other nonblank kinds become `UNKNOWN`. `operation` describes the step, never a provider inferred from a name. Only an LLM supplies generation usage. `dropped` flags spans with dropped attributes.

`failed` is `True` for OTLP error status or a nonblank string `error.type`, `False` for explicit OK, and `None` when unknown. Conflicting OK and error signals are rejected. Tool names become file-local aliases. `model` retains explicit `llm.model_name` or `embedding.model_name`.

For LLMs, `llm.token_count.prompt`, `.completion`, `.total`, `.prompt_details.cache_read` and `.prompt_details.cache_write` supply `prompt_tokens`, `output_tokens`, `total_tokens`, `cached_tokens` and `cache_write_tokens`. Missing counts stay `None`. A total does not fill a gap; a write is not a read. `model_call` does not identify a specific API.

Separately, the native file reader now requires measured prompt and cache-read counts to verify any **positive** avoidable-token claim. An omitted cache count is unknown, even if the exporter sometimes omits zeros. A measured zero is valid; placeholder zeros are not. Cause-only spans can remain private without counts, but such positive claims are excluded as unverified. A model-switch verdict marked `legit=false` is invalid even with zero avoidable tokens.
