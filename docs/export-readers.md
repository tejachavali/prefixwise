# Read OpenInference spans locally

```python
from prefixwise.export_readers import load_bytes

# raw is a bounded bytes object from a saved OTLP JSON export.
result = load_bytes(raw, format="openinference")
print(result["problem_steps"], "steps with field problems")
for step in result["records"]:
    print(step["kind"], step["parent"], step["duration_ns"], step["failed"], step["issues"])
```

Supply a UTF-8 OTLP JSON `resourceSpans` document or one per line, using standard hex IDs. A single nonempty JSON array of those documents is also accepted. Within an array, use either all hex IDs or all canonical padded protobuf JSON base64 IDs (16 bytes for a trace, 8 for a span or parent). The same limits apply to the whole export: 8 MiB, 20,000 spans, one organization. At least one span must carry `openinference.span.kind`. Unmarked wrappers retain links, timing and status but have unknown kind, model and usage. Put organization labels on resources or spans, not on instrumentation scopes. When present, attribute containers must be lists so organization boundaries can be checked. The reader returns `source`, `records`, a trace count (`traces`) and counts of `gaps`. It does not run a diagnosis, import a cache verdict, or interpret custom or GenAI attributes as OpenInference measurements. It ignores custom verdicts even on spans with complete counts.

**A bad field does not discard the step.** `problem_steps` counts each affected record once (zero on clean input). Each step has a sorted `issues` list of field labels, never the offending values. Ordinary missing optional fields are unknown, not problems. `gaps` separately describes the graph, for example a referenced parent outside the export.

- A wrong total becomes `None`; valid components remain. If cache reads exceed input, only the cached count is lost. Counts must be integers. `2300.0` is not rounded or converted. A measured zero stays zero.
- A blank tool name, duplicate measurement or invalid interval leaves the affected value unknown. The remaining fields and links survive. Invalid IDs cannot create a link.
- Unreadable JSON (including duplicate JSON object keys), unsupported envelopes, conflicting scopes and exceeded limits raise `prefixwise.trace_file.TraceFileError`.

The `kind` field preserves `LLM`, `AGENT`, `CHAIN`, `TOOL`, `EMBEDDING`, `RETRIEVER`, `RERANKER`, `GUARDRAIL` and `EVALUATOR`; other nonblank kinds become `UNKNOWN`. `operation` describes the step, never a provider inferred from a name. Only an LLM supplies generation usage. `dropped` flags spans with dropped attributes.

Records are in file order. `parent` is a zero-based index or `None`; check `gaps` before interpreting links. `siblings_start_ns` is relative to a containing parent. `failed` is `True` for OTLP error status or a nonblank string `error.type`, `False` for explicit OK, and `None` when unknown. A malformed signal flags the step without overriding a valid independent signal. Conflicting OK and error signals leave `failed` unknown. Tool names become file-local aliases. **Model names may be sensitive:** `model` retains explicit `llm.model_name` or `embedding.model_name`. The result omits prompts, responses, span names, raw errors, IDs and absolute clocks.

For LLMs, `llm.token_count.prompt`, `.completion`, `.total`, `.prompt_details.cache_read` and `.prompt_details.cache_write` supply `prompt_tokens`, `output_tokens`, `total_tokens`, `cached_tokens` and `cache_write_tokens`. Missing counts stay `None`. A total does not fill a gap; a write is not a read. `model_call` does not identify a specific API.

Separately, the native file reader now requires measured prompt and cache-read counts to verify any **positive** avoidable-token claim. An omitted cache count is unknown, even if the exporter sometimes omits zeros. A measured zero is valid; placeholder zeros are not. Cause-only spans can remain private without counts, but such positive claims are excluded as unverified. A model-switch verdict marked `legit=false` is invalid even with zero avoidable tokens.
