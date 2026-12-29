# Repeated full inputs in an OTLP export

If three distinct calls carry the same full input and scope and a fourth is unique,
`observations.repeated` reports `marked_calls: 4`, `repeated_groups: 1` and
`additional_calls: 2`. That last count means **calls beyond one per group**, not
later calls, concurrent calls, cache misses or savings. Counts cover eligible marked
calls only. With no eligible marks the section is absent, not a measured zero.

## Opt in at the caller

These are optional span attributes, not standard OpenTelemetry measurements or
fields Prefixwise extracts from text. Only mark a **complete, successful, original**
model call. Do not mark retries, partial streams, fallback attempts or calls with
unknown context. Use one exporter contract and one isolation boundary per file.

- `prefixwise.exact_input`: a keyed tag of the complete resolved input, including
  instructions, history, attachments, tool definitions and results, and any
  retrieved or referenced state. A prefix or the latest message is insufficient.
- `prefixwise.exact_scope`: a separate keyed tag covering tenant and permissions,
  provider, deployment, model and immutable revision, API, all effective parameters
  (including defaults, sampling settings and seed), tools, environment and state
  revisions that affect the result. Change it whenever that scope changes.
- Both must be nonzero 64-character lowercase hex strings. A tag asserts exact
  equivalence; the reader checks format and equality, **not** whether the caller
  supplied every dependency. Never use a constant or a session ID for either tag.

For an existing OpenTelemetry span, after successful completion and before ending
it, the instrumentation can set the following attributes. `inputs` and `scope`
are unambiguous, versioned byte encodings of the complete values above. Use a
private per-export key shared only within the permitted boundary. `tenant` and
`request_id` are opaque labels, not names or content.

```python
import hmac


def mark_call(span, key, tenant, request_id, inputs, scope):
    def tag(domain, data):
        return hmac.digest(key, domain + data, "sha256").hex()

    span.set_attributes({
        "tenant.id": tenant,
        "prefixwise.request_id": request_id,
        "prefixwise.exact_input": tag(b"input-v1\0", inputs),
        "prefixwise.exact_scope": tag(b"scope-v1\0", scope),
    })
```

Keep the key and source data out of telemetry. Tags still reveal equality within
an export: protect the file accordingly. The reader replaces each match key with
a file-local number and reports only counts. It does not join files.

The span must also report `gen_ai.operation.name` (`chat`, `generate_content` or
`text_completion`) and an explicit OK status. Set `tenant.id` on the marked span;
all other spans must carry the same organization labels directly or via their
resource. Use a distinct `prefixwise.request_id` per call. Duplicate IDs or
ambiguous parent links suppress the screen for the file. Only innermost model
calls count. Failed calls, dropped span attributes, invalid usage, reported
retry verdicts, resend counts and spans carrying secondary causes are excluded.
Operation and selected reported model and generation attributes can further
separate groups; they never substitute for the two tags.

A repeated request ID suggests duplicate evidence, not repeated inference.
A shared prefix may have a cache hit even when the rest of the input differs.
Even exact matches may require independent outputs: check authorization,
randomness, freshness and side effects before considering reuse.
