"""Synthetic OpenInference spans and native count validation."""

import base64
import json

import pytest

from prefixwise import trace_file as trace
from prefixwise.classifier import NO_CACHED_COUNT


@pytest.mark.parametrize("prompt,cached,evidence", [(None, 5, None), (12, None, None), (12, 0, NO_CACHED_COUNT)])
def test_positive_claim_needs_both_measured_counts(prompt, cached, evidence):
    row = trace._record("unknown", "cache", "observed", False)
    trace._facts(row, "system_edit", False, prompt, cached, 5, None, evidence)
    assert row["invalid"]


def test_model_switch_is_not_a_nonlegitimate_miss_and_measured_zero_is_valid():
    row = trace._record("unknown", "cache", "observed", False)
    trace._facts(row, "model_switch", False, 20, 0, 0, None, None)
    assert row["invalid"]
    row = trace._record("unknown", "cache", "observed", False)
    trace._facts(row, "system_edit", False, 20, 0, 10, None, None)
    assert not row["invalid"]


def attr(key, value):
    if isinstance(value, str):
        value = {"stringValue": value}
    elif type(value) is int:
        value = {"intValue": str(value)}
    return {"key": key, "value": value}


def span(i, kind, *attrs, parent=None):
    row = dict(traceId="a" * 32, spanId=f"{i:016x}", name="hidden text", startTimeUnixNano=str(100 + i),
               endTimeUnixNano=str(200 - i), attributes=[attr("openinference.span.kind", kind), *attrs])
    if parent:
        row["parentSpanId"] = f"{parent:016x}"
    return row


def raw(*rows):
    return json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": rows}]}]}).encode()


def read(*rows):
    from prefixwise.export_readers import load_bytes
    return load_bytes(raw(*rows), format="openinference")


def test_observations_have_links_clocks_names_and_tristate_failure_but_no_payload_or_verdict():
    child = span(2, "LLM", attr("llm.model_name", "example-model"), attr("input.value", "hidden text"),
                 attr("llm.token_count.prompt", 100), attr("llm.token_count.prompt_details.cache_read", 0),
                 attr("llm.token_count.completion", 20), attr("llm.token_count.total", 120),
                 attr("prefixwise.cache.cause", "system_edit"), attr("prefixwise.cache.avoidable_tokens", 80),
                 attr("prefixwise.cache.legit", {"boolValue": False}), parent=1)
    child["status"] = {"code": 1}
    tool = span(3, "TOOL", attr("tool.name", "hidden text"), attr("error.type", "hidden text"), parent=1)
    result = read(child, span(1, "CHAIN"), tool)
    model, root, call = result["records"]
    assert model["parent"] == call["parent"] == 1 and root["parent"] is None
    assert model["duration_ns"] == 96 and model["siblings_start_ns"] == 1
    assert model["model"] == "example-model" and model["operation"] == "model_call"
    assert (model["prompt_tokens"], model["cached_tokens"], model["output_tokens"], model["total_tokens"]) == (100, 0, 20, 120)
    assert model["failed"] is False and call["failed"] is True and root["failed"] is None
    assert call["tool"] == "tool 1" and "hidden text" not in json.dumps(result)
    assert not model.keys() & {"cause", "legit", "avoidable_tokens"}


@pytest.mark.parametrize("claim", [1300, 2500])
def test_partial_usage_never_supplies_a_verdict(claim):
    model = span(1, "LLM", attr("llm.token_count.total", 1900), attr("llm.token_count.completion", 300),
                 attr("llm.token_count.prompt_details.cache_read", 1500), attr("prefixwise.cache.cause", "system_edit"),
                 attr("prefixwise.cache.avoidable_tokens", claim), attr("prefixwise.cache.legit", {"boolValue": False}),
                 attr("prefixwise.provider", {"boolValue": False}), attr("llm.avoidable_tokens", claim))
    row, = read(model)["records"]
    assert row["prompt_tokens"] is None and row["cached_tokens"] == 1500 and row["output_tokens"] == 300
    assert not row.keys() & {"cause", "legit", "avoidable_tokens"}
    model["attributes"].append(attr("llm.token_count.prompt_details.cache_write", 101))
    changed, = read(model)["records"]
    assert changed == dict(row, total_tokens=None, cache_write_tokens=101, issues=["total_tokens"])


@pytest.mark.parametrize("bad", [{"boolValue": False}, {"arrayValue": {}}, {}, "", "   "])
@pytest.mark.parametrize("code,expected", [(1, False), (2, True), ("STATUS_CODE_ERROR", True), (0, None)])
def test_malformed_error_never_supplies_or_erases_status(bad, code, expected):
    row = span(1, "TOOL", attr("error.type", bad))
    row["status"] = {"code": code}
    result = read(row)
    step, = result["records"]
    assert result["problem_steps"] == 1 and step["issues"] == ["failed"]
    assert step["failed"] is expected and step["duration_ns"] == 98


def test_no_guess_from_custom_attributes_or_cache_creation():
    row, = read(span(1, "CHAIN", attr("prefixwise.provider", "hidden text"), attr("gen_ai.operation.name", "chat"),
                     attr("prefixwise.cache.cause", "first_write")))["records"]
    assert row["kind"] == "CHAIN" and row["model"] is row["failed"] is None
    row, = read(span(1, "LLM", attr("llm.token_count.prompt_details.cache_write", 5)))["records"]
    assert row["cache_write_tokens"] == 5 and row["cached_tokens"] is None


@pytest.mark.parametrize("code,failed", [(0, None), ("STATUS_CODE_UNSET", None), (1, False),
                                         ("STATUS_CODE_OK", False), (2, True), ("STATUS_CODE_ERROR", True)])
def test_only_explicit_status_and_error_type_count(code, failed):
    row = dict(span(1, "LLM", attr("exception.message", "hidden text")), status={"code": code, "message": "hidden text"})
    assert read(row)["records"][0]["failed"] is failed
    row["attributes"].append(attr("error.type", "hidden text"))
    if failed is False:
        step, = read(row)["records"]
        assert step["failed"] is None and step["issues"] == ["failed"]
    else:
        assert read(row)["records"][0]["failed"] is True


@pytest.mark.parametrize("change", [{"status": {"code": True}}, {"status": {"code": 3}},
                                    {"status": []}, {"droppedAttributesCount": False}])
def test_invalid_status_and_drop_counts_are_local(change):
    row, = read(dict(span(1, "CHAIN"), **change))["records"]
    field = "failed" if "status" in change else "dropped"
    assert row[field] is None and row["issues"] == [field] and row["duration_ns"] == 98


@pytest.mark.parametrize("attrs", [[attr("llm.token_count.prompt", {"boolValue": False})],
                                   [attr("llm.token_count.completion", "123")],
                                   [attr("llm.token_count.prompt_details.cache_read", -1)],
                                   [attr("llm.token_count.total", 1), attr("llm.token_count.completion", 2)],
                                   [attr("llm.token_count.prompt", 2), attr("llm.token_count.prompt_details.cache_read", 3)],
                                   [attr("llm.token_count.prompt", 2), attr("llm.token_count.completion", 1),
                                    attr("llm.token_count.total", 4)],
                                   [attr("llm.model_name", " ")], [attr("openinference.span.kind", "TOOL")]])
def test_malformed_measurements_do_not_become_evidence(attrs):
    result = read(span(1, "LLM", *attrs))
    row, = result["records"]
    assert result["problem_steps"] == 1 and row["issues"] and row["duration_ns"] == 98
    for field in row["issues"]:
        assert row[field] == ("UNKNOWN" if field == "kind" else None)


def test_order_independent_tool_groups_and_clocks_across_documents():
    from prefixwise.export_readers import load_bytes

    root = span(1, "CHAIN")
    tools = [span(i, "TOOL", attr("tool.name", name), parent=1)
             for i, name in enumerate(("first", "again", "again", "again"), 2)]
    tools[0]["startTimeUnixNano"] = tools[1]["startTimeUnixNano"]  # a tie is not a link
    del tools[-1]["startTimeUnixNano"], tools[-1]["endTimeUnixNano"]
    rows = read(root, *tools)["records"]
    reverse = load_bytes(raw(*reversed(tools)) + b"\n" + raw(root), format="openinference")["records"]
    assert [r["tool"] for r in rows] == [r["tool"] for r in reversed(reverse)]
    assert all(r["parent"] == 4 for r in reverse[:-1])
    assert reverse[0]["duration_ns"] is reverse[0]["siblings_start_ns"] is None
    assert rows[1]["tool"] != rows[2]["tool"] == rows[3]["tool"] == rows[4]["tool"]
    assert read(root, tools[0], tools[0])["gaps"]["duplicate_id"] == 1
    assert read(tools[0])["gaps"]["missing_parent"] == 1


@pytest.mark.parametrize("end", ["0", "75", 1.2, True, None, "not a clock"])
def test_bad_clock_never_changes_identity_or_failure(end):
    child = dict(span(2, "EMBEDDING", attr("embedding.model_name", "example-embedding"), parent=1),
                 endTimeUnixNano=end, status={"code": 2}, droppedAttributesCount=1)
    row = read(span(1, "AGENT"), child)["records"][1]
    assert row["model"] == "example-embedding" and row["parent"] == 0 and row["failed"] and row["dropped"]
    assert row["timing_invalid"] and row["duration_ns"] is row["siblings_start_ns"] is None


def test_extra_attributes_do_not_change_an_observation():
    model = span(1, "LLM", attr("llm.token_count.prompt", 600), attr("llm.token_count.prompt_details.cache_read", 100))
    clean = read(model)
    model["attributes"].extend([attr("prefixwise.cache.cause", "system_edit"), attr("prefixwise.cache.legit", 0),
                                attr("prefixwise.cache.avoidable_tokens", 500), attr("prefixwise.cache.evidence", NO_CACHED_COUNT),
                                attr("prefixwise.request_id", ""), attr("prefixwise.reply_ns", 99),
                                attr("llm.token_count.avoidable", 500), attr("cause", "hidden text"),
                                attr("gen_ai.usage.input_tokens", 2000), attr("prefixwise.provider", {})])
    assert read(model) == clean


def test_reject_mixed_or_ambiguous_tenant_metadata():
    from prefixwise.export_readers import load_bytes

    with pytest.raises(trace.TraceFileError):
        read(span(1, "AGENT", attr("tenant.id", "one")), span(2, "LLM", attr("tenant.id", "two"), parent=1))
    doc = json.loads(raw(span(1, "LLM")))
    group = doc["resourceSpans"][0]
    group["resource"] = {"attributes": [attr("tenant.id", "one")]}
    group["scopeSpans"][0]["scope"] = {"attributes": [attr("tenant.id", "two")]}
    with pytest.raises(trace.TraceFileError):
        load_bytes(json.dumps(doc).encode(), format="openinference")


def test_explicit_format_limits_and_redacted_parse_errors(monkeypatch):
    from prefixwise.export_readers import load_bytes

    data = raw(span(1, "LLM"))
    for bad in (b'{"hidden text":1,"hidden text":2}', b'{"resourceSpans":NaN}', b"\xff", None,
                raw({"attributes": []}), b'{"cause":1,"cached_tokens":0,"prompt_tokens":1,"avoidable_tokens":0}'):
        with pytest.raises(trace.TraceFileError) as exc:
            load_bytes(bad, format="openinference")
        assert "hidden text" not in str(exc.value)
    with pytest.raises(trace.TraceFileError):
        load_bytes(data, format="auto")
    monkeypatch.setattr(trace, "MAX_RECORDS", 1)
    with pytest.raises(trace.TraceFileError):
        read(span(1, "CHAIN"), span(2, "LLM", parent=1))
    monkeypatch.setattr(trace, "MAX_BYTES", len(data) - 1)
    with pytest.raises(trace.TraceFileError):
        load_bytes(data, format="openinference")


def batches(encoded):
    root = span(1, "CHAIN")
    root["attributes"] = [attr("llm.token_count.prompt", 20), attr("llm.model_name", "hidden text")]
    model = span(2, "LLM", attr("llm.token_count.prompt", 20), parent=1)
    if encoded:
        for row in (root, model):
            for key in ("traceId", "spanId", "parentSpanId"):
                if key in row:
                    row[key] = base64.b64encode(bytes.fromhex(row[key])).decode()
    return [json.loads(raw(model)), json.loads(raw(root))]


def load_batches(docs):
    from prefixwise.export_readers import load_bytes
    return load_bytes(json.dumps(docs).encode(), format="openinference")


def test_batched_hex_and_protobuf_ids_and_unmarked_wrapper_are_equivalent():
    from prefixwise.export_readers import load_bytes

    docs = batches(False)
    lines = b"\n".join(json.dumps(doc).encode() for doc in docs)
    result = load_batches(batches(True))
    assert result == load_batches(docs) == load_bytes(lines, format="openinference")
    model, root = result["records"]
    assert model["parent"] == 1 and model["siblings_start_ns"] == 1 and model["prompt_tokens"] == 20
    assert root["kind"] == "UNKNOWN" and root["operation"] == "unknown"
    assert root["failed"] is root["model"] is root["prompt_tokens"] is None
    assert result["traces"] == result["gaps"]["unknown_operation"] == 1
    assert "hidden text" not in json.dumps(result)
    with pytest.raises(trace.TraceFileError):
        load_batches(docs[1:])
    with pytest.raises(trace.TraceFileError):
        trace.load_bytes(json.dumps(docs).encode())  # native input contract is unchanged


@pytest.mark.parametrize("key,bad", [("traceId", "a" * 32), ("spanId", "0000000000000002"),
                                     ("spanId", "AAAAAAAAAAI"), ("spanId", "AAAAAAAAAAJ="),
                                     ("spanId", "AAAAAAAAAAA="), ("parentSpanId", "AQ=="),
                                     ("parentSpanId", "0000000000000001"), ("traceId", False)])
def test_batch_ids_are_canonical_consistent_and_nonzero(key, bad):
    docs = batches(True)
    docs[0]["resourceSpans"][0]["scopeSpans"][0]["spans"][0][key] = bad
    if bad in ("a" * 32, "0000000000000002", "0000000000000001"):
        with pytest.raises(trace.TraceFileError):  # mixing two valid encodings is an envelope error
            load_batches(docs)
    else:
        result = load_batches(docs)
        child, root = result["records"]
        assert result["problem_steps"] == 1 and child["parent"] is None and not root["issues"]
        assert child["prompt_tokens"] == 20 and child["duration_ns"] == 96


def test_batch_limits_and_envelopes(monkeypatch):
    docs = batches(False)
    for bad in ([], [docs], [docs[0], {}], [docs[0], batches(True)[1]]):
        with pytest.raises(trace.TraceFileError):
            load_batches(bad)
    monkeypatch.setattr(trace, "MAX_RECORDS", 1)
    with pytest.raises(trace.TraceFileError):
        load_batches(docs)


def observation(**changes):
    return {"id": "child", "parentObservationId": "root", "type": "GENERATION", "level": "DEFAULT",
            "model": "example-model", "startTime": "2025-01-01T01:00:00.000000002+01:00",
            "endTime": "2025-01-01T00:00:00.000000005Z", "usage": {"unit": "TOKENS"}, **changes}


def langfuse(*rows, **extra):
    from prefixwise.export_readers import load_bytes

    doc = {"id": "trace-example", "observations": rows, **extra}
    return load_bytes(json.dumps(doc).encode(), format="langfuse")


def test_langfuse_trace_links_clocks_and_allowlisted_measurements():
    root = observation(id="root", parentObservationId=None, type="CHAIN", level="ERROR",
                       startTime="2025-01-01T00:00:00.000000001Z", endTime="2025-01-01T00:00:01Z")
    child = observation(usageDetails=dict(input=15, input_cached_tokens=5, output=8, output_reasoning_tokens=2, total=30),
                        usage=dict(unit="TOKENS", input=20, output=10, total=30))
    result = langfuse(child, root)
    assert result["source"] == "langfuse" and result["traces"] == 1 and not result["gaps"]
    model, chain = result["records"]
    assert model["parent"] == 1 and chain["parent"] is None
    assert model["duration_ns"] == 3 and model["siblings_start_ns"] == 1
    assert model["failed"] is False and chain["failed"] is True
    assert model["kind"] == "LLM" and model["model"] == "example-model" and chain["model"] is None
    assert (model["prompt_tokens"], model["cached_tokens"], model["output_tokens"], model["total_tokens"]) == (20, 5, 10, 30)
    assert model["cache_write_tokens"] is None
    equivalent = dict(span(2, "LLM", attr("llm.model_name", "example-model"), attr("llm.token_count.prompt", 20),
                           attr("llm.token_count.prompt_details.cache_read", 5), attr("llm.token_count.completion", 10),
                           attr("llm.token_count.total", 30), parent=1), status={"code": 1}, endTimeUnixNano="105")
    enclosing = dict(span(1, "CHAIN"), status={"code": 2}, endTimeUnixNano="1000000100")
    assert result["records"] == read(equivalent, enclosing)["records"]
    child.update(name="hidden text", input="hidden text", output="hidden text", statusMessage="hidden text",
                 cause="history_edit", legit=False, avoidable_tokens=15, metadata={"prefixwise.cache.cause": "system_edit"})
    assert langfuse(child, root) == result
    assert all(secret not in json.dumps(result) for secret in ("trace-example", "hidden text", "2025-01-01", "cause"))
    assert langfuse(root, child)["records"][1] == dict(model, parent=0)


@pytest.mark.parametrize("level,failed", [(None, None), ("DEFAULT", False), ("DEBUG", False), ("WARNING", False), ("ERROR", True)])
def test_langfuse_level_not_status_message_or_display_name(level, failed):
    row = observation(level=level, statusMessage="ERROR", type="TOOL", name="hidden text", usageDetails={"input": 5})
    step, = langfuse(row)["records"]
    assert step["failed"] is failed and step["tool"] is step["prompt_tokens"] is step["model"] is None
    del row["level"]
    assert langfuse(row)["records"][0]["failed"] is None


@pytest.mark.parametrize("end", [None, "2025-01-01T00:00:00", "2025-01-01T00:00:00Z", "not a clock", 123])
def test_langfuse_bad_time_does_not_make_a_duration(end):
    step, = langfuse(observation(endTime=end, level="ERROR"))["records"]
    assert step["failed"] and step["timing_invalid"] and step["duration_ns"] is None


@pytest.mark.parametrize("usage,details,expected", [
    ({}, {"input": 0, "input_cached_tokens": 0, "output": 0, "total": 0}, (0, 0, 0, 0)),
    ({"input": 0, "output": 0, "total": 0}, {"input": 15, "output": 3}, (15, None, 3, None)),
    ({"total": 620}, {"input": 30, "input_cached_tokens": 90, "output": 500}, (120, 90, 500, None)),
    ({"input": 3, "output": 5, "total": 8}, {"input_cached_tokens": 2, "output_reasoning_tokens": 1},
     (None, 2, None, None)),
    ({"input": 3, "output": 5, "total": 8}, {}, (None, None, None, None)),
    ({}, {"output_reasoning_tokens": 0, "output": 3, "total": 10}, (None, None, 3, 10)),
    ({}, {"input": 5, "unmapped": 1, "total": 6}, (None, None, None, None)),
])
def test_langfuse_disjoint_buckets_and_unknown_counts(usage, details, expected):
    row, = langfuse(observation(usage=dict(unit="TOKENS", **usage), usageDetails=details))["records"]
    assert (row["prompt_tokens"], row["cached_tokens"], row["output_tokens"], row["total_tokens"]) == expected


@pytest.mark.parametrize("usage,details", [
    ({"total": 8}, {"input": 30, "input_cached_tokens": 90, "output": 500}),
    ({"input": 3, "output": 500, "total": 503}, {"input_cached_tokens": 45, "output": 500}),
    ({"total": 621}, {"input": 30, "input_cached_tokens": 90, "output": 500}),
    ({"input": 3, "output": 6, "total": 10}, {}),
    ({"output": 2}, {"output_reasoning_tokens": 3}),
    ({"input": 5}, {"output_reasoning_tokens": 4, "total": 8}),
    ({"output": 5}, {"input_cached_tokens": 4, "total": 8}),
    ({"output": 6}, {"input": 2, "input_cached_tokens": 1, "total": 10}),
    ({"total": 5}, {"input_cached_tokens": 4, "output_reasoning_tokens": 2}),
    ({"total": 2}, {"input": 0, "output": 0}), ({"total": False}, {}), ({"input": "3"}, {}),
    ({"input": 4, "total": 3}, {"unmapped": 1}), ({"input": 2}, {"input_cached_tokens": 3, "unmapped": 1}),
    ({"output": 1, "input": 2}, {"unmapped": 4}),
    ({"output": 4}, {"output": 3}), ({"total": 10}, {"total": 9}), ({}, {"input": -1}),
    ({}, {"output": True}), ({}, {"total": 0, "unknown": 1}), ({}, {"input": 5, "total": 4}),
    ({}, {"input": 10**15 - 1, "input_cached_tokens": 1}), ({}, {"output": 10**15 - 1, "output_reasoning_tokens": 1}),
])
def test_langfuse_isolates_invalid_and_contradictory_counts(usage, details):
    result = langfuse(observation(usage=dict(unit="TOKENS", **usage), usageDetails=details))
    row, = result["records"]
    assert result["problem_steps"] == 1 and row["issues"]
    assert row["model"] == "example-model" and row["duration_ns"] == 3 and row["failed"] is False
    assert all(row[field] is None for field in row["issues"] if field.endswith("_tokens"))


@pytest.mark.parametrize("usage", [None, {}, {"unit": None}, {"unit": "CHARACTERS"}, {"unit": True}])
def test_langfuse_requires_explicit_token_units(usage):
    model, = langfuse(observation(usage=usage, usageDetails=dict(input=2, output=1, total=3)))["records"]
    assert model["prompt_tokens"] is model["output_tokens"] is model["total_tokens"] is None


def test_langfuse_v2_physical_links_and_no_inferred_unit():
    from prefixwise.export_readers import load_bytes

    rows = [observation(traceId="a", projectId="project", isRootObservation=True, usageDetails={"input": 10}),
            observation(traceId="a", projectId="project", id="root", parentObservationId=None)]

    def page(meta):
        return load_bytes(json.dumps(dict(data=rows, meta=meta)).encode(), format="langfuse")

    linked = page({"cursor": None})["records"][0]
    assert linked["parent"] == 1 and linked["prompt_tokens"] is None
    for bad in (None, {"cursor": ""}, {"cursor": "more"}, {"page": 1}, {"hasMore": True}, {"nextCursor": "more"}):
        with pytest.raises(trace.TraceFileError):
            page(bad)
    rows[1]["traceId"] = "b"
    assert page({})["gaps"]["missing_parent"] == 1
    rows[1]["projectId"] = "other"
    with pytest.raises(trace.TraceFileError):
        page({})


def test_langfuse_scope_duplicate_and_missing_links():
    for changes in ({"level": "invalid"}, {"id": False}, {"type": []}, {"parentObservationId": ""}):
        result = langfuse(observation(**changes), projectId="one", environment="one")
        assert result["problem_steps"] == 1 and result["records"][0]["duration_ns"] == 3
    for changes in ({"projectId": "other"}, {"environment": "other"}, {"traceId": "other"}):
        with pytest.raises(trace.TraceFileError):
            langfuse(observation(**changes), projectId="one", environment="one")
    assert langfuse(observation())["gaps"]["missing_parent"] == 1
    duplicate = langfuse(observation(), observation())
    assert duplicate["gaps"]["duplicate_id"] == 1 and all(r["parent"] is None for r in duplicate["records"])
    assert langfuse(observation(parentObservationId="child"))["gaps"]["cycle"] == 1


def test_langfuse_bounds_and_single_document(monkeypatch):
    from prefixwise.export_readers import load_bytes

    raw = json.dumps({"id": "example", "observations": [observation()]}).encode()
    for bad in (raw + b"\n" + raw, b'{"hidden text":1,"hidden text":2}', b'{"data":[NaN]}', b"[]", b"{}"):
        with pytest.raises(trace.TraceFileError) as exc:
            load_bytes(bad, format="langfuse")
        assert "hidden text" not in str(exc.value)
    for extra in ({"meta": {}}, {"nextCursor": "more"}, {"resourceSpans": []}, {"data": []}):
        with pytest.raises(trace.TraceFileError):
            langfuse(observation(), **extra)
    monkeypatch.setattr(trace, "MAX_RECORDS", 1)
    with pytest.raises(trace.TraceFileError):
        langfuse(observation(), observation())
    monkeypatch.setattr(trace, "MAX_BYTES", len(raw) - 1)
    with pytest.raises(trace.TraceFileError):
        load_bytes(raw, format="langfuse")


def observations_page(rows):
    from prefixwise.export_readers import load_bytes

    return load_bytes(json.dumps(dict(data=rows, meta={})).encode(), format="langfuse")


@pytest.mark.parametrize("page", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("timed", [False, True])
def test_langfuse_separate_top_level_steps_preserve_child_links(page, reverse, timed):
    rows = [dict(id="lookup", type="TOOL", parentObservationId="prepare"),
            dict(id="prepare", type="AGENT", parentObservationId=None),
            dict(id="finish", type="CHAIN", parentObservationId=None)]
    for row, start, end in zip(rows, (45, 1, 90), (55, 60, 99)):
        if timed or page:
            row.update(startTime=f"2025-01-01T00:00:00.{start:09d}Z" if timed else None,
                       endTime=f"2025-01-01T00:00:00.{end:09d}Z" if timed else None)
        if page:
            row.update(projectId="project", traceId="one")
    if reverse:
        rows.reverse()
    result = observations_page(rows) if page else langfuse(*rows)
    steps = result["records"]
    assert [step["parent"] for step in steps] == ([None, None, 1] if reverse else [1, None, None])
    assert result["traces"] == 1 and not result["gaps"]
    child = steps[-1 if reverse else 0]
    assert child["siblings_start_ns"] == (44 if timed else None)
    assert child["duration_ns"] == (10 if timed else None)
    assert all(step["failed"] is None for step in steps)


@pytest.mark.parametrize("fault", ["duplicate_id", "cycle", "missing_parent"])
def test_langfuse_multiple_roots_do_not_bypass_identity_checks(fault):
    def tree(trace_id):
        return [observation(projectId="sample", traceId=trace_id, id=key, parentObservationId=parent)
                for key, parent in (("child", "parent"), ("parent", None), ("peer", None))]

    first, second = tree("one"), tree("two")
    if fault == "duplicate_id":
        first.append(first[1].copy())
    elif fault == "cycle":
        first.append(dict(first[1], id="loop", parentObservationId="loop"))
    else:
        first[1]["id"] = "other"  # the requested parent exists only in the second trace
    result = observations_page(first + second)
    assert result["traces"] == 2 and result["gaps"] == {fault: 1}
    assert all(step["parent"] is None for step in result["records"][:len(first)])
    assert result["records"][len(first)]["parent"] == len(first) + 1


def test_native_and_openinference_still_require_a_single_root():
    rows = [span(1, "CHAIN"), span(2, "AGENT"), span(3, "TOOL", parent=1)]
    for result in (read(*rows), trace.load_bytes(raw(*rows))):
        assert result["gaps"]["several_roots"] == 1
        assert all(step["parent"] is None for step in result["records"])


@pytest.mark.parametrize("page", [False, True])
@pytest.mark.parametrize("start", ["1970-01-01T00:00:00Z", "1969-12-31T16:00:00-08:00", "1970-01-01T05:30:00+05:30"])
def test_langfuse_explicit_epoch_is_not_an_unset_otlp_clock(page, start):
    root = observation(type="CHAIN", id="root", parentObservationId=None, startTime=start,
                       endTime="1970-01-01T00:00:00.300Z")
    child = observation(startTime="1970-01-01T00:00:00.100Z", endTime="1970-01-01T00:00:00.230Z")
    peer = dict(root, id="peer")
    rows = [dict(r, projectId="example", traceId="trace-example") for r in (child, root, peer)]
    model, parent, other = (observations_page(rows) if page else langfuse(*rows))["records"]
    assert parent["duration_ns"] == other["duration_ns"] == 300_000_000
    assert model["parent"] == 1 and model["duration_ns"] == 130_000_000
    assert model["siblings_start_ns"] == 100_000_000 and not parent["timing_invalid"]


@pytest.mark.parametrize("start,end,ns", [
    ("1969-12-31T23:59:59.999999999Z", "1970-01-01T00:00:00.000000001Z", 2),
    ("1969-12-31T23:59:59Z", "1970-01-01T01:00:00+01:00", 1_000_000_000),
    ("1970-01-01T00:00:00Z", "1970-01-01T00:00:00Z", 0),
    ("0001-01-01T00:00:00Z", "0001-01-01T00:00:00.000000001Z", 1),
    ("9999-12-31T23:59:59Z", "9999-12-31T23:59:59.999999999Z", 999_999_999),
])
def test_langfuse_signed_and_wide_clocks(start, end, ns):
    step, = langfuse(observation(startTime=start, endTime=end))["records"]
    assert step["duration_ns"] == ns and not step["timing_invalid"]


@pytest.mark.parametrize("bad", [None, False, 0, "bad", "0000-01-01T00:00:00Z", "1970-02-30T00:00:00Z",
                                 "1970-01-01T00:00:00+24:00", "1969-12-31T23:59:59.9999999999Z"])
def test_langfuse_start_must_be_a_valid_clock(bad):
    step, = langfuse(observation(startTime=bad, endTime="1970-01-01T00:00:01Z"))["records"]
    assert step["duration_ns"] is None and step["timing_invalid"]


def test_langfuse_absent_and_reversed_intervals_and_otlp_zero():
    no_times = observation()
    del no_times["startTime"], no_times["endTime"]
    step, = langfuse(no_times)["records"]
    assert step["duration_ns"] is None and not step["timing_invalid"]
    no_times["endTime"] = "1970-01-01T00:00:00Z"
    assert langfuse(no_times)["records"][0]["timing_invalid"]
    no_times["startTime"] = "1969-12-31T23:00:00.000000001-01:00"
    assert langfuse(no_times)["records"][0]["timing_invalid"]
    zero = dict(span(1, "LLM"), startTimeUnixNano="0")
    for result in (read(zero), trace.load_bytes(raw(zero))):
        assert result["records"][0]["timing_invalid"] and result["records"][0]["duration_ns"] is None


@pytest.mark.parametrize("token", [{"doubleValue": 2300.0}, {"intValue": 2300.0}, {"intValue": "2300.0"}])
def test_recover_bad_values_without_losing_steps_or_links(token):
    def generation(i, prompt=20, cached=4, total=30):
        return span(i, "LLM", attr("llm.model_name", "example-model"), attr("llm.token_count.prompt", prompt),
                    attr("llm.token_count.prompt_details.cache_read", cached), attr("llm.token_count.completion", 10),
                    attr("llm.token_count.total", total), parent=1)

    root = span(1, "CHAIN")
    bad_tool = span(4, "TOOL", attr("tool.name", "   "), parent=1)
    good = generation(6, cached=0)
    clean = read(root, good)
    assert clean["problem_steps"] == 0
    result = read(root, generation(2, total=31), generation(3, cached=21), bad_tool, generation(5, prompt=token), good)
    assert result["problem_steps"] == 4 and len(result["records"]) == 6
    first, total, cached, tool, fractional, peer = result["records"]
    assert [first, peer] == clean["records"] and peer["cached_tokens"] == 0
    assert [r["issues"] for r in result["records"]] == [[], ["total_tokens"], ["cached_tokens"], ["tool"],
                                                         ["prompt_tokens"], []]
    assert total["total_tokens"] is cached["cached_tokens"] is tool["tool"] is fractional["prompt_tokens"] is None
    assert total["prompt_tokens"] == cached["prompt_tokens"] == 20 and fractional["cached_tokens"] == 4
    assert all(r["output_tokens"] == 10 and r["model"] == "example-model" for r in (total, cached, fractional))
    for i, row in enumerate(result["records"][1:], 1):
        assert row["parent"] == 0 and row["siblings_start_ns"] == i and row["duration_ns"] == 98 - 2 * i


def test_duplicate_measurements_and_many_errors_count_once():
    bad = span(2, "LLM", attr("llm.token_count.prompt", 100), attr("llm.token_count.prompt", 10),
               attr("llm.token_count.completion", 4), attr("llm.model_name", " "), parent=1)
    bad.update(status={"code": "hidden text"}, endTimeUnixNano="invalid")
    result = read(span(1, "AGENT"), bad, span(3, "TOOL", parent=1))
    assert result["problem_steps"] == 1 and "hidden text" not in json.dumps(result)
    row = result["records"][1]
    assert row["issues"] == ["failed", "model", "prompt_tokens", "timing"]
    assert row["failed"] is row["model"] is row["prompt_tokens"] is row["duration_ns"] is None
    assert row["output_tokens"] == 4 and row["parent"] == 0
    with pytest.raises(trace.TraceFileError):
        trace.load_bytes(raw(bad))


@pytest.mark.parametrize("key,value", [("spanId", False), ("traceId", "bad"), ("parentSpanId", "bad")])
def test_bad_identity_never_matches_or_breaks_other_links(key, value):
    bad = span(2, "TOOL", parent=1)
    bad[key] = value
    result = read(span(1, "AGENT"), bad, span(3, "LLM", parent=1))
    _, step, peer = result["records"]
    assert result["problem_steps"] == 1 and step["issues"]
    assert step["parent"] is step["siblings_start_ns"] is None and step["duration_ns"] == 96
    assert peer["parent"] == 0 and peer["siblings_start_ns"] == 2
    with pytest.raises(trace.TraceFileError):
        trace.load_bytes(raw(bad))


def test_langfuse_recovers_bad_totals_and_local_metadata_without_losing_valid_peers():
    root = observation(id="root", parentObservationId=None, type="CHAIN")
    good = observation(id="ok", usageDetails={"input": 2, "input_cached_tokens": 0, "output": 3, "total": 5})
    wrong = observation(id="sum", usageDetails={"input": 2, "input_cached_tokens": 0, "output": 3, "total": 7})
    bad = observation(id="bad", usageDetails={"input": 2300.0, "output": 5}, model=" ", level="hidden text")
    result = langfuse(root, good, wrong, bad)
    assert result["problem_steps"] == 2 and "hidden text" not in json.dumps(result)
    first, peer, total, multiple = result["records"]
    assert [first, peer] == langfuse(root, good)["records"]
    assert total == dict(peer, total_tokens=None, issues=["total_tokens"])
    assert multiple["issues"] == ["failed", "model", "prompt_tokens"]
    assert multiple["prompt_tokens"] is multiple["model"] is multiple["failed"] is None
    assert multiple["output_tokens"] == 5 and multiple["parent"] == 0 and multiple["duration_ns"] == 3


def test_missing_optional_fields_are_distinct_from_bad_metadata():
    root = span(1, "CHAIN")
    child = span(2, "TOOL", parent=1)
    del child["startTimeUnixNano"], child["endTimeUnixNano"]
    clean = read(root, child)
    assert clean["problem_steps"] == 0 and clean["records"][1]["issues"] == []
    assert all(clean["records"][1][k] is None for k in ("tool", "failed", "duration_ns", "output_tokens"))
    child["attributes"].append({"key": [], "value": {"stringValue": "hidden text"}})
    child["droppedAttributesCount"] = None
    result = read(root, child)
    assert result["problem_steps"] == 1 and result["records"][1]["issues"] == ["attributes", "dropped"]
    assert result["records"][1]["parent"] == 0
    child["attributes"] = [attr("tenant.id", "one"), attr("tenant.id", "two")]
    with pytest.raises(trace.TraceFileError):
        read(root, child)


def test_langfuse_partial_legacy_conflict_does_not_erase_independent_output():
    child = observation(usage=dict(unit="TOKENS", input=3, output=500, total=503),
                        usageDetails=dict(input_cached_tokens=45, output=500))
    row, = langfuse(child)["records"]
    assert row["cached_tokens"] is row["prompt_tokens"] is None and row["output_tokens"] == 500
    assert "cached_tokens" in row["issues"]
    child.update(usage=dict(unit="TOKENS", total=8), usageDetails=dict(input=30, input_cached_tokens=90, output=500))
    row, = langfuse(child)["records"]
    assert row["issues"] == ["usage"]
    assert row["prompt_tokens"] is row["cached_tokens"] is row["output_tokens"] is row["total_tokens"] is None
    assert row["model"] == "example-model" and row["duration_ns"] == 3


@pytest.mark.parametrize("change", [{"id": []}, {"parentObservationId": " "}, {"traceId": False}])
def test_langfuse_an_invalid_id_is_not_a_join_key(change):
    root = observation(id="root", type="CHAIN", parentObservationId=None)
    result = langfuse(root, observation(**change), observation(id="ok"))
    assert result["problem_steps"] == 1 and result["records"][1]["parent"] is None
    assert result["records"][2]["parent"] == 0


def test_langfuse_legacy_copy_of_wrong_total_keeps_matching_components():
    row, = langfuse(observation(usage=dict(unit="TOKENS", input=20, output=4, total=25),
                               usageDetails=dict(input=17, input_cached_tokens=3, output=4, total=25)))["records"]
    assert row["issues"] == ["total_tokens"] and row["total_tokens"] is None
    assert (row["prompt_tokens"], row["cached_tokens"], row["output_tokens"]) == (20, 3, 4)


@pytest.mark.parametrize("legacy_total,detail_total", [(524, None), (526, None), (524, 526), (524, 525), (525, 524)])
def test_langfuse_disputed_total_alone_does_not_hide_corroborated_components(legacy_total, detail_total):
    details = dict(input=300, input_cached_tokens=200, output=25)
    if detail_total is not None:
        details["total"] = detail_total
    child = observation(usage=dict(unit="TOKENS", input=500, output=25, total=legacy_total), usageDetails=details)
    result = langfuse(observation(id="root", type="AGENT", parentObservationId=None), child)
    row = result["records"][1]
    assert result["problem_steps"] == 1 and row["issues"] == ["total_tokens"]
    assert (row["prompt_tokens"], row["cached_tokens"], row["output_tokens"], row["total_tokens"]) == (500, 200, 25, None)
    assert row["parent"] == 0 and row["duration_ns"] == 3 and row["model"] == "example-model"


@pytest.mark.parametrize("detail_total", [None, 524, 526])
@pytest.mark.parametrize("legacy,expected", [
    ({"input": 500}, (500, 200, None)), ({"output": 25}, (None, None, 25)),
    ({"input": 500, "output": 0}, (500, 200, None)), ({"input": 0, "output": 25}, (None, None, 25)),
    ({"input": 500.0, "output": 25}, (None, None, 25)), ({}, (None, None, None)),
])
def test_langfuse_ambiguous_sum_keeps_only_independently_confirmed_sides(detail_total, legacy, expected):
    details = dict(input=300, input_cached_tokens=200, output=23, output_reasoning_tokens=2)
    if detail_total is not None:
        details["total"] = detail_total
    result = langfuse(observation(usage=dict(unit="TOKENS", total=524, **legacy), usageDetails=details))
    row, = result["records"]
    assert result["problem_steps"] == 1 and row["issues"] and row["total_tokens"] is None
    assert (row["prompt_tokens"], row["cached_tokens"], row["output_tokens"]) == expected


@pytest.mark.parametrize("status,expected,problem", [
    ({}, True, False), ({"code": "STATUS_CODE_UNSET"}, True, False), ({"code": 2}, True, False),
    ({"code": "STATUS_CODE_OK"}, None, True), ({"code": 1}, None, True),
    ({"code": False}, True, True), ({"code": 99}, True, True), (None, True, True), ([], True, True),
])
def test_independent_error_signal_and_status_conflict(status, expected, problem):
    child = dict(span(2, "TOOL", attr("error.type", "hidden text"), parent=1), status=status)
    result = read(span(1, "CHAIN"), child)
    step = result["records"][1]
    assert step["failed"] is expected and step["parent"] == 0 and step["siblings_start_ns"] == 1
    assert result["problem_steps"] == int(problem) and step["issues"] == (["failed"] if problem else [])
    assert "hidden text" not in json.dumps(result)


@pytest.mark.parametrize("bad", [{"tenant.id": "hidden text"}, {"key": "tenant.id", "value": {"stringValue": "hidden text"}},
                                 None, "hidden text", False])
@pytest.mark.parametrize("where", ["span", "scope", "resource"])
def test_unreadable_scope_containers_are_not_empty_attributes(where, bad):
    from prefixwise.export_readers import load_bytes

    doc = json.loads(raw(span(1, "CHAIN"), span(2, "LLM", parent=1)))
    batch = doc["resourceSpans"][0]
    batch["resource"] = {"attributes": [attr("tenant.id", "example")]}
    scope = batch["scopeSpans"][0]
    holder = {"resource": batch["resource"], "scope": scope.setdefault("scope", {}), "span": scope["spans"][1]}[where]
    holder["attributes"] = bad
    for value in (doc, [doc]):
        with pytest.raises(trace.TraceFileError) as exc:
            load_bytes(json.dumps(value).encode(), format="openinference")
        assert "hidden text" not in str(exc.value)


def test_valid_inherited_scope_keeps_local_recovery_but_bad_tenant_rejects():
    from prefixwise.export_readers import load_bytes

    child = span(2, "LLM", attr("llm.token_count.prompt", {"doubleValue": 2300.0}), parent=1)
    doc = json.loads(raw(span(1, "AGENT"), child))
    batch = doc["resourceSpans"][0]
    batch["resource"] = {"attributes": [attr("tenant.id", "example")]}
    result = load_bytes(json.dumps(doc).encode(), format="openinference")
    assert result["records"][1]["parent"] == 0 and result["records"][1]["issues"] == ["prompt_tokens"]
    attributes = batch["scopeSpans"][0]["spans"][1]["attributes"]
    for value in ("other", " ", {"boolValue": True}):
        attributes.append(attr("tenant.id", value))
        with pytest.raises(trace.TraceFileError):
            load_bytes(json.dumps(doc).encode(), format="openinference")
        attributes.pop()


@pytest.mark.parametrize("value", [0, 1, 2**32 - 1, 2**32, 2**32 + 1, 10**15, -1, False, 1.0, "2", None, {}])
def test_observed_dropped_attribute_count_is_uint32(value):
    child = dict(span(2, "LLM", attr("llm.token_count.prompt", 20), parent=1), droppedAttributesCount=value)
    result = read(span(1, "CHAIN"), child)
    row = result["records"][1]
    valid = type(value) is int and 0 <= value <= 4_294_967_295
    assert row["dropped"] is (bool(value) if valid else None)
    assert row["issues"] == ([] if valid else ["dropped"])
    assert result["problem_steps"] == int(not valid)
    assert result["gaps"] == ({"dropped_attributes": 1} if valid and value else {})
    assert row["parent"] == 0 and row["duration_ns"] == 96 and row["prompt_tokens"] == 20
