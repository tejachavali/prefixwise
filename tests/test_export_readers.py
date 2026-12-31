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


def test_native_and_openinference_still_require_a_single_root():
    rows = [span(1, "CHAIN"), span(2, "AGENT"), span(3, "TOOL", parent=1)]
    for result in (read(*rows), trace.load_bytes(raw(*rows))):
        assert result["gaps"]["several_roots"] == 1
        assert all(step["parent"] is None for step in result["records"])


def test_native_and_openinference_zero_clock_is_unset():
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
