"""Paired synthetic exports. No provider, collector or running app."""

import json
import os
import socket
from pathlib import Path

import pytest

from prefixwise import execution, registry, trace_file
from prefixwise.classifier import NO_CACHED_COUNT
from prefixwise.cli import main
from test_agent_findings import ORIGIN, during, flow, tool
from test_inspect import MARK, attr, chat, otlp, row, span, waste, write


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("filter-trace must be offline")
    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


def copy(source, root, app="filtered"):
    return main(["filter-trace", str(source), "--registry", str(root), "--app", app])


def test_saved_copy_and_diagnosis_use_only_structure(tmp_path, capsys, monkeypatch):
    rows = flow(name=MARK)
    rows[1]["attributes"] += [attr("prefixwise.exact_input", "b" * 64), attr(MARK, {"values": [{MARK: MARK}]})]
    rows[2].update(events=[{"name": MARK}], links=[{MARK: MARK}], traceState=MARK)
    source = Path(write(tmp_path, otlp(*reversed(rows), resource={"tenant.id": MARK}), name=MARK))
    original = source.read_bytes()
    before = execution.analyze(trace_file.load_bytes(original), include_agent_findings=True)
    publish = registry._register

    def check_bytes(root, app, lines):
        # Even a temporary registry write must use the completed, filtered bytes.
        data, = lines
        assert isinstance(data, bytes)
        for token in (MARK, str(ORIGIN), rows[0]["traceId"], "b" * 64, *(r["spanId"] for r in rows)):
            assert token.encode() not in data
        publish(root, app, [data])

    monkeypatch.setattr(registry, "_register", check_bytes)
    assert copy(source, tmp_path) == 0
    saved = tmp_path / "filtered" / "trace.jsonl"
    assert saved.stat().st_mode & 0o777 == 0o600 and saved.parent.stat().st_mode & 0o777 == 0o700
    assert source.read_bytes() == original
    assert list(saved.parent.iterdir()) == [saved]
    assert main(["diagnose", "--registry", str(tmp_path), "--app", "filtered", "--json"]) == 0
    out, err = capsys.readouterr()
    assert not err and MARK not in out and "not anonymous" in out
    after = registry.app_report(tmp_path, "filtered", "diagnose")
    assert [f["kind"] for f in before["findings"]] == ["failure", "repeated_tool", "output_concentration"]
    assert before["findings"] == after["findings"]
    assert trace_file.inspect_file(str(source)) == trace_file.inspect_file(str(saved))
    source.write_bytes(original.replace(MARK.encode(), b"another-marker"))
    assert copy(source, tmp_path, "renamed") == 0
    assert saved.read_bytes() == (tmp_path / "renamed" / "trace.jsonl").read_bytes()


def test_trace_local_tools_clocks_parent_links_and_absence(tmp_path):
    docs = []
    for i in (1, 2):
        root = during(span(1), 10 * i, 10 * i + 4)
        child = tool(2, 10 * i + 1, 10 * i + 2, name=f"{MARK}-{i}", failed=False)
        child["status"] = {"code": 1, "message": MARK}
        missing = dict(chat(3, 1, prompt=123), droppedAttributesCount=1)
        for item in (root, child, missing):
            item["traceId"] = f"{i:032x}"
        docs.append(otlp(child, root, missing))
    assert copy(write(tmp_path, *docs), tmp_path) == 0
    saved = (tmp_path / "filtered" / "trace.jsonl").read_bytes()
    assert MARK.encode() not in saved
    spans = [s for _, doc in trace_file._documents(saved.decode(), "OTLP") for s, _ in trace_file._spans(doc)]
    assert len({s["traceId"] for s in spans}) == 2 and len({s["spanId"] for s in spans}) == 6
    for child, root, missing in (spans[:3], spans[3:]):
        assert child["parentSpanId"] == root["spanId"] and child["status"] == {"code": 1}
        assert root["startTimeUnixNano"] == "1" and child["startTimeUnixNano"] == "1000000001"
        assert trace_file._attributes(child, "span")["gen_ai.tool.name"] == "tool 1"
        assert "startTimeUnixNano" not in missing and "status" not in missing
        assert trace_file._attributes(missing, "span") == {"gen_ai.operation.name": "chat", "gen_ai.usage.input_tokens": 123}
    loaded = trace_file.load_bytes(saved)
    assert loaded["records"][2]["dropped"] and loaded["records"][2]["cached_tokens"] is None


def test_otlp_keeps_normalized_cache_facts_only(tmp_path):
    first = chat(1, prompt=500, cached=0, prefixwise__cache__cause="history_edit",
                 prefixwise__cache__avoidable_tokens=400, prefixwise__cache__legit=False,
                 prefixwise__cache__detail=MARK, prefixwise__cache__evidence=MARK)
    second = chat(2, trace=2, prompt=100, cached=0, prefixwise__cache__evidence=NO_CACHED_COUNT)
    source = write(tmp_path, otlp(first), otlp(second))
    assert copy(source, tmp_path) == 0
    saved = tmp_path / "filtered" / "trace.jsonl"
    assert MARK not in saved.read_text()
    assert trace_file.inspect_file(str(saved)) == trace_file.inspect_file(source)
    after = trace_file.load_bytes(saved.read_bytes())["records"]
    assert after[0]["cached_tokens"] == 0 and after[1]["cached_tokens"] is None


def test_failed_cause_only_span_needs_no_verdict_or_provider_identity():
    from prefixwise.trace_filter import filter_bytes

    call = span(1, prefixwise__provider=MARK, error__type=MARK)
    result = filter_bytes(json.dumps(otlp(call)).encode())
    assert MARK.encode() not in result
    saved, _ = next(trace_file._spans(json.loads(result)))
    assert trace_file._attributes(saved, "span") == {"prefixwise.provider": ""}
    record, = trace_file.load_bytes(result)["records"]
    assert record["operation"] == "cache" and record["failed"]
    assert record["cause"] is record["legit"] is record["avoidable_tokens"] is None


@pytest.mark.parametrize("operation", ["cache", "chat"])
def test_failed_and_unclassified_calls_keep_other_verdicts(tmp_path, operation):
    # Native cause and genai exports omit the verdict on failures and unclassified successes.
    call = span if operation == "cache" else chat
    extra = {"prefixwise__provider": MARK, "prefixwise__model": MARK} if operation == "cache" else {}
    source = write(tmp_path, otlp(
        span(1), call(2, 1, **extra, gen_ai__usage__input_tokens=4000, gen_ai__usage__cache_read__input_tokens=250,
                      prefixwise__cache__cause="tool_reserialize",
                      prefixwise__cache__avoidable_tokens=3000, prefixwise__cache__legit=False),
        dict(call(3, 1, **extra, error__type=MARK), status={"code": 2, "message": MARK}),
        call(4, 1, **extra, prefixwise__recorded=False), chat(5, 1, prompt=100, cached=40)))
    before = registry.diagnose_file(source)
    assert copy(source, tmp_path) == 0
    assert MARK not in (tmp_path / "filtered" / "trace.jsonl").read_text()
    after = registry.app_report(tmp_path, "filtered", "diagnose")
    for key in ("graph", "review", "findings"):
        assert after[key] == before[key]
    requests = after["review"]["requests"]
    assert (requests["read"], requests["judged"], requests["failed"], requests["no_usage"]) == (4, 1, 1, 1)
    assert after["review"]["findings"][0]["avoidable_tokens"] == 3000


def test_unknown_operation_missing_parent_and_collision_with_local_ids(tmp_path):
    first = dict(span(1, gen_ai__operation__name=MARK, error__type=MARK),
                 traceId="a" * 24 + "00000001", spanId="ffffffff00000001", parentSpanId="ffffffff00000002")
    source = write(tmp_path, otlp(first))
    assert copy(source, tmp_path) == 0
    saved = tmp_path / "filtered" / "trace.jsonl"
    text = saved.read_text()
    assert not any(v in text for v in (MARK, first["traceId"], first["spanId"], first["parentSpanId"]))
    span_copy, _ = next(trace_file._spans(json.loads(text)))
    assert set(span_copy) == {"traceId", "spanId", "parentSpanId", "status", "attributes"}
    assert span_copy["attributes"] == [] and span_copy["status"] == {"code": 2}
    assert trace_file.inspect_file(str(saved)) == trace_file.inspect_file(source)


def test_ledger_reuses_verdict_and_distinguishes_unknown_cache_from_zero(tmp_path):
    source = write(tmp_path, waste(1, "history_edit", 50, latency_ms=3),
                   row(2, cached_tokens=0, evidence=NO_CACHED_COUNT, detail="usage_only", cause="unknown"),
                   row(3, cached_tokens=0, latency_ms=1e-7), {**row(4, status=503), MARK: [MARK]})
    assert copy(source, tmp_path) == 0
    saved = tmp_path / "filtered" / "trace.jsonl"
    assert MARK not in saved.read_text()
    rows = [json.loads(line) for line in saved.read_text().splitlines()]
    assert all(set(r) <= {"request_id", "api", "edge", "status", "error", "latency_ms", "cause", "legit",
                          "prompt_tokens", "cached_tokens", "avoidable_tokens", "completion_tokens"} for r in rows)
    assert rows[1]["cached_tokens"] is None and rows[2]["cached_tokens"] == 0
    assert rows[0]["latency_ms"] == 3 and rows[3]["status"] == 503
    # A positive observation that rounds to zero ns must not become missing.
    assert trace_file.load_bytes(saved.read_bytes())["records"][2]["duration_ns"] == 0
    assert trace_file.inspect_file(str(saved)) == trace_file.inspect_file(source)


@pytest.mark.parametrize("docs", [
    [otlp(chat(1), resource={"tenant.id": MARK}), otlp(chat(2, trace=2), resource={"tenant.id": "other"})],
    [otlp(chat(1, tenant__id=MARK), resource={"tenant.id": "other"})],
    [row(1, org=MARK), row(2)], [row(1), row(1)], [otlp(chat(1), chat(1))],
    [otlp(chat(1, prompt=False))], [otlp(chat(1, prompt=9, cached=10))],
    [otlp(chat(1, gen_ai__usage__output_tokens=10**15))],
    [otlp(span(1, prefixwise__cache__cause="tool_reserialize", prefixwise__cache__avoidable_tokens=3000,
               prefixwise__cache__legit=False))],
    [otlp(dict(chat(1), status={"code": MARK}))], [otlp(dict(chat(1), startTimeUnixNano=MARK))],
    [row(1), MARK], ['{"' + MARK + '":' + '[' * 3000 + '0' + ']' * 3000 + '}'],
    [row(1), otlp(chat(1))], [otlp(chat(1)), '{"x":1,"x":2}'],
])
def test_refusals_do_not_echo_or_publish(tmp_path, docs, capsys):
    source = Path(write(tmp_path, *docs, name=MARK))
    assert copy(source, tmp_path) == 2
    out, err = capsys.readouterr()
    assert not out and err and MARK not in err and str(tmp_path) not in err
    assert list(tmp_path.iterdir()) == [source]


def test_file_boundaries_and_publication_failure(tmp_path, capsys, monkeypatch):
    source = Path(write(tmp_path, otlp(chat(1)), name=MARK))
    alias = tmp_path / "alias"
    alias.symlink_to(source)
    assert copy(alias, tmp_path) == 2
    assert copy(source, tmp_path, "../outside") == 2
    alias.unlink()
    alias.symlink_to(tmp_path, target_is_directory=True)
    assert copy(source, alias) == copy(source, tmp_path, "alias") == 2
    assert not (tmp_path / "filtered").exists()
    with monkeypatch.context() as patch:
        patch.setattr(trace_file, "MAX_BYTES", 20)
        assert copy(source, tmp_path) == 2
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise OSError(MARK)
        patch.setattr(os, "link", fail)
        assert copy(source, tmp_path) == 2
    assert not (tmp_path / "filtered").exists()
    assert copy(source, tmp_path) == 0
    saved = tmp_path / "filtered" / "trace.jsonl"
    before = saved.read_bytes()
    assert copy(source, tmp_path) == 2 and saved.read_bytes() == before
    assert MARK not in str(capsys.readouterr())


def test_paired_diagnostics_including_permitted_repeat_and_content_loss(tmp_path):
    # The content check is a fixture oracle, not a Prefixwise detector. Missing input means abstain.
    def check(raw):
        loaded = trace_file.load_bytes(raw)
        findings = execution.analyze(loaded, include_agent_findings=True)["findings"]
        failures = [i for i, r in enumerate(loaded["records"]) if r["failed"]]
        assert bool(failures) == bool(findings)
        if failures:
            assert [f["kind"] for f in findings] == ["failure"]
            assert findings[0]["failed"] == 1 and findings[0]["operation"] == "execute_tool"
        # The diagnostic is aggregate. Check the call position separately in the records.
        spans = [s for _, doc in trace_file._documents(raw.decode(), "OTLP") for s, _ in trace_file._spans(doc)]
        wrong = []
        for i, s in enumerate(spans[1:], 1):
            arguments = trace_file._attributes(s, "span").get("gen_ai.tool.call.arguments")
            if arguments is None:
                return findings, failures, None
            if json.loads(arguments)["amount"] != 20:
                wrong.append(i)
        return findings, failures, wrong

    for case in ("failure", "wrong_amount", "allowed_retry", "healthy"):
        for i in range(4):
            root = during(span(1), 0, 15)
            origin = 1 + i % 2
            calls = [tool(n + 1, i + n, i + n + 1, name=MARK if case == "allowed_retry" else f"tool_{n}",
                          failed=case == "failure" and n == origin) for n in (1, 2)]
            if case == "allowed_retry":  # the fixture allows one resend of this read-only call
                calls[1]["attributes"].append(attr("http.request.resend_count", 1))
            for n, call in enumerate(calls, 1):
                value = 21 if case == "wrong_amount" and n == origin else 20
                args = next(a for a in call["attributes"] if a["key"] == "gen_ai.tool.call.arguments")
                args["value"] = {"stringValue": json.dumps({"amount": value})}
            source = Path(write(tmp_path, otlp(root, *calls)))
            name = f"sample-{case.replace('_', '-')}-{i}"
            assert copy(source, tmp_path, name) == 0
            before, after = check(source.read_bytes()), check((tmp_path / name / "trace.jsonl").read_bytes())
            assert after[:2] == before[:2]
            assert before[1] == ([origin] if case == "failure" else [])
            assert before[2] == ([origin] if case == "wrong_amount" else [])
            assert after[2] is None  # not a negative result


def test_exact_input_finding_is_lost_not_reconstructed_from_aliases(tmp_path):
    calls = [dict(chat(i, trace=i, tenant__id=MARK, prefixwise__request_id=f"{MARK}-{i}",
                       prefixwise__exact_input="a" * 64, prefixwise__exact_scope="b" * 64), status={"code": 1})
             for i in (1, 2)]
    source = write(tmp_path, otlp(*calls))
    before = registry.diagnose_file(source)
    assert copy(source, tmp_path) == 0
    after = registry.app_report(tmp_path, "filtered", "diagnose")
    assert before["observations"]["repeated"]["additional_calls"] == 1
    assert len(before["findings"]) == 1
    assert "repeated" not in after["observations"] and not after["findings"]
    assert before["review"] == after["review"]


@pytest.mark.parametrize("doc", [
    {**row(1, error=MARK, org=MARK), "user": {"email": MARK}, "messages": [{"content": MARK}]},
    otlp(chat(1, gen_ai__input__messages=MARK, gen_ai__output__messages=MARK, enduser__id=MARK,
              gen_ai__tool__call__result=MARK, prefixwise__request_id=MARK), resource={"service.name": MARK}),
])
def test_filter_bytes_before_any_storage(doc, tmp_path, monkeypatch):
    from prefixwise.trace_filter import filter_bytes

    def blocked(*args, **kwargs):
        pytest.fail("in-memory filtering must not access files")

    original = json.dumps(doc).encode()
    with monkeypatch.context() as patch:
        for api in ("builtins.open", "io.open", "os.open"):
            patch.setattr(api, blocked)
        result = filter_bytes(original)
        assert isinstance(result, bytes) and MARK.encode() not in result
        assert filter_bytes(original.replace(MARK.encode(), b"other-person")) == result
    assert trace_file.load_bytes(original)["records"] == trace_file.load_bytes(result)["records"]
    source = write(tmp_path, doc, name=MARK)
    pending = []
    link = os.link

    def check_stage(name, destination, **kwargs):
        pending.append((tmp_path / "filtered" / name).read_bytes())
        link(name, destination, **kwargs)

    monkeypatch.setattr(os, "link", check_stage)
    assert copy(source, tmp_path) == 0
    assert pending == [result] == [(tmp_path / "filtered" / "trace.jsonl").read_bytes()]


def test_byte_errors_are_value_free_and_no_partial_export(monkeypatch, tmp_path):
    from prefixwise.trace_filter import filter_bytes

    def blocked(*args, **kwargs):
        pytest.fail("invalid input must not reach registry")

    monkeypatch.setattr(registry, "_register", blocked)
    bad = json.dumps({**row(2), "schema_version": 832734}).encode()
    prefix = json.dumps(row(1)).encode() + b"\n"
    for raw in (prefix + bad, prefix + b"\xff" + MARK.encode(), MARK, None):
        with pytest.raises(trace_file.TraceFileError) as err:
            filter_bytes(raw)
        assert not err.value.__context__ and MARK not in str(err.value) and "832734" not in str(err.value)
    assert copy(write(tmp_path, row(1), bad.decode()), tmp_path) == 2
    small = b'{"request_id":"x","prompt_tokens":1,"cached_tokens":1,"avoidable_tokens":0,"cause":"none"}'
    monkeypatch.setattr(trace_file, "MAX_BYTES", len(small))
    with pytest.raises(trace_file.TraceFileError):  # valid input, output expands beyond the limit
        filter_bytes(small)


@pytest.mark.parametrize("fault", [False, True])
def test_ledger_diagnosis_preserves_review_not_price_or_phases(tmp_path, fault):
    source = write(tmp_path, {**(waste(1, "history_edit", 50) if fault else row(1)),
                              "cost": 0.003, "first_token_ns": 1000, "latency_ms": 3})
    before = registry.diagnose_file(source)
    assert copy(source, tmp_path) == 0
    after = registry.app_report(tmp_path, "filtered", "diagnose")
    assert before["review"] == after["review"] and before["latency"] == after["latency"]
    assert [x["cause"] for x in before["review"]["findings"]] == (["history_edit"] if fault else [])
    assert set(before["observations"]) == {"pricing", "generation"} and not after["observations"]
