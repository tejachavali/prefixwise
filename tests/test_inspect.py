"""`prefixwise inspect PATH`: one trace file read offline (a ledger export or OTLP JSON). What it must get right:
calls join by span ids only; the review is `review` only on Prefixwise's own verdicts, `observe` on bare token
counts and `abstain` when ids or counts cannot be trusted; a missing count is not zero; and nothing from the file
(an id, a name, a model, an attribute value) comes back out. Every row and span here is made up."""

import base64
import json

import pytest

from prefixwise import trace_file
from prefixwise.classifier import CACHE_NOT_REPORTED, NO_CACHED_COUNT, MissCause
from prefixwise.cli import main
from prefixwise.findings import CAUSE_PLAIN, findings
from prefixwise.ledger import SCHEMA_VERSION, Ledger, LedgerEntry
from prefixwise.next_step import FIX_PLAIN
from prefixwise.sinks import JSONLSink, row_dict
from prefixwise.trace_file import ABSTAIN, OBSERVE, REVIEW, TraceFileError, inspect_file, render

MARK = "do-not-print-7f3a"  # stands in for every id, name and text a file holds: it must never be printed


def attr(key, value):
    kind = {bool: "boolValue", int: "intValue", str: "stringValue"}.get(type(value), "arrayValue")
    return {"key": key, "value": {kind: str(value) if kind == "intValue" else value}}  # an int64 travels as a string


def span(n, parent=None, trace=1, **attrs):
    """A span with made-up ids; keyword `gen_ai__usage__input_tokens=5` is attribute gen_ai.usage.input_tokens."""
    out = {"traceId": f"{trace:032x}", "spanId": f"{n:016x}", "name": MARK, "kind": 3,
           "attributes": [attr(k.replace("__", "."), v) for k, v in attrs.items()]}
    if parent is not None:
        out["parentSpanId"] = f"{parent:016x}"
    return out


def otlp(*spans, resource=None):
    return {"resourceSpans": [{"resource": {"attributes": [attr(k, v) for k, v in
                                                           {"service.name": MARK, **(resource or {})}.items()]},
                               "scopeSpans": [{"scope": {"name": MARK}, "spans": list(spans)}]}]}


def chat(n, parent=None, prompt=None, cached=None, trace=1, **attrs):
    """A model-call span as a GenAI instrumentation writes it; with `verdict(...)` in attrs, as Prefixwise does."""
    usage = {"gen_ai__usage__input_tokens": prompt, "gen_ai__usage__cache_read__input_tokens": cached}
    return span(n, parent, trace, gen_ai__operation__name="chat", gen_ai__provider__name=MARK,
                gen_ai__request__model=MARK, **{k: v for k, v in usage.items() if v is not None}, **attrs)


def verdict(cause, legit=None, avoidable=0):
    out = {"prefixwise__cache__cause": cause, "prefixwise__cache__avoidable_tokens": avoidable,
           "prefixwise__session_id": MARK}
    return out if legit is None else {**out, "prefixwise__cache__legit": legit}


def entry(i=0, **changes):
    base = dict(session_id=MARK, agent_id=MARK, provider="openai", model=MARK, cause="none", legit=None,
                prompt_tokens=6000, cached_tokens=5500, avoidable_tokens=0, avoidable_cost=None, request_id=f"{MARK}-{i}",
                api="chat", edge="prefixwise-proxy/0.19.0", evidence=MARK)
    return LedgerEntry(**{**base, **changes})


def row(i=0, **changes):
    """A ledger row as the JSON Lines sink writes it."""
    return row_dict(entry(i, **changes), at=1.0)


def waste(i, cause, tokens, **changes):
    return row(i, cause=cause, legit=False, cached_tokens=0, avoidable_tokens=tokens, **changes)


def write(tmp_path, *docs, name="trace.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(d if isinstance(d, str) else json.dumps(d) for d in docs) + "\n")
    return str(path)


def read(tmp_path, *docs):
    """The report for a file of these documents, having checked that nothing from the file is in it."""
    report = inspect_file(write(tmp_path, *docs))
    assert MARK not in json.dumps(report) and MARK not in render(report)
    return report


def groups(report):
    return {(n["layer"], n["operation"], n["evidence"]): n["count"] for n in report["graph"]["nodes"]}


def links(report):
    nodes = report["graph"]["nodes"]
    return {(nodes[e["from"]]["operation"], nodes[e["to"]]["operation"]): e["count"] for e in report["graph"]["edges"]}


def gaps(report):
    return {g["gap"]: g["count"] for g in report["graph"]["gaps"]}


# -- the two kinds of file --------------------------------------------------------------

def test_a_ledger_export_and_the_sink_file_give_the_same_answer_as_the_report(tmp_path, capsys):
    ledger, sink_path, export_path = (str(tmp_path / n) for n in ("l.db", "sink.jsonl", "export.jsonl"))
    led = Ledger(ledger)
    led.add_sink(JSONLSink(sink_path))
    for e in (entry(0, cause="first_write", legit=True, cached_tokens=0), entry(1),
              entry(2, cause="volatile_system", legit=False, cached_tokens=0, avoidable_tokens=4200),
              entry(3, cause="tool_reserialize", legit=False, cached_tokens=500, avoidable_tokens=5000),
              entry(4, cause=None, prompt_tokens=0, cached_tokens=0, status=529, error="overloaded"),
              entry(5, edge="litellm/1.113.2", api="messages")):
        led.record(e)
    first = findings(led)["first"]
    led.close()
    assert main(["export", "--ledger", ledger, "-o", export_path]) == 0
    capsys.readouterr()
    report = inspect_file(sink_path)
    assert report == inspect_file(export_path)
    assert report["source"] == "ledger" and report["graph"]["records"] == 6
    # each row twice: the edge that recorded it, and the API it names (LiteLLM's layer is not known from its name)
    assert groups(report) == {("gateway", "proxy", "observed"): 5, ("unknown", "callback", "observed"): 1,
                              ("provider", "chat", "inferred"): 6}
    assert report["graph"]["edges"] == [] and report["graph"]["linked"] == 0 and gaps(report) == {"flat_ledger": 6}
    assert report["graph"]["layers_seen"] == ["gateway", "provider"]
    assert report["graph"]["layers_not_seen"] == ["app", "sdk", "engine", "retrieval"]
    r = report["review"]
    assert r["status"] == REVIEW
    assert r["requests"] == {"read": 6, "judged": 5, "failed": 1, "dropped": 0, "invalid": 0, "no_usage": 0,
                             "zero_usage": 0, "unjudged": 0, "undetermined": 0}
    assert [(f["cause"], f["requests"], f["avoidable_tokens"]) for f in r["findings"]] == [
        ("tool_reserialize", 1, 5000), ("volatile_system", 1, 4200)]
    # the same first cause, in the same words, as `prefixwise report` on that ledger
    top = r["findings"][0]
    assert (top["cause"], top["what"], top["fix"]) == (first["cause"], first["what"], first["fix"])
    assert MARK not in json.dumps(report)


def test_spans_join_by_span_id_across_batches_and_out_of_order(tmp_path):
    report = read(tmp_path,
                  otlp(chat(2, 1, 4000, 3000), span(3, 2, gen_ai__operation__name="execute_tool")),
                  otlp(span(1, gen_ai__operation__name="invoke_agent"),
                       span(4, 1, gen_ai__operation__name="retrieval"),
                       span(5, 1, gen_ai__operation__name="embeddings")))
    assert report["source"] == "otlp"
    assert groups(report) == {("app", "invoke_agent", "inferred"): 1, ("provider", "chat", "inferred"): 1,
                              ("app", "execute_tool", "inferred"): 1, ("retrieval", "retrieval", "inferred"): 1,
                              ("provider", "embeddings", "inferred"): 1}
    assert links(report) == {("invoke_agent", "chat"): 1, ("chat", "execute_tool"): 1,
                             ("invoke_agent", "retrieval"): 1, ("invoke_agent", "embeddings"): 1}
    g = report["graph"]
    assert (g["records"], g["traces"], g["linked"], g["gaps"]) == (5, 1, 4, [])
    assert g["layers_not_seen"] == ["sdk", "gateway", "engine"]


def test_one_pretty_printed_otlp_document_reads_like_one_per_line(tmp_path):
    doc = otlp(span(1, gen_ai__operation__name="invoke_agent"), chat(2, 1, 900, 0))
    path = tmp_path / "trace.json"
    path.write_text("\ufeff" + json.dumps(doc, indent=2))  # some exporters start the file with a byte order mark
    assert inspect_file(str(path)) == read(tmp_path, doc)


def test_a_link_is_shown_only_where_the_ids_prove_it(tmp_path):
    # same service, model and second; the tool span names a parent that is not in the file
    report = read(tmp_path, otlp(span(1, gen_ai__operation__name="invoke_agent"), chat(2, 1, 800, 0),
                                 span(3, 9, gen_ai__operation__name="execute_tool"),
                                 chat(4, None, 800, 0, trace=2)))
    assert links(report) == {("invoke_agent", "chat"): 1}
    assert gaps(report) == {"missing_parent": 1} and report["graph"]["traces"] == 2
    assert report["review"]["status"] == OBSERVE  # a missing parent hides a link, not a call


@pytest.mark.parametrize("gap,spans", [
    ("missing_identity", [{"spanId": f"{1:016x}"}]),
    ("missing_identity", [span(1), chat(2, 1, 700, 0), {"traceId": f"{1:032x}"}]),
    ("duplicate_id", [span(1), chat(2, 1, 700, 0), chat(2, 1, 700, 0)]),
    ("cycle", [chat(1, 2, 700, 0), span(2, 1)]),
    ("cycle", [chat(1, 1, 700, 0)]),
    ("several_roots", [span(1), span(2), chat(3, 1, 700, 0)]),
])
def test_a_trace_with_untrustworthy_ids_is_not_joined_and_the_review_abstains(tmp_path, gap, spans):
    report = read(tmp_path, otlp(*spans, span(1, trace=2, gen_ai__operation__name="invoke_agent"),
                                 chat(2, 1, 700, 0, trace=2)))
    assert gaps(report)[gap] == 1
    assert links(report) == {("invoke_agent", "chat"): 1}  # the other trace is still joined
    r = report["review"]
    assert (r["status"], r["findings"], r["notes"]) == (ABSTAIN, [], [trace_file.IDENTITY_TEXT])


def test_a_layer_comes_from_the_edge_or_the_operation_never_from_a_provider_name(tmp_path):
    report = read(tmp_path, otlp(
        span(1, gen_ai__provider__name="openai", gen_ai__request__model="gpt-" + MARK),  # a provider, no operation
        dict(span(2, 1, http__route=MARK), kind=2),                                      # some server
        dict(span(3, 1, http__route=MARK), kind="SPAN_KIND_SERVER"),
        span(4, 1, db__system__name=MARK),                                               # a database call
        span(5, 1, gen_ai__operation__name="invoke_workflow"),                           # an operation not read here
        span(6, 1, gen_ai__operation__name=MARK),
        span(7, 1, **{"prefixwise__provider": "openai", **verdict("none")})))            # PREFIXWISE_OTEL=cause
    assert groups(report) == {("provider", "unknown", "inferred"): 1, ("unknown", "request", "inferred"): 2,
                              ("unknown", "unknown", "unknown"): 3, ("unknown", "cache", "observed"): 1}
    assert report["graph"]["layers_seen"] == ["provider"] and gaps(report) == {"unknown_operation": 4}
    rows = read(tmp_path, row(0, edge="prefixwise-wrap/0.19.0"), row(1, edge="import-gateway"),
                row(2, edge="prefixwise-asgi/0.19.0"), row(3, edge="my-router/1.4.0", api="generate_content"),
                row(4, edge=None, api=None), row(5, edge=MARK + " not an edge name"))
    assert groups(rows) == {("sdk", "sdk", "observed"): 1, ("gateway", "import", "observed"): 1,
                            ("unknown", "asgi", "observed"): 1, ("unknown", "unknown", "unknown"): 3,
                            ("provider", "chat", "inferred"): 4, ("provider", "generate_content", "inferred"): 1}
    assert rows["graph"]["layers_seen"] == ["sdk", "gateway", "provider"]


# -- the review -------------------------------------------------------------------------

def test_review_lists_causes_by_avoidable_tokens_whatever_the_order_or_the_price(tmp_path):
    rows = [waste(0, "history_edit", 600, avoidable_cost=0.01), waste(1, "volatile_system", 1000),
            waste(2, "tool_reserialize", 1000, avoidable_cost=90.0), waste(3, "history_edit", 500),
            row(4), row(5, cause="ttl_expired", legit=True, cached_tokens=0)]
    report = read(tmp_path, *rows)
    assert report["review"] == read(tmp_path, *reversed(rows))["review"]
    r = report["review"]
    assert r["status"] == REVIEW
    assert [(f["cause"], f["requests"], f["avoidable_tokens"]) for f in r["findings"]] == [
        ("history_edit", 2, 1100), ("tool_reserialize", 1, 1000), ("volatile_system", 1, 1000)]
    for f in r["findings"]:
        assert f["support"] == REVIEW and f["what"] == CAUSE_PLAIN[f["cause"]] and f["fix"] == FIX_PLAIN[f["cause"]]
        assert set(f) == {"support", "cause", "what", "requests", "avoidable_tokens", "fix"}  # tokens, never dollars
    assert r["notes"][0] == trace_file.RANKED_TEXT and "not what a fix would save" in r["notes"][0]
    text = render(report)
    assert "Cache review: REVIEW" in text and "1. earlier messages were rewritten (2 requests, 1,100 tokens" in text
    assert "$" not in text and "%" not in text


def test_token_counts_without_a_verdict_are_observed_and_no_cause_is_named(tmp_path):
    report = read(tmp_path, otlp(span(1, gen_ai__operation__name="invoke_agent"), chat(2, 1, 5000, 1200),
                                 chat(3, 1, 3000, 0)))
    r = report["review"]
    assert r["status"] == OBSERVE and r["requests"]["unjudged"] == 2 and r["requests"]["judged"] == 0
    assert r["findings"] == [{"support": OBSERVE, "cause": None, "what": trace_file.UNCACHED_WHAT, "requests": 2,
                              "uncached_tokens": 6800, "prompt_tokens": 8000, "fix": None}]
    assert r["notes"][0] == trace_file.COUNTS_ONLY_TEXT
    text = render(report)
    assert "Cache review: OBSERVE" in text and "6,800 of 8,000 input tokens not read from the cache" in text
    assert not any(fix in text for fix in FIX_PLAIN.values())
    assert not any(c in text for c in CAUSE_PLAIN if c not in ("none", "unknown"))


def test_a_missing_count_is_not_a_count_of_zero(tmp_path):
    zero = read(tmp_path, otlp(chat(1, None, 0, 0)))["review"]
    missing = read(tmp_path, otlp(chat(1, None, 4000)))["review"]       # no cache-read count: not known
    no_counts = read(tmp_path, otlp(chat(1)))["review"]
    nothing_read = read(tmp_path, otlp(chat(1, None, 4000, 0)))["review"]  # a cache-read count of 0: known
    assert (zero["status"], zero["requests"]["zero_usage"], zero["requests"]["no_usage"]) == (ABSTAIN, 1, 0)
    for r in (missing, no_counts):
        assert (r["status"], r["requests"]["zero_usage"], r["requests"]["no_usage"]) == (ABSTAIN, 0, 1)
        assert r["findings"] == [] and r["notes"][0] == trace_file.UNDECIDED_TEXT
    all_read = read(tmp_path, otlp(chat(1, None, 4000, 4000)))["review"]
    assert all_read["status"] == OBSERVE and all_read["findings"][0]["uncached_tokens"] == 0
    assert nothing_read["status"] == OBSERVE and nothing_read["findings"][0]["uncached_tokens"] == 4000


@pytest.mark.parametrize("changes", [
    {"cached_tokens": 6001},                                   # more read from the cache than the prompt had
    {"cause": "ttl_expired", "legit": True, "cached_tokens": 0, "avoidable_tokens": 10},  # avoidable, yet expected
    {"cause": "history_edit", "legit": False, "cached_tokens": 5500, "avoidable_tokens": 501},  # more than uncached
    {"prompt_tokens": -1}, {"prompt_tokens": 6000.0}, {"prompt_tokens": True}, {"cached_tokens": "5500"},
    {"avoidable_tokens": [MARK]}, {"prompt_tokens": 10 ** 20}, {"legit": 2}, {"legit": "no"}, {"cause": 7},
    {"cause": {MARK: MARK}}, {"cause": "none", "legit": False, "avoidable_tokens": 5},
    {"cause": "history_edit", "legit": False, "avoidable_tokens": None},
])
def test_a_wrong_kind_of_value_or_contradicting_counts_leaves_the_request_out(tmp_path, changes):
    alone = read(tmp_path, {**row(0), **changes})["review"]
    assert (alone["status"], alone["requests"]["invalid"], alone["findings"]) == (ABSTAIN, 1, [])
    assert alone["notes"][0] == trace_file.UNDECIDED_TEXT
    beside = read(tmp_path, {**row(0), **changes}, waste(1, "tool_reserialize", 900))["review"]
    assert beside["status"] == REVIEW and beside["requests"]["invalid"] == 1  # said, and the rest still stands
    assert [(f["cause"], f["avoidable_tokens"]) for f in beside["findings"]] == [("tool_reserialize", 900)]


def test_usage_without_a_judgment_only_counts_measured_cache_reads(tmp_path):
    prefix = "not judged: no request body was logged"
    missing = row(1, cause="unknown", detail="usage_only", cached_tokens=0, evidence=f"{prefix}; {NO_CACHED_COUNT}")
    measured = row(2, cause="unknown", detail="usage_only", cached_tokens=0, evidence=f"{prefix}: 0 of 6000")
    report = read(tmp_path, missing, measured)
    r = report["review"]
    assert r["status"] == OBSERVE and r["requests"]["judged"] == 0
    assert r["requests"]["no_usage"] == r["requests"]["unjudged"] == 1
    assert r["findings"][0]["uncached_tokens"] == r["findings"][0]["prompt_tokens"] == 6000
    assert "Judged, the cause not determined" not in render(report)
    assert "Not judged" in render(report) and prefix not in render(report)


def test_shed_and_unreported_counts_cannot_turn_a_placeholder_zero_into_a_miss(tmp_path):
    r = read(tmp_path, row(1, cause="unknown", detail="shed_under_load", cached_tokens=0),
             row(2, cause="unknown", cached_tokens=0, evidence=CACHE_NOT_REPORTED),
             row(3, cause=None, cached_tokens=0, evidence=NO_CACHED_COUNT))["review"]
    assert r["status"] == ABSTAIN and r["requests"]["no_usage"] == 3 and not r["requests"]["judged"]
    shed = chat(1, None, 1000, 700, prefixwise__cache__detail="shed_under_load", **verdict("unknown"))
    r = read(tmp_path, otlp(shed))["review"]
    assert r["status"] == OBSERVE and r["requests"]["judged"] == 0
    assert r["findings"][0]["uncached_tokens"] == 300


def test_failed_unrecorded_and_unknown_requests_are_counted_apart_and_never_ranked(tmp_path):
    report = read(tmp_path,
                  row(0, cause=None, prompt_tokens=0, cached_tokens=0, status=500, error=MARK),
                  row(1, cause=None, prompt_tokens=0, cached_tokens=0, error="not_recorded"),  # a 200 not recorded
                  row(2, cause="unknown", cached_tokens=0), row(3, cause="made_up_" + MARK, cached_tokens=0),
                  {**row(4), "status": None})  # a row from before the status column: it succeeded
    r = report["review"]
    assert r["status"] == ABSTAIN and r["findings"] == [] and r["notes"][0] == trace_file.UNDECIDED_TEXT
    assert r["requests"] == {"read": 5, "judged": 3, "failed": 1, "dropped": 0, "invalid": 0, "no_usage": 0,
                             "zero_usage": 1, "unjudged": 0, "undetermined": 2}
    assert "Failed, not covered: 1 request." in r["notes"] and "Judged, the cause not determined: 2 requests." in r["notes"]
    failed_span = dict(chat(1, None, 0, 0), status={"code": 2, "message": MARK})
    typed = chat(2, None, trace=2, error__type=MARK)
    assert read(tmp_path, otlp(failed_span, typed))["review"]["requests"]["failed"] == 2


def test_every_request_judged_and_nothing_avoidable_is_observed_not_called_efficient(tmp_path):
    r = read(tmp_path, row(0, cause="first_write", legit=True, cached_tokens=0), row(1), row(2))["review"]
    assert (r["status"], r["findings"], r["notes"]) == (OBSERVE, [], [trace_file.CLEAR_TEXT])
    first_only = read(tmp_path, row(0, cause="first_write", legit=True, cached_tokens=0),
                      row(1, cause="model_switch", legit=True, cached_tokens=0))["review"]
    assert (first_only["status"], first_only["notes"]) == (ABSTAIN, [trace_file.FIRST_TEXT])
    none = read(tmp_path, otlp(span(1, gen_ai__operation__name="invoke_agent"),
                               span(2, 1, gen_ai__operation__name="embeddings", gen_ai__usage__input_tokens=40)))
    assert (none["review"]["status"], none["review"]["notes"]) == (ABSTAIN, [trace_file.NOTHING_TEXT])
    assert none["review"]["requests"]["read"] == 0  # an embeddings call has no prompt cache to review


def test_a_missing_or_repeated_request_id_abstains(tmp_path):
    for second in ({**waste(1, "tool_reserialize", 900), "request_id": None},
                   {**waste(1, "tool_reserialize", 900), "request_id": "  "},
                   {**waste(1, "tool_reserialize", 900), "request_id": 12},
                   waste(0, "tool_reserialize", 900)):  # the id of the first row again
        report = read(tmp_path, waste(0, "volatile_system", 800), second)
        assert report["review"]["status"] == ABSTAIN and report["review"]["findings"] == []
        assert set(gaps(report)) - {"flat_ledger"} in ({"missing_identity"}, {"duplicate_id"})
    alone = read(tmp_path, {**waste(0, "volatile_system", 800), "request_id": None})
    assert alone["review"]["status"] == ABSTAIN and gaps(alone)["missing_identity"] == 1


def test_a_cause_without_the_verdict_count_does_not_clear_the_workload(tmp_path):
    for attrs in ({}, {"prefixwise__cache__legit": False}):
        partial = chat(1, None, 4000, 0, prefixwise__cache__cause="history_edit", **attrs)
        r = read(tmp_path, otlp(partial))["review"]
        assert (r["status"], r["requests"]["judged"], r["requests"]["invalid"]) == (ABSTAIN, 0, 1)
        assert not r["findings"] and trace_file.CLEAR_TEXT not in r["notes"]


def test_an_unrecognized_cause_does_not_rule_out_avoidable_tokens(tmp_path):
    report = read(tmp_path, waste(1, MARK, 3000, prompt_tokens=4000))
    r = report["review"]
    assert r["status"] == ABSTAIN and r["requests"]["undetermined"] == 1 and not r["findings"]
    assert "not enough evidence to rank a cause or rule out avoidable tokens" in render(report)


def test_two_distinct_spans_can_repeat_one_request_id(tmp_path):
    attrs = {**verdict("history_edit", False, 3000), "prefixwise__request_id": MARK}
    report = read(tmp_path, otlp(chat(1, None, 4000, 0, **attrs), chat(2, None, 4000, 0, trace=2, **attrs)))
    assert gaps(report) == {"duplicate_id": 1}
    assert report["review"]["status"] == ABSTAIN and not report["review"]["findings"]
    assert MARK not in render(report)


def test_a_model_call_reported_by_two_spans_is_counted_once_from_the_innermost(tmp_path):
    # an instrumented client (its chat span, then its HTTP span) around the Prefixwise proxy, which joins the trace
    client = chat(2, 1, 5000, 0)
    inner = chat(4, 3, 5000, 100, **verdict("tool_reserialize", False, 4000))
    report = read(tmp_path, otlp(span(1, gen_ai__operation__name="invoke_agent"), client, span(3, 2), inner))
    r = report["review"]
    assert r["status"] == REVIEW and r["requests"]["read"] == 1 and r["requests"]["unjudged"] == 0
    assert [(f["requests"], f["avoidable_tokens"]) for f in r["findings"]] == [(1, 4000)]
    assert trace_file.INNERMOST_TEXT in r["notes"]
    # without the link the file does not show they are one call: the client's span is counted as its own, unjudged
    apart = read(tmp_path, otlp(span(1, gen_ai__operation__name="invoke_agent"), client, inner))["review"]
    assert apart["requests"]["read"] == 2 and apart["requests"]["unjudged"] == 1
    assert trace_file.INNERMOST_TEXT not in apart["notes"]


@pytest.mark.parametrize("changes", [dict(prompt_tokens=None), dict(cached_tokens=None),
                                     dict(evidence=NO_CACHED_COUNT), dict(evidence=CACHE_NOT_REPORTED),
                                     dict(cause="model_switch", avoidable_tokens=0)])
def test_unverifiable_claim_does_not_enter_a_mixed_review(tmp_path, changes):
    bad = {**waste(0, "history_edit", 700), **changes}
    good = waste(1, "tool_reserialize", 500)
    review = read(tmp_path, bad, good)["review"]
    assert review["requests"]["invalid"] == review["requests"]["judged"] == 1
    assert [(f["cause"], f["avoidable_tokens"]) for f in review["findings"]] == [("tool_reserialize", 500)]


def test_an_outer_measurement_cannot_complete_an_inner_claim(tmp_path):
    client = chat(1, None, 5000, 0)
    inner = chat(2, 1, 5000, **verdict("tool_reserialize", False, 4000))
    r = read(tmp_path, otlp(client, inner))["review"]
    assert r["status"] == ABSTAIN and r["requests"]["read"] == r["requests"]["invalid"] == 1
    assert not r["findings"]


def test_a_verdict_only_span_cannot_substantiate_positive_avoidable_tokens(tmp_path):
    """PREFIXWISE_OTEL=cause: a `prefixwise.cache` span with the verdict and no gen_ai.* usage."""
    cause_span = span(2, 1, **{"prefixwise__provider": "anthropic", "prefixwise__model": MARK,
                               **verdict("breakpoint_misplaced", False, 2500)})
    r = read(tmp_path, otlp(span(1), cause_span))["review"]
    assert r["status"] == ABSTAIN and not r["findings"]
    assert r["requests"]["invalid"] == 1 and not r["requests"]["judged"]
    # The claim still exists in the file. A zero-amount verdict needs no usage to bound it.
    complete = span(2, 1, **verdict("first_write", True))
    first = read(tmp_path, otlp(span(1), complete))["review"]
    assert first["requests"]["judged"] == 1 and first["notes"] == [trace_file.FIRST_TEXT]


@pytest.mark.parametrize("mode,group", [("genai", ("provider", "chat", "inferred")),
                                        ("cause", ("unknown", "cache", "observed"))])
def test_the_spans_prefixwise_exports_are_read_back_with_their_verdicts(tmp_path, mode, group):
    """prefixwise.otel's spans through OpenTelemetry's own OTLP encoder, then `inspect`: the attribute names and
    kinds the exporter writes are the ones read here, in both modes."""
    pytest.importorskip("opentelemetry.sdk")
    encode_spans = pytest.importorskip("opentelemetry.exporter.otlp.proto.common.trace_encoder").encode_spans
    from google.protobuf.json_format import MessageToDict
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from prefixwise.otel import Spans
    from prefixwise.sdk import Recorder

    if isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider):  # set once per process (test_otel.py)
        trace.set_tracer_provider(TracerProvider())
    exporter = InMemorySpanExporter()
    processor = SimpleSpanProcessor(exporter)
    trace.get_tracer_provider().add_span_processor(processor)

    def tools(*names):
        return [{"type": "function", "function": {"name": n, "description": "Look something up. " * 80,
                                                  "parameters": {"type": "object", "properties": {}}}} for n in names]

    def turn(recorder, i, tool_order, extra, prompt, cached):
        messages = [{"role": "system", "content": "You are careful. " * 300}, {"role": "user", "content": "hi"}]
        for _ in range(extra):
            messages += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}]
        usage = {"prompt_tokens": prompt, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": cached}}
        recorder.record("openai", {"model": "gpt-5.6", "tools": tools(*tool_order), "messages": messages},
                        {"id": f"resp-{i}", "model": "gpt-5.6", "usage": usage}, session_id="made-up-session")

    recorder = Recorder(":memory:")
    recorder.proxy.spans = Spans(mode)
    try:
        with trace.get_tracer("app").start_as_current_span("agent step"):
            turn(recorder, 1, "ab", 0, 3000, 0)
            turn(recorder, 2, "ba", 1, 3100, 0)     # the same tools in another order: nothing read
            turn(recorder, 3, "ba", 2, 3200, 3072)  # unchanged: read from the cache
            ctx = recorder.proxy.prepare("openai", {"model": "gpt-5.6", "messages": []}, {})
            recorder.proxy.record_failure(ctx, 429, {"error": {"type": "rate_limit_error"}})
        doc = MessageToDict(encode_spans(exporter.get_finished_spans()))
    finally:
        processor.shutdown()
    for resource_spans in doc["resourceSpans"]:
        for scope_spans in resource_spans["scopeSpans"]:
            for s in scope_spans["spans"]:  # protobuf's JSON writes bytes as base64; OTLP JSON writes ids as hex
                for key in {"traceId", "spanId", "parentSpanId"} & set(s):
                    s[key] = base64.b64decode(s[key]).hex()
    path = tmp_path / "exported.json"
    path.write_text(json.dumps(doc))
    report = inspect_file(str(path))
    assert groups(report) == {group: 4, ("unknown", "unknown", "unknown"): 1}  # the four calls under the app's span
    assert report["graph"]["linked"] == 4 and gaps(report) == {"unknown_operation": 1}
    r = report["review"]
    # Neither emitter provides a cache-read measurement for this claim. In particular, cause mode
    # stays count-free. Verify the reported amount without treating an absent count as zero.
    records = trace_file.load(str(path))["records"]
    claim, = [record for record in records if record["cause"] == "tool_reserialize"]
    assert claim["avoidable_tokens"] == 3000 and claim["cached_tokens"] is None and claim["invalid"]
    assert claim["prompt_tokens"] == (3100 if mode == "genai" else None)
    assert r["status"] == ABSTAIN and not r["findings"]
    assert r["requests"] == {"read": 4, "judged": 2, "failed": 1, "dropped": 0, "invalid": 1, "no_usage": 0,
                             "zero_usage": 0, "unjudged": 0, "undetermined": 0}
    assert "made-up-session" not in json.dumps(report) and "gpt-5.6" not in render(report)


def test_a_span_whose_exporter_dropped_attributes_is_left_out(tmp_path):
    cut = dict(chat(1, None, 5000, **verdict("tool_reserialize", False, 4000)), droppedAttributesCount=3)
    report = read(tmp_path, otlp(cut, chat(2, None, 5000, 4000, trace=2, **verdict("none"))))
    r = report["review"]
    assert gaps(report) == {"dropped_attributes": 1}
    assert (r["status"], r["findings"], r["requests"]["dropped"], r["requests"]["judged"]) == (ABSTAIN, [], 1, 1)


@pytest.mark.parametrize("value", [
    {"doubleValue": 5000.0}, {"stringValue": "5000"}, {"intValue": "five"}, {"intValue": True}, {"intValue": 1.5},
    {"arrayValue": {"values": [{"stringValue": MARK}]}}, {"intValue": "5000", "stringValue": MARK}, {}, None, MARK,
])
def test_a_span_attribute_of_the_wrong_kind_is_not_read_as_a_count(tmp_path, value):
    bad = span(1, gen_ai__operation__name="chat", gen_ai__usage__cache_read__input_tokens=0)
    bad["attributes"].append({"key": "gen_ai.usage.input_tokens", "value": value})
    r = read(tmp_path, otlp(bad))["review"]
    assert (r["status"], r["requests"]["invalid"], r["findings"]) == (ABSTAIN, 1, [])


# -- files it refuses -------------------------------------------------------------------

def _nested(depth):
    return "[" * depth + "]" * depth


REFUSED = {
    "empty": ("", "is empty"),
    "blank": (" \n\n", "is empty"),
    "not json": ("{", "line 1 is not valid JSON"),
    "second line not json": (json.dumps(row()) + "\n{" + MARK, "line 2 is not valid JSON"),
    "an array": (json.dumps([row()]), "neither a ledger row nor an OTLP trace document"),
    "a number": ("12", "neither a ledger row nor an OTLP trace document"),
    "another object": (json.dumps({MARK: MARK}), "neither a ledger row nor an OTLP trace document"),
    "a request body": (json.dumps({"model": MARK, "messages": []}), "neither a ledger row"),
    "repeated key": ('{"cause": "none", "cause": "' + MARK + '"}', "a key is repeated within one JSON object"),
    "repeated key, line 2": (json.dumps(row()) + '\n{"a": 1, "a": 2}', "line 2: a key is repeated"),
    "NaN": ('{"cause": NaN}', "a number is not finite"),
    "Infinity": (json.dumps(row()).replace("6000", "-Infinity"), "a number is not finite"),
    "overflowing float": (json.dumps(row()).replace("6000", "1e999"), "a number is not finite"),
    "nested too deeply": (_nested(100_000), "nested too deeply"),
    "mixed": (json.dumps(row()) + "\n" + json.dumps(otlp(span(1))), "line 2: the file mixes ledger rows and OTLP"),
    "row missing a count": (json.dumps({k: v for k, v in row().items() if k != "cached_tokens"}),
                            "neither a ledger row"),
    "newer schema": (json.dumps({**row(), "schema_version": SCHEMA_VERSION + 1}), "upgrade Prefixwise"),
    "schema of the wrong kind": (json.dumps({**row(), "schema_version": MARK}), "schema_version is not a ledger schema"),
    "status of the wrong kind": (json.dumps({**row(), "status": MARK}), "status is not an HTTP status"),
    "status out of range": (json.dumps({**row(), "status": 99}), "status is not an HTTP status"),
    "no spans": (json.dumps({"resourceSpans": []}), "holds no span"),
    "no spans in a scope": (json.dumps(otlp()), "holds no span"),
    "resourceSpans not a list": (json.dumps({"resourceSpans": {MARK: 1}}), "resourceSpans is not a list"),
    "resourceSpans of nulls": (json.dumps({"resourceSpans": [None]}), "not an object"),
    "scopeSpans not a list": (json.dumps({"resourceSpans": [{"scopeSpans": MARK}]}), "scopeSpans is not a list"),
    "spans not a list": (json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": MARK}]}]}), "not a list of spans"),
    "a span that is a string": (json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [MARK]}]}]}),
                                "a span is not an object"),
    "trace id not text": (json.dumps(otlp(dict(span(1), traceId=1))), "a trace id is not 32 hex digits"),
    "trace id of zeros": (json.dumps(otlp(span(1, trace=0))), "a trace id is not 32 hex digits"),
    "span id of zeros": (json.dumps(otlp(span(0))), "a span id is not 16 hex digits"),
    "base64 ids": (json.dumps(otlp(dict(span(1), spanId="AAAAAAAAAAE="))), "a span id is not 16 hex digits"),
    "parent id false": (json.dumps(otlp(dict(span(1), parentSpanId=False))), "a parent span id is not 16 hex"),
    "bad status": (json.dumps(otlp(dict(span(1), status={"code": "2"}))), "invalid span status"),
    "bad dropped count": (json.dumps(otlp(dict(span(1), droppedAttributesCount=False))), "invalid dropped"),
    "parent id not hex": (json.dumps(otlp(dict(span(1), parentSpanId=MARK))), "a parent span id is not 16 hex"),
    "attributes not a list": (json.dumps(otlp(dict(span(1), attributes={MARK: 1}))), "span attributes are not a list"),
    "attribute without a key": (json.dumps(otlp(dict(span(1), attributes=[{"value": {"stringValue": MARK}}]))),
                                "span attributes are malformed or repeat a key"),
    "attribute key repeated": (json.dumps(otlp(dict(span(1), attributes=[attr("gen_ai.operation.name", "chat")] * 2))),
                               "span attributes are malformed or repeat a key"),
    "resource attributes not a list": (json.dumps({"resourceSpans": [{"resource": {"attributes": MARK},
                                                                       "scopeSpans": []}]}),
                                       "resource attributes are not a list"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_file_it_cannot_read_is_refused_in_one_line_that_quotes_nothing(tmp_path, capsys, case):
    content, why = REFUSED[case]
    path = tmp_path / "given.jsonl"
    path.write_text(content)
    with pytest.raises(TraceFileError) as err:
        inspect_file(str(path))
    assert why in str(err.value) and str(path) in str(err.value) and MARK not in str(err.value)
    assert main(["inspect", str(path)]) == 2
    out = capsys.readouterr()
    assert out.out == "" and out.err == f"prefixwise: {err.value}\n" and "Traceback" not in out.err


def test_what_is_not_a_text_file_is_refused(tmp_path, capsys):
    binary = tmp_path / "bytes.jsonl"
    binary.write_bytes(b"\xff\xfe" + json.dumps(row()).encode("utf-16-le"))
    ledger = str(tmp_path / "l.db")
    Ledger(ledger).close()
    for path, why in ((str(binary), "is not UTF-8 text"), (ledger, f"prefixwise report --ledger {ledger}"),
                      (str(tmp_path), "cannot read"), (str(tmp_path / "missing.jsonl"), "cannot read")):
        assert main(["inspect", path]) == 2
        err = capsys.readouterr().err
        assert why in err and err.startswith("prefixwise: ") and err.count("\n") == 1


def test_the_size_limits_are_defaults_that_can_be_raised(tmp_path, capsys):
    assert (trace_file.MAX_BYTES, trace_file.MAX_RECORDS) == (8 * 1024 * 1024, 20_000)
    path = write(tmp_path, *(row(i) for i in range(5)))
    assert main(["inspect", path, "--max-bytes", str(10**50)]) == 2
    assert "outside the range" in capsys.readouterr().err
    size = len(open(path, "rb").read())
    with pytest.raises(TraceFileError, match=f"larger than {size - 1:,} bytes"):
        inspect_file(path, max_bytes=size - 1)
    assert inspect_file(path, max_bytes=size)["graph"]["records"] == 5
    with pytest.raises(TraceFileError, match="line 5: more than 4 records"):
        inspect_file(path, max_records=4)
    spans = write(tmp_path, otlp(*(span(i) for i in range(1, 6))), name="spans.json")
    with pytest.raises(TraceFileError, match="more than 4 records"):
        inspect_file(spans, max_records=4)
    assert main(["inspect", path, "--max-records", "4"]) == 2
    assert "raise --max-records" in capsys.readouterr().err
    assert main(["inspect", path, "--max-bytes", "10"]) == 2
    assert "raise --max-bytes" in capsys.readouterr().err
    assert main(["inspect", path, "--max-bytes", str(size), "--max-records", "5", "--json"]) == 0
    capsys.readouterr()
    for flag in ("--max-bytes", "--max-records"):
        assert main(["inspect", path, flag, "0"]) == 2
        assert f"{flag} takes a number above zero" in capsys.readouterr().err


def test_organization_labels_must_match_on_every_record(tmp_path):
    assert read(tmp_path, row(0, org="north"), row(1, org="north"))["graph"]["records"] == 2
    for other in ("south", None, 123, ""):
        with pytest.raises(TraceFileError, match="line 2: .*organization") as err:
            read(tmp_path, row(0, org="north"), {**row(1), "org": other})
        assert "north" not in str(err.value) and "south" not in str(err.value)
    for key in ("org", "prefixwise.org", "tenant.id", "org.id", "organization.id"):
        first = otlp(span(1), resource={key: "north"})
        assert read(tmp_path, first, otlp(span(2, 1, **{key: "north"})))["graph"]["linked"] == 1
        for other in ({key: "south"}, {}, {key: 12}):
            with pytest.raises(TraceFileError, match="organization"):
                read(tmp_path, first, otlp(span(2, 1, **other)))
        with pytest.raises(TraceFileError, match="conflicting organization"):
            read(tmp_path, otlp(span(1, **{key: "south"}), resource={key: "north"}))


# -- the command ------------------------------------------------------------------------

def test_the_command_prints_the_graph_and_the_review_and_an_abstention_exits_zero(tmp_path, capsys):
    path = write(tmp_path, otlp(span(1, gen_ai__operation__name="invoke_agent"),
                                chat(2, 1, 5000, 400, **verdict("volatile_system", False, 4200)),
                                span(3, 1, gen_ai__operation__name="execute_tool"),
                                chat(4, 1, 5600, 5000, **verdict("none"))))
    assert main(["inspect", path]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "OpenTelemetry traces: 4 spans in 1 trace, 3 linked to a parent in this file",
        "",
        "Calls (layer / operation, records, how it is known)",
        "  app / execute_tool        1  inferred",
        "  app / invoke_agent        1  inferred",
        "  provider / chat           2  inferred",
        "Links (a span to its direct children, by span id)",
        "  app / invoke_agent -> app / execute_tool        1",
        "  app / invoke_agent -> provider / chat           2",
        "Layers not seen: sdk, gateway, engine, retrieval. Not seen in this file is not the same as absent.",
        "",
        "Cache review: REVIEW",
        "  1. the system prompt changed only in a date, time or id (1 request, 4,200 tokens marked avoidable)",
        "     To test: Keep dates, times and ids out of the system prompt. Put them in the latest user message.",
        "  " + trace_file.RANKED_TEXT,
        "  This covers prompt caching. It says nothing about waiting time or whether the tasks came out right.",
    ]
    assert main(["inspect", path, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == inspect_file(path) and set(report) == {"source", "graph", "review"}
    assert set(report["graph"]) == {"records", "traces", "linked", "nodes", "edges", "layers_seen",
                                    "layers_not_seen", "gaps"}
    assert set(report["review"]) == {"status", "requests", "findings", "notes"}
    abstains = write(tmp_path, row(0, cause="unknown", cached_tokens=0), name="unknown.jsonl")
    assert main(["inspect", abstains]) == 0
    out = capsys.readouterr().out
    assert "Ledger export: 1 row\n" in out and "Cache review: ABSTAIN" in out
    assert "ledger rows, which have no parent link (the file shows calls, not how they connect): 1" in out


def test_every_word_it_can_print_is_from_a_fixed_list(tmp_path):
    assert {c.value for c in MissCause} <= set(CAUSE_PLAIN)  # a cause a verdict can carry has its sentence
    layers = set(trace_file.LAYERS) | {"unknown"}
    assert {layer for layer, _ in trace_file._EDGES.values()} | set(trace_file._OPERATIONS.values()) <= layers
    report = read(tmp_path, otlp(span(1, **{MARK: MARK, "gen_ai__input__messages": MARK, "gen_ai__system": MARK}),
                                 chat(2, 1, 100, 0, **{**verdict(MARK, False, 50),
                                                       "prefixwise__cache__detail": MARK,
                                                       "prefixwise__cache__evidence": MARK})))
    r = report["review"]  # a cause this version does not know is "not determined", and its name is not repeated
    assert r["status"] == ABSTAIN and r["requests"]["undetermined"] == 1
    assert {n["layer"] for n in report["graph"]["nodes"]} <= layers


def test_in_memory_export_has_the_same_bounds_and_parent_indices(tmp_path, monkeypatch):
    for doc in (row(), otlp(chat(2, 1, prompt=100, cached=50), span(1))):
        path = write(tmp_path, doc)
        raw = json.dumps(doc).encode()
        loaded = trace_file.load_bytes(raw)
        assert loaded == trace_file.load(path)
        assert MARK not in json.dumps(loaded)
    assert [r["parent"] for r in loaded["records"]] == [1, None]
    for bad in (raw.decode(), raw + b"\n{", b"\xff", b"SQLite format 3\x00", b" " * (trace_file.MAX_BYTES + 1)):
        with pytest.raises(TraceFileError) as err:
            trace_file.load_bytes(bad)
        assert MARK not in str(err.value) and "--max-" not in str(err.value)
    monkeypatch.setattr(trace_file, "MAX_RECORDS", 1)
    with pytest.raises(TraceFileError, match="more than 1 records"):
        trace_file.load_bytes(raw)
