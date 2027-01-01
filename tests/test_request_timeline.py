"""Offline request timelines. Every clock, span, engine record and GPU sample is synthetic."""

import json

import pytest

from prefixwise.request_timeline import request_timeline
from test_inspect import MARK, attr, chat, otlp, span

START = 1775044800000000000  # 2026-04-01 12:00:00 UTC
MS = 1_000_000
TENANT = "private-tenant"
REQUEST = "private-request"
HEADER = "timestamp, index, utilization.gpu [%], memory.used [MiB], memory.total [MiB]"


def lines(*rows):
    return b"\n".join(json.dumps(r).encode() for r in rows)


def request(n=1, rid=REQUEST):
    return dict(chat(n, trace=n, prefixwise__request_id=rid), startTimeUnixNano=str(START),
                endTimeUnixNano=str(START + 900 * MS))


def export(*spans, tenant=TENANT):
    doc = otlp(*spans, resource={"tenant.id": tenant})
    doc["resourceSpans"][0]["scopeSpans"][0]["scope"]["name"] = "prefixwise"
    return doc


def record(rid=REQUEST, scheduled=50):
    return {"tenant.id": TENANT, "prefixwise.request_id": rid, "clock": "shared_unix_ns",
            "queued_ns": str(START + 20 * MS), "scheduled_ns": str(START + scheduled * MS),
            "first_token_ns": str(START + (scheduled + 30) * MS), "finished_ns": str(START + 800 * MS)}


def sample(ms, pct=60):
    return f"2026/04/01 12:00:00.{ms:03}, 7717, {pct} %, 500 MiB, 800 MiB"


def gpu(*rows):
    return {"gpu_csv": "\n".join((HEADER, *rows)).encode(), "gpu_clock": "shared_utc", "gpu_tenant_id": TENANT}


def run(spans=None, engine=None, rid=REQUEST, **kwargs):
    result = request_timeline(lines(export(request())) if spans is None else spans,
                              lines(record()) if engine is None else engine,
                              tenant_id=TENANT, request_id=rid, **kwargs)
    text = json.dumps(result, allow_nan=False)
    for private in (REQUEST, TENANT, MARK, str(START), "7717", "2026/"):
        assert private not in text
    return result


def test_shuffled_concurrent_requests_follow_ids_and_only_share_request_window_context():
    # Same request windows. Plant a 600 ms longer queue wait in only the second engine record.
    slow = "other-private-request"
    a, b = request(), request(2, slow)
    fast, delayed = record(), record(slow, 650)
    # Both in-window samples are OUTSIDE both engine intervals. The end boundary is excluded.
    capture = gpu(sample(850, 90), sample(900, 100), sample(0, 40))
    healthy = run(lines(export(a, b)), lines(delayed, fast), **capture)
    fault = run(lines(export(b), export(a)), lines(fast, delayed), slow, **capture)
    assert fault == run(lines(export(a, b)), lines(delayed, fast), slow, **capture)
    assert healthy["engine_offsets_ns"] == {"queued": 20 * MS, "scheduled": 50 * MS,
                                             "first_token": 80 * MS, "finished": 800 * MS}
    assert fault["engine_offsets_ns"] == {"queued": 20 * MS, "scheduled": 650 * MS,
                                           "first_token": 680 * MS, "finished": 800 * MS}
    assert healthy["gpu_context"] == fault["gpu_context"]
    assert fault["version"] == 1 and fault["request_duration_ns"] == 900 * MS and fault["unknowns"] == {}
    assert fault["gpu_context"]["relation"] == "time_matched_shared_context"
    device, = fault["gpu_context"]["devices"]
    assert (device["first_offset_ns"], device["last_offset_ns"], device["samples"]) == (0, 850 * MS, 2)
    assert device["utilization_pct"]["peak"] == 90


def test_single_sample_and_ns_boundaries_no_rounding_or_interpolation():
    source = lines(export(dict(request(), startTimeUnixNano=str(START + 1))))
    result = run(source, **gpu(sample(0), sample(1), sample(1), sample(900)))
    device, = result["gpu_context"]["devices"]
    assert device["samples"] == 1 and device["first_offset_ns"] == device["last_offset_ns"] == MS - 1
    assert result["engine_offsets_ns"]["queued"] == 20 * MS - 1
    result = run(source, **gpu(sample(0), sample(900)))
    assert result["gpu_context"] is None and result["unknowns"] == {"gpu": "no_observations_in_window"}


def test_cache_only_export_and_missing_engine_are_not_filled_from_other_requests():
    cache = dict(span(1, prefixwise__request_id=REQUEST, prefixwise__provider="openai"),
                 name="prefixwise.cache", kind=1, startTimeUnixNano=START, endTimeUnixNano=START + MS)
    result = run(lines(export(cache)), lines(record("different")))
    assert result == {"version": 1, "request_duration_ns": MS, "engine_offsets_ns": None,
                      "gpu_context": None, "unknowns": {"engine": "request_not_found", "gpu": "not_supplied"}}


@pytest.mark.parametrize("bad", [
    export(request(), request(2)),  # same request id even though trace and span ids differ
    export(request(), request(1, "different")),  # same trace and span ids
    export(request(), request(2, " ")), export(request(), request(2, True)),
    export(request(rid=" " + REQUEST)), export(request(), tenant="different"),
    export(dict(request(), droppedAttributesCount=1)), export(dict(request(), traceId="0" * 32)),
    export(dict(request(), kind=2)), export(dict(request(), kind=3.0)),  # not a Prefixwise client span
    export(dict(request(), startTimeUnixNano=float(START))), export(dict(request(), endTimeUnixNano=START)),
    export(dict(request(), attributes=[attr("gen_ai.response.id", REQUEST)])),
    export(dict(request(), attributes=request()["attributes"] + [attr("tenant.id", "other")])),
    export(dict(request(), attributes=request()["attributes"] + [attr("org", "other")])),
    export(dict(request(), attributes=request()["attributes"] + [attr("prefixwise.request_id", REQUEST)])),
    otlp(request(), resource={"tenant.id": TENANT}),  # not the Prefixwise instrumentation scope
    otlp(request()), {"request_id": REQUEST},
])
def test_untrustworthy_spans_withhold_all_matches(bad):
    result = run(lines(bad), **gpu(sample(50)))
    assert result["request_duration_ns"] is result["engine_offsets_ns"] is result["gpu_context"] is None
    assert "request" in result["unknowns"]


def test_mixed_or_missing_scope_and_unselected_request():
    for other in (export(request(2, "other"), tenant="other"), export(tenant="other"), otlp(request(2, "other"))):
        assert run(lines(export(request()), other))["request_duration_ns"] is None
    for rid in ("", REQUEST.upper(), "other"):
        assert run(rid=rid)["request_duration_ns"] is None
    for holder in ("resource", "scope"):
        doc = export(request())
        batch = doc["resourceSpans"][0]
        (batch if holder == "resource" else batch["scopeSpans"][0])[holder]["droppedAttributesCount"] = 1
        assert run(lines(doc))["request_duration_ns"] is None


@pytest.mark.parametrize("engine", [
    lines(record(), record()), lines(record(), record(scheduled=90)),
    lines(record(), {**record("other"), "tenant.id": "other"}), lines({**record(), "tenant.id": "other"}),
    lines({**record(), "prefixwise.request_id": True}), lines({**record(), "request_id": "other"}),
    lines(dict(record(), clock="local")), lines(dict(record(), clock=None)),
    lines(dict(record(), queued_ns=START - 1)), lines(dict(record(), finished_ns=START + 900 * MS + 1)),
    lines(dict(record(), first_token_ns=START + 30 * MS)), lines(dict(record(), scheduled_ns=True)),
    lines(dict(record(), scheduled_ns=float(START))), lines(dict(record(), scheduled_ns="0" + str(START))),
    lines(record()).replace(b'{', b'{"prefixwise.request_id":"other",'), b"{", b"\xff",
])
def test_bad_engine_cannot_create_a_path_or_erase_the_exported_duration(engine):
    result = run(engine=engine)
    assert result["request_duration_ns"] == 900 * MS and result["engine_offsets_ns"] is None
    assert "engine" in result["unknowns"]


@pytest.mark.parametrize("override", [{"gpu_clock": None}, {"gpu_clock": "local"}, {"gpu_clock": "UTC"},
                                      {"gpu_tenant_id": None}, {"gpu_tenant_id": "other"},
                                      gpu(sample(100), sample(100, 30)), gpu(sample(100), sample(901, 101)),
                                      gpu(sample(100), sample(901).replace("800", "900")),
                                      gpu(sample(100).replace("60 %, 500 MiB", "N/A, N/A"))])
def test_uncertain_or_unusable_gpu_capture_does_not_affect_the_id_match(override):
    result = run(**{**gpu(sample(100)), **override})
    assert result["engine_offsets_ns"] and result["gpu_context"] is None
    assert set(result["unknowns"]) == {"gpu"}
