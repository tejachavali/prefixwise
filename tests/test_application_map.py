"""One synthetic OTLP export in, only a span map out."""

import json

import pytest

from prefixwise import trace_file
from prefixwise.application_map import application_map
from test_inspect import MARK, attr, otlp, row, span


def export(*docs):
    return b"\n".join(json.dumps(doc).encode() for doc in docs)


def test_mixed_map_links_by_identity_across_batches_without_copying_content():
    private = f"/private/{MARK}"
    call = span(3, 2, gen_ai__operation__name="chat", gen_ai__provider__name="openai",
                gen_ai__request__model=private, gen_ai__request__max_tokens=512, gen_ai__request__stream=False,
                gen_ai__usage__output_tokens=39, gen_ai__input__messages=private, prefixwise__request_id=MARK)
    call.update(startTimeUnixNano="1780000000000000001", endTimeUnixNano="1780000000000000101")
    raw = export(otlp(call, span(4, 3, prefixwise__layer="engine"), span(5, 4, prefixwise__layer="accelerator")),
                 otlp(span(1, gen_ai__operation__name="invoke_agent"), span(2, 1, prefixwise__layer="gateway"),
                      span(6, 1, gen_ai__operation__name="execute_tool", gen_ai__tool__name="lookup"),
                      span(7, 6, gen_ai__operation__name="retrieval", gen_ai__data_source__id=private)))
    result = application_map(raw)
    assert result["version"] == "v1"
    assert result["layers"] == {"model": ["span 1"], "tool": ["span 6"], "retrieval": ["span 7"],
                                "provider": ["span 1"], "gateway": ["span 5"], "engine": ["span 2"],
                                "accelerator": ["span 3"]}
    nodes = result["nodes"]
    assert [n["parent"] for n in nodes] == ["span 5", "span 1", "span 2", None, "span 4", "span 4", "span 6"]
    assert nodes[0] == {"alias": "span 1", "parent": "span 5", "operation": "chat", "provider": "openai",
                        "model": "model 1", "tool": None, "max_tokens": 512, "stream": False, "duration_ns": 100}
    assert nodes[3]["operation"] == "invoke_agent" and nodes[5]["tool"] == "tool 1"
    text = json.dumps(result, allow_nan=False)
    assert json.loads(text) == result
    for secret in (MARK, "/private", "lookup", call["spanId"], call["traceId"], call["startTimeUnixNano"]):
        assert secret not in text


def test_empty_layers_and_settings_are_unknown_not_implied_by_labels_or_usage():
    item = span(1, gen_ai__operation__name="generate_content", gen_ai__provider__name="vllm",
                gen_ai__usage__output_tokens=500, prefixwise__layer="engine/path", gpu__device="gpu0")
    item.update(name="gateway", kind=2)
    result = application_map(export(otlp(item, resource={"service.name": "engine"})))
    assert result["layers"] == {"model": ["span 1"], "tool": None, "retrieval": None, "provider": None,
                                "gateway": None, "engine": None, "accelerator": None}
    node, = result["nodes"]
    assert node["max_tokens"] is node["stream"] is node["model"] is node["duration_ns"] is node["provider"] is None
    assert "vllm" not in json.dumps(result)


def test_aliases_group_exact_labels_only_in_this_result_never_join_disconnected_spans():
    def model(n, name):
        return span(n, 8, trace=2, gen_ai__operation__name="embeddings", gen_ai__request__model=name)

    def tool(n, name):
        return span(n, trace=n, gen_ai__operation__name="execute_tool", gen_ai__tool__name=name)

    result = application_map(export(otlp(tool(8, MARK), tool(9, MARK), tool(10, MARK + "x"),
                                         model(1, MARK), model(2, MARK + "x"), model(3, MARK))))
    assert result["gaps"]["missing_parent"] == 3
    assert all(n["parent"] is None for n in result["nodes"])
    assert [n["tool"] for n in result["nodes"][:3]] == ["tool 1", "tool 1", "tool 2"]
    assert [n["model"] for n in result["nodes"][3:]] == ["model 1", "model 2", "model 1"]
    assert application_map(export(otlp(model(2, MARK + "x"))))["nodes"][0]["model"] == "model 1"


@pytest.mark.parametrize("gap,spans", [("duplicate_id", [span(1), span(2, 1), span(2, 1)]),
                                       ("cycle", [span(1, 2), span(2, 1)]),
                                       ("several_roots", [span(1), span(2), span(3, 1)])])
def test_bad_trace_does_not_poison_the_other_trace_or_create_links(gap, spans):
    result = application_map(export(otlp(*spans, span(1, trace=2), span(2, 1, trace=2))))
    assert result["gaps"][gap] == 1
    *bad, root, child = result["nodes"]
    assert all(n["parent"] is None for n in bad)
    assert child["parent"] == root["alias"]


@pytest.mark.parametrize("value", [{"intValue": v} for v in (True, 0, -1, "01", 4.5, 2**63, MARK)] +
                         [{"boolValue": True}, {"stringValue": "512"}, {"intValue": "512", "stringValue": MARK}])
def test_bad_settings_and_conflicting_provider_do_not_become_facts(value):
    item = span(1, gen_ai__operation__name="text_completion", gen_ai__request__stream=1,
                gen_ai__provider__name="openai", gen_ai__system="anthropic")
    item["attributes"].append({"key": "gen_ai.request.max_tokens", "value": value})
    node, = application_map(export(otlp(item)))["nodes"]
    assert node["max_tokens"] is node["stream"] is node["provider"] is None


def test_request_settings_are_scoped_to_generation_spans_and_not_inherited():
    settings = dict(gen_ai__request__max_tokens=12, gen_ai__request__stream=True)
    root = span(1, gen_ai__operation__name="chat", gen_ai__system="anthropic", **settings)
    child = span(2, 1, gen_ai__operation__name="execute_tool", **settings)
    a, b, c = application_map(export(otlp(root, child, span(3, 1, gen_ai__operation__name="chat"))))["nodes"]
    assert a["max_tokens"] == 12 and a["stream"] is True and a["provider"] == "anthropic"
    assert b["max_tokens"] is b["stream"] is c["max_tokens"] is c["provider"] is None


def test_unrecognized_span_is_only_an_anchor_not_an_inferred_layer():
    item = dict(span(1, gen_ai__operation__name=MARK, gen_ai__tool__name=MARK, gen_ai__request__model=MARK,
                     prefixwise__layer=MARK, **{f"metrics/{MARK}": MARK}), droppedAttributesCount=1,
                startTimeUnixNano="1234", endTimeUnixNano="1233")
    result = application_map(export(otlp(item)))
    assert all(v is None for v in result["layers"].values())
    assert all(v is None for k, v in result["nodes"][0].items() if k != "alias")
    assert result["gaps"] == {"unknown_operation": 1, "dropped_attributes": 1}
    assert MARK not in json.dumps(result)


def test_only_immutable_plain_bytes_are_parsed_and_reader_bounds_apply(monkeypatch):
    class Custom(bytes):
        def decode(self, *args):
            pytest.fail("must not invoke caller methods")

    raw = export(otlp(span(1), span(2, 1)))
    with pytest.raises(trace_file.TraceFileError):
        application_map(Custom(raw))
    monkeypatch.setattr(trace_file, "MAX_RECORDS", 1)
    with pytest.raises(trace_file.TraceFileError, match="more than 1 records"):
        application_map(raw)


def test_single_scope_otlp_bytes_only_and_errors_do_not_echo_input():
    duplicate = span(1, gen_ai__operation__name="chat")
    duplicate["attributes"].append(attr("gen_ai.operation.name", MARK))
    for bad in (MARK, export(row()), export(otlp()), export(otlp(duplicate)), b"{" + MARK.encode(),
                export(otlp(span(1), resource={"org": MARK}), otlp(span(2, 1), resource={"org": "other"}))):
        with pytest.raises(trace_file.TraceFileError) as error:
            application_map(bad)
        assert MARK not in str(error.value)
