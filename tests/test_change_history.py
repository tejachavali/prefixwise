"""One tenant's finished configuration history, not a regression detector."""

import json

import pytest

from prefixwise.change_history import changes_before


START = 1_800_000_000_000_000_000
END = START + 100
QUERY = dict(tenant="a" * 64, scope="b" * 64, baseline_ns=START, regression_ns=END)
FIELDS = ("deploy", "prompt_version", "model", "settings")


def history(*updates):
    rows = []
    state = dict(zip(FIELDS, (x * 64 for x in "1234")))
    for i, update in enumerate(({}, *updates)):
        state.update(update)
        rows.append(dict(tenant=QUERY["tenant"], scope=QUERY["scope"], event_id=f"{i + 1:064x}",
                         sequence=i, at_ns=START + 10 * i, **state))
    return dict(version=1, complete_through_ns=END, last_sequence=len(updates), snapshots=rows)


def report(tmp_path, data, **query):
    path = tmp_path / "private-name.json"
    raw = data if isinstance(data, bytes) else json.dumps(data).encode()
    path.write_bytes(raw)
    result = changes_before(path, **{**QUERY, **query})
    assert path.read_bytes() == raw
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    return result


def unknown(result):
    assert result == {"version": 1, "status": "unknown", "reason": result["reason"]}
    assert result["reason"] in {"invalid_query", "unreadable", "too_large", "invalid_history",
                                "incomplete_history", "scope_mismatch", "invalid_timing"}


@pytest.mark.parametrize("field", FIELDS)
def test_one_planted_change_a_nanosecond_before_regression(tmp_path, field, capsys):
    data = history({field: "c" * 64})
    data["snapshots"][1]["at_ns"] = END - 1
    assert report(tmp_path, data) == {
        "version": 1, "status": "observed", "evidence": "temporal_association_only",
        "changes": [{"field": field, "before_regression_ns": 1, "from_version": 1, "to_version": 2}],
        "net_changed": [field], "reverted": [],
    }
    assert capsys.readouterr() == ("", "")


def test_no_events_and_no_op_are_not_reverts(tmp_path):
    for data in (history(), history({})):
        assert report(tmp_path, data) == {
            "version": 1, "status": "observed", "evidence": "temporal_association_only",
            "changes": [], "net_changed": [], "reverted": [],
        }


def test_rollback_is_not_an_unchanged_history(tmp_path):
    result = report(tmp_path, history({"prompt_version": "f" * 64}, {"prompt_version": "2" * 64}))
    assert result["net_changed"] == []
    assert result["reverted"] == ["prompt_version"]
    assert [change["to_version"] for change in result["changes"]] == [2, 1]


def test_atomic_update_partial_rollback_and_return_to_a_nonbaseline_version(tmp_path):
    data = history({"deploy": "c" * 64, "model": "d" * 64}, {},
                   {"deploy": "1" * 64, "model": "e" * 64}, {"model": "d" * 64})
    result = report(tmp_path, data)
    assert result["changes"] == [
        {"field": "deploy", "before_regression_ns": 90, "from_version": 1, "to_version": 2},
        {"field": "model", "before_regression_ns": 90, "from_version": 1, "to_version": 2},
        {"field": "deploy", "before_regression_ns": 70, "from_version": 2, "to_version": 1},
        {"field": "model", "before_regression_ns": 70, "from_version": 2, "to_version": 3},
        {"field": "model", "before_regression_ns": 60, "from_version": 3, "to_version": 2},
    ]
    assert result["net_changed"] == ["model"]
    assert result["reverted"] == ["deploy"]


@pytest.mark.parametrize("key,value", [
    ("tenant", "e" * 64), ("scope", "f" * 64), ("tenant", "0" * 64), ("scope", None),
    ("baseline_ns", -1), ("baseline_ns", False), ("baseline_ns", START + 1),
    ("regression_ns", START), ("regression_ns", END + 1), ("regression_ns", 2**63),
])
def test_window_and_scope_pinned_independently_of_export(tmp_path, key, value):
    unknown(report(tmp_path, history(), **{key: value}))


@pytest.mark.parametrize("patch", [
    {"at_ns": START + 10}, {"at_ns": START + 9}, {"at_ns": END}, {"at_ns": END + 1},
    {"at_ns": True}, {"at_ns": 1.5}, {"sequence": 1}, {"sequence": 2.0},
    {"event_id": f"{1:064x}"}, {"tenant": "e" * 64}, {"scope": "e" * 64},
    {"settings": "0" * 64}, {"prompt_version": "private prompt"}, {"deploy": "F" * 64},
    {"model": ["secret"]}, {"event_id": None}, {"label": "private label"},
])
def test_bad_tail_suppresses_even_an_earlier_valid_change(tmp_path, patch, capsys):
    data = history({"model": "c" * 64}, {})
    data["snapshots"][-1].update(patch)
    unknown(report(tmp_path, data))
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("patch", [
    {"version": True}, {"version": 2}, {"last_sequence": True}, {"last_sequence": 2},
    {"complete_through_ns": END - 1}, {"complete_through_ns": END + 1}, {"snapshots": []},
    {"snapshots": [None]}, {"snapshots": {}}, {"unexpected": "secret"},
])
def test_incomplete_or_malformed_document_is_not_no_change(tmp_path, patch):
    unknown(report(tmp_path, {**history({}), **patch}))


def test_gap_missing_field_or_missing_baseline(tmp_path):
    for index in (0, 1, 2):
        data = history({}, {})
        del data["snapshots"][index]
        unknown(report(tmp_path, data))
    for field in FIELDS:
        data = history({})
        del data["snapshots"][0][field]
        unknown(report(tmp_path, data))


def test_strict_json_limits_and_unreadable_input(tmp_path):
    encoded = json.dumps(history()).encode()
    for raw in (encoded.replace(b'"sequence":', b'"sequence":0,"sequence":'), b'\xff',
                b'[' * 2000, b'null', encoded + b' ' * (1024 * 1024)):
        unknown(report(tmp_path, raw))
    data = history(*([{}] * 1024))
    data["complete_through_ns"] = START + 20000
    assert report(tmp_path, data, regression_ns=START + 20000)["reason"] == "too_large"
    report(tmp_path, history())
    unknown(changes_before(tmp_path / "private-missing", **QUERY))
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "private-name.json")
    unknown(changes_before(link, **QUERY))
