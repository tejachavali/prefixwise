"""A changed parameter after the cache entry expired (#184, item 61).

When the blocks are equal but a prompt-affecting parameter changed, and the cache entry had also
expired with nothing read, the expiry is the cause (`ttl_expired`, not waste): nothing was reusable,
whatever changed. The parameter stays a secondary cause, as a changed block does in the same case.
Before, the parameter was checked first and the turn was named `param_rendered`.
"""

import copy

import pytest
from test_details import MORE, USER, a_usage, body, idle, proxy, turn

from prefixwise.classifier import MissCause, RequestSnapshot, classify
from prefixwise.fingerprint import Fingerprinter

FP = Fingerprinter()
BLOCKS = FP.fingerprint_blocks([("system", "Be careful."), ("messages", {"role": "user", "content": "hi"})])


def snap(cached=0, params=None, **kw):
    kw.setdefault("has_breakpoint", True)
    return RequestSnapshot(model="gpt-5.6-terra", provider="openai", blocks=BLOCKS, prompt_tokens=4000,
                           cached_tokens=cached, params=params or {}, **kw)


@pytest.mark.parametrize("before, after", [
    ({"tool_choice": "auto"}, {"tool_choice": "none"}),
    ({}, {"response_format": {"type": "json_object"}}),
    ({"reasoning_effort": "low"}, {}),
])
def test_a_changed_param_after_expiry_is_the_expiry(before, after):
    c = classify(snap(params=before), snap(params=after, gap_seconds=3600, ttl_seconds=300))
    assert c.cause is MissCause.TTL_EXPIRED and c.legit is True
    assert MissCause.PARAM_RENDERED in c.secondary
    assert c.score is False and not c.cold_unchanged  # nothing for the lifetime estimate to learn
    assert "params" in c.evidence and "cost nothing more" in c.evidence


def test_the_same_params_after_expiry_stay_the_expiry():
    c = classify(snap(params={"tool_choice": "auto"}),
                 snap(params={"tool_choice": "auto"}, gap_seconds=3600, ttl_seconds=300))
    assert c.cause is MissCause.TTL_EXPIRED and MissCause.PARAM_RENDERED not in c.secondary


@pytest.mark.parametrize("kw", [
    {"gap_seconds": 60, "ttl_seconds": 300},     # the entry was still live
    {"gap_seconds": 3600, "ttl_seconds": None},  # no lifetime known
    {"gap_seconds": None, "ttl_seconds": 300},   # no gap known
])
def test_a_changed_param_without_a_known_expiry_is_still_param_rendered(kw):
    c = classify(snap(params={"tool_choice": "auto"}), snap(params={"tool_choice": "none"}, **kw))
    assert c.cause is MissCause.PARAM_RENDERED and c.legit is None


def test_a_read_after_the_gap_is_not_an_expiry():
    # Something was read: the entry had not expired, so the TTL rule does not apply.
    c = classify(snap(params={"tool_choice": "auto"}),
                 snap(cached=1000, params={"tool_choice": "none"}, gap_seconds=3600, ttl_seconds=300))
    assert c.cause is MissCause.PARAM_RENDERED


def test_through_the_proxy_the_row_is_the_expiry_with_nothing_avoidable():
    p = proxy([a_usage(write5=8_000), a_usage(write5=8_200, fresh=0)])
    turn(p, body([USER]))
    idle(p, 3600)
    b2 = copy.deepcopy(body(MORE))
    b2["tool_choice"] = {"type": "any"}
    e = turn(p, b2)
    assert e.cause == "ttl_expired" and e.legit
    assert "param_rendered" in (e.secondary_causes or "")
    assert not e.avoidable_tokens
    assert e.missed_tokens is None  # the prompt changed: what a live cache would have served is not known
