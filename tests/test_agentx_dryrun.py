"""AgentX dry run: the stand-in engine's prefix cache."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "agentx_dryrun"))

from standin import PrefixCache

BLOCK = PrefixCache.BLOCK_BYTES


def test_first_request_is_cold_and_a_repeat_is_warm_to_the_last_full_block():
    c = PrefixCache()
    raw = b"a" * (BLOCK * 3 + 10)
    assert c.cached_tokens(raw) == 0
    assert c.cached_tokens(raw) == 3 * BLOCK // 4


def test_an_appended_turn_reuses_the_shared_prefix_across_sessions():
    c = PrefixCache()
    c.cached_tokens(b"s" * BLOCK * 2 + b"x" * BLOCK)  # another session, same system prompt
    assert c.cached_tokens(b"s" * BLOCK * 2 + b"y" * BLOCK) == 2 * BLOCK // 4


def test_a_changed_first_block_misses_everything_after_it():
    c = PrefixCache()
    c.cached_tokens(b"a" * BLOCK * 4)
    assert c.cached_tokens(b"b" + b"a" * (BLOCK * 4 - 1)) == 0


def test_eviction_is_least_recently_used():
    c = PrefixCache(capacity_blocks=2)
    c.cached_tokens(b"a" * BLOCK)
    c.cached_tokens(b"b" * BLOCK)
    c.cached_tokens(b"a" * BLOCK)  # touch a
    c.cached_tokens(b"c" * BLOCK)  # evicts b
    assert c.cached_tokens(b"a" * BLOCK) == BLOCK // 4
    assert c.cached_tokens(b"b" * BLOCK) == 0


def test_size_bins_bracket_agentx_percentiles():
    from replay import size_bin
    assert size_bin(2_000) == "<44K"
    assert size_bin(88_000) == "44K-180K (p50 ~88K)"
    assert size_bin(272_000) == "180K-470K (p90 ~272K)"
    assert size_bin(675_000) == ">=470K (p99 ~675K)"
