"""#247: Claude behind an OpenAI-compatible gateway (OpenRouter) reports its cache writes as one count, without their
lifetime, priced at the 5-minute rate since #244. When every cache_control marker the request sent asked for
"ttl": "1h", the writes are 1-hour ones (as the LiteLLM callback reads them): priced at the 1-hour rate through
`prefixwise serve` too. Mixed or default markers stay at 5 minutes."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from prefixwise.collector import _claude_1h_writes, _gateway_1h
from prefixwise.pricing import PriceTable
from prefixwise.proxy import PrefixwiseProxy

# claude-sonnet-5-5 (prices.json): input 2.0, cache_write_5m 2.5, cache_write_1h 4.0, cache_read 0.1, output 10.0
USAGE = {"prompt_tokens": 10000, "completion_tokens": 100,
         "prompt_tokens_details": {"cached_tokens": 6000, "cache_write_tokens": 3000}}
AT_1H = (1000 * 2.0 + 6000 * 0.1 + 3000 * 4.0 + 100 * 10.0) / 1e6  # 0.0156
AT_5M = (1000 * 2.0 + 6000 * 0.1 + 3000 * 2.5 + 100 * 10.0) / 1e6  # 0.0111


class Upstream:
    def __init__(self, usage):
        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                sent = json.loads(self.rfile.read(int(self.headers["content-length"])))
                b = json.dumps({"id": "gen-1", "model": sent["model"],
                                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                "usage": usage}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/api/v1"


def body(*ttls, model="anthropic/claude-sonnet-5.5", system_text="You are a coding agent. " * 40):
    def text(t, ttl):
        part = {"type": "text", "text": t}
        if ttl is not False:
            part["cache_control"] = {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}
        return part
    system, user = (ttls + (False, False))[:2]
    return {"model": model, "messages": [{"role": "system", "content": [text(system_text, system)]},
                                         {"role": "user", "content": [text("Fix the parser.", user)]}]}


def served(b, usage=USAGE):
    up = Upstream(usage)
    try:
        return PrefixwiseProxy(upstream_url=up.url, mock=False).handle("openai", b, {})[1]
    finally:
        up.server.shutdown()


def test_every_marker_1h_prices_the_writes_at_the_1h_rate():
    entry = served(body("1h", "1h"))
    assert entry.cost == pytest.approx(AT_1H) and entry.cost_cache_write == pytest.approx(3000 * 4.0 / 1e6)
    assert entry.cache_write_tokens == 3000 and entry.cached_tokens == 6000 and entry.prompt_tokens == 10000


@pytest.mark.parametrize("ttls", [("1h", None), ("1h", "5m"), (None, None), (False, False)],
                         ids=["1h_and_default", "1h_and_5m", "default", "no_markers"])
def test_otherwise_the_5m_rate_stays(ttls):
    assert served(body(*ttls)).cost == pytest.approx(AT_5M)


def test_a_usage_split_by_lifetime_is_priced_as_it_is():
    usage = {**USAGE, "prompt_tokens_details": {**USAGE["prompt_tokens_details"], "cache_write_tokens_details":
                                                {"ttl_30m_tokens": 3000, "ttl_12h_tokens": 0}}}
    rates = PriceTable.load().rates_for("claude-sonnet-5-5")
    assert _claude_1h_writes("openai", usage, True, rates) == ("openai", usage)


def test_only_a_claude_row_and_only_the_openai_shape():
    prices = PriceTable.load()
    claude, gpt = prices.rates_for("claude-sonnet-5-5"), prices.rates_for("gpt-5.6-terra")
    assert _gateway_1h("openai", True, claude)
    assert not _gateway_1h("openai", False, claude)
    assert not _gateway_1h("anthropic", True, claude)  # (Anthropic's own usage splits its writes)
    assert not _gateway_1h("openai", True, gpt)
    assert not _gateway_1h("openai", True, None)
    assert _claude_1h_writes("openai", {**USAGE, "prompt_tokens_details": {"cached_tokens": 6000}}, True,
                             claude)[0] == "openai"  # no writes: nothing to price at another rate


def test_an_openai_model_with_1h_markers_is_unchanged():
    usage = {"prompt_tokens": 10000, "completion_tokens": 100,
             "prompt_tokens_details": {"cached_tokens": 6000, "cache_write_tokens": 3000}}
    gpt = served(body("1h", "1h", model="gpt-5.6-terra"), usage)
    plain = served(body(False, False, model="gpt-5.6-terra"), usage)
    assert gpt.cost is not None and gpt.cost == pytest.approx(plain.cost)


class Turns(Upstream):
    """An upstream that answers each request with the next usage."""

    def __init__(self, usages):
        usages = list(usages)

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                sent = json.loads(self.rfile.read(int(self.headers["content-length"])))
                b = json.dumps({"id": f"gen-{len(usages)}", "model": sent["model"],
                                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                "usage": usages.pop(0)}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/api/v1"


@pytest.mark.parametrize("ttl,rate", [("1h", 4.0), (None, 2.5)], ids=["1h", "default"])
def test_an_unread_write_is_priced_at_the_lifetime_its_markers_asked_for(ttl, rate):
    wrote = {"prompt_tokens": 3000, "completion_tokens": 10,
             "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 3000}}
    up = Turns([wrote, wrote])
    try:
        p = PrefixwiseProxy(upstream_url=up.url, mock=False)
        h = {"x-prefixwise-session-id": "s-247"}
        p.handle("openai", body(ttl, ttl), h)
        second = p.handle("openai", body(ttl, ttl, system_text="You are a careful coding agent. " * 40), h)[1]
    finally:
        up.server.shutdown()
    assert second.unread_write_tokens == 3000
    assert second.unread_write_cost == pytest.approx(3000 * (rate - 2.0) / 1e6)
