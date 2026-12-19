"""Stand-in engine for the AgentX dry run: benchmarks/upstream.py with an engine-like prefix cache.

upstream.py's own cache compares each request with the previous one of the same `user`, which AgentX
never sends. This swaps in one shared LRU cache of chained-hash blocks (as vLLM's/SGLang's prefix
cache, across sessions), so `cached_tokens` means "the leading blocks this engine still holds".
Tokens are bytes / 4, as upstream.py. Everything else (HTTP, streaming, usage shape) is upstream.py's.

Usage: python experiments/agentx_dryrun/standin.py PORT
  STANDIN_CACHE_BLOCKS  capacity in 64-token blocks (default 16384, about 1M tokens, one GPU's KV pool)
  STANDIN_LOG           JSONL file: per request, the headers and top-level body keys received
  STANDIN_DUMP          directory: every request body, one JSONL file per X-Correlation-ID (or X-Session-Id, as the proxy forwards it), for replay.py
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
_argv, sys.argv = sys.argv, sys.argv[:2]  # upstream.py reads DELAY/CHUNKS from argv[2:] at import
import upstream

sys.argv = _argv


class PrefixCache:
    BLOCK_BYTES = 256  # 64 tokens at upstream.py's 4 bytes per token

    def __init__(self, capacity_blocks: int = 16384):
        self.capacity = capacity_blocks
        self.blocks: OrderedDict[bytes, None] = OrderedDict()
        self.lock = threading.Lock()

    def cached_tokens(self, raw: bytes) -> int:
        """Leading full blocks already held (counted as tokens), then store every full block of raw."""
        keys, h = [], b""
        for i in range(0, len(raw) - self.BLOCK_BYTES + 1, self.BLOCK_BYTES):
            h = hashlib.blake2b(h + raw[i:i + self.BLOCK_BYTES], digest_size=16).digest()
            keys.append(h)
        with self.lock:
            hit = 0
            while hit < len(keys) and keys[hit] in self.blocks:
                hit += 1
            for k in keys:
                self.blocks[k] = None
                self.blocks.move_to_end(k)
            while len(self.blocks) > self.capacity:
                self.blocks.popitem(last=False)
        return hit * self.BLOCK_BYTES // 4


def main():
    """Patch upstream.py (here, not at import, so importing PrefixCache changes nothing) and serve."""
    cache = PrefixCache(int(os.environ.get("STANDIN_CACHE_BLOCKS", "16384")))
    log, dump = os.environ.get("STANDIN_LOG"), os.environ.get("STANDIN_DUMP")
    log_lock = threading.Lock()

    def usage_counts(raw: bytes, body: dict) -> tuple[int, int]:
        prompt = max(1, len(raw) // 4)
        return prompt, min(cache.cached_tokens(raw), prompt)

    upstream._usage_counts = usage_counts
    post = upstream.H.do_POST

    def do_POST(self):  # log and/or dump, then hand the same bytes to upstream.py
        n = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(n)
        body = json.loads(raw or b"{}")
        row = {"t": time.time(), "path": self.path, "headers": dict(self.headers), "bytes": len(raw),
               "body_keys": sorted(body), "n_messages": len(body.get("messages") or []),
               "extra": {k: body[k] for k in body if k not in ("messages", "tools")}}
        with log_lock:
            if log:
                with open(log, "a") as f:
                    f.write(json.dumps(row) + "\n")
            if dump:
                cid = "".join(ch for ch in self.headers.get("X-Correlation-ID") or self.headers.get("X-Session-Id", "none") if ch.isalnum() or ch == "-")
                # shortcut: raw bytes go in as-is so replay sends the same bytes; a body with a literal newline
                # (pretty-printed JSON) would split its line. AgentX and the proxy send compact JSON.
                with open(os.path.join(dump, (cid or "none") + ".jsonl"), "ab") as f:
                    f.write(json.dumps({"t": row["t"], "path": self.path}).encode()[:-1] + b',"body":' + raw + b"}\n")
        self.rfile = io.BytesIO(raw)
        post(self)

    if log or dump:
        upstream.H.do_POST = do_POST
    get = upstream.H.do_GET

    def do_GET(self):  # /metrics in SGLang's Prometheus naming, for AIPerf's server-metrics scrape
        if self.path.rstrip("/") != "/metrics":
            return get(self)
        held = len(cache.blocks) * PrefixCache.BLOCK_BYTES // 4
        text = ("# TYPE sglang:cache_hit_rate gauge\nsglang:cache_hit_rate 0\n"
                f"# TYPE sglang:num_used_tokens gauge\nsglang:num_used_tokens {held}\n")
        self._send(200, text.encode(), ctype="text/plain; version=0.0.4")

    upstream.H.do_GET = do_GET
    srv = upstream.Server(("127.0.0.1", int(sys.argv[1])), upstream.H)
    print("ready", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
