# Prefixwise benchmark: 2026-12-10

Prefixwise 0.15.0, Python 3.12.3, 16 CPUs, Linux x86_64. Fake upstream on localhost in its own process; proxy is the real `prefixwise serve` with an on-disk ledger. Overhead = proxy latency minus direct latency to the same upstream, same request shape.

## Edge cost per request (in process, upstream answers at once)

240 requests from 16 sessions of 15 turns, 81-167 KB (median 124 KB), 24 blocks each.

| ms per request | JSON encoding | SHA-256 | masking | JSON encodings per block | fingerprint passes |
|---:|---:|---:|---:|---:|---:|
| **5.44 ms** | 30% | 5% | 29% | 3.5 | 2.0 |

Shares are of the time under cProfile (a second run); ms per request is from the first, unprofiled.

## Upstream over HTTPS (a new TLS connection per call)

Superseded by [2026-12-17-tls.md](2026-12-17-tls.md): here the fake provider ran each TLS handshake inside `accept()`, on its one accepting thread, so the concurrent HTTPS row partly measured that queue.

| upstream | sequential p50 | sequential p95 | concurrency | req/s | p50 | p99 | errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| http | 18.04 ms | 24.86 ms | 32 | 66.3 | 377.73 ms | 1766.48 ms | 0 |
| https | 21.02 ms | 28.76 ms | 32 | 62.3 | 420.22 ms | 1672.53 ms | 0 |

On localhost the difference is the handshake's CPU cost; over a network each new connection also costs its round trips.

## A collector and two edges, against one proxy

| routing | requests | rows (one proxy) | rows (collector) | missing | differ | how | last row after the last answer |
|---|---:|---:|---:|---:|---:|---|---:|
| sticky | 200 | 200 | 200 | 0 | 0 | - | 0.21 s |
| round-robin | 200 | 200 | 200 | 0 | 0 | - | 0.15 s |

