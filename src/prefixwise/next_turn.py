"""When a session's next request is likely to come, from the idle gaps between its own turns (#377).

Opt-in (`prefixwise serve --next-turn-hint`, `PREFIXWISE_NEXT_TURN_HINT=1`, also read by the ASGI
middleware): every response of a session with enough history carries

    X-Prefixwise-Next-Turn: 42; gaps=6; cache=alive

- the first number: the seconds this session has usually waited, after a response ended, before it
  sent its next request (the median of its last KEEP idle gaps, rounded to the second);
- `gaps`: how many gaps that median is of (at least MIN_GAPS, at most KEEP);
- `cache`: whether the provider's cache would still hold this turn's prefix by then. `alive` or
  `expired` against a stated lifetime (`proxy.cache_ttl_seconds`: Anthropic's 5 minutes or 1 hour, an
  X-Prefixwise-Cache-Ttl header, OpenAI's 24 h retention), counted from when this request was sent, as
  providers count it; with none stated, against what this ledger has seen of the cache on this provider
  and model (`prefixwise.lifetime`: `alive` within alive_up_to, `expired` at cold_from or later), in idle
  gaps, which is what that was learned from. `unknown` otherwise, and always for a self-hosted engine,
  which evicts by memory pressure, not by time.

An engine or a router can read it as "this session is back in about 42 s": keep or offload its
blocks rather than evict them. Prefixwise only publishes the signal: no engine or router acts on it
here, and nothing about the request or the response changes. Whether Prefixwise should ever act on it
(warm a prefix ahead of the next turn) is the prewarm question of #233, decided together with this one.

This is new: `prefixwise.lifetime` learns how long a provider's cache lasts (per provider and model,
from hits and cold reads after idle gaps); nothing in Prefixwise estimated when a session comes back
until this. It is the plainest estimate the edge can make from what it already sees, its own sessions'
send and end times, and it claims nothing without evidence: no header for a session with fewer than
MIN_GAPS idle gaps, for requests that named no session (the default session of a shared edge holds
every such conversation), or for an error response. A gap is counted only when the session had nothing
in flight: a request sent while another of the session's was still answering (parallel subagents on one
session) is not an idle gap, and is not counted as a short one either.

Limits, said plainly: the median of a session's past is not a forecast of a person (an agent's tool
loop comes back in seconds, then waits minutes on a person; the median says the seconds). A stream's
header goes out before its answer, so a stated lifetime is compared from what has passed by then (a
lower bound on the age). The state is per edge process, in memory, bounded (MAX_SESSIONS sessions, least
recently seen dropped first): behind several edges, each sees only the turns it served. A remote
collector does not change the gaps (they are timed here), only the learned lifetime, which an edge
without a ledger of its own does not have (`cache=unknown` unless a lifetime is stated).
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass

HEADER = "X-Prefixwise-Next-Turn"
MIN_GAPS = 3        # idle gaps a session needs before its next turn is estimated
KEEP = 16           # most recent idle gaps kept per session
STALE_SECONDS = 900  # a request in flight longer than this never ended for us (a dropped path): forgotten
MAX_SESSIONS = int(os.environ.get("PREFIXWISE_MAX_SESSIONS", "10000"))


def enabled() -> bool:
    """PREFIXWISE_NEXT_TURN_HINT (`--next-turn-hint` on `serve`): off unless 1, true or yes."""
    return os.environ.get("PREFIXWISE_NEXT_TURN_HINT", "").lower() in ("1", "true", "yes")


def median(values) -> float:
    """The median: the middle value, or the mean of the two middle ones."""
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


@dataclass(frozen=True)
class Estimate:
    seconds: float  # the median idle gap: expected seconds from this response's end to the next request
    gaps: int       # how many gaps it is of

    def header(self, cache: str = "unknown") -> str:
        return f"{round(self.seconds)}; gaps={self.gaps}; cache={cache}"


def cache_state(est: Estimate, *, ttl: float | None, age_now: float, observed=None, engine: bool = False) -> str:
    """alive, expired or unknown: whether the cache would hold this turn's prefix when the next turn comes.

    ttl: the stated lifetime, compared with the entry's age then (`age_now`, the seconds since this
    request was sent, plus the expected gap). observed: a `prefixwise.lifetime.Observed`, used only with no
    stated lifetime, compared with the gap itself. A self-hosted engine has no lifetime: unknown."""
    if engine:
        return "unknown"
    if ttl is not None:
        return "alive" if age_now + est.seconds <= ttl else "expired"
    if observed is not None:
        if observed.alive_up_to is not None and est.seconds <= observed.alive_up_to:
            return "alive"
        if observed.cold_from is not None and est.seconds >= observed.cold_from:
            return "expired"
    return "unknown"


class _Session:
    __slots__ = ("gaps", "last_done", "flying")

    def __init__(self):
        self.gaps: deque = deque(maxlen=KEEP)
        self.last_done: float | None = None
        self.flying: dict = {}  # request id -> sent at


class NextTurns:
    """Per session, the idle gaps between its turns, in memory, bounded. Thread-safe.

    sent() when a request goes out, done() when its response ended (or failed): the gap is from the
    session's latest end to this send, counted only when nothing of the session was in flight."""

    def __init__(self, limit: int = MAX_SESSIONS):
        self._sessions: OrderedDict = OrderedDict()
        self._limit = limit
        self._lock = threading.Lock()

    def _get(self, key) -> _Session:
        s = self._sessions.get(key)
        if s is None:
            s = self._sessions[key] = _Session()
            while len(self._sessions) > self._limit:
                self._sessions.popitem(last=False)
        self._sessions.move_to_end(key)
        return s

    def sent(self, key, request_id: str, at: float) -> None:
        with self._lock:
            s = self._get(key)
            for rid, t in list(s.flying.items()):
                if at - t > STALE_SECONDS:
                    s.flying.pop(rid, None)
            if not s.flying and s.last_done is not None and at >= s.last_done:
                s.gaps.append(at - s.last_done)
            s.flying[request_id] = at

    def done(self, key, request_id: str, at: float) -> None:
        with self._lock:
            s = self._sessions.get(key)
            if s is None:  # never sent through here (a request that named no conversation): nothing to time
                return
            self._sessions.move_to_end(key)
            s.flying.pop(request_id, None)
            if s.last_done is None or at > s.last_done:
                s.last_done = at

    def estimate(self, key) -> Estimate | None:
        """The session's next turn, or None with fewer than MIN_GAPS idle gaps."""
        with self._lock:
            s = self._sessions.get(key)
            gaps = list(s.gaps) if s is not None else []
        if len(gaps) < MIN_GAPS:
            return None
        return Estimate(median(gaps), len(gaps))
