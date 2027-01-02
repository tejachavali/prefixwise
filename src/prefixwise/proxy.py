"""Minimal Prefixwise proxy (stdlib only).

Drop-in OpenAI-compatible endpoint. Sees the exact bytes on the wire,
fingerprints the request, chains the provider's native diagnostics,
records a ledger entry, and forwards to the upstream when configured.

- ``PREFIXWISE_UPSTREAM_URL``: upstream base URL, e.g. https://api.openai.com.
  If unset, the proxy runs in mock mode (``PREFIXWISE_MOCK_UPSTREAM=1``
  or no upstream): it returns a synthetic cached_tokens usage so the
  fingerprint/classifier/ledger path can be exercised locally with no
  API key and no cost.
- ``PREFIXWISE_API_KEY``: upstream API key (never logged).
- ``PREFIXWISE_LEDGER_PATH``: SQLite ledger path (default in-memory).
- ``PREFIXWISE_HMAC_KEY``: per-install key; with it every block hash is an HMAC.

Endpoints:
- POST /v1/chat/completions  (OpenAI-compatible)
- POST /v1/responses         (OpenAI Responses API, comparison_response_id chained)
- POST /v1/messages          (Anthropic-compatible, diagnostics chained)
- POST .../models/<model>:generateContent, :streamGenerateContent  (Gemini's own API and Vertex AI's,
  recorded only in front of a Google host, forwarded as received; never sent PREFIXWISE_API_KEY)
- POST /tasks               (record a task outcome)
- GET  /health, GET /ledger  (ledger roll-up as JSON)
- GET  /requests/<id>       (one ledger entry, by X-Prefixwise-Request-Id)

The client gets the upstream response and status unchanged. Prefixwise's
verdict rides in response headers: X-Prefixwise-Request-Id,
X-Prefixwise-Cause, X-Prefixwise-Legit, X-Prefixwise-Avoidable-Tokens.
Session/agent identity: X-Prefixwise-Session-Id / X-Prefixwise-Agent-Id
headers, or session_id / agent_id body fields (stripped before
forwarding), or the client's own x-session-id (forwarded unchanged: routers
route on it). Prefixwise sends no x-session-id of its own. Client auth
headers are passed through; PREFIXWISE_API_KEY, if set, overrides them. stream=true is relayed as SSE unchanged; its verdict is recorded when
the stream ends and served at GET /requests/<X-Prefixwise-Request-Id>.
Task outcomes: POST /tasks with task_id, boolean success and optional source;
requests join a task via X-Prefixwise-Task-Id or a task_id body field.

Engine join (v2): the proxy sets X-Request-Id and session_id on
forwarded requests. vLLM >= v0.30.0 (Sep 22, 2026) stamps session_id
onto every BlockStored KV event; LMCache --lookup-hash-log-dir logs
the same request id; SGLang accepts rid/session_id and
return_cached_tokens_details. Join is on request id, never hash
recomputation. Time-window fallback is flagged low confidence only.
The production-stack LookupMsg preflight is NOT claimed to work
against current LMCache (its import path breaks; pin unverified).
"""

from __future__ import annotations

import collections
import hashlib
import http.client
import json
import math
import os
import re
import socket
import socketserver
import stat
import sys
import threading
from collections import OrderedDict
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import nofollow
from .classifier import (MIN_PROVIDER_TTL_SECONDS, _blocks_by_role, _role_unchanged, anthropic_min_prefix,
                         conversation_kept, openai_model)
from .details import Facts, body_facts, cache_key_digest, keeps_thinking, usage_facts
from .diagnostics import anthropic_diagnostics
from .fingerprint import RESUME_CUTS, Fingerprinter, block_identity, cache_markers, without_cache_markers
from .fixes import apply_fixes, auto_breakpoints, cache_key_for, parse_fixes
from .gemini import extract_blocks as gemini_blocks, field as gemini_field, read_response as gemini_response
from .gemini import request_params as gemini_params
from . import api, auth
from .pricing import PriceTable, breakdown, cache_reported, completion_tokens_of, normalize_usage  # noqa: F401 (re-exported)
from .pricing import (AZURE_SETTING, WarnOnce, azure_declared, azure_misnamed_warning,
                      azure_passed_over_warning, azure_priced_as, azure_substitution_warning,
                      parse_azure_deployments, vertex_location)
from .engines import azure_host, gemini_host, host_in
from .ledger import Ledger, LedgerEntry
from .collector import (Collector, LANE_THREADS, scoped, MAX_SESSIONS, _CONVERSATION, _Lane,  # noqa: F401 (re-exported)
                        _SessionMap, _best_parent, _identity)
from . import __version__
from .records import PARAM_KEYS, ROW_TAGS, OrgMismatch, TurnRecord, owner_label, prompt_params, ttft_ms_of
from .threads import ThreadStore, fallback_entry, fallback_of, reply_of, thread_of


def extract_blocks(body: dict, provider: str) -> list[tuple[str, object]]:
    """Split a rendered request into blocks in prefix order.

    OpenAI order is tools before developer/system (OpenAI Prompt
    Caching 201, verified Nov 2026); Anthropic is tools, system,
    messages. This is the v2 order, not the v1 assumption. Gemini
    (`generateContent`) is read by prefixwise.gemini, in the order it
    assumes until measured: explicit cache, system instruction, tools,
    contents. It has no cache markers, so nothing is removed.
    """
    if provider == "gemini":
        return gemini_blocks(body)
    blocks = [(role, _strip_cache_markers(value)) for role, value in _extract_blocks_raw(body, provider)]
    if provider == "anthropic":
        drops = not keeps_thinking(str(body.get("model") or ""))
        blocks = [(role, _anthropic_form(role, value, drops)) for role, value in blocks]
    return blocks


def _anthropic_form(role: str, value: object, drops_thinking: bool) -> object:
    """An Anthropic block (its markers already removed) in the one form Prefixwise fingerprints: a lone text
    block written as a string is, and, on a model that drops earlier turns' thinking from the prompt itself,
    without that thinking (a client that sends or omits it renders the same prompt: it must not look like
    an edit)."""
    value = _anthropic_text_blocks(role, value)
    return _without_thinking(value) if drops_thinking else value


def breakpoint_head(body: dict, provider: str) -> tuple[int, str, object] | None:
    """(index in extract_blocks, role, value) of the message cut where this request's cache entry ends, when it
    ends inside a message: Anthropic caches the prompt up to and including the block that carries the last
    cache marker, so when that block is a content block of a message, and not the message's last, the blocks
    after it are not in the entry. A router that appends an instruction block after the moving marker of the
    newest user message, then sends the message back without it, keeps the cached prefix (Nasiko's LLM Router,
    2026-12-11). The value is normalised as extract_blocks normalises the whole message (markers removed, a
    lone text block in one form, thinking dropped where the model drops it), so its fingerprint is what the
    next turn's copy of the message is compared with (classifier._kept).

    None when the entry ends anywhere else: no marker, top-level automatic caching (the last block), a marker on
    a tool, the system prompt or a message's last block, or one inside a tool result's own content only.
    Anthropic only: the rule is Anthropic's."""
    if provider != "anthropic" or body.get("cache_control"):
        return None
    raw = _extract_blocks_raw(body, provider)
    last = next((k for k in range(len(raw) - 1, -1, -1) if cache_markers(raw[k][1])), None)
    if last is None:
        return None
    role, message = raw[last]
    content = message.get("content") if isinstance(message, dict) else None
    if role not in ("messages", "tool_results") or not isinstance(content, list):
        return None
    j = next((k for k in range(len(content) - 1, -1, -1)
              if isinstance(content[k], dict) and isinstance(content[k].get("cache_control"), dict)), None)
    if j is None or j == len(content) - 1 or cache_markers(content[j + 1:]):
        return None
    value = _anthropic_form(role, _strip_cache_markers({**message, "content": content[:j + 1]}),
                            not keeps_thinking(str(body.get("model") or "")))
    return last, role, value


def resumption_marks(body: dict, provider: str) -> tuple[int | None, list[tuple[int, object]]]:
    """Anthropic Resumable Messages (#428): (the index in extract_blocks of the paused message, or None; the
    newest assistant message's cuts, as (index, value) pairs). A request that sends a resumption token sends the
    paused turn's complete blocks in one assistant message at the end of `messages`, and the turn's later
    responses are added to that same message ("To resume again, add the new blocks to the same `assistant`
    message", Resumable Messages, read 2026-12-28): that message is paused. A request that enables resumption
    (`resumption` present, with or without a token) gets the cuts of its newest assistant message, each value
    normalised as extract_blocks normalises the whole message, so that a cut equal to the previous request's
    paused message is that message, grown. The token itself is never read beyond its presence."""
    resumption = body.get("resumption") if provider == "anthropic" else None
    if not isinstance(resumption, dict):
        return None, []
    raw = _extract_blocks_raw(body, provider)
    newest = next((k for k in range(len(raw) - 1, -1, -1)
                   if raw[k][0] == "messages" and isinstance(raw[k][1], dict) and raw[k][1].get("role") == "assistant"),
                  None)
    if newest is None:
        return None, []
    paused = newest if newest == len(raw) - 1 and resumption.get("token") else None
    message = raw[newest][1]
    content = message.get("content")
    if not isinstance(content, list) or len(content) < 2:
        return paused, []
    drops = not keeps_thinking(str(body.get("model") or ""))
    cuts = [(newest, _anthropic_form("messages", _strip_cache_markers({**message, "content": content[:k]}), drops))
            for k in range(max(1, len(content) - RESUME_CUTS), len(content))]
    return paused, cuts


def fingerprint_request(fingerprinter: Fingerprinter, body: dict, provider: str,
                        pairs: list[tuple[str, object]] | None = None) -> list:
    """The request's block fingerprints (extract_blocks, or `pairs` when the caller has them), with `head` set
    on the message its cache entry ends inside of (breakpoint_head), and a resumed turn's `paused` and `cuts`
    (resumption_marks): what every edge records."""
    pairs = extract_blocks(body, provider) if pairs is None else pairs
    fps = fingerprinter.fingerprint_blocks(pairs)
    cut = breakpoint_head(body, provider)
    if cut is not None and cut[0] < len(fps):
        at, role, value = cut
        fps[at].head = block_identity(fingerprinter.fingerprint_block(role, at, value))
    paused, cuts = resumption_marks(body, provider)
    if paused is not None and paused < len(fps) and fps[paused].role == "messages":
        fps[paused].paused = True
    if cuts and cuts[0][0] < len(fps) and fps[cuts[0][0]].role == "messages":
        fps[cuts[0][0]].cuts = ",".join(block_identity(fingerprinter.fingerprint_block("messages", at, value))
                                        for at, value in cuts)
    return fps


def _without_thinking(value: object) -> object:
    if isinstance(value, dict) and value.get("role") == "assistant" and isinstance(value.get("content"), list):
        return {**value, "content": [b for b in value["content"]
                                     if not (isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"))]}
    return value


def _anthropic_text_blocks(role: str, value: object) -> object:
    """Anthropic treats string content as one text block: "x" and
    [{"type": "text", "text": "x"}] render the same prompt. Clients switch
    between the two (a message gets list form while it carries the moving
    cache breakpoint, then reverts to a string), so fingerprint one form.
    A block holding only its type and text is written in that form too, key
    order included: a gateway that writes sorted keys sends {"text", "type"}
    once its marker is stripped, and the string it sends the next turn must
    hash the same (raw hashes see key order)."""
    if role == "system":
        return _text_content(value)
    if isinstance(value, dict) and "content" in value:
        return {**value, "content": _text_content(value["content"])}
    return value


def _text_content(content: object) -> object:
    """A string, or a list of blocks, in the one form Prefixwise fingerprints."""
    if isinstance(content, str):
        return [_text_block(content)]
    if isinstance(content, list):
        return [_text_block(b["text"]) if isinstance(b, dict) and b.keys() == {"type", "text"}
                and b.get("type") == "text" else b for b in content]
    return content


def _text_block(text: object) -> dict:
    return {"type": "text", "text": text}


def _strip_cache_markers(value: object) -> object:
    """Drop cache_control markers before fingerprinting.

    A breakpoint says where the provider should cache, not what the prompt
    is. The standard Anthropic pattern moves the breakpoint to the newest
    message every turn; fingerprinting the marker made every ordinary turn
    look like HISTORY_EDIT. Breakpoint presence is checked separately
    (has_cache_breakpoint) on the untouched body. Only markers are dropped:
    a `cache_control` inside a tool's schema or a tool call's input is the
    prompt's own content (fingerprint.without_cache_markers).
    """
    return without_cache_markers(value)


_SYSTEM_ROLES = ("system", "developer")


def _extract_blocks_raw(body: dict, provider: str) -> list[tuple[str, object]]:
    if provider != "anthropic" and is_responses_body(body):
        return _extract_responses_blocks(body)
    blocks: list[tuple[str, object]] = []
    # One block per tool: the classifier compares the tool multiset, so
    # a reordered tool list is TOOL_RESERIALIZE, not a catalog change.
    tools = body.get("tools") or []
    leading = 0  # leading system/developer messages taken as the system prompt (OpenAI shape)
    if provider == "anthropic":
        for tool in tools:
            blocks.append(("tools", tool))
        if body.get("system"):
            blocks.append(("system", body["system"]))
    else:
        for tool in tools:
            blocks.append(("tools", tool))
        # The older Chat Completions `functions` list is rendered into the prompt as tools are (#184):
        # unread, a changed function catalog compared as unchanged, and the miss was put down to
        # something else. One block per function, as for tools.
        functions = body.get("functions")
        for fn in functions if isinstance(functions, list) else []:
            blocks.append(("tools", fn))
        if body.get("system") is not None:
            blocks.append(("system", body["system"]))
        # The leading system and developer messages are the system prompt (OpenAI: tools, then
        # developer / system, then the conversation), each its own block, in order. One that comes
        # later (an agent's mid-conversation reminder) is rendered where it was sent: it is part of
        # the conversation, and appending one is growth, not a system prompt edit.
        for m in body.get("messages", []) or []:
            if not (isinstance(m, dict) and m.get("role") in _SYSTEM_ROLES):
                break
            blocks.append(("system", m.get("content")))
            leading += 1
    for m in (body.get("messages", []) or [])[leading:]:
        blocks.append(("tool_results" if _is_tool_result(m, provider) else "messages", m))
    return blocks


def _is_tool_result(m: dict, provider: str) -> bool:
    """Tool output is its own block group, so a mutated or cleared result is
    TOOL_RESULT_MUTATION (or a compaction), not a generic history edit.
    OpenAI chat: role "tool". Anthropic: a user turn made only of
    tool_result blocks. Responses: function_call_output items."""
    if m.get("type") == "function_call_output":
        return True
    if provider == "anthropic":
        content = m.get("content")
        return (m.get("role") == "user" and isinstance(content, list) and bool(content)
                and all(isinstance(c, dict) and c.get("type") == "tool_result" for c in content))
    return m.get("role") == "tool"


def cache_ttl_seconds(provider: str, body: dict, headers: dict | None = None) -> float | None:
    """The cache lifetime that applies to this request, or None if unknown.

    An X-Prefixwise-Cache-Ttl header wins. Anthropic: 5 minutes by default,
    1 hour when a cache_control breakpoint asks for ttl "1h". OpenAI: 24 h
    with prompt_cache_retention "24h"; the default in-memory retention is
    not a fixed number (5-10 min, up to 1 h), so it stays unknown. vLLM and
    other engines evict by memory pressure, not time.
    """
    raw = (headers or {}).get("x-prefixwise-cache-ttl")
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    if provider == "anthropic":
        # From the markers themselves: a tool call whose argument happens to be {"ttl": "1h"} asks
        # nothing of the cache.
        top = body.get("cache_control") if isinstance(body.get("cache_control"), dict) else None
        markers = ([top] if top else []) + [m for k in ("tools", "system", "messages") for m in cache_markers(body.get(k))]
        return 3600.0 if any(m.get("ttl") == "1h" for m in markers) else 300.0
    if provider == "openai" and body.get("prompt_cache_retention") == "24h":
        return 86400.0
    return None


def is_responses_body(body: dict) -> bool:
    """OpenAI Responses API bodies carry input / instructions, not messages."""
    return "messages" not in body and ("input" in body or "instructions" in body)


def _extract_responses_blocks(body: dict) -> list[tuple[str, object]]:
    """Responses API: tools, then instructions, then input items, in prefix order.

    A string input is one user message. With previous_response_id the input
    holds only the new items; the proxy stitches them onto the stored prior
    turn (see PrefixwiseProxy.finalize).
    """
    blocks: list[tuple[str, object]] = [("tools", t) for t in body.get("tools") or []]
    if body.get("instructions") is not None:
        blocks.append(("system", body["instructions"]))
    items = body.get("input")
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    items = list(items or [])
    # As on chat: the system and developer messages that open the conversation are the system prompt
    # (LiteLLM sends a system prompt so, with no instructions). Not on a turn continuing a stored
    # response, whose input starts mid-conversation.
    if not body.get("previous_response_id"):
        while items and isinstance(items[0], dict) and items[0].get("role") in _SYSTEM_ROLES \
                and items[0].get("type", "message") == "message":
            blocks.append(("system", items.pop(0).get("content")))
    for item in items:
        role = "tool_results" if isinstance(item, dict) and _is_tool_result(item, "openai") else "messages"
        blocks.append((role, item))
    return blocks


_MISSING = object()  # a field the client did not send
# The keys Prefixwise puts inside the fields it adds: an upstream may name either in its error.
_INNER_KEYS = {"prompt_cache_options": ("comparison_response_id",), "diagnostics": ("previous_message_id",),
               "stream_options": ("include_usage",), "vllm_xargs": ("kv_cache_report_mode",)}

def _storable(value: str) -> str:
    """An id or model name as every store can hold it: a lone surrogate (half of an emoji, from a
    client that cut a string) cannot be written to SQLite or sent to a collector, and one such id
    would cost the row, or a whole batch of rows. It is replaced; the request itself is untouched."""
    try:
        value.encode("utf-8")
        return value
    except UnicodeEncodeError:
        return value.encode("utf-8", "replace").decode("utf-8")


# OpenHands SDK 1.66.0 and later, with OH_LLM_GATEWAY_ATTRIBUTION naming the gateway's base URL: the root
# conversation's id, which its subagents share (openhands/sdk/llm/call_context.py).
OPENHANDS_ROOT = "x-openhands-root-session-id"


# What an agent puts in a request when it compacts its conversation: a summary that every later request carries
# too, so only the first request that carries a given one is the compaction (PrefixwiseProxy._compacted, #235).
# Claude Code: a user message that begins with this. Read on 2026-12-15 in its published npm builds 1.0.0, 2.0.0 and
# 2.1.0 (cli.js) and 2.1.347 (the binary in @anthropic-ai/claude-code-linux-x64), and on 2026-12-17 in the installed
# 2.1.332 to 2.1.341 binaries.
CLAUDE_CODE_SUMMARY = "This session is being continued from a previous conversation that ran out of context."
# Codex CLI: a user message that begins with this prefix and a line break (codex-rs/prompts/templates/compact/
# summary_prefix.md, core/src/compact.rs is_summary_message), or, compacted by OpenAI's server, an input item of type
# `compaction` (also `compaction_summary`) holding the summary encrypted (protocol/src/models.rs ResponseItem). Read
# on 2026-12-17 at Codex's release tag rust-v0.178.0, the latest; first read on main on 2026-12-15.
CODEX_SUMMARY = ("Another language model started to solve this problem and produced a summary of its thinking "
                 "process. You also have access to the state of the tools that were used by that language model. "
                 "Use this to build on the work that has already been done and avoid duplicating work. Here is the "
                 "summary produced by the other language model, use the information in this summary to assist with "
                 "your own analysis:\n")
_COMPACTION_ITEMS = ("compaction", "compaction_summary")


def _message_text(message: dict) -> str:
    """A message's text: its string content, or its text blocks (text, input_text) in order."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    parts = [b.get("text") for b in content or [] if isinstance(b, dict)
             and b.get("type") in ("text", "input_text") and isinstance(b.get("text"), str)] \
        if isinstance(content, list) else []
    return "\n".join(parts)


def compaction_summaries(body: dict) -> list[str]:
    """Digests of the compaction summaries a request carries (Claude Code's, Codex's: see CLAUDE_CODE_SUMMARY), in
    any API's shape: a user message in `messages` (Anthropic, Chat Completions) or `input` (Responses), or a
    Responses `compaction` item. Only digests: nothing of the summary is kept."""
    found = []
    for key in ("messages", "input"):
        items = body.get(key)
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            if item.get("type") in _COMPACTION_ITEMS and isinstance(item.get("encrypted_content"), str):
                found.append(item["encrypted_content"])
            elif item.get("role") == "user":
                text = _message_text(item).lstrip()
                if text.startswith(CLAUDE_CODE_SUMMARY) or text.startswith(CODEX_SUMMARY):
                    found.append(text)
    return [hashlib.sha256(t.encode("utf-8", "surrogatepass")).hexdigest() for t in found]


def _short_id(value) -> str | None:
    """A client's own id field, when it is a usable string (not too long to key a session)."""
    return _storable(value) if isinstance(value, str) and value and len(value) <= MAX_ID_CHARS else None


def _claude_code_session(user_id) -> str | None:
    """The conversation id Claude Code packs into Anthropic's metadata.user_id. Claude Code (2.1.x, read
    from its published build) sends user_id as a JSON string: {"device_id", "account_uuid",
    "session_id", "parent_session_id"?, ...}. Only session_id names the conversation; the device and
    account ids are never used, so they never reach the ledger. Anything else (a plain end-user id) is
    None."""
    if not isinstance(user_id, str) or not user_id.startswith("{"):
        return None
    try:
        data = json.loads(user_id)
    except ValueError:
        return None
    sid = data.get("session_id") if isinstance(data, dict) else None
    return _short_id(sid) if isinstance(sid, str) else None


# Body fields Prefixwise reads but upstream APIs do not accept. Stripped
# before forwarding (OpenAI rejects unknown fields with a 400), except a client's own
# session_id to OpenRouter, which routes by it (_takes_session_id). vLLM, and
# SGLang with --kv-events, get Prefixwise's session id: they stamp it on KV events.
PREFIXWISE_FIELDS = ("session_id", "agent_id", "task_id", "prefixwise_compaction_event",
                     "prefixwise_upstream_session_id")

# Client headers passed through to the upstream when present.
PASSTHROUGH_HEADERS = ("authorization", "x-api-key", "anthropic-version", "anthropic-beta",
                       "openai-organization", "openai-project", "openai-beta",
                       # Codex: session and thread identity, sticky routing (x-codex-turn-state),
                       # subagent and client ids. Dropping them could cost cache hits.
                       "session-id", "thread-id", "originator", "version", "x-openai-subagent",
                       "x-client-request-id", "chatgpt-account-id",
                       # W3C trace context: the upstream (a traced vLLM or gateway) joins the trace.
                       "traceparent", "tracestate",
                       # The client's own session key: routers with session affinity (sgl-router,
                       # llm-d, AIBrix) route on it. Prefixwise never sends one of its own.
                       "x-session-id",
                       # Routing keys. sgl-router's sticky policy reads x-sgl-routing-key; vLLM and
                       # SGLang pin a data-parallel rank by x-data-parallel-rank. Without them a
                       # session lands anywhere, and its misses would be blamed on routing.
                       "x-sgl-routing-key", "x-data-parallel-rank",
                       # NVIDIA Dynamo's vLLM worker takes the session from it.
                       "x-dynamo-session-id")
# NVIDIA Dynamo's frontend names a request's session from these headers, first match wins
# (ai-dynamo/dynamo lib/frontend/protocols/src/agents.rs): its own, then Claude Code (a subagent's id
# before the session's), Codex, OpenCode, a generic affinity key. Its vLLM worker hands that session to
# vLLM, which stamps it on the KV events. A body session_id it refuses.
DYNAMO_SESSION_HEADERS = ("x-dynamo-session-id", "x-claude-code-agent-id", "x-claude-code-session-id",
                          "thread-id", "x-session-id", "x-session-affinity")


def dynamo_session(headers: dict) -> str | None:
    """The session Dynamo reads from these (lowercased) request headers, or None. A Claude Code agent id
    counts only beside its session id, as in Dynamo."""
    for name in DYNAMO_SESSION_HEADERS:
        value = (headers.get(name) or "").strip()
        if not (value.isascii() and value.isprintable()):  # Dynamo's to_str() fails on these: it reads the next
            continue
        if value and (name != "x-claude-code-agent-id" or (headers.get("x-claude-code-session-id") or "").strip()):
            return value
    return None


# SGLang Model Gateway's consistent hashing, with no routing key, hashes the authorization, then
# x-forwarded-for, then the cookie. Passed to a self-hosted engine (or its router) only: to a hosted
# API they could carry a login cookie or an internal address meant for Prefixwise's own ingress.
ENGINE_ONLY_HEADERS = ("x-forwarded-for", "cookie")
# Also to a self-hosted engine only: the session and affinity headers NVIDIA Dynamo routes and names a session
# by (DYNAMO_SESSION_HEADERS, Claude Code's x-claude-code-*, its own x-dynamo-*). Dropping them would leave
# Dynamo with no session (no claim) and change its session-affinity routing.
ENGINE_ONLY_PREFIXES = ("x-claude-code-", "x-dynamo-")
# Cookie names reserved for Prefixwise's own credentials, never forwarded: pw_*, and the same behind the browser's
# __Host- and __Secure- prefixes (__Host-pw_session).
RESERVED_COOKIE = re.compile(r"(?:__host-|__secure-)?pw_", re.IGNORECASE)
# Never passed, even when named in PREFIXWISE_PASS_HEADERS: Prefixwise's own headers, and headers
# urllib sets for the body Prefixwise sends.
NEVER_PASSED = ("host", "content-length", "transfer-encoding", "connection", "keep-alive", "upgrade",
                "proxy-authorization", "te", "trailer", "accept-encoding", "expect")
# x-smg-routing-key and x-smg-target-worker: SGLang Model Gateway's routing (the worker schedules
# by the routing key too).
PASSTHROUGH_PREFIXES = ("x-codex-", "x-smg-")
ANTHROPIC_VERSION = "2023-06-01"
UPSTREAM_TIMEOUT = 600  # seconds; long generations stream for minutes
# A client socket that sends nothing (or stops reading) for this long is
# dropped, so idle or half-sent connections cannot pin threads forever.
CLIENT_TIMEOUT = float(os.environ.get("PREFIXWISE_CLIENT_TIMEOUT", "120"))

# Upstream response headers relayed to the client: SDK retry hints, the
# provider's request id (support tickets), and rate-limit state.
RELAY_HEADERS = ("retry-after", "retry-after-ms", "x-should-retry", "x-request-id", "request-id",
                 "x-models-etag", "x-gemini-service-tier")
GEMINI_TIER_HEADER = "x-gemini-service-tier"  # the tier Google served a Gemini call on (STANDARD, flex, priority)
RELAY_PREFIXES = ("x-ratelimit-", "anthropic-ratelimit-", "x-codex-")


def relay_error_headers(exc) -> dict[str, str]:
    """The headers relayed with an upstream error. A refused redirect is answered with a 502 that retrying
    cannot fix, so the redirect's own retry headers are dropped and the client is told not to retry."""
    if nofollow.redirect_note(exc):
        return {"x-should-retry": "false"}
    return relay_headers(exc.headers)


def gemini_tier(usage: dict, headers) -> dict:
    """A Gemini call's usage, with the tier Google served it on when its response header names flex or priority
    and its usageMetadata names none: the price table holds standard rates only, so such a call is left unpriced
    (pricing.gemini_unpriced), as the LiteLLM callback leaves it (#228). The usage's own serviceTier wins; STANDARD
    (or default) is no tier to note."""
    return with_gemini_tier(usage, next((v for k, v in (headers or {}).items()
                                         if str(k).lower() == GEMINI_TIER_HEADER), None))


def with_gemini_tier(usage, tier) -> dict:
    """The one rule for a Gemini call's tier, here and in the LiteLLM callback (which has LiteLLM's reading of the
    same header): flex or priority, any case, is noted as the usage's serviceTier when the usage names none, so the
    call is left unpriced (pricing.gemini_unpriced). STANDARD or default, a non-string, or a usage with its own
    serviceTier: the usage as it is."""
    tier = tier.strip().lower() if isinstance(tier, str) else ""
    if not tier or tier in ("standard", "default") or not isinstance(usage, dict) \
            or gemini_field(usage, "serviceTier") is not None:
        return usage
    return {**usage, "serviceTier": tier}


def relay_headers(headers) -> dict[str, str]:
    if not headers:
        return {}
    return {k: v for k, v in headers.items()
            if k.lower() in RELAY_HEADERS or k.lower().startswith(RELAY_PREFIXES)}
# Sessions remembered for classification; least recently used are dropped,
# so a long-running proxy does not grow without bound. A dropped session's
# next turn classifies as FIRST_WRITE (honest: no prior turn is known).
def has_cache_breakpoint(body: dict) -> bool:
    """Anthropic: cache_control anywhere (top level, tools, system, messages)."""
    if body.get("cache_control"):
        return True
    # A marker, not the word: text that mentions cache_control, or a schema property of that name,
    # is not one.
    return any(cache_markers(body.get(k)) for k in ("tools", "system", "messages"))


def _mock_tool_call(body: dict, provider: str, api: str) -> tuple[str, dict] | None:
    """prefixwise check: a call to a function tool when the latest message is a user turn that
    carries no tool result, so an agent's tool loop runs a second turn (the result, then the
    answer) and the second turn is what the gate judges. `tool_choice` is honoured: none calls
    nothing, a forced tool is the one called, else the first function tool. Arguments are
    placeholders, by type, for the schema's required properties. None: no tools, the turn already
    answers a tool call, or tool_choice forbids it."""
    tools = body.get("tools")
    msgs = body.get("input") if api == "responses" else body.get("messages")
    if isinstance(msgs, str):
        msgs = [{"role": "user", "content": msgs}]
    if not isinstance(tools, list) or not tools or not isinstance(msgs, list) or not msgs:
        return None
    last = msgs[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        return None  # a tool result (OpenAI: role tool / function_call_output), or an assistant turn
    if provider == "anthropic" and isinstance(last.get("content"), list) and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in last["content"]):
        return None
    choice = body.get("tool_choice")
    forced = None
    if choice == "none" or (isinstance(choice, dict) and choice.get("type") == "none"):
        return None
    if isinstance(choice, dict):
        forced = (choice.get("name") or (choice.get("function") or {}).get("name")
                  if choice.get("type") in ("tool", "function") else None)
    candidates = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if provider == "anthropic":  # built-in server tools (web_search_2025...) have no schema: skipped
            if t.get("type") not in (None, "custom"):
                continue
            name, schema = t.get("name"), t.get("input_schema")
        elif api == "responses":
            if t.get("type") != "function":
                continue
            name, schema = t.get("name"), t.get("parameters")
        else:
            fn = t.get("function") if t.get("type") == "function" else None
            if not isinstance(fn, dict):
                continue
            name, schema = fn.get("name"), fn.get("parameters")
        if isinstance(name, str) and name:
            candidates.append((name, schema))
    for name, schema in candidates:
        if forced is None or name == forced:
            return name, _placeholder_args(schema)
    return None


def _placeholder_args(schema) -> dict:
    """Values of the right JSON type for a schema's required properties."""
    if not isinstance(schema, dict):
        return {}
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    out = {}
    for key in schema.get("required") if isinstance(schema.get("required"), list) else []:
        p = props.get(key) if isinstance(props.get(key), dict) else {}
        typ = p.get("type")
        if isinstance(typ, list):
            typ = next((t for t in typ if t != "null"), None)
        if isinstance(p.get("enum"), list) and p["enum"]:
            out[key] = p["enum"][0]
        elif typ == "integer":
            out[key] = 1
        elif typ == "number":
            out[key] = 1.0
        elif typ == "boolean":
            out[key] = False
        elif typ == "array":
            out[key] = []
        elif typ == "object":
            out[key] = _placeholder_args(p)
        else:
            out[key] = "prefixwise"
    return out


def _diagnostic_objects(payload: dict):
    usage = payload.get("usage") or {}
    for diag in (payload.get("prompt_cache_diagnostics"), payload.get("diagnostics"),
                 usage.get("prompt_cache_diagnostics")):
        if isinstance(diag, dict):
            yield diag


def native_reason_from(payload: dict) -> str | None:
    """The provider's own cache-miss reason, or None (a hit has none).

    Anthropic (observed live 2026-11-06): {"diagnostics": {"cache_miss_reason":
    {"type": "tools_changed", "cache_missed_input_tokens": N}}}, and
    "diagnostics": null on a hit. OpenAI (documented): {"prompt_cache_diagnostics":
    {"type": "cache_miss", "reason": "..."}}. Both shapes are read.
    """
    for diag in _diagnostic_objects(payload):
        miss = diag.get("cache_miss_reason")
        if isinstance(miss, dict) and miss.get("type"):
            return str(miss["type"])
        if isinstance(miss, str) and miss:
            return miss
        if diag.get("reason"):
            return str(diag["reason"])
    return None


def native_type_from(payload: dict) -> str | None:
    """The provider's verdict type (OpenAI: cache_hit, cache_miss,
    comparison_response_not_found, unavailable). Anthropic reports no type;
    a cache_miss_reason means cache_miss. Distinct from the reason: a hit
    has a type but no reason, and "unavailable" means no verdict at all."""
    for diag in _diagnostic_objects(payload):
        if diag.get("cache_miss_reason"):
            return "cache_miss"
        if diag.get("type"):
            return str(diag["type"])
    return None


# A response's token counts, as the answering attempt's fallback_message entry carries them.
_USAGE_COUNTS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
                 "cache_creation")


def _error(status: int, message: str, code: str | None = None) -> dict:
    """An error body; `code` is a stable name for the error (the auth errors carry one: docs/API.md)."""
    error = {"type": "prefixwise_proxy_error", "message": message, "status": status}
    if code is not None:
        error["code"] = code
    return {"error": error}


def stream_failure(acc: "StreamAccumulator") -> str | None:
    """Why a stream that has ended is not a whole answer, or None when it is: the upstream's error event (its type),
    `upstream_dropped` when it stopped before the model finished, `not_recorded` when an event was of a shape not
    understood (relayed whole, but not classified). The one rule of every edge that reads a stream: the proxy, the vLLM
    middleware (prefixwise.asgi) and prefixwise.wrap's stream tap (#184)."""
    if acc.error:
        return acc.error
    if not acc.complete:
        return "upstream_dropped"
    return "not_recorded" if acc.unreadable else None


class StreamAccumulator:
    """Reads an SSE stream line by line as it is relayed, and rebuilds the
    parts of a non-streaming payload the classifier needs: id, model, usage,
    and any diagnostics. Never alters a line it forwards.

    OpenAI / vLLM: usage arrives only when stream_options.include_usage is
    set, in a final chunk with empty choices. If the proxy injected that
    option, the usage-only chunk is consumed here and not forwarded, so
    the client sees exactly the stream it asked for.

    Anthropic: message_start carries id, input and cache usage;
    message_delta carries output_tokens (and may repeat input fields), and, after a server-side
    fallback, the `fallback_message` entry of `usage.iterations`. With keep_content (a message
    thread's response, whose reply is part of the thread's conversation) the content blocks are
    rebuilt too, as the non-streamed response would carry them.

    Gemini (streamGenerateContent): each event is a GenerateContentResponse chunk; see _feed_gemini.
    """

    def __init__(self, provider: str, suppress_usage_chunk: bool = False, api: str = "chat",
                 keep_content: bool = False):
        self.provider = provider
        self.api = api
        self.suppress_usage_chunk = suppress_usage_chunk
        self.keep_content = keep_content and provider == "anthropic"
        self._blocks: dict = {}  # index -> content block being rebuilt (keep_content)
        self._partial: dict = {}  # index -> a tool call's input JSON so far
        self.payload: dict = {} if provider == "gemini" else {"usage": {}}
        self._raw: list[bytes] = []  # Gemini: the lines of a raw JSON object so far (_feed_raw_json)
        self.saw_usage = False
        self.done = False  # the stream's terminal event was seen: the client has the whole answer
        # The model finished its answer (a finish_reason, a stop_reason): the stream is whole even if
        # the server then closes without its terminal event, as some compatible servers do.
        self.finished = False
        self.error: str | None = None  # the upstream ended the answer with an error event: its type
        self.unreadable = False  # an event of a shape not understood: relayed, but the turn is not classified

    @property
    def complete(self) -> bool:
        """The client received the whole answer. False at the end of a stream means it was cut off."""
        return self.done or self.finished

    def feed(self, line: bytes) -> bool:
        """Consume one raw line. Returns False if it must not be forwarded."""
        if not line.startswith(b"data:"):
            if self.provider == "gemini":
                self._feed_raw_json(line)
            return True
        data = line[5:].strip()
        if data == b"[DONE]":
            self.done = True
            return True
        if not data:
            return True
        try:
            event = json.loads(data)
        except ValueError:
            return True
        try:
            return self.feed_event(event)
        except Exception:  # noqa: BLE001 - an event of an unexpected shape is still the client's to receive
            self.unreadable = True
            return True

    def feed_event(self, event) -> bool:
        """Consume one decoded event (a dict). Returns False if it must not be forwarded."""
        if not isinstance(event, dict):
            return True
        if self.provider == "anthropic":
            self._feed_anthropic(event)
            return True
        if self.provider == "gemini":
            self._feed_gemini(event)
            return True
        if self.api == "responses":
            self._feed_responses(event)
            return True
        if event.get("id") and "id" not in self.payload:
            self.payload["id"] = event["id"]
        if event.get("model") and "model" not in self.payload:
            self.payload["model"] = event["model"]
        for key in ("prompt_cache_diagnostics", "diagnostics"):
            if isinstance(event.get(key), dict):
                self.payload[key] = event[key]
        choices = event.get("choices") if isinstance(event.get("choices"), list) else []
        reasons = [c.get("finish_reason") for c in choices if isinstance(c, dict) and c.get("finish_reason")]
        err = event.get("error") if isinstance(event.get("error"), dict) else {}
        if err or "error" in reasons:
            # An error event mid-stream (OpenRouter sends finish_reason "error" with it): the answer
            # ended, and not well. (An empty `error` object on a normal chunk is not one.)
            self.error = str(err.get("type") or err.get("code") or "upstream_error")[:80]
        elif reasons:
            self.finished = True
        if isinstance(event.get("usage"), dict):
            self.payload["usage"] = event["usage"]
            self.saw_usage = True
            if not choices:  # the usage-only chunk comes after the last content chunk (a server that
                self.finished = True  # reports usage on every chunk says nothing about the end by it)
            if self.suppress_usage_chunk and not choices:
                return False
        return True

    def _feed_raw_json(self, line: bytes) -> None:
        """Gemini: an error inside an SSE stream can come as raw JSON, line by line, with no `data:` (the
        google-genai SDK reads it so: "When API returns an error message, it comes line by line"). Its lines
        are gathered until they parse as one object, which is read as an event (and relayed as received)."""
        text = line.strip()
        if not text or text.startswith((b"event:", b"id:", b"retry:", b":")) or len(self._raw) > 65536:
            return
        if not self._raw and not text.startswith(b"{"):
            return
        self._raw.append(text)
        try:
            event = json.loads(b"".join(self._raw))
        except ValueError:
            return
        self._raw = []
        try:
            self.feed_event(event)
        except Exception:  # noqa: BLE001 - as feed(): relayed, and the turn not classified
            self.unreadable = True

    def _feed_gemini(self, event: dict) -> None:
        """Gemini: the usage is that of the last chunk that carries `usageMetadata` (each carries the
        counts so far, and the last the whole turn's; on Vertex AI the earlier chunks may carry none);
        the model that answered (`modelVersion`) and the response id are on every chunk. A candidate's
        `finishReason`, or a prompt blocked outright (`promptFeedback.blockReason`, with no candidates),
        ends the answer: Gemini sends no terminal event. An `error` object is an error event (Google's
        REST error shape: code, message, status)."""
        err = event.get("error")
        if isinstance(err, dict):  # (labelled as a Google error that is not streamed: its status, else its code)
            google = err.get("status")
            self.error = str(google if isinstance(google, str) and google else
                             f"http_{err['code']}" if err.get("code") else "upstream_error")[:80]
            return
        usage = gemini_field(event, "usageMetadata")
        if isinstance(usage, dict):
            self.payload["usageMetadata"] = usage
            self.saw_usage = True
        for name in ("modelVersion", "responseId"):
            value = gemini_field(event, name)
            if value:
                self.payload[name] = value
        candidates = gemini_field(event, "candidates")
        ended = [c for c in candidates if isinstance(c, dict) and gemini_field(c, "finishReason")] \
            if isinstance(candidates, list) else []
        if ended:
            self.finished = True
            # each candidate's finishReason (by its index), as a response that is not streamed carries it
            done = {gemini_field(c, "index") or 0: gemini_field(c, "finishReason")
                    for c in self.payload.get("candidates", []) + ended}
            self.payload["candidates"] = [{"index": i, "finishReason": r} for i, r in sorted(done.items())]
        feedback = gemini_field(event, "promptFeedback")
        if isinstance(feedback, dict) and gemini_field(feedback, "blockReason"):
            self.finished = True

    def _feed_responses(self, event: dict) -> None:
        """Responses API: every response.* lifecycle event carries the response
        object; response.completed (or .incomplete) carries usage and any
        prompt_cache_diagnostics. No stream_options needed."""
        if event.get("type") in ("response.completed", "response.incomplete", "response.failed"):
            self.done = True
        if event.get("type") in ("response.failed", "error"):
            failed = event.get("response") if isinstance(event.get("response"), dict) else event
            err = failed.get("error") if isinstance(failed.get("error"), dict) else failed  # (or flat on the event)
            self.error = str(err.get("type") if err.get("type") not in (None, "error", "response.failed")
                             else err.get("code") or "upstream_error")[:80]
        resp = event.get("response")
        if not isinstance(resp, dict):
            return
        if resp.get("id"):
            self.payload["id"] = resp["id"]
        if resp.get("model"):
            self.payload["model"] = resp["model"]
        if isinstance(resp.get("prompt_cache_diagnostics"), dict):
            self.payload["prompt_cache_diagnostics"] = resp["prompt_cache_diagnostics"]
        if isinstance(resp.get("usage"), dict):
            self.payload["usage"] = resp["usage"]
            self.saw_usage = True

    def _feed_content(self, kind: str, event: dict) -> None:
        """Rebuild the response's content blocks from their events (keep_content)."""
        index = event.get("index")
        if kind == "content_block_start" and isinstance(event.get("content_block"), dict):
            block = dict(event["content_block"])
            self._blocks[index] = block
            if block.get("type") in ("tool_use", "server_tool_use", "mcp_tool_use"):
                self._partial[index] = ""
            # (the list holds the blocks themselves: the deltas below fill them in place)
            self.payload["content"] = [self._blocks[i] for i in sorted(self._blocks, key=lambda i: (i is None, i or 0))]
        elif kind == "content_block_delta" and isinstance(event.get("delta"), dict):
            block, delta = self._blocks.get(index), event["delta"]
            if block is None:
                return
            dtype = delta.get("type")
            if dtype == "text_delta":
                block["text"] = block.get("text", "") + str(delta.get("text", ""))
            elif dtype == "input_json_delta":
                self._partial[index] = self._partial.get(index, "") + str(delta.get("partial_json", ""))
            elif dtype == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + str(delta.get("thinking", ""))
            elif dtype == "signature_delta":
                block["signature"] = block.get("signature", "") + str(delta.get("signature", ""))
            elif dtype == "citations_delta" and delta.get("citation") is not None:
                block["citations"] = list(block.get("citations") or []) + [delta["citation"]]
        elif kind == "content_block_stop" and index in self._partial:
            text = self._partial.pop(index)
            try:
                self._blocks[index]["input"] = json.loads(text) if text else {}
            except ValueError:
                pass  # (a tool call's input cut short: kept as it started)

    def _feed_anthropic(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "message_stop":
            self.done = True
        if self.keep_content and kind in ("content_block_start", "content_block_delta", "content_block_stop"):
            self._feed_content(kind, event)
            return
        if kind == "error":  # Anthropic's mid-stream error event (overloaded_error, ...)
            err = event.get("error") if isinstance(event.get("error"), dict) else {}
            self.error = str(err.get("type") or "upstream_error")[:80]
        if kind == "message_start":
            msg = event.get("message") if isinstance(event.get("message"), dict) else {}
            if msg.get("id"):
                self.payload["id"] = msg["id"]
            if msg.get("model"):
                self.payload["model"] = msg["model"]
            for key in ("prompt_cache_diagnostics", "diagnostics"):
                if isinstance(msg.get(key), dict):
                    self.payload[key] = msg[key]
            if isinstance(msg.get("usage"), dict):
                self.payload["usage"].update(msg["usage"])
                self.saw_usage = True
        elif kind == "message_delta":
            if isinstance(event.get("delta"), dict) and event["delta"].get("stop_reason"):
                self.finished = True
            if isinstance(event.get("usage"), dict):
                # message_delta usage is cumulative; only non-null values overwrite.
                self.payload["usage"].update({k: v for k, v in event["usage"].items() if v is not None})
                self.saw_usage = True


def _sources_of(events) -> list:
    """The per-cache event readers: a fleet's sources, or the one reader."""
    sources = getattr(events, "sources", None)
    return list(sources) if sources is not None else [events]  # a dynamic fleet may hold none


def _endpoint_label(endpoint: str) -> str:
    """tcp://10.0.0.5:5557 -> 10.0.0.5:5557: how a cache is named in verdicts."""
    return endpoint.split("://", 1)[-1]


def _dns_name(endpoint: str) -> tuple[str, int]:
    """dns+tcp://vllm.ns.svc:5557 -> ("vllm.ns.svc", 5557)."""
    scheme, _, rest = endpoint.partition("://")
    host, _, port = rest.rpartition(":")
    host = host.strip("[]")
    if scheme != "dns+tcp" or not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"--kv-events {endpoint}: expected dns+tcp://NAME:PORT")
    return host, int(port)


def _reachable(endpoint: str, host: str) -> str:
    """An endpoint an engine bound on all interfaces (tcp://*:5557), as reached from here."""
    scheme, _, rest = endpoint.partition("://")
    if scheme == "tcp":
        h, _, port = rest.rpartition(":")
        if h in ("*", "0.0.0.0", "::", "[::]", ""):
            return f"tcp://[{host}]:{port}" if ":" in host else f"tcp://{host}:{port}"
    return endpoint


def _spans(setting):
    """OpenTelemetry export (prefixwise.otel), or None when off or unavailable."""
    from .otel import mode_from

    try:
        mode = mode_from(setting)
    except ValueError as exc:  # telemetry settings never stop the proxy or an app from working
        print(f"prefixwise: {exc}; OpenTelemetry export is off", file=sys.stderr)
        return None
    if mode is None:
        return None
    try:
        from .otel import Spans
        return Spans(mode)
    except ImportError:
        print("prefixwise: PREFIXWISE_OTEL is set but OpenTelemetry is not installed; "
              "pip install 'prefixwise[otel]'", file=sys.stderr)
        return None


def _no_userinfo(url: str) -> str:
    """The URL as it may be printed: a user name and password before the host are replaced by '...'."""
    return re.sub(r"^((?:[A-Za-z][A-Za-z0-9+.-]*:)?(?://)?)[^/?#]*@", r"\1...@", url)


def checked_upstream(url: str, name: str = "the upstream") -> str:
    """The upstream base URL, trimmed; ValueError (one line, naming where it came from) when requests
    could never be sent to it: not http(s), no host, a port that is not a number, or credentials in
    the URL (they belong in a header: PREFIXWISE_API_KEY, or the client's own). The message never
    repeats a password."""
    url = (url or "").strip()
    try:
        parts = urllib.parse.urlsplit(url)
        ok = parts.scheme in ("http", "https") and bool(parts.hostname)
        parts.port  # raises on a port that is not a number
    except ValueError:
        ok = False
    if not ok:
        raise ValueError(f"{name} must be an http:// or https:// URL, got {_no_userinfo(url)!r}")
    if parts.username or parts.password:
        raise ValueError(f"{name} must not carry a user name or password in the URL ({_no_userinfo(url)}): "
                         "send credentials in a header")
    return url.rstrip("/")


# The headers that name a request's owner (GLOSSARY.md: Owner): never forwarded upstream (no x-prefixwise- header is).
OWNER_HEADERS = {"team": "x-prefixwise-team", "org": "x-prefixwise-org", "project": "x-prefixwise-project"}
# With the request's own tag (GLOSSARY.md: Tag), which says what the request is part of, not whose it is: every header
# whose value is a plain label on the row.
LABEL_HEADERS = {**OWNER_HEADERS, "tag": "x-prefixwise-tag"}


def _first_bytes_timed(lines, ctx: dict, sent: float):
    """`lines`, as they come; ctx["ttft_ms"] set when the first line that is not blank arrives: the time to the first
    bytes of a streamed answer, from `sent` (a perf_counter time)."""
    for line in lines:
        if "ttft_ms" not in ctx and line.strip():
            ctx["ttft_ms"] = (time.perf_counter() - sent) * 1000
        yield line


def labels_of(headers: dict) -> dict:
    """team, org, project and tag from a request's (lower-cased) headers: each a plain label (records.owner_label),
    or None: a value that is not one is dropped, and the request is recorded all the same."""
    return {name: owner_label(headers.get(header)) for name, header in LABEL_HEADERS.items()}


class PrefixwiseProxy:
    # The edge this proxy records its rows as (records.valid_edge): set by whoever builds the proxy for another edge
    # (prefixwise.wrap's Recorder, the vLLM middleware, a log import).
    edge = f"prefixwise-proxy/{__version__}"

    def __init__(self, ledger_path: str = ":memory:", hmac_key: bytes | None = None,
                 upstream_url: str | None = None, api_key: str | None = None,
                 mock: bool | None = None, fixes: str | list[str] | tuple[str, ...] | None = None,
                 prices: str | None = None, engine: str | None = None, kv_events: str | None = None,
                 upstreams: dict[str, str] | None = None, full_attention: bool | None = None,
                 otel: bool | str | None = None, collector_url: str | None = None,
                 collector_token: str | None = None, azure_deployments: str | None = None,
                 collector: Collector | None = None, registry: str | None = None):
        self.registry = registry
        # The control plane (prefixwise.collector): classification, pricing, the ledger and all
        # conversation state. In this process the edge below calls it directly; with a collector
        # elsewhere (PREFIXWISE_COLLECTOR), records are sent to it and this process keeps no ledger.
        # The clock the pipeline reads wall time from: when a request was sent, when its response ended. A replay
        # (prefixwise.gateway_import.Replay: `import gateway`, the copy intake) sets its own, so a call is judged
        # at its own times, not when it is processed. Rows are then stamped with the response's own end time.
        self.clock = time
        url = collector_url if collector_url is not None else os.environ.get("PREFIXWISE_COLLECTOR")
        if collector is not None:  # another edge's collector, in this process (the copy intake, on collect's)
            self.collector = collector
        elif url:
            from .transport import RemoteCollector, Sender
            token = collector_token if collector_token is not None else os.environ.get("PREFIXWISE_COLLECTOR_TOKEN")
            if url.startswith(("redis://", "rediss://", "unix://")):  # the record log (prefixwise.log)
                from .log import RedisBackend
                backend = RedisBackend(url)
            else:
                backend = url  # an HTTP collector: the Sender builds the backend
            self.collector = RemoteCollector(Sender(backend, token or None), PriceTable.load(prices))
        else:
            self.collector = Collector(Ledger(ledger_path, writer=True), PriceTable.load(prices))
        self.collect_only = False  # `prefixwise collect`: a collector with no upstream (serves /api/v1/ingest)
        self.log_consumer = None  # `prefixwise collect --log`: reads the record log into this collector
        self.intake = None  # `prefixwise collect`: the copy intake (prefixwise.intake), POST /api/v1/copies
        self.uploads = _Uploads(MAX_UPLOADS_PER_KEY)  # request bodies being received, per key
        self.spans = _spans(otel if otel is not None else os.environ.get("PREFIXWISE_OTEL"))
        # Self-hosted engine behind the proxy (vllm, sglang), and its KV-event
        # stream for the engine join (prefixwise.engines).
        # None: from the environment; "" pins it off (prefixwise.sdk.Recorder).
        self.engine = (engine if engine is not None else os.environ.get("PREFIXWISE_ENGINE")) or None
        # Providers the engine serves (None: all). `prefixwise run` sets it when only one of the agent's
        # base URLs is the engine, so hosted traffic through the same proxy is not judged as an engine's.
        self.engine_providers: set[str] | None = None
        if self.engine not in (None, "vllm", "sglang", "dynamo"):
            raise ValueError(f"unknown engine {self.engine!r}: expected vllm, sglang or dynamo")
        kv_events = (kv_events if kv_events is not None else os.environ.get("PREFIXWISE_KV_EVENTS")) or None
        if kv_events and self.engine not in ("vllm", "sglang", "dynamo"):
            raise ValueError("--kv-events needs --engine vllm, sglang or dynamo")
        if kv_events == "auto" and self.engine == "dynamo":
            raise ValueError("--kv-events auto is not supported with --engine dynamo: list each vLLM worker's "
                             "--kv-events-config endpoint, or dns+tcp://NAME:PORT for a headless Service")
        # Dynamo: send x-dynamo-session-id when the client sent no session header Dynamo reads. Off by default:
        # with Dynamo's session affinity on (--router-session-affinity-ttl-secs) it pins the session to a worker.
        self.dynamo_session_header = os.environ.get("PREFIXWISE_DYNAMO_SESSION_HEADER", "").lower() in ("1", "true", "yes")
        if full_attention is None:
            full_attention = os.environ.get("PREFIXWISE_FULL_ATTENTION", "").lower() in ("1", "true", "yes")
        self.engine_events = None
        # SGLang (>= 0.5.20) reads a body session_id as the attribution label on its KV
        # events. Sent only once /server_info shows that is all it does (_check_sglang).
        self.sglang_join = False
        # /server_info showed --enable-session-radix-cache: a body session_id then decides eviction order.
        self.sglang_session_radix = False
        self._unprotected_warned = False
        # KV caches behind the upstream, as far as known (data-parallel ranks, replicas). Dynamo is a router:
        # its workers' caches are several, so an eviction is never inferred there.
        self.engine_caches = 2 if self.engine == "dynamo" else 1
        self._kv_auto = kv_events == "auto"
        endpoints = [e.strip() for e in kv_events.split(",") if e.strip()] if kv_events and not self._kv_auto else []
        dns = [_dns_name(e) for e in endpoints if e.startswith("dns+")]
        if dns and self.engine not in ("vllm", "dynamo"):
            raise ValueError("--kv-events dns+tcp:// is for vLLM replicas behind a router")
        if len(endpoints) > 1 and self.engine == "sglang":
            raise ValueError("several SGLang --kv-events endpoints: for one server's data-parallel ranks use "
                             "--kv-events auto; SGLang replicas behind a router are not supported yet")
        self._full_attention = full_attention
        if dns:
            self._start_dns([e for e in endpoints if not e.startswith("dns+")], dns)
        elif endpoints:
            self._start_events([(_endpoint_label(e), e) for e in endpoints], full_attention)
        # Opt-in request rewrites (see fixes.py). Off unless named here or
        # in PREFIXWISE_FIXES; turning them off restores pass-through.
        self.fixes = parse_fixes(fixes if fixes is not None else os.environ.get("PREFIXWISE_FIXES"))
        # Who may call this proxy's server (prefixwise.auth): serve() builds it from --auth-plugin, --keys-file and
        # PREFIXWISE_AUTH_TOKEN. With no authenticator, every caller is `open` (or `unix` on a Unix socket).
        self.auth = auth.Chain()
        if hmac_key is None:
            # Every edge builds this class (serve, run, the vLLM middleware, wrap, the LiteLLM callback),
            # so the key is read here: read only in `serve`, it did nothing on the others. Pass b"" for
            # no key whatever the environment says.
            env_key = os.environ.get("PREFIXWISE_HMAC_KEY")
            hmac_key = env_key.encode("utf-8", "surrogatepass") if env_key else None
        self.fingerprinter = Fingerprinter(hmac_key=hmac_key or None)
        self.upstream_url = (upstream_url or os.environ.get("PREFIXWISE_UPSTREAM_URL") or "").strip().rstrip("/")
        # Per-provider upstreams ({"anthropic": url, "openai": url}) override upstream_url, so
        # one proxy can serve an agent that talks to both (prefixwise run).
        self.upstreams = {k: v.strip().rstrip("/") for k, v in (upstreams or {}).items() if v and v.strip()}
        # Providers whose upstream base already ends in its API version, like an
        # OPENAI_BASE_URL (https://api.openai.com/v1, or a gateway's .../openai):
        # requests go to <base>/chat/completions, exactly as the SDK would send them.
        self.versioned = set()
        self.api_key = api_key or os.environ.get("PREFIXWISE_API_KEY")
        # More headers to pass through: a router's custom session header (sgl-router
        # --session-id-header, a gateway's own key). PREFIXWISE_PASS_HEADERS, comma-separated.
        self.pass_headers = {h.strip().lower() for h in os.environ.get("PREFIXWISE_PASS_HEADERS", "").split(",")
                             if h.strip() and not h.strip().lower().startswith("x-prefixwise-")
                             and h.strip().lower() not in NEVER_PASSED}
        # Azure deployments' types (Global, or a Data Zone), which set their price and which no request
        # or response carries: PREFIXWISE_AZURE_DEPLOYMENTS (or azure_deployments; "" for none). A
        # malformed value, or a declared model that is not a row of the price table, is refused here, at start.
        self.azure_deployments = parse_azure_deployments(
            azure_deployments if azure_deployments is not None else os.environ.get(AZURE_SETTING),
            prices=self.collector.prices)
        self._azure_warned = WarnOnce()  # Azure deployments warned of, by kind of warning
        self.mock = mock if mock is not None else (
            not (self.upstream_url or self.upstreams) or os.environ.get("PREFIXWISE_MOCK_UPSTREAM") == "1")
        if not self.mock:  # a bad upstream would otherwise fail on every request, with a bare 500
            for key, url in self.upstreams.items():
                checked_upstream(url, f"the {key} upstream")
            # The general upstream is used only for a provider with no upstream of its own.
            if self.upstream_url and not {"anthropic", "openai"} <= set(self.upstreams):
                checked_upstream(self.upstream_url, "the upstream (--upstream or PREFIXWISE_UPSTREAM_URL)")
        self.default_session = "default"  # for requests that carry no session id
        # Whether the default session holds every conversation that named none (a proxy serving
        # traffic: `serve`, the middleware, an SDK recorder) or is one conversation's own name
        # (`prefixwise run` names it after the run; `prefixwise check` after the scenario). In a
        # shared session a new opening message is a new conversation; in a named one it is an edit.
        self.default_session_shared = True
        self._unreadable_kinds: set = set()  # exception types prepare_safely has reported (once each)
        # prefixwise check (prefixwise.check): sees every request's blocks (never stored), makes the
        # mock answer a user turn that offers tools with a tool call so an agent's loop runs a second
        # turn, and holds a conversation's first mock response so per-second timestamps move.
        self.request_observer = None  # callable(provider, session_id, raw_blocks)
        self.check_mode = False  # POST /api/v1/check/scenario may rename default_session
        self.posts_seen = 0  # POSTs outside the API and /tasks, served or refused (prefixwise check reads it)
        self.gets_seen = 0  # GETs for the provider (GET /v1/models), served or not (prefixwise check reads it too)
        self.mock_tool_calls = False
        self._mock_calls: OrderedDict = OrderedDict()  # (session, model) -> was the last mock answer a tool call
        self.mock_first_turn_delay = 0.0
        self.engine_notes: list[str] = []  # what the engine check found; printed by serve()
        if self.engine == "dynamo" and kv_events:
            self.engine_notes.append(
                "Dynamo: KV events are joined on the session Dynamo reads from x-dynamo-session-id (or Claude "
                "Code's, Codex's thread-id, x-session-id, x-session-affinity); a request with none gets no engine "
                "claim" if not self.dynamo_session_header else
                "Dynamo: Prefixwise sends its session as x-dynamo-session-id when the client sent none, which "
                "pins sessions to a worker when Dynamo's session affinity is on")
        if url and collector is None and self.engine in ("vllm", "sglang", "dynamo"):
            # Several edges (pods, sidecars, API-server processes) may share this collector, each seeing
            # only its own engine's KV events: a turn served by another pod finds nothing here, which
            # with one cache would read as an eviction. Judge as several caches: never infer one.
            self.engine_caches = 2
            self.engine_notes.append("a shared collector: turns may be served by other pods' KV caches, so "
                                     "evictions are never inferred (confirmed ones still are). To also catch "
                                     "routing misses, give every pod all replicas' events: --kv-events dns+tcp://")
        # Fields Prefixwise adds to requests that an upstream rejected, by provider: they are
        # not sent again (a gateway or compatible server that rejects unknown fields).
        self.rejected_fields: set[tuple[str, str]] = set()
        self._rejections: dict[tuple[str, str], int] = {}  # a field is dropped for good on its second rejection
        # Sub-reasons (prefixwise.details): request facts per lane and session, requests in
        # flight by tools+system prefix, and when another session last finished one.
        self.prefix_inflight: dict[str, dict[str, float]] = _SessionMap(MAX_SESSIONS)
        self.prefix_done: dict[str, tuple[float, str]] = _SessionMap(MAX_SESSIONS)
        # Completed requests by masked prefix key: (time sent, session, canonical key, dates-only key, ids-only
        # key, wrote inside tools+system). A first request whose masked key is here under another
        # canonical key differs from that session only in volatile values of the system prompt.
        self.prefix_seen: dict[str, tuple] = _SessionMap(MAX_SESSIONS)
        if self._kv_auto and self.engine == "vllm" and not self.mock:
            self._discover_vllm()
        self.no_prefix_cache = False
        if self.engine == "sglang" and not self.mock:
            self._check_sglang_cache()
        if self.engine == "sglang" and (self.engine_events is not None or self._kv_auto) and not self.mock:
            self._check_sglang()
        # Per-session state, shared across the threaded server's handlers.
        # Every read and write holds self._lock: the classifier must compare
        # a turn with the turn recorded just before it, never a torn state.
        self._lock = threading.Lock()  # edge state: requests in flight, recordings pending
        self._upstream = threading.local()  # last upstream response headers, per thread
        self._recording: dict[tuple, threading.Event] = {}  # streams ended for the client, not yet recorded
        # Anthropic message threads (prefixwise.threads): each thread's conversation, by response id, so a
        # continue request, which carries only its new messages, is judged as the conversation it stands for.
        self.threads = ThreadStore()
        # Thread responses whose stream has ended for the client and that are not recorded yet, by response
        # id: a continue request naming one waits for it (and for nothing else).
        self._announced: dict[str, threading.Event] = {}
        # Conversations (session, model, opening message) that used a message thread, and when: their
        # assistant messages get a rendered hash, so a reply the edge rebuilt and the client's copy of
        # it can be compared. Every other conversation is hashed as it always was.
        self._thread_conversations: dict[tuple, float] = _SessionMap(MAX_SESSIONS)
        # Compaction summaries seen, by (session, model, summary digest): the first request that carries one is
        # its conversation's compaction (_compacted, #235). None once a request that carries it was answered; until
        # then the requests in flight that carry it, with when each was sent ({request id: time}).
        self._summaries_seen: dict[tuple, dict[str, float] | None] = _SessionMap(MAX_SESSIONS)

    def _compacted(self, state_session: str, body: dict, request_id: str) -> list[tuple]:
        """The compaction summaries this request carries as a compaction, read from the request itself (#235): any
        means the request is its conversation's compaction. It carries a compaction summary (Claude Code's or
        Codex's, compaction_summaries) that no answered request in this session and model has carried. Every later
        request carries the same summary and is no compaction once one that carries it was answered. Until then a
        request that carries it is the compaction too: a client's retry sent while the first is still in flight (it
        timed out waiting) is the same compaction sent again, not a history edit. If a request fails upstream,
        record_failure lets go of it (_settle_summaries), so the retry after a 529 is the compaction as well. A
        carrier not settled within UPSTREAM_TIMEOUT of its send is taken as answered. A request first seen with a
        summary after this edge started (a restart mid-conversation) is taken for one: it has no earlier turn here
        to be compared with either."""
        digests = compaction_summaries(body)
        if not digests:
            return []
        model = _storable(str(body.get("model", "unknown")))
        now = self.clock.time()
        mine = []
        with self._lock:
            for d in digests:
                key = (state_session, model, d)
                flying = self._summaries_seen.get(key, {})
                if flying is not None and any(now - t > UPSTREAM_TIMEOUT for t in flying.values()):
                    flying = None  # a carrier never settled: no longer in flight, so taken as answered
                if flying is not None:
                    flying[request_id] = now
                    mine.append(key)
                self._summaries_seen[key] = flying
        return mine

    def _settle_summaries(self, ctx: dict, answered: bool) -> None:
        """The request that carried compaction summaries as a compaction (_compacted) is over. Answered, they are
        seen, and every later request that carries them is no compaction. Failed upstream (a 529 on the compaction
        request, then the retry), it no longer carries them: once no other request in flight does, they are
        forgotten, so the retry is judged the compaction, not a history edit (#235). Call with the lock."""
        rid = ctx.get("request_id")
        for key in ctx.get("summaries_first") or ():
            flying = self._summaries_seen.get(key)
            if flying is None:  # answered already (or let go: no longer remembered)
                continue
            if answered:
                self._summaries_seen[key] = None
            else:
                flying.pop(rid, None)
                if not flying:
                    self._summaries_seen.pop(key, None)

    def _row_time(self, ctx: dict) -> dict:
        """The row's time, as the collector's `at`: the response's own end on a replay's clock; nothing (now)
        on wall time, so a remote collector, which takes no `at`, is called as it always was."""
        return {} if self.clock is time else {"at": ctx.get("span_end") or self.clock.time()}

    def close(self, timeout: float = 5.0) -> None:
        """Flush records still on their way to a remote collector; stop the log consumer and the
        KV-event reader."""
        if self.log_consumer is not None:
            self.log_consumer.stop(timeout)
        if self.intake is not None:  # the copies it holds are judged first, while the ledger is open
            self.intake.close(timeout)
        if getattr(self.collector, "remote", False):
            self.collector.close(timeout)
        elif self.ledger is not None:
            self.ledger.close_sinks(timeout)
        if self.engine_events is not None:
            self.engine_events.stop()
        self.threads.close()

    def _set_auth_token(self, token: str | None) -> None:
        self.auth.set_legacy(token)

    # Set only: the legacy token (PREFIXWISE_AUTH_TOKEN) as one key, id `legacy`, with every scope; None removes it.
    # Only its SHA-256 is kept, so there is nothing to read back (self.auth.legacy says whether one is set).
    auth_token = property(None, _set_auth_token)

    # The collector's state and services, as the proxy's own names (the API, the CLI, tests).
    ledger = property(lambda self: self.collector.ledger)
    prices = property(lambda self: self.collector.prices)
    metrics = property(lambda self: self.collector.metrics)
    scorer = property(lambda self: self.collector.scorer)
    lane_threads = property(lambda self: self.collector.lane_threads)
    last_snapshot = property(lambda self: self.collector.last_snapshot)
    last_seen = property(lambda self: self.collector.last_seen)
    last_response_id = property(lambda self: self.collector.last_response_id)
    snapshot_by_response = property(lambda self: self.collector.snapshot_by_response)
    session_facts = property(lambda self: self.collector.session_facts)

    def _stitched_opening(self, previous_response_id: str, org: str | None = None):
        return self.collector.stitched_opening(previous_response_id, org)

    def _await_recording(self, lane, thread_key, stitched: bool) -> None:
        """Wait (at most 10 s) while this conversation's previous streamed turn has ended for the
        client but is still being recorded. A stitched turn whose parent is not recorded yet
        waits for every conversation of its lane being recorded."""
        with self._lock:
            if stitched and thread_key[1] is None:
                pending = [ev for key, ev in self._recording.items() if key[0] == lane]
            else:
                pending = [self._recording[thread_key]] if thread_key in self._recording else []
        for ev in pending:
            ev.wait(10)

    def begin_recording(self, ctx: dict, response_id=None) -> threading.Event:
        """The client has the whole streamed answer; until it is recorded, this conversation's
        next request waits (_await_recording), and so does a thread's continue request that names
        this response (response_id, from the stream's message_start)."""
        ev = threading.Event()
        if ctx.get("thread") is not None and response_id:
            ctx["announced"] = thread_id(ctx["bound"], response_id)
            with self._lock:
                self._announced[ctx["announced"]] = ev
        if ctx.get("thread_key") is None:  # read by no one: no conversation waits on it
            return ev
        with self._lock:
            self._recording[ctx["thread_key"]] = ev
        return ev

    def end_recording(self, ctx: dict, ev: threading.Event | None) -> None:
        if ev is None:
            return
        with self._lock:
            if ctx.get("thread_key") is not None and self._recording.get(ctx["thread_key"]) is ev:
                del self._recording[ctx["thread_key"]]
            if ctx.get("announced") and self._announced.get(ctx["announced"]) is ev:
                del self._announced[ctx["announced"]]
        ev.set()

    def _engine_base(self) -> str:
        """The engine's own URL (no /v1): the upstream of a provider it serves, the OpenAI one by default."""
        for name in sorted(self.engine_providers or ("openai",), key=lambda n: n != "openai"):
            if self.upstreams.get(name):
                return self.upstreams[name].removesuffix("/v1")
        return (self.upstreams.get("openai") or self.upstream_url).removesuffix("/v1")

    def _openai_responses(self, provider: str, api: str | None) -> bool:
        """A Responses-API request to OpenAI's own cache, not a self-hosted engine's (records.prompt_params)."""
        return provider == "openai" and api == "responses" and self.engine_for(provider) is None

    def engine_for(self, provider: str) -> str | None:
        """The engine behind this provider's upstream, or None (a hosted API through the same proxy). Gemini's
        requests are recorded only on Google's own hosts (`gemini_route`): never an engine's."""
        if provider == "gemini" or (self.engine_providers is not None and provider not in self.engine_providers):
            return None
        return self.engine

    def _start_events(self, sources: list[tuple[str, str]], full_attention: bool = False,
                      ranks: list[int] | None = None) -> None:
        from .engines import EngineEvents, EngineFleet, SGLangEvents
        if self.engine == "sglang":
            make = lambda endpoint: SGLangEvents(endpoint, full_attention=full_attention)  # noqa: E731
        else:
            make = EngineEvents
        events = make(sources[0][1]) if len(sources) == 1 else EngineFleet(sources, make=make)
        for source, rank in zip(_sources_of(events), ranks or []):
            source.rank = rank  # each batch must carry this rank: a crossed endpoint is caught
        self.engine_events = events
        self.engine_caches = max(self.engine_caches, len(sources))
        events.start()

    def _start_dns(self, endpoints: list[str], names: list[tuple[str, int]]) -> None:
        """--kv-events dns+tcp://NAME:PORT: replicas that come and go (autoscaling). Always judged as
        several caches, even while one replica is up, so scaling 1 -> 2 never turns a routing miss
        into an inferred eviction."""
        from .engines import EngineFleet
        every = float(os.environ.get("PREFIXWISE_KV_DNS_SECONDS") or 10)
        if not every > 0:
            raise ValueError("PREFIXWISE_KV_DNS_SECONDS must be a positive number of seconds")
        fleet = EngineFleet([(_endpoint_label(e), e) for e in endpoints], dynamic=True)
        # shortcut: "N KV caches" evidence says 2 while one replica is up; fine until someone reads it as a count.
        fleet.watch_dns(names, every=every, on_change=lambda n: setattr(self, "engine_caches", max(2, n)))
        self.engine_events = fleet
        fleet.start()

    def _engine_auth(self) -> dict:
        """The engine endpoints' Authorization: the proxy's key, never on a Google or Azure upstream (an
        engine named for such a URL is a mistake, and the key is not theirs)."""
        base = self._engine_base() or ""
        cloud = host_in(base, ("googleapis.com",)) or azure_host(base)
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key and not cloud else {}

    def _discover_vllm(self) -> None:
        """--kv-events auto: every data-parallel rank's KV-event endpoint, from vLLM's
        GET /kv_event_sources ({rank: KVEventsConfig}, endpoints resolved per rank)."""
        base = self._engine_base()
        headers = self._engine_auth()
        try:
            req = urllib.request.Request(nofollow.join(base, "/kv_event_sources"), headers=headers)
            with nofollow.urlopen(req, timeout=5) as r:
                info = json.loads(r.read())
        except (OSError, ValueError) as exc:
            self.engine_notes.append(f"could not read vLLM's /kv_event_sources ({type(exc).__name__}; it needs "
                                     "a recent vLLM): give the endpoints with --kv-events; evictions stay inferred")
            return
        host = urllib.parse.urlsplit(base).hostname or "127.0.0.1"
        sources = []
        for rank, cfg in sorted((info or {}).items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0):
            cfg = cfg or {}
            if not cfg.get("enable_kv_cache_events") or cfg.get("publisher") != "zmq" or not cfg.get("endpoint"):
                continue
            sources.append((f"rank {rank}", _reachable(str(cfg["endpoint"]), host)))
        if not sources:
            self.engine_notes.append("vLLM publishes no KV events: start it with --kv-events-config "
                                     "'{\"enable_kv_cache_events\": true, \"publisher\": \"zmq\"}'; "
                                     "evictions stay inferred")
            return
        self._start_events(sources, ranks=[int(label.split()[-1]) for label, _ in sources]
                           if all(label.split()[-1].isdigit() for label, _ in sources) else None)
        if len(sources) > 1:
            self.engine_notes.append(f"{len(sources)} data-parallel ranks: the KV events show which one served "
                                     "each request, so a request sent away from its cached prefix is a routing miss")

    def _check_sglang_cache(self) -> None:
        """What SGLang's /server_info says about its prefix cache, with or without KV events: the
        radix cache off (--disable-radix-cache: HiSparse requires it, deterministic inference sets it
        on most backends), so nothing is ever read back; or a Mamba model (uses_mamba_radix_cache),
        whose state SGLang frees without events, so --full-attention would be wrong."""
        base = self._engine_base()
        if not base or (urllib.parse.urlsplit(base).hostname or ".invalid").endswith(".invalid"):
            return  # the in-process middleware: no server to ask
        headers = self._engine_auth()
        try:
            req = urllib.request.Request(nofollow.join(base, "/server_info"), headers=headers)
            with nofollow.urlopen(req, timeout=5) as r:
                info = json.loads(r.read())
        except (OSError, ValueError):
            return  # _check_sglang says why, when it runs
        if not isinstance(info, dict):
            return
        if info.get("disable_radix_cache"):
            self.no_prefix_cache = True
            self.engine_notes.append("SGLang runs with its radix cache off (--disable-radix-cache; HiSparse "
                                     "requires it, deterministic inference sets it on most backends): nothing is "
                                     "ever read back from a cache, so every turn misses and no cause applies")
        if info.get("uses_mamba_radix_cache") and self._full_attention:
            self._full_attention = False
            for source in _sources_of(self.engine_events) if self.engine_events is not None else ():
                source.full_attention, source.hybrid = False, True  # started already (an explicit endpoint)
            self.engine_notes.append("the model has Mamba layers (uses_mamba_radix_cache), whose state SGLang "
                                     "frees without KV events: --full-attention is ignored, so an eviction is "
                                     "never ruled out")

    def _check_sglang(self) -> None:
        """Read SGLang's /server_info once. Event verdicts stay off (session id not sent)
        unless it shows: version >= 0.5.20 (session on events), events published, no
        --enable-session-radix-cache (a session_id would pin the session's cache), and,
        with several data-parallel ranks (each with its own cache and event stream),
        --kv-events auto, no prefill/decode disaggregation and one node. With auto it
        subscribes to every rank. It also sizes the block index from the cache capacity,
        and a sliding-window model turns "not an eviction" off."""
        base = self._engine_base()
        headers = self._engine_auth()
        try:
            req = urllib.request.Request(nofollow.join(base, "/server_info"), headers=headers)
            with nofollow.urlopen(req, timeout=5) as r:
                info = json.loads(r.read())
        except (OSError, ValueError) as exc:
            self.engine_notes.append(f"could not read SGLang /server_info ({type(exc).__name__}"
                                     f"{', set PREFIXWISE_API_KEY' if '401' in str(exc) else ''}): "
                                     "evictions stay inferred")
            return
        problems = []
        version = str(info.get("version") or "")
        parts = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
        if not parts or tuple(int(x) for x in parts.groups()) < (0, 5, 20):
            problems.append(f"SGLang {version or '(version unknown)'} may put no session on its KV events "
                            "(needs >= 0.5.20)")
        if info.get("enable_session_radix_cache"):
            self.sglang_session_radix = True
            problems.append("SGLang runs with --enable-session-radix-cache, where a session_id pins the "
                            "session's cache")
            self.engine_notes.append("with --enable-session-radix-cache, send each conversation's id as a body "
                                     "session_id: SGLang does not read an x-session-id header as the session "
                                     "(sglang#47763). Prefixwise forwards a client's own session_id unchanged")
        events = info.get("kv_events") or {}
        if not events and not info.get("kv_events_config"):  # kv_events is None for ipc:// endpoints
            problems.append("SGLang is not publishing KV events: start it with --kv-events-config "
                            "'{\"publisher\": \"zmq\", \"endpoint\": \"tcp://*:5557\"}'")
        dp = max(int(info.get("dp_size") or 1), int(events.get("dp_size") or 1) if isinstance(events, dict) else 1)
        self.engine_caches = max(self.engine_caches, dp)  # several caches: never infer an eviction
        host = str((events or {}).get("endpoint_host") or "*") if isinstance(events, dict) else "*"
        if dp > 1 and not self._kv_auto:
            problems.append(f"SGLang runs {dp} data-parallel ranks, each with its own cache and events: "
                            "use --kv-events auto to follow every rank")
        if self._kv_auto and not (isinstance(events, dict) and events.get("endpoint_port_base")):
            problems.append("SGLang's /server_info describes no tcp KV-event endpoint (an ipc:// endpoint, or "
                            "an SGLang without the descriptor): start it with --kv-events-config "
                            "'{\"publisher\": \"zmq\", \"endpoint\": \"tcp://*:5557\"}'"
                            + ("" if dp > 1 else ", or give the endpoint"))
        elif self._kv_auto and host not in ("*", "0.0.0.0", "::", "[::]", ""):
            problems.append(f"SGLang's KV-event endpoint names a host ({host}), so SGLang connects out to it "
                            "instead of listening: bind it on all interfaces (tcp://*:PORT) for Prefixwise to "
                            "subscribe")
        if dp > 1 and str(info.get("disaggregation_mode") or "null") != "null":
            problems.append("SGLang runs prefill/decode disaggregation: a request's ranks are chosen per request")
        if dp > 1 and int(info.get("nnodes") or 1) > 1:
            problems.append("SGLang's ranks span several nodes, but /server_info advertises one event host")
        if problems:
            self.engine_notes.extend(problems)
            self.engine_notes.append("evictions stay inferred")
            if self._kv_auto:  # never subscribed: nothing to stop
                self.engine_events = None
            return
        if self._kv_auto:
            upstream = urllib.parse.urlsplit(base).hostname or "127.0.0.1"
            port = int(events["endpoint_port_base"])
            ranks = list(range(max(1, int(events.get("dp_size") or 1))))
            sources = [(f"rank {r}", _reachable(f"tcp://{host}:{port + r}", upstream)) for r in ranks]
            self._start_events(sources, self._full_attention, ranks=ranks if len(ranks) > 1 else None)
            if len(ranks) > 1:
                self.engine_notes.append(f"{len(ranks)} data-parallel ranks: the KV events show which one "
                                         "served each request, so a request sent away from its cached prefix "
                                         "is a routing miss")
        states = [s or {} for s in info.get("internal_states") or []]
        usage = [s.get("memory_usage") or {} for s in states]
        if any(u.get("token_capacity_swa") for u in usage):
            self.engine_events.hybrid = True  # the fleet sets every rank
            self.engine_notes.append("the model has sliding-window layers: evictions can be confirmed, "
                                     "never ruled out")
        capacity = max([int(u.get("token_capacity") or 0) for u in usage]
                       + [int(info.get("max_total_num_tokens") or 0)])
        blocks = capacity // max(1, int(info.get("page_size") or 1))
        if blocks:
            for source in _sources_of(self.engine_events):  # per rank: each has its own capacity
                source.max_alive = max(source.max_alive, blocks * 5 // 4 + 1024)
            if blocks > 2_000_000:
                self.engine_notes.append(f"SGLang caches up to {blocks:,} blocks: Prefixwise's index needs about "
                                         f"{blocks * 80 // 1_000_000:,} MB (--page-size 16 cuts it 16-fold)")
        self.sglang_join = True

    # -- shared request path ---------------------------------------------------------

    def prepare(self, provider: str, body: dict, headers: dict[str, str] | None = None,
                api: str = "chat", as_received: bool = False, sent_at: float | None = None) -> dict:
        """Read identity, strip Prefixwise fields, chain diagnostics.

        Returns a context dict for forward/finalize. body itself is not
        mutated; ctx["forward_body"] is what the upstream receives.
        as_received: nothing is added to the request and no fix applies (Google Cloud's rawPredict,
        whose API is Google's: only Prefixwise's own fields are removed).
        sent_at: unix time the request was sent, when that was before now (a call recorded once it is over,
        sdk.Recorder.record): the ages measured against other sessions' state count from it (#300). Default: now,
        on the proxy's clock.
        """
        issued: list = []  # engine-join tokens taken while preparing: released if preparing fails
        try:
            return self._prepare(provider, body, headers, api, issued, as_received, sent_at)
        except Exception:
            if self.engine_events is not None:
                for token in issued:
                    self.engine_events.discard(token)
            raise

    def _prepare(self, provider: str, body: dict, headers: dict[str, str] | None, api: str, issued: list,
                 as_received: bool = False, sent_at: float | None = None) -> dict:
        t0 = time.perf_counter()  # Prefixwise's own time starts here: reading the request is its work too
        headers = {k.lower(): v for k, v in (headers or {}).items()}
        for h in ("x-prefixwise-session-id", "x-prefixwise-agent-id", "x-prefixwise-task-id"):
            if headers.get(h) and len(headers[h]) > MAX_ID_CHARS:
                raise ClientError(f"{h} is longer than {MAX_ID_CHARS} characters")
        client_key = headers.get("x-session-id")  # the client's routing key, forwarded unchanged
        client_key = client_key if client_key and len(client_key) <= MAX_ID_CHARS else None
        # Known conversation ids first (Codex's own headers among them); the generic x-session-id after
        # them, since its meaning is up to each client; a user id last.
        metadata_user = (body.get("metadata") or {}).get("user_id") if isinstance(body.get("metadata"), dict) else None
        given = (headers.get("x-prefixwise-session-id") or body.get("session_id")
                 or headers.get("thread-id") or headers.get("session-id")  # Codex
                 or _short_id(headers.get("x-claude-code-session-id"))  # Claude Code, on every request
                 or _claude_code_session(metadata_user)  # Claude Code, in the body (through a gateway that drops headers)
                 or _short_id(headers.get(OPENHANDS_ROOT))  # OpenHands: the root conversation (#264)
                 or client_key)
        # An end-user id last: Anthropic's metadata.user_id, OpenAI's user. Not a prompt_cache_key:
        # a key that changes mid-conversation is the miss cache_key_changed names, and as a session
        # name it would read as a new conversation. Not in `prefixwise check`, whose scenarios are
        # named through default_session and must not merge on a shared user id.
        user_id = None if self.check_mode else (
            (None if _claude_code_session(metadata_user) else _short_id(metadata_user))
            or _short_id(body.get("user")))
        session_is_user = not given and bool(user_id)
        session_id = _storable(str(given or user_id or self.default_session))
        if _CONTROL.search(session_id):
            raise ClientError("the session id holds a control character")
        # A key bound to an org (prefixwise.auth): this conversation's state is that org's own, so the same session id,
        # "default" included, in another org is another conversation (collector.scoped). Rows keep the session id.
        bound = headers.get(ORG_BOUND_KEY) or None
        state_session = scoped(bound, session_id)
        # OpenHands' root conversation is shared by its subagents: one task, whose cost is theirs together (#264).
        task_id = headers.get("x-prefixwise-task-id") or body.get("task_id") or _short_id(headers.get(OPENHANDS_ROOT))
        forward_body = {k: v for k, v in body.items() if k not in PREFIXWISE_FIELDS}
        # E1-open retry turns: a harness-only session id, used for the mock provider's cache lane.
        # The proxy's own session (snapshot chain, gap_seconds) stays session_id, and nothing
        # sent upstream changes (Prefixwise sends no session header). The retry turn also
        # carries a fresh cache_salt, which is what actually makes the
        # vLLM prefix cold (session_id alone is event metadata, not a
        # cache partition; cache_salt is mixed into the first block's
        # hash, docs.vllm.ai Automatic Prefix Caching).
        upstream_session_id = (body.get("prefixwise_upstream_session_id")
                               or headers.get("x-prefixwise-upstream-session-id"))
        upstream_session_id = str(upstream_session_id) if upstream_session_id else None
        # vLLM and SGLang put a body session_id on their KV events, so the engine
        # join can attribute blocks to sessions. Hosted APIs reject unknown fields.
        engine_token = None
        dynamo_header_added = False
        injected: dict = {}  # field -> the client's own value (_MISSING if none): undone if rejected
        # An Anthropic message thread (prefixwise.threads) goes upstream unchanged:
        # nothing added, nothing rewritten. A create request's system prompt, tools, fixed fields and
        # markers are kept by the thread for every later turn, which the client sends itself: a marker
        # placed there counts against the thread's limit of 4 on each of them, and a later request that
        # fails for it carries nothing Prefixwise could take back. A continue request carries only its
        # new messages, and a fix there would have to rewrite it into a full request.
        thread = thread_of(provider, body)

        def inject(field: str, value) -> bool:
            if thread is not None or as_received or (provider, field) in self.rejected_fields:
                return False
            injected.setdefault(field, forward_body.get(field, _MISSING))
            forward_body[field] = value
            return True
        engine = self.engine_for(provider)
        if engine is None and "session_id" in body and self._takes_session_id(provider):
            # OpenRouter routes a conversation to the provider that holds its cache by the body
            # session_id: removing it would cost the hits Prefixwise then reports as routing misses.
            forward_body["session_id"] = body["session_id"]
        if (engine == "sglang" and api == "chat" and self.engine_events is not None and self.sglang_join
                and body.get("n") in (None, 1)):  # n > 1: the choices' stores would mix
            if inject("session_id", session_id):
                engine_token = self.engine_events.request_sent(session_id)
                issued.append(engine_token)
        if engine == "vllm" and api == "chat" and inject("session_id", session_id):
            xargs = body.get("vllm_xargs")
            if (self.engine_events is not None and (xargs is None or isinstance(xargs, dict))
                    and ("vllm", "vllm_xargs") not in self.rejected_fields):
                # Report every block a request uses, reused ones too, in order, so the
                # blocks of this session's previous request are known (docs/ENGINES.md).
                inject("vllm_xargs", {**(xargs or {}), "kv_cache_report_mode": "full"})
                engine_token = self.engine_events.request_sent(session_id)
                issued.append(engine_token)
        if engine == "dynamo" and api == "chat" and self.engine_events is not None and thread is None \
                and not as_received:
            # Dynamo refuses a body session_id; it passes vllm_xargs to the worker, and the worker hands vLLM
            # the session it reads from the headers that go upstream.
            dyn = dynamo_session(self._passed(headers, provider))
            # Ours only when asked, never the default session (all unnamed traffic would share one pinned key),
            # and only as a valid header value (printable ASCII: urllib sends latin-1).
            ours = (dyn is None and self.dynamo_session_header and session_id != self.default_session
                    and session_id.isascii() and session_id.isprintable() and session_id.strip() == session_id)
            dyn = session_id if ours else dyn
            xargs = body.get("vllm_xargs")
            if dyn is not None and (xargs is None or isinstance(xargs, dict)) \
                    and inject("vllm_xargs", {**(xargs or {}), "kv_cache_report_mode": "full"}):
                if ours:  # only with the join on: a pinned session for no claim would change routing for nothing
                    headers["x-dynamo-session-id"] = dyn
                    dynamo_header_added = True
                engine_token = self.engine_events.request_sent(dyn)
                issued.append(engine_token)
        if engine == "sglang" and self.sglang_session_radix and "session_id" not in forward_body \
                and body.get("session_id"):
            # With --enable-session-radix-cache the body session_id is SGLang's own field: it decides what is
            # evicted first, so the client's value reaches the engine as sent. Elsewhere it changes no cache
            # hit (measured) and stays a Prefixwise field; inject() undoes it if the server refuses it. Any API:
            # SGLang reads it on chat, completions, responses and /generate alike.
            inject("session_id", body["session_id"])
        # The worker keeps this session's KV unprotected: it runs session radix cache, the client named the
        # session only in an x-session-id header, and SGLang reads the session from the body alone (per
        # sglang#47763 sgl-router does not forward the header either; #45620 would read it). A client that sent
        # a body session_id the server then refused is not told to send one.
        unprotected = (engine == "sglang" and self.sglang_session_radix and client_key is not None
                       and not body.get("session_id") and "session_id" not in forward_body)
        warn = False
        if unprotected:
            with self._lock:
                warn, self._unprotected_warned = not self._unprotected_warned, True
        if warn:
            print("prefixwise: requests name their session only in an x-session-id header, which SGLang does not "
                  "read: with --enable-session-radix-cache their KV is evicted first. Send the id as a body "
                  "session_id too (sglang#47763)", file=sys.stderr)
        # Native diagnostics chaining. Anthropic: diagnostics object (GA,
        # no beta header). OpenAI: prompt_cache_options.comparison_response_id,
        # Responses API only (it does not exist on /v1/chat/completions). A
        # client that sets its own comparison id keeps it.
        # (No fix on a thread request, for the reasons above.)
        forward_body, fixes_applied = ((forward_body, []) if thread is not None or as_received
                                       else apply_fixes(forward_body, self.fixes))
        compaction = bool(body.get("prefixwise_compaction_event", False)) \
            or headers.get("x-prefixwise-compaction-event") in ("1", "true")
        request_id = str(uuid.uuid4())
        lane = (state_session, _storable(str(body.get("model", "unknown"))))  # as the collector keys it
        # What is judged: the request as sent, except a thread's continue request, which is judged as
        # the whole conversation it stands for (blocks, facts, parameters, its conversation and lane).
        judge_body, thread_ctx = (None, None) if thread is None else self._thread_view(thread, forward_body, bound)
        judged = judge_body if judge_body is not None else forward_body
        # Only the system blocks and the opening message are fingerprinted here (cheap; a block's
        # hash does not depend on its position), to find this request's conversation.
        raw_blocks = extract_blocks(judged, provider)
        if self.request_observer is not None:
            self.request_observer(provider, session_id, raw_blocks)
        identity = _identity(self.fingerprinter.fingerprint_blocks(
            [blk for blk in raw_blocks if blk[0] in ("system", "system_dynamic")]
            + [blk for blk in raw_blocks if blk[0] in _CONVERSATION][:1]))
        # A continue whose thread was never seen here is judged as sent: its first new message stands as its
        # opening, which can be another conversation's opening. It is hashed as rendered itself, and marks no
        # conversation (#203).
        thread_lane = provider == "anthropic" and self._thread_conversation(
            (lane, identity[0]), thread is not None, mark=thread_ctx is None or bool(thread_ctx.get("seen")))
        stitched = api == "responses" and bool(body.get("previous_response_id"))
        # The conversation this request continues (a stitched Responses turn sends only its new
        # input: its conversation is its parent response's), and wait for that conversation's
        # previous turn if its stream ended but is still being recorded.
        thread_key = (lane, self._stitched_opening(body["previous_response_id"], bound) if stitched else identity[0])
        self._await_recording(lane, thread_key, stitched)
        if stitched:
            thread_key = (lane, self._stitched_opening(body["previous_response_id"], bound))
        # Read the compaction summaries only now: a streamed compaction answer reaches the client before it is
        # recorded, and until then its summary is in flight, so the next turn, read before the wait, would be taken
        # for the compaction too (review of #358).
        summaries_first = self._compacted(state_session, body, request_id)  # (always: it remembers the summaries)
        compaction = bool(summaries_first) or compaction
        # Chain the provider's diagnostics to the previous turn of this request's own
        # conversation, so its verdict compares the pair the classifier compares.
        previous_id = self.collector.chain_parent(state_session, lane, identity, compaction,
                                                  body["previous_response_id"] if stitched else None)
        # Chain only to an id from the same API: a session can mix Chat Completions
        # (chatcmpl-...) and Responses (resp_...) on one model, and OpenAI rejects a
        # foreign id with a 400 (found by the compatibility check, 2026-11-07).
        previous_id = str(previous_id) if previous_id else None  # an upstream may answer with a non-string id
        if provider == "anthropic" and "diagnostics" not in body:
            same_api = previous_id if previous_id and previous_id.startswith("msg") else None
            inject("diagnostics", anthropic_diagnostics(same_api)["diagnostics"])
        elif api == "responses" and previous_id and previous_id.startswith("resp"):
            # Merge into the client's own prompt_cache_options; a comparison
            # id the client chose wins.
            opts = dict(body.get("prompt_cache_options") or {})
            if "comparison_response_id" not in opts:
                opts["comparison_response_id"] = previous_id
                inject("prompt_cache_options", opts)
        # --fix cache_key: a prompt_cache_key per conversation. OpenAI documents that it routes a request
        # to a cache machine by the start of its prompt, combined with this key when set; measured, its
        # Responses API without the key mostly read nothing even for one conversation alone, and read the
        # prefix with it (fixes.py, FIX_STATUS). OpenAI's own models only (another server may refuse the
        # field); never over a key the client set; never without a conversation id.
        if ("cache_key" in self.fixes and provider == "openai" and engine is None
                and openai_model(str(body.get("model", ""))) and "prompt_cache_key" not in body
                and session_id != self.default_session and not session_is_user):
            # Not on an end-user id alone: one person's parallel sessions and subagents would share one
            # key, pinned to one cache slot (LiteLLM declines to key on a plain user id for that reason).
            # (per org for a bound key; a session id holds no control character, so none spells another's)
            keyed = session_id if bound is None else f"{bound}\x1f{session_id}"
            if inject("prompt_cache_key", cache_key_for(keyed, self.fingerprinter.hmac_key)):
                fixes_applied = [*fixes_applied, "cache_key"]
        # Caches are per model and per workspace (credentials), so both are in the prefix key. (Gemini: the
        # client's own key, in its header or its URL, or its Google token; the proxy's key never goes there.)
        given_key = ((headers.get("x-goog-api-key") or gemini_query_key(headers.get(QUERY_KEY))
                      or headers.get("authorization")) if provider == "gemini" else
                     (headers.get("x-api-key") or headers.get("api-key") or headers.get("authorization")
                      or self.api_key))
        # (and per org, for a bound key: another org's prefixes are not this one's to see)
        credential = hashlib.sha256((given_key or "").encode() + (b"\x1f" + bound.encode() if bound else b"")
                                    ).hexdigest()[:12]
        hmac_key = self.fingerprinter.hmac_key
        facts = body_facts(provider, judged, model=str(body.get("model", "")), credential=credential,
                           hmac_key=hmac_key, rendered=thread_lane)
        facts.session_unprotected = unprotected
        facts.no_prefix_cache = self.no_prefix_cache and self.engine_for(provider) == "sglang"
        sent = sent_at if sent_at is not None else self.clock.time()
        unmarked = None
        # Anthropic's own cache only: a self-hosted engine caches prefixes by itself and may refuse the
        # field (and the in-process middleware has no resend to fall back on).
        if ("auto_breakpoints" in self.fixes and provider == "anthropic" and facts.prefix_key_masked
                and thread is None and not as_received and self.engine_for(provider) is None
                and (provider, "auto_breakpoints") not in self.rejected_fields):
            # A write pays only when read: place markers only when this edge saw the same tools and
            # system prompt (this session's previous turn, or another session's) within the cache TTL.
            with self._lock:
                seen = self.prefix_seen.get(facts.prefix_key_masked)
            ttl = cache_ttl_seconds(provider, body, headers) or MIN_PROVIDER_TTL_SECONDS
            # the same bytes, not a prefix that matches only with its timestamp masked: that one is
            # rewritten every turn, and a marker on it would buy a write nobody reads
            if seen is not None and sent - seen[0] <= ttl and seen[2] == facts.prefix_key_canonical:
                marked = auto_breakpoints(forward_body, anthropic_min_prefix(facts.model))
                if marked is not None:
                    unmarked, forward_body = forward_body, marked
                    fixes_applied = [*fixes_applied, "auto_breakpoints"]
                    facts = body_facts(provider, forward_body, model=facts.model, credential=credential,
                                       hmac_key=hmac_key)
        facts.sent_at = sent
        if facts.prefix_key:
            with self._lock:
                flying = self.prefix_inflight.get(facts.prefix_key)
                if flying is None:
                    flying = self.prefix_inflight[facts.prefix_key] = {}
                for rid, t in list(flying.items()):
                    if sent - t > 60:  # only the last second matters; drop what never completed
                        flying.pop(rid, None)
                # Only what was sent before this request bears on it. On a replay a call can be prepared after
                # calls sent later than it (a copy that came late): theirs are never "another request, earlier".
                before = [t for t in flying.values() if t <= sent]
                if before:
                    facts.fanout_age = sent - max(before)
                flying[request_id] = sent
                done = self.prefix_done.get(facts.prefix_key)
                if done is not None and done[1] != state_session and done[0] <= sent:
                    facts.shared_age, facts.shared_write_pos = sent - done[0], done[2]
                seen = self.prefix_seen.get(facts.prefix_key_masked) if facts.prefix_key_masked else None
                if seen is not None and seen[1] != state_session and seen[2] != facts.prefix_key_canonical \
                        and seen[0] <= sent:
                    facts.volatile_shared_age, facts.volatile_shared_wrote = sent - seen[0], seen[5]
                    facts.volatile_shared_kind = ("date" if seen[3] == facts.prefix_key_masked_time else
                                                  "id" if seen[4] == facts.prefix_key_masked_id else "mixed")
        return {
            "provider": provider, "api": api, "body": body, "headers": headers,
            "facts": facts, "sent_at": sent,
            "forward_body": forward_body, "session_id": session_id,
            # a thread's request as judged (prefixwise.threads), and where it stands in its thread
            "judge_body": judge_body, "thread": thread_ctx, "thread_lane": thread_lane,
            "upstream_session_id": upstream_session_id, "engine_token": engine_token,
            "dynamo_header_added": dynamo_header_added,
            "injected": injected,
            "unmarked_body": unmarked,  # the client's request before auto_breakpoints: resent on a 400
            "credential": credential,
            "agent_id": _storable(str(headers.get("x-prefixwise-agent-id") or body.get("agent_id") or "proxy")),
            "task_id": _storable(str(task_id)) if task_id else None,
            "request_id": request_id, "model": _storable(str(body.get("model", "unknown"))),
            # E1-open / hooks: a PreCompact/compaction event fired before
            # this turn, so the classifier can tell COMPACTION_REWRITE from
            # HISTORY_EDIT. Never forwarded.
            "compaction_event": compaction,  # (the client's flag, or a summary read from the request: _compacted)
            "summaries_first": summaries_first,  # seen once answered, let go if it fails (_settle_summaries)
            "stream": bool(body.get("stream")),
            "t0": t0,  # for latency and Prefixwise's own overhead
            "fixes_applied": fixes_applied,
            "fork_of": headers.get("x-prefixwise-fork-of"),
            "state_session": state_session, "org_bound": bound is not None, "bound": bound,
            "thread_key": thread_key,  # (lane, opening): this conversation, for the recording wait
            "session_is_user": session_is_user,  # a user id, not a conversation id (OpenTelemetry)
            # no conversation id at all, on an edge whose default session holds many conversations
            "session_shared": not given and self.default_session_shared and not self.check_mode,
            "ttl_seconds": cache_ttl_seconds(provider, judge_body if judge_body is not None else body, headers),
            **labels_of(headers), "edge": self.edge,
        }

    def _thread_conversation(self, key: tuple, is_thread: bool, mark: bool = True) -> bool:
        """Does this request's conversation (session, model, opening message) use message threads: this
        request, or one of the conversation's within the time a thread is kept? Its assistant
        messages are then hashed as rendered too. Another conversation of the session is not.
        mark: a thread request marks its conversation as using a thread (not a continue whose thread was
        never seen: its key is not its conversation's)."""
        now = time.monotonic()
        with self._lock:
            if is_thread:
                if mark:
                    self._thread_conversations[key] = now
                return True
            seen = self._thread_conversations.get(key)
        return seen is not None and now - seen <= self.threads.ttl

    def _thread_view(self, thread: dict, forward_body: dict, bound: str | None = None) -> tuple[dict, dict]:
        """A thread request as it is judged, and where it stands in its thread. A create request is
        the full request it is. A continue request is the conversation stored for its previous response
        plus its own messages, under the thread's system prompt, tools and fixed fields; when that
        response is not known here (another process saw it, a restart, an evicted thread), it is the
        request as sent, and its thread's start is marked unseen. bound: a bound key's org, whose threads alone it
        can continue (thread_id)."""
        sent = {k: v for k, v in forward_body.items() if k != "thread"}
        if thread.get("type") == "create":
            return sent, {"kind": "create", "previous": None, "seen": True, "rebuilt": set()}
        prev = thread.get("previous_message_id")
        prev = thread_id(bound, prev) if prev else ""
        found = self.threads.expand(prev, forward_body) if prev else None
        if found is None and prev:
            # The previous response's stream may have ended for the client and not be recorded yet:
            # wait for that recording (and no other), then look again.
            with self._lock:
                pending = self._announced.get(prev)
            if pending is not None:
                pending.wait(10)
                found = self.threads.expand(prev, forward_body)
        full, rebuilt = found if found is not None else (sent, set())
        return full, {"kind": "continue", "previous": prev, "seen": found is not None, "rebuilt": rebuilt}

    def prepare_safely(self, provider: str, body: dict, headers: dict[str, str] | None = None,
                       api: str = "chat", as_received: bool = False, sent_at: float | None = None) -> dict:
        """prepare(), failing open: a request Prefixwise cannot read (a bug here, an input no one
        thought of) is still the client's request. It is forwarded as it was received, with nothing
        added (Prefixwise's own body fields removed, as always), and recorded as a failure row
        (`not_recorded`), never classified. A request that is the client's own mistake
        (ClientError) is still refused."""
        t0 = time.perf_counter()
        try:
            return self.prepare(provider, body, headers, api=api, as_received=as_received, sent_at=sent_at)
        except ClientError:
            raise
        except Exception as exc:
            kind = type(exc).__name__
            with self._lock:
                first = kind not in self._unreadable_kinds
                self._unreadable_kinds.add(kind)
            if first:  # once per kind of failure: a client that sends one such request sends many
                print(f"prefixwise: could not read a request ({kind}); such requests are forwarded as received "
                      "and recorded as not_recorded, not classified", file=sys.stderr, flush=True)
            low = {k.lower(): v for k, v in (headers or {}).items()}
            forward = {k: v for k, v in body.items() if k not in PREFIXWISE_FIELDS}
            ids = {}
            try:  # what a readable request would have kept, and the identity that is plainly there
                engine = self.engine_for(provider)
                if "session_id" in body and ((engine is None and self._takes_session_id(provider))
                                             or (engine == "sglang" and self.sglang_session_radix)):
                    forward["session_id"] = body["session_id"]
                ids = {"session_id": _short_id(low.get("x-prefixwise-session-id")) or _short_id(body.get("session_id")),
                       "agent_id": _short_id(low.get("x-prefixwise-agent-id")) or _short_id(body.get("agent_id")),
                       "task_id": _short_id(low.get("x-prefixwise-task-id")) or _short_id(body.get("task_id"))}
            except Exception:  # noqa: BLE001 - whatever broke the reading must not break the fallback
                pass
            session_id = ids.get("session_id") or self.default_session
            bound = low.get(ORG_BOUND_KEY) or None
            return {
                "bare": True, "provider": provider, "api": api, "body": body, "headers": low, "facts": None,
                "sent_at": sent_at if sent_at is not None else self.clock.time(), "session_id": session_id,
                "state_session": scoped(bound, session_id), "org_bound": bound is not None, "bound": bound,
                "upstream_session_id": None, "forward_body": forward,
                "engine_token": None, "injected": {}, "unmarked_body": None, "credential": "",
                "agent_id": ids.get("agent_id") or "proxy", "task_id": ids.get("task_id"),
                "request_id": str(uuid.uuid4()),
                "model": _storable(str(body.get("model", "unknown"))), "compaction_event": False,
                "stream": bool(body.get("stream")), "t0": t0, "fixes_applied": [],
                "fork_of": None, "thread_key": None, "session_is_user": False, "ttl_seconds": None,
                **labels_of(low), "edge": self.edge,
            }

    def finalize(self, ctx: dict, status: int, payload: dict) -> tuple[dict, LedgerEntry]:
        """Classify and record one completed request from its (rebuilt) payload: build the turn
        record (the edge's half) and hand it to the collector."""
        provider = ctx["provider"]
        # (Gemini: the response's usageMetadata; a streamed answer's, from its last chunk that carries one)
        usage = gemini_response(payload)["usage"] if provider == "gemini" else payload.get("usage") or {}
        if provider == "gemini":
            usage = gemini_tier(usage, ctx.get("upstream_headers"))
        prompt_tokens, cached = normalize_usage(provider, usage)
        # Fingerprint what the provider actually received: with a fix on,
        # that is the rewritten request, not the client's original; for a thread's continue request,
        # the conversation the provider rebuilt from the thread.
        judged = ctx.get("judge_body") if ctx.get("judge_body") is not None else ctx["forward_body"]
        pairs = extract_blocks(judged, provider)
        fps = fingerprint_request(self.fingerprinter, judged, provider, pairs)
        if ctx.get("thread_lane"):
            # Assistant messages as rendered (fingerprint.rendered_bytes), to compare a reply the edge
            # rebuilt from a response with the client's own copy of it.
            for (role, value), fp in zip(pairs, fps):
                if role == "messages" and isinstance(value, dict) and value.get("role") == "assistant":
                    fp.rendered = self.fingerprinter.rendered_hash(value)
        rebuilt = (ctx.get("thread") or {}).get("rebuilt")
        if rebuilt:
            # The replies the edge rebuilt from the API's responses: the client's own copy, sent back in
            # a later full request, has its block fields in another order (the SDKs serialize blocks
            # their own way), so these are compared as rendered, not by bytes.
            conversation = [b for b in fps if b.role in ("messages", "tool_results")]
            for i in rebuilt:
                if i < len(conversation):
                    conversation[i].rebuilt = True
        if provider == "anthropic":
            # Server-side fallback: a fallback model wrote this response. It is recorded, and priced, as
            # that model's, and its cache is that model's own. The answering attempt's own counts are in
            # its fallback_message entry (on a stream, message_start may carry the declined attempt's).
            fell_back, answered = fallback_of(payload)
            ctx["fallback"] = (answered or "") if fell_back else None
            entry = fallback_entry(payload) if fell_back else None
            counts = {k: entry[k] for k in _USAGE_COUNTS if entry is not None and k in entry}
            if counts:  # (for the record: the client's response is left as it came)
                usage = {**usage, **counts}
                prompt_tokens, cached = normalize_usage(provider, usage)
        verdict = None
        if ctx.get("engine_token") is not None:  # may wait a few ms for events
            reported = cache_reported(provider, usage)  # vLLM needs --enable-prompt-tokens-details
            if not reported and not getattr(self, "_warned_details", False):
                self._warned_details = True
                flag = "--enable-cache-report" if self.engine == "sglang" else "--enable-prompt-tokens-details"
                print(f"prefixwise: {self.engine} is not reporting cached tokens; start it with "
                      f"{flag}, or every request looks like a miss", file=sys.stderr)
            verdict = self.engine_events.request_done(ctx["engine_token"], cached if reported else None,
                                                      prompt_tokens)
        rec = self._record(ctx, status, fps, usage=usage, payload=payload, engine_verdict=verdict)
        if rec.azure_model and getattr(self.collector, "remote", False):
            self._warn_azure_pricing(rec)  # (a local collector warns as it prices)
        result, entry = self.collector.ingest(rec, **self._row_time(ctx))
        with self._lock:
            self._release_prefix(ctx, done_session=ctx["state_session"])
            self._settle_summaries(ctx, answered=status < 400)
        self._keep_thread_turn(ctx, status, payload)  # (the store has its own lock)
        result["response"] = payload
        if self.spans is not None:  # never raises
            self.spans.export(ctx, entry, payload, default_session=self.default_session,
                              upstream=self._span_upstream(ctx))
        return result, entry

    def _keep_thread_turn(self, ctx: dict, status: int, payload: dict) -> None:
        """Keep a thread response's place in its conversation, for the continue request that names it.
        Not a response a fallback model wrote: the API does not store it, and the client starts a new
        thread from the full conversation. A continue whose thread was not known is kept aside, to be
        joined to its thread if the previous response is recorded after it (calls recorded out of
        order); its own turn stays unjudged."""
        thread = ctx.get("thread")
        if thread is None or status >= 400 or not isinstance(payload, dict) or not payload.get("id"):
            return
        if ctx.get("fallback") is not None:
            return
        own = thread_id(ctx["bound"], payload["id"])  # (thread["previous"] is held so already: _thread_view)
        if thread["kind"] == "create":
            self.threads.remember(own, None, ctx["judge_body"], reply_of(payload))
        elif thread.get("seen") and thread["previous"] not in self.threads:
            # Its thread was dropped while it was in flight (more threads at once than the store keeps):
            # the conversation it was judged as is in hand, so the thread starts again from it.
            self.threads.remember(own, None, ctx["judge_body"], reply_of(payload),
                                  rebuilt=thread.get("rebuilt") or ())
        else:
            self.threads.remember(own, thread["previous"], ctx["forward_body"], reply_of(payload))

    def _record(self, ctx: dict, status: int, fps: list, *, usage: dict | None = None,
                payload: dict | None = None, engine_verdict=None, error: str | None = None) -> TurnRecord:
        """The turn record for this request: everything the collector needs, no prompt text."""
        body, provider = ctx["body"], ctx["provider"]
        usage = usage or {}
        parts = breakdown(provider, usage)
        facts = ctx.get("facts") or Facts(provider=provider)
        if usage:
            facts = usage_facts(facts, usage, parts.writes)
        facts.done_at = ctx.get("span_end") or self.clock.time()  # when the response completed
        payload = payload if isinstance(payload, dict) else {}
        verdict = None  # (evicted, resident[, routed]) from the engine join, as a list on the wire
        if engine_verdict is not None:
            routed = engine_verdict[2] if len(engine_verdict) > 2 and engine_verdict[2] is not None else None
            verdict = [engine_verdict[0], engine_verdict[1], list(routed) if routed is not None else None]
            from .engines import Restored  # loaded with the engine join
            if isinstance(engine_verdict, Restored):  # a hit's restored blocks, not a miss's removed ones
                verdict.append(True)
        judged = ctx.get("judge_body") if ctx.get("judge_body") is not None else body
        # A fallback model's answer is that model's turn: its lane, its cache, its price.
        fallback = ctx.get("fallback")
        model = _storable(fallback) if fallback else ctx["model"]
        thread = ctx.get("thread") or {}
        if provider == "gemini":
            # Gemini's own request and response fields (prefixwise.gemini): its parameters, no cache markers, and
            # the model that answered (modelVersion), which step 1's rules judge and price by (served_model).
            seen = gemini_response(payload)
            params = gemini_params(judged, self.fingerprinter.hmac_key)
            has_breakpoint, response_model, response_id = False, seen["response_model"], seen["response_id"]
        else:
            params = prompt_params(judged, self.fingerprinter.hmac_key,
                                   responses=self._openai_responses(provider, ctx.get("api")))
            # the request the provider received: with auto_breakpoints on, the markers Prefixwise placed
            has_breakpoint = has_cache_breakpoint(ctx.get("judge_body") or ctx.get("forward_body") or body)
            response_model = model if fallback else str(payload["model"]) if payload.get("model") else None
            response_id = payload.get("id")
        return TurnRecord(
            provider=provider, api=ctx.get("api") or "chat", model=model, session_id=ctx["session_id"],
            agent_id=ctx["agent_id"], request_id=ctx["request_id"], task_id=ctx["task_id"],
            session_is_user=bool(ctx.get("session_is_user")), session_shared=bool(ctx.get("session_shared")),
            fork_of=ctx.get("fork_of"), org_bound=bool(ctx.get("org_bound")),
            compaction_event=bool(ctx["compaction_event"]), stream=bool(ctx.get("stream")),
            previous_response_id=(str(body["previous_response_id"]) if ctx.get("api") == "responses"
                                  and body.get("previous_response_id") else None),
            blocks=fps, params=params, has_breakpoint=has_breakpoint,
            ttl_seconds=ctx.get("ttl_seconds"), facts=facts,
            fixes_applied=list(ctx.get("fixes_applied") or []),
            cache_markers_from=ctx.get("cache_markers_from"), gateway_note=ctx.get("gateway_note"),
            **{name: ctx.get(name) for name in ROW_TAGS},
            sent_at=ctx.get("span_start") or ctx.get("sent_at") or facts.done_at,
            engine=self.engine_for(provider), engine_caches=self.engine_caches, engine_verdict=verdict,
            engine_block=getattr(self.engine_events, "block_size", None) if self.engine_for(provider) else None,
            status=status, error=error, usage=usage,
            response_model=response_model,
            vertex_location=ctx.get("vertex_location"),
            azure_zone=ctx.get("azure_zone"), azure_model=ctx.get("azure_model"),
            azure_deployment=ctx.get("azure_deployment"),
            fallback_from=ctx["model"] if fallback is not None else None,
            thread_start_unseen=thread.get("kind") == "continue" and not thread.get("seen"),
            response_id=response_id,
            native_reason=native_reason_from(payload) if payload and provider != "gemini" else None,
            latency_ms=ctx.get("upstream_ms"), overhead_ms=self._overhead_ms(ctx), done_at=facts.done_at,
            # (a streamed answer's only: one sent whole arrives all at once, so it has no first bytes of its own)
            ttft_ms=ttft_ms_of(ctx.get("ttft_ms")) if ctx.get("stream") else None)

    def finalize_safely(self, ctx: dict, status: int, payload: dict) -> tuple[dict, LedgerEntry | None]:
        """finalize(), failing open: the client already paid for this response,
        so a ledger or classifier failure (disk full, locked database, a bug)
        must never cost them it. The response passes through unrecorded."""
        if ctx.get("bare"):  # prepare_safely: forwarded as received, nothing to classify
            self.record_failure(ctx, status, error="not_recorded")
            return {"request_id": ctx["request_id"], "status": status, "cause": None,
                    "recorded": False, "response": payload}, None
        try:
            return self.finalize(ctx, status, payload)
        except Exception as exc:
            print(f"prefixwise: request {ctx['request_id']} passed through unrecorded: "
                  f"{type(exc).__name__}", file=sys.stderr, flush=True)  # never its text: it can quote the body
            self.record_failure(ctx, status, error="not_recorded")  # at least a row, if the ledger works
            return {"request_id": ctx["request_id"], "status": status, "cause": None,
                    "recorded": False, "response": payload}, None

    @staticmethod
    def _overhead_ms(ctx: dict) -> float | None:
        """Prefixwise's own time: everything since the request arrived, minus upstream."""
        if "t0" not in ctx or ctx.get("upstream_ms") is None:
            return None
        return max(0.0, (time.perf_counter() - ctx["t0"]) * 1000 - ctx["upstream_ms"])

    def _release_prefix(self, ctx: dict, done_session: str | None = None) -> None:
        """The request is no longer in flight; if it succeeded, its prefix is now cached
        (as far as this proxy knows) for other sessions to reuse. Caller holds the lock
        by finalize and record_failure."""
        facts = ctx.get("facts")
        if facts is None or not facts.prefix_key:
            return
        flying = self.prefix_inflight.get(facts.prefix_key)
        if flying is not None:
            flying.pop(ctx.get("request_id"), None)
        # Writes happen only at breakpoints: other sessions can reuse this request's entry for
        # tools+system only if it wrote one ending there.
        inside = [b for b in facts.breakpoints if b < facts.sys_end]
        # Timed from when the request was sent: a cache entry's lifetime counts from the request
        # that wrote it, so the windows other sessions are judged by (5 minutes, the cache TTL)
        # include this request's generation time.
        sent = facts.sent_at or self.clock.time()
        # (the latest sent is kept: a call recorded late, on a replay, does not move them back in time)
        done = self.prefix_done.get(facts.prefix_key)
        if done_session is not None and facts.cache_write > 0 and inside and (done is None or done[0] <= sent):
            self.prefix_done[facts.prefix_key] = (sent, done_session, max(inside))
        seen = self.prefix_seen.get(facts.prefix_key_masked) if facts.prefix_key_masked else None
        if done_session is not None and facts.prefix_key_masked and (seen is None or seen[0] <= sent):
            self.prefix_seen[facts.prefix_key_masked] = (
                sent, done_session, facts.prefix_key_canonical, facts.prefix_key_masked_time,
                facts.prefix_key_masked_id, bool(facts.cache_write > 0 and inside))

    def response_started(self, ctx: dict) -> None:
        """The upstream began answering: the request's prefill is done and its cache entry
        exists, so it no longer counts as a request other requests are waiting on."""
        facts = ctx.get("facts")
        if facts is None or not facts.prefix_key:
            return
        with self._lock:
            flying = self.prefix_inflight.get(facts.prefix_key)
            if flying is not None:
                flying.pop(ctx.get("request_id"), None)

    def record_failure(self, ctx: dict, status: int, payload: dict | None = None,
                       error: str | None = None) -> None:
        """A request that produced no verdict (upstream error, cut-off stream) is a
        row too, so error rates exist and every other rate has an honest
        denominator (docs/DATA.md). Never fails the request."""
        err = (payload or {}).get("error") if isinstance(payload, dict) else None
        err = err if isinstance(err, dict) else {}
        # Gemini: Google's error carries no type; its `status` (INVALID_ARGUMENT, say) is the label, as on a stream.
        # Only Google's: Prefixwise's own error (_error: an upstream not reached, a body cut off or not JSON) has a
        # numeric status and keeps its type, prefixwise_proxy_error, as on every provider.
        google = err.get("status") if ctx.get("provider") == "gemini" else None
        kind = (error or (google if isinstance(google, str) and google else None) or err.get("type")
                or f"http_{status}")
        try:
            rec = self._record(ctx, status, [], error=str(kind)[:80])
        except Exception as exc:  # the request that could not be read may not be describable either
            print(f"prefixwise: failure for {ctx['request_id']} not recorded: {type(exc).__name__}",
                  file=sys.stderr, flush=True)
            return
        with self._lock:
            self._release_prefix(ctx)
            # Only a failure upstream (an error status, an error event, a stream or connection cut off) lets its
            # compaction summaries go. A 200 Prefixwise could not record (not_recorded) was answered: they stay seen.
            self._settle_summaries(ctx, answered=status < 400 and error == "not_recorded")
        entry = None
        try:
            entry = self.collector.ingest_failure(rec, **self._row_time(ctx))
        except Exception as exc:
            print(f"prefixwise: failure for {ctx['request_id']} not recorded: {type(exc).__name__}",
                  file=sys.stderr, flush=True)
        if self.spans is not None:
            if entry is None:  # the row never made it: still a span, from the same facts
                entry = LedgerEntry(session_id=rec.session_id, agent_id=rec.agent_id, provider=rec.provider,
                                    model=rec.model, cause=None, prompt_tokens=0, cached_tokens=0,
                                    avoidable_tokens=0, avoidable_cost=None, task_id=rec.task_id,
                                    request_id=rec.request_id, status=status, error=rec.error, api=rec.api,
                                    stream=rec.stream, latency_ms=rec.latency_ms, overhead_ms=rec.overhead_ms)
            self.spans.export(ctx, entry, payload if isinstance(payload, dict) else None,
                              default_session=self.default_session, upstream=self._span_upstream(ctx))

    # -- non-streaming ---------------------------------------------------------------

    def gemini_route(self, path: str) -> dict | None:
        """`gemini_route(path)` when the upstream is one of Google's Gemini hosts (`_gemini_upstream`), else
        None: a Gemini path to any other upstream (an OpenAI-compatible gateway, a mock) passes through
        unrecorded, as it always has."""
        found = gemini_route(path)
        return found if found is not None and not self.mock and self._gemini_upstream() else None

    def _gemini_upstream(self) -> bool:
        """The upstream a Gemini path is sent to (the one `target` picks for it) is a Google host that serves
        generateContent: generativelanguage.googleapis.com, aiplatform.googleapis.com or
        <location>-aiplatform.googleapis.com (engines.gemini_host)."""
        return gemini_host(self.upstreams.get("openai", self.upstream_url))

    def azure_route(self, path: str) -> dict | None:
        """`azure_route(path)` when the upstream for its provider is an Azure host, else None: an
        /openai/... or /anthropic/... path to any other upstream (Groq, DeepSeek, a gateway) is handled
        as it always was."""
        found = azure_route(path)
        return found if found is not None and self._azure_upstream(found["provider"]) else None

    def _warn_azure_pricing(self, rec) -> None:
        """An edge sending its records to a remote collector prints the three warnings of how an Azure
        record was priced, each once per deployment and under its own key kind, as the collector, which
        prices it, prints them too: the model declared behind a deployment is passed over for a different
        model the response names ("passed over"); it is priced in place of a response of its family that
        the table has no row for ("same family"); or it is priced for a response that echoes a deployment
        named like another row of the provider's (or names no model: "named like", #209). Each says what
        this version's pricing does with the edge's own table: the edge cannot tell which version the
        collector is, and an older one prices as its own version does."""
        deployment = rec.azure_deployment or rec.model
        priced, passed, substituted, misnamed = azure_priced_as(
            rec.model, rec.response_model, rec.azure_zone, rec.azure_model, self.collector.prices, rec.provider,
            deployment)
        if passed and self._azure_warned.first(("passed over", deployment)):
            print(azure_passed_over_warning(deployment, rec.azure_model, rec.response_model or rec.model),
                  file=sys.stderr)
        if substituted and self._azure_warned.first(("same family", deployment)):
            print(azure_substitution_warning(deployment, rec.response_model or rec.model, rec.azure_model,
                                             priced=self.collector.prices.rates_for(priced) is not None),
                  file=sys.stderr)
        if misnamed and self._azure_warned.first(("named like", deployment)):
            print(azure_misnamed_warning(deployment, misnamed, rec.azure_model,
                                         priced=self.collector.prices.rates_for(priced) is not None,
                                         named_priced=self.collector.prices.has_rate(misnamed)),
                  file=sys.stderr)

    def azure_pricing(self, deployment, provider: str, sent_model=None) -> dict:
        """{"azure_zone", "azure_model", "azure_deployment"} for an Azure deployment as
        PREFIXWISE_AZURE_DEPLOYMENTS declares it (its `*` entry for one not named), or {} when that
        changes no price: undeclared, or declared `global` with no model, which is priced at the
        Global rate as any request whose endpoint is not known (and so the record stays one an older
        collector reads). A declared model is kept only when its row is the provider's (Azure OpenAI to
        an OpenAI row, Foundry to an Anthropic one); one of the other provider's is dropped, with one
        warning per deployment. azure_deployment: the deployment, when it is not the model the request
        is recorded with (`sent_model`: the deployment path's URL names it, the body another), so the
        collector can tell a response that echoes the deployment's name."""
        declared = azure_declared(self.azure_deployments, deployment)
        if declared is None:
            return {}
        zone, model = declared
        row = self.collector.prices.row_of(model)[1] if model else None
        if row is not None and row.get("provider") not in (None, provider):
            if self._azure_warned.first(("provider", deployment)):
                print(f"prefixwise: {AZURE_SETTING}: the model declared for deployment {deployment!r} ({model}) is "
                      f"priced as {row.get('provider')}'s, and this deployment is called as {provider}'s: its "
                      "requests are priced by the model their response names, not the declared one", file=sys.stderr)
            model = None
        if zone == "global" and model is None:
            return {}
        out = {"azure_zone": zone, **({"azure_model": model} if model else {})}
        if deployment and sent_model and str(deployment) != str(sent_model):
            out["azure_deployment"] = str(deployment)
        return out

    def prepare_route(self, provider: str, body: dict, headers: dict[str, str] | None = None,
                      api: str = "chat", google: dict | None = None, azure: dict | None = None,
                      gemini: dict | None = None) -> dict:
        """prepare_safely(), for a request that came by one of Google Cloud's paths (`google_route`) or
        Azure's (`azure_route`), or to an Azure upstream, or by one of Gemini's (`gemini_route`), too.

        Gemini (generateContent, streamGenerateContent): the model is the URL's, and on Vertex AI the
        location too. The request is judged and recorded with that model (as the client named it), priced
        in that location, and forwarded as received to the same path: nothing added, no fix (only
        Prefixwise's own fields are removed). It streams by its path, not by its body.

        Vertex AI's rawPredict names the model and the location in its URL, not in the body: the
        request is judged and recorded with that model (as the client named it) and priced in that
        location, and forwarded as received, its own `model` and `stream` fields (or their absence)
        included, to the same path. A request to Anthropic's own endpoint on Google Cloud
        (claude.googleapis.com) is the Claude API's: handled as any /v1/messages request, sent to its path.

        Azure: forwarded as received (nothing added, no fix: Azure refuses fields some of its models
        do not take, prompt_cache_options among them), to the same path, and priced in the zone its
        deployment is declared in. The deployment is the URL's on /openai/deployments/<name>/..., which
        also stands for the model when the body names none; elsewhere it is the body's `model`."""
        if gemini is not None:
            judged = {**body, "model": gemini["model"]}  # (the body names no model: the URL does)
            ctx = self.prepare_safely("gemini", judged, headers, api=api, as_received=True)
            if "model" in body:
                ctx["forward_body"]["model"] = body["model"]
            else:
                ctx["forward_body"].pop("model", None)
            ctx["stream"] = gemini["stream"]
            if gemini.get("location"):
                ctx["vertex_location"] = vertex_location(gemini["location"])
            # (OpenTelemetry's GenAI registry: gcp.vertex_ai for aiplatform.googleapis.com, gcp.gemini for
            # generativelanguage.googleapis.com)
            ctx["genai_provider"] = "gcp.vertex_ai" if gemini.get("location") else "gcp.gemini"
            ctx["route"] = gemini
            return ctx
        if azure is not None and not self._azure_upstream(provider):
            azure = None  # an Azure path to another upstream: handled as on any upstream
        if google is None and azure is None and self._azure_upstream(provider):
            azure = {"kind": "azure", "path": None, "deployment": None}  # the client's own path, to an Azure host
        if azure is not None:
            deployment = azure.get("deployment")
            judged = {**body, "model": deployment} if deployment and not body.get("model") else body
            ctx = self.prepare_safely(provider, judged, headers, api=api, as_received=True)
            if judged is not body and "model" not in body:
                ctx["forward_body"].pop("model", None)
            ctx.update(self.azure_pricing(deployment or body.get("model"), provider, body.get("model") or deployment))
            ctx["route"] = azure
            return ctx
        if google is None:
            return self.prepare_safely(provider, body, headers, api=api)
        vertex = google["kind"] == "vertex"
        judged = {**body, "model": google["model"], "stream": google["stream"]} if vertex else body
        ctx = self.prepare_safely(provider, judged, headers, api=api, as_received=vertex)
        if vertex:
            forward = ctx["forward_body"]
            for key in ("model", "stream"):
                if key in body:
                    forward[key] = body[key]
                else:
                    forward.pop(key, None)
            ctx["vertex_location"] = vertex_location(google["location"])
        ctx["google"] = ctx["route"] = google
        return ctx

    def handle(self, provider: str, body: dict, headers: dict[str, str] | None = None,
               api: str = "chat", google: dict | None = None,
               azure: dict | None = None, gemini: dict | None = None) -> tuple[dict, LedgerEntry | None]:
        """Classify, forward, and record one non-streaming request.

        Returns (result, entry). result["status"] and result["response"]
        are the upstream status and payload, returned to the client
        unchanged. On an upstream error nothing is classified or
        recorded (no usage to score) and entry is None. google, azure, gemini: the request
        came by a Google Cloud path (`google_route`), an Azure one (`azure_route`) or a Gemini one
        (`PrefixwiseProxy.gemini_route`).
        """
        ctx = self.prepare_route(provider, body, headers, api=api, google=google, azure=azure, gemini=gemini)
        if ctx["stream"]:
            self.response_started(ctx)  # not sent at all: nothing in flight
            return {"request_id": ctx["request_id"], "status": 400, "cause": None,
                    "response": _error(400, "use handle_stream for stream=true")}, None
        self._upstream.headers = {}
        sent = time.perf_counter()
        route = {"route": ctx["route"]} if ctx.get("route") else {}  # (only when there is one)
        status, payload = self._forward(provider, ctx["forward_body"], ctx["request_id"],
                                        ctx["upstream_session_id"] or ctx["state_session"],
                                        ctx["headers"], api=api, **route)
        if status >= 400 and self._undo_rejected(ctx, status, payload):
            status, payload = self._forward(provider, ctx["forward_body"], ctx["request_id"],
                                            ctx["upstream_session_id"] or ctx["state_session"],
                                            ctx["headers"], api=api, **route)
            if status < 400:
                self._markers_were_refused(ctx)
        self.response_started(ctx)
        ctx["upstream_ms"] = (time.perf_counter() - sent) * 1000
        upstream_headers = getattr(self._upstream, "headers", {}) or {}
        if status >= 400:
            if self.engine_events is not None:
                self.engine_events.discard(ctx.get("engine_token"))
            self.record_failure(ctx, status, payload)
            return {"request_id": ctx["request_id"], "status": status, "cause": None,
                    "response": payload, "upstream_headers": upstream_headers}, None
        ctx.setdefault("upstream_headers", upstream_headers)  # (Gemini's service tier is read from them)
        result, entry = self.finalize_safely(ctx, status, payload)
        result["upstream_headers"] = upstream_headers
        return result, entry

    def _mock_payload(self, provider: str, model: str, request_id: str, session_id,
                      api: str = "chat", markers: bool = True, body: dict | None = None) -> dict:
        # Synthetic usage, shaped like a real cache with a breakpoint on the last block: 2,000
        # prompt tokens (so the OpenAI 1,024 minimum does not fire), all read when the session's
        # previous request on this model had the same tools and system prompt and its messages are
        # a prefix of these (a provider's cache serves everything the previous turn left in it),
        # else nothing read and, on Anthropic with cache_control, the whole prompt written.
        thread = thread_of(provider, body) if body is not None else None
        if thread is not None:  # a thread request: the conversation it stands for is what a cache holds
            full = None
            if thread.get("type") == "continue":
                bound = session_id[0] if isinstance(session_id, tuple) else None  # (a bound org's: collector.scoped)
                full = self.threads.expand(thread_id(bound, thread.get("previous_message_id") or ""), body)
            body = full[0] if full is not None else {k: v for k, v in body.items() if k != "thread"}
            markers = has_cache_breakpoint(body)
        with self._lock:  # the session's latest turn on this model (each model has its own cache)
            lanes = getattr(self.collector, "lane_threads", None)  # none on an edge: the mock never hits there
            lane = lanes.get((session_id, model)) if lanes is not None else None
            prev = lane.threads[lane.latest][0] if lane is not None and lane.latest is not None else None
        cached = 0
        if prev is not None and body is not None:
            try:
                fps = fingerprint_request(self.fingerprinter, body, provider)
                before, now = _blocks_by_role(prev.blocks), _blocks_by_role(fps)
                params = prompt_params(body, self.fingerprinter.hmac_key,
                                       responses=self._openai_responses(provider, api))
                # (The conversation as it was sent: what the previous turn cached of it, up to its last
                # breakpoint, must be what this turn sends: classifier.conversation_kept.)
                if params == prev.params and all(_role_unchanged(r, before.get(r, []), now.get(r, []))
                                                 for r in ("tools", "system", "system_dynamic")) \
                        and conversation_kept(prev.blocks, fps):
                    cached = 2000  # a changed prompt-affecting parameter (a cache salt, tool_choice) renders anew
            except Exception:  # noqa: BLE001 - a body that cannot be read still gets a mock answer (a miss)
                cached = 0
        write = 0
        if provider == "anthropic":  # as Anthropic bills: nothing without cache_control; a first write
            if not markers:
                cached = 0
            elif not cached or not getattr(prev, "has_breakpoint", True):  # the previous turn wrote nothing
                cached, write = 0, 2000
        call = None
        if self.mock_tool_calls and body is not None:
            # One tool call at a time: a turn that follows a tool call gets text, however the agent
            # rendered the result (a plain user message included), so the mock never drives a loop.
            with self._lock:
                last_was_call = self._mock_calls.get((session_id, model), False)
                call = None if last_was_call else _mock_tool_call(body, provider, api)
                self._mock_calls[(session_id, model)] = call is not None
                self._mock_calls.move_to_end((session_id, model))
                while len(self._mock_calls) > 10_000:
                    self._mock_calls.popitem(last=False)
        if self.mock_first_turn_delay and prev is None:
            time.sleep(self.mock_first_turn_delay)
        # Ids shaped like the real APIs' (msg_, resp_, chatcmpl-): diagnostics chaining checks them.
        rid = {"anthropic": "msg_", "responses": "resp_"}.get(
            provider if provider == "anthropic" else api, "chatcmpl-") + request_id[:8]
        call_id = "call_mock" + request_id[:8]
        if provider == "anthropic":
            content = ([{"type": "tool_use", "id": "toolu_mock" + request_id[:8], "name": call[0], "input": call[1]}]
                       if call else [{"type": "text", "text": "[prefixwise mock]"}])
            return {"id": rid, "type": "message", "role": "assistant", "model": model,
                    "content": content, "stop_reason": "tool_use" if call else "end_turn",
                    "usage": {"input_tokens": 2000 - cached - write, "cache_read_input_tokens": cached,
                              "cache_creation_input_tokens": write, "output_tokens": 1}}
        if api == "responses":
            item = ({"type": "function_call", "id": "fc_mock" + request_id[:8], "call_id": call_id,
                     "name": call[0], "arguments": json.dumps(call[1]), "status": "completed"} if call else
                    {"type": "message", "role": "assistant", "status": "completed",
                     "content": [{"type": "output_text", "text": "[prefixwise mock]", "annotations": []}]})
            return {"id": rid, "object": "response", "status": "completed", "model": model,
                    "output": [item],
                    "usage": {"input_tokens": 2000, "input_tokens_details": {"cached_tokens": cached},
                              "output_tokens": 1, "total_tokens": 2001}}
        message = ({"role": "assistant", "content": None,
                    "tool_calls": [{"id": call_id, "type": "function",
                                    "function": {"name": call[0], "arguments": json.dumps(call[1])}}]} if call else
                   {"role": "assistant", "content": "[prefixwise mock]"})
        return {"id": rid, "object": "chat.completion", "model": model,
                "choices": [{"index": 0, "finish_reason": "tool_calls" if call else "stop", "message": message}],
                "usage": {"prompt_tokens": 2000, "completion_tokens": 1, "total_tokens": 2001,
                          "prompt_tokens_details": {"cached_tokens": cached}}}

    def _passed(self, client_headers: dict, provider: str, google: bool = False, azure: bool = False) -> dict:
        """The client's headers that go upstream: the client's own credentials, versions, session and
        routing keys, trace context (PASSTHROUGH_HEADERS, PASSTHROUGH_PREFIXES, PREFIXWISE_PASS_HEADERS),
        and, to a self-hosted engine only, what a router hashes when there is no routing key. To an
        Azure upstream, the client's `api-key` too (Azure's key header); elsewhere only when
        PREFIXWISE_PASS_HEADERS names it."""
        extra = self.pass_headers
        engine = self.engine_for(provider) is not None
        passed = {k: v for k, v in client_headers.items()
                  if (k in PASSTHROUGH_HEADERS or k.startswith(PASSTHROUGH_PREFIXES) or k in extra
                      or (engine and (k in ENGINE_ONLY_HEADERS or k in DYNAMO_SESSION_HEADERS
                                     or k.startswith(ENGINE_ONLY_PREFIXES))) or (google and k.startswith("x-goog-"))
                      or (azure and k == "api-key"))}
        if google:  # Google authenticates the client's Google token: an Anthropic key never goes there
            passed.pop("x-api-key", None)
        if "cookie" in passed:  # cookies named pw_ (or __Host-pw_, __Secure-pw_) are Prefixwise's own: never forwarded
            kept = "; ".join(c.strip() for c in passed["cookie"].split(";")
                             if c.strip() and not RESERVED_COOKIE.match(c.strip()))
            if kept:
                passed["cookie"] = kept
            else:
                passed.pop("cookie")
        return passed

    def _azure_auth(self, headers: dict) -> None:
        """To an Azure upstream, PREFIXWISE_API_KEY is the user's Azure key: when it is set it replaces the
        client's credentials (as it does on every upstream), sent as `api-key`, the header Azure OpenAI's
        v1 and deployment paths and Claude in Foundry all take. Unset, the client's own go as sent."""
        if self.api_key:
            for name in ("authorization", "x-api-key", "api-key"):
                headers.pop(name, None)
            headers["api-key"] = self.api_key

    def _upstream_request(self, provider: str, body: dict, request_id: str, session_id: str,
                          client_headers: dict[str, str], api: str = "chat",
                          route: dict | None = None) -> urllib.request.Request:
        # Google Cloud takes the client's own Google token (Authorization), never an Anthropic key,
        # and the client's x-goog-* headers (a quota project, for one) with it.
        kind = (route or {}).get("kind")
        # (a Gemini route is only taken for a Google host, and its client's own key or token is what Google reads)
        google = kind in ("vertex", "managed", "gemini") or provider == "gemini" or self._google_upstream(provider)
        azure = self._azure_upstream(provider)  # an Azure route exists only for an Azure upstream
        headers = self._passed(client_headers, provider, google, azure)
        # No x-session-id of Prefixwise's own: a router with session affinity routes on it, and a
        # value Prefixwise invented ("default" for traffic with no session) would put every session
        # on one key. The client's own, if it sent one, is in PASSTHROUGH_HEADERS.
        headers.update({"content-type": "application/json", "x-request-id": request_id})
        if azure:
            self._azure_auth(headers)
            if provider == "anthropic":
                headers.setdefault("anthropic-version", ANTHROPIC_VERSION)
        elif provider == "anthropic":
            if self.api_key and not google:
                headers["x-api-key"] = self.api_key
                headers.pop("authorization", None)
            if kind != "vertex":  # Vertex AI's version is in the body
                headers.setdefault("anthropic-version", ANTHROPIC_VERSION)
        elif provider == "gemini":
            pass  # the client's x-goog-api-key, ?key= or Authorization: Bearer, as sent; never PREFIXWISE_API_KEY
        elif self.api_key and not google:
            headers["authorization"] = f"Bearer {self.api_key}"
        path = ((route or {}).get("path") or ("/v1/messages" if provider == "anthropic"
                                              else "/v1/responses" if api == "responses" else "/v1/chat/completions"))
        query = client_headers.get(QUERY_KEY)
        if query:  # e.g. Anthropic SDK's ?beta=true: forwarded as the client sent it
            path += "?" + query
        return urllib.request.Request(self.target(provider, path), method="POST",
                                      data=json.dumps(body).encode(), headers=headers)

    def _google_upstream(self, provider: str) -> bool:
        """This provider's upstream is a Google API (claude.googleapis.com, *-aiplatform.googleapis.com):
        it authenticates the client's Google token, so Prefixwise's own key is never put in its place."""
        key = "anthropic" if provider == "anthropic" else "openai"
        return host_in(self.upstreams.get(key, self.upstream_url), ("googleapis.com",))

    def _azure_usage_documented(self, ctx: dict) -> bool:
        """An Azure Chat Completions stream whose URL, as it goes to Azure, is one Azure documents
        stream_options for (`azure_documents_usage`)."""
        route = ctx.get("route") or {}
        url = self.target(ctx["provider"], route.get("path") or "/v1/chat/completions")
        return azure_documents_usage(urllib.parse.urlsplit(url).path, (ctx.get("headers") or {}).get(QUERY_KEY) or "")

    def _azure_upstream(self, provider: str) -> bool:
        """This provider's upstream is an Azure OpenAI or Foundry resource (*.openai.azure.com,
        *.services.ai.azure.com, *.cognitiveservices.azure.com, and their .azure.us and .azure.cn
        forms): only then are Azure's paths recorded, bodies forwarded as received, requests priced in
        the deployment's declared zone and the client's api-key passed (`azure_route`, `_azure_auth`)."""
        key = "anthropic" if provider == "anthropic" else "openai"
        return azure_host(self.upstreams.get(key, self.upstream_url))

    def _span_upstream(self, ctx: dict) -> str | None:
        """The upstream base URL a request went to, for span attributes; None in mock mode."""
        if self.mock:
            return None
        key = "anthropic" if ctx.get("provider") == "anthropic" else "openai"
        return self.upstreams.get(key, self.upstream_url) or None

    def _takes_session_id(self, provider: str) -> bool:
        """Does this provider's upstream read a body session_id as its own field? OpenRouter does
        (sticky routing to the provider that holds the conversation's cache); most hosted APIs
        reject unknown fields. PREFIXWISE_FORWARD_SESSION_ID=1 says yes for another gateway."""
        if os.environ.get("PREFIXWISE_FORWARD_SESSION_ID") == "1":
            return True
        key = "anthropic" if provider == "anthropic" else "openai"
        host = urllib.parse.urlsplit(self.upstreams.get(key, self.upstream_url) or "").hostname or ""
        return host == "openrouter.ai" or host.endswith(".openrouter.ai")

    def target(self, provider: str, path: str) -> str:
        """The upstream URL for a request path like /v1/chat/completions."""
        key = "anthropic" if provider == "anthropic" else "openai"
        base = self.upstreams.get(key, self.upstream_url)
        # A base that already ends in /v1 (DeepSeek, Tencent TokenHub, Together and most OpenAI-compatible
        # APIs document theirs that way) takes the path without its own /v1, never /v1/v1/...
        if (key in self.versioned or base.rstrip("/").endswith("/v1")) and path.startswith("/v1/"):
            path = path[3:]
        # Scheme, host and port are the base's, whatever the path (serve refuses a request-target that is
        # not origin-form before this; an embedder of this class may not): otherwise nothing is sent.
        try:
            return nofollow.join(base, path)
        except nofollow.OffBase as exc:
            raise ClientError(str(exc)) from None

    def passthrough(self, method: str, raw_path: str, body: bytes | None,
                    client_headers: dict[str, str]) -> tuple[int, str, bytes]:
        """See _passthrough; relayed headers land in self._upstream.headers."""
        self._upstream.headers = {}
        return self._passthrough(method, raw_path, body, client_headers)

    def _passthrough(self, method: str, raw_path: str, body: bytes | None,
                     client_headers: dict[str, str]) -> tuple[int, str, bytes]:
        """Forward a request Prefixwise does not analyse (GET /v1/models,
        count_tokens, ...) to the upstream unchanged. Nothing is recorded.
        Returns (status, content type, body)."""
        if self.mock:
            return 404, "application/json", json.dumps(_error(
                404, f"{scrub_url_keys(raw_path)} is not available in mock mode (no upstream)")).encode()
        on_google = _GOOGLE_PROJECT_PATH.match(raw_path) is not None  # a Google Cloud path (count-tokens, ...)
        vertex = on_google and "/publishers/" in raw_path.partition("?")[0]
        anthropic = raw_path.startswith("/v1/messages") or "anthropic-version" in client_headers \
            or "x-api-key" in client_headers or on_google \
            or (raw_path.startswith("/anthropic/") and self._azure_upstream("anthropic"))  # Claude in Foundry
        provider = "anthropic" if anthropic else "openai"
        google = on_google or self._google_upstream(provider)
        azure = self._azure_upstream(provider)
        headers = self._passed(client_headers, provider, google, azure)
        if body:
            headers["content-type"] = client_headers.get("content-type", "application/json")
        if azure:
            self._azure_auth(headers)
        elif self.api_key and not google:
            if anthropic:
                headers["x-api-key"] = self.api_key
                headers.pop("authorization", None)
            else:
                headers["authorization"] = f"Bearer {self.api_key}"
        if anthropic and not vertex:
            headers.setdefault("anthropic-version", ANTHROPIC_VERSION)
        try:
            url = self.target(provider, raw_path)
        except ClientError as exc:
            return 400, "application/json", json.dumps(_error(400, str(exc))).encode()
        req = urllib.request.Request(url, method=method, data=body or None, headers=headers)
        try:
            with nofollow.urlopen(req, timeout=UPSTREAM_TIMEOUT) as resp:
                self._upstream.headers = relay_headers(resp.headers)
                return resp.status, resp.headers.get("Content-Type", "application/json"), resp.read()
        except urllib.error.HTTPError as exc:
            self._upstream.headers = relay_error_headers(exc)
            note = nofollow.redirect_note(exc)
            if note:
                return 502, "application/json", json.dumps(_error(502, note)).encode()
            return exc.code, exc.headers.get("Content-Type", "application/json"), exc.read() or b""
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return 502, "application/json", json.dumps(_error(502, f"upstream unreachable: {exc}")).encode()
        except http.client.HTTPException as exc:
            return 502, "application/json", json.dumps(
                _error(502, f"upstream broke off its response: {type(exc).__name__}")).encode()

    def _undo_rejected(self, ctx: dict, status: int, payload) -> bool:
        """The upstream rejected a field Prefixwise added (a gateway or compatible server
        that refuses unknown fields): put the client's request back as it was, and stop
        adding that field for this provider once it is rejected twice. True if the request
        should be sent again. Prefixwise must never turn a working request into an error."""
        injected = ctx.get("injected") or {}
        if status not in (400, 422) or not (injected or ctx.get("unmarked_body") is not None):
            return False
        text = (payload if isinstance(payload, str) else json.dumps(payload)).lower()
        undone = False
        if ctx.get("unmarked_body") is not None:
            # Any rejection of a request that carries placed markers: resend it as the client sent it,
            # whether or not the error names cache_control (a gateway may say only "extra inputs are not
            # permitted"). The markers sit inside blocks, so they are undone as a whole. Whether they
            # were the reason is known only when the resend succeeds (_markers_were_refused).
            undone = ctx["marker_retry"] = True
            ctx["forward_body"], ctx["unmarked_body"] = ctx["unmarked_body"], None
            ctx["fixes_applied"] = [f for f in ctx.get("fixes_applied") or [] if f != "auto_breakpoints"]
            old = ctx["facts"]
            facts = body_facts(ctx["provider"], ctx["forward_body"], model=old.model,
                               credential=ctx.get("credential", ""), hmac_key=self.fingerprinter.hmac_key)
            for name in ("sent_at", "fanout_age", "shared_age", "shared_write_pos", "volatile_shared_age",
                         "volatile_shared_wrote", "volatile_shared_kind", "session_unprotected",
                         "no_prefix_cache"):
                setattr(facts, name, getattr(old, name))
            ctx["facts"] = facts
        # fields Prefixwise added that the error names go in the same pass: there is one resend
        rejected = [f for f in injected if any(name in text for name in (f, *_INNER_KEYS.get(f, ())))]
        for field in rejected:
            original = injected.pop(field)
            if original is _MISSING:
                ctx["forward_body"].pop(field, None)
            else:
                ctx["forward_body"][field] = original
            key = (ctx["provider"], field)
            with self._lock:
                self._rejections[key] = n = self._rejections.get(key, 0) + 1
                if n >= 2:  # twice: the upstream does not take it (once could be a bad id)
                    self.rejected_fields.add(key)
            if n == 2:
                print(f"prefixwise: the {ctx['provider']} upstream rejects the `{field}` field Prefixwise adds "
                      "or passes on; requests are resent without it, and it is no longer sent", file=sys.stderr)
            if field in ("session_id", "vllm_xargs") and self.engine_events is not None:
                self.engine_events.discard(ctx.get("engine_token"))
                ctx["engine_token"] = None
            if field == "vllm_xargs" and ctx.get("dynamo_header_added"):  # no claim: no pinned session either
                ctx["headers"].pop("x-dynamo-session-id", None)
            if field == "prompt_cache_key":  # the cache_key fix did not reach the provider
                ctx["fixes_applied"] = [f for f in ctx.get("fixes_applied") or [] if f != "cache_key"]
                if ctx.get("facts") is not None:  # the record says what was sent: no key (or the client's)
                    key = ctx["forward_body"].get("prompt_cache_key")
                    ctx["facts"].cache_key = cache_key_digest(key, self.fingerprinter.hmac_key)
        return undone or bool(rejected)

    def _markers_were_refused(self, ctx: dict) -> None:
        """The resend without the placed markers went through, so the markers were what the upstream
        refused: count it, and after the second stop placing them for this provider."""
        if not ctx.pop("marker_retry", False):
            return
        key = (ctx["provider"], "auto_breakpoints")
        with self._lock:
            self._rejections[key] = n = self._rejections.get(key, 0) + 1
            if n >= 2:
                self.rejected_fields.add(key)
        if n == 2:
            print(f"prefixwise: the {ctx['provider']} upstream rejects the cache_control markers "
                  "auto_breakpoints adds; requests are resent without them, and they are no longer added",
                  file=sys.stderr)

    @staticmethod
    def _http_error(exc: urllib.error.HTTPError) -> tuple[int, dict]:
        note = nofollow.redirect_note(exc)
        if note:
            return 502, _error(502, note)
        raw = exc.read() or b""
        try:
            return exc.code, json.loads(raw)
        except ValueError:
            return exc.code, _error(exc.code, raw.decode("utf-8", "replace")[:2000])

    def _forward(self, provider: str, body: dict, request_id: str, session_id: str,
                 client_headers: dict[str, str], api: str = "chat",
                 route: dict | None = None) -> tuple[int, dict]:
        """Send to the upstream. Returns (status, payload); never raises
        for upstream errors, so the client gets the upstream's own error."""
        if self.mock:
            # Vertex AI: in the URL; an Azure deployment path: the body's, else the deployment
            model = (route or {}).get("model") or body.get("model") or (route or {}).get("deployment") or "unknown"
            return 200, self._mock_payload(provider, str(model),
                                           request_id, session_id, api, has_cache_breakpoint(body), body)
        req = self._upstream_request(provider, body, request_id, session_id, client_headers, api, route)
        try:
            with nofollow.urlopen(req, timeout=UPSTREAM_TIMEOUT) as resp:
                self._upstream.headers = relay_headers(resp.headers)
                return resp.status, json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as exc:
            self._upstream.headers = relay_error_headers(exc)
            return self._http_error(exc)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return 502, _error(502, f"upstream unreachable: {exc}")
        except http.client.HTTPException as exc:  # died mid-body, or answered something that is not HTTP
            return 502, _error(502, f"upstream broke off its response: {type(exc).__name__}")
        except ValueError:
            return 502, _error(502, "upstream returned a non-JSON body")

    # -- streaming -------------------------------------------------------------------

    def open_stream(self, ctx: dict):
        """Open a streaming upstream request.

        Returns (status, lines, accumulator, error_payload). On success
        lines is an iterator of raw SSE lines to relay; on failure lines
        is None and error_payload is the upstream (or proxy) error.
        """
        provider, fwd, api = ctx["provider"], ctx["forward_body"], ctx.get("api", "chat")
        injected = False
        if (provider not in ("anthropic", "gemini") and api != "responses"  # Responses always report usage
                and not ctx.get("bare")  # forwarded as received: nothing added
                and (provider, "stream_options") not in self.rejected_fields
                # Azure: only where Azure documents the field (azure_usage_documented)
                and ((ctx.get("route") or {}).get("kind") != "azure" or self._azure_usage_documented(ctx))):
            given_opts = fwd.get("stream_options")
            # (a stream_options that is not an object is the client's to have refused: nothing is added)
            opts = dict(given_opts or {}) if given_opts is None or isinstance(given_opts, dict) else {"include_usage": True}
            if not opts.get("include_usage"):
                ctx.setdefault("injected", {}).setdefault("stream_options", fwd.get("stream_options", _MISSING))
                opts["include_usage"] = True
                fwd["stream_options"] = opts
                injected = True
        keep = ctx.get("thread") is not None  # a thread's reply is part of its conversation
        acc = StreamAccumulator(provider, suppress_usage_chunk=injected, api=api, keep_content=keep)
        if self.mock:
            return 200, iter(self._mock_stream(ctx)), acc, None
        for attempt in (1, 2):
            req = self._upstream_request(provider, ctx["forward_body"], ctx["request_id"],
                                         ctx["upstream_session_id"] or ctx["state_session"],
                                         ctx["headers"], api, ctx.get("route"))
            try:
                resp = nofollow.urlopen(req, timeout=UPSTREAM_TIMEOUT)
                ctx["upstream_headers"] = relay_headers(resp.headers)
                self.response_started(ctx)
                if attempt == 2:
                    self._markers_were_refused(ctx)
                break
            except urllib.error.HTTPError as exc:
                ctx["upstream_headers"] = relay_error_headers(exc)
                status, payload = self._http_error(exc)
                if attempt == 1 and self._undo_rejected(ctx, status, payload):
                    if "stream_options" not in (ctx.get("injected") or {}):
                        acc = StreamAccumulator(provider, suppress_usage_chunk=False, api=api, keep_content=keep)
                    continue
                return status, None, acc, payload
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                return 502, None, acc, _error(502, f"upstream unreachable: {exc}")
            except http.client.HTTPException as exc:
                return 502, None, acc, _error(502, f"upstream broke off its response: {type(exc).__name__}")
        ctx["upstream_content_type"] = resp.headers.get("Content-Type") or ""

        def lines():
            with resp:
                while True:
                    line = resp.readline()
                    if not line:
                        return
                    yield line
        return resp.status, lines(), acc, None

    def _mock_stream(self, ctx: dict) -> list[bytes]:
        payload = self._mock_payload(ctx["provider"], ctx["model"], ctx["request_id"],
                                     ctx["state_session"], ctx.get("api", "chat"),
                                     has_cache_breakpoint(ctx.get("forward_body") or ctx["body"]),
                                     ctx.get("forward_body") or ctx["body"])
        def ev(obj, name=None):  # one list item per line, as readline() yields them
            head = [f"event: {name}\n".encode()] if name else []
            return head + [b"data: " + json.dumps(obj).encode() + b"\n", b"\n"]
        if ctx["provider"] == "anthropic":
            u = payload["usage"]
            block = payload["content"][0]
            start = {"type": "message_start", "message": {
                "id": payload["id"], "type": "message", "role": "assistant", "model": ctx["model"],
                "content": [], "usage": {**u, "output_tokens": 0}}}
            out = ev(start, "message_start")
            if block["type"] == "tool_use":
                out += ev({"type": "content_block_start", "index": 0,
                           "content_block": {**block, "input": {}}}, "content_block_start")
                out += ev({"type": "content_block_delta", "index": 0,
                           "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}},
                          "content_block_delta")
            else:
                out += ev({"type": "content_block_start", "index": 0,
                           "content_block": {"type": "text", "text": ""}}, "content_block_start")
                out += ev({"type": "content_block_delta", "index": 0,
                           "delta": {"type": "text_delta", "text": "[prefixwise mock]"}}, "content_block_delta")
            out += ev({"type": "content_block_stop", "index": 0}, "content_block_stop")
            out += ev({"type": "message_delta", "delta": {"stop_reason": payload["stop_reason"]},
                       "usage": {"output_tokens": u["output_tokens"]}}, "message_delta")
            return out + ev({"type": "message_stop"}, "message_stop")
        if ctx.get("api") == "responses":
            # The full event sequence SDKs expect: item and part opened, text
            # delta, then every done event, then response.completed.
            created = {**payload, "status": "in_progress", "output": [], "usage": None}
            item = payload["output"][0]
            if item["type"] == "function_call":
                ids = {"item_id": item["id"], "output_index": 0}
                seq = [("response.created", {"response": created}),
                       ("response.in_progress", {"response": created}),
                       ("response.output_item.added", {"output_index": 0,
                                                       "item": {**item, "status": "in_progress", "arguments": ""}}),
                       ("response.function_call_arguments.delta", {**ids, "delta": item["arguments"]}),
                       ("response.function_call_arguments.done", {**ids, "arguments": item["arguments"]}),
                       ("response.output_item.done", {"output_index": 0, "item": item}),
                       ("response.completed", {"response": payload})]
            else:
                item = {**item, "id": "msg_mock"}
                part = item["content"][0]
                text = part["text"]
                seq = [("response.created", {"response": created}),
                       ("response.in_progress", {"response": created}),
                       ("response.output_item.added", {"output_index": 0,
                                                       "item": {**item, "status": "in_progress", "content": []}}),
                       ("response.content_part.added", {"item_id": "msg_mock", "output_index": 0,
                                                        "content_index": 0, "part": {**part, "text": ""}}),
                       ("response.output_text.delta", {"item_id": "msg_mock", "output_index": 0,
                                                       "content_index": 0, "delta": text}),
                       ("response.output_text.done", {"item_id": "msg_mock", "output_index": 0,
                                                      "content_index": 0, "text": text}),
                       ("response.content_part.done", {"item_id": "msg_mock", "output_index": 0,
                                                       "content_index": 0, "part": part}),
                       ("response.output_item.done", {"output_index": 0, "item": item}),
                       ("response.completed", {"response": {**payload, "output": [item]}})]
            out = []
            for i, (name, data) in enumerate(seq):
                out += ev({"type": name, "sequence_number": i, **data}, name)
            return out
        base = {"id": payload["id"], "object": "chat.completion.chunk", "model": ctx["model"]}
        choice = payload["choices"][0]
        if choice["finish_reason"] == "tool_calls":
            call = choice["message"]["tool_calls"][0]
            out = ev({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": None,
                                                                 "tool_calls": [{"index": 0, **call}]}}]})
        else:
            out = ev({**base, "choices": [{"index": 0, "delta": {"role": "assistant",
                                                                 "content": "[prefixwise mock]"}}]})
        out += ev({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]})
        if (ctx["forward_body"].get("stream_options") or {}).get("include_usage"):
            out += ev({**base, "choices": [], "usage": payload["usage"]})
        return out + [b"data: [DONE]\n", b"\n"]


MAX_BODY_BYTES = int(os.environ.get("PREFIXWISE_MAX_BODY_BYTES", str(32 * 1024 * 1024)))
# A request body must arrive within BODY_SECONDS, plus a second for each MIN_BODY_BYTES_PER_SECOND bytes received
# (32 MiB at the default rate: about 9 minutes), however the client spaces its bytes: a caller with a valid key cannot
# hold a connection by sending its body slowly. A connection that falls behind is closed.
BODY_SECONDS = float(os.environ.get("PREFIXWISE_BODY_SECONDS", "30"))
MIN_BODY_BYTES_PER_SECOND = float(os.environ.get("PREFIXWISE_MIN_BODY_BYTES_PER_SECOND", "65536"))


class _TimedBody:
    """A request's body stream with a deadline that grows with what has arrived (BODY_SECONDS, plus a second per
    MIN_BODY_BYTES_PER_SECOND bytes). Each read waits at most until the deadline; past it, TimeoutError (an OSError:
    the connection is closed, as for a client that stalls). Reads take what one receive gives, so a client cannot
    stretch one read by trickling bytes into it."""

    def __init__(self, rfile, conn, seconds: float = BODY_SECONDS, rate: float = MIN_BODY_BYTES_PER_SECOND):
        self._rfile, self._conn = rfile, conn
        self._start, self._seconds, self._rate = time.monotonic(), seconds, rate
        self._got = 0

    def _arm(self) -> None:
        allowed = self._seconds + (self._got / self._rate if self._rate > 0 else math.inf)
        left = self._start + allowed - time.monotonic()
        if left <= 0:
            raise TimeoutError("the request body arrived too slowly")
        if left != math.inf:
            self._conn.settimeout(min(left, CLIENT_TIMEOUT))

    def read(self, n: int) -> bytes:
        parts, want = [], n
        while want > 0:
            self._arm()
            chunk = self._rfile.read1(min(want, 65536))
            if not chunk:
                break
            self._got += len(chunk)
            parts.append(chunk)
            want -= len(chunk)
        return b"".join(parts)

    def readline(self, limit: int) -> bytes:
        out = bytearray()
        while len(out) < limit:
            self._arm()
            buffered = self._rfile.peek(1)  # (at most one receive when nothing is buffered)
            if not buffered:
                break
            end = buffered.find(b"\n", 0, limit - len(out))
            take = end + 1 if end >= 0 else min(len(buffered), limit - len(out))
            out += self._rfile.read(take)  # (already buffered: never waits)
            self._got += take
            if end >= 0:
                break
        return bytes(out)


class _Uploads:
    """Request bodies being received, per key (MAX_UPLOADS_PER_KEY)."""

    def __init__(self, cap: int):
        self.cap = cap
        self._lock = threading.Lock()
        self._by_key: dict[str, int] = {}
        self.refused = 0

    def enter(self, key: str) -> bool:
        with self._lock:
            n = self._by_key.get(key, 0)
            if self.cap > 0 and n >= self.cap:
                self.refused += 1
                return False
            self._by_key[key] = n + 1
            return True

    def leave(self, key: str) -> None:
        with self._lock:
            n = self._by_key.get(key, 0) - 1
            if n > 0:
                self._by_key[key] = n
            else:
                self._by_key.pop(key, None)


MAX_ID_CHARS = 256  # session / agent / task ids: labels, not payloads


class ClientError(ValueError):
    """A request the proxy refuses: answered 400, never a dropped connection."""


class BodyTooLarge(ClientError):
    """A request body over MAX_BODY_BYTES: answered 413."""


_CHUNK_SIZE = re.compile(rb"[0-9A-Fa-f]{1,16}")


def _read_chunked(rfile, limit: int) -> bytes:
    """A Transfer-Encoding: chunked request body (RFC 9112 section 7.1): a hex size line (extensions
    after ';' ignored), the chunk and its CRLF, repeated until a zero-size chunk, then trailer lines
    up to a blank line. Malformed framing is a ClientError; more than `limit` bytes is BodyTooLarge,
    raised before the chunk that would pass it is read. Chunks are kept as read and joined once, so
    the peak is about twice the body."""
    parts, total = [], 0
    while True:
        line = rfile.readline(1024)
        if not line.endswith(b"\n"):
            raise ClientError("malformed chunked body: bad chunk size line")
        field = line.split(b";", 1)[0].strip()
        if not _CHUNK_SIZE.fullmatch(field):
            raise ClientError("malformed chunked body: chunk size is not hexadecimal")
        size = int(field, 16)
        if size == 0:
            break
        if total + size > limit:
            raise BodyTooLarge(f"body larger than {limit} bytes")
        data = rfile.read(size)
        if len(data) != size:
            raise ClientError("malformed chunked body: truncated chunk")
        parts.append(data)
        total += size
        if rfile.readline(1024).strip():
            raise ClientError("malformed chunked body: missing CRLF after a chunk")
    for _ in range(100):  # trailers, then the blank line that ends the body
        line = rfile.readline(8192)
        if not line or not line.strip():
            break
    return b"".join(parts)


def validate_body(body: dict) -> None:
    """Shape checks for the fields Prefixwise reads. A malformed request
    gets a 400 naming the field, instead of crashing a handler thread."""
    for key in ("messages", "tools"):
        if key in body and not isinstance(body[key], list):
            raise ClientError(f"'{key}' must be a list")
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            raise ClientError("every item in 'messages' must be an object")
    for t in body.get("tools") or []:
        if not isinstance(t, dict):
            raise ClientError("every item in 'tools' must be an object")
    inp = body.get("input")
    if inp is not None and not isinstance(inp, (str, list)):
        raise ClientError("'input' must be a string or a list")
    if isinstance(inp, list) and not all(isinstance(i, dict) for i in inp):
        raise ClientError("every item in 'input' must be an object")
    for key in ("session_id", "agent_id", "task_id"):
        if key in body and body[key] is not None and len(str(body[key])) > MAX_ID_CHARS:
            raise ClientError(f"'{key}' is longer than {MAX_ID_CHARS} characters")


# Endpoints Prefixwise classifies. Clients disagree on whether the base URL
# includes /v1 (dogfood 2026-11-06: opencode posted to /messages), so the
# bare forms are accepted too.
CLASSIFIED_PATHS = ("/v1/chat/completions", "/v1/responses", "/v1/messages")
_ALIASES = {p[len("/v1"):]: p for p in CLASSIFIED_PATHS}
LOCAL_PATHS = ("/health", "/ledger", "/tasks")
QUERY_KEY = "x-prefixwise-internal-query"  # carries the client's query string to the forwarder
# Carries the org a caller's key is bound to (prefixwise.auth) into the pipeline: its conversation state is then that
# org's own. Set by the server alone (a client's is dropped), never forwarded.
ORG_BOUND_KEY = "x-prefixwise-internal-org-bound"


# Google Cloud's two ways to Claude, as a client pointed at the proxy sends them. Vertex AI (Google
# managed): rawPredict and streamRawPredict, with the location and the model in the URL and Anthropic's
# Messages body otherwise. Claude Models on Google Cloud (Anthropic managed, claude.googleapis.com): the
# Claude API under a project and workspace. Each is forwarded to the same path on the upstream.
_GOOGLE_PROJECT_PATH = re.compile(r"/v1[a-z0-9]*/projects/")
_VERTEX_PATH = re.compile(r"/v1[a-z0-9]*/projects/[^/]+/locations/(?P<location>[^/]+)/publishers/anthropic/models/"
                          r"(?P<model>[^/:]+):(?P<method>rawPredict|streamRawPredict)")
_GOOGLE_MANAGED_PATH = re.compile(r"/v1/projects/[^/]+/locations/[^/]+/workspaces/[^/]+/invoke/v1/messages")


def google_route(path: str) -> dict | None:
    """The Google Cloud path a request came by (its query string removed), or None: {"kind": "vertex",
    "path", "location", "model", "stream"} for Vertex AI's rawPredict / streamRawPredict (count-tokens,
    which shares the form, is not a message and passes through), {"kind": "managed", "path"} for the
    Messages API of Anthropic's own endpoint on Google Cloud."""
    m = _VERTEX_PATH.fullmatch(path)
    if m:
        model = urllib.parse.unquote(m.group("model"))
        if model == "count-tokens":
            return None
        return {"kind": "vertex", "path": path, "location": urllib.parse.unquote(m.group("location")),
                "model": model, "stream": m.group("method") == "streamRawPredict"}
    if _GOOGLE_MANAGED_PATH.fullmatch(path):
        return {"kind": "managed", "path": path}
    return None


# Gemini's own API (generateContent), as a client pointed at the proxy sends it: the Gemini API
# (/v1beta/models/<model>:generateContent, :streamGenerateContent?alt=sse, and the same under /v1) and Vertex AI
# (/v1/projects/<p>/locations/<l>/publishers/google/models/<model>:generateContent and :streamGenerateContent; the
# google-genai SDK sends /v1beta1/...). Recorded only to a Google host (PrefixwiseProxy.gemini_route). countTokens,
# embedContent, cachedContents, files and Gemini's other paths do not match and pass through unrecorded.
_GEMINI_API_PATH = re.compile(r"/v1(?:beta|alpha)?/models/(?P<model>[^/:]+):(?P<method>generateContent|streamGenerateContent)")
_GEMINI_VERTEX_PATH = re.compile(r"/v1(?:beta1)?/projects/[^/]+/locations/(?P<location>[^/]+)/publishers/google/models/"
                                 r"(?P<model>[^/:]+):(?P<method>generateContent|streamGenerateContent)")


def gemini_route(path: str) -> dict | None:
    """The Gemini path a request came by (its query string removed), or None: {"kind": "gemini", "path",
    "model", "location" (Vertex AI's; None on the Gemini API), "stream"}. Whether it is recorded also
    depends on the upstream (PrefixwiseProxy.gemini_route)."""
    m = _GEMINI_VERTEX_PATH.fullmatch(path) or _GEMINI_API_PATH.fullmatch(path)
    if not m:
        return None
    location = m.groupdict().get("location")
    return {"kind": "gemini", "path": path, "model": urllib.parse.unquote(m.group("model")),
            "location": urllib.parse.unquote(location) if location else None,
            "stream": m.group("method") == "streamGenerateContent"}


def gemini_query_key(query: str | None) -> str | None:
    """The Gemini API key a client put in its URL (`?key=`), or None."""
    if not query:
        return None
    try:
        values = urllib.parse.parse_qs(query, keep_blank_values=True).get("key")
    except ValueError:
        return None
    return values[-1] if values else None


_URL_KEY = re.compile(r"([?&;](?:key|api_key|apikey|api-key)=)[^&#\s'\"]*", re.IGNORECASE)


def scrub_url_keys(text) -> str:
    """Text that may hold a URL (a request path, an error) with any key in a query string (`?key=`, the
    Gemini API's) replaced by `...`: a key never reaches Prefixwise's logs, errors or records."""
    return _URL_KEY.sub(r"\1...", str(text))


# Azure's paths, as a client pointed at the proxy sends them (its base URL the proxy's, in place of
# https://<resource>.openai.azure.com or https://<resource>.services.ai.azure.com). Azure OpenAI's v1 API
# (/openai/v1/...), its deployment path (/openai/deployments/<deployment>/chat/completions?api-version=...),
# the Responses path the openai SDK's AzureOpenAI client sends (/openai/responses?api-version=...), and
# Claude in Microsoft Foundry (/anthropic/v1/messages). Each is forwarded to the same path on the
# upstream, its query string with it.
_AZURE_PATHS = {"/openai/v1/chat/completions": ("openai", "chat"), "/openai/v1/responses": ("openai", "responses"),
                "/openai/responses": ("openai", "responses"), "/anthropic/v1/messages": ("anthropic", "chat")}
_AZURE_DEPLOYMENT_PATH = re.compile(r"/openai/deployments/(?P<deployment>[^/]+)/chat/completions")


# Where Azure documents stream_options (and so include_usage) on Chat Completions, read 2026-11-29 on
# learn.microsoft.com:
# - the v1 API: the Chat reference (/en-us/rest/api/microsoft-foundry/azureopenai/chat?view=rest-microsoft-foundry-v1,
#   "POST {endpoint}/openai/v1/chat/completions") lists stream_options in its request body;
# - dated versions: the API version changelog (/en-us/azure/foundry/openai/api-version-lifecycle) says
#   "Changes between 2024-09-01-preview and 2024-08-01-preview: ... stream_options & include_usage added".
#   So a preview version from 2024-09-01-preview on.
# - GA versions: Azure's OpenAPI spec (Azure/azure-rest-api-specs,
#   specification/cognitiveservices/data-plane/AzureOpenAI/inference/stable/2024-10-21/inference.json) has no
#   stream_options on the chat request (createChatCompletionRequest), where
#   preview/2024-09-01-preview/inference.json adds it. So no GA version is taken to document it, and those
#   streams are forwarded as received. A live service might accept the field anyway; that was not tested.
# (prefixwise.wrap asks on every Azure stream, as it always has: its retry without a refused field
# makes asking safe there; the proxy keeps to the documented versions.)
_AZURE_V1_CHAT = re.compile(r"(?:.*/)?openai/v1/chat/completions")
_AZURE_DEPLOYMENT_CHAT = re.compile(r"(?:.*/)?openai/deployments/[^/]+/chat/completions")
_AZURE_USAGE_PREVIEW_FROM = "2024-09-01"


def azure_documents_usage(path: str, query: str = "") -> bool:
    """Azure documents stream_options.include_usage for this Chat Completions request: its path (as sent
    to Azure) is the v1 API's, or the deployment path with an api-version from 2024-09-01-preview on."""
    path = path.partition("?")[0]
    if _AZURE_V1_CHAT.fullmatch(path):
        return True
    if not _AZURE_DEPLOYMENT_CHAT.fullmatch(path):
        return False
    version = (urllib.parse.parse_qs(query).get("api-version") or [""])[-1]
    return azure_version_has_usage(version)


def azure_version_has_usage(version: str | None) -> bool:
    """An Azure OpenAI api-version that documents stream_options on Chat Completions (see above)."""
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})-preview", (version or "").strip().lower())
    return bool(m) and m.group(1) >= _AZURE_USAGE_PREVIEW_FROM


def azure_route(path: str) -> dict | None:
    """The Azure path a request came by (its query string removed), or None: {"kind": "azure", "path",
    "provider" ("openai" or "anthropic"), "api" ("chat" or "responses"), "deployment"}. The deployment
    is the URL's on the deployment path, and None elsewhere (the body's `model` names it there).
    count_tokens and Azure's other paths are not messages, and pass through."""
    known = _AZURE_PATHS.get(path)
    deployment = None
    if known is None:
        m = _AZURE_DEPLOYMENT_PATH.fullmatch(path)
        if not m:
            return None
        known, deployment = ("openai", "chat"), urllib.parse.unquote(m.group("deployment"))
    return {"kind": "azure", "path": path, "provider": known[0], "api": known[1], "deployment": deployment}


def origin_form(target: str) -> str | None:
    """The request-target as a path on the upstream, or None when it is not one. Only origin-form is taken
    (RFC 9112 3.2.1: "/", the path, an optional query): the target is appended to the upstream URL, and one
    with no leading "/" (`7:443/x`, `.example.com/x`, `@host/x`, absolute-form `http://host/x`,
    authority-form `host:port`, asterisk-form `*`) would name another host, which the provider key would go
    to. A backslash in the path is refused too (some URL parsers read it as "/"). A leading run of "/" is one
    "/", as http.server makes it on Python 3.11+, here on every version."""
    path, sep, query = target.partition("?")
    if not path.startswith("/") or "\\" in path:
        return None
    return "/" + path.lstrip("/") + sep + query


_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def thread_id(org: str | None, response_id) -> str:
    """A message-thread response id as the thread store keys it: `org` + U+001F + the id for a key bound to `org`, so
    an org continues only its own threads (another org's id is unknown to it, like one never issued); the id itself
    otherwise, except that an id with U+001F in it is kept apart (prefixed with one), as no org's ever is."""
    rid = str(response_id)
    if org is not None:
        return f"{org}\x1f{rid}"
    return "\x1f" + rid if "\x1f" in rid else rid


def _unsafe_forward_path(raw_path: str) -> bool:
    """A path to forward that an upstream could read as another: a backslash in a segment, raw or encoded (some
    servers read it as a slash), an encoded slash, an encoded `%` (`%252e%252e` is `..` to anything that decodes it
    once more), or a `.` or `..` segment, plain or encoded (Google Cloud's and Azure's paths name a project, a
    location, a deployment in their segments)."""
    path = raw_path.partition("?")[0]
    if "\\" in path:
        return True
    for segment in path.split("/"):
        lowered = segment.lower()
        if "%2f" in lowered or "%5c" in lowered or "%25" in lowered or urllib.parse.unquote(segment) in (".", ".."):
            return True
    return False


def route(raw_path: str) -> tuple[str, str]:
    """(path, query): the query string split off, the path made normal (auth.normal_path: the auth check and the
    dispatch see one path), and /messages-style paths mapped to their /v1 form."""
    path, _, query = raw_path.partition("?")
    path = auth.normal_path(path)
    return _ALIASES.get(path, path), query


def _is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "::1", "localhost") or host.startswith("127.")


# A client that connects over TLS and stalls holds only its own thread, this long in all (not per read).
TLS_HANDSHAKE_SECONDS = float(os.environ.get("PREFIXWISE_TLS_HANDSHAKE_SECONDS", "10"))
# Connections served at once, in all and per client address. Past either, a connection that has not sent a whole
# request yet is closed to make room: the oldest from the address holding the most of them (a flood of idle
# connections sheds its own, not a slow client's that came earlier); only when none is idle is
# the new one closed instead. Per address: PREFIXWISE_MAX_CONNECTIONS_PER_IP, by default 64 on a server that
# listens beyond localhost and off on localhost (every local client is 127.0.0.1); 0 turns it off.
MAX_CONNECTIONS = int(os.environ.get("PREFIXWISE_MAX_CONNECTIONS", "1024"))
# Request bodies one key may be sending at once (a quarter of PREFIXWISE_MAX_CONNECTIONS by default; 0: no cap). Past
# it, the next request with a body from that key is 429 `too_many_uploads`, so one key's slow bodies cannot take every
# connection. Responses being streamed back do not count.
MAX_UPLOADS_PER_KEY = int(os.environ.get("PREFIXWISE_MAX_UPLOADS_PER_KEY", str(max(1, MAX_CONNECTIONS // 4))))
_PER_IP_SETTING = os.environ.get("PREFIXWISE_MAX_CONNECTIONS_PER_IP")
MAX_CONNECTIONS_PER_IP_EXPOSED = 64
# How long a connection may take to send its request line and headers (each read), before the request has begun:
# shorter than PREFIXWISE_CLIENT_TIMEOUT, which then applies to the body and the rest.
HEADER_TIMEOUT = float(os.environ.get("PREFIXWISE_HEADER_TIMEOUT_SECONDS", "5"))


class _Serving:
    """What both of Prefixwise's servers (TCP, Unix socket) share: sized for agent fleets (the stdlib's default
    listen backlog is 5, so a burst of parallel requests got connection resets), quiet about clients hanging up,
    and drained on shutdown."""

    request_queue_size = 256
    daemon_threads = True
    transport = "tcp"  # tcp | tls | unix: what an authenticator is told (auth.AuthRequest.transport)
    mtls = False  # TLS with client certificates required (--tls-client-ca)

    def handle_error(self, request, client_address):
        """A client hanging up (an agent cancelling a turn with Ctrl-C) is normal: say
        nothing. Anything else gets one line, never a traceback (socketserver's default
        prints one, which lands in the agent's terminal under `prefixwise run`)."""
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)):
            return
        print(f"prefixwise: error serving {client_address[0]}: {type(exc).__name__}: {scrub_url_keys(exc)}",
              file=sys.stderr)

    per_ip_cap = 0  # serve() sets it (MAX_CONNECTIONS_PER_IP_EXPOSED beyond localhost); 0: no per-address cap

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.active = 0  # requests in flight, for a graceful drain on shutdown
        self._active_lock = threading.Lock()
        # connections being served, oldest first: socket -> [client address, sent a whole request yet]
        self._conns: OrderedDict = OrderedDict()
        self.shed_connections = self.refused_connections = 0

    @property
    def connections(self) -> int:
        return len(self._conns)

    def _idle(self, peer=None):
        """The oldest connection that has not sent a whole request from `peer`, or, with no peer, from the address
        holding the most such connections (a flood gives up its own before a slow client that came earlier does);
        None when there is none."""
        if peer is None:
            counts: dict = {}
            for addr, requested in self._conns.values():
                if not requested:
                    counts[addr] = counts.get(addr, 0) + 1
            if not counts:
                return None
            peer = max(counts, key=counts.__getitem__)
        return next((c for c, (addr, requested) in self._conns.items() if not requested and addr == peer), None)

    def process_request(self, request, client_address):
        """A thread for the connection. Past per_ip_cap from its address, that address's oldest idle connection (one
        that has sent no whole request) is closed to make room; past MAX_CONNECTIONS, the oldest idle one of the
        address holding the most idle ones; when none is, the new one is closed."""
        peer = client_address[0] if isinstance(client_address, tuple) else None
        shed = []
        with self._active_lock:
            if self.per_ip_cap > 0 and sum(1 for a, _ in self._conns.values() if a == peer) >= self.per_ip_cap:
                shed.append(self._idle(peer))
            if None not in shed and len(self._conns) - len(shed) >= MAX_CONNECTIONS:  # (refused: close no one)
                shed.append(self._idle())
            refused = None in shed
            for conn in shed:
                if conn is not None:
                    self._conns.pop(conn, None)
            if refused:
                self.refused_connections += 1
            else:
                self.shed_connections += len(shed)
                self._conns[request] = [peer, False]
        for conn in shed:
            if conn is not None:
                _close_under(conn)
        if refused:
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._forget(request)
            raise

    def requested(self, conn) -> None:
        """The connection sent a whole request: it is no longer an idle one to shed."""
        with self._active_lock:
            entry = self._conns.get(conn)
            if entry is not None:
                entry[1] = True

    def _forget(self, conn) -> None:
        with self._active_lock:
            self._conns.pop(conn, None)

    def process_request_thread(self, request, client_address):
        with self._active_lock:
            self.active += 1
        try:
            if self.transport == "tls" and not self._handshake(request):
                return
            super().process_request_thread(request, client_address)
        finally:
            with self._active_lock:
                self.active -= 1
            self._forget(request)

    def _handshake(self, request) -> bool:
        """The TLS handshake, in this connection's own thread (never in the accept loop), done within
        TLS_HANDSHAKE_SECONDS in all, however the client spaces its bytes. False, the connection closed, when it
        fails or runs out of time."""
        import select
        import ssl

        deadline = time.monotonic() + TLS_HANDSHAKE_SECONDS
        try:
            request.setblocking(False)
            while True:
                try:
                    request.do_handshake()
                    break
                except ssl.SSLWantReadError:
                    wait = ([request], [])
                except ssl.SSLWantWriteError:
                    wait = ([], [request])
                left = deadline - time.monotonic()
                if left <= 0 or not any(select.select(*wait, [], left)):
                    raise TimeoutError("TLS handshake took too long")
            request.setblocking(True)
            return True
        except (OSError, ValueError):
            self.shutdown_request(request)
            return False

    def drain(self, seconds: float) -> int:
        """Wait up to `seconds` for in-flight requests; returns how many were left."""
        end = time.time() + seconds
        while self.active and time.time() < end:
            time.sleep(0.05)
        return self.active


def _close_under(conn) -> None:
    """End a connection another thread is serving: its socket is shut down (the plain socket's, under TLS, so the
    other thread's TLS state is not touched), and that thread's next read ends."""
    try:
        socket.socket.shutdown(conn, socket.SHUT_RDWR)
    except OSError:
        pass


class PrefixwiseHTTPServer(_Serving, ThreadingHTTPServer):
    """Threaded HTTP over TCP, or over TLS once use_tls() has wrapped the listening socket."""

    def use_tls(self, context, mtls: bool = False) -> None:
        """Serve TLS with this ssl.SSLContext. Accepting never handshakes: each connection's thread does."""
        self.socket = context.wrap_socket(self.socket, server_side=True, do_handshake_on_connect=False)
        self.transport, self.mtls = "tls", mtls


class PrefixwiseUnixHTTPServer(_Serving, socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """Threaded HTTP on a Unix socket (--unix-socket): the socket file's permissions are the access control."""

    transport = "unix"

    def get_request(self):
        conn, _ = self.socket.accept()
        return conn, ("unix", 0)  # (a Unix socket's peer has no address; handlers expect a tuple)

    def server_close(self):
        super().server_close()
        try:
            if stat.S_ISSOCK(os.lstat(self.server_address).st_mode):
                os.unlink(self.server_address)
        except OSError:
            pass


def tls_context(cert: str, key: str | None = None, client_ca: str | None = None):
    """A server ssl.SSLContext: TLS 1.2 at least; with client_ca, client certificates are required (mTLS)."""
    import ssl

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert, key)
    if client_ca:
        context.verify_mode = ssl.CERT_REQUIRED
        context.load_verify_locations(client_ca)
    return context


def unix_server(path: str, handler, mode: int = 0o600) -> PrefixwiseUnixHTTPServer:
    """A server on a Unix socket at `path`, with `mode`. A socket file left by a server that is gone is removed;
    anything else at that path (a live server's socket, a regular file) is refused, never removed. The socket is
    made and given its mode in a private directory (0700) beside `path`, then renamed into place: no one can swap
    in a symlink between making it and setting its mode."""
    if os.path.lexists(path):
        if not stat.S_ISSOCK(os.lstat(path).st_mode):
            raise ValueError(f"{path} exists and is not a socket: not removed; pass another --unix-socket path")
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(path)
        except (ConnectionRefusedError, FileNotFoundError):
            os.unlink(path)  # stale: nothing listens on it
        else:
            raise ValueError(f"another server is listening on {path}")
        finally:
            probe.close()
    import tempfile

    folder = tempfile.mkdtemp(prefix=".prefixwise-sock-", dir=os.path.dirname(os.path.abspath(path)))
    made = os.path.join(folder, "s")
    try:
        server = PrefixwiseUnixHTTPServer(made, handler)
        os.chmod(made, mode)
        os.rename(made, path)
    except BaseException:
        if os.path.lexists(made):
            os.unlink(made)
        raise
    finally:
        os.rmdir(folder)
    server.server_address = path
    return server


def _role(proxy) -> str:
    if proxy.collect_only:
        return "collector"
    return "edge" if getattr(proxy.collector, "remote", False) else "proxy"


def _auth_gauges(proxy) -> dict[str, tuple[str, float]]:
    """Auth's counters (prefixwise.auth), when an authenticator is configured; the audit hook's, when one has it."""
    if not proxy.auth.configured:
        return {}
    s = proxy.auth.stats
    out = {"prefixwise_auth_errors_total": ("Requests refused because an authenticator raised (401 auth_error).",
                                            s["auth_errors"])}
    if proxy.auth.audited:
        out.update({
            "prefixwise_auth_audit_errors_total": ("Audit hook calls that raised (the request was served).",
                                                   s["audit_errors"]),
            "prefixwise_auth_audit_dropped_total": ("Audit events dropped: the hook fell too far behind.",
                                                    s["audit_dropped"])})
    return out


def _transport_gauges(proxy) -> dict[str, tuple[str, float]]:
    """The record transport's counters, as Prometheus gauges: an edge's sender, a collector's ingest."""
    if getattr(proxy.collector, "remote", False):
        s = proxy.collector.stats()
        return {**_auth_gauges(proxy),
                "prefixwise_records_queued_total": ("Records handed to the sender.", s["queued"]),
                "prefixwise_records_sent_total": ("Records the collector accepted.", s["sent"]),
                "prefixwise_records_dropped_total": ("Records not delivered (queue full, or a batch failed).",
                                                     s["dropped"]),
                "prefixwise_records_rejected_total": ("Records the collector refused as malformed.", s["rejected"]),
                "prefixwise_records_pending": ("Records waiting to be sent.", s["pending"])}
    s = proxy.collector.stats
    log = proxy.log_consumer.snapshot() if proxy.log_consumer is not None else None
    extra = {} if log is None else {
        "prefixwise_log_records_consumed_total": ("Records read from the record log.", log["consumed"]),
        "prefixwise_log_records_acked_total": ("Records acknowledged after their row was written.", log["acked"]),
        "prefixwise_log_records_claimed_total": ("Records taken over from a consumer that died.", log["claimed"]),
        "prefixwise_log_records_replayed_total": ("Records replayed at start to rebuild state.", log["replayed"]),
        "prefixwise_log_errors_total": ("Log read errors.", log["errors"]),
        "prefixwise_log_replaying": ("Partitions still rebuilding state at start (0 = ready).", log["replaying"]),
        "prefixwise_log_conflicts": ("Partitions another collector was active on at start.", len(log["conflicts"]))}
    if proxy.intake is not None:
        i = proxy.intake.stats()
        extra.update({
            "prefixwise_intake_copies_received_total": ("Copies gateways sent to the intake.", i["received"]),
            "prefixwise_intake_copies_dropped_total": ("Copies dropped: the intake was full.", i["dropped"]),
            "prefixwise_intake_copies_rejected_total": ("Copies that were not one (no body, response or start).",
                                                        i["rejected"]),
            "prefixwise_intake_copies_judged_total": ("Copies judged with a verdict.", i["judged"]),
            "prefixwise_intake_copies_late_total": ("Copies judged after a later call (arrived past the window).",
                                                    i["late"]),
            "prefixwise_intake_copies_held": ("Copies held: waiting, or in the window.", i["held"])})
    extra.update(_auth_gauges(proxy))
    return {**extra, "prefixwise_ingest_records_total": ("Records classified.", s["records"]),
            "prefixwise_ingest_failures_total": ("Failure records (no verdict).", s["failures"]),
            "prefixwise_ingest_duplicates_total": ("Records seen twice (retried batches), skipped.", s["duplicates"]),
            "prefixwise_ingest_rejected_total": ("Records refused as malformed.", s["rejected"]),
            "prefixwise_ingest_concurrent_total": ("Turns sent before the compared turn ended (unknown).",
                                                   s["concurrent"]),
            "prefixwise_ingest_unwritten_total": ("Rows the ledger refused (disk full, locked): not recorded.",
                                                  s["unwritten"])}


def make_handler(proxy: PrefixwiseProxy):
    class Handler(BaseHTTPRequestHandler):
        # HTTP/1.0: a streamed body ends when the connection closes, so no
        # chunked encoding is needed for SSE.
        timeout = CLIENT_TIMEOUT  # socket timeout on the client connection

        def log_message(self, *args):  # keep test output clean
            pass

        def parse_request(self):
            """http.server's parsing, then the request-target: origin-form only (`origin_form`), answered 400
            before any routing, auth or forwarding. Read from the request line as sent, since http.server
            rewrites a leading "//" in self.path on some Python versions and not on others."""
            if not super().parse_request():
                return False
            self.connection.settimeout(self.timeout)  # the request has begun: the client's own timeout from here
            requested = getattr(self.server, "requested", None)
            if requested is not None:
                requested(self.connection)
            words = self.requestline.split()
            target = origin_form(words[1] if len(words) > 1 else self.path)
            if target is None:
                self.close_connection = True
                self._json(400, _error(400, 'the request-target must be a path that starts with "/" '
                                            "(origin-form): Prefixwise forwards it to its configured upstream"))
                return False
            self.path = target
            return True

        def _json(self, code: int, payload: dict, extra_headers: dict | None = None):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        _principal: auth.Principal | None = None  # who this request is from, once _authorize let it through
        _upload_key: str | None = None  # the key whose upload slot this request's body holds (proxy.uploads)
        _audited: bool = False  # this request went through _authorize: its outcome is an audit event
        _status: int = 0

        def send_response(self, code, message=None):
            self._status = code
            super().send_response(code, message)

        def handle_one_request(self):
            self._principal, self._audited, self._status, self._rule = None, False, 0, None
            try:
                # until the request line and headers are in (never longer than the client's own timeout)
                self.connection.settimeout(min(HEADER_TIMEOUT, self.timeout))
            except OSError:
                pass
            try:
                super().handle_one_request()
            finally:
                self._uploaded()  # a route that never read its body
                if self._audited and proxy.auth.audited:  # handed to the audit thread: never waited for
                    p, rule = self._principal, self._rule
                    # The route as the table writes it (no ids); a path only a wildcard matched, cut short.
                    path = (rule.template if rule is not None and "*" not in rule.template
                            else route(self.path)[0][:auth.AUDIT_PATH_CHARS])
                    proxy.auth.audit(auth.AuditEvent(
                        time=time.time(), key_id=p and p.key_id, org=p and p.org, via=p and p.via,
                        method=self.command, path=path, status=self._status,
                        remote_addr=None if getattr(self.server, "transport", "tcp") == "unix"
                        else self.client_address[0]))

        def _authorize(self, method: str, path: str, query: str = "") -> bool:
            """Who is calling, and may they use this route (prefixwise.auth.route_for: one scope per route; an
            org-bound key is held to its org). False, with the 401/403/429 sent, when not. /health is open."""
            rule = self._rule = auth.route_for(method, path)
            if rule.scope is None:
                return True
            self._audited = True
            if not rule.own and _unsafe_forward_path(self.path):
                self._json(400, _error(400, "a forwarded path may not hold a backslash, an encoded slash or %, or a . or .. segment"))
                return False
            for name in ("X-Prefixwise-Token", "X-Prefixwise-Org"):  # which one counts would be a guess
                if len(self.headers.get_all(name) or ()) > 1:
                    self._json(400, _error(400, f"{name} is sent more than once"))
                    return False
            transport = getattr(self.server, "transport", "tcp")
            request = auth.AuthRequest(
                method=method, path=path,
                # On a route forwarded to a provider, Authorization is the provider's: no authenticator sees it.
                headers=auth.Headers(self.headers.items(), drop=() if rule.own else ("authorization",)),
                transport=transport,
                peer_cert=self.connection.getpeercert() if getattr(self.server, "mtls", False) else None,
                remote_addr=None if transport == "unix" else self.client_address[0])
            try:
                self._principal = proxy.auth.authorize(request, rule, query)
                if rule.org == "inference" and self._org is not None and not self._model_call(method, path):
                    raise auth.AuthError(403, "route_not_allowed", "a key bound to an org reaches only model calls "
                                                                   "(and GET /v1/models) upstream",
                                         principal=self._principal)
            except auth.AuthError as exc:
                self._principal = exc.principal  # (who was refused, for the audit event; nothing else reads it)
                self._refuse(exc)
                return False
            p = self._principal
            if p is not None and p.via != "open" and self._has_body():
                key = f"{p.via}:{p.key_id}"
                if not proxy.uploads.enter(key):
                    self.close_connection = True  # its body is not read
                    self._refuse(auth.AuthError(429, "too_many_uploads",
                                                f"this key is sending {proxy.uploads.cap} request bodies already",
                                                retry_after=1, principal=p))
                    return False
                self._upload_key = key
            return True

        def _model_call(self, method: str, path: str) -> bool:
            """A model call Prefixwise recognises (each provider's paths it judges), or GET /v1/models."""
            if method == "GET":
                return path == "/v1/models"
            return method == "POST" and (path in CLASSIFIED_PATHS or google_route(path) is not None
                                         or proxy.azure_route(path) is not None or proxy.gemini_route(path) is not None)

        def _refuse(self, exc: auth.AuthError) -> None:
            extra = {"Retry-After": str(max(1, math.ceil(exc.retry_after)))} if exc.retry_after is not None else {}
            self._json(exc.status, _error(exc.status, exc.message, code=exc.code), extra)

        def _refuse_org(self, exc: OrgMismatch) -> None:
            """Records or copies naming another org than the caller's key: 403 org_mismatch, nothing taken."""
            self._refuse(auth.org_mismatch(exc.bound, exc.detail))

        @property
        def _org(self) -> str | None:
            """The org the caller's key is bound to, if any."""
            return self._principal.org if self._principal is not None else None

        def _client_headers(self) -> dict[str, str]:
            # Our internal carriers (the query, an org binding) can never be set by the client.
            headers = {k.lower(): v for k, v in self.headers.items() if k.lower() not in (QUERY_KEY, ORG_BOUND_KEY)}
            _, query = route(self.path)
            if query:
                headers[QUERY_KEY] = query
            if self._org is not None:  # a key bound to an org owns what it sends, whatever the client says
                headers[OWNER_HEADERS["org"]] = headers[ORG_BOUND_KEY] = self._org
            return headers

        def _read_body(self) -> bytes:
            """The request body, by Content-Length or, when the client sends Transfer-Encoding: chunked
            (Envoy-based gateways do, e.g. Plano), by chunks. Reading only Content-Length there would
            forward an empty body. Raises ClientError on a malformed or oversized body; OSError when
            the client stalls or hangs up."""
            try:
                codings = [t.strip().lower() for v in (self.headers.get_all("Transfer-Encoding") or [])
                           for t in v.split(",") if t.strip()]
                if codings:
                    if codings != ["chunked"]:  # a compressed body would reach the classifier undecoded
                        raise ClientError("unsupported Transfer-Encoding: only chunked is accepted")
                    self.close_connection = True  # the connection's framing is ours to end
                    return _read_chunked(_TimedBody(self.rfile, self.connection), MAX_BODY_BYTES)
                try:
                    length = int(self.headers.get("Content-Length", 0) or 0)
                except ValueError:
                    raise ClientError("Content-Length is not a number")
                if length < 0:
                    raise ClientError("Content-Length is negative")
                if length > MAX_BODY_BYTES:
                    raise BodyTooLarge(f"body larger than {MAX_BODY_BYTES} bytes")
                return _TimedBody(self.rfile, self.connection).read(length)
            except OSError:
                self.close_connection = True  # stalled, too slow or gone: what is left of its body is not a request
                raise
            finally:
                self._uploaded()
                try:
                    self.connection.settimeout(self.timeout)
                except OSError:
                    pass

        def _has_body(self) -> bool:
            return bool(self.headers.get("Transfer-Encoding")) or self.headers.get("Content-Length", "0").strip() \
                not in ("", "0")

        def _uploaded(self) -> None:
            """The body is in (or never will be): the key's upload slot is free again."""
            key, self._upload_key = self._upload_key, None
            if key is not None:
                proxy.uploads.leave(key)

        def _passthrough(self, method: str):
            body = None
            if method in ("POST", "PUT", "PATCH"):
                try:
                    body = self._read_body()
                except ClientError as e:
                    code = 413 if isinstance(e, BodyTooLarge) else 400
                    return self._json(code, _error(code, str(e)))
                except OSError:  # client stalled past CLIENT_TIMEOUT or hung up mid-body
                    self.close_connection = True
                    return
            status, ctype, data = proxy.passthrough(method, self.path, body, self._client_headers())
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            for k, v in (getattr(proxy._upstream, "headers", None) or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if method != "HEAD":
                self.wfile.write(data)

        def do_GET(self):
            path, query = route(self.path)
            if not self._authorize("GET", path, query):
                return
            if not self._rule.own:  # the provider's (the route table says; dispatch never second-guesses it)
                proxy.gets_seen += 1
                if proxy.collect_only:
                    return self._json(404, _error(404, "this is a collector (prefixwise collect): it has no "
                                                      "upstream; point clients at an edge (prefixwise serve)"))
                return self._passthrough("GET")
            if path == "/health":
                health = {"ok": True, "mock": proxy.mock, "role": _role(proxy)}
                # price rows this process found past their valid_until when pricing (also warned of on stderr)
                health["expired_prices"] = proxy.prices.ended_rows()
                if getattr(proxy.collector, "remote", False):  # counts only: no hostnames on an open endpoint
                    health["collector"] = {k: v for k, v in proxy.collector.stats().items()
                                           if k not in ("url", "last_error")}
                else:
                    health["ingest"] = dict(proxy.collector.stats)
                    if proxy.log_consumer is not None:
                        health["log"] = {k: v for k, v in proxy.log_consumer.snapshot().items() if k != "last_error"}
                    if proxy.intake is not None:  # counts only
                        health["intake"] = proxy.intake.stats()
                return self._json(200, health)
            if path == "/metrics":
                ev = proxy.engine_events
                data = proxy.metrics.render(proxy.engine, ev.snapshot() if ev else None,
                                            gauges=_transport_gauges(proxy)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if path == "/engine":
                ev = proxy.engine_events
                return self._json(200, {"engine": proxy.engine,
                                        "kv_events": ev.snapshot() if ev else None})
            apps = path == api.APPS or path.startswith(api.APPS + "/")
            is_api = path.startswith(api.PREFIX + "/") or path == api.PREFIX
            if not apps and (is_api or path == "/ledger" or path.startswith("/requests/")):
                if self._no_ledger_here():
                    return
            if is_api:
                headers = {"Cache-Control": "no-store"} if apps else None
                try:
                    return self._json(*api.get(proxy, path, query, org=self._org), headers)
                except Exception as exc:  # never drop the connection; never echo internals
                    route_name = api.APPS if apps else path
                    print(f"prefixwise: internal error on {route_name}: {type(exc).__name__}", file=sys.stderr)
                    return self._json(500, _error(500, "internal error in the Prefixwise API"), headers)
            if path == "/ledger":
                return self._json(200, json.loads(proxy.ledger.to_json()))
            if path.startswith("/requests/"):
                row = proxy.ledger.get_request(path[len("/requests/"):])
                if row is None or (self._org is not None and row.get("org") != self._org):
                    return self._json(404, _error(404, "unknown request id (or not recorded yet)"))
                return self._json(200, row)
            return self._json(404, _error(404, f"no such endpoint: {path}"))  # (none: every own GET is above)

        def _no_ledger_here(self) -> bool:
            """An edge with a remote collector has no ledger: say where it is (409), once per call."""
            if getattr(proxy.collector, "remote", False):
                self._json(409, _error(409, "this proxy is an edge: its records go to the collector at "
                                            f"{proxy.collector.url}; query the ledger there"))
                return True
            return False

        def do_HEAD(self):
            path, query = route(self.path)
            if not self._authorize("HEAD", path, query):
                return
            if path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                return
            return self._passthrough("HEAD")

        def do_DELETE(self):
            path, query = route(self.path)
            if not self._authorize("DELETE", path, query):
                return
            return self._passthrough("DELETE")

        def _read_json(self):
            body = json.loads(self._read_body() or b"{}")
            if not isinstance(body, dict):
                raise ClientError("body must be a JSON object")
            validate_body(body)
            return body

        def _copies(self):
            """POST /api/v1/copies: a gateway's copies of its calls (prefixwise.intake). 202 at once."""
            if proxy.intake is None:  # before reading the body
                return self._json(404, _error(404, "the copy intake is on prefixwise collect, not on this "
                                                  f"{_role(proxy)}: send copies to the collector"))
            try:
                data = self._read_body()
                from .intake import bind_org, parse_copies
                copies = parse_copies(data)
                if self._org is not None:
                    bind_org(copies, self._org)  # before any is queued: refused whole, or all the key's org
            except OrgMismatch as exc:
                return self._refuse_org(exc)
            except ClientError as exc:
                code = 413 if isinstance(exc, BodyTooLarge) else 400
                return self._json(code, _error(code, str(exc)))
            except ValueError as exc:  # not JSON, not NDJSON, not UTF-8
                return self._json(400, _error(400, f"expected a JSON array of copies, one copy, or NDJSON: "
                                                   f"{type(exc).__name__}"))
            except OSError:
                self.close_connection = True
                return
            return self._json(202, proxy.intake.offer(copies, bound=self._org))

        def do_POST(self):
            path, query = route(self.path)
            if not self._authorize("POST", path, query):
                return
            if path == api.PREFIX or path.startswith(api.PREFIX + "/"):  # Prefixwise's own: never forwarded
                if path == api.PREFIX + "/copies":
                    return self._copies()
                if path == api.PREFIX + "/ingest" and getattr(proxy.collector, "remote", False):
                    return self._json(404, _error(404, "this is an edge, not a collector: records go to "
                                                      f"{proxy.collector.url}; POST there"))  # before reading the body
                if path != api.PREFIX + "/ingest" and path != api.PREFIX + "/explain" and self._no_ledger_here():
                    return
                try:
                    return self._json(*api.post(proxy, path, self._read_json(), org=self._org))
                except OrgMismatch as exc:
                    return self._refuse_org(exc)
                except ClientError as exc:
                    code = 413 if isinstance(exc, BodyTooLarge) else 400
                    return self._json(code, _error(code, str(exc)))
                except ValueError as exc:
                    return self._json(400, _error(400, f"invalid JSON body: {exc}"))
                except OSError:
                    self.close_connection = True
                    return
                except Exception as exc:
                    print(f"prefixwise: internal error on {path}: {type(exc).__name__}", file=sys.stderr)
                    return self._json(500, _error(500, "internal error in the Prefixwise API"))
            if path != "/tasks":
                proxy.posts_seen += 1
            if proxy.collect_only and path != "/tasks":
                return self._json(404, _error(404, "this is a collector (prefixwise collect): it has no upstream; "
                                                  "point clients at an edge (prefixwise serve)"))
            if (path not in CLASSIFIED_PATHS and path != "/tasks" and google_route(path) is None
                    and proxy.azure_route(path) is None and proxy.gemini_route(path) is None):
                # Not analysed (count_tokens, files, batches, ...): forwarded unchanged.
                return self._passthrough("POST")
            if path == "/tasks" and self._no_ledger_here():
                return
            try:
                body = self._read_json()
            except ClientError as exc:
                code = 413 if isinstance(exc, BodyTooLarge) else 400
                return self._json(code, _error(code, str(exc)))
            except ValueError as exc:
                return self._json(400, _error(400, f"invalid JSON body: {exc}"))
            except OSError:  # client stalled past CLIENT_TIMEOUT or hung up mid-body
                self.close_connection = True
                return
            self._streaming = False
            try:
                return self._dispatch(body)
            except ClientError as exc:
                return self._json(400, _error(400, str(exc)))
            except Exception as exc:  # never drop the connection; never echo internals
                print(f"prefixwise: internal error on {route(self.path)[0]}: {type(exc).__name__}", file=sys.stderr)
                if self._streaming:  # a stream is under way: a second response would land inside it
                    self.close_connection = True
                    return None
                return self._json(500, _error(500, "internal error in the Prefixwise proxy"))

        def _dispatch(self, body: dict):
            path, _ = route(self.path)
            if path == "/tasks":
                return self._task(body)
            gemini = proxy.gemini_route(path)  # Gemini's own API, to a Google host: streamed by its path
            if gemini is not None:
                if gemini["stream"]:
                    return self._stream("gemini", body, "generate_content", gemini=gemini)
                result, _ = proxy.handle("gemini", body, self._client_headers(), api="generate_content",
                                         gemini=gemini)
                return self._json(result["status"], result["response"], self._verdict_headers(result))
            google = google_route(path)  # Google Cloud's paths carry Anthropic's Messages API
            azure = proxy.azure_route(path)  # Azure's carry OpenAI's APIs and Anthropic's Messages API
            provider = "anthropic" if path == "/v1/messages" or google is not None else "openai"
            api = "responses" if path == "/v1/responses" else "chat"
            if azure is not None:
                provider, api = azure["provider"], azure["api"]
            # Vertex AI streams by its path (streamRawPredict), not by the body
            vertex = google is not None and google["kind"] == "vertex"
            if google["stream"] if vertex else body.get("stream"):
                return self._stream(provider, body, api, google, azure)
            result, _ = proxy.handle(provider, body, self._client_headers(), api=api, google=google, azure=azure)
            return self._json(result["status"], result["response"], self._verdict_headers(result))

        def _verdict_headers(self, result: dict) -> dict:
            # The client gets the upstream response unchanged; Prefixwise's
            # verdict rides in headers so drop-in clients are unaffected.
            extra = {**result.get("upstream_headers", {}), "X-Prefixwise-Request-Id": result["request_id"]}
            if result.get("recorded") is False:
                extra["X-Prefixwise-Error"] = "not recorded (see proxy log)"
            if "queued" in result:  # an edge: the verdict is made at the collector
                extra["X-Prefixwise-Queued"] = "1" if result["queued"] else "0"
            if result.get("cause"):
                extra.update({"X-Prefixwise-Cause": result["cause"],
                              "X-Prefixwise-Legit": str(result["legit"]).lower(),
                              "X-Prefixwise-Avoidable-Tokens": str(result["avoidable_tokens"])})
                if result.get("fixes_applied"):
                    extra["X-Prefixwise-Fixes"] = ",".join(result["fixes_applied"])
            return extra

        def _task(self, body: dict):
            if isinstance(body, dict) and isinstance(body.get("task_id"), str):
                body = dict(body, task_id=_storable(body["task_id"]))  # as a request's row stores it
            status, result = api.post(proxy, api.PREFIX + "/tasks", body, org=self._org)
            if status != 200:
                result = _error(status, result["error"]["message"])
            return self._json(status, result)

        def _stream(self, provider: str, body: dict, api: str = "chat", google: dict | None = None,
                    azure: dict | None = None, gemini: dict | None = None):
            ctx = proxy.prepare_route(provider, body, self._client_headers(), api=api, google=google, azure=azure,
                                      gemini=gemini)
            try:
                return self._stream_ctx(ctx, provider, api)
            finally:  # whatever happened (cut-off upstream, client gone), it is not in flight now
                proxy.response_started(ctx)

        def _stream_ctx(self, ctx: dict, provider: str, api: str):
            sent = time.perf_counter()
            status, lines, acc, err = proxy.open_stream(ctx)
            relayed = ctx.get("upstream_headers") or {}
            if lines is None:
                if proxy.engine_events is not None:
                    proxy.engine_events.discard(ctx.get("engine_token"))
                ctx["upstream_ms"] = (time.perf_counter() - sent) * 1000
                proxy.record_failure(ctx, status, err)
                return self._json(status, err, {**relayed, "X-Prefixwise-Request-Id": ctx["request_id"]})
            # Headers go out before usage is known, so the verdict cannot
            # ride in them: fetch it afterwards from GET /requests/<id>.
            # An upstream may answer a stream request with a plain JSON body (a gateway that does not
            # stream, an error it reports with 200): it is relayed as what it is, and read as a payload.
            # A stream goes out at once: its headers are never held back for the body. Only when the
            # upstream labels the body as JSON is its start read first, since that label can sit on a
            # real JSON body or on a stream (told by the body, not the label).
            ctype = ctx.get("upstream_content_type") or "text/event-stream"
            source = _first_bytes_timed(iter(lines), ctx, sent)
            held: list[bytes] = []  # lines read before the headers went out, relayed first
            failure = None
            plain = False
            if "json" in ctype.lower() and "event-stream" not in ctype.lower():
                try:
                    while not held or not held[-1].strip():  # to the first line that is not blank
                        held.append(next(source))
                except StopIteration:
                    pass
                except (http.client.HTTPException, OSError):
                    failure = "upstream_dropped"
                start = held[-1].lstrip() if held else b""
                plain = not start.startswith((b"data:", b"event:", b"id:", b"retry:", b":"))
            body_parts: list[bytes] = []
            body_size = 0
            try:
                self.send_response(status)
                self.send_header("Content-Type", ctype if plain else "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Prefixwise-Request-Id", ctx["request_id"])
                for k, v in relayed.items():
                    self.send_header(k, v)
                self.end_headers()
            except OSError:  # the client left before the answer began: a row, and nothing left held
                self.close_connection = True
                if proxy.engine_events is not None:
                    proxy.engine_events.discard(ctx.get("engine_token"))
                ctx["upstream_ms"] = (time.perf_counter() - sent) * 1000
                proxy.record_failure(ctx, 499, error="client_disconnected")
                return None
            self._streaming = True  # the response has begun: from here nothing else may be written as one
            recording = None  # set once the client has the whole answer, before it is recorded
            try:
                # Reading (the upstream's side) and writing (the client's side) fail apart: the same
                # error class means "the upstream dropped" on one and "the client left" on the other.
                while failure is None:
                    if held:
                        line = held.pop(0)
                    else:
                        try:
                            line = next(source)
                        except StopIteration:
                            break
                        except (http.client.HTTPException, OSError):  # reset, timeout, or cut inside a chunk
                            # After the model finished, an abrupt close cost the client nothing.
                            failure = None if acc.complete else "upstream_dropped"
                            break
                    if plain:
                        if body_size < MAX_BODY_BYTES:
                            body_parts.append(line)
                            body_size += len(line)
                        keep = True
                    else:
                        keep = acc.feed(line)
                    if acc.done and recording is None:
                        # The terminal event: the client can act on it at once (the OpenAI SDK
                        # stops at [DONE]), so this conversation's next request must wait for
                        # this record from here on, before the line goes out.
                        recording = proxy.begin_recording(ctx, acc.payload.get("id"))
                    if keep:
                        try:
                            self.wfile.write(line)
                            self.wfile.flush()
                        except OSError:
                            failure = "client_disconnected"  # client went away mid-stream
                            status = 499  # client closed request (not an upstream error)
                            break
                payload = acc.payload
                if plain and failure is None:
                    try:
                        payload = json.loads(b"".join(body_parts))
                    except ValueError:
                        payload = None
                    if provider == "gemini" and isinstance(payload, list):
                        # streamGenerateContent without alt=sse: the chunks as one JSON array
                        whole = StreamAccumulator("gemini")
                        for chunk in payload:
                            whole.feed_event(chunk)
                        payload, failure = whole.payload, whole.error
                    ctx.pop("ttft_ms", None)  # (a JSON body, not a stream: it arrived whole)
                    if failure is None and not isinstance(payload, dict):
                        failure = "upstream_dropped"  # a JSON body that does not parse was cut short
                elif failure is None:
                    # An error event, a stream that closed before the model finished (the client has part of an
                    # answer), or an event of a shape not understood (relayed whole, not classified).
                    failure = stream_failure(acc)
                ctx["upstream_ms"] = (time.perf_counter() - sent) * 1000
                # A cut-off stream has partial usage at best, and a guess is worse than
                # none: it is recorded as a failure. A stream that completed is a
                # response like any other, usage or not (no usage: verdict unknown).
                if failure is None:
                    if recording is None:
                        recording = proxy.begin_recording(ctx, (payload or {}).get("id"))
                    # HTTP/1.0: the stream ends when the connection does. End it for the client
                    # now, so classifying, the ledger write and any KV-event wait never delay it.
                    try:
                        self.wfile.flush()
                        self.connection.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                    proxy.finalize_safely(ctx, status, payload)
                else:
                    if proxy.engine_events is not None:
                        proxy.engine_events.discard(ctx.get("engine_token"))
                    proxy.record_failure(ctx, status, error=failure)
            finally:
                proxy.end_recording(ctx, recording)
            self.close_connection = True
    return Handler


def _client_url(host: str, port: int, tls: bool = False) -> str:
    """The address a client on this machine reaches a server bound to `host` at."""
    return f"{'https' if tls else 'http'}://{'127.0.0.1' if host in ('', '0.0.0.0', 'localhost') else host}:{port}"


def _auth_summary(chain, keys_file: str | None, unix_socket: str | None) -> str:
    """The banner's auth line: what a caller must send, in the order it is tried."""
    parts = [f"plugin {type(p).__name__}" for p in chain.plugins]
    if chain.keys is not None:
        parts.append(f"keys file {keys_file} ({chain.keys.count} key{'s' if chain.keys.count != 1 else ''})")
    if chain.legacy is not None:
        parts.append("PREFIXWISE_AUTH_TOKEN")
    if parts:
        return "X-Prefixwise-Token (or Bearer on Prefixwise's own routes): " + ", then ".join(parts)
    return f"none: the socket file's permissions ({unix_socket})" if unix_socket else "none"


def _server_auth(keys_file: str | None, auth_plugins: list[str] | None, auth_token: str | None = None,
                 *, require_registry_auth: bool = False) -> auth.Chain:
    """Load the server's authenticators once, before any registry-enabled startup touches the ledger."""
    plugins = []
    for name in auth_plugins or ():
        try:
            plugins.append(auth.load_plugin(name))
        except auth.PluginError as exc:
            raise SystemExit(f"prefixwise: --auth-plugin {name}: could not load it ({exc})") from None
    keys_file = keys_file or os.environ.get("PREFIXWISE_KEYS_FILE") or None
    keys = None
    if keys_file:
        from .keyfile import KeyFile, KeyFileError
        try:
            keys = KeyFile(keys_file)
        except KeyFileError as exc:
            raise SystemExit(f"prefixwise: --keys-file: {exc}") from None
        warning = keys.mode_warning()
        if warning:
            print(f"prefixwise: {warning}", file=sys.stderr, flush=True)
    chain = auth.Chain(plugins=plugins, keys=keys)
    chain.set_legacy(auth_token or os.environ.get("PREFIXWISE_AUTH_TOKEN") or None)
    if require_registry_auth and not chain.configured:
        raise SystemExit("prefixwise: --registry requires --keys-file, --auth-plugin or PREFIXWISE_AUTH_TOKEN")
    return chain


def serve(host: str = "127.0.0.1", port: int = 8080, *, ledger_path: str | None = None,
          upstream_url: str | None = None, mock: bool | None = None, quiet: bool = False,
          fixes: str | list[str] | None = None, auth_token: str | None = None,
          allow_unauthenticated: bool = False, prices: str | None = None,
          engine: str | None = None, kv_events: str | None = None, full_attention: bool | None = None,
          otel: bool | str | None = None, collector_url: str | None = None, collect_only: bool = False,
          ready=None, log_url: str | None = None, log_partitions: str | None = None,
          sinks: list[str] | None = None, intake_workers: int | str = 1, keys_file: str | None = None,
          auth_plugins: list[str] | None = None, tls_cert: str | None = None, tls_key: str | None = None,
          tls_client_ca: str | None = None, unix_socket: str | None = None, unix_socket_mode: int = 0o600,
          registry: str | None = None, _registry_auth: auth.Chain | None = None):
    """Run the proxy until interrupted. Settings fall back to PREFIXWISE_* env vars.
    collect_only: `prefixwise collect`, a collector with no upstream; with log_url it also reads the
    record log's partitions (log_partitions: '0-7'; default all). ready: called with the bound port
    once the server listens (tests). sinks: URLs (prefixwise.sinks) that receive a copy of every row.
    Auth (prefixwise.auth): auth_plugins (entry point names or module:callable), keys_file (default
    $PREFIXWISE_KEYS_FILE) and auth_token ($PREFIXWISE_AUTH_TOKEN), tried in that order. tls_cert / tls_key serve
    TLS; tls_client_ca also requires client certificates. unix_socket: listen there (mode unix_socket_mode)
    instead of on host:port."""
    # The CLI must perform this same check before its engine probe. Direct callers enter here.
    if registry is not None and (_registry_auth is None or not _registry_auth.configured):
        _registry_auth = _server_auth(keys_file, auth_plugins, auth_token, require_registry_auth=True)
    hmac_key = os.environ.get("PREFIXWISE_HMAC_KEY")
    ledger_path = ledger_path or os.environ.get("PREFIXWISE_LEDGER_PATH", ":memory:")
    # mock stays None when not asked for, so the proxy's own default applies: mock when no upstream is set.
    proxy = PrefixwiseProxy(ledger_path=ledger_path, upstream_url=upstream_url, registry=registry,
                            mock=True if collect_only else mock,
                            hmac_key=hmac_key.encode() if hmac_key else None, fixes=fixes,
                            prices=prices, engine=engine, kv_events=kv_events, full_attention=full_attention,
                            # a collector is no edge: only its copy intake's calls get spans
                            otel="" if collect_only else otel, collector_url="" if collect_only else collector_url,
                            # a collector prices by the zone each record carries: the edges' setting is theirs
                            azure_deployments="" if collect_only else None)
    proxy.collect_only = collect_only
    if collect_only:
        from .intake_pool import intake_for, workers_from
        proxy.intake = intake_for(proxy.collector, workers=workers_from(intake_workers), prices=prices, otel=otel)
    log_url = log_url if log_url is not None else (os.environ.get("PREFIXWISE_LOG") if collect_only else None)
    if log_url:
        from .log import LogConsumer, parse_partitions
        proxy.log_consumer = LogConsumer(proxy.collector, log_url, parse_partitions(log_partitions))
    for sink_url in sinks or (os.environ.get("PREFIXWISE_SINKS") or "").split(","):
        if sink_url.strip():
            if getattr(proxy.collector, "remote", False):
                print(f"prefixwise: sink {sink_url.strip()} ignored: this is an edge with no ledger; give the sink "
                      "to the collector", file=sys.stderr)
                continue
            from .sinks import sink_from_url
            proxy.ledger.add_sink(sink_from_url(sink_url.strip()))
    otel_where = None
    if proxy.spans is not None or (proxy.intake is not None and proxy.intake.spans is not None):
        # Prefixwise is the application here: it sets up the exporter
        from .otel import install_provider
        otel_where = install_provider()
    proxy.auth = _registry_auth or _server_auth(keys_file, auth_plugins, auth_token)
    keys = proxy.auth.keys
    keys_file = keys.path if keys is not None else None
    if (tls_key or tls_client_ca) and not tls_cert:
        raise SystemExit("prefixwise: --tls-key and --tls-client-ca need --tls-cert")
    if unix_socket and tls_cert:
        raise SystemExit("prefixwise: --unix-socket serves plain HTTP on the socket file; drop --tls-cert")
    if not 0 <= unix_socket_mode <= 0o777:
        raise SystemExit(f"prefixwise: --unix-socket-mode {unix_socket_mode:o} is not a file mode (0 to 777)")
    authed = proxy.auth.configured
    exposed = not unix_socket and not _is_loopback(host)
    if exposed and collect_only and not authed and not allow_unauthenticated:
        # Anyone who can reach the port could write rows into the fleet's ledger.
        raise SystemExit(
            f"prefixwise: refusing to collect on {host} with no credential: anyone who can reach the port could "
            "write records. Pass --keys-file (keys with the ingest scope: prefixwise keys new) or --auth-plugin, or "
            "set PREFIXWISE_AUTH_TOKEN (edges send it as PREFIXWISE_COLLECTOR_TOKEN); or bind to 127.0.0.1, or pass "
            "--allow-unauthenticated.")
    if exposed and not authed and proxy.api_key and not proxy.mock and not allow_unauthenticated:
        # Anyone who can reach the port would spend this key.
        raise SystemExit(
            f"prefixwise: refusing to listen on {host} with PREFIXWISE_API_KEY set and no credential: "
            "anyone who can reach the port could spend your key. Pass --keys-file (prefixwise keys new) or "
            "--auth-plugin, or set PREFIXWISE_AUTH_TOKEN (clients send it as X-Prefixwise-Token); or bind to "
            "127.0.0.1, or pass --allow-unauthenticated.")
    if exposed and not tls_cert:
        print(f"prefixwise: WARNING: listening on {host} without TLS: tokens, keys and requests travel in clear "
              "text. Pass --tls-cert and --tls-key, or put a TLS proxy in front.", file=sys.stderr, flush=True)
    if unix_socket:
        server = unix_server(unix_socket, make_handler(proxy), unix_socket_mode)
        where = f"unix:{unix_socket}"
        if unix_socket_mode & 0o077 and not authed:
            print(f"prefixwise: WARNING: the socket {unix_socket} is mode {unix_socket_mode:04o} with no keys: "
                  "every local user who can open it has every scope (model calls with this server's key, the "
                  "ledger, ingest). Pass --keys-file, or keep the mode 600.", file=sys.stderr, flush=True)
    else:
        server = PrefixwiseHTTPServer((host, port), make_handler(proxy))
        where = f"{'https' if tls_cert else 'http'}://{host}:{server.server_address[1]}"
    server.per_ip_cap = (int(_PER_IP_SETTING) if _PER_IP_SETTING is not None
                         else MAX_CONNECTIONS_PER_IP_EXPOSED if exposed else 0)
    if tls_cert:
        try:
            server.use_tls(tls_context(tls_cert, tls_key, tls_client_ca), mtls=bool(tls_client_ca))
        except (OSError, ValueError) as exc:  # ssl.SSLError is an OSError
            server.server_close()
            raise SystemExit(f"prefixwise: TLS: cannot load the certificate, key or client CA ({exc})") from None
    # SIGTERM (docker stop, systemd, Kubernetes): stop accepting, let in-flight
    # requests and streams finish, then exit. As PID 1 in a container an
    # unhandled SIGTERM is ignored and the runtime SIGKILLs mid-stream.
    # SIGHUP: read the key file again. Both are set before anything says the server is up.
    import signal

    def _stop(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    def _reload_keys(signum, frame):  # off the signal handler
        threading.Thread(target=proxy.auth.reload, name="prefixwise-keys-reload", daemon=True).start()

    try:
        signal.signal(signal.SIGTERM, _stop)
        if keys is not None and hasattr(signal, "SIGHUP"):  # (without a key file, SIGHUP does what it always did)
            signal.signal(signal.SIGHUP, _reload_keys)
    except ValueError:  # not the main thread (embedded use)
        pass
    tls_line = (None if not tls_cert else
                "TLS 1.2+, client certificates required (mTLS)" if tls_client_ca else "TLS 1.2+")
    auth_line = _auth_summary(proxy.auth, keys_file, unix_socket)
    if exposed and not authed:
        auth_line += "  (WARNING: listening beyond localhost without a token)"
    if ready is not None:
        ready(server.server_address[1] if not unix_socket else unix_socket)
    if not quiet and collect_only:
        print(f"Prefixwise collector on {where}")
        print(f"  ledger:   {ledger_path}")
        for sink in proxy.ledger.sinks:
            print(f"  sink:     {sink.name}")
        print(f"  prices:   {len(proxy.prices.models)} models, table of {proxy.prices.as_of}")
        print(f"  auth:     {auth_line}")
        if tls_line:
            print(f"  tls:      {tls_line}")
        if proxy.log_consumer is not None:
            lc = proxy.log_consumer
            print(f"  log:      {lc.name}, partitions {lc.partitions[0]}-{lc.partitions[-1]} of "
                  f"{len(lc.partitions)} (group {lc.group}, consumer {lc.consumer})")
            print(f"  edges:    PREFIXWISE_COLLECTOR={lc.name} prefixwise serve ... (or any edge: wrap, LiteLLM)")
        else:
            print("  edges:    PREFIXWISE_COLLECTOR=http://<this host>:<port> prefixwise serve ... "
                  "(PREFIXWISE_COLLECTOR_TOKEN for the token)")
        workers = getattr(proxy.intake, "workers", 1)
        print(f"  intake:   POST /api/v1/copies (gateways' copies of their calls; held {proxy.intake.window:g} s "
              f"to be put in order{f'; judged by {workers} worker processes' if workers > 1 else ''})")
        if proxy.intake.spans is not None:
            print(f"  otel:     a span per copy ({proxy.intake.spans.mode}), in the gateway's trace -> {otel_where}")
        print("  POST /api/v1/ingest   GET /api/v1/*  GET /metrics  GET /health", flush=True)
    elif not quiet:
        target = "MOCK upstream (synthetic usage, no API calls)" if proxy.mock else proxy.upstream_url
        if proxy.mock and proxy.upstream_url:  # asked for by --mock or PREFIXWISE_MOCK_UPSTREAM=1
            target += f"; {_no_userinfo(proxy.upstream_url)} is not used"
        print(f"Prefixwise proxy on {where}")
        print(f"  upstream: {target}")
        if proxy.mock and proxy.api_key and not mock and os.environ.get("PREFIXWISE_MOCK_UPSTREAM") != "1":
            print("  WARNING:  PREFIXWISE_API_KEY is set but no upstream is: answering with mock responses. "
                  "Pass --upstream URL (or PREFIXWISE_UPSTREAM_URL) to forward, or --mock to say this is meant.")
        if getattr(proxy.collector, "remote", False):
            print(f"  collector: {proxy.collector.url} (records are sent there; no ledger here)")
        else:
            print(f"  ledger:   {ledger_path}")
        print(f"  fixes:    {', '.join(proxy.fixes) or 'none (pass-through)'}")
        print(f"  prices:   {len(proxy.prices.models)} models, table of {proxy.prices.as_of}"
              f" ({' + '.join(proxy.prices.sources)})")
        if proxy.engine:
            if proxy.engine_events is None:
                ev = "none (evictions are inferred)"
            elif hasattr(proxy.engine_events, "labels"):  # a fleet (one stream can still count as several caches)
                ev = ", ".join(f"{label} {s.endpoint}" for label, s in
                               zip(proxy.engine_events.labels, proxy.engine_events.sources))
            else:
                ev = proxy.engine_events.endpoint
            caches = (f"{proxy.engine_caches} KV caches" if proxy.engine_caches > 1 else "one self-hosted engine")
            print(f"  engine:   {proxy.engine} ({caches}); KV events: {ev}")
            if proxy.engine == "sglang" and proxy.engine_events is not None and proxy.engine_events.hybrid:
                print("  note:     evictions can be confirmed but not ruled out; pass --full-attention "
                      "if the model has no sliding-window or Mamba layers")
            for note in proxy.engine_notes:
                print(f"  note:     {note}")
            flag = "--enable-cache-report" if proxy.engine == "sglang" else "--enable-prompt-tokens-details"
            print(f"  note:     start {proxy.engine} with {flag}, or every turn looks like a miss")
        print(f"  auth:     {auth_line}")
        if tls_line:
            print(f"  tls:      {tls_line}")
        if proxy.spans is not None:
            print(f"  otel:     a span per request ({proxy.spans.mode}) -> {otel_where}")
        if not os.environ.get("PREFIXWISE_HMAC_KEY"):
            print("  note:     set PREFIXWISE_HMAC_KEY (any long random string) so hashes of short prompt blocks "
                  "cannot be guessed")
        print("  POST /v1/chat/completions  POST /v1/responses  POST /v1/messages  POST /tasks")
        print("  GET  /ledger  GET /requests/<id>  GET /metrics  GET /health  GET /api/v1")
        if unix_socket:
            print(f"  clients:  curl --unix-socket {unix_socket} http://localhost/health", flush=True)
        else:
            here = _client_url(host, server.server_address[1], tls=bool(tls_cert))
            print(f"  clients:  OPENAI_BASE_URL={here}/v1  ANTHROPIC_BASE_URL={here}", flush=True)
    if proxy.log_consumer is not None:
        proxy.log_consumer.start()  # replays its partitions, then reads them
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.socket.close()  # refuse new connections while draining
        left = server.drain(float(os.environ.get("PREFIXWISE_DRAIN_SECONDS", "8")))
        if left and not quiet:
            print(f"prefixwise: stopped with {left} request(s) still in flight", file=sys.stderr)
        server.server_close()
        proxy.auth.close()
        proxy.close()  # records still on their way to a remote collector


if __name__ == "__main__":
    serve(port=int(os.environ.get("PORT", "8080")))
