"""Read-only setup hints from explicitly supplied dependency declarations and metadata."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Literal, TypedDict

from . import trace_file
from .engines import gemini_host
from .otel import provider_name


class SetupError(ValueError):
    """An input cannot be read safely. Messages omit paths and input values."""


class Observed(TypedDict):
    dependencies: dict[str, list[str]]
    metadata: dict[str, str]


class SetupReport(TypedDict):
    schema: Literal["prefixwise.setup.v1"]
    observed: Observed
    inferred: dict[str, list[str]]
    unknown: dict[str, str]
    next_evidence: dict[str, str]


# Keep the ecosystems separate: e.g. npm's `ai` means nothing in requirements.txt.
_PYTHON = {
    "langchain": ("framework", "langchain"), "langchain-core": ("framework", "langchain"),
    "langgraph": ("framework", "langgraph"), "llama-index": ("framework", "llama-index"),
    "crewai": ("framework", "crewai"), "openai-agents": ("framework", "openai-agents"),
    "litellm": ("gateway", "litellm"), "openai": ("provider", "openai"),
    "anthropic": ("provider", "anthropic"), "google-genai": ("provider", "gcp.gemini"),
    "vllm": ("engine", "vllm"), "sglang": ("engine", "sglang"),
}
_NPM = {
    "ai": ("framework", "vercel-ai-sdk"), "langchain": ("framework", "langchain"),
    "@langchain/core": ("framework", "langchain"), "@langchain/langgraph": ("framework", "langgraph"),
    "@openai/agents": ("framework", "openai-agents"), "@ai-sdk/gateway": ("gateway", "vercel-ai-gateway"),
    "@openrouter/sdk": ("gateway", "openrouter"), "openai": ("provider", "openai"),
    "@ai-sdk/openai": ("provider", "openai"), "@anthropic-ai/sdk": ("provider", "anthropic"),
    "@ai-sdk/anthropic": ("provider", "anthropic"), "@google/genai": ("provider", "gcp.gemini"),
    "@ai-sdk/google": ("provider", "gcp.gemini"), "@aws-sdk/client-bedrock-runtime": ("provider", "aws.bedrock"),
}
_FORMATS = {"requirements.txt": "requirements", "pyproject.toml": "pyproject", "package.json": "npm"}
_NEXT = {
    "framework": "Check the app or agent span that parents a model call in an existing trace.",
    "gateway": "Match a gateway request ID to the app call; a client SDK alone cannot show the hop.",
    "provider": "Check the final route and provider usage on the same request, not just the SDK name.",
    "engine": "For self-hosting, check the serving process version and matching KV events.",
    "runtime": "Run `prefixwise diagnose --file TRACE` on an existing OTLP JSON or Prefixwise export.",
}


def _read(path: Path) -> str:
    if not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd:
        raise SetupError("Reading manifests requires directory descriptors and no-follow opens.")
    with ExitStack() as stack:
        parent = None
        for part in path.parts[:-1]:
            parent = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(os.close, parent)
        raw = trace_file._read_regular(path.name, dir_fd=parent)
    if len(raw) > trace_file.MAX_BYTES:
        raise SetupError(f"A manifest exceeds {trace_file.MAX_BYTES:,} bytes.")
    return raw.decode("utf-8-sig")


def _requirements(text: str):
    """Join physical lines first: the continuation of an include is not a dependency."""
    pieces = []
    for line in text.splitlines():
        if line.endswith("\\") and not line.lstrip().startswith("#"):
            pieces.append(line[:-1])
            continue
        pieces.append(line)
        entry = re.split(r"(?<!\S)#", "".join(pieces), maxsplit=1)[0].strip()
        pieces.clear()
        if entry:
            yield entry
    if pieces:
        yield ""  # dangling continuation: signal incomplete input, not a bare package


# A small subset of declarations, not an installer or a general PEP 508 parser.
# Match the whole entry. Anything outside this grammar makes the report partial.
_NAME = r"[a-zA-Z0-9](?:[a-zA-Z0-9._-]*[a-zA-Z0-9])?"
_RELEASE = r"[0-9]{1,9}(?:\.[0-9]{1,9}){0,3}"
_SPEC = re.compile(rf"(==|!=|~=|>=|<=|>|<)\s*({_RELEASE})")
_MARKER = re.compile(r'''python_(?:full_)?version\s*(?:==|!=|>=|<=|>|<)\s*(["'])(?:[0-9]+\.)*[0-9]+\1''')
_REFERENCE = re.compile(r"@\s*(?:git\+)?https?://[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*/[^\s\\]+")
_NPM_VERSION = re.compile(r"(?:\*|latest|(?:[~^]|>=?|<=?|=)?[0-9]+(?:\.[0-9]+){0,2})")


def _valid_version(text: str) -> bool:
    # Accept a single numeric specifier or a lower bound followed by an upper bound.
    first, comma, rest = text.partition(",")
    low = _SPEC.fullmatch(first.strip())
    if not low or (low[1] == "~=" and "." not in low[2]):
        return False
    if not comma:
        return True
    high = _SPEC.fullmatch(rest.strip())
    if not high or low[1] not in (">", ">=") or high[1] not in ("<", "<="):
        return False
    lower, upper = [(tuple(map(int, value.split("."))) + (0,) * 4)[:4] for value in (low[2], high[2])]
    return lower < upper or (lower == upper and low[1] == ">=" and high[1] == "<=")


def _python_name(entry: str) -> str | None:
    if len(entry) > 4096:
        return None
    declaration, semicolon, marker = entry.strip().partition(";")
    if semicolon and not _MARKER.fullmatch(marker.strip()):
        return None
    name = re.match(_NAME, declaration)
    if not name:
        return None
    tail = declaration[name.end():].strip()
    if tail.startswith("["):
        extras, close, tail = tail[1:].partition("]")
        if not close or not all(re.fullmatch(_NAME, item.strip()) for item in extras.split(",")):
            return None
        tail = tail.strip()
    if tail and not (_REFERENCE.fullmatch(tail) or _valid_version(tail)):
        return None
    return re.sub(r"[-_.]+", "-", name[0].lower())


def _packages(kind: str, text: str) -> tuple[list[str], bool]:
    if kind == "npm":
        obj = trace_file._parse(text)
        deps = obj.get("dependencies", {}) if isinstance(obj, dict) else None
        if not isinstance(deps, dict) or not all(isinstance(v, str) for v in deps.values()):
            raise SetupError("Expected a package object with dependency names mapped to strings.")
        supported = {name for name, version in deps.items() if _NPM_VERSION.fullmatch(version.strip())}
        return sorted(supported.intersection(_NPM)), len(supported) != len(deps)

    if kind == "pyproject":
        if sys.version_info < (3, 11):
            raise SetupError("TOML requires Python 3.11 or newer; use requirements.txt on 3.10.")
        import tomllib

        project = tomllib.loads(text).get("project", {})
        entries = project.get("dependencies", []) if isinstance(project, dict) else None
        if not isinstance(entries, list) or not all(isinstance(item, str) for item in entries):
            raise SetupError("Expected an array of strings in project.dependencies.")
    else:
        entries = _requirements(text)
    names = set()
    partial = False
    for entry in entries:
        name = _python_name(entry)
        if name is None:
            partial = True
        elif name in _PYTHON:
            names.add(name)
    return sorted(names), partial


def _configuration(metadata: Mapping[str, str], hints: dict[str, set[str]]) -> dict[str, str]:
    observed = {}
    allowed = set(_PYTHON.values()) | set(_NPM.values()) | {("provider", "azure.ai.openai"), ("provider", "gcp.vertex_ai")}
    for key, value in metadata.items():
        if not isinstance(value, str):
            raise SetupError("Metadata values must be names, not nested configuration.")
        if key == "api_host":
            if len(value) > 253 or not re.fullmatch(r"[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*", value):
                raise SetupError("Supply only the API hostname, without a URL, port or credentials.")
            observed[key] = "supplied"
            url = "https://" + value.lower()
            if value.lower() == "openrouter.ai":
                hints["gateway"].add("openrouter")
            elif gemini_host(url):
                hints["provider"].add("gcp.gemini" if value.lower() == "generativelanguage.googleapis.com" else "gcp.vertex_ai")
            elif provider := provider_name(upstream=url):
                hints["provider"].add(provider)
        elif (key, value) in allowed:
            observed[key] = value
        else:
            raise SetupError("Unsupported metadata. Supply only known framework, gateway, provider, engine or api_host names.")
    return observed


def setup_v1(manifests: Sequence[str | os.PathLike[str]] = (), *,
             metadata: Mapping[str, str] | None = None) -> SetupReport:
    """Return the same local report as `prefixwise setup --json`; invalid inputs raise SetupError.

    Supply only credential-free declarations. No signal or conflicting candidates are valid answers.
    """
    if not isinstance(manifests, Sequence) or isinstance(manifests, (str, bytes)) or len(manifests) > 16:
        raise SetupError("Supply a sequence of up to 16 manifests.")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise SetupError("Expected a metadata object.")
    if not manifests and not metadata:
        raise SetupError("Supply a manifest or nonempty --metadata. See `prefixwise setup --help`.")
    hints: dict[str, set[str]] = {layer: set() for layer in _NEXT if layer != "runtime"}
    config = _configuration(metadata or {}, hints)
    dependencies: dict[str, list[str]] = {}
    incomplete = set()
    for item in manifests:
        try:
            path = Path(item)
            kind = _FORMATS.get(path.name)
            if not kind:
                raise SetupError("Supply only requirements.txt, pyproject.toml or package.json.")
            packages, partial = _packages(kind, _read(path))
            if partial:
                incomplete.add(kind)
        except SetupError:
            raise
        except (OSError, ValueError, TypeError, RecursionError, OverflowError):
            raise SetupError("Cannot read manifest. Check format, UTF-8 and that it is a regular file without links.") from None
        dependencies[kind] = sorted(set(dependencies.get(kind, [])) | set(packages))
        for name in packages:
            layer, candidate = (_NPM if kind == "npm" else _PYTHON)[name]
            hints[layer].add(candidate)

    unknown = {"runtime": "not_observed"}
    advice = dict(_NEXT)
    for kind in sorted(incomplete):
        unknown[kind] = "unsupported_declarations"
        advice[kind] = "Some declarations were skipped. Check their syntax or supply explicit metadata."
    for layer, names in hints.items():
        candidates = names | ({config[layer]} if layer in config else set())
        if len(candidates) != 1:
            unknown[layer] = "multiple_candidates" if candidates else "no_signal"
        elif incomplete:
            unknown[layer] = "incomplete_input"
        if layer == "provider" and len(candidates) > 1:
            advice[layer] = "Several providers are possible. Match one call to its final route and upstream usage."
        if layer == "gateway" and "litellm" in candidates:
            advice[layer] = "LiteLLM can be an SDK. Match an app call to a LiteLLM proxy log before counting a hop."
        if layer == "engine" and len(candidates) == 1:
            engine = "vLLM" if "vllm" in candidates else "SGLang"
            advice[layer] = f"Check the {engine} server version and KV events for the replica serving the call."
    return {"schema": "prefixwise.setup.v1", "observed": {"dependencies": dependencies, "metadata": config},
            "inferred": {k: sorted(v) for k, v in hints.items() if v}, "unknown": unknown,
            "next_evidence": advice}


def render(report: SetupReport) -> str:
    lines = ["Observed declarations (not proof of installation or use):"]
    for source, names in report["observed"]["dependencies"].items():
        lines.append(f"  {source}: {', '.join(names) or 'no recognized dependencies'}")
    for field, name in report["observed"]["metadata"].items():
        lines.append(f"  configured {field}: {name}")
    lines.append("Inferred candidates:")
    for layer, names in report["inferred"].items():
        lines.append(f"  {layer}: {', '.join(names)}")
    if not report["inferred"]:
        lines.append("  none")
    lines.append("Unknown:")
    for layer, reason in report["unknown"].items():
        lines.append(f"  {layer}: {reason.replace('_', ' ')}")
    lines.append("Next evidence:")
    for layer, advice in report["next_evidence"].items():
        lines.append(f"  {layer}: {advice}")
    return "\n".join(lines)
