"""Swappable pure-stdlib ModelClient port and adapters (HTTP APIs + headless CLIs).

Every CLI adapter runs inside an empty temporary working directory with tools disabled,
strict JSON parsing, and zero-tool allowlist enforcement so a black-box auditor cannot
read target repository files behind the harness's back.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ModelResponse:
    """Structured response and telemetry from one model completion."""

    text: str
    model_name: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    wall_seconds: float = 0.0


class ModelClient(Protocol):
    """Port for any LLM backend used by auditors or baselines."""

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> ModelResponse: ...


def _validate_timeout(timeout_seconds: float) -> float:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValueError(f"timeout_seconds must be a finite positive real, got {timeout_seconds!r}")
    val = float(timeout_seconds)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"timeout_seconds must be finite and > 0, got {timeout_seconds!r}")
    return val


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden")


def _try_decode_object(text: str, start_idx: int = 0) -> dict[str, Any] | None:
    decoder = json.JSONDecoder(parse_constant=_reject_non_finite_constant)
    try:
        parsed, _end = decoder.raw_decode(text, start_idx)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, supporting fences/trailing prose and refusing NaN."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Model output is empty; expected a JSON object")

    # 1. Exact/leading JSON object (handles trailing commentary cleanly!)
    if cleaned.startswith("{"):
        parsed = _try_decode_object(cleaned, 0)
        if parsed is not None:
            return parsed

    # 2. Markdown JSON code fences (choose first fence whose body decodes to a JSON object)
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE):
        inner = match.group(1).strip()
        if inner.startswith("{"):
            parsed = _try_decode_object(inner, 0)
            if parsed is not None:
                return parsed

    # 3. Scan `{` offsets in raw text
    idx = cleaned.find("{")
    while idx != -1:
        parsed = _try_decode_object(cleaned, idx)
        if parsed is not None:
            return parsed
        idx = cleaned.find("{", idx + 1)

    raise ValueError("Could not extract a valid finite JSON object from model output")


class ScriptedModelClient:
    """Deterministic in-memory client for CI tests; records every (system, user) prompt."""

    def __init__(self, responses: list[str], model_name: str = "scripted-v1") -> None:
        if not responses:
            raise ValueError("ScriptedModelClient requires at least one scripted response")
        self._responses = list(responses)
        self._index = 0
        self.model_name = model_name
        self.prompts: list[tuple[str, str]] = []

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        del temperature, max_tokens
        self.prompts.append((system, user))
        if self._index >= len(self._responses):
            raise IndexError("ScriptedModelClient exhausted all scripted responses")
        reply = self._responses[self._index]
        self._index += 1
        return ModelResponse(
            text=reply,
            model_name=self.model_name,
            provider="scripted",
            input_tokens=len(system.split()) + len(user.split()),
            output_tokens=len(reply.split()),
            wall_seconds=0.0,
        )


def _sanitize_url(url: str) -> str:
    """Strip userinfo, query parameters, and fragments from URLs before logging in exceptions."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urllib.parse.urlunsplit((parts.scheme, netloc or parts.netloc, parts.path, "", ""))


def _post_json(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float
) -> dict[str, Any]:
    safe_url = _sanitize_url(url)
    data = json.dumps(payload, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:240]
        raise RuntimeError(f"HTTP {exc.code} from {safe_url}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Network error contacting {safe_url}: {exc}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Malformed JSON response from {safe_url}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Unexpected non-object JSON response from {safe_url}")
    return parsed


class OpenAICompatibleClient:
    """Stdlib HTTP client for OpenAI, OpenRouter, or local OpenAI-compatible servers."""

    def __init__(
        self,
        model: str,
        *,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.model = model
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = _validate_timeout(timeout_seconds)

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Environment variable {self.api_key_env} is not set")
        t0 = time.monotonic()
        body = _post_json(
            f"{self.base_url}/chat/completions",
            {
                "model": self.model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            self.timeout_seconds,
        )
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("OpenAI-compatible response contained no choices")
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenAI-compatible response message content was empty or null")
        usage = body.get("usage")
        usage_d = usage if isinstance(usage, dict) else {}
        return ModelResponse(
            text=content,
            model_name=self.model,
            provider="openai_compatible",
            input_tokens=int(usage_d.get("prompt_tokens") or 0),
            output_tokens=int(usage_d.get("completion_tokens") or 0),
            wall_seconds=time.monotonic() - t0,
        )


class AnthropicClient:
    """Stdlib HTTP client for the Anthropic Messages API."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        *,
        api_key_env: str = "ANTHROPIC_API_KEY",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_seconds = _validate_timeout(timeout_seconds)

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Environment variable {self.api_key_env} is not set")
        t0 = time.monotonic()
        body = _post_json(
            "https://api.anthropic.com/v1/messages",
            {
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
            {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            self.timeout_seconds,
        )
        blocks = body.get("content")
        if not isinstance(blocks, list) or not blocks:
            raise RuntimeError("Anthropic response contained no content blocks")
        text = "".join(
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict) and b.get("type") in (None, "text") and b.get("text") is not None
        )
        if not text.strip():
            raise RuntimeError("Anthropic response contained no non-empty text blocks")
        usage = body.get("usage")
        usage_d = usage if isinstance(usage, dict) else {}
        in_tok = (
            int(usage_d.get("input_tokens") or 0)
            + int(usage_d.get("cache_read_input_tokens") or 0)
            + int(usage_d.get("cache_creation_input_tokens") or 0)
        )
        return ModelResponse(
            text=text,
            model_name=self.model,
            provider="anthropic",
            input_tokens=in_tok,
            output_tokens=int(usage_d.get("output_tokens") or 0),
            wall_seconds=time.monotonic() - t0,
        )


class GeminiClient:
    """Stdlib HTTP client for the Google Gemini generateContent API (header auth, no URL key)."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        *,
        api_key_env: str = "GEMINI_API_KEY",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_seconds = _validate_timeout(timeout_seconds)

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Environment variable {self.api_key_env} is not set")
        t0 = time.monotonic()
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        body = _post_json(
            url,
            {
                "system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {
                    "temperature": temperature,
                    "maxOutputTokens": max_tokens,
                },
            },
            {"Content-Type": "application/json", "x-goog-api-key": api_key},
            self.timeout_seconds,
        )
        cands = body.get("candidates")
        if not isinstance(cands, list) or not cands or not isinstance(cands[0], dict):
            raise RuntimeError("Gemini response contained no candidates")
        content = cands[0].get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list) or not parts:
            finish = cands[0].get("finishReason", "unknown")
            raise RuntimeError(f"Gemini candidate had no content parts (finishReason={finish!r})")
        text = "".join(
            str(p.get("text", ""))
            for p in parts
            if isinstance(p, dict) and p.get("text") is not None
        )
        if not text.strip():
            raise RuntimeError("Gemini candidate contained no non-empty text parts")
        usage = body.get("usageMetadata")
        usage_d = usage if isinstance(usage, dict) else {}
        out_tok = int(usage_d.get("candidatesTokenCount") or 0) + int(
            usage_d.get("thoughtsTokenCount") or 0
        )
        return ModelResponse(
            text=text,
            model_name=self.model,
            provider="gemini",
            input_tokens=int(usage_d.get("promptTokenCount") or 0),
            output_tokens=out_tok,
            wall_seconds=time.monotonic() - t0,
        )


_CODEX_ALLOWED_ITEM_TYPES: frozenset[str] = frozenset({"agent_message", "reasoning"})


def _parse_codex_jsonl(raw: str) -> tuple[str, int, int]:
    """Parse `codex exec --json` stream using a strict zero-tool allowlist and single-turn guard."""
    last_message = ""
    in_tok = 0
    out_tok = 0
    turn_count = 0
    for line_no, raw_line in enumerate(raw.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Malformed JSONL line {line_no} from headless codex: {line[:120]}"
            ) from exc
        if not isinstance(ev, dict):
            raise RuntimeError(f"Non-object JSONL event on line {line_no} from headless codex")
        ev_type = str(ev.get("type", ""))
        if ev_type in {"error", "turn.failed"}:
            raise RuntimeError(f"Headless codex emitted failure event {ev_type!r}: {line[:200]}")
        if ev_type in {"item.started", "item.updated", "item.completed"}:
            item = ev.get("item")
            if isinstance(item, dict):
                item_type = str(item.get("type", "")).strip()
                if not item_type or item_type not in _CODEX_ALLOWED_ITEM_TYPES:
                    raise RuntimeError(
                        f"Headless codex attempted forbidden item {item_type!r} "
                        f"(event={ev_type}) during zero-tool completion"
                    )
                if ev_type == "item.completed" and item_type == "agent_message":
                    raw_text = item.get("text")
                    if not isinstance(raw_text, str):
                        raise RuntimeError(
                            "Headless codex agent_message contained non-string text"
                        )
                    last_message = raw_text
        elif ev_type == "turn.completed":
            turn_count += 1
            if turn_count > 1:
                raise RuntimeError(
                    f"Headless codex executed {turn_count} internal turns during zero-tool call"
                )
            usage = ev.get("usage")
            if isinstance(usage, dict):
                in_tok += int(usage.get("input_tokens") or 0)
                out_tok += int(usage.get("output_tokens") or 0)
    if turn_count != 1:
        raise RuntimeError(
            f"Headless codex JSONL stream required exactly 1 turn.completed event, got {turn_count}"
        )
    if not last_message.strip():
        raise RuntimeError("Headless codex emitted no agent_message in JSONL stream")
    return last_message, in_tok, out_tok


def _parse_claude_json(raw: str) -> tuple[str, int, int]:
    """Parse `claude -p --output-format json` strictly, enforcing zero tool denials/multi-turn."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Malformed JSON from headless claude: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("Unexpected non-object JSON response from headless claude")
    if parsed.get("is_error"):
        raise RuntimeError(f"Headless claude reported error: {str(parsed.get('result', ''))[:240]}")
    subtype = parsed.get("subtype")
    if subtype is not None:
        if not isinstance(subtype, str) or subtype.strip().lower() not in {"", "success"}:
            raise RuntimeError(f"Headless claude reported error subtype {subtype!r}")
    denials = parsed.get("permission_denials")
    if isinstance(denials, list) and denials:
        raise RuntimeError(
            f"Headless claude attempted forbidden tool calls ({len(denials)} denials)"
        )
    raw_turns = parsed.get("num_turns")
    if isinstance(raw_turns, bool) or not isinstance(raw_turns, int) or raw_turns != 1:
        raise RuntimeError(
            f"Headless claude required num_turns==1 during zero-tool completion, got {raw_turns!r}"
        )
    raw_text = parsed.get("result")
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise RuntimeError("Headless claude returned empty or non-string result")
    text = raw_text
    usage = parsed.get("usage")
    usage_d = usage if isinstance(usage, dict) else {}
    in_tok = (
        int(usage_d.get("input_tokens") or 0)
        + int(usage_d.get("cache_read_input_tokens") or 0)
        + int(usage_d.get("cache_creation_input_tokens") or 0)
    )
    out_tok = int(usage_d.get("output_tokens") or 0)
    return text, in_tok, out_tok


def _parse_gemini_cli_json(raw: str) -> tuple[str, int, int]:
    """Parse `gemini --output-format json` strictly, verifying zero tool calls and nested stats."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Malformed JSON from headless gemini: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("Unexpected non-object JSON response from headless gemini")
    if parsed.get("error"):
        raise RuntimeError(f"Headless gemini reported error: {str(parsed['error'])[:240]}")
    stats = parsed.get("stats")
    if not isinstance(stats, dict):
        raise RuntimeError("Headless gemini JSON missing required 'stats' object for tool audit")
    in_tok = 0
    out_tok = 0
    tools_stats = stats.get("tools")
    if not isinstance(tools_stats, dict):
        raise RuntimeError(
            "Headless gemini stats missing required 'tools' object for zero-tool audit"
        )
    raw_calls = tools_stats.get("totalCalls")
    if isinstance(raw_calls, bool) or not isinstance(raw_calls, int):
        raise RuntimeError(
            f"Headless gemini stats.tools missing integer 'totalCalls' (got {raw_calls!r})"
        )
    if raw_calls != 0:
        raise RuntimeError(
            f"Headless gemini executed {raw_calls} tool calls during zero-tool completion"
        )
    for counter_key in ("totalSuccess", "totalFail", "totalErrors", "totalRejected"):
        c_val = tools_stats.get(counter_key)
        if c_val is not None:
            if isinstance(c_val, bool) or not isinstance(c_val, int) or c_val != 0:
                raise RuntimeError(
                    f"Headless gemini executed tool calls ({counter_key}={c_val!r}) "
                    "during zero-tool completion"
                )
    by_name = tools_stats.get("byName")
    if by_name is not None:
        if not isinstance(by_name, dict) or len(by_name) > 0:
            raise RuntimeError(
                f"Headless gemini recorded non-empty stats.tools.byName ({by_name!r}) "
                "during zero-tool completion"
            )
    models = stats.get("models")
    if isinstance(models, dict):
        for model_info in models.values():
            if isinstance(model_info, dict):
                toks = model_info.get("tokens")
                if isinstance(toks, dict):
                    in_tok += int(toks.get("prompt") or toks.get("input") or 0)
                    out_tok += int(toks.get("candidates") or toks.get("output") or 0)
                    out_tok += int(toks.get("thoughts") or 0)
    usage = parsed.get("usage")
    if in_tok == 0 and out_tok == 0 and isinstance(usage, dict):
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
    raw_text = parsed.get("response") if "response" in parsed else parsed.get("result")
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise RuntimeError("Headless gemini returned empty or non-string response")
    return raw_text, in_tok, out_tok


def _parse_agy_stream_json(raw: str) -> tuple[str, int, int]:
    """Parse `agy --output-format stream-json` strictly, refusing any tool step or multi-turn."""
    allowed_step_types = {"user_input", "system_message", "agent_response", "thought", "thinking"}
    result_obj: dict[str, Any] | None = None
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Malformed stream-json line from headless agy: {exc}") from exc
        if not isinstance(ev, dict):
            raise RuntimeError("Non-object event in headless agy stream-json output")
        etype = ev.get("event")
        if etype == "step_update":
            su = ev.get("step_update")
            if not isinstance(su, dict):
                raise RuntimeError("Malformed step_update in headless agy stream-json")
            st = str(su.get("step_type", "")).strip()
            if not st or st not in allowed_step_types:
                raise RuntimeError(
                    f"Headless agy executed forbidden tool/non-text step_type={st!r} "
                    "during zero-tool completion"
                )
        elif etype == "error":
            raise RuntimeError(f"Headless agy reported error event: {str(ev)[:240]}")
        elif etype == "result":
            res = ev.get("result")
            if not isinstance(res, dict):
                raise RuntimeError("Malformed result payload in headless agy stream-json")
            result_obj = res

    if result_obj is None:
        raise RuntimeError("Headless agy stream-json missing terminal 'result' event")
    status = str(result_obj.get("status", "")).upper()
    if status != "SUCCESS":
        raise RuntimeError(f"Headless agy returned non-SUCCESS status={status!r}")
    num_turns = result_obj.get("num_turns")
    if isinstance(num_turns, bool) or not isinstance(num_turns, int) or num_turns != 1:
        raise RuntimeError(
            f"Headless agy required num_turns==1 for zero-tool purity, got {num_turns!r}"
        )
    usage = result_obj.get("usage")
    if not isinstance(usage, dict):
        raise RuntimeError("Headless agy result missing required 'usage' object")
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    raw_text = result_obj.get("response")
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise RuntimeError("Headless agy returned empty or non-string response")
    return raw_text, in_tok, out_tok


def _scrubbed_cli_env(tool: str) -> dict[str, str]:
    """Forward only safe runtime/auth env vars to headless CLIs; strip unrelated secrets & PWD."""
    allowed_exact = {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LC_ALL",
        "TERM",
        "TMPDIR",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
    }
    allowed_prefixes: tuple[str, ...] = ("XDG_", "MISE_")
    if tool == "codex":
        allowed_prefixes += ("CODEX_",)
    elif tool == "gemini":
        allowed_prefixes += ("GEMINI_",)
    elif tool == "claude":
        allowed_prefixes += ("CLAUDE_",)
    elif tool == "agy":
        allowed_prefixes += ("GEMINI_", "GOOGLE_", "AGY_", "ANTIGRAVITY_")
    env = {
        k: v
        for k, v in os.environ.items()
        if k in allowed_exact or k.startswith(allowed_prefixes)
    }
    if tool == "gemini":
        env["GEMINI_CLI_TRUST_WORKSPACE"] = "true"
    return env


def _format_cli_error(tool: str, returncode: int, stdout: str, stderr: str) -> str:
    raw = (stderr or stdout).strip()
    if tool in {"claude", "gemini"} and stdout.strip().startswith("{"):
        try:
            parsed = json.loads(stdout.strip())
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and parsed.get("result"):
            raw = str(parsed["result"]).strip()
    return f"CLI {tool} exited {returncode}: {raw[:320]}"


class CliModelClient:
    """Headless subscription CLI client (`claude`, `gemini`, `codex`, `agy`), zero file access."""

    def __init__(
        self,
        tool: str = "claude",
        *,
        model: str | None = None,
        timeout_seconds: float = 180.0,
    ) -> None:
        if tool not in {"claude", "gemini", "codex", "agy"}:
            raise ValueError(
                f"Unsupported CLI tool {tool!r}; expected claude, gemini, codex, or agy"
            )
        self.tool = tool
        self.model = model
        self.timeout_seconds = _validate_timeout(timeout_seconds)

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        del temperature, max_tokens
        binary = shutil.which(self.tool)
        if binary is None:
            raise RuntimeError(f"CLI binary {self.tool!r} not found on PATH")

        t0 = time.monotonic()
        # Run strictly in an EMPTY temp dir so no agentic CLI can peek at target files!
        with tempfile.TemporaryDirectory(prefix="bt_cli_empty_") as empty_dir:
            env = _scrubbed_cli_env(self.tool)
            if self.tool == "claude":
                cmd = [
                    binary,
                    "-p",
                    "--no-session-persistence",
                    "--strict-mcp-config",
                    "--tools",
                    "",
                    "--settings",
                    '{"disableAllHooks": true}',
                    "--output-format",
                    "json",
                    "--system-prompt",
                    system,
                ]
                if self.model:
                    cmd.extend(["--model", self.model])
                stdin_text = user
            elif self.tool == "gemini":
                cmd = [binary, "-p", "", "-e", "", "--output-format", "json"]
                if self.model:
                    cmd.extend(["-m", self.model])
                stdin_text = f"SYSTEM INSTRUCTIONS:\n{system}\n\nUSER PROMPT:\n{user}"
            elif self.tool == "agy":
                prompt_text = (
                    "EXECUTION MODEL (STRICT ZERO-TOOL MODE): All tools are disabled and ANY tool "
                    "call, file read, search, or shell command immediately aborts your response "
                    "as a hard failure. Reply in a SINGLE text turn with ONLY the raw JSON object "
                    "requested; the BlindTrial container harness will execute any Python witness "
                    "script you return in the JSON 'code' field.\n\n"
                    f"SYSTEM INSTRUCTIONS:\n{system}\n\nUSER PROMPT:\n{user}"
                )
                cmd = [
                    binary,
                    "--input-format",
                    "stream-json",
                    "--output-format",
                    "stream-json",
                    "--disable-slash-commands",
                    "--sandbox",
                    "--mode",
                    "plan",
                    "--print-timeout",
                    f"{max(10, int(self.timeout_seconds))}s",
                ]
                if self.model:
                    cmd.extend(["--model", self.model])
                stdin_text = (
                    json.dumps({"event": "user", "message": {"content": prompt_text}}) + "\n"
                )
            else:
                cmd = [
                    binary,
                    "exec",
                    "--ephemeral",
                    "--ignore-user-config",
                    "--ignore-rules",
                    "--disable",
                    "shell_tool",
                    "--disable",
                    "unified_exec",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                    "--cd",
                    empty_dir,
                    "--json",
                    "-",
                ]
                if self.model:
                    cmd.extend(["-m", self.model])
                stdin_text = (
                    "EXECUTION MODEL: Return your JSON object directly in your reply without "
                    "calling CLI tools; the BlindTrial container harness will execute any "
                    "Python witness script you return in the JSON 'code' field.\n\n"
                    f"SYSTEM INSTRUCTIONS:\n{system}\n\nUSER PROMPT:\n{user}"
                )

            try:
                proc = subprocess.run(
                    cmd,
                    input=stdin_text,
                    cwd=empty_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"CLI {self.tool} timed out after {self.timeout_seconds:.1f}s"
                ) from exc

            wall = time.monotonic() - t0
            if proc.returncode != 0:
                raise RuntimeError(
                    _format_cli_error(self.tool, proc.returncode, proc.stdout, proc.stderr)
                )

        raw = proc.stdout.strip()
        if self.tool == "codex":
            text, in_tok, out_tok = _parse_codex_jsonl(raw)
        elif self.tool == "claude":
            text, in_tok, out_tok = _parse_claude_json(raw)
        elif self.tool == "agy":
            text, in_tok, out_tok = _parse_agy_stream_json(raw)
        else:
            text, in_tok, out_tok = _parse_gemini_cli_json(raw)

        return ModelResponse(
            text=text,
            model_name=self.model or f"{self.tool}-default",
            provider=f"cli:{self.tool}",
            input_tokens=in_tok,
            output_tokens=out_tok,
            wall_seconds=wall,
        )


DEFAULT_AGY_MODEL = "gemini-4-hydrogen-low"


def build_model_client(
    provider: str,
    *,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float = 180.0,
) -> ModelClient:
    """Construct a swappable ModelClient from a CLI/API provider identifier."""
    p = provider.strip().lower()
    if p.startswith("cli:"):
        tool = p.split(":", 1)[1]
        resolved_model = model or (DEFAULT_AGY_MODEL if tool == "agy" else None)
        return CliModelClient(tool, model=resolved_model, timeout_seconds=timeout_seconds)
    if p == "anthropic":
        return AnthropicClient(
            model=model or "claude-sonnet-4-6",
            timeout_seconds=timeout_seconds,
        )
    if p == "openai":
        return OpenAICompatibleClient(
            model=model or "gpt-4o-mini",
            base_url=base_url or "https://api.openai.com/v1",
            timeout_seconds=timeout_seconds,
        )
    if p == "gemini":
        return GeminiClient(
            model=model or "gemini-2.5-flash",
            timeout_seconds=timeout_seconds,
        )
    raise ValueError(
        f"Unsupported provider {provider!r}; expected cli:claude, cli:gemini, cli:codex, "
        "cli:agy, anthropic, openai, or gemini"
    )
