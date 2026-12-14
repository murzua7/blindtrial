"""Swappable pure-stdlib ModelClient port and adapters (HTTP APIs + headless CLIs).

Every CLI adapter runs inside an empty temporary working directory with tools disabled
so a black-box auditor cannot read target repository files behind the harness's back.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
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


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model output, stripping optional markdown fences."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    elif not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Model output JSON root must be an object")
    return parsed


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


def _post_json(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:240]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"Unexpected non-object JSON response from {url}")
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
        self.timeout_seconds = timeout_seconds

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
        choices = body.get("choices", [])
        text = str(choices[0]["message"]["content"]) if choices else ""
        usage = body.get("usage", {})
        return ModelResponse(
            text=text,
            model_name=self.model,
            provider="openai_compatible",
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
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
        self.timeout_seconds = timeout_seconds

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
        blocks = body.get("content", [])
        text = "".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict))
        usage = body.get("usage", {})
        return ModelResponse(
            text=text,
            model_name=self.model,
            provider="anthropic",
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            wall_seconds=time.monotonic() - t0,
        )


class GeminiClient:
    """Stdlib HTTP client for the Google Gemini generateContent API."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        *,
        api_key_env: str = "GEMINI_API_KEY",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_seconds = timeout_seconds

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
            f"{self.model}:generateContent?key={api_key}"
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
            {"Content-Type": "application/json"},
            self.timeout_seconds,
        )
        cands = body.get("candidates", [])
        parts = cands[0]["content"]["parts"] if cands else []
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        usage = body.get("usageMetadata", {})
        return ModelResponse(
            text=text,
            model_name=self.model,
            provider="gemini",
            input_tokens=int(usage.get("promptTokenCount", 0)),
            output_tokens=int(usage.get("candidatesTokenCount", 0)),
            wall_seconds=time.monotonic() - t0,
        )


def _parse_codex_jsonl(raw: str) -> tuple[str, int, int]:
    """Parse `codex exec --json` JSONL events, failing loud if any tool was executed."""
    last_message = ""
    in_tok = 0
    out_tok = 0
    forbidden_items = {"command_execution", "file_change", "mcp_tool_call", "web_search"}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        ev_type = ev.get("type")
        if ev_type == "item.completed":
            item = ev.get("item")
            if isinstance(item, dict):
                item_type = str(item.get("type", ""))
                if item_type in forbidden_items:
                    raise RuntimeError(
                        f"Headless codex attempted forbidden tool {item_type!r} "
                        "during zero-tool completion"
                    )
                if item_type == "agent_message":
                    last_message = str(item.get("text", ""))
        elif ev_type == "turn.completed":
            usage = ev.get("usage")
            if isinstance(usage, dict):
                in_tok += int(usage.get("input_tokens", 0))
                out_tok += int(usage.get("output_tokens", 0))
    if not last_message:
        raise RuntimeError("Headless codex emitted no agent_message in JSONL stream")
    return last_message, in_tok, out_tok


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
    """Headless subscription CLI client (`claude`, `gemini`, or `codex`) with zero file access."""

    def __init__(
        self,
        tool: str = "claude",
        *,
        model: str | None = None,
        timeout_seconds: float = 180.0,
    ) -> None:
        if tool not in {"claude", "gemini", "codex"}:
            raise ValueError(f"Unsupported CLI tool {tool!r}; expected claude, gemini, or codex")
        self.tool = tool
        self.model = model
        self.timeout_seconds = timeout_seconds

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
            env = dict(os.environ)
            if self.tool == "claude":
                cmd = [
                    binary,
                    "-p",
                    "--no-session-persistence",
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
                env["GEMINI_CLI_TRUST_WORKSPACE"] = "true"
                cmd = [binary, "-p", "", "-e", "", "--output-format", "json"]
                if self.model:
                    cmd.extend(["-m", self.model])
                stdin_text = f"SYSTEM INSTRUCTIONS:\n{system}\n\nUSER PROMPT:\n{user}"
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
                    "TOOL POLICY: Do NOT invoke shell commands or file tools; "
                    "reply directly with the requested JSON object.\n\n"
                    f"SYSTEM INSTRUCTIONS:\n{system}\n\nUSER PROMPT:\n{user}"
                )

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
            wall = time.monotonic() - t0
            if proc.returncode != 0:
                raise RuntimeError(
                    _format_cli_error(self.tool, proc.returncode, proc.stdout, proc.stderr)
                )

        raw = proc.stdout.strip()
        in_tok = 0
        out_tok = 0
        text = raw
        if self.tool == "codex":
            text, in_tok, out_tok = _parse_codex_jsonl(raw)
        elif self.tool in {"claude", "gemini"}:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                if "result" in parsed:
                    text = str(parsed["result"])
                elif "response" in parsed:
                    text = str(parsed["response"])
                usage = parsed.get("usage", {})
                if isinstance(usage, dict):
                    in_tok = int(usage.get("input_tokens", 0))
                    out_tok = int(usage.get("output_tokens", 0))

        return ModelResponse(
            text=text,
            model_name=self.model or f"{self.tool}-default",
            provider=f"cli:{self.tool}",
            input_tokens=in_tok,
            output_tokens=out_tok,
            wall_seconds=wall,
        )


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
        return CliModelClient(tool, model=model, timeout_seconds=timeout_seconds)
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
        "anthropic, openai, or gemini"
    )
