"""Tests for ModelClient adapters, 6-backend mock parity, zero-tool guards, and JSON parsing."""

from __future__ import annotations

import io
import json
import subprocess
import urllib.error
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from blindtrial.auditors.client import (
    AnthropicClient,
    CliModelClient,
    GeminiClient,
    OpenAICompatibleClient,
    ScriptedModelClient,
    _parse_claude_json,
    _parse_codex_jsonl,
    _parse_gemini_cli_json,
    _sanitize_url,
    _scrubbed_cli_env,
    extract_json_object,
)


def test_extract_json_object_handles_fences_trailing_prose_and_refuses_nan() -> None:
    assert extract_json_object('{"status": "pass"}') == {"status": "pass"}
    assert extract_json_object('{"action": "stop"}\nNote: done.') == {"action": "stop"}
    fenced = 'Sure, here it is:\n```json\n{"status": "convict", "code": "x=1"}\n```\nDone.'
    assert extract_json_object(fenced) == {"status": "convict", "code": "x=1"}
    with pytest.raises(ValueError):
        extract_json_object("[1, 2, 3]")
    with pytest.raises(ValueError):
        extract_json_object("no json here")
    with pytest.raises(ValueError, match="Non-finite"):
        extract_json_object('{"x": NaN}')
    with pytest.raises(ValueError, match="Non-finite"):
        extract_json_object('{"x": Infinity}')


@given(
    payload=st.dictionaries(
        keys=st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=12),
        values=st.one_of(
            st.integers(min_value=-1000, max_value=1000),
            st.floats(allow_nan=False, allow_infinity=False, width=32),
            st.text(alphabet="abc123 ", max_size=20),
            st.booleans(),
        ),
        min_size=1,
        max_size=6,
    ),
    prefix=st.sampled_from(["", "Result:\n", "```json\n"]),
    suffix=st.sampled_from(["", "\nTrailing note.", "\n```\nDone."]),
)
def test_hypothesis_extract_json_object_roundtrips_arbitrary_finite_dicts(
    payload: dict[str, Any], prefix: str, suffix: str
) -> None:
    if prefix == "```json\n" and "```" not in suffix:
        suffix = "\n```"
    raw = f"{prefix}{json.dumps(payload, allow_nan=False)}{suffix}"
    assert extract_json_object(raw) == payload


def test_scripted_client_records_prompts_and_fails_loud_when_exhausted() -> None:
    client = ScriptedModelClient(['{"ok": true}'])
    resp = client.complete("sys", "usr")
    assert resp.text == '{"ok": true}'
    assert client.prompts == [("sys", "usr")]
    with pytest.raises(IndexError, match="exhausted"):
        client.complete("sys2", "usr2")


def test_clients_reject_missing_key_bad_timeout_or_unknown_cli() -> None:
    client = OpenAICompatibleClient("gpt-5", api_key_env="BLINDTRIAL_NONEXISTENT_KEY_XYZ")
    with pytest.raises(RuntimeError, match="BLINDTRIAL_NONEXISTENT_KEY_XYZ"):
        client.complete("sys", "usr")
    with pytest.raises(ValueError, match="Unsupported CLI tool"):
        CliModelClient("unknown_tool")
    with pytest.raises(ValueError, match="timeout_seconds"):
        OpenAICompatibleClient("gpt-5", timeout_seconds=True)
    with pytest.raises(ValueError, match="timeout_seconds"):
        GeminiClient("gemini-2.5-flash", timeout_seconds=float("nan"))


def test_http_adapters_mock_parity_and_gemini_key_never_leaks_in_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._data = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    # 1. OpenAI happy path + usage=null safety
    monkeypatch.setenv("TEST_OAI_KEY", "sk-secret")
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout: _FakeResp(
            {"choices": [{"message": {"content": '{"ok": 1}'}}], "usage": None}
        ),
    )
    oai = OpenAICompatibleClient("gpt-4o-mini", api_key_env="TEST_OAI_KEY")
    r_oai = oai.complete("sys", "usr")
    assert r_oai.text == '{"ok": 1}'
    assert r_oai.input_tokens == 0

    # 2. Anthropic happy path + cache token accounting
    monkeypatch.setenv("TEST_ANT_KEY", "ant-secret")
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout: _FakeResp(
            {
                "content": [{"type": "text", "text": '{"ok": 2}'}],
                "usage": {
                    "input_tokens": 10,
                    "cache_read_input_tokens": 20,
                    "cache_creation_input_tokens": 5,
                    "output_tokens": 7,
                },
            }
        ),
    )
    ant = AnthropicClient("claude-sonnet-4-6", api_key_env="TEST_ANT_KEY")
    r_ant = ant.complete("sys", "usr")
    assert r_ant.text == '{"ok": 2}'
    assert r_ant.input_tokens == 35
    assert r_ant.output_tokens == 7

    # 3. Gemini uses x-goog-api-key header (NOT URL query!) and never leaks key on HTTP 429
    monkeypatch.setenv("TEST_GEM_KEY", "SUPER_SECRET_GEMINI_9988")
    seen_req: dict[str, Any] = {}

    def _capture_gemini(req: Any, timeout: float) -> _FakeResp:
        seen_req["url"] = req.full_url
        seen_req["headers"] = dict(req.header_items())
        return _FakeResp(
            {
                "candidates": [{"content": {"parts": [{"text": '{"ok": 3}'}]}}],
                "usageMetadata": {
                    "promptTokenCount": 40,
                    "candidatesTokenCount": 8,
                    "thoughtsTokenCount": 12,
                },
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", _capture_gemini)
    gem = GeminiClient("gemini-2.5-flash", api_key_env="TEST_GEM_KEY")
    r_gem = gem.complete("sys", "usr")
    assert r_gem.text == '{"ok": 3}'
    assert r_gem.input_tokens == 40
    assert r_gem.output_tokens == 20
    assert "SUPER_SECRET_GEMINI_9988" not in seen_req["url"]
    assert seen_req["headers"].get("X-goog-api-key") == "SUPER_SECRET_GEMINI_9988"

    def _raise_429(req: Any, timeout: float) -> Any:
        raise urllib.error.HTTPError(
            req.full_url + "?key=SHOULD_BE_STRIPPED",
            429,
            "Too Many Requests",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b"rate limit"),
        )

    monkeypatch.setattr("urllib.request.urlopen", _raise_429)
    with pytest.raises(RuntimeError) as exc_info:
        gem.complete("sys", "usr")
    assert "SUPER_SECRET_GEMINI_9988" not in str(exc_info.value)
    assert "SHOULD_BE_STRIPPED" not in str(exc_info.value)


def test_cli_parsers_enforce_zero_tool_allowlists_and_single_turn_guards() -> None:
    clean_codex = "\n".join(
        [
            '{"type":"thread.started","thread_id":"t1"}',
            '{"type":"item.completed","item":{"id":"i0","type":"agent_message","text":"{\\"ok\\":1}"}}',
            '{"type":"turn.completed","usage":{"input_tokens":120,"output_tokens":15}}',
        ]
    )
    assert _parse_codex_jsonl(clean_codex) == ('{"ok":1}', 120, 15)

    # Rejects unlisted tool item on item.started AND multi-turn AND malformed JSONL
    with pytest.raises(RuntimeError, match="forbidden item"):
        _parse_codex_jsonl('{"type":"item.started","item":{"type":"apply_patch"}}')
    with pytest.raises(RuntimeError, match="internal turns"):
        extra_turn = '\n{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":1}}'
        _parse_codex_jsonl(clean_codex + extra_turn)
    with pytest.raises(RuntimeError, match="Malformed JSONL"):
        _parse_codex_jsonl("not json\n" + clean_codex)

    # Claude strict JSON + cache tokens + denial/error checks
    claude_ok = json.dumps(
        {
            "result": '{"ok": 2}',
            "is_error": False,
            "num_turns": 1,
            "permission_denials": [],
            "usage": {"input_tokens": 5, "cache_read_input_tokens": 50, "output_tokens": 9},
        }
    )
    assert _parse_claude_json(claude_ok) == ('{"ok": 2}', 55, 9)
    with pytest.raises(RuntimeError, match="forbidden tool"):
        _parse_claude_json(json.dumps({"result": "{}", "permission_denials": [{"tool": "Bash"}]}))
    with pytest.raises(RuntimeError, match="Malformed JSON"):
        _parse_claude_json("raw non-json stdout")

    # Gemini CLI nested stats + zero-tool check
    gem_ok = json.dumps(
        {
            "response": '{"ok": 3}',
            "stats": {
                "tools": {"totalCalls": 0},
                "models": {
                    "gemini-2.5": {
                        "tokens": {"prompt": 80, "candidates": 12, "thoughts": 4}
                    }
                },
            },
        }
    )
    assert _parse_gemini_cli_json(gem_ok) == ('{"ok": 3}', 80, 16)
    with pytest.raises(RuntimeError, match="tool calls"):
        _parse_gemini_cli_json(
            json.dumps({"response": "{}", "stats": {"tools": {"totalCalls": 2}}})
        )


def test_cli_model_client_timeout_normalizes_to_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("shutil.which", lambda tool: "/usr/bin/codex")

    def _timeout(*args: object, **kwargs: object) -> Any:
        raise subprocess.TimeoutExpired(cmd=["codex"], timeout=1.0)

    monkeypatch.setattr("subprocess.run", _timeout)
    cli = CliModelClient("codex", timeout_seconds=1.0)
    with pytest.raises(RuntimeError, match="timed out"):
        cli.complete("sys", "usr")


def test_round2_client_security_url_userinfo_env_scrub_and_strict_parsers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _sanitize_url("https://user:secret@api.example.com:8443/v1?key=abc#frag") == (
        "https://api.example.com:8443/v1"
    )
    monkeypatch.setenv("TOP_SECRET_CREDENTIAL", "do-not-leak")
    monkeypatch.setenv("PWD", "/secret/path")
    scrubbed = _scrubbed_cli_env("codex")
    assert "TOP_SECRET_CREDENTIAL" not in scrubbed
    assert "PWD" not in scrubbed

    with pytest.raises(RuntimeError, match="failure event"):
        _parse_codex_jsonl('{"type":"turn.failed","error":{"message":"rate limit"}}')
    with pytest.raises(RuntimeError, match="forbidden item"):
        _parse_codex_jsonl('{"type":"item.completed","item":{"text":"no type"}}')
    with pytest.raises(RuntimeError, match="reported error"):
        _parse_gemini_cli_json(json.dumps({"error": "quota exceeded", "stats": {}}))
    with pytest.raises(RuntimeError, match="missing required 'stats'"):
        _parse_gemini_cli_json(json.dumps({"response": '{"ok": 1}'}))

    monkeypatch.setattr("shutil.which", lambda tool: f"/usr/bin/{tool}")

    class _FakeProc:
        returncode = 0
        stdout = (
            '{"type":"item.completed","item":{"type":"agent_message","text":"{\\"ok\\": 7}"}}\n'
            '{"type":"turn.completed","usage":{"input_tokens":40,"output_tokens":5}}\n'
        )
        stderr = ""

    monkeypatch.setattr("subprocess.run", lambda *a, **kw: _FakeProc())
    resp = CliModelClient("codex", timeout_seconds=5.0).complete("sys", "usr")
    assert resp.text == '{"ok": 7}'
    assert resp.input_tokens == 40
    assert resp.output_tokens == 5


def test_parse_agy_stream_json_valid_and_zero_tool_enforcement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from blindtrial.auditors.client import _parse_agy_stream_json, build_model_client

    good_stream = "\n".join(
        [
            json.dumps({"event": "init", "init": {"model": "gemini-4-hydrogen-medium"}}),
            json.dumps({"event": "step_update", "step_update": {"step_type": "user_input"}}),
            json.dumps({"event": "step_update", "step_update": {"step_type": "agent_response"}}),
            json.dumps(
                {
                    "event": "result",
                    "result": {
                        "status": "SUCCESS",
                        "response": '{"action": "stop", "reason": "ok"}',
                        "num_turns": 1,
                        "usage": {"input_tokens": 1200, "output_tokens": 45},
                    },
                }
            ),
        ]
    )
    txt, in_t, out_t = _parse_agy_stream_json(good_stream)
    assert '"action": "stop"' in txt
    assert in_t == 1200 and out_t == 45

    # Rejects any tool step_type
    tool_stream = "\n".join(
        [
            json.dumps({"event": "step_update", "step_update": {"step_type": "run_command"}}),
            json.dumps(
                {
                    "event": "result",
                    "result": {
                        "status": "SUCCESS",
                        "response": "{}",
                        "num_turns": 1,
                        "usage": {"input_tokens": 10, "output_tokens": 5},
                    },
                }
            ),
        ]
    )
    with pytest.raises(RuntimeError, match="forbidden tool"):
        _parse_agy_stream_json(tool_stream)

    # Rejects num_turns != 1
    multi_turn = json.dumps(
        {
            "event": "result",
            "result": {
                "status": "SUCCESS",
                "response": "{}",
                "num_turns": 2,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        }
    )
    with pytest.raises(RuntimeError, match="num_turns==1"):
        _parse_agy_stream_json(multi_turn)

    # Verify build_model_client + scrubbed env + CLI flags for cli:agy
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    env_agy = _scrubbed_cli_env("agy")
    assert "OPENAI_API_KEY" not in env_agy
    assert "ANTHROPIC_API_KEY" not in env_agy

    captured: dict[str, Any] = {}

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["input"] = kwargs.get("input", "")
        return subprocess.CompletedProcess(cmd, 0, stdout=good_stream, stderr="")

    monkeypatch.setattr("blindtrial.auditors.client.shutil.which", lambda _: "/usr/bin/agy")
    monkeypatch.setattr("blindtrial.auditors.client.subprocess.run", _fake_run)
    cli = build_model_client("cli:agy", model="gemini-4-hydrogen-medium")
    assert isinstance(cli, CliModelClient)
    resp = cli.complete("sys", "usr")
    assert resp.provider == "cli:agy"
    assert resp.input_tokens == 1200 and resp.output_tokens == 45
    assert "--input-format" in captured["cmd"] and "stream-json" in captured["cmd"]
    assert "--output-format" in captured["cmd"]
    assert "-p" not in captured["cmd"]
    assert "--mode" in captured["cmd"] and "plan" in captured["cmd"]
    assert "--sandbox" in captured["cmd"]
    sent_payload = json.loads(str(captured["input"]).strip())
    assert sent_payload["event"] == "user"
    assert "USER PROMPT:\nusr" in sent_payload["message"]["content"]

    # >200 KiB prompt must flow cleanly via stdin (never argv MAX_ARG_STRLEN)
    huge_user = "x" * 210_000
    resp_huge = cli.complete("sys", huge_user)
    assert resp_huge.provider == "cli:agy"
    assert all(len(arg) < 1024 for arg in captured["cmd"])
    huge_payload = json.loads(str(captured["input"]).strip())
    assert len(huge_payload["message"]["content"]) > 210_000
