"""Tests for ModelClient adapters, prompt recording, and strict JSON extraction."""

from __future__ import annotations

import pytest

from blindtrial.auditors.client import (
    CliModelClient,
    OpenAICompatibleClient,
    ScriptedModelClient,
    _parse_codex_jsonl,
    extract_json_object,
)


def test_extract_json_object_handles_fences_and_rejects_garbage() -> None:
    assert extract_json_object('{"status": "pass"}') == {"status": "pass"}
    fenced = 'Sure, here it is:\n```json\n{"status": "convict", "code": "x=1"}\n```\nDone.'
    assert extract_json_object(fenced) == {"status": "convict", "code": "x=1"}
    with pytest.raises(ValueError):
        extract_json_object("[1, 2, 3]")
    with pytest.raises(ValueError):
        extract_json_object("no json here")


def test_scripted_client_records_prompts_and_fails_loud_when_exhausted() -> None:
    client = ScriptedModelClient(['{"ok": true}'])
    resp = client.complete("sys", "usr")
    assert resp.text == '{"ok": true}'
    assert client.prompts == [("sys", "usr")]
    with pytest.raises(IndexError, match="exhausted"):
        client.complete("sys2", "usr2")


def test_clients_reject_missing_key_or_unknown_cli() -> None:
    client = OpenAICompatibleClient("gpt-5", api_key_env="BLINDTRIAL_NONEXISTENT_KEY_XYZ")
    with pytest.raises(RuntimeError, match="BLINDTRIAL_NONEXISTENT_KEY_XYZ"):
        client.complete("sys", "usr")
    with pytest.raises(ValueError, match="Unsupported CLI tool"):
        CliModelClient("unknown_tool")


def test_parse_codex_jsonl_extracts_tokens_and_refuses_tool_execution() -> None:
    clean_stream = "\n".join(
        [
            '{"type":"thread.started","thread_id":"t1"}',
            '{"type":"item.completed","item":{"id":"i0","type":"agent_message","text":"{\\"ok\\":1}"}}',
            '{"type":"turn.completed","usage":{"input_tokens":120,"output_tokens":15}}',
        ]
    )
    text, in_tok, out_tok = _parse_codex_jsonl(clean_stream)
    assert text == '{"ok":1}'
    assert in_tok == 120
    assert out_tok == 15

    peeking_stream = "\n".join(
        [
            '{"type":"item.completed","item":{"id":"i0","type":"command_execution","command":"ls"}}',
            '{"type":"item.completed","item":{"id":"i1","type":"agent_message","text":"{}"}}',
        ]
    )
    with pytest.raises(RuntimeError, match="forbidden tool"):
        _parse_codex_jsonl(peeking_stream)
