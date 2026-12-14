"""Tests for ModelClient adapters, prompt recording, and strict JSON extraction."""

from __future__ import annotations

import pytest

from blindtrial.auditors.client import (
    CliModelClient,
    OpenAICompatibleClient,
    ScriptedModelClient,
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
