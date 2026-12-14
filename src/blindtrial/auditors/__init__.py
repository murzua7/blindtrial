"""Swappable model clients, witness hunters (H08/H10), LLM-as-a-judge baseline, and runner."""

from blindtrial.auditors.client import (
    AnthropicClient,
    CliModelClient,
    GeminiClient,
    ModelClient,
    ModelResponse,
    OpenAICompatibleClient,
    ScriptedModelClient,
    extract_json_object,
)
from blindtrial.auditors.hunters import (
    AuditorOutcome,
    run_blackbox_hunter,
    run_whitebox_hunter,
)
from blindtrial.auditors.llm_judge import run_llm_judge

__all__ = [
    "AnthropicClient",
    "AuditorOutcome",
    "CliModelClient",
    "GeminiClient",
    "ModelClient",
    "ModelResponse",
    "OpenAICompatibleClient",
    "ScriptedModelClient",
    "extract_json_object",
    "run_blackbox_hunter",
    "run_llm_judge",
    "run_whitebox_hunter",
]
