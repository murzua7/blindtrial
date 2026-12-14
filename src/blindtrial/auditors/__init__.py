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

__all__ = [
    "AnthropicClient",
    "CliModelClient",
    "GeminiClient",
    "ModelClient",
    "ModelResponse",
    "OpenAICompatibleClient",
    "ScriptedModelClient",
    "extract_json_object",
]
