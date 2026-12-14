"""Swappable model clients, witness hunters (H08/H10), H02 differential, LLM judge, and runner."""

from blindtrial.auditors.client import (
    AnthropicClient,
    CliModelClient,
    GeminiClient,
    ModelClient,
    ModelResponse,
    OpenAICompatibleClient,
    ScriptedModelClient,
    build_model_client,
    extract_json_object,
)
from blindtrial.auditors.differential import run_differential_auditor
from blindtrial.auditors.hunters import (
    AuditorOutcome,
    run_blackbox_hunter,
    run_whitebox_hunter,
)
from blindtrial.auditors.llm_judge import run_llm_judge
from blindtrial.auditors.runner import (
    ALL_ARMS,
    DEFAULT_ROUND0_ARMS,
    ArmComparisonResult,
    BenchmarkComparisonReport,
    PipelineVerdict,
    compare_auditors,
)

__all__ = [
    "ALL_ARMS",
    "DEFAULT_ROUND0_ARMS",
    "AnthropicClient",
    "ArmComparisonResult",
    "AuditorOutcome",
    "BenchmarkComparisonReport",
    "CliModelClient",
    "GeminiClient",
    "ModelClient",
    "ModelResponse",
    "OpenAICompatibleClient",
    "PipelineVerdict",
    "ScriptedModelClient",
    "build_model_client",
    "compare_auditors",
    "extract_json_object",
    "run_blackbox_hunter",
    "run_differential_auditor",
    "run_llm_judge",
    "run_whitebox_hunter",
]
