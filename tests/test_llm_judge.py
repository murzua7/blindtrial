"""Dedicated unit tests for static LLM-as-a-judge baseline (`llm_judge.py`)."""

from __future__ import annotations

from pathlib import Path

from blindtrial.auditors.client import ScriptedModelClient
from blindtrial.auditors.llm_judge import run_llm_judge
from blindtrial.benchmark.starter import materialize_starter_benchmark
from blindtrial.spec import VerdictStatus


def test_llm_judge_pass_convict_and_error_paths_with_contract_alignment(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6")
    ml_pair = pairs[0]

    c_pass = ScriptedModelClient(['{"status": "pass", "reason": "Clean train-only fit."}'])
    o_pass = run_llm_judge(ml_pair.clean_repo, ml_pair.contract, c_pass)
    assert o_pass.status == VerdictStatus.PASS
    assert o_pass.convicting_verdict is None
    assert "numeric_tolerance" in c_pass.prompts[0][1]
    assert "is_scale_invariant" in c_pass.prompts[0][1]

    c_conv = ScriptedModelClient(['{"status": "convict", "reason": "Pre-split scaling."}'])
    o_conv = run_llm_judge(ml_pair.buggy_repo, ml_pair.contract, c_conv)
    assert o_conv.status == VerdictStatus.CONVICT

    c_unk = ScriptedModelClient(['{"status": "maybe", "reason": "unsure"}'])
    o_unk = run_llm_judge(ml_pair.clean_repo, ml_pair.contract, c_unk)
    assert o_unk.status == VerdictStatus.ERROR
    assert "Unrecognized" in o_unk.reason
