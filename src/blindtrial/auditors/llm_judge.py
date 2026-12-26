"""Standalone LLM-as-a-judge code-review baseline (reads source code, zero execution).

This baseline exists strictly for head-to-head benchmarking against container-verified
auditors (H08, H10, H02, H03). It is NEVER a valid verification gate inside BlindTrial.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from blindtrial.auditors.client import ModelClient, extract_json_object
from blindtrial.auditors.hunters import AuditorOutcome, _collect_source_bundle
from blindtrial.spec import ExperimentContract, VerdictStatus

_JUDGE_SYSTEM_PROMPT = """\
You are a scientific code reviewer performing static code review (no code execution).
Read the scientific contract, tolerances, data header preview, and Python source code below.
Decide whether the implementation contains a genuine silent scientific bug that corrupts
results on valid datasets matching the contract (such as train/test leakage, target peeking,
wrong lag or formula specification, broken accounting conservation, or wrong scaling) OR is
clean and faithful to the stated contract.
Do NOT convict clean implementations over harmless defensive guards that do not alter results
on valid datasets matching the contract.

Return ONLY a single JSON object (no surrounding prose):
{
  "status": "pass" | "convict",
  "reason": "Concise 1-2 sentence explanation."
}
"""


def run_llm_judge(
    repo_dir: Path,
    contract: ExperimentContract,
    client: ModelClient,
    *,
    script_relpath: str = "run.py",
    data_relpath: str = "data.csv",
) -> AuditorOutcome:
    """Run static LLM-as-a-judge review on target source code with zero container execution."""
    t0 = time.monotonic()
    data_preview = (repo_dir / data_relpath).read_text(encoding="utf-8").splitlines()[:4]
    sources = _collect_source_bundle(repo_dir, script_relpath=script_relpath)
    meta = {
        "contract_name": contract.name,
        "domain": contract.domain.value,
        "methods_summary": contract.methods_summary,
        "primary_metric": contract.primary_metric,
        "is_time_series": contract.is_time_series,
        "is_scale_invariant": contract.is_scale_invariant,
        "leakage_tolerance": contract.leakage_tolerance,
        "numeric_tolerance": contract.numeric_tolerance,
        "seed_stability_tolerance": contract.seed_stability_tolerance,
        "disambiguated_rules": list(contract.disambiguated_rules),
        "data_preview_lines": data_preview,
    }
    user_prompt = (
        f"CONTRACT:\n{json.dumps(meta, indent=2, sort_keys=True)}\n\n"
        f"SOURCE CODE:\n{sources}\n\n"
        "Return your JSON verdict now."
    )
    t_llm = time.monotonic()
    resp = client.complete(_JUDGE_SYSTEM_PROMPT, user_prompt, temperature=0.0, max_tokens=512)
    llm_s = resp.wall_seconds if resp.wall_seconds > 0.0 else (time.monotonic() - t_llm)
    wall = time.monotonic() - t0
    try:
        parsed = extract_json_object(resp.text)
    except (json.JSONDecodeError, ValueError) as exc:
        return AuditorOutcome(
            auditor_name="baseline_llm_judge",
            status=VerdictStatus.ERROR,
            turns_used=1,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            wall_seconds=wall,
            reason=f"LLM-as-a-judge emitted invalid JSON: {exc}",
            llm_seconds=llm_s,
        )

    raw_status = str(parsed.get("status", "")).strip().lower()
    reason = str(parsed.get("reason", ""))
    if raw_status == "convict":
        status = VerdictStatus.CONVICT
    elif raw_status == "pass":
        status = VerdictStatus.PASS
    else:
        return AuditorOutcome(
            auditor_name="baseline_llm_judge",
            status=VerdictStatus.ERROR,
            turns_used=1,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            wall_seconds=wall,
            reason=f"Unrecognized LLM-as-a-judge status {raw_status!r}",
            llm_seconds=llm_s,
        )

    return AuditorOutcome(
        auditor_name="baseline_llm_judge",
        status=status,
        turns_used=1,
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
        wall_seconds=wall,
        convicting_verdict=None,
        reason=reason,
        history=(f"Static judge verdict={status.value}: {reason}",),
        llm_seconds=llm_s,
    )
