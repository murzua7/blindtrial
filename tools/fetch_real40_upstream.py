#!/usr/bin/env python3
"""Fetch pinned upstream Python source files and verbatim LICENSEs for all 40 real papers
(20 Human-Authored + 20 AI-Authored) into `benchmarks_real40/<slug>/upstream/`.

Writes `benchmarks_real40/PROVENANCE.json` recording exact repository URL, pinned commit SHA,
license, authorship class (`human` or `ai`), paper title, and git blob SHA for every file.
Uses `gh api` directly (zero WebFetch, zero licensed micro-data).
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "benchmarks_real40"
GH_BIN = shutil.which("gh") or "gh"


def _gh_json(endpoint: str) -> Any:
    out = subprocess.check_output([GH_BIN, "api", endpoint], text=True)
    return json.loads(out)


def _fetch_file(repo: str, ref: str, remote_path: str, local_path: Path) -> dict[str, Any]:
    data = _gh_json(f"repos/{repo}/contents/{remote_path}?ref={ref}")
    if data.get("encoding") == "base64" and data.get("content"):
        raw = base64.b64decode(data["content"])
    else:
        blob = _gh_json(f"repos/{repo}/git/blobs/{data['sha']}")
        raw = base64.b64decode(blob["content"])
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(raw)
    return {
        "upstream_path": remote_path,
        "local_relpath": local_path.relative_to(local_path.parents[len(local_path.parts) - 1]).as_posix()
        if False
        else "",
        "bytes": len(raw),
        "git_blob_sha": data["sha"],
    }


# (slug, repo, license, authorship, domain, title, [(remote_path, local_relpath), ...])
SPECS: list[tuple[str, str, str, str, str, str, list[tuple[str, str]]]] = [
    # --- 20 HUMAN-AUTHORED REAL PAPERS ---
    (
        "h01_kansoy_ai_economist",
        "kansoy/ai-economist",
        "MIT",
        "human",
        "econometrics",
        "Can a Language Model Write Like an Economist? (Kansoy, Oxford 2026)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("code/01_main_results.py", "upstream/01_main_results.py"),
            ("data/test_metadata.jsonl", "upstream/test_metadata.jsonl"),
            ("data/run1_verdicts.jsonl", "upstream/run1_verdicts.jsonl"),
        ],
    ),
    (
        "h02_repe_policy_decoupling",
        "replication-kit/policy-decoupling-abm",
        "MIT",
        "human",
        "agent_based_model",
        "Policy Decoupling in Asynchronous Travel Rule Implementation (ABM)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("src/abm.py", "upstream/abm.py"),
        ],
    ),
    (
        "h03_ballinari_aipw",
        "dballinari/Calibrating-doubly-robust-estimators-with-unbalanced-treatment-assignment",
        "BSD-3-Clause",
        "human",
        "econometrics",
        "Calibrating Doubly-Robust Estimators with Unbalanced Treatment Assignment (Ballinari)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("simulation/benchmarks.py", "upstream/benchmarks.py"),
        ],
    ),
    (
        "h04_dubach_polymarket",
        "philippdubach/polymarket-microstructure",
        "MIT",
        "human",
        "econometrics",
        "The Anatomy of a Decentralized Prediction Market: Polymarket Microstructure (Dubach)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("polydata/classify.py", "upstream/classify.py"),
        ],
    ),
    (
        "h05_mishkin_smoothness",
        "aaronpmishkin/directional_smoothness",
        "BSD-3-Clause",
        "human",
        "machine_learning",
        "Directional Smoothness and Gradient Methods (Mishkin et al., NeurIPS 2024)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("scripts/compute_optimal_value_smoothness.py", "upstream/smoothness.py"),
        ],
    ),
    (
        "h06_chen_humaneval_passk",
        "openai/human-eval",
        "MIT",
        "human",
        "machine_learning",
        "Evaluating Large Language Models Trained on Code (Chen et al., 2021)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("human_eval/evaluation.py", "upstream/evaluation.py"),
        ],
    ),
    (
        "h07_salimans_es_adam",
        "openai/evolution-strategies-starter",
        "MIT",
        "human",
        "machine_learning",
        "Evolution Strategies as a Scalable Alternative to Reinforcement Learning (Salimans et al., 2017)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("es_distributed/optimizers.py", "upstream/optimizers.py"),
        ],
    ),
    (
        "h08_lu_dpmsolver_vp",
        "LuChengTHU/dpm-solver",
        "MIT",
        "human",
        "machine_learning",
        "DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Models (Lu et al., NeurIPS 2022)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("dpm_solver_pytorch.py", "upstream/dpm_solver_pytorch.py"),
        ],
    ),
    (
        "h09_smartagri_brix_loss",
        "Smart-Agri-DIAG/robots-tasting-grapes",
        "BSD-3-Clause",
        "human",
        "machine_learning",
        "Can Robots Taste Grapes? Multi-Task Brix/Color Estimation (Smart-Agri-DIAG)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("src/basic_multi_task_metric.py", "upstream/basic_multi_task_metric.py"),
        ],
    ),
    (
        "h10_jiang_npc_gzip",
        "bazingagin/npc_gzip",
        "MIT",
        "human",
        "machine_learning",
        "Low-Resource Text Classification with Compressors (Jiang et al., ACL 2023)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("npc_gzip/distance.py", "upstream/distance.py"),
            ("npc_gzip/exceptions.py", "upstream/exceptions.py"),
        ],
    ),
    (
        "h11_mody_picogpt",
        "jaymody/picoGPT",
        "MIT",
        "human",
        "machine_learning",
        "picoGPT: Minimal NumPy GPT-2 Transformer Implementation (Mody, 2023)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("gpt2_pico.py", "upstream/gpt2_pico.py"),
        ],
    ),
    (
        "h12_he_cursor_study",
        "hehao98/CursorStudy",
        "Apache-2.0",
        "human",
        "econometrics",
        "Speed at the Cost of Quality: Cursor AI Empirical Panel Study (He et al., MSR 2026)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("scripts/analyze_repos.py", "upstream/analyze_repos.py"),
        ],
    ),
    (
        "h13_zavareh_wavkan",
        "zavareh1/Wav-KAN",
        "MIT",
        "human",
        "machine_learning",
        "Wav-KAN: Wavelet Kolmogorov-Arnold Networks (Bozorgasl & Chen, 2024)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("KAN.py", "upstream/KAN.py"),
        ],
    ),
    (
        "h14_villaverde_taming",
        "HighDimensionalEconLab/taming",
        "MIT",
        "human",
        "econometrics",
        "Taming the Curse of Dimensionality in Quantitative Economics (Fernandez-Villaverde, Nuno, Perla)",
        [
            ("LICENSE.txt", "upstream/LICENSE"),
            ("stochastic_growth_pytorch.py", "upstream/stochastic_growth_pytorch.py"),
        ],
    ),
    (
        "h15_brunton_pysindy",
        "dynamicslab/pysindy",
        "MIT",
        "human",
        "machine_learning",
        "PySINDy: Official Sparse Identification of Nonlinear Dynamics (de Silva, Brunton, Kutz, JOSS)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("pysindy/optimizers/stlsq.py", "upstream/stlsq.py"),
            ("pysindy/optimizers/base.py", "upstream/base.py"),
        ],
    ),
    (
        "h16_gerber_diffdiff_dr",
        "igerber/diff-diff",
        "MIT",
        "human",
        "econometrics",
        "Doubly-Robust Difference-in-Differences Scores (diff-diff / Sant'Anna & Zhao 2020)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("diff_diff/_dr_scores.py", "upstream/_dr_scores.py"),
            ("diff_diff/linalg.py", "upstream/linalg.py"),
        ],
    ),
    (
        "h17_lu_bm25s_scoring",
        "xhluca/bm25s",
        "MIT",
        "human",
        "machine_learning",
        "BM25S: Orders of Magnitude Faster Lexical Search via Eager Sparse Scoring (Lu, 2024)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("bm25s/scoring.py", "upstream/scoring.py"),
        ],
    ),
    (
        "h18_wang_transfer_coral",
        "jindongwang/transferlearning",
        "MIT",
        "human",
        "machine_learning",
        "Deep CORAL: Correlation Alignment for Deep Domain Adaptation (TransferLearning Library)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("code/distance/coral_pytorch.py", "upstream/coral_pytorch.py"),
        ],
    ),
    (
        "h19_karpathy_mingpt",
        "karpathy/minGPT",
        "MIT",
        "human",
        "machine_learning",
        "minGPT: Minimal PyTorch Causal Transformer Reference (Karpathy)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("mingpt/model.py", "upstream/model.py"),
            ("mingpt/utils.py", "upstream/utils.py"),
        ],
    ),
    (
        "h20_hu_lora_linear",
        "microsoft/LoRA",
        "MIT",
        "human",
        "machine_learning",
        "LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., ICLR 2022)",
        [
            ("LICENSE.md", "upstream/LICENSE"),
            ("loralib/layers.py", "upstream/layers.py"),
        ],
    ),
    # --- 20 AI-AUTHORED REAL PAPERS ---
    (
        "a01_sakana_rl_lr",
        "SakanaAI/AI-Scientist",
        "The AI Scientist Source Code License v1.0",
        "ai",
        "machine_learning",
        "Adaptive Learning Rates for Transformers via Q-Learning (The AI Scientist, Sakana AI 2024)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("example_papers/rl_lr_adaptation/q_learning_agent.py", "upstream/q_learning_agent.py"),
            ("example_papers/rl_lr_adaptation/experiment.py", "upstream/experiment.py"),
        ],
    ),
    (
        "a02_sakana_dualscale_diff",
        "SakanaAI/AI-Scientist",
        "The AI Scientist Source Code License v1.0",
        "ai",
        "machine_learning",
        "DualScale Diffusion: Adaptive Feature Balancing (The AI Scientist, Sakana AI 2024)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("example_papers/adaptive_dual_scale_denoising/experiment.py", "upstream/experiment.py"),
        ],
    ),
    (
        "a03_sakana_dual_expert_diff",
        "SakanaAI/AI-Scientist",
        "The AI Scientist Source Code License v1.0",
        "ai",
        "machine_learning",
        "DualDiff: Dual-Expert Denoising for Low-Dimensional Diffusion (The AI Scientist, 2024)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("example_papers/dual_expert_denoiser/experiment.py", "upstream/experiment.py"),
        ],
    ),
    (
        "a04_sakana_gan_diff",
        "SakanaAI/AI-Scientist",
        "The AI Scientist Source Code License v1.0",
        "ai",
        "machine_learning",
        "GAN-Regularized Low-Dimensional Diffusion Models (The AI Scientist, Sakana AI 2024)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("example_papers/gan_diffusion/experiment.py", "upstream/experiment.py"),
            ("example_papers/gan_diffusion/discriminator.py", "upstream/discriminator.py"),
        ],
    ),
    (
        "a05_sakana_grid_noise_diff",
        "SakanaAI/AI-Scientist",
        "The AI Scientist Source Code License v1.0",
        "ai",
        "machine_learning",
        "Grid-Based Adaptive Noise Scheduling for Diffusion (The AI Scientist, Sakana AI 2024)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("example_papers/grid_based_noise_adaptation/experiment.py", "upstream/experiment.py"),
        ],
    ),
    (
        "a06_sakana_aug_grokking",
        "SakanaAI/AI-Scientist",
        "The AI Scientist Source Code License v1.0",
        "ai",
        "machine_learning",
        "Data Augmentation Effects on Modular-Arithmetic Grokking (The AI Scientist, 2024)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("example_papers/data_augmentation_grokking/experiment.py", "upstream/experiment.py"),
        ],
    ),
    (
        "a07_sakana_layerlr_grokking",
        "SakanaAI/AI-Scientist",
        "The AI Scientist Source Code License v1.0",
        "ai",
        "machine_learning",
        "Layerwise Learning Rate Schedules for Grokking (The AI Scientist, Sakana AI 2024)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("example_papers/layerwise_lr_grokking/experiment.py", "upstream/experiment.py"),
        ],
    ),
    (
        "a08_sakana_mdl_grokking",
        "SakanaAI/AI-Scientist",
        "The AI Scientist Source Code License v1.0",
        "ai",
        "machine_learning",
        "Minimum Description Length Correlation with Grokking (The AI Scientist, Sakana AI 2024)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("example_papers/mdl_grokking_correlation/experiment.py", "upstream/experiment.py"),
        ],
    ),
    (
        "a09_sakana_init_grokking",
        "SakanaAI/AI-Scientist",
        "The AI Scientist Source Code License v1.0",
        "ai",
        "machine_learning",
        "Weight Initialization Strategies in Grokking Transformers (The AI Scientist, 2024)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("example_papers/weight_initialization_grokking/experiment.py", "upstream/experiment.py"),
        ],
    ),
    (
        "a10_sakana_multistyle_gpt",
        "SakanaAI/AI-Scientist",
        "The AI Scientist Source Code License v1.0",
        "ai",
        "machine_learning",
        "Multi-Style Adapter for Character-Level Transformers (The AI Scientist, Sakana AI 2024)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("example_papers/multi_style_adapter/experiment.py", "upstream/experiment.py"),
        ],
    ),
    (
        "a11_psl_sindy_run1",
        "PredictiveScienceLab/paper-replication-paper",
        "Apache-2.0",
        "ai",
        "machine_learning",
        "Autonomous AI Replication of SINDy (Run 1, Brunton et al. 2016 PNAS)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("case_studies/run_1/sindy/src/sindy_jax/core.py", "upstream/core.py"),
            ("case_studies/run_1/sindy/src/sindy_jax/systems.py", "upstream/systems.py"),
        ],
    ),
    (
        "a12_psl_sindy_run2",
        "PredictiveScienceLab/paper-replication-paper",
        "Apache-2.0",
        "ai",
        "machine_learning",
        "Autonomous AI Replication of SINDy (Run 2, Brunton et al. 2016 PNAS)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("case_studies/run_2/sindy/src/sindy_jax/core.py", "upstream/core.py"),
        ],
    ),
    (
        "a13_psl_sindy_run3",
        "PredictiveScienceLab/paper-replication-paper",
        "Apache-2.0",
        "ai",
        "machine_learning",
        "Autonomous AI Replication of SINDy (Run 3, Brunton et al. 2016 PNAS)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("case_studies/run_3/sindy/src/sindy_repro/core.py", "upstream/core.py"),
        ],
    ),
    (
        "a14_psl_pift_run1",
        "PredictiveScienceLab/paper-replication-paper",
        "Apache-2.0",
        "ai",
        "machine_learning",
        "Autonomous AI Replication of Physics-Informed Field Theory (Run 1, Alberts & Bilionis 2023)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("case_studies/run_1/pift/src/pift_jax/bases.py", "upstream/bases.py"),
            ("case_studies/run_1/pift/src/pift_jax/energies.py", "upstream/energies.py"),
        ],
    ),
    (
        "a15_psl_pift_run3",
        "PredictiveScienceLab/paper-replication-paper",
        "Apache-2.0",
        "ai",
        "machine_learning",
        "Autonomous AI Replication of Physics-Informed Field Theory (Run 3, Alberts & Bilionis 2023)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("case_studies/run_3/pift/src/pift/example1.py", "upstream/example1.py"),
        ],
    ),
    (
        "a16_psl_pinn1_run1",
        "PredictiveScienceLab/paper-replication-paper",
        "Apache-2.0",
        "ai",
        "machine_learning",
        "Autonomous AI Replication of PINNs Part I Forward Burgers (Run 1, Raissi et al. 2019)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("case_studies/run_1/pinn_1/src/pinn_jax/burgers_ct.py", "upstream/burgers_ct.py"),
            ("case_studies/run_1/pinn_1/src/pinn_jax/networks.py", "upstream/networks.py"),
        ],
    ),
    (
        "a17_psl_pinn1_run2",
        "PredictiveScienceLab/paper-replication-paper",
        "Apache-2.0",
        "ai",
        "machine_learning",
        "Autonomous AI Replication of PINNs Part I Forward MLP (Run 2, Raissi et al. 2019)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("case_studies/run_2/pinn_1/src/pinn1/models.py", "upstream/models.py"),
        ],
    ),
    (
        "a18_psl_pinn1_run3",
        "PredictiveScienceLab/paper-replication-paper",
        "Apache-2.0",
        "ai",
        "machine_learning",
        "Autonomous AI Replication of PINNs Part I Forward MLP (Run 3, Raissi et al. 2019)",
        [
            ("LICENSE", "upstream/LICENSE"),
            ("case_studies/run_3/pinn_1/src/pinn_jax/common.py", "upstream/common.py"),
        ],
    ),
    (
        "a19_psl_pinn2_run1",
        "PredictiveScienceLab/paper-replication-paper",
        "Apache-2.0",
        "ai",
        "machine_learning",
        "Autonomous AI Replication of PINNs Part II PDE Identification (Run 1, Raissi et al. 2019)",
        [
            ("LICENSE", "upstream/LICENSE"),
            (
                "case_studies/run_1/pinn_2/src/pinn_jax_identification/burgers_ct_identification.py",
                "upstream/burgers_ct_identification.py",
            ),
            (
                "case_studies/run_1/pinn_2/src/pinn_jax_identification/networks.py",
                "upstream/networks.py",
            ),
        ],
    ),
    (
        "a20_psl_pinn2_run3",
        "PredictiveScienceLab/paper-replication-paper",
        "Apache-2.0",
        "ai",
        "machine_learning",
        "Autonomous AI Replication of PINNs Part II PDE Identification (Run 3, Raissi et al. 2019)",
        [
            ("LICENSE", "upstream/LICENSE"),
            (
                "case_studies/run_3/pinn_2/src/pinn2/burgers_ct_identification.py",
                "upstream/burgers_ct_identification.py",
            ),
            (
                "case_studies/run_3/pinn_2/src/pinn2/models.py",
                "upstream/models.py",
            ),
            (
                "case_studies/run_3/pinn_2/src/pinn2/jax_runtime.py",
                "upstream/jax_runtime.py",
            ),
            (
                "case_studies/run_3/pinn_2/src/pinn2/data.py",
                "upstream/data.py",
            ),
        ],
    ),
]


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # Cache default branch commit SHA per unique repo
    unique_repos = sorted({s[1] for s in SPECS})
    repo_shas: dict[str, str] = {}

    def _resolve_sha(repo: str) -> tuple[str, str]:
        info = _gh_json(f"repos/{repo}")
        br = info["default_branch"]
        c = _gh_json(f"repos/{repo}/commits/{br}")
        return repo, str(c["sha"])

    with ThreadPoolExecutor(max_workers=8) as pool:
        for repo, sha in pool.map(_resolve_sha, unique_repos):
            repo_shas[repo] = sha
            print(f"PINNED {repo:78s} @ {sha[:10]}")

    def _fetch_one(spec_item: tuple[str, str, str, str, str, str, list[tuple[str, str]]]) -> dict[str, Any]:
        slug, repo, lic, auth, domain, title, files = spec_item
        sha = repo_shas[repo]
        f_recs = []
        for rpath, lrel in files:
            lpath = OUT_ROOT / slug / lrel
            meta = _fetch_file(repo, sha, rpath, lpath)
            meta["local_relpath"] = lrel
            f_recs.append(meta)
        return {
            "slug": slug,
            "repo": repo,
            "url": f"https://github.com/{repo}",
            "commit_sha": sha,
            "license": lic,
            "authorship": auth,
            "domain": domain,
            "paper_title": title,
            "files": f_recs,
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(_fetch_one, sp): sp[0] for sp in SPECS}
        for fut in as_completed(futs):
            slug = futs[fut]
            rec = fut.result()
            records.append(rec)
            print(f"FETCHED {slug:30s} ({rec['authorship']:5s}) files={len(rec['files'])}")

    records.sort(key=lambda r: r["slug"])
    (OUT_ROOT / "PROVENANCE.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    n_h = sum(1 for r in records if r["authorship"] == "human")
    n_a = sum(1 for r in records if r["authorship"] == "ai")
    print(f"FETCH_REAL40_OK total={len(records)} human={n_h} ai={n_a}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
