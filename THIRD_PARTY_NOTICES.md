# Third-Party Notices and Benchmark Attributions

All original BlindTrial software (`src/`, `tests/`, `tools/`, `docs/`, `docker/`, `.github/`, `holdout_sealed/`, and `protocol/`) is licensed under the Massachusetts Institute of Technology (MIT) License in `LICENSE`.

The benchmark directories listed below preserve pinned, verbatim upstream snapshots from public scientific and artificial intelligence (AI)-discovered algorithm repositories strictly for reproducible auditing evaluation. Each upstream snapshot retains its original license, and a verbatim copy of the upstream license file is preserved inside every benchmark directory under `upstream/LICENSE`.

## Scope Notice for Sakana AI Benchmark Snapshots (`The AI Scientist Source Code License v1.0`)

Eleven benchmark directories (`benchmarks_real/ai_ml_sakana_qlearning` and `benchmarks_real40/a01_sakana_rl_lr` through `benchmarks_real40/a10_sakana_multistyle_gpt`) preserve pinned excerpts from `SakanaAI/AI-Scientist` under `The AI Scientist Source Code License v1.0` (based on the Responsible AI Source Code License v1.1). In accordance with Sections 3.1, 3.2, and 3.3 of that license:

1. A complete copy of `The AI Scientist Source Code License v1.0` is included verbatim in each of those eleven directories (`upstream/LICENSE`).
2. Any use, reproduction, or redistribution of those eleven benchmark excerpts remains strictly subject to Section 3.2 of `The AI Scientist Source Code License v1.0` (prohibiting prohibited surveillance, unwatermarked synthetic media, autonomous healthcare diagnosis/insurance prediction, criminal profiling, and undisclosed machine-generated scientific manuscripts) as an enforceable condition under Section 3.3.
3. None of those excerpts are linked into or shipped inside the `blindtrial` Python package wheel (`src/blindtrial/`), which contains zero third-party code and is 100% MIT-licensed.

## Complete Per-Bank Upstream Attribution Table

### `benchmarks_real/` (Initial 4-Paper Real-World Replication Bank (v0.6.0), 4 entries)

| Slug | Upstream Repository | Pinned Commit | License | Authorship |
|---|---|---|---|---|
| `human_econ_ai_economist` | `kansoy/ai-economist` | `70b40a88a3eb` | MIT | human |
| `human_abm_policy_decoupling` | `replication-kit/policy-decoupling-abm` | `62cf6652a7a3` | MIT | human |
| `ai_ml_sakana_qlearning` | `SakanaAI/AI-Scientist` | `22eb79b747d6` | The AI Scientist Source Code License v1.0 | ai |
| `ai_dyn_sindy_jax` | `PredictiveScienceLab/paper-replication-paper` | `e030a7b5dc62` | Apache-2.0 | ai |

### `benchmarks_real40/` (40-Paper Real-World Replication Bank (v0.7.0), 40 entries)

| Slug | Upstream Repository | Pinned Commit | License | Authorship |
|---|---|---|---|---|
| `a01_sakana_rl_lr` | `SakanaAI/AI-Scientist` | `22eb79b747d6` | The AI Scientist Source Code License v1.0 | ai |
| `a02_sakana_dualscale_diff` | `SakanaAI/AI-Scientist` | `22eb79b747d6` | The AI Scientist Source Code License v1.0 | ai |
| `a03_sakana_dual_expert_diff` | `SakanaAI/AI-Scientist` | `22eb79b747d6` | The AI Scientist Source Code License v1.0 | ai |
| `a04_sakana_gan_diff` | `SakanaAI/AI-Scientist` | `22eb79b747d6` | The AI Scientist Source Code License v1.0 | ai |
| `a05_sakana_grid_noise_diff` | `SakanaAI/AI-Scientist` | `22eb79b747d6` | The AI Scientist Source Code License v1.0 | ai |
| `a06_sakana_aug_grokking` | `SakanaAI/AI-Scientist` | `22eb79b747d6` | The AI Scientist Source Code License v1.0 | ai |
| `a07_sakana_layerlr_grokking` | `SakanaAI/AI-Scientist` | `22eb79b747d6` | The AI Scientist Source Code License v1.0 | ai |
| `a08_sakana_mdl_grokking` | `SakanaAI/AI-Scientist` | `22eb79b747d6` | The AI Scientist Source Code License v1.0 | ai |
| `a09_sakana_init_grokking` | `SakanaAI/AI-Scientist` | `22eb79b747d6` | The AI Scientist Source Code License v1.0 | ai |
| `a10_sakana_multistyle_gpt` | `SakanaAI/AI-Scientist` | `22eb79b747d6` | The AI Scientist Source Code License v1.0 | ai |
| `a11_psl_sindy_run1` | `PredictiveScienceLab/paper-replication-paper` | `e030a7b5dc62` | Apache-2.0 | ai |
| `a12_psl_sindy_run2` | `PredictiveScienceLab/paper-replication-paper` | `e030a7b5dc62` | Apache-2.0 | ai |
| `a13_psl_sindy_run3` | `PredictiveScienceLab/paper-replication-paper` | `e030a7b5dc62` | Apache-2.0 | ai |
| `a14_psl_pift_run1` | `PredictiveScienceLab/paper-replication-paper` | `e030a7b5dc62` | Apache-2.0 | ai |
| `a15_psl_pift_run3` | `PredictiveScienceLab/paper-replication-paper` | `e030a7b5dc62` | Apache-2.0 | ai |
| `a16_psl_pinn1_run1` | `PredictiveScienceLab/paper-replication-paper` | `e030a7b5dc62` | Apache-2.0 | ai |
| `a17_psl_pinn1_run2` | `PredictiveScienceLab/paper-replication-paper` | `e030a7b5dc62` | Apache-2.0 | ai |
| `a18_psl_pinn1_run3` | `PredictiveScienceLab/paper-replication-paper` | `e030a7b5dc62` | Apache-2.0 | ai |
| `a19_psl_pinn2_run1` | `PredictiveScienceLab/paper-replication-paper` | `e030a7b5dc62` | Apache-2.0 | ai |
| `a20_psl_pinn2_run3` | `PredictiveScienceLab/paper-replication-paper` | `e030a7b5dc62` | Apache-2.0 | ai |
| `h01_kansoy_ai_economist` | `kansoy/ai-economist` | `70b40a88a3eb` | MIT | human |
| `h02_repe_policy_decoupling` | `replication-kit/policy-decoupling-abm` | `62cf6652a7a3` | MIT | human |
| `h03_ballinari_aipw` | `dballinari/Calibrating-doubly-robust-estimators-with-unbalanced-treatment-assignment` | `55767bd48ae4` | BSD-3-Clause | human |
| `h04_dubach_polymarket` | `philippdubach/polymarket-microstructure` | `c20b9037bc67` | MIT | human |
| `h05_mishkin_smoothness` | `aaronpmishkin/directional_smoothness` | `7eda9a37de37` | BSD-3-Clause | human |
| `h06_chen_humaneval_passk` | `openai/human-eval` | `b9453e8f1865` | MIT | human |
| `h07_salimans_es_adam` | `openai/evolution-strategies-starter` | `951f19986921` | MIT | human |
| `h08_lu_dpmsolver_vp` | `LuChengTHU/dpm-solver` | `52bc3fbcd5de` | MIT | human |
| `h09_smartagri_brix_loss` | `Smart-Agri-DIAG/robots-tasting-grapes` | `af18b7263475` | BSD-3-Clause | human |
| `h10_jiang_npc_gzip` | `bazingagin/npc_gzip` | `928659e5f17c` | MIT | human |
| `h11_mody_picogpt` | `jaymody/picoGPT` | `817292baea75` | MIT | human |
| `h12_he_cursor_study` | `hehao98/CursorStudy` | `df08c6d49dda` | Apache-2.0 | human |
| `h13_zavareh_wavkan` | `zavareh1/Wav-KAN` | `f7ab5215e69b` | MIT | human |
| `h14_villaverde_taming` | `HighDimensionalEconLab/taming` | `f219cdb7559b` | MIT | human |
| `h15_brunton_pysindy` | `dynamicslab/pysindy` | `c4421fcec275` | MIT | human |
| `h16_gerber_diffdiff_dr` | `igerber/diff-diff` | `104d7f79eb9a` | MIT | human |
| `h17_lu_bm25s_scoring` | `xhluca/bm25s` | `bfcd98e1fe17` | MIT | human |
| `h18_wang_transfer_coral` | `jindongwang/transferlearning` | `d77ef50a2e7e` | MIT | human |
| `h19_karpathy_mingpt` | `karpathy/minGPT` | `37baab71b9ab` | MIT | human |
| `h20_hu_lora_linear` | `microsoft/LoRA` | `c4593f060e6a` | MIT | human |

### `benchmarks_real12_blind/` (Round 4 Unseen 12-Paper Blind Holdout (v0.8.0), 12 entries)

| Slug | Upstream Repository | Pinned Commit | License | Authorship |
|---|---|---|---|---|
| `bh01_guo_ece` | `gpleiss/temperature_scaling` | `ce1154ec7d52` | MIT | human |
| `bh02_agarwal_rliable` | `google-research/rliable` | `3ccd9f4dea57` | Apache-2.0 | human |
| `bh03_quantecon_gini` | `QuantEcon/QuantEcon.py` | `be331ddc9689` | MIT | human |
| `bh04_labbe_kalman` | `rlabbe/filterpy` | `5df4e095fac0` | MIT | human |
| `bh05_karpathy_micrograd` | `karpathy/micrograd` | `7bc720e951fe` | MIT | human |
| `bh06_deepmind_optax_huber` | `google-deepmind/optax` | `c285edbf5f66` | Apache-2.0 | human |
| `ba01_openevolve_psd` | `algorithmicsuperintelligence/openevolve` | `ec2f40ff47d6` | Apache-2.0 | ai |
| `ba02_openevolve_fftconv` | `algorithmicsuperintelligence/openevolve` | `ec2f40ff47d6` | Apache-2.0 | ai |
| `ba03_llm4ad_circle_lp` | `Optima-CityU/LLM4AD_Next` | `800d85a93d9e` | BSD-3-Clause | ai |
| `ba04_codeevolve_c1` | `inter-science/codeevolve` | `a43fd88270e5` | Apache-2.0 | ai |
| `ba05_codeevolve_bponline` | `inter-science/codeevolve` | `a43fd88270e5` | Apache-2.0 | ai |
| `ba06_thetaevolve_c2` | `ypwang61/ThetaEvolve` | `7c12898f5d76` | Apache-2.0 | ai |

### `benchmarks_real12_r5/` (Round 5 Unseen 4x3 12-Paper Blind Holdout (v0.9.0), 12 entries)

| Slug | Upstream Repository | Pinned Commit | License | Authorship |
|---|---|---|---|---|
| `r5h01_empyrical_sharpe` | `quantopian/empyrical` | `40f61b4f229d` | Apache-2.0 | human |
| `r5h02_statsmodels_hp` | `statsmodels/statsmodels` | `fcf7f93bde78` | BSD-3-Clause | human |
| `r5h03_sktime_mase` | `sktime/sktime` | `f377ce28042b` | BSD-3-Clause | human |
| `r5h04_alphaeval_rankic` | `dhj74/AlphaEval` | `6300e8f30def` | MIT | human |
| `r5h05_agentpy_wealth` | `jofmi/agentpy` | `42f5d498677c` | BSD-3-Clause | human |
| `r5h06_torchmetrics_mcc` | `Lightning-AI/torchmetrics` | `1802f1d27981` | Apache-2.0 | human |
| `r5a01_alphaevolve_matmul333` | `google-deepmind/alphaevolve_results` | `4226acbf237f` | Apache-2.0 | ai |
| `r5a02_llamea_erads` | `XAI-liacs/LLaMEA` | `bfbd0e11e5f7` | MIT | ai |
| `r5a03_mctsahd_bocaf` | `zz1358m/MCTS-AHD-master` | `ee9c4f424503` | MIT | ai |
| `r5a04_funsearch_capset` | `google-deepmind/funsearch` | `cc53f274237d` | Apache-2.0 | ai |
| `r5a05_mctsahd_tspgls` | `zz1358m/MCTS-AHD-master` | `ee9c4f424503` | MIT | ai |
| `r5a06_eoh_bponline` | `FeiLiu36/EoH` | `472545785c93` | MIT | ai |

### `benchmarks_real12_r6/` (Round 6 Unseen Zero-Tell 4x3 12-Paper Blind Holdout (v1.0.0), 12 entries)

| Slug | Upstream Repository | Pinned Commit | License | Authorship |
|---|---|---|---|---|
| `r6h01_ffn_drawdown` | `pmorissette/ffn` | `1e758b05e6b1` | MIT | human |
| `r6h02_river_ewmean` | `online-ml/river` | `40c3190c9d05` | BSD-3-Clause | human |
| `r6h03_quantstats_sortino` | `ranaroussi/quantstats` | `d1a214fb906e` | Apache-2.0 | human |
| `r6h04_darts_smape` | `unit8co/darts` | `e136be43888a` | Apache-2.0 | human |
| `r6h05_mesa_wealth` | `projectmesa/mesa` | `6b454320e256` | Apache-2.0 | human |
| `r6h06_sklearn_brier` | `scikit-learn/scikit-learn` | `71b0fffcd446` | BSD-3-Clause | human |
| `r6a01_lion_optimizer` | `google/automl` | `6a54c8741e7c` | Apache-2.0 | ai |
| `r6a02_alphatensor_4x4` | `google-deepmind/alphatensor` | `1949163da3be` | Apache-2.0 | ai |
| `r6a03_shinka_circlepack` | `SakanaAI/ShinkaEvolve` | `ac57460c52b1` | Apache-2.0 | ai |
| `r6a04_reevo_bpp_online` | `ai4co/reevo` | `6dce18257da5` | MIT | ai |
| `r6a05_hsevo_tsp_select` | `datphamvn/HSEvo` | `f3afffabc2b4` | MIT | ai |
| `r6a06_reevo_tsp_aco` | `ai4co/reevo` | `6dce18257da5` | MIT | ai |
