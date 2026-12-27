<!-- mechanism-card:not-a-mechanism-proposal: factual catalog of public open-licensed benchmark repositories and anonymized aggregate Wild-500 results -->
# Validated Benchmarks and Audited Corpus

`blindtrial` is validated on two complementary empirical corpora:

1. **Controlled 76-Paper Academic Benchmark (`54` open-licensed repositories, publicly named):** Every benchmark uses pinned, verbatim upstream source snapshots preserved under its original open-source license (see [`THIRD_PARTY_NOTICES.md`](https://github.com/murzua7/blindtrial/blob/main/THIRD_PARTY_NOTICES.md)) and is reproducible locally.
2. **Wild-500 Open-Source Scientific Python Audit (`500` repositories, anonymized during responsible disclosure):** Five hundred disjoint Open Source Initiative (OSI)-licensed scientific Python repositories totaling `1,966,838` GitHub stars. Aggregate counts are public today, while individual repository identities remain withheld during private maintainer patches and coordinated disclosures.

---

## 1. Headline Validation Summary

| Study | Corpus Scope | Key Measured Outcome | Artifact |
|---|---|---|---|
| **Zero-token deterministic probes** | 76 academic papers (`69` clean) | **`0 / 69` (`0.0%`, exact 95% CI `0.0%` to `5.2%`)** clean false positives; `27 / 76` (`35.5%`) discriminating catches at zero model cost | [`results/v10/`](https://github.com/murzua7/blindtrial/tree/main/results/v10) |
| **Unseen two-stage code-blind audit** | 36 strictly unseen papers (`35` clean) | **`35 / 36` (`97.2%`)** cross-vendor discriminating catches (`36 / 36` raw); **`0 / 34` (`0.0%`)** clean false positives on Google Gemini 4 and **`1 / 35` (`2.9%`)** on OpenAI Codex | [`results/v10/`](https://github.com/murzua7/blindtrial/tree/main/results/v10) |
| **Static language-model review baseline** | Same 35 unseen clean papers | **`13 / 35` (`37.1%`)** clean false positives on OpenAI Codex (`6 / 12 = 50.0%` on the zero-tell holdout); static Google Gemini 4 missed a single-sign flip in DeepMind's 49-column AlphaTensor factorization | [`results/v10/`](https://github.com/murzua7/blindtrial/tree/main/results/v10) |
| **Wild-500 public Python audit** | 500 disjoint repos (`1,966,838` stars) | **`736` confirmed silent bugs** (`302` severe, `381` moderate, `53` boundary) across **`387 / 500` repos (`77.40%`)**, **`95.34%`** cold confirmation precision (`736 / 772`) | [Wild-500 HTML](reports/2026-12-27-blindtrial-wild500-public-report.html) · [PDF](reports/2026-12-27-blindtrial-wild500-public-report.pdf) |
| **Wild-500 flagship subset (`>10,000` stars)** | 46 flagship scientific repos | **`38 / 46` (`82.6%`)** repositories with confirmed silent bugs | [Wild-500 HTML](reports/2026-12-27-blindtrial-wild500-public-report.html) |

---

## 2. Publicly Named Controlled Benchmark Repositories (`54` Repos / `76` Papers)

All `54` open-licensed upstream repositories below are pinned by commit hash inside [`THIRD_PARTY_NOTICES.md`](https://github.com/murzua7/blindtrial/blob/main/THIRD_PARTY_NOTICES.md) and form four disjoint evaluation banks (`benchmarks_real40/`, `benchmarks_real12_blind/`, `benchmarks_real12_r5/`, and `benchmarks_real12_r6/`).

### Machine Learning, Deep Learning, and Evaluation (`20` repositories)

| Upstream Repository | Benchmark Focus | Pinned Commit | License |
|---|---|---|---|
| `scikit-learn/scikit-learn` | Brier score loss | `71b0fffcd446` | BSD-3-Clause |
| `Lightning-AI/torchmetrics` | Matthews correlation coefficient | `1802f1d27981` | Apache-2.0 |
| `google-deepmind/optax` | Huber loss optimization | `c285edbf5f66` | Apache-2.0 |
| `google/automl` | Lion optimizer update | `6a54c8741e7c` | Apache-2.0 |
| `google-research/rliable` | Aggregate score uncertainty intervals | `3ccd9f4dea57` | Apache-2.0 |
| `online-ml/river` | Exponentially weighted running mean (`EWMean`) | `40c3190c9d05` | BSD-3-Clause |
| `microsoft/LoRA` | Low-rank linear layer adaptation | `c4593f060e6a` | MIT |
| `openai/human-eval` | Unbiased `pass@k` estimator | `b9453e8f1865` | MIT |
| `openai/evolution-strategies-starter` | Evolution strategies Adam step | `951f19986921` | MIT |
| `karpathy/minGPT` | Minimal transformer language model | `37baab71b9ab` | MIT |
| `karpathy/micrograd` | Scalar reverse-mode automatic differentiation | `7bc720e951fe` | MIT |
| `jaymody/picoGPT` | Minimal NumPy transformer forward pass | `817292baea75` | MIT |
| `gpleiss/temperature_scaling` | Expected calibration error (`ECE`) | `ce1154ec7d52` | MIT |
| `LuChengTHU/dpm-solver` | Variance-preserving diffusion ODE solver | `52bc3fbcd5de` | MIT |
| `aaronpmishkin/directional_smoothness` | Directional smoothness estimation | `7eda9a37de37` | BSD-3-Clause |
| `jindongwang/transferlearning` | Correlation alignment (`CORAL`) loss | `d77ef50a2e7e` | MIT |
| `xhluca/bm25s` | Sparse BM25 retrieval scoring | `bfcd98e1fe17` | MIT |
| `bazingagin/npc_gzip` | Compression-based nearest-neighbor classification | `928659e5f17c` | MIT |
| `zavareh1/Wav-KAN` | Wavelet Kolmogorov-Arnold layer | `f7ab5215e69b` | MIT |
| `Smart-Agri-DIAG/robots-tasting-grapes` | Spectral regression loss | `af18b7263475` | BSD-3-Clause |

### Econometrics, Time Series, and Quantitative Finance (`13` repositories)

| Upstream Repository | Benchmark Focus | Pinned Commit | License |
|---|---|---|---|
| `statsmodels/statsmodels` | Hodrick-Prescott macroeconomic filter | `fcf7f93bde78` | BSD-3-Clause |
| `sktime/sktime` | Mean absolute scaled error (`MASE`) | `f377ce28042b` | BSD-3-Clause |
| `unit8co/darts` | Symmetric mean absolute percentage error (`sMAPE`) | `e136be43888a` | Apache-2.0 |
| `QuantEcon/QuantEcon.py` | Gini inequality coefficient | `be331ddc9689` | MIT |
| `HighDimensionalEconLab/taming` | High-dimensional macroeconomic model | `f219cdb7559b` | MIT |
| `quantopian/empyrical` | Annualized Sharpe ratio | `40f61b4f229d` | Apache-2.0 |
| `pmorissette/ffn` | Maximum portfolio drawdown | `1e758b05e6b1` | MIT |
| `ranaroussi/quantstats` | Sortino downside risk ratio | `d1a214fb906e` | Apache-2.0 |
| `dhj74/AlphaEval` | Rank information coefficient (`RankIC`) | `6300e8f30def` | MIT |
| `dballinari/Calibrating-doubly-robust-estimators-with-unbalanced-treatment-assignment` | Augmented inverse probability weighting (`AIPW`) | `55767bd48ae4` | BSD-3-Clause |
| `igerber/diff-diff` | Doubly robust difference-in-differences | `104d7f79eb9a` | MIT |
| `philippdubach/polymarket-microstructure` | Prediction-market microstructure | `c20b9037bc67` | MIT |
| `hehao98/CursorStudy` | Empirical software-engineering panel study | `df08c6d49dda` | Apache-2.0 |

### Scientific Computing, Dynamical Systems, and Agent-Based Models (`6` repositories)

| Upstream Repository | Benchmark Focus | Pinned Commit | License |
|---|---|---|---|
| `dynamicslab/pysindy` | Sparse identification of nonlinear dynamics (`SINDy`) | `c4421fcec275` | MIT |
| `rlabbe/filterpy` | Discrete-time Kalman filter update | `5df4e095fac0` | MIT |
| `projectmesa/mesa` | Boltzmann wealth agent-based model | `6b454320e256` | Apache-2.0 |
| `jofmi/agentpy` | Wealth-transfer agent-based simulation | `42f5d498677c` | BSD-3-Clause |
| `kansoy/ai-economist` | Tax-policy economic simulation | `70b40a88a3eb` | MIT |
| `replication-kit/policy-decoupling-abm` | Policy-decoupling agent-based replication | `62cf6652a7a3` | MIT |

### AI-Evolved Solvers and Automated Scientific Discovery (`15` repositories)

| Upstream Repository | Benchmark Focus | Pinned Commit | License |
|---|---|---|---|
| `google-deepmind/alphatensor` | Rank-49 `4x4` matrix multiplication tensor | `1949163da3be` | Apache-2.0 |
| `google-deepmind/alphaevolve_results` | Rank-23 `<3,3,3>` matrix multiplication algorithm | `4226acbf237f` | Apache-2.0 |
| `google-deepmind/funsearch` | Cap-set combinatorial priority function | `cc53f274237d` | Apache-2.0 |
| `SakanaAI/ShinkaEvolve` | Circle packing heuristic | `ac57460c52b1` | Apache-2.0 |
| `SakanaAI/AI-Scientist` | Ten autonomous research templates (RL, diffusion, grokking, GPT) | `22eb79b747d6` | AI Scientist v1.0 |
| `PredictiveScienceLab/paper-replication-paper` | Ten autonomous SINDy, PIFT, and PINN replications | `e030a7b5dc62` | Apache-2.0 |
| `algorithmicsuperintelligence/openevolve` | Positive-semidefinite and FFT-convolution kernels | `ec2f40ff47d6` | Apache-2.0 |
| `Optima-CityU/LLM4AD_Next` | Circle-packing linear program | `800d85a93d9e` | BSD-3-Clause |
| `inter-science/codeevolve` | Autoconvolution and online bin packing | `a43fd88270e5` | Apache-2.0 |
| `ypwang61/ThetaEvolve` | Second-order autoconvolution bound | `7c12898f5d76` | Apache-2.0 |
| `XAI-liacs/LLaMEA` | Evolved black-box optimizer (`ERADS`) | `bfbd0e11e5f7` | MIT |
| `zz1358m/MCTS-AHD-master` | Bayesian acquisition and guided local search heuristics | `ee9c4f424503` | MIT |
| `FeiLiu36/EoH` | Evolved online bin-packing heuristic | `472545785c93` | MIT |
| `ai4co/reevo` | Reflective evolved bin packing and TSP heuristics | `6dce18257da5` | MIT |
| `datphamvn/HSEvo` | Harmony-search evolved TSP selector | `f3afffabc2b4` | MIT |

### Genuine Upstream Bugs Found in Published Benchmark Code (`6` Publicly Verified)

While constructing and running the 76-paper controlled benchmark, `blindtrial` surfaced `6` genuine defects in unmodified upstream repositories without any planted fault:

- **`online-ml/river@40c3190` (`river/stats/ewmean.py`, line 52):** `if self.mean else x` uses Python truthiness instead of `is not None`, silently resetting the exponentially weighted running mean to `x` whenever the running mean passes through `0.0`. Independently proved by both code-blind and white-box container witnesses.
- **Five unmodified replication packages in the 40-paper bank (`3 / 20` human-authored, `2 / 20` AI-authored):** Genuine pre-existing defects reproduced identically across two isolated container replays (`results/v10/`).

---

## 3. Anonymized Wild-500 Empirical Audit (`500` Repositories)

To test `blindtrial` outside controlled replication kits, we audited `500` non-overlapping, OSI-licensed scientific Python repositories across four balanced `125`-repository domains (`1,966,838` total GitHub stars, median `1,271` stars):

- **Total isolated witnesses executed:** `865` double-replayed network-isolated witnesses (`772` bitwise-identical convictions).
- **Cold-confirmed genuine silent bugs:** **`736` bugs** (`302` severe core defects, `381` moderate defects, `53` edge-case defects; `36` Stage-2 overturned = **`95.34%` confirmation precision**).
- **Affected repositories:** **`387 / 500` (`77.40%`, exact 95% confidence interval `73.48%` to `80.99%`)**, including **`217 / 500` (`43.40%`)** with at least one severe defect and **`38 / 46` (`82.6%`)** among flagship libraries above `10,000` stars.

Read the full anonymized report and publication-ready tables:
- [Wild-500 Public Report (HTML)](reports/2026-12-27-blindtrial-wild500-public-report.html)
- [Wild-500 Public Report (PDF)](reports/2026-12-27-blindtrial-wild500-public-report.pdf)
- [LaTeX Section and Tables](paper_dropin/wild500_section.tex)

### Responsible Disclosure Policy and Hall of Resolved Upstream Fixes

Individual Wild-500 repository names, source lines, and reproducers are kept strictly private while maintainers review and patch reported issues. Once a maintainer merges a fix (or the coordinated disclosure window closes), resolved fixes will be credited below with links to the upstream pull request or release commit:

| Repository | Defect Class | Verified Upstream Fix | Status |
|---|---|---|---|
| `online-ml/river` | `EWMean.update` truthiness reset at `mean == 0.0` | Verified on `40c3190c9d05` | Publicly archived in benchmark bank |
| *(Wild-500 disclosures in progress)* | `736` confirmed silent defects across `387` repositories | Added here as maintainers merge fixes | Coordinated private disclosure active |
