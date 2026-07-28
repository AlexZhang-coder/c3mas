# C³-MAS: Closed-loop Cross-cultural Communication Multi-Agent System

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21605554.svg)](https://doi.org/10.5281/zenodo.21605554)

Code, frozen measured outputs, and derived non-identifying data artifacts accompanying the manuscript:

> Nan Zhang, Jingcheng Zhang. *C³-MAS: a closed-loop cross-cultural communication multi-agent system* (manuscript under review, 2026).

C³-MAS couples an evidence-grounded audience representation lane (**CPAC**: cross-market persona alignment and calibration), a strategy generation-and-review lane, a fixed-condition counterfactual evaluation lane (**CRFE**), and a call-level provenance/governance lane into one auditable inference-time loop. The study corpus is 21,289 cleaned public X posts on new-energy vehicles from the United Kingdom, Brazil, Japan and Germany, plus 962 auxiliary posts from Thailand. All reported outcomes are LLM-simulated pre-validation; a blinded human-validation tier is specified as the deployment gate.

## What is (and is not) in this repository

Included:

- `src/` — all experiment, statistical-analysis and figure-generation code (Python).
- `results/` — the frozen measured outputs reported in the paper: cluster diagnostics, persona/tagging runs, calibration tables, stability and transfer summaries, the S/S′ CRFE records, ablation and seven-configuration ladder records, the 4×4 generator–evaluator matrix (1,536 judgments), adversarial and injection boundary-task records, LLM-simulated role evaluations, and figure sources with SHA-256 manifests.
- `figures_real/` — the submission-grade exports of Figures 3–6 (PDF/PNG/SVG/TIFF) generated only from measured artifacts, with a source manifest.
- `data/` — legally redistributable post identifiers (tweet ID lists per market) and corpus summary counts. **No raw post text.**
- `data_pipeline/` — the collection queries and deterministic cleaning rules used to build the corpus (documentation of method; running them requires your own X API access).

Deliberately excluded, following X platform terms and the paper's availability statements: raw post text, per-post embeddings, cluster evidence excerpts, and the call-level provenance log (`results/provenance/llm_calls.jsonl`). These are available from the corresponding author on reasonable request; see `data/README.md` and `results/provenance/README.md`.

## Setup

Python ≥ 3.10.

```bash
pip install -r requirements.txt
```

No contemporaneous environment lock was captured at experiment time; `requirements.txt` documents reconstruction only. Reproducing the statistics and figures below needs **no API credentials** — everything runs from the frozen artifacts in `results/`.

To re-run LLM-facing pipeline stages, copy `.env.example` → `.env` and `.providers.env.example` → `.providers.env` and fill in your own OpenAI-compatible endpoints and keys. These files are git-ignored; never commit them. Note: `src/llm_client.py` and `src/providers.py` resolve config relative to the repository folder, which must be named `c3mas`.

## Reproducing the reported tables and figures (no credentials needed)

Run from the repository root:

```bash
# Figures 2-6 from measured artifacts (writes results/figures/ + manifest)
python src/make_figures.py

# Submission-grade real-data exports of Figures 3-6 (writes figures_real/ + manifest)
python src/plot_real_figures.py

# RQ2: four-market S/S' estimate clustered by market x scenario (12 clusters)
python src/crfe_dependence_correction.py

# RQ3: component paths, seven-configuration ladder, Friedman/Nemenyi
python src/ablation_analyze.py
python src/nemenyi_posthoc.py

# RQ4: 4x4 matrix clustered by generated strategy (48 clusters) + GEE sensitivity
python src/evaluator_dependence_correction.py

# Earlier exploratory fits at a coarser dependence unit (retained for transparency)
python src/crfe_mixedeffects.py
python src/matrix_mixedeffects.py
```

Each analysis script documents its inputs/outputs in its module docstring; figure manifests (`results/figures/figure_source_manifest.json`, `figures_real/figure_source_manifest.json`) record the SHA-256 of every source artifact behind every figure.

The two RQ2/RQ4 inferential models are reported at the dependence unit described in the paper's Section 4: the market × scenario pair (12 clusters, t(11)) and the generated strategy (48 clusters, t(47)). `results/README.md` states which artifact backs each reported statistic and why those units were chosen; the earlier fits in `results/crfe/mixedeffects_summary.json` and `results/crfe_matrix/mixedeffects_summary.json` are kept unchanged, with the same point estimates and wider-unit standard errors.

## Map from paper items to code and artifacts

| Paper item | Script(s) | Stored artifacts |
|---|---|---|
| Fig. 1 (architecture) | `src/make_system_figure.py` | `results/figures/figure1_system_architecture.*` |
| Table 1, Fig. 2 (corpus, clustering, dimension shares) | `src/cpac_stage1_cluster.py`, `src/cluster_from_emb.py`, `src/cpac_stage34_runs.py` | `results/stage1/*_k_search.csv`, `*_cluster_summary.csv`, `results/stage4/dimension_distribution.csv` |
| Table 2 (raw cross-market Jaccard) | `src/cpac_crossmarket.py` | `results/stage4/crossmarket_jaccard.csv`, `crossmarket_summary.json` |
| Table 3, Fig. 3 (ten-run stability, jackknife) | `src/cpac_stage2_tag.py`, `src/cpac_stage34_runs.py`, `src/cpac_stability.py` | `results/stage2/*_personas.json`, `results/stage34/*_runs.json`, `results/stage4/*_stability.json`, `calibration_table_*.json`, `stability_summary.csv` |
| Transfer diagnostic (−0.313 → +0.655) | `src/cpac_transfer.py` | `results/stage4/cpac_transfer_summary.json` |
| Table 4, Fig. 4 (S/S′ stress test, 180 pairs) | `src/crfe_cards.py`, `src/crfe_strategies.py`, `src/crfe_evaluate.py`, `src/crfe_analyze.py` | `results/crfe/cards_*.json`, `strategies_*.json`, `evals_*.json`, `crfe_main.json`, `table5_summary.csv` |
| Four-market continuous estimate (−0.348), t(11), LOCO range, collapsed-unit check | `src/crfe_expand.py`, `src/crfe_dependence_correction.py` | `results/crfe_expand/expand_GB.json`, `results/crfe/dependence_correction/crfe_dependence_correction.json` |
| Table 5 (component paths) | `src/ablation_baseline.py`, `src/ablation_extra.py`, `src/ablation_analyze.py` | `results/ablation/wo_*.json`, `ablation_*.csv`, `stats.json` |
| Table 6, Fig. 5 (seven-configuration ladder) | `src/baselines_extra.py`, `src/baseline_table_full.py`, `src/nemenyi_posthoc.py` | `results/ablation/{keyword_rule,tfidf_cluster,single_llm_cot,single_llm_schema,camel_mas,rag_llm}_*.json`, `table7_full.*`, `baselines_*`, `nemenyi_summary.json` |
| Table 7, Fig. 6 (4×4 matrix, 1,536 judgments) | `src/crfe_matrix_strategies.py`, `src/fill_matrix_strat.py`, `src/drive_matrix_eval.py`, `src/crfe_matrix_evaluate.py`, `src/crfe_matrix_analyze.py`, `src/evaluator_dependence_correction.py` | `results/crfe_matrix/strat_*.json`, `eval_*.json`, `matrix_misread_*.csv`, `matrix_summary.json`, `dependence_correction/evaluator_dependence_correction.json` |
| §5.3.1 boundary tasks (adversarial, injection) | `src/adv_traps.py`, `src/adv_experiment.py`, `src/adv_analyze.py`, `src/inject_experiment.py` | `results/adversarial/adv_*.json`, `results/inject/inject_*.json` |
| §5.4.1 LLM-simulated role evidence | `src/sim_eval_config.py`, `src/sim_expert_eval.py`, `src/sim_user_eval.py`, `src/sim_eval_analyze.py` | `results/sim_eval/expert_scores.json`, `user_scores.json`, `sim_eval_summary.json` |
| Corpus embedding/clustering upstream | `src/embed_all.py`, `src/embed_resumable.py` | requires the raw corpus (not redistributed) |

Naming note: for historical reasons the stored files of the paper's **"static cultural-context LLM"** comparator are named `rag_llm_*` — the paper deliberately does not claim indexed RAG for this configuration. The two configurations stored as `wo_CulturalCheck_*` and `wo_CRFE_*` both evaluate the same stored S and are reported in the paper as no-review/no-revision evaluator replicates A and B.

## Data statement

Only public content was analyzed. Per X platform terms and the paper's availability statements, this repository redistributes **post identifiers and aggregate/derived non-identifying artifacts only**: raw post text, author identifiers and per-post embeddings are excluded. `data/tweet_ids/` contains the exact cleaned ID lists per market (GB 6,781; BR 6,009; JP 5,186; DE 3,313; TH 962 — matching Table 1), which permitted researchers can rehydrate through the X API. Synthetic persona cards in `results/crfe/cards_*.json` are model-generated experimental controls, not records of real people, and must not be used as customer records or quotations.

## License and citation

Code and derived artifacts are released under the MIT License (see `LICENSE`). If you use this repository, please cite the paper (see `CITATION.cff`; the entry will be updated with the paper DOI upon acceptance).

Release v1.0.0 of this repository is permanently archived at Zenodo: [10.5281/zenodo.21605554](https://doi.org/10.5281/zenodo.21605554).
