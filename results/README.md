# Measured outputs

This directory holds the frozen measured outputs behind the paper. Each subdirectory
corresponds to one experimental lane; the map from paper items to scripts and artifacts
is in the repository `README.md`.

## Which artifact backs the reported inferential statistics

Two of the reported models are estimated at a coarser dependence unit in the earlier
exploratory artifacts than in the paper. The paper reports the clustered estimates in
`dependence_correction/`; the earlier fits are retained unchanged so that the full
analysis history stays visible.

| Paper item | Artifact reported in the paper | Earlier exploratory fit (retained) |
|---|---|---|
| §5.2 four-market S′−S continuous estimate, leave-one-cluster-out range, binary sensitivity, collapsed-unit check | `crfe/dependence_correction/crfe_dependence_correction.json` (`src/crfe_dependence_correction.py`) | `crfe/mixedeffects_summary.json` (`src/crfe_mixedeffects.py`) |
| §5.4 same-family coefficient and evaluator-severity contrasts on the 4×4 matrix | `crfe_matrix/dependence_correction/evaluator_dependence_correction.json` (`src/evaluator_dependence_correction.py`) | `crfe_matrix/mixedeffects_summary.json` (`src/matrix_mixedeffects.py`) |

Point estimates agree across both sides to the printed precision. What the dependence
unit changes is the standard error, the confidence interval and the p value. Each
superseded file carries an `_artifact_status` block that names its successor and states
why.

## Why these dependence units

**Four-market S/S′ comparison (12 clusters).** The 288 observations are 4 markets ×
3 scenarios × 12 pairs, and the three scenario templates recur in every market. Grouping
by scenario name therefore yields only three groups spanning all four markets; the
between-group variance for that grouping is estimated at the boundary
(`scenario_var = 0.0`, `scenario_icc = 0.0`), which leaves the 288 observations
effectively independent and produces an implausibly small p value. The market × scenario
pair is the level at which the shared card set, shared injected fault and shared review
pass actually operate, so the paper clusters there: 12 clusters, cluster-robust ordinary
least squares, and a t(11) small-cluster reference. Reported: S′−S = −0.348,
95% CI [−0.455, −0.241], t(11) = −7.17, p = 1.82 × 10⁻⁵.

**Generator–evaluator matrix (48 clusters).** Each generated strategy receives 32
evaluations, so the natural unit is the generated strategy itself — market × generator ×
scenario, giving 48 clusters. Grouping by generator family instead yields four groups,
too coarse to absorb that dependence. The paper clusters at the strategy unit with a
t(47) reference. Reported: same-family coefficient −0.020, 95% CI [−0.0438, 0.0037],
t(47) = −1.698, p = 0.0961; evaluator severity relative to Alibaba +0.110 for OpenAI
(p = 5.67 × 10⁻¹⁰), +0.095 for Google (p = 1.19 × 10⁻⁶), +0.071 for Anthropic
(p = 3.96 × 10⁻⁵).

Two notes on the matrix model. Card identifiers are market-qualified, so market
membership already enters through the card indicators; the paper's specification omits a
separate market factor and is full rank (41 of 41 columns), and the same-family estimate
is reported from that fit. The evaluator-severity contrasts are reported from the
otherwise identical specification that retains the redundant market factor, whose
residual degrees of freedom count the redundant columns; both fits are emitted side by
side in the correction artifact, their fitted values agree to floating-point precision
(maximum absolute difference ≈ 4 × 10⁻¹⁵), and the two versions of every focal statistic
differ only in the fourth significant digit.

## Reproducing

From the repository root, with no API credentials:

```bash
python src/crfe_dependence_correction.py       # writes results/crfe/dependence_correction/
python src/evaluator_dependence_correction.py  # writes results/crfe_matrix/dependence_correction/
```

Each script writes a JSON artifact plus a short Markdown report, and both read only the
frozen evaluation records already in this directory. The exchangeable-GEE blocks are
asymptotic sensitivity checks reported alongside the clustered primary models rather than
substitutes for them.

## Provenance and exclusions

`provenance/` documents the call-level governance lane; the call log itself
(`llm_calls.jsonl`) is not redistributed. See `provenance/README.md` and `data/README.md`
for what is excluded and why.
