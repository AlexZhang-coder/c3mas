# Evaluator-dependence analysis (Theme D, four primary markets)

Dependence unit: generated strategy (market x generator x scenario), 48 clusters, 1536 S' judgments.

- Same-family association (full-rank primary): beta = -0.020, t(47) = -1.698, p = 0.0961, 95% CI [-0.0438, 0.0037].
- Redundant-market-formula sensitivity: p = 0.0965 (fitted values identical to 4.4e-15).
- Binary exchangeable GEE sensitivity: log-odds = -0.669, asymptotic p = 0.0607, 95% CI [-1.367, 0.030]; cluster-count t(47) p = 0.0669.
- Evaluator severity relative to Alibaba: OpenAI +0.110 (p = 5.67e-10), Google +0.095 (p = 1.19e-06), Anthropic +0.071 (p = 3.96e-05).
- Leave-one-strategy-cluster-out: same-family coefficient ranged from -0.0249 to -0.0113 across 48 refits; sign retained in all of them.

These are the matrix values reported in the paper. The earlier
`results/crfe_matrix/mixedeffects_summary.json` fit shares the same point
estimates but groups a random intercept by the four generator families, and is
retained only as an exploratory record.
