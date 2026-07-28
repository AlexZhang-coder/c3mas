# CRFE dependence-unit analysis (Theme B, four primary markets)

Dependence unit: market x scenario generated strategy, 12 clusters, 288 version-level observations.

- Continuous risk: beta(S'-S) = -0.348, cluster-robust SE = 0.049, t(11) = -7.17, p = 1.82e-05, 95% CI [-0.455, -0.241].
- Leave-one-cluster-out: review coefficient ranged from -0.372 to -0.326 across 12 refits.
- Binary exchangeable GEE sensitivity: log-odds = -5.40, asymptotic p = 8.37e-11; cluster-count t(11) p = 4.47e-05.
- Collapsed 12-unit Wilcoxon: 53.5% -> 0.7%, p = 0.000977.

These are the four-primary-market values reported in the paper. The earlier
`results/crfe/mixedeffects_summary.json` fit shares the same point estimate but
reports normal-reference intervals from a three-group random-intercept model,
and is retained only as an exploratory record.
