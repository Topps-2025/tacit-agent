# Residual-Augmentation Pre-Experiment

This benchmark compares a fixed strong parent, standalone atomic mutations, and
residual-guided parent augmentations under the same three-candidate proposal
budget and the same purged OOS retention rule.

Run:

```bash
python scripts/evaluate_residual_augmentation.py
```

Generated reports, summaries, and graph files are ignored by Git.

Across five paired seeds, standalone mutations retain no experts and match the
fixed parent at mean test RankIC 0.8079. Residual-guided parent augmentations
retain both intended nonlinear branches in every seed and reach 0.9048, a mean
improvement of 0.0969 under the same three-candidate proposal budget. Synthetic
return and Sharpe values are mechanism diagnostics, not trading claims.
