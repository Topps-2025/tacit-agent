# Fair Baseline Development Evidence

This directory records the lightweight evidence boundary for the real-data
baseline and algorithm iterations. Full summaries, graph JSON, return traces,
and downloaded data are stored outside the source checkout under the configured
`TACIT_AGENT_RUN_ROOT` and `TACIT_AGENT_DATA_ROOT`.

## Protocol

- Official monthly Kenneth French 25-portfolio families.
- Consumed development tasks only: Size x Book-to-Market, Size x Operating
  Profitability, Size x Prior 12-2 Momentum, and Size x Investment.
- Initial train/validation/prequential-test split: 42.5%/12.5%/45%, yielding
  289/85/306 months and preserving all four market contexts in each split.
- Forward-label purge, annual walk-forward model refits, one-month delayed
  full-information feedback, quarterly execution, and 20 bps transaction costs.
- Same typed action catalog, 24-step research budget, observations, and costs for
  the candidate and strong discounted contextual Hedge baseline.
- Dependence-aware 12-month circular block bootstrap with 10,000 resamples and
  Holm correction across candidate-minus-baseline and candidate-minus-market.

## Typed graph router

The development tasks exposed that no single policy granularity dominates. A
global validation parent worked best for a stable characteristics-linear action,
context-specific static branches worked better when the global parent was a
simple rule, and tree-led catalogs benefited from continued adaptive Hedge.

`GraphTypedPolicyRouter` encodes this as configurable graph routes over action
metadata rather than dataset IDs:

- `characteristics + linear` global parent -> frozen global route;
- `rule` global parent -> frozen contextual route;
- otherwise -> adaptive contextual Hedge.

This routing rule was extracted from consumed development tasks. It is not
independent evidence and must be frozen before a new-family evaluation.

## Development result

The equal-weight four-family strategy produced:

| Portfolio | Cumulative return | Annualized return | Sharpe |
|---|---:|---:|---:|
| Typed graph router | 14.7608 | 12.6512% | 0.6714 |
| Discounted contextual Hedge | 11.8062 | 11.7238% | 0.6424 |
| Market beta | 10.4356 | 10.7773% | 0.7025 |

The candidate exceeded the strong baseline by 0.9274 percentage points per year
and market beta by 1.8739 points per year. Candidate-minus-baseline had a
one-sided block-bootstrap p-value of 0.0364, but the Holm-adjusted value was
0.0728 and the 95% interval was [-0.0007, 0.0197]. Candidate-minus-market had
p=0.1315 and interval [-0.0128, 0.0529]. The point result is positive and
material, but it does not pass the predeclared dual statistical gate.

See `typed-router-development.json` for the compact machine-readable record.

## Directional catalog generation

`DirectionalCharacteristicGridGenerator` expands a compatible Size x Secondary
panel into negative-direction, size-axis, and four corner actions from the panel
schema rather than a dataset identifier. Across seven consumed families, its
equal-weight development portfolio reached 12.44% annualized return versus
11.36% for the original catalog and 10.78% for market beta. Both paired point
differences were positive, but their block-bootstrap intervals included zero.
See `catalog-generation-development.json`; this is development evidence only.

The first frozen catalog holdout used the two remaining compatible untouched
families, Size x Net Issuance and Size x Variance. The equal-weight generated
catalog reached 10.59% annualized return, versus 10.91% for the original catalog
and 10.78% for market beta. Both preregistered comparisons failed, with negative
point differences and Holm-adjusted p-values of 1.0. The immutable compact record
is `frozen-catalog-holdout-v1.json`; full traces remain under the external run
root. This failure motivates validation-frozen branch routing rather than
unconditional catalog expansion.

The next consumed development policy is `GraphCatalogPolicyRouter`. It compares
the validation utility of the original-catalog Hedge policy against the
generated-catalog typed router per market context, then freezes that meta-route
before test deployment. On the same seven consumed families it reached 12.76%
annualized return versus 11.36% for the original catalog and 10.78% for market
beta. The point differences were +1.40 and +1.99 percentage points per year,
but both uncertainty gates remained open. This is development evidence only.

## Unseen coordinate-family holdout

The preregistered holdout changed the portfolio coordinate system to three
previously unused combinations: BEME x Investment, BEME x Operating
Profitability, and Operating Profitability x Investment. Candidate and baseline
shared the generated action catalog, temporal split, 24-step budget, delayed
full-information feedback, refits, and transaction costs. The candidate was the
validation-frozen `GraphCatalogPolicyRouter`; the baseline was
`DiscountedContextualHedge`.

The candidate reached 12.31% annualized return versus 12.48% for the baseline
and 10.78% for market beta. Candidate-minus-baseline was -0.17 percentage
points per year with Holm-adjusted p=0.561; candidate-minus-market was +1.53
points with Holm-adjusted p=0.369. Both gates failed. The compact immutable
record is `catalog-policy-holdout-v1.json`; full traces remain on D:.

After this holdout, a validation-recommendation utility correction and a
0.0025 conservative threshold were tested only on consumed development
families. The threshold probe reached 11.92% annualized versus 11.36% for the
baseline, but its 95% interval still crossed zero and Holm-adjusted p=0.333.
It is not independent evidence and does not reverse the holdout failure.
