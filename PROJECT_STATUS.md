# Project Status and Evidence Boundary

## Current maturity

Tacit-Agent is at the executable prototype and failure-analysis stage. The repository currently provides:

- a falsifiable capability thesis;
- a formal vocabulary for contexts, actions, outcomes, and tacit rules;
- an evaluation plan centered on budgeted discovery and out-of-sample performance;
- four reusable prompts for topic selection, teacher communication, proposal writing, and algorithm engineering;
- typed Python schemas and validation tests;
- a plugin-driven end-to-end workflow for data, representations, models, policies, feedback, backtesting, graph provenance, and constrained LLM proposals;
- a 10-seed synthetic mechanism experiment with a homogeneous negative control;
- a leakage-controlled French 25 benchmark with delayed online feedback;
- a discounted contextual Hedge baseline and graph-tacit adaptive Hedge candidate;
- reproducible parameter-sweep, reachability, robustness, and independent-holdout scripts.
- a training-only expert generator and retainer with proposal/validation separation,
  purged expanding folds, paired block-bootstrap tests, and BH-FDR control;
- graph provenance for proposed, rejected, capacity-rejected, and retained experts.

## Claims that are not yet supported

The project does not yet claim that it:

- improves live or paper-trading returns;
- outperforms R&D-Agent or other autonomous research systems on real data;
- extracts reliable tacit knowledge from real financial experiments;
- provides statistical or regret guarantees under market non-stationarity;
- robustly outperforms market beta across independent portfolio families;
- has established a statistically reliable cross-family advantage over a strong
  online expert baseline.

These statements are target hypotheses, not results.

## Evidence promotion rule

A planned claim may be promoted to a result only when the repository records:

1. the exact dataset version and temporal split;
2. the action budget and compute budget;
3. all compared baselines under matched information and resources;
4. repeated-seed results with uncertainty;
5. leakage and multiple-testing controls;
6. the configuration, code revision, and generated artifacts needed to reproduce it.

## Completed mechanism milestone

Stage 0 demonstrates a measurable separation between a context-free global UCB policy and a contextual UCB policy in a controlled heterogeneous environment. Across ten paired seeds, the contextual policy improves test RankIC by 0.0222 with a 95% confidence half-width of 0.0064 and improves the synthetic costed Sharpe ratio by 3.615 with a half-width of 1.778. In a homogeneous negative control, the differences are near zero and confidence intervals cross zero.

These results establish only the mechanism: context-dependent factor-model action selection can recover heterogeneous opportunity under a controlled information set. They do not establish market profitability.

## Real-data milestone and falsification result

The real-data workflow uses official Kenneth French monthly portfolios, a
chronological 60/20/20 split, forward-label purging, 12-month walk-forward model
refitting, 20 bps transaction costs, quarterly execution, and one-period delayed
full-information feedback. Both policies receive the same action catalog and
realized reward table.

On the Size x Book-to-Market development family, the discounted contextual Hedge
baseline reaches 3.394 cumulative long-only return, the graph-tacit candidate
reaches 3.553, and the market benchmark reaches 3.268. This result is explicitly
development evidence because the online-policy and execution parameters were
selected on this family.

On Size x Operating Profitability, the candidate remains above the baseline
(2.195 versus 2.156) but both remain below the market (3.268). This family was
then used for turnover and reachability diagnosis and is no longer an untouched
holdout. On the final frozen Size x Prior 12-2 Momentum family, candidate and
baseline both reach 1.690 versus the 3.268 market benchmark. The graph advantage
therefore does not generalize under the current action catalog.

## Near-term milestone

The first domain-neutral expert-construction and retention slice is now
implemented. In a five-seed synthetic benchmark, a fixed raw-linear catalog
achieves mean test RankIC 0.313. With the same finite grammar and a strict
three-candidate proposal budget, target-blind flat allocation reaches 0.575 while
proposal-window evidence-guided allocation reaches 0.807. Flat allocation retains
only the intended interaction expert in every seed; guided allocation retains
both the interaction and periodic experts in every seed. The learned contextual
UCB policy matches the validation-reference selection in this controlled setting.
The very large synthetic return and Sharpe differences are mechanism diagnostics
produced by deliberately strong simulated signals and are not financial
performance claims.

The next milestone is to broaden the grammar beyond representation operators to
model, objective, and holding-period mutations; compare graph/tacit-guided
proposal ordering against flat search under the same proposal and fit budgets;
and freeze the design before evaluation on a new untouched real-data family.
Further tuning on the three previously used French families is not valid evidence.

## Frozen expert-discovery holdout result

The first discovery design was frozen at commit `8c8fbd6` and evaluated once on
the previously untouched Size x Investment family. None of the 12 proposed unary
experts passed training-only BH-FDR retention. The graph-tacit policy still
improved long-only cumulative return over discounted contextual Hedge by 0.0833
and annualized alpha by 0.0099, but its cumulative 3.0487 remained below the
market's 3.2676. The end-to-end advantage criterion therefore remains unmet.

This result falsifies the current real-data branch-construction assumption rather
than the synthetic allocation mechanism. Standalone transformed features are too
weak a comparison object against full multi-feature incumbents. The next valid
iteration is residual parent augmentation with incremental OOS tests. Size x
Investment is now consumed and cannot be used to tune or revalidate that change.

## Residual parent-augmentation iteration

The next branch-construction design now preserves the complete parent feature
representation, appends one typed atomic mutation, and ranks mutations using the
parent model's proposal-window residuals. Later purged folds and BH-FDR still make
the retention decision. Empty context hypotheses are excluded from the test
family and recorded as untested rather than silently assigned a null result.

In a five-seed mixed-signal synthetic benchmark, standalone mutations retain no
experts and match the fixed parent at test RankIC 0.8079. Residual augmentations
retain the intended interaction and periodic branches in every seed and reach
0.9048, an improvement of 0.0969 under the same three-candidate budget and
retention rule. Synthetic return ratios remain mechanism diagnostics only.

This repairs the identified mechanism failure but does not reverse the frozen
real-data result. The revised algorithm must be frozen and tested on a different
untouched real family; Investment cannot be reused.

## Typed policy-granularity routing milestone

Subsequent consumed-development experiments showed that a single research-policy
granularity is itself an invalid assumption. A frozen global parent performed
best on Size x Book-to-Market, a static contextual branch was stronger on the
momentum family, and adaptive contextual Hedge remained preferable when the
validation champion was tree-based. `GraphTypedPolicyRouter` therefore routes a
factor family to global, contextual-static, or adaptive learning from typed
`representation` and `model_family` graph metadata, without branching on a
dataset name.

Across four consumed families and 306 aligned prequential months, the equal-weight
typed-router strategy reaches 14.7608 cumulative return, versus 11.8062 for
discounted contextual Hedge and 10.4356 for market beta. Annualized returns are
12.6512%, 11.7238%, and 10.7773%, respectively. Candidate-minus-baseline is
+0.9274 percentage points per year with one-sided block-bootstrap p=0.0364, but
Holm-adjusted p=0.0728 and a 95% interval that narrowly crosses zero. The market
comparison also remains statistically unresolved (p=0.1315).

This is a fair positive development result, not a confirmed generalization claim.
The routing rule was extracted from the four consumed tasks. The next valid step
is to freeze the implementation and evaluate it once on a new portfolio family.
Complete generated traces remain under the configured external run root; the
compact record is tracked in `experiments/fair-baselines/`.

## Directional catalog-generation milestone

A typed action generator now derives negative-direction, size-axis, and corner
experts from the panel's `secondary_rank_feature` metadata. It contains no
factor-family name branches and is serializable through the plugin contract.
Across seven consumed families, the equal-weight generated catalog reaches
13.1837 cumulative and 12.4410% annualized return, versus 9.9431 and 11.3619%
for the original catalog and 10.4356 and 10.7773% for market beta. The economic
point estimates are positive, but the paired uncertainty gates remain open.

The generator and its matched-policy evaluation contract were frozen at commit
`6a63903` and preregistered at `c172c59` on the two remaining compatible unused
families, Net Issuance and Variance. The equal-weight generated catalog reached
10.59% annualized return, versus 10.91% for the original catalog and 10.78% for
market beta. Candidate-minus-base was -0.315 percentage points per year and
candidate-minus-market was -0.187 points; both Holm-adjusted p-values were 1.0.

The failed holdout shows that unconditional graph-generated catalog expansion
can create negative transfer even when one family benefits. The next consumed-
development iteration freezes each context's branch-open decision after the
validation phase instead of repeatedly changing the action set during test
deployment. Net Issuance and Variance remain consumed and cannot support the
same independent claim again.

The next policy iteration is `GraphCatalogPolicyRouter`: a validation-time
meta-route between the original-catalog Hedge and the generated-catalog typed
router, frozen per context before test deployment. Across the seven consumed
families it reaches 12.76% annualized return versus 11.36% for the original
catalog and 10.78% for market beta. The point advantage is material but not
statistically decisive; the next test therefore changes the factor-coordinate
family rather than tuning this result further.

The frozen policy-router holdout on three previously unused factor-coordinate
families failed. Candidate and baseline used the same generated action catalog;
the candidate reached 12.31% annualized return, versus 12.48% for the baseline
and 10.78% for market beta. Candidate-minus-baseline was -0.17 percentage
points per year (Holm p=0.561), while candidate-minus-market was +1.53 points
(Holm p=0.369). A subsequent 0.0025 validation advantage threshold improved a
consumed development probe to 11.92% versus 11.36%, but its interval crossed
zero. The current framework is therefore executable and fair, but it has not
yet demonstrated a statistically reliable real-data advantage.
