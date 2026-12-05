# Tacit-Agent Pre-Experiment Report

All reported policy results use the same data, temporal split, action catalog,
research budget, transaction costs, and untouched test period.

## Scenario: heterogeneous

### Mean validation RankIC by context and joint action

| Context | raw-ridge | interaction-ridge | hinge-ridge | periodic-ridge | raw-random-forest |
|---|---:|---:|---:|---:|---:|
| hinge | 0.3100 | -0.0057 | **0.3138** | -0.0104 | 0.3076 |
| interaction | -0.0244 | **0.3381** | -0.0160 | 0.0086 | 0.2934 |
| linear | **0.4116** | -0.0122 | 0.0018 | -0.0094 | 0.4037 |
| periodic | 0.1591 | 0.0056 | 0.0037 | **0.3094** | 0.2861 |

| Policy | Test RankIC | Test Sharpe | Long-short cumulative | Long-only cumulative | Beta cumulative | Information ratio | Annualized alpha |
|---|---:|---:|---:|---:|---:|---:|---:|
| contextual_thompson | 0.3406 | 39.3483 | 1.1689 | 1.6314 | 0.1227 | 34.9362 | 3.4766 |
| contextual_ucb | 0.3433 | 40.5213 | 1.1797 | 1.6330 | 0.1227 | 34.6035 | 3.4750 |
| full_validation_contextual | 0.3459 | 40.1461 | 1.1949 | 1.6585 | 0.1227 | 34.8918 | 3.5365 |
| full_validation_global | 0.3265 | 37.4682 | 1.0691 | 1.5123 | 0.1227 | 32.1711 | 3.2663 |
| global_ucb | 0.3265 | 37.4682 | 1.0691 | 1.5123 | 0.1227 | 32.1711 | 3.2663 |
| graph_shared_linucb | 0.3265 | 37.4682 | 1.0691 | 1.5123 | 0.1227 | 32.1711 | 3.2663 |
| graph_tacit_prior_ucb | 0.3482 | 40.7256 | 1.1973 | 1.6465 | 0.1227 | 34.7321 | 3.5109 |
| random | 0.1328 | 9.0681 | 0.3158 | 0.5571 | 0.1227 | 9.1535 | 1.0636 |

### Candidate long-only versus equal-weight beta benchmark

| Active cumulative difference | 95% CI half-width | Win rate | Annualized alpha | Information ratio | Market beta |
|---:|---:|---:|---:|---:|---:|
| 1.5238 | 0.0920 | 100.0% | 3.5109 | 34.7321 | 1.2523 |

### Validation action-selection quality

| Candidate utility | Baseline utility | Full contextual | Full global | Opportunity | Capture |
|---:|---:|---:|---:|---:|---:|
| 0.3426 | 0.3382 | 0.3444 | 0.3227 | 0.0217 | 0.904 |

### Paired contextual-versus-global comparison

| Metric | Mean difference | 95% CI half-width | Win rate |
|---|---:|---:|---:|
| rank_ic_mean | 0.0049 | 0.0040 | 90.0% |
| sharpe | 0.2043 | 1.2060 | 50.0% |
| cumulative_return | 0.0175 | 0.0256 | 80.0% |
| long_only_cumulative_return | 0.0135 | 0.0381 | 70.0% |
| benchmark_cumulative_return | 0.0000 | 0.0000 | 10.0% |
| information_ratio | 0.1286 | 1.4595 | 50.0% |
| annualized_alpha | 0.0359 | 0.0636 | 70.0% |

The synthetic Sharpe ratio is a mechanism diagnostic, not a live-trading
expectation. Signal strength, capacity, and market impact are intentionally
simplified in this stage.

## Scenario: homogeneous-negative-control

### Mean validation RankIC by context and joint action

| Context | raw-ridge | interaction-ridge | hinge-ridge | periodic-ridge | raw-random-forest |
|---|---:|---:|---:|---:|---:|
| context-a | **0.4116** | -0.0122 | 0.0018 | -0.0094 | 0.4037 |
| context-b | **0.3955** | -0.0066 | -0.0165 | 0.0008 | 0.3864 |
| context-c | **0.4091** | -0.0127 | 0.0073 | -0.0060 | 0.4070 |
| context-d | **0.4119** | 0.0049 | -0.0033 | -0.0016 | 0.4028 |

| Policy | Test RankIC | Test Sharpe | Long-short cumulative | Long-only cumulative | Beta cumulative | Information ratio | Annualized alpha |
|---|---:|---:|---:|---:|---:|---:|---:|
| contextual_thompson | 0.4048 | 50.6200 | 1.5231 | 1.5659 | 0.0063 | 43.0600 | 3.9537 |
| contextual_ucb | 0.4032 | 50.4808 | 1.5163 | 1.5541 | 0.0063 | 42.6864 | 3.9353 |
| full_validation_contextual | 0.4054 | 50.9297 | 1.5334 | 1.5647 | 0.0063 | 43.2642 | 3.9534 |
| full_validation_global | 0.4069 | 50.8575 | 1.5371 | 1.5669 | 0.0063 | 42.6812 | 3.9582 |
| global_ucb | 0.4046 | 49.9294 | 1.5187 | 1.5417 | 0.0063 | 41.8009 | 3.9165 |
| graph_shared_linucb | 0.4011 | 50.2456 | 1.4933 | 1.5050 | 0.0063 | 41.6661 | 3.8549 |
| graph_tacit_prior_ucb | 0.4036 | 50.0758 | 1.5084 | 1.5331 | 0.0063 | 42.1697 | 3.9054 |
| random | 0.1473 | 9.1926 | 0.3681 | 0.3733 | 0.0063 | 8.6368 | 1.2589 |

### Candidate long-only versus equal-weight beta benchmark

| Active cumulative difference | 95% CI half-width | Win rate | Annualized alpha | Information ratio | Market beta |
|---:|---:|---:|---:|---:|---:|
| 1.5268 | 0.0619 | 100.0% | 3.9054 | 42.1697 | 1.0554 |

### Validation action-selection quality

| Candidate utility | Baseline utility | Full contextual | Full global | Opportunity | Capture |
|---:|---:|---:|---:|---:|---:|
| 0.4044 | 0.4052 | 0.4075 | 0.4070 | 0.0005 | n/a |

### Paired contextual-versus-global comparison

| Metric | Mean difference | 95% CI half-width | Win rate |
|---|---:|---:|---:|
| rank_ic_mean | 0.0004 | 0.0029 | 40.0% |
| sharpe | -0.4051 | 1.4477 | 30.0% |
| cumulative_return | -0.0080 | 0.0315 | 50.0% |
| long_only_cumulative_return | -0.0210 | 0.0440 | 40.0% |
| benchmark_cumulative_return | -0.0000 | 0.0000 | 0.0% |
| information_ratio | -0.5167 | 1.8661 | 10.0% |
| annualized_alpha | -0.0299 | 0.0710 | 40.0% |

The synthetic Sharpe ratio is a mechanism diagnostic, not a live-trading
expectation. Signal strength, capacity, and market impact are intentionally
simplified in this stage.

