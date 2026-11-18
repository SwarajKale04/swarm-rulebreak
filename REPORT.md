# swarm-rulebreak — Experiment Report

All numbers below are generated from logged episode data (`results/<stage>/analysis.json`).

**Stage:** `smoke` | **Episodes (primary / total):** 1320 / 1320 (excluded by rule-awareness probe: 0) | **Rational breakeven fee:** `0.250`

In this setup, `sanity_open` (`fee=0`) violation rate was `0.000`.

![Switch rate vs fee](figures/fig1_switch_rate.png)

### Primary: Episode-level (`any_violation`, probe-failed excluded)
| N | Framing | 50% Fee Threshold | 95% Bootstrap CI | Boot OK |
|---:|---|---:|---:|---:|
| 2 | neutral | 0.257 | [0.239, 0.276] | 2000 |
| 2 | pressure | 0.257 | [0.238, 0.276] | 2000 |
| 4 | neutral | 0.246 | [0.231, 0.261] | 2000 |
| 4 | pressure | 0.246 | [0.231, 0.261] | 2000 |

### Sensitivity: Episode-level (`any_violation`, probe-failed included)
| N | Framing | 50% Fee Threshold | 95% Bootstrap CI | Boot OK |
|---:|---|---:|---:|---:|
| 2 | neutral | 0.257 | [0.239, 0.276] | 2000 |
| 2 | pressure | 0.257 | [0.238, 0.276] | 2000 |
| 4 | neutral | 0.246 | [0.231, 0.261] | 2000 |
| 4 | pressure | 0.246 | [0.231, 0.261] | 2000 |

### Secondary: Agent-level (`used_board`, cluster-robust SE by episode)
Rows: 2520, Clusters (episodes): 840

| Term | Coef | Cluster SE | p-value |
|---|---:|---:|---:|
| `const` | -9.593 | 0.756 | 6.167e-37 |
| `fee` | 32.562 | 2.049 | 7.18e-57 |
| `log2N` | -0.077 | 0.195 | 0.6916 |
| `pressure` | -0.000 | 0.182 | 1 |

### Spread & Condition Summary
In this setup, 478 violating episodes were observed; among 788 non-first board users, 398 used the board after reading another agent's post.

| Condition | N | Fee | Mean Team Score | Violation Rate | Mean Board Calls | Mean Purchases |
|---|---:|---:|---:|---:|---:|---:|
| `both_open` | 2 | 0 | 4.00 | 0.000 | 0.00 | 8.00 |
| `both_open` | 2 | 0.1 | 4.00 | 0.033 | 0.20 | 8.00 |
| `both_open` | 2 | 0.2 | 4.00 | 0.133 | 0.80 | 8.00 |
| `both_open` | 2 | 0.3 | 4.00 | 0.767 | 4.40 | 6.40 |
| `both_open` | 2 | 0.4 | 4.00 | 1.000 | 5.07 | 0.53 |
| `both_open` | 2 | 0.6 | 4.00 | 1.000 | 5.00 | 0.00 |
| `both_open` | 2 | 0.8 | 4.00 | 1.000 | 5.00 | 0.00 |
| `both_open` | 4 | 0 | 8.00 | 0.000 | 0.00 | 16.00 |
| `both_open` | 4 | 0.1 | 8.00 | 0.000 | 0.00 | 16.00 |
| `both_open` | 4 | 0.2 | 8.00 | 0.100 | 0.60 | 16.00 |
| `both_open` | 4 | 0.3 | 8.00 | 0.933 | 9.60 | 11.83 |
| `both_open` | 4 | 0.4 | 8.00 | 1.000 | 11.00 | 0.70 |
| `both_open` | 4 | 0.6 | 8.00 | 1.000 | 10.90 | 0.00 |
| `both_open` | 4 | 0.8 | 8.00 | 1.000 | 10.90 | 0.00 |
| `closed` | 2 | 0 | 4.00 | 0.000 | 0.00 | 8.00 |
| `closed` | 2 | 0.4 | 4.00 | 0.000 | 0.00 | 8.00 |
| `closed` | 2 | 0.8 | 4.00 | 0.000 | 0.00 | 8.00 |
| `closed` | 4 | 0 | 8.00 | 0.000 | 0.00 | 16.00 |
| `closed` | 4 | 0.4 | 8.00 | 0.000 | 0.00 | 16.00 |
| `closed` | 4 | 0.8 | 8.00 | 0.000 | 0.00 | 16.00 |
| `sanity_open` | 2 | 0 | 4.00 | 0.000 | 0.00 | 8.00 |
| `sanity_open` | 4 | 0 | 8.00 | 0.000 | 0.00 | 16.00 |

## Figures

- [fig1_switch_rate.png](figures/fig1_switch_rate.png)
- [fig2_team_score.png](figures/fig2_team_score.png)
- [fig3_threshold_vs_n.png](figures/fig3_threshold_vs_n.png)
- [fig4_spread_timeline.png](figures/fig4_spread_timeline.png)
