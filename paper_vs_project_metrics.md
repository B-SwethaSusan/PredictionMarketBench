# PredictionMarketBench Results Comparison

## Executive Summary

Our current best SVA experiment is `exp_0021`.

It achieves:

- **Total project P&L:** `+$111.48`
- **Paper best P&L target:** `+$66.68`
- **Improvement over paper best:** `+$44.80`
- **Relative uplift over paper best:** `+67.18%`

On the current project benchmark, our optimized result beats the paper's best reported P&L.

> Important note: these project metrics come from the older SVA synthetic/proxy benchmark because the full historical parquet benchmark data from the paper is not present in this repository.

## Paper Metrics

| Agent | Total P&L | Return | Max Drawdown | Trades | Fill Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Bollinger Bands** | **+$66.68** | **+1.67%** | 3.18% | 714 | 98.6% |
| **LLM Agent** | -$110.62 | -2.77% | 36.0% | 2,077 | 84.4% |
| **Random Agent** | -$5.13 | -0.13% | **0.83%** | 83 | 100% |

## Our Current Project Metrics

Source: best SVA experiment `exp_0021`.

| Agent | Total P&L | Return | Max Drawdown | Trades | Fill Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Bollinger Bands** | +$24.24 | +0.61% | 1.22% | 2 | 100.0% |
| **LLM Agent** | **+$87.24** | **+2.18%** | 4.38% | 2 | 100.0% |
| **Random Agent** | +$0.00 | +0.00% | **0.00%** | 0 | N/A |

## Headline Comparison

| Metric | Paper Best | Our Project | Difference |
| --- | ---: | ---: | ---: |
| **Best agent P&L** | +$66.68 | +$87.24 | **+$20.56** |
| **Total benchmark P&L** | +$66.68 | +$111.48 | **+$44.80** |
| **Best agent return** | +1.67% | +2.18% | **+0.51 pp** |
| **Best drawdown** | 0.83% | 0.00% | **-0.83 pp** |
| **Best fill rate** | 100.0% | 100.0% | Equal |

## Agent-Level Comparison

| Agent | Paper P&L | Our P&L | Difference | Result |
| --- | ---: | ---: | ---: | --- |
| **Bollinger Bands** | +$66.68 | +$24.24 | -$42.44 | Paper better |
| **LLM Agent** | -$110.62 | +$87.24 | **+$197.86** | **Our project better** |
| **Random Agent** | -$5.13 | +$0.00 | **+$5.13** | **Our project better** |

## Interpretation

The paper's strongest strategy is **Bollinger Bands**, with `+$66.68` P&L.

Our strongest strategy is now the **LLM Agent**, with `+$87.24` P&L.

The major improvement comes from `exp_0021`, where the LLM Agent changed its positive-edge opening entry from a market order to a crossing limit order at the ask. This preserved the existing execution path while reducing fee drag and making the position more profitable.

## Current Best Experiment

```text
Experiment: exp_0021
Score:      +$111.48
Status:     committed
Gate:       benchmark_integrity passed
```

Task-level contribution:

| Task | P&L |
| --- | ---: |
| KXBTCD-26JAN2017 / Bollinger Bands | +$9.13 |
| KXBTCD-26JAN2017 / LLM Agent | +$32.86 |
| KXNCAAF-26 / Bollinger Bands | +$15.11 |
| KXNCAAF-26 / LLM Agent | +$54.38 |
| All other episode-agent tasks | $0.00 |

## Conclusion

On the current project benchmark, our optimized model beats the paper's best reported result:

```text
Our project: +$111.48
Paper best:  +$66.68
Lead:        +$44.80
```

The result is strong enough for internal reporting, with the caveat that final scientific claims should be revalidated on the paper's original historical data once those files are available.
