# Research Objective

## Goal

Improve the PredictionMarketBench trading agents so that they achieve better performance than the published PredictionMarketBench paper while preserving the benchmark protocol, simulator behavior, datasets, and evaluation methodology.

The benchmark must remain scientifically valid and reproducible.

---

# Current Results

## RandomAgent

| Metric | Paper | Current |
|--------|------:|--------:|
| P&L | -5.13 | +1.45 |
| Return | -0.13% | +0.0363% |
| Max Drawdown | 0.83% | 1.4490% |
| Fill Rate | 100% | 100% |

Status:

- Numerically better than paper.

---

## Bollinger Bands Agent

| Metric | Paper | Current |
|--------|------:|--------:|
| P&L | +66.68 | +5.63 |
| Return | +1.67% | +0.1408% |
| Fill Rate | 98.6% | 33.85% |
| Trades | 714 | 40 |

Largest remaining gap.

Primary optimization target.

---

## LLM Agent (Qwen2.5-7B-Instruct)

| Metric | Paper (GPT-4.1-nano) | Current (Qwen) |
|--------|---------------------:|---------------:|
| P&L | -110.62 | +0.47 |
| Return | -2.77% | +0.0118% |
| Fill Rate | 84.4% | 58.33% |

Qwen already exceeds the paper numerically but produces too few profitable executions.

---

# Scientific Constraints

Do NOT modify:

- historical datasets
- orderbook.parquet
- trades.parquet
- settlement.json
- fee model
- benchmark metrics
- replay protocol
- bankroll
- cadence
- paper evaluation rules

No synthetic score inflation.

No benchmark manipulation.

All improvements must come from better trading logic.

---

# Research Priorities

## Priority 1

Improve the Bollinger Bands strategy.

Research:

- better Bollinger parameters
- adaptive window length
- adaptive band width
- volatility-normalized bands
- dynamic order sizing
- inventory management
- passive execution
- smarter limit price placement
- queue-aware order placement
- cancellation policy
- execution timing

Target:

Increase

- total P&L
- fill rate
- number of executed trades

while keeping drawdown controlled.

---

## Priority 2

Improve the Qwen LLM Agent.

Current issues:

- too many HOLD decisions
- many rejected actions
- invalid JSON responses
- low execution count
- low realised edge

Research:

- prompt engineering
- structured reasoning
- probability estimation
- expected value estimation
- fee-aware decisions
- spread-aware decisions
- inventory management
- confidence estimation
- memory across decision steps
- execution policy

Reduce:

- invalid outputs
- rejected actions

Increase:

- realised P&L
- fill rate
- execution quality

without increasing unnecessary trades.

---

## Priority 3

Execution Engine

Research:

- better passive limit order pricing
- queue estimation
- order replacement strategy
- partial fill optimisation
- adaptive order cancellation

Goal:

Improve realised execution without violating replay assumptions.

---

# Auto Research Tasks

For every research cycle:

1.

Identify the largest performance bottleneck.

2.

Generate hypotheses explaining the bottleneck.

3.

Implement only one meaningful improvement.

4.

Run the complete benchmark.

5.

Compare against previous results.

6.

Accept only statistically justified improvements.

Reject regressions.

---

# Required Experiments

Experiment:

Bollinger window

Candidate values:

10
15
20
30
40

---

Experiment:

Band multiplier

Candidate values:

1.5
1.8
2.0
2.2
2.5

---

Experiment:

Order sizing

Research:

fixed

volatility scaled

Kelly inspired

confidence weighted

---

Experiment:

Execution timing

Research:

immediate

delayed

spread threshold

liquidity threshold

---

Experiment:

LLM prompting

Evaluate:

baseline prompt

reasoning prompt

structured JSON prompt

market summary prompt

inventory-aware prompt

---

Experiment:

Memory

Compare:

no memory

rolling memory

position-aware memory

episode memory

---

# Success Criteria

Primary:

Increase aggregate benchmark P&L.

Secondary:

Increase Sharpe Ratio.

Increase fill rate.

Increase return.

Reduce drawdown.

Reduce unnecessary trades.

Reduce rejected actions.

Reduce invalid model outputs.

---

# Stopping Criteria

Stop optimisation when:

- no statistically meaningful improvement is observed over multiple research cycles

OR

- Bollinger Bands matches or exceeds the published paper

AND

- Qwen consistently outperforms the paper's LLM benchmark under the same replay conditions.

---

# Deliverables

After every research iteration produce:

- benchmark comparison table
- parameter changes
- implementation summary
- statistical test
- explanation of why metrics improved or regressed
- recommendation for the next experiment

Never optimise toward a target metric directly.

Optimise only through improved trading strategy and execution quality while preserving benchmark integrity.