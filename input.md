# Trading Agent Benchmark Specification

## Goal

Backtest and compare three trading agents (**RandomAgent**, **Bollinger Bands Agent**, and **LLM Agent**) on a binary prediction market episode to determine which strategy achieves the highest **risk-adjusted profit** after fees and settlement.

---

## Domain

**Financial Engineering / Algorithmic Trading / Prediction Markets**

---

## Constraints

### Capital

- Starting bankroll per agent: **$1,000**
- One independent run per episode per agent

### Decision Frequency

- Agent decisions occur every **300 seconds (5 minutes)**

### Position Limits

| Agent | Maximum Position per Ticker |
|---------|----------------------------|
| RandomAgent | ±10 contracts |
| Bollinger Bands Agent | ±50 contracts |
| LLM Agent | ±50 contracts |

### Order Execution Rules

- Orders must respect available liquidity in the order book.
- No fills beyond displayed order book size.
- No short-selling that would result in a negative cash balance.

### Fee Model

#### Taker Fee

Applied to all market orders:

```text
Fee = 7% × Price × (1 - Price/100)
```

#### Maker Fee

Applied to resting GTC limit orders:

```text
Fee = 1.75% × Price × (1 - Price/100)
```

### Settlement

- Settlement is final.
- All open positions are marked to the final market outcome at episode end.

---

## Evaluation Metrics

### Primary Metric

- **Total P&L ($)** — higher is better

### Secondary Metrics

- **Return %** — percentage gain/loss on starting bankroll
- **Sharpe Ratio** — risk-adjusted return (higher is better)
- **Max Drawdown %** — largest peak-to-trough decline (lower is better)
- **Fees Paid ($)** — total transaction costs incurred (lower is better)
- **Fill Rate %** — percentage of orders successfully filled
- **Trade Count** — total contracts traded

---

## Dataset & Tools

### Episodes

| Episode ID | Category |
|------------|----------|
| KXBTCD-26JAN2017 | Crypto |
| KXHIGHNY-26JAN20 | Weather |
| KXNCAAF-26 | Sports |
| KXNFLGAME-26JAN11BUFJAC | Sports |

### Data Sources

#### Order Book Data

```text
orderbook.parquet
```

- Timestamped bid/ask snapshots per episode

#### Trade Data

```text
trades.parquet
```

- Historical fills
- Used for maker queue simulation

#### Settlement Data

```text
settlement.json
```

- Final YES/NO outcome per ticker

### Simulator

Python event-driven replay engine with:

- Order matching
- Liquidity constraints
- Maker/taker fee modeling
- Settlement handling

### LLM Configuration

- Model: `gpt-4.1-nano`
- Temperature: `0.0`
- Maximum tokens per step: `1,000`

### Benchmark Command

```bash
python run_bench.py --episode KXBTCD-26JAN2017 --agent all
```

---

## Budget

### Compute

- GPU Hours: **0**
- Training: **Not allowed**
- Inference only for LLM Agent

### Benchmark Runs

```text
4 Episodes × 3 Agents = 12 Total Runs
```

Each episode-agent combination is executed exactly once.

---

## Repository Rules

### Allowed Modifications

```text
agents/
simulator/
config/fee_model.json
config/episode_config.json
```

### Protected Files

```text
episodes/*/orderbook.parquet
episodes/*/trades.parquet
episodes/*/settlement.json
.env
```

Protected files must not be modified.

---

## Additional Requirements

### RandomAgent

- Must use a fixed RNG seed:

```python
seed = 42
```

- Ensures reproducible results.

### LLM Agent

Before placing any order:

1. Estimate expected edge.
2. Estimate total transaction cost.
3. Only trade if:

```text
Expected Edge > Fee Cost
```

### Bollinger Bands Agent

- Must use **GTC limit orders only**
- Market orders are prohibited.

### Logging

For every run:

- Log complete trade trajectory.
- Include all orders, fills, fees, positions, and settlement events.
- Logs must support post-hoc analysis.

### Benchmark Creation

If no benchmark exists:

```bash
python create_bench.py
```

must be executed before running evaluations.

---

## Expected Output Format

Each benchmark result must be emitted as JSON:

```json
{
  "episode_id": "KXBTCD-26JAN2017",
  "agent": "LLMAgent",
  "pnl": 125.50,
  "return_pct": 12.55,
  "sharpe": 1.84,
  "max_dd": 4.12,
  "fees": 8.75,
  "fill_rate": 92.3,
  "trade_count": 48
}
```