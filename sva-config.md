# Svatah Experiment Configuration
# Auto-generated from /sva:discover input
# Generated: 2026-07-15T10:17:19+00:00

## Goal
Improve the **risk quality** of the `BollingerBandsAgent`, with primary emphasis on reducing **Max Drawdown %** across the historical prediction-market replay benchmark.

The objective is not just to increase total P&L. The agent should avoid large equity declines, especially from oversized positions, short exposure, wide-spread fills, and poor exits.

## Domain
Financial engineering, algorithmic trading, and binary prediction-market market-making/mean-reversion strategy evaluation.

## Constraints
- Not specified

## Metrics
### Primary
- ### Primary Metric (higher)
- ## Primary Objective (higher)
### Secondary
- **Bollinger Max Drawdown %** (lower)
- ### Secondary Metrics (higher)
- **Bollinger Total P&L ($)** (higher)
- **Bollinger Sharpe Ratio** (higher)
- **Bollinger Return %** (higher)
- **Bollinger Fees Paid ($)** (lower)
- **Bollinger Fill Rate %** (higher)
- **Bollinger Trade Count Quality** -- fewer bad trades is better than more trades (higher)
- Optimize `BollingerBandsAgent` for: (higher)
- ```text (higher)
- Lower Max Drawdown % (lower)
- ``` (higher)
- Max drawdown is the largest peak-to-trough equity decline during an episode (lower)
- ## Secondary Objectives (higher)
- Preserve or improve: (higher)
- Total P&L (higher)
- Sharpe Ratio (higher)
- Return % (higher)
- Fees Paid (higher)
- Fill Rate (higher)
- Trade Count quality, not trade count volume (higher)
- Avoid changes that reduce drawdown only by disabling all meaningful trading unless the avoided trades are clearly low-quality or high-risk (lower)
- ## Current Problem Signal (higher)
- Recent deterministic non-LLM benchmark results showed poor Bollinger risk on sports replay: (higher)
- ```json (higher)
- { (higher)
- "KXBTCD-26JAN2017__BollingerBands": -35.59, (higher)
- "KXHIGHNY-26JAN20__BollingerBands": 44.99, (higher)
- "KXNCAAF-26__BollingerBands": 0.0, (higher)
- "KXNFLGAME-26JAN11BUFJAC__BollingerBands": -1388.64 (higher)
- } (higher)
- ``` (higher)
- The major risk-quality failure is `KXNFLGAME-26JAN11BUFJAC`, where Bollinger exposure creates a very large loss. The likely causes are excessive position size, short-side mean reversion, weak exit discipline, and insufficient spread/liquidity filtering (higher)
- ## Benchmark Command (higher)
- Use the repository benchmark: (higher)
- ```bash (higher)
- .venv/bin/python run_bench.py --target simulator.py --agents RandomAgent,BollingerBands (higher)
- ``` (higher)
- When dependencies are available for the LLM agent, also run: (higher)
- ```bash (higher)
- .venv/bin/python run_bench.py --target simulator.py (higher)
- ``` (higher)
- Integrity gate: (higher)
- ```bash (higher)
- .venv/bin/python run_bench.py --target simulator.py --gate integrity --agents RandomAgent,BollingerBands (higher)
- ``` (higher)

## Tools & Datasets
- `KXBTCD-26JAN2017`
- `KXHIGHNY-26JAN20`
- `KXNCAAF-26`
- `KXNFLGAME-26JAN11BUFJAC`
- `episodes/*/orderbook.parquet`
- `episodes/*/trades.parquet`
- `episodes/*/settlement.json`
- `.env`
- Must use **GTC limit orders only**.
- Market orders are prohibited.
- Orders must respect visible order-book liquidity.
- No fills beyond displayed size.
- No short-selling that creates invalid cash accounting.
- Do not hard-code episode IDs, final outcomes, benchmark scores, or settlement labels.
- Must remain deterministic with `seed=42`.
- RandomAgent is not the optimization target.
- Do not optimize LLMAgent for this task unless required for benchmark compatibility.
- `simulator.py`
- `historical_replay.py`, only if needed for risk metrics or order-rule correctness
- agent parameters and risk controls
- reporting of drawdown/risk metrics
- Reduce Bollinger position exposure.
- Test lower `position_cap` values than `50`.
- Test lower `order_qty` values than `5`.
- Consider asymmetric caps where long exposure is allowed but short exposure is smaller or disabled.
- Restrict or remove short-side Bollinger trading.
- Current short-side mean reversion can create large losses in binary markets.
- Test long-only Bollinger behavior.
- If shorts are retained, require much stricter confirmation and smaller size.
- Add spread and liquidity gates.
- Avoid entries when bid/ask spread is wide.
- Avoid entries when displayed size is too small.
- Avoid high-price entries near binary extremes unless edge is strong.
- Improve exit discipline.
- Add limit-order exits when price reverts to SMA.
- Reduce exposure after partial recovery.
- Consider drawdown-aware de-risking using limit orders only.
- Avoid holding large losing positions until settlement.
- Tune Bollinger sensitivity.
- Increase `k` above `2.0` to reduce low-quality signals.
- Consider longer `window` values to avoid reacting to noise.
- Validate that fewer trades actually reduces drawdown and does not simply suppress all activity.
- Add affordability and risk-per-trade sizing.
- Size orders from available cash, open exposure, and estimated downside.
- Limit maximum capital at risk per ticker.
- Reduces aggregate Bollinger max drawdown.
- Reduces or eliminates catastrophic Bollinger loss on `KXNFLGAME-26JAN11BUFJAC`.
- Preserves GTC limit-only behavior.
- Keeps benchmark deterministic.
- Does not modify protected data.
- Does not rely on episode-specific hard-coding.
- Parameters increased
- Parameters decreased
- Risk controls added
- Per-episode Bollinger P&L and max drawdown before/after
- Integrity gate result

## Budget
- GPU hours: Not specified
- Token limit per iteration: Not specified
- Max iterations per branch: Not specified

## Scope
### Allowed modifications
- Not specified
### Protected files
- Not specified

## Additional Instructions
Not specified
