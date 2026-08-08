from __future__ import annotations

import os
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from historical_replay import calculate_fee

DEFAULT_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "system_prompt.md"


def load_system_prompt(path: str | Path | None = None) -> str:
    prompt_path = Path(path) if path else DEFAULT_PROMPT_PATH
    return prompt_path.read_text(encoding="utf-8").strip()


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _max_markets() -> int:
    return max(1, _safe_int(os.environ.get("LLM_MAX_MARKETS", "32"), 32))


def build_market_summary(context: Any) -> str:
    market_rows = list(context.get_markets()["markets"])

    def signal_strength(row: dict[str, Any]) -> float:
        history = [_safe_float(value) for value in row.get("price_history", [])[-20:]]
        if len(history) < 5:
            return 0.0
        sigma = max(pstdev(history), 0.5)
        return abs(_safe_float(row.get("mid_price", 0.0)) - mean(history)) / sigma

    market_rows.sort(
        key=lambda row: (
            -signal_strength(row),
            -(
                _safe_float(row.get("bid_size", 0.0)) * _safe_float(row.get("bid", 0.0))
                + _safe_float(row.get("ask_size", 0.0)) * _safe_float(row.get("ask", 0.0))
            ),
            str(row.get("ticker", "")),
        )
    )
    selected_rows = market_rows[: _max_markets()]

    markets: list[str] = []
    for row in selected_rows:
        ticker = str(row["ticker"])
        spread = _safe_float(row.get("spread"), _safe_float(row.get("ask", 0.0)) - _safe_float(row.get("bid", 0.0)))
        recent_prices = [_safe_float(value) for value in row.get("price_history", [])[-20:]]
        short_mean = mean(recent_prices[-5:]) if recent_prices else _safe_float(row.get("mid_price", 0.0))
        long_mean = mean(recent_prices) if recent_prices else short_mean
        vol = pstdev(recent_prices) if len(recent_prices) > 1 else 0.0
        momentum = recent_prices[-1] - recent_prices[0] if len(recent_prices) > 1 else 0.0

        best_bid = _safe_float(row.get("bid", 0.0))
        best_ask = _safe_float(row.get("ask", 0.0))
        no_bid = _safe_float(row.get("no_bid", 0.0))
        no_ask = _safe_float(row.get("no_ask", 0.0))
        liquidity = _safe_float(row.get("bid_size", 0.0)) + _safe_float(row.get("ask_size", 0.0))
        maker_fee = calculate_fee(best_bid, 1, "limit")
        taker_fee = calculate_fee(best_ask, 1, "market")
        expected_edge = short_mean - _safe_float(row.get("mid_price", 0.0))

        markets.append(
            f"{ticker}: Current market mid={_safe_float(row.get('mid_price', 0.0)):.2f} "
            f"Best bid/ask YES={best_bid:.2f}/{best_ask:.2f} NO={no_bid:.2f}/{no_ask:.2f} "
            f"Spread={spread:.2f} posY={context.current_position(ticker, 'YES')} posN={context.current_position(ticker, 'NO')} "
            f"mean5={short_mean:.1f} mean20={long_mean:.1f} mom20={momentum:+.1f} vol={vol:.1f} "
            f"recent_volume={_safe_float(row.get('volume', 0.0)):.0f} expected_edge={expected_edge:+.2f} "
            f"liquidity={liquidity:.1f} fee(mkt/limit)={taker_fee:.4f}/{maker_fee:.4f}"
        )

    positions = context.get_positions().get("positions", {})
    active_positions = {ticker: qty for ticker, qty in positions.items() if qty}
    recent_fills = context.get_recent_fills(limit=5)
    open_orders = context.get_open_orders().get("open_orders", [])
    time_to_settlement_seconds = context.time_to_settlement_seconds

    lines = [
        f"Timestamp: {context.timestamp}",
        f"Episode: {context.episode_id}",
        f"Market snapshot: showing {len(selected_rows)} of {len(market_rows)} by ranked edge",
        f"Current market: {context.timestamp}",
        f"Cash: {context.cash:.2f}",
        f"Current positions (non-zero): {active_positions}",
        f"Outstanding orders: {open_orders}",
        f"Time remaining: {time_to_settlement_seconds:.0f}",
        f"Recent trades: {recent_fills}",
    ]
    lines.extend(markets)

    if selected_rows:
        lines.extend(
            [
                "",
                "Current market state and fees are above. Use those values when composing decisions.",
            ]
        )

    lines.extend(
        [
            "Actions: return JSON only with zero actions or exactly one best action.",
            "JSON schema: {\"reasoning\":\"...\",\"confidence\":0.0,\"actions\":[{",
            "\"action\": \"BUY|SELL|HOLD|CANCEL|MODIFY\",",
            "\"ticker\":\"...\", \"contract_side\":\"YES|NO\", \"quantity\":0, \"order_type\":\"MARKET|LIMIT\",",
            "\"price\": null, \"order_id\": null, \"estimated_probability\": null, \"expected_edge_cents\": null, \"confidence\":0.0,",
        ]
    )
    lines.append(
        "Required: include BUY/SELL/CANCEL/MODIFY/LIMIT semantics, and always return confidence in [0,1]."
    )

    lines.append(
        "Context to include: Current positions, Cash, Outstanding orders, Spread, Best bid, Best ask, Recent trades, "
        "Rolling indicators, Expected edge, Trading fee approximation, Liquidity, and Time remaining."
    )

    return "\n".join(lines)
