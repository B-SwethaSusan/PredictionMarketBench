from __future__ import annotations

from agents import (  # noqa: F401
    calculate_fee as _calculate_fee,
    calculate_max_drawdown,
    calculate_sharpe,
    get_episode_market_rows,
    get_episode_price_series,
    run_simulation,
    RandomAgent,
    BollingerBandsAgent,
    LLMAgent,
)

# Re-export names expected by existing entrypoints and tests.
from agents import calculate_sharpe as calculate_sharpe, calculate_max_drawdown, run_simulation, RandomAgent, BollingerBandsAgent, LLMAgent  # noqa: F401,E501


def calculate_fee(price: float, qty: int, order_type: str):
    return _calculate_fee(price, qty, order_type)
