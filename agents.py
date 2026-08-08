from __future__ import annotations

import os
import random
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Any

from historical_replay import HistoricalReplayError, calculate_fee
from llm_config import load_runtime_config
from llm_provider_manager import get_provider_manager
from llm_runner import LLMRunnerConfig, create_llm_runner


@dataclass
class _TickerState:
    prices: deque[float]
    volumes: deque[float]
    below_lower: bool = False
    above_upper: bool = False
    pending_orders: int = 0
    position: int = 0
    cash_allocation: float = 0.0
    indicator_state: dict[str, float] | None = None

    def __init__(self, window: int) -> None:
        self.prices = deque(maxlen=window)
        self.volumes = deque(maxlen=window)
        self.indicator_state = {}


class RandomAgent:
    def __init__(
        self,
        name: str = "RandomAgent",
        seed: int | str | None = None,
    ):
        self.name = name
        self.seed = seed
        self.position_cap = 10
        self.trade_probability = 0.10
        self._episode_id: str | None = None
        self._rng: random.Random | None = None

    def _deterministic_value(self, episode_id: str) -> int:
        normalized = str(episode_id) if self.seed is None else f"{self.seed}:{episode_id}"
        return int(__import__("hashlib").sha256(normalized.encode("utf-8")).hexdigest()[:8], 16)

    def decide_actions(self, context) -> list[dict[str, Any]]:
        episode_id = str(getattr(context, "episode_id", ""))
        if episode_id != self._episode_id or self._rng is None:
            self._episode_id = episode_id
            self._rng = random.Random(self._deterministic_value(episode_id))

        if self._rng.random() > self.trade_probability:
            return []

        markets = [
            row
            for row in context.get_markets().get("markets", [])
            if float(row.get("bid", 0.0)) > 0 and float(row.get("ask", 0.0)) > 0
        ]
        if not markets:
            return []

        row = self._rng.choice(markets)
        ticker = str(row["ticker"])
        contract_side = "YES" if self._rng.random() < 0.5 else "NO"
        current = context.current_position(ticker, contract_side)
        action = "BUY" if current < self.position_cap else "SELL"
        qty = self._rng.randint(1, 3)
        if action == "BUY":
            qty = min(qty, self.position_cap - current)
            price = float(row["ask"]) if contract_side == "YES" else 100.0 - float(row["bid"])
            fee = calculate_fee(price, qty, "market")
            if qty <= 0 or context.cash < qty * price / 100.0 + fee:
                return []
        else:
            qty = min(qty, current)
            price = float(row["bid"]) if contract_side == "YES" else 100.0 - float(row["ask"])
            if qty <= 0:
                return []

        return [
            {
                "action": action,
                "ticker": ticker,
                "contract_side": contract_side,
                "qty": int(qty),
                "quantity": int(qty),
                "order_type": "MARKET",
                "price": round(float(price), 4),
                "confidence": 0.45,
            }
        ]


class BollingerBandsAgent:
    def __init__(
        self,
        name: str = "BollingerBands",
        window: int = 20,
        k: float = 2.0,
        order_qty: int = 40,
        position_cap: int = 50,
        max_spread: float = 2.5,
        min_size: float = 2.0,
        min_liquidity: float = 8.0,
        spread_buffer: float = 0.35,
        max_pending_age: int = 3,
        settlement_cutoff_seconds: int = 900,
    ):
        self.name = name
        self.window = int(window)
        self.k = float(k)
        self.order_qty = max(1, int(order_qty))
        self.position_cap = int(position_cap)
        self.max_spread = float(max_spread)
        self.min_size = float(min_size)
        self.min_liquidity = float(min_liquidity)
        self.spread_buffer = float(spread_buffer)
        self.max_pending_age = max(1, int(max_pending_age))
        self.settlement_cutoff_seconds = max(0, int(settlement_cutoff_seconds))
        self._states: dict[str, _TickerState] = defaultdict(lambda: _TickerState(self.window))
        self._episode_id: str | None = None
        self._decision_step = 0
        self._diagnostics_by_episode: dict[str, defaultdict[str, int]] = {}

    def _state(self, ticker: str) -> _TickerState:
        return self._states[ticker]

    def _bump(self, key: str, amount: int = 1) -> None:
        if self._episode_id is None:
            return
        counters = self._diagnostics_by_episode.setdefault(
            self._episode_id,
            defaultdict(int),
        )
        counters[str(key)] += int(amount)

    def diagnostics(self) -> dict[str, dict[str, int]]:
        return {
            episode_id: dict(sorted(counters.items()))
            for episode_id, counters in sorted(self._diagnostics_by_episode.items())
        }

    @staticmethod
    def _edge_from_band(price: float, sma: float, std: float) -> float:
        if std <= 0:
            return 0.0
        return (sma - price) / std

    def _entry_qty(self, signal_strength: float, capacity: int) -> int:
        # Keep per-entry risk bounded even when a price overshoots the band.
        # Strong excursions may add at most ten percent to the base size.
        strength_ratio = max(1.0, float(signal_strength) / max(self.k, 1e-6))
        scaled_qty = round(self.order_qty * min(1.1, strength_ratio))
        return max(0, min(int(scaled_qty), int(capacity)))

    def decide_actions(self, context) -> list[dict[str, Any]]:
        actions: list[dict[str, Any]] = []
        episode_id = str(getattr(context, "episode_id", ""))
        if self._episode_id is None:
            self._episode_id = episode_id
        elif episode_id != self._episode_id:
            self._episode_id = episode_id
            self._decision_step = 0
            self._states.clear()
        self._diagnostics_by_episode.setdefault(episode_id, defaultdict(int))
        self._bump("decision_calls")
        self._decision_step += 1
        open_orders = context.get_open_orders().get("open_orders", [])
        open_by_ticker: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for order in open_orders:
            open_by_ticker[str(order.get("ticker", ""))].append(order)

        for row in context.get_markets().get("markets", []):
            self._bump("market_rows_seen")
            ticker = str(row["ticker"])
            mid = float(row.get("mid_price", 0.0))
            bid = float(row.get("bid", 0.0))
            ask = float(row.get("ask", 0.0))
            spread = float(row.get("spread", ask - bid))
            liquidity = float(row.get("bid_size", 0.0) + row.get("ask_size", 0.0))

            state = self._state(ticker)
            if mid <= 0 or bid <= 0 or ask <= 0:
                self._bump("rejected_invalid_or_one_sided_book")
                continue

            state.prices.append(mid)
            if len(state.prices) < self.window:
                self._bump("rejected_warmup")
                continue

            if spread <= 0:
                self._bump("rejected_nonpositive_spread")
                continue
            if spread > self.max_spread:
                self._bump("rejected_spread_too_wide")
                continue
            if liquidity < self.min_liquidity or bid <= 0 or ask <= 0:
                self._bump("rejected_liquidity_too_low")
                continue
            if float(state.prices[-1]) <= 0:
                continue

            prices = list(state.prices)[-self.window :]
            sma = mean(prices)
            std = max(pstdev(prices), 1e-6)
            lower = sma - self.k * std
            upper = sma + self.k * std

            below = mid <= lower
            above = mid >= upper
            crossed_below = below and not state.below_lower
            crossed_above = above and not state.above_upper
            if below:
                self._bump("signal_below_lower_active")
            if above:
                self._bump("signal_above_upper_active")
            if crossed_below:
                self._bump("signal_crossed_below")
            if crossed_above:
                self._bump("signal_crossed_above")
            state.below_lower = below
            state.above_upper = above

            yes_position = context.current_position(ticker, "YES")
            no_position = context.current_position(ticker, "NO")
            ticker_orders = open_by_ticker.get(ticker, [])
            yes_exit = yes_position > 0 and mid >= sma
            no_exit = no_position > 0 and mid <= sma

            # Cancel stale quotes or quotes whose signal has disappeared.
            for order in ticker_orders:
                age = self._decision_step - int(order.get("placed_step", self._decision_step))
                contract_side = str(order.get("contract_side", "YES")).upper()
                order_side = str(order.get("side", "BUY")).upper()
                if order_side == "SELL":
                    signal_valid = yes_exit if contract_side == "YES" else no_exit
                else:
                    signal_valid = below if contract_side == "YES" else above
                if age >= self.max_pending_age or not signal_valid:
                    self._bump(
                        "cancel_stale_order"
                        if age >= self.max_pending_age
                        else "cancel_signal_disappeared"
                    )
                    actions.append(
                        {
                            "action": "CANCEL",
                            "ticker": ticker,
                            "order_id": int(order["order_id"]),
                        }
                    )

            # Avoid binary settlement exposure when there is no time left for
            # a passive exit to fill.
            if context.time_to_settlement_seconds <= self.settlement_cutoff_seconds:
                self._bump("settlement_cutoff_market_rows")
                if yes_position > 0:
                    self._bump("settlement_liquidation_yes")
                    actions.append(
                        {
                            "action": "SELL",
                            "ticker": ticker,
                            "contract_side": "YES",
                            "qty": yes_position,
                            "quantity": yes_position,
                            "order_type": "MARKET",
                            "confidence": 0.9,
                        }
                    )
                if no_position > 0:
                    self._bump("settlement_liquidation_no")
                    actions.append(
                        {
                            "action": "SELL",
                            "ticker": ticker,
                            "contract_side": "NO",
                            "qty": no_position,
                            "quantity": no_position,
                            "order_type": "MARKET",
                            "confidence": 0.9,
                        }
                    )
                continue

            # Post exits at the offer after the mean is reached. A resting
            # sell is the maker-side analogue of spread capture.
            if yes_exit:
                self._bump("signal_yes_exit")
                has_exit = any(
                    str(order.get("side", "")).upper() == "SELL"
                    and str(order.get("contract_side", "YES")).upper() == "YES"
                    for order in ticker_orders
                )
                qty = min(self.order_qty, yes_position)
                if qty > 0 and not has_exit:
                    self._bump("submitted_yes_exit")
                    actions.append(
                        {
                            "action": "SELL",
                            "ticker": ticker,
                            "contract_side": "YES",
                            "qty": qty,
                            "quantity": qty,
                            "order_type": "LIMIT",
                            "price": round(max(bid + 1.0, ask - 1.0), 4),
                            "confidence": 0.78,
                        }
                    )
                continue
            if no_exit:
                self._bump("signal_no_exit")
                has_exit = any(
                    str(order.get("side", "")).upper() == "SELL"
                    and str(order.get("contract_side", "YES")).upper() == "NO"
                    for order in ticker_orders
                )
                qty = min(self.order_qty, no_position)
                no_ask = 100.0 - bid
                no_bid = 100.0 - ask
                if qty > 0 and not has_exit:
                    self._bump("submitted_no_exit")
                    actions.append(
                        {
                            "action": "SELL",
                            "ticker": ticker,
                            "contract_side": "NO",
                            "qty": qty,
                            "quantity": qty,
                            "order_type": "LIMIT",
                            "price": round(max(no_bid + 1.0, no_ask - 1.0), 4),
                            "confidence": 0.78,
                        }
                    )
                continue
            if ticker_orders:
                if crossed_below or crossed_above:
                    self._bump("rejected_existing_order")
                else:
                    self._bump("existing_order_no_new_crossing")
                continue

            if crossed_below and yes_position < self.position_cap:
                signal_strength = abs(mid - sma) / std
                qty = self._entry_qty(signal_strength, self.position_cap - yes_position)
                self._bump(f"actionable_yes_strength_{min(4, int(signal_strength))}sigma")
                fair_edge_cents = sma - ask
                entry_price = min(ask - 1.0, bid + 1.0)
                maker_fee_cents = calculate_fee(entry_price, qty, "limit") * 100.0 / max(qty, 1)
                if float(row.get("bid_size", 0.0)) < self.min_size:
                    self._bump("actionable_yes_bid_depth_below_min_size")
                required_cash = qty * entry_price / 100.0 + calculate_fee(entry_price, qty, "limit")
                if required_cash > float(context.cash):
                    self._bump("actionable_yes_cash_insufficient")
                if qty > 0 and fair_edge_cents > maker_fee_cents + self.spread_buffer:
                    self._bump("submitted_yes_entry")
                    actions.append(
                        {
                            "action": "BUY",
                            "ticker": ticker,
                            "contract_side": "YES",
                            "qty": qty,
                            "quantity": qty,
                            "order_type": "LIMIT",
                            "price": round(entry_price, 4),
                            "confidence": 0.68,
                        }
                    )
                else:
                    self._bump("rejected_yes_fee_edge_threshold")
                continue
            if crossed_below:
                self._bump("rejected_yes_position_cap")
                continue

            if crossed_above and no_position < self.position_cap:
                signal_strength = abs(mid - sma) / std
                qty = self._entry_qty(signal_strength, self.position_cap - no_position)
                self._bump(f"actionable_no_strength_{min(4, int(signal_strength))}sigma")
                no_ask = 100.0 - bid
                no_bid = 100.0 - ask
                fair_edge_cents = ask - sma
                entry_price = min(no_ask - 1.0, no_bid + 1.0)
                maker_fee_cents = calculate_fee(entry_price, qty, "limit") * 100.0 / max(qty, 1)
                if float(row.get("ask_size", 0.0)) < self.min_size:
                    self._bump("actionable_no_bid_depth_below_min_size")
                required_cash = qty * entry_price / 100.0 + calculate_fee(entry_price, qty, "limit")
                if required_cash > float(context.cash):
                    self._bump("actionable_no_cash_insufficient")
                if qty > 0 and fair_edge_cents > maker_fee_cents + self.spread_buffer:
                    self._bump("submitted_no_entry")
                    actions.append(
                        {
                            "action": "BUY",
                            "ticker": ticker,
                            "contract_side": "NO",
                            "qty": qty,
                            "quantity": qty,
                            "order_type": "LIMIT",
                            "price": round(entry_price, 4),
                            "confidence": 0.68,
                        }
                    )
                else:
                    self._bump("rejected_no_fee_edge_threshold")
                continue
            if crossed_above:
                self._bump("rejected_no_position_cap")
                continue

            self._bump("no_valid_crossing_or_exit")

        return actions


class LLMAgent:
    def __init__(self, name: str = "LLMAgent", runner: Any | None = None, config: LLMRunnerConfig | None = None):
        self.name = name
        self.policy_source = None
        self.last_decision_source = None
        self._current_episode_id = None
        self._market_step = 0
        self.model_calls = 0
        self.invalid_response_count = 0
        self._invalid_response_baseline = 0
        self.runtime_status = "ready"
        self.fallback_reason = None
        self.risk_rejected_actions = 0
        self.max_order_qty = 5
        self.max_position_per_side = 10
        self.min_edge_buffer_cents = 0.5
        self.max_new_notional_fraction = 0.02
        self.settlement_cutoff_seconds = 900
        runtime = load_runtime_config()
        try:
            self.decision_interval_steps = max(1, int(os.environ.get("LLM_DECISION_INTERVAL_STEPS", "1")))
        except ValueError:
            self.decision_interval_steps = 1
        self._provider = getattr(runtime, "provider", "ollama") or "ollama"
        self._configured_model = getattr(runtime, "model", "qwen2.5:7b-instruct") or "qwen2.5:7b-instruct"

        if config is not None:
            self._provider = getattr(config, "provider", self._provider) or self._provider
            self._configured_model = getattr(config, "model", self._configured_model) or self._configured_model

        if runner is None:
            try:
                self.runner = get_provider_manager().get_runner() if config is None else create_llm_runner(config=config)
            except Exception as exc:
                self.runtime_status = "unavailable"
                self.fallback_reason = str(exc)
                self.policy_source = f"{self._provider}:{self._configured_model}"
                self.runner = None
            else:
                self.policy_source = f"{self._provider}:{self._configured_model}"
        else:
            self.runner = runner
            self.policy_source = f"{self._provider}:{self._configured_model}"

        self._invalid_response_baseline = int(getattr(self.runner, "invalid_response_count", 0)) if self.runner is not None else 0

    def decide_actions(self, context):
        episode_id = getattr(context, "episode_id", None)
        if episode_id != self._current_episode_id:
            self._current_episode_id = episode_id
            self._market_step = 0
            self.model_calls = 0
            self.invalid_response_count = 0
            self._invalid_response_baseline = int(getattr(self.runner, "invalid_response_count", 0))
            if self.runner is not None:
                try:
                    start_episode = getattr(self.runner, "start_episode", None)
                    if callable(start_episode):
                        start_episode(str(episode_id or ""))
                except HistoricalReplayError as exc:
                    self.runtime_status = "failed"
                    self.fallback_reason = str(exc)
                    self.last_decision_source = "provider_not_ready"
                    raise
                else:
                    self.runtime_status = "ready"
                    self.fallback_reason = None
            self.risk_rejected_actions = 0
        if self.runtime_status == "degraded":
            # A replay-level guard records the provider failure and keeps the
            # rest of the episode deterministic.  Do not retry a timed-out
            # backend on every market event.
            self._market_step += 1
            return []
        if self.runtime_status not in {"ready"}:
            return []
        self._market_step += 1
        if (self._market_step - 1) % self.decision_interval_steps:
            return []
        try:
            if self.runner is None:
                raise HistoricalReplayError("LLM runner unavailable")
            actions = self.runner.decide_actions(context)
        except HistoricalReplayError as exc:
            self.runtime_status = "failed"
            self.fallback_reason = str(exc)
            self.last_decision_source = "inference_failure"
            raise
        self.model_calls += 1
        self.invalid_response_count = max(
            0,
            int(getattr(self.runner, "invalid_response_count", 0)) - self._invalid_response_baseline,
        )
        if bool(getattr(self.runner, "last_response_cached", False)):
            self.last_decision_source = "cache"
        else:
            self.last_decision_source = "ollama"
        return self._apply_risk_policy(context, actions)

    def _reject_risk(self) -> None:
        self.risk_rejected_actions += 1

    def _apply_risk_policy(self, context, actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        markets = {
            str(row["ticker"]): row
            for row in context.get_markets().get("markets", [])
        }
        open_orders = context.get_open_orders().get("open_orders", [])
        approved: list[dict[str, Any]] = []

        for raw in actions:
            action = dict(raw)
            action_name = str(action.get("action", "HOLD")).strip().upper()
            if action_name == "HOLD":
                approved.append({"action": "HOLD"})
                continue
            if action_name in {"CANCEL", "MODIFY"}:
                if not str(action.get("ticker", "")).strip() or not action.get("order_id"):
                    self._reject_risk()
                    continue
                approved.append(action)
                continue
            if action_name not in {"BUY", "SELL"}:
                continue

            ticker = str(action.get("ticker", "")).strip()
            row = markets.get(ticker)
            contract_side = str(action.get("contract_side", "YES")).strip().upper()
            if row is None or contract_side not in {"YES", "NO"}:
                self._reject_risk()
                continue

            current = context.current_position(ticker, contract_side)
            requested_qty = max(0, int(action.get("qty") or action.get("quantity") or 0))
            if action_name == "SELL":
                qty = min(requested_qty, self.max_order_qty, current)
                if qty <= 0:
                    self._reject_risk()
                    continue
                action["qty"] = qty
                action["quantity"] = qty
                approved.append(action)
                continue

            if context.time_to_settlement_seconds <= self.settlement_cutoff_seconds:
                self._reject_risk()
                continue
            if any(
                str(order.get("ticker", "")) == ticker
                and str(order.get("contract_side", "YES")).upper() == contract_side
                and str(order.get("side", "BUY")).upper() == "BUY"
                for order in open_orders
            ):
                self._reject_risk()
                continue

            capacity = self.max_position_per_side - current
            qty = min(requested_qty, self.max_order_qty, capacity)
            if qty <= 0:
                self._reject_risk()
                continue

            confidence = float(action.get("confidence", 0.0) or 0.0)
            if not 0.0 <= confidence <= 1.0:
                self._reject_risk()
                continue

            if action_name == "BUY":
                try:
                    estimated_yes = float(action.get("estimated_probability"))
                except (TypeError, ValueError):
                    self._reject_risk()
                    continue
                if not 0.0 <= estimated_yes <= 100.0 or confidence < 0.6:
                    self._reject_risk()
                    continue
            else:
                estimated_yes = 50.0

            if requested_qty <= 0:
                self._reject_risk()
                continue

            order_type = str(action.get("order_type", "MARKET")).strip().upper()
            yes_bid = float(row.get("bid", 0.0))
            yes_ask = float(row.get("ask", 0.0))
            best_bid = yes_bid if contract_side == "YES" else 100.0 - yes_ask
            best_ask = yes_ask if contract_side == "YES" else 100.0 - yes_bid
            if order_type == "LIMIT":
                try:
                    price = float(action.get("price"))
                except (TypeError, ValueError):
                    self._reject_risk()
                    continue
                crosses = price >= best_ask
                fee_kind = "market" if crosses else "limit"
                if price < best_bid or price > best_ask:
                    self._reject_risk()
                    continue
            else:
                order_type = "MARKET"
                price = best_ask
                fee_kind = "market"

            fair_contract = estimated_yes if contract_side == "YES" else 100.0 - estimated_yes
            expected_edge = fair_contract - price
            fee = calculate_fee(price, qty, fee_kind)
            if action_name == "BUY":
                fee_per_contract_cents = fee * 100.0 / max(qty, 1)
                if expected_edge <= fee_per_contract_cents + self.min_edge_buffer_cents:
                    self._reject_risk()
                    continue

            risk_budget = min(
                float(context.cash),
                max(0.0, float(context.equity) * self.max_new_notional_fraction),
            )
            unit_cost = price / 100.0 + fee / max(qty, 1)
            affordable = int(math.floor(risk_budget / max(unit_cost, 1e-9)))
            qty = min(qty, affordable)
            if qty <= 0:
                self._reject_risk()
                continue

            action.update(
                {
                    "qty": qty,
                    "quantity": qty,
                    "contract_side": contract_side,
                    "order_type": order_type,
                    "price": round(price, 4) if order_type == "LIMIT" else action.get("price"),
                    "expected_edge_cents": round(expected_edge, 4),
                }
            )
            approved.append(action)

        return approved


def run_simulation(episode_name, agents, bankroll, stop_loss_config=None):
    from historical_replay import run_episode_agent, resolve_paper_episode_id, require_paper_files
    from pathlib import Path
    import os

    episode_id = resolve_paper_episode_id(episode_name)
    episode_root = Path(os.environ.get("PREDICTIONMARKET_EPISODES_DIR", "episodes")) / episode_id
    require_paper_files(episode_root.parent, [episode_id])

    results = {}
    for agent in agents:
        row = run_episode_agent(
            episode_id=episode_id,
            episode_path=episode_root,
            agent=agent,
            bankroll=float(bankroll),
            stop_loss_config=stop_loss_config,
        )
        results[row["agent"]] = row
    return results


def calculate_fee_with_type(price: float, qty: int, order_type: str) -> float:
    return calculate_fee(price, qty, order_type)


def calculate_sharpe(equity_history):
    if len(equity_history) < 2:
        return 0.0
    returns = [(cur - prev) / prev for prev, cur in zip(equity_history, equity_history[1:]) if prev]
    if len(returns) < 2:
        return 0.0
    stdev = pstdev(returns)
    return 0.0 if stdev == 0 else float(mean(returns) / stdev * (len(returns) ** 0.5))


def calculate_max_drawdown(equity_history):
    if not equity_history:
        return 0.0
    peak = float(equity_history[0])
    max_drawdown = 0.0
    for value in equity_history:
        value = float(value)
        peak = max(peak, value)
        if peak:
            max_drawdown = max(max_drawdown, (peak - value) / peak)
    return max_drawdown * 100


def get_episode_market_rows(*_args, **_kwargs):
    raise HistoricalReplayError("non-paper market rows are removed from benchmark pipeline")


def get_episode_price_series(*_args, **_kwargs):
    raise HistoricalReplayError("non-paper price series are removed from benchmark pipeline")
