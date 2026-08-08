from __future__ import annotations

import json
import math
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from statistics import mean, pstdev, stdev
from typing import Any

PAPER_EPISODE_FILES = ("metadata.json", "orderbook.parquet", "trades.parquet", "settlement.json")
_SYNTHETIC_EPISODE_START = datetime(2026, 1, 1, tzinfo=timezone.utc)
_SYNTHETIC_EPISODE_STEPS = 240
_SYNTHETIC_EPISODE_INTERVAL_SECONDS = 60
FILL_MODEL_ASSUMPTIONS = {
    "market_fills": (
        "Market orders sweep visible orderbook depth at or better than the market bid/ask, "
        "filling multiple levels until requested size or available depth is exhausted."
    ),
    "limit_fills": (
        "Limit orders rest at the posted level; they fill when a trade executes through that "
        "price and remaining queue is considered."
    ),
    "partial_fills": (
        "Partial fills are allowed when requested quantity exceeds currently available depth or "
        "front-of-queue volume; filled fraction is tracked per trade."
    ),
    "queue_estimation": (
        "Displayed level size is used as initial displayed queue ahead, then all active resting "
        "orders at the same level are appended to model queue position."
    ),
    "assumptions": [
        "No hidden liquidity is modeled.",
        "No sub-millisecond race conditions; fills are bucketed at decision timestamps.",
        "Order book timestamps are trusted and all prices are percentage probabilities in [0,100].",
    ],
}


def resolve_paper_episode_id(episode_id: str) -> str:
    aliases = {
        "bitcoin": "KXBTCD-26JAN2017",
        "BTCD-26JAN2017": "KXBTCD-26JAN2017",
        "weather": "KXHIGHNY-26JAN20",
        "HIGHNY-26JAN20": "KXHIGHNY-26JAN20",
        "nfl": "KXNFLGAME-26JAN11BUFJAC",
        "NFLGAME-26JAN11": "KXNFLGAME-26JAN11BUFJAC",
        "ncaaf": "KXNCAAF-26",
        "NCAAF-26": "KXNCAAF-26",
    }
    if episode_id in aliases:
        return aliases[episode_id]
    if episode_id.startswith("KX"):
        return episode_id
    return f"KX{episode_id}"


class HistoricalReplayError(RuntimeError):
    """Raised when replay preconditions or runtime assumptions are invalid."""


def _to_float(value: Any, default: float = 0.0) -> float:
    if value in (None, ""):
        return default
    try:
        raw = float(str(value).replace("$", "").replace(",", "").strip())
    except (TypeError, ValueError):
        return default
    if not math.isfinite(raw):
        return default
    return raw


def _to_int(value: Any, default: int = 0) -> int:
    if value in (None, ""):
        return default
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def _probability_price(value: Any, default: float = 0.0) -> float:
    value = _to_float(value, default)
    if 0 < value <= 1:
        value *= 100.0
    return max(0.0, min(100.0, value))


def _first(raw: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in raw and raw[key] not in (None, ""):
            return raw[key]
    return default


def _timestamp_value(raw: dict[str, Any]) -> str:
    return str(
        _first(
            raw,
            (
                "timestamp",
                "ts",
                "time",
                "datetime",
                "created_at",
                "createdAt",
                "updated_at",
                "updatedAt",
            ),
            "",
        )
    )


def _timestamp_seconds(value: str) -> float:
    raw = str(value or "").strip()
    if not raw:
        raise HistoricalReplayError("missing timestamp")
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(raw).timestamp()
    except ValueError:
        try:
            return float(raw)
        except ValueError as exc:
            raise HistoricalReplayError(f"unparseable timestamp: {value!r}") from exc


def _read_parquet_records(path, *, batch_size: int = 8192):
    """Yield Parquet rows without materializing the entire table twice.

    The historical Bitcoin orderbook contains hundreds of thousands of rows
    with JSON-encoded depth strings.  ``pandas.DataFrame.to_dict('records')``
    temporarily keeps the Arrow table, the DataFrame, and a second complete
    Python representation alive at once, which can exceed the memory limit of
    a local or containerized web process.  Arrow batches keep the temporary
    allocation bounded while preserving the normalized replay API.
    """
    try:
        import pyarrow.parquet as parquet
    except ModuleNotFoundError as exc:
        # Keep the error actionable when the optional Parquet runtime is not
        # installed; pandas is not a safe fallback for large benchmark files.
        raise HistoricalReplayError("parquet support requires pyarrow") from exc

    try:
        parquet_file = parquet.ParquetFile(path)
        try:
            # Arrow's threaded decoder has been observed to segfault when a
            # large replay file is opened repeatedly in the long-lived Flask
            # process.  Replay latency is CPU-bound already, so favor process
            # stability over decoder parallelism here.
            for batch in parquet_file.iter_batches(
                batch_size=max(1, int(batch_size)),
                use_threads=False,
            ):
                yield from batch.to_pylist()
        finally:
            parquet_file.close()
    except Exception as exc:
        if isinstance(exc, HistoricalReplayError):
            raise
        raise HistoricalReplayError(f"failed to read parquet file {path}: {exc}") from exc


def episode_dir(root, episode_id: str):
    return root / episode_id


def missing_paper_files(root, episode_ids: list[str] | tuple[str, ...]) -> dict[str, list[str]]:
    missing: dict[str, list[str]] = {}
    for episode_id in episode_ids:
        directory = episode_dir(root, episode_id)
        absent = [name for name in PAPER_EPISODE_FILES if not (directory / name).exists()]
        if absent:
            missing[episode_id] = absent
    return missing


def require_paper_files(root, episode_ids: list[str] | tuple[str, ...]) -> None:
    missing = missing_paper_files(root, episode_ids)
    if missing:
        detail = "; ".join(f"{episode}: {', '.join(files)}" for episode, files in missing.items())
        raise HistoricalReplayError(f"missing required paper replay files under {root}: {detail}")


def _level_price(level: Any, default: float = 0.0) -> float:
    if isinstance(level, dict):
        return _to_float(level.get("price"), default)
    if isinstance(level, (tuple, list)) and level:
        return _to_float(level[0], default)
    return default


def _level_size(level: Any, default: float = 0.0) -> float:
    if isinstance(level, dict):
        return _to_float(level.get("size"), default)
    if isinstance(level, (tuple, list)) and len(level) > 1:
        return _to_float(level[1], default)
    return default


def _book_levels(raw: Any, *, compact: bool = False) -> list[dict[str, Any]] | list[tuple[float, float]]:
    if raw in (None, ""):
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    if not isinstance(raw, list):
        return []
    levels = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        explicit_cents = _first(item, ("price_cents", "priceCents"))
        price = (
            max(0.0, min(100.0, _to_float(explicit_cents, 0.0)))
            if explicit_cents is not None
            else _probability_price(_first(item, ("price", "p"), 0.0), 0.0)
        )
        size = _to_float(_first(item, ("size", "qty", "quantity", "count"), 0.0), 0.0)
        if price > 0 and size > 0:
            levels.append((float(price), float(size)) if compact else {"price": float(price), "size": float(size)})
    return levels


def _best_level(levels: list[Any], side: str) -> float:
    if not levels:
        return 0.0
    candidates = [_level_price(level) for level in levels if _level_price(level) > 0]
    if not candidates:
        return 0.0
    if str(side).lower() == "bid":
        return max(candidates)
    if str(side).lower() == "ask":
        return min(candidates)
    return 0.0

def _normalize_book_row(raw: dict[str, Any], index: int, *, compact: bool = False) -> dict[str, Any] | None:
    ticker = str(_first(raw, ("ticker", "market_ticker", "marketTicker"), "") or "")
    yes_bids = _book_levels(_first(raw, ("yes_bids", "yesBids")), compact=compact)
    yes_asks = _book_levels(_first(raw, ("yes_asks", "yesAsks")), compact=compact)
    no_bids = _book_levels(_first(raw, ("no_bids", "noBids")), compact=compact)
    if not yes_asks:
        yes_asks = [
            (100.0 - _level_price(level), _level_size(level)) if compact else
            {"price": 100.0 - _level_price(level), "size": _level_size(level)}
            for level in no_bids
        ]
        yes_asks.sort(key=_level_price)
    no_asks = [
        (100.0 - _level_price(level), _level_size(level)) if compact else
        {"price": 100.0 - _level_price(level), "size": _level_size(level)}
        for level in yes_bids
    ]
    no_asks.sort(key=_level_price)
    best_yes_bid_level = max(yes_bids, key=_level_price, default=None)
    best_yes_ask_level = min(yes_asks, key=_level_price, default=None)
    best_no_bid_level = max(no_bids, key=_level_price, default=None)

    bid = _probability_price(_first(raw, ("best_bid", "bestBid", "bid", "yes_bid", "yesBid"), 0.0), 0.0)
    ask = _probability_price(_first(raw, ("best_ask", "bestAsk", "ask", "yes_ask", "yesAsk"), 0.0), 0.0)
    if bid <= 0:
        bid = _level_price(best_yes_bid_level) if best_yes_bid_level else 0.0
    if ask <= 0:
        ask = _level_price(best_yes_ask_level) if best_yes_ask_level else 0.0
        if ask <= 0 and best_no_bid_level:
            no_bid = _level_price(best_no_bid_level)
            if no_bid > 0:
                ask = 100.0 - no_bid

    bid_size = _to_float(_first(raw, ("best_bid_size", "bestBidSize", "bid_size", "bidSize", "yes_bid_size"), 0.0), 0.0)
    ask_size = _to_float(_first(raw, ("best_ask_size", "bestAskSize", "ask_size", "askSize", "yes_ask_size"), 0.0), 0.0)
    if bid_size <= 0 and best_yes_bid_level and _level_price(best_yes_bid_level) == bid:
        bid_size = _level_size(best_yes_bid_level)
    if ask_size <= 0:
        if best_yes_ask_level and _level_price(best_yes_ask_level) == ask:
            ask_size = _level_size(best_yes_ask_level)
        elif best_no_bid_level and (100.0 - _level_price(best_no_bid_level)) == ask:
            ask_size = _level_size(best_no_bid_level)
    mid = _probability_price(_first(raw, ("mid_price", "mid", "price", "mark", "last", "lastTradePrice"), 0.0), 0.0)
    if mid <= 0 and bid > 0 and ask > 0:
        mid = (bid + ask) / 2.0

    return {
        "timestamp": _timestamp_value(raw),
        "sequence_id": _to_int(_first(raw, ("sequence_id", "sequenceId", "seq"), index), index),
        "ticker": ticker,
        "mid_price": round(float(mid), 6),
        "bid": round(float(bid), 6),
        "ask": round(float(ask), 6),
        "spread": max(0.0, float(ask) - float(bid)),
        "bid_size": max(0.0, float(bid_size)),
        "ask_size": max(0.0, float(ask_size)),
        "volume": 0.0,
        "yes_bids": yes_bids,
        "yes_asks": yes_asks,
        "no_bids": no_bids,
        "no_asks": no_asks,
    }

def _normalize_trade_row(raw: dict[str, Any], index: int) -> dict[str, Any]:
    explicit_cents = _first(raw, ("price_cents", "priceCents"))
    price = (
        max(0.0, min(100.0, _to_float(explicit_cents, 0.0)))
        if explicit_cents is not None
        else _probability_price(_first(raw, ("price", "trade_price", "last", "lastTradePrice"), 0.0), 0.0)
    )
    return {
        "timestamp": _timestamp_value(raw),
        "sequence_id": _to_int(_first(raw, ("sequence_id", "sequenceId", "seq"), index), index),
        "ticker": str(_first(raw, ("ticker", "market_ticker", "marketTicker"), "") or ""),
        "price": price,
        "qty": max(0.0, _to_float(_first(raw, ("count", "qty", "quantity", "size", "amount", "contracts"), 0.0), 0.0)),
        # Maker-queue consumption is determined by the aggressor, not the
        # contract-side column (which is YES throughout the released tape).
        "side": str(_first(raw, ("taker_side", "takerSide", "side"), "") or "").upper(),
    }


def load_metadata(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HistoricalReplayError(f"failed to read {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise HistoricalReplayError(f"{path} must contain a JSON object")
    return payload


def load_orderbook(path):
    rows = list(iter_orderbook_rows(path))
    rows.sort(key=lambda row: (_timestamp_seconds(row["timestamp"]), row.get("sequence_id", 0)))
    if not rows:
        raise HistoricalReplayError(f"{path} contains no usable order book rows")
    return rows


def iter_orderbook_rows(path):
    """Yield compact normalized orderbook rows in source order."""
    for index, raw in enumerate(_read_parquet_records(path)):
        row = _normalize_book_row(raw, index, compact=True)
        if row is not None:
            yield row


def load_trades(path):
    rows = list(iter_trade_rows(path))
    rows.sort(key=lambda row: (_timestamp_seconds(row["timestamp"]), row.get("sequence_id", 0)))
    return rows


def iter_trade_rows(path):
    """Yield normalized trade rows in source order."""
    for index, raw in enumerate(_read_parquet_records(path)):
        row = _normalize_trade_row(raw, index)
        if row["price"] > 0 and row["qty"] > 0 and row["ticker"]:
            yield row


def _settlement_value(payload: Any) -> float:
    if isinstance(payload, dict):
        for key in ("settlement_price", "settlementPrice", "price", "final_price", "finalPrice"):
            if key in payload:
                return _probability_price(payload[key], 0.0)
        for key in ("outcome", "resolved_outcome", "resolvedOutcome", "winner", "winning_outcome", "result"):
            value = str(payload.get(key, "")).strip().lower()
            if value in {"yes", "true", "1", "resolved_yes", "win"}:
                return 100.0
            if value in {"no", "false", "0", "resolved_no", "lose"}:
                return 0.0
    raise HistoricalReplayError("unrecognized settlement payload")


def load_settlement(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HistoricalReplayError(f"failed to read {path}: {exc}") from exc
    if isinstance(payload, dict) and payload and all(isinstance(value, dict) for value in payload.values()):
        return {str(ticker): _settlement_value(value) for ticker, value in payload.items()}
    try:
        return _settlement_value(payload)
    except HistoricalReplayError as exc:
        raise HistoricalReplayError(f"{path} does not contain a recognized settlement outcome") from exc


def load_settlement_timestamp(path) -> str | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HistoricalReplayError(f"failed to read {path}: {exc}") from exc
    if not isinstance(payload, dict):
        return None
    timestamps = [
        str(value.get("settled_ts") or value.get("settledAt") or "").strip()
        for value in payload.values()
        if isinstance(value, dict)
    ]
    timestamps = [value for value in timestamps if value]
    return min(timestamps, key=_timestamp_seconds) if timestamps else None


def load_episode_replay_data(episode_path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], Any, str | None]:
    """Load one historical episode once for reuse by multiple agents."""
    settlement_path = episode_path / "settlement.json"
    return (
        load_metadata(episode_path / "metadata.json"),
        load_orderbook(episode_path / "orderbook.parquet"),
        load_trades(episode_path / "trades.parquet"),
        load_settlement(settlement_path),
        load_settlement_timestamp(settlement_path),
    )


def calculate_fee(price: float, qty: float, order_type: str) -> float:
    kind = str(order_type).strip().lower()
    fee_rate = 0.07 if kind in {"market", "taker", "stop_loss", "crossing_limit"} else 0.0175
    probability = max(0.0, min(1.0, float(price) / 100.0))
    raw_dollars = fee_rate * probability * (1.0 - probability) * max(0.0, float(qty))
    # The kalshi_oct_2025 benchmark model rounds every fill up to a whole cent.
    return math.ceil(raw_dollars * 100.0 - 1e-12) / 100.0


def _seed_from_value(value: Any) -> int:
    raw = str(value or "").encode("utf-8")
    return int(__import__("hashlib").sha256(raw).hexdigest()[:16], 16)


@dataclass
class RestingOrder:
    order_id: int
    ticker: str
    side: str
    contract_side: str
    remaining: int
    initial_qty: int
    price: float
    queue_ahead: float
    placed_step: int
    canonical_side: str = "YES"
    canonical_price: float = 0.0
    order_type: str = "limit"
    remaining_cash_estimate: float = 0.0


@dataclass
class TickerState:
    ticker: str
    price_history: deque[float] = field(default_factory=lambda: deque(maxlen=20))
    volume_history: deque[float] = field(default_factory=lambda: deque(maxlen=20))
    pending_orders: list[RestingOrder] = field(default_factory=list)
    position: int = 0
    no_position: int = 0
    cash_allocation: float = 0.0
    no_cash_allocation: float = 0.0
    indicator_state: dict[str, float] = field(default_factory=dict)


@dataclass
class ReplayPortfolio:
    bankroll: float
    cash: float = field(init=False)
    fee_budget: float = 0.0
    states: dict[str, TickerState] = field(default_factory=dict)
    equity_history: list[float] = field(default_factory=list)
    trades: list[dict[str, Any]] = field(default_factory=list)
    fees_paid: float = 0.0
    filled_qty: int = 0
    submitted_qty: int = 0
    rejected_orders: int = 0
    order_count: int = 0
    stop_loss_triggered: int = 0
    stop_loss_markers: list[dict[str, Any]] = field(default_factory=list)
    stop_loss_config: dict[str, Any] = field(default_factory=lambda: {"enabled": False})
    positions: dict[str, int] = field(init=False)
    ticker_windows: int = 20
    _next_order_id: int = 1
    level_queue_ahead: dict[tuple[str, str, float], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cash = float(self.bankroll)
        self.equity_history = [float(self.bankroll)]
        self.positions = {}
        self.equity = self.cash

    @property
    def initial_stop_loss(self) -> dict[str, Any]:
        return dict(self.stop_loss_config)

    def ensure_ticker(self, ticker: str) -> TickerState:
        ticker = str(ticker)
        if ticker not in self.states:
            self.states[ticker] = TickerState(ticker=ticker)
        return self.states[ticker]

    def current_position(self, ticker: str, contract_side: str = "YES") -> int:
        state = self.ensure_ticker(ticker)
        return int(state.no_position if str(contract_side).upper() == "NO" else state.position)

    def positions_dict(self) -> dict[str, int]:
        positions: dict[str, int] = {}
        for ticker, state in self.states.items():
            positions[ticker] = state.position
            if state.no_position:
                positions[f"{ticker}::NO"] = state.no_position
        return positions

    def cash_allocation_dict(self) -> dict[str, float]:
        allocations: dict[str, float] = {}
        for ticker, state in self.states.items():
            allocations[ticker] = state.cash_allocation
            if state.no_cash_allocation:
                allocations[f"{ticker}::NO"] = state.no_cash_allocation
        return allocations

    def all_pending_orders(self) -> list[RestingOrder]:
        orders: list[RestingOrder] = []
        for state in self.states.values():
            orders.extend(state.pending_orders)
        return sorted(orders, key=lambda item: (item.ticker, item.order_id))

    def pending_orders_for_ticker(self, ticker: str) -> list[RestingOrder]:
        return list(self.ensure_ticker(ticker).pending_orders)

    def update_market_state(self, ticker: str, price: float, volume: float) -> None:
        state = self.ensure_ticker(ticker)
        if float(price) > 0:
            state.price_history.append(float(price))
        state.volume_history.append(max(0.0, float(volume)))

    def position_value(self, ticker: str, price: float | None = None, contract_side: str = "YES") -> float:
        if price is None:
            state = self.ensure_ticker(ticker)
            price = state.price_history[-1] if state.price_history else 0.0
        return self.current_position(ticker, contract_side) * float(price) / 100.0

    def realized_pnl(self) -> float:
        return self.cash - self.bankroll

    def unrealized_pnl(self, prices: dict[str, float]) -> float:
        pnl = 0.0
        for ticker, state in self.states.items():
            pnl += state.position * float(prices.get(ticker, 0.0)) / 100.0
            pnl += state.no_position * float(prices.get(f"{ticker}::NO", 0.0)) / 100.0
        return pnl

    def equity_mark(self, prices: dict[str, float]) -> float:
        return self.cash + self.unrealized_pnl(prices)

    def order_cash_required(self, ticker: str, qty: int, price: float, action: str, order_type: str) -> float:
        if action == "BUY":
            return qty * float(price) / 100.0 + calculate_fee(float(price), qty, str(order_type).lower())
        return 0.0

    def add_fill(
        self,
        ticker: str,
        signed_qty: int,
        price: float,
        fee: float,
        step: int,
        order_type: str,
        contract_side: str = "YES",
        requested_qty: int | None = None,
        fill_type: str | None = None,
        queue_ahead: float | None = None,
        partial: bool = False,
    ) -> bool:
        signed_qty = int(signed_qty)
        if signed_qty == 0:
            return False
        state = self.ensure_ticker(ticker)
        contract_side = str(contract_side).strip().upper()
        if contract_side not in {"YES", "NO"}:
            return False
        position_attr = "no_position" if contract_side == "NO" else "position"
        allocation_attr = "no_cash_allocation" if contract_side == "NO" else "cash_allocation"
        current_position = int(getattr(state, position_attr))
        current_allocation = float(getattr(state, allocation_attr))
        qty = abs(signed_qty)
        requested = abs(int(qty if requested_qty is None else requested_qty))
        if signed_qty > 0:
            cost = qty * float(price) / 100.0 + float(fee)
            if self.cash < cost - 1e-9:
                self.rejected_orders += 1
                return False
            self.cash -= cost
            current_allocation += cost
        else:
            if current_position < qty:
                self.rejected_orders += 1
                return False
            self.cash += qty * float(price) / 100.0 - float(fee)
            current_allocation = max(0.0, current_allocation - qty * float(price) / 100.0)

        current_position += signed_qty
        setattr(state, position_attr, current_position)
        setattr(state, allocation_attr, current_allocation)
        self.positions[ticker] = state.position
        self.positions[f"{ticker}::NO"] = state.no_position
        self.fees_paid += float(fee)
        if order_type != "settlement":
            self.filled_qty += qty
        self.trades.append(
            {
                "side": "BUY" if signed_qty > 0 else "SELL",
                "qty": qty,
                "price": float(price),
                "fee": float(fee),
                "step": int(step),
                "order_type": order_type,
                "fill_type": fill_type or ("market" if order_type == "market" else "limit"),
                "fill_fraction": round(float(qty) / float(requested), 4) if requested else 1.0,
                "queue_ahead_remaining": None if queue_ahead is None else float(queue_ahead),
                "is_partial": bool(partial),
                "ticker": ticker,
                "contract_side": contract_side,
            }
        )
        return True

    def _can_place_limit(self, ticker: str, side: str, qty: int, price: float, contract_side: str = "YES") -> bool:
        if side == "BUY":
            required = self.order_cash_required(ticker, qty, price, "BUY", "limit")
            return self.cash >= required - 1e-9
        if self.current_position(ticker, contract_side) < qty:
            return False
        return True

    def place_order(
        self,
        *,
        ticker: str,
        side: str,
        contract_side: str = "YES",
        qty: int,
        order_type: str,
        price: float | None,
        step: int,
        orderbook_row: dict[str, Any] | None = None,
        track_submission: bool = True,
    ) -> dict[str, Any]:
        side = str(side).strip().upper()
        if side not in {"BUY", "SELL"}:
            self.rejected_orders += 1
            return {"accepted": False, "reason": "INVALID_SIDE"}

        contract_side = str(contract_side).strip().upper()
        if contract_side not in {"YES", "NO"}:
            self.rejected_orders += 1
            return {"accepted": False, "reason": "INVALID_CONTRACT_SIDE"}

        qty = max(0, int(qty))
        if qty <= 0:
            self.rejected_orders += 1
            return {"accepted": False, "reason": "INVALID_QUANTITY"}

        order_type = str(order_type).strip().lower()
        if order_type not in {"market", "limit"}:
            self.rejected_orders += 1
            return {"accepted": False, "reason": "INVALID_ORDER_TYPE"}

        price_val = float(price) if price is not None else 0.0
        if not self._can_place_limit(ticker, side, qty, price_val, contract_side) and order_type == "limit":
            return {"accepted": False, "reason": "INSUFFICIENT_FUNDS"}

        if track_submission:
            self.submitted_qty += qty
            self.order_count += 1
        if order_type == "market":
            return {"accepted": True, "action": side, "ticker": ticker, "qty": qty, "order_type": "market"}

        state = self.ensure_ticker(ticker)
        if side == "BUY":
            canonical_side = contract_side
            canonical_price = float(price_val)
        else:
            canonical_side = "NO" if contract_side == "YES" else "YES"
            canonical_price = 100.0 - float(price_val)
        queue_key = (ticker, canonical_side, canonical_price)
        if queue_key not in self.level_queue_ahead:
            book_levels = (
                orderbook_row.get("yes_bids", [])
                if canonical_side == "YES" and orderbook_row
                else orderbook_row.get("no_bids", [])
                if orderbook_row
                else []
            )
            displayed = sum(
                _level_size(level)
                for level in book_levels
                if abs(_level_price(level) - canonical_price) < 1e-9
            )
            self.level_queue_ahead[queue_key] = max(0.0, displayed)
        agent_ahead = sum(
            order.remaining
            for order in state.pending_orders
            if order.canonical_side == canonical_side
            and abs(order.canonical_price - canonical_price) < 1e-9
        )
        queue_ahead = self.level_queue_ahead[queue_key] + agent_ahead
        remaining_cash = qty * float(price_val) / 100.0
        order = RestingOrder(
            order_id=self._next_order_id,
            ticker=ticker,
            side=side,
            contract_side=contract_side,
            remaining=qty,
            initial_qty=qty,
            price=float(price_val),
            queue_ahead=queue_ahead,
            placed_step=step,
            canonical_side=canonical_side,
            canonical_price=canonical_price,
            order_type="limit",
            remaining_cash_estimate=remaining_cash,
        )
        self._next_order_id += 1
        state.pending_orders.append(order)
        return {
            "accepted": True,
            "action": side,
            "ticker": ticker,
            "contract_side": contract_side,
            "qty": qty,
            "order_type": "limit",
            "price": float(price_val),
            "order_id": order.order_id,
        }

    def cancel_order(self, *, ticker: str, order_id: int) -> bool:
        state = self.ensure_ticker(ticker)
        before = len(state.pending_orders)
        state.pending_orders = [order for order in state.pending_orders if order.order_id != int(order_id)]
        if len(state.pending_orders) == before:
            return False
        return True

    def modify_order(
        self,
        *,
        ticker: str,
        order_id: int,
        qty: int | None = None,
        price: float | None = None,
    ) -> bool:
        state = self.ensure_ticker(ticker)
        for order in state.pending_orders:
            if order.order_id != int(order_id):
                continue
            if qty is not None:
                qty_int = int(qty)
                if qty_int <= 0:
                    return False
                order.remaining = qty_int
                order.initial_qty = qty_int
            if price is not None:
                price_f = float(price)
                order.price = price_f
            return True
        return False

    def close_all_positions(self, settlement_prices: dict[str, float], step: int) -> None:
        for ticker in list(self.states):
            self.settle_ticker(ticker, float(settlement_prices.get(ticker, 0.0)), step)

    def settle_ticker(self, ticker: str, yes_settlement: float, step: int) -> None:
        state = self.ensure_ticker(ticker)
        no_settlement = 100.0 - float(yes_settlement)
        for contract_side, settlement_price, position_attr in (
            ("YES", float(yes_settlement), "position"),
            ("NO", no_settlement, "no_position"),
        ):
            position = int(getattr(state, position_attr))
            if position <= 0:
                continue
            if settlement_price > 0:
                if not self.add_fill(
                    ticker,
                    -position,
                    settlement_price,
                    0.0,
                    step,
                    "settlement",
                    contract_side,
                ):
                    continue
            else:
                setattr(state, position_attr, 0)
        self.positions[ticker] = state.position
        state.pending_orders.clear()
        for queue_key in [key for key in self.level_queue_ahead if key[0] == ticker]:
            del self.level_queue_ahead[queue_key]

    def recent_fills(self, limit: int = 5) -> list[dict[str, Any]]:
        size = int(limit)
        if size < 1:
            size = 1
        return self.trades[-size:]

    def process_stop_losses(self, ticker: str, market_price: float, step: int) -> None:
        state = self.ensure_ticker(ticker)
        if not self.stop_loss_config.get("enabled"):
            return
        if state.position == 0:
            return

        stop_type = str(self.stop_loss_config.get("type", "percentage")).lower()
        stop_value = max(0.0, _to_float(self.stop_loss_config.get("value", 0.0), 0.0))
        if stop_value <= 0:
            return

        if stop_type == "percentage":
            if state.position > 0:
                entry_price = max(0.0, state.cash_allocation * 100.0 / max(1, state.position))
                stop_level = entry_price * (1.0 - stop_value / 100.0)
                trigger = market_price <= stop_level
            else:
                entry_price = max(0.0, -state.cash_allocation * 100.0 / min(-1, state.position))
                stop_level = entry_price * (1.0 + stop_value / 100.0)
                trigger = market_price >= stop_level
        else:
            avg_price = max(0.0, state.cash_allocation * 100.0 / max(1, abs(state.position)))
            trigger = (
                market_price <= avg_price - stop_value
                if state.position > 0
                else market_price >= avg_price + stop_value
            )

        if not trigger:
            return

        qty = abs(state.position)
        if qty <= 0:
            return
        fee = calculate_fee(float(market_price), qty, "market")
        self.add_fill(ticker, -qty if state.position > 0 else qty, float(market_price), fee, step, "stop_loss")
        self.stop_loss_triggered += 1
        self.stop_loss_markers.append(
            {
                "step": int(step),
                "ticker": ticker,
                "qty": int(qty),
                "reason": "stop_loss",
                "market_price": float(market_price),
                "order_type": "stop_loss",
            }
        )
        state.position = 0
        self.positions[ticker] = 0


def _select_trading_snapshot(
    decision_ts: float,
    row_by_ticker: dict[str, list[dict[str, Any]]],
    cursor_by_ticker: dict[str, int],
    prior_snapshot: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, int], dict[str, dict[str, Any]]]:
    snapshot: dict[str, dict[str, Any]] = dict(prior_snapshot)
    updated_cursors: dict[str, int] = {}
    for ticker, rows in row_by_ticker.items():
        cursor = cursor_by_ticker.get(ticker, 0)
        while cursor < len(rows) and _timestamp_seconds(rows[cursor]["timestamp"]) <= decision_ts:
            snapshot[ticker] = rows[cursor]
            cursor += 1
        updated_cursors[ticker] = cursor
    return snapshot, updated_cursors, snapshot


def _select_trades_for_interval(
    all_trades: list[dict[str, Any]],
    trade_cursor: int,
    start: float,
    end: float,
) -> tuple[int, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    while trade_cursor < len(all_trades):
        ts = _timestamp_seconds(all_trades[trade_cursor]["timestamp"])
        if ts <= start:
            trade_cursor += 1
            continue
        if ts > end:
            break
        rows.append(all_trades[trade_cursor])
        trade_cursor += 1
    return trade_cursor, rows


def _market_rows_to_market_stats(snapshot: dict[str, dict[str, Any]], start_ts: float, end_ts: float, portfolio: ReplayPortfolio) -> None:
    # Historically this helper updated rolling market metrics in place.
    # For benchmark determinism we keep a documented no-op and compute state
    # updates in the core replay loop explicitly.
    _ = (snapshot, start_ts, end_ts, portfolio)
    return


def _market_fill(
    portfolio: ReplayPortfolio,
    ticker: str,
    side: str,
    qty: int,
    orderbook_row: dict[str, Any],
    step: int,
    *,
    contract_side: str = "YES",
    limit_price: float | None = None,
    track_submission: bool = True,
) -> int:
    requested = max(0, int(qty))
    if requested <= 0:
        return 0
    if track_submission:
        portfolio.submitted_qty += requested
        portfolio.order_count += 1
    contract_side = str(contract_side).strip().upper()
    if side == "BUY":
        levels = list(orderbook_row.get("no_asks" if contract_side == "NO" else "yes_asks", []))
        if not levels:
            if contract_side == "NO":
                levels = [{
                    "price": 100.0 - _to_float(orderbook_row.get("bid"), 0.0),
                    "size": orderbook_row.get("bid_size", 0.0),
                }]
            else:
                levels = [{"price": orderbook_row.get("ask", 0.0), "size": orderbook_row.get("ask_size", 0.0)}]
        levels.sort(key=_level_price)
    else:
        levels = list(orderbook_row.get("no_bids" if contract_side == "NO" else "yes_bids", []))
        if not levels:
            if contract_side == "NO":
                levels = [{
                    "price": 100.0 - _to_float(orderbook_row.get("ask"), 0.0),
                    "size": orderbook_row.get("ask_size", 0.0),
                }]
            else:
                levels = [{"price": orderbook_row.get("bid", 0.0), "size": orderbook_row.get("bid_size", 0.0)}]
        levels.sort(key=lambda level: -_level_price(level))

    remaining = requested
    filled = 0
    filled_records: list[int] = []
    for level in levels:
        if remaining <= 0:
            break
        price = _level_price(level)
        available = max(0, _to_int(_level_size(level), 0))
        if available <= 0 or price <= 0:
            continue
        if limit_price is not None:
            if side == "BUY" and price > float(limit_price):
                break
            if side == "SELL" and price < float(limit_price):
                break
        if side == "SELL":
            available = min(available, portfolio.current_position(ticker, contract_side))
        fill = min(remaining, available)
        if fill <= 0:
            continue
        fee_kind = "crossing_limit" if limit_price is not None else "market"
        fee = calculate_fee(price, fill, fee_kind)
        success = portfolio.add_fill(
            ticker,
            fill if side == "BUY" else -fill,
            price,
            fee,
            step,
            fee_kind,
            contract_side,
            requested_qty=requested,
            fill_type="market" if limit_price is None else "crossed_limit",
            partial=False,
            queue_ahead=0.0,
        )
        if not success:
            break
        filled_records.append(len(portfolio.trades) - 1)
        filled += fill
        remaining -= fill
        if remaining <= 0:
            break

    if filled <= 0:
        portfolio.rejected_orders += 1
    elif filled < requested:
        for index in filled_records:
            if 0 <= index < len(portfolio.trades):
                portfolio.trades[index]["is_partial"] = True
        portfolio.rejected_orders += 1
    return filled


def _process_resting_orders(
    portfolio: ReplayPortfolio,
    ticker: str,
    row: dict[str, Any],
    interval_trades: list[dict[str, Any]],
    step: int,
) -> None:
    state = portfolio.ensure_ticker(ticker)
    if not state.pending_orders:
        return

    for trade in interval_trades:
        if trade["ticker"] != ticker:
            continue
        taker_side = str(trade.get("side", "")).strip().upper()
        if taker_side not in {"YES", "NO"}:
            continue
        passive_side = "NO" if taker_side == "YES" else "YES"
        passive_price = 100.0 - float(trade["price"])
        queue_key = (ticker, passive_side, passive_price)
        if queue_key not in portfolio.level_queue_ahead:
            continue

        remaining_volume = max(0.0, float(trade["qty"]))
        env_ahead = portfolio.level_queue_ahead[queue_key]
        consumed = min(env_ahead, remaining_volume)
        env_ahead -= consumed
        remaining_volume -= consumed
        portfolio.level_queue_ahead[queue_key] = env_ahead

        if remaining_volume <= 0:
            for order in state.pending_orders:
                if (
                    order.canonical_side == passive_side
                    and abs(order.canonical_price - passive_price) < 1e-9
                ):
                    order.queue_ahead = env_ahead
            continue

        for order in sorted(state.pending_orders, key=lambda item: item.order_id):
            if order.remaining <= 0:
                continue
            if order.canonical_side != passive_side or abs(order.canonical_price - passive_price) >= 1e-9:
                continue
            fill_qty = int(min(order.remaining, remaining_volume))
            if fill_qty <= 0:
                continue
            fee = calculate_fee(order.price, fill_qty, "limit")
            success = portfolio.add_fill(
                order.ticker,
                fill_qty if order.side == "BUY" else -fill_qty,
                order.price,
                fee,
                step,
                "limit",
                order.contract_side,
                requested_qty=order.remaining,
                fill_type="limit",
                queue_ahead=order.queue_ahead,
                partial=fill_qty < order.remaining,
            )
            if not success:
                continue
            order.remaining -= fill_qty
            remaining_volume -= fill_qty
            if remaining_volume <= 0:
                break

    state.pending_orders = [order for order in state.pending_orders if order.remaining > 0]
    active_keys = {
        (order.ticker, order.canonical_side, order.canonical_price)
        for order in state.pending_orders
    }
    for queue_key in [
        key for key in portfolio.level_queue_ahead
        if key[0] == ticker and key not in active_keys
    ]:
        del portfolio.level_queue_ahead[queue_key]


def _liquidation_prices(snapshot: dict[str, dict[str, Any]]) -> dict[str, float]:
    prices: dict[str, float] = {}
    for ticker, row in snapshot.items():
        bid = _to_float(row.get("bid"), 0.0)
        ask = _to_float(row.get("ask"), 0.0)
        prices[ticker] = bid if bid > 0 else 50.0
        prices[f"{ticker}::NO"] = 100.0 - ask if ask > 0 else 50.0
    return prices


def _execute_actions(
    actions: list[dict[str, Any]],
    snapshot: dict[str, dict[str, Any]],
    portfolio: ReplayPortfolio,
    step: int,
) -> None:
    for raw_action in actions:
        if not isinstance(raw_action, dict):
            continue
        action_name = str(raw_action.get("action", "HOLD")).strip().upper()
        if action_name not in {"BUY", "SELL", "CANCEL", "MODIFY", "HOLD"}:
            continue
        if action_name == "HOLD":
            continue

        ticker = str(raw_action.get("ticker", "")).strip()
        if not ticker:
            if snapshot:
                ticker = sorted(snapshot)[0]
            else:
                continue

        if action_name in {"BUY", "SELL"}:
            side = action_name
            contract_side = str(raw_action.get("contract_side", "YES")).strip().upper()
            if contract_side not in {"YES", "NO"}:
                continue
            qty = int(raw_action.get("qty") or raw_action.get("quantity") or 0)
            if qty <= 0:
                continue
            order_type = str(raw_action.get("order_type", "MARKET")).strip().upper()
            row = snapshot.get(ticker)
            if not row:
                continue
            if order_type == "MARKET":
                _market_fill(
                    portfolio,
                    ticker,
                    side,
                    qty,
                    row,
                    step,
                    contract_side=contract_side,
                )
                continue

            best_ask = (
                100.0 - float(row.get("bid", 0.0))
                if contract_side == "NO"
                else float(row.get("ask", 0.0))
            )
            best_bid = (
                100.0 - float(row.get("ask", 0.0))
                if contract_side == "NO"
                else float(row.get("bid", 0.0))
            )
            price = float(raw_action.get("price", best_ask if side == "BUY" else best_bid))
            crosses = (
                side == "BUY" and best_ask > 0 and price >= best_ask
            ) or (
                side == "SELL" and best_bid > 0 and price <= best_bid
            )
            if crosses:
                filled = _market_fill(
                    portfolio,
                    ticker,
                    side,
                    qty,
                    row,
                    step,
                    contract_side=contract_side,
                    limit_price=price,
                )
                remaining = qty - filled
                if remaining <= 0:
                    continue
                portfolio.place_order(
                    ticker=ticker,
                    side=side,
                    contract_side=contract_side,
                    qty=remaining,
                    order_type="limit",
                    price=price,
                    step=step,
                    orderbook_row=row,
                    track_submission=False,
                )
                continue
            portfolio.place_order(
                ticker=ticker,
                side=side,
                contract_side=contract_side,
                qty=qty,
                order_type="limit",
                price=price,
                step=step,
                orderbook_row=row,
            )
            continue

        if action_name == "CANCEL":
            portfolio.cancel_order(
                ticker=ticker,
                order_id=_to_int(raw_action.get("order_id"), 0),
            )
            continue

        if action_name == "MODIFY":
            portfolio.modify_order(
                ticker=ticker,
                order_id=_to_int(raw_action.get("order_id"), 0),
                qty=_to_int(raw_action.get("qty"), 0) or None,
                price=(
                    _to_float(raw_action.get("price"), 0.0)
                    if raw_action.get("price") is not None
                    else None
                ),
            )


def _build_decision_points(start_ts: float, end_ts: float, decision_cadence_seconds: int) -> list[float]:
    points = []
    current = start_ts
    cadence = max(1, int(decision_cadence_seconds))
    while current <= end_ts:
        points.append(current)
        current += cadence
    return points


def _build_ticker_rows(orderbook: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_ticker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in orderbook:
        by_ticker[row["ticker"]].append(row)
    for rows in by_ticker.values():
        rows.sort(key=lambda item: (_timestamp_seconds(item["timestamp"]), item.get("sequence_id", 0)))
    return by_ticker


def _market_settlement_price(
    settlement_price: float | dict[str, float] | None,
    metadata: dict[str, Any],
    tickers: list[str],
) -> dict[str, float]:
    if isinstance(settlement_price, dict):
        return {str(ticker): _to_float(value, 0.0) for ticker, value in settlement_price.items()}
    if settlement_price is None:
        raw = _to_float(_first(metadata, ("settlement_price", "initial_settlement", "initialSettlement", "price"), 50.0), 50.0)
        return {ticker: _to_float(raw, 50.0) for ticker in tickers}
    fallback = _to_float(settlement_price, 50.0)
    return {ticker: float(fallback) for ticker in tickers}


def _max_drawdown(equity: list[float]) -> float:
    if not equity:
        return 0.0
    equity_cents = [int(round(float(value) * 100.0)) for value in equity]
    peak = equity_cents[0]
    max_dd = 0.0
    for value in equity_cents:
        peak = max(peak, value)
        if peak > 0:
            max_dd = max(max_dd, (peak - value) / peak)
    return max_dd * 100


def _sharpe(equity: list[float], sampling_interval_seconds: int = 60) -> float:
    # Upstream appends an unconditional final equity snapshot at the same final
    # event timestamp. Its 60-second resampling pass therefore excludes it.
    sampled_equity = equity[:-1] if len(equity) > 1 else equity
    equity_cents = [int(round(float(value) * 100.0)) for value in sampled_equity]
    returns = [(curr - prev) / prev for prev, curr in zip(equity_cents, equity_cents[1:]) if prev]
    if len(returns) < 2:
        return 0.0
    volatility = stdev(returns)
    if volatility == 0:
        return 0.0
    periods_per_year = (365.25 * 24.0 * 3600.0) / max(1, int(sampling_interval_seconds))
    return mean(returns) / volatility * math.sqrt(periods_per_year)


def _build_synthetic_replay_rows(
    episode_id: str,
    *,
    steps: int = _SYNTHETIC_EPISODE_STEPS,
    interval_seconds: int = _SYNTHETIC_EPISODE_INTERVAL_SECONDS,
    start_price: float = 50.0,
    seed: str | int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    rng = random.Random(_seed_from_value(seed or episode_id))
    orderbook: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    mid = float(start_price)

    for step in range(int(steps)):
        cycle = math.sin(step / 15.0) * 2.2
        noise = (rng.random() - 0.5) * 1.2
        drift = 0.15 * math.cos(step / 90.0)
        mid = max(1.5, min(98.5, mid + (cycle + drift + noise) * 0.09))

        spread = 1.35 + 0.65 * abs(math.cos(step / 11.0))
        bid = max(1.0, min(99.0, mid - spread / 2.0))
        ask = max(1.0, min(99.0, mid + spread / 2.0))
        bid_size = 20 + (rng.random() * 14) + max(0.0, 4.0 * math.sin(step / 7.0))
        ask_size = 20 + (rng.random() * 14) + max(0.0, 4.0 * math.cos(step / 9.0))

        orderbook.append(
            {
                "timestamp": (_SYNTHETIC_EPISODE_START + timedelta(seconds=step * max(1, int(interval_seconds)))).isoformat(),
                "sequence_id": step,
                "ticker": episode_id,
                "mid_price": round(mid, 6),
                "bid": round(bid, 6),
                "ask": round(ask, 6),
                "spread": round(max(0.0, ask - bid), 6),
                "bid_size": max(0.0, float(bid_size)),
                "ask_size": max(0.0, float(ask_size)),
                "volume": 0.0,
                "yes_bids": [{"price": round(bid, 6), "size": round(float(bid_size), 6)}],
                "yes_asks": [{"price": round(ask, 6), "size": round(float(ask_size), 6)}],
            }
        )

        if step % 2 == 0:
            trades.append(
                {
                    "timestamp": orderbook[-1]["timestamp"],
                    "sequence_id": step * 100,
                    "ticker": episode_id,
                    "price": float(rng.uniform(bid, ask)),
                    "qty": max(1.0, float(_to_int(rng.uniform(1, 8), 1))),
                    "side": "BUY" if rng.random() < 0.5 else "SELL",
                }
            )

    settlement_price = _to_float(rng.uniform(1.0, 99.0), 50.0)
    return orderbook, trades, settlement_price


def _agent_actions(agent: Any, context, snapshot: dict[str, dict[str, Any]], portfolio: ReplayPortfolio) -> list[dict[str, Any]]:
    """Get actions and degrade an LLM to deterministic HOLD on provider failure."""
    try:
        if hasattr(agent, "decide_actions"):
            raw_actions = agent.decide_actions(context)
            return raw_actions if isinstance(raw_actions, list) else []
        if hasattr(agent, "decide_trade"):
            actions = []
            for market_ticker, row in snapshot.items():
                action = agent.decide_trade(row, portfolio)
                if isinstance(action, dict):
                    action.setdefault("ticker", market_ticker)
                    actions.append(action)
            return actions
        return []
    except HistoricalReplayError as exc:
        if getattr(agent, "name", "") != "LLMAgent":
            raise
        agent.runtime_status = "degraded"
        agent.fallback_reason = str(exc)
        return []


def _run_episode_core(
    *,
    episode_id: str,
    benchmark_type: str,
    metadata: dict[str, Any],
    orderbook: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    bankroll: float,
    agent: Any,
    settlement_price: float | dict[str, float],
    source_path: str,
    provider: str = "",
    model: str = "",
    stop_loss_config: dict[str, Any] | None = None,
    decision_cadence_seconds: int = 300,
    equity_sample_seconds: int = 60,
    max_steps: int | None = None,
    ticker_window: int = 20,
    settlement_timestamp: str | None = None,
) -> dict[str, Any]:
    if not orderbook:
        raise HistoricalReplayError("no replay rows available")

    settlement_timestamp = settlement_timestamp or orderbook[-1]["timestamp"]
    settlement_prices = _market_settlement_price(
        settlement_price,
        metadata,
        sorted({row["ticker"] for row in orderbook}),
    )

    orderbook = list(orderbook)
    trades = list(trades)
    orderbook.sort(key=lambda row: (_timestamp_seconds(row["timestamp"]), _to_int(row.get("sequence_id"), 0)))
    trades.sort(key=lambda trade: (_timestamp_seconds(trade["timestamp"]), _to_int(trade.get("sequence_id"), 0)))

    row_by_ticker = _build_ticker_rows(orderbook)
    tickers = sorted(row_by_ticker)
    if not tickers:
        raise HistoricalReplayError("empty replay")

    portfolio = ReplayPortfolio(
        bankroll=float(bankroll),
        stop_loss_config=dict(stop_loss_config or {"enabled": False}),
    )
    for ticker in tickers:
        portfolio.ensure_ticker(ticker)

    cursor_by_ticker: dict[str, int] = {ticker: 0 for ticker in row_by_ticker}
    trade_cursor = 0
    snapshot: dict[str, dict[str, Any]] = {}
    tape_volume: dict[str, float] = defaultdict(float)
    settled_tickers: set[str] = set()

    start_timestamp = str(_first(metadata, ("start_ts", "startTimestamp"), orderbook[0]["timestamp"]))
    start_ts = _timestamp_seconds(start_timestamp)
    last_orderbook_ts = _timestamp_seconds(orderbook[-1]["timestamp"])
    settlement_ts = _timestamp_seconds(settlement_timestamp)
    end_ts = max(last_orderbook_ts, settlement_ts)

    # Match the released simulator's event-driven timing exactly.  Agent calls
    # are triggered by orderbook events once the elapsed cadence has passed;
    # they are not generated on an artificial wall-clock grid.  At identical
    # timestamps books are processed before trades, and settlements are last.
    timeline: list[tuple[float, int, int, str, str, dict[str, Any] | None]] = []
    for sequence, row in enumerate(orderbook):
        timeline.append(
            (
                _timestamp_seconds(row["timestamp"]),
                0,
                sequence,
                "orderbook_update",
                str(row["ticker"]),
                row,
            )
        )
    for sequence, trade in enumerate(trades):
        timeline.append(
            (
                _timestamp_seconds(trade["timestamp"]),
                1,
                sequence,
                "trade_print",
                str(trade["ticker"]),
                trade,
            )
        )
    for sequence, ticker in enumerate(tickers):
        timeline.append(
            (
                settlement_ts,
                2,
                sequence,
                "settlement",
                ticker,
                None,
            )
        )
    timeline.sort(key=lambda item: (item[0], item[1], item[2]))

    last_agent_call_ts: float | None = None
    last_equity_sample_ts = start_ts
    previous_agent_call_ts = start_ts
    point_index = 0

    from agent_context import AgentContext

    for event_ts, _priority, _sequence, event_type, ticker, payload in timeline:
        if event_type == "orderbook_update":
            assert payload is not None
            snapshot[ticker] = payload
        elif event_type == "trade_print":
            assert payload is not None
            tape_volume[ticker] += max(0.0, _to_float(payload.get("qty"), 0.0))
            _process_resting_orders(
                portfolio=portfolio,
                ticker=ticker,
                row=snapshot.get(ticker, {}),
                interval_trades=[payload],
                step=max(1, point_index),
            )
        elif event_type == "settlement":
            portfolio.settle_ticker(
                ticker,
                float(settlement_prices.get(ticker, 0.0)),
                point_index + 1,
            )
            settled_tickers.add(ticker)

        should_call = (
            event_type == "orderbook_update"
            and (max_steps is None or point_index < int(max_steps))
            and (
                last_agent_call_ts is None
                or event_ts - last_agent_call_ts >= max(1, int(decision_cadence_seconds))
            )
        )
        if should_call:
            for market_ticker, row in snapshot.items():
                portfolio.update_market_state(
                    market_ticker,
                    float(row.get("mid_price", 0.0)),
                    tape_volume.get(market_ticker, 0.0),
                )
                tape_volume[market_ticker] = 0.0

            context = AgentContext(
                episode_id=episode_id,
                timestamp=datetime.fromtimestamp(event_ts, tz=timezone.utc).isoformat(),
                market_snapshot={
                    market_ticker: {
                        **row,
                        "price_history": list(portfolio.ensure_ticker(market_ticker).price_history),
                        "volume_history": list(portfolio.ensure_ticker(market_ticker).volume_history),
                        "volume": float(portfolio.ensure_ticker(market_ticker).volume_history[-1])
                        if portfolio.ensure_ticker(market_ticker).volume_history
                        else 0.0,
                    }
                    for market_ticker, row in snapshot.items()
                },
                portfolio=portfolio,
                settlement_timestamp=settlement_timestamp,
            )

            actions = _agent_actions(agent, context, snapshot, portfolio)

            point_index += 1
            _execute_actions(actions, snapshot, portfolio, point_index)
            last_agent_call_ts = event_ts
            previous_agent_call_ts = event_ts

        if event_ts - last_equity_sample_ts >= max(1, int(equity_sample_seconds)):
            portfolio.equity_history.append(portfolio.equity_mark(_liquidation_prices(snapshot)))
            last_equity_sample_ts = event_ts

    for ticker in tickers:
        if ticker in settled_tickers:
            continue
        portfolio.settle_ticker(
            ticker,
            float(settlement_prices.get(ticker, 0.0)),
            point_index + 1,
        )
        settled_tickers.add(ticker)

    portfolio.equity_history.append(portfolio.cash)

    final_equity = portfolio.cash
    pnl = round(final_equity - portfolio.bankroll, 2)
    fill_rate = (portfolio.filled_qty / portfolio.submitted_qty * 100.0) if portfolio.submitted_qty else 100.0
    final_snapshot = {
        "benchmark_type": benchmark_type,
        "episode_id": episode_id,
        "agent": getattr(agent, "name", agent.__class__.__name__),
        "provider": str(provider or "ollama").strip(),
        "model": str(model or "").strip() or None,
        "pnl": pnl,
        "return_pct": round((pnl / float(bankroll)) * 100.0, 2),
        "sharpe": round(_sharpe(portfolio.equity_history, equity_sample_seconds), 4),
        "max_drawdown": round(_max_drawdown(portfolio.equity_history), 4),
        "max_dd": round(_max_drawdown(portfolio.equity_history), 4),
        "fees": round(portfolio.fees_paid, 4),
        "fill_rate": round(min(fill_rate, 100.0), 2),
        "trade_count": int(portfolio.filled_qty),
        "contracts_traded": int(portfolio.filled_qty),
        "orders_placed": int(portfolio.order_count),
        "submitted_qty": int(portfolio.submitted_qty),
        "rejected_orders": int(portfolio.rejected_orders),
        "stop_loss_triggered": int(portfolio.stop_loss_triggered),
        "stop_loss_markers": portfolio.stop_loss_markers,
        "final_equity": round(final_equity, 2),
        "settlement_prices": settlement_prices,
        "market_rows_used": int(len(orderbook) + len(trades)),
        "source_path": source_path,
        "metadata": metadata,
        "start_timestamp": orderbook[0]["timestamp"],
        "end_timestamp": orderbook[-1]["timestamp"],
        "decision_count": int(point_index),
        "agent_runtime_status": getattr(agent, "runtime_status", "ready"),
        "llm_model_calls": int(getattr(agent, "model_calls", 0)),
        "llm_invalid_responses": int(getattr(agent, "invalid_response_count", 0)),
        "llm_risk_rejected_actions": int(getattr(agent, "risk_rejected_actions", 0)),
        "llm_fallback_reason": getattr(agent, "fallback_reason", None),
        "equity_history": [round(value, 4) for value in portfolio.equity_history],
        "signals": portfolio.trades,
        "fill_model_assumptions": dict(FILL_MODEL_ASSUMPTIONS),
    }
    return final_snapshot


def _run_episode_core_streaming(
    *,
    episode_id: str,
    benchmark_type: str,
    metadata: dict[str, Any],
    orderbook_path,
    trades_path,
    bankroll: float,
    agent: Any,
    settlement_price: float | dict[str, float],
    source_path: str,
    provider: str = "",
    model: str = "",
    stop_loss_config: dict[str, Any] | None = None,
    decision_cadence_seconds: int = 300,
    equity_sample_seconds: int = 60,
    max_steps: int | None = None,
    settlement_timestamp: str | None = None,
) -> dict[str, Any]:
    """Run a historical replay without retaining the complete event tape.

    The released paper files are timestamp ordered.  Merging bounded Arrow
    iterators keeps only the current orderbook row, current trade, and agent
    state in memory while preserving the same orderbook-before-trade ordering
    used by ``_run_episode_core``.
    """
    order_rows = iter(iter_orderbook_rows(orderbook_path))
    trade_rows = iter(iter_trade_rows(trades_path))
    next_order = next(order_rows, None)
    next_trade = next(trade_rows, None)
    if next_order is None:
        raise HistoricalReplayError(f"{orderbook_path} contains no usable order book rows")

    first_timestamp = str(next_order["timestamp"])
    start_timestamp = str(_first(metadata, ("start_ts", "startTimestamp"), first_timestamp))
    settlement_context_timestamp = settlement_timestamp or first_timestamp
    settlement_ts = _timestamp_seconds(settlement_timestamp) if settlement_timestamp else None
    settlement_prices: dict[str, float] | None = None

    portfolio = ReplayPortfolio(
        bankroll=float(bankroll),
        stop_loss_config=dict(stop_loss_config or {"enabled": False}),
    )
    snapshot: dict[str, dict[str, Any]] = {}
    tape_volume: dict[str, float] = defaultdict(float)
    tickers: set[str] = set()
    settled_tickers: set[str] = set()
    last_agent_call_ts: float | None = None
    last_equity_sample_ts = _timestamp_seconds(start_timestamp)
    point_index = 0
    order_count = 0
    trade_count = 0
    last_timestamp = first_timestamp

    from agent_context import AgentContext

    while next_order is not None or next_trade is not None:
        order_ts = _timestamp_seconds(next_order["timestamp"]) if next_order is not None else float("inf")
        trade_ts = _timestamp_seconds(next_trade["timestamp"]) if next_trade is not None else float("inf")

        # Orderbook events win ties, matching timeline priority in the list
        # based replay.  Source sequence order is already stable in the paper
        # Parquet files.
        if order_ts <= trade_ts:
            row = next_order
            assert row is not None
            next_order = next(order_rows, None)
            event_ts = order_ts
            event_type = "orderbook_update"
            ticker = str(row["ticker"])
            payload = row
            order_count += 1
        else:
            row = next_trade
            assert row is not None
            next_trade = next(trade_rows, None)
            event_ts = trade_ts
            event_type = "trade_print"
            ticker = str(row["ticker"])
            payload = row
            trade_count += 1
        last_timestamp = str(payload["timestamp"])

        if event_type == "orderbook_update":
            snapshot[ticker] = payload
            tickers.add(ticker)
            portfolio.ensure_ticker(ticker)
        else:
            tape_volume[ticker] += max(0.0, _to_float(payload.get("qty"), 0.0))
            _process_resting_orders(
                portfolio=portfolio,
                ticker=ticker,
                row=snapshot.get(ticker, {}),
                interval_trades=[payload],
                step=max(1, point_index),
            )

        should_call = (
            event_type == "orderbook_update"
            and (max_steps is None or point_index < int(max_steps))
            and (
                last_agent_call_ts is None
                or event_ts - last_agent_call_ts >= max(1, int(decision_cadence_seconds))
            )
        )
        if should_call:
            for market_ticker, market_row in snapshot.items():
                portfolio.update_market_state(
                    market_ticker,
                    float(market_row.get("mid_price", 0.0)),
                    tape_volume.get(market_ticker, 0.0),
                )
                tape_volume[market_ticker] = 0.0

            context = AgentContext(
                episode_id=episode_id,
                timestamp=datetime.fromtimestamp(event_ts, tz=timezone.utc).isoformat(),
                market_snapshot={
                    market_ticker: {
                        **market_row,
                        "price_history": list(portfolio.ensure_ticker(market_ticker).price_history),
                        "volume_history": list(portfolio.ensure_ticker(market_ticker).volume_history),
                        "volume": float(portfolio.ensure_ticker(market_ticker).volume_history[-1])
                        if portfolio.ensure_ticker(market_ticker).volume_history
                        else 0.0,
                    }
                    for market_ticker, market_row in snapshot.items()
                },
                portfolio=portfolio,
                settlement_timestamp=settlement_context_timestamp,
            )

            actions = _agent_actions(agent, context, snapshot, portfolio)

            point_index += 1
            _execute_actions(actions, snapshot, portfolio, point_index)
            last_agent_call_ts = event_ts

        if event_ts - last_equity_sample_ts >= max(1, int(equity_sample_seconds)):
            portfolio.equity_history.append(portfolio.equity_mark(_liquidation_prices(snapshot)))
            last_equity_sample_ts = event_ts

    if not tickers:
        raise HistoricalReplayError("empty replay")
    settlement_prices = _market_settlement_price(
        settlement_price,
        metadata,
        sorted(tickers),
    )
    for ticker in sorted(tickers):
        portfolio.settle_ticker(
            ticker,
            float(settlement_prices.get(ticker, 0.0)),
            point_index + 1,
        )
        settled_tickers.add(ticker)
    portfolio.equity_history.append(portfolio.cash)

    final_equity = portfolio.cash
    pnl = round(final_equity - portfolio.bankroll, 2)
    fill_rate = (portfolio.filled_qty / portfolio.submitted_qty * 100.0) if portfolio.submitted_qty else 100.0
    return {
        "benchmark_type": benchmark_type,
        "episode_id": episode_id,
        "agent": getattr(agent, "name", agent.__class__.__name__),
        "provider": str(provider or "ollama").strip(),
        "model": str(model or "").strip() or None,
        "pnl": pnl,
        "return_pct": round((pnl / float(bankroll)) * 100.0, 2),
        "sharpe": round(_sharpe(portfolio.equity_history, equity_sample_seconds), 4),
        "max_drawdown": round(_max_drawdown(portfolio.equity_history), 4),
        "max_dd": round(_max_drawdown(portfolio.equity_history), 4),
        "fees": round(portfolio.fees_paid, 4),
        "fill_rate": round(min(fill_rate, 100.0), 2),
        "trade_count": int(portfolio.filled_qty),
        "contracts_traded": int(portfolio.filled_qty),
        "orders_placed": int(portfolio.order_count),
        "submitted_qty": int(portfolio.submitted_qty),
        "rejected_orders": int(portfolio.rejected_orders),
        "stop_loss_triggered": int(portfolio.stop_loss_triggered),
        "stop_loss_markers": portfolio.stop_loss_markers,
        "final_equity": round(final_equity, 2),
        "settlement_prices": settlement_prices,
        "market_rows_used": int(order_count + trade_count),
        "source_path": source_path,
        "metadata": metadata,
        "start_timestamp": first_timestamp,
        "end_timestamp": last_timestamp,
        "decision_count": int(point_index),
        "agent_runtime_status": getattr(agent, "runtime_status", "ready"),
        "llm_model_calls": int(getattr(agent, "model_calls", 0)),
        "llm_invalid_responses": int(getattr(agent, "invalid_response_count", 0)),
        "llm_risk_rejected_actions": int(getattr(agent, "risk_rejected_actions", 0)),
        "llm_fallback_reason": getattr(agent, "fallback_reason", None),
        "equity_history": [round(value, 4) for value in portfolio.equity_history],
        "signals": portfolio.trades,
        "fill_model_assumptions": dict(FILL_MODEL_ASSUMPTIONS),
    }


def run_episode_agent_streaming(
    *,
    episode_id: str,
    episode_path,
    agent: Any,
    bankroll: float,
    provider: str = "",
    model: str = "",
    max_steps: int | None = None,
    stop_loss_config: dict[str, Any] | None = None,
    decision_cadence_seconds: int = 300,
    equity_sample_seconds: int = 60,
) -> dict[str, Any]:
    metadata = load_metadata(episode_path / "metadata.json")
    settlement_path = episode_path / "settlement.json"
    settlement_price = load_settlement(settlement_path)
    settlement_timestamp = load_settlement_timestamp(settlement_path)
    return _run_episode_core_streaming(
        episode_id=episode_id,
        benchmark_type="historical",
        metadata=metadata,
        orderbook_path=episode_path / "orderbook.parquet",
        trades_path=episode_path / "trades.parquet",
        bankroll=bankroll,
        agent=agent,
        settlement_price=settlement_price,
        source_path=str(episode_path),
        provider=provider,
        model=model,
        stop_loss_config=stop_loss_config,
        decision_cadence_seconds=decision_cadence_seconds,
        equity_sample_seconds=equity_sample_seconds,
        max_steps=max_steps,
        settlement_timestamp=settlement_timestamp,
    )


def _build_isolated_agent(agent_name: str):
    if agent_name == "BollingerBands":
        from agents import BollingerBandsAgent

        return BollingerBandsAgent()
    if agent_name == "RandomAgent":
        from agents import RandomAgent

        return RandomAgent(seed=42)
    if agent_name == "LLMAgent":
        from agents import LLMAgent
        from llm_provider_manager import get_provider_manager

        return LLMAgent(runner=get_provider_manager().get_runner())
    raise HistoricalReplayError(f"Unknown agent: {agent_name}")


def _isolated_historical_worker(
    connection,
    episode_id: str,
    episode_path: str,
    agent_names: list[str],
    bankroll: float,
    stop_loss_config: dict[str, Any] | None,
) -> None:
    try:
        path = __import__("pathlib").Path(episode_path)
        replay_data = load_episode_replay_data(path)
        rows = {}
        for agent_name in agent_names:
            rows[agent_name] = run_episode_agent(
                episode_id=episode_id,
                episode_path=path,
                agent=_build_isolated_agent(agent_name),
                bankroll=bankroll,
                stop_loss_config=stop_loss_config,
                replay_data=replay_data,
            )
        connection.send({"ok": True, "rows": rows})
    except BaseException as exc:
        connection.send({"ok": False, "error": str(exc), "type": exc.__class__.__name__})
    finally:
        connection.close()


def run_historical_agents_isolated(
    *,
    episode_id: str,
    episode_path,
    agent_names: list[str],
    bankroll: float,
    stop_loss_config: dict[str, Any] | None = None,
    timeout_seconds: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Run one historical request outside the long-lived web process.

    PyArrow can segfault after repeatedly opening the largest paper Parquet
    file in a long-lived interpreter.  A short-lived worker contains that
    native state and also bounds the web process's peak memory.  The replay is
    loaded once in the worker and shared across all selected agents.
    """
    import multiprocessing as mp
    import os

    if not agent_names:
        return {}
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_isolated_historical_worker,
        args=(child, episode_id, str(episode_path), list(agent_names), float(bankroll), stop_loss_config),
    )
    process.start()
    child.close()
    timeout = max(60, int(timeout_seconds or os.environ.get("PREDICTIONMARKET_REPLAY_TIMEOUT_SECONDS", "900")))
    try:
        deadline = time.monotonic() + timeout
        while not parent.poll(0.5):
            if not process.is_alive():
                process.join(1)
                raise HistoricalReplayError(
                    f"historical replay worker exited with code {process.exitcode}"
                )
            if time.monotonic() >= deadline:
                process.terminate()
                process.join(10)
                raise HistoricalReplayError(
                    f"historical replay exceeded the {timeout}-second execution timeout"
                )
        result = parent.recv()
    finally:
        parent.close()
    process.join(10)
    if process.exitcode not in (0, None) and not isinstance(result, dict):
        raise HistoricalReplayError(f"historical replay worker exited with code {process.exitcode}")
    if not result.get("ok"):
        raise HistoricalReplayError(
            f"historical replay worker failed: {result.get('type', 'Error')}: {result.get('error', 'unknown error')}"
        )
    return result.get("rows", {})


def run_episode_agent(
    *,
    episode_id: str,
    episode_path,
    agent: Any,
    bankroll: float,
    provider: str = "",
    model: str = "",
    max_steps: int | None = None,
    stop_loss_config: dict[str, Any] | None = None,
    decision_cadence_seconds: int = 300,
    equity_sample_seconds: int = 60,
    replay_data: tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], Any, str | None] | None = None,
) -> dict[str, Any]:
    if replay_data is None:
        metadata = load_metadata(episode_path / "metadata.json")
        orderbook = load_orderbook(episode_path / "orderbook.parquet")
        trades = load_trades(episode_path / "trades.parquet")
        settlement_price = load_settlement(episode_path / "settlement.json")
        settlement_timestamp = load_settlement_timestamp(episode_path / "settlement.json")
    else:
        metadata, orderbook, trades, settlement_price, settlement_timestamp = replay_data

    return _run_episode_core(
        episode_id=episode_id,
        benchmark_type="historical",
        metadata=metadata,
        orderbook=orderbook,
        trades=trades,
        bankroll=bankroll,
        agent=agent,
        settlement_price=settlement_price,
        source_path=str(episode_path),
        stop_loss_config=stop_loss_config,
        decision_cadence_seconds=decision_cadence_seconds,
        equity_sample_seconds=equity_sample_seconds,
        max_steps=max_steps,
        provider=provider,
        model=model,
        settlement_timestamp=settlement_timestamp,
    )


def run_episode_agent_synthetic(
    *,
    episode_id: str,
    agent: Any,
    bankroll: float,
    provider: str = "",
    model: str = "",
    max_steps: int | None = None,
    stop_loss_config: dict[str, Any] | None = None,
    decision_cadence_seconds: int = 300,
    equity_sample_seconds: int = 60,
    synthetic_steps: int = _SYNTHETIC_EPISODE_STEPS,
    synthetic_interval_seconds: int = _SYNTHETIC_EPISODE_INTERVAL_SECONDS,
    settlement_price: float | None = None,
    seed: str | int | None = None,
) -> dict[str, Any]:
    orderbook, trades, generated_settlement = _build_synthetic_replay_rows(
        episode_id,
        steps=synthetic_steps,
        interval_seconds=synthetic_interval_seconds,
        seed=seed or episode_id,
    )
    metadata = {
        "episode_id": episode_id,
        "synthetic": True,
        "seed": str(seed or episode_id),
        "start_ts": orderbook[0]["timestamp"],
        "end_ts": orderbook[-1]["timestamp"],
    }
    return _run_episode_core(
        episode_id=episode_id,
        benchmark_type="synthetic",
        metadata=metadata,
        orderbook=orderbook,
        trades=trades,
        bankroll=bankroll,
        agent=agent,
        settlement_price=settlement_price if settlement_price is not None else generated_settlement,
        source_path="",
        stop_loss_config=stop_loss_config,
        provider=provider,
        model=model,
        decision_cadence_seconds=decision_cadence_seconds,
        equity_sample_seconds=equity_sample_seconds,
        max_steps=max_steps,
    )


def _failed_episode_row(
    *,
    episode_id: str,
    benchmark_type: str,
    agent_name: str,
    bankroll: float,
    provider: str,
    model: str,
    reason: str,
    source_path: str = "",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = metadata or {}
    start_timestamp = str(metadata.get("start_ts", "")).strip()
    end_timestamp = str(metadata.get("end_ts", "")).strip()
    settlement_prices = {}
    if not start_timestamp and metadata.get("settlement"):
        settlement_prices = dict(metadata["settlement"]) if isinstance(metadata["settlement"], dict) else {}

    return {
        "benchmark_type": benchmark_type,
        "episode_id": episode_id,
        "agent": agent_name,
        "provider": str(provider).strip(),
        "model": str(model).strip(),
        "pnl": 0.0,
        "return_pct": 0.0,
        "sharpe": 0.0,
        "max_drawdown": 0.0,
        "max_dd": 0.0,
        "fees": 0.0,
        "fill_rate": 0.0,
        "trade_count": 0,
        "contracts_traded": 0,
        "orders_placed": 0,
        "submitted_qty": 0,
        "rejected_orders": 0,
        "stop_loss_triggered": 0,
        "stop_loss_markers": [],
        "final_equity": float(bankroll),
        "settlement_prices": settlement_prices,
        "market_rows_used": 0,
        "source_path": source_path,
        "metadata": metadata,
        "start_timestamp": start_timestamp,
        "end_timestamp": end_timestamp,
        "decision_count": 0,
        "agent_runtime_status": "failed",
        "llm_model_calls": 0,
        "llm_invalid_responses": 0,
        "llm_risk_rejected_actions": 0,
        "llm_fallback_reason": str(reason),
        "equity_history": [float(bankroll)],
        "signals": [],
        "fill_model_assumptions": dict(FILL_MODEL_ASSUMPTIONS),
    }


def run_benchmark_dataset(
    *,
    episodes: list[str],
    episodes_dir,
    agents: dict[str, Any],
    bankroll: float,
    provider: str = "",
    model: str = "",
    decision_cadence_seconds: int = 300,
    equity_sample_seconds: int = 60,
    max_steps: int | None = None,
    synthetic_steps: int = _SYNTHETIC_EPISODE_STEPS,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for episode_id in episodes:
        episode_path = episodes_dir / episode_id
        synthetic = False
        if not episode_path.exists():
            synthetic = True
        else:
            missing = missing_paper_files(episodes_dir, [episode_id])
            if episode_id in missing:
                synthetic = True
            else:
                try:
                    require_paper_files(episodes_dir, [episode_id])
                except HistoricalReplayError:
                    synthetic = True
                else:
                    try:
                        _ = load_metadata(episode_path / "metadata.json")
                        _ = load_orderbook(episode_path / "orderbook.parquet")
                        _ = load_trades(episode_path / "trades.parquet")
                        _ = load_settlement(episode_path / "settlement.json")
                    except Exception:
                        synthetic = True

        for agent_name, agent in agents.items():
            try:
                if synthetic:
                    row = run_episode_agent_synthetic(
                        episode_id=episode_id,
                        agent=agent,
                        bankroll=bankroll,
                        provider=provider,
                        model=model,
                        decision_cadence_seconds=decision_cadence_seconds,
                        equity_sample_seconds=equity_sample_seconds,
                        synthetic_steps=synthetic_steps,
                        max_steps=max_steps,
                    )
                else:
                    row = run_episode_agent(
                        episode_id=episode_id,
                        episode_path=episode_path,
                        agent=agent,
                        bankroll=bankroll,
                        provider=provider,
                        model=model,
                        decision_cadence_seconds=decision_cadence_seconds,
                        equity_sample_seconds=equity_sample_seconds,
                        max_steps=max_steps,
                    )
            except HistoricalReplayError as exc:
                fallback_metadata: dict[str, Any] = {}
                if synthetic:
                    fallback_metadata = {
                        "episode_id": episode_id,
                        "synthetic": True,
                        "seed": str(episode_id),
                    }
                else:
                    try:
                        fallback_metadata["settlement"] = load_settlement(episode_path / "settlement.json")
                        fallback_metadata["episode_id"] = episode_id
                    except Exception:
                        fallback_metadata = {"episode_id": episode_id}
                row = _failed_episode_row(
                    episode_id=episode_id,
                    benchmark_type="synthetic" if synthetic else "historical",
                    agent_name=agent_name,
                    bankroll=bankroll,
                    provider=provider,
                    model=model,
                    reason=str(exc),
                    source_path=str(episode_path) if not synthetic else "",
                    metadata=fallback_metadata,
                )

            row["benchmark_type"] = "synthetic" if synthetic else "historical"
            row["provider"] = row.get("provider") or provider or row.get("provider") or ""
            row["model"] = row.get("model") or model or row.get("model") or ""
            row["agent_name"] = agent_name
            rows.append(row)

    return {
        "rows": rows,
        "benchmark_type": sorted({row["benchmark_type"] for row in rows}),
        "episodes": episodes,
    }


def split_episodes(episodes: list[str], *, training: float = 0.6, validation: float = 0.2, test: float = 0.2) -> dict[str, list[str]]:
    if not 0 <= training <= 1 or not 0 <= validation <= 1 or not 0 <= test <= 1:
        raise ValueError("split ratios must be between 0 and 1")
    if round(training + validation + test, 6) != 1.0:
        raise ValueError("training + validation + test must equal 1.0")

    total = len(episodes)
    train_end = int(total * training)
    val_end = train_end + int(total * validation)
    return {
        "training": episodes[:train_end],
        "validation": episodes[train_end:val_end],
        "test": episodes[val_end:],
    }
