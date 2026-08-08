from __future__ import annotations

from dataclasses import asdict
from typing import Any

from historical_replay import ReplayPortfolio, _timestamp_seconds
from response_validator import ToolValidationError, validate_tool_call


TOOL_NAMES = (
    "get_markets",
    "get_positions",
    "get_open_orders",
    "get_recent_fills",
    "place_order",
    "cancel_order",
    "modify_order",
    "done",
)


class AgentContext:
    """Pass a full multi-ticker snapshot into any decision policy."""

    def __init__(
        self,
        *,
        episode_id: str,
        timestamp: str,
        market_snapshot: dict[str, dict[str, Any]],
        portfolio: ReplayPortfolio,
        settlement_timestamp: str | None = None,
    ):
        self.episode_id = str(episode_id)
        self.timestamp = str(timestamp)
        self.market_snapshot = dict(market_snapshot)
        self.portfolio = portfolio
        self.settlement_timestamp = settlement_timestamp
        self.actions: list[dict[str, Any]] = []
        self.done_called = False

    @property
    def cash(self) -> float:
        return float(self.portfolio.cash)

    @property
    def equity(self) -> float:
        return float(self.portfolio.equity_mark(self.current_liquidation_prices()))

    @property
    def realized_pnl(self) -> float:
        return float(self.portfolio.realized_pnl())

    @property
    def unrealized_pnl(self) -> float:
        return float(self.portfolio.unrealized_pnl(self.current_prices()))

    @property
    def time_to_settlement_seconds(self) -> float:
        if not self.settlement_timestamp:
            return 0.0
        return max(0.0, _timestamp_seconds(self.settlement_timestamp) - _timestamp_seconds(self.timestamp))

    def current_prices(self) -> dict[str, float]:
        prices: dict[str, float] = {}
        for ticker, market in self.market_snapshot.items():
            try:
                prices[str(ticker)] = float(market["mid_price"])
            except Exception:
                continue
        return prices

    def current_liquidation_prices(self) -> dict[str, float]:
        prices: dict[str, float] = {}
        for ticker, market in self.market_snapshot.items():
            try:
                bid = float(market.get("bid") or 0.0)
                ask = float(market.get("ask") or 0.0)
                prices[str(ticker)] = bid if bid > 0 else 50.0
                prices[f"{ticker}::NO"] = 100.0 - ask if ask > 0 else 50.0
            except Exception:
                continue
        return prices

    def current_position(self, ticker: str, contract_side: str = "YES") -> int:
        return self.portfolio.current_position(ticker, contract_side)

    def position_value(self, ticker: str, contract_side: str = "YES") -> float:
        return self.portfolio.position_value(ticker, contract_side=contract_side)

    def _recent_market_rows(self, limit: int = 5) -> list[dict[str, Any]]:
        return self.portfolio.recent_fills(limit=limit)

    def get_markets(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "timestamp": self.timestamp,
            "tickers": list(self.market_snapshot.keys()),
            "markets": [
                {
                    "ticker": str(ticker),
                    **row,
                    "open_orders": len(self.portfolio.pending_orders_for_ticker(str(ticker))),
                    "position": self.current_position(str(ticker)),
                    "yes_position": self.current_position(str(ticker), "YES"),
                    "no_position": self.current_position(str(ticker), "NO"),
                    "no_bid": 100.0 - float(row.get("ask", 100.0)),
                    "no_ask": 100.0 - float(row.get("bid", 100.0)),
                }
                for ticker, row in self.market_snapshot.items()
            ],
        }

    def get_positions(self) -> dict[str, Any]:
        return {
            "cash": self.cash,
            "equity": self.equity,
            "positions": self.portfolio.positions_dict(),
            "cashAllocation": self.portfolio.cash_allocation_dict(),
        }

    def get_open_orders(self) -> dict[str, Any]:
        rows = []
        for order in self.portfolio.all_pending_orders():
            rows.append(asdict(order))
        return {"open_orders": rows}

    def get_recent_fills(self, limit: int = 5) -> list[dict[str, Any]]:
        return self._recent_market_rows(limit=limit)

    def _validate_order_feasibility(
        self,
        ticker: str,
        action: str,
        qty: int,
        price: float | None,
        order_type: str,
        contract_side: str = "YES",
    ) -> None:
        if qty <= 0:
            return
        if action == "SELL":
            if self.current_position(ticker, contract_side) < qty:
                raise ToolValidationError("insufficient position to sell")
        else:
            test_price = float(price or self.market_snapshot[ticker]["ask"])
            if self.portfolio.cash < self.portfolio.order_cash_required(ticker, qty, test_price, action, order_type):
                raise ToolValidationError("insufficient cash")

    def get_orderbook(self, depth: int = 10) -> dict[str, Any]:
        depth = max(1, int(depth))
        book = {}
        for ticker, row in self.market_snapshot.items():
            book[ticker] = {
                "ticker": ticker,
                "best_bid": row["bid"],
                "best_ask": row["ask"],
                "bid_size": row.get("bid_size", 0.0),
                "ask_size": row.get("ask_size", 0.0),
                "spread": row.get("spread", 0.0),
                "depth": max(1, depth),
            }
        return book

    def _normalize_ticker(self, action: dict[str, Any]) -> str:
        ticker = str(action.get("ticker", "")).strip()
        if not ticker:
            raise ToolValidationError("action requires ticker")
        if ticker not in self.market_snapshot:
            # allow decisions for all known tickers at this point; stale markets excluded.
            if not self.market_snapshot:
                raise ToolValidationError(f"unknown ticker '{ticker}'")
            if ticker not in self.market_snapshot:
                raise ToolValidationError(f"unknown ticker '{ticker}'")
        return ticker

    def place_order(
        self,
        *,
        side: str,
        ticker: str,
        qty: int,
        order_type: str = "market",
        price: float | None = None,
        contract_side: str = "YES",
    ) -> dict[str, Any]:
        validated = validate_tool_call(
            "place_order",
            {
                "action": side,
                "ticker": ticker,
                "qty": qty,
                "order_type": order_type,
                "price": price,
                "contract_side": contract_side,
            },
            valid_tools=set(TOOL_NAMES),
        )
        args = validated.arguments
        ticker = self._normalize_ticker(args)
        side = args["side"]
        contract_side = args["contract_side"]
        order_type = args["order_type"]
        qty = int(args["qty"])
        price = float(args["price"]) if args.get("price") is not None else None
        action = {
            "action": side,
            "ticker": ticker,
            "qty": qty,
            "quantity": qty,
            "order_type": order_type.upper(),
            "contract_side": contract_side,
        }
        if price is not None:
            action["price"] = price
        self.actions.append(action)
        return {"accepted": True, "order": action}

    def cancel_order(self, *, ticker: str, order_id: int) -> dict[str, Any]:
        validated = validate_tool_call("cancel_order", {"ticker": ticker, "order_id": order_id}, valid_tools=set(TOOL_NAMES))
        args = validated.arguments
        ticker = self._normalize_ticker(args)
        if not any(order.order_id == args["order_id"] for order in self.portfolio.pending_orders_for_ticker(ticker)):
            raise ToolValidationError(f"unknown open order {args['order_id']} for ticker '{ticker}'")
        action = {"action": "CANCEL", "ticker": ticker, "order_id": args["order_id"]}
        self.actions.append(action)
        return {"cancelled": True, "ticker": ticker, "order_id": args["order_id"]}

    def modify_order(self, *, ticker: str, order_id: int, qty: int | None = None, price: float | None = None) -> dict[str, Any]:
        validated = validate_tool_call(
            "modify_order",
            {"ticker": ticker, "order_id": order_id, "qty": qty, "price": price},
            valid_tools=set(TOOL_NAMES),
        )
        args = validated.arguments
        ticker = self._normalize_ticker(args)
        if not any(order.order_id == args["order_id"] for order in self.portfolio.pending_orders_for_ticker(ticker)):
            raise ToolValidationError(f"unknown open order {args['order_id']} for ticker '{ticker}'")
        action = {"action": "MODIFY", **args, "ticker": ticker}
        self.actions.append(action)
        return {"modified": True, **args, "ticker": ticker}

    def done(self) -> dict[str, Any]:
        self.done_called = True
        return {"done": True, "orders_requested": len(self.actions)}

    def execute_action(self, action: dict[str, Any]) -> dict[str, Any]:
        name = action.get("action", "HOLD")
        arguments = dict(action)
        if name == "place_order":
            arguments["action"] = arguments.get("side", "")
        validated = validate_tool_call(name, arguments, valid_tools=set(TOOL_NAMES))
        args = validated.arguments
        name = validated.name
        if name == "get_markets":
            return self.get_markets()
        if name == "get_positions":
            return self.get_positions()
        if name == "get_open_orders":
            return self.get_open_orders()
        if name == "get_recent_fills":
            return self.get_recent_fills()
        if name == "place_order":
            return self.place_order(**args)
        if name == "cancel_order":
            return self.cancel_order(**args)
        if name == "modify_order":
            return self.modify_order(**args)
        if name == "done":
            return self.done()
        raise ToolValidationError(f"unsupported action: {name}")

    def execute_tool(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        action = dict(arguments or {})
        action["action"] = name
        return self.execute_action(action)
