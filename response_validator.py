from __future__ import annotations

from dataclasses import dataclass


class ToolValidationError(ValueError):
    pass


@dataclass(frozen=True)
class ValidatedToolCall:
    name: str
    arguments: dict
    call_id: str | None = None


def validate_tool_call(name: str, arguments: dict | None, *, valid_tools: set[str]) -> ValidatedToolCall:
    if name not in valid_tools:
        raise ToolValidationError(f"unknown tool: {name}")

    args = dict(arguments or {})

    if name == "place_order":
        action = str(args.get("action", "")).strip().upper()
        if action not in {"BUY", "SELL"}:
            raise ToolValidationError("place_order requires action BUY or SELL")
        ticker = str(args.get("ticker", "")).strip()
        if not ticker:
            raise ToolValidationError("place_order requires a ticker")
        qty = int(args.get("qty", 0))
        if qty <= 0:
            raise ToolValidationError("place_order qty must be positive")
        order_type = str(args.get("order_type", "MARKET")).strip().upper()
        contract_side = str(args.get("contract_side", "YES")).strip().upper()
        if contract_side not in {"YES", "NO"}:
            raise ToolValidationError("place_order contract_side must be YES or NO")
        if order_type not in {"MARKET", "LIMIT"}:
            raise ToolValidationError("place_order order_type must be MARKET or LIMIT")
        price = args.get("price")
        if order_type == "LIMIT":
            price = float(price) if price is not None else 0.0
            if not (0.0 < price <= 100.0):
                raise ToolValidationError("limit price must be between 0 and 100")
            return ValidatedToolCall(name, {"ticker": ticker, "side": action, "contract_side": contract_side, "qty": qty, "order_type": "limit", "price": float(price)})
        return ValidatedToolCall(name, {"ticker": ticker, "side": action, "contract_side": contract_side, "qty": qty, "order_type": "market"})

    if name == "cancel_order":
        ticker = str(args.get("ticker", "")).strip()
        if not ticker:
            raise ToolValidationError("cancel_order requires ticker")
        order_id = int(args.get("order_id", 0))
        if order_id <= 0:
            raise ToolValidationError("cancel_order requires positive order_id")
        return ValidatedToolCall(name, {"ticker": ticker, "order_id": order_id})

    if name == "modify_order":
        ticker = str(args.get("ticker", "")).strip()
        if not ticker:
            raise ToolValidationError("modify_order requires ticker")
        order_id = int(args.get("order_id", 0))
        if order_id <= 0:
            raise ToolValidationError("modify_order requires positive order_id")
        qty = args.get("qty")
        price = args.get("price")
        if qty is None and price is None:
            raise ToolValidationError("modify_order requires quantity and/or price")
        payload: dict = {"ticker": ticker, "order_id": order_id}
        if qty is not None:
            qty_val = int(qty)
            if qty_val <= 0:
                raise ToolValidationError("modify_order qty must be positive")
            payload["qty"] = qty_val
        if price is not None:
            price_val = float(price)
            if not (0.0 < price_val <= 100.0):
                raise ToolValidationError("modify_order price must be between 0 and 100")
            payload["price"] = price_val
        return ValidatedToolCall(name, payload)

    if name in {"get_markets", "get_positions", "get_open_orders", "get_recent_fills", "done"}:
        return ValidatedToolCall(name, {})

    raise ToolValidationError(f"unsupported tool: {name}")
