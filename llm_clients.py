from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


class LLMClientError(RuntimeError):
    """Raised for transport-level or model-level failures."""


TRADING_DECISION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "reasoning": {"type": "string", "maxLength": 512},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "actions": {
            "type": "array",
            "minItems": 1,
            "maxItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["BUY", "SELL", "HOLD", "CANCEL", "MODIFY"],
                    },
                    "ticker": {"type": ["string", "null"]},
                    "contract_side": {"type": "string", "enum": ["YES", "NO"]},
                    "quantity": {"type": "integer", "minimum": 0},
                    "order_type": {"type": "string", "enum": ["MARKET", "LIMIT"]},
                    "price": {
                        "anyOf": [
                            {"type": "number", "exclusiveMinimum": 0.0, "maximum": 100.0},
                            {"type": "null"},
                        ]
                    },
                    "order_id": {
                        "anyOf": [
                            {"type": "integer", "minimum": 1},
                            {"type": "null"},
                        ]
                    },
                    "estimated_probability": {
                        "anyOf": [
                            {"type": "number", "minimum": 0.0, "maximum": 100.0},
                            {"type": "null"},
                        ]
                    },
                    "expected_edge_cents": {
                        "anyOf": [{"type": "number"}, {"type": "null"}]
                    },
                    "confidence": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                },
                "required": [
                    "action",
                    "ticker",
                    "contract_side",
                    "quantity",
                    "order_type",
                    "price",
                    "order_id",
                    "estimated_probability",
                    "expected_edge_cents",
                    "confidence",
                ],
            },
        },
    },
    "required": ["reasoning", "confidence", "actions"],
}


def build_trading_decision_json_schema(
    *,
    tickers: list[str],
    open_order_ids: list[int],
) -> dict[str, Any]:
    """Build an action-valid grammar for the current market snapshot."""
    valid_tickers = sorted({str(ticker) for ticker in tickers if str(ticker).strip()})
    if not valid_tickers:
        return TRADING_DECISION_JSON_SCHEMA

    confidence_schema = {
        "type": "number",
        "enum": [round(index / 100.0, 2) for index in range(101)],
    }
    price_schema = {"type": "integer", "enum": list(range(1, 101))}
    nullable_price = {"anyOf": [price_schema, {"type": "null"}]}
    nullable_probability = {
        "anyOf": [
            {"type": "number", "minimum": 0.0, "maximum": 100.0},
            {"type": "null"},
        ]
    }
    nullable_edge = {"anyOf": [{"type": "number"}, {"type": "null"}]}
    nullable_order_id = {
        "anyOf": [
            {"type": "integer", "minimum": 1},
            {"type": "null"},
        ]
    }
    required = [
        "action",
        "ticker",
        "contract_side",
        "quantity",
        "order_type",
        "price",
        "order_id",
        "estimated_probability",
        "expected_edge_cents",
        "confidence",
    ]

    def action_object(
        action: str,
        *,
        order_type: str,
        quantity: dict[str, Any],
        price: dict[str, Any],
        order_id: dict[str, Any] = nullable_order_id,
        ticker: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "action": {"const": action},
                "ticker": ticker or {"type": "string", "enum": valid_tickers},
                "contract_side": {"type": "string", "enum": ["YES", "NO"]},
                "quantity": quantity,
                "order_type": {"const": order_type},
                "price": price,
                "order_id": order_id,
                "estimated_probability": nullable_probability,
                "expected_edge_cents": nullable_edge,
                "confidence": confidence_schema,
            },
            "required": required,
        }

    action_variants: list[dict[str, Any]] = [
        action_object(
            "HOLD",
            order_type="MARKET",
            quantity={"const": 0},
            price={"type": "null"},
            order_id={"type": "null"},
            ticker={
                "anyOf": [
                    {"type": "string", "enum": valid_tickers},
                    {"type": "null"},
                ]
            },
        )
    ]
    for action in ("BUY", "SELL"):
        action_variants.extend(
            [
                action_object(
                    action,
                    order_type="MARKET",
                    quantity={"type": "integer", "enum": [1, 2, 3, 4, 5]},
                    price=nullable_price,
                    order_id={"type": "null"},
                ),
                action_object(
                    action,
                    order_type="LIMIT",
                    quantity={"type": "integer", "enum": [1, 2, 3, 4, 5]},
                    price=price_schema,
                    order_id={"type": "null"},
                ),
            ]
        )

    valid_order_ids = sorted({int(order_id) for order_id in open_order_ids if int(order_id) > 0})
    if valid_order_ids:
        order_id_schema = {"type": "integer", "enum": valid_order_ids}
        action_variants.append(
            action_object(
                "CANCEL",
                order_type="MARKET",
                quantity={"const": 0},
                price={"type": "null"},
                order_id=order_id_schema,
            )
        )
        action_variants.extend(
            [
                action_object(
                    "MODIFY",
                    order_type="LIMIT",
                    quantity={"type": "integer", "enum": [1, 2, 3, 4, 5]},
                    price=nullable_price,
                    order_id=order_id_schema,
                ),
                action_object(
                    "MODIFY",
                    order_type="LIMIT",
                    quantity={"const": 0},
                    price=price_schema,
                    order_id=order_id_schema,
                ),
            ]
        )

    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "reasoning": {"type": "string", "maxLength": 512},
            "confidence": confidence_schema,
            "actions": {
                "type": "array",
                "minItems": 1,
                "maxItems": 1,
                "items": {"oneOf": action_variants},
            },
        },
        "required": ["reasoning", "confidence", "actions"],
    }


def _to_full_url(base: str, path: str | None = None) -> str:
    normalized_base = (base or "").strip().rstrip("/")
    if not normalized_base:
        return ""
    if not path:
        return normalized_base
    normalized_path = (path or "").strip()
    if not normalized_path.startswith("/"):
        normalized_path = f"/{normalized_path}"
    return f"{normalized_base}{normalized_path}"


def _http_request(
    method: str,
    url: str,
    payload: dict[str, Any] | None,
    timeout_seconds: float,
) -> tuple[Any, int, float]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    body: bytes | None = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url=url, data=body, headers=headers, method=method)
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8")
            latency_ms = (time.perf_counter() - start) * 1000.0
            if not raw:
                return None, getattr(response, "status", 0), latency_ms
            return json.loads(raw), getattr(response, "status", 0), latency_ms
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="ignore") if exc is not None else ""
        raise LLMClientError(f"HTTP {getattr(exc, 'code', '?')} from {url}: {raw}") from exc
    except (socket.timeout, TimeoutError, urllib.error.URLError, OSError) as exc:
        raise LLMClientError(f"unable to reach {url}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise LLMClientError(f"invalid JSON from {url}: {exc}") from exc


def _status_payload(
    *,
    provider: str,
    backend: str,
    model: str,
    endpoint: str,
    connected: bool,
    model_installed: bool,
    ready: bool,
    latency_ms: float | None,
    model_list: list[str],
    message: str,
    context_length: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "provider": provider,
        "backend": backend,
        "model": model,
        "endpoint": endpoint,
        "connected": bool(connected),
        "modelInstalled": bool(model_installed),
        "ready": bool(ready),
        "latencyMs": latency_ms,
        "modelList": model_list,
        "message": message,
    }
    if context_length is not None:
        payload["contextLength"] = context_length
    return payload


def _extract_models(payload: Any) -> list[str]:
    models = []
    if not isinstance(payload, dict):
        return models
    for item in payload.get("models", []):
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            models.append(item["name"])
        elif isinstance(item, str):
            models.append(item)
    return models


def _model_installed(model: str, model_list: list[str]) -> bool:
    if not model:
        return False
    if model in model_list:
        return True
    return any(item.split("@", 1)[0] == model for item in model_list)


def _query_context_length(endpoint: str, model: str, timeout_seconds: int) -> int | None:
    try:
        payload, *_ = _http_request("POST", _to_full_url(endpoint, "/api/show"), {"name": model}, timeout_seconds)
    except LLMClientError:
        return None
    if not isinstance(payload, dict):
        return None
    for section in (payload.get("model_info", {}), payload.get("details", {})):
        if isinstance(section, dict):
            value = section.get("context_length")
            if isinstance(value, int) and value > 0:
                return value
            for candidate_name, candidate_value in section.items():
                if str(candidate_name).endswith(".context_length") and isinstance(candidate_value, int) and candidate_value > 0:
                    return candidate_value
    return None


@dataclass(frozen=True)
class BaseLLMClient:
    provider: str
    model: str
    endpoint: str
    api_path: str = "/api/chat"
    timeout_seconds: int = 120
    temperature: float = 0.0
    seed: int = 12345
    deterministic: bool = True
    context_length: int = 2048
    max_output_tokens: int = 128

    def status(self) -> dict[str, Any]:
        raise NotImplementedError

    def generate(self, prompt: str, *, response_format: dict[str, Any] | None = None) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class OllamaClient(BaseLLMClient):
    provider_name: str = "ollama"
    backend_name: str = "ollama"

    def _chat_url(self) -> str:
        return _to_full_url(self.endpoint, self.api_path)

    def _models_url(self) -> str:
        return _to_full_url(self.endpoint, "/api/tags")

    def unload(self) -> None:
        _http_request(
            "POST",
            _to_full_url(self.endpoint, "/api/generate"),
            {"model": self.model, "keep_alive": 0},
            max(1.0, float(self.timeout_seconds) / 2),
        )

    def status(self) -> dict[str, Any]:
        if not self.endpoint:
            return _status_payload(
                provider=self.provider_name,
                backend=self.backend_name,
                model=self.model,
                endpoint="",
                connected=False,
                model_installed=False,
                ready=False,
                latency_ms=None,
                model_list=[],
                message="LLM_ENDPOINT is not configured",
            )

        payload, _, latency_ms = _http_request("GET", self._models_url(), None, max(1.0, float(self.timeout_seconds) / 2))
        model_list = _extract_models(payload)
        context_length = _query_context_length(self.endpoint, self.model, self.timeout_seconds)

        if not isinstance(payload, dict):
            return _status_payload(
                provider=self.provider_name,
                backend=self.backend_name,
                model=self.model,
                endpoint=self.endpoint,
                connected=True,
                model_installed=False,
                ready=False,
                latency_ms=latency_ms,
                model_list=[],
                message="Unexpected Ollama payload while listing models",
                context_length=context_length,
            )

        installed = _model_installed(self.model, model_list)
        if installed:
            return _status_payload(
                provider=self.provider_name,
                backend=self.backend_name,
                model=self.model,
                endpoint=self.endpoint,
                connected=True,
                model_installed=True,
                ready=True,
                latency_ms=latency_ms,
                model_list=model_list,
                message=f"Model '{self.model}' is available on Ollama.",
                context_length=context_length,
            )
        return _status_payload(
            provider=self.provider_name,
            backend=self.backend_name,
            model=self.model,
            endpoint=self.endpoint,
            connected=True,
            model_installed=False,
            ready=False,
            latency_ms=latency_ms,
            model_list=model_list,
            message=(
                f"Model '{self.model}' is not installed. Install it with: ollama pull {self.model} "
                f"on endpoint {self.endpoint}."
            ),
            context_length=context_length,
        )

    def generate(self, prompt: str, *, response_format: dict[str, Any] | None = None) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": response_format or TRADING_DECISION_JSON_SCHEMA,
            "options": {
                "temperature": 0.0 if self.deterministic else max(0.0, float(self.temperature)),
                "seed": int(self.seed),
                "top_p": 1.0,
                "top_k": 1,
                "num_ctx": max(512, int(self.context_length)),
                "num_predict": max(64, int(self.max_output_tokens)),
            },
        }
        response, _, _ = _http_request("POST", self._chat_url(), payload, max(1.0, float(self.timeout_seconds)))
        if not isinstance(response, dict):
            raise LLMClientError("invalid Ollama response")
        if response.get("done") is False:
            raise LLMClientError("Ollama returned an incomplete response")
        if str(response.get("done_reason", "")).strip().lower() == "length":
            raise LLMClientError(
                f"Ollama response reached the {self.max_output_tokens}-token generation limit"
            )
        message = response.get("message", {})
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(response.get("response"), str):
            return response["response"]
        raise LLMClientError("Ollama response has no content")


def detect_ollama_backend(host: str, timeout_seconds: float = 0.5) -> bool:
    normalized = (host or "").strip().rstrip("/")
    if not normalized:
        return False
    if "://" not in normalized:
        normalized = f"http://{normalized}"
    tags_url = _to_full_url(normalized, "/api/tags")
    try:
        _http_request("GET", tags_url, None, max(0.1, float(timeout_seconds)))
        return True
    except LLMClientError:
        return False


def build_llm_client(
    *,
    provider: str,
    backend: str,
    model: str,
    endpoint: str,
    temperature: float = 0.0,
    seed: int = 12345,
    deterministic: bool = True,
    api_path: str = "/api/chat",
    timeout_seconds: int = 120,
    context_length: int = 2048,
    max_output_tokens: int = 128,
) -> BaseLLMClient:
    provider_name = (provider or "").strip().lower()
    backend_name = (backend or provider_name).strip().lower()
    if provider_name not in {"ollama", ""}:
        raise LLMClientError(f"Unsupported provider '{provider}'. This benchmark is Ollama-only.")
    if backend_name not in {"ollama", ""}:
        raise LLMClientError(f"Unsupported backend '{backend}'. This benchmark is Ollama-only.")

    return OllamaClient(
        provider=provider_name or "ollama",
        model=model,
        endpoint=endpoint,
        api_path=api_path,
        timeout_seconds=max(1, int(timeout_seconds)),
        temperature=float(temperature),
        seed=int(seed),
        deterministic=bool(deterministic),
        context_length=max(512, int(context_length)),
        max_output_tokens=max(16, int(max_output_tokens)),
    )
