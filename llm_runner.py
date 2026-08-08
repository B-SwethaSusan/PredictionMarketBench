from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from historical_replay import HistoricalReplayError
from llm_clients import (
    BaseLLMClient,
    LLMClientError,
    build_llm_client,
    build_trading_decision_json_schema,
)
from llm_config import load_runtime_config
from prompt_builder import build_market_summary, load_system_prompt
from response_validator import ToolValidationError, validate_tool_call
from trajectory_logger import TrajectoryLogger


@dataclass
class _RunnerSettings:
    provider: str
    backend: str
    model: str
    endpoint: str
    api_path: str
    timeout_seconds: int
    temperature: float
    seed: int
    deterministic: bool
    context_length: int = 2048
    max_output_tokens: int = 128
    trajectory_dir: str = "trajectories"
    checkpoint_interval: int = 50
    replay_log_path: str = "trajectories/llm_replay.jsonl"
    check_backend: bool = True
    allow_cached_responses: bool = False
    strict_validation: bool = True

    @classmethod
    def from_env(cls) -> "_RunnerSettings":
        runtime = load_runtime_config()
        return cls(
            provider=runtime.provider,
            backend="ollama",
            model=runtime.model,
            endpoint=runtime.endpoint,
            api_path=runtime.api_path,
            timeout_seconds=runtime.timeout_seconds,
            temperature=runtime.temperature,
            seed=runtime.seed,
            deterministic=runtime.deterministic,
            context_length=runtime.context_length,
            max_output_tokens=runtime.max_output_tokens,
            replay_log_path=runtime.replay_log_path,
            allow_cached_responses=runtime.allow_cached_responses,
            strict_validation=runtime.strict_validation,
        )


# Backward-compatible public name used by legacy callers and tests.
LLMRunnerConfig = _RunnerSettings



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
    message: str,
    model_list: list[str],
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


class TradingAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str
    ticker: str | None = None
    contract_side: str = Field(default="YES")
    quantity: int = Field(default=0, ge=0)
    order_type: str = Field(default="MARKET")
    price: float | None = None
    order_id: int | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    estimated_probability: float | None = Field(default=None, ge=0.0, le=100.0)
    expected_edge_cents: float | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_compound_action(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        tokens = (
            str(normalized.get("action", ""))
            .strip()
            .upper()
            .replace("_", " ")
            .replace("-", " ")
            .split()
        )
        if len(tokens) == 2 and tokens[0] in {"BUY", "SELL"} and tokens[1] in {"YES", "NO"}:
            normalized["action"] = tokens[0]
            normalized.setdefault("contract_side", tokens[1])
        return normalized

    @field_validator("action", "order_type", "contract_side", mode="before")
    @classmethod
    def _upper(cls, value: Any) -> str:
        return str(value).strip().upper()

    @field_validator("ticker", mode="before")
    @classmethod
    def _normalize_ticker(cls, value: Any) -> str | None:
        if value in (None, "", 0):
            return None
        return str(value).strip()

    @field_validator("price", mode="before")
    @classmethod
    def _normalize_price(cls, value: Any) -> float | None:
        if value is None or value == "":
            return None
        return float(value)

    @field_validator("order_id", mode="before")
    @classmethod
    def _normalize_order_id(cls, value: Any) -> int | None:
        if value in (None, "", "null"):
            return None
        return int(value)

    @model_validator(mode="after")
    def _validate(self) -> "TradingAction":
        action = self.action
        if action == "HOLD":
            self.quantity = 0
            self.order_type = "MARKET"
            self.price = None
            return self

        if action in {"BUY", "SELL"}:
            if not self.ticker:
                raise ValueError("BUY/SELL requires ticker")
            if self.quantity <= 0:
                raise ValueError("BUY/SELL requires quantity > 0")
            if self.contract_side not in {"YES", "NO"}:
                raise ValueError("contract_side must be YES or NO")
            if self.order_type == "LIMIT":
                if self.price is None:
                    raise ValueError("LIMIT orders require price")
                if not (0.0 < float(self.price) <= 100.0):
                    raise ValueError("price must be between 0 and 100")
            if self.order_type not in {"MARKET", "LIMIT"}:
                raise ValueError("order_type must be MARKET or LIMIT")
            return self

        if action == "CANCEL":
            if not self.ticker:
                raise ValueError("CANCEL requires ticker")
            if self.order_id is None or int(self.order_id) <= 0:
                raise ValueError("CANCEL requires a positive order_id")
            self.quantity = 0
            return self

        if action == "MODIFY":
            if not self.ticker:
                raise ValueError("MODIFY requires ticker")
            if self.order_id is None or int(self.order_id) <= 0:
                raise ValueError("MODIFY requires a positive order_id")
            if self.quantity == 0 and self.price is None:
                raise ValueError("MODIFY must change quantity and/or price")
            if self.price is not None and not (0.0 < float(self.price) <= 100.0):
                raise ValueError("price must be between 0 and 100")
            return self

        raise ValueError("action must be BUY, SELL, HOLD, CANCEL, MODIFY")


class TradingDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reasoning: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    actions: list[TradingAction] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ensure_actions(self) -> "TradingDecision":
        if not self.actions:
            self.actions = [TradingAction(action="HOLD", confidence=self.confidence)]
        return self


class BaseLLMRunner:
    provider_name = "base"

    def __init__(
        self,
        config: _RunnerSettings | None = None,
        logger: TrajectoryLogger | None = None,
        client: BaseLLMClient | None = None,
        prompt_path: str | None = None,
    ):
        self.config = config or _RunnerSettings.from_env()
        self.system_prompt = load_system_prompt(prompt_path)
        self.logger = logger or TrajectoryLogger(self.config.trajectory_dir, self.config.checkpoint_interval)
        self.client = client or build_llm_client(
            provider=self.config.provider,
            backend=self.config.backend,
            model=self.config.model,
            endpoint=self.config.endpoint,
            temperature=self.config.temperature,
            seed=self.config.seed,
            deterministic=self.config.deterministic,
            api_path=self.config.api_path,
            timeout_seconds=self.config.timeout_seconds,
            context_length=self.config.context_length,
            max_output_tokens=self.config.max_output_tokens,
        )
        self.step_index = 0
        self.invalid_response_count = 0
        self._memory_by_episode: dict[str, list[dict[str, Any]]] = {}
        self._replay_records: dict[tuple[str, int, str], str] = {}
        self.live_response_count = 0
        self.cached_response_count = 0
        self.last_response_cached = False
        if self.config.allow_cached_responses:
            self._load_replay_log()

    @property
    def prompt_path(self) -> str:
        return self.client.api_path

    @property
    def context_dir(self) -> str:
        return self.config.trajectory_dir

    def _load_replay_log(self) -> None:
        path = Path(self.config.replay_log_path)
        if not path.exists():
            return
        try:
            with path.open("r", encoding="utf-8") as handle:
                for raw in handle:
                    payload = json.loads(raw)
                    episode_id = str(payload.get("episode_id"))
                    step = int(payload.get("step_index", 0))
                    response = str(payload.get("response", ""))
                    prompt = str(payload.get("prompt", ""))
                    if not episode_id or step <= 0 or not response:
                        continue
                    prompt_hash = str(payload.get("prompt_sha256") or hashlib.sha256(prompt.encode("utf-8")).hexdigest())
                    self._replay_records[(episode_id, step, prompt_hash)] = response
        except Exception:
            # replay file is best-effort; keep benchmark robust under stale data.
            pass

    def _store_replay_record(self, episode_id: str, step_index: int, prompt: str, response: str) -> None:
        path = Path(self.config.replay_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "episode_id": episode_id,
            "step_index": step_index,
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "response": response,
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, default=str) + "\n")

    def _log_decision(
        self,
        context,
        prompt: str,
        raw_response: str,
        model_output: dict[str, Any],
        actions: list[dict[str, Any]],
        latency_ms: float | None,
    ) -> list[dict[str, Any]]:
        if not context.done_called:
            context.done()
        self.logger.log_decision(
            episode_id=context.episode_id,
            step_index=self.step_index,
            timestamp=context.timestamp,
            market_summary=build_market_summary(context),
            tool_calls=[
                {
                    "name": "prompt",
                    "arguments": {"prompt": prompt, "trace_id": model_output.get("trace_id")},
                },
                {
                    "name": "model_response",
                    "arguments": {"output": raw_response},
                },
            ],
            tool_outputs=[model_output],
            portfolio=context.get_positions(),
            actions=actions,
            latency_ms=latency_ms,
        )
        return actions

    def _build_prompt(self, context) -> str:
        market_summary = build_market_summary(context)
        return "\n\n".join(
            [
                self.system_prompt,
                f"Episode: {context.episode_id}",
                f"Timestamp: {context.timestamp}",
                market_summary,
                'Return strictly valid JSON in the schema below.',
                (
                    'Schema: {"reasoning":"...","confidence":0.0,"actions":[{'
                    '"action":"BUY|SELL|HOLD|CANCEL|MODIFY",'
                    '"ticker":"...",'
                    '"contract_side":"YES|NO",'
                    '"quantity":0,'
                    '"order_type":"MARKET|LIMIT","price":null,"order_id":null,'
                    '"estimated_probability":null,"expected_edge_cents":null,"confidence":0.0}]}'
                ),
                "Return a JSON object only.",
                "Return zero actions or exactly one best action per step.",
            ]
        )

    @classmethod
    def health_check(cls, config: _RunnerSettings | None = None, timeout_seconds: float = 2.0) -> dict[str, Any]:
        cfg = config or _RunnerSettings.from_env()
        try:
            client = build_llm_client(
                provider=cfg.provider,
                backend=cfg.backend,
                model=cfg.model,
                endpoint=cfg.endpoint,
                temperature=cfg.temperature,
                seed=cfg.seed,
                deterministic=cfg.deterministic,
                api_path=cfg.api_path,
                timeout_seconds=int(timeout_seconds),
            )
            return client.status()
        except Exception as exc:  # pragma: no cover - defensive
            return _status_payload(
                provider=cfg.provider,
                backend=cfg.backend,
                model=cfg.model,
                endpoint=cfg.endpoint,
                connected=False,
                model_installed=False,
                ready=False,
                latency_ms=None,
                message=str(exc),
                model_list=[],
            )

    def _extract_json(self, payload: str) -> str:
        text = (payload or "").strip()
        if not text:
            raise ValueError("model output was empty")
        if text.startswith("```") and text.endswith("```"):
            text = text.strip("`").strip()
            if text.lower().startswith("json"):
                text = text[4:].strip()
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"unable to extract JSON from output: {payload}")
        return text[start : end + 1]

    def _parse_decision(self, raw: Any) -> TradingDecision:
        if isinstance(raw, TradingDecision):
            return raw
        if isinstance(raw, dict):
            payload = raw
        else:
            candidate = self._extract_json(str(raw))
            payload = json.loads(candidate)
        actions = payload.get("actions") if isinstance(payload, dict) else None
        if not isinstance(actions, list):
            raise ValueError("model response must contain an actions list")
        if len(actions) != 1:
            raise ValueError("model response must contain exactly one action")
        normalized_actions = []
        for action in actions:
            normalized = dict(action) if isinstance(action, dict) else action
            if isinstance(normalized, dict) and normalized.get("quantity") is None:
                normalized["quantity"] = 0
            normalized_actions.append(normalized)
        payload = {**payload, "actions": normalized_actions}
        return TradingDecision.model_validate(payload)

    def start_episode(self, episode_id: str) -> dict[str, Any]:
        """Reset episode-local state and verify the real provider is ready."""
        status = self.client.status()
        if not bool(status.get("ready")):
            raise HistoricalReplayError(
                str(status.get("message", "LLM backend is not ready"))
            )
        self.step_index = 0
        self._memory_by_episode.clear()
        self.last_response_cached = False
        return status

    def _snapshot_memory(self, context) -> str:
        memory = self._memory_by_episode.get(context.episode_id, [])
        if not memory:
            return "No prior LLM actions for this episode."
        lines = []
        for item in memory[-3:]:
            if item:
                lines.append(item.get("summary", ""))
        return "\n".join(lines)

    def _remember(self, context, actions: list[dict[str, Any]]) -> None:
        if not context.episode_id:
            return
        compact_actions = [
            {
                key: action[key]
                for key in (
                    "action",
                    "side",
                    "contract_side",
                    "ticker",
                    "qty",
                    "quantity",
                    "order_type",
                    "price",
                    "order_id",
                    "estimated_probability",
                    "expected_edge_cents",
                    "confidence",
                )
                if key in action
            }
            for action in actions
        ]
        entry = {
            "step": self.step_index,
            "timestamp": context.timestamp,
            "summary": json.dumps(compact_actions, sort_keys=True),
        }
        self._memory_by_episode.setdefault(context.episode_id, []).append(entry)

    def _run_model(self, prompt: str, context) -> tuple[str, float]:
        start = time.perf_counter()
        try:
            response_format = build_trading_decision_json_schema(
                tickers=[
                    str(row.get("ticker", ""))
                    for row in context.get_markets().get("markets", [])
                ],
                open_order_ids=[
                    int(order.get("order_id", 0) or 0)
                    for order in context.get_open_orders().get("open_orders", [])
                ],
            )
            output = self.client.generate(prompt, response_format=response_format)
        except Exception as exc:
            raise HistoricalReplayError(f"LLM inference failed: {exc}") from exc
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return str(output), latency_ms

    def _validate_action(self, action: TradingAction) -> dict[str, Any]:
        payload = action.model_dump()
        if payload["action"] in {"BUY", "SELL"}:
            validated = validate_tool_call(
                "place_order",
                {
                    "ticker": payload.get("ticker"),
                    "action": payload["action"],
                    "qty": payload.get("quantity", 0),
                    "contract_side": payload.get("contract_side", "YES"),
                    "order_type": payload.get("order_type", "MARKET"),
                    "price": payload.get("price"),
                },
                valid_tools={"place_order", "cancel_order", "modify_order"},
            )
            return {"action": validated.name, **validated.arguments}
        if payload["action"] == "CANCEL":
            validated = validate_tool_call(
                "cancel_order",
                {"ticker": payload.get("ticker"), "order_id": payload.get("order_id")},
                valid_tools={"place_order", "cancel_order", "modify_order"},
            )
            return {"action": validated.name, **validated.arguments}
        if payload["action"] == "MODIFY":
            validated = validate_tool_call(
                "modify_order",
                {
                    "ticker": payload.get("ticker"),
                    "order_id": payload.get("order_id"),
                    "qty": payload.get("quantity", 0),
                    "price": payload.get("price"),
                },
                valid_tools={"place_order", "cancel_order", "modify_order"},
            )
            return {"action": validated.name, **validated.arguments}
        return {"action": "HOLD"}

    def decide_actions(self, context) -> list[dict[str, Any]]:
        raise NotImplementedError


class OllamaLLMRunner(BaseLLMRunner):
    provider_name = "Ollama"

    def __init__(self, config: _RunnerSettings | None = None, logger: TrajectoryLogger | None = None, client: BaseLLMClient | None = None, **kwargs: Any):
        cfg = config or _RunnerSettings.from_env()
        if kwargs.get("provider") and kwargs.get("provider") != "ollama":
            raise HistoricalReplayError("Only Ollama provider is supported.")
        super().__init__(cfg, logger=logger, client=client, prompt_path=kwargs.get("prompt_path"))
        if cfg.check_backend:
            status = self.__class__.health_check(cfg, timeout_seconds=float(cfg.timeout_seconds))
            if not status.get("ready"):
                message = status.get("message", "LLM backend is not ready.")
                raise HistoricalReplayError(message)

    def _build_prompt(self, context) -> str:
        memory = self._snapshot_memory(context)
        market_summary = build_market_summary(context)
        return "\n\n".join(
            [
                self.system_prompt,
                "Market update:",
                f"Episode={context.episode_id}",
                f"Timestamp={context.timestamp}",
                "Reasoning history:\n" + memory,
                market_summary,
                (
                    "Return a JSON object only with schema:"
                    " {\"reasoning\":\"...\",\"confidence\":0.0,\"actions\":[{"
                    "\"action\":\"BUY|SELL|HOLD|CANCEL|MODIFY\"," \
                    "\"ticker\":\"...\",\"contract_side\":\"YES|NO\"," \
                    "\"quantity\":0,\"order_type\":\"MARKET|LIMIT\","
                    "\"price\":null,\"order_id\":null,\"estimated_probability\":null,"
                    "\"expected_edge_cents\":null,\"confidence\":0.0}]"
                ),
                "Use current snapshot and return zero actions or exactly one best action.",
                "Action fields: action, ticker, contract_side, quantity, order_type, price, order_id, estimated_probability, expected_edge_cents, confidence.",
            ]
        )

    def decide_actions(self, context) -> list[dict[str, Any]]:
        self.step_index += 1
        trace_id = uuid.uuid4().hex
        prompt = self._build_prompt(context)
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_key = (context.episode_id, self.step_index, prompt_hash)
        cached_response = self._replay_records.get(cache_key)

        if cached_response is not None:
            raw = cached_response
            latency_ms = 0.0
            self.cached_response_count += 1
            self.last_response_cached = True
        else:
            raw, latency_ms = self._run_model(prompt, context)
            self._store_replay_record(context.episode_id, self.step_index, prompt, raw)
            self.live_response_count += 1
            self.last_response_cached = False

        try:
            decision = self._parse_decision(raw)
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            self.invalid_response_count += 1
            output = {
                "name": "llm_policy",
                "output": {
                    "trace_id": trace_id,
                    "provider": self.provider_name,
                    "model": self.config.model,
                    "reason": f"policy parse failed: {exc}",
                    "raw_response": raw,
                },
            }
            self._log_decision(context, prompt, raw, output, [], latency_ms)
            self._remember(context, [])
            if self.config.strict_validation:
                raise HistoricalReplayError(
                    f"LLM decision validation failed for {context.episode_id} step {self.step_index}: {exc}"
                ) from exc
            return []

        actions: list[dict[str, Any]] = []
        model_output_actions: list[dict[str, Any]] = []

        try:
            for action in decision.actions:
                action_payload = action.model_dump()
                if str(action_payload.get("action", "HOLD")).upper() == "HOLD":
                    continue
                model_output_actions.append(action_payload)
                validated = self._validate_action(action)
                tool_name = str(validated.pop("action"))
                if tool_name == "place_order":
                    side = str(validated.pop("side")).upper()
                    canonical = {**validated, "action": side}
                    canonical["order_type"] = str(
                        canonical.get("order_type", "MARKET")
                    ).upper()
                elif tool_name == "cancel_order":
                    canonical = {**validated, "action": "CANCEL"}
                elif tool_name == "modify_order":
                    canonical = {**validated, "action": "MODIFY"}
                else:
                    raise ToolValidationError(f"unsupported model tool: {tool_name}")
                canonical["estimated_probability"] = action.estimated_probability
                canonical["expected_edge_cents"] = action.expected_edge_cents
                canonical["confidence"] = action.confidence
                actions.append(canonical)
        except Exception as exc:
            self.invalid_response_count += 1
            model_output = {
                "name": "llm_policy",
                "output": {
                    "trace_id": trace_id,
                    "provider": self.provider_name,
                    "model": self.config.model,
                    "reason": str(exc),
                    "raw_response": raw,
                },
            }
            self._log_decision(context, prompt, raw, model_output, actions, latency_ms)
            self._remember(context, [])
            if self.config.strict_validation:
                raise HistoricalReplayError(
                    f"LLM action integration failed for {context.episode_id} step {self.step_index}: {exc}"
                ) from exc
            return []

        self._remember(context, actions)
        model_output = {
            "name": "llm_policy",
            "output": {
                "trace_id": trace_id,
                "provider": self.provider_name,
                "model": self.config.model,
                "reasoning": decision.reasoning,
                "confidence": decision.confidence,
                "actions": model_output_actions,
                "cached": self.last_response_cached,
            },
        }
        if decision.actions and all(action.action == "HOLD" for action in decision.actions):
            context.done()

        return self._log_decision(context, prompt, raw, model_output, actions, latency_ms)




def get_llm_status(
    provider: str | None,
    backend: str | None,
    model: str | None,
    *,
    host: str | None = None,
    timeout_seconds: float = 2.0,
    api_path: str | None = None,
) -> dict[str, Any]:
    cfg = _RunnerSettings(
        provider=provider or "ollama",
        backend=backend or "ollama",
        model=model or load_runtime_config().model,
        endpoint=(host or load_runtime_config().endpoint).strip() or load_runtime_config().endpoint,
        api_path=api_path or load_runtime_config().api_path,
        timeout_seconds=int(timeout_seconds),
        temperature=load_runtime_config().temperature,
        seed=load_runtime_config().seed,
        deterministic=load_runtime_config().deterministic,
    )
    if cfg.provider != "ollama" or cfg.backend != "ollama":
        return _status_payload(
            provider=cfg.provider,
            backend=cfg.backend,
            model=cfg.model,
            endpoint=cfg.endpoint,
            connected=False,
            model_installed=False,
            ready=False,
            latency_ms=None,
            message=f"Unsupported backend '{cfg.provider}/{cfg.backend}' for this benchmark.",
            model_list=[],
        )
    return OllamaLLMRunner.health_check(cfg, timeout_seconds=timeout_seconds)


def ollama_backend_status(
    model: str | None,
    host: str | None,
    *,
    timeout_seconds: float = 2.0,
    api_path: str | None = None,
) -> dict[str, Any]:
    return get_llm_status("ollama", "ollama", model, host=host, timeout_seconds=timeout_seconds, api_path=api_path)


def create_llm_runner(
    config: _RunnerSettings | None = None,
    *,
    provider: str | None = None,
    model: str | None = None,
    backend: str | None = None,
    endpoint: str | None = None,
    api_path: str | None = None,
    timeout_seconds: int | None = None,
    prompt_path: str | None = None,
    replay_log_path: str | None = None,
) -> OllamaLLMRunner:
    cfg = config or _RunnerSettings.from_env()
    if provider is not None:
        cfg.provider = provider
    if backend is not None:
        cfg.backend = backend
    if endpoint is not None:
        cfg.endpoint = endpoint
    if model is not None:
        cfg.model = model
    if api_path is not None:
        cfg.api_path = api_path
    if timeout_seconds is not None:
        cfg = _RunnerSettings(
            provider=cfg.provider,
            backend=cfg.backend,
            model=cfg.model,
            endpoint=cfg.endpoint,
            api_path=cfg.api_path,
            timeout_seconds=max(1, int(timeout_seconds)),
            temperature=cfg.temperature,
            seed=cfg.seed,
            deterministic=cfg.deterministic,
            context_length=cfg.context_length,
            max_output_tokens=cfg.max_output_tokens,
            trajectory_dir=cfg.trajectory_dir,
            checkpoint_interval=cfg.checkpoint_interval,
            replay_log_path=cfg.replay_log_path,
            check_backend=cfg.check_backend,
            allow_cached_responses=cfg.allow_cached_responses,
            strict_validation=cfg.strict_validation,
        )
    if replay_log_path is not None:
        cfg = _RunnerSettings(
            provider=cfg.provider,
            backend=cfg.backend,
            model=cfg.model,
            endpoint=cfg.endpoint,
            api_path=cfg.api_path,
            timeout_seconds=cfg.timeout_seconds,
            temperature=cfg.temperature,
            seed=cfg.seed,
            deterministic=cfg.deterministic,
            context_length=cfg.context_length,
            max_output_tokens=cfg.max_output_tokens,
            trajectory_dir=cfg.trajectory_dir,
            checkpoint_interval=cfg.checkpoint_interval,
            replay_log_path=replay_log_path,
            check_backend=cfg.check_backend,
            allow_cached_responses=cfg.allow_cached_responses,
            strict_validation=cfg.strict_validation,
        )

    runner = OllamaLLMRunner(config=cfg, logger=TrajectoryLogger(cfg.trajectory_dir, cfg.checkpoint_interval), prompt_path=prompt_path)
    return runner


LLM_Runners = {
    "ollama": OllamaLLMRunner,
}

TradingAgent = OllamaLLMRunner
