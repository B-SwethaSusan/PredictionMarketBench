from __future__ import annotations

from typing import Any

from historical_replay import HistoricalReplayError
from llm_config import load_runtime_config
from llm_runner import LLMRunnerConfig, create_llm_runner, get_llm_status


class LLMProviderManager:
    def __init__(self):
        self._config = load_runtime_config()
        self._runner = None
        self._status = None

    def get_status(self, *, force_refresh: bool = False, timeout_seconds: float | None = None) -> dict[str, Any]:
        if not force_refresh and self._status:
            return self._status
        self._status = get_llm_status(
            provider=self._config.provider,
            backend="ollama",
            model=self._config.model,
            host=self._config.endpoint,
            timeout_seconds=float(timeout_seconds if timeout_seconds is not None else self._config.timeout_seconds),
            api_path=self._config.api_path,
        )
        self._status["apiPath"] = self._config.api_path
        self._status["provider"] = self._status.get("provider") or self._config.provider
        self._status["model"] = self._status.get("model") or self._config.model
        self._status["endpoint"] = self._config.endpoint
        return self._status

    def is_ready(self, *, force_refresh: bool = False) -> bool:
        status = self.get_status(force_refresh=force_refresh)
        return bool(status.get("ready"))

    def get_runner(self, *, force_refresh: bool = False, force_recreate: bool = False):
        status = self.get_status(force_refresh=force_refresh)
        if not status.get("ready"):
            message = status.get("message", "LLM backend is not ready")
            raise HistoricalReplayError(message)
        if self._runner is None or force_recreate:
            runner_env = LLMRunnerConfig.from_env()
            cfg = LLMRunnerConfig(
                provider=self._config.provider,
                backend="ollama",
                model=self._config.model,
                endpoint=self._config.endpoint,
                api_path=self._config.api_path,
                timeout_seconds=self._config.timeout_seconds,
                temperature=self._config.temperature,
                seed=self._config.seed,
                deterministic=self._config.deterministic,
                replay_log_path=self._config.replay_log_path,
                context_length=self._config.context_length,
                max_output_tokens=self._config.max_output_tokens,
                allow_cached_responses=runner_env.allow_cached_responses,
                strict_validation=runner_env.strict_validation,
            )
            self._runner = create_llm_runner(cfg)
        return self._runner

    def reload_config(self) -> None:
        self._config = load_runtime_config()
        self._runner = None
        self._status = None


_MANAGER: LLMProviderManager | None = None


def get_provider_manager() -> LLMProviderManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = LLMProviderManager()
    return _MANAGER


def initialize_provider_manager(**kwargs: Any) -> dict[str, Any]:
    manager = get_provider_manager()
    manager.reload_config()
    if "config" in kwargs:
        manager._config = kwargs["config"]
        manager._runner = None
        manager._status = None
    timeout = kwargs.get("startup_probe_timeout")
    return manager.get_status(
        force_refresh=True,
        timeout_seconds=float(timeout) if timeout is not None else None,
    )
