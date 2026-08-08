from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from llm_clients import detect_ollama_backend

DEFAULT_PROVIDER = "ollama"
DEFAULT_ENDPOINT = "http://localhost:11434"
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:7b-instruct")
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TIMEOUT_SECONDS = 120
DEFAULT_SEED = 12345
DEFAULT_CONTEXT_LENGTH = 4096
DEFAULT_MAX_OUTPUT_TOKENS = 1024
DEFAULT_REPLAY_LOG = "trajectories/llm_replay.jsonl"


@dataclass(frozen=True)
class LLMRuntimeConfig:
    provider: str
    model: str
    endpoint: str
    api_path: str
    timeout_seconds: int
    temperature: float
    seed: int
    deterministic: bool
    replay_log_path: str
    context_length: int
    max_output_tokens: int
    allow_cached_responses: bool = False
    strict_validation: bool = True


def _to_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _to_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _to_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    token = str(value).strip().lower()
    if token in {"1", "true", "yes", "on", "y"}:
        return True
    if token in {"0", "false", "no", "off", "n"}:
        return False
    return default


def _config_path() -> Path:
    configured = os.environ.get("LLM_CONFIG_FILE", "").strip() or os.environ.get("LLM_CONFIG_PATH", "").strip()
    return Path(configured or "llm_config.json")


def _load_config_payload() -> Dict[str, Any]:
    path = _config_path()
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to load LLM configuration from {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"LLM configuration in {path} must be a JSON object")
    return payload


def _normalize_model_name(raw: str) -> str:
    return (raw or "").strip() or DEFAULT_MODEL


def _normalize_endpoint(raw: str) -> str:
    value = (raw or "").strip()
    if not value:
        return DEFAULT_ENDPOINT
    if "://" not in value:
        value = f"http://{value}"
    return value.rstrip("/")


def _load_model_presets() -> dict[str, str]:
    presets = {
        "small": "qwen2.5:7b-instruct",
        "medium": "qwen2.5:7b-instruct",
        "best": "qwen2.5:7b-instruct",
        "large": "qwen2.5:7b-instruct",
    }
    payload = _load_config_payload()
    loaded = payload.get("model_presets")
    if isinstance(loaded, dict):
        for key in presets:
            value = loaded.get(key)
            if isinstance(value, str) and value.strip():
                presets[key] = value.strip()
    for key in presets:
        value = os.environ.get(f"LLM_PRESET_{key.upper()}_MODEL", "").strip()
        if value:
            presets[key] = value
    return presets


def detect_auto_provider() -> str:
    endpoint = _normalize_endpoint(os.environ.get("LLM_ENDPOINT", DEFAULT_ENDPOINT))
    if detect_ollama_backend(endpoint):
        return DEFAULT_PROVIDER
    return ""


def load_runtime_config() -> LLMRuntimeConfig:
    from environment import load_dotenv_file

    load_dotenv_file()

    payload = _load_config_payload()
    runtime = payload.get("runtime", {}) if isinstance(payload, dict) else {}

    provider = (
        os.environ.get("LLM_PROVIDER", "").strip().lower()
        or str(runtime.get("provider", "")).strip().lower()
        or detect_auto_provider()
        or DEFAULT_PROVIDER
    )
    if provider and provider != DEFAULT_PROVIDER:
        raise RuntimeError(f"Unsupported provider '{provider}'. Only {DEFAULT_PROVIDER} is supported.")

    endpoint = _normalize_endpoint(
        os.environ.get("LLM_ENDPOINT", "").strip()
        or os.environ.get("OLLAMA_HOST", "")
        or str(runtime.get("endpoint", "")).strip()
        or DEFAULT_ENDPOINT
    )
    api_path = os.environ.get("LLM_PATH", "").strip() or str(runtime.get("api_path", "/api/chat")).strip() or "/api/chat"
    if not api_path.startswith("/"):
        api_path = f"/{api_path}"

    model_presets = _load_model_presets()
    preset = os.environ.get("LLM_PRESET", "").strip()
    if preset:
        model = _normalize_model_name(preset if preset in model_presets else preset)
    else:
        model = _normalize_model_name(os.environ.get("LLM_MODEL", "").strip() or str(runtime.get("model", "")))
        if model in model_presets:
            model = _normalize_model_name(model_presets[model])

    temperature = _to_float(
        os.environ.get("LLM_TEMPERATURE", runtime.get("temperature", DEFAULT_TEMPERATURE)),
        DEFAULT_TEMPERATURE,
    )
    if temperature < 0:
        temperature = 0.0

    return LLMRuntimeConfig(
        provider=DEFAULT_PROVIDER,
        model=model,
        endpoint=endpoint,
        api_path=api_path,
        timeout_seconds=max(1, _to_int(os.environ.get("LLM_REQUEST_TIMEOUT_SECONDS", runtime.get("request_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)), DEFAULT_TIMEOUT_SECONDS)),
        temperature=max(0.0, temperature),
        seed=_to_int(os.environ.get("LLM_SEED", runtime.get("seed", DEFAULT_SEED)), DEFAULT_SEED),
        deterministic=_to_bool(os.environ.get("LLM_DETERMINISTIC", "true"), True),
        replay_log_path=os.environ.get("LLM_REPLAY_LOG", DEFAULT_REPLAY_LOG).strip() or DEFAULT_REPLAY_LOG,
        context_length=max(512, _to_int(os.environ.get("LLM_CONTEXT_LENGTH", runtime.get("context_length", DEFAULT_CONTEXT_LENGTH)), DEFAULT_CONTEXT_LENGTH)),
        max_output_tokens=max(64, _to_int(os.environ.get("LLM_MAX_OUTPUT_TOKENS", runtime.get("max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS)), DEFAULT_MAX_OUTPUT_TOKENS)),
        allow_cached_responses=_to_bool(os.environ.get("LLM_ALLOW_CACHED_RESPONSES", runtime.get("allow_cached_responses", "true")), True),
        strict_validation=_to_bool(os.environ.get("LLM_STRICT_VALIDATION", runtime.get("strict_validation", "true")), True),
    )


def build_env_snapshot() -> dict[str, Any]:
    config = load_runtime_config()
    return {
        "provider": config.provider,
        "model": config.model,
        "endpoint": config.endpoint,
        "api_path": config.api_path,
        "temperature": config.temperature,
        "seed": config.seed,
        "timeout_seconds": config.timeout_seconds,
        "context_length": config.context_length,
        "max_output_tokens": config.max_output_tokens,
        "replay_log_path": config.replay_log_path,
        "deterministic": config.deterministic,
        "allow_cached_responses": config.allow_cached_responses,
        "strict_validation": config.strict_validation,
    }
