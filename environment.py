from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse


def load_dotenv_file(path: str | Path = '.env') -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _normalize(value: str | None) -> str:
    return (value or '').strip().lower()


def _is_framework_name(value: str) -> bool:
    normalized = _normalize(value)
    return normalized in {"pydanticai", "pydantic-ai", "local", "openai", "crewai", "langgraph", "smolagents", "autogen"}


def llm_framework() -> str:
    """LLM orchestration framework used by the runner abstraction."""
    return _normalize(os.environ.get('LLM_FRAMEWORK', 'pydanticai')) or 'pydanticai'


def llm_provider() -> str:
    """Configured transport/provider override when backend is not explicitly set."""
    raw = os.environ.get('LLM_PROVIDER', '')
    if raw.strip():
        return _normalize(raw)
    return llm_framework()


def llm_backend() -> str:
    """Configured transport backend for the LLM runner."""
    backend = _normalize(os.environ.get('LLM_BACKEND', ''))
    if backend:
        return backend
    legacy = _normalize(os.environ.get('LLM_PROVIDER', ''))
    if legacy and not _is_framework_name(legacy):
        return legacy
    return ''


def llm_model() -> str:
    return os.environ.get('LLM_MODEL', '').strip()


def llm_api_url() -> str:
    # Preferred remote LLM endpoint. Kept backward-compatible with OLLAMA_HOST for legacy envs.
    raw_host = os.environ.get('LLM_ENDPOINT', os.environ.get('OLLAMA_HOST', '')).strip()
    host = raw_host.strip().rstrip('/')
    if not host:
        return ''
    if '://' not in host:
        host = f'http://{host}'
    parsed = urlparse(host)
    return f'{parsed.scheme}://{parsed.netloc}'


def llm_endpoint() -> str:
    # Alias kept for readability in frontend/backend wiring.
    return llm_api_url()


def llm_api_path() -> str:
    return os.environ.get('LLM_PATH', '').strip()


def llm_api_key() -> str:
    return (
        os.environ.get('LLM_API_KEY')
        or os.environ.get('OPENAI_API_KEY')
        or ''
    ).strip()


def llm_request_timeout() -> int:
    raw = os.environ.get('LLM_REQUEST_TIMEOUT_SECONDS', '120').strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 120


def ollama_host() -> str:
    return llm_api_url()


load_dotenv_file()
