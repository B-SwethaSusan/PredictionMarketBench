from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm_config import load_runtime_config


def _to_full_url(host: str, path: str) -> str:
    base = (host or '').strip().rstrip('/')
    if not base:
        return ''
    if not path:
        return base
    suffix = path.strip()
    if not suffix.startswith('/'):
        suffix = f'/{suffix}'
    return f"{base}{suffix}"


def _request_json(url: str, method: str = "GET", payload: dict | None = None, timeout_seconds: float = 10.0) -> dict:
    body = None
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")

    request = Request(url, data=body, headers=headers, method=method.upper())
    with urlopen(request, timeout=timeout_seconds) as response:
        raw = response.read().decode("utf-8")
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"raw_response": raw}


def _extract_models(payload: dict | None) -> list[str]:
    if not isinstance(payload, dict):
        return []
    models = []
    items = payload.get("models")
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict):
                name = item.get("name")
                if isinstance(name, str):
                    models.append(name)
            elif isinstance(item, str):
                models.append(item)
    return models


def _bootstrap_runtime(runtime) -> bool:
    endpoint = (runtime.endpoint or "").strip()
    model = (runtime.model or "").strip()
    if runtime.provider != "ollama":
        print(f"[Bootstrap] Unsupported provider: {runtime.provider}")
        return False
    if not endpoint or not model:
        print(f"[Bootstrap] Incomplete LLM configuration: endpoint={endpoint!r} model={model!r}")
        return False

    tags_url = _to_full_url(endpoint, "/api/tags")
    pull_url = _to_full_url(endpoint, "/api/pull")
    max_wait_seconds = float(os.environ.get("LLM_STARTUP_MODEL_WAIT_SECONDS", "120"))
    wait_interval_seconds = float(os.environ.get("LLM_STARTUP_POLL_SECONDS", "2"))
    auto_pull = os.environ.get("LLM_AUTO_PULL_MODEL", "true").strip().lower() not in {"0", "false", "no", "off"}
    deadline = time.time() + max_wait_seconds
    pull_attempted = False
    last_error = "provider did not become ready"

    while time.time() < deadline:
        try:
            payload = _request_json(tags_url, timeout_seconds=min(5.0, float(runtime.timeout_seconds)))
            models = _extract_models(payload)
            if model in models:
                print(f"[Bootstrap] Ollama ready. model={model} endpoint={endpoint}")
                return True
            last_error = f"model '{model}' is not installed; available={models}"
            if auto_pull and not pull_attempted:
                print(f"[Bootstrap] Pulling missing model '{model}' from {pull_url}")
                _request_json(
                    pull_url,
                    method="POST",
                    payload={"name": model, "stream": False},
                    timeout_seconds=max(120.0, float(runtime.timeout_seconds)),
                )
                pull_attempted = True
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(wait_interval_seconds)

    print(f"[Bootstrap] LLM startup failed for endpoint={endpoint} model={model}: {last_error}")
    return False


def main() -> int:
    try:
        runtime = load_runtime_config()
    except Exception as exc:
        print(f"[Bootstrap] Configuration error: {type(exc).__name__}: {exc}")
        return 2
    if not _bootstrap_runtime(runtime):
        return 1
    os.execv(sys.executable, [sys.executable, str(PROJECT_ROOT / "app.py")])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
