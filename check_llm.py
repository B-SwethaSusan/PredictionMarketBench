from __future__ import annotations

def main() -> int:
    try:
        from llm_provider_manager import initialize_provider_manager
    except ModuleNotFoundError as exc:
        print(f"LLM dependency error: {exc}")
        print("Use .venv/bin/python or install requirements.txt before running the benchmark.")
        return 2

    try:
        status = initialize_provider_manager(startup_probe_timeout=2.0)
    except Exception as exc:
        print(f"LLM initialization error: {type(exc).__name__}: {exc}")
        return 2

    provider = status.get("provider", "Unknown")
    model = status.get("model", "")
    endpoint = status.get("endpoint", "")
    ready = bool(status.get("ready"))
    latency = status.get("latencyMs")
    context_length = status.get("contextLength")
    backend = status.get("backend", "ollama")
    message = str(status.get("message", "")).strip()

    print(f"Provider : {provider}")
    print(f"Model : {model}")
    print(f"Backend : {backend}")
    print(f"Endpoint : {endpoint}")
    print(f"Connection : {'Connected' if status.get('connected') else 'Disconnected'}")
    print(f"Latency : {f'{latency:.0f} ms' if isinstance(latency, (int, float)) else 'N/A'}")
    print(f"Context length : {context_length if context_length else 'N/A'}")
    print(f"Ready : {'Yes' if ready else 'No'}")
    if ready:
        print("Status : Ready")
    else:
        print("Status : Not ready")
        if message:
            print(f"Reason : {message}")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
