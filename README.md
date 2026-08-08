# PredictionMarketBench

PredictionMarketBench is a deterministic research harness for comparing
trading agents on historical prediction-market episodes. It includes a Flask
API, a browser UI, an event-driven replay engine, and Random, Bollinger Bands,
and optional Ollama-backed LLM agents.

This is a research/demo simulator. It does not connect to an exchange or place
real-money trades.

## Quick start

Requires Python 3.11 or 3.12.

```bash
git clone <your-repository-url>
cd predictionmarketbench
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate.bat
python -m pip install -r requirements.txt
cp .env.example .env            # optional; edit before enabling integrations
python create_bench.py
python -m unittest discover -s . -p 'test_*.py'
python app.py
```

Open <http://127.0.0.1:5000>. The browser UI and non-LLM agents work without an
Ollama installation. `python check_llm.py` checks whether the configured LLM
backend is available; it returns a non-zero status when Ollama is unavailable.

## LLM setup

The supported backend is local [Ollama](https://ollama.com/). Install Ollama,
start it, and install the configured model before selecting the LLM agent:

```bash
ollama pull qwen2.5:7b-instruct
export LLM_PROVIDER=ollama
export LLM_MODEL=qwen2.5:7b-instruct
python check_llm.py
```

LLM behavior is controlled by `.env` or environment variables. The defaults
use zero temperature, a fixed seed, bounded context/output lengths, and a
configurable replay log for reproducible local runs. API keys, SMTP passwords,
Twilio tokens, and other credentials must stay in `.env` or the deployment
secret store; never commit them.

## Run with Docker Compose

The compose setup starts the Flask service and an Ollama service. It expects a
Docker installation with GPU support for Ollama:

```bash
docker compose up --build
```

For a simple local run without Ollama, use `python app.py` instead. The Flask
development server is suitable for local use only; use a production WSGI
server, HTTPS, a real database, and proper authentication controls before any
deployment beyond a private demo.

## Benchmark data and generated files

- `episodes/` contains the committed historical replay fixtures. Every episode
  requires `metadata.json`, `orderbook.parquet`, `trades.parquet`, and
  `settlement.json`.
- `create_bench.py` validates the fixture layout and row-count manifest.
- Large optional Kaggle CSV exports under `data/kaggle/` are intentionally
  ignored because GitHub rejects files larger than 100 MB.
- `data/users.json` is local demo authentication state and is ignored.
- `trajectories/`, `benchmark_results/`, and `.codex-task-runs/` contain local
  generated output and are ignored.
- See [PAPER_DATA.md](PAPER_DATA.md) for the historical-data contract.

Historical benchmark runs fail closed when required paper files are missing.
Interactive API requests can report synthetic fallback runs, but those results
are labelled `synthetic` and are never scored as paper-historical results.

## Useful commands

```bash
python create_bench.py --json
python run_bench.py --help
python check_llm.py
python -m unittest discover -s . -p 'test_*.py'
```

The main endpoints are `/`, `/api/health`, `/api/config`, `/api/episodes`,
`/api/agents`, `/api/simulate`, and `/api/benchmark-summary`.

## Project layout

```text
app.py                 Flask API and authentication helpers
agents.py              Trading-agent implementations
historical_replay.py   Event-driven historical/synthetic replay engine
trading_simulator.html Browser UI
episodes/              Historical replay fixtures
test_*.py              regression and LLM tests
scripts/               Local startup helpers
```

## License

No license has been selected for this repository yet. Add a license before
publishing if you want others to reuse or redistribute the code.
