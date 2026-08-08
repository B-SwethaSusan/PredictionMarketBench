import argparse
import json

from app import EPISODES, PAPER_METRICS, _compare_to_paper
from historical_replay import HistoricalReplayError
from simulator import BollingerBandsAgent, RandomAgent, run_simulation


def run_validation(episode_id, bankroll):
    if episode_id not in EPISODES:
        raise ValueError(f"Unknown episode: {episode_id}")

    episode = EPISODES[episode_id]
    agents = [BollingerBandsAgent(), RandomAgent(seed=episode["ticker"])]
    results = run_simulation(
        episode_name=episode["ticker"],
        agents=agents,
        bankroll=bankroll,
    )
    return {
        "episode": episode_id,
        "ticker": episode["ticker"],
        "bankroll": bankroll,
        "paper_metrics": {k: v for k, v in PAPER_METRICS.items() if k in results},
        "comparison": _compare_to_paper(results),
        "blocked_agents": {
            "LLMAgent": "disabled unless deterministic Ollama path is available"
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Compare paper-replay simulator metrics with the research paper table.")
    parser.add_argument("--episode", default="bitcoin", choices=sorted(EPISODES), help="Episode to validate")
    parser.add_argument("--bankroll", type=float, default=1000, help="Starting bankroll per agent")
    args = parser.parse_args()
    try:
        print(json.dumps(run_validation(args.episode, args.bankroll), indent=2))
    except HistoricalReplayError as exc:
        raise SystemExit(f"VALIDATION ERROR: {exc}") from exc


if __name__ == "__main__":
    main()
