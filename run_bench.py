from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from historical_replay import (
    HistoricalReplayError,
    load_metadata,
    load_orderbook,
    load_settlement,
    load_trades,
    require_paper_files,
    run_benchmark_dataset,
    split_episodes,
)
from llm_provider_manager import get_provider_manager
from llm_config import load_runtime_config

_TRACES_DIR = Path(os.environ["SVA_TRACES_DIR"]) if os.environ.get("SVA_TRACES_DIR") else None
_EXPERIMENT_ID = os.environ.get("SVA_EXPERIMENT_ID", "unknown")
_RESULT_PATH = os.environ.get("SVA_RESULT_PATH")
_SCORES: dict[str, float] = {}
_TASK_META: dict[str, dict[str, Any]] = {}
_STARTED_AT = datetime.now(timezone.utc).isoformat(timespec="seconds")

if _TRACES_DIR:
    _TRACES_DIR.mkdir(parents=True, exist_ok=True)

PAPER_EPISODES = [
    "KXBTCD-26JAN2017",
    "KXHIGHNY-26JAN20",
    "KXNCAAF-26",
    "KXNFLGAME-26JAN11BUFJAC",
]
AGENTS = ["RandomAgent", "BollingerBands", "LLMAgent"]
BANKROLL = 1000.0
PAPER_EPISODES_DIRNAME = "episodes"
DECISION_CADENCE_SECONDS = 300
EQUITY_SAMPLE_SECONDS = 60
MIN_ORDERBOOK_RETENTION = 0.99
PAPER_ROW_COUNTS = {
    "KXBTCD-26JAN2017": {"orderbook": 311_998, "trades": 6_283},
    "KXHIGHNY-26JAN20": {"orderbook": 50_231, "trades": 8_044},
    "KXNCAAF-26": {"orderbook": 8_320, "trades": 171_786},
    "KXNFLGAME-26JAN11BUFJAC": {"orderbook": 8_047, "trades": 111_160},
}

_REQUIRED_BENCHMARK_KEYS = {
    "episode_id",
    "agent",
    "benchmark_type",
    "provider",
    "model",
    "pnl",
    "return_pct",
    "sharpe",
    "max_drawdown",
    "fees",
    "fill_rate",
    "trade_count",
}


def log_task(
    task_id: str,
    score: float,
    *,
    summary: str | None = None,
    failure_reason: str | None = None,
    log: list[Any] | None = None,
    direction: str | None = None,
    **extra: Any,
) -> None:
    task_id = str(task_id)
    if direction is not None and direction not in ("max", "min"):
        raise ValueError(f"direction must be 'max' or 'min', got {direction!r}")
    _SCORES[task_id] = round(float(score), 4)
    if direction is not None:
        _TASK_META[task_id] = {"direction": direction}
    if _TRACES_DIR is None:
        return
    trace: dict[str, Any] = {
        "experiment_id": _EXPERIMENT_ID,
        "task_id": task_id,
        "status": "passed" if math.isfinite(score) else "failed",
        "score": round(float(score), 4),
        "ended_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if direction is not None:
        trace["direction"] = direction
    if summary is not None:
        trace["summary"] = summary
    if failure_reason is not None:
        trace["failure_reason"] = failure_reason
    if log is not None:
        trace["log"] = log
    trace.update(extra)
    (_TRACES_DIR / f"task_{task_id}.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")


def _protocol_payload(rows: list[dict[str, Any]]) -> dict[str, Any]:
    @dataclass(frozen=True)
    class _Total:
        pnl: float = 0.0
        return_pct: float = 0.0
        sharpe: float = 0.0
        max_drawdown: float = 0.0
        fees: float = 0.0
        fill_rate: float = 0.0
        trade_count: int = 0
        rows: int = 0

    per_episode: dict[str, dict[str, Any]] = {}
    per_agent_totals: dict[str, _Total] = defaultdict(_Total)
    per_agent_rows: dict[str, int] = defaultdict(int)
    per_type_counts: dict[str, int] = defaultdict(int)
    per_type_totals: dict[str, _Total] = defaultdict(_Total)
    all_total = _Total()

    for row in rows:
        episode_id = str(row["episode_id"])
        benchmark_type = str(row.get("benchmark_type", "historical")).lower()
        benchmark_type = "historical" if benchmark_type != "synthetic" else "synthetic"

        episode_key = f"{episode_id}:{benchmark_type}"
        episode_summary = per_episode.setdefault(
            episode_key,
            {
                "episode_id": episode_id,
                "benchmark_type": benchmark_type,
                "agent_count": 0,
                "agents": {},
            },
        )
        episode_summary["agent_count"] += 1
        episode_summary["agents"][str(row["agent"])] = {
            "pnl": round(float(row["pnl"]), 4),
            "return_pct": round(float(row["return_pct"]), 4),
            "sharpe": round(float(row["sharpe"]), 4),
            "max_drawdown": round(float(row["max_drawdown"]), 4),
            "fees": round(float(row["fees"]), 4),
            "fill_rate": round(float(row["fill_rate"]), 4),
            "trade_count": int(row["trade_count"]),
            "provider": str(row.get("provider", "")),
            "model": str(row.get("model", "")),
        }

        agent = str(row["agent"])
        prior = per_agent_totals[agent]
        per_agent_totals[agent] = _Total(
            pnl=prior.pnl + float(row["pnl"]),
            return_pct=prior.return_pct + float(row["return_pct"]),
            sharpe=prior.sharpe + float(row["sharpe"]),
            max_drawdown=max(prior.max_drawdown, float(row["max_drawdown"])),
            fees=prior.fees + float(row["fees"]),
            fill_rate=prior.fill_rate + float(row["fill_rate"]),
            trade_count=prior.trade_count + int(row["trade_count"]),
            rows=prior.rows + 1,
        )
        per_agent_rows[agent] += 1
        per_type_counts[benchmark_type] += 1
        prior_type = per_type_totals[benchmark_type]
        per_type_totals[benchmark_type] = _Total(
            pnl=prior_type.pnl + float(row["pnl"]),
            return_pct=prior_type.return_pct + float(row["return_pct"]),
            sharpe=prior_type.sharpe + float(row["sharpe"]),
            max_drawdown=max(prior_type.max_drawdown, float(row["max_drawdown"])),
            fees=prior_type.fees + float(row["fees"]),
            fill_rate=prior_type.fill_rate + float(row["fill_rate"]),
            trade_count=prior_type.trade_count + int(row["trade_count"]),
            rows=prior_type.rows + 1,
        )

        all_total = _Total(
            pnl=all_total.pnl + float(row["pnl"]),
            return_pct=all_total.return_pct + float(row["return_pct"]),
            sharpe=all_total.sharpe + float(row["sharpe"]),
            max_drawdown=max(all_total.max_drawdown, float(row["max_drawdown"])),
            fees=all_total.fees + float(row["fees"]),
            fill_rate=all_total.fill_rate + float(row["fill_rate"]),
            trade_count=all_total.trade_count + int(row["trade_count"]),
            rows=all_total.rows + 1,
        )

    per_agent_summary: dict[str, Any] = {}
    for agent_name, totals in per_agent_totals.items():
        count = max(per_agent_rows[agent_name], 1)
        per_agent_summary[agent_name] = {
            "episodes": count,
            "total_pnl": round(totals.pnl, 4),
            "avg_return_pct": round(totals.return_pct / count, 4),
            "avg_sharpe": round(totals.sharpe / count, 4),
            "max_drawdown": round(totals.max_drawdown, 4),
            "fees": round(totals.fees, 4),
            "avg_fill_rate": round(totals.fill_rate / count, 4),
            "trade_count": int(totals.trade_count),
        }

    aggregate_count = max(all_total.rows, 1)
    return {
        "benchmark_types": sorted(per_type_counts.keys()),
        "per_episode": list(per_episode.values()),
        "per_agent": per_agent_summary,
        "per_type": {
            benchmark_type: {
                "rows": totals.rows,
                "total_pnl": round(totals.pnl, 4),
                "avg_return_pct": round(totals.return_pct / max(totals.rows, 1), 4),
                "avg_sharpe": round(totals.sharpe / max(totals.rows, 1), 4),
                "max_drawdown": round(totals.max_drawdown, 4),
                "fees": round(totals.fees, 4),
                "avg_fill_rate": round(totals.fill_rate / max(totals.rows, 1), 4),
                "trade_count": totals.trade_count,
            }
            for benchmark_type, totals in sorted(per_type_totals.items())
        },
        "aggregate": {
            "rows": all_total.rows,
            "total_pnl": round(all_total.pnl, 4),
            "avg_return_pct": round(all_total.return_pct / aggregate_count, 4),
            "avg_sharpe": round(all_total.sharpe / aggregate_count, 4),
            "max_drawdown": round(all_total.max_drawdown, 4),
            "fees": round(all_total.fees, 4),
            "avg_fill_rate": round(all_total.fill_rate / aggregate_count, 4),
            "trade_count": int(all_total.trade_count),
        },
    }


def write_result(
    score: float | None = None,
    *,
    rows: list[dict[str, Any]] | None = None,
    protocol: dict[str, Any] | None = None,
) -> float:
    if score is None:
        score = sum(_SCORES.values()) if _SCORES else 0.0
    score = round(float(score), 4)
    result: dict[str, Any] = {
        "score": score,
        "score_family": "predictionmarketbench_reproducible",
        "score_kind": "total_pnl",
        "score_scale": "usd_equity_delta",
        "raw_score": score,
        "tasks": dict(_SCORES),
        "benchmark_protocol": protocol if protocol is not None else _protocol_payload(rows or []),
        "rows": rows or [],
        "started_at": _STARTED_AT,
        "ended_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if _TASK_META:
        result["tasks_meta"] = {key: dict(value) for key, value in _TASK_META.items()}
    payload = json.dumps(result, indent=2)
    if _RESULT_PATH:
        target = Path(_RESULT_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, target)
    else:
        print(payload)
    return score


def load_target(path: str):
    target_path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("bench_target_simulator", target_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import target: {target_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_target_simulator"] = module
    spec.loader.exec_module(module)
    return module


def make_agent(module: Any, name: str):
    if name == "LLMAgent":
        status = get_provider_manager().get_status(force_refresh=True)
        if not status.get("ready"):
            reason = str(status.get("message", "LLM backend is not ready"))
            return None, f"LLMAgent unavailable: {reason}"
    if name == "RandomAgent":
        return module.RandomAgent(), None
    if name == "BollingerBands":
        return module.BollingerBandsAgent(), None
    try:
        return getattr(module, name)(), None
    except Exception as exc:
        if name == "LLMAgent":
            return None, f"LLMAgent unavailable: {exc}"
        return None, f"Unable to construct {name}: {exc}"


def paper_data_root(target_path: str) -> Path:
    env_dir = os.environ.get("PREDICTIONMARKET_EPISODES_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return Path(target_path).resolve().parent / PAPER_EPISODES_DIRNAME


def preflight_historical_data(root: Path, episodes: list[str]) -> None:
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise HistoricalReplayError("historical preflight requires pyarrow") from exc

    require_paper_files(root, episodes)
    errors: list[str] = []
    for episode_id in episodes:
        episode_path = root / episode_id
        expected = PAPER_ROW_COUNTS.get(episode_id)
        if expected is None:
            errors.append(f"no paper row-count manifest for {episode_id}")
            continue
        raw_orderbook = pq.ParquetFile(episode_path / "orderbook.parquet").metadata.num_rows
        raw_trades = pq.ParquetFile(episode_path / "trades.parquet").metadata.num_rows
        if raw_orderbook != expected["orderbook"]:
            errors.append(f"{episode_id} raw orderbook rows={raw_orderbook}, expected={expected['orderbook']}")
        if raw_trades != expected["trades"]:
            errors.append(f"{episode_id} raw trade rows={raw_trades}, expected={expected['trades']}")
        metadata = load_metadata(episode_path / "metadata.json")
        orderbook = load_orderbook(episode_path / "orderbook.parquet")
        trades = load_trades(episode_path / "trades.parquet")
        settlement = load_settlement(episode_path / "settlement.json")
        if not metadata or not settlement:
            errors.append(f"{episode_id} metadata or settlement is empty")
        orderbook_retention = len(orderbook) / raw_orderbook if raw_orderbook else 0.0
        if orderbook_retention < MIN_ORDERBOOK_RETENTION:
            errors.append(
                f"{episode_id} normalized orderbook rows={len(orderbook)}, raw rows={raw_orderbook}, "
                f"retention={orderbook_retention:.4%}; expected at least {MIN_ORDERBOOK_RETENTION:.0%}"
            )
        if len(trades) != raw_trades:
            errors.append(
                f"{episode_id} normalized trade rows={len(trades)}, raw rows={raw_trades}; "
                "historical replay would discard recorded trades"
            )
    if errors:
        raise HistoricalReplayError("Historical dataset preflight failed:\n- " + "\n- ".join(errors))


def _validate_metric(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def validate(
    rows: list[dict[str, Any]],
    agent_names: list[str],
    phase: str,
    *,
    expected_episodes: list[str] | None = None,
) -> list[str]:
    del phase  # kept for call-site compatibility
    errors: list[str] = []
    if not rows:
        return ["no benchmark rows produced"]

    seen_pairs = {(row["episode_id"], row["agent"]) for row in rows}
    if len(seen_pairs) != len(rows):
        errors.append("duplicate episode-agent benchmark rows")

    for row in rows:
        for key in _REQUIRED_BENCHMARK_KEYS:
            if key not in row:
                errors.append(f"missing {key} in {row.get('episode_id')}/{row.get('agent')}")
        benchmark_type = str(row.get("benchmark_type", "")).lower()
        if benchmark_type not in {"historical", "synthetic"}:
            errors.append(f"invalid benchmark_type {row.get('benchmark_type')} in {row.get('episode_id')}/{row.get('agent')}")
        for metric_key in ("pnl", "return_pct", "sharpe", "max_drawdown", "fees", "fill_rate", "trade_count"):
            if not _validate_metric(row[metric_key]):
                errors.append(f"non-finite {metric_key}={row.get(metric_key)!r} in {row.get('episode_id')}/{row.get('agent')}")
        if int(row.get("market_rows_used", 0)) <= 0:
            errors.append(f"no replay rows used for {row.get('episode_id')}/{row.get('agent')}")

    if expected_episodes is not None:
        expected = {(episode, agent) for episode in expected_episodes for agent in agent_names}
        missing = sorted(expected - seen_pairs)
        extra = sorted(seen_pairs - expected)
        if missing:
            errors.append(f"missing run rows: {missing}")
        if extra:
            errors.append(f"unexpected run rows: {extra}")

    return errors


def emit_tasks(rows: list[dict[str, Any]], phase: str = "all") -> float:
    total_pnl = 0.0
    for row in rows:
        task_id = f"{row['episode_id']}__{row['agent']}__{row.get('benchmark_type', 'historical')}"
        score = float(row["pnl"])
        total_pnl += score
        metrics = {
            key: row[key]
            for key in (
                "pnl",
                "return_pct",
                "sharpe",
                "max_drawdown",
                "fees",
                "fill_rate",
                "trade_count",
                "contracts_traded",
                "orders_placed",
                "submitted_qty",
                "rejected_orders",
                "final_equity",
                "market_rows_used",
            )
            if key in row
        }
        metrics["benchmark_type"] = row.get("benchmark_type", "historical")
        for key in (
            "decision_count",
            "agent_runtime_status",
            "llm_model_calls",
            "llm_invalid_responses",
            "llm_risk_rejected_actions",
            "llm_fallback_reason",
        ):
            if key in row:
                metrics[key] = row[key]

        log_task(
            task_id,
            score,
            summary=(
                f"{row['agent']} on {row['episode_id']} ({row.get('benchmark_type', 'historical')}): "
                f"pnl={score:.2f}, return={row['return_pct']:.2f}%, trades={row['trade_count']}"
            ),
            direction="max",
            metrics=metrics,
            data_source={"kind": "synthetic" if row.get("benchmark_type") == "synthetic" else "paper", "path": row.get("source_path")},
            sample_market=row.get("sample_market"),
            phase=phase,
        )
    return total_pnl


def load_episode_phase(
    episodes: list[str],
    phase: str,
    *,
    training: float,
    validation: float,
    test: float,
) -> list[str]:
    if phase == "full":
        return episodes
    if phase == "synthetic_only":
        return episodes
    split = split_episodes(episodes, training=training, validation=validation, test=test)
    if phase not in split:
        raise RuntimeError(f"invalid phase: {phase}")
    return split[phase]


def _summarize_llm_skip(name: str, reason: str, runtime: Any) -> None:
    print("LLM backend not ready; agent skipped:")
    print(f"Agent: {name}")
    print(f"Provider: {runtime.provider}")
    print(f"Model: {runtime.model}")
    print(f"Endpoint: {runtime.endpoint}")
    print("Status: skipped")
    print(f"Reason: {reason}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--gate", choices=["integrity"])
    parser.add_argument("--min-score", type=float)
    parser.add_argument("--agents", default=",".join(AGENTS), help="Comma-separated agents to run")
    parser.add_argument(
        "--phase",
        choices=["full", "training", "validation", "test", "synthetic_only"],
        default="full",
        help="Phase split for reproducibility studies",
    )
    parser.add_argument(
        "--training-ratio",
        type=float,
        default=float(os.environ.get("PREDICTIONMARKET_TRAINING_RATIO", "0.6")),
    )
    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=float(os.environ.get("PREDICTIONMARKET_VALIDATION_RATIO", "0.2")),
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=float(os.environ.get("PREDICTIONMARKET_TEST_RATIO", "0.2")),
    )
    args = parser.parse_args()

    agent_names = [item.strip() for item in args.agents.split(",") if item.strip()]
    module = load_target(args.target)
    root = paper_data_root(args.target)
    episodes = load_episode_phase(
        PAPER_EPISODES,
        args.phase,
        training=args.training_ratio,
        validation=args.validation_ratio,
        test=args.test_ratio,
    )

    runtime = load_runtime_config()

    if args.phase != "synthetic_only":
        try:
            preflight_historical_data(root, episodes)
        except HistoricalReplayError as exc:
            print(f"INFO: historical preflight failed ({exc}); missing data will be treated as synthetic fallback")

    phase_agents: dict[str, Any] = {}
    skipped_agents: list[dict[str, Any]] = []
    for name in agent_names:
        agent, reason = make_agent(module, name)
        if agent is None:
            skipped_agents.append({"agent": name, "reason": reason})
            if name == "LLMAgent":
                _summarize_llm_skip(name, reason, runtime)
            continue
        phase_agents[name] = agent

    if not phase_agents:
        print("BENCHMARK ERROR: no runnable agents available.", file=sys.stderr)
        for item in skipped_agents:
            print(f"- {item['agent']}: {item['reason']}", file=sys.stderr)
        return 1

    if skipped_agents:
        for item in skipped_agents:
            print(f"WARN: skipped {item['agent']} ({item['reason']})", file=sys.stderr)

    rows: list[dict[str, Any]]
    try:
        rows = run_benchmark_dataset(
            episodes=episodes,
            episodes_dir=root,
            agents=phase_agents,
            provider=runtime.provider,
            model=runtime.model,
            bankroll=BANKROLL,
            decision_cadence_seconds=DECISION_CADENCE_SECONDS,
            equity_sample_seconds=EQUITY_SAMPLE_SECONDS,
        )["rows"]
    except HistoricalReplayError as exc:
        print(f"BENCHMARK ERROR: {exc}", file=sys.stderr)
        return 2

    if args.phase == "synthetic_only":
        rows = [row for row in rows if row.get("benchmark_type") == "synthetic"]

    if not rows:
        print("BENCHMARK ERROR: benchmark produced no rows", file=sys.stderr)
        return 2

    expected_episodes = episodes if args.phase != "full" else episodes
    errors = validate(rows, list(phase_agents.keys()), phase=args.phase, expected_episodes=expected_episodes)

    llm_agent = phase_agents.get("LLMAgent")
    if llm_agent is not None:
        runner = getattr(llm_agent, "runner", None)
        cached_calls = int(getattr(runner, "cached_response_count", 0))
        live_calls = int(getattr(runner, "live_response_count", 0))
        cache_allowed = bool(getattr(getattr(runner, "config", None), "allow_cached_responses", False))
        reported_calls = sum(int(row.get("llm_model_calls", 0)) for row in rows if row.get("agent") == "LLMAgent")
        if cached_calls and not cache_allowed:
            errors.append(f"LLMAgent used {cached_calls} cached responses")
        observed_calls = live_calls + cached_calls if cache_allowed else live_calls
        if observed_calls != reported_calls:
            errors.append(
                f"LLMAgent observed responses={observed_calls} (live={live_calls}, cached={cached_calls}), "
                f"reported decisions={reported_calls}"
            )
        for row in rows:
            if row.get("agent") == "LLMAgent" and (row.get("agent_runtime_status") != "ready" or row.get("llm_fallback_reason") is not None):
                errors.append(f"LLMAgent did not remain ready: {row['episode_id']}")

    if args.gate == "integrity":
        try:
            second = run_benchmark_dataset(
                episodes=episodes,
                episodes_dir=root,
                agents=phase_agents,
                provider=runtime.provider,
                model=runtime.model,
                bankroll=BANKROLL,
                decision_cadence_seconds=DECISION_CADENCE_SECONDS,
                equity_sample_seconds=EQUITY_SAMPLE_SECONDS,
            )["rows"]
        except HistoricalReplayError as exc:
            print(f"GATE FAIL: {exc}", file=sys.stderr)
            return 1

        if args.phase == "synthetic_only":
            second = [row for row in second if row.get("benchmark_type") == "synthetic"]

        comparable = [
            {
                "episode_id": row["episode_id"],
                "agent": row["agent"],
                "benchmark_type": row["benchmark_type"],
                "pnl": row["pnl"],
                "return_pct": row["return_pct"],
                "max_drawdown": row["max_drawdown"],
                "trade_count": row["trade_count"],
                "orders_placed": row["orders_placed"],
            }
            for row in rows
        ]
        comparable_second = [
            {
                "episode_id": row["episode_id"],
                "agent": row["agent"],
                "benchmark_type": row["benchmark_type"],
                "pnl": row["pnl"],
                "return_pct": row["return_pct"],
                "max_drawdown": row["max_drawdown"],
                "trade_count": row["trade_count"],
                "orders_placed": row["orders_placed"],
            }
            for row in second
        ]
        if comparable != comparable_second:
            errors.append("benchmark output is not deterministic across repeated runs")
        if errors:
            for error in errors:
                print(f"GATE FAIL: {error}", file=sys.stderr)
            return 1
        print(f"GATE PASS: phase={args.phase} benchmark integrity checks passed")
        return 0

    if errors:
        for error in errors:
            print(f"BENCHMARK ERROR: {error}", file=sys.stderr)
        return 2

    final_score = write_result(
        emit_tasks(rows, phase=args.phase),
        rows=rows,
        protocol=_protocol_payload(rows),
    )

    if args.min_score is not None and final_score < args.min_score:
        print(f"GATE FAIL: score {final_score:.4f} below minimum {args.min_score}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
