from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class TrajectoryLogger:
    def __init__(self, output_dir: str | Path = "trajectories", checkpoint_interval: int = 50):
        self.output_dir = Path(output_dir)
        self.checkpoint_interval = int(checkpoint_interval)
        self.records: list[dict[str, Any]] = []
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def log_decision(
        self,
        *,
        episode_id: str,
        step_index: int,
        timestamp: str,
        market_summary: str,
        tool_calls: list[dict[str, Any]],
        tool_outputs: list[dict[str, Any]],
        portfolio: dict[str, Any],
        actions: list[dict[str, Any]],
        latency_ms: float | None = None,
    ) -> None:
        record = {
            "episode_id": episode_id,
            "step_index": step_index,
            "timestamp": timestamp,
            "market_summary": market_summary,
            "tool_calls": tool_calls,
            "tool_outputs": tool_outputs,
            "portfolio": portfolio,
            "actions": actions,
            "latency_ms": latency_ms,
        }
        self.records.append(record)
        if self.checkpoint_interval > 0 and len(self.records) % self.checkpoint_interval == 0:
            self.checkpoint(episode_id, len(self.records))

    def checkpoint(self, episode_id: str, count: int | None = None) -> Path:
        suffix = count if count is not None else len(self.records)
        path = self.output_dir / f"{episode_id}_checkpoint_{suffix:05d}.json"
        path.write_text(json.dumps(self.records, indent=2, default=str), encoding="utf-8")
        return path

    def finalize(self, episode_id: str) -> Path:
        path = self.output_dir / f"{episode_id}_trajectory.json"
        path.write_text(json.dumps(self.records, indent=2, default=str), encoding="utf-8")
        return path
