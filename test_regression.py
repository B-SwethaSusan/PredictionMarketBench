import unittest
import tempfile
from pathlib import Path
from collections import deque
from unittest.mock import patch

from agent_context import AgentContext
from agents import BollingerBandsAgent, RandomAgent
from historical_replay import (
    ReplayPortfolio,
    _market_fill,
    _normalize_book_row,
    _process_resting_orders,
    calculate_fee,
    run_benchmark_dataset,
    run_episode_agent_synthetic,
    _run_episode_core,
)
from run_bench import _protocol_payload


class ReplayRegressionTests(unittest.TestCase):
    def test_one_sided_orderbook_rows_are_retained_with_derived_depth(self):
        row = _normalize_book_row(
            {
                "ts": "2026-01-01T00:00:00+00:00",
                "sequence_id": 1,
                "ticker": "AAA",
                "yes_bids": [{"price_cents": 40, "size": 7}],
                "no_bids": [],
            },
            0,
        )

        self.assertIsNotNone(row)
        self.assertEqual(row["bid"], 40)
        self.assertEqual(row["ask"], 0)
        self.assertEqual(row["mid_price"], 0)
        self.assertEqual(row["no_asks"], [{"price": 60.0, "size": 7.0}])

        no_only = _normalize_book_row(
            {
                "ts": "2026-01-01T00:00:00+00:00",
                "sequence_id": 2,
                "ticker": "BBB",
                "yes_bids": [],
                "no_bids": [{"price_cents": 98, "size": 9}],
            },
            1,
        )
        self.assertIsNotNone(no_only)
        self.assertEqual(no_only["bid"], 0)
        self.assertEqual(no_only["ask"], 2)
        self.assertEqual(no_only["yes_asks"], [{"price": 2.0, "size": 9.0}])

    def test_qwen_context_default_prevents_prompt_truncation(self):
        import json
        import llm_config

        payload = json.loads(Path("llm_config.json").read_text(encoding="utf-8"))
        self.assertEqual(llm_config.DEFAULT_CONTEXT_LENGTH, 4096)
        self.assertEqual(payload["runtime"]["context_length"], 4096)

    def test_replay_calls_agent_on_orderbook_events_at_elapsed_cadence(self):
        class CountingAgent:
            name = "CountingAgent"

            def __init__(self):
                self.timestamps = []

            def decide_actions(self, context):
                self.timestamps.append(context.timestamp)
                return []

        def book(second):
            return {
                "timestamp": f"2026-01-01T00:{second // 60:02d}:{second % 60:02d}+00:00",
                "sequence_id": second,
                "ticker": "AAA",
                "mid_price": 50.0,
                "bid": 49.0,
                "ask": 51.0,
                "spread": 2.0,
                "bid_size": 10.0,
                "ask_size": 10.0,
                "yes_bids": [{"price": 49.0, "size": 10.0}],
                "yes_asks": [{"price": 51.0, "size": 10.0}],
                "no_bids": [{"price": 49.0, "size": 10.0}],
                "no_asks": [{"price": 51.0, "size": 10.0}],
            }

        agent = CountingAgent()
        result = _run_episode_core(
            episode_id="CADENCE",
            benchmark_type="synthetic",
            metadata={"start_ts": "2026-01-01T00:00:00+00:00"},
            orderbook=[book(second) for second in (0, 100, 299, 300, 301, 600)],
            trades=[],
            bankroll=1000,
            agent=agent,
            settlement_price={"AAA": 100.0},
            settlement_timestamp="2026-01-01T00:11:40+00:00",
            source_path="unit-test",
            decision_cadence_seconds=300,
            equity_sample_seconds=60,
        )

        self.assertEqual(result["decision_count"], 3)
        self.assertEqual(len(agent.timestamps), 3)
        self.assertGreater(len(result["equity_history"]), result["decision_count"])

    def test_contract_prices_and_fees_use_dollar_units(self):
        portfolio = ReplayPortfolio(1000)
        fee = calculate_fee(25, 1, "market")

        self.assertAlmostEqual(fee, 0.02)
        self.assertTrue(portfolio.add_fill("AAA", 1, 25, fee, 1, "market"))
        self.assertAlmostEqual(portfolio.cash, 999.73)
        self.assertAlmostEqual(portfolio.equity_mark({"AAA": 25}), 999.98)

    def test_market_fill_updates_order_and_fill_counters(self):
        portfolio = ReplayPortfolio(1000)
        _market_fill(
            portfolio,
            "AAA",
            "BUY",
            2,
            {"ask": 40, "ask_size": 10, "bid": 39, "bid_size": 10},
            1,
        )

        self.assertEqual(portfolio.order_count, 1)
        self.assertEqual(portfolio.submitted_qty, 2)
        self.assertEqual(portfolio.filled_qty, 2)

    def test_market_fill_walks_full_visible_depth(self):
        portfolio = ReplayPortfolio(1000)
        filled = _market_fill(
            portfolio,
            "AAA",
            "BUY",
            3,
            {
                "ask": 40,
                "ask_size": 1,
                "bid": 39,
                "bid_size": 10,
                "yes_asks": [
                    {"price": 40, "size": 1},
                    {"price": 41, "size": 2},
                ],
            },
            1,
        )

        self.assertEqual(filled, 3)
        self.assertEqual(portfolio.filled_qty, 3)
        self.assertEqual(len(portfolio.trades), 2)
        self.assertAlmostEqual(portfolio.fees_paid, 0.06)

    def test_trade_only_queue_consumes_displayed_volume_before_agent(self):
        portfolio = ReplayPortfolio(1000)
        row = {
            "bid": 40,
            "ask": 42,
            "bid_size": 10,
            "ask_size": 8,
            "yes_bids": [{"price": 40, "size": 10}],
            "no_bids": [{"price": 58, "size": 8}],
        }
        portfolio.place_order(
            ticker="AAA",
            side="BUY",
            qty=2,
            order_type="limit",
            price=40,
            step=1,
            orderbook_row=row,
        )

        _process_resting_orders(
            portfolio,
            "AAA",
            row,
            [{"ticker": "AAA", "side": "NO", "price": 60, "qty": 12}],
            2,
        )

        self.assertEqual(portfolio.filled_qty, 2)
        self.assertEqual(portfolio.submitted_qty, 2)
        self.assertEqual(portfolio.pending_orders_for_ticker("AAA"), [])
        self.assertAlmostEqual(portfolio.fees_paid, 0.01)

    def test_ticker_state_is_isolated_between_tickers(self):
        portfolio = ReplayPortfolio(1000)
        portfolio.update_market_state("AAA", 52.0, 10)
        portfolio.update_market_state("BBB", 48.0, 20)
        portfolio.update_market_state("AAA", 53.0, 11)

        aaa = portfolio.states["AAA"]
        bbb = portfolio.states["BBB"]

        self.assertEqual(len(aaa.price_history), 2)
        self.assertEqual(len(bbb.price_history), 1)
        self.assertEqual(float(aaa.price_history[-1]), 53.0)
        self.assertEqual(float(bbb.price_history[-1]), 48.0)

    def test_rolling_window_state_is_ticker_isolated(self):
        agent = BollingerBandsAgent(window=5, position_cap=10, order_qty=1)
        portfolio = ReplayPortfolio(1000)

        first_context = AgentContext(
            episode_id="ISO-TEST",
            timestamp="2026-01-01T00:00:00+00:00",
            market_snapshot={
                "AAPL": {
                    "ticker": "AAPL",
                    "mid_price": 50,
                    "bid": 49,
                    "ask": 51,
                    "bid_size": 100,
                    "ask_size": 100,
                    "spread": 2,
                    "volume": 0,
                    "price_history": [],
                    "volume_history": [],
                },
                "AMZN": {
                    "ticker": "AMZN",
                    "mid_price": 60,
                    "bid": 59,
                    "ask": 61,
                    "bid_size": 100,
                    "ask_size": 100,
                    "spread": 2,
                    "volume": 0,
                    "price_history": [],
                    "volume_history": [],
                },
            },
            portfolio=portfolio,
            settlement_timestamp="2026-01-01T01:00:00+00:00",
        )
        agent.decide_actions(first_context)

        second_context = AgentContext(
            episode_id="ISO-TEST",
            timestamp="2026-01-01T00:01:00+00:00",
            market_snapshot={
                "AAPL": {
                    "ticker": "AAPL",
                    "mid_price": 52,
                    "bid": 51,
                    "ask": 53,
                    "bid_size": 100,
                    "ask_size": 100,
                    "spread": 2,
                    "volume": 0,
                    "price_history": [50],
                    "volume_history": [0],
                },
                "AMZN": {
                    "ticker": "AMZN",
                    "mid_price": 57,
                    "bid": 56,
                    "ask": 58,
                    "bid_size": 100,
                    "ask_size": 100,
                    "spread": 2,
                    "volume": 0,
                    "price_history": [60],
                    "volume_history": [0],
                },
            },
            portfolio=portfolio,
            settlement_timestamp="2026-01-01T01:00:00+00:00",
        )
        agent.decide_actions(second_context)

        self.assertEqual(list(agent._state("AAPL").prices), [50, 52])
        self.assertEqual(list(agent._state("AMZN").prices), [60, 57])

    def test_bollinger_uses_isolated_history_and_can_emit_trade(self):
        agent = BollingerBandsAgent(window=5, order_qty=1, position_cap=10, k=2.0)
        for price in [50, 50, 50, 50]:
            agent._state("AAA").prices.append(price)

        portfolio = ReplayPortfolio(1000)
        context = AgentContext(
            episode_id="BOLL-TEST",
            timestamp="2026-01-01T00:00:00+00:00",
            market_snapshot={
                "AAA": {
                    "ticker": "AAA",
                    "mid_price": 45.0,
                    "bid": 44.5,
                    "ask": 45.5,
                    "bid_size": 100,
                    "ask_size": 100,
                    "spread": 2,
                    "volume": 0,
                    "price_history": [50, 50, 50, 50],
                    "volume_history": [0, 0, 0, 0, 0],
                }
            },
            portfolio=portfolio,
            settlement_timestamp="2026-01-01T01:00:00+00:00",
        )
        actions = agent.decide_actions(context)

        self.assertTrue(any(action.get("action") == "BUY" for action in actions))
        self.assertEqual(actions[0].get("ticker"), "AAA")

    def test_replay_determinism_with_fixed_seed(self):
        config = {
            "max_steps": 6,
            "synthetic_steps": 24,
            "seed": "deterministic-test",
        }

        row_1 = run_episode_agent_synthetic(
            episode_id="SYNTH-DETER",
            agent=RandomAgent(seed=11),
            bankroll=500,
            max_steps=config["max_steps"],
            synthetic_steps=config["synthetic_steps"],
            seed=config["seed"],
            provider="ollama",
            model="qwen2.5:7b-instruct",
        )

        row_2 = run_episode_agent_synthetic(
            episode_id="SYNTH-DETER",
            agent=RandomAgent(seed=11),
            bankroll=500,
            max_steps=config["max_steps"],
            synthetic_steps=config["synthetic_steps"],
            seed=config["seed"],
            provider="ollama",
            model="qwen2.5:7b-instruct",
        )

        compare_keys = [
            "benchmark_type",
            "provider",
            "model",
            "pnl",
            "return_pct",
            "sharpe",
            "max_dd",
            "fees",
            "fill_rate",
            "trade_count",
            "orders_placed",
            "rejected_orders",
            "market_rows_used",
            "decision_count",
            "signals",
            "equity_history",
        ]
        for key in compare_keys:
            self.assertEqual(row_1[key], row_2[key])

    def test_run_benchmark_dataset_marks_synthetic_and_includes_provider_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            episodes = ["KXNOEXIST-26"]
            rows = run_benchmark_dataset(
                episodes=episodes,
                episodes_dir=Path(tmp),
                agents={
                    "RandomAgent": RandomAgent(seed=1),
                    "BollingerBands": BollingerBandsAgent(),
                },
                bankroll=1000,
                provider="ollama",
                model="qwen2.5:7b-instruct",
                max_steps=4,
                synthetic_steps=8,
            )["rows"]

            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["benchmark_type"], "synthetic")
                self.assertEqual(row["provider"], "ollama")
                self.assertEqual(row["model"], "qwen2.5:7b-instruct")
                self.assertIn(row["agent"], ("RandomAgent", "BollingerBands"))

    def test_protocol_payload_reports_episode_agent_aggregate_totals(self):
        rows = [
            {
                "episode_id": "E1",
                "agent": "RandomAgent",
                "benchmark_type": "historical",
                "provider": "ollama",
                "model": "qwen2.5:7b-instruct",
                "pnl": 10.0,
                "return_pct": 1.0,
                "sharpe": 1.5,
                "max_drawdown": 5.0,
                "fees": 1.0,
                "fill_rate": 50.0,
                "trade_count": 1,
            },
            {
                "episode_id": "E1",
                "agent": "BollingerBands",
                "benchmark_type": "historical",
                "provider": "ollama",
                "model": "qwen2.5:7b-instruct",
                "pnl": -4.0,
                "return_pct": -0.4,
                "sharpe": 0.2,
                "max_drawdown": 8.0,
                "fees": 0.8,
                "fill_rate": 60.0,
                "trade_count": 2,
            },
            {
                "episode_id": "E2",
                "agent": "RandomAgent",
                "benchmark_type": "synthetic",
                "provider": "ollama",
                "model": "qwen2.5:7b-instruct",
                "pnl": 2.0,
                "return_pct": 0.2,
                "sharpe": 0.5,
                "max_drawdown": 2.0,
                "fees": 0.2,
                "fill_rate": 95.0,
                "trade_count": 1,
            },
        ]
        protocol = _protocol_payload(rows)
        self.assertEqual(protocol["benchmark_types"], ["historical", "synthetic"])
        self.assertEqual(protocol["aggregate"]["rows"], 3)
        self.assertAlmostEqual(protocol["aggregate"]["total_pnl"], 8.0)
        self.assertAlmostEqual(protocol["aggregate"]["avg_return_pct"], 0.2667, places=3)
        self.assertAlmostEqual(protocol["aggregate"]["max_drawdown"], 8.0)
        random_totals = protocol["per_agent"]["RandomAgent"]
        bollinger_totals = protocol["per_agent"]["BollingerBands"]
        self.assertEqual(random_totals["episodes"], 2)
        self.assertEqual(random_totals["trade_count"], 2)
        self.assertAlmostEqual(random_totals["avg_fill_rate"], 72.5)
        self.assertEqual(bollinger_totals["trade_count"], 2)
        per_episode = {(entry["episode_id"], entry["benchmark_type"]): entry for entry in protocol["per_episode"]}
        self.assertEqual(per_episode[("E1", "historical")]["agent_count"], 2)
        self.assertEqual(per_episode[("E2", "synthetic")]["agent_count"], 1)

    @patch("app._llm_status", return_value={
        "provider": "ollama",
        "model": "qwen2.5:7b-instruct",
        "ready": False,
        "message": "unavailable",
        "backend": "ollama",
        "endpoint": "http://localhost:11434",
        "connected": False,
    })
    def test_context_builder_avoids_hard_failing_on_unready_llm_status(self, _mock):
        from app import _build_agents

        agents, skipped = _build_agents(["LLMAgent", "BollingerBands"])
        agent_names = [name for name, *_ in agents]
        skipped_names = {item["agent"] for item in skipped}

        self.assertNotIn("LLMAgent", agent_names)
        self.assertIn("LLMAgent", skipped_names)
        self.assertIn("BollingerBands", agent_names)


def test_suite():
    return unittest.defaultTestLoader.loadTestsFromTestCase(ReplayRegressionTests)


if __name__ == "__main__":
    unittest.main()
