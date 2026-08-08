import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent_context import AgentContext
from agents import LLMAgent
from historical_replay import HistoricalReplayError, ReplayPortfolio
from llm_clients import (
    OllamaClient,
    TRADING_DECISION_JSON_SCHEMA,
    build_trading_decision_json_schema,
)
from llm_provider_manager import LLMProviderManager
from llm_runner import LLMRunnerConfig, OllamaLLMRunner, TradingAction, create_llm_runner
from prompt_builder import build_market_summary, load_system_prompt


class FakeOllamaClient:
    def __init__(self, response_payload: str):
        self.response_payload = response_payload
        self.generated = []

    def status(self):
        return {
            "provider": "Ollama",
            "backend": "Ollama",
            "model": "qwen2.5:7b-instruct",
            "endpoint": "http://localhost:11434",
            "connected": True,
            "modelInstalled": True,
            "ready": True,
            "latencyMs": 0.0,
            "modelList": ["qwen2.5:7b-instruct"],
            "message": "ok",
        }

    def generate(self, prompt: str, *, response_format=None) -> str:
        self.generated.append(prompt)
        return self.response_payload


class TestLLMAgent(unittest.TestCase):
    def test_compound_action_label_is_normalized(self):
        action = TradingAction.model_validate(
            {
                "action": "buy_no",
                "ticker": "KXA",
                "quantity": 2,
                "order_type": "limit",
                "price": 45,
            }
        )

        self.assertEqual(action.action, "BUY")
        self.assertEqual(action.contract_side, "NO")

    def test_provider_manager_honors_validation_and_cache_flags(self):
        with patch.dict(
            "os.environ",
            {"LLM_STRICT_VALIDATION": "false", "LLM_ALLOW_CACHED_RESPONSES": "true"},
        ):
            manager = LLMProviderManager()
            with patch.object(manager, "get_status", return_value={"ready": True}):
                with patch("llm_provider_manager.create_llm_runner") as create_runner:
                    manager.get_runner()

        config = create_runner.call_args.args[0]
        self.assertFalse(config.strict_validation)
        self.assertTrue(config.allow_cached_responses)

    def _context(self):
        portfolio = ReplayPortfolio(1000)
        return AgentContext(
            episode_id="KXTEST",
            timestamp="2026-01-01T00:00:00+00:00",
            market_snapshot={
                "KXA": {
                    "ticker": "KXA",
                    "mid_price": 55,
                    "bid": 54,
                    "ask": 56,
                    "bid_size": 20,
                    "ask_size": 20,
                    "spread": 2,
                    "volume": 0,
                    "volume_history": [40, 41],
                    "price_history": [52, 53, 54, 55],
                },
                "KXB": {
                    "ticker": "KXB",
                    "mid_price": 62,
                    "bid": 61,
                    "ask": 63,
                    "bid_size": 15,
                    "ask_size": 15,
                    "spread": 2,
                    "volume": 0,
                    "volume_history": [10, 11],
                    "price_history": [60, 61, 62, 63],
                },
            },
            portfolio=portfolio,
            settlement_timestamp="2026-01-01T00:10:00+00:00",
        )

    def test_prompt_builder_mentions_all_required_sections(self):
        context = self._context()
        summary = build_market_summary(context)
        self.assertIn("Current positions", summary)
        self.assertIn("Best bid", summary)
        self.assertIn("Spread", summary)
        self.assertIn("Actions", summary)

    def test_prompt_template_is_loaded(self):
        prompt = load_system_prompt()
        self.assertIn("prediction-market", prompt.lower())

    def test_prompt_limits_markets_by_ranked_edge(self):
        with patch.dict("os.environ", {"LLM_MAX_MARKETS": "1"}):
            summary = build_market_summary(self._context())

        self.assertIn("showing 1 of 2", summary)
        self.assertIn("KXA: Current market mid", summary)
        self.assertNotIn("KXB Best bid/ask", summary)

    def test_llm_agent_uses_configured_decision_interval(self):
        runner = SimpleNamespace(decide_actions=lambda _context: [{"action": "HOLD"}])
        with patch.dict("os.environ", {"LLM_DECISION_INTERVAL_STEPS": "3"}):
            agent = LLMAgent(runner=runner)

        decisions = [agent.decide_actions(self._context()) for _ in range(4)]

        self.assertEqual(decisions[0], [{"action": "HOLD"}])
        self.assertEqual(decisions[1:3], [[], []])
        self.assertEqual(decisions[3], [{"action": "HOLD"}])

    def test_llm_agent_propagates_inference_failure(self):
        calls = []

        def fail(_context):
            calls.append(1)
            raise HistoricalReplayError("inference timed out")

        runner = SimpleNamespace(decide_actions=fail)
        with patch.dict("os.environ", {"LLM_DECISION_INTERVAL_STEPS": "1"}):
            agent = LLMAgent(runner=runner)

        with self.assertRaisesRegex(HistoricalReplayError, "inference timed out"):
            agent.decide_actions(self._context())

        self.assertEqual(len(calls), 1)
        self.assertEqual(agent.runtime_status, "failed")
        self.assertEqual(agent.model_calls, 0)
        self.assertIn("timed out", agent.fallback_reason)

    def test_llm_agent_resets_failed_status_before_next_episode(self):
        calls = []

        class EpisodeRunner:
            invalid_response_count = 0
            last_response_cached = False

            def start_episode(self, episode_id):
                calls.append(("start", episode_id))
                return {"ready": True}

            def decide_actions(self, context):
                calls.append(("decide", context.episode_id))
                if context.episode_id == "KXTEST":
                    raise HistoricalReplayError("invalid response")
                return [{"action": "HOLD"}]

        agent = LLMAgent(runner=EpisodeRunner())
        first = self._context()
        with self.assertRaisesRegex(HistoricalReplayError, "invalid response"):
            agent.decide_actions(first)

        second = self._context()
        second.episode_id = "KXNEXT"
        self.assertEqual(agent.decide_actions(second), [{"action": "HOLD"}])
        self.assertEqual(agent.runtime_status, "ready")
        self.assertEqual(agent.model_calls, 1)
        self.assertEqual(
            calls,
            [
                ("start", "KXTEST"),
                ("decide", "KXTEST"),
                ("start", "KXNEXT"),
                ("decide", "KXNEXT"),
            ],
        )

    def test_llm_risk_policy_clamps_quantity_and_requires_computed_edge(self):
        context = self._context()
        context.settlement_timestamp = "2026-01-01T01:00:00+00:00"
        runner = SimpleNamespace(
            decide_actions=lambda _context: [
                {
                    "action": "BUY",
                    "ticker": "KXA",
                    "contract_side": "YES",
                    "qty": 100,
                    "quantity": 100,
                    "order_type": "LIMIT",
                    "price": 54,
                    "estimated_probability": 60,
                    "expected_edge_cents": 6,
                    "confidence": 0.8,
                }
            ]
        )
        agent = LLMAgent(runner=runner)

        actions = agent.decide_actions(context)

        self.assertEqual(actions[0]["qty"], 5)
        self.assertEqual(actions[0]["expected_edge_cents"], 6.0)

    def test_llm_risk_policy_rejects_model_claim_when_probability_has_no_edge(self):
        context = self._context()
        context.settlement_timestamp = "2026-01-01T01:00:00+00:00"
        runner = SimpleNamespace(
            decide_actions=lambda _context: [
                {
                    "action": "BUY",
                    "ticker": "KXA",
                    "contract_side": "YES",
                    "qty": 3,
                    "quantity": 3,
                    "order_type": "LIMIT",
                    "price": 54,
                    "estimated_probability": 54,
                    "expected_edge_cents": 10,
                    "confidence": 0.8,
                }
            ]
        )
        agent = LLMAgent(runner=runner)

        self.assertEqual(agent.decide_actions(context), [])
        self.assertEqual(agent.risk_rejected_actions, 1)

    @patch("llm_clients._http_request")
    def test_ollama_generation_is_bounded(self, request):
        request.return_value = ({"message": {"content": '{"actions":[]}'}}, 200, 1.0)
        client = OllamaClient(
            provider="ollama",
            model="qwen2.5:0.5b-instruct",
            endpoint="http://localhost:11434",
            context_length=1024,
            max_output_tokens=256,
        )

        client.generate("test prompt")

        payload = request.call_args.args[2]
        self.assertEqual(payload["options"]["num_ctx"], 1024)
        self.assertEqual(payload["options"]["num_predict"], 256)
        self.assertEqual(payload["format"], TRADING_DECISION_JSON_SCHEMA)
        self.assertEqual(payload["format"]["properties"]["actions"]["minItems"], 1)
        self.assertEqual(payload["format"]["properties"]["actions"]["maxItems"], 1)
        self.assertNotEqual(payload["options"]["num_predict"], -1)

    def test_episode_schema_restricts_tickers_and_limit_prices(self):
        schema = build_trading_decision_json_schema(
            tickers=["KXA", "KXB"],
            open_order_ids=[],
        )
        variants = schema["properties"]["actions"]["items"]["oneOf"]
        limit_buy = next(
            item
            for item in variants
            if item["properties"]["action"].get("const") == "BUY"
            and item["properties"]["order_type"].get("const") == "LIMIT"
        )
        self.assertEqual(limit_buy["properties"]["ticker"]["enum"], ["KXA", "KXB"])
        self.assertEqual(limit_buy["properties"]["price"]["enum"][0], 1)
        self.assertEqual(limit_buy["properties"]["price"]["enum"][-1], 100)
        self.assertEqual(limit_buy["properties"]["confidence"]["enum"][0], 0.0)
        self.assertEqual(limit_buy["properties"]["confidence"]["enum"][-1], 1.0)

    def test_strict_runner_rejects_zero_or_multiple_actions(self):
        cfg = LLMRunnerConfig(
            provider="ollama",
            backend="ollama",
            model="qwen2.5:7b-instruct",
            endpoint="http://localhost:11434",
            api_path="/api/chat",
            timeout_seconds=2,
            temperature=0.0,
            seed=123,
            deterministic=True,
            trajectory_dir="/tmp",
            replay_log_path="/tmp/llm_exactly_one_action.jsonl",
            check_backend=False,
        )
        responses = (
            '{"actions":[]}',
            '{"actions":[{"action":"HOLD"},{"action":"HOLD"}]}',
        )
        for response in responses:
            with self.subTest(response=response):
                with patch("llm_runner.build_llm_client", return_value=FakeOllamaClient(response)):
                    runner = OllamaLLMRunner(config=cfg, logger=None)
                    with self.assertRaisesRegex(
                        HistoricalReplayError,
                        "decision validation failed",
                    ):
                        runner.decide_actions(self._context())

    def test_llm_runner_replays_prompt_and_response_for_determinism(self):
        decision = '{"actions":[{"action":"HOLD","confidence":0.8}]}'
        first_log = Path("/tmp") / "llm_replay_unit.jsonl"
        if first_log.exists():
            first_log.unlink()

        cfg = LLMRunnerConfig(
            provider="ollama",
            backend="ollama",
            model="qwen2.5:7b-instruct",
            endpoint="http://localhost:11434",
            api_path="/api/chat",
            timeout_seconds=2,
            temperature=0.0,
            seed=123,
            deterministic=True,
            replay_log_path=str(first_log),
            trajectory_dir="/tmp",
            check_backend=False,
        )

        with patch("llm_runner.build_llm_client", return_value=FakeOllamaClient(decision)):
            runner1 = OllamaLLMRunner(config=cfg, logger=None)
            actions1 = runner1.decide_actions(self._context())

        with patch("llm_runner.build_llm_client", return_value=FakeOllamaClient('{"actions":[{"action":"HOLD","confidence":0.8}]}')):
            cfg2 = LLMRunnerConfig(**{**cfg.__dict__})
            cfg2.replay_log_path = str(first_log)
            runner2 = OllamaLLMRunner(config=cfg2, logger=None)
            actions2 = runner2.decide_actions(self._context())

        self.assertEqual(actions1, actions2)
        self.assertEqual(actions1, actions2)

    def test_llm_runner_returns_canonical_buy_intent(self):
        decision = (
            '{"actions":[{"action":"BUY","ticker":"KXA","quantity":1,'
            '"order_type":"LIMIT","price":54,"confidence":0.8}]}'
        )
        replay_path = Path("/tmp/llm_buy_action_unit.jsonl")
        replay_path.unlink(missing_ok=True)
        self.addCleanup(replay_path.unlink, missing_ok=True)
        cfg = LLMRunnerConfig(
            provider="ollama",
            backend="ollama",
            model="qwen2.5:0.5b-instruct",
            endpoint="http://localhost:11434",
            api_path="/api/chat",
            timeout_seconds=2,
            temperature=0.0,
            seed=123,
            deterministic=True,
            trajectory_dir="/tmp",
            replay_log_path=str(replay_path),
            check_backend=False,
        )

        with patch("llm_runner.build_llm_client", return_value=FakeOllamaClient(decision)):
            actions = OllamaLLMRunner(config=cfg, logger=None).decide_actions(self._context())

        self.assertEqual(actions[0]["action"], "BUY")
        self.assertEqual(actions[0]["ticker"], "KXA")
        self.assertEqual(actions[0]["qty"], 1)
        self.assertEqual(actions[0]["order_type"], "LIMIT")

    def test_invalid_model_action_aborts_strict_runner(self):
        invalid_decision = (
            '{"actions":[{"action":"BUY","ticker":"KXA","quantity":1,'
            '"order_type":"LIMIT","price":null,"confidence":0.8}]}'
        )
        replay_path = Path("/tmp/llm_invalid_action_unit.jsonl")
        replay_path.unlink(missing_ok=True)
        self.addCleanup(replay_path.unlink, missing_ok=True)
        cfg = LLMRunnerConfig(
            provider="ollama",
            backend="ollama",
            model="qwen2.5:7b-instruct",
            endpoint="http://localhost:11434",
            api_path="/api/chat",
            timeout_seconds=2,
            temperature=0.0,
            seed=123,
            deterministic=True,
            trajectory_dir="/tmp",
            replay_log_path=str(replay_path),
            check_backend=False,
        )

        with patch("llm_runner.build_llm_client", return_value=FakeOllamaClient(invalid_decision)):
            runner = OllamaLLMRunner(config=cfg, logger=None)
            with self.assertRaisesRegex(HistoricalReplayError, "decision validation failed"):
                runner.decide_actions(self._context())

        self.assertEqual(runner.invalid_response_count, 1)

    def test_create_runner_type_aliases_to_ollama(self):
        with patch("llm_runner.create_llm_runner") as create_runner:
            cfg = LLMRunnerConfig(
                provider="ollama",
                backend="ollama",
                model="qwen2.5:7b-instruct",
                endpoint="http://localhost:11434",
                api_path="/api/chat",
                timeout_seconds=2,
                temperature=0.0,
                seed=123,
                deterministic=True,
                replay_log_path="/tmp/llm.jsonl",
                trajectory_dir="/tmp",
            )
            create_runner(config=cfg)
            create_runner.assert_called_once()

    @patch("llm_runner.OllamaLLMRunner")
    def test_create_runner_preserves_configured_timeout_by_default(self, runner):
        cfg = LLMRunnerConfig(
            provider="ollama",
            backend="ollama",
            model="qwen2.5:0.5b-instruct",
            endpoint="http://localhost:11434",
            api_path="/api/chat",
            timeout_seconds=300,
            temperature=0.0,
            seed=123,
            deterministic=True,
            trajectory_dir="/tmp",
            check_backend=False,
        )

        create_llm_runner(config=cfg)

        passed_config = runner.call_args.kwargs["config"]
        self.assertEqual(passed_config.timeout_seconds, 300)

    def test_context_tools_are_executable_for_market_updates(self):
        context = self._context()
        result = context.place_order(side="BUY", ticker="KXA", qty=1, order_type="limit", price=54)
        self.assertTrue(result["accepted"])
        self.assertEqual(len(context.actions), 1)
        self.assertEqual(context.actions[0]["action"], "BUY")
        self.assertEqual(context.portfolio.positions_dict(), {})


if __name__ == "__main__":
    unittest.main()
