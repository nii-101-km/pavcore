import unittest
from unittest.mock import Mock

from pavcore import Agent, AllowTools, Actions, ModelModule, Module, ToolModule, ReasoningRecovery, RecoveryPlan, TaskLoop
from pavcore.tools import finish_tool
from pavcore.types import AgentError, OutputLimitReached, ProviderTurn


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock(supports_reasoning_continuation=True)
        self.generate = self.model.worker_completion
        self.partial = ProviderTurn("hel", "first", "length")
        self.generate.side_effect = [self.partial, ProviderTurn("lo", "second", "stop")]

    def test_recovery_module_continues_text(self):
        agent = Agent(modules=[ModelModule(self.model), ReasoningRecovery()])
        self.assertEqual(agent.chat("test"), "hello")
        self.assertEqual(self.generate.call_args.args[0][-2]["reasoning_content"], "first")
        self.assertEqual(agent.session.read_history()[0]["response"]["reasoning_content"], "first\nsecond")

    def test_disabled(self):
        agent = Agent(modules=[ModelModule(self.model)])
        with self.assertRaises(OutputLimitReached):
            agent.chat("test")
        self.assertEqual(self.generate.call_count, 1)
        self.assertFalse(agent.session.read_history())

    def test_duplicate_strategies_rejected(self):
        from pavcore import KernelError
        with self.assertRaises(KernelError):
            Agent(modules=[ReasoningRecovery(), ReasoningRecovery()])

    def test_custom_strategy(self):
        strategy = Module()
        strategy.name = "recovery"
        strategy.plan = Mock()
        strategy.plan.return_value = RecoveryPlan((dict(role="user", content="Start again"),))
        self.assertEqual(Agent(modules=[ModelModule(self.model), strategy]).chat("test"), "lo")
        self.assertEqual(self.generate.call_args.args[0][-1]["content"], "Start again")

    def test_second_limit_never_commits(self):
        self.generate.side_effect = [self.partial, self.partial]
        agent = Agent(modules=[ModelModule(self.model), ReasoningRecovery()])
        with self.assertRaises(OutputLimitReached):
            agent.chat("test")
        self.assertEqual(self.generate.call_count, 2)
        self.assertFalse(agent.session.read_history())

    def test_truncated_function_call_never_reaches_strategy(self):
        self.partial.tool_calls = [{"type": "function"}]
        strategy = Module()
        strategy.name = "recovery"
        strategy.plan = Mock()
        with self.assertRaises(OutputLimitReached):
            Agent(modules=[ModelModule(self.model), strategy]).chat("test")
        strategy.plan.assert_not_called()

    def test_strategy_cannot_rewrite_action(self):
        strategy = Module()
        strategy.name = "recovery"
        strategy.plan = Mock()
        strategy.plan.return_value = RecoveryPlan((), lambda _: ProviderTurn(
            '{"action":"finish","summary":"rewritten"}', "", "stop"))
        agent = Agent(modules=[ModelModule(self.model), strategy, TaskLoop(),
                               ToolModule("ops", [finish_tool()]), Actions(AllowTools("finish"))])
        with self.assertRaisesRegex(AgentError, "Invalid recovery"):
            agent.chat("test")
        self.assertFalse(agent.session.read_history())
