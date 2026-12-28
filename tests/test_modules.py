import unittest
from unittest.mock import Mock

from pavcore import (Actions, Agent, AllowTools, ChatLoop, ExecutionLimits, FullContext, KernelError,
                     Message, ModelModule, Module, ReasoningRecovery, Reply, TaskLoop, ToolModule)
from pavcore.tools import Outcome, declare, finish_tool
from pavcore.types import ProviderTurn, StepLimitReached, ToolDenied


class ModulesTests(unittest.TestCase):
    def test_local_loop_without_tools_or_model(self):
        class Local(Module):
            name = "loop"

            def on_event(self, event):
                if isinstance(event, Message):
                    return Reply(event.text.upper())

        with Agent(modules=[Local()]) as agent:
            for name in ("model", "actions", "recovery", "limits"):
                self.assertNotIn(name, agent.modules)
            self.assertEqual(agent.chat("hello"), "HELLO")

    def test_tool_modules_and_observer(self):
        calls = []

        class Audit(Module):
            name = "audit"
            requires = ("loop",)

            def on_event(self, event):
                calls.append(type(event).__name__)

        def ping(args, ctx):
            calls.append("ping")
            return Outcome({"ok": True})

        model = Mock()
        model.worker_completion.side_effect = [
            ProviderTurn('{"action":"ping"}', "", "stop"),
            ProviderTurn('{"action":"finish","summary":"ok"}', "", "stop")]
        with Agent(modules=[Audit(), TaskLoop(), ModelModule(model), FullContext(), ReasoningRecovery(),
                            ToolModule("network", [declare("ping", "Ping", {}, (), ping)]),
                            ToolModule("completion", [finish_tool()]), ExecutionLimits(5),
                            Actions(AllowTools("ping", "finish"))]) as agent:
            self.assertEqual(agent.chat("go"), "ok")
        self.assertEqual(calls.count("ping"), 1)
        self.assertEqual(calls.count("Invoke"), 2)
        self.assertEqual(calls.count("Result"), 2)
        self.assertEqual(calls[-1], "Reply")

    def test_explicit_module_default_denial(self):
        model = Mock()
        model.worker_completion.return_value = ProviderTurn('{"action":"finish","summary":"ok"}', "", "stop")
        with Agent(modules=[ModelModule(model), TaskLoop(), Actions(), ToolModule("completion", [finish_tool()])]) as agent:
            with self.assertRaises(ToolDenied):
                agent.chat("go")
            self.assertFalse(agent.session.state["history"][0]["result"]["value"]["executed"])

    def test_budget_optional_and_resets(self):
        model = Mock()
        model.worker_completion.return_value = ProviderTurn("ok", "", "stop")
        with Agent(modules=[ModelModule(model), ChatLoop(), ExecutionLimits(2)]) as agent:
            for _ in range(2):
                self.assertEqual(agent.chat("question"), "ok")
        with Agent(modules=[ChatLoop(), ModelModule(model), ExecutionLimits(1)]) as agent:
            with self.assertRaises(StepLimitReached):
                agent.chat("question")
        with Agent(modules=[ModelModule(model)]) as agent:
            self.assertNotIn("limits", agent.modules)
            self.assertEqual(agent.chat("question"), "ok")

    def test_invalid_assemblies(self):
        for parts in ([ChatLoop(), TaskLoop()], [TaskLoop()], [FullContext(), FullContext()]):
            with self.assertRaises(KernelError):
                Agent(modules=parts)
