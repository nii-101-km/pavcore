from pavcore import ModelModule, Actions, ToolModule, Session
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from jsonschema import ValidationError
from pavcore.adapters.json_storage import JsonStorage
from pavcore.types import AgentError, ProviderTurn
from pavcore.tools import Control, Outcome
from pavcore.tools import TEXT, declare
from pavcore import Agent, AllowTools, TaskLoop, allow_all, deny_all


class PermissionTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.worker_completion.return_value = ProviderTurn(
            '{"action":"echo","text":"original"}', "", "stop")
        self.handler = Mock(return_value=Outcome(
            {"ok": True}, controls=(Control("stop", "done", finished=True),)))
        self.tool = declare("echo", "Echo text", {"text": TEXT}, ("text",), self.handler)

    def agent(self, *, policy=None, storage=None):
        return Agent(modules=[ModelModule(self.model), TaskLoop(), ToolModule("ops", [self.tool]),
                              Actions(policy), Session(storage=storage)])

    def test_denial_precedes_pending(self):
        for policy in (None, deny_all, AllowTools("other"), lambda a: 1, lambda a: "yes"):
            with self.subTest(policy=policy):
                agent = self.agent(policy=policy)
                with self.assertRaisesRegex(AgentError, "not permitted"):
                    agent.chat("go")
                self.assertIsNone(agent.session.state["pending"])
                self.assertEqual(agent.session.state["turn_id"], 1)
                record, = agent.session.read_history()
                self.assertIsNone(record["action"])
                self.assertIsNone(record["response"])
                self.assertNotIn("original", str(record))
                self.assertEqual(record["result"]["value"], {
                    "tool": "echo", "error": "Tool not permitted", "executed": False})
        self.handler.assert_not_called()

    def test_registered_tools_require_approval_on_each_call(self):
        policy = Mock(side_effect=[True, False])
        agent = self.agent(policy=policy)
        self.assertEqual(agent.chat("go"), "done")
        with self.assertRaises(AgentError):
            agent.chat("again")
        self.assertEqual(policy.call_count, 2)
        self.assertEqual(agent.session.read_history()[-1]["user"], "again")
        self.handler.assert_called_once()

    def test_denial_after_success_survives_restart(self):
        self.handler.return_value = Outcome({"ok": True})
        self.model.worker_completion.side_effect = [
            ProviderTurn('{"action":"echo","text":"ok"}', "", "stop"),
            ProviderTurn('{"action":"echo","text":"private"}', "hidden", "stop")]
        with TemporaryDirectory() as root:
            agent = self.agent(policy=Mock(side_effect=[True, False]), storage=JsonStorage(root))
            with self.assertRaisesRegex(AgentError, "not permitted"):
                agent.chat("go")
            agent.close()
            restored = self.agent(storage=JsonStorage(root))
            first, denied = restored.session.read_history()
            self.assertEqual(first["result"]["value"], {"ok": True})
            self.assertIsNone(denied["user"])
            self.assertIn("Tool not permitted", denied["messages"][0]["content"])
            self.assertNotIn("private", str(denied))
            self.assertNotIn("hidden", str(denied))
            self.handler.assert_called_once()
            restored.close()

    def test_builtin_policies(self):
        for policy in (AllowTools("echo"), allow_all):
            self.assertEqual(self.agent(policy=policy).chat("go"), "done")
        with self.assertRaises(TypeError):
            Actions("echo")

    def test_action_is_detached(self):
        def approve(action):
            self.assertEqual(action, {"action": "echo", "text": "original"})
            action["text"] = "modified"
            return True

        agent = self.agent(policy=approve)
        agent.chat("go")
        self.assertEqual(self.handler.call_args.args[0]["text"], "original")
        self.assertEqual(agent.session.state["history"][0]["action"]["text"], "original")

    def test_policy_failure_does_not_dispatch(self):
        policy = Mock(side_effect=RuntimeError("unavailable"))
        agent = self.agent(policy=policy)
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            agent.chat("go")
        self.assertIsNone(agent.session.state["pending"])
        self.handler.assert_not_called()

    def test_invalid_input_never_reaches_policy(self):
        policy = Mock(return_value=True)
        self.model.worker_completion.return_value = ProviderTurn('{"action":"echo"}', "", "stop")
        with self.assertRaises(ValidationError):
            self.agent(policy=policy).chat("go")
        policy.assert_not_called()
        self.handler.assert_not_called()
