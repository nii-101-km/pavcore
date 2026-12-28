import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from jsonschema import Draft202012Validator, SchemaError, ValidationError
from jsonschema.exceptions import UnknownType
from pavcore import Actions, Agent, ModelModule, TaskLoop, ToolModule, allow_all
from pavcore.adapters.json_storage import JsonStorage
from pavcore.kernel import KernelError
from pavcore.loops import Invoke
from pavcore.model_backend import WorkerStreamInterrupted
from pavcore.tools import TEXT, Outcome, Tool, TurnView, declare, finish_tool
from pavcore.types import AgentError, ModelActionError, ProviderTurn, ToolDenied

BAD_SCHEMA = '{"action":"echo"}'
BAD_UNKNOWN = '{"action":"missing"}'
ECHO = '{"action":"echo","text":"abc"}'
FINISH = '{"action":"finish","summary":"ok"}'


class Script:
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.calls = []

    def worker_completion(self, messages, **options):
        self.calls.append((messages, options))
        return ProviderTurn(next(self.answers), "", "stop")


class RejectedActionsTests(unittest.TestCase):
    def setUp(self):
        self.effects = []

        def echo(args, ctx):
            self.effects.append(args["text"])
            return Outcome({"echo": args["text"]})

        self.echo = declare("echo", "Echo", {"text": TEXT}, ("text",), echo)
        self.finish = finish_tool()

    def agent(self, *answers, policy=None, recover=False):
        return Agent(modules=[
            ModelModule(Script(*answers)), TaskLoop(),
            Actions(policy if policy is not None else allow_all, recover_invalid_actions=recover),
            ToolModule("ops", [self.echo, self.finish])])

    # -- direct-drive helpers -------------------------------------------------
    def drive(self, agent, content, *, cancelled=None, policy=None):
        """Set up session state as Generation would, without going through chat()."""
        session = agent.session
        session.incoming = "go"
        session.response = ProviderTurn(content, "", "stop")
        session.view = agent.modules["actions"].prepare(True, [], {})
        session.cancelled = cancelled
        session.observe = Mock()
        return session

    # -- recovery (recover_invalid_actions=True) ------------------------------
    def test_schema_error_commits_and_recovers(self):
        policy = Mock(return_value=True)
        with self.agent(BAD_SCHEMA, ECHO, FINISH, policy=policy, recover=True) as agent:
            self.assertEqual(agent.chat("work"), "ok")
            history = agent.session.read_history()
            self.assertEqual(len(history), 4)  # 3 actions + final Reply turn
            self.assertEqual(history[0]["result"]["value"]["error"], "invalid_arguments")
            self.assertFalse(history[0]["result"]["finished"])
            self.assertEqual(history[0]["action"], {"action": "echo"})
            self.assertIsNone(agent.session.state["pending"])
            self.assertEqual(agent.session.state["turn_id"], 4)
        self.assertEqual(self.effects, ["abc"])
        self.assertEqual(policy.call_count, 2)  # only the two valid actions

    def test_unavailable_action_commits_and_recovers(self):
        with self.agent(BAD_UNKNOWN, FINISH, recover=True) as agent:
            self.assertEqual(agent.chat("work"), "ok")
            history = agent.session.read_history()
            self.assertEqual(history[0]["result"]["value"]["error"], "invalid_action")
            self.assertFalse(history[0]["result"]["finished"])
            self.assertIsNone(agent.session.state["pending"])
        self.assertEqual(self.effects, [])

    def test_reject_survives_restart(self):
        from pavcore import Session
        with TemporaryDirectory() as root:
            def stored(*answers):
                return Agent(modules=[ModelModule(Script(*answers)), TaskLoop(),
                                      Actions(allow_all, recover_invalid_actions=True),
                                      ToolModule("ops", [self.echo, self.finish]),
                                      Session(storage=JsonStorage(root))])
            with stored(BAD_SCHEMA, FINISH) as agent:
                self.assertEqual(agent.chat("work"), "ok")
            with stored(FINISH) as restored:
                history = restored.session.read_history()
                self.assertEqual(history[0]["result"]["value"]["error"], "invalid_arguments")
                self.assertIsNone(restored.session.state["pending"])

    def test_reject_detaches_action(self):
        with self.agent() as agent:
            session = self.drive(agent, ECHO)
            action = {"action": "echo", "text": "abc"}
            agent.modules["actions"].reject(action, "invalid_action", "nope")
            action["text"] = "mutated"
            self.assertEqual(session.read_history()[0]["action"]["text"], "abc")

    def test_reject_never_calls_policy_or_handler(self):
        policy = Mock(return_value=True)
        handler = Mock(return_value=Outcome({"ok": True}))
        tool = declare("echo", "Echo", {"text": TEXT}, ("text",), handler)
        with Agent(modules=[ModelModule(Script()), TaskLoop(), Actions(policy),
                            ToolModule("ops", [tool, self.finish])]) as agent:
            self.drive(agent, ECHO)
            agent.modules["actions"].reject({"action": "echo", "text": "abc"}, "invalid_action", "nope")
        policy.assert_not_called()
        handler.assert_not_called()

    def test_reject_notification_and_reset(self):
        with self.agent() as agent:
            session = self.drive(agent, ECHO)
            result = agent.modules["actions"].reject({"action": "echo", "text": "abc"}, "invalid_action", "nope")
            self.assertEqual(result.value["error"], "invalid_action")
            self.assertFalse(result.finished)
            self.assertEqual(session.observe.call_count, 1)
            event, data = session.observe.call_args.args
            self.assertEqual(event, "action_completed")
            self.assertEqual(data["action"], "echo")
            self.assertEqual(data["call"], {"action": "echo", "text": "abc"})
            self.assertIsNone(session.incoming)
            self.assertIsNone(session.response)
            self.assertIsNone(session.view)

    def test_nested_validation_error_keeps_pending(self):
        def inner(args, ctx):
            return Outcome({"inner": args["text"]})
        inner_tool = declare("inner", "Inner", {"text": TEXT}, ("text",), inner, programmatic=True)
        def outer(args, ctx):
            return Outcome({"outer": ctx.call_tool({"action": "inner"})})  # missing text
        outer_tool = declare("outer", "Outer", {}, (), outer, accepts_tool_calls=True)
        for recover in (False, True):
            with self.subTest(recover=recover):
                with Agent(modules=[ModelModule(Script('{"action":"outer"}')), TaskLoop(),
                                    Actions(allow_all, recover_invalid_actions=recover),
                                    ToolModule("ops", [inner_tool, outer_tool, self.finish])]) as agent:
                    with self.assertRaises(ValidationError):
                        agent.chat("work")
                    self.assertEqual(agent.session.state["pending"], {"action": "outer"})
                    self.assertEqual(agent.session.state["history"], [])  # read_history() refuses while pending

    # -- default compatibility -------------------------------------------------
    def test_default_preserves_validation_error(self):
        policy = Mock(return_value=True)
        with self.agent(BAD_SCHEMA, policy=policy) as agent:
            with self.assertRaises(ValidationError):
                agent.chat("work")
            self.assertEqual(agent.session.read_history(), [])
        policy.assert_not_called()

    def test_default_preserves_unavailable_agent_error(self):
        with self.agent(BAD_UNKNOWN) as agent:
            with self.assertRaises(AgentError):
                agent.chat("work")
            self.assertEqual(agent.session.read_history(), [])

    def test_recover_flag_must_be_bool(self):
        with self.assertRaises(TypeError):
            Actions(recover_invalid_actions="yes")

    # -- guards and correspondence --------------------------------------------
    def test_reject_guards(self):
        with self.agent() as agent:
            actions = agent.modules["actions"]
            session = agent.session
            session.response = session.view = None  # absent before Begin
            with self.assertRaises(AgentError):  # no response/view yet
                actions.reject({"action": "echo"}, "invalid_action", "nope")
            session = self.drive(agent, ECHO)
            session._state["pending"] = {"action": "echo"}
            with self.assertRaises(AgentError):
                actions.reject({"action": "echo", "text": "abc"}, "invalid_action", "nope")
            session._state["pending"] = None
            session.view = None
            with self.assertRaises(KernelError):
                actions.reject({"action": "echo", "text": "abc"}, "invalid_action", "nope")
            self.assertEqual(session.read_history(), [])

    def test_reject_action_must_match_response(self):
        with self.agent() as agent:
            session = self.drive(agent, ECHO)
            with self.assertRaises(AgentError):
                agent.modules["actions"].reject({"action": "echo", "text": "abd"}, "invalid_action", "nope")
            # Strict typing: True is not 1.
            session.response = ProviderTurn('{"action":"echo","flag":true}', "", "stop")
            with self.assertRaises(AgentError):
                agent.modules["actions"].reject({"action": "echo", "flag": 1}, "invalid_action", "nope")
            session.response = ProviderTurn('not json', "", "stop")
            with self.assertRaises(AgentError):
                agent.modules["actions"].reject({"action": "echo"}, "invalid_action", "nope")
            self.assertEqual(session.read_history(), [])

    def test_reject_rejects_non_dict_and_non_serializable(self):
        recursive = {"action": "echo"}
        recursive["self"] = recursive
        cases = [["echo"], {"action": 1}, {"action": "echo", "text": {1, 2}},
                 {"action": "echo", "text": float("nan")}, recursive]
        with self.agent() as agent:
            session = self.drive(agent, ECHO)
            for bad in cases:
                with self.subTest(bad=repr(bad)[:40]):
                    with self.assertRaises(AgentError):
                        agent.modules["actions"].reject(bad, "invalid_action", "nope")
            self.assertEqual(session.read_history(), [])

    def test_invoke_non_serializable_action_not_recorded(self):
        for recover in (False, True):
            with self.subTest(recover=recover):
                with self.agent(recover=recover) as agent:
                    session = self.drive(agent, ECHO)
                    with self.assertRaises(AgentError):
                        agent.modules["actions"].on_event(Invoke({"action": "echo", "text": {1, 2}}))
                    self.assertEqual(session.read_history(), [])
                    self.assertIsNone(session.state["pending"])

    def test_invoke_non_dict_action_not_recorded(self):
        for recover in (False, True):
            with self.subTest(recover=recover):
                with self.agent(recover=recover) as agent:
                    session = self.drive(agent, ECHO)
                    with self.assertRaises(AgentError):
                        agent.modules["actions"].on_event(Invoke(["echo"]))
                    self.assertEqual(session.read_history(), [])

    # -- cancellation -----------------------------------------------------------
    def test_reject_cancelled(self):
        with self.agent() as agent:
            session = self.drive(agent, ECHO, cancelled=lambda: True)
            with self.assertRaises(WorkerStreamInterrupted):
                agent.modules["actions"].reject({"action": "echo", "text": "abc"}, "invalid_action", "nope")
            self.assertEqual(session.read_history(), [])
            self.assertIsNone(session.state["pending"])

    def test_invoke_validation_rejection_cancelled(self):
        with self.agent(recover=True) as agent:
            session = self.drive(agent, BAD_SCHEMA, cancelled=lambda: True)
            with self.assertRaises(WorkerStreamInterrupted):
                agent.modules["actions"].on_event(Invoke({"action": "echo"}))
            self.assertEqual(session.read_history(), [])
            self.assertEqual(self.effects, [])

    def test_cancelled_before_dispatch_still_discards(self):
        with self.agent() as agent:
            session = self.drive(agent, ECHO, cancelled=lambda: True)
            with self.assertRaises(WorkerStreamInterrupted):
                agent.modules["actions"].on_event(Invoke({"action": "echo", "text": "abc"}))
            self.assertEqual(session.read_history(), [])
            self.assertIsNone(session.state["pending"])
            self.assertEqual(self.effects, [])

    # -- storage failure ---------------------------------------------------------
    def test_reject_storage_failed(self):
        with self.agent() as agent:
            session = self.drive(agent, ECHO)
            session._storage_failed = True
            with self.assertRaises(AgentError):
                agent.modules["actions"].reject({"action": "echo", "text": "abc"}, "invalid_action", "nope")

    def test_invoke_validation_rejection_storage_failed(self):
        with self.agent(recover=True) as agent:
            session = self.drive(agent, BAD_SCHEMA)
            session._storage_failed = True
            with self.assertRaises(AgentError):
                agent.modules["actions"].on_event(Invoke({"action": "echo"}))

    def test_record_publish_failure_keeps_state(self):
        class FailingStorage:
            def load(self):
                return None
            def save(self, state, boundary, turn=None):
                if boundary == "turn_completed":
                    raise RuntimeError("disk full")
        from pavcore import Session
        for mode in ("reject", "success"):
            with self.subTest(mode=mode):
                with Agent(modules=[ModelModule(Script()), TaskLoop(), Actions(allow_all),
                                    ToolModule("ops", [self.echo, self.finish]),
                                    Session(storage=FailingStorage())]) as agent:
                    session = self.drive(agent, ECHO)
                    with self.assertRaisesRegex(RuntimeError, "disk full"):
                        if mode == "reject":
                            agent.modules["actions"].reject({"action": "echo", "text": "abc"}, "invalid_action", "nope")
                        else:
                            agent.modules["actions"].on_event(Invoke({"action": "echo", "text": "abc"}))
                    self.assertTrue(session._storage_failed)
                    self.assertIsNotNone(session.response)
                    self.assertIsNotNone(session.view)
                    self.assertIsNotNone(session.incoming)

    # -- internal invariants ------------------------------------------------------
    def test_view_none_is_kernel_error_not_rejection(self):
        for recover in (False, True):
            with self.subTest(recover=recover):
                with self.agent(recover=recover) as agent:
                    session = self.drive(agent, ECHO)
                    session.view = None
                    with self.assertRaises(KernelError):
                        agent.modules["actions"].on_event(Invoke({"action": "echo", "text": "abc"}))
                    self.assertEqual(session.read_history(), [])

    def test_policy_agent_error_not_converted(self):
        for recover in (False, True):
            with self.subTest(recover=recover):
                with self.agent(ECHO, policy=Mock(side_effect=AgentError("boom")), recover=recover) as agent:
                    with self.assertRaisesRegex(AgentError, "boom"):
                        agent.chat("work")
                    self.assertEqual(agent.session.read_history(), [])

    def test_policy_validation_error_propagates_not_recovered(self):
        for recover in (False, True):
            with self.subTest(recover=recover):
                policy = Mock(side_effect=ValidationError("policy validation boom"))
                with self.agent(ECHO, policy=policy, recover=recover) as agent:
                    session = self.drive(agent, ECHO)
                    with self.assertRaisesRegex(ValidationError, "policy validation boom"):
                        agent.modules["actions"].on_event(Invoke({"action": "echo", "text": "abc"}))
                    policy.assert_called_once()
                    self.assertEqual(session.read_history(), [])
                    self.assertEqual(session.state["turn_id"], 0)
                    self.assertIsNone(session.state["pending"])
                    session.observe.assert_not_called()
        self.assertEqual(self.effects, [])

    def test_policy_model_action_error_propagates_not_recovered(self):
        for recover in (False, True):
            with self.subTest(recover=recover):
                policy = Mock(side_effect=ModelActionError("policy model boom"))
                with self.agent(ECHO, policy=policy, recover=recover) as agent:
                    session = self.drive(agent, ECHO)
                    with self.assertRaisesRegex(ModelActionError, "policy model boom"):
                        agent.modules["actions"].on_event(Invoke({"action": "echo", "text": "abc"}))
                    policy.assert_called_once()
                    self.assertEqual(session.read_history(), [])
                    self.assertEqual(session.state["turn_id"], 0)
                    self.assertIsNone(session.state["pending"])
                    session.observe.assert_not_called()
        self.assertEqual(self.effects, [])

    def test_invalid_schema_is_internal_not_rejection(self):
        # The validator constructor does NOT check the schema: it accepts
        # an invalid schema silently. Only check_schema() raises SchemaError,
        # and validate() raises UnknownType (not ValidationError/SchemaError).
        # _validate must therefore let that propagate, never convert it into
        # a recoverable rejection. freeze_tools() normally catches this at
        # start via check_schema, so bypass it with a directly-built Tool.
        Draft202012Validator({"type": "bogus"})  # constructor: no check
        with self.assertRaises(SchemaError):
            Draft202012Validator.check_schema({"type": "bogus"})
        bad = Tool("bad", "Bad", {"type": "object",
                                  "properties": {"x": {"type": "bogus"}},
                                  "required": ["x"], "additionalProperties": False},
                   lambda args, ctx: Outcome({"ok": True}))
        with self.agent(recover=True) as agent:
            session = self.drive(agent, '{"action":"bad","x":1}')
            session.view = TurnView((bad,))
            with self.assertRaises(UnknownType):
                agent.modules["actions"].on_event(Invoke({"action": "bad", "x": 1}))
            self.assertEqual(session.read_history(), [])
            self.assertEqual(session.state["turn_id"], 0)

    # -- HIGH-1: _invoke recovery must match the model response -------------
    def test_invoke_recovery_mismatched_action_not_recorded(self):
        # Only invalid Invoke actions reach the recovery branch; a valid
        # mismatched action would (correctly) execute. So each case is
        # both invalid AND mismatched with the response.
        cases = [
            (ECHO, {"action": "echo"}),                       # missing text
            (ECHO, {"action": "echo", "text": ""}),           # minLength, different value
            (BAD_UNKNOWN, {"action": "echo"}),                # missing text, different action
            ('{"action":"echo","flag":true}', {"action": "echo", "flag": 1}),  # extra prop, strict type
        ]
        for content, bad in cases:
            with self.subTest(content=content, bad=bad):
                with self.agent(recover=True) as agent:
                    session = self.drive(agent, content)
                    with self.assertRaisesRegex(AgentError, "does not match"):
                        agent.modules["actions"].on_event(Invoke(bad))
                    self.assertEqual(session.read_history(), [])
                    self.assertEqual(session.state["turn_id"], 0)
                    self.assertIsNone(session.state["pending"])
        self.assertEqual(self.effects, [])

    def test_invoke_recovery_matching_action_still_recovers(self):
        # Positive control: the exact response action is still recorded.
        with self.agent(recover=True) as agent:
            session = self.drive(agent, BAD_SCHEMA)
            result = agent.modules["actions"].on_event(Invoke({"action": "echo"}))
            self.assertEqual(result.value["error"], "invalid_arguments")
            self.assertEqual(session.read_history()[0]["action"], {"action": "echo"})

    # -- HIGH-2: ToolDenied must fail closed ---------------------------------
    def test_tool_denied_storage_failed_not_committed(self):
        from pavcore import deny_all
        with self.agent(ECHO, policy=deny_all, recover=True) as agent:
            session = self.drive(agent, ECHO)
            session._storage_failed = True
            with self.assertRaises(AgentError):
                agent.modules["actions"].on_event(Invoke({"action": "echo", "text": "abc"}))
            self.assertTrue(session._storage_failed)  # not resurrected
            self.assertEqual(session.state["turn_id"], 0)
            self.assertEqual(session._history.snapshot(), [])
            self.assertEqual(self.effects, [])

    def test_tool_denied_pending_not_committed(self):
        from pavcore import deny_all
        with self.agent(ECHO, policy=deny_all) as agent:
            session = self.drive(agent, ECHO)
            session._state["pending"] = {"action": "echo", "text": "abc"}
            with self.assertRaises(AgentError):
                agent.modules["actions"].on_event(Invoke({"action": "echo", "text": "abc"}))
            self.assertEqual(session.state["turn_id"], 0)
            self.assertEqual(session._state["pending"], {"action": "echo", "text": "abc"})
            self.assertEqual(session._history.snapshot(), [])

    def test_tool_denied_cancelled_not_committed(self):
        from pavcore import deny_all
        with self.agent(ECHO, policy=deny_all, recover=True) as agent:
            session = self.drive(agent, ECHO, cancelled=lambda: True)
            with self.assertRaises(WorkerStreamInterrupted):
                agent.modules["actions"].on_event(Invoke({"action": "echo", "text": "abc"}))
            self.assertEqual(session.state["turn_id"], 0)
            self.assertEqual(session._history.snapshot(), [])
            self.assertEqual(self.effects, [])

    def test_tool_denied_guard_combinations(self):
        from pavcore import deny_all
        combos = [
            ("storage+cancelled", True, None, True, AgentError),
            ("pending+cancelled", False, {"action": "echo", "text": "abc"}, True, AgentError),
            ("all", True, {"action": "echo", "text": "abc"}, True, AgentError),
        ]
        for name, storage_failed, pending, cancelled, exc in combos:
            with self.subTest(name=name):
                with self.agent(ECHO, policy=deny_all, recover=True) as agent:
                    session = self.drive(agent, ECHO, cancelled=(lambda: True) if cancelled else None)
                    session._storage_failed = storage_failed
                    if pending is not None:
                        session._state["pending"] = pending
                    with self.assertRaises(exc):
                        agent.modules["actions"].on_event(Invoke({"action": "echo", "text": "abc"}))
                    self.assertEqual(session.state["turn_id"], 0)
                    self.assertEqual(session._storage_failed, storage_failed)
                    self.assertEqual(session._state["pending"], pending)
                    self.assertEqual(session._history.snapshot(), [])
        self.assertEqual(self.effects, [])

    def test_tool_denied_normal_still_commits_without_arguments(self):
        from pavcore import deny_all
        with self.agent(ECHO, policy=deny_all, recover=True) as agent:
            session = self.drive(agent, ECHO)
            with self.assertRaises(ToolDenied):
                agent.modules["actions"].on_event(Invoke({"action": "echo", "text": "abc"}))
            record, = session.read_history()
            self.assertIsNone(record["action"])  # forbidden arguments not recorded
            self.assertIsNone(record["response"])
            self.assertEqual(record["result"]["value"]["executed"], False)

    def test_tool_denied_unchanged_with_recovery(self):
        from pavcore import deny_all
        with self.agent(ECHO, policy=deny_all, recover=True) as agent:
            with self.assertRaises(ToolDenied):
                agent.chat("work")
            record, = agent.session.read_history()
            self.assertIsNone(record["action"])
            self.assertIsNone(record["response"])
            self.assertEqual(record["result"]["value"]["executed"], False)


if __name__ == "__main__":
    unittest.main()
