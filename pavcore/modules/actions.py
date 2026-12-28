"""Action providers and dispatch. Only this module owns tool authorization."""
from copy import deepcopy
from dataclasses import asdict, replace
import json

from jsonschema import Draft202012Validator, ValidationError

from ..kernel import KernelError, Module
from ..loops import Invoke, Result
from ..model_backend import WorkerStreamInterrupted
from ..permissions import deny_all
from ..tools import InvocationContext, Outcome, TurnView, freeze_tools, validate_controls
from ..types import AgentError, ModelActionError, ToolDenied


def _validate_result(value):
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise AgentError("Tool result must be valid JSON") from exc


def _strict_equal(left, right):
    """Deep equality that distinguishes bool/int/float (True != 1, 1 != 1.0)."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_strict_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_strict_equal(a, b) for a, b in zip(left, right))
    return left == right


def _check_serializable(value, message):
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise AgentError(message) from exc


def _check_action_shape(action):
    if type(action) is not dict or type(action.get("action")) is not str:
        raise AgentError("Invocation requires a structured action")


def _require_matches_response(action, response):
    """Strictly require *action* to be exactly the action in *response*.

    Single mechanism shared by the public ``reject()`` and the internal
    ``_invoke`` recovery path, so neither can commit a pair the model
    never produced. Raises AgentError on any mismatch; never commits.
    """
    content = getattr(response, "content", None)
    if type(content) is not str:
        raise AgentError("Rejection requires a model response")
    try:
        expected = json.loads(content)
    except (ValueError, RecursionError) as exc:
        raise AgentError("Model response is not valid JSON") from exc
    if not _strict_equal(action, expected):
        raise AgentError("Rejected action does not match the model response")


class ToolModule(Module):
    """Expose a set of declarations owned by this extension."""
    requires = ("actions",)

    def __init__(self, name, tools):
        self.name = name
        self.tools = freeze_tools(tools)


class Actions(Module):
    name = "actions"
    requires = ("session",)

    def __init__(self, policy=None, *, recover_invalid_actions=False):
        if policy is not None and not callable(policy):
            raise TypeError("Expected a callable permission policy")
        if type(recover_invalid_actions) is not bool:
            raise TypeError("recover_invalid_actions must be a bool")
        self._policy = deny_all if policy is None else policy
        self.recover_invalid_actions = recover_invalid_actions

    def start(self, modules):
        self.session = modules["session"]
        self._tools = tuple(tool for module in modules.values()
                            if isinstance(module, ToolModule) for tool in module.tools)
        if len({t.name for t in self._tools}) != len(self._tools):
            raise AgentError("Duplicate tool")
        if any(t.execution.release_model for t in self._tools):
            raise AgentError("Model release is unsupported")

    def prepare(self, structured, instructions, options):
        view = TurnView(self._tools)
        instructions.extend(view.system_instructions)
        if structured:
            options["response_format"] = view.response_format()
            instructions.extend(f"{t.name}: {t.description}" for t in view.tools)
        return view

    def on_event(self, event):
        if not isinstance(event, Invoke):
            return
        session = self.session
        if session.response is None:
            raise AgentError("Invalid loop transition")
        action = deepcopy(event.action)
        result = self._invoke(session.view, action, session.response, session.cancelled, session.incoming)
        return self._record(action, result)

    def reject(self, action, error, detail):
        """Commit a generated action rejected before dispatch, without executing it.

        The core owns the turn lifecycle: it validates the action shape and
        its correspondence to the current model response, commits the turn
        through the same path as a successful dispatch, notifies observers,
        and resets the request state. The action is never executed, never
        reaches the permission policy, and never creates a pending boundary.
        Returns the Result so the loop generates the next structured request.
        """
        if type(error) is not str or not error or type(detail) is not str or not detail:
            raise AgentError("Rejection requires a non-empty error code and detail")
        self._guard_rejection()
        _check_action_shape(action)
        _check_serializable(action, "Action is not valid JSON")
        _require_matches_response(action, self.session.response)
        result = Result(value={"error": error, "detail": detail}, finished=False, paused=False, summary="")
        return self._record(deepcopy(action), result)

    def _guard_rejection(self):
        session = self.session
        if session.response is None:
            raise AgentError("Invalid loop transition")
        if session.view is None:
            raise KernelError("Invocation requires a TurnView")
        if session._state["pending"] is not None or session._storage_failed:
            raise AgentError("Uncertain action or storage failure, inspect before continuing")
        if session.cancelled and session.cancelled():
            raise WorkerStreamInterrupted(session.response)

    def _record(self, action, result):
        session = self.session
        if session._storage_failed:
            raise AgentError("Uncertain action or storage failure, inspect before continuing")
        _check_action_shape(action)
        if not isinstance(result, Result) or type(result.value) is not dict \
                or type(result.finished) is not bool or type(result.paused) is not bool \
                or type(result.summary) is not str:
            raise AgentError("Invalid Result")
        _check_serializable(action, "Action and result must be valid JSON")
        _check_serializable(result.value, "Action and result must be valid JSON")
        action = deepcopy(action)
        session._commit(session.incoming, session.response, action=action, result=result)
        if session.observe:
            session.observe("action_completed", {"action": action["action"], "call": deepcopy(action),
                                                  "result": asdict(result)})
        session.incoming = session.response = session.view = None
        return result

    def _validate(self, view, action):
        # Order: view invariant, shape, availability, serializability, schema.
        # Serializability precedes the schema check (but follows availability),
        # so a ValidationError raised here implies the action is serializable
        # and recordable; the rejection path in _invoke and _record re-check
        # it again before committing, as defence in depth.
        if view is None:
            raise KernelError("Invocation requires a TurnView")
        _check_action_shape(action)
        try:
            tool = view.tool_for(action)
        except AgentError as exc:
            raise ModelActionError(str(exc)) from exc
        _check_serializable(action, "Action is not valid JSON")
        Draft202012Validator(view.schema_for(tool)).validate(action)
        return tool

    def _authorize(self, tool, action):
        if self._policy(deepcopy(action)) is not True:
            raise ToolDenied("Tool not permitted: " + tool.name)
        return tool

    def _invoke(self, view, action, response, cancelled, incoming):
        # Only model validation errors are recoverable. Policy errors propagate.
        try:
            tool = self._validate(view, action)
        except (ValidationError, ModelActionError) as exc:
            if not self.recover_invalid_actions:
                raise
            self._guard_rejection()
            # Same strict correspondence as reject(): never record an
            # action the model did not produce in this response.
            _require_matches_response(action, response)
            # _validate checks serializability before the schema check, so
            # a ValidationError implies the action passed that check;
            # re-check before recording as defence in depth (see _validate).
            _check_action_shape(action)
            _check_serializable(action, "Action is not valid JSON")
            code = "invalid_arguments" if isinstance(exc, ValidationError) else "invalid_action"
            return Result(value={"error": code, "detail": str(exc) or code}, finished=False, paused=False, summary="")
        try:
            self._authorize(tool, action)
        except ToolDenied:
            # Only outer denials own a turn. Never persist rejected arguments.
            # Fail closed exactly like reject()/_record: a storage failure or
            # pending action must not be resurrected by a denial commit, and
            # cancellation must not be turned into a committed turn. The
            # denial itself is never converted into a recoverable Result.
            if self.session._state["pending"] is not None or self.session._storage_failed:
                raise AgentError("Uncertain action or storage failure, inspect before continuing") from None
            if cancelled and cancelled():
                raise WorkerStreamInterrupted(response) from None
            denial = dict(tool=action["action"], error="Tool not permitted", executed=False)
            self.session._commit(incoming, None, result=Result(denial, False, ""))
            raise
        state = self.session._state
        ctx = InvocationContext(state["session_id"], state["turn_id"] + 1,
                                state["context_epoch"], asdict(response), should_cancel=(lambda: cancelled()) if cancelled else None)
        if cancelled and cancelled():
            raise WorkerStreamInterrupted(response)
        self.session._publish(dict(state, pending=deepcopy(action)), "before_action")
        # Nested actions run inside the outer pending/commit boundary. Never
        # hand the callback to the nested handler or reuse it after return.
        active = True

        def call_tool(nested):
            if not active or (cancelled and cancelled()):
                raise AgentError("Tool invocation ended")
            target = self._authorize(self._validate(view, nested), nested)
            if not target.programmatic or target.accepts_tool_calls or target.execution.release_model:
                raise AgentError("Tool does not allow programmatic calls")
            result = view.invoke(nested, ctx)
            if (not isinstance(result, Outcome) or type(result.result) is not dict
                    or result.controls or result.observations):
                raise AgentError("Expected a JSON-only nested result")
            _validate_result(result.result)
            return deepcopy(result.result)

        try:
            outcome = view.invoke(action, replace(ctx, call_tool=call_tool) if tool.accepts_tool_calls else ctx)
        finally:
            active = False
        if not isinstance(outcome, Outcome) or type(outcome.result) is not dict or outcome.observations:
            raise AgentError("Expected a JSON-only Outcome")
        _validate_result(outcome.result)
        validate_controls(outcome.controls)
        if any(c.kind != "pause" and not (c.kind == "stop" and c.finished) for c in outcome.controls):
            raise AgentError("Only task completion and pause are supported")
        control = outcome.controls[0] if outcome.controls else None
        return Result(outcome.result, bool(control and control.finished),
                      control.reason if control else "", paused=bool(control and control.kind == "pause"))
