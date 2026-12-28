"""Build the model request and deliver a completed response to the loop."""
from copy import deepcopy

from ..kernel import Module
from ..loops import Generate, Generated
from ..model_backend import WorkerStreamInterrupted
from ..types import AgentError, OutputLimitReached


class Generation(Module):
    name = "generation"
    requires = ("session",)

    def __init__(self, system=""):
        self.system = system

    def start(self, modules):
        self.session = modules["session"]
        self.model = modules.get("model")
        self.recovery = modules.get("recovery")
        self.actions = modules.get("actions")
        for role, method in (("model", "worker_completion"), ("recovery", "plan"), ("actions", "prepare")):
            if role in modules and not callable(getattr(modules[role], method, None)):
                raise TypeError(f"Expected {role} module with {method}()")

    def on_event(self, event):
        if not isinstance(event, Generate):
            return
        session = self.session
        if session.response is not None:
            raise AgentError("Invalid loop transition")
        result = self._generate(event, session.incoming, session.observe, session.cancelled, session.request_start)
        session.response, session.view = result
        return Generated(session.response.content)

    def _generate(self, decision, incoming, observe, cancelled, request_start):
        if self.model is None:
            raise AgentError("Generation requires a model backend")
        instructions = [self.system, decision.instruction]
        options = {}
        view = None
        if self.actions is not None:
            view = self.actions.prepare(decision.structured, instructions, options)
        elif decision.structured:
            raise AgentError("Structured generation requires an action module")

        def read(after=0):
            return self.session._history.snapshot(max(self.session._state["context_start"], after))

        messages = self.session._context.build(tuple(instructions), incoming, read, request_start)
        if view is not None:
            messages = view.augment(messages)
        if observe or cancelled:
            def on_delta(channel, text):
                if cancelled and cancelled():
                    return False
                if observe:
                    observe(channel, {"text": text})
            options.update(on_delta=on_delta, should_cancel=cancelled)
        retry = None
        while True:
            if observe:
                observe("request", {"messages": deepcopy(messages)})
            if cancelled and cancelled():
                raise WorkerStreamInterrupted(None)
            response = self.model.worker_completion(deepcopy(messages), **options)
            if cancelled and cancelled():
                raise WorkerStreamInterrupted(response)
            if response.finish_reason != "length":
                break
            # Limit recovery to one request. A partial tool call is never retried.
            if retry is None and not response.tool_calls and self.recovery is not None:
                retry = self.recovery.plan(response, model=self.model, structured=decision.structured)
                if retry is not None:
                    messages = [*messages, *retry.messages]
                    if observe:
                        observe("continuation", {})
                    continue
            raise OutputLimitReached("Model reached the token limit. Incomplete response discarded.")
        if response.tool_calls or not response.content.strip():
            raise AgentError("Incomplete or unsupported model response")
        if retry is not None and retry.finalize is not None:
            completed = retry.finalize(deepcopy(response))
            if (completed.tool_calls or completed.finish_reason == "length" or not completed.content.strip()
                    or (decision.structured and completed.content != response.content)):
                raise AgentError("Invalid recovery result")
            response = completed
        if observe:
            observe("usage", {name: getattr(response, name) for name in
                              ("prompt_tokens", "completion_tokens", "reasoning_tokens")})
        return response, view if decision.structured else None
