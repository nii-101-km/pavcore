"""Journal, session boundaries and conversational request state."""
from copy import deepcopy
from dataclasses import asdict, dataclass
from threading import Lock
from uuid import uuid4

from ..history import CompletedTurn, MemoryHistory
from ..kernel import Cancelled, Event, Module, Stop
from ..loops import Message, Reply
from ..model_backend import WorkerStreamInterrupted
from ..types import AgentError


@dataclass(frozen=True)
class Begin(Event):
    text: str


class Session(Module):
    name = "session"
    requires = ("context",)

    def __init__(self, *, history=MemoryHistory, storage=None):
        self._history = history()
        self._lock = Lock()
        self._closed = False
        self._storage_failed = False
        self.observe = self.cancelled = None
        self._storage = storage

    def start(self, modules):
        self._context = modules["context"]
        if not callable(getattr(self._context, "build", None)):
            raise TypeError("Expected a context module with build()")
        storage = self._storage
        self._state = dict(session_id=uuid4().hex, turn_id=0, context_epoch=0, context_start=0, pending=None)
        if storage is not None and not all(callable(getattr(storage, name, None)) for name in ("load", "save")):
            raise TypeError("Pass a SessionStorage object with load() and save() methods or None")
        if self._storage is not None:
            snapshot = self._storage.load()
            if snapshot is not None:
                self._restore(snapshot)

    @property
    def state(self):
        return dict(deepcopy(self._state), history=self._history.snapshot())

    @property
    def committed_turn_id(self):
        return self._state["turn_id"]

    def read_history(self, after=0, *, limit=None):
        """Get a detached snapshot of completed turns across all context resets."""
        self._enter()
        try:
            if limit is not None:
                if type(limit) is not int or limit < 1:
                    raise ValueError("Invalid history limit")
                window = getattr(self._history, "window", None)
                if window:
                    return window(after, limit)
                return self._history.snapshot(after)[:limit]
            return self._history.snapshot(after)
        finally:
            self._lock.release()

    def export_state(self):
        self._enter()
        try:
            return self.state
        finally:
            self._lock.release()

    def import_state(self, snapshot):
        """Restore into a fresh in-memory agent without replacing a live journal."""
        self._enter()
        try:
            if self._storage is not None or self._state["turn_id"] or self._state["context_epoch"]:
                raise AgentError("Import requires a fresh agent without storage")
            self._restore(snapshot)
        finally:
            self._lock.release()

    def _restore(self, snapshot):
        state = deepcopy(snapshot)
        if (not isinstance(state, dict) or state.keys() != self._state.keys() | {"history"}
                or not isinstance(state["session_id"], str) or not state["session_id"]
                or any(type(state[k]) is not int or state[k] < 0 for k in ("turn_id", "context_epoch", "context_start"))
                or state["context_start"] > state["turn_id"]):
            raise AgentError("Invalid session snapshot")
        if state["pending"] is not None:
            raise AgentError("Uncertain action, refusing to resume")
        history = state.pop("history")
        self._history.restore(history, state["turn_id"])
        self._state = state

    def close(self):
        """End this agent's lifetime, including resources held by extensions."""
        if not self._lock.acquire(blocking=False):
            raise AgentError("Agent is busy")
        try:
            if self._closed:
                return
            self._closed = True
        finally:
            self._lock.release()

    def _enter(self):
        if not self._lock.acquire(blocking=False):
            raise AgentError("Agent is busy")
        if self._closed:
            self._lock.release()
            raise AgentError("Agent is closed")
        if self._storage_failed or self._state["pending"] is not None:
            self._lock.release()
            raise AgentError("Uncertain action or storage failure, inspect before continuing")

    def _publish(self, state, boundary, turn=None):
        # A failed write may have partially committed. Fail closed.
        self._storage_failed = True
        if turn is not None:
            self._history.record(deepcopy(turn))
        if self._storage is not None:
            snapshot = dict(deepcopy(state), history=self._history.snapshot())
            self._storage.save(snapshot, boundary, asdict(turn) if turn else None)
        self._state = state
        self._storage_failed = False

    @staticmethod
    def _next_context(state, *, start):
        """Advance the epoch while allowing a suffix of the previous history."""
        if state["pending"] is not None:
            raise AgentError("Uncertain action, refusing context reset")
        if type(start) is not int:
            raise TypeError("context start must be an int")
        if not state["context_start"] <= start <= state["turn_id"]:
            raise ValueError("Invalid context start")
        return dict(state, context_start=start, context_epoch=state["context_epoch"] + 1)

    def _advance_context(self, *, start):
        """Publish a standalone transition under the caller's session lock."""
        if self._closed or self._storage_failed:
            raise AgentError("Session closed or storage failed")
        self._publish(self._next_context(self._state, start=start), "context_reset")

    def reset_context(self):
        self._enter()
        try:
            reset = getattr(self._context, "reset", None)
            if reset is not None:
                reset()
            self._advance_context(start=self._state["turn_id"])
        finally:
            self._lock.release()

    def _commit(self, user, response, *, action=None, result=None, reply=None):
        state = self._state
        number = state["turn_id"] + 1
        turn = CompletedTurn(number, state["context_epoch"], user,
                             asdict(response) if response else None, action,
                             asdict(result) if result else None, reply)
        self._publish(dict(state, turn_id=number, pending=None), "turn_completed", turn)

    def on_event(self, event):
        if isinstance(event, Begin):
            if self._storage_failed or self._state["pending"] is not None:
                raise AgentError("Uncertain action or storage failure, inspect before continuing")
            self.request_start = self.committed_turn_id
            self.incoming = event.text
            self.response = self.view = None
            return Message(event.text)
        if isinstance(event, Reply):
            if self.cancelled and self.cancelled():
                raise WorkerStreamInterrupted(self.response)
            self._commit(self.incoming, self.response, reply=event.text)
            return Stop(event.text)

    def chat(self, kernel, text, observe, cancelled):
        if not text.strip():
            raise ValueError("Empty message")
        self._enter()
        self.observe, self.cancelled = observe, cancelled
        try:
            self.response = None
            try:
                return kernel.run(Begin(text), should_cancel=cancelled)
            except Cancelled as exc:
                raise WorkerStreamInterrupted(self.response) from exc
        finally:
            self.observe = self.cancelled = self.response = self.view = self.incoming = None
            self._lock.release()
