"""Synchronous, single-owner event runtime. Standard library only."""
from dataclasses import dataclass
from threading import Lock
from types import MappingProxyType
from typing import Mapping


class KernelError(RuntimeError):
    """Invalid registry, lifecycle or transition."""


class Cancelled(KernelError):
    """A caller requested cancellation between events."""


class Event:
    """Base type for application-defined events."""


@dataclass(frozen=True)
class Stop:
    value: object = None


class Module:
    """Override the hooks needed by the module. Names are unique per kernel."""
    name: str
    requires: tuple[str, ...] = ()

    def start(self, modules: Mapping[str, "Module"]) -> None:
        pass

    def on_event(self, event: Event) -> Event | Stop | None:
        pass

    def close(self) -> None:
        pass


def _registry(modules):
    pending = {}
    for module in modules:
        name = getattr(module, "name", None)
        if not isinstance(name, str) or not name.strip() or name in pending:
            raise KernelError(f"Missing or duplicate module name: {name!r}")
        if not callable(getattr(module, "on_event", None)):
            raise KernelError(f"{name}: expected on_event(event)")
        for hook in ("start", "close"):
            if hasattr(module, hook) and not callable(getattr(module, hook)):
                raise KernelError(f"{name}: invalid {hook} hook")
        deps = getattr(module, "requires", ())
        if not isinstance(deps, tuple) or not all(isinstance(d, str) for d in deps):
            raise KernelError(f"{name}: requires must be a tuple of module names")
        pending[name] = module
    ordered = {}
    while pending:
        for name, module in pending.items():
            deps = set(getattr(module, "requires", ()))
            missing = deps - pending.keys() - ordered.keys()
            if missing:
                raise KernelError(f"{name}: missing dependencies {sorted(missing)}")
            if deps <= ordered.keys():
                break
        else:
            raise KernelError(f"Cyclic dependencies: {list(pending)}")
        ordered[name] = pending.pop(name)
    return MappingProxyType(ordered)


def _note(error, message):
    if hasattr(error, "add_note"):
        error.add_note(message)


class Kernel:
    """Broadcast one event at a time. Exactly one listener selects the next transition."""
    def __init__(self, modules):
        self.modules = _registry(modules)
        self._lock = Lock()
        self._active = []
        self._closed = False
        with self._lock:
            try:
                for name, module in self.modules.items():
                    self._active.append((name, module))
                    if hasattr(module, "start"):
                        module.start(self.modules)
            except BaseException as exc:
                _note(exc, f"Starting module {name}")
                self._shutdown(exc)
                raise

    def run(self, event: Event, *, should_cancel=None):
        if not self._lock.acquire(False):
            raise KernelError("Kernel is busy")
        try:
            if self._closed:
                raise KernelError("Kernel is closed")
            if not isinstance(event, Event):
                raise KernelError("Expected an Event")
            while True:
                if should_cancel and should_cancel():
                    raise Cancelled("Execution cancelled")
                next_event = None
                owner = None
                for name, module in self._active:
                    try:
                        result = module.on_event(event)
                    except BaseException as exc:
                        _note(exc, f"Module {name} handling {type(event).__name__}")
                        raise
                    if result is None:
                        continue
                    if not isinstance(result, (Event, Stop)):
                        raise KernelError(f"{name}: expected Event, Stop or None")
                    if next_event is not None:
                        raise KernelError(f"Conflicting transitions from {owner} and {name}")
                    owner, next_event = name, result
                if isinstance(next_event, Stop):
                    return next_event.value
                if next_event is None:
                    raise KernelError(f"No transition for {type(event).__name__}")
                event = next_event
        finally:
            self._lock.release()

    def _shutdown(self, primary=None):
        self._closed = True
        failure = primary
        while self._active:
            name, module = self._active.pop()
            try:
                if hasattr(module, "close"):
                    module.close()
            except BaseException as exc:
                if failure is None:
                    failure = exc
                    _note(exc, f"Closing module {name}")
                else:
                    _note(failure, f"Closing module {name} also failed: {exc!r}")
        if primary is None and failure is not None:
            raise failure

    def close(self):
        if not self._lock.acquire(False):
            raise KernelError("Kernel is busy")
        try:
            self._shutdown()
        finally:
            self._lock.release()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except BaseException as exc:
            if error is None:
                raise
            _note(error, f"Shutdown also failed: {exc!r}")
