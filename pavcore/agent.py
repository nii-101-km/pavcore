"""Standard conversation assembly over the event kernel."""
from .context import ChatContext
from .kernel import Kernel, Module
from .loops import ChatLoop
from .modules.generation import Generation
from .modules.limits import ExecutionLimits
from .modules.session import Session


class ModelModule(Module):
    """Expose a worker_completion provider as a module."""
    name = "model"

    def __init__(self, provider):
        if not callable(getattr(provider, "worker_completion", None)):
            raise TypeError("Expected a worker_completion provider")
        self.provider = provider

    def worker_completion(self, messages, **options):
        return self.provider.worker_completion(messages, **options)

    @property
    def supports_reasoning_continuation(self):
        return getattr(self.provider, "supports_reasoning_continuation", False)


class Agent:
    def __init__(self, *, modules):
        parts = list(modules)
        names = [getattr(part, "name", None) for part in parts]
        for default in (ChatLoop, ChatContext, Session, Generation):
            if default.name not in names:
                parts.append(default())
        # Check the decision budget before the loop can act.
        parts.sort(key=lambda part: not isinstance(part, ExecutionLimits))
        self.kernel = Kernel(parts)
        self.modules = self.kernel.modules
        self.session = self.modules["session"]

    def chat(self, text, *, on_event=None, should_cancel=None):
        return self.session.chat(self.kernel, text, on_event, should_cancel)

    def close(self):
        self.kernel.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self.kernel.__exit__(*exc)
