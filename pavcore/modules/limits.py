"""Optional per-request decision budget."""
from ..kernel import Module
from ..loops import Generated, Message, Result
from ..types import StepLimitReached
from .session import Begin


class ExecutionLimits(Module):
    name = "limits"

    def __init__(self, max_steps=32):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self.max_steps = max_steps
        self.steps = 0

    def on_event(self, event):
        if isinstance(event, Begin):
            self.steps = 0
        elif isinstance(event, (Message, Generated, Result)):
            if self.steps >= self.max_steps:
                raise StepLimitReached("Loop step limit reached")
            self.steps += 1
