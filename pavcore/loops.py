"""A loop chooses the next operation. Only the runtime executes it."""
from copy import deepcopy
from dataclasses import dataclass
import json
from typing import Protocol

from .kernel import Event, Module


@dataclass(frozen=True)
class Message(Event):
    text: str


@dataclass(frozen=True)
class Generated(Event):
    text: str


@dataclass(frozen=True)
class Result(Event):
    value: dict
    finished: bool
    summary: str
    paused: bool = False


@dataclass(frozen=True)
class Generate(Event):
    structured: bool = False
    instruction: str = ""


@dataclass(frozen=True)
class Invoke(Event):
    action: dict


@dataclass(frozen=True)
class Reply(Event):
    text: str


class Loop(Protocol):
    def step(self, event: Message | Generated | Result) -> Generate | Invoke | Reply: ...


class LoopModule(Module):
    name = "loop"

    def on_event(self, event):
        if isinstance(event, (Message, Generated, Result)):
            return self.step(deepcopy(event))


class ChatLoop(LoopModule):
    def step(self, event):
        if isinstance(event, Message):
            return Generate()
        if isinstance(event, Generated):
            return Reply(event.text)
        raise ValueError("Unexpected chat event")


class TaskLoop(LoopModule):
    requires = ("actions",)

    def step(self, event):
        if isinstance(event, Generated):
            return Invoke(json.loads(event.text))
        if isinstance(event, Result) and (event.finished or event.paused):
            return Reply(event.summary)
        return Generate(structured=True, instruction=(
            "Return one JSON action from the current schema."
        ))
