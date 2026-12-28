"""Optional strategies for a generation cut short by an output limit."""
from dataclasses import dataclass, replace
from .kernel import Module
from typing import Callable, Protocol

from .model_backend import ModelBackend
from .types import ProviderTurn


@dataclass(frozen=True)
class RecoveryPlan:
    """Extra prompt messages and an optional finalizer for a completed retry."""
    messages: tuple[dict, ...]
    finalize: Callable[[ProviderTurn], ProviderTurn] | None = None


class Recovery(Protocol):
    def plan(self, partial: ProviderTurn, *, model: ModelBackend,
             structured: bool) -> RecoveryPlan | None: ...


class ReasoningRecovery(Module):
    """Continue plain text or ask for a fresh, complete structured action."""
    name = "recovery"

    def plan(self, partial: ProviderTurn, *, model: ModelBackend,
             structured: bool) -> RecoveryPlan | None:
        if getattr(model, "supports_reasoning_continuation", False) is not True:
            return None
        draft = dict(role="assistant", content=partial.content)
        if partial.reasoning_content:
            draft["reasoning_content"] = partial.reasoning_content
        instruction = ("Return one complete JSON action from scratch. No action was executed."
                       if structured else
                       "Continue the answer exactly where it stopped. Do not repeat previous text.")
        prompt = dict(role="user", content="Output limit reached. Use your previous "
                      "reasoning and finish concisely. " + instruction)

        def finalize(response):
            return replace(response,
                           content=response.content if structured else partial.content + response.content,
                           reasoning_content="\n".join(filter(None, (partial.reasoning_content,
                                                                     response.reasoning_content))))

        return RecoveryPlan((draft, prompt), finalize)
