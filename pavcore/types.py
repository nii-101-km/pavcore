"""Shared model response and error types."""
from dataclasses import dataclass
from typing import Any


class AgentError(RuntimeError):
    """The runtime could not complete an operation."""


class ModelActionError(AgentError):
    """The model produced a well-formed, serializable action that is not
    dispatchable in this turn (unknown/unavailable tool). Recordable."""


class ToolDenied(AgentError):
    """The permission policy rejected a validated action before dispatch."""


class StepLimitReached(AgentError):
    """The loop used its decision budget before returning a reply."""


class OutputLimitReached(AgentError):
    """The provider exhausted the output budget without a complete response."""


@dataclass
class ProviderTurn:
    content: str
    reasoning_content: str
    finish_reason: str | None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    tool_calls: list[dict[str, Any]] | None = None
    cache_slot: int | None = None
    cache_digest: str | None = None


class ProcessCleanupError(AgentError):
    """Owned processes may still be running. Do not reload the model."""
