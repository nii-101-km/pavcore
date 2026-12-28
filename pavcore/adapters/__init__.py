"""Built-in model providers. Importing them never starts a server."""
from types import MappingProxyType

from ..types import AgentError
from ._chat import ChatProvider
from .llama_cpp import LlamaCppAdapter
from .llama_server import ManagedLlamaServer
from .lm_studio import LMStudioAdapter
from .ninfer import NInferAdapter
from .perplexity_agent import PerplexityAgentAdapter

ADAPTERS = MappingProxyType({cls.backend_name: cls for cls in (
    ChatProvider, LlamaCppAdapter, LMStudioAdapter, NInferAdapter, PerplexityAgentAdapter,
)})


def adapter_class(backend):
    try:
        return ADAPTERS[backend]
    except (KeyError, TypeError):
        raise AgentError(f"Unknown model backend: {backend!r}") from None


__all__ = ["ADAPTERS", "adapter_class", "ChatProvider", "LlamaCppAdapter", "LMStudioAdapter",
           "ManagedLlamaServer", "NInferAdapter", "PerplexityAgentAdapter"]
