"""The event kernel can be imported without loading any application modules."""
from importlib import import_module

from .kernel import Cancelled, Event, Kernel, KernelError, Module, Stop

_EXPORTS = {
    "agent": ("Agent", "ModelModule"),
    "modules.actions": ("ToolModule", "Actions"),
    "modules.limits": ("ExecutionLimits",),
    "modules.session": ("Begin", "Session"),
    "modules.generation": ("Generation",),
    "config": ("ModelConfig", "ConfigError"),
    "recovery": ("Recovery", "RecoveryPlan", "ReasoningRecovery"),
    "context": ("Context", "ChatContext", "FullContext", "RequestContext"),
    "history": ("History", "MemoryHistory", "CompletedTurn"),
    "permissions": ("PermissionPolicy", "AllowTools", "allow_all", "deny_all"),
    "storage": ("SessionStorage",),
    "loops": ("ChatLoop", "TaskLoop", "Loop", "LoopModule", "Message", "Generated", "Result",
              "Generate", "Invoke", "Reply"),
}
_SOURCES = {name: path for path, names in _EXPORTS.items() for name in names}
__all__ = ["Cancelled", "Event", "Kernel", "KernelError", "Module", "Stop", *_SOURCES]


def __getattr__(name):
    if name not in _SOURCES:
        raise AttributeError(name)
    value = getattr(import_module("." + _SOURCES[name], __name__), name)
    globals()[name] = value
    return value
