# PavCore

**English** · [Русский](README.ru.md)

<p align="center">
  <img src="assets/pavlusha-caps.png" width="420" alt="Pavlusha examining a bottle cap with a ladybug on it">
</p>

PavCore is a synchronous microkernel and a library of modules for building
conversational agents and agents that use tools. It runs on Python 3.10+
and is available under the [MIT license](LICENSE).

`Kernel` manages the module registry, event delivery, transitions, and module
lifecycles. `Agent` assembles modules into an agent. Your application chooses
the modules and defines its own configuration format.

## Installation

Activate a virtual environment and run this command from the project root.

```sh
python -m pip install -e .
```

From a sibling project, run `python -m pip install -e ../pavcore`.

The microkernel uses only the Python standard library. The package also
installs `jsonschema>=4.18,<5` for schema validation.

## Using the kernel without a model

A module receives an event and returns the next event, `Stop(value)`, or
`None` if it only observes the event. This countdown runs without a model
server or third-party packages, even with Python's `site` module disabled.

```python
from dataclasses import dataclass
from pavcore import Event, Kernel, Module, Stop

@dataclass(frozen=True)
class Count(Event):
    remaining: int

class Countdown(Module):
    name = "countdown"

    def on_event(self, event):
        if isinstance(event, Count):
            if event.remaining == 0:
                return Stop("Done")
            return Count(event.remaining - 1)

with Kernel([Countdown()]) as kernel:
    assert kernel.run(Count(100)) == "Done"
```

### Execution rules

1. Give each module a unique `name`. List dependencies by name in a tuple,
   such as `requires = ("session",)`. Before calling any module's `start`,
   the kernel checks names, verifies that all dependencies exist, and
   rejects dependency cycles.
2. `start(modules)` receives a read-only registry. Dependencies start first.
   When several modules are ready, the kernel starts the one listed first.
   Events follow the same order.
3. Exactly one handler must choose the transition for each event. All other
   handlers return `None`. Conflicting transitions, missing transitions, and
   invalid return types raise `KernelError`. Use immutable events and load
   only trusted modules because they share a process.
4. `run(event, should_cancel=...)` checks for cancellation between events and
   raises `Cancelled` if requested. A kernel instance cannot run recursively
   or concurrently. Modules must handle cancellation during long operations.
5. If a handler raises an exception, the run stops and the original exception
   propagates to the caller. The kernel neither retries the operation nor
   rolls back external effects. If startup fails, the kernel closes the
   modules it has started, including the one whose `start` failed. Leaving
   the `with` block or calling `close()` closes modules in reverse order.

## Building an agent from modules

This example uses a stand-in model that always calls the `finish` tool.

```python
from pavcore import (Actions, Agent, AllowTools, ExecutionLimits, FullContext,
                     ModelModule, ReasoningRecovery, TaskLoop, ToolModule)
from pavcore.tools import finish_tool
from pavcore.types import ProviderTurn

class DemoModel:
    def worker_completion(self, messages, **options):
        return ProviderTurn('{"action":"finish","summary":"Done"}', "", "stop")

with Agent(modules=[
    ModelModule(DemoModel()),
    TaskLoop(),
    FullContext(),
    ReasoningRecovery(),
    ExecutionLimits(max_steps=100),
    ToolModule("completion", [finish_tool()]),
    Actions(AllowTools("finish")),
]) as agent:
    assert agent.chat("Finish the task") == "Done"
```

The built-in model adapters already implement the module interface. To try
a running model server, import `ModelConfig` from `pavcore` and replace
`ModelModule(DemoModel())` with `ModelConfig.preset("nemochonk-task").build()`.

`Agent` builds on `Kernel`. It adds `Session` and `Generation` and defaults to
`ChatLoop` and `ChatContext` unless you supply your own loop or context.

A `Begin` event starts a request. The loop receives `Message`, `Generated`,
or `Result` and chooses `Generate`, `Invoke`, or `Reply`. Other modules can
observe these events. The session records a pending marker before each
action and logs completed turns.

- `ToolModule("name", tools)` exposes tools. Add `Actions` to validate schemas,
  check permissions, and invoke handlers. `Actions()` denies every call by
  default. Grant access with `Actions(AllowTools(...))`.
- `ExecutionLimits(max_steps=100)` caps the number of loop decisions per
  `chat()` call. The limit must be positive. Omit the module for no step limit.
- `Generation(system="...")` sets the system instruction.
- `ChatContext()` sends the visible history. `FullContext()` also includes
  available reasoning. `RequestContext()` keeps only the current request's steps.
- `Session(storage=...)` manages the session log. Use
  `agent.session.read_history()`, `agent.session.reset_context()`, and
  `agent.session.export_state()`. To restore a snapshot, call
  `agent.session.import_state(snapshot)` on a new session without storage.

### Recovering from truncated output

Add `ReasoningRecovery()` to request one continuation when a supported model
hits its output limit. For text, the strategy joins the two parts of the
response. For actions, it requests the full JSON object again. It discards
incomplete function calls. Cancelling a request never triggers another generation.

To implement a custom strategy, create a module named `recovery`. Its
`plan(partial, *, model, structured)` method returns `None` to decline recovery
or `RecoveryPlan(messages, finalize)` to proceed. The messages are appended
to the request. The optional `finalize` function takes and returns a
`ProviderTurn`. It must preserve the text of structured actions.

## Model profiles

Your application selects and configures modules. PavCore defines a JSON
format only for the model and its adapter.

```python
from dataclasses import replace
from pavcore import Agent, Generation, ModelConfig

profile = replace(ModelConfig.preset("qwen4-chat"), url="http://localhost:8080/v1")
profile.save("model.json")
model = ModelConfig.load("model.json").build()
with Agent(modules=[model, Generation(system="Answer in English.")]) as agent:
    assert agent.modules["model"] is model
```

`ModelConfig` also supports `from_dict()` and `to_dict()`. Validation rejects
unknown fields and duplicate JSON keys. Pass the API key separately with
`profile.build(api_key=...)`.

The `pavcore/profiles/models/` directory contains six example presets from
PavDesk for local servers. Each model has a chat and a task preset.

- `glimmer-chat` and `glimmer-task`
- `nemochonk-chat` and `nemochonk-task`
- `qwen4-chat` and `qwen4-task`

Check the server URL and model name before use. The Glimmer presets use
the original Chat Completions transport.

Required fields are `backend`, `url` ending in `/v1`, and `model`.
Defaults are `max_tokens=2048`, `temperature=0.3`, `timeout=120` seconds,
and `action_format="json_schema"`. The default `reasoning_effort="default"`
lets the server choose the reasoning effort.

| Backend | Capabilities |
|---|---|
| `chat-completions` | General-purpose OpenAI-compatible transport |
| `ninfer` | Supports `action_format="strict_tool"` for tasks. Enable slot snapshots with `ninfer_snapshots=true` on a dedicated server. |
| `llama-cpp` | Detects the context size. For snapshots, set `context_snapshot_dir` to the same directory the server uses. |
| `lm-studio` | Detects the loaded model and context size. Supports explicit unloading and reloading. |
| `perplexity-agent` | Sends requests to `/v1/agent`, streams responses, and converts schemas. Omits the temperature parameter. |

`provider = profile.build()` creates an adapter without making network
requests. Your application controls server processes. To manage a local
llama.cpp server, create `pavcore.adapters.ManagedLlamaServer` from a trusted
launch configuration, enter its context, and pass the server to
`profile.build(llama_server=server)`. For managed llama.cpp or LM Studio,
use `with provider.released_worker():` to temporarily unload the model.

## Storage

Implement the `SessionStorage` protocol to provide your own storage backend.
The built-in `JsonStorage` adapter, available from
`pavcore.adapters.json_storage`, takes a parent directory and stores the
session log in a `pavdesk-v1` subdirectory. Use a separate parent directory
for each new session.

## Testing and building

```sh
python -m unittest discover -s tests
uv build
```

The tests run without a model server. The build writes a wheel and a source
distribution to `dist/`.
