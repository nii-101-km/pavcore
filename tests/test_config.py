import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from pavcore import Agent, AllowTools, ConfigError, Actions, ModelModule, Generation, TaskLoop, ToolModule, RequestContext, ModelConfig
from pavcore.adapters import ADAPTERS, adapter_class
from pavcore.tools import finish_tool
from pavcore.types import AgentError, OutputLimitReached, ProviderTurn


def response(payload):
    return io.BytesIO(json.dumps(payload).encode())


BASE = dict(backend="ninfer", url="http://localhost:8080/v1", model="nano")


class ConfigTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "profile.json"
            cfg = ModelConfig.preset("nemochonk-task")
            cfg.save(path)
            self.assertEqual(ModelConfig.load(path), cfg)
            self.assertEqual(ModelConfig.from_dict(cfg.to_dict()), cfg)
            for raw in ('[]', '{"loop":"chat","loop":"task"}', '{'):
                path.write_text(raw)
                with self.assertRaises(ConfigError):
                    ModelConfig.load(path)

    def test_invalid_profiles(self):
        for field in ("loop", "context", "max_steps", "system", "modules", "allow"):
            with self.subTest(field=field), self.assertRaises(ConfigError):
                ModelConfig.from_dict(BASE | {field: "invalid"})
        for bad in (dict(backend="auto"), dict(url="http://key@host/v1"), dict(url="https://host/v1?key=x"),
                    dict(url="http://host:99999/v1"), dict(model=" "), dict(max_tokens=False),
                    dict(temperature=float("nan")), dict(timeout=float("inf")), dict(api_key="secret"),
                    dict(reasoning_effort="bad"), dict(ninfer_snapshots=1), dict(context_snapshot_dir="/tmp"),
                    dict(backend="lm-studio", action_format="strict_tool")):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                ModelConfig.from_dict(BASE | bad)

    def test_presets(self):
        for mode in ("chat", "task"):
            for name in ("glimmer", "qwen4", "nemochonk"):
                model = ModelConfig.preset(f"{name}-{mode}")
                provider = model.build()
                self.assertEqual(provider.max_tokens, 8192)
                self.assertEqual(provider.temperature, 0 if mode == "task" else 0.3)
        with self.assertRaises(ConfigError):
            ModelConfig.preset("../core/chat")

    def test_registry_and_no_side_effects(self):
        with patch("urllib.request.urlopen") as send, patch("subprocess.Popen") as launch:
            for name, cls in ADAPTERS.items():
                cfg = ModelConfig(**(BASE | dict(backend=name)))
                provider = cfg.build(api_key="secret")
                self.assertIs(type(provider), cls)
                self.assertNotIn("secret", repr(cfg.to_dict()))
                self.assertIs(adapter_class(name), cls)
            send.assert_not_called()
            launch.assert_not_called()

    def test_module_only_assembly(self):
        import pavcore
        self.assertFalse(hasattr(pavcore, "CoreConfig"))
        self.assertFalse(hasattr(Agent, "from_config"))
        for key in ("model", "tools", "config", "loop", "recovery", "max_steps", "assembly", "policy"):
            with self.subTest(key=key), self.assertRaises(TypeError):
                Agent(modules=[], **{key: None})
        with self.assertRaises(TypeError):
            Agent(None)

    def test_core_controls(self):
        backend = Mock(supports_reasoning_continuation=True)
        backend.worker_completion.side_effect = [ProviderTurn("first", "", "stop"),
                                                 ProviderTurn("second", "", "stop"),
                                                 ProviderTurn("partial", "", "length")]
        agent = Agent(modules=[ModelModule(backend), RequestContext()])
        self.assertNotIn("limits", agent.modules)
        agent.chat("one")
        agent.chat("two")
        self.assertEqual(backend.worker_completion.call_args.args[0], [dict(role="user", content="two")])
        with self.assertRaises(OutputLimitReached):
            agent.chat("three")
        self.assertEqual(backend.worker_completion.call_count, 3)

    def test_strict_task_from_profile(self):
        agent = Agent(modules=[ModelConfig.preset("nemochonk-task").build(), TaskLoop(),
                               ToolModule("ops", [finish_tool()]), Actions(AllowTools("finish")),
                               Generation("Rules")])
        fn = dict(name="submit_action", arguments='{"action":"finish","summary":"ok"}')
        msg = dict(tool_calls=[dict(type="function", function=fn)])
        wire = dict(choices=[dict(message=msg, finish_reason="tool_calls")])
        with patch("urllib.request.urlopen", return_value=response(wire)) as send:
            self.assertEqual(agent.chat("work"), "ok")
        body = json.loads(send.call_args.args[0].data)
        self.assertEqual(body["reasoning_effort"], "high")
        self.assertIn("Rules", body["messages"][0]["content"])
        self.assertIn("submit_action", body["messages"][0]["content"])
        self.assertTrue(body["tools"][0]["function"]["strict"])
        self.assertEqual(agent.modules["generation"].system, "Rules")
        fn["arguments"] = 'prefix {"action":"finish"}'
        with patch("urllib.request.urlopen", return_value=response(wire)), self.assertRaises(AgentError):
            agent.chat("again")

    def test_llama_and_lm_context_discovery(self):
        llama = ModelConfig(**(BASE | dict(backend="llama-cpp"))).build()
        with patch("urllib.request.urlopen", side_effect=[response({"data": [{"id": "nano"}]}),
                   response({"default_generation_settings": {"n_ctx": 4096}})]):
            self.assertEqual(llama.discover_context_length(), 4096)
        lm = ModelConfig(**(BASE | dict(backend="lm-studio"))).build()
        instance = dict(id="nano-1", config={"context_length": 2048})
        models = [dict(type="llm", key="nano", loaded_instances=[instance])]
        with patch("urllib.request.urlopen", return_value=response(dict(models=models))):
            self.assertEqual(lm.discover_context_length(), 2048)

    def test_chat_through_each_adapter(self):
        for backend in ADAPTERS:
            with self.subTest(backend=backend):
                cfg = ModelConfig(**(BASE | dict(backend=backend, reasoning_effort="high")))
                agent = Agent(modules=[cfg.build(api_key="test-key")])
                if backend == "perplexity-agent":
                    wire = dict(status="completed", output=[dict(type="message", role="assistant",
                                status="completed", content=[dict(type="output_text", text="ok")])])
                else:
                    wire = dict(model="nano", choices=[dict(message=dict(content="ok"), finish_reason="stop")])
                with patch("urllib.request.urlopen", return_value=response(wire)) as send:
                    self.assertEqual(agent.chat("hello"), "ok")
                request = send.call_args.args[0]
                self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
                payload = json.loads(request.data)
                if backend == "perplexity-agent":
                    self.assertEqual(payload["reasoning"]["effort"], "high")
                    self.assertEqual(request.full_url, cfg.url + "/agent")
                else:
                    self.assertEqual(payload["reasoning_effort"], "high")
                    self.assertEqual(request.full_url, cfg.url + "/chat/completions")

    def test_llama_snapshot_and_release(self):
        with tempfile.TemporaryDirectory() as root:
            server = Mock(base_url=BASE["url"])
            model = ModelConfig(**(BASE | dict(backend="llama-cpp", context_snapshot_dir=root)))
            provider = model.build(llama_server=server, api_key="test-key")

            def endpoint(request, timeout):
                self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
                if request.data is None:
                    return response([dict(id=0, is_processing=False)])
                name = json.loads(request.data)["filename"]
                if request.full_url.endswith("action=save"):
                    (Path(root) / name).write_bytes(b"kv")
                    return response(dict(id_slot=0, filename=name, n_saved=3, n_written=2))
                return response(dict(id_slot=0, filename=name, n_restored=3, n_read=2))

            with patch("urllib.request.urlopen", side_effect=endpoint):
                snapshot = provider.save_context()
                path = Path(provider.context_snapshot_reference(snapshot))
                self.assertTrue(path.exists())
                provider.restore_context(snapshot)
                self.assertFalse(path.exists())
            from contextlib import nullcontext
            server.released_worker.return_value = nullcontext()
            with provider.released_worker():
                server.released_worker.assert_called_once_with("nano")

    def test_lm_studio_restores_on_failure(self):
        lm = ModelConfig(**(BASE | dict(backend="lm-studio"))).build()
        loaded = dict(key="nano", type="llm", loaded_instances=[dict(id="old", config={"context_length": 2048})])
        restored = dict(key="nano", type="llm", loaded_instances=[dict(id="new")])
        replies = [dict(models=[loaded]), dict(instance_id="old"), dict(models=[]), dict(models=[]),
                   dict(status="loaded", instance_id="new"), dict(models=[restored])]
        with patch.object(lm, "_model_lifecycle_request", side_effect=replies) as send:
            with self.assertRaisesRegex(ValueError, "example"):
                with lm.released_worker():
                    raise ValueError("example")
        self.assertEqual(send.call_args_list[4].args[1]["context_length"], 2048)
        self.assertEqual(lm.model, "new")
