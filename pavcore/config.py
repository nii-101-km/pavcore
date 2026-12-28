"""Portable model and adapter settings."""
from dataclasses import asdict, dataclass, fields
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit


class ConfigError(ValueError):
    """Invalid or incompatible configuration."""


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"Duplicate field: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class ModelConfig:
    backend: str
    url: str
    model: str
    temperature: float = 0.3
    max_tokens: int = 2048
    timeout: float = 120
    reasoning_effort: str = "default"
    action_format: str = "json_schema"
    ninfer_snapshots: bool = False
    context_snapshot_dir: str | None = None

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or not all(isinstance(k, str) for k in data):
            raise ConfigError(f"{cls.__name__} requires a JSON object")
        unknown = data.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ConfigError("Unknown fields: " + ", ".join(sorted(unknown)))
        try:
            return cls(**data)
        except TypeError as exc:
            raise ConfigError(str(exc)) from exc

    @classmethod
    def load(cls, path):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load {path}: {exc}") from exc
        return cls.from_dict(data)

    @classmethod
    def preset(cls, name):
        root = Path(__file__).parent / "profiles" / "models"
        available = {path.stem: path for path in root.glob("*.json")}
        if not isinstance(name, str) or name not in available:
            raise ConfigError(f"Unknown preset. Available: {', '.join(sorted(available))}")
        return cls.load(available[name])

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
                              encoding="utf-8")

    def __post_init__(self):
        from .adapters import ADAPTERS
        if not isinstance(self.backend, str) or self.backend not in ADAPTERS:
            raise ConfigError("Unknown backend. Supported: " + ", ".join(ADAPTERS))
        for name, limit in (("model", 256), ("url", 1024)):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or len(value) > limit:
                raise ConfigError(f"Invalid {name}")
            try:
                value.encode("utf-8")
            except UnicodeError as exc:
                raise ConfigError(f"Invalid {name}") from exc
            object.__setattr__(self, name, value.strip())
        try:
            url = urlsplit(self.url)
            if (url.scheme not in ("http", "https") or not url.hostname or url.port == 0
                    or url.username is not None or not url.path.rstrip("/").endswith("/v1")
                    or any(c.isspace() or not c.isprintable() or c in "?#\\" for c in self.url)):
                raise ValueError
        except ValueError:
            raise ConfigError("Expected HTTP(S) URL ending in /v1 without credentials, query or fragment") from None
        object.__setattr__(self, "url", self.url.rstrip("/"))
        if type(self.temperature) not in (int, float) or not 0 <= self.temperature <= 2:
            raise ConfigError("temperature must be between 0 and 2")
        if type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 1048576:
            raise ConfigError("max_tokens must be an integer from 1 to 1048576")
        if type(self.timeout) not in (int, float) or not 0 < self.timeout <= sys.float_info.max:
            raise ConfigError("timeout must be finite and positive")
        if self.reasoning_effort not in ("default", "none", "minimal", "low", "medium", "high", "xhigh", "max"):
            raise ConfigError("Invalid reasoning_effort")
        if self.action_format not in ("json_schema", "strict_tool"):
            raise ConfigError("Invalid action_format")
        if type(self.ninfer_snapshots) is not bool:
            raise ConfigError("ninfer_snapshots must be boolean")
        if self.backend != "ninfer" and (self.ninfer_snapshots or self.action_format == "strict_tool"):
            raise ConfigError("strict_tool and ninfer_snapshots require ninfer")
        if self.context_snapshot_dir is not None and (
                self.backend != "llama-cpp" or not isinstance(self.context_snapshot_dir, str)
                or not self.context_snapshot_dir.strip() or "\x00" in self.context_snapshot_dir):
            raise ConfigError("context_snapshot_dir requires llama-cpp and a directory name")

    def build(self, *, api_key="", llama_server=None):
        """Create an independent provider without connecting or starting a process."""
        from .adapters import adapter_class
        provider = adapter_class(self.backend)(self.url, self.model, api_key, self.timeout,
                                               self.temperature, self.max_tokens, llama_server=llama_server)
        provider.reasoning_effort = None if self.reasoning_effort == "default" else self.reasoning_effort
        if self.backend == "ninfer":
            provider.strict_action_tool = self.action_format == "strict_tool"
            provider.ninfer_snapshots = self.ninfer_snapshots
        if self.backend == "llama-cpp":
            provider.context_snapshot_dir = self.context_snapshot_dir
        return provider
