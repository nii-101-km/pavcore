from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import unittest

import pavcore
from pavcore import Cancelled, Event, Kernel, KernelError, Module, Stop


@dataclass(frozen=True)
class Tick(Event):
    number: int


class Counter(Module):
    name = "counter"

    def on_event(self, event):
        return Stop(event.number) if event.number == 50 else Tick(event.number + 1)


class KernelTests(unittest.TestCase):
    def test_isolated_no_site_packages(self):
        script = """
import sys
sys.path.insert(0, sys.argv[1])
from pavcore import Kernel, Event, Stop, Module
class Local(Module):
    name = "only"
    def on_event(self, event):
        return Stop(42)
with Kernel([Local()]) as kernel:
    assert kernel.run(Event()) == 42
assert 'jsonschema' not in sys.modules
assert {k for k in sys.modules if k.startswith('pavcore.')} == {'pavcore.kernel'}
"""
        subprocess.run([sys.executable, "-ISB", "-c", script,
                        str(Path(pavcore.__file__).resolve().parents[1])], check=True)

    def test_dependencies_delivery_and_cleanup(self):
        log = []

        class Listener(Module):
            def __init__(self, name, *requires):
                self.name, self.requires = name, requires

            def start(self, modules):
                log.append("+" + self.name)

            def on_event(self, event):
                log.append(self.name)
                if self.name == "second":
                    return Stop("ok")

            def close(self):
                log.append("-" + self.name)

        with Kernel([Listener("second", "first"), Listener("first"), Listener("third")]) as kernel:
            self.assertEqual(kernel.run(Event()), "ok")
            with self.assertRaises(TypeError):
                kernel.modules["other"] = Counter()
        kernel.close()
        self.assertEqual(log, ["+first", "+second", "+third", "first", "second", "third",
                               "-third", "-second", "-first"])
        with self.assertRaisesRegex(KernelError, "closed"):
            kernel.run(Event())

    def test_preflight_before_start(self):
        log = []

        class A(Module):
            name = "a"
            requires = ("b",)

            def start(self, modules):
                log.append("a")

        class B(A):
            name = "b"
            requires = ("a",)

        for parts in ([A()], [A(), B()], [A(), A()], [object()]):
            with self.assertRaises(KernelError):
                Kernel(parts)
        self.assertFalse(log)

    def test_partial_start_preserves_original_failure(self):
        log = []

        class First(Module):
            name = "first"

            def close(self):
                log.append("first")
                raise ValueError("cleanup")

        class Failed(Module):
            name = "failed"

            def start(self, modules):
                raise LookupError("original")

            def close(self):
                log.append("failed")

        with self.assertRaisesRegex(LookupError, "original"):
            Kernel([First(), Failed()])
        self.assertEqual(log, ["failed", "first"])

    def test_cancellation_and_no_implicit_limit(self):
        with Kernel([Counter()]) as kernel:
            with self.assertRaises(Cancelled):
                kernel.run(Tick(0), should_cancel=lambda: True)
            self.assertEqual(kernel.run(Tick(0)), 50)

    def test_handler_exception_propagates_once(self):
        errors = []

        class Failure(Module):
            name = "failure"

            def on_event(self, event):
                errors.append(event)
                raise ValueError("domain failure")

        with Kernel([Failure()]) as kernel:
            with self.assertRaisesRegex(ValueError, "domain failure"):
                kernel.run(Tick(1))
        self.assertEqual(errors, [Tick(1)])

    def test_invalid_or_conflicting_transitions(self):
        class Another(Counter):
            name = "another"

        class Invalid(Module):
            name = "invalid"

            def on_event(self, event):
                return {"next": "event"}

        for modules in ([], [Counter(), Another()], [Invalid()]):
            with Kernel(modules) as kernel, self.assertRaises(KernelError):
                kernel.run(Tick(0))

    def test_reentry_rejected(self):
        class Reenter(Module):
            name = "nested"

            def on_event(self, event):
                kernel.run(event)

        with Kernel([Reenter()]) as kernel, self.assertRaisesRegex(KernelError, "busy"):
            kernel.run(Event())
