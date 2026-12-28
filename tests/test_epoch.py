import unittest

from pavcore import Session
from pavcore.types import AgentError, ProviderTurn


class FakeContext:
    def __init__(self):
        self.resets = 0

    def build(self, *args, **kwargs):
        return []

    def reset(self):
        self.resets += 1


class FakeStorage:
    def __init__(self):
        self.calls = []
        self.fail = False

    def load(self):
        return None

    def save(self, snapshot, boundary, turn=None):
        if self.fail:
            raise OSError("write failed")
        self.calls.append((boundary, snapshot))


def make_session(storage=None):
    context = FakeContext()
    session = Session(storage=storage)
    session.start({"context": context})
    return session, context


def commit(session, number):
    session._enter()
    try:
        session._commit(f"q{number}", ProviderTurn(f"a{number}", "", "stop"))
    finally:
        session._lock.release()


class EpochTests(unittest.TestCase):
    def test_advance_carries_suffix_and_increments_once(self):
        session, context = make_session()
        for n in (1, 2, 3):
            commit(session, n)
        session._advance_context(start=1)
        state = session.state
        self.assertEqual(state["context_epoch"], 1)
        self.assertEqual(state["context_start"], 1)
        self.assertEqual(len(state["history"]), 3)
        self.assertEqual([t["user"] for t in state["history"][state["context_start"]:]], ["q2", "q3"])
        self.assertEqual(context.resets, 0)

    def test_advance_rejects_invalid_boundaries_and_types(self):
        storage = FakeStorage()
        session, _ = make_session(storage)
        commit(session, 1)
        commit(session, 2)
        session._advance_context(start=1)
        before = session.state
        calls = len(storage.calls)
        for bad in (0, 3, -1):
            with self.subTest(start=bad):
                with self.assertRaises(ValueError):
                    session._advance_context(start=bad)
        for bad in (True, 1.0, "1", None):
            with self.subTest(start=bad):
                with self.assertRaises(TypeError):
                    session._advance_context(start=bad)
        self.assertEqual(session.state, before)
        self.assertEqual(len(storage.calls), calls)

    def test_advance_write_error_fails_closed(self):
        storage = FakeStorage()
        session, _ = make_session(storage)
        commit(session, 1)
        storage.fail = True
        with self.assertRaises(OSError):
            session._advance_context(start=0)
        self.assertTrue(session._storage_failed)
        self.assertEqual(session.state["context_epoch"], 0)
        self.assertEqual(session.state["context_start"], 0)
        with self.assertRaises(AgentError):
            session._enter()

    def test_advance_rejects_pending_and_storage_failed(self):
        session, _ = make_session()
        commit(session, 1)
        session._state["pending"] = {"action": "x"}
        with self.assertRaises(AgentError):
            session._advance_context(start=0)
        session._state["pending"] = None
        session._storage_failed = True
        with self.assertRaises(AgentError):
            session._advance_context(start=0)
        self.assertEqual(session.state["context_epoch"], 0)

    def test_manual_reset_calls_context_and_advances_to_turn_id(self):
        session, context = make_session()
        commit(session, 1)
        commit(session, 2)
        session.reset_context()
        self.assertEqual(context.resets, 1)
        self.assertEqual(session.state["context_epoch"], 1)
        self.assertEqual(session.state["context_start"], 2)
        self.assertEqual(len(session.state["history"]), 2)

    def test_closed_session_rejects_advance_and_reset(self):
        session, context = make_session()
        commit(session, 1)
        session.close()
        with self.assertRaises(AgentError):
            session._advance_context(start=0)
        with self.assertRaises(AgentError):
            session.reset_context()
        self.assertEqual(context.resets, 0)
        self.assertEqual(session.state["context_epoch"], 0)


if __name__ == "__main__":
    unittest.main()
