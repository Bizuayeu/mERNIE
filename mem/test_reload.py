"""Reload without a real launcher, network or tokenizer."""
from contextlib import contextmanager
from dataclasses import replace
import unittest

from mem.dump import ReadySettings
from mem.test_memory import FakeStore
from mem.usecase import Current, DumpResult, HostStatus, ReloadError, apply, reload, write


SETTINGS = ReadySettings.parse({})
OLD = Current("a"*64, "1"*64, 5)
NEW = Current("b"*64, "2"*64, 3)
PADS = ([31]*260, [32]*270)


def line(ready):
    return (f"ernie5_5: memory of {ready.rows} rows in 6 DSA layers loaded, sha256 {ready.sha256}; "
            f"its branch on layers {ready.mask:#x}, alpha {ready.alpha}, q offset {ready.offset}, merge {ready.merge}")


class FakeHost:
    def __init__(self, previous=OLD):
        self.calls = []
        self.locked = False
        self.current = previous
        self.running = True
        self.ready = SETTINGS.expected(previous.rows, previous.sha256) if previous else None
        self.replies = {None: None, OLD.version: self.ready,
                        NEW.version: SETTINGS.expected(NEW.rows, NEW.sha256)}
        self.dumps = [DumpResult(NEW.rows, NEW.sha256)] * 2
        self.fail = {}

    @contextmanager
    def lock(self):
        assert not self.locked
        self.locked = True
        try:
            yield
        finally:
            self.locked = False

    def record(self, call):
        assert self.locked
        self.calls.append(call)
        if call in self.fail:
            raise RuntimeError(self.fail[call])

    def status(self):
        self.record("status")
        return HostStatus(self.running, self.ready, self.current)

    def down(self):
        self.record("down")
        self.running = False
        self.ready = None

    def dump(self, version, prompts):
        assert not self.running
        self.record("dump")
        self.prompts = prompts
        self.replies.setdefault(version, self.replies[NEW.version])
        return self.dumps

    def up(self, version):
        assert not self.running
        self.running = True  # A failed start can leave a partial service.
        self.record(("up", version))
        self.ready = self.replies[version]
        return line(self.ready) if self.ready else None

    def set_current(self, current):
        self.record(("set_current", current))
        self.current = current


def run(host, version=NEW.version, settings=SETTINGS):
    return reload(host, version, [2, 9], [77], PADS, settings)


class ReloadTests(unittest.TestCase):
    def test_publish_only_after_verified_start(self):
        host = FakeHost()
        run(host)
        self.assertEqual(host.calls, ["status", "down", "dump", ("up", NEW.version), ("set_current", NEW)])
        self.assertEqual(host.current, NEW)
        self.assertEqual(host.prompts, [[2, 9, 77, 10, *p] for p in PADS])
        self.assertFalse(host.locked)

    def test_long_request_needs_only_one_dump(self):
        host = FakeHost(None)
        host.dumps = [DumpResult(256, NEW.sha256)]
        host.replies[NEW.version] = SETTINGS.expected(256, NEW.sha256)
        reload(host, NEW.version, [2, 9], [77]*254, (), SETTINGS)
        self.assertEqual(len(host.prompts), 1)
        self.assertEqual(host.current.rows, 256)

    def test_bad_padding_is_rejected_before_shutdown(self):
        for pads in (PADS[:1], (PADS[0], PADS[0]), (PADS[0], []), (PADS[0], [42]*2046)):
            host = FakeHost()
            with self.assertRaises(ValueError):
                reload(host, NEW.version, [2, 9], [77], pads, SETTINGS)
            self.assertNotIn("down", host.calls)

    def test_dump_mismatch_never_starts_candidate(self):
        good = DumpResult(NEW.rows, NEW.sha256)
        for results in ([good, replace(good, sha256="3"*64)], [replace(good, rows=4)]*2,
                        [good], [], [good]*3, [replace(good, sha256="bad")]*2):
            with self.subTest(results=results):
                host = FakeHost()
                host.dumps = results
                with self.assertRaisesRegex(ReloadError, "dump verification"):
                    run(host)
                self.assertEqual(host.calls, ["status", "down", "dump", ("up", OLD.version)])
                self.assertEqual(host.current, OLD)
                self.assertEqual(host.ready, host.replies[OLD.version])

    def test_live_mismatch_cannot_stop_any_service(self):
        for host in (FakeHost(), FakeHost(None)):
            if host.current is None:
                host.ready = SETTINGS.expected(NEW.rows, NEW.sha256)
            elif host.ready is not None:
                host.ready = replace(host.ready, sha256="f"*64)
            with self.assertRaisesRegex(ReloadError, "status.*mismatch"):
                run(host)
            self.assertEqual(host.calls, ["status"])
            self.assertFalse(host.locked)

    def test_running_without_memory_disagrees_with_current(self):
        host = FakeHost()
        host.ready = None
        with self.assertRaisesRegex(ReloadError, "status.*mismatch"):
            run(host)
        self.assertEqual(host.calls, ["status"])

    def test_ready_mismatch_restores_previous_settings(self):
        host = FakeHost()
        with self.assertRaisesRegex(ReloadError, "ready.*merge"):
            run(host, settings=ReadySettings.parse({"merge": "add"}))
        self.assertEqual(host.calls, ["status", "down", "dump", ("up", NEW.version),
                                      "down", ("up", OLD.version)])
        self.assertEqual(host.current, OLD)
        self.assertEqual(host.ready, host.replies[OLD.version])

    def test_both_ready_lines_wrong_leave_stopped(self):
        host = FakeHost()
        host.replies[NEW.version] = replace(host.replies[NEW.version], offset=12)
        host.replies[OLD.version] = replace(host.replies[OLD.version], alpha=0.5)
        with self.assertRaisesRegex(ReloadError, "ready.*offset.*restore.*alpha"):
            run(host)
        self.assertEqual(host.calls, ["status", "down", "dump", ("up", NEW.version),
                                      "down", ("up", OLD.version), "down"])
        self.assertFalse(host.running)
        self.assertEqual(host.current, OLD)

    def test_initial_dump_failure_restores_plain_or_rejects_unexpected_memory(self):
        host = FakeHost(None)
        host.fail["dump"] = "cached prefix"
        with self.assertRaisesRegex(ReloadError, "dump.*cached prefix"):
            run(host)
        self.assertTrue(host.running)
        self.assertIsNone(host.ready)
        self.assertEqual(host.calls[-1], ("up", None))
        host.replies[None] = SETTINGS.expected(3, NEW.sha256)
        with self.assertRaisesRegex(ReloadError, "cached prefix.*restore.*memory"):
            run(host)
        self.assertFalse(host.running)
        self.assertIsNone(host.current)

    def test_stopped_service_restores_recorded_version_if_dump_fails(self):
        host = FakeHost()
        host.running, host.ready = False, None
        host.fail["dump"] = "bad prefix tokens"
        with self.assertRaisesRegex(ReloadError, "dump.*bad prefix tokens"):
            run(host)
        self.assertEqual(host.ready, host.replies[OLD.version])
        self.assertTrue(host.running)
        self.assertEqual(host.current, OLD)

    def test_failed_restore_start_is_stopped_without_another_attempt(self):
        host = FakeHost()
        host.fail[("up", NEW.version)] = "bad copy"
        host.fail[("up", OLD.version)] = "unavailable"
        with self.assertRaisesRegex(ReloadError, "up.*bad copy.*restore.*unavailable"):
            run(host)
        self.assertEqual(host.calls, ["status", "down", "dump", ("up", NEW.version),
                                      "down", ("up", OLD.version), "down"])
        self.assertFalse(host.running)
        self.assertFalse(host.locked)
        self.assertEqual(host.current, OLD)

    def test_status_and_shutdown_errors_do_not_start_a_second_service(self):
        for stage in ("status", "down"):
            host = FakeHost()
            host.fail[stage] = "busy"
            with self.assertRaisesRegex(ReloadError, stage + ".*busy"):
                run(host)
            self.assertEqual(host.calls[-1], stage)
            self.assertTrue(host.running)
            self.assertFalse(host.locked)

    def test_start_and_publication_exceptions_restore_once(self):
        for call in (("up", NEW.version), ("set_current", NEW)):
            host = FakeHost()
            host.fail[call] = "failed"
            with self.assertRaisesRegex(ReloadError, f"{call[0]}.*failed"):
                run(host)
            self.assertEqual(host.current, OLD)
            self.assertEqual(host.calls[-2:], ["down", ("up", OLD.version)])
            self.assertTrue(host.running)

    def test_failed_load_does_not_advance_applied_and_next_apply_retries(self):
        host, store = FakeHost(), FakeStore()

        class Engine:
            max_rows = 2048

            def count_rows(self, text):
                return 3

            def load(self, text, version):
                run(host, version)

        engine = Engine()
        write(store, "性格", "短く")
        host.fail["dump"] = "bad rows"
        with self.assertRaisesRegex(ReloadError, "dump.*bad rows"):
            apply(store, engine)
        self.assertEqual(store.rows("applied"), [])
        host.fail.clear()
        result = apply(store, engine)
        self.assertEqual(result.version, host.current.version)
        self.assertEqual(host.calls.count("dump"), 2)
        self.assertEqual(len(store.rows("applied")), 1)
