"""Public client tests use synthetic settings, transport and tokenizer only."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mem.apply import main, status_report
from mem.engine import EngineV0, load_tokenizer
from mem.file_store import FileStore, conversation, no_conversations
from mem.dump import ReadySettings
from mem.site import Remote, Site, code_sha
from mem.ssh_host import SshHost
from mem.test_reload import FakeHost, OLD, NEW
from mem.usecase import Current, apply, write


class TestClient(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="apply-"))
        self.home = self.root / "data"
        self.config = self.root / "site.json"
        (self.root / "connection").write_bytes(b"")
        (self.root / "vocab").write_bytes(b"{}")
        frame = patch("mem.site.FRAME", ((2, 9), ((31,)*260, (32,)*270), hashlib.sha256(b"{}").hexdigest()))
        frame.start()
        self.addCleanup(frame.stop)
        self.config.write_bytes(json.dumps(dict(
            rank0="first", rank1="second", repo="~/fixture", port=12345, ssh_config="connection", tokenizer="vocab",
            serve=["~/fixture/model-runner", "serve", "~/fixture/weights"], env=[{}, {}])).encode())
        self.site = Site.read(self.config)

    def test_digest_checked_before_import(self):
        (self.root / "vocab").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "tokenizer_sha256"):
            load_tokenizer(self.site)

    def test_engine_frames_lf_and_reloads(self):
        host = FakeHost()
        calls = []

        def encode(text):
            calls.append(text)
            return [44]

        engine = EngineV0(self.site, host, encode)
        self.assertEqual(engine.count_rows("文"), 3)
        engine.load("文", NEW.version)
        self.assertEqual(set(calls), {"文\n"})
        self.assertEqual(host.prompts[0][:4], [2, 9, 44, 10])
        self.assertEqual(host.current, NEW)

    def test_over_limit_no_host(self):
        host = FakeHost()
        with FileStore(self.home) as store:
            write(store, "性格", "文")
            result = apply(store, EngineV0(self.site, host, lambda text: [1]*2047))
            self.assertIn("2048", result.reason)
        self.assertFalse(host.calls)

    def test_an_empty_memory_is_refused_by_name(self):
        with patch.dict(os.environ, {"MERNIE_HOME": str(self.home)}), patch("mem.apply.SshHost") as host, \
             redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--site", str(self.config)]), 1)
            self.assertIn("the memory is empty", output.getvalue())
            host.return_value.lock.assert_not_called()

    def test_the_dry_run_names_a_memory_that_is_too_long(self):
        with FileStore(self.home) as store:
            write(store, "性格", "文")
        with patch.dict(os.environ, {"MERNIE_HOME": str(self.home)}), redirect_stdout(io.StringIO()) as output, \
             patch("mem.engine.load_tokenizer", return_value=lambda text: [55] * 2047):
            self.assertEqual(main(["--dry-run", "--site", str(self.config)]), 1)
            self.assertIn("Memory needs 2049 prefill rows", output.getvalue())

    def test_missing_or_blank_site_never_opens_a_host(self):
        for value in (None, "", "  "):
            with self.subTest(value=value), patch.dict(os.environ, {"MERNIE_HOME": str(self.home)}), \
                 patch("mem.apply.SshHost") as host, redirect_stdout(io.StringIO()) as output:
                if value is None:
                    os.environ.pop("MERNIE_SITE", None)
                else:
                    os.environ["MERNIE_SITE"] = value
                self.assertNotEqual(main(["--status"]), 0)
                self.assertIn("provide --site or MERNIE_SITE", output.getvalue())
                host.assert_not_called()

    def test_a_home_path_works_where_the_shell_leaves_it_alone(self):
        with patch.dict(os.environ, {"HOME": str(self.root), "USERPROFILE": str(self.root), "MERNIE_HOME": str(self.home)}), \
             redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--dry-run", "--site", "~/site.json"]), 0, output.getvalue())

    def test_writer_contention_stops_before_host(self):
        with FileStore(self.home), patch.dict(os.environ, {"MERNIE_HOME": str(self.home)}), \
             patch("mem.apply.SshHost") as host, redirect_stdout(io.StringIO()) as output:
            self.assertNotEqual(main(["--site", str(self.config)]), 0)
            self.assertIn("writer", output.getvalue())
            host.assert_not_called()

    def test_open_conversation_stops_only_the_reload(self):
        host = FakeHost()
        with FileStore(self.home) as store:
            write(store, "性格", "文")
        with conversation(self.home), patch.dict(os.environ, {"MERNIE_HOME": str(self.home)}), \
             patch("mem.engine.load_tokenizer", return_value=lambda text: [55]), \
             patch("mem.apply.SshHost", return_value=host):
            for option, stopped in ((["--status"], False), (["--dry-run"], False), ([], True)):
                with self.subTest(option=option), redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main([*option, "--site", str(self.config)]) != 0, stopped)
                    self.assertEqual("conversation" in output.getvalue(), stopped)
        self.assertEqual(host.calls, ["status"])

    def test_conversations_share_and_a_reload_is_alone(self):
        child = [sys.executable, "-B", "-c", "import sys; from pathlib import Path; from mem.file_store import *\n"
                 "with globals()[sys.argv[1]](Path(sys.argv[2])): pass"]
        def other(name):
            return subprocess.run([*child, name, str(self.home)], cwd=Path(__file__).resolve().parents[1],
                                  capture_output=True).returncode == 0
        with conversation(self.home):
            self.assertTrue(other("conversation"))
            self.assertFalse(other("no_conversations"))
        with no_conversations(self.home):
            self.assertFalse(other("conversation"))
            self.assertFalse(other("no_conversations"))
        self.assertTrue(other("no_conversations"))

    def test_dry_run_never_opens_a_session(self):
        with FileStore(self.home) as store:
            write(store, "性格", "文")
        with patch.dict(os.environ, {"MERNIE_HOME": str(self.home)}), \
             patch("mem.engine.load_tokenizer", return_value=lambda text: [55]), \
             patch("mem.apply.SshHost") as host, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--dry-run", "--site", str(self.config)]), 0)
            self.assertEqual(json.loads(output.getvalue())["prompts"], 2)
            host.return_value.lock.assert_not_called()
        self.assertFalse((self.home/"applied.log").exists())

    def test_status_is_read_only_and_one_line(self):
        host = FakeHost()
        with FileStore(self.home) as store:
            write(store, "性格", "文")
        with patch.dict(os.environ, {"MERNIE_HOME": str(self.home)}), \
             patch("mem.apply.SshHost", return_value=host), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--status", "--site", str(self.config)]), 0)
        self.assertEqual(len(output.getvalue().splitlines()), 1)
        record = json.loads(output.getvalue())
        self.assertEqual(record["state"], "stale")
        self.assertEqual(record["loaded"], OLD.version)
        self.assertEqual(record["local"], hashlib.sha256("文".encode()).hexdigest())
        self.assertEqual(host.calls, ["status"])
        self.assertFalse((self.home/"applied.log").exists())

    def test_unchanged_local_version_cannot_hide_status_mismatch(self):
        host = FakeHost()
        host.current = NEW
        with FileStore(self.home) as store:
            write(store, "性格", "文")
            version = hashlib.sha256("文".encode()).hexdigest()
            store.append("applied", (version + "｜2026-01-01T00:00:00+00:00\n").encode())
        with patch.dict(os.environ, {"MERNIE_HOME": str(self.home)}), \
             patch("mem.engine.load_tokenizer", return_value=lambda text: [55]), \
             patch("mem.apply.SshHost", return_value=host), redirect_stdout(io.StringIO()) as output:
            self.assertNotEqual(main(["--site", str(self.config)]), 0)
            self.assertIn("mismatch", output.getvalue())
            self.assertEqual(host.calls, ["status"])

    def test_applied_version_is_loaded_again_unless_it_is_the_one_serving(self):
        text = "文"
        version = hashlib.sha256(text.encode()).hexdigest()
        with FileStore(self.home) as store:
            write(store, "性格", text)
            store.append("applied", (version + "｜2026-01-01T00:00:00+00:00\n").encode())
        for case, running, current, state in (("serving", True, version, "unchanged"),
                                              ("stopped", False, version, "applied"),
                                              ("another home", True, OLD.version, "applied")):
            host = FakeHost(Current(current, OLD.sha256, OLD.rows))
            if not running:
                host.running, host.ready = False, None
            with self.subTest(case=case), patch.dict(os.environ, {"MERNIE_HOME": str(self.home)}), \
                 patch("mem.engine.load_tokenizer", return_value=lambda text: [55]), \
                 patch("mem.apply.SshHost", return_value=host), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["--site", str(self.config)]), 0, output.getvalue())
                self.assertEqual(json.loads(output.getvalue())["state"], state)
                self.assertEqual(("up", version) in host.calls, state == "applied")
                self.assertEqual((host.running, host.current.version), (True, version))

    def test_stop_needs_no_agreement_and_no_open_chat(self):
        host = FakeHost()
        host.current = NEW  # what the host records no longer matches what it serves
        with patch.dict(os.environ, {"MERNIE_HOME": str(self.home)}), patch("mem.apply.SshHost", return_value=host):
            with conversation(self.home), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["--stop", "--site", str(self.config)]), 1)
                self.assertIn("conversation", output.getvalue())
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["--stop", "--site", str(self.config)]), 0)
        self.assertEqual(json.loads(output.getvalue()), {"state": "stopped"})
        self.assertEqual(host.calls, ["down"])

    def test_status_mismatch_is_explicit(self):
        host = FakeHost()
        host.current = NEW
        with host.lock():
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                status_report(host.status(), NEW.version, self.site)

    def test_version_rejected_before_transport(self):
        host = SshHost(self.site)
        for bad in ("", "../escape", "f"*63, "F"*64, "b"*64+"\n", "none"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "version"):
                host.up(bad)
            with self.assertRaisesRegex(ValueError, "version"):
                host.dump(bad, [[2, 9, 77, 10]])
            with self.assertRaisesRegex(ValueError, "version"):
                host.set_current(Current(bad, "2"*64, 3))

    def test_one_ssh_process_and_no_prompt_in_argv(self):
        def response(cmd, value):
            return (json.dumps({"ok": True, "value": value}) + "\n== mernie-serve " +
                    cmd + " finished ok\n").encode()
        data = response("lock", None) + response("dump", [{"rows":3, "sha256":"a"*64}])
        with patch("mem.ssh_host.subprocess.Popen") as popen:
            proc = popen.return_value
            proc.__enter__.return_value = proc
            proc.stdout = io.BytesIO(data)
            commands = []
            proc.stdin.write.side_effect = commands.append
            host = SshHost(self.site)
            with host.lock():
                host.dump(NEW.version, [[2, 9, 123456, 10]])
            popen.assert_called_once()
            argv = popen.call_args.args[0]
            self.assertIsInstance(argv, list)
            self.assertIn("-F", argv)
            self.assertIn("~/fixture/host/serve.py", argv)
            first = json.loads(commands[0])
            self.assertEqual(first["code"], code_sha())
            self.assertEqual(Remote.parse(first["config"]), self.site.remote)
            self.assertEqual(ReadySettings.parse(first["memory"]), self.site.ready)
            self.assertIn("BatchMode=yes", argv)
            self.assertNotIn("123456", " ".join(argv))
            self.assertTrue(commands)
