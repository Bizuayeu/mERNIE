"""Exercise the same append-only logs through a real stdio client and server."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import call, patch

from mem.file_store import FileStore, conversation, memory_home
from mem.usecase import recall, write

ROOT = Path(__file__).resolve().parents[1]
SERVER = [sys.executable, "-B", "-m", "mem.mcp_server"]


class FileTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="mernie-"))

    def run_module(self, command, data=b""):
        return subprocess.run(command, cwd=ROOT, input=data, capture_output=True,
                              env={**os.environ, "MERNIE_HOME": str(self.home)})

    def test_settings(self):
        for env in ({}, {"MERNIE_HOME": ""}, {"MERNIE_HOME": "  "}):
            self.assertEqual(memory_home(env), Path.home() / ".mernie")
        self.assertEqual(memory_home({"MERNIE_HOME": str(self.home)}), self.home)
        for path in ("relative", str(ROOT / "data"), str(ROOT / "README.md"), "bad\npath"):
            with self.subTest(path=path), self.assertRaises(ValueError) as error:
                memory_home({"MERNIE_HOME": path})
            self.assertIn("MERNIE_HOME", str(error.exception))
            self.assertIn(repr(path), str(error.exception))

    @unittest.skipUnless(os.name == "nt", "Windows access lists")
    def test_new_directory_inherits_its_parents_access(self):
        # Python turns mode 0o700 into an owner-only list. Files written from an elevated shell
        # belong to Administrators, so the same user could not read them from a normal one.
        for number, make in enumerate((FileStore, conversation)):
            home = self.home / str(number)
            with make(home):
                pass
            listing = subprocess.run(["icacls", str(home)], capture_output=True).stdout
            rules = [line for line in listing.splitlines() if b":(" in line]
            self.assertTrue(rules)
            self.assertFalse([rule for rule in rules if b"(I)" not in rule])

    def test_bytes_offsets_and_restart(self):
        with FileStore(self.home) as store:
            write(store, "事実", "花｜赤｜春｜係")
            before = {p: p.read_bytes() for p in self.home.glob("*.log")}
            write(store, "事実", "花｜白｜夏｜係")
            write(store, "エピソード", "夏｜花｜喜び1｜咲いた｜水")
        with FileStore(self.home) as store:
            result = recall(store, "花")
            self.assertEqual(result.fact, "花｜白｜夏｜係")
            self.assertEqual(result.episodes, ("夏｜花｜喜び1｜咲いた｜水",))
        self.assertEqual(len(before), 2)
        for path, prefix in before.items():
            data = path.read_bytes()
            self.assertTrue(data.startswith(prefix))
            self.assertGreater(len(data), len(prefix))
        for path in self.home.glob("*.log"):
            self.assertNotIn(b"\r", path.read_bytes())

    def test_single_writer_across_processes_and_release(self):
        with FileStore(self.home):
            blocked = self.run_module(SERVER)
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn(b"writer", blocked.stderr)
        self.assertEqual(self.run_module(SERVER).returncode, 0)

    def server(self):
        """A live MCP server, as OpenCode keeps one for each working directory."""
        process = subprocess.Popen(SERVER, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   env={**os.environ, "MERNIE_HOME": str(self.home)})
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.stdin.close)

        def request(method, **params):
            process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode() + b"\n")
            process.stdin.flush()
            return json.loads(process.stdout.readline())["result"]

        request("ping")
        return lambda layer, body: request("tools/call", name="write", arguments={"layer": layer, "body": body})

    def test_two_live_servers_write_the_same_memory(self):
        first, second = self.server(), self.server()
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(lambda call, name: [call("事実", f"{name}{i}｜赤｜春｜係") for i in range(15)], *pair)
                    for pair in ((first, "花"), (second, "鳥"))]
            results = [r for job in jobs for r in job.result()]
        self.assertFalse([r for r in results if r["isError"]])
        with FileStore(self.home) as store:
            self.assertEqual(len(store.rows("facts")), 30)
            for name in ("花", "鳥"):
                for i in range(15):
                    self.assertEqual(recall(store, f"{name}{i}").fact, f"{name}{i}｜赤｜春｜係")

    def test_busy_memory_fails_the_call_and_keeps_the_server(self):
        call = self.server()
        with FileStore(self.home):
            busy = call("性格", "短く")
        self.assertTrue(busy["isError"])
        self.assertIn("記録していません", busy["content"][0]["text"])
        self.assertFalse((self.home / "notes.log").exists())
        self.assertFalse(call("性格", "短く")["isError"])

    def test_damage_after_start_fails_the_call(self):
        call = self.server()
        (self.home / "index.log").write_bytes(b"unfinished")
        failed = call("性格", "短く")
        self.assertTrue(failed["isError"])
        self.assertIn("index.log", failed["content"][0]["text"])
        self.assertFalse((self.home / "notes.log").exists())

    def test_unfinished_tail_blocks_start_and_append(self):
        log = self.home / "index.log"
        with FileStore(self.home) as store:
            log.write_bytes(b"unfinished")
            with self.assertRaisesRegex(ValueError, "LF"):
                store.append("index", b"next\n")
        stopped = self.run_module(SERVER)
        self.assertNotEqual(stopped.returncode, 0)
        self.assertIn(b"index.log", stopped.stderr)
        self.assertIn(b"LF", stopped.stderr)
        self.assertEqual(log.read_bytes(), b"unfinished")

    def exchange(self, calls):
        requests = [{"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                    {"method": "notifications/initialized"}, {"id": 2, "method": "tools/list"}]
        for i, (name, args) in enumerate(calls, 3):
            requests.append({"id": i, "method": "tools/call", "params": {"name": name, "arguments": args}})
        data = "".join(json.dumps({"jsonrpc": "2.0", **r}, ensure_ascii=False) + "\n" for r in requests)
        proc = self.run_module(SERVER, data.encode())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn(b"\r", proc.stdout)
        replies = [json.loads(row) for row in proc.stdout.splitlines()]
        self.assertEqual([r["id"] for r in replies], list(range(1, len(calls) + 3)))
        self.assertEqual(replies[0]["result"]["protocolVersion"], "2025-06-18")
        tools = replies[1]["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["write", "recall"])
        for tool in tools:
            self.assertTrue(all(k.isascii() for k in tool["inputSchema"]["properties"]))
        return [r["result"] for r in replies[2:]]

    def test_stdio_tools_and_persistence(self):
        fact = "花｜白｜夏｜係"
        results = self.exchange([
            ("write", {"layer": "事実", "body": fact}),
            ("write", {"layer": "思考方式", "body": "雨の時は待つ"}),
            ("write", {"layer": "思考方式", "body": "雨の時は休む"}),
            ("recall", {"word": "花"}),
        ])
        self.assertTrue(all(not r["isError"] for r in results))
        self.assertEqual(json.loads(results[-1]["content"][0]["text"]), {"fact": fact, "episodes": []})
        with FileStore(self.home) as store:
            self.assertEqual(len(store.rows("notes")), 2)
            self.assertEqual(store.rows("applied"), [])
            self.assertEqual(len(store.rows("recalls")), 1)

    def test_bad_calls_write_no_records(self):
        calls = [("write", args) for args in (
            {"layer": "性格", "body": " "}, {"layer": "他", "body": "書く"},
            {"layer": "性格", "body": "文", "at": "x"}, {"layer": [], "body": "文"},
            {"layer": "事実", "body": "花"}, {"layer": "性格", "body": "文\r次"},
            {"layer": "性格"}, None,
        )] + [("recall", {"word": 2}), ("recall", {"word": ""})]
        for result in self.exchange(calls):
            self.assertTrue(result["isError"])
            self.assertTrue(result["content"][0]["text"])
        self.assertEqual(list(self.home.glob("*.log")), [])

    def test_launcher_settings_and_reinjection(self):
        with FileStore(self.home) as store:
            write(store, "思考方式", "雨の時は待つ")
            write(store, "単語帳", "花｜庭｜")
            write(store, "性格", "短く")
        cmd = [sys.executable, "-B", "-m", "mem.opencode"]
        base = json.loads(self.run_module(cmd).stdout)
        server = base["mcp"]["servers"]["mem"]
        self.assertEqual(server["type"], "local")
        self.assertEqual(server["command"], SERVER)
        self.assertEqual(Path(server["cwd"]), ROOT)
        self.assertEqual(Path(server["environment"]["MERNIE_HOME"]), self.home)
        self.assertFalse((self.home / "reinject.md").exists())
        [prompt] = base["instructions"]
        text = Path(prompt).read_text(encoding="utf-8")
        self.assertIn("mem_write", text)
        self.assertIn("mem_recall", text)
        injected = json.loads(self.run_module(cmd + ["--reinject"]).stdout)
        # The name line reads the personality in the context, so a memory in the tensor goes without it.
        self.assertNotIn("mERNIE", text)
        first, name, notes = map(Path, injected["instructions"])
        self.assertEqual(first, Path(prompt))
        self.assertIn("mERNIE", name.read_text(encoding="utf-8"))
        self.assertTrue(notes.is_relative_to(self.home))
        self.assertEqual(notes.read_bytes(), "短く\n雨の時は待つ\n花".encode())

    def test_default_name_is_left_out_once_the_personality_has_one(self):
        cmd = [sys.executable, "-B", "-m", "mem.opencode", "--reinject"]
        for text, default in (("敬語は使わない", True), ("名は青葉", False)):
            with FileStore(self.home) as store:
                write(store, "性格", text)
            names = [Path(p).name for p in json.loads(self.run_module(cmd).stdout)["instructions"]]
            self.assertEqual("name.md" in names, default, text)

    def test_reinject_creates_empty_snapshot(self):
        cmd = [sys.executable, "-B", "-m", "mem.opencode", "--reinject"]
        config = json.loads(self.run_module(cmd).stdout)
        self.assertEqual(Path(config["instructions"][-1]).read_bytes(), b"")

    def test_glossary_only_and_rename(self):
        with FileStore(self.home) as store:
            write(store, "単語帳", "花｜庭｜")
        cmd = [sys.executable, "-B", "-m", "mem.opencode", "--reinject"]
        self.assertEqual(self.run_module(cmd).returncode, 0)
        snapshot = self.home / "reinject.md"
        self.assertEqual(snapshot.read_bytes(), "花".encode())
        [result] = self.exchange([("write", {"layer": "単語帳", "body": "蕾｜庭｜花"})])
        self.assertFalse(result["isError"])
        self.assertEqual(snapshot.read_bytes(), "蕾".encode())

    def test_mcp_snapshot_matches_composed_memory(self):
        from .domain import Glossary, compose_memory, current_lines

        for kind, body in (("思考方式", "雨の時は待つ"), ("性格", "短く"), ("単語帳", "花｜庭｜")):
            [reply] = self.exchange([("write", {"layer": kind, "body": body})])
            self.assertFalse(reply["isError"])
            with FileStore(self.home) as store:
                lines = current_lines(store.rows("notes"), store.rows("decisions"))
                expected = compose_memory(lines, Glossary(store.rows("words")))
                self.assertEqual((self.home / "reinject.md").read_bytes(), expected.encode())

    def test_failed_replace_preserves_previous_snapshot_and_committed_note(self):
        snapshot = self.home / "reinject.md"
        snapshot.write_bytes("前の写し".encode())
        with FileStore(self.home) as store:
            def fail(source, destination):
                self.assertEqual(Path(source), self.home / "reinject.tmp")
                self.assertEqual(Path(destination), snapshot)
                self.assertEqual(Path(source).read_bytes(), "新しい行".encode())
                self.assertEqual(len(store.rows("notes")), 1)
                raise PermissionError("sharing violation")

            with patch("os.replace", side_effect=fail), patch("time.sleep") as sleep:
                result = self.write_result(store, "性格", "新しい行")
                self.assertEqual(sleep.call_args_list, [call(0.1)] * 20)
            self.assertFalse(result["isError"])
            message = result["content"][0]["text"]
            self.assertIn("記録しました", message)
            self.assertIn("反映", message)
            self.assertIn("失敗", message)
            self.assertEqual(snapshot.read_bytes(), "前の写し".encode())
            self.assertEqual(len(store.rows("notes")), 1)
            self.assertFalse(self.write_result(store, "性格", "次の行")["isError"])
            self.assertEqual(snapshot.read_bytes(), "新しい行\n次の行".encode())

    def test_snapshot_waits_for_a_reader_to_close(self):
        busy = [PermissionError("sharing violation")] * 5
        real = os.replace

        def replace(source, destination):
            if busy:
                raise busy.pop()
            real(source, destination)

        with FileStore(self.home) as store, patch("os.replace", replace), patch("time.sleep"):
            result = self.write_result(store, "性格", "短く")
        self.assertEqual(result["content"][0]["text"], "記録しました。")
        self.assertEqual((self.home / "reinject.md").read_bytes(), "短く".encode())

    def test_no_snapshot_on_fact_episode_or_failed_log(self):
        snapshot = self.home / "reinject.md"
        snapshot.write_bytes(b"previous")
        with FileStore(self.home) as store, patch("os.replace") as replace:
            for kind, body in (("事実", "花｜白｜夏｜係"), ("エピソード", "夏｜花｜喜び1｜咲いた｜水")):
                self.assertFalse(self.write_result(store, kind, body)["isError"])
            with patch.object(store, "append", side_effect=OSError("log failed")):
                self.assertTrue(self.write_result(store, "性格", "短く")["isError"])
            replace.assert_not_called()
            self.assertEqual(snapshot.read_bytes(), b"previous")

    @staticmethod
    def write_result(store, kind, body):
        from .mcp_server import handle

        params = {"name": "write", "arguments": {"layer": kind, "body": body}}
        return handle(lambda: nullcontext(store), {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params})["result"]

    def test_first_main_request_must_advertise_both_memory_tools(self):
        from .check_opencode import FirstRequest

        both = {"mem_write", "mem_recall"}
        for missing in ({"execute"}, {"mem_write"}, {"mem_recall"}):
            first = FirstRequest()
            first.observe(set())  # A title request has no tools.
            first.observe(missing)
            first.observe(both)
            self.assertFalse(first.passed)
        first = FirstRequest()
        self.assertFalse(first.passed)
        first.observe(set())
        first.observe(both)
        self.assertTrue(first.passed)

    def test_count_matches_per_turn_and_layer(self):
        def at(hour):
            return f"2025-01-01T{hour:02}:00:00+09:00"

        with FileStore(self.home) as store:
            write(store, "性格", "明るく", at=at(1))
            write(store, "性格", "丁寧に", at=at(2))
            write(store, "事実", "花｜赤｜春｜係", at=at(3))
            write(store, "単語帳", "花｜庭｜", at=at(4))
            write(store, "エピソード", "夏｜花｜喜び1｜開花｜水", at=at(5))
            recall(store, "花", at=at(5))
        turns = [{"start": at(1), "end": at(3), "triggers": ["性格", "事実"]},
                 {"start": at(3), "end": at(6), "triggers": ["性格", "単語帳", "エピソード"]}]
        labels = self.home / "turns.jsonl"
        labels.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in turns))
        proc = self.run_module([sys.executable, "-B", "-m", "mem.count_writes", str(labels), str(self.home)])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        counts = json.loads(proc.stdout)
        self.assertEqual(counts["性格"], {"picked": 1, "missed": 1, "extra": 1})
        self.assertEqual(counts["事実"], {"picked": 0, "missed": 1, "extra": 1})
        for layer in ("単語帳", "エピソード"):
            self.assertEqual(counts[layer], {"picked": 1, "missed": 0, "extra": 0})
        self.assertEqual(counts["思考方式"], {"picked": 0, "missed": 0, "extra": 0})
