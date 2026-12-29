"""mem.chat against a scripted model server, through the installed OpenCode where there is one."""
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mem import chat
from mem.file_store import FileStore
from mem.usecase import recall, write


class Model(BaseHTTPRequestHandler):
    """Calls mem_write, then mem_recall, then answers from what the request holds."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.answer("application/json", json.dumps({"data": self.server.models}).encode())

    def answer(self, kind, body):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = json.dumps(request["messages"], ensure_ascii=False)
        self.server.prompts.append(prompt)
        names = {tool["function"]["name"] for tool in request.get("tools", [])}
        done = [m for m in request["messages"] if m["role"] == "tool"]
        delta = {"role": "assistant", "content": "青葉の庭" + ("。" + chat.ENDING if chat.ENDING in prompt else "")}
        if {"mem_write", "mem_recall"} <= names and len(done) < 2:
            name, args = [("mem_write", {"layer": "事実", "body": chat.FACT}), ("mem_recall", {"word": "合図"})][len(done)]
            delta = {"role": "assistant", "tool_calls": [{"index": 0, "id": f"c{len(done)}", "type": "function",
                                                          "function": {"name": name, "arguments": json.dumps(args)}}]}
        parts = [(delta, None), ({}, "tool_calls" if "tool_calls" in delta else "stop")]
        chunks = [{"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "ernie55",
                   "choices": [{"index": 0, "delta": d, "finish_reason": f}]} for d, f in parts]
        self.answer("text/event-stream", b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n")


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="chat-"))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
        self.server.models = [{"id": "ernie55", "context_length": 65536, "capabilities": {"reasoning": True}}]
        self.server.prompts = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        own = {f"XDG_{k}_HOME": str(self.root / k) for k in ("CACHE", "DATA", "CONFIG", "STATE")}
        env = patch.dict(os.environ, {**own, "MERNIE_HOME": str(self.root / "memory"), "OPENCODE_DISABLE_AUTOUPDATE": "1",
                                      "OPENCODE_DISABLE_MODELS_FETCH": "1", "OPENCODE_DISABLE_PROJECT_CONFIG": "1"})
        env.start()
        self.addCleanup(env.stop)

    def run_chat(self, *args):
        with redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8")) as out, redirect_stderr(io.StringIO()) as err:
            code = chat.main(list(args))
            out.flush()
            return code, out.buffer.getvalue().decode(), err.getvalue()

    def test_configuration_follows_the_server(self):
        model = chat.served(self.url)
        config = chat.configuration(self.url, model, {"instructions": ["a"], "mcp": {}})
        self.assertEqual(config["model"], "ernie/ernie55")
        limit = config["provider"]["ernie"]["models"]["ernie55"]["limit"]
        self.assertEqual(limit, {"context": 65536, "output": 16384})
        self.server.models = [{"id": "other", "max_model_len": 1 << 19}]
        self.assertEqual(chat.served(self.url), {"id": "other", "window": 1 << 19, "reasoning": False})

    def test_what_is_missing_is_named(self):
        with patch.dict(os.environ, {"MERNIE_SITE": ""}):
            self.assertIn("--url or --site", self.run_chat()[2])
        self.server.models = [{"id": "x"}]
        self.assertIn("context length", self.run_chat("--url", self.url)[2])
        self.server.models = []
        self.assertIn("one served model", self.run_chat("--url", self.url)[2])
        self.assertIn("no model server", self.run_chat("--url", "http://127.0.0.1:1/v1")[2])

    def test_arguments_and_exit_code_belong_to_opencode(self):
        with patch("mem.chat.subprocess.run") as run, patch("mem.chat.opencode", return_value="opencode"), patch("signal.signal"):
            run.return_value.returncode = 7
            self.assertEqual(self.run_chat("--url", self.url + "/", "run", "--title", "x", "hello")[0], 7)
        self.assertEqual(run.call_args.args[0], ["opencode", "run", "--title", "x", "hello", "--standalone"])

    def test_an_open_pipe_does_not_hold_a_run(self):
        def stdin_of(*args, source=None):
            """What OpenCode gets as standard input when this process has a pipe nobody closes, or the given file."""
            fd, end = (os.open(source, os.O_RDONLY), None) if source else os.pipe()
            own = os.dup(0)
            os.dup2(fd, 0)
            try:
                with patch("mem.chat.subprocess.run") as run, patch("mem.chat.opencode", return_value="opencode"), patch("signal.signal"):
                    run.return_value.returncode = 0
                    err = self.run_chat("--url", self.url, *args)[2]
            finally:
                os.dup2(own, 0)
                for each in (own, fd, end):
                    if each is not None:
                        os.close(each)
            return run.call_args.args[0][1:-1], run.call_args.kwargs.get("stdin"), "--stdin" in err

        self.assertEqual(stdin_of("run", "hello"), (["run", "hello"], chat.subprocess.DEVNULL, True))
        self.assertEqual(stdin_of("--stdin", "run", "hello"), (["run", "hello"], None, False))
        self.assertEqual(stdin_of("run", "hello", source=__file__), (["run", "hello"], None, False))
        self.assertEqual(stdin_of("run", "hello", source=os.devnull), (["run", "hello"], None, False))
        self.assertEqual(stdin_of("acp"), (["acp"], None, False))  # a protocol over standard input

    def test_two_chats_may_open_at_once(self):
        busy = [RuntimeError("reload lock is busy"), RuntimeError("status mismatch: only one live rank")]
        site = SimpleNamespace(ready=None)
        with patch("mem.chat.SshHost") as host, patch("mem.chat.time.sleep") as sleep:
            host.return_value.lock.side_effect = busy
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                chat.loaded(site)
        self.assertEqual(sleep.call_count, 1)

    def test_records_without_tool_calls_do_not_pass(self):
        event = {"type": "tool_use", "part": {"tool": "mem_write", "state": {"status": "completed"}}}
        failed = {"type": "tool_use", "part": {"tool": "mem_recall", "state": {"status": "error"}}}
        events = b"\n".join(json.dumps(e).encode() for e in (event, failed, {"type": "text", "part": {"text": "青葉"}}))
        self.assertEqual(chat.tools_called(events), {"mem_write"})

        def shell_instead(url, reinject, arguments, **run):
            self.assertFalse(run["shell"])
            with FileStore(Path(os.environ["MERNIE_HOME"])) as store:
                write(store, "事実", chat.FACT)
                recall(store, "合図")
            return SimpleNamespace(returncode=0, stdout=json.dumps({"type": "text", "part": {"text": "青葉の庭 " + chat.ENDING}}).encode())

        with patch("mem.chat.launch", shell_instead):
            result = chat.check(self.url, True)
        self.assertEqual((result["tools"], result["recalled"], result["ok"]), (False, True, False))
        self.assertEqual(chat.configuration("u", chat.served(self.url), {}, shell=False)["permission"], {"bash": {"*": "deny"}})

    def test_check_runs_the_tools_through_opencode(self):
        try:
            chat.opencode()
        except RuntimeError as reason:
            self.skipTest(str(reason))
        with FileStore(self.root / "memory") as store:
            write(store, "性格", "これは試さない")
        code, out, err = self.run_chat("--url", self.url, "--check")
        self.assertEqual(code, 0, out + err)
        result = json.loads(out)
        self.assertTrue(result["tools"] and result["recalled"] and result["memory_in_context"], result)
        self.assertNotIn("これは試さない", "".join(self.server.prompts))  # the check has a memory of its own
        told = next(p for p in self.server.prompts if "mem_recall" in p)
        self.assertIn("how-it-works.md", told)


if __name__ == "__main__":
    unittest.main()
