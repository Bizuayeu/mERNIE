"""Windows smoke test: python -B -m mem.check_opencode PATH_TO_MERNIE_PS1

Run the installed OpenCode against a loopback fixture. Only the temporary
launcher copy is run. It has no tunnel setup or access to real memory logs.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from .file_store import FileStore
from .usecase import write

NOTE = "fixture-personality"
FACT = "青空｜晴れ｜夏｜係"


class FirstRequest:
    """Ignore auxiliary calls and freeze the first nonempty tool catalog."""

    def __init__(self):
        self.names = None

    def observe(self, names):
        if names and self.names is None:
            self.names = frozenset(names)

    @property
    def passed(self):
        return self.names is not None and {"mem_write", "mem_recall"} <= self.names


class Fixture(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/v1/models":
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        model = {"id": "fixture", "context_length": 65536, "capabilities": {"reasoning": False}}
        self.wfile.write(json.dumps({"object": "list", "data": [model]}).encode())

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        names = {tool["function"]["name"] for tool in request.get("tools", [])}
        messages = request["messages"]
        results = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
        call = None
        if self.server.warming:
            if names:
                # Keep the synthetic warm-up alive while the catalog is populated.
                self.server.ready.wait(30)
        else:
            self.server.first.observe(names)
        if names and not self.server.warming and self.server.first.passed:
            if "save" not in results:
                call = "save", "mem_write", {"layer": "事実", "body": FACT}
            elif "lookup" not in results:
                call = "lookup", "mem_recall", {"word": "青空"}
            else:
                prompt = json.dumps(messages, ensure_ascii=False)
                self.server.passed = (NOTE in prompt and "捨てる文脈は書かない" in prompt
                                      and "記録しました" in str(results["save"])
                                      and FACT in str(results["lookup"]))

        if call:
            identifier, name, args = call
            print("Requesting", name, flush=True)
            function = {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}
            delta = {"role": "assistant", "tool_calls": [
                {"index": 0, "id": identifier, "type": "function", "function": function}]}
        else:
            delta = {"role": "assistant", "content": "done"}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for part, finish in ((delta, None), ({}, "tool_calls" if call else "stop")):
            chunk = {"id": "chatcmpl-test", "object": "chat.completion.chunk",
                     "created": int(time.time()), "model": "fixture",
                     "choices": [{"index": 0, "delta": part, "finish_reason": finish}]}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


def isolated_launcher(launcher, directory, port):
    source = launcher.read_text(encoding="utf-8-sig")
    root = Path(__file__).resolve().parents[1]
    # Fail closed if the launcher's structure changes.
    start = source.index("    # Use a listener")
    end = source.index("    # The tunnel accepts", start)
    source = source[:start] + source[end:]
    source = source.replace("$port = 8896", f"$port = {port}")
    source = source.replace("Join-Path $workspace 'mERNIE'", "'" + str(root).replace("'", "''") + "'")
    if ("ssh.exe" in source or "Start-Process" in source or "8896" in source
            or f"$port = {port}" not in source or "Join-Path $workspace 'mERNIE'" in source):
        raise RuntimeError("could not isolate the launcher")
    target = directory / "fixture.ps1"
    target.write_bytes(source.encode("utf-8-sig"))
    return target


def check(launcher):
    directory = Path(tempfile.mkdtemp(prefix="mernie-opencode-"))
    print("Fixture directory", directory, flush=True)
    data = directory / "memory data"
    with FileStore(data) as store:
        write(store, "性格", NOTE)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENCODE_", "MERNIE_"))}
    for key in ("CACHE", "DATA", "CONFIG", "STATE"):
        env[f"XDG_{key}_HOME"] = str(directory / key)
    env.update(MERNIE_HOME=str(data), OPENCODE_DISABLE_AUTOUPDATE="1",
               OPENCODE_DISABLE_MODELS_FETCH="1", OPENCODE_DISABLE_PROJECT_CONFIG="1",
               OPENCODE_DISABLE_CLAUDE_CODE="1", PYTHONUTF8="1")

    with ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as server:
        server.ready = threading.Event()
        server.first = FirstRequest()
        server.passed = False
        script = isolated_launcher(launcher, directory, server.server_port)
        # Generate the reinjection file before checking the warm-up for changes.
        subprocess.run([sys.executable, "-B", "-m", "mem.opencode", "--reinject"],
                       cwd=Path(__file__).resolve().parents[1], env=env,
                       stdout=subprocess.DEVNULL, check=True)

        def snapshot():
            return {p.name: p.read_bytes() for p in data.iterdir() if p.is_file()}

        def run(title, message, log_name):
            command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(script),
                       "-Reinject", "run", "--auto", "--title", title, "--format", "json",
                       message, "--log-level", "debug", "--print-logs"]
            with subprocess.Popen(command, cwd=directory, env=env, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as proc:
                with (directory / log_name).open("wb") as log:
                    for line in proc.stderr:
                        log.write(line.replace(b"\r", b""))
                        if b"mcp connected" in line and b"server=mem" in line.split():
                            server.ready.set()
            if proc.returncode:
                raise RuntimeError(f"OpenCode failed, see {log_name}")

        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            before = snapshot()
            server.warming = True
            run("warm", "reply without tools", "warm.txt")
            if not server.ready.is_set() or snapshot() != before:
                raise RuntimeError("MCP warm-up failed or changed memory")
            server.warming = False
            run("fixture", "test memory", "diagnostic.txt")
        finally:
            server.shutdown()
        if not server.first.passed:
            raise RuntimeError("memory tools missing from first main request")
        if not server.passed:
            raise RuntimeError("OpenCode round trip failed, see fixture diagnostic.txt")

    config = json.loads((directory / "runtime/mernie.json").read_bytes())
    if config["permission"]["bash"]["git push *"] != "deny" or len(config["instructions"]) != 2:
        raise RuntimeError("unexpected launcher settings")
    with FileStore(data) as store:
        if not len(store.rows("facts")) == len(store.rows("recalls")) == 1:
            raise RuntimeError("expected exactly one write and one recall")
    print("OpenCode round trip OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launcher", type=Path)
    check(parser.parse_args().launcher)
