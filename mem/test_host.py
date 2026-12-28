"""host/serve.py end to end on one Linux machine: two home folders stand for the hosts, scripts for ssh, nvidia-smi and the engine."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mem.apply import main
from mem.dump import DSA_MASK
from mem.file_store import FileStore
from mem.usecase import write

ROOT = Path(__file__).resolve().parents[1]
LAYERS = [bit for bit in range(DSA_MASK.bit_length()) if DSA_MASK >> bit & 1]

SSH = """#!{python}
import os, sys
args = sys.argv[1:]
while args[0].startswith("-"):
    args = args[1:] if args[0] == "-T" else args[2:]
home = {hosts!r}[args[0]]
command = [a.replace("~", home, 1) if a.startswith("~/") else a for a in args[1:]]
os.execvpe(command[0], command, {{**os.environ, "HOME": home}})
"""

ENGINE = """#!/usr/bin/env python3
import hashlib, json, os, struct, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
args = sys.argv[1:]
rank = int(args[args.index("--rank") + 1])
env = os.environ
if env.get("FAKE_FAILS_WITH_MEMORY") and "TF_ERNIE55_MEMORY" in env:
    sys.exit("fake engine: no room for the memory")
if "TF_ERNIE55_MEMORY" in env:
    raw = Path(env["TF_ERNIE55_MEMORY"]).read_bytes()
    rows = struct.unpack_from("<I", raw, 8)[0]
    print(f"info: ernie5_5: memory of {rows} rows in 6 DSA layers loaded, sha256 {hashlib.sha256(raw).hexdigest()}; "
          f"its branch on layers 0x40810204080, alpha {float(env['TF_ERNIE55_MEMORY_ALPHA']):g}, q offset {rows}, "
          f"merge {env['TF_ERNIE55_MEMORY_MERGE']}", flush=True)
print("options", " ".join(args), flush=True)
if rank:
    time.sleep(600)

class Server(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, value):
        body = json.dumps(value).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        self.reply({"data": [{"id": "weights"}]})
    def do_POST(self):
        prompt = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["prompt"]
        kept = prompt[:-1]
        rows = b"".join(struct.pack("<II", layer, t) for layer in LAYERS for t in kept)
        head = b"MERNIEM1" + struct.pack("<4I", len(kept), 6, 8, len(kept)) + struct.pack("<6I", *LAYERS)
        folder = Path(env["TF_ERNIE55_MEMORY_DUMP"])
        name = "s%d" % len(list(folder.glob("*.mem")))
        (folder / (name + ".r0.rows")).write_bytes(rows)
        other = Path(str(folder).replace(env["HOME"], env["FAKE_PEER"]))
        (other / (name + ".r1.rows")).write_bytes(rows)
        (folder / (name + ".mem")).write_bytes(head + bytes(128) + struct.pack(f"<{len(kept)}I", *kept) + rows)
        self.reply({"usage": {"prompt_tokens": len(prompt), "prompt_tokens_details": {"cached_tokens": 0}}})

LAYERS = json.loads(env["FAKE_LAYERS"])
HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Server).serve_forever()
"""


@unittest.skipUnless(sys.platform == "linux", "the controller runs on Linux")
class HostTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="host-"))
        homes = [self.root / name for name in ("zero", "one")]
        tools = self.root / "tools"
        tools.mkdir()
        self.script(tools / "ssh", SSH.format(python=sys.executable, hosts={"gb10-a": str(homes[0]), "gb10-b": str(homes[1])}))
        self.script(tools / "nvidia-smi", "#!/bin/sh\ncat " + str(self.root / "gpu") + " 2>/dev/null || true\n")
        self.script(tools / "loginctl", "#!/bin/sh\necho Linger=$(cat " + str(self.root / "linger") + " 2>/dev/null || echo yes)\n")
        self.script(tools / "systemd-run", '#!/bin/sh\nwhile [ "${1#-}" != "$1" ]; do shift; done\nexec "$@"\n')
        for home in homes:
            home.mkdir()
            self.script(home / "engine", ENGINE)
            (home / "repo").symlink_to(ROOT)
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        (self.root / "tokenizer.json").write_bytes(b"{}")
        self.site = self.root / "site.json"
        self.raw = dict(rank0="gb10-a", rank1="gb10-b", repo="~/repo", state="~/state", port=port, tokenizer="tokenizer.json",
                        serve=["~/engine", "serve", "~/weights"], serve_only=["--drafter", "~/weights"],
                        wrap=["systemd-run", "--user", "--scope", "-q"],
                        env=[{"FAKE_PEER": str(homes[1]), "FAKE_LAYERS": json.dumps(LAYERS)}, {}])
        self.homes, self.home = homes, self.root / "memory"
        env = patch.dict(os.environ, {"MERNIE_HOME": str(self.home), "PATH": f"{tools}:{os.environ['PATH']}"})
        env.start()
        self.addCleanup(env.stop)
        tokens = patch("mem.engine.load_tokenizer", return_value=lambda text: [100 + b for b in text.encode()])
        tokens.start()
        self.addCleanup(tokens.stop)
        self.addCleanup(self.apply, "--stop")

    def script(self, path, text):
        path.write_text(text)
        path.chmod(0o755)

    def apply(self, *options, **changes):
        self.site.write_text(json.dumps({**self.raw, **changes}))
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            code = main(["--site", str(self.site), *options])
        reply = json.loads(out.getvalue())
        self.assertEqual(code, int(reply["state"] == "error"), reply)
        return reply

    def note(self, text):
        with FileStore(self.home) as store:
            write(store, "性格", text)

    def options(self, rank):
        logs = sorted((self.homes[rank] / "state").glob("*.log"), key=os.path.getmtime)
        return logs[-1].read_text()

    def test_load_reload_and_stop(self):
        self.assertEqual(self.apply("--status")["state"], "stopped")
        self.note("短く")
        first = self.apply()
        self.assertEqual(first["state"], "applied")
        self.assertEqual(self.apply("--status")["state"], "current")
        self.assertIn("--drafter", self.options(0))
        self.assertIn("--host 127.0.0.1", self.options(0))
        self.assertNotIn("--host", self.options(1))
        self.assertEqual(self.apply()["state"], "unchanged")
        self.note("名は青葉")
        self.assertEqual(self.apply("--status")["state"], "stale")
        self.assertNotEqual(self.apply()["version"], first["version"])
        self.assertEqual(self.apply("--stop")["state"], "stopped")
        self.assertEqual(self.apply("--status")["state"], "stopped")
        self.assertEqual(self.apply()["state"], "applied")  # the same memory again after a stop

    def test_a_failed_load_says_why_and_brings_the_old_memory_back(self):
        self.note("短く")
        version = self.apply()["version"]
        self.note("長く")
        env = [{**self.raw["env"][0], "FAKE_FAILS_WITH_MEMORY": "1"}, {}]
        failed = self.apply(env=env)
        self.assertIn("no room for the memory", failed["reason"])
        self.apply("--stop")
        with FileStore(self.home) as store:
            self.assertEqual(len(store.rows("applied")), 1)
            self.assertTrue(store.rows("applied")[0].decode().startswith(version))

    def test_what_is_in_the_way_is_named_before_anything_stops(self):
        self.note("短く")
        (self.root / "gpu").write_text("1\n")
        self.assertIn("another program uses rank 0's GPU (pid 1)", self.apply()["reason"])
        (self.root / "gpu").unlink()
        self.assertIn("no engine at", self.apply(serve=["~/missing", "serve", "~/weights"])["reason"])
        (self.root / "linger").write_text("no")
        self.assertIn("run loginctl enable-linger", self.apply()["reason"])
        (self.root / "linger").unlink()
        with patch("mem.ssh_host.code_sha", return_value="0" * 64):
            self.assertIn("same tag", self.apply()["reason"])


if __name__ == "__main__":
    unittest.main()
