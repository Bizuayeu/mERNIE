"""Open OpenCode on a running server with the memory attached. It never starts, stops or reloads the server.

python -m mem.chat --url http://127.0.0.1:8896/v1 [OpenCode arguments]   the memory goes into the context as text
python -m mem.chat --site FILE [OpenCode arguments]                      the memory is the tensor the server holds

--check runs one scripted turn on an empty memory of its own, prints what worked as JSON and exits 0 or 1.
--stdin lets OpenCode's run read a pipe on standard input, which it is otherwise not given.
"""
import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

from .apply import status_report
from .domain import Glossary, compose_memory, current_lines, memory_version
from .file_store import WAIT, FileStore, memory_home
from .opencode import settings
from .site import Site
from .ssh_host import SshHost
from .usecase import write

TUNNEL_SECONDS = 60
BUSY_SECONDS = 30  # another chat that is just opening holds the hosts for a few seconds
CHECK_SECONDS = 600
# OpenCode sometimes sends the first request of a fresh installation before the memory tools are connected.
CHECK_TRIES = 3
FACT = "合図｜青葉の庭｜2025-05-01｜係"
ENDING = "以上、報告終わり"
ASK = (f"mem_write で、事実「{FACT}」を記録してください。続けて mem_recall で「合図」を引き、"
       "引けた内容を一行で答えてください。")


def opencode() -> str:
    own = Path.home() / ".opencode/bin" / ("opencode.exe" if os.name == "nt" else "opencode")
    found = shutil.which("opencode") or (str(own) if own.is_file() else None)
    if not found:
        raise RuntimeError("OpenCode is not installed, see https://opencode.ai")
    return found


def served(url: str) -> dict:
    """The one model behind the URL, with its window."""
    try:
        with urlopen(url + "/models", timeout=10) as reply:
            models = json.load(reply)["data"]
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError(f"no model server answers at {url}: {exc}") from exc
    if len(models) != 1:
        raise RuntimeError(f"expected one served model at {url}, found {len(models)}")
    model = models[0]
    window = model.get("context_length") or model.get("max_model_len")
    if type(window) is not int or window <= 0:
        raise RuntimeError(f"the server at {url} does not report its context length")
    return {"id": model["id"], "window": window, "reasoning": bool(model.get("capabilities", {}).get("reasoning"))}


def configuration(url: str, model: dict, memory: dict, shell: bool = True) -> dict:
    denied = ("rm", "rm *", "git push", "git push *", "ssh *") if shell else ("*",)
    return {
        "$schema": "https://opencode.ai/config.json", "model": f"ernie/{model['id']}", **memory,
        "permission": {"bash": {command: "deny" for command in denied}},
        "provider": {"ernie": {
            "npm": "@ai-sdk/openai-compatible", "name": "ERNIE 5.5", "options": {"baseURL": url},
            "models": {model["id"]: {"name": f"ERNIE 5.5 ({model['id']})", "tool_call": True, "reasoning": model["reasoning"],
                                     # a quarter of the window for a reply, as far as 32,000 tokens
                                     "limit": {"context": model["window"], "output": min(32000, model["window"] // 4)}}}}},
    }


@contextmanager
def tunnel(site: Site):
    """A forward to rank 0's port for this chat alone, on any free local port."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = ["-F", str(site.ssh_config)] if site.ssh_config else []
    process = subprocess.Popen(["ssh", *config, "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=10",
                                "-L", f"127.0.0.1:{port}:127.0.0.1:{site.remote.port}", site.remote.rank0], stdin=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + TUNNEL_SECONDS
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), 1).close()
                break
            except OSError as exc:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"cannot forward a port to {site.remote.rank0}") from exc
                time.sleep(0.25)
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        process.terminate()
        process.wait()


def loaded(site: Site) -> str:
    """The server's memory against this machine's: current or stale. A stopped server is an error."""
    with FileStore(memory_home(os.environ), WAIT) as store:
        text = compose_memory(current_lines(store.rows("notes"), store.rows("decisions")), Glossary(store.rows("words")))
    host = SshHost(site)
    deadline = time.monotonic() + BUSY_SECONDS
    while True:
        try:
            with host.lock():
                state = status_report(host.status(), memory_version(text) if text else None, site)["state"]
            break
        except RuntimeError as exc:
            if "lock is busy" not in str(exc) or time.monotonic() > deadline:
                raise
            time.sleep(1)
    if state == "stopped":
        raise RuntimeError("the server is stopped, load the memory with python -m mem.apply")
    return state


def launch(url: str, reinject: bool, arguments: list[str], shell: bool = True, **run):
    config = configuration(url, served(url), settings(reinject), shell)
    with tempfile.TemporaryDirectory(prefix="mernie-") as folder:
        path = Path(folder) / "opencode.json"
        path.write_bytes(json.dumps(config, ensure_ascii=False).encode("utf-8"))
        # OpenCode reads this repository's memory only: no CLAUDE.md, and a private server with this configuration.
        env = {**os.environ, "OPENCODE_CONFIG": str(path), "OPENCODE_DISABLE_CLAUDE_CODE": "1"}
        return subprocess.run([opencode(), *arguments, "--standalone"], env=env, **run)


def piped() -> bool:
    """Whether standard input is a pipe. A script's caller may leave one open, and OpenCode's run waits for its end."""
    mode = os.fstat(0).st_mode if sys.stdin else 0
    return stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)


def check(url: str, reinject: bool) -> dict:
    result = {"tools": False, "recalled": False, "ok": False}
    for _ in range(CHECK_TRIES):
        home = Path(tempfile.mkdtemp(prefix="mernie-check-"))
        os.environ["MERNIE_HOME"] = str(home)
        with FileStore(home) as store:
            write(store, "性格", f"返事の最後に必ず「{ENDING}」と書く")
        done = launch(url, reinject, ["run", "--auto", "--archived", "--title", "memory check", "--format", "json", ASK],
                      shell=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, timeout=CHECK_SECONDS)
        reply, called = said(done.stdout), tools_called(done.stdout)
        # A model without the tools may reach the same files another way, so count its calls and not only the records.
        with FileStore(home) as store:
            result = {"tools": {"mem_write", "mem_recall"} <= called and bool(store.rows("facts")) and bool(store.rows("recalls")),
                      "recalled": "青葉" in reply, "reply": reply}
        if reinject:
            result["memory_in_context"] = ENDING in reply
        shutil.rmtree(home, ignore_errors=True)  # a memory server that is still closing may hold a file for a moment
        result["ok"] = done.returncode == 0 and all(v for v in result.values() if type(v) is bool)
        if result["tools"]:
            break
    return result


def parts(events: bytes, kind: str) -> list[dict]:
    """The parts of one kind in OpenCode's JSON events, one event a line."""
    found = []
    for line in events.decode("utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == kind:
            found.append(event.get("part", {}))
    return found


def said(events: bytes) -> str:
    return "".join(part.get("text", "") for part in parts(events, "text")).strip()


def tools_called(events: bytes) -> set[str]:
    return {part.get("tool") for part in parts(events, "tool_use") if part.get("state", {}).get("status") == "completed"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--url", help="the server's OpenAI-compatible address, up to /v1")
    where.add_argument("--site", help="the site file mem.apply uses (defaults to MERNIE_SITE if set)")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--stdin", action="store_true")
    args, rest = parser.parse_known_args(argv)
    path = args.site or ("" if args.url else os.environ.get("MERNIE_SITE", ""))
    try:
        if not args.url and not path.strip():
            raise ValueError("provide --url or --site")
        site = Site.read(Path(path).expanduser()) if not args.url else None
        if site and loaded(site) == "stale":
            print("mERNIE: this machine's memory is newer than the server's. Load it with python -m mem.apply after this chat.", file=sys.stderr)
        with tunnel(site) if site else nullcontext(args.url.rstrip("/")) as url:
            if args.check:
                result = check(url, reinject=site is None)
                sys.stdout.reconfigure(encoding="utf-8")
                print(json.dumps(result, ensure_ascii=False))
                return int(not result["ok"])
            signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C belongs to the chat
            run = {}
            if "run" in rest and not args.stdin and piped():
                print("mERNIE: standard input is a pipe and is not read. Add --stdin if it holds text for the model.", file=sys.stderr)
                run["stdin"] = subprocess.DEVNULL
            return launch(url, site is None, rest, **run).returncode
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"mERNIE: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
