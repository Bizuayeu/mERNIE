#!/usr/bin/env python3
"""Two-host controller, run on rank 0 by python -m mem.apply over ssh and on rank 1 by rank 0's copy. Linux only.

One SSH session owns the lock. Its newline-delimited requests carry argv and optional file content. Each response has
one JSON line and one completion line. Neither the engine's command line nor ssh's carries the memory's text. The first
request brings the site's settings, so a host keeps no configuration of its own, only this repository's clone.
"""
# cc-defer: every load leaves its capture, job, log and prompt files in the state folder. Add a limit when they add up.
import base64
from contextlib import contextmanager
from dataclasses import dataclass, replace
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import time
from urllib.request import Request, urlopen
from uuid import uuid4

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parents[1]))
from mem.dump import END_SYSTEM, MAX_ROWS, MIN_KEPT, ReadyLine, ReadySettings  # noqa: E402
from mem.mem_file import MemFile, trim  # noqa: E402
from mem.site import Remote, code_sha, digest, token_sha  # noqa: E402

# Seconds. Loading the weights takes minutes; the limits leave several times what our two GB10s needed.
READY_SECONDS = 360 * 5
POLL = 5
STOP_SECONDS = 36 * 5
DUMP_SECONDS = 600
FILE_SECONDS = 60
MIN_FREE_KIB = 8 * 1024 * 1024  # below this the engine is stopped before the kernel picks a process to kill
STATE = Path()  # set from the site's settings by the first request


@dataclass(frozen=True)
class Host:
    """The site as one rank sees it."""
    rank: int
    site: Remote
    memory: ReadySettings


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def file_sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def atomic(path, data, *, immutable=False):
    if immutable and path.exists():
        require(path.read_bytes() == data, f"{path.name}: immutable file differs")
        return
    temporary = path.with_name("." + uuid4().hex)
    with temporary.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if immutable:
        # The writer lock covers the check above. Never replace a published version.
        os.link(temporary, path)
    else:
        temporary.replace(path)


def state(path, obj):
    atomic(path, (json.dumps(obj) + "\n").encode())


def snapshot(version):
    return STATE / (digest(version) + ".mem")


def published(target, blob):
    """The version's file as it stands when `blob` holds the same memory: another build's differs in its program digest alone."""
    if not target.exists():
        return blob
    raw = target.read_bytes()
    old, new = MemFile.decode(raw), MemFile.decode(blob)
    return raw if replace(old, program=new.program) == new else blob


def session_dir(name):
    require(re.fullmatch(r"dump-[0-9a-f]{64}-[0-9a-f]{32}", name), "invalid dump directory")
    return STATE / name


def identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    if stat[0] == "Z":
        return None
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip() + ":" + stat[19]


def owned():
    if not (STATE/"serve.pid").exists():
        return None
    rec = json.loads((STATE/"serve.pid").read_bytes())
    pid = rec["pid"]
    require(type(pid) is int and pid > 1 and rec["identity"] and re.fullmatch("[a-f0-9]{32}", rec["run"]), "invalid pid record")
    if identity(pid) != rec["identity"]:
        return None
    try:
        markers = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError):
        return None
    require(("MERNIE_RUN="+rec["run"]).encode() in markers, "foreign pid in record")
    return rec


def guard(host):
    rec = owned()
    own = rec["pid"] if rec else None
    gpu = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    others = [line.strip() for line in gpu.splitlines() if line.strip() and int(line.strip()) != own]
    if others:
        raise RuntimeError(f"another program uses rank {host.rank}'s GPU (pid {', '.join(others)}): stop it first")
    for proc in Path("/proc").glob("[0-9]*"):
        if int(proc.name) == own:
            continue
        try:
            name = (proc/"comm").read_text().strip()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if name in {"tensorfold", "tensorfold-nati", Path(host.site.serve[0]).name[:15]} and identity(int(proc.name)):
            raise RuntimeError(f"another engine runs on rank {host.rank} (pid {proc.name}): stop it first")
    return rec


def stop(host):
    rec = guard(host)
    if rec is None:
        return
    pid = rec["pid"]
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        if owned() != rec:
            return
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        require(poller.poll(STOP_SECONDS * 1000), "owned engine did not exit")
    except ProcessLookupError:
        pass
    finally:
        os.close(fd)


def worker(job_path):
    # Whatever the site wraps around it (systemd-run --scope) owns the engine and this guard together.
    job = json.loads(job_path.read_bytes())
    nonce = job["run"]
    require(re.fullmatch("[0-9a-f]{32}", nonce) and job_path == STATE/f"{nonce}.job", "invalid job")
    require(time.time() < job["expires"], "expired start")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TF_ERNIE55_MEMORY")}
    child = subprocess.Popen(job["command"], cwd=STATE, env={**env, **job["env"], "MERNIE_RUN": nonce})
    try:
        stamp = identity(child.pid)
        require(stamp, "engine exited during launch")
        state(STATE/"serve.pid", {"pid": child.pid, "identity": stamp, "run": nonce})
        while child.poll() is None:
            available = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemAvailable:"))
            if available < MIN_FREE_KIB:
                raise RuntimeError("the host ran low on memory")
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def inspect_rank(host):
    rec = guard(host)
    if rec is None:
        logs = sorted(STATE.glob("*.log"), key=os.path.getmtime)
        return {"running": False, "ready": None, "tail": tail(logs[-1]) if logs else "no log"}
    log_path = STATE/(rec["run"]+".log")
    log = log_path.read_text(encoding="utf8", errors="replace")
    bad = [line for line in log.splitlines() if re.search(r"disabled|fallback|compile failed", line, re.I)]
    require(not bad, f"rank {host.rank} left a fast path: {bad[:1]}, see {log_path}")
    lines = [line for line in log.splitlines() if "ernie5_5: memory of " in line]
    require(len(lines) <= 1, "multiple memory lines")
    return {"running": True, "ready": lines[0] if lines else None}


def preflight(host):
    require(guard(host) is None, "owned engine still running")


def expand(words):
    return [str(Path(w).expanduser()) if w.startswith("~/") else w for w in words]


def tail(log):
    lines = [x for x in log.read_text(encoding="utf8", errors="replace").splitlines() if x.strip()]
    return " / ".join(lines[-3:])[-600:]


def start(host, mode, name):
    preflight(host)
    nonce = uuid4().hex
    job, log_path = STATE/(nonce+".job"), STATE/(nonce+".log")
    env = {k: expand([v])[0] for k, v in host.site.env[host.rank].items()}
    env["TF_ERNIE55_SNAP_TAIL"] = "1"
    command = [*expand(host.site.serve), "--rank", str(host.rank)]
    if mode == "dump":
        folder = session_dir(name)
        folder.mkdir(mode=0o700)
        env["TF_ERNIE55_MEMORY_DUMP"] = str(folder)
    else:
        require(mode == "up", "bad launch mode")
        command += expand(host.site.serve_only)
        if name != "none":
            env.update(host.memory.env(), TF_ERNIE55_MEMORY=str(snapshot(name)))
    if host.rank == 0:
        command += ["--host", "127.0.0.1", "--port", str(host.site.port)]
    state(job, {"command": command, "env": env, "run": nonce, "expires": time.time()+READY_SECONDS})
    with log_path.open("xb") as log:
        p = subprocess.Popen([*expand(host.site.wrap), sys.executable, "-B", str(SCRIPT), "worker", str(job)],
                             start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    deadline = time.monotonic() + READY_SECONDS
    while time.monotonic() < deadline:
        require(p.poll() is None, f"rank {host.rank} did not start: {tail(log_path)}")
        rec = owned()
        if rec and rec["run"] == nonce:
            return
        time.sleep(0.5)
    raise RuntimeError("rank launch timeout")


def send(pipe, command, *args, **data):
    pipe.stdin.write(json.dumps(dict(argv=[command,*args], **data)).encode() + b"\n")
    pipe.stdin.flush()
    response = json.loads(pipe.stdout.readline())
    end = pipe.stdout.readline().decode()
    require(response["ok"], response.get("error", "peer failed"))
    require(end.startswith(f"== mernie-serve {command} finished "), "incomplete peer reply")
    return response["value"]


def remote(host, action, args, data):
    if action == "status":
        return inspect_rank(host)
    if action == "down":
        return stop(host)
    if action == "guard":
        guard(host)
        return
    if action == "preflight":
        return preflight(host)
    if action == "start":
        return start(host, *args)
    if action == "sha":
        return file_sha(snapshot(args[0]))
    if action == "rows":
        folder, sid = args
        require(re.fullmatch("s[0-9]+", sid), "invalid snapshot id")
        path = session_dir(folder)/(sid+".r1.rows")
        return file_sha(path) if path.exists() else None
    if action == "put":
        version, expected = args
        path = snapshot(version)
        raw = base64.b64decode(data["content"], validate=True)
        require(sha256(raw).hexdigest() == digest(expected,"sha256"), "bad transferred memory")
        atomic(path, raw, immutable=True)
        return file_sha(path)
    raise ValueError("unknown rank command")


class Controller:
    def __init__(self, host, pipe):
        self.host, self.pipe = host, pipe
        self.url = f"http://127.0.0.1:{host.site.port}/v1"

    def peer(self, cmd, *args, **data):
        return send(self.pipe, cmd, *args, **data)

    def status(self):
        local = inspect_rank(self.host)
        other = self.peer("status")
        local.pop("tail", None)
        require(local["running"] == other["running"], "status mismatch: only one live rank")
        if local["running"]:
            require(local["ready"] == other["ready"], "status mismatch: rank ready lines differ")
            self.model()
        current = STATE/"current.json"
        local["current"] = json.loads(current.read_bytes()) if current.exists() else None
        return local

    def model(self):
        with urlopen(self.url+"/models", timeout=POLL) as response:
            data = json.load(response)["data"]
        require(len(data) == 1, "expected one served model")
        return data[0]["id"]

    def down(self):
        guard(self.host)
        self.peer("guard")
        try:
            stop(self.host)
        finally:
            self.peer("down")

    def launch(self, mode, name):
        preflight(self.host)
        self.peer("preflight")
        self.peer("start", mode, name)
        start(self.host, mode, name)
        deadline = time.monotonic() + READY_SECONDS
        while time.monotonic() < deadline:
            local, other = inspect_rank(self.host), self.peer("status")
            for rank, seen in enumerate((local, other)):
                require(seen["running"], f"rank {rank} exited during startup: {seen.get('tail')}")
            try:
                self.model()
            except OSError:
                time.sleep(POLL)
                continue
            if mode == "dump" or name == "none":
                require(local["ready"] is None and other["ready"] is None, "unexpected memory")
                return None
            if local["ready"] and other["ready"]:
                a, b = (ReadyLine.parse(x["ready"]) for x in (local, other))
                require(a == b, "rank ready mismatch")
                require(a.sha256 == file_sha(snapshot(name)), "ready sha256 mismatch")
                return local["ready"]
            time.sleep(POLL)
        raise RuntimeError("ready timeout")

    def one_dump(self, folder, prompt, m):
        body = dict(model=self.model(), prompt=prompt, max_tokens=1, temperature=0, return_token_ids=True)
        request = Request(self.url+"/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urlopen(request, timeout=DUMP_SECONDS) as response:
            usage = json.load(response)["usage"]
        require(usage["prompt_tokens_details"]["cached_tokens"] == 0, "cached prefix")
        require(usage["prompt_tokens"] == len(prompt), "prompt length mismatch")
        deadline = time.monotonic()+FILE_SECONDS
        while time.monotonic() < deadline:
            matches = []
            for path in folder.glob("s*.mem"):
                try:
                    raw = path.read_bytes()
                    memory = MemFile.decode(raw)
                except ValueError:
                    continue
                if memory.tokens == tuple(prompt[:-1]):
                    matches.append((path, raw, memory))
            require(len(matches) <= 1, "ambiguous memory dump")
            if matches:
                path, raw, memory = matches[0]
                r0 = path.with_suffix(".r0.rows")
                other = self.peer("rows", folder.name, path.stem)
                if r0.exists() and other:
                    require(memory.rows == r0.read_bytes(), "r0 rows differ")
                    require(file_sha(r0) == other, "r1 rows differ")
                    result = trim(raw, m)
                    require(token_sha(MemFile.decode(result).tokens) == token_sha(prompt[:m]),
                            "head token sha256 mismatch")
                    return result
            time.sleep(0.5)
        raise RuntimeError("matching memory or rank rows missing")

    def dump(self, version, name, content):
        target = snapshot(version)
        require(re.fullmatch("[0-9a-f]{64}[.]json", name), "invalid prompts file")
        path = STATE/name
        require(sha256(content.encode()).hexdigest() == path.stem, "bad transfer digest")
        atomic(path, content.encode(), immutable=True)
        require(file_sha(path) == path.stem, "bad prompts file sha256")
        prompts = json.loads(path.read_bytes())
        require(isinstance(prompts,list) and prompts, "missing prompts")
        m = prompts[0].index(END_SYSTEM)
        require(0 < m <= MAX_ROWS, "invalid memory length")
        for p in prompts:
            require(isinstance(p,list) and MIN_KEPT <= len(p)-1 <= MAX_ROWS and
                    all(type(t) is int and 0 <= t < 2**32 for t in p) and
                    p[:m+1] == prompts[0][:m+1], "invalid prompt or memory boundary")
        if m < MIN_KEPT:
            require(len(prompts)==2 and prompts[0]!=prompts[1], "need two different fillers")
        else:
            require(len(prompts)==1 and len(prompts[0])==m+1, "expected unpadded prompt")
        folder = session_dir(f"dump-{version}-{uuid4().hex}")
        try:
            self.launch("dump", folder.name)
            blobs = [self.one_dump(folder, p, m) for p in prompts]
        finally:
            self.down()
        require(all(b == blobs[0] for b in blobs), "trimmed files differ")
        blobs = [published(target, blobs[0])]*len(blobs)
        expected = sha256(blobs[0]).hexdigest()
        atomic(target, blobs[0], immutable=True)
        require(file_sha(target) == expected, "local memory sha256 mismatch")
        copied = self.peer("put",version,expected,content=base64.b64encode(blobs[0]).decode())
        require(copied == expected, "peer memory sha256 mismatch")
        return [dict(rows=m,sha256=sha256(b).hexdigest()) for b in blobs]

    def dispatch(self, command, args, data):
        if command in ("dump", "set-current") or (command == "up" and args != ["none"]):
            digest(args[0])
        if command == "status":
            return self.status()
        if command == "down":
            return self.down()
        if command == "dump":
            return self.dump(*args, content=data["content"])
        if command == "up":
            version, = args
            if version != "none":
                require(file_sha(snapshot(version)) == self.peer("sha", version), "rank file sha256 mismatch")
            return self.launch("up",version)
        if command == "set-current":
            version, sha, rows = args
            raw = self.status()["ready"]
            require(raw, "cannot publish without a live memory")
            ready = ReadyLine.parse(raw)
            require(ready.sha256 == digest(sha,"sha256") == file_sha(snapshot(version)) and
                    ready.rows == int(rows), "current record mismatch")
            state(STATE/"current.json",dict(version=version,sha256=sha,rows=int(rows)))
            return
        raise ValueError("unknown command")


def reply(command, value=None, error=None):
    if error is None:
        print(json.dumps(dict(ok=True, value=value)))
        print(f"== mernie-serve {command} finished ok",flush=True)
    else:
        reason = " ".join(str(error).splitlines())
        print(json.dumps(dict(ok=False,error=reason)))
        print(f"== mernie-serve {command} stopped {reason}",flush=True)


@contextmanager
def transaction(host, role):
    with (STATE/"reload.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("reload lock is busy") from exc
        if role == "peer":
            yield None
            return
        ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", *host.site.peer_ssh, "-T", host.site.rank1,
               "python3", "-B", host.site.repo + "/host/serve.py", "peer"]
        with subprocess.Popen(ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as pipe:
            try:
                send(pipe, "lock", **request_for(host))
                yield Controller(host, pipe)
            finally:
                pipe.stdin.close()


def request_for(host):
    memory = {"mask": host.memory.mask, "alpha": host.memory.alpha, "merge": host.memory.merge}
    return dict(config=host.site.wire(), memory=memory, code=code_sha())


def opened(role, request):
    """Check the first request against this host before anything runs."""
    global STATE
    require(request["argv"] == ["lock"], "expected lock")
    rank = int(role == "peer")
    require(request["code"] == code_sha(), f"rank {rank} holds another version of this repository: check out the same tag on "
            "all three machines")
    host = Host(rank, Remote.parse(request["config"]), ReadySettings.parse(request["memory"]))
    engine = Path(expand(host.site.serve)[0])
    require(os.access(engine, os.X_OK), f"rank {rank} has no engine at {engine}")
    if host.site.wrap[:1] == ("systemd-run",) and "--user" in host.site.wrap:
        # Without lingering, systemd ends everything of this user's when the last ssh session closes.
        linger = subprocess.run(["loginctl", "show-user", str(os.getuid()), "-p", "Linger"], capture_output=True, text=True).stdout
        require("yes" in linger, f"rank {rank} would stop the server at logout: run loginctl enable-linger there")
    STATE = Path(host.site.state).expanduser()
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    return host


def main(role):
    global STATE
    os.umask(0o077)
    if role == "worker":
        job = Path(sys.argv[2])
        STATE = job.parent
        worker(job)
        return
    require(role in ("lock", "peer"), "expected a locked session")
    host = opened(role, json.loads(sys.stdin.buffer.readline()))
    with transaction(host, role) as controller:
        reply("lock")
        for row in sys.stdin.buffer:
            command = "invalid"
            try:
                req = json.loads(row)
                command, *args = req["argv"]
                require(re.fullmatch("[a-z-]+", command), "invalid command")
                if controller:
                    result = controller.dispatch(command, args, req)
                else:
                    result = remote(host, command, args, req)
            except Exception as exc:
                reply(command, error=exc)
            else:
                reply(command, result)


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as exc:
        reply("lock", error=exc)
        sys.exit(1)
