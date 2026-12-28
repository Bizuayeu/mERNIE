"""One locked SSH session. Only the validated path of host/serve.py reaches the remote shell."""
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
import subprocess
import sys

from .dump import MAX_ROWS, ReadyLine
from .site import Site, code_sha, digest
from .usecase import Current, DumpResult, HostStatus


# Each of these can take minutes, so say on stderr what is going on.
SLOW = {"down": "stopping the server, if one runs", "dump": "capturing the memory: the server starts once for it, then stops",
        "up": "starting the server"}


def current_record(version, sha256, rows):
    if type(rows) is not int or not 0 < rows <= MAX_ROWS:
        raise ValueError("invalid current rows")
    return Current(digest(version), digest(sha256, "sha256"), rows)


class SshHost:
    def __init__(self, site: Site):
        self.site = site
        self._process = None

    @contextmanager
    def lock(self):
        remote = self.site.remote
        config = ["-F", str(self.site.ssh_config)] if self.site.ssh_config else []
        argv = ["ssh", *config, "-o", "BatchMode=yes", "-T",
                remote.rank0, "python3", "-B", remote.repo + "/host/serve.py", "lock"]
        with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
            self._process = process
            try:
                self._call("lock", config=remote.wire(), memory=asdict(self.site.ready), code=code_sha())
                yield
            finally:
                self._process = None
                process.stdin.close()  # EOF releases both remote locks.

    def _call(self, command, *args, **body):
        p = self._process
        if p is None:
            raise RuntimeError("host lock required")
        if command in SLOW:
            print(f"mERNIE: {SLOW[command]}", file=sys.stderr, flush=True)
        request = json.dumps({"argv": [command, *args], **body}, allow_nan=False)
        p.stdin.write(request.encode() + b"\n")
        p.stdin.flush()
        row = p.stdout.readline()
        if not row:
            raise RuntimeError(f"{command}: session ended before reply")
        reply = json.loads(row)
        end = p.stdout.readline().decode().rstrip()
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        if not end.startswith(f"== mernie-serve {command} finished "):
            raise RuntimeError(f"{command}: missing completion line")
        return reply["value"]

    def status(self) -> HostStatus:
        data = self._call("status")
        if type(data["running"]) is not bool:
            raise ValueError("invalid running status")
        current = data["current"]
        ready = data["ready"]
        return HostStatus(data["running"], ReadyLine.parse(ready) if ready is not None else None,
                          current_record(**current) if current is not None else None)

    def down(self):
        self._call("down")

    def dump(self, version, prompts):
        digest(version)
        # Transfer a content-addressed file over stdin, never interpolate tokens into argv.
        content = json.dumps(prompts, separators=(",", ":")) + "\n"
        name = sha256(content.encode()).hexdigest() + ".json"
        rows = self._call("dump", version, name, content=content)
        return [DumpResult(**row) for row in rows]

    def up(self, version):
        return self._call("up", "none" if version is None else digest(version))

    def set_current(self, current):
        record = current_record(**asdict(current))
        self._call("set-current", record.version, record.sha256, str(record.rows))
