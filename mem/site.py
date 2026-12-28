"""Site configuration: one JSON file on this machine describes both hosts. Local paths are relative to that file."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

from .dump import ReadySettings

ROOT = Path(__file__).resolve().parents[1]
# The files a host runs. Both hosts and this machine must hold the same ones.
HOST_CODE = ("host/serve.py", "mem/__init__.py", "mem/dump.py", "mem/mem_file.py", "mem/site.py")
NAME = r"[a-zA-Z0-9][a-zA-Z0-9_.-]*"
PATH = r"~?(?:/(?!\.\.?(?:/|$))[a-zA-Z0-9_.-]+)+"  # goes into a remote command line
CHOSEN = ("--rank", "--host", "--port")  # the controller gives these


def digest(value, name="version"):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"{name}={value!r}: expected 64 lowercase hexadecimal digits")
    return value


def token_sha(ids):
    return sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def code_sha(root: Path = ROOT) -> str:
    return sha256(b"".join(name.encode() + b"\0" + sha256((root / name).read_bytes()).digest()
                           for name in HOST_CODE)).hexdigest()


def _frame():
    """The release's chat template up to its memory block, two neutral fillers and the tokenizer they were made with."""
    data = json.loads((ROOT / "mem/frame.json").read_bytes())
    return tuple(data["frame"]), tuple(map(tuple, data["paddings"])), digest(data["tokenizer_sha256"])


FRAME = _frame()


def _keys(obj, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError("expected configuration object")
    for key in obj.keys() - set(required) - set(optional):
        raise ValueError(f"unknown setting {key}")
    for key in set(required) - obj.keys():
        raise ValueError(f"missing setting {key}")


def _unique(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"duplicate setting {key}")
        obj[key] = value
    return obj


def _match(name, value, pattern, meaning):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"{name}={value!r}: expected {meaning}")


def _words(name, value):
    if not isinstance(value, (list, tuple)) or not all(isinstance(x, str) and x and x.isprintable() for x in value):
        raise ValueError(f"{name}={value!r}: expected a list of arguments")
    return tuple(value)


@dataclass(frozen=True)
class Remote:
    """What the hosts need. The controller checks it again on arrival."""
    rank0: str  # as this machine's ssh names it
    rank1: str  # as rank 0's ssh names it
    repo: str
    port: int
    serve: tuple[str, ...]
    env: tuple[dict, dict]
    state: str = "~/.mernie-host"
    serve_only: tuple[str, ...] = ()
    wrap: tuple[str, ...] = ()
    peer_ssh: tuple[str, ...] = ()

    @classmethod
    def parse(cls, raw):
        needed = ("rank0", "rank1", "repo", "port", "serve", "env")
        _keys(raw, needed, set(cls.__annotations__) - set(needed))
        for key in ("rank0", "rank1"):
            _match(key, raw[key], NAME, "an ssh host name")
        if raw["rank0"] == raw["rank1"]:
            raise ValueError("rank0 and rank1 must be different hosts")
        for key in ("repo", "state"):
            if key in raw:
                _match(key, raw[key], PATH, "a plain path from / or ~/, without spaces or ..")
        if type(raw["port"]) is not int or not 0 < raw["port"] <= 65535:
            raise ValueError(f"port={raw['port']!r}: expected a TCP port")
        words = {key: _words(key, raw[key]) for key in ("serve", "serve_only", "wrap", "peer_ssh") if key in raw}
        if len(words["serve"]) < 3 or words["serve"][1] != "serve":
            raise ValueError("serve: expected the engine's path, serve, the model's folder and the options both ranks share")
        for key in ("serve", "serve_only"):
            for word in words.get(key, ()):
                if word.partition("=")[0] in CHOSEN:
                    raise ValueError(f"{key}: leave out {word}, the controller adds it")
        env = raw["env"]
        if not isinstance(env, (list, tuple)) or len(env) != 2 or not all(isinstance(e, dict) for e in env):
            raise ValueError("env: expected two objects, rank 0's and rank 1's variables")
        for name, value in [item for e in env for item in e.items()]:
            if (not re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", name) or not isinstance(value, str) or not value.isprintable()):
                raise ValueError(f"env: {name}={value!r}: expected a variable name and a string")
            if name.startswith(("TF_ERNIE55_MEMORY", "TF_ERNIE55_SNAP_TAIL")):
                raise ValueError(f"env: leave out {name}, the controller sets it")
        return cls(**{**raw, **words, "env": tuple(map(dict, env))})

    def wire(self):
        return asdict(self)


@dataclass(frozen=True)
class Site:
    remote: Remote
    ssh_config: Path | None
    tokenizer: Path
    tokenizer_sha256: str
    frame: tuple[int, ...]
    paddings: tuple[tuple[int, ...], ...]
    ready: ReadySettings

    @classmethod
    def read(cls, path: Path) -> "Site":
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        if not isinstance(data, dict):
            raise ValueError("expected configuration object")
        remote = Remote.parse({k: v for k, v in data.items() if k not in ("ssh_config", "tokenizer", "ready")})

        def local(key):
            value = data.get(key)
            if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
                raise ValueError(f"{key}={value!r}: expected a file path")
            file = (path.parent / Path(value).expanduser()).resolve()
            if not file.is_file():
                raise ValueError(f"{key}={value!r}: missing file")
            return file

        try:
            ready = data.get("ready", {})
            if not isinstance(ready, dict):
                raise ValueError("expected an object")
            settings = ReadySettings.parse(ready)
        except ValueError as exc:
            raise ValueError(f"ready: {exc}") from exc
        frame, paddings, tokenizer_sha256 = FRAME
        return cls(remote, local("ssh_config") if "ssh_config" in data else None, local("tokenizer"),
                   tokenizer_sha256, frame, paddings, settings)
