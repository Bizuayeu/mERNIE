"""Site configuration. Resolve client paths relative to the JSON document."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

from .dump import END_SYSTEM, MAX_ROWS, MIN_KEPT, ReadySettings


def digest(value, name="version"):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"{name}={value!r}: expected 64 lowercase hexadecimal digits")
    return value


def token_sha(ids):
    return sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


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


def _match(name, value, pattern):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"{name}={value!r}: expected {pattern}")


@dataclass(frozen=True)
class Remote:
    rank0: str
    rank1: str
    peer: str
    root: str
    script: str
    script_sha256: str
    binary: str
    binary_sha_prefix: str
    model: str
    port: int

    @classmethod
    def parse(cls, raw):
        _keys(raw, cls.__annotations__)
        for key in ("rank0", "rank1", "peer"):
            _match(key, raw[key], r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
        if raw["rank0"] == raw["rank1"]:
            raise ValueError("rank0 and rank1 must be different")
        for key in ("root", "script", "binary", "model"):
            _match(key, raw[key], r"~?(?:/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)+")
        if not raw["script"].startswith(raw["root"] + "/"):
            raise ValueError("script must be under root")
        digest(raw["script_sha256"], "script_sha256")
        _match("binary_sha_prefix", raw["binary_sha_prefix"], "[0-9a-f]{16}")
        if type(raw["port"]) is not int or not 0 < raw["port"] <= 65535:
            raise ValueError(f"port={raw['port']!r}: expected a TCP port")
        return cls(**raw)


def _ids(name, values):
    if (not isinstance(values, list) or not values or
            any(type(i) is not int or not 0 <= i < 2**32 for i in values)):
        raise ValueError(f"{name}: expected a nonempty list of u32 token IDs")
    return tuple(values)


@dataclass(frozen=True)
class Site:
    remote: Remote
    ssh_config: Path
    tokenizer: Path
    tokenizer_sha256: str
    frame: tuple[int, ...]
    paddings: tuple[tuple[int, ...], ...]
    ready: ReadySettings

    @classmethod
    def read(cls, path: Path) -> "Site":
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        remote = Remote.__annotations__
        _keys(data, [*remote, "ssh_config", "tokenizer", "tokenizer_sha256",
                     "frame", "frame_sha256", "paddings"], ["ready"])
        endpoint = Remote.parse({k: data[k] for k in remote})

        def local(key):
            value = data[key]
            if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
                raise ValueError(f"{key}={value!r}: expected a file path")
            file = (path.parent / Path(value).expanduser()).resolve()
            if not file.is_file():
                raise ValueError(f"{key}={value!r}: missing file")
            return file

        frame = _ids("frame", data["frame"])
        if END_SYSTEM in frame or len(frame) >= MAX_ROWS:
            raise ValueError("invalid frame length or terminator")
        if token_sha(frame) != digest(data["frame_sha256"], "frame_sha256"):
            raise ValueError("frame_sha256 mismatch")
        pads = data["paddings"]
        if not isinstance(pads, list) or len(pads) != 2:
            raise ValueError("paddings: expected two token lists")
        pads = tuple(_ids("paddings", p) for p in pads)
        if pads[0] == pads[1] or any(not MIN_KEPT <= len(frame)+1+len(p) or
                                    MIN_KEPT-1+len(p) > MAX_ROWS for p in pads):
            raise ValueError("paddings: need distinct lists that fit all short prompts")
        try:
            ready = data.get("ready", {})
            if not isinstance(ready, dict):
                raise ValueError("expected an object")
            settings = ReadySettings.parse(ready)
        except ValueError as exc:
            raise ValueError(f"ready: {exc}") from exc
        return cls(endpoint, local("ssh_config"), local("tokenizer"),
                   digest(data["tokenizer_sha256"], "tokenizer_sha256"), frame, pads, settings)
