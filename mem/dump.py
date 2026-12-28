"""Pure rules for memory dump requests and startup verification."""
from dataclasses import dataclass, fields
import math
import re
from typing import Mapping, Sequence

END_SYSTEM = 10
MIN_KEPT = 256  # The cache saves a tail at len(prompt) - 1.
MAX_ROWS = 2048  # Largest state the engine can write or read.
DSA_MASK = 0x40810204080


def dump_ids(frame: Sequence[int], memory: Sequence[int], padding: Sequence[int]) -> tuple[list[int], int]:
    """Return the prompt and its memory row count, excluding the terminator and filler."""
    prompt = [*frame, *memory]
    m = len(prompt)
    if not m or END_SYSTEM in prompt:
        raise ValueError("expected a nonempty prefix without END_SYSTEM")
    prompt.append(END_SYSTEM)
    if m < MIN_KEPT:
        prompt.extend(padding)
        if len(prompt) - 1 < MIN_KEPT:
            raise ValueError("insufficient padding for a kept tail")
    if len(prompt) - 1 > MAX_ROWS:
        raise ValueError(f"dump would exceed {MAX_ROWS} kept rows")
    if any(type(t) is not int or not 0 <= t < 2**32 for t in prompt):
        raise ValueError("expected unsigned 32-bit token IDs")
    return prompt, m


_READY = re.compile(
    r"(?:info: )?ernie5_5: memory of (?P<rows>\S+) rows in 6 DSA layers loaded, "
    r"sha256 (?P<sha256>\S+); its branch on layers (?P<mask>\S+), "
    r"alpha (?P<alpha>\S+), q offset (?P<offset>\S+), merge (?P<merge>\S+)"
)
_HEX = re.compile(r"0x[0-9a-fA-F]+")
_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


def _mask(value: object) -> int:
    if isinstance(value, str) and _HEX.fullmatch(value):
        value = int(value, 16)
    if type(value) is not int or value <= 0 or value & ~DSA_MASK:
        raise ValueError("expected a nonzero DSA layer mask (integer or 0x hexadecimal)")
    return value


def _alpha(value: object) -> float:
    if isinstance(value, str) and _NUMBER.fullmatch(value):
        value = float(value)
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("expected a finite, nonnegative number")
    return float(value)


def _merge(value: object) -> str:
    if value not in ("add", "share"):
        raise ValueError("expected add or share")
    return value


@dataclass(frozen=True)
class ReadyLine:
    rows: int
    sha256: str
    mask: int
    alpha: float
    offset: int
    merge: str

    @classmethod
    def parse(cls, line: str) -> "ReadyLine":
        match = _READY.fullmatch(line.removesuffix("\n").removesuffix("\r"))
        if not match:
            raise ValueError("invalid memory ready line")
        for name in ("rows", "offset"):
            if not re.fullmatch("[0-9]+", match[name]):
                raise ValueError(f"invalid {name}")
        if not re.fullmatch("[0-9a-fA-F]{64}", match["sha256"]):
            raise ValueError("invalid sha256")
        settings = ReadySettings.parse({k: match[k] for k in ("mask", "alpha", "merge")})
        return cls(int(match["rows"]), match["sha256"].lower(), settings.mask, settings.alpha,
                   int(match["offset"]), settings.merge)


@dataclass(frozen=True)
class ReadySettings:
    """Parse the site's ready expectations once, before starting any service."""
    mask: int = DSA_MASK
    alpha: float = 1.0
    merge: str = "share"

    @classmethod
    def parse(cls, options: Mapping[str, object]) -> "ReadySettings":
        parsers = {"mask": _mask, "alpha": _alpha, "merge": _merge}
        values = {}
        for name, raw in options.items():
            if name not in parsers:
                raise ValueError(f"unknown setting {name}={raw!r}, expected mask, alpha or merge")
            if isinstance(raw, str) and not raw.strip():
                continue
            try:
                values[name] = parsers[name](raw)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{name}={raw!r}: {exc}") from exc
        return cls(**values)

    def env(self) -> dict[str, str]:
        """The engine's variables that ask for these settings."""
        layers = ",".join(str(bit) for bit in range(self.mask.bit_length()) if self.mask >> bit & 1)
        return {"TF_ERNIE55_MEMORY_MERGE": self.merge, "TF_ERNIE55_MEMORY_ALPHA": repr(self.alpha),
                "TF_ERNIE55_MEMORY_LAYERS": layers}

    def expected(self, rows: int, sha256: str) -> ReadyLine:
        return ReadyLine(rows, sha256.lower(), self.mask, self.alpha, rows, self.merge)


def ready_ok(line: str, expected: ReadyLine) -> ReadyLine:
    """Return the verified reading, or name every field that differs."""
    actual = ReadyLine.parse(line)
    mismatches = [f.name for f in fields(ReadyLine) if getattr(actual, f.name) != getattr(expected, f.name)]
    if mismatches:
        raise ValueError("ready mismatch: " + ", ".join(mismatches))
    return actual
