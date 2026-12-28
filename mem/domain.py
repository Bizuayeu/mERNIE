"""Append-only memory records. Each record ends in one LF, offsets count bytes."""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
import re
from typing import Callable, Iterable, Iterator, NamedTuple, Sequence

SEP = "｜"
LAYERS = ("性格", "思考方式", "単語帳", "事実", "エピソード")
# cc-defer: A plain pattern for a sentence that gives a name. Use a record of its own if it misses real sentences.
NAMING = re.compile(r"名(?:前)?[はをが]|名乗|^(?:私|わたし|僕|俺|あなた)は|\bname(?:'s| is)\b|\bcalled\b"
                    r"|^(?:I am|I'm|You are|You're) ", re.IGNORECASE)
DROP = "-"  # a note that takes back the last line with the same text


def field(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or SEP in value or value.splitlines() != [value]:
        raise ValueError("expected one non-empty field without line breaks or ｜")
    return value


def encode(*fields: str) -> bytes:
    return (SEP.join(fields) + "\n").encode("utf-8")


def decode(row: bytes) -> list[str]:
    return row.decode("utf-8").removesuffix("\n").split(SEP)


class Fact(NamedTuple):
    subject: str
    content: str
    date: str
    author: str


class Episode(NamedTuple):
    date: str
    partner: str
    emotion: str
    event: str
    detail: str


class Word(NamedTuple):
    name: str
    key: str
    former: str


def parse(kind: str, body: str) -> Fact | Episode | Word:
    shape = {"事実": Fact, "エピソード": Episode, "単語帳": Word}.get(kind)
    if shape is None:
        raise ValueError(f"unknown memory kind {kind!r}")
    parts = body.split(SEP)
    if len(parts) != len(shape._fields):
        raise ValueError(f"{kind} requires {len(shape._fields)} fields separated by ｜")
    required = parts[:-1] if shape is Word and not parts[-1] else parts
    for part in required:
        field(part)
    return shape(*parts)


@dataclass(frozen=True)
class Line:
    kind: str
    text: str
    replace: int | None = None

    def record(self, at: str) -> bytes:
        slot = "+" if self.replace is None else str(self.replace)
        return encode(at, self.kind, slot, self.text)

    @property
    def condition(self) -> str:
        before, marker, _ = self.text.partition("の時は")
        return before + marker if marker else ""


def choose_threshold(same: Sequence[float], different: Sequence[float]) -> float | None:
    if not same or not different or not all(map(isfinite, same)) or not all(map(isfinite, different)):
        return None
    minimum = min(same)
    return minimum if minimum > max(different) else None


def resolve_lines(
    rows: Sequence[bytes], decisions: Iterable[bytes],
    choose: Callable[[Sequence[Line], str], int | None] | None = None,
) -> tuple[list[Line], bytes | None]:
    """Replay frozen slots, then resolve each new note against the current prefix.

    One decision record covers a contiguous batch: first raw note index, then
    one +, - or target slot per note. Replacements and drops occupy no new slot.
    """
    slots: list[str] = []
    for record in decisions:
        first, *batch = decode(record)
        if int(first) != len(slots) or not batch or len(slots) + len(batch) > len(rows):
            raise ValueError("decisions out of sync with notes")
        slots.extend(batch)
    frozen = len(slots)
    lines: list[Line] = []
    for i, row in enumerate(rows):
        _, kind, slot, text = decode(row)
        line = Line(kind, text)
        if i < frozen:
            slot = slots[i]
        else:
            if choose and slot == "+" and kind == "思考方式" and line.condition:
                match = choose(lines, line.condition)
                if match is not None:
                    slot = str(match)
            slots.append(slot)
        if slot == "+":
            lines.append(line)
        elif slot == DROP:
            if line not in lines:
                raise ValueError("a dropped note is not in the memory")
            del lines[len(lines) - 1 - lines[::-1].index(line)]
        else:
            index = int(slot)
            if not 0 <= index < len(lines) or kind != "思考方式" or lines[index].kind != kind:
                raise ValueError("invalid replacement slot")
            lines[index] = line
    pending = encode(str(frozen), *slots[frozen:]) if frozen < len(slots) else None
    return lines, pending


def current_lines(rows: Sequence[bytes], decisions: Iterable[bytes] = ()) -> list[Line]:
    return resolve_lines(rows, decisions)[0]


class Glossary:
    """Keep old lookup names, but prefill only the current names."""

    def __init__(self, rows: Iterable[bytes]):
        self.keys: dict[str, str] = {}
        active: dict[str, str] = {}
        for row in rows:
            _, name, key, former = decode(row)
            if former:
                self.keys[former] = key
                active.pop(former, None)
            self.keys[name] = key
            active[name] = key
        # cc-defer: No term limit until memory nears capacity or Stage 6 shows
        # glossary entries weakening personality.
        self.names = tuple(active)

    def key(self, name: str) -> str:
        return self.keys.get(name, name)


class Index(NamedTuple):
    key: str
    log: str
    offset: int
    start: str

    def record(self) -> bytes:
        return encode(self.key, f"{self.log}@{self.offset}", self.start)

    @classmethod
    def from_row(cls, row: bytes) -> "Index":
        key, location, start = decode(row)
        log, offset = location.split("@")
        if log not in ("facts", "episodes") or not offset.isdecimal():
            raise ValueError("invalid index location")
        return cls(key, log, int(offset), start)


def _matches(rows: Sequence[bytes], log: str, key: str, glossary: Glossary) -> Iterator[Index]:
    for row in reversed(rows):
        entry = Index.from_row(row)
        # Older records may have been indexed by name before its first rename.
        if entry.log == log and (entry.key == key or glossary.key(entry.key) == key):
            yield entry


def read_first(rows: Sequence[bytes], key: str, glossary: Glossary) -> Index | None:
    return next(_matches(rows, "facts", key, glossary), None)


def read_all(rows: Sequence[bytes], key: str, glossary: Glossary) -> Iterator[Index]:
    return _matches(rows, "episodes", key, glossary)


def compose_memory(lines: Sequence[Line], glossary: Glossary) -> str:
    texts = [line.text for kind in ("性格", "思考方式") for line in lines if line.kind == kind]
    return "\n".join([*texts, *glossary.names])


def has_name(lines: Iterable[Line]) -> bool:
    return any(line.kind == "性格" and NAMING.search(line.text) for line in lines)


def memory_version(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()
