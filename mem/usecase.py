"""Memory operations for a single writer, backed by append-only logs."""
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol, Sequence

from .domain import (
    Fact, Glossary, Index, Line, SEP, Word, compose_memory, decode, encode,
    field, memory_version, parse, read_all, read_first, resolve_lines,
)


class Store(Protocol):
    def append(self, log: str, row: bytes) -> int:
        """Append one record and return its byte offset."""
        ...

    def rows(self, log: str) -> Sequence[bytes]:
        """Return records in append order, including LF."""
        ...

    def read_at(self, log: str, offset: int) -> bytes: ...


class Engine(Protocol):
    @property
    def max_rows(self) -> int: ...

    def count_rows(self, text: str) -> int:
        """Count prefill rows using the engine's tokenization."""
        ...

    def load(self, text: str, version: str) -> None:
        """Rebuild and load once. Raise on failure."""
        ...


class Similarity(Protocol):
    def score(self, new: str, old: str) -> float: ...


def _timestamp(at: str | None = None) -> str:
    return datetime.now(timezone.utc).isoformat() if at is None else field(at)


def _replacement(lines: Sequence[Line], condition: str, similarity: Similarity, threshold: float) -> int | None:
    best = None
    for i, old in enumerate(lines):
        if old.kind != "思考方式" or not old.condition:
            continue
        score = similarity.score(condition, old.condition)
        if score >= threshold and (best is None or score > best[0]):
            best = score, i
    return None if best is None else best[1]


def _resolve(store: Store, similarity: Similarity | None, threshold: float | None) -> list[Line]:
    def choose(lines: Sequence[Line], condition: str) -> int | None:
        if similarity is None or threshold is None:
            return None
        return _replacement(lines, condition, similarity, threshold)

    lines, record = resolve_lines(store.rows("notes"), store.rows("decisions"), choose)
    if record is not None:
        store.append("decisions", record)
    return lines


def write(store: Store, kind: str, body: str, *, at: str | None = None,
          similarity: Similarity | None = None, threshold: float | None = None) -> None:
    start = _timestamp(at)
    if not isinstance(body, str):
        raise ValueError("memory body must be text")
    if kind in ("性格", "思考方式"):
        line = Line(kind, field(body))
        if kind == "思考方式" and line.condition and similarity is not None and threshold is not None:
            # An immediate replacement needs its preceding slots to stay fixed.
            slot = _replacement(_resolve(store, None, None), line.condition, similarity, threshold)
            line = Line(kind, body, slot)
        store.append("notes", line.record(start))
        return

    entry = parse(kind, body)
    if isinstance(entry, Word):
        store.append("words", encode(start, *entry))
        return

    if isinstance(entry, Fact):
        log, name = "facts", entry.subject
    else:
        log, name = "episodes", entry.partner
    key = Glossary(store.rows("words")).key(name)
    offset = store.append(log, encode(start, *entry))
    store.append("index", Index(key, log, offset, start).record())


@dataclass(frozen=True)
class Recall:
    fact: str | None
    episodes: tuple[str, ...]


def recall(store: Store, word: str, *, at: str | None = None) -> Recall:
    glossary = Glossary(store.rows("words"))
    key = glossary.key(field(word))
    index = store.rows("index")

    def body(entry: Index) -> str:
        return SEP.join(decode(store.read_at(entry.log, entry.offset))[1:])

    fact = read_first(index, key, glossary)
    episodes = read_all(index, key, glossary)
    result = Recall(body(fact) if fact else None, tuple(map(body, episodes)))
    store.append("recalls", encode(_timestamp(at), word))
    return result


@dataclass(frozen=True)
class ApplyResult:
    version: str | None = None
    reason: str | None = None


def apply(store: Store, engine: Engine, *, similarity: Similarity | None = None,
          threshold: float | None = None) -> ApplyResult:
    lines = _resolve(store, similarity, threshold)
    text = compose_memory(lines, Glossary(store.rows("words")))
    if not text:
        return ApplyResult()
    version = memory_version(text)
    applied = store.rows("applied")
    if applied and decode(applied[-1])[0] == version:
        return ApplyResult()

    rows = engine.count_rows(text)
    if rows > engine.max_rows:
        return ApplyResult(reason=f"Memory needs {rows} prefill rows, limit is {engine.max_rows}")
    engine.load(text, version)
    store.append("applied", encode(version, _timestamp()))
    return ApplyResult(version=version)
