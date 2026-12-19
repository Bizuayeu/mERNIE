"""Memory operations for a single writer. Store owns the pending checkpoint."""
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol, Sequence

from .domain import (
    Fact, Glossary, Index, Line, SEP, Word, compose_memory, current_lines,
    decode, encode, field, memory_version, parse, read_all, read_first,
)


class Store(Protocol):
    @property
    def pending(self) -> bool: ...

    def append(self, log: str, row: bytes, *, rebuild: bool = False) -> int:
        """Append one record, marking pending if requested. Return its byte offset."""
        ...

    def rows(self, log: str) -> Sequence[bytes]:
        """Return records in append order, including LF."""
        ...

    def read_at(self, log: str, offset: int) -> bytes: ...

    def applied(self) -> None:
        """Acknowledge a successful load without rewriting memory records."""
        ...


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


def _timestamp(at: str | None) -> str:
    return datetime.now(timezone.utc).isoformat() if at is None else field(at)


def _replacement(store: Store, condition: str, similarity: Similarity, threshold: float) -> int | None:
    best = None
    for i, old in enumerate(current_lines(store.rows("notes"))):
        if old.kind != "思考方式" or not old.condition:
            continue
        score = similarity.score(condition, old.condition)
        if score >= threshold and (best is None or score > best[0]):
            best = score, i
    return None if best is None else best[1]


def write(store: Store, kind: str, body: str, *, at: str | None = None,
          similarity: Similarity | None = None, threshold: float | None = None) -> None:
    start = _timestamp(at)
    if not isinstance(body, str):
        raise ValueError("memory body must be text")
    if kind in ("性格", "思考方式"):
        line = Line(kind, field(body))
        if kind == "思考方式" and line.condition and similarity is not None and threshold is not None:
            slot = _replacement(store, line.condition, similarity, threshold)
            line = Line(kind, body, slot)
        store.append("notes", line.record(start), rebuild=True)
        return

    entry = parse(kind, body)
    if isinstance(entry, Word):
        store.append("words", encode(start, *entry), rebuild=True)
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
    store.append("recalls", encode(word, _timestamp(at)))
    return result


@dataclass(frozen=True)
class ApplyResult:
    version: str | None = None
    reason: str | None = None


def apply(store: Store, engine: Engine) -> ApplyResult:
    if not store.pending:
        return ApplyResult()
    text = compose_memory(current_lines(store.rows("notes")), Glossary(store.rows("words")))
    rows = engine.count_rows(text)
    if rows > engine.max_rows:
        return ApplyResult(reason=f"Memory needs {rows} prefill rows, limit is {engine.max_rows}")
    version = memory_version(text)
    engine.load(text, version)
    store.applied()
    return ApplyResult(version=version)
