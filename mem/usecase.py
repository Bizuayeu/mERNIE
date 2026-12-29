"""Memory operations for a single writer, backed by append-only logs."""
from dataclasses import dataclass
from datetime import datetime, timezone
import re
from typing import ContextManager, Protocol, Sequence

from .domain import (
    DROP, Fact, Glossary, Index, Line, SEP, Word, compose_memory, decode, encode,
    field, memory_version, parse, read_all, read_first, resolve_lines,
)
from .dump import MIN_KEPT, ReadyLine, ReadySettings, dump_ids, ready_ok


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
        """Raise on failure after attempting to restore the previous serving version."""
        ...


class Similarity(Protocol):
    def score(self, new: str, old: str) -> float: ...


@dataclass(frozen=True)
class Current:
    version: str
    sha256: str
    rows: int  # May be read from the recorded version's file header.


@dataclass(frozen=True)
class HostStatus:
    running: bool
    ready: ReadyLine | None
    current: Current | None


@dataclass(frozen=True)
class DumpResult:
    rows: int
    sha256: str


class Host(Protocol):
    def lock(self) -> ContextManager[None]:
        """Exclude other reloads through publication or recovery."""
        ...

    def status(self) -> HostStatus:
        """Read liveness and the live memory line independently of the current record."""
        ...

    def down(self) -> None:
        """Stop only our own service, including a partial start. Safe if already down."""
        ...

    def dump(self, version: str, prompts: Sequence[Sequence[int]]) -> Sequence[DumpResult]:
        """Stage immutable files without changing current. Always stop the dump service.

        For each prompt require a fresh prefill, matching rank rows and prefix
        tokens. Return the row count and file SHA-256 after trimming.
        """
        ...

    def up(self, version: str | None) -> str | None:
        """Check both copies and startup diagnostics. Return None for a verified plain start."""
        ...

    def set_current(self, current: Current) -> None:
        """Publish atomically. On failure the previous record must remain intact."""
        ...


class ReloadError(RuntimeError):
    """A reload failed before publication."""


def verify_status(status: HostStatus, settings: ReadySettings) -> ReadyLine | None:
    """A stopped service has no live settings, so verify its prior version using the new settings."""
    current, live = status.current, status.ready
    if not status.running:
        if live is not None:
            raise ReloadError("status mismatch: stopped service has a live memory line")
        return settings.expected(current.rows, current.sha256) if current else None
    if (live is None) != (current is None):
        raise ReloadError("status mismatch: live and current disagree on memory presence")
    if live and current and (live.sha256 != current.sha256 or live.rows != current.rows):
        raise ReloadError("status mismatch: live memory rows or sha256 differ from current")
    return live


def _verify_dumps(results: Sequence[DumpResult], count: int, m: int) -> str:
    if len(results) != count:
        raise ValueError(f"expected {count} dump results, got {len(results)}")
    for result in results:
        if type(result.rows) is not int or result.rows != m:
            raise ValueError(f"expected {m} rows, got {result.rows}")
        if not re.fullmatch("[0-9a-f]{64}", result.sha256):
            raise ValueError("invalid dump sha256")
        if result.sha256 != results[0].sha256:
            raise ValueError("trimmed dump sha256 mismatch")
    return results[0].sha256


def _verify_start(line: str | None, expected: ReadyLine | None) -> None:
    if expected is None:
        if line is not None:
            raise ValueError("unexpected memory on plain service")
    elif line is None:
        raise ValueError("missing memory ready line")
    else:
        ready_ok(line, expected)


def prepare_prompts(frame: Sequence[int], memory: Sequence[int],
                    paddings: Sequence[Sequence[int]]) -> tuple[list[list[int]], int]:
    """Validate the entire request before opening a host session."""
    m = len(frame) + len(memory)
    if m < MIN_KEPT:
        if len(paddings) != 2 or list(paddings[0]) == list(paddings[1]):
            raise ValueError("short memory needs two distinct paddings")
    else:
        paddings = ((),)
    return [dump_ids(frame, memory, pad)[0] for pad in paddings], m


def reload(host: Host, version: str, frame: Sequence[int], memory: Sequence[int],
           paddings: Sequence[Sequence[int]], settings: ReadySettings) -> None:
    """Validate locally, then replace the serving version or restore the prior one once."""
    prompts, m = prepare_prompts(frame, memory, paddings)

    with host.lock():
        try:
            status = host.status()
        except Exception as exc:
            raise ReloadError(f"status: {exc}") from exc
        previous = verify_status(status, settings)
        old_version = status.current.version if status.current else None
        try:
            host.down()
        except Exception as exc:
            raise ReloadError(f"down: {exc} (service may already be stopped)") from exc

        candidate_may_be_running = False
        stage = "dump"
        try:
            results = host.dump(version, prompts)
            stage = "dump verification"
            sha = _verify_dumps(results, len(prompts), m)
            stage = "up"
            candidate_may_be_running = True
            line = host.up(version)
            stage = "ready verification"
            _verify_start(line, settings.expected(m, sha))
            stage = "set_current"
            host.set_current(Current(version, sha, m))
        except Exception as exc:
            reason = f"{stage}: {exc}"
            try:
                if candidate_may_be_running:
                    host.down()
                _verify_start(host.up(old_version), previous)
            except Exception as restore:
                reason += f"; restore: {restore}"
                try:
                    host.down()
                except Exception as stop:
                    reason += f"; final down: {stop}"
                raise ReloadError(reason) from restore
            raise ReloadError(reason) from exc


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
        if SEP in body:
            raise ValueError(f"記録していません。{kind}は一文だけ。{SEP}・日付・書いた人を付けず、文だけでもう一度呼んでください。")
        line = Line(kind, field(body))
        if kind == "思考方式" and line.condition and similarity is not None and threshold is not None:
            lines = _resolve(store, similarity, threshold)
            slot = _replacement(lines, line.condition, similarity, threshold)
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


def forget(store: Store, number: int, *, at: str | None = None) -> Line:
    """Take back one personality sentence or thinking rule by its place in the current list."""
    lines = resolve_lines(store.rows("notes"), store.rows("decisions"))[0]
    if not 0 <= number < len(lines):
        raise ValueError(f"no line {number}, the memory has {len(lines)}")
    line = lines[number]
    store.append("notes", encode(_timestamp(at), line.kind, DROP, line.text))
    return line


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
          threshold: float | None = None, again: bool = False) -> ApplyResult:
    """Load the local memory; `again` loads it even when it was the last version applied."""
    lines = _resolve(store, similarity, threshold)
    text = compose_memory(lines, Glossary(store.rows("words")))
    if not text:
        return ApplyResult()
    version = memory_version(text)
    applied = store.rows("applied")
    if applied and decode(applied[-1])[0] == version and not again:
        return ApplyResult()

    rows = engine.count_rows(text)
    if rows > engine.max_rows:
        return ApplyResult(reason=f"Memory needs {rows} prefill rows, limit is {engine.max_rows}")
    engine.load(text, version)
    store.append("applied", encode(version, _timestamp()))
    return ApplyResult(version=version)
