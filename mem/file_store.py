"""Local memory logs, one writer at a time. Use FileStore as a context manager."""
from contextlib import contextmanager
import os
from pathlib import Path
import time
from typing import Mapping

from .domain import Glossary, compose_memory, current_lines

LOGS = ("notes", "words", "facts", "episodes", "index", "recalls", "applied", "decisions")
# Seconds to wait for another writer. One tool call holds the lock for little more
# than the 2 s that refresh_snapshot may spend on a reader.
WAIT = 3.0


def memory_home(env: Mapping[str, str]) -> Path:
    raw = env.get("MERNIE_HOME", "")
    try:
        path = Path(raw).expanduser() if raw.strip() else Path.home() / ".mernie"
        if not path.is_absolute() or "\0" in raw or (raw.strip() and raw.splitlines() != [raw]):
            raise ValueError
        if os.name == "nt" and any(c in part for part in path.parts[1:] for c in '<>:"|?*'):
            raise ValueError
        path = path.resolve()
        if path.is_relative_to(Path(__file__).resolve().parents[1]):
            raise ValueError
        parent = next((p for p in (path, *path.parents) if p.exists()), None)
        if parent is None or not parent.is_dir():
            raise ValueError
        return path
    except (ValueError, RuntimeError, OSError) as exc:
        raise ValueError(f"MERNIE_HOME={raw!r} requires an absolute directory outside the repository") from exc


def _check_tail(file) -> int:
    size = file.seek(0, os.SEEK_END)
    if size:
        file.seek(-1, os.SEEK_END)
        if file.read(1) != b"\n":
            raise ValueError(f"{Path(file.name).name} has an incomplete last record (missing LF)")
    return size


def _make(home: Path):
    # Private on POSIX. On Windows a mode would replace the profile's access list, so inherit that one.
    home.mkdir(parents=True, exist_ok=True, **({} if os.name == "nt" else {"mode": 0o700}))


@contextmanager
def _hold(home: Path, alone: bool, refusal: str):
    _make(home)
    with (home / "conversations.lock").open("a+b") as file:
        try:
            if os.name == "nt":
                import msvcrt
                # No shared locks here: each process takes the byte at its own ID, a reload takes them all.
                file.seek(0 if alone else os.getpid())
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 2**31 - 1 if alone else 1)
            else:
                import fcntl
                fcntl.flock(file, (fcntl.LOCK_EX if alone else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(refusal) from exc
        yield


def conversation(home: Path):
    """Held by each MCP server while it runs. OpenCode keeps one per working directory."""
    return _hold(home, False, "A memory reload is running. Start the conversation after it ends.")


def no_conversations(home: Path):
    """Held while the serving memory is replaced, which would cut an open conversation."""
    return _hold(home, True, "Close the mERNIE conversation first: applying memory restarts serving.")


class FileStore:
    """The OS releases the writer lock on close, including after a crash.

    A fact or episode is flushed before its index entry. A crash in between
    leaves an unindexed body that recall cannot reach. Never rewrite that tail.
    """
    def __init__(self, home: Path, wait: float = 0.0):
        self.home = home
        self.wait = wait
        self._lock = None

    def __enter__(self):
        _make(self.home)
        lock = (self.home / "writer.lock").open("a+b")
        deadline = time.monotonic() + self.wait
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    lock.close()
                    raise RuntimeError("Cannot acquire mERNIE writer lock: another command is using this memory. "
                                       "python -m mem.apply holds it for several minutes while it loads.") from exc
                time.sleep(0.02)
        try:
            for log in LOGS:
                path = self._path(log)
                if path.exists():
                    with path.open("rb") as file:
                        _check_tail(file)
        except BaseException:
            lock.close()
            raise
        self._lock = lock
        return self

    def __exit__(self, *args):
        self._lock.close()
        self._lock = None

    def _path(self, log: str) -> Path:
        if log not in LOGS:
            raise ValueError("unknown memory log")
        return self.home / f"{log}.log"

    def append(self, log: str, row: bytes) -> int:
        if self._lock is None:
            raise RuntimeError("writer lock required")
        if not row.endswith(b"\n") or row.count(b"\n") != 1 or b"\r" in row:
            raise ValueError("expected one LF-terminated record")
        with self._path(log).open("a+b") as file:
            offset = _check_tail(file)
            file.write(row)
            file.flush()
            os.fsync(file.fileno())
        return offset

    def refresh_snapshot(self) -> Path:
        """Publish the current memory without exposing a partial file to readers."""
        if self._lock is None:
            raise RuntimeError("writer lock required")
        lines = current_lines(self.rows("notes"), self.rows("decisions"))
        text = compose_memory(lines, Glossary(self.rows("words")))
        target = self.home / "reinject.md"
        temporary = self.home / "reinject.tmp"
        temporary.write_bytes(text.encode("utf-8"))
        # Windows refuses the replacement while OpenCode reads the target. The
        # longest refusal seen on a busy PC was about 0.6 s, so wait up to 2 s.
        for _ in range(20):
            try:
                os.replace(temporary, target)
                return target
            except PermissionError:
                time.sleep(0.1)
        os.replace(temporary, target)
        return target

    def rows(self, log: str) -> list[bytes]:
        path = self._path(log)
        if not path.exists():
            return []
        with path.open("rb") as file:
            _check_tail(file)
            file.seek(0)
            return file.readlines()

    def read_at(self, log: str, offset: int) -> bytes:
        with self._path(log).open("rb") as file:
            file.seek(offset)
            row = file.readline()
        if not row.endswith(b"\n"):
            raise ValueError("missing or incomplete indexed record")
        return row
