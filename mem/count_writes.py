"""python -B -m mem.count_writes turns.jsonl MEMORY_DIR

One turn per JSON line, e.g.
{"start":"2025-01-01T08:00:00+09:00","end":"2025-01-01T08:01:00+09:00","triggers":["事実"]}
Include turns without triggers. Each label permits one write of its layer in
[start, end). Repeat labels for multiple triggers. Ignore writes outside the
annotated windows. This counts timing and kind, not semantic correctness.
"""
import argparse
from bisect import bisect_right
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys

from .domain import LAYERS, decode
from .file_store import FileStore


def timestamp(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("timestamp needs a UTC offset")
    return dt


def count_writes(turns, store):
    starts, ends, expected, actual = [], [], [], []
    for turn in turns:
        start, end = timestamp(turn["start"]), timestamp(turn["end"])
        labels = turn["triggers"]
        if start >= end or (ends and start < ends[-1]):
            raise ValueError("turns must be ordered and non-overlapping")
        if not isinstance(labels, list) or any(label not in LAYERS for label in labels):
            raise ValueError("invalid trigger list")
        starts.append(start)
        ends.append(end)
        expected.append(Counter(labels))
        actual.append(Counter())

    for log, layer in (("notes", None), ("words", "単語帳"), ("facts", "事実"), ("episodes", "エピソード")):
        for row in store.rows(log):
            at, first, *_ = decode(row)
            when = timestamp(at)
            i = bisect_right(starts, when) - 1
            if i >= 0 and when < ends[i]:
                actual[i][layer or first] += 1

    counts = {}
    for layer in LAYERS:
        picked = sum(min(e[layer], a[layer]) for e, a in zip(expected, actual))
        counts[layer] = {"picked": picked,
                         "missed": sum(e[layer] for e in expected) - picked,
                         "extra": sum(a[layer] for a in actual) - picked}
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("turns", type=Path)
    parser.add_argument("memory_dir", type=Path)
    args = parser.parse_args()
    if not args.memory_dir.is_dir():
        parser.error("memory_dir must be a directory")
    with args.turns.open(encoding="utf-8") as file:
        counts = count_writes(map(json.loads, file), FileStore(args.memory_dir))
    sys.stdout.buffer.write(json.dumps(counts, ensure_ascii=False).encode("utf-8") + b"\n")
