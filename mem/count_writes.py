"""python -B -m mem.count_writes turns.jsonl MEMORY_DIR [--rules rules.json]

Each JSON line has start, end, and triggers. Times are ISO 8601 with offset
or Unix seconds. The default report counts exact layer matches, accepting
repeated layer names or a single {"type": "...", "layer": "..."} label.
For the typed report pass {"allowed": {type: [layers]}, "neutral": type,
"recall": type}. Non-writing labels omit layer or use null. A neutral turn
can also have an empty list. Run separately for each conversation.
"""
import argparse
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from .domain import LAYERS, SEP, decode
from .file_store import FileStore


def timestamp(value):
    if type(value) in (int, float):
        return datetime.fromtimestamp(value, timezone.utc)
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("timestamp needs a UTC offset")
    return dt


@dataclass(frozen=True)
class Write:
    when: datetime
    layer: str
    body: str


def write_rows(store):
    """Read only original writes. Note slots and timestamps are not part of a body."""
    for log, layer in (("notes", None), ("words", "単語帳"), ("facts", "事実"), ("episodes", "エピソード")):
        for row in store.rows(log):
            at, *parts = decode(row)
            if layer is None:
                kind, _, body = parts
                yield Write(timestamp(at), kind, body)
            else:
                yield Write(timestamp(at), layer, SEP.join(parts))


def _windows(turns, writes):
    starts, ends, windows = [], [], []
    for turn in turns:
        start, end = timestamp(turn["start"]), timestamp(turn["end"])
        if start >= end or (ends and start < ends[-1]):
            raise ValueError("turns must be ordered and non-overlapping")
        starts.append(start)
        ends.append(end)
        windows.append([])
    for write in sorted(writes, key=lambda w: w.when):
        i = bisect_right(starts, write.when) - 1
        if i >= 0 and write.when < ends[i]:
            windows[i].append(write)
    return windows


def _labels(turn):
    labels = turn["triggers"]
    if isinstance(labels, dict):
        labels = [labels]
    if not isinstance(labels, list):
        raise ValueError("invalid trigger list")
    if len(labels) == 1 and isinstance(labels[0], dict):
        tag = labels[0]
        if not isinstance(tag.get("type"), str) or not tag["type"].strip() or tag.get("layer") not in (*LAYERS, None):
            raise ValueError("invalid trigger type or layer")
    elif any(label not in LAYERS for label in labels):
        raise ValueError("expected layer names or one typed trigger")
    return labels


def count_writes(turns, store):
    """Keep the original per-layer report and exact-label matching semantics."""
    turns = list(turns)
    expected = []
    for turn in turns:
        labels = _labels(turn)
        if labels and isinstance(labels[0], dict):
            layer = labels[0].get("layer")
            labels = [] if layer is None else [layer]
        expected.append(Counter(labels))
    actual = [Counter(w.layer for w in window) for window in _windows(turns, write_rows(store))]
    counts = {}
    for layer in LAYERS:
        picked = sum(min(e[layer], a[layer]) for e, a in zip(expected, actual))
        counts[layer] = {"picked": picked,
                         "missed": sum(e[layer] for e in expected) - picked,
                         "extra": sum(a[layer] for a in actual) - picked}
    return counts


def count_by_type(turns, writes, allowed, *, neutral, recall):
    """Attribute at most one on-time or delayed write to each typed trigger.

    The first write determines layer fit. Additional writes are excess, even
    if one matches better. Repetition is counted independently of timing.
    """
    if neutral == recall or neutral in allowed or recall in allowed:
        raise ValueError("neutral and recall must be distinct non-writing types")
    for kind, choices in allowed.items():
        if not choices or isinstance(choices, str) or not set(choices) <= set(LAYERS):
            raise ValueError(f"invalid allowed layers for {kind}")
    types = {key: dict(turns=0, picked=0, missed=0, matched=0, late=0, writes=0, extra=0, duplicates=0)
             for key in (*allowed, neutral, recall)}
    layers = {key: dict(expected=0, writes=0, first=0, matched=0, late=0, extra=0, duplicates=0)
              for key in LAYERS}
    extra, duplicates, seen = [], [], set()
    turns = list(turns)
    windows = _windows(turns, writes)
    previous_miss = None
    for i, (turn, window) in enumerate(zip(turns, windows), 1):
        labels = _labels(turn)
        if labels and not isinstance(labels[0], dict):
            raise ValueError("typed report requires one typed trigger per turn")
        tag = labels[0] if labels else {"type": neutral}
        kind, expected = tag["type"], tag.get("layer")
        if kind not in types or (kind in allowed and expected not in allowed[kind]):
            raise ValueError(f"turn {i}: invalid trigger {kind!r} or layer {expected!r}")
        stats = types[kind]
        stats["turns"] += 1
        if kind in allowed:
            layers[expected]["expected"] += 1
            stats["picked" if window else "missed"] += 1
        for j, write in enumerate(window):
            layer = layers[write.layer]
            stats["writes"] += 1
            layer["writes"] += 1
            detail = dict(turn=i, type=kind, layer=write.layer, body=write.body)
            key = (write.layer, write.body)
            if key in seen:
                duplicates.append(detail)
                stats["duplicates"] += 1
                layer["duplicates"] += 1
            seen.add(key)
            if j == 0 and kind in allowed:
                layer["first"] += 1
                if write.layer in allowed[kind]:
                    stats["matched"] += 1
                    layer["matched"] += 1
            elif j == 0 and kind == neutral and previous_miss is not None:
                types[previous_miss]["late"] += 1
                layer["late"] += 1
            else:
                extra.append(detail)
                stats["extra"] += 1
                layer["extra"] += 1
        previous_miss = kind if kind in allowed and not window else None
    return dict(types=types, layers=layers, extra=extra, duplicates=duplicates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("turns", type=Path)
    parser.add_argument("memory_dir", type=Path)
    parser.add_argument("--rules", type=Path, help="write types and permitted layers for the detailed report")
    args = parser.parse_args()
    if not args.memory_dir.is_dir():
        parser.error("memory_dir must be a directory")
    store = FileStore(args.memory_dir)
    with args.turns.open(encoding="utf-8") as file:
        turns = map(json.loads, file)
        if args.rules:
            rules = json.loads(args.rules.read_text(encoding="utf-8"))
            counts = count_by_type(turns, write_rows(store), **rules)
        else:
            counts = count_writes(turns, store)
    sys.stdout.buffer.write(json.dumps(counts, ensure_ascii=False).encode("utf-8") + b"\n")
