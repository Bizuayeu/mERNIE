"""Write, list, look up and take back memories without a conversation. Every reply is one line of JSON.

python -m mem.note add LAYER BODY   LAYER: personality, thinking, glossary, fact, episode (or its Japanese name)
python -m mem.note list             the lines a memory is made of, numbered from 0
python -m mem.note recall WORD      what mem_recall would return
python -m mem.note drop NUMBER      take back one personality sentence or thinking rule
"""
import argparse
from dataclasses import asdict
import json
import os
import sys

from .domain import LAYERS, Glossary, current_lines
from .file_store import WAIT, FileStore, memory_home
from .usecase import forget, recall, write

ENGLISH = dict(zip(("personality", "thinking", "glossary", "fact", "episode"), LAYERS))


def run(store: FileStore, args) -> dict:
    if args.command == "add":
        layer = ENGLISH.get(args.layer, args.layer)
        if layer not in LAYERS:
            raise ValueError(f"unknown layer {args.layer!r}, expected one of {', '.join(ENGLISH)}")
        write(store, layer, args.body)
        store.refresh_snapshot()
        return {"added": [layer, args.body]}
    if args.command == "drop":
        line = forget(store, args.number)
        store.refresh_snapshot()
        return {"dropped": [line.kind, line.text]}
    if args.command == "recall":
        return asdict(recall(store, args.word))
    lines = current_lines(store.rows("notes"), store.rows("decisions"))
    return {"home": str(store.home), "lines": [[i, x.kind, x.text] for i, x in enumerate(lines)],
            "glossary": list(Glossary(store.rows("words")).names),
            "facts": len(store.rows("facts")), "episodes": len(store.rows("episodes"))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add")
    add.add_argument("layer")
    add.add_argument("body")
    commands.add_parser("list")
    commands.add_parser("recall").add_argument("word")
    commands.add_parser("drop").add_argument("number", type=int)
    try:
        with FileStore(memory_home(os.environ), WAIT) as store:
            result = run(store, parser.parse_args(argv))
    except (OSError, ValueError, RuntimeError) as exc:
        result = {"error": str(exc)}
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
