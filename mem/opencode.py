"""Emit the memory-specific OpenCode settings for the launcher."""
import argparse
import json
import os
from pathlib import Path
import sys

from .domain import Glossary, compose_memory, current_lines
from .file_store import FileStore, memory_home


def settings(reinject: bool) -> dict:
    package = Path(__file__).resolve().parent
    home = memory_home(os.environ)
    instructions = [str(package / "prompt.md")]
    with FileStore(home) as store:
        if reinject:
            lines = current_lines(store.rows("notes"), store.rows("decisions"))
            text = compose_memory(lines, Glossary([]))
            snapshot = home / "reinject.md"
            snapshot.write_bytes(text.encode("utf-8"))
            instructions.append(str(snapshot))
    server = {
        "type": "local", "cwd": str(package.parent),
        "command": [sys.executable, "-B", "-m", "mem.mcp_server"],
        "environment": {"MERNIE_HOME": str(home)},
        "codemode": False, "protocol": "legacy",
    }
    return {"instructions": instructions, "mcp": {"servers": {"mernie": server}}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reinject", action="store_true")
    try:
        print(json.dumps(settings(parser.parse_args().reinject)))
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(str(error))
