"""Emit the memory-specific OpenCode settings for the launcher."""
import argparse
import json
import os
from pathlib import Path
import sys

from .domain import current_lines, has_name
from .file_store import WAIT, FileStore, memory_home


def settings(reinject: bool) -> dict:
    package = Path(__file__).resolve().parent
    home = memory_home(os.environ)
    instructions = [str(package / "prompt.md")]
    with FileStore(home, WAIT) as store:
        if reinject:
            # Beside a personality that has a name, the default name gets mixed into replies.
            if not has_name(current_lines(store.rows("notes"), store.rows("decisions"))):
                instructions.append(str(package / "name.md"))
            instructions.append(str(store.refresh_snapshot()))
    server = {
        "type": "local", "cwd": str(package.parent),
        "command": [sys.executable, "-B", "-m", "mem.mcp_server"],
        "environment": {"MERNIE_HOME": str(home)},
        "codemode": False, "protocol": "legacy",
    }
    return {"instructions": instructions, "mcp": {"servers": {"mem": server}}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reinject", action="store_true")
    try:
        print(json.dumps(settings(parser.parse_args().reinject)))
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(str(error))
