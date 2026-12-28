"""Emit the memory-specific OpenCode settings. mem.chat builds a whole configuration around them."""
import argparse
import json
import os
from pathlib import Path
import sys

from .domain import current_lines, has_name
from .file_store import WAIT, FileStore, memory_home

PACKAGE = Path(__file__).resolve().parent


def _about(home: Path, reinject: bool) -> Path:
    """What the model is told about its own memory, with this clone's guide to read when someone asks for more."""
    template = PACKAGE / ("about-text.md" if reinject else "about-tensor.md")
    text = template.read_text(encoding="utf-8")
    text = text.replace("{docs}", str(PACKAGE.parent / "docs/how-it-works.md")).replace("{home}", str(home)).encode("utf-8")
    target = home / "about.md"
    if not target.exists() or target.read_bytes() != text:
        target.write_bytes(text)
    return target


def settings(reinject: bool) -> dict:
    home = memory_home(os.environ)
    instructions = [str(PACKAGE / "prompt.md")]
    with FileStore(home, WAIT) as store:
        instructions.append(str(_about(home, reinject)))
        if reinject:
            # Beside a personality that has a name, the default name gets mixed into replies.
            if not has_name(current_lines(store.rows("notes"), store.rows("decisions"))):
                instructions.append(str(PACKAGE / "name.md"))
            instructions.append(str(store.refresh_snapshot()))
    server = {
        "type": "local", "cwd": str(PACKAGE.parent),
        "command": [sys.executable, "-B", "-m", "mem.mcp_server"],
        "environment": {"MERNIE_HOME": str(home)},
        "codemode": False, "protocol": "legacy",
    }
    return {"instructions": instructions, "mcp": {"servers": {"mem": server}}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reinject", action="store_true", help="put the memory into the context as text")
    try:
        print(json.dumps(settings(parser.parse_args().reinject)))
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(str(error))
