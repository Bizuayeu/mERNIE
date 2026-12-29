"""Load the memory into the server, apart from any chat: python -m mem.apply --site FILE [--status | --dry-run | --stop]."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path

from .domain import Glossary, compose_memory, current_lines, decode, memory_version
from .dump import MAX_ROWS
from .engine import EngineV0
from .file_store import WAIT, FileStore, memory_home, no_conversations
from .site import Site
from .ssh_host import SshHost
from .usecase import apply, prepare_prompts, verify_status


def status_report(status, local, site):
    verify_status(status, site.ready)
    loaded = status.current.version if status.running and status.current else None
    state = "stopped" if not status.running else ("current" if loaded == local else "stale")
    return dict(state=state, local=local, loaded=loaded, rank0=site.remote.rank0,
                port=site.remote.port, ssh_config=str(site.ssh_config) if site.ssh_config else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", help="Explicit site file (defaults to MERNIE_SITE if set)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--dry-run", action="store_true", help="check tokenization and dump limits locally")
    mode.add_argument("--stop", action="store_true", help="stop the server on both hosts, keeping its memory files")
    args = parser.parse_args(argv)
    try:
        home = memory_home(os.environ)
        with nullcontext() if args.status or args.dry_run else no_conversations(home), FileStore(home, WAIT) as store:
            site_path = args.site if args.site is not None else os.environ.get("MERNIE_SITE", "")
            if not site_path.strip():
                raise ValueError("provide --site or MERNIE_SITE")
            site = Site.read(Path(site_path).expanduser())
            host = SshHost(site)
            if args.stop:
                with host.lock():
                    host.down()
                result = dict(state="stopped")
            elif args.status or args.dry_run:
                lines = current_lines(store.rows("notes"), store.rows("decisions"))
                text = compose_memory(lines, Glossary(store.rows("words")))
                local = memory_version(text) if text else None
                if args.dry_run:
                    prompts, rows = [], 0
                    if text:
                        tokens = EngineV0(site, host).encode(text + "\n")
                        rows = len(site.frame) + len(tokens)
                        if rows > MAX_ROWS:
                            raise ValueError(f"Memory needs {rows} prefill rows, limit is {MAX_ROWS}")
                        prompts, rows = prepare_prompts(site.frame, tokens, site.paddings)
                    result = dict(state="dry", local=local, rows=rows, prompts=len(prompts))
                else:
                    with host.lock():
                        result = status_report(host.status(), local, site)
            else:
                # The log tells what this home applied last, not what the hosts serve now.
                lines = current_lines(store.rows("notes"), store.rows("decisions"))
                if not compose_memory(lines, Glossary(store.rows("words"))):
                    raise ValueError("the memory is empty, so there is nothing to load. A running server keeps its memory until --stop")
                applied, again = store.rows("applied"), False
                if applied:
                    with host.lock():
                        status = host.status()
                    verify_status(status, site.ready)
                    again = not (status.running and status.current
                                 and status.current.version == decode(applied[-1])[0])
                outcome = apply(store, EngineV0(site, host), again=again)
                if outcome.reason:
                    raise ValueError(outcome.reason)
                result = dict(state="applied" if outcome.version else "unchanged", version=outcome.version)
        print(json.dumps(result))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        print(json.dumps({"state": "error", "reason": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
