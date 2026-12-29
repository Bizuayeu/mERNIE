# Make and load a tensor memory

This page assumes a finished [setup](setup.md), up to step 7. `SITE` stands for your site file.

## In short

```
python -m mem.note add personality "…"      # or let the model write during chats
python -m mem.note list                     # read it once more
python -m mem.apply --site SITE --dry-run   # does it fit?
python -m mem.apply --site SITE             # capture, load and check. Restarts the server
python -m mem.apply --site SITE --status    # expect "current"
```

Close every chat that uses this memory first. The command refuses to run while one is open.

## What to put in

The tensor is made of the personality sentences, the thinking rules and the glossary's current words, in that order, one a line. Everything else stays in files.

- **Write what the model should be, not what it should know.** `短く答える` works. A table of dates belongs in facts.
- **Put a thinking rule as "when …, do …"**, such as `文章を直す時は、理由を一言添える`. A rule without a condition spreads into every reply.
- **Give a name as a personality sentence**, such as `名は青葉`.
- **Avoid many sentences of the same shape** that differ in one word. They get mixed up.
- **Keep it short.** The limit is 2,048 rows. The dry run prints `rows`.

Old memories can come in the same way: turn a persona document or a list of habits into sentences and add them one by one. Leave out what only made sense on one day.

## Commands

| Command | Effect |
|---|---|
| `python -m mem.apply --site SITE --dry-run` | Counts the rows on this computer. Contacts nothing |
| `python -m mem.apply --site SITE --status` | Compares the memory here (`local`) with the one served (`loaded`) |
| `python -m mem.apply --site SITE` | Loads the memory if it changed or the server is stopped. **Interrupts everyone who uses the server** |
| `python -m mem.apply --site SITE --stop` | Stops the server on both machines. Memory files stay |

`MERNIE_SITE` can hold the path instead of `--site`. Each command prints one line of JSON and exits with 0, or with 1 and a `reason`.

| `state` | Meaning |
|---|---|
| `dry` | The memory fits. `rows` is its length, `prompts` the number of capture requests |
| `current` | The server holds this memory |
| `stale` | The server holds another version. Load to update it |
| `stopped` | The server is not running |
| `applied` | Loaded and checked just now |
| `unchanged` | Nothing to do: the server already holds this memory. **Changes to the site file do not count**: after one, `--stop` first, then load |
| `error` | See `reason` and [Troubleshooting](troubleshooting.md) |

## What loading does

1. Joins the sentences. The SHA-256 of that text is the memory's **version**.
2. Encodes it on this computer. If it is too long, stops here, with the server untouched.
3. Opens one ssh session to rank 0, which opens one to rank 1. Both check that they hold the same copy of this repository and that nothing else uses their GPUs.
4. Stops the server and starts it in capture mode. Sends the memory as one request, whose rows the engine writes to a file. A memory under 256 rows is sent twice with two different texts behind it, and both captures must agree.
5. Cuts the file to the memory's own rows, compares both ranks' rows and copies the file to rank 1.
6. Starts the server with the memory. Compares the engine's own report with what was captured: rows, file digest, layers, weight and the way of merging. Only then does the version become current.

If something fails after the server has stopped, the command starts the previous memory again, or the plain server if there was none. The `reason` names the step that failed. If that also fails, both machines are left stopped.

## Where things are

| Place | Content |
|---|---|
| `~/.mernie` here | The sentences and all other records. **The original. Back it up** |
| `state` on both machines: `<version>.mem` | Captured memories. Never overwritten |
| `state` on rank 0: `current.json` | Which memory is served |
| `state`: `*.log`, `*.job`, `dump-*`, `<digest>.json` | Engine logs, start records, raw captures and the captured text as tokens |

All of these can reveal the memory's content, and the folders are readable by their owner only. The files in `state` accumulate. With the server stopped, everything there except `rank.key` can be deleted. The next load makes what it needs.

## Go back

Drop the sentences you no longer want and load again. Two limits apply. A glossary word cannot be dropped, only renamed. A sentence that you drop and add again moves to the end of its layer, so the memory works the same but counts as another version.

An empty memory cannot be loaded. To serve without one, stop the server and start it as in [setup, step 5](setup.md#5-serve-ernie-without-a-memory).

## By hand

`mem.apply` is the supported way. These are the engine settings behind it, for other experiments. Both ranks need the same ones.

| Variable | Meaning |
|---|---|
| `TF_ERNIE55_MEMORY_DUMP=<folder>` | Capture: write the rows of each kept prompt state of up to 2,048 positions there |
| `TF_ERNIE55_SNAP_TAIL=1` | Capture: keep the state one token before the end of a raw prompt |
| `TF_ERNIE55_MEMORY=<file>` | Load this memory at startup. Not together with a capture folder |
| `TF_ERNIE55_MEMORY_MERGE=share` | `share`: one softmax with the conversation, as described in [How the memory works](how-it-works.md). `add`, the engine's default: a separate read whose output is added. `mem.apply` uses `share` |
| `TF_ERNIE55_MEMORY_ALPHA=1` | The weight of the memory's rows. 0 switches them off |
| `TF_ERNIE55_MEMORY_LAYERS=7,14,21,28,35,42` | The layers that read the memory |
| `TF_ERNIE55_MEMORY_OFFSET=<rows>` | How far before the conversation the memory stands. By default its own length |

In the site file, `"ready": {"alpha": 1, "merge": "share"}` sets the weight and the merging for `mem.apply`. If a server is running, stop it with `--stop` before you load with the new values.

A memory file starts with `MERNIEM1` and four 32-bit numbers: rows, layers, bytes per row and tokens. Then come the layer numbers, four SHA-256 digests (model configuration, weight index, checkpoint, engine), the tokens and the rows, layer by layer. All numbers are little-endian. The engine refuses a file whose configuration or index differs from the model it serves.
