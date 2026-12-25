# mERNIE memory tools

The local MCP server can record memories and retrieve facts and episodes immediately. To load personality, thinking rules and glossary names as activations, run `python -m mem.apply` separately. When the assembled text changes, v0 restarts the service twice, first to capture the snapshot and then to serve it. The new memory takes effect at that second startup. Compaction and opening a chat do not trigger a reload.

## Run the server

From the repository root, run `python -B -m mem.mcp_server` with an MCP stdio client. The server uses the Python standard library. [mem/prompt.md](../mem/prompt.md) is the canonical startup prompt. [mem/opencode.py](../mem/opencode.py) generates the MCP settings and instruction paths for OpenCode.

The MCP server advertises `write` and `recall`. OpenCode prefixes them with the configured server key `mem`, so the startup prompt and examples use `mem_write` and `mem_recall`. Other clients may apply a different prefix.

In our OpenCode tests, only the first launch with fresh XDG directories sometimes omitted the memory tools from the first model request. Increasing the MCP timeouts did not prevent this. After OpenCode connected to the memory server once, new conversations with the same XDG directories and server configuration included both tools from the first request, even in a different working directory.

If the tools are missing, confirm the MCP connection and start a new conversation. Check the memory logs before repeating a write whose outcome is uncertain.

## Arguments and results

Each call takes a JSON object. All listed keys are required, use ASCII spelling and take nonblank strings. Extra keys are rejected. Use the full-width separator `｜` between fields. Fields cannot contain that separator or a line break. Only the former-name field can be empty.

### `mem_write`

| `layer` (enum) | `body` format | Example |
|---|---|---|
| `性格` | One sentence about behavior | `短く答える` |
| `思考方式` | A condition followed by an action | `雨の時は予定を確認する` |
| `単語帳` | `言葉｜指す先｜旧名` | `青葉｜庭｜若葉` |
| `事実` | `対象｜内容｜日付｜誰が` | `青葉｜水曜に開く｜2025-05-01｜係` |
| `エピソード` | `日付｜相手｜情動1〜3｜出来事｜詳細` | `2025-05-01｜花子｜喜び2｜開花｜水やりが効いた` |

For a new term without a former name, keep the trailing separator, as in `若葉｜庭｜`. For a rename, keep the same target key. A successful write returns `記録しました。` in the MCP text content. If the record is saved but `reinject.md` cannot be updated, the text says so and `isError` stays `false`. Do not repeat that call. Invalid arguments return `isError: true` with a reason and leave the records unchanged.

### `mem_recall`

The only argument, `word`, is a name, former name or index key. To try a lookup, first call `mem_write` with each of the following argument objects in order.

```json
{"layer":"単語帳","body":"青葉｜庭｜若葉"}
```

```json
{"layer":"事実","body":"青葉｜水曜に開く｜2025-05-01｜係"}
```

Call `mem_recall` with the former name.

```json
{"word":"若葉"}
```

In a fresh store the MCP text content contains this JSON.

```json
{"fact":"青葉｜水曜に開く｜2025-05-01｜係","episodes":[]}
```

The glossary maps both names to the same key. Unlisted names serve as their own keys. Facts are indexed by subject and episodes by partner. Lookup also checks older index keys against the current glossary, so a name recorded before a rename can still match.

Read the index from the bottom up. Return the first matching fact and every matching episode, newest first. Append order determines the current fact even when the dates in the bodies differ. A miss returns `{"fact":null,"episodes":[]}`. Every successful lookup, including a miss, records the query time.

## Storage and recovery

`MERNIE_HOME` defaults to `~/.mernie` when unset, empty or blank. To change it, set an absolute directory outside the repository. Treat it as private conversation data. Each tool call holds `writer.lock` only while it runs, so several MCP servers can share a directory. OpenCode starts one for each working directory, and a session that moves needs the second while the first is still up. A call that cannot get the lock within about three seconds reports that nothing was recorded. Every MCP server also marks `conversations.lock` for as long as it runs. Applying memory restarts serving, so `mem.apply` exits before contacting the service while any chat on that directory is open. `--status` and `--dry-run` work alongside a chat.

The following UTF-8 logs are append-only. Each row ends with one LF. Times default to UTC in ISO 8601 format. The date in a body is supplied by the caller.

| File | Fields in order |
|---|---|
| `notes.log` | `time｜layer｜slot｜sentence` for personality and thinking rules |
| `words.log` | `time｜name｜key｜former name` |
| `facts.log` | `time｜subject｜content｜date｜author` |
| `episodes.log` | `time｜date｜partner｜emotion｜event｜detail` |
| `index.log` | `key｜log@byte_offset｜start_time` where the location is `facts@…` or `episodes@…` |
| `recalls.log` | `time｜word` |
| `applied.log` | `version｜time` appended only after the running service passes verification and the new version is marked current |
| `decisions.log` | `first_note_index｜slot｜…` with one slot per consecutive note in the batch |

Offsets and indices start at zero. The writer flushes the body before appending its index entry. An interruption between those writes leaves a complete body that recall cannot reach. If a nonempty log lacks a final LF, the store refuses to append to that tail. Preserve the files and inspect the incomplete record before recovery. Changing earlier bytes can invalidate later offsets.

## Apply a memory version

Run the commands below from the repository root. Supply a private JSON file outside the repository with `--site`, or set `MERNIE_SITE` to its path and omit `--site`. The explicit option takes precedence. Loading requires the private controller and compatible engine, plus the Python `tokenizers` package for local encoding. The MCP tools work independently.

| Command | Effect |
|---|---|
| `python -m mem.apply --site SITE_FILE --dry-run` | Check the configured tokenizer, prompt size and padding locally. No connection or restart. |
| `python -m mem.apply --site SITE_FILE --status` | Contact the service and compare `local` with `loaded`. The state is `current`, `stale` or `stopped`. A live snapshot that disagrees with the current record is an error. |
| `python -m mem.apply --site SITE_FILE` | Apply a changed version. This interrupts serving, so coordinate with other users first. |

### How the command decides what to load

1. MCP writes notes as additions (`+`). The apply command replays previous decisions and processes new notes in order. A numeric slot replaces the thinking rule at that position in the current list, including personality entries when counting positions. The new sentence occupies only the old position.
2. Compare the condition through the first `の時は` with earlier current conditions. Choose the highest similarity at or above the threshold. The earliest position wins ties. Without a condition, a similarity measure or a threshold, keep the addition. The threshold is the lowest same-situation score only when it strictly exceeds every different-situation score.
3. Append the batch to `decisions.log` once all comparisons succeed. These decisions survive restarts, including additions made without a measure. A later load failure or capacity error leaves them in effect.
4. Join personality sentences, thinking rules and current glossary names in that order with LF and no final newline. The SHA-256 of this UTF-8 text is the version. Empty text skips the restart. So does a match with the last entry in `applied.log`, provided the service is running that version; if the service is stopped or holds another version, the command loads the memory again. If there is a prior entry, the command checks the live state first. Use `--status` to see what is actually running.
5. For a changed version, count the framed prompt tokens locally. If the request exceeds capacity, the command stops before interrupting the service. It never truncates the memory.
6. Check the live state against the current record, stop the service and start a capture process. For short prompts, verify that two different fillers yield identical snapshots after trimming. Restart with the verified file and check its row count, file digest, layer mask, weight, query offset and merge mode before marking it current.

If capture, startup or verification fails after shutdown, the command attempts to restore the previous version once, or starts without memory if there was no previous version. It reports the failed step and leaves `applied.log` unchanged. If recovery also fails, it attempts to stop the service and reports both errors. If the initial shutdown itself fails, check the service state before retrying.

`python -m mem.opencode --reinject` prints OpenCode settings that load `reinject.md` as text instructions. If no personality sentence gives a name, they also load [mem/name.md](../mem/name.md), which tells the model that its default name is mERNIE. The launcher makes that choice at startup because the line, left beside a personality with a name, mixed both names into replies. Without `--reinject` the line is never loaded, so if you serve the memory as activations, record the name as a personality sentence. `reinject.md` holds the current personality sentences, thinking rules and glossary names. The MCP server rewrites it after each write to those three layers, even when the settings do not load it. In local tests, OpenCode 2.5.0 noticed the new text during the session after a variable delay and kept it through compaction. Reinjection leaves the activation snapshot unchanged.
