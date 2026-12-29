# Memory tools

Two tools let the model write and look up memories during a chat. The same operations are available on the command line, without a chat.

| | In a chat | On the command line |
|---|---|---|
| Write | `mem_write` | `python -m mem.note add LAYER BODY` |
| Look up a fact or an episode | `mem_recall` | `python -m mem.note recall WORD` |
| See the current sentences | | `python -m mem.note list` |
| Take back a sentence | Say so in the chat: the model writes the correction as a new sentence | `python -m mem.note drop NUMBER` |

When a written sentence reaches the model depends on the way you set it up. As text, it joins the same chat. As a tensor, it waits for the next [load](tensor-memory.md). Facts and episodes can be looked up at once in both.

## On the command line

Run these from this repository's folder. Each prints one line of JSON.

```
python -m mem.note add personality "短く答える"
python -m mem.note add thinking "文章を直す時は、理由を一言添える"
python -m mem.note add glossary "青葉｜庭｜若葉"
python -m mem.note add fact "青葉｜水曜に開く｜2025-05-01｜係"
python -m mem.note list
python -m mem.note drop 0
```

`list` numbers the personality sentences and thinking rules from 0, and `drop` takes that number. The numbers after a dropped line move up, so list again before dropping another. Nothing is erased from the files: a drop is a new record that takes the sentence out of the memory. A glossary word can be renamed but not dropped, and a wrong fact is corrected by a newer one about the same subject.

A new sentence does not replace an older one. If the two disagree, drop the older one.

## The model's name

Give the model its name as a personality sentence, such as `名は青葉`. Without one, a chat with the memory as text uses the default name, mERNIE. A chat with a tensor memory has no default name, because the model could not tell whether its memory already gives one, and the two would get mixed.

## In a chat

[`python -m mem.chat`](setup.md#6-text-attach-the-memory) configures OpenCode with the tools and the startup instructions. For that chat it refuses the shell commands `rm`, `git push` and `ssh`, and it does not load your `CLAUDE.md` files. For another client, run `python -B -m mem.mcp_server` from this repository's folder as an MCP server over stdio and load [mem/prompt.md](../mem/prompt.md) as instructions. For a memory as text, also load `reinject.md` from the memory folder: without it, the sentences never reach the model. The server needs only Python's standard library.

The server itself calls the tools `write` and `recall`. OpenCode puts the server's key `mem` in front, so the prompt and the examples say `mem_write` and `mem_recall`. Another client may use another prefix.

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

`MERNIE_HOME` defaults to `~/.mernie` when unset, empty or blank. To change it, set an absolute directory outside the repository. Treat it as private conversation data. Each tool call holds `writer.lock` only while it runs, so several MCP servers can share a directory. OpenCode starts one for each working directory, and a session that moves needs the second while the first is still up. A call that cannot get the lock within about three seconds reports that nothing was recorded. Every MCP server also marks `conversations.lock` for as long as it runs. Loading a tensor memory restarts the server, so `mem.apply` exits before contacting it while any chat on that directory is open. `--status` and `--dry-run` work alongside a chat.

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
| `decisions.log` | `first_note_index｜slot｜…` with one slot per consecutive note in the batch, written when a memory is loaded |

In `notes.log`, the slot is `+` for a new sentence and `-` for a sentence taken back.

Two more files are written for the model and can be deleted at any time: `reinject.md`, the current sentences as text, and `about.md`, a short description of how its memory works.

Offsets and indices start at zero. The writer flushes the body before appending its index entry. An interruption between those writes leaves a complete body that recall cannot reach. If a nonempty log lacks a final LF, the store refuses to append to that tail. Preserve the files and inspect the incomplete record before recovery. Changing earlier bytes can invalidate later offsets.
