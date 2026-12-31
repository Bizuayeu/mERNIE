# mERNIE

[日本語](README.ja.md)

**mERNIE** ("Marnie") gives [ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) a memory that stays when a long chat is compacted: its personality, its habits and the names you made up together. Nothing is trained and no parameter is added.

- **The model writes its own memory** during a chat, through two tools, when you correct it, agree on something or share a good moment.
- **You can read and correct every sentence.** The memory is a folder of plain text files on your computer.
- **The sentences can live outside the context.** The model reads them once, and the rows that six of its attention layers computed are kept in a file. From then on those layers read the file's rows together with the conversation. Compaction cannot summarize them away.

## Start here

| You want to | Read |
|---|---|
| Set it up, by hand or with a coding agent | [Setup](docs/setup.md) |
| Understand the idea and its limits | [How the memory works](docs/how-it-works.md) |
| Make, load and undo a tensor memory | [Tensor memory](docs/tensor-memory.md) |
| Write, look up and correct memories | [Memory tools](docs/memory-tools.md) |
| Fix a problem | [Troubleshooting](docs/troubleshooting.md) |
| Help it run on three or four machines, which it cannot do yet | [Backlog](docs/more-machines.md) |

To let an agent do it, give it this repository and say: *Set up mERNIE for me. Follow docs/setup.md.* It will ask which machines to use. It should not need to read the source.

## Two ways to run it

| | Text | Tensor |
|---|---|---|
| Where the memory is | In the context, put back after compaction | Outside the context |
| Engine | [TensorFold](https://github.com/ashhart/TensorFold) 1.5.0 | [Our branch of it](https://github.com/Bizuayeu/TensorFold/tree/mernie), with the memory added |
| A new sentence takes effect | In the same chat | After loading it, which restarts the server |

Both need two GB10 systems (DGX Spark class) to serve ERNIE and [OpenCode](https://opencode.ai) to chat. The memory files are the same, so you can start with text and move on.

After setup, a chat is one command:

```
python -m mem.chat --url http://127.0.0.1:8896/v1     # text
python -m mem.chat --site ~/mernie-site/site.json     # tensor
```

## What is in here

| Path | Content |
|---|---|
| [mem/](mem/) | The tools, the launcher and the command that loads a memory. Python 3.11, standard library, plus `tokenizers` for the tensor way |
| [host/](host/) | The controller that starts, checks and stops the server on the two machines, and an example of its settings |
| [docs/](docs/) | The pages above |

The startup prompt and the layer names are Japanese. The sentences you store can be in any language.

## Status

This is an experiment. We use it every day on our own machines. We evaluated the memory and the tools internally, and the results stay private. `main` holds releases, listed in the [changelog](CHANGELOG.md). Development takes place on `dev`.

Until 1.0, commands and settings may change between releases. The sentences in your memory folder will carry over.

A tensor memory is shared by every chat on its server, holds up to 2,048 rows and changes only when it is loaded again. [What it cannot do](docs/how-it-works.md#what-it-cannot-do) has the rest.

## License and credits

[MIT](LICENSE). ERNIE 5.5's weights carry their own license, and the engine branch keeps TensorFold's Apache 2.0.

ERNIE 5.5 is by Baidu. TensorFold is by its maintainers and contributors. The starting idea comes from the [MemT-1.0 technical report](https://arxiv.org/abs/2610.26825).
