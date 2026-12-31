# Changelog

## 0.1.2 (2026-12-31)

- [A backlog](docs/more-machines.md) of what has to change before ERNIE and mERNIE can run on three or four machines. Nothing in the code changed

## 0.1.1 (2026-12-29)

- `python -m mem.chat … run` no longer waits forever when a script leaves its standard input open. A pipe is read only with the new `--stdin`

## 0.1.0 (2026-12-29)

The first release that can be set up from this repository alone.

- Setup guide for people and coding agents, with pages on how the memory works, tensor memories, the tools and troubleshooting
- `python -m mem.chat` opens OpenCode with the memory attached, as text or beside a loaded tensor. `--check` tests the whole path
- `python -m mem.note` writes, lists, looks up and takes back memories without a chat
- `python -m mem.apply` reads one site file for both machines, says what it is doing and can stop the server
- `host/serve.py` controls the server on the two machines. It captures a memory, loads it, checks it and returns to the previous one when a load fails
- The model is told how its own memory works, and where to read more
- The engine: TensorFold 1.5.0 with the memory added, tag `mernie-v0.1.0` on [our branch](https://github.com/Bizuayeu/TensorFold/tree/mernie)
