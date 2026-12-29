# Troubleshooting

Find the message, or the closest one. In a `reason`, the words before the first colon name the step that failed.

## Engine and machines

| You see | Likely cause | Do |
|---|---|---|
| Rank 0 waits and never finishes loading | Rank 1 is not running, or the machines cannot reach each other on the direct link | Start rank 1. Check the address and the interface. The ranks use several ports from `--master-port` up, so let the firewall pass everything between the two addresses |
| Rank 1 ends with `cannot load … glue kernels (Timeout)` | Rank 0 did not come within five minutes | Start rank 0 sooner. The kernels are fine |
| `libnccl.so.2 is required` | NCCL is missing, or `TF_NCCL_LIB` does not point to it | [Setup, step 4](setup.md#4-get-the-engine) |
| `Unit ernie.service was already loaded` | An earlier start failed | `systemctl --user reset-failed ernie` |
| A rank ends with a message about differing binaries, settings or checkpoint | The two commands, builds or model folders differ | Use the same command but for `--rank`, copy the binary instead of building twice, compare the files |
| A message about the rank secret | The key is missing, differs or is readable by others | Copy it again and run `chmod 600` on it |
| NCCL cannot find a device or connect | Wrong interface or adapter name | Look them up again with `ip -br addr` and `rdma link`, on each machine |
| `libtfgrammar.so is required for structured output …` | A part this setup does not use | Ignore it |
| Out of memory at startup | Another program holds memory, or the shards are missing | Stop the other program. Check for 42 `moe_L*.tffp6` files. Try a smaller `--context` |

## `mem.apply`

| `reason` contains | Cause | Do |
|---|---|---|
| `provide --site or MERNIE_SITE` | No site file named | Add `--site` |
| `unknown setting`, `missing setting`, `expected …` | A mistake in the site file. The message names the key | Compare it with [the example](../host/site.example.json) |
| `tokenizer_sha256 mismatch` | Another tokenizer file, or an incomplete download | Download it again as in [setup, step 7](setup.md#7-tensor-connect-this-computer-to-the-servers-controller) |
| `No module named 'tokenizers'` | The package is not installed in this Python | `python -m pip install tokenizers` |
| `lock: session ended before reply` | ssh could not log in, or `repo` has no clone | Run `ssh <rank0> ls <repo>/host/serve.py` |
| `holds another version of this repository` | The three copies differ | `git checkout` the same commit on all three, without local changes |
| `has no engine at` | The first word of `serve` is wrong on that machine | Correct the path |
| `another program uses rank N's GPU`, `another engine runs` | Often the plain server from [setup, step 5](setup.md#5-serve-ernie-without-a-memory) | Stop it, if it is yours |
| `Close the mERNIE conversation first` | A chat with this memory is open | Close it. Look for a forgotten OpenCode window |
| `Memory needs N prefill rows` | Too many sentences | Drop some |
| `the memory is empty` | Every sentence was dropped, or `MERNIE_HOME` names another folder | Add a sentence, or check the folder that `python -m mem.note list` prints as `home` |
| `immutable file differs` | The same sentences gave other rows than before, for example after a change of weights or engine | `--stop`, delete `<version>.mem` in `state` on both machines, load again |
| `the host ran low on memory` | Less than 8 GiB was free, and the controller stopped the engine before the kernel would | End other work on that machine. Do not build software there while it serves |
| `did not start`, `exited during startup` | The engine's last lines follow in the message | Fix what they say. Does the command of step 5 still work? |
| `would stop the server at logout` | systemd ends a user's programs when the last login closes | Run `loginctl enable-linger` on that machine |
| `left a fast path` | The engine reported something as disabled or fell back to a slower path. The line follows | Usually a link setting in `env` |
| `status mismatch` | The server and its record disagree, for example after a load was cut off | `--stop`, then load again |
| `reload lock is busy` | Another `mem.apply` or status check is running | Wait for it |

## Chat and tools

| You see | Cause | Do |
|---|---|---|
| `no model server answers` | The server or the tunnel is down | Check `curl http://127.0.0.1:8896/v1/models` on rank 0, then the tunnel |
| `"tools": false` from `--check` | OpenCode sent its first requests before the memory server was connected. Happens on a new installation. The check already tries three times | Run it again. If it stays, run `python -B -m mem.mcp_server < /dev/null`: it should end silently |
| `the server is stopped` | Tensor way only | `python -m mem.apply --site …` |
| `this machine's memory is newer` | Sentences were added since the last load | Load after the chat |
| The model writes nothing to memory, or only says that it did | It judged that there was no reason, its call was refused, or the tools are missing | Look at `python -m mem.note list`. Ask again in one plain sentence, or write it yourself with `python -m mem.note add` |
| `Cannot acquire mERNIE writer lock` | Another command is using this memory. **Normal for several minutes while `mem.apply` loads**, even for `--status` | Wait for the load to end. Do not stop it. Only if none is running, look for a stuck Python process |
| `incomplete last record (missing LF)` | A write was cut off | Copy the folder first. Then look at the last line of the file named |
| The model uses the wrong name | No sentence gives its name, or the name was added after the last load | Add it as a personality sentence and, for the tensor, load |
