# Set up mERNIE

Written for an agent that has never seen this repository, and for people who prefer to type the commands themselves. Do the steps in order. Each one says what to do, what you should see and what to check when you see something else. [Troubleshooting](troubleshooting.md) lists messages by their text.

## 0. Before you start

**Choose a way with the user.**

| | Text | Tensor |
|---|---|---|
| Where the memory is | In the context, as text | Outside the context, read by six attention layers |
| Engine | A normal TensorFold release | [Our TensorFold branch](#4-get-the-engine), built from source |
| New personality sentences reach the model | Within the same chat | When you load the memory again, which restarts the server |
| Machines | Two GB10 systems (DGX Spark class) to serve ERNIE, one computer to chat from | The same |
| Steps | 1 to 6 | 1 to 5, 7 and 8 |

Text is the quick way to try the tools. You can move to the tensor later, and the memory files stay the same.

**Ask the user for these.** You cannot find them out safely on your own.

- The ssh names of the two GB10 systems, and which one is rank 0. Rank 0 answers requests
- Whether anything else uses their GPUs. Serving ERNIE needs both machines to itself
- Where the model may be stored: about 300 GB on each machine
- Permission to build software there, and to start and stop the model server

The examples call the machines `gb10-a` (rank 0) and `gb10-b` (rank 1), and `192.0.2.1` is rank 0's address on the direct link between them. Replace all three. The computer you chat from is "this computer". It can be Windows, macOS or Linux.

## 1. Prepare this computer

You need Git, an ssh client, Python 3.11 or later and [OpenCode](https://opencode.ai). We last checked OpenCode 2.6.7.

```
git clone https://github.com/Bizuayeu/mERNIE
cd mERNIE
python -B -m unittest discover -s mem -t .
```

**Expect** `OK`, perhaps with skipped tests. If your system has only `python3`, use that name throughout. Run every later `python -m mem.…` command from this folder. The tools need nothing beyond Python's standard library, except in step 7.

## 2. Check the two machines

```
ssh gb10-a "hostname; python3 --version; nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; df -h ~"
ssh gb10-b "hostname; python3 --version; nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; df -h ~"
```

**Expect** two different host names, Python 3.11 or later, no compute process and enough disk space, without a password prompt. If a process is listed, ask the user before touching it.

**gb10-a must also reach gb10-b by ssh without a password**, over the direct link if there is one. Steps 4, 5 and 7 use it. Check it on gb10-a:

```
ssh -o BatchMode=yes gb10-b hostname
```

If it fails, make a key on gb10-a with `ssh-keygen`, add its public half to `~/.ssh/authorized_keys` on gb10-b, and compare the host key with the user the first time. Do not switch the host key check off.

## 3. Get the model, on both machines

The folder holds Baidu's release and, in the same place, our 4-bit shards of its experts. Without the shards the engine serves the release's own experts, which take more memory.

```
hf download baidu/ERNIE-5.5-Flash-Preview --revision ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe --local-dir ~/models/ernie55
hf download Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8 --revision cced8660ebc62149fcdd4fd0edcd78ad8285f9a7 --include "moe_L*.tffp6" --local-dir ~/models/ernie55
```

**Expect** 128 `.safetensors` files and 42 `moe_L*.tffp6` files on each machine:

```
ls ~/models/ernie55/*.safetensors | wc -l; ls ~/models/ernie55/moe_L*.tffp6 | wc -l
```

## 4. Get the engine

**Text:** install TensorFold 1.5.0 on both machines as [its README says](https://github.com/ashhart/TensorFold/tree/v1.5.0#1-install-tensorfold).

**Tensor:** build our branch on one machine and copy the result to the other. The two ranks refuse to start with different binaries, so do not build twice. You need Zig 0.17.0 and CUDA 13.0's `nvcc`.

```
# on gb10-a
git clone --branch mernie-v0.1.0 --depth 1 https://github.com/Bizuayeu/TensorFold ~/tensorfold-mernie
cd ~/tensorfold-mernie
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc     # 10 to 15 minutes
ls -l zig-out/native/bin/tensorfold-native
ssh gb10-b "mkdir -p ~/tensorfold-mernie/zig-out/native/bin"
scp zig-out/native/bin/tensorfold-native gb10-b:tensorfold-mernie/zig-out/native/bin/
```

The build prints compiler warnings, some under the words `failed command`. It succeeded if `zig build` exits with 0 and the file is there.

**Expect** the same digest from `sha256sum ~/tensorfold-mernie/zig-out/native/bin/tensorfold-native` on both machines.

The branch is TensorFold 1.5.0 with the memory added. Without a memory file it behaves like 1.5.0. It is not part of the upstream project, so report its problems here, not there.

**Both ways: NVIDIA's NCCL library.** The two ranks talk through `libnccl.so.2`, NCCL 2 for CUDA 13, which TensorFold does not include. If the machines do not have it, get it from NVIDIA's Python package. We run 2.30.7:

```
# on both machines (on Ubuntu, venv may need the package python3-venv)
python3 -m venv ~/nccl
~/nccl/bin/pip install nvidia-nccl-cu13==2.30.7
ls ~/nccl/lib/python3*/site-packages/nvidia/nccl/lib/libnccl.so.2
```

Note that path. Step 5 needs it as `TF_NCCL_LIB`.

## 5. Serve ERNIE without a memory

Do this in both ways of setting up. It separates problems of the machines and their link from problems of the memory. TensorFold documents it in its [ERNIE 5.5 recipe](https://github.com/ashhart/TensorFold/blob/v1.5.0/docs/recipes/ernie-5.5-flash-cuda.md) and its [guide to linked GB10 systems](https://github.com/ashhart/TensorFold/blob/v1.5.0/docs/recipes/multi-gpu-spark-cluster.md).

**Make one key for both machines.** The ranks prove it to each other. Never print it.

```
# on gb10-a
mkdir -p -m 700 ~/.mernie-host
(umask 077; head -c 32 /dev/urandom | base64 > ~/.mernie-host/rank.key)
ssh gb10-b "mkdir -p -m 700 ~/.mernie-host"
scp -p ~/.mernie-host/rank.key gb10-b:.mernie-host/rank.key
```

**Find the direct link's names on each machine.** `ip -br addr` shows the interface that holds the link's address, and `rdma link` shows the adapter behind that interface (`link <adapter>/1 … netdev <interface>`). On a GB10 system one cable shows up twice, for example as `rocep1s0f1` on `enp1s0f1np1` and as `roceP2p1s0f1` on `enP2p1s0f1np1`. On each machine, name the interface that holds **that machine's own** address on the direct link, and both adapters with a comma between them.

**Set these on both machines**, each with its own interface and adapter. This is the set we run with. We have not tested every variable on its own.

```
export NCCL_SOCKET_IFNAME=<interface> NCCL_IB_HCA=<adapter>,<its twin> TF_TP_ROCE_HCA=<adapter>,<its twin>
export NCCL_IB_GID_INDEX=3 NCCL_RUNTIME_CONNECT=0 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0
export TF_NCCL_LIB=<path to libnccl.so.2 from step 4>
```

**Start rank 1, then rank 0 within five minutes.** Rank 1 gives up after that. `ENGINE` is `tensorfold` for the text way, and `~/tensorfold-mernie/zig-out/native/bin/tensorfold-native` for the tensor way.

```
# on gb10-b
ENGINE serve ~/models/ernie55 --tp 2 --rank 1 --master 192.0.2.1 --master-port 29583 --rank-secret ~/.mernie-host/rank.key --context 65536 --parallel 2 --drafter ~/models/ernie55
# on gb10-a
ENGINE serve ~/models/ernie55 --tp 2 --rank 0 --master 192.0.2.1 --master-port 29583 --rank-secret ~/.mernie-host/rank.key --context 65536 --parallel 2 --drafter ~/models/ernie55 --host 127.0.0.1 --port 8896
```

**Put a memory limit in front of both commands.** Without it, reading the weights can fill the machine with cached file pages until the kernel stops the server or the machine stops answering.

```
systemd-run --user --scope -q -p MemoryMax=96G -p MemoryHigh=16G -p MemorySwapMax=0 ENGINE serve …
```

Loading takes several minutes. Keep both running in their own terminals.

**Or run them without a terminal**, as a systemd unit. Run `loginctl enable-linger` once on both machines first: otherwise systemd ends the unit when the last login closes. This is the whole command for gb10-b. On gb10-a, use its own names, `--rank 0`, and add `--host 127.0.0.1 --port 8896`. Write `$HOME` here, because `~` is not expanded inside `--setenv`.

```
systemd-run --user --unit=ernie -p MemoryMax=96G -p MemoryHigh=16G -p MemorySwapMax=0 \
  --setenv=NCCL_SOCKET_IFNAME=<interface> --setenv=NCCL_IB_HCA=<adapter>,<its twin> --setenv=TF_TP_ROCE_HCA=<adapter>,<its twin> \
  --setenv=NCCL_IB_GID_INDEX=3 --setenv=NCCL_RUNTIME_CONNECT=0 --setenv=NCCL_CUMEM_ENABLE=0 --setenv=NCCL_CUMEM_HOST_ENABLE=0 \
  --setenv=TF_NCCL_LIB=<path to libnccl.so.2> \
  ENGINE serve $HOME/models/ernie55 --tp 2 --rank 1 --master 192.0.2.1 --master-port 29583 --rank-secret $HOME/.mernie-host/rank.key --context 65536 --parallel 2 --drafter $HOME/models/ernie55
journalctl --user -u ernie -f             # its log
systemctl --user stop ernie               # on rank 0. Rank 1 ends with it
systemctl --user reset-failed ernie       # after a failed start, before the next one
```

**Expect** one model from `curl -s http://127.0.0.1:8896/v1/models` on gb10-a. Then ask it something:

```
curl -s http://127.0.0.1:8896/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"ernie55","messages":[{"role":"user","content":"Hello"}],"max_tokens":200}'
```

The model's ID is the name of its folder. The engine may warn that `libtfgrammar.so` is missing. This setup does not need it.

Do not go on until this works. For the text way, leave the server running and go to step 6. For the tensor way, stop it and go to step 7, which starts it again by itself.

## 6. Text: attach the memory

On this computer, keep a tunnel to rank 0 open in its own terminal:

```
ssh -N -L 8896:127.0.0.1:8896 gb10-a
```

Check the whole path with an empty memory of its own. It takes a minute or two:

```
python -m mem.chat --url http://127.0.0.1:8896/v1 --check
```

**Expect** `"ok": true`. `tools` means that the model really called both memory tools, and `memory_in_context` that it followed a sentence from the memory.

For one question without OpenCode's window, which an agent cannot use, add `run "…"`:

```
python -m mem.chat --url http://127.0.0.1:8896/v1 run "Hello"
```

The model's reasoning, often in English, can appear in front of its answer there. `run` does not read a pipe, because a script's caller may leave one open and OpenCode would wait for its end. To send piped text along with the question, add `--stdin`:

```
git diff | python -m mem.chat --url http://127.0.0.1:8896/v1 --stdin run "Review this change"
```

Start the real chat from the folder you want to work in, with this repository on Python's path. Keep these lines as a script or an alias for the user:

```
PYTHONPATH=/path/to/mERNIE python -m mem.chat --url http://127.0.0.1:8896/v1
```

In PowerShell: `$env:PYTHONPATH = "C:\path\to\mERNIE"; python -m mem.chat --url http://127.0.0.1:8896/v1`

The setup is complete. Read [what to tell the user](#9-tell-the-user).

## 7. Tensor: connect this computer to the server's controller

Coming from the text way? Stop the server of step 5 on both machines and close the tunnel of step 6. The controller starts its own.

**On this computer**, install the tokenizer package and get the model's tokenizer:

```
python -m pip install tokenizers
hf download baidu/ERNIE-5.5-Flash-Preview tokenizer.json --revision ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe --local-dir ~/mernie-site
```

**On both machines**, clone this repository at the same commit as here (`git rev-parse HEAD`). The controller refuses to run when the three copies differ.

```
git clone https://github.com/Bizuayeu/mERNIE ~/mERNIE
```

**Write the site file.** Copy [host/site.example.json](../host/site.example.json) to `~/mernie-site/site.json`, outside this repository, and change it:

| Key | Value |
|---|---|
| `rank0` | Rank 0's name for ssh on this computer |
| `rank1` | Rank 1's name for ssh **on rank 0** |
| `repo` | This repository's folder on both machines |
| `state` | A private folder on both machines for memory files, logs and process records |
| `port` | The port rank 0 serves on, reachable from rank 0 only |
| `tokenizer` | The `tokenizer.json` from above, relative to the site file |
| `serve` | The command that worked in step 5, word by word, **without** `--rank`, `--host` and `--port`. The controller adds those |
| `env` | The variables from step 5, `TF_NCCL_LIB` included: first rank 0's, then rank 1's |
| `wrap` | A command to run the engine under. The example limits its memory, so that a full machine stays reachable. `[]` for none |
| `peer_ssh` | Optional. Extra ssh options from rank 0 to rank 1, such as `["-i", "~/.ssh/id_link"]` |
| `ssh_config` | Optional. An ssh configuration file for this computer, relative to the site file |

A path that starts with `~/` is expanded on the machine that uses it.

**Let the server outlive your login.** By default, systemd ends a user's programs when the last ssh session closes, and `wrap` in the example runs the engine under systemd. Run this once on both machines:

```
loginctl enable-linger
```

**Check it without starting anything:**

```
python -m mem.apply --site ~/mernie-site/site.json --status
```

**Expect** `"state": "stopped"`. An error names the setting or the machine at fault.

## 8. Tensor: make and load the first memory

A memory needs at least one sentence. Use one whose effect is easy to see, and take it back later. This one asks for every reply to start with 結論：

```
python -m mem.note add personality "返事は必ず「結論：」から始める"
python -m mem.apply --site ~/mernie-site/site.json --dry-run
python -m mem.apply --site ~/mernie-site/site.json
```

The dry run counts the memory's rows on this computer. The last command starts the server to capture the memory, stops it and starts it again with the memory loaded. That takes several minutes, and it says on stderr which part it is in.

**Expect** `"state": "applied"`, then `"state": "current"` from `--status`.

```
python -m mem.chat --site ~/mernie-site/site.json --check
python -m mem.chat --site ~/mernie-site/site.json run "空はなぜ青いのですか？"
```

**Expect** `"ok": true` from the first command. The second reply should start with 結論：, although that sentence is nowhere in its context. That is the tensor memory at work.

Take the sentence back, add what the user wants the model to be, and load again:

```
python -m mem.note list
python -m mem.note drop NUMBER      # the number that list shows for that sentence
python -m mem.note add personality "…"
python -m mem.apply --site ~/mernie-site/site.json
```

If the model should have a name, add it as a personality sentence, such as `名は青葉`. [Tensor memory](tensor-memory.md) explains what to put in and what the command does.

The chat command is the one in step 6, with `--site ~/mernie-site/site.json` in place of `--url …`. It opens its own tunnel.

## 9. Tell the user

- How to start a chat, as one line to copy
- Text: new sentences reach the model during the chat. Tensor: they reach the tensor when `python -m mem.apply` runs, which restarts the server, with every chat closed
- How to stop the server: Ctrl+C on both ranks, or `python -m mem.apply --site … --stop`
- `python -m mem.apply` takes several minutes, and other commands on the same memory wait or refuse until it ends
- Where the memory is: `~/.mernie` on this computer unless `MERNIE_HOME` says otherwise. It is private and nothing else has a copy, so back it up. The tensor way also keeps captured memories in the `state` folder on both machines
- [Memory tools](memory-tools.md) shows how to see, correct and take back what the model remembers
