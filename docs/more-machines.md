# Three or four machines (backlog)

**This does not work yet.** TensorFold serves ERNIE 5.5 on one or two ranks and refuses `--tp 3` and `--tp 4` at startup. This page is the list of what has to change, in the order we would take it. It is for anyone, person or agent, who wants to try.

It comes from reading the source of TensorFold's `main` at `fc53a5d578` (31 December 2026). Nothing here has run on three or four machines, so treat every "should" as a guess to check. The numbers with `#` are TensorFold pull requests. Paths start at `zig/src/families/ernie5_5/` unless they say otherwise.

## Decide first

- **Which answer is the reference.** Today one rank and two ranks give the same bits, because one rank also adds two partial sums, the first half and the second. Four ranks that add four quarters round in another order. Either keep the two halves inside every sum, or choose a new reference and compare with it.
- **What to do with the remainder at three.** 512 experts, 2,048 prompt rows and 64 attention heads do not divide by three. An all-gather wants equal parts, so uneven parts need padding.

## In this order

| Step | From | What assumes two ranks | What to do |
|---|---|---|---|
| 1. Close the shared pass | #11775 | `batch_serve.zig`, `Prices.candidate` asks only whether there is another rank, not how many | Allow it at two ranks only, **before** step 2 opens the gate. Otherwise it turns on at three and four without a word |
| 2. The base | #6679 | `admit` in `native.zig` and the `o.tp == 2` tests below it. `[2]Weight` and `loadHalf` in `weights.zig`. `addHalves`, `sumZ`, `[2]` buffers and the `/ 2` of heads, experts and columns in `forward.zig`, and the same in `pack.zig` and `dsa_local.zig`. The session in `tp.zig`, which opens for two ranks and reads identities, votes and free memory as `[2]` | Take the number of ranks as an argument. This is the largest step, and nothing can be measured before it |
| 3. Prompt rows | #11135, #11490, #11695, #11988 | `plan` in `hca_rows.zig` cuts `(n + 1) / 2` and refuses rank 2 and up. `choose` in `hca_local.zig` tests `n / 2` | Cut by the number of ranks, test the smallest part, pad the last ranks. #12282 and #12318 should follow without changes |
| 4. The other prompt work | #7712, #7860, #7967 | `indexRows` in `forward.zig`, the experts a rank sums, the sizes in `work_rows.zig` | The same cut. See whether #10543 is still used after step 3 before widening it |
| 5. Expert tiles (A8) | #11360, #11630 | One `o.tp == 2` in `native.zig` loads the kernel | Widen that line. It needs a GPU test with the new expert counts and a receipt at that number of ranks |
| 6. Prompt tiles | #11158 | The shape tables in `qmmf_bulk.zig` were measured for halves | Measure the row counts that three and four ranks produce, then add them |
| 7. The output head | #7430, #12321, #10230 | The vocabulary is cut in two: `halves.zig`, `draft_halves.zig`, and the reading in `backend.zig` | Cut it by the number of ranks. 201,216 entries divide into 128-row tiles at three (524 each) and at four (393 each) |
| 8. The shared pass again | #11775 | `ffn.zig` loops over ranks 0 and 1 | Loop over all of them, then open what step 1 closed |

## Measure again

These should run as they are, but their values were chosen on two machines.

- #10648: the 1,024-row limit while another stream decodes
- #11430: the size and rate of the L2 prefetch
- #12206: how long a waiting rank polls. Each one uses about half a CPU core more while it decodes
- #12693: how closely two startup timings must agree

## Should need no change

#11938, #11939, #12162, #12203, #12233 and #12472 act on rank 0 alone, or on windows that every rank runs whole.

## In mERNIE

**The text way** runs on TensorFold itself and does not use the controller. Once TensorFold serves ERNIE on more ranks, only [Setup](setup.md) should need new words.

**The tensor way** needs this as well:

| Where | What to do |
|---|---|
| [Our branch](https://github.com/Bizuayeu/TensorFold/tree/mernie) of TensorFold | Move it to a `main` that holds the steps above. It starts from the `main` of 27 December 2026 and changes `forward.zig` and `native.zig`, which step 2 changes too |
| The memory in the engine | Little. Every rank holds all of the memory's rows, and reads them for its share of the conversation's rows or heads. `memory.zig` sizes its buffers for half of the heads, which should also cover a smaller share. `follower.zig` names every follower's capture `.r1.rows` |
| `host/serve.py` | It has one `peer`, and takes that to be rank 1. Tell each peer its rank, compare the ready lines and the captured rows of all of them, copy the file to all of them, and stop the rest even when one fails to stop |
| `mem/site.py`, `host/site.example.json` | The keys are `rank0`, `rank1`, one `peer_ssh`, and `env` as a list of two. Whatever replaces them, keep reading today's files: people have them |
| Tests and pages | `mem/test_host.py`, `mem/test_site.py`, `mem/test_apply.py`, [Setup](setup.md) and [Tensor memory](tensor-memory.md) describe two machines |

## Cables

- **Three machines** can be cabled in a triangle. Every machine then reaches the other two.
- **Four machines in a ring, without a switch**, have no cable between opposite corners. TensorFold checks every pair at startup, so it needs `TF_CUDA_PEER_RING=1` on all four, a ring for NCCL, and an NCCL graph file for each rank. Its [GLM-5.3-Flash recipe](https://github.com/ashhart/TensorFold/blob/main/docs/recipes/glm-5.3-flash-cuda.md#more-ranks) has the NCCL settings.
- ERNIE sends its small exchanges over RDMA through TensorFold's [`fabric/tp`](https://github.com/ashhart/TensorFold/blob/main/zig/src/fabric/tp/README.md), which has a path for the gathers of three to eight ranks and leaves sums to NCCL. On a ring of four, that path also needs `TF_TP_ROCE_RELAY=1`. TensorFold calls it experimental.

## When you try

Start with a check on one GPU: hold every part in one process, and compare its output with today's. It finds a wrong cut without a second machine. Then go to three or four machines, and compare drafted with undrafted, concurrent with alone, and resumed with fresh.

Changes to the engine belong in [TensorFold](https://github.com/ashhart/TensorFold). Changes to the controller belong here.
