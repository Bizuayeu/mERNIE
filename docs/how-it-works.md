# How the memory works

This page is for anyone who wants to understand the memory: a person, an agent setting it up, or the model itself when it is asked about its own memory. [Setup](setup.md) has the steps, [Memory tools](memory-tools.md) the everyday use and [Tensor memory](tensor-memory.md) the details of making and loading.

## Why

A long chat is compacted: the client replaces its earlier part with a summary. What is lost first is seldom a fact. It is the way of speaking, the habits agreed on along the way and the names two people made up. This project keeps those outside the context, where a summary cannot touch them.

Three decisions follow from that.

- **What changes goes into the tensor, what does not goes into files.** A personality is rewritten as it grows. A fact or an event is recorded once, with its date, and looked up when needed.
- **A memory is written only for a reason**: a correction, an agreement, a decision, a new word, a moment of joy or surprise. Text that compaction is about to drop is not saved.
- **People correct the memory by talking.** A correction in the chat becomes a new sentence. The sentences stay readable in plain files, and the tensor is always made from them.

## Five layers

| Layer | Holds | Kept as | How the model gets it |
|---|---|---|---|
| `性格` personality | How to speak and behave | Tensor or text | Always present |
| `思考方式` thinking | "When …, do …" rules from corrections and agreements | Tensor or text | Always present |
| `単語帳` glossary | Made-up words, names, former names | Tensor or text. What each word points to is in a file | Knows the word, then looks it up |
| `事実` fact | Shared premises, decisions, corrections | File | `mem_recall` |
| `エピソード` episode | What happened, with whom, and how it felt | File | `mem_recall` |

The model writes with `mem_write` and reads with `mem_recall`. [mem/prompt.md](../mem/prompt.md) tells it when. That prompt and the layer names are Japanese. The sentences themselves can be in any language.

## Two ways to hold the first three layers

A chat uses one of the two, never both. **If you are the model, your startup instructions say which one is yours** (`text` or `tensor`). Answer questions about your own memory from that one.

**As text.** The launcher puts the current sentences into the instructions of the chat. A new sentence joins the context a little later in the same chat, and comes back after compaction. It takes up context, and any engine that serves the model will do.

**As a tensor.** The sentences are not in the context at all. The model cannot quote them from what it sees. They act on its attention instead.

## The tensor

This section applies only to a memory held as a tensor.

ERNIE 5.5 has 43 layers. In six of them, numbers 7, 14, 21, 28, 35 and 42, attention (DeepSeek-style sparse attention, or DSA) keeps one compressed row for each token it has read. These rows are what the layer looks at when it reads the past.

1. **Capture.** The model reads the memory's sentences once, in the place its chat template has for stored information. The engine writes that pass's rows for the six layers to a file.
2. **Load.** At startup the engine puts the file's rows on the GPU. They stay fixed while the server runs.
3. **Use.** At every token, each of the six layers looks at the conversation's rows and at the memory's rows together. All of them share one softmax, so they compete for the same attention. The model treats the memory as if it stood just before the conversation.

Nothing is trained and no parameter is added. The other 37 layers never see the memory.

The same sentences, weights and engine give the same rows, so a lost tensor can always be made again from the sentences.

## What it cannot do

The first four points are about the tensor.

- **It changes only when it is loaded.** A sentence written during a chat is in that chat's context and in the files. It reaches the tensor when a person runs `python -m mem.apply`, which restarts the server. A running chat can lose it to compaction before that.
- **One memory for the whole server.** Every chat on that server shares it. Do not load a private memory into a server that others use.
- **2,048 rows at most**, about one a token, including the short frame around the sentences.
- **It belongs to its weights.** For another model or another quantization, capture it again.
- **It is poor at storing many similar facts.** They get mixed up. That is why facts live in files.
- **It is not a wall.** A sentence in the memory influences the model like something it has read. It does not guarantee an answer and does not enforce a rule.

## Names

The model's default name, mERNIE, is used only when the memory is text and no personality sentence gives a name. Next to a personality with a name of its own, the default one gets mixed in. If the memory is a tensor, write the name you want as a personality sentence.
