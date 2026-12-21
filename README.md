# mERNIE

[日本語](README.ja.md)

**mERNIE** ("Marnie") is an experiment: give [ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) a memory that is held as activations, not as text in the context, without training and without new parameters.

The model reads a memory text once. The values of its six sparse-attention layers (MLA-DSA) at that pass are saved to a file. During a conversation, a second attention in each of those layers reads only that file, with the layer's own weights, and its output is added to the original attention's. The memory is not in the context, so a long conversation cannot push it out.

The experiment asks two questions.

1. **Dilution.** Does the plain model lose a memory placed in its system block as the context grows?
2. **Effect.** At long context, does the memory branch score a better NLL on the memory's facts than the same memory as a normal prefix, without moving the output on unrelated prompts (KL)?

## Status

Development takes place on `dev`. `main` holds finished deliverables only.

| Step | State |
|---|---|
| Serve ERNIE on two GB10 systems | Done upstream in [TensorFold](https://github.com/ashhart/TensorFold) (see its ERNIE 5.5 CUDA recipe) |
| `prompt_logprobs` for ERNIE in TensorFold | Implemented upstream |
| Measurement 1 (dilution) | Run internally. Results remain private |
| Activation capture and memory branch | Implemented in an experimental TensorFold fork (not published) |
| Measurement 2 (effect) | Run internally. Results remain private |
| [Memory tools](docs/memory-tools.md) | [mem/](mem/) provides local tools and a separate `python -m mem.apply` command to load a new memory version on a configured service. The tools were evaluated internally with scripted conversations. Results remain private |

## Setup it targets

- Weights: [ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8](https://huggingface.co/Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8). A memory file belongs to the weights it was captured with.
- Engine: TensorFold, two GB10 systems at TP=2.

## License

[MIT](LICENSE). ERNIE 5.5's weights carry their own license.

## Credits

ERNIE 5.5 is by Baidu. TensorFold is by its maintainers and contributors. The starting idea comes from the [MemT-1.0 technical report](https://arxiv.org/abs/2610.26825).
