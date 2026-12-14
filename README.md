# mERNIE

[日本語](README.ja.md)

**mERNIE** ("Marnie") is an experiment: give [ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) a memory that is held as activations, not as text in the context, without training and without new parameters.

The model reads a memory text once, and the values of its six sparse-attention layers (MLA-DSA) at that pass are saved. During a conversation, a second attention in each of those layers reads only that saved memory, with the layer's own weights, and its output is added to the original attention's.

## Status

Nothing is released yet. Work in progress is on the [`dev`](https://github.com/Bizuayeu/mERNIE/tree/dev) branch. This branch receives deliverables once they are measured to work.

## License

[MIT](LICENSE). ERNIE 5.5's weights carry their own license.

## Credits

ERNIE 5.5 is by Baidu. TensorFold is by its maintainers and contributors. The starting idea comes from the [MemT-1.0 technical report](https://arxiv.org/abs/2610.26825).
