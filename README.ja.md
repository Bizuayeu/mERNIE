# mERNIE

[English](README.md)

**mERNIE**（マーニー）は、[ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) に、文脈の文ではなく活性として持つ記憶を、学習なし・新しいパラメータなしで持たせる試みです。

記憶の文章をモデルに一度だけ読ませ、そのときの疎アテンション 6 層（MLA-DSA）の値を取っておきます。会話のあいだは、その 6 層の中で 2 本目のアテンションが、層と同じ重みで取っておいた記憶だけを読み、出力を元のアテンションの出力に足します。

## 状態

まだ何も公開していません。作業中の物は [`dev`](https://github.com/Bizuayeu/mERNIE/tree/dev) の枝にあります。この枝には、測って効くと分かった成果物だけを置きます。

## ライセンス

[MIT](LICENSE)。ERNIE 5.5 の重みには、それ自身のライセンスがあります。

## クレジット

ERNIE 5.5 は Baidu のモデルです。TensorFold はその保守者と寄与者のものです。着想は [MemT-1.0 技術レポート](https://arxiv.org/abs/2610.26825) から得ました。
