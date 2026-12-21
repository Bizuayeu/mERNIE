# mERNIE

[English](README.md)

**mERNIE**（マーニー）は、[ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) に、文脈の文ではなく活性として持つ記憶を、学習なし・新しいパラメータなしで持たせる試みです。

記憶の文章をモデルに一度だけ読ませ、そのときの疎アテンション 6 層（MLA-DSA）の値をファイルに取っておきます。会話のあいだは、その 6 層の中で 2 本目のアテンションが、層と同じ重みでそのファイルだけを読み、出力を元のアテンションの出力に足します。記憶は文脈に並ばないので、会話が伸びても押し流されません。

この実験では二つの問いを扱います。

1. **薄まり**：system block に置いた記憶を、素のモデルは文脈が伸びると失うか。
2. **効果**：長い文脈で、記憶の枝が、同じ記憶を普通に前置きした時より、記憶の事実の NLL を良くするか。記憶と無関係な prompt の出力は動かさないか（KL）。

## 状態

開発は `dev` で進めます。`main` には仕上がった成果物だけを置きます。

| 段 | 状態 |
|---|---|
| GB10 2 台で ERNIE を配信する | [TensorFold](https://github.com/ashhart/TensorFold) の上流で済み（ERNIE 5.5 の CUDA の recipe） |
| TensorFold の ERNIE に `prompt_logprobs` を足す | 上流で実装済み |
| 測定 1（薄まり） | 内部で実施。結果は非公開 |
| 活性の取得と記憶の枝 | TensorFold の実験用フォークで実装済み（フォークは公開していない） |
| 測定 2（効果） | 内部で実施。結果は非公開 |
| [記憶の操作](docs/memory-tools.md) | [mem/](mem/) に手元の記憶を扱う道具と、指定した配信に新しい版を載せる別コマンド `python -m mem.apply` を実装済み。道具の評価は台本の会話で内部で実施。結果は非公開 |

## 対象の構成

- 重み：[ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8](https://huggingface.co/Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8)。記憶のファイルは、取得した時の重み専用です。
- エンジン：TensorFold、GB10 2 台、TP=2。

## ライセンス

[MIT](LICENSE)。ERNIE 5.5 の重みには、それ自身のライセンスがあります。

## クレジット

ERNIE 5.5 は Baidu のモデルです。TensorFold はその保守者と寄与者のものです。着想は [MemT-1.0 技術レポート](https://arxiv.org/abs/2610.26825) から得ました。
