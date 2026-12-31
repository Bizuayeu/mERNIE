# mERNIE

[English](README.md)

**mERNIE**（マーニー）は、[ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) に、長い会話が圧縮されても残る記憶を持たせます。残るのは、性格、身に付けた習慣、一緒に作った呼び名です。学習はせず、パラメータも足しません。

- **記憶はモデルが自分で書きます。** 会話の中で訂正された時、何かを決めた時、嬉しいことがあった時に、二つの道具で書き留めます。
- **どの一文も、人が読んで直せます。** 記憶は、手元のコンピュータにあるただのテキストファイルです。
- **文を文脈の外に置けます。** モデルに一度だけ読ませ、アテンション 6 層が計算した行をファイルに取っておきます。その後は、同じ 6 層が、会話の行と一緒にそのファイルの行を読みます。文脈に並んでいないので、圧縮で要約されることがありません。

## 読む順番

文書は英語です。

| したいこと | 文書 |
|---|---|
| 自分で、または LLM に頼んで組み立てる | [Setup](docs/setup.md) |
| 考え方と限界を知る | [How the memory works](docs/how-it-works.md) |
| テンソル記憶を作る・載せる・戻す | [Tensor memory](docs/tensor-memory.md) |
| 記憶を書く・引く・直す | [Memory tools](docs/memory-tools.md) |
| 困った時 | [Troubleshooting](docs/troubleshooting.md) |
| 3 台・4 台で動かすために足りない物（まだ動きません） | [Backlog](docs/more-machines.md) |

LLM に頼む時は、このリポジトリを渡して「mERNIE をセットアップして。docs/setup.md のとおりに進めて」と言ってください。使う機械などを聞かれます。ソースを読ませる必要はありません。

## 二つの使い方

| | 文章で渡す（text） | テンソルで載せる（tensor） |
|---|---|---|
| 記憶の場所 | 文脈の中。圧縮の後も入れ直す | 文脈の外 |
| エンジン | [TensorFold](https://github.com/ashhart/TensorFold) 1.5.0 | 記憶を読む機能を足した[ブランチ](https://github.com/Bizuayeu/TensorFold/tree/mernie) |
| 新しい文が効く時 | 同じ会話の中 | 載せ直した後（配信を起こし直す） |

どちらも、ERNIE の配信に GB10（DGX Spark と同じ系統）が 2 台、会話に [OpenCode](https://opencode.ai) が要ります。記憶のファイルは同じなので、文章で始めて、後からテンソルへ移れます。

組み立てた後は、一つのコマンドで会話を始めます。

```
python -m mem.chat --url http://127.0.0.1:8896/v1     # 文章で渡す
python -m mem.chat --site ~/mernie-site/site.json     # テンソルで載せる
```

## 中身

| 場所 | 内容 |
|---|---|
| [mem/](mem/) | 記憶の道具、会話の起動、記憶を載せるコマンド。Python 3.11 と標準ライブラリだけで動き、テンソルの時だけ `tokenizers` を足す |
| [host/](host/) | 2 台の配信を起こす・確かめる・止める台本と、設定の例 |
| [docs/](docs/) | 上の文書 |

起動時の指示と層の名前は日本語です。書き留める文は、何語でも構いません。

## 状態

実験です。自分たちの機械で、普段から使っています。記憶と道具の評価は内部で行い、結果は公開していません。`main` にはリリースだけを置き、中身は[変更履歴](CHANGELOG.md)に書きます。開発は `dev` で進めます。

1.0 までは、コマンドや設定が版の間で変わることがあります。記憶のフォルダに書き留めた文は、引き継ぎます。

テンソル記憶は、その配信につなぐ会話すべてで共有され、上限は 2,048 行、載せ直すまで変わりません。ほかの限界は [What it cannot do](docs/how-it-works.md#what-it-cannot-do) にあります。

## ライセンスとクレジット

[MIT](LICENSE)。ERNIE 5.5 の重みには、それ自身のライセンスがあります。エンジンのブランチは、TensorFold の Apache 2.0 のままです。

ERNIE 5.5 は Baidu のモデルです。TensorFold はその保守者と寄与者のものです。着想は [MemT-1.0 技術レポート](https://arxiv.org/abs/2610.26825) から得ました。
