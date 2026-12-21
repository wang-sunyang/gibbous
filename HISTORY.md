---
AIGC:
    Label: "1"
    ContentProducer: 001191110102MACQD9K64018705
    ProduceID: 3814623533872972_0-drive/254955523216080661/gibbous/HISTORY.md
    ReservedCode1: ""
    ContentPropagator: 001191110102MACQD9K64028705
    PropagateID: 1009796962063449#1797346109671
    ReservedCode2: ""
---
# 历史遗留文件 / Fossil layers

> These files are kept on purpose. They mark the stages this project actually went through.

一个从零手写的模型，过程本身就是结果的一部分。下面每一组文件都对应一个真实走过的阶段。
删掉它们仓库会更干净，但会少掉「它是怎么长成现在这样」的证据。

---

## 一、v0.1 的四个起点权重（64d × 4L）

| 文件 | 参数量 | 词表 | 阶段 |
|---|---:|---:|---|
| `gibbous-0.1-qian-en.npz` | 0.21M | 65 | 纯英文起步，tinyshakespeare |
| `gibbous-0.1-qian.npz` | 0.47M | 2081 | 中英混合，v0.1 默认权重 |
| `gibbous-0.1-qian-v2.npz` | 0.47M | 2081 | 从 qian 续训 3000 步，val 3.57 → 2.95 |
| `gibbous-0.1-v10.npz` | 0.47M | 2085 | v0.1 最终版，现在的生成分支 |

`qian` 取「乾」。早期语料只覆盖乾坤两卦，后来才扩成中英混合。

这组文件不是废弃的：`sample.py` 默认加载 `qian.npz`，`CONTRIBUTING.md` 的复现命令也以它为
起点。`v10` 更是 v0.2 双分支里的生成分支，占断 75.2% 的记录就是它跑出来的。

---

## 二、五份原始语料（data/input*.txt）

| 文件 | 大小 | 来源 |
|---|---:|---|
| `data/input_en.txt` | 1.11MB | tinyshakespeare，纯英文 |
| `data/input.txt` | 2.88MB | 莎剧 + 朱熹《周易本义》，中英混合 1.72M 字符 |
| `data/input_en_yijing.txt` | 236K | Legge 英译《易经》，sacred-texts 逐页提取 |
| `data/input_baihua.txt` | 96K | 朱生豪译《仲夏夜之梦》，28k 中文字 |
| `data/input_baihua_yijing.txt` | 7K | 朱熹注疏 → 白话对照，乾坤屯需讼师比小畜否 9 卦 |

这是 v0.1 的语料形态：几个手工整理的 txt，字符级 tokenizer 直接切。

v0.2 起改用 `corpus_*_v8.txt` 四体裁结构语料，这五份不再参与训练。但它们是 v8 的上游——
`build_corpus_v8.py` 里相当一部分内容就是从 `input.txt` 抽出来的，删了会断掉语料溯源链。

---

## 三、手写 BPE（bpe_tokenizer.py / bpe_tokenizer.json）

`bpe_tokenizer.py` 从首次提交就在仓库里。v0.1 时期写了它，但主线一直走字符级，BPE 这条
支线没跑通；到 v0.2 做 token 粒度实验时才真正启用（`train_bpe.py` + 222KB 的
`bpe_tokenizer.json` 词表），最后又被 sentencepiece 取代。

换掉的原因不是自己写的不能用，而是 sentencepiece 在边界处理和序列化上更省事。

手写版本留着，因为它记录了「为什么最后选了现成的」。这件事只看结论看不出来。

---

## 版本锚点

仓库没有给 v0.1 打 tag，所以在这里记一笔 commit 对照：

| 版本 | 状态 | commit | 日期 |
|---|---|---|---|
| v0.1 · 乾 | 字符级 0.47M，初经 3/40 + 0/25 | `89285ee1` | 2026-12-08 |
| v0.2 · 见龙 | BPE 1.313M，初经 28/40 + 25/25 | `e3983adf` | 2026-12-14 |

`89285ee1` 之后到 `e3983adf` 之间没有任何提交，v0.2 的全部工作是在本地完成后一次推上来的。
所以 `89285ee1` 就是 v0.1 的完整状态，要看 v0.1 长什么样，checkout 到这个 commit 即可。

---

## 为什么留着

1. **对照基线**：`v10` 和 `qian` 仍在服役，不是存档。
2. **可追溯**：`AUDIT.md` 每一阶段的门槛核验都引用了这些文件名，删了会让历史报告悬空。
3. **诚实**：一个宣称「从零手搓」的项目，应该让人看见中间产物长什么样，包括没走通的。

## 只想要推理的话

只需两个文件：

```
gibbous-0.2-jianlong.npz
data/bpe/bpe6144.model
```

其余都可以忽略，但不必删除。

---

> 本内容由 Coze AI 生成，请遵循相关法律法规及《人工智能生成合成内容标识办法》使用与传播。
