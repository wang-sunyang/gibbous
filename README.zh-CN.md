# 几望 · Gibbous

<p align="center">
  <img src="assets/logo-dots.svg" width="120" alt="几望">
</p>

<p align="center"><em>取自月相 waxing gibbous：almost full, never full.</em></p>

<p align="center"><sub><strong>简体中文</strong> &nbsp;·&nbsp; <a href="README.md">English</a></sub></p>

> **差一点，才是几望。**

一个从零手写实现的最小 GPT。纯 NumPy，没有 PyTorch，没有 autograd，没有 `transformers`。

---

## 30 秒快速开始

只需要 Python 3.8+ 和 numpy。三条命令跑起来：

```bash
pip install -r requirements.txt   # 唯一依赖：numpy
python3 sample.py                 # 加载现成权重，生成中英双语样本
python3 grad_check.py             # 验证手推梯度的数值正确性
```

`sample.py` 默认加载 `gibbous-0.1-qian.npz`（已随仓库附带），无需先训练。
想指定中文开头：`python3 sample.py --start 初九`；想看非乱码率：`python3 sample.py --eval`。
想从零训练自己的权重，见下方「复现」。

---
## 这是什么
用中英混合语料（莎士比亚全集 + 《周易本义》注疏）训练的字符级 Transformer 语言模型。
前向传播、反向传播全部手写，用数值梯度检查验证正确性，最后跑通训练并生成中英文文本。
> **它不是一个能用的语言模型。**
>
> **它是一份「我确实从零写通过一次」的证据。**
---
## 为什么叫几望
「waxing gibbous」是月相，中文叫**盈凸月**：亮面已经超过一半，但还没有到满。
**几望** = 将满未满 = 差一点。
名字取自月相 waxing gibbous（盈凸月）：将满未满。
### 为什么不叫满月
> **因为满月之后就是亏。**
>
> **一个把「满」当目标的模型，会在到达的那一刻开始退化。**
几望的意思是：把「差一点」当成常态，而不是当成缺陷。
---
## 手写了什么
| 模块 | 文件 | 内容 |
|---|---|---|
| 分词 | `tokenizer.py` | 字符级，中英混合词表 2081 |
| 模型 | `model.py` | embedding、RMSNorm、attention + RoPE、SwiGLU、残差、损失 |
| 训练 | `train.py` | 数值梯度检查、AdamW、cosine 衰减、断点续训 |
| 记忆 | `memory.py` | 本地笔记、bigram 检索注入（不训练权重，隐私见 PRIVACY.md） |
**没有 autograd。** 所有梯度都是手推的，再用中心差分逐个参数核对。
---
## 架构
| 项目 | 值 |
|---|---|
| 词表大小 `vocab_size` | 2081（中英混合字符级） |
| 嵌入维度 `n_embd` | 64 |
| 注意力头 `n_head` | 4 |
| 层数 `n_layer` | 4 |
| 上下文长度 `block_size` | 64 |
| 参数量 | **0.47M** |
| 归一化 | RMSNorm（借鉴 DeepSeek-V3） |
| 位置编码 | 绝对位置 + RoPE（借鉴 DeepSeek-V3 的 decoupled RoPE 思想） |
| FFN 激活 | SwiGLU（借鉴 DeepSeek-V3，中间维度 8n/3） |

> 架构组件借鉴自 DeepSeek-V3 技术报告（arXiv:2412.19437），经严格控参数量对照验证：
> 参数更少（0.208M vs 0.210M）时 val_loss 仍低 0.22，收益来自架构而非堆参数。
> 对照实验的完整记录见 AUDIT.md 与 TRAINING.md 的 DeepSeek 组件小节。
---
## 项目结构

```
gibbous/
├── assets/logo-dots.svg     # 点阵凸月 logo
├── tokenizer.py             # 字符级分词器（v0.1 默认）
├── bpe_tokenizer.py         # BPE 子词分词器（v0.2 实验，增量式 + 堆优化）
├── bpe_tokenizer.json       # 训练好的 BPE 词表（217KB，8000 词表，随仓库附带）
├── model.py                 # 纯 NumPy 手写 GPT（RMSNorm/RoPE/SwiGLU/attention 全手写）
├── train.py                 # 训练脚本（AdamW + cosine 衰减 + 断点续训）
├── grad_check.py            # 独立梯度检查（发版门槛：误差 < 1e-3）
├── sample.py                # 从权重生成 + 非乱码率评估
├── growth_curve.py          # 成长曲线：从头训练，每 500 步采样，生成 GROWTH.md
├── long_train.py            # 长训实验：续训 + 按步 checkpoint + CSV 日志 + 采样
├── train_bpe.py             # BPE 版训练（扩容 6/6/192，从头训，非默认）
├── train_bpe_eval.py        # 训练中轻量句法评测钩子
├── train_baihua.py          # 白话中文注入实验（验证白话占比临界点，非默认）
├── prompt_scaffold.py       # prompt 流程约束脚手架（结构化起始模板，使用层技巧）
├── eval_syntax.py           # 句法发育评测（句式数+the占比+样本量，多 seed 固化三指标）
├── train_yijing_en.py       # 英译易经注入实验（验证卦概念+串味，非默认）
├── memory.py                # 检索式记忆（记笔记，不训练权重，默认关）
├── requirements.txt         # 唯一依赖：numpy
├── data/input.txt           # 中英混合语料（莎士比亚 + 周易本义注疏，172 万字符）
├── data/input_en.txt        # 英文原版语料存档（tinyshakespeare，供复现英文版）
├── data/input_baihua.txt    # 朱生豪《仲夏夜之梦》白话中文（2.8 万字，实验用）
├── data/input_baihua_yijing.txt  # 朱熹注疏白话对齐语料（9 卦，机器译文，实验用）
├── data/input_en_yijing.txt # 理雅各英译易经（23.6 万字符，实验用）
├── gibbous-0.1-qian.npz     # 训练产物（0.47M，中英混合，默认加载）
├── gibbous-0.1-qian-en.npz  # 英文版权重存档（0.21M，供对照）
├── TRAINING.md              # 训练记录（loss 曲线 + 生成样本 + 梯度检查）
├── GROWTH.md                # 牙牙学语成长记（每 500 步的采样演进）
├── CONTRIBUTING.md          # 贡献指南
├── RELEASE_NOTES.md         # v0.1 发版说明
├── AUDIT.md                 # 发版规范核验报告（七条门槛实测）
├── PRIVACY.md               # 记忆模块隐私风险分析
├── LICENSE                  # MIT 许可
├── .gitignore               # 忽略缓存与 *.output（含本地笔记 notes/）
├── README.md                # 英文版（默认显示）
└── README.zh-CN.md          # 中文版
```

---

## 训练结果
训练 10000 步（先 3000 步 + 续训 7000 步，中英混合语料，中文过采样 8 倍）。交叉熵 loss 从 **7.64** 降到 **1.68**（词表 2081，随机初始 ln(2081)≈7.64）。完整曲线与生成样本见 [TRAINING.md](TRAINING.md)。
| 指标 | 值 |
|---|---|
| 参数量 | 0.47M |
| val_loss | 7.64 → **1.6842**（10000 步，全程无过拟合反弹） |
| 英文非乱码率 | **92.8%**（语料词表口径，门槛 ≥ 60%） |
| 中文字符占比 | **89.0%**（中文 prompt 触发） |
模型同时学到了两种语言的统计规律：
- **英文 prompt**（换行起）→ 莎士比亚风格英文
- **中文 prompt**（`乾`/`初九`/`易曰` 起）→ 易经注疏风格文言
---
## 复现
从头训练中英混合版（默认语料，带梯度检查）——产出 3000 步基线
```bash
python3 train.py --steps 3000 --eval-interval 300 --save-interval 1500
```
从 3000 步基线续训到默认权重的 10000 步（3000 步存档在 `archive/`）
```bash
python3 long_train.py --load archive/gibbous-0.1-qian-3000step-original.npz \
    --steps 10000 --out gibbous-0.1-qian.npz
```
复现纯英文版（使用英文语料存档）
```bash
python3 train.py --data data/input_en.txt --steps 6400 --eval-interval 400
```
采样（默认双语展示；`--start 初九` 指定中文 prompt，`--eval` 计算非乱码率）
```bash
python3 sample.py
python3 sample.py --start 初九
python3 sample.py --eval
```
成长曲线（从头训练，固定 seed，每 500 步采样一次，产出 GROWTH.md）
```bash
python3 growth_curve.py
```
长训实验（续训 10000 步，按步存 checkpoint + CSV 日志 + 采样；非默认权重）
```bash
python3 long_train.py --steps 10000
python3 sample.py --load gibbous-0.1-qian-long.npz --eval
```
记忆（记笔记，不训练权重，默认关；笔记存本地 `notes/`，见 PRIVACY.md）
```bash
python3 memory.py add "乾坤易之门也"
python3 memory.py list
python3 sample.py --memory --start 乾坤   # 检索最相关笔记注入上下文
python3 memory.py clear                  # 随时清空
```
Prompt 脚手架 v2（第一性原理三段式 + 白话/文言/串味自动评估；使用层技巧，不是真推理）
```bash
python3 prompt_scaffold.py                              # 三段式完整报告
python3 prompt_scaffold.py --mode compare --start 乾    # 6 套模板三维打分对比
python3 prompt_scaffold.py --mode seeds --seeds 5       # 多 seed 稳定性
python3 prompt_scaffold.py --start 乾坤 --out report.md # 保存报告
```
英译易经实验（注入理雅各译本，验证卦概念与串味；非默认权重）
```bash
python3 train_yijing_en.py --repeat 3 --steps 2000 --out yijing_en_r3.npz
```
句法发育评测（三指标固化：完整句式数 + the 占比 + 样本量，多 seed）
```bash
python3 eval_syntax.py                                        # BPE 版 8 seed
python3 eval_syntax.py --load gibbous-0.1-qian.npz --tok char  # v0.1 对照
```
---
## 现在到哪了
版本号取自乾卦六爻。
| 版本 | 爻 | 卦辞 | 含义 |
|---|---|---|---|
| **0.1** | **潜** | 潜龙勿用 | **← 现在在这里** |
| 0.2 | 见 | 见龙在田 | 首次可用 |
| 0.3 | 惕 | 终日乾乾 | 工程打磨、安全对齐 |
| 0.4–0.8 | *渊* | 或跃在渊 | 内部代号，对外只写数字 |
| 0.9 | 跃 | 或跃在渊 | 能力跃迁前的临界 |
| 1.0 | 飞 | 飞龙在天 | 大版本 |
| — | ~~亢~~ | 亢龙有悔 | **永不发布** |
> **「潜」不是谦虚，是准确：0.47M 参数 + 字符级分词，它现在确实不能用。**
>
> **「亢」那一档永远空着。满月不在路线图上。**
---
## 局限
- **0.47M 参数、64 维嵌入、4 层**，这个规模只能捕捉字符层面的浅层统计规律。
- 生成文本是「莎士比亚风格的乱码」和「易经注疏风格的文言拼贴」，不是通顺的语言。
- 中文输出需用中文 prompt 触发（默认换行起是英文）；输出的是文言，不是现代中文。
- 字符级分词，无法理解词。
- 上下文只有 64 字符，记不住一段话。
---
## 下一步
按顺序加，每一步都会明显改善生成质量：
1. 更深的层数 / 更大的嵌入维度
2. **BPE 子词分词**替代字符级 ← 收益最大的一步
3. 更长的上下文
4. 更多训练数据
5. 换 GPU，把参数量提到 10M+
---
## 致谢
- 英文语料：[tinyshakespeare](https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt)
- 中文语料：[《原本周易本义》（四库全书本）](https://zh.wikisource.org/)，朱熹撰，公有领域
- 架构参考：[nanoGPT](https://github.com/karpathy/nanoGPT)（本仓库不使用其代码，仅作对照）
---
## 欢迎贡献
想让「几望」往前走一步？见 [CONTRIBUTING.md](CONTRIBUTING.md)。
特别欢迎代码审阅、梯度检查用例、可复现性修复，以及上面「下一步」清单里的对照实验——尤其是 **BPE 子词分词**。
项目定位是「从零手写」，因此保持纯 NumPy、手推梯度，不引入自动微分框架。

## 许可
MIT（详见 [LICENSE](LICENSE)），自由使用、修改、分发。

产物命名约定：权重按「仓库名-版本号-爻名」命名，如 `gibbous-0.1-qian.npz`（0.1 版 · 潜），等 0.2 出来时两个 npz 不会混淆。README、train.py、sample.py 中的引用已同步更新。