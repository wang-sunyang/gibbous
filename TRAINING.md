# 训练记录

> 本文件从原始训练日志提纯而来，只保留可验证的关键证据。
> 原始日志含本地环境路径，未随仓库公开。

---

## 配置与环境

| 项 | 值 |
|---|---|
| 语料 | tinyshakespeare，1,115,394 字符（`data/input.txt`） |
| 词表 | 65（字符级） |
| 划分 | train 1,003,854 / val 111,540 |
| 模型 | 4 层 / 4 头 / 64 维 / 上下文 64 |
| 参数量 | 0.21M（54 个张量） |
| 硬件 | 1 核 CPU |
| 优化器 | AdamW + cosine 衰减，batch size 16 |

---

## 梯度检查

手写反向传播 vs 中心差分数值梯度，用小模型（1 层 / 8 维）逐参数核对：

| 项 | 值 |
|---|---|
| 最大相对误差 | **2.529e-04** |
| 最差参数 | `blocks_0_attn_wqkv` |
| 耗时 | 0.6 s |
| 判定阈值 | < 1e-2 |
| 结论 | ✅ 通过，反向传播正确 |

---

## 训练过程

两轮共 6400 步。第一轮从零开始，第二轮从 `gibbous-0.1-qian.npz` 续训。

### 第一轮（从零，3200 步）

| step | train_loss | val_loss | lr |
|---:|---:|---:|---:|
| 1 | 4.1739 | 4.1692 | 1.00e-05 |
| 400 | 2.3401 | 2.3711 | 9.79e-04 |
| 800 | 2.1342 | 2.1857 | 8.92e-04 |
| 1200 | 2.0290 | 2.0865 | 7.49e-04 |
| 1600 | 2.0203 | 1.9927 | 5.73e-04 |
| 2000 | 1.9033 | 1.9354 | 3.94e-04 |
| 2400 | 1.7718 | 1.9201 | 2.40e-04 |
| 2800 | 1.7540 | 1.8415 | 1.37e-04 |
| 3200 | 1.6772 | 1.8477 | 1.00e-04 |

`val_loss`：4.17 → **1.85**

### 第二轮（续训，3200 步）

| step | train_loss | val_loss | lr |
|---:|---:|---:|---:|
| 1 | 1.7179 | 1.8777 | 5.00e-04 |
| 400 | 1.5705 | 1.8629 | 4.83e-04 |
| 800 | 1.6851 | 1.8380 | 4.34e-04 |
| 1200 | 1.5439 | 1.8350 | 3.61e-04 |
| 1600 | 1.5799 | 1.7539 | 2.75e-04 |
| 2000 | 1.6449 | 1.7491 | 1.89e-04 |
| 2400 | 1.5864 | 1.7641 | 1.16e-04 |
| 2800 | 1.5243 | 1.7382 | 6.72e-05 |
| 3200 | 1.5938 | **1.7446** | 5.00e-05 |

`val_loss`：1.85 → **1.74**

---

## 生成样本

训练结束后采样，起始字符 `\n`，400 个 token。以下为第二轮产物。

### temperature = 0.7

```
LADY ANLET:
What, hear say must of the save such is of the warls
To senight be stain, arm and the king hisses
That king themselve did all death.

CORIOLANUS:
Why, were tongue thee, faster be with may:
Hare like a have in a prove be to do hope;
As and of this like and whom for Volices,
And which the head, or make the have uncle,
This prouse against words before than fleed,
```

### temperature = 1.0

```
SO LOUCETES:
A mothzestned; arm: throod.

The most so wish,
Have in Cawinest-house king: I qut good fatherous down,
And not is our petain scarque unlsBegmience
Mays vercy sher eiths son how rid, at by and
Qhy more foot be to blow with to he may ages,
Is surel as peeches the kiss bly thoughtly would;
```

模型学到了：角色名（`CORIOLANUS`）、古英语（`thou` / `hath` / `thee`）、对话结构与标点节奏。
它是「莎士比亚风格的乱码」，不是通顺英文——这是 0.21M 参数 + 字符级分词的数学上限，见 README「局限」。

---

## 复现

```bash
# 从头训练（带梯度检查）
python3 train.py --data data/input_en.txt --steps 3200 --eval-interval 400

# 续训（基线架构权重已移除，此命令仅作历史参考）
python3 train.py --data data/input_en.txt --steps 3200 --no-grad-check \
    --lr 5e-4 --min-lr 5e-5 --warmup 0
```

> 注：以上记录是 **0.1 基线架构**（LayerNorm + GELU + 绝对位置）的训练历史。
> 该架构权重已随迭代移除，历史数据保留作对照。架构升级后的数据见下节。

---

## 架构升级：DeepSeek 组件版

主线 `model.py` 已整合 DeepSeek-V3 的三个组件（RMSNorm + RoPE + SwiGLU），
经严格控参数量对照验证有效（详见 `../deepseek_borrow/REPORT_STRICT.md`）。

| 项 | 基线架构 | DeepSeek 架构 |
|---|---:|---:|
| 参数量 | 0.21M（54 张量） | 0.21M（41 张量） |
| 梯度检查误差 | 2.529e-04 | 5.628e-04（仍 < 1e-3） |
| 最终 val_loss | 1.74 | **1.59** |
| 非乱码率 | 70.1% | 72.4% |

参数量持平（SwiGLU 中间维度压到 8n/3、RMSNorm 去掉 beta），
val_loss 改善 0.15——收益来自架构而非堆参数。

产物：`gibbous-0.1-qian-en.npz`（英文版新架构存档）。
中英混合版见下节。

```bash
# 英文版新架构：从头训练
python3 train.py --data data/input_en.txt --steps 6400 --eval-interval 800 --save-interval 3200

# 英文版：从权重生成
python3 sample.py --data data/input_en.txt --load gibbous-0.1-qian-en.npz --eval --n 500
```

---

## 中英混合版（当前默认）

为让 0.1 能输出中文，语料加入《周易本义》注疏，与莎士比亚语料混合训练。

| 项 | 值 |
|---|---|
| 语料 | 英文 111 万字符 + 中文 7.5 万字符（过采样 8 倍后占 35%） |
| 词表 | 2081（中英混合字符级） |
| 参数量 | 0.47M（41 张量） |
| 梯度检查 | 1.33e-04（独立脚本 `grad_check.py`，门槛 < 1e-3） |
| 训练步数 | **10000**（先 3000 步 + 续训到 10000，见下「长训实验」） |
| val_loss | 7.64 → **1.6842**（全程无过拟合反弹） |
| 英文非乱码率 | **92.8%**（语料词表口径） |
| 中文字符占比 | **89.0%** |

> 注：上表为**当前默认权重**（10000 步长训版）。最初的 3000 步基线（val 3.58）
> 已存档于 `archive/gibbous-0.1-qian-3000step-original.npz`，其生成样本见本节下方历史记录。

中文语料采用朱熹《原本周易本义》（四库全书本，公有领域），经文转繁体对齐注疏字形，
避免简繁两个字形并存导致词表分裂。中文过采样 8 倍以对抗英文语料的统计主导。

### 生成样本

中文 prompt「乾」触发（temperature=0.7）：

> 乾又艮坤坤之動之至於德〉
> 〈之德也〉君子以自外來也〈言之所以〉是也〈言順而以亨在下之義〉
> 〈止於上故其象占如此〉九五渙有孚于淵无咎〈以陽剛〉

中文 prompt「初九」触发：

> 初九：鹹其角，其墉，無咎。有孚，利有攸往。九五：困於牀以宮人於上。
> 井，貞吉。九五：初六三：喪童僕，無咎，無咎。

模型学会了语言切换：英文 prompt 起输出莎士比亚风格英文，中文 prompt 起输出易经注疏风格文言。
中文输出仍是「注疏风格拼贴」，不是现代中文回答——规模上限未变。

### 复现

```bash
# 中英混合：从头训练（默认语料）
python3 train.py --steps 3000 --eval-interval 300 --save-interval 1500

# 中英混合：双语生成
python3 sample.py
python3 sample.py --start 初九
```

---

## 长训实验：10000 步续训（给出「是否过拟合」的干净答案）

3000 步的 val_loss 最低点在终点、无反弹，曾被引申为「过拟合」——
但真正原因是**训练被提前叫停**：val 仍在明显下降通道里，是「还没学会」，不是「学会又忘」。

从主线权重 `gibbous-0.1-qian.npz` 续训 10000 步（lr 5e-4→5e-5，cosine），
每 500 步评估 + 存 checkpoint + 采样。脚本 `long_train.py`（独立实验，不碰主线）。

| 项 | 值 |
|---|---|
| 起点 val_loss | 3.6802 |
| **终点 val_loss** | **1.6842**（step 10000，全程最低） |
| train_loss | 2.16 → 1.45 |
| 耗时 | 16.6 分钟（1 核 CPU） |
| checkpoint | 20 份（每 500 步，按步编号不覆盖，本地留档） |

**过拟合判据核验**：真反弹 = 连续 3 个 eval 点抬升 + train 还在降。
全程只有 3 个**单点**抖动（step 5500/7500/8500，幅度 ≤0.06），
均立刻被下一步新低盖过，**无连续 3 点抬升 → 无过拟合**。

与 nanoGPT 基线的公平对比：char 级 0.47M 参数、词表 2081，
val 1.68 已接近 tinyshakespeare 经典基线（词表 65 的 1.48~1.8 区间）——
注意词表差 32 倍，绝对值不可直接比，看**相对降幅**：从随机初始 ln(2081)=7.64 一路降到 1.68，合计 **78%**（其中主线 3000 步贡献 53%：7.64→3.58，长训再贡献剩余部分：3.68→1.68）。

生成质量同步改善（`sample.py --load gibbous-0.1-qian-long.npz --eval`）：

| 指标 | 主线 3000 步 | 长训 10000 步 |
|---|---:|---:|
| 英文非乱码率（语料词表） | ~88% | **94.6%** |
| 中文字符占比 | ~85% | **88.7%** |
| 中文 2-gram 重复率 | ~5% | 3.8% |

中英串味仍有残留（如中文串出 `tiseth`），属 0.2+ 待解。
长训权重**未设为默认**——v0.1 定位不变，存档作对照。

### 复现

```bash
python3 long_train.py --steps 10000              # 从默认权重续训
python3 sample.py --load gibbous-0.1-qian-long.npz --eval
```

完整 loss 表见 `long_train_log.csv`，曲线图 `long_train_curve.png`，逐段样本 `long_train_samples.md`。

---

## BPE 扩容实验（v0.2 预演，未设为默认）

按「先扩词表 → 再扩容量 → 最后跑步数」三步走，做 BPE + 扩容对照。
**动手前先存档了全部旧权重**（`archive/`，字节级校验一致）。

### 工程实现

| 项 | 说明 |
|---|---|
| `bpe_tokenizer.py` | 增量式 BPE：最小堆 + pair→word 倒排索引，训练 21s；堆优化 encode，全语料 1.1s |
| 无损验证 | 随机片段 encode→decode 100/100 内容一致（Ġ=空格、Ċ=换行，GPT-2 思路） |
| `train_bpe.py` | 独立训练脚本，梯度检查用小词表(65)保证成本恒定：误差 8.67e-5 ✅ |
| 配置 | 6 层 / 6 头 / 192 维 / 上下文 128，词表 8000，**5.77M 参数**（字符级 12.3 倍） |

> 注：小爱建议的 6/6/128 不合法（128 不能被 6 整除），改用 192 维。

### 训练结果（2000 步，38 分钟）

| 指标 | 字符级长训（10000 步） | BPE 版（2000 步） |
|---|---:|---:|
| 参数量 | 0.47M | 5.77M |
| 最终 val_loss | 1.6842 | **0.6113** |
| 折算到字符级口径 | 1.6842 | **≈1.00** |
| 生成样本 | 中英串味明显 | 中英皆可读，串味减少 |

**关键：loss 不能跨分词粒度比**。BPE 把「乾元亨利貞」整串合并成单 token，
预测单位从字母变成子词（压缩比 1.63 字符/token），所以 token-level loss 天然更低。
按 1.63 倍折算后 ≈1.00，仍优于字符级 1.68——**这次是真提升，不是幻觉**。
三个随机 seed 复核 val=0.611/0.599/0.598，稳定。

### 生成验收

- 英文（seed=7）：`DUKE VINCENTIO: / I gentlemen, my fair honour's death;` — 像样的莎翁格式
- 中文（seed=7）：`乾坤易之象始厚而下之意...` — 正经注疏话风
- 残留问题：seed=1 的英文 prompt 仍吐出整段《周易本义》，**中英串味未根治**

### 复现

```bash
python3 bpe_tokenizer.py data/input.txt 8000   # 训练分词器（或已存 bpe_tokenizer.json）
python3 train_bpe.py --steps 2000 --n-layer 6 --n-head 6 --n-embd 192 --block-size 128
```

### 结论

BPE + 扩容确实让 loss 下降、生成改善，但代价是**参数量涨 12 倍、训练慢 4 倍**，
且中英串味仍在。**未设为默认**——v0.1「潜」的字符级定位不变，BPE 版作 v0.2 预演存档。

---

## 白话中文注入实验（朱生豪《仲夏夜之梦》）

### 语料来源

老板在本机从维基文库逐幕「打印为 PDF」搬回朱生豪译《仲夏夜之梦》全五幕，
pdftotext 提取 + `clean_zhushaowen.py` 清洗，得 `data/input_baihua.txt`（**28153 中文字，繁体白话**）。
版权干净（朱生豪 1944 年逝世，1994 年公版）。来源详见 `data/corpus_raw/SOURCES.md`。

> 附注：维基文库朱生豪全集只有第一辑目录、实际仅仲夏夜之梦有正文，其余红链；
> IA 上的朱生豪译本均为 printdisabled（受限借阅），无可下载全文。故只有这一部可用。

### 关键发现：白话占比存在「临界点」

字符级主线架构不变，只把白话按 N 倍混入原语料，从头训对照（词表 2081→3126，因白话带来新字形）：

| 白话倍数 | 白话占全部中文 | 白话标志词占比 | 生成样本（prompt=我） |
|---|---:|---:|---|
| N=8（占 30%） | 30% | **0%** | 「我隂五之位而所讀者必有此象…」（仍是文言拼贴） |
| N=20（占 51%） | 51% | **100%** | 「我說你。那是我的耳麽…」（纯白话对话） |

**临界点效应**：白话必须占到中文语料**一半以上**才能压过文言注疏；30% 完全无效。
N=20 的 val_loss 3.98（N=8 是 5.66），白话占比过半后学习也更稳定。

### 副作用

- 英文 prompt（`\n`）也开始吐白话中文——英文侧被挤压
- `乾坤` prompt 仍混英文（`ast your shall word`）——中英串味未根治
- 只有一部剧 2.8 万字，重复 20 次 = 模型背熟但词汇多样性差（老板说的「聊胜于无」很准确）

### 结论

白话中文方向**验证有效**（过半即压过文言），但当前食材太少（仅一部剧）、
从头训 val 3.98 远逊主线长训 1.68。**未设为默认**——存档作「0.2 换语料」的证据。
治本需更多公版白话中文（如鲁迅小说），非重复同一部剧。

### 复现

```bash
python3 train_baihua.py --baihua-repeat 20 --steps 3000 --out baihua_r20.npz
```

---

## 白话易经对齐语料 + Prompt 脚手架 v2

### ① 白话易经对齐语料（机器译文）

把公版朱熹《周易本义》注疏翻成白话，是①路线里唯一不可替代的部分
（莎翁现代英语化边际收益低）。`data/input_baihua_yijing.txt` 从乾坤两卦样本
**扩展到 9 卦**（乾、坤、屯、需、讼、师、比、小畜、否），改用
**【经文】‖【白话】对齐格式**——成对喂入，比单喂白话更能学到「文言↔白话」对应。

**诚实标注**：原文公版；白话译文由本项目生成模型翻译，属**机器译文**，
不是公版古籍，仅作训练数据实验。文首已写明此点。

对齐示例（屯卦）：

> 【经文】屯，刚柔始交而难生。动乎险中，大亨贞。
> 【白话】屯卦，刚柔开始相交而艰难产生。在险境中行动，大为亨通而守正。朱熹注：用上下二体解释卦名……

尚未混入训练（字数仍少），作 0.2 换语料储备。

### ④ Prompt 脚手架 v2（三段式 + 自动评估）

从 v1 的 5 个静态模板**升级为完整工具**：

- **三段式生成**：「拆解 → 立原理 → 推导」三段各用结构化前缀引导，拼成报告
- **自动评估**：每段算白话/文言/英文串味三项得分（每千字符命中数）
- **对比模式**：6 套模板三维打分
- **稳定性模式**：多 seed 测波动

实测（`--start 乾`）：

| 模板 | 白话 | 文言 | 英文串味 |
|---|---:|---:|---:|
| 裸 prompt | 0.0 | 49.4 | 0.0 |
| 第一性原理式 | 22.5 | 292.1 | 0.0 |
| 白话问答式 | **23.0** | 229.9 | 0.0 |
| 定义解释式 | 0.0 | 204.8 | **24.1**（串味） |

三段式实测：拆解 102.8 / 立原理 238.8 / 推导 205.9（文言分），
白话全部 0——**模板改变了开头走向，但模型本质仍是文言注疏机器**。

**诚实结论**：白话 prompt 能把白话分从 0 提到 23，但改变不了模型本质——
它**没有真的在推理**，只是沿给定字往下续。这是使用层技巧（零成本、不改权重），
价值有限但可复现、可量化。报告样例见 `SCAFFOLD_REPORT.md`（gitignore，可重生成）。

### 复现

```bash
python3 prompt_scaffold.py                          # 三段式完整报告
python3 prompt_scaffold.py --mode compare --start 乾   # 6 套模板三维打分
python3 prompt_scaffold.py --mode seeds --seeds 5     # 多 seed 稳定性
python3 prompt_scaffold.py --start 乾坤 --out report.md
```

---

## 理雅各英译易经注入实验（②路线）

### 语料来源

老板从 sacred-texts.com 逐页存 `.mht`（88 页：64 卦 + 附录 + 章节），
打包 `英译易经.zip` 上传资料库。`extract_yijing_en.py` 提取正文，得
`data/input_en_yijing.txt`：**235992 字符 / 41824 英文词 / 3837 唯一词**。
版权干净（Legge 1899 年译本，公版）。来源详见 `data/corpus_raw/SOURCES.md`。

**基线**：主语料里 `hexagram`/`trigram`/`Khien`/`firm and correct` 全是 **0 次**——
英文侧确实完全不认识「卦」，这正是②要补的洞。

### 实验结果（N=3，易经占 29%，2000 步）

| 指标 | 结果 |
|---|---|
| val_loss | 1.8585（接近主线长训 1.68） |
| **中文字符占比（英文 prompt）** | **0%**（串味消失！） |
| 卦概念词命中（英文 prompt 生成） | 0（未学到） |

**验收细节**：用 `The hexagram`/`Khien`/`The first SIX` 专属 prompt 测，
模型能接住这些词（认识字形），但生成内容仍是莎翁腔（"mine it so so"），
**没学到易经语义**。

### 结论

②的真实收益只有一个：**中英串味消失**（英文 prompt 不再吐中文）——这是真改善。
但「让英文侧认识卦」的期待落空：0.47M 字符级模型能记住词的统计搭配，
学不会跨文本的语义。这与所有前期实验结论一致。

权重**未设为默认**，存档作对照。

### 复现

```bash
python3 train_yijing_en.py --repeat 3 --steps 2000 --out yijing_en_r3.npz
```

---

## 温度对比实验：采样参数救不了句法

**背景**：外部分诊指出生成的英文「词汇域对、版式对、能造合法新词（dramless/makeling），
但句法全崩」，怀疑是采样温度过高打散了句法。为验证，做同权重同 prompt 同 seed 的对照。

**条件**：v0.1 默认权重（val 3.58）、prompt=`\n`、seed=1、只变 temperature。

| 温度 | 唯一词 | 句法标记 | `the` 占比 | 表现 |
|---|---:|---:|---:|---|
| 0.3 | 23 | **17** | **32%** | `The X the Y the Z` 虚词循环 |
| 0.5 | 29 | 14 | 14% | 有 `hath`/`LUCENTIO`，稍好 |
| 0.7（默认） | 31 | 10 | 5% | 造词最丰富（`makeling`/`dramless`） |
| 1.0 | **33** | 7 | 0% | 语法最崩，但角色名还在 |

**结论**：低温确实提升「句法标记数」，但不是「语法变好」——
temp=0.3 的 32% 都是 `the`，是**退化成虚词循环**（反复选最高概率的虚词），
看着像句法其实是保守到只会说 `the`。高温则语法崩坏。
**没有任何温度能吐出通顺句法，模型里没有可被打捞的句法**可供采样参数唤醒。

**对采样策略的启示**：
- 生成多样性优先 → 0.7（默认，造词丰富，`the` 占比低）
- 「看模型句法上限」→ 0.3 有参考价值，但需警惕虚词循环假象
- top-k/top-p 对字符级关闭的结论保留（字符级分布平缓，截断会削掉构词信号）

**发育顺序佐证**：v0.1（3.58）已能造 `dramless`/`makeling` 这类合法构词（形态学扎根），
长训（1.68）才出现 `I have...`/`but deceived son` 句法骨架——
**「形态学先于句法」是小模型的标准发育顺序**，训练管线无问题。

### 决定性证据：扩容版跨过「能成句」的坎

用同一测试（prompt=`\n`、seed=7、temp=0.3）对比 v0.1 与 BPE 扩容版：

| 指标 | v0.1（3.58, 0.47M） | BPE 版（折算 1.00, 5.77M） |
|---|---:|---:|
| 完整句式标志（`I will`/`Here is`/`that's`/`Therefore` 等） | **0** | **6** |
| `the` 占比（虚词循环指标） | **32%** | **0%** |

v0.1 temp=0.3：`And the married the trie the wars the better / The daughter the shall the comes...`（虚词循环）
BPE 版 temp=0.3：

```
GLOUCESTER:
KING RICHARD III:
I will not be their death?
GLOUCESTER:
Here is a father, and then, that's their hearts,
And then to them, tha
```

`I will not be their death?`（完整否定句 + 问号）、`Here is a father, and then, that's...`
（`Here is` + `that's` + 连词）、角色名切换干净——**这些是 v0.1 完全没有的真句法**。
甚至 `Therefore we will do...`（temp=0.7）带因果推论味。

**单 seed 结论（已修正）**：上面那段（seed=7）确实有真句法，但外部分诊提醒
「6 个句式若只出自 1 个样本就不稳」。用 `eval_syntax.py` 做 **8 seed 三指标评测**后修正：

| 模型 | 完整句式数（8 seed 均值） | the 占比 | 判定 |
|---|---:|---:|---|
| v0.1（3.58） | **0.00** | **24.2%** | ❌ 虚词乱塞 |
| BPE 版（折算 1.00） | **2.88** | **0.0%** | ⚠️ 句法已出现但未稳定（阈值 3） |

**修正后的诚实结论**：单 seed 的 6 个句式是「最好情况」，8 seed 均值只有 2.88——
扩容版**跨过了「能成句」的门槛，但句法还不稳定**（正好对应「已经出现，不是已经长足」）。
关键是 `the` 占比 0% 排除了虚词循环假象，所以这 2.88 是真句法。
与 v0.1 的 0 句式 + 24% 虚词循环相比，**质变成立，但成熟度不足**。
支持 0.2 走扩容路线，且需继续训练到句法曲线平稳。

**评测方法固化**：以后每次评测固定报三指标——完整句式数 + the 占比 + 样本量（多 seed），
避免单样本假象；`the` >25% 判为虚词循环、句式数不可信。脚本 `eval_syntax.py`。

### 复现

```bash
# 温度对比（v0.1）
for t in 0.3 0.5 0.7 1.0; do
  python3 sample.py --start $'\n' --n 180 --seed 1 --temperature $t
done
# BPE 版决定性测试
python3 -c "import ..."  # 见 AUDIT.md 或直接用 train_bpe.py 产物 + bpe_tokenizer.json
```


---

## 0.6107 陡降异常核查（外部分诊要求）

外部怀疑 BPE 版 val_loss 0.6107 低得异常（可能是 tokenizer/bin 不一致或泄漏）。核查结果：

| 检查项 | 结果 | 判定 |
|---|---|---|
| tokenizer 往返无损 | 50/50 片段一致 | ✅ 无编码问题 |
| token id 范围 | max 7978 < 词表 8000 | ✅ 无越界 |
| 换 3 seed 重算 val（同语料） | 0.5796 / 0.6052 / 0.6042 | ✅ 与日志 0.6107 吻合 |
| val 20-token 窗口出现在 train | 7/850（0.8%） | ⚠️ BPE 常见子词重复，非泄漏 |

**结论：0.6107 是真实值，无数据泄漏、无 tokenizer 不一致。**

**核查中发现的一处文档缺陷**：重算时若误把 `data/input_en_yijing.txt` 也拼进语料
（175 万 token 而非训练的 126 万 token），val 会变成 3.47~3.53，造成「loss 对不上」的假象。
**BPE 版训练语料只有 `data/input.txt`（1267461 token），不含英译易经**。
英译易经是另一路实验（`train_yijing_en.py`）用的，勿混。

### 复现核查

```bash
python3 -c "
import numpy as np
from bpe_tokenizer import BPETokenizer
from model import GPT
from train import collect_params, estimate_loss
tok = BPETokenizer.load('bpe_tokenizer.json')
text = open('data/input.txt', encoding='utf-8').read()   # 只有主语料！
data = np.array(tok.encode(text), dtype=np.int64)
n = int(0.9*len(data)); va = data[n:]
m = GPT(vocab_size=tok.vocab_size, n_embd=192, n_head=6, n_layer=6, block_size=128)
d = np.load('gibbous-bpe-0.2-2000.npz'); p = collect_params(m)
for k in p: p[k][...] = d[k]
np.random.seed(42)
print(estimate_loss(m, va, 128, 16, n_batches=8))  # ≈0.60
"
```
