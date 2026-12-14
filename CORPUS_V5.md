# 几望 0.1 中文语料扩容记录（v3 → v5）

日期：2026-12-13
目标：把中文从 7.7 万字符扩到能支撑"弄懂"的量级，同时不增加参数。

---

## 一、最终语料构成

| 注本 | 作者/年代 | 字符数 | 学派 | 来源 |
|---|---|---|---|---|
| 原本周易本义 | 朱熹·宋 | 7.7 万 | 宋学 | 原仓库 input.txt |
| 周易正义 | 王弼注 + 韩康伯注 + 孔颖达疏·唐 | 26.5 万 | 魏晋玄学 + 唐疏 | 汉典 gj.zdic.net/jingbu/29/ |
| 伊川易传 | 程颐·宋 | 15.9 万 | 宋学义理 | 识典 CADAL02119577 |
| 周易集解 | 李鼎祚·唐 | 16.2 万 | 汉唐象数（辑 35 家古注） | 汉典 gj.zdic.net/jingbu/3/ |
| 东坡易传 | 苏轼·宋 | 6.9 万 | 蜀学 / 禅学 | 识典 SK0014 |

**合计 73.9 万字符，是原始 7.7 万的 9.6 倍。**

拆分：经文 9.3 万 / 注疏 64.6 万。

五家覆盖了易学史上主要流派：汉唐象数（李鼎祚辑虞翻、荀爽）、魏晋玄学（王弼）、
唐代官方疏（孔颖达）、宋代义理（程颐、朱熹）、蜀学禅解（苏轼）。风格跨度足够大。

---

## 二、两个踩过的坑

### 坑 1：繁简混杂

不同底本繁简不一：汉典的《周易正义》是繁体，识典的《伊川易传》是简体，原仓库朱熹本是繁体。

后果：「无/無」「说/説」「贞/貞」「亨」等各占两套 token，2084 的词表被无效占用，
且同一个字在不同语境下用不同 id，稀释上下文连贯性。

处理：opencc `t2s` 全量繁转简。字符集从 3400+ 收敛到 3126。

### 坑 2：opencc 把「乾」转成「干」

这是致命的。`t2s` 词典里「乾」有两个读音：qián（卦名）和 gān（干燥）。
opencc 无上下文，统一转成「干」。

结果：语料里「乾卦」全变成「干卦」，「乾元亨利贞」变成「干元亨利贞」。

统计（v4 错误版 vs v5 修复版）：

| | 乾 | 干 | 乾卦 | 干卦 |
|---|---|---|---|---|
| v4（错误） | 294 | 1922 | 19 | 0 |
| v5（修复） | 1904 | 312 | 19 | 0 |

修复方法：转简前把「乾」「於」替换成 Unicode 私用区占位符 `\ue000` / `\ue001`，
转完再换回来。

```python
PROTECT = {"乾": "\ue000", "於": "\ue001"}

def clean(s):
    for k, v in PROTECT.items():
        s = s.replace(k, v)
    s = CC.convert(s)
    for k, v in PROTECT.items():
        s = s.replace(v, k)
    ...
```

---

## 三、训练配置

| 项 | v2 | v5 |
|---|---|---|
| 中文语料 | 34.7 万 | 73.9 万 |
| 初始化 | gibbous-0.1-structured.npz | gibbous-0.1-v2.npz |
| 采样权重 | en .60 / jing .16 / zhu .24 | en .55 / jing .15 / zhu .30 |
| ctx | 128 | 128 |
| 步数 | 1200（早停 900） | 600 + 600（早停 600） |
| lr | 5e-4 → 5e-5 | 4e-4 → 2e-4 → 2e-5 |
| 参数 | 0.474724M | 0.474724M |

产物：`gibbous-0.1-v5.npz`

---

## 四、结果

### val loss

| | v2 | v5 | 变化 |
|---|---|---|---|
| val_en | 1.47 | 1.48 | — |
| val_jing | 4.07 | **2.87** | **-1.20** |
| val_zhu | 4.15 | **3.70** | **-0.45** |
| val_mix | 2.58 | **2.36** | **-0.22** |

### 生成质量（8 seed × 400 字符）

| 指标 | 基线 | v2 | v5 |
|---|---|---|---|
| 英文词法合法性 | 91.3% | 89.0% | 89.4% |
| 英文角色名行 | 2.4 | 2.5 | 2.5 |
| 英文句子含谓语 | — | 61.9% | 60.2% |
| 经文语言纯度 | 73.9% | 99.8% | 98.5% |
| 经文爻辞标记 | 1.6 | 20.1 | 20.2 |
| **爻辞带占断比例** | — | 66.6% | **77.1%** |
| 经文最长照抄 | — | 13 | **8** |
| 注疏语言纯度 | — | 100% | 99.7% |
| 注疏术语种类 | — | 4.2 | 4.0 |
| **注疏连接词密度** | — | 4.6 | **6.1** |
| 注疏 8-gram 命中 | — | 0.1% | 0.3% |
| 注疏最长照抄 | — | 2 | 7 |

### 记忆化检测

| 体裁 | 8-gram 命中率 | 最长照抄 | 内部去重 |
|---|---|---|---|
| 英文 | 71.1% | 14 字符 | 99.5% |
| 经文 | 3.9% | 8 字符 | 99.3% |
| 注疏 | 0.3% | 7 字符 | 99.9% |

没有任何体裁出现 ≥40 字符的整段搬运。

---

## 五、结论：数据已经够了

语料从 7.7 万扩到 73.9 万，9.6 倍。收益只有两项是实质的：

1. **爻辞带占断 66.6% → 77.1%**（+10.5pt）——「爻辞必带吉凶判断」这条硬规则学得更牢
2. **注疏连接词密度 4.6 → 6.1**（+1.5）——「解释」的语感更强

其余指标基本持平，有些微降（在噪声范围内）。

val_jing 降了 1.2、val_zhu 降了 0.45，但生成质量没同步提升——
说明这部分 val 收益来自"更熟悉字词搭配"，不是"学会了新结构"。

**数据/参数比现在是 1.56 字符/参数（73.9 万 / 47.4 万），已经不算欠拟合。**
继续扩语料的边际收益接近零。

### 仍然做不到的

- 爻位乱序：`九三 → 六四 → 六四 → 九四`，同卦内爻位重复
- 卦名卦象不匹配：33 卦（遯，乾上艮下）会编成「離下兌上」
- 长生成体裁漂移：经文写 300 字符后滑进注疏体
- 英文伪词：`delexing`、`spay`、`discent`

这些是**语义层**能力，0.47M 字符级模型的天花板。

---

## 六、复现

```bash
# 抓取
python3 tools/fetch_zdic.py                      # 周易正义 98 章
python3 tools/fetch_zdic_book.py --dir 3 --name jijie \
    --ids 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24   # 周易集解 17 卷
python3 tools/fetch_shidian.py --book CADAL02119577 --name yichuan \
    --chapters 1l5ilwj4pesdu 1l5ilwr6xiwxe 1l5ilx21ny3am 1l5ilxbdy99ui  # 伊川易传
python3 tools/fetch_shidian.py --book SK0014 --name dongpo \
    --chapters 1jurlc3v8o4di 1lxf24swo2oei 1lxf248nz2tc9 1lxf24vtz5xje \
    1lxf24z02ummh 1lxf252d8uxah 1jurlcyctj8rq 1jurlczidejoy \
    1jurld0coo6qu 1jurld183wjyy 1jurld27me4ga                          # 东坡易传

# 构建语料
python3 build_corpus_v2.py     # 朱熹 + 正义
python3 build_corpus_v3.py     # + 伊川易传 + 集解
python3 build_corpus_v5.py     # + 东坡 + 繁简统一（保护「乾」）

# 训练
python3 train_structured.py --steps 600 --corpus-suffix _v5 --block-size 128 \
    --load gibbous-0.1-v2.npz --out gibbous-0.1-v5.npz \
    --lr 4e-4 --min-lr 2e-4 --w-en 0.55 --w-jing 0.15 --w-zhu 0.30 --early-stop
python3 train_structured.py --steps 600 --corpus-suffix _v5 --block-size 128 \
    --load gibbous-0.1-v5.npz --out gibbous-0.1-v5.npz \
    --lr 2e-4 --min-lr 2e-5 --w-en 0.55 --w-jing 0.15 --w-zhu 0.30 --early-stop

# 评测
python3 eval_understanding.py --load gibbous-0.1-v5.npz --seeds 8 --n 400 \
    --prompt-mode structured --prompt-style head
python3 eval_memorization.py --load gibbous-0.1-v5.npz --corpus-suffix _v5 --seeds 8 --n 400
python3 eval_semantics.py --load gibbous-0.1-v5.npz --seeds 8 --n 400
```

依赖：`pip install opencc-python-reimplemented`
