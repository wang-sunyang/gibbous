"""eval_understanding.py —— 几望「弄懂度」评测。

不测 loss，测模型到底「懂不懂」它学过的东西。五个维度：

1. 语言纯度     中英不串味：英文输出里的汉字污染率、中文输出里的拉丁字母污染率
2. 词法合法性   出来的东西是不是语料里真有的：英文词在语料词表内、汉字在注疏字表内
3. 结构合规     莎翁的「角色名:」行、易经的「卦名/爻辞」标记，生成得像不像那个体裁
4. 重复率       3-gram 自重复 + 跨 seed 重复（跨 seed 重复是「记忆化」的直接证据）
5. 同字结巴     连续 3 个以上同字（如「坤坤坤坤」），字符级模型的典型病症

用法：
    python3 eval_understanding.py                              # 旧版权重（prompt \\n / 乾）
    python3 eval_understanding.py --prompt-mode structured --load gibbous-0.1-structured.npz
"""
import argparse
import os
import re

import numpy as np

from model import GPT, softmax
from tokenizer import CharTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "input.txt")
DEFAULT_WEIGHT = os.path.join(HERE, "gibbous-0.1-qian.npz")

ZH_RE = re.compile(r"[\u4e00-\u9fff]")
EN_LETTER_RE = re.compile(r"[A-Za-z]")
SPEAKER_RE = re.compile(r"^[\x01-\x03]?\s*([A-Z][A-Za-z ]{1,30}):", re.M)
# 爻辞标记（要求带冒号，比裸「初九」更严格）
YAO_FULL_RE = re.compile(r"(?:初|上|用)[九六][：:]|[九六][二三四五][：:]")
HEX_RE = re.compile(
    r"^(乾|坤|屯|蒙|需|訟|師|比|小畜|履|泰|否|同人|大有|謙|豫|隨|蠱|臨|觀|噬嗑|賁|剝|復|無妄|大畜|頤|大過|坎|離|咸|恆|遯|大壯|晉|明夷|家人|睽|蹇|解|損|益|夬|姤|萃|升|困|井|革|鼎|震|艮|漸|歸妹|豐|旅|巽|兌|渙|節|中孚|小過|既濟|未濟)",
    re.M,
)
# 注疏术语：两家并集。朱熹《本义》偏「其象/其占/占者」，王弼孔颖达《正义》偏「釋卦辭/卦體/卦德」。
# 指标改为「命中的不同术语种类数」，避免「正義曰」这类高频词把均值拉爆。
ZHU_TERMS = [
    # 朱熹
    "其象", "其占", "占者", "卦變", "以隂居", "以陽居",
    # 王弼 / 孔颖达
    "釋卦辭", "釋卦名", "卦體", "卦德", "卦象", "正義曰", "象曰", "彖曰",
    # 共有
    "中正", "剛中", "无咎", "隂陽", "故曰", "是以",
]


def build_corpus_stats(text):
    en_part = "".join(c for c in text if ord(c) < 128)
    zh_part = "".join(ZH_RE.findall(text))
    en_words = set(w.lower() for w in re.findall(r"[A-Za-z]{2,}", en_part))
    zh_chars = set(zh_part)
    return en_words, zh_chars


def generate(model, tok, start_ids, n_tokens, temperature=0.7, seed=None):
    if seed is not None:
        np.random.seed(seed)
    idx = np.array([start_ids], dtype=np.int64)
    for _ in range(n_tokens):
        cond = idx[:, -model.block_size:]
        logits = model.forward(cond)[:, -1, :] / max(temperature, 1e-6)
        probs = softmax(logits[0])
        probs = probs / probs.sum()
        nxt = np.random.choice(model.vocab_size, p=probs)
        idx = np.concatenate([idx, np.array([[nxt]])], axis=1)
    return tok.decode(idx[0].tolist()[len(start_ids):])


def clean_marks(s):
    return s.replace("\x01", "").replace("\x02", "").replace("\x03", "")


def ngram_repeat_rate(text, n=3):
    if len(text) < n + 1:
        return 0.0
    grams = [text[i:i + n] for i in range(len(text) - n + 1)]
    total = len(grams)
    uniq = len(set(grams))
    return 1.0 - uniq / total if total else 0.0


def cross_seed_repeat(samples, n=8):
    if len(samples) < 2:
        return 0.0
    gramsets = [set(s[i:i + n] for i in range(len(s) - n + 1)) for s in samples]
    union = set().union(*gramsets)
    inter = set.intersection(*gramsets)
    return len(inter) / len(union) if union else 0.0


def max_same_char_run(text):
    """最长连续同字长度（跳过空白）。"""
    best, cur, prev = 1, 1, ""
    for c in text:
        if c.isspace():
            prev = ""
            cur = 1
            continue
        if c == prev:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
        prev = c
    return best


def score_english(text, en_words):
    letters = len(EN_LETTER_RE.findall(text))
    zh_pollution = len(ZH_RE.findall(text))
    total = letters + zh_pollution
    words = re.findall(r"[A-Za-z]+", text)
    legal = sum(1 for w in words if w.lower() in en_words)
    return {
        "purity": letters / total if total else 0.0,
        "zh_pollution": zh_pollution,
        "lexical": legal / len(words) if words else 0.0,
        "n_words": len(words),
        "speakers": len(SPEAKER_RE.findall(text)),
        "same_run": max_same_char_run(text),
    }


def score_chinese(text, zh_chars):
    letters = len(EN_LETTER_RE.findall(text))
    zh = len(ZH_RE.findall(text))
    total = letters + zh
    legal = sum(1 for c in ZH_RE.findall(text) if c in zh_chars)
    return {
        "purity": zh / total if total else 0.0,
        "en_pollution": letters,
        "lexical": legal / zh if zh else 0.0,
        "n_zh": zh,
        "yao": len(YAO_FULL_RE.findall(text)),
        "hex": len(HEX_RE.findall(text)),
        "zhu_terms": sum(1 for t in ZHU_TERMS if t in text),  # 命中术语种类数
        "same_run": max_same_char_run(text),
    }


def load_weight(model, path):
    d = np.load(path)
    model.wte[...] = d["wte"]
    old_bs = d["wpe"].shape[0]
    model.wpe[:old_bs] = d["wpe"]
    model.ln_f.gamma[...] = d["ln_f_g"]
    if model.tie_weights:
        model.lm_head_b[...] = d["lm_head_b"]
    else:
        model.lm_head.W[...] = d["lm_head_w"]
        model.lm_head.b[...] = d["lm_head_b"]
    for i, blk in enumerate(model.blocks):
        blk.ln1.gamma[...] = d[f"blocks_{i}_ln1_g"]
        blk.attn.Wqkv[...] = d[f"blocks_{i}_attn_wqkv"]
        blk.attn.bqkv[...] = d[f"blocks_{i}_attn_bqkv"]
        blk.attn.Wo[...] = d[f"blocks_{i}_attn_wo"]
        blk.attn.bo[...] = d[f"blocks_{i}_attn_bo"]
        blk.ln2.gamma[...] = d[f"blocks_{i}_ln2_g"]
        blk.mlp.W1[...] = d[f"blocks_{i}_fc1_w"]
        blk.mlp.W2[...] = d[f"blocks_{i}_fc2_w"]
        blk.mlp.W3[...] = d[f"blocks_{i}_fc3_w"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", default=DEFAULT_WEIGHT)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--prompt-mode", choices=["legacy", "structured"], default="legacy")
    ap.add_argument("--prompt-style", choices=["mark", "head"], default="head",
                    help="structured 模式下的 prompt 构造：mark=纯控制符，head=控制符+真实开头")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    text = open(DATA_PATH, encoding="utf-8").read()
    en_words, zh_chars = build_corpus_stats(text)

    d = np.load(args.load)
    block_size = d["wpe"].shape[0]
    vocab_size = d["wte"].shape[0]

    if args.prompt_mode == "structured":
        from train_structured import build_tokenizer
        stoi, itos, _ = build_tokenizer()
        tok = CharTokenizer.__new__(CharTokenizer)
        tok.vocab_size = vocab_size
        tok.encode = lambda s: [stoi[c] for c in s]
        tok.decode = lambda ids: "".join(itos[i] for i in ids)
        # 两种 prompt：纯标记（考标记本身） vs 标记+真实开头（考实际使用）
        if args.prompt_style == "mark":
            prompts = [("英文", [stoi["\x01"]]), ("经文", [stoi["\x02"]]), ("注疏", [stoi["\x03"]])]
        else:
            heads = {
                "\x01": "First Citizen:\nBefore we proceed any further, hear me speak.\n\n",
                "\x02": "乾元亨，利貞。初九：",
                "\x03": "〈",
            }
            prompts = [
                ("英文", [stoi["\x01"]] + [stoi[c] for c in heads["\x01"]]),
                ("经文", [stoi["\x02"]] + [stoi[c] for c in heads["\x02"]]),
                ("注疏", [stoi["\x03"]] + [stoi[c] for c in heads["\x03"]]),
            ]
    else:
        tok = CharTokenizer(text)
        prompts = [("英文", tok.encode("\n")), ("中文", tok.encode("乾"))]

    print(f"[语料] 英文词表 {len(en_words)} | 注疏汉字集 {len(zh_chars)} | 词表 {vocab_size} | ctx {block_size}")

    tie = "lm_head_w" not in d.files
    model = GPT(vocab_size=vocab_size, n_embd=64, n_head=4, n_layer=4,
                block_size=block_size, tie_weights=tie)
    load_weight(model, args.load)
    print(f"[加载] {os.path.basename(args.load)}")

    results = {}
    for label, start in prompts:
        samples, stats = [], []
        for s in range(args.seeds):
            out = generate(model, tok, start, args.n, args.temperature, seed=7000 + s)
            samples.append(out)
            stats.append(score_english(out, en_words) if label == "英文" else score_chinese(out, zh_chars))
        results[label] = (samples, stats)

    def avg(stats, key):
        return sum(x[key] for x in stats) / len(stats)

    print("\n" + "=" * 66)
    print(f"弄懂度评测（{args.seeds} seed × {args.n} 字符，temperature={args.temperature}）")
    print("=" * 66)

    if "英文" in results:
        samples, stats = results["英文"]
        print("\n【英文侧】莎士比亚")
        print(f"  语言纯度      {avg(stats,'purity'):6.1%}  汉字污染 {avg(stats,'zh_pollution'):.1f} 个")
        print(f"  词法合法性    {avg(stats,'lexical'):6.1%}  {avg(stats,'n_words'):.0f} 词/样本")
        print(f"  角色名行      {avg(stats,'speakers'):6.1f} 行/样本")
        print(f"  最长同字连击  {avg(stats,'same_run'):6.1f}")
        print(f"  3-gram 自重复 {np.mean([ngram_repeat_rate(x) for x in samples]):6.1%}")
        print(f"  跨 seed 重复  {cross_seed_repeat(samples):6.1%}   ← 记忆化，越低越好")

    for label in ("中文", "经文", "注疏"):
        if label not in results:
            continue
        samples, stats = results[label]
        print(f"\n【中文侧】{label}")
        print(f"  语言纯度      {avg(stats,'purity'):6.1%}  拉丁污染 {avg(stats,'en_pollution'):.1f} 个")
        print(f"  字符合法性    {avg(stats,'lexical'):6.1%}  {avg(stats,'n_zh'):.0f} 汉字/样本")
        print(f"  爻辞标记      {avg(stats,'yao'):6.1f} 个/样本  ← 结构指标")
        print(f"  卦名开头      {avg(stats,'hex'):6.1f} 个/样本")
        print(f"  注疏术语种类  {avg(stats,'zhu_terms'):6.1f} 种/样本（共 {len(ZHU_TERMS)} 种）")
        print(f"  最长同字连击  {avg(stats,'same_run'):6.1f}  ← 结巴指标，越低越好")
        print(f"  3-gram 自重复 {np.mean([ngram_repeat_rate(x) for x in samples]):6.1%}")
        print(f"  跨 seed 重复  {cross_seed_repeat(samples):6.1%}")

    print("\n" + "-" * 66)
    print("【样本预览】seed=0")
    for label in results:
        print(f"\n--- {label} ---")
        print(clean_marks(results[label][0][0])[:280])

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for label, (samples, _) in results.items():
                for i, s in enumerate(samples):
                    f.write(f"### {label} · seed {i}\n{s}\n\n")
        print(f"\n[样本已存] {args.out}")


if __name__ == "__main__":
    main()
