"""Prompt 流程约束脚手架 v2：第一性原理三段式 + 自动评估。

【诚实声明】这不是「让模型学会推理」——0.47M 字符级模型没有语义理解能力。
本工具把生成过程组织成「拆解 → 立原理 → 推导」三段，每段用结构化前缀
引导模型续写，再用词表统计评估每段像白话/文言/英文串味。
它只是给模型一个说话骨架往里填词，效果有限，属使用层技巧，不改权重。

用法：
    python3 prompt_scaffold.py                          # 三段式完整演示（默认 prompt=乾）
    python3 prompt_scaffold.py --start 乾坤 --mode compare   # 对比所有模板
    python3 prompt_scaffold.py --mode chain --seeds 5  # 多 seed 测稳定性
    python3 prompt_scaffold.py --start 初九 --n 120 --out result.md
"""
import argparse
import os

import numpy as np

from model import GPT
from tokenizer import CharTokenizer
from train import collect_params, generate

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "input.txt")

# 三段式模板：每段一个「说话骨架」前缀（都是语料里见过的字词）
CHAIN = {
    "拆解": {
        "prefix": "試分析之。夫",
        "desc": "把问题拆成基本要素（引导：分析、夫）",
    },
    "立原理": {
        "prefix": "其本故也。蓋",
        "desc": "立不可再分的基本原理（引导：本、故、蓋）",
    },
    "推导": {
        "prefix": "由此觀之。是故",
        "desc": "从原理推出结论（引导：由此、是故）",
    },
}

# 对比模板（含裸 prompt 对照）
COMPARE = {
    "plain": ("裸 prompt（对照组）", ""),
    "first_principles": ("第一性原理式", "本其故而推之。夫"),
    "define_explain": ("定义-解释式", "所謂"),
    "baihua_qa": ("白话问答式", "我說，這是因為"),
    "yijing_style": ("易经注疏式", "乾元亨利貞。〈"),
    "chain_full": ("三段式拼接", "試分析之。夫"),
}

# 评估词表
BAIHUA = ["的", "了", "我", "你", "們", "這", "因為", "所以", "什麼", "怎麼", "樣", "吧", "啊", "我們", "一個", "可以", "就是"]
WENYAN = ["无咎", "利貞", "占者", "象曰", "彖曰", "〈", "〉", "六二", "九五", "隂陽", "之", "也", "其", "而"]
EN_WORDS = ["the", "and", "of", "to", "is", "in", "that", "with", "his", "for"]


def load_model(tok, weight):
    model = GPT(vocab_size=tok.vocab_size, n_embd=64, n_head=4, n_layer=4, block_size=64)
    d = np.load(weight)
    p = collect_params(model)
    for k in p:
        p[k][...] = d[k]
    return model


def evaluate(text):
    """返回 (白话分, 文言分, 英文分) —— 每千字符命中数，越高越像该风格。"""
    n = max(len(text), 1)
    bai = sum(text.count(w) for w in BAIHUA) / n * 1000
    wen = sum(text.count(w) for w in WENYAN) / n * 1000
    en = sum(text.lower().count(w) for w in EN_WORDS) / n * 1000
    return bai, wen, en


def gen(model, tok, prompt, n, seed):
    np.random.seed(seed)
    ids = generate(model, tok, tok.encode(prompt), n, temperature=0.7)
    return tok.decode(ids)


def safe_prefix(prefix, tok):
    """过滤词表外字符（简繁差异等），避免 KeyError。"""
    return "".join(c for c in prefix if c in tok.stoi)


def mode_chain(args, tok, model):
    """三段式：拆解 → 立原理 → 推导，每段独立生成 + 评估。"""
    lines = ["# 第一性原理三段式生成报告", ""]
    lines.append(f"> prompt = `{args.start}`，每段 {args.n} token，seed={args.seed}")
    lines.append("> 诚实声明：这是格式引导，不是真推理——模型只是沿给定字往下续。")
    lines.append("")

    all_texts = []
    for stage, cfg in CHAIN.items():
        prefix = safe_prefix(cfg["prefix"], tok)
        prompt = prefix + args.start
        text = gen(model, tok, prompt, args.n, args.seed + len(all_texts))
        all_texts.append(text)
        bai, wen, en = evaluate(text)
        lines.append(f"## {stage}：{cfg['desc']}")
        lines.append(f"- prompt: `{prompt}`")
        lines.append(f"- 评估：白话 {bai:.1f} / 文言 {wen:.1f} / 英文 {en:.1f}（每千字符）")
        lines.append("")
        lines.append("```")
        lines.append(text)
        lines.append("```")
        lines.append("")

    # 拼接全文评估
    full = "\n".join(all_texts)
    bai, wen, en = evaluate(full)
    lines.append("## 三段合并评估")
    lines.append(f"- 白话 {bai:.1f} / 文言 {wen:.1f} / 英文串味 {en:.1f}")
    lines.append(f"- 中英串味：{'⚠️ 有' if en > 5 else '✅ 无明显英文'}")

    out = "\n".join(lines)
    print(out, flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(out + "\n")
        print(f"\n[已保存] {args.out}", flush=True)


def mode_compare(args, tok, model):
    """对比所有模板：白话/文言/英文三维打分。"""
    print(f"{'模板':<20} {'白话':>8} {'文言':>8} {'英文':>8}  首 60 字", flush=True)
    print("-" * 90, flush=True)
    for name, (desc, prefix) in COMPARE.items():
        p = safe_prefix(prefix, tok) + args.start
        text = gen(model, tok, p, args.n, args.seed)
        bai, wen, en = evaluate(text)
        print(f"{name:<20} {bai:>8.1f} {wen:>8.1f} {en:>8.1f}  {text[:60]!r}", flush=True)


def mode_seeds(args, tok, model):
    """多 seed 测三段式稳定性：同样的 prompt，不同随机种子差异多大。"""
    print(f"三段式稳定性（{args.seeds} 个 seed，prompt={args.start!r}）", flush=True)
    print(f"{'seed':>6} {'白话':>8} {'文言':>8} {'英文':>8}", flush=True)
    print("-" * 40, flush=True)
    for s in range(args.seeds):
        texts = []
        for i, cfg in enumerate(CHAIN.values()):
            texts.append(gen(model, tok, safe_prefix(cfg["prefix"], tok) + args.start,
                             args.n, s * 10 + i))
        bai, wen, en = evaluate("\n".join(texts))
        print(f"{s:>6} {bai:>8.1f} {wen:>8.1f} {en:>8.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["chain", "compare", "seeds"], default="chain")
    ap.add_argument("--start", type=str, default="乾", help="核心 prompt")
    ap.add_argument("--n", type=int, default=120, help="每段生成 token 数")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seeds", type=int, default=5, help="多 seed 模式下的种子数")
    ap.add_argument("--load", type=str, default=os.path.join(HERE, "gibbous-0.1-qian.npz"))
    ap.add_argument("--out", type=str, default=None, help="保存报告到 md 文件")
    args = ap.parse_args()

    text = open(DATA_PATH, encoding="utf-8").read()
    tok = CharTokenizer(text)
    model = load_model(tok, args.load)
    print(f"[加载] {args.load}, 词表 {tok.vocab_size}", flush=True)

    if args.mode == "chain":
        mode_chain(args, tok, model)
    elif args.mode == "compare":
        mode_compare(args, tok, model)
    else:
        mode_seeds(args, tok, model)


if __name__ == "__main__":
    main()
