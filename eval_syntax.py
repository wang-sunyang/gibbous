"""句法发育评测：固化三指标（完整句式数 + the 占比 + 样本量）。

按外部分诊建议：每次评测固定报三项，多 seed 采样，避免「6 个句式只出自 1 个样本」的假象。
两指标互锁：完整句式数高 + the 占比低 = 真句法；句式高 + the 占比>25% = 虚词循环假象。

用法：
    python3 eval_syntax.py                              # 评测 BPE 版（默认）
    python3 eval_syntax.py --load gibbous-0.1-qian.npz --tok char  # 评测 v0.1
    python3 eval_syntax.py --steps-checkpoints          # 评测多个 checkpoint（画发育曲线用）
"""
import argparse
import os
import re

import numpy as np

from model import GPT
from tokenizer import CharTokenizer
from bpe_tokenizer import BPETokenizer
from train import collect_params, generate

HERE = os.path.dirname(os.path.abspath(__file__))

# ===== 锁死的评测配置（外部分诊要求，保证跨 checkpoint 可比）=====
# 任何改动都会让不同步数/不同模型的三指标失去可比性，改前请三思。
LOCKED_SEEDS = tuple(range(8))   # 固定 8 个 seed：0,1,2,...,7
LOCKED_TEMP = 0.3                # 低温：看真实句法上限的窗口
LOCKED_N_TOKENS = 100            # 每次采样长度
LOCKED_PROMPT = "\n"             # 固定英文 prompt
# ================================================================

# 完整句式标志：主谓宾结构、Here is/that's、因果连接词等（真句法，非虚词堆砌）
CLAUSE_MARKS = [
    " i will ", " i have ", " here is ", " that's ", " therefore ",
    " and then ", " not be ", " i am ", " he is ", " she is ",
    " we will ", " they are ", " it is ", " there is ", " what is ",
]
# 虚词循环标志
LOOP_WORDS = ["the", "a", "and", "of", "to"]


def evaluate(text):
    """返回 (完整句式数, the占比, 词数, 唯一词数)。"""
    low = " " + text.lower() + " "
    clauses = sum(low.count(w) for w in CLAUSE_MARKS)
    words = re.findall(r"[A-Za-z']+", text)
    n = len(words)
    the_ratio = words.count("the") / max(n, 1)
    uniq = len(set(w.lower() for w in words))
    return clauses, the_ratio, n, uniq


def load_model(tok_type, weight):
    if tok_type == "bpe":
        tok = BPETokenizer.load(os.path.join(HERE, "bpe_tokenizer.json"))
        model = GPT(vocab_size=tok.vocab_size, n_embd=192, n_head=6, n_layer=6, block_size=128)
    else:
        text = open(os.path.join(HERE, "data", "input.txt"), encoding="utf-8").read()
        tok = CharTokenizer(text)
        model = GPT(vocab_size=tok.vocab_size, n_embd=64, n_head=4, n_layer=4, block_size=64)
    d = np.load(weight)
    p = collect_params(model)
    for k in p:
        p[k][...] = d[k]
    return tok, model


def run_eval(tok, model, seeds, n_tokens, temperature, label):
    rows = []
    for s in seeds:
        np.random.seed(s)
        ids = generate(model, tok, tok.encode("\n"), n_tokens, temperature)
        text = tok.decode(ids)
        rows.append(evaluate(text))
    clauses = [r[0] for r in rows]
    the_ratios = [r[1] for r in rows]
    avg_clause = np.mean(clauses)
    avg_the = np.mean(the_ratios)
    total_words = sum(r[2] for r in rows)
    # 判定
    if avg_the > 0.25:
        verdict = "⚠️ 虚词循环（句式数不可信）"
    elif avg_clause >= 3:
        verdict = "✅ 真句法出现"
    else:
        verdict = "❌ 句法未成立"
    print(f"{label:<28} 句式={avg_clause:5.2f}  the={avg_the:5.1%}  "
          f"样本={len(seeds)}  词数={total_words:4d}  {verdict}", flush=True)
    return avg_clause, avg_the, len(seeds), total_words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", type=str, default=os.path.join(HERE, "gibbous-bpe-0.2-2000.npz"))
    ap.add_argument("--tok", choices=["bpe", "char"], default="bpe")
    ap.add_argument("--seeds", type=int, default=None, help="采样 seed 数（默认锁死 8）")
    ap.add_argument("--n", type=int, default=None, help="每次生成 token 数（默认锁死 100）")
    ap.add_argument("--temperature", type=float, default=None, help="评测温度（默认锁死 0.3）")
    args = ap.parse_args()

    # 用锁死配置；命令行覆盖时给出警告（破坏可比性）
    seeds_n = args.seeds if args.seeds is not None else len(LOCKED_SEEDS)
    n_tokens = args.n if args.n is not None else LOCKED_N_TOKENS
    temp = args.temperature if args.temperature is not None else LOCKED_TEMP
    if (seeds_n, n_tokens, temp) != (len(LOCKED_SEEDS), LOCKED_N_TOKENS, LOCKED_TEMP):
        print("[警告] 覆盖了锁死配置，结果不可与其他 checkpoint 横向比较！", flush=True)

    print(f"[句法发育评测] 锁死配置: temp={temp}, 每次 {n_tokens} token, "
          f"{seeds_n} seed, prompt={LOCKED_PROMPT!r}", flush=True)
    print(f"{'模型':<28} {'句式':>6} {'the':>7} {'样本':>5} {'词数':>5}  判定", flush=True)
    print("-" * 80, flush=True)

    tok, model = load_model(args.tok, args.load)
    run_eval(tok, model, tuple(range(seeds_n)), n_tokens, temp,
             os.path.basename(args.load))


if __name__ == "__main__":
    main()
