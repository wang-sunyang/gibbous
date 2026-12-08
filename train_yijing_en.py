"""理雅各英译易经注入实验：验证能否让英文侧认识「卦」概念 + 缓解中英串味。

基于字符级主线架构，只变语料：
  原语料 = 英文莎翁 111 万 + 文言朱注 7.5 万（过采样8倍）
  新语料 = 原语料 + 英译易经 23.6 万 × N

对照：N=0（基线）/ N=3（易经占 29%）
用法：
  python3 train_yijing_en.py --repeat 3 --steps 2000 --out yijing_en_r3.npz
"""
import argparse
import os
import re
import time

import numpy as np

from model import GPT
from tokenizer import CharTokenizer
from train import (get_batch, loss_fn, AdamW, collect_params,
                   estimate_loss, generate, get_lr)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "input.txt")
YIJING_PATH = os.path.join(HERE, "data", "input_en_yijing.txt")
SAMPLE_SEED = 12345

# 卦概念词：验收「英文侧认识卦」的核心指标
HEXAGRAM_WORDS = ["hexagram", "trigram", "khien", "khw", "firm and correct",
                  "good fortune", "no error", "superior man", "the creative"]


def concept_hits(text):
    low = text.lower()
    return sum(low.count(w) for w in HEXAGRAM_WORDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3, help="英译易经重复次数")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-interval", type=int, default=400)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--out", type=str, default=os.path.join(HERE, "yijing_en_exp.npz"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    np.random.seed(args.seed)
    base = open(DATA_PATH, encoding="utf-8").read()
    yijing = open(YIJING_PATH, encoding="utf-8").read()
    text = base + ("\n" + yijing) * args.repeat

    tok = CharTokenizer(text)
    data = np.array(tok.encode(text), dtype=np.int64)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"[数据] 原语料 {len(base)} + 易经 {len(yijing)}×{args.repeat} = {len(text)} "
          f"字符, 词表={tok.vocab_size}", flush=True)
    print(f"[基线] 原语料卦概念词命中={concept_hits(base)}", flush=True)

    cfg = dict(vocab_size=tok.vocab_size, n_embd=64, n_head=4, n_layer=4, block_size=64)
    model = GPT(**cfg)
    params = collect_params(model)
    opt = AdamW(params, lr=args.lr, weight_decay=0.01)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        cur_lr = get_lr(step - 1, args.lr, args.min_lr, 100, args.steps)
        x, y = get_batch(train_data, cfg["block_size"], 16)
        logits = model.forward(x)
        loss, dlogits = loss_fn(logits, y)
        model.backward(dlogits)
        opt.step(model.grads, lr=cur_lr)

        if step % args.eval_interval == 0 or step == 1:
            val = estimate_loss(model, val_data, cfg["block_size"], 16)
            print(f"step {step:5d} | train {loss:.4f} | val {val:.4f} | lr {cur_lr:.2e}", flush=True)

    np.savez(args.out, **collect_params(model))
    print(f"[完成] {(time.time()-t0)/60:.1f} 分钟, 权重 {args.out}", flush=True)

    # 验收：英文 prompt 生成里的卦概念词
    np.random.seed(SAMPLE_SEED)
    ids = generate(model, tok, tok.encode("\n"), 400, 0.7)
    out = tok.decode(ids)
    print(f"\n=== 生成验收（prompt=\\n）===", flush=True)
    print(out[:600], flush=True)
    print(f"\n[卦概念词命中] {concept_hits(out)}（基线主语料为 2）", flush=True)

    # 中英串味：生成里中文字符占比
    zh = sum(1 for c in out if "\u4e00" <= c <= "\u9fff")
    print(f"[中文字符占比] {zh}/{len(out)} = {zh/len(out):.1%}（越低说明英文侧越纯）", flush=True)


if __name__ == "__main__":
    main()
