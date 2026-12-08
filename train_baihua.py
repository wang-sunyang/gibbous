"""白话中文语料注入实验：验证朱生豪白话莎翁能否治「文言拼贴」。

基于字符级主线（与 0.1 同架构），只变语料：
  原语料 = 英文莎翁 111 万 + 文言朱注 7.5 万（过采样8倍）
  新语料 = 原语料 + 白话莎翁（仲夏夜之梦 2.8 万字，过采样 N 倍）

对照三组：N=0（基线）/ N=8 / N=20
用法：
  python3 train_baihua.py --baihua-repeat 8 --steps 2000 --out baihua_r8.npz
"""
import argparse
import os
import time

import numpy as np

from model import GPT
from tokenizer import CharTokenizer
from train import (get_batch, loss_fn, AdamW, collect_params,
                   estimate_loss, generate, get_lr)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "input.txt")
BAIHUA_PATH = os.path.join(HERE, "data", "corpus_raw", "zhushaowen_midsummer.txt")
SAMPLE_SEED = 12345


def sample_text(model, tok, start, n_tokens):
    rng = np.random.get_state()
    np.random.seed(SAMPLE_SEED)
    ids = generate(model, tok, tok.encode(start), n_tokens, temperature=0.7)
    out = tok.decode(ids)
    np.random.set_state(rng)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baihua-repeat", type=int, default=8, help="白话语料重复次数")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-interval", type=int, default=400)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--out", type=str, default=os.path.join(HERE, "baihua_exp.npz"))
    ap.add_argument("--load", type=str, default=os.path.join(HERE, "gibbous-0.1-qian.npz"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    np.random.seed(args.seed)
    base = open(DATA_PATH, encoding="utf-8").read()
    baihua = open(BAIHUA_PATH, encoding="utf-8").read()
    # 分隔符：用换行（语料里已有），避免引入新字符
    text = base + ("\n" + baihua) * args.baihua_repeat

    tok = CharTokenizer(text)
    data = np.array(tok.encode(text), dtype=np.int64)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"[数据] 原语料 {len(base)} + 白话 {len(baihua)}×{args.baihua_repeat} "
          f"= {len(text)} 字符, 词表={tok.vocab_size}", flush=True)

    cfg = dict(vocab_size=tok.vocab_size, n_embd=64, n_head=4, n_layer=4, block_size=64)
    model = GPT(**cfg)
    if args.load and os.path.exists(args.load):
        # 词表可能变化（白话带来新字符），只在词表一致时加载
        old = np.load(args.load)
        if old["wte"].shape[0] == tok.vocab_size:
            from train import load_params
            load_params(model, args.load)
            print(f"[加载] {args.load}（词表一致）", flush=True)
        else:
            print(f"[跳过加载] 词表变化 {old['wte'].shape[0]} → {tok.vocab_size}", flush=True)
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

    # 生成验收
    for prompt in ["\n", "我", "乾坤"]:
        np.random.seed(7)
        out = sample_text(model, tok, prompt, 150)
        print(f"\n--- prompt={prompt!r} ---\n{out}", flush=True)


if __name__ == "__main__":
    main()
