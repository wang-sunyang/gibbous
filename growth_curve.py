"""成长曲线实验：从头训练，每 N 步采样，记录「牙牙学语」过程。

这是独立实验脚本，不修改主线 train.py / 权重。
固定随机种子，保证任何人在任何机器上都能复现同一条曲线。

用法：
    python3 growth_curve.py                      # 跑 3000 步，每 500 步采样
    python3 growth_curve.py --steps 500 --sample-interval 100   # 快速冒烟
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
if not os.path.exists(DATA_PATH):
    DATA_PATH = os.path.join(HERE, "input.txt")

# 采样固定种子：让每一步的样本用同一组随机数，差异只来自模型权重变化
SAMPLE_SEED = 12345


def sample_text(model, tok, start, n_tokens=80):
    rng = np.random.get_state()          # 保护训练随机流
    np.random.seed(SAMPLE_SEED)
    ids = generate(model, tok, tok.encode(start), n_tokens, temperature=0.7)
    out = tok.decode(ids)
    np.random.set_state(rng)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval-interval", type=int, default=300)
    ap.add_argument("--sample-interval", type=int, default=500)
    ap.add_argument("--sample-tokens", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=os.path.join(HERE, "GROWTH.md"))
    args = ap.parse_args()

    np.random.seed(args.seed)
    text = open(DATA_PATH, encoding="utf-8").read()
    tok = CharTokenizer(text)
    data = np.array(tok.encode(text), dtype=np.int64)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    cfg = dict(vocab_size=tok.vocab_size, n_embd=64, n_head=4,
               n_layer=4, block_size=64)
    model = GPT(**cfg)
    params = collect_params(model)
    n_params = sum(p.size for p in params.values())
    opt = AdamW(params, lr=1e-3, weight_decay=0.01)
    batch_size = 16

    print(f"[成长曲线] 参数量={n_params/1e6:.2f}M  seed={args.seed}  "
          f"每 {args.sample_interval} 步采样", flush=True)

    rows = []       # (step, train_loss, val_loss)
    samples = []    # (step, en, zh)
    t0 = time.time()

    for step in range(1, args.steps + 1):
        cur_lr = get_lr(step - 1, 1e-3, 1e-4, 100, args.steps)

        x, y = get_batch(train_data, cfg["block_size"], batch_size)
        logits = model.forward(x)
        loss, dlogits = loss_fn(logits, y)
        model.backward(dlogits)
        opt.step(model.grads, lr=cur_lr)

        if step % args.eval_interval == 0 or step == 1:
            val = estimate_loss(model, val_data, cfg["block_size"], batch_size)
            rows.append((step, float(loss), float(val)))
            print(f"step {step:5d} | train {loss:.4f} | val {val:.4f} | "
                  f"lr {cur_lr:.2e}", flush=True)

        if step % args.sample_interval == 0 or step == 1:
            en = sample_text(model, tok, "\n", args.sample_tokens)
            zh = sample_text(model, tok, "乾", args.sample_tokens)
            samples.append((step, en, zh))
            print(f"  [采样] step {step} 已记录", flush=True)

    dt = time.time() - t0
    print(f"[完成] 耗时 {dt:.0f}s", flush=True)

    # ---- 写 Markdown ----
    out = []
    out.append("# 牙牙学语成长记\n")
    out.append("> 从头训练，固定随机种子（seed=42），每 "
               f"{args.sample_interval} 步采样一次。\n")
    out.append("> 两端样本均用同一采样种子（12345），差异只来自权重变化——"
               "所以下面每一行都是模型「同一道题」在不同成长阶段的实际作答。\n")
    out.append("> 复现：`python3 growth_curve.py`\n")
    out.append("\n## loss 曲线\n")
    out.append("| step | train_loss | val_loss |\n|---:|---:|---:|")
    for step, tr, va in rows:
        out.append(f"| {step} | {tr:.4f} | {va:.4f} |")
    out.append(f"\n`val_loss`: {rows[0][2]:.2f} → **{rows[-1][2]:.2f}**\n")

    out.append("\n## 生成样本演进\n")
    for step, en, zh in samples:
        out.append(f"\n### step {step}\n")
        out.append("**英文（prompt = `\\n`）**\n")
        out.append("```\n" + en + "\n```\n")
        out.append("**中文（prompt = `乾`）**\n")
        out.append("```\n" + zh + "\n```\n")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print(f"[文档] 已写入 {args.out}", flush=True)


if __name__ == "__main__":
    main()
