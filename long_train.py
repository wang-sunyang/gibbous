"""长训实验：从已有权重续训，按步存 checkpoint + val 日志 + 定期采样。

独立实验脚本，不修改主线 train.py / 默认权重。
产出：
  checkpoints/step_XXXXX.npz   每 N 步一份 checkpoint（按步编号，不覆盖）
  long_train_log.csv           train/val/lr 连续日志（实时落盘）
  long_train_samples.md        每 N 步的中英双语采样
  gibbous-0.1-qian-long.npz    最终权重

用法：
  python3 long_train.py --steps 10000                       # 从默认权重续训 10000 步
  python3 long_train.py --load checkpoints/step_05000.npz --steps 5000   # 从 checkpoint 续
"""
import argparse
import csv
import os
import time

import numpy as np

from model import GPT
from tokenizer import CharTokenizer
from train import (get_batch, loss_fn, AdamW, collect_params, load_params,
                   estimate_loss, generate, get_lr)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "input.txt")
if not os.path.exists(DATA_PATH):
    DATA_PATH = os.path.join(HERE, "input.txt")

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
    ap.add_argument("--load", type=str,
                    default=os.path.join(HERE, "gibbous-0.1-qian.npz"))
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-interval", type=int, default=500)
    ap.add_argument("--sample-interval", type=int, default=500)
    ap.add_argument("--sample-tokens", type=int, default=120)
    ap.add_argument("--ckpt-interval", type=int, default=500)
    ap.add_argument("--ckpt-dir", type=str, default=os.path.join(HERE, "checkpoints"))
    ap.add_argument("--log-csv", type=str,
                    default=os.path.join(HERE, "long_train_log.csv"))
    ap.add_argument("--samples-md", type=str,
                    default=os.path.join(HERE, "long_train_samples.md"))
    ap.add_argument("--out", type=str,
                    default=os.path.join(HERE, "gibbous-0.1-qian-long.npz"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)

    np.random.seed(args.seed)
    text = open(DATA_PATH, encoding="utf-8").read()
    tok = CharTokenizer(text)
    data = np.array(tok.encode(text), dtype=np.int64)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    cfg = dict(vocab_size=tok.vocab_size, n_embd=64, n_head=4,
               n_layer=4, block_size=64)
    model = GPT(**cfg)
    if not os.path.exists(args.load):
        raise FileNotFoundError(f"权重不存在：{args.load}")
    load_params(model, args.load)
    params = collect_params(model)
    n_params = sum(p.size for p in params.values())
    opt = AdamW(params, lr=args.lr, weight_decay=0.01)
    batch_size = 16

    # 日志：追加模式（支持从 checkpoint 续训时接着写）
    log_exists = os.path.exists(args.log_csv) and os.path.getsize(args.log_csv) > 0
    logf = open(args.log_csv, "a", newline="", encoding="utf-8")
    writer = csv.writer(logf)
    if not log_exists:
        writer.writerow(["step", "train_loss", "val_loss", "lr"])

    sample_exists = os.path.exists(args.samples_md) and os.path.getsize(args.samples_md) > 0
    samplef = open(args.samples_md, "a", encoding="utf-8")
    if not sample_exists:
        samplef.write("# 长训采样记录\n\n"
                      "> 每次采样用固定种子 12345，差异只来自权重变化。\n")

    print(f"[长训] 参数量={n_params/1e6:.2f}M  起点={args.load}  "
          f"步数={args.steps}  lr {args.lr}→{args.min_lr}", flush=True)

    best_val = float("inf")
    t0 = time.time()

    for step in range(1, args.steps + 1):
        cur_lr = get_lr(step - 1, args.lr, args.min_lr, args.warmup, args.steps)
        x, y = get_batch(train_data, cfg["block_size"], batch_size)
        logits = model.forward(x)
        loss, dlogits = loss_fn(logits, y)
        model.backward(dlogits)
        opt.step(model.grads, lr=cur_lr)

        if step % args.eval_interval == 0 or step == 1:
            val = estimate_loss(model, val_data, cfg["block_size"], batch_size)
            writer.writerow([step, f"{loss:.4f}", f"{val:.4f}", f"{cur_lr:.2e}"])
            logf.flush()
            marker = " ★新低" if val < best_val else ""
            if val < best_val:
                best_val = val
            print(f"step {step:5d} | train {loss:.4f} | val {val:.4f} | "
                  f"lr {cur_lr:.2e}{marker}", flush=True)

        if step % args.ckpt_interval == 0:
            ckpt = os.path.join(args.ckpt_dir, f"step_{step:05d}.npz")
            np.savez(ckpt, **collect_params(model))
            print(f"  [checkpoint] {ckpt}", flush=True)

        if step % args.sample_interval == 0 or step == 1:
            en = sample_text(model, tok, "\n", args.sample_tokens)
            zh = sample_text(model, tok, "乾", args.sample_tokens)
            samplef.write(f"\n## step {step}\n\n"
                          f"**英文**\n\n```\n{en}\n```\n\n"
                          f"**中文**\n\n```\n{zh}\n```\n")
            samplef.flush()
            print(f"  [采样] step {step} 已记录", flush=True)

    np.savez(args.out, **collect_params(model))
    dt = time.time() - t0
    print(f"[完成] 耗时 {dt/60:.1f} 分钟 | 最佳 val {best_val:.4f}", flush=True)
    print(f"[产物] {args.out}", flush=True)
    logf.close()
    samplef.close()


if __name__ == "__main__":
    main()
