"""BPE 版训练脚本 v2：支持从头训 / 断点续训 + LR 重调度 + 按步 checkpoint。

v2 变更（按外部分诊清单）：
- --load 断点续训：从已有权重恢复，warmup 重起
- --max-iters 控制 cosine 总长（默认 15000），与本轮步数解耦
- LR×0.7（默认 3.5e-4），更适合续训阶段
- checkpoint 每 1000 步按全局步数编号存档（不覆盖）

用法：
  # 从头训
  python3 train_bpe.py --steps 2000 --lr 5e-4 --max-iters 2000
  # 从 2000 步权重续训到 10000 步（全局），warmup 重起，LR 3.5e-4
  python3 train_bpe.py --load gibbous-bpe-0.2-2000.npz --start-step 2000 \
      --steps 8000 --max-iters 15000 --lr 3.5e-4 --ckpt-interval 1000
"""
import argparse
import os
import time

import numpy as np

from model import GPT
from bpe_tokenizer import BPETokenizer
from train import (get_batch, loss_fn, AdamW, collect_params, estimate_loss,
                   generate, get_lr)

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
    ap.add_argument("--steps", type=int, default=2000, help="本轮要跑的步数")
    ap.add_argument("--start-step", type=int, default=0, help="全局起始步数（续训时=已训步数）")
    ap.add_argument("--max-iters", type=int, default=15000, help="cosine 总长（控制 LR 曲线）")
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-embd", type=int, default=192)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3.5e-4, help="初始 LR（续训用 5e-4×0.7）")
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=100, help="warmup 重起")
    ap.add_argument("--eval-interval", type=int, default=500)
    ap.add_argument("--sample-interval", type=int, default=1000)
    ap.add_argument("--sample-tokens", type=int, default=60)
    ap.add_argument("--ckpt-interval", type=int, default=1000, help="checkpoint 间隔（全局步数）")
    ap.add_argument("--ckpt-dir", type=str, default=os.path.join(HERE, "checkpoints_bpe"))
    ap.add_argument("--tok-path", type=str, default=os.path.join(HERE, "bpe_tokenizer.json"))
    ap.add_argument("--load", type=str, default=None, help="续训起点权重")
    ap.add_argument("--out", type=str, default=os.path.join(HERE, "gibbous-bpe-0.2.npz"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-grad-check", action="store_true", default=True)
    args = ap.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)

    np.random.seed(args.seed)
    text = open(DATA_PATH, encoding="utf-8").read()

    # 分词器（训练语料只有 data/input.txt，不含英译易经——见 TRAINING.md 核查）
    tok_path = args.tok_path
    if os.path.exists(tok_path):
        tok = BPETokenizer.load(tok_path)
        print(f"[分词器] 已加载 {tok_path}，词表={tok.vocab_size}", flush=True)
    else:
        print(f"[分词器] 从头训练 BPE，目标词表={args.vocab_size} ...", flush=True)
        t0 = time.time()
        tok = BPETokenizer.train(text, vocab_size=args.vocab_size)
        tok.save(tok_path)
        print(f"[分词器] 完成，耗时 {time.time()-t0:.0f}s", flush=True)

    data = np.array(tok.encode(text), dtype=np.int64)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"[数据] token 数={len(data)} (应=1267461), train={len(train_data)}, val={len(val_data)}", flush=True)

    cfg = dict(vocab_size=tok.vocab_size, n_embd=args.n_embd, n_head=args.n_head,
               n_layer=args.n_layer, block_size=args.block_size)
    model = GPT(**cfg)
    if args.load:
        if not os.path.exists(args.load):
            raise FileNotFoundError(f"续训权重不存在：{args.load}")
        from train import load_params
        load_params(model, args.load)
        print(f"[续训] 从 {args.load} 恢复，全局起点 step={args.start_step}", flush=True)
    params = collect_params(model)
    n_params = sum(p.size for p in params.values())
    opt = AdamW(params, lr=args.lr, weight_decay=0.01)
    print(f"[模型] {args.n_layer}/{args.n_head}/{args.n_embd}, {n_params/1e6:.2f}M 参数", flush=True)
    print(f"[调度] 本轮 {args.steps} 步, max_iters={args.max_iters}, "
          f"warmup={args.warmup} (重起), LR {args.lr}→{args.min_lr}", flush=True)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        # LR 用本轮 step（0-based），warmup 重起、cosine 按 max_iters 铺开
        cur_lr = get_lr(step - 1, args.lr, args.min_lr, args.warmup, args.max_iters)
        global_step = args.start_step + step

        x, y = get_batch(train_data, cfg["block_size"], 16)
        logits = model.forward(x)
        loss, dlogits = loss_fn(logits, y)
        model.backward(dlogits)
        opt.step(model.grads, lr=cur_lr)

        if step % args.eval_interval == 0 or step == 1:
            val = estimate_loss(model, val_data, cfg["block_size"], 16)
            print(f"step {global_step:5d} (local {step:5d}) | train {loss:.4f} | "
                  f"val {val:.4f} | lr {cur_lr:.2e}", flush=True)

        if global_step % args.ckpt_interval == 0:
            ckpt = os.path.join(args.ckpt_dir, f"step_{global_step:05d}.npz")
            np.savez(ckpt, **collect_params(model))
            print(f"  [checkpoint] {ckpt}", flush=True)
            # 发育曲线：每个 checkpoint 自动跑三指标评测（锁死协议，与 eval_syntax.py 一致）
            from train_bpe_eval import quick_eval
            q = quick_eval(model, tok, val_data=val_data)
            with open(os.path.join(HERE, "syntax_curve.csv"), "a", encoding="utf-8") as cf:
                if os.path.getsize(os.path.join(HERE, "syntax_curve.csv")) == 0:
                    cf.write("step,clause_mean,the_ratio,seeds,tokens,val_loss\n")
                cf.write(f"{global_step},{q['clause']:.3f},{q['the']:.4f},"
                         f"{q['seeds']},{q['tokens']},{q['val']:.4f}\n")
            print(f"  [三指标] step {global_step}: 句式={q['clause']:.2f} "
                  f"the={q['the']:.1%} val={q['val']:.4f}", flush=True)

        if step % args.sample_interval == 0 or step == 1:
            en = sample_text(model, tok, "\n", args.sample_tokens)
            print(f"  [样本] step {global_step}: {en[:80]!r}", flush=True)

    np.savez(args.out, **collect_params(model))
    print(f"[完成] 耗时 {(time.time()-t0)/60:.1f} 分钟, 权重 {args.out}", flush=True)


if __name__ == "__main__":
    main()
