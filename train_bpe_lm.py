"""train_bpe_lm.py —— BPE 版语言模型训练（最小验证）。

目标只有一个：BPE 之后，初经八卦的卦辞能不能从 0/40 变成 >0/40。

与字符级 train_structured.py 的区别：
  1. tokenizer 换成 sentencepiece，词表 6144
  2. 每个 token 平均覆盖 1.3 个汉字 / 2.5 个英文字符
  3. 从零训练（词表完全不同，无法热启动）
"""
import argparse
import os
import time

import numpy as np
import sentencepiece as spm

from model import GPT, softmax
from train_structured import AdamW, collect_params, estimate_loss, get_lr, loss_fn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
BPE_DIR = os.path.join(DATA, "bpe")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpe", default="bpe6144")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--eval-interval", type=int, default=150)
    ap.add_argument("--save-interval", type=int, default=500)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--w-en", type=float, default=0.45)
    ap.add_argument("--w-jing", type=float, default=0.15)
    ap.add_argument("--w-zhu", type=float, default=0.25)
    ap.add_argument("--w-san", type=float, default=0.15)
    ap.add_argument("--load", default=None, help="热启动权重")
    ap.add_argument("--out", default=os.path.join(HERE, "gibbous-0.2-bpe-proto.npz"))
    ap.add_argument("--tie", action="store_true", default=True)
    ap.add_argument("--n-embd", type=int, default=64)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-layer", type=int, default=4)
    args = ap.parse_args()

    model_file = os.path.join(BPE_DIR, f"{args.bpe}.model")
    sp = spm.SentencePieceProcessor(model_file=model_file)
    V = sp.get_piece_size()
    print(f"[BPE] {args.bpe} 词表 {V}")

    files = {"en": "corpus_en.txt", "jing": "corpus_zh_jing_v8.txt",
             "zhu": "corpus_zh_zhu_v8.txt", "san": "corpus_zh_san_v8.txt"}
    ids = {}
    for k, f in files.items():
        t = open(os.path.join(DATA, f), encoding="utf-8").read()
        t0 = time.time()
        ids[k] = np.array(sp.encode(t), dtype=np.int64)
        print(f"  {k:4s} {len(t):>8,} 字符 → {len(ids[k]):>8,} token "
              f"({len(t)/len(ids[k]):.2f}x, {time.time()-t0:.1f}s)")

    rng = np.random.default_rng(42)
    train_b, val_b = {}, {}
    for k, v in ids.items():
        n = int(0.1 * len(v))
        start = int(rng.integers(0, len(v) - n))
        train_b[k] = np.concatenate([v[:start], v[start + n:]])
        val_b[k] = v[start:start + n]

    weights = {"en": args.w_en, "jing": args.w_jing, "zhu": args.w_zhu, "san": args.w_san}
    print(f"[权重] " + " ".join(f"{k}={v}" for k, v in weights.items()))

    cfg = dict(vocab_size=V, n_embd=args.n_embd, n_head=args.n_head,
               n_layer=args.n_layer, block_size=args.block_size, tie_weights=args.tie)
    model = GPT(**cfg)
    if args.load:
        from train_structured import load_compat
        load_compat(model, args.load)
        print(f"[热启] {args.load}")
    params = collect_params(model)
    print(f"[模型] 参数量={sum(p.size for p in params.values())/1e6:.3f}M")

    opt = AdamW(params, lr=args.lr, weight_decay=0.01)
    best_val, best_params = 1e9, None
    print(f"[训练] {args.steps} 步")
    t_start = time.time()

    for step in range(1, args.steps + 1):
        cur_lr = get_lr(step - 1, args.lr, args.min_lr, 0, args.steps)
        p = np.array([weights[n] for n in weights], dtype=float)
        p /= p.sum()
        names = list(weights.keys())
        counts = np.random.multinomial(args.batch_size, p)
        xs, ys = [], []
        for name, cnt in zip(names, counts):
            if cnt == 0:
                continue
            d = train_b[name]
            ix = np.random.randint(0, len(d) - args.block_size, size=cnt)
            for i in ix:
                xs.append(d[i:i + args.block_size])
                ys.append(d[i + 1:i + args.block_size + 1])
        x, y = np.stack(xs), np.stack(ys)

        logits = model.forward(x)
        loss, dlogits = loss_fn(logits, y)
        model.backward(dlogits)
        opt.step(model.grads, lr=cur_lr)

        if step % args.eval_interval == 0 or step == 1:
            vls = {k: estimate_loss(model, val_b[k], args.block_size, args.batch_size, n_batches=2)
                   for k in weights}
            wsum = sum(weights.values())
            vmix = sum(vls[k] * weights[k] for k in weights) / wsum
            tag = ""
            if vmix < best_val:
                best_val = vmix
                best_params = {k: v.copy() for k, v in collect_params(model).items()}
                tag = "  ★best"
            s = " | ".join(f"val_{k} {v:.3f}" for k, v in vls.items())
            print(f"step {step:5d} | train {loss:.4f} | {s} | mix {vmix:.4f} "
                  f"| {time.time()-t_start:.0f}s{tag}")

        if step % args.save_interval == 0:
            # 存 best 而非当前参数：被超时杀掉时也不丢最优权重
            np.savez(args.out, **(best_params or collect_params(model)))

    if best_params:
        np.savez(args.out, **best_params)
    print(f"\n[完成] {args.out}  best_val_mix={best_val:.4f}")

    # 生成样例
    for name, ctrl in [("英文", "\x01"), ("经文", "\x02"), ("注疏", "\x03"), ("三易", "\x04")]:
        start = sp.encode(ctrl)
        idx = np.array([start], dtype=np.int64)
        for _ in range(160):
            cond = idx[:, -model.block_size:]
            lg = model.forward(cond)[:, -1, :] / 0.7
            pr = softmax(lg[0])
            pr = pr / pr.sum()
            nxt = np.random.choice(model.vocab_size, p=pr)
            idx = np.concatenate([idx, np.array([[nxt]])], axis=1)
        print(f"--- {name} ---")
        print(sp.decode(idx[0].tolist())[:200])
        print()


if __name__ == "__main__":
    main()
