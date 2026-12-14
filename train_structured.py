"""train_structured.py —— 0.1 结构化语料训练实验。

诊断（2026-12-12 实测基线）：
  英文侧其实「懂了」不少（词法合法 93.3%、有角色名行、有古英语），
  中文侧严重偏科：只会注疏体、爻辞标记 0 个/样本、有「坤坤坤坤」同字结巴、
  偶发拉丁字母污染。

根因全在数据层：
  1. 中英混拼无标记 → 模型学不到语言边界（串味）。
  2. 注疏 15,752 段散文 vs 爻辞约 2,000 处短句 → 经文被字数淹没，学不到爻辞结构。
  3. 中文物理复制 8 份 → 记忆化（输出是拼贴）。

本脚本用 build_corpus.py 产出的三段带标记语料，按桶加权采样训练：
  \\x01 英文（莎士比亚） / \\x02 中文经文+爻辞 / \\x03 中文注疏
从现有 0.1 权重热启动：词表扩展 3 个控制符，旧 2081 个字符 id 全部保持不变。

用法：
    python3 train_structured.py --steps 3000
    python3 train_structured.py --steps 3000 --w-jing 0.30   # 提高经文权重
"""
import argparse
import os

import numpy as np

from model import GPT, softmax
from train import AdamW, collect_params, estimate_loss, get_lr, loss_fn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

EN, JING, ZHU, SAN = "\x01", "\x02", "\x03", "\x04"
N_OLD_VOCAB = 2081


def build_tokenizer():
    """旧词表 2081 个字符 id 不变，3 个控制符追加在末尾（2081/2082/2083）。

    这样旧权重的前 2081 行可以直接复用，不需要从零重训。
    """
    old = open(os.path.join(DATA, "input.txt"), encoding="utf-8").read()
    chars = sorted(set(old))
    assert len(chars) == N_OLD_VOCAB, f"旧词表应为 {N_OLD_VOCAB}，实际 {len(chars)}"
    stoi = {c: i for i, c in enumerate(chars)}
    for i, m in enumerate([EN, JING, ZHU, SAN]):
        stoi[m] = N_OLD_VOCAB + i
    itos = {i: c for c, i in stoi.items()}
    return stoi, itos, len(stoi)


def encode(text, stoi):
    return np.array([stoi[c] for c in text if c in stoi], dtype=np.int64)


def load_compat(model, path, n_old=None):
    """加载权重：wte / lm_head 的词表维度按源权重自动对齐。
    旧版 2081 词表 → 新增的 3 个控制符保持随机初始化；
    自己的 2084 词表 → 整体覆盖，用于分片续训。"""
    d = np.load(path)
    n_old = n_old or d["wte"].shape[0]
    model.wte[:n_old] = d["wte"]
    old_bs = d["wpe"].shape[0]
    model.wpe[:old_bs] = d["wpe"]          # 上下文加长时，新增位置随机初始化
    model.ln_f.gamma[...] = d["ln_f_g"]
    if model.tie_weights:
        model.lm_head_b[:n_old] = d["lm_head_b"]
    else:
        model.lm_head.W[:, :n_old] = d["lm_head_w"]
        model.lm_head.b[:n_old] = d["lm_head_b"]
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


def get_batch_mixed(buckets, weights, block_size, batch_size):
    """按桶权重分配一个 batch 内各体裁的样本数，避免物理重复。"""
    names = list(buckets.keys())
    p = np.array([weights[n] for n in names], dtype=float)
    p /= p.sum()
    counts = np.random.multinomial(batch_size, p)
    xs, ys = [], []
    for name, cnt in zip(names, counts):
        if cnt == 0:
            continue
        data = buckets[name]
        ix = np.random.randint(0, len(data) - block_size, size=cnt)
        for i in ix:
            xs.append(data[i:i + block_size])
            ys.append(data[i + 1:i + block_size + 1])
    return np.stack(xs), np.stack(ys)


def generate(model, itos, start_ids, n_tokens, temperature=0.7, seed=None):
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
    return "".join(itos[int(i)] for i in idx[0].tolist()[len(start_ids):])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval-interval", type=int, default=300)
    ap.add_argument("--save-interval", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--load", default=os.path.join(HERE, "gibbous-0.1-qian.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "gibbous-0.1-structured.npz"))
    ap.add_argument("--w-en", type=float, default=0.55)
    ap.add_argument("--w-jing", type=float, default=0.20)
    ap.add_argument("--w-zhu", type=float, default=0.25)
    ap.add_argument("--w-san", type=float, default=0.0,
                    help="三易（连山/归藏）桶权重，0 表示不启用")
    ap.add_argument("--corpus-suffix", default="",
                    help="语料版本后缀，如 _v2 → corpus_zh_jing_v2.txt")
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--n-embd", type=int, default=64)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--tie-weights", action="store_true",
                    help="输入 embedding 与输出投影共享（GPT-2 做法，省 28%% 参数）")
    ap.add_argument("--early-stop", action="store_true",
                    help="按三桶加权 val 保存最优权重")
    args = ap.parse_args()

    stoi, itos, V = build_tokenizer()
    print(f"[词表] {V}（旧 {N_OLD_VOCAB} + 3 控制符）")

    texts = {
        "en": open(os.path.join(DATA, "corpus_en.txt"), encoding="utf-8").read(),
        "jing": open(os.path.join(DATA, f"corpus_zh_jing{args.corpus_suffix}.txt"), encoding="utf-8").read(),
        "zhu": open(os.path.join(DATA, f"corpus_zh_zhu{args.corpus_suffix}.txt"), encoding="utf-8").read(),
    }
    if args.w_san > 0:
        texts["san"] = open(os.path.join(DATA, f"corpus_zh_san{args.corpus_suffix}.txt"),
                            encoding="utf-8").read()
    ids = {k: encode(v, stoi) for k, v in texts.items()}
    for k, v in ids.items():
        print(f"  {k}: {len(v)} token")

    train_b, val_b = {}, {}
    # val 取语料中随机一段连续区间，而非末尾。末尾切分会把新增语料全划进 val，
    # 导致跨版本 val 不可比（新增部分模型没见过，loss 虚高）。
    rng = np.random.default_rng(42)
    for k, v in ids.items():
        n = int(0.1 * len(v))
        start = int(rng.integers(0, len(v) - n))
        train_b[k] = np.concatenate([v[:start], v[start + n:]])
        val_b[k] = v[start:start + n]

    weights = {"en": args.w_en, "jing": args.w_jing, "zhu": args.w_zhu}
    if args.w_san > 0:
        weights["san"] = args.w_san
    print(f"[采样权重] " + " ".join(f"{k}={v}" for k, v in weights.items()))

    cfg = dict(vocab_size=V, n_embd=args.n_embd, n_head=args.n_head, n_layer=args.n_layer,
               block_size=args.block_size, tie_weights=args.tie_weights)
    model = GPT(**cfg)
    if args.load:
        load_compat(model, args.load)
        print(f"[热启动] {os.path.basename(args.load)}")

    params = collect_params(model)
    print(f"[模型] 参数量={sum(p.size for p in params.values()) / 1e6:.2f}M")

    opt = AdamW(params, lr=args.lr, weight_decay=0.01)
    batch_size = 16
    best_val, best_params = 1e9, None

    print(f"[训练] 开始（共 {args.steps} 步）...")
    for step in range(1, args.steps + 1):
        cur_lr = get_lr(step - 1, args.lr, args.min_lr, args.warmup, args.steps)
        x, y = get_batch_mixed(train_b, weights, args.block_size, batch_size)
        logits = model.forward(x)
        loss, dlogits = loss_fn(logits, y)
        model.backward(dlogits)
        opt.step(model.grads, lr=cur_lr)

        if step % args.eval_interval == 0 or step == 1:
            vl_en = estimate_loss(model, val_b["en"], args.block_size, batch_size, n_batches=2)
            vl_jing = estimate_loss(model, val_b["jing"], args.block_size, batch_size, n_batches=2)
            vl_zhu = estimate_loss(model, val_b["zhu"], args.block_size, batch_size, n_batches=2)
            vl_san = None
            if "san" in weights:
                vl_san = estimate_loss(model, val_b["san"], args.block_size, batch_size, n_batches=2)
            wsum = sum(weights.values())
            vl_mix = (vl_en * weights["en"] + vl_jing * weights["jing"]
                      + vl_zhu * weights["zhu"]) / wsum
            if vl_san is not None:
                vl_mix += vl_san * weights["san"] / wsum
            tag = ""
            if args.early_stop and vl_mix < best_val:
                best_val = vl_mix
                best_params = {k: v.copy() for k, v in collect_params(model).items()}
                tag = "  ★best"
            san_s = f" | val_san {vl_san:.4f}" if vl_san is not None else ""
            print(f"step {step:5d} | train {loss:.4f} | val_en {vl_en:.4f} | "
                  f"val_jing {vl_jing:.4f} | val_zhu {vl_zhu:.4f}{san_s} | "
                  f"val_mix {vl_mix:.4f} | lr {cur_lr:.2e}{tag}")

        if step % args.save_interval == 0:
            np.savez(args.out, **collect_params(model))
            print(f"  [存档] {os.path.basename(args.out)}")

    if args.early_stop and best_params is not None:
        np.savez(args.out, **best_params)
        for k, v in collect_params(model).items():
            if k in best_params:
                v[...] = best_params[k]
        print(f"\n[早停] 保存最优权重 val_mix={best_val:.4f} → {os.path.basename(args.out)}")
    else:
        np.savez(args.out, **collect_params(model))
        print(f"\n[完成] {os.path.basename(args.out)}")

    print("\n[生成] 三种体裁各采样 300 字符：")
    marks = [("英文", EN), ("经文", JING), ("注疏", ZHU)]
    if args.w_san > 0:
        marks.append(("三易", SAN))
    for name, mark in marks:
        out = generate(model, itos, [stoi[mark]], 300, 0.7, seed=42)
        print(f"\n--- {name} ---")
        print(out)


if __name__ == "__main__":
    main()
