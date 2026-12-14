"""eval_memorization.py —— 测「照本宣科」还是「真在生成」。

三个指标：
1. 8-gram 命中率：生成文本的 8-gram 有多少在训练语料里出现过（越低越是「生成」）
2. 最长照抄长度：生成文本里最长的一段「逐字来自训练集」有多长
   —— 8~16 是正常的字词复用，>=40 就是整句搬运
3. 8-gram 去重率：生成文本内部有多少不同的 8-gram（越低越是复读机）

用法：
    python3 eval_memorization.py --load gibbous-0.1-structured.npz
    python3 eval_memorization.py --load gibbous-0.2-bpe-v3.npz --bpe bpe6144 --corpus-suffix _v8
"""
import argparse
import os

import numpy as np

from model import GPT, softmax

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def infer_cfg(path, n_head=4):
    """从权重文件自动推断模型结构，避免评测脚本写死 n_embd/n_layer。"""
    d = np.load(path)
    n_layer = 0
    for k in d.files:
        if k.startswith("blocks_"):
            n_layer = max(n_layer, int(k.split("_")[1]) + 1)
    return dict(vocab_size=d["wte"].shape[0], n_embd=d["wte"].shape[1],
                n_head=n_head, n_layer=max(n_layer, 1),
                block_size=d["wpe"].shape[0],
                tie_weights="lm_head_w" not in d.files)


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


def generate(model, decode, start_ids, n_tokens, temperature=0.7, seed=None):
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
    return decode(idx[0].tolist()[len(start_ids):])


def gram_hit_rate(text, corpus, n=8):
    if len(text) < n:
        return 0.0
    grams = [text[i:i + n] for i in range(len(text) - n + 1)]
    hit = sum(1 for g in grams if g in corpus)
    return hit / len(grams)


def max_copied_len(text, corpus, lengths=(8, 12, 16, 24, 32, 48, 64, 96, 128)):
    best = 0
    for L in lengths:
        if L > len(text):
            break
        found = any(text[i:i + L] in corpus for i in range(len(text) - L + 1))
        if found:
            best = L
        else:
            break
    return best


def internal_dedup(text, n=8):
    if len(text) < n + 1:
        return 0.0
    grams = [text[i:i + n] for i in range(len(text) - n + 1)]
    return len(set(grams)) / len(grams)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", default=os.path.join(HERE, "gibbous-0.1-structured.npz"))
    ap.add_argument("--bpe", default=None)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--corpus-suffix", default="")
    ap.add_argument("--n-head", type=int, default=4)
    args = ap.parse_args()

    if args.bpe:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=os.path.join(DATA, "bpe", f"{args.bpe}.model"))
        V = sp.get_piece_size()
        enc = lambda s: sp.encode(s)
        decode = lambda ids: sp.decode(ids)
    else:
        from train_structured import build_tokenizer
        stoi, itos, V = build_tokenizer()
        enc = lambda s: [stoi[c] for c in s if c in stoi]
        decode = lambda ids: "".join(itos[i] for i in ids)

    model = GPT(**infer_cfg(args.load, n_head=args.n_head))
    load_weight(model, args.load)
    print(f"[加载] {os.path.basename(args.load)}  vocab={V} bpe={args.bpe or '字符级'}")

    sfx = args.corpus_suffix
    corpora = {
        "英文": open(os.path.join(DATA, "corpus_en.txt"), encoding="utf-8").read(),
        "经文": open(os.path.join(DATA, f"corpus_zh_jing{sfx}.txt"), encoding="utf-8").read(),
        "注疏": open(os.path.join(DATA, f"corpus_zh_zhu{sfx}.txt"), encoding="utf-8").read(),
    }
    heads = {
        "英文": "\x01" + "First Citizen:\nBefore we proceed any further, hear me speak.\n\n",
        "经文": "\x02" + "乾元亨，利貞。初九：",
        "注疏": "\x03" + "〈",
    }

    print("\n" + "=" * 70)
    print(f"「照本宣科」检测（{args.seeds} seed × {args.n} token，temp={args.temperature}）")
    print("=" * 70)

    def clean(t):
        return t.replace("\x01", "").replace("\x02", "").replace("\x03", "").replace("\x04", "")

    rows = {}
    for label, head in heads.items():
        start = enc(head)
        samples = [clean(generate(model, decode, start, args.n, args.temperature, seed=9000 + s))
                   for s in range(args.seeds)]
        corpus = clean(corpora[label])

        hit = np.mean([gram_hit_rate(s, corpus) for s in samples])
        copied = np.mean([max_copied_len(s, corpus) for s in samples])
        dedup = np.mean([internal_dedup(s) for s in samples])
        max_hit = max(gram_hit_rate(s, corpus) for s in samples)
        rows[label] = (hit, max_hit, copied, dedup)

        print(f"\n【{label}】")
        print(f"  8-gram 命中率    {hit:6.1%}")
        print(f"  最高样本命中率   {max_hit:6.1%}")
        print(f"  最长照抄片段     {copied:6.0f} 字符  （8~16 正常，>=40 是整句搬运）")
        print(f"  8-gram 内部去重  {dedup:6.1%}")
        print(f"  样例：{samples[0][:110]}")

    print("\n" + "-" * 70)
    print("【判读标准】")
    print("  8-gram 命中率 <40% 且 最长照抄 <32 → 真在生成，不是背")
    print("  8-gram 命中率 >70% 或 最长照抄 >=48 → 大量整段搬运")


if __name__ == "__main__":
    main()
