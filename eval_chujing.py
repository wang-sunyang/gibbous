"""eval_chujing.py —— 归藏初经八卦条件生成测试。

两种模式：
  键值查询：给「初乾：」要求接出「其争言」——需要模型内部有查找表
  列举补全：给「初乾其争言，初坤荣荦之华，初狠」要求接出「徼徼鸣狐」——只需序列模式

BPE 版必须注意 prompt 的 tokenization：
  sp.encode("\\x04初乾：")      → ['▁', '\\x04', '初', '乾', ':']      裸「初」
  sp.encode("\\x04\\n初乾：")    → ['▁', '\\x04', '▁初', '乾', ':']    「▁初」
训练语料里段首是「\\n初乾：」，即「▁初」。用裸「初」做 prompt 是分布外输入，
模型会按逗号后的列举语境续写。所以键值模式必须补一个换行。
"""
import argparse
import os

import numpy as np
import sentencepiece as spm

from model import GPT, softmax
from eval_memorization import infer_cfg
from eval_memorization import infer_cfg

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

KV_CASES = [
    ("初乾：", "其争言"),
    ("初坤：", "荣荦之华"),
    ("初狠：", "徼徼鸣狐"),
    ("初兑：", "其言语敦"),
    ("初荦：", "为庆身不动"),
    ("初离：", "离监监"),
    ("初厘：", "燂若雷之声"),
    ("初巽：", "有鸟将至而垂翼"),
]

LIST_CASES = [
    ("归藏初经八卦：初乾其争言，初坤", "荣荦之华"),
    ("归藏初经八卦：初乾其争言，初坤荣荦之华，初狠", "徼徼鸣狐"),
    ("归藏初经八卦：初乾其争言，初坤荣荦之华，初狠徼徼鸣狐，初兑", "其言语敦"),
    ("归藏初经八卦：初乾其争言，初坤荣荦之华，初狠徼徼鸣狐，初兑其言语敦，初荦", "为庆身不动"),
    ("初狠即艮也，初荦即坎也，初厘", "即震也"),
]

PUNCT = "，。、：；！？「」『』（）《》〈〉·,. :;!?\"'()[]"


def norm(s):
    return "".join(c for c in s if c not in PUNCT and not c.isspace())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bpe", default=None)
    ap.add_argument("--n-tokens", type=int, default=24)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--n-head", type=int, default=4)
    args = ap.parse_args()

    if args.bpe:
        sp = spm.SentencePieceProcessor(model_file=os.path.join(DATA, "bpe", f"{args.bpe}.model"))
        V = sp.get_piece_size()
        enc = lambda s: sp.encode(s)
        dec = lambda ids: sp.decode(ids)
    else:
        from train_structured import build_tokenizer
        stoi, itos, V = build_tokenizer()
        enc = lambda s: [stoi[c] for c in s if c in stoi]
        dec = lambda ids: "".join(itos[i] for i in ids)

    model = GPT(**infer_cfg(args.model, n_head=args.n_head))
    from train_structured import load_compat
    load_compat(model, args.model)
    print(f"[模型] {os.path.basename(args.model)}  vocab={V} cfg={model.n_embd}d{len(model.blocks)}L\n")

    def run(prompt, target):
        ids = enc(prompt)
        ok, outs = 0, []
        for s in range(args.seeds):
            np.random.seed(1000 + s)
            idx = np.array([ids], dtype=np.int64)
            for _ in range(args.n_tokens):
                cond = idx[:, -model.block_size:]
                lg = model.forward(cond)[:, -1, :] / args.temp
                pr = softmax(lg[0])
                pr = pr / pr.sum()
                nxt = np.random.choice(V, p=pr)
                idx = np.concatenate([idx, np.array([[nxt]])], axis=1)
            out = dec(idx[0].tolist()[len(ids):])
            outs.append(out[:30])
            if norm(target) in norm(out):
                ok += 1
        return ok, outs

    for title, cases, wrap in [
        ("键值查询（初乾：→ 其争言）", KV_CASES, "\x04\n"),
        ("列举补全（序列模式）", LIST_CASES, "\x04"),
    ]:
        print(f"=== {title} ===")
        hit, total = 0, 0
        for prefix, target in cases:
            ok, outs = run(wrap + prefix, target)
            hit += ok
            total += args.seeds
            print(f"  {'✓' if ok else '✗'} {prefix[-22:]:24s} 期望「{target}」 {ok}/{args.seeds}  {outs[0][:26]}")
        print(f"  小计 {hit}/{total}\n")

    return 0


if __name__ == "__main__":
    main()
