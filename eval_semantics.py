"""eval_semantics.py —— 测「胡说八道」：形式逻辑是否成立。

不是测语义理解（0.47M 参数不可能有真语义），而是测
**它有没有学到该体裁的「局部逻辑约束」**。

三个可量化代理：
1. 经文：爻辞标记后 10 字符内是否出现吉凶判断词
   （吉/凶/无咎/悔/吝/利/貞/亨/厲/咎）
   —— 《易经》的硬规则：每一爻后面必须给出占断。学到 = 有逻辑。
2. 英文：句子内是否有谓语（be/do/have/情态动词/常见动词）
   —— 莎士比亚的硬规则：一个句子得有动词。
3. 注疏：是否出现「解释性连接词」
   （其象/其占/謂之/言/故/是以/此/蓋）
"""
import argparse
import os
import re

import numpy as np

from model import GPT, softmax
from eval_memorization import load_weight, generate, infer_cfg, infer_cfg

HERE = os.path.dirname(os.path.abspath(__file__))

YAO_RE = re.compile(r"(?:初|上|用)[九六][：:]|[九六][二三四五][：:]")
AUSPICE = set("吉凶咎悔吝利貞亨厲无")
VERB_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|am|do|does|did|have|has|had|"
    r"will|would|shall|should|may|might|can|could|must|"
    r"speak|speaks|spoke|say|says|said|go|goes|went|come|comes|came|"
    r"give|gives|gave|take|takes|took|make|makes|made|know|knows|knew|"
    r"see|sees|saw|think|thinks|thought|love|loves|loved|kill|kills|killed)\b",
    re.I)
CONNECTIVE = ["其象", "其占", "謂之", "故", "是以", "此", "蓋", "言", "則", "而"]


def score_jing(text):
    marks = list(YAO_RE.finditer(text))
    if not marks:
        return 0, 0.0
    ok = 0
    for m in marks:
        tail = text[m.end():m.end() + 10]
        if any(c in AUSPICE for c in tail):
            ok += 1
    return len(marks), ok / len(marks)


def score_en(text):
    sents = [s.strip() for s in re.split(r"[.!?;\n]+", text) if len(s.strip()) > 12]
    if not sents:
        return 0, 0.0
    ok = sum(1 for s in sents if VERB_RE.search(s))
    return len(sents), ok / len(sents)


def score_zhu(text):
    hits = sum(text.count(c) for c in CONNECTIVE)
    return len(text), hits / max(len(text), 1) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", default=os.path.join(HERE, "gibbous-0.1-structured.npz"))
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--show", type=int, default=2)
    ap.add_argument("--bpe", default=None)
    ap.add_argument("--n-head", type=int, default=4)
    args = ap.parse_args()

    if args.bpe:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=os.path.join(HERE, "data", "bpe", f"{args.bpe}.model"))
        enc = lambda s: sp.encode(s)
        decode = lambda ids: sp.decode(ids)
    else:
        from train_structured import build_tokenizer
        stoi, itos, _ = build_tokenizer()
        enc = lambda s: [stoi[c] for c in s if c in stoi]
        decode = lambda ids: "".join(itos[i] for i in ids)

    model = GPT(**infer_cfg(args.load, n_head=args.n_head))
    load_weight(model, args.load)

    heads = {
        "英文": "\x01" + "First Citizen:\nBefore we proceed any further, hear me speak.\n\n",
        "经文": "\x02" + "乾元亨，利貞。初九：",
        "注疏": "\x03" + "〈",
    }

    def clean(t):
        return t.replace("\x01", "").replace("\x02", "").replace("\x03", "")

    print("=" * 70)
    print("「胡说八道」检测：局部逻辑约束是否成立")
    print("=" * 70)

    results = {}
    for label, head in heads.items():
        start = enc(head)
        samples = [clean(generate(model, decode, start, args.n, args.temperature, seed=9100 + s))
                   for s in range(args.seeds)]

        if label == "经文":
            stat = [score_jing(s) for s in samples]
            total_marks = sum(m for m, _ in stat)
            rate = np.mean([r for m, r in stat if m > 0]) if total_marks else 0
            print(f"\n【经文】爻辞标记 {total_marks} 个 / {args.seeds} 样本，"
                  f"后接吉凶词的比例 {rate:.1%}")
            print(f"  判读：>60% 说明学到了「爻辞必带占断」这条硬规则")
            results["经文"] = rate
        elif label == "英文":
            stat = [score_en(s) for s in samples]
            total_sents = sum(n for n, _ in stat)
            rate = np.mean([r for n, r in stat if n > 0]) if total_sents else 0
            print(f"\n【英文】句子 {total_sents} 个 / {args.seeds} 样本，含谓语的比例 {rate:.1%}")
            print(f"  判读：>70% 说明句子结构成立，不是词堆")
            results["英文"] = rate
        else:
            stat = [score_zhu(s) for s in samples]
            rate = np.mean([h for _, h in stat])
            print(f"\n【注疏】解释性连接词密度 {rate:.1f} / 100 字符")
            print(f"  判读：>3.0 说明在「解释」而不是「堆字」")
            results["注疏"] = rate

        if args.show:
            print(f"\n  --- {label} 样本 ---")
            for s in samples[:args.show]:
                print("  " + s.replace("\n", "\n  ")[:300])
                print("  " + "-" * 40)


if __name__ == "__main__":
    main()
