"""几望 · 采样脚本。

从权重文件恢复参数，生成文本；可选评估「非乱码率」——
即生成文本中能切开且是英文词的 token 占比（发版规范第 4 条）。

采样说明（重要）：本模型是字符级小模型（0.47M，词表 2081）。实验表明
top-k / top-p / 重复惩罚这类「截断式」采样对它反而是负优化——英文一个单词
要连续选对多个字符，截断长尾会截掉「下一个正确字母」，反而拼出更多碎词。
故这些参数默认关闭，仅作可选开关保留；默认纯 temperature=0.7 即为实测最优。

用法：
    python3.11 sample.py                      # 生成 500 字符（纯 temperature=0.7）
    python3.11 sample.py --eval               # 生成并计算非乱码率
    python3.11 sample.py --load xxx.npz --n 500 --temperature 0.7
"""
import argparse
import os
import re
import numpy as np

from model import GPT
from tokenizer import CharTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "input.txt")
DEFAULT_WEIGHT = os.path.join(HERE, "gibbous-0.1-qian.npz")

# 一份覆盖 tinyshakespeare 的常用英文词表（含古英语），用于「非乱码率」评估。
# 判断标准保守：只统计明确的英文词，标点/大写人名单独处理。
EN_WORDS = set("""
a an the and or but if then than so as at by for with from of to in on out up down over under
is am are was were be been being do does did done have has had having will would shall should
can could may might must not no nor yes this that these those it its he him his she her hers
they them their we us our you your i me my mine who whom whose which what where when why how
all any some none one two three four five six seven eight nine ten first second third
king queen lord lady duke count earl prince princess sir madam good my lord your grace
thou thee thy thine hath doth art dost shall wilt canst couldst wouldst shouldst mightst
say says said speak spoke tell told ask asked answer answered know knows knew think thought
see sees saw look looks come comes came go goes went give gives gave take takes took make
makes made let lets set put call calls called be hold holds held stand stands stood
love loves loved hate hates hated fear fears feared hope hopes hoped die dies died live lives
live long short great small good bad high low fair foul true false noble base sweet dear
man men woman women boy girl child children father mother brother sister son daughter
friend friends enemy enemies heart hand head face eye eyes mouth word words life death
day night time times year years hour minute moment king kingdom crown throne sword shield
war peace battle fight field castle tower gate wall city town land sea river sky earth
heaven hell god gods devil soul spirit blood bone flesh name names
never ever always sometimes often now then here there where hence thence
yes no not thus yet still already almost enough too very more most less least
what which who whom whose when where why how whether
and or nor but yet for so because though although while whilst
if unless until ere before after since
in on at by to from of with without within into onto upon over under above below
through between among amidst about around behind beyond beside
up down out off away back forth forward onward
one two three four five six seven eight nine ten eleven twelve hundred thousand
let us let me let him let her let them
would could should might must shall will can may
tis twas twill i' th' o' e' ne'er e'er
hamlet macbeth othello juliet romeo coriolanus vincencio capulet mercutio julia
duke king queen prince count earl lord lady sir madam
good bad fair noble gentle honest true false brave bold proud
sweet dear kind cruel bitter cold warm hot
thee thou thy thine hath doth art dost
""".split())


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def generate(model, tok, start_ids, n_tokens, temperature=0.7,
             top_k=None, top_p=None, repetition_penalty=1.0, rep_window=32):
    """带 top-k / top-p（核采样）/ 重复惩罚的采样。

    - top_k: 只保留概率最高的 k 个 token，截掉长尾，防「乱凑字」
    - top_p: 核采样，累计概率达到 p 即截断，比固定 k 更自适应
    - repetition_penalty: 对最近 rep_window 个 token 中已出现的 token 降权，
      打断「的的的的 / the the the」这类循环。只惩罚近窗口，避免误伤中文高频虚词。
    """
    idx = np.array([start_ids], dtype=np.int64)
    V = model.vocab_size
    for _ in range(n_tokens):
        cond = idx[:, -model.block_size:]
        logits = model.forward(cond)[:, -1, :].astype(np.float64)
        logits = logits / max(temperature, 1e-6)

        # 重复惩罚：仅对最近窗口内出现过的 token 降权
        if repetition_penalty != 1.0:
            recent = idx[0][-rep_window:]
            for token in set(recent.tolist()):
                logits[0, token] /= repetition_penalty

        # top-k 截断
        if top_k is not None and top_k < V:
            k = min(top_k, V)
            thresh = np.sort(logits[0])[-k]
            logits[0][logits[0] < thresh] = -np.inf

        # top-p（核采样），在 top-k 之后进行
        if top_p is not None:
            probs = softmax(logits[0])
            order = np.argsort(probs)[::-1]
            cum = np.cumsum(probs[order])
            cutoff = int(np.searchsorted(cum, top_p)) + 1
            cutoff = max(1, min(cutoff, V))
            keep = order[:cutoff]
            mask = np.ones(V, dtype=bool)
            mask[keep] = False
            logits[0][mask] = -np.inf

        probs = softmax(logits[0])
        probs = probs / probs.sum()
        nxt = np.random.choice(V, p=probs)
        idx = np.concatenate([idx, np.array([[nxt]])], axis=1)
    return idx[0].tolist()


def non_gibberish_rate(text, wordset=None):
    """规范第4条：生成文本中能被空格切开且是英文词的 token 占比。

    wordset 为判定词表，缺省用保守的 EN_WORDS；建议传语料词表以获得更真实的
    可读性口径（EN_WORDS 太窄，会误伤 Gentlemen/ servants/ wreath 这类真实词）。
    """
    wordset = wordset or EN_WORDS
    tokens = re.findall(r"[A-Za-z']+", text)
    if not tokens:
        return 0.0, 0, "无英文 token"
    hits = sum(1 for t in tokens if t.lower() in wordset)
    return hits / len(tokens), len(tokens), f"{hits}/{len(tokens)}"


def zh_repetition_rate(text, n=2):
    """中文重复率：中文字符串中重复出现的 n-gram 占比。

    量化「乾乾乾乾 / 元亨利贞元亨利贞」这类循环乱码，越低越通顺。
    用 set 去重，O(n) 复杂度，可安全作用于整段语料。
    """
    zh = "".join(c for c in text if "\u4e00" <= c <= "\u9fff")
    if len(zh) < n * 2:
        return 0.0, 0
    grams = [zh[i:i + n] for i in range(len(zh) - n + 1)]
    total = len(grams)
    repeats = total - len(set(grams))
    return repeats / total, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", default=DEFAULT_WEIGHT)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=0, help="top-k 截断，0 表示关闭（实测本字符级模型默认关闭更优）")
    ap.add_argument("--top-p", type=float, default=1.0, help="核采样阈值，1.0 表示关闭")
    ap.add_argument("--rep-penalty", type=float, default=1.0, help="重复惩罚系数，1.0 表示关闭")
    ap.add_argument("--rep-window", type=int, default=32, help="重复惩罚作用的近窗口长度")
    ap.add_argument("--eval", action="store_true", help="计算非乱码率")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", type=str, default=None, help="语料路径（与训练时一致，用于建词表）")
    ap.add_argument("--start", type=str, default=None, help="指定起始 prompt；缺省时中英双语各生成一段")
    ap.add_argument("--memory", action="store_true", help="开启本地笔记检索注入（默认关，笔记不训练，见 PRIVACY.md）")
    ap.add_argument("--memory-path", type=str, default=None, help="笔记文件路径（默认 notes/notes.json）")
    args = ap.parse_args()

    data_path = args.data if args.data else DATA_PATH
    text = open(data_path, encoding="utf-8").read()
    tok = CharTokenizer(text)
    # 语料词表：训练语料里真实出现过的英文词，用于更真实的可读性口径
    corpus_words = set(re.findall(r"[A-Za-z']+", text.lower()))
    model = GPT(vocab_size=tok.vocab_size, n_embd=64, n_head=4, n_layer=4, block_size=64)
    d = np.load(args.load)
    for k in vars(model).keys():
        pass
    # 按 collect_params 的键恢复（train.py 未导出，这里内联）
    p = {"wte": model.wte, "wpe": model.wpe,
         "ln_f_g": model.ln_f.gamma,
         "lm_head_w": model.lm_head.W, "lm_head_b": model.lm_head.b}
    for i, blk in enumerate(model.blocks):
        p[f"blocks_{i}_ln1_g"] = blk.ln1.gamma
        p[f"blocks_{i}_attn_wqkv"] = blk.attn.Wqkv
        p[f"blocks_{i}_attn_bqkv"] = blk.attn.bqkv
        p[f"blocks_{i}_attn_wo"] = blk.attn.Wo
        p[f"blocks_{i}_attn_bo"] = blk.attn.bo
        p[f"blocks_{i}_ln2_g"] = blk.ln2.gamma
        p[f"blocks_{i}_fc1_w"] = blk.mlp.W1
        p[f"blocks_{i}_fc2_w"] = blk.mlp.W2
        p[f"blocks_{i}_fc3_w"] = blk.mlp.W3
    for k in p:
        p[k][...] = d[k]
    print(f"[加载] {args.load}")

    # 记忆模块（记笔记，不训练权重）：默认关，需 --memory 显式开启
    memory = None
    if args.memory:
        from memory import NoteStore
        memory = NoteStore(args.memory_path or NoteStore().path)
        print(f"[记忆] 已加载 {len(memory)} 条笔记（{memory.path}）")

    def sample_once(prompt, n=None):
        np.random.seed(args.seed)
        n = n or args.n
        # 记忆注入：检索最相关笔记拼进 prompt 前缀（仅作上下文，不训练）
        effective_prompt = prompt
        if memory is not None and len(memory) > 0:
            hits = memory.search(prompt, k=1)
            if hits:
                idx_, note, score = hits[0]
                snippet = "".join(c for c in note[:24] if c in tok.stoi)
                if snippet:
                    effective_prompt = snippet + "。" + prompt
                    print(f"[记忆] 注入笔记 #{idx_}（相关度 {score:.2f}）: {snippet}")
        # 过滤词表外字符（笔记/prompt 可能含训练语料没有的简体字或符号）
        effective_prompt = "".join(c for c in effective_prompt if c in tok.stoi)
        if not effective_prompt:
            effective_prompt = "\n"
        top_k = args.top_k if args.top_k > 0 else None
        top_p = args.top_p if args.top_p < 1.0 else None
        rep = args.rep_penalty if args.rep_penalty != 1.0 else 1.0
        ids = generate(model, tok, tok.encode(effective_prompt), n, args.temperature,
                       top_k=top_k, top_p=top_p, repetition_penalty=rep,
                       rep_window=args.rep_window)
        return tok.decode(ids)

    if args.start is not None:
        out = sample_once(args.start)
        print("\n--- 生成文本 ---")
        print(out)
        if args.eval:
            rate, ntok, detail = non_gibberish_rate(out, corpus_words)
            rate_c, _, detail_c = non_gibberish_rate(out, EN_WORDS)
            print(f"\n[非乱码率·语料词表] {rate:.1%}  (英文词 {detail}, 共 {ntok} 个英文 token)")
            print(f"[非乱码率·保守词表] {rate_c:.1%}  ({detail_c})")
            print(f"[规范第4条] 门槛 ≥ 60%  →  {'✅ 通过' if rate >= 0.6 else '❌ 未通过'}")
    else:
        # 双语展示：英文一段 + 中文一段
        en_out = sample_once("\n")
        zh_out = sample_once("乾")
        print("\n--- 英文生成 ---")
        print(en_out)
        print("\n--- 中文生成 ---")
        print(zh_out)
        if args.eval:
            en_rate, en_ntok, en_detail = non_gibberish_rate(en_out, corpus_words)
            en_rate_conservative, _, en_detail_c = non_gibberish_rate(en_out, EN_WORDS)
            zh_ratio = sum(1 for c in zh_out if "\u4e00" <= c <= "\u9fff") / max(len(zh_out), 1)
            zh_rep, zh_ngram = zh_repetition_rate(zh_out)
            print(f"\n[英文非乱码率·语料词表] {en_rate:.1%}  ({en_detail}, 共 {en_ntok} 个英文 token)")
            print(f"[英文非乱码率·保守词表] {en_rate_conservative:.1%}  ({en_detail_c})")
            print(f"[中文字符占比] {zh_ratio:.1%}")
            print(f"[中文重复率] {zh_rep:.1%}  (共 {zh_ngram} 个 2-gram，越低越通顺)")
            print(f"[规范第4条] 英文 ≥ 60% → {'✅' if en_rate >= 0.6 else '❌'}；中文输出 ≥ 60% → {'✅' if zh_ratio >= 0.6 else '❌'}")


if __name__ == "__main__":
    main()
