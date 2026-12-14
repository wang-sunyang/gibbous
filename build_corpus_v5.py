"""build_corpus_v5.py —— 繁简统一 + 再加《东坡易传》。

v3 的问题：周易正义（汉典）是繁体，周易集解（汉典）是简体，伊川易传（识典）是简体，
朱熹（原仓库）是繁体。繁简混杂导致「无/無」「说/説」「贞/貞」占两套 token，
既浪费词表容量，也稀释了上下文连贯性。

v4 做三件事：
  1. 全部繁转简（opencc t2s）
  2. 加入《东坡易传》（苏轼，宋，识典 SK0014）68,807 字符
  3. 转简后重新去重（同一句的繁简两版会合并）

五家注本：朱熹（宋学）、程颐（宋学义理）、苏轼（蜀学/禅学）、王弼+孔颖达（玄学+唐疏）、
李鼎祚（汉唐象数，辑三十五家）。
"""
import hashlib
import json
import os
import re
import sys

from opencc import OpenCC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_corpus import split_long, MAX_SEG  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
JING, ZHU = "\x02", "\x03"

CC = OpenCC("t2s")
KEEP = re.compile(r"[^\u4e00-\u9fff\u3400-\u4dbf，。、；：？！「」『』〈〉《》（）〔〕【】—…·]")


# opencc 会把「乾」(qián，卦名) 误转成「干」(gān)，必须保护
PROTECT = {"乾": "\ue000", "於": "\ue001"}


def clean(s: str) -> str:
    s = s.replace("〈", "").replace("〉", "")
    for k, v in PROTECT.items():
        s = s.replace(k, v)
    s = CC.convert(s)
    for k, v in PROTECT.items():
        s = s.replace(v, k)
    s = KEEP.sub("", s)
    return s.strip()


def is_jing_line(l: str) -> bool:
    if len(l) > 34:
        return False
    if "曰" in l or "案" in l or "注" in l or "疏" in l:
        return False
    if "：" in l:
        return True
    return bool(re.match(r"^(初|上|用)?[九六]", l))


def load_marked(path):
    out = []
    for l in open(path, encoding="utf-8"):
        l = l.rstrip("\n")
        if not l:
            continue
        mark, body = l[0], l[1:]
        if mark not in (JING, ZHU):
            mark, body = JING, l
        s = clean(body)
        if len(s) >= 4:
            out.append((mark, s))
    return out


def main():
    jing, zhu = [], []

    # 源 1：v3（朱熹 + 正义 + 伊川易传 + 集解）
    for fn in ("corpus_zh_jing_v3.txt", "corpus_zh_zhu_v3.txt"):
        p = os.path.join(DATA, fn)
        if not os.path.exists(p):
            print(f"[跳过] {fn}")
            continue
        items = load_marked(p)
        nj = sum(1 for m, _ in items if m == JING)
        print(f"[v3] {fn}: {len(items)} 段（经文 {nj}）")
        for m, s in items:
            (jing if m == JING else zhu).append(s)

    # 源 2：东坡易传
    p = os.path.join(DATA, "shidian_dongpo.jsonl")
    if os.path.exists(p):
        nj = nz = 0
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            for raw in r["text"].split("\n"):
                s = clean(raw)
                if len(s) < 4:
                    continue
                if is_jing_line(s):
                    jing.append(s)
                    nj += 1
                else:
                    zhu.append(s)
                    nz += 1
        print(f"[东坡易传] 经文 {nj} 段 / 注疏 {nz} 段")

    def dedup(items):
        seen, out = set(), []
        for s in items:
            h = hashlib.md5(s.encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            out.append(s)
        return out

    n0, n1 = len(jing), len(zhu)
    jing_s, zhu_s = dedup(jing), dedup(zhu)
    print(f"[去重] 经文 {n0}→{len(jing_s)}，注疏 {n1}→{len(zhu_s)}")

    def render(segs, mark):
        out = []
        for s in segs:
            for piece in split_long(s, MAX_SEG):
                out.append(mark + piece)
        return "\n".join(out)

    tj, tz = render(jing_s, JING), render(zhu_s, ZHU)
    open(os.path.join(DATA, "corpus_zh_jing_v5.txt"), "w", encoding="utf-8").write(tj)
    open(os.path.join(DATA, "corpus_zh_zhu_v5.txt"), "w", encoding="utf-8").write(tz)

    print()
    print(f"[v4 经文] {len(tj)} 字符")
    print(f"[v4 注疏] {len(tz)} 字符")
    print(f"[v4 中文合计] {len(tj)+len(tz)} 字符")

    # 繁简统一后字符集检查
    allc = set(tj + tz) - {JING, ZHU, "\n"}
    print(f"[字符集] {len(allc)} 个不同字符")
    trad = [c for c in allc if CC.convert(c) != c]
    print(f"[残留繁体] {len(trad)} 个" + (f"：{''.join(sorted(trad)[:40])}" if trad else ""))


if __name__ == "__main__":
    main()
