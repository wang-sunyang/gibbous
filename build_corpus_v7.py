#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v6 语料：在 v5 基础上并入《连山》《归藏》辑佚经文。

三易之中周易已全，归藏有王家台秦简实证，连山仅存疑文。
这 4000 余字并入经文桶（\x02），与周易经文同属"经文体"，不另开桶。
"""
import os
import re
import shutil

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")

# 清人按语 / 辑佚者附论 / 残尾出处，一律剔除
DROP_LINE = re.compile(
    r"^(朱元升|薛贞|徐善|知北游|本资料蒙|已上|逸文凡|归藏|秦简本|江陵王家台|"
    r"王家台秦简|六十四卦依|##)")
TAIL_CITE = re.compile(r"(同上|张华|欧阳询|虞世南|司马贞|郭璞|干宝|朱震|李过|黄宗炎|罗苹)$")


def clean(text: str) -> list:
    out = []
    for line in text.split("\n"):
        s = line.strip()
        if not s or DROP_LINE.search(s):
            continue
        s = re.sub(r"（知北游按[:：][^）]*）", "", s)      # 现代整理者按语
        s = re.sub(r"【[^】]*】", "", s)                   # 补字标记
        s = s.replace("＝", "")                            # 重文号
        s = re.sub(r"[□◇○]", "", s)                       # 残字符
        s = TAIL_CITE.sub("", s)
        s = s.strip(" ，、。；：")
        if len(re.findall(r"[\u4e00-\u9fff]", s)) >= 4:
            out.append(s)
    return out


def split_long(s: str, max_len: int = 150) -> list:
    """按句切分再合并，避免单段过长。"""
    parts = re.split(r"(?<=[。！？])", s)
    segs, buf = [], ""
    for p in parts:
        if not p:
            continue
        if len(buf) + len(p) > max_len and buf:
            segs.append(buf)
            buf = p
        else:
            buf += p
    if buf:
        segs.append(buf)
    return segs


def main():
    src = os.path.join(DATA, "sanyi", "sanyi_all.txt")
    lines = clean(open(src, encoding="utf-8").read())

    # 去重
    seen, uniq = set(), []
    for l in lines:
        k = re.sub(r"[^\u4e00-\u9fff]", "", l)[:20]
        if k in seen:
            continue
        seen.add(k)
        uniq.append(l)

    segs = []
    for l in uniq:
        segs.extend(split_long(l))
    segs = [s for s in segs if len(s) >= 8]

    # 三易每篇只出现 1-2 次，模型学不到「初乾」「初厘」这类独特 n-gram。
    # 按句级重复提权，模拟"重要少数样本"。
    REPEAT = int(os.environ.get("SANYI_REPEAT", "1"))
    segs = segs * REPEAT
    body = "\n".join(segs) + "\n"
    print(f"  重复因子 ×{REPEAT}")
    cn = len(re.findall(r"[\u4e00-\u9fff]", body))
    print(f"  三易经文：{len(segs)} 段，{cn} 汉字")

    # 并入 v5 经文
    old = open(os.path.join(DATA, "corpus_zh_jing_v5.txt"), encoding="utf-8").read()
    merged = old.rstrip("\n") + "\n" + body
    open(os.path.join(DATA, "corpus_zh_jing_v7.txt"), "w", encoding="utf-8").write(merged)
    shutil.copy(os.path.join(DATA, "corpus_zh_zhu_v5.txt"),
                os.path.join(DATA, "corpus_zh_zhu_v7.txt"))

    total = len(re.findall(r"[\u4e00-\u9fff]", merged))
    oldcn = len(re.findall(r"[\u4e00-\u9fff]", old))
    print(f"  经文桶 {oldcn} → {total}（+{total - oldcn}，占 {cn / total * 100:.2f}%）")
    print(f"  注疏桶照旧复制 → corpus_zh_zhu_v7.txt")


if __name__ == "__main__":
    main()
