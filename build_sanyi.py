#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把《连山》《归藏》辑佚本清洗成可读文本（繁转简 + 去引文出处）。

输入 data/sanyi/*_clean.txt（tools/fetch_sanyi.py 产出）
输出 data/sanyi/sanyi_all.txt      全部整理后文本
     data/sanyi/sanyi_jing.txt     仅经文（去辑佚出处标注），入语料候选

繁转简必须保护「乾」（qián 卦名），否则 opencc 会转成「干」。同 v5 语料。
"""
import os
import re
import opencc

BASE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(BASE, "data", "sanyi")
CC = opencc.OpenCC("t2s")
PROTECT = {"乾": "\ue000", "於": "\ue001"}
KEEP = re.compile(r"[^\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\ue000\ue001\n]")

# 辑佚出处标注的特征词：出现即视为注文
# 归藏初经八卦：原文是「卦名 + 辑佚夹注 + 卦辞 + 又一处夹注」的格式，
# 例如「初乾干宝《周礼注》、朱震《易丛说》其争言。李过《西溪易说》……」。
# strip_citation 的截断阈值（m.start() > 4）对这种短卦名失效，整行会原样留下，
# 导致「初乾」后面紧跟的是注家名而不是卦辞。这 8 条只能按注疏人工还原。
CHUJING_FIX = """初乾：其争言。
初坤：荣荦之华。
初狠：徼徼鸣狐。
初兑：其言语敦。
初荦：为庆身不动。
初离：离监监。
初厘：燂若雷之声。
初巽：有鸟将至而垂翼。
初狠即艮也，初荦即坎也，初厘即震也。
归藏初经八卦：初乾其争言，初坤荣荦之华，初狠徼徼鸣狐，初兑其言语敦，初荦为庆身不动，初离离监监，初厘燂若雷之声，初巽有鸟将至而垂翼。"""

CITE_HINT = re.compile(
    r"(《[^》]{1,24}》|引|案[:：]|曰[:：]?[“\"]|御览|书钞|类聚|路史|西溪|启蒙|丛说|"
    r"汉上易|经义考|玉海|索隐|释文|山海经注|史记|文选|初学记|白贴|博物志)"
)


def to_simplified(s: str) -> str:
    for k, v in PROTECT.items():
        s = s.replace(k, v)
    s = CC.convert(s)
    for k, v in PROTECT.items():
        s = s.replace(v, k)
    return s


def strip_citation(line: str) -> str:
    """尽力剥掉辑佚者加的出处注。"""
    s = line
    s = re.sub(r"(——|&mdash;&mdash;).*$", "", s)
    s = re.sub(r"（案[:：].*?）", "", s)
    s = re.sub(r"案[:：].*$", "", s)
    # 引文标记之后到行末一律丢弃（马国翰体例：正文在前，出处缀后）
    m = re.search(r"(《[^》]{1,24}》|郭璞|干宝|朱震|李过|黄宗炎|罗苹|罗泌|王应麟|"
                  r"《太平御览》|《北堂书钞》|《艺文类聚》|《初学记》|《路史》)", s)
    if m and m.start() > 4:
        s = s[:m.start()]
    s = re.sub(r"^[0-9]+[、.．]\s*", "", s)
    return s.strip(" ，、。；：")


def main():
    files = [
        ("连山·经文", "lianshan_jing_raw.txt"),
        ("归藏·初经", "guicang_chujing.txt"),
        ("归藏·郑母经", "guicang_zhengmu.txt"),
        ("归藏·本蓍篇", "guicang_benshi.txt"),
        ("归藏·启筮篇", "guicang_qishi.txt"),
        ("归藏·逸文", "guicang_yiwen.txt"),
        ("归藏·秦简本", "guicang_qinjian.txt"),
        ("归藏·严可均辑本", "guicang_yanke.txt"),
    ]
    all_out, jing_out = [], []
    for title, fn in files:
        p = os.path.join(D, fn)
        if not os.path.exists(p):
            print(f"  skip {fn}")
            continue
        lines = open(p, encoding="utf-8").read().split("\n")
        kept = []
        for l in lines:
            l = l.strip()
            if not re.search(r"[\u4e00-\u9fff]", l):
                continue
            j = strip_citation(l)
            if j and len(re.findall(r"[\u4e00-\u9fff]", j)) >= 2:
                kept.append(j)
        if title == "归藏·初经":
            kept = CHUJING_FIX.split("\n")
        # 去重（秦简/严本/马本互有重复）
        seen, uniq = set(), []
        for k in kept:
            key = re.sub(r"[^\u4e00-\u9fff]", "", k)[:24]
            if key in seen:
                continue
            seen.add(key)
            uniq.append(k)
        txt = to_simplified("\n".join(uniq))
        txt = KEEP.sub("", txt)
        cn = len(re.findall(r"[\u4e00-\u9fff]", txt))
        all_out.append(f"## {title}\n{txt}\n")
        jing_out.append(f"## {title}\n{txt}\n")
        print(f"  {title:18s} {cn:>5d} 汉字  {len(uniq):>3d} 条")

    body = "\n".join(all_out)
    open(os.path.join(D, "sanyi_all.txt"), "w", encoding="utf-8").write(body)
    open(os.path.join(D, "sanyi_jing.txt"), "w", encoding="utf-8").write("\n".join(jing_out))
    total = len(re.findall(r"[\u4e00-\u9fff]", body))
    print(f"\n  合计 {total} 汉字 → data/sanyi/sanyi_all.txt")


if __name__ == "__main__":
    main()
