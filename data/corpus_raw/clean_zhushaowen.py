"""清洗维基文库网页打印 PDF 提取的文本，合并成干净语料。

输入：zhushaowen_pdf/*第N幕*.txt（pdftotext 提取）
输出：zhushaowen_midsummer.txt（繁体，白话中文语料）

清洗规则：
1. 去掉网页导航（标题行、< 上级 | 下级 >、◄ ►、页码）
2. 去掉页眉页脚和空白页分隔
3. 去掉尾部注释区（从「註一/1. ↑」开始）
4. 合并被 PDF 换行切断的句子（中文行尾不断句，直接拼接）
5. 角色名单行（单字/双字 + 换行）保留但不单独成段
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "zhushaowen_pdf")  # pdftotext 提取的 txt 所在目录


def clean_act(txt):
    lines = txt.split("\n")

    # 1. 找正文起点：第一个「第 一 场/第 X 場」或「第一場」等场景标题
    start = 0
    for i, line in enumerate(lines):
        if re.match(r"^第\s*[一二三四五]\s*場", line.strip()):
            start = i
            break
    lines = lines[start:]

    # 2. 去掉尾部注释区：找「註 一」「註一」「1.」+「註」的组合
    end = len(lines)
    for i, line in enumerate(lines):
        s = line.strip()
        if re.match(r"^\d+\.\s*$", s) and i + 1 < len(lines) and "註" in lines[i + 1]:
            end = i
            break
        if s.startswith("註") and len(s) < 8:
            end = i
            break
    lines = lines[:end]

    # 3. 去掉网页噪声行
    clean = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("◄") or s.startswith("►") or "维基文库" in s:
            continue
        if s.startswith("< 莎士比亞") or s.startswith("莎士比亞戲劇全集 (朱生豪)/"):
            continue
        clean.append(s)

    # 4. 合并 PDF 硬换行：中文行尾若无标点结尾，与下一行拼接
    merged = []
    buf = ""
    for line in clean:
        # 场景标题、舞台提示（【开头）独立成行
        if re.match(r"^第\s*[一二三四五]\s*場", line) or line.startswith("【"):
            if buf:
                merged.append(buf)
                buf = ""
            merged.append(line)
            continue
        # 角色名（1-4字，且下一行是台词）：不拼接，独立保留
        if re.match(r"^[\u4e00-\u9fff]{1,4}$", line):
            if buf:
                merged.append(buf)
                buf = ""
            merged.append(line)
            continue
        # 普通台词行：拼接
        if buf:
            # 若 buf 以句末标点结尾，另起一行
            if buf[-1] in "。！？；：」』）":
                merged.append(buf)
                buf = line
            else:
                buf += line
        else:
            buf = line
    if buf:
        merged.append(buf)

    return "\n".join(merged)


def main():
    # 按幕顺序读取
    acts = []
    for act_cn in ["一", "二", "三", "四", "五"]:
        pattern = f"_第{act_cn}幕 - 维基文库"
        matches = [f for f in os.listdir(SRC) if f.endswith(".txt") and pattern in f]
        if not matches:
            print(f"警告：未找到第{act_cn}幕")
            continue
        path = os.path.join(SRC, matches[0])
        txt = open(path, encoding="utf-8").read()
        cleaned = clean_act(txt)
        acts.append(cleaned)
        zh = sum(1 for c in cleaned if "\u4e00" <= c <= "\u9fff")
        print(f"第{act_cn}幕: 清洗后 {len(cleaned)} 字符, 中文 {zh}")

    result = "\n\n".join(acts)
    out_path = os.path.join(HERE, "zhushaowen_midsummer.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(result)
    zh = sum(1 for c in result if "\u4e00" <= c <= "\u9fff")
    print(f"\n合并输出: {out_path}")
    print(f"总字符 {len(result)}, 中文 {zh}")


if __name__ == "__main__":
    main()
