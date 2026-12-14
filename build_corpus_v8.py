"""build_corpus_v8.py —— 三易独立成桶（\\x04）。

v6/v7 的教训：把三易并进经文桶 \\x02，要么学不到（×1），要么稀释周易（×3）。
根因是三易的体裁和周易经文不是一回事：
  - 周易经文：卦名 + 爻辞 + 占断，短句，高重复结构
  - 三易筮例：「昔者某人卜某事，枚占于某神，占之曰吉/不吉」+ 韵语占辞
混在一个桶里，模型只能二选一，赢的总是样本多的那个。

v8 给三易单开 \\x04 桶，体裁条件化：
  - 经文桶 \\x02 保持 v5 原样（不稀释）
  - 三易桶 \\x04 只放三易，按筮例切段，重复提权

产物：
  data/corpus_zh_san_v8.txt   三易，独立桶
  data/corpus_zh_jing_v8.txt  复制自 v5，一字不改
  data/corpus_zh_zhu_v8.txt   复制自 v5，一字不改
"""
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SRC = os.path.join(DATA, "sanyi", "sanyi_all.txt")

REPEAT = int(os.environ.get("SANYI_REPEAT", "8"))
MAX_SEG = 150

# 清人按语、站点残留、辑佚者标记
NOISE = [
    re.compile(r"（知北游按：[^）]*）"),
    re.compile(r"知北游按：[^\n]*"),
    re.compile(r"^##.*$", re.M),
    re.compile(r"同上"),
    re.compile(r"已上[^\n]*"),
    re.compile(r"本资料蒙[^\n]*"),
    re.compile(r"＝"),          # 重文号
    re.compile(r"[□◇○]"),      # 残字/占位符
]


def clean(text: str) -> str:
    for pat in NOISE:
        text = pat.sub("", text)
    return text


def split_cases(line: str):
    """一行里可能挤了多个筮例，按「昔者」和句号切。"""
    line = line.strip()
    if not line:
        return []
    # 多个筮例粘在一起
    if line.count("昔者") > 1:
        return [p.strip() for p in re.split(r"(?=昔者)", line) if p.strip()]
    if len(line) <= MAX_SEG:
        return [line]
    # 长段按句号切，再合并到 MAX_SEG
    sents = [s for s in re.split(r"(?<=[。！？])", line) if s.strip()]
    out, buf = [], ""
    for s in sents:
        if len(buf) + len(s) > MAX_SEG and buf:
            out.append(buf)
            buf = s
        else:
            buf += s
    if buf:
        out.append(buf)
    return out


def main():
    raw = open(SRC, encoding="utf-8").read()
    text = clean(raw)

    segs = []
    for line in text.split("\n"):
        segs.extend(split_cases(line))

    # 去掉太短的碎片（<8 字基本是标题残留或单字注）
    segs = [s for s in segs if len(re.findall(r"[\u4e00-\u9fff]", s)) >= 4]

    # 合并被切断的「象曰」「彖曰」：它们属于上一句卦爻辞，拆开就丢了对应关系
    merged = []
    for s in segs:
        if merged and re.match(r"^(象曰|彖曰|曰：)", s) and len(merged[-1]) + len(s) <= 220:
            merged[-1] = merged[-1].rstrip("。") + "。" + s
        else:
            merged.append(s)
    segs = merged

    cn = sum(len(re.findall(r"[\u4e00-\u9fff]", s)) for s in segs)
    print(f"三易：{len(segs)} 段，{cn} 汉字（去噪后）")

    # 重复提权：三易总量太小，不重复模型学不到「初厘→震」「昔者→枚占」这类低频模式
    segs = segs * REPEAT
    out_path = os.path.join(DATA, "corpus_zh_san_v8.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(segs) + "\n")
    print(f"  重复因子 ×{REPEAT} → {len(segs)} 段，{cn * REPEAT} 汉字")

    # 经文/注疏原样复制，保证周易部分与 v5 完全一致
    for name in ["jing", "zhu"]:
        src = os.path.join(DATA, f"corpus_zh_{name}_v5.txt")
        dst = os.path.join(DATA, f"corpus_zh_{name}_v8.txt")
        shutil.copyfile(src, dst)
        n = len(open(dst, encoding="utf-8").read())
        print(f"  {name}: 复制 v5 → v8（{n} 字符，未改动）")

    print("\n样本预览：")
    for s in segs[:6]:
        print("  ·", s[:90])


if __name__ == "__main__":
    main()
