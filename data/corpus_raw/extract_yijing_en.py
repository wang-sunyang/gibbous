"""从老板上传的 .mht（Blink 网页存档）批量提取理雅各英译易经正文。

输入：yijing_en_pages/*.mht（88 个文件，sacred-texts.com 逐页存档）
输出：input_en_yijing.txt（英文语料，约几十万字）

.mht = multipart/related，第一个 part 是 HTML；BeautifulSoup 解析后
去掉导航（正文从 "TEXT SECTION" 或 "Section I" 标志开始），保留正文。
"""
import os
import re
from bs4 import BeautifulSoup

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "yijing_en_pages")
OUT = os.path.join(HERE, "input_en_yijing.txt")


def extract_one(path):
    raw = open(path, encoding="utf-8", errors="ignore").read()
    start = raw.find("<!DOCTYPE html>")
    if start < 0:
        start = raw.find("<html")
    end = raw.find("------MultipartBoundary", start)
    html = raw[start:end if end > start else None]

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)

    # 正文标题在导航里是「XVII. The Sui Hexagram」（首字母大写），
    # 正文里是「XVII. THE SUI HEXAGRAM」（全大写，且被换行拆开）。
    # 用「. THE」+「HEXAGRAM」组合定位，允许中间有换行。
    # 导航在前、正文在后：取「最后一个」全大写 HEXAGRAM 标题（正文标题）
    matches = list(re.finditer(r"\.\s*THE\s+[^\n]{1,60}?HEXAGRAM", text))
    if matches:
        m = matches[-1]
        # 回退到标题行起点（罗马数字处）
        start = text.rfind("\n", 0, m.start())
        text = text[start if start > 0 else m.start():]
    else:
        # 附录/章节页：找 "TEXT SECTION" 或正文小标题
        m = re.search(r"(TEXT\s+SECTION|Section\s+[IVX]+\s*:)", text)
        if m:
            text = text[m.start():]

    # 去掉尾部广告：第一个 "Advertisement" 之后（正文结束后就是广告块）
    i = text.find("Advertisement")
    if i > 200:
        text = text[:i]

    # 再兜底去掉其他广告尾巴
    for tail in ["Join free, go ad-free", "Buy USB Drive", "Get the drive", "Support the archive"]:
        j = text.find(tail)
        if j > 200:
            text = text[:j]
            break

    return text.strip()


def main():
    files = sorted(f for f in os.listdir(SRC) if f.endswith(".mht"))
    print(f"找到 {len(files)} 个 mht 文件", flush=True)

    parts = []
    total = 0
    for f in files:
        text = extract_one(os.path.join(SRC, f))
        if len(text) < 200:
            print(f"  跳过（正文太短）: {f[:50]}", flush=True)
            continue
        parts.append(text)
        total += len(text)
        print(f"  {f[:55]:<55} {len(text):>7} 字符", flush=True)

    result = "\n\n".join(parts)
    with open(OUT, "w", encoding="utf-8") as fp:
        fp.write(result)

    # 统计英文词
    words = re.findall(r"[A-Za-z']+", result)
    print(f"\n输出: {OUT}", flush=True)
    print(f"总字符 {len(result)}, 英文词 {len(words)}, 唯一词 {len(set(w.lower() for w in words))}", flush=True)


if __name__ == "__main__":
    main()
