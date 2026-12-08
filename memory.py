"""几望 · 记忆模块（记笔记，不训练权重）。

最简的检索式记忆：把用户笔记存到本地 JSON 文件，生成时按「字符 bigram
重叠度」召回相关笔记，拼进 prompt 前缀。**不更新任何模型权重**——笔记只是
检索素材，不会烙进参数，删掉即彻底消除影响（这一点与「用对话训练」本质不同）。

隐私设计（默认关 + 本地 + 可删）：
- 默认关闭，需 --memory 显式开启
- 笔记只存本地 notes/ 目录（已 gitignore），绝不上传、不联网
- 支持删除单条 / 清空，随时可撤回

用法（命令行直接管理笔记）：
    python memory.py add "我喜欢文言文注疏"
    python memory.py list
    python memory.py search "文言"
    python memory.py delete 0
    python memory.py clear

隐私风险详见 PRIVACY.md。
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, "notes", "notes.json")


class NoteStore:
    """本地笔记库：存 / 查 / 删 / 清空。零依赖，明文 JSON 存储。"""

    def __init__(self, path=DEFAULT_PATH):
        self.path = path
        self.notes = []
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    self.notes = json.load(f)
            except (json.JSONDecodeError, OSError):
                self.notes = []

    def _save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.notes, f, ensure_ascii=False, indent=2)

    def add(self, text):
        text = text.strip()
        if not text:
            return len(self.notes)
        self.notes.append(text)
        self._save()
        return len(self.notes) - 1

    def delete(self, idx):
        if 0 <= idx < len(self.notes):
            self.notes.pop(idx)
            self._save()
            return True
        return False

    def clear(self):
        self.notes = []
        self._save()

    @staticmethod
    def _bigrams(s):
        s = s.lower()
        return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else {s}

    def search(self, query, k=2):
        """按字符 bigram 重叠度召回最相关的 k 条笔记。返回 [(idx, note, score)]。"""
        q = self._bigrams(query)
        if not q:
            return []
        scored = []
        for i, note in enumerate(self.notes):
            n = self._bigrams(note)
            inter = q & n
            if inter:
                score = len(inter) / max(len(n), 1)
                scored.append((score, i, note))
        scored.sort(reverse=True)
        return [(i, note, score) for score, i, note in scored[:k]]

    def __len__(self):
        return len(self.notes)


def main():
    ap = argparse.ArgumentParser(description="几望记忆模块（本地笔记，不训练）")
    ap.add_argument("--path", default=DEFAULT_PATH, help="笔记文件路径")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("add").add_argument("text")
    sub.add_parser("list")
    sp = sub.add_parser("search")
    sp.add_argument("query")
    sp.add_argument("-k", type=int, default=2)
    sp = sub.add_parser("delete")
    sp.add_argument("idx", type=int)
    sub.add_parser("clear")
    args = ap.parse_args()

    store = NoteStore(args.path)
    if args.cmd == "add":
        idx = store.add(args.text)
        print(f"[已记] #{idx} {args.text}")
    elif args.cmd == "list":
        for i, note in enumerate(store.notes):
            print(f"#{i}  {note}")
        if not store.notes:
            print("（暂无笔记）")
    elif args.cmd == "search":
        for idx, note, score in store.search(args.query, k=args.k):
            print(f"#{idx}  [相关度 {score:.2f}]  {note}")
    elif args.cmd == "delete":
        print("✅ 已删除" if store.delete(args.idx) else "❌ 序号无效")
    elif args.cmd == "clear":
        store.clear()
        print("✅ 已清空全部笔记")


if __name__ == "__main__":
    main()
