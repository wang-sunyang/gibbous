"""几望 Gibbous —— BPE 子词分词器（增量式高效实现）。

与 CharTokenizer 接口一致（encode/decode/vocab_size），可直接替换。
算法：从字符级开始，反复合并最高频的相邻 token 对，直到词表达到目标大小。
用最小堆 + pair→word 倒排索引，每次合并只更新受影响的词，避免 O(n²) 全量重扫。

为什么需要它：字符级模型里英文一个单词要连续选对好几个字母，
BPE 把 the/and/乾/无咎 这类高频串变成单个 token，
让模型的预测粒度从「字母」升到「子词」，是 README「下一步」清单第一条。

用法：
    tok = BPETokenizer.train(text, vocab_size=8000)
    ids = tok.encode("乾坤易之门也")
    text = tok.decode(ids)
"""
import heapq
import json
from collections import Counter, defaultdict
from typing import List


class BPETokenizer:
    def __init__(self, merges, vocab):
        self.merges = merges
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.itos = {i: t for t, i in vocab.items()}
        # rank 索引：编码时只需查相邻对的 rank，用堆取最小，避免扫描全部规则
        self._rank = {pair: i for i, pair in enumerate(merges)}
        self._merged = {pair[0] + pair[1]: pair for pair in merges}

    SPACE = "Ġ"   # 前导空格（GPT-2 同款思路）
    NEWLINE = "Ċ" # 换行符单独保留，不归一化成空格

    @classmethod
    def _split_words(cls, text):
        """按空白切词；空格→Ġ、换行→Ċ 作为 token 保留，decode 无损。"""
        words = []
        buf = []
        for ch in text:
            if ch == "\n":
                if buf:
                    words.append([cls.SPACE] + buf)
                    buf = []
                words.append([cls.NEWLINE])
            elif ch.isspace():
                if buf:
                    words.append([cls.SPACE] + buf)
                    buf = []
            else:
                buf.append(ch)
        if buf:
            words.append([cls.SPACE] + buf)
        return words

    @classmethod
    def train(cls, text: str, vocab_size: int = 8000) -> "BPETokenizer":
        chars = sorted(set(text) | {cls.SPACE, cls.NEWLINE})
        vocab = {ch: i for i, ch in enumerate(chars)}
        merges = []

        words = cls._split_words(text)
        word_freq = Counter(tuple(w) for w in words)

        # pair_freq[pair] = 加权频次；pair_words[pair] = 含该 pair 的 word 下标集合
        pair_freq = defaultdict(int)
        pair_words = defaultdict(set)
        word_list = list(word_freq.keys())
        freqs = [word_freq[w] for w in word_list]
        for wi, word in enumerate(word_list):
            for i in range(len(word) - 1):
                p = (word[i], word[i + 1])
                pair_freq[p] += freqs[wi]
                pair_words[p].add(wi)

        heap = [(-f, p) for p, f in pair_freq.items()]
        heapq.heapify(heap)

        target = vocab_size - len(vocab)
        while len(merges) < target and heap:
            negf, pair = heapq.heappop(heap)
            if -negf != pair_freq.get(pair, 0):
                continue  # 堆里的过期条目，跳过
            affected = pair_words.get(pair)
            if not affected:
                continue

            merged = pair[0] + pair[1]
            if merged not in vocab:
                vocab[merged] = len(vocab)
            merges.append(pair)

            for wi in list(affected):
                old = word_list[wi]
                f = freqs[wi]
                # 从旧 pair 的索引里摘掉这个词，并把更新后的频次推回堆
                for i in range(len(old) - 1):
                    op = (old[i], old[i + 1])
                    pair_freq[op] -= f
                    pair_words[op].discard(wi)
                    heapq.heappush(heap, (-pair_freq[op], op))

                # 应用合并
                new = []
                i = 0
                while i < len(old):
                    if i < len(old) - 1 and (old[i], old[i + 1]) == pair:
                        new.append(merged)
                        i += 2
                    else:
                        new.append(old[i])
                        i += 1
                new = tuple(new)
                word_list[wi] = new

                # 把新 pair 登记进索引，推回堆
                for i in range(len(new) - 1):
                    np_ = (new[i], new[i + 1])
                    pair_freq[np_] += f
                    pair_words[np_].add(wi)
                    heapq.heappush(heap, (-pair_freq[np_], np_))

        return cls(merges, vocab)

    def _encode_word(self, word):
        """高效编码单个词：用堆维护相邻对，每轮只合并 rank 最小的对。"""
        if len(word) < 2:
            return list(word)
        cur = list(word)
        # positions[i] = cur[i] 与 cur[i+1] 这对在原 merges 里的 rank
        heap = []
        for i in range(len(cur) - 1):
            r = self._rank.get((cur[i], cur[i + 1]))
            if r is not None:
                heapq.heappush(heap, (r, i))
        while heap:
            r, i = heapq.heappop(heap)
            if i + 1 >= len(cur):
                continue
            pair = (cur[i], cur[i + 1])
            if self._rank.get(pair) != r:
                continue  # 过期条目
            merged = cur[i] + cur[i + 1]
            cur[i:i + 2] = [merged]
            # 合并影响 i-1 和 i 两个相邻对，重新入堆
            for j in (i - 1, i):
                if 0 <= j < len(cur) - 1:
                    nr = self._rank.get((cur[j], cur[j + 1]))
                    if nr is not None:
                        heapq.heappush(heap, (nr, j))
        return cur

    def encode(self, s: str) -> List[int]:
        pieces = []
        for word in self._split_words(s):
            pieces.extend(self._encode_word(word))
        return [self.vocab[p] for p in pieces if p in self.vocab]

    def decode(self, ids: List[int]) -> str:
        s = "".join(self.itos.get(i, "") for i in ids)
        return s.replace(self.SPACE, " ").replace(self.NEWLINE, "\n")

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": self.merges, "vocab": self.vocab}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls([tuple(m) for m in d["merges"]], d["vocab"])


if __name__ == "__main__":
    import sys
    text = open(sys.argv[1] if len(sys.argv) > 1 else "data/input.txt", encoding="utf-8").read()
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    tok = BPETokenizer.train(text, vocab_size=size)
    print(f"词表大小: {tok.vocab_size}, 合并规则数: {len(tok.merges)}")
    for s in ["乾元亨利貞", "To be, or not to be", "初九：潛龍勿用"]:
        ids = tok.encode(s)
        print(f"{s!r} -> {len(ids)} tokens -> {tok.decode(ids)!r}")
