"""几望 Gibbous —— 字符级 tokenizer。

最朴素的分词方式：把每个字符映射成一个整数。
LLM 本质是"语言模型"，字符级是理解它最干净的起点。
"""
from typing import List


class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, s: str) -> List[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos[i] for i in ids)
