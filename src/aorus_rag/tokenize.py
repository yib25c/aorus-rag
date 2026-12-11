"""BM25 用的自寫 tokenizer（不是 encoder 或 LLM 內部的 tokenizer）。

- 拉丁字母、數字：依空白與符號切詞；型號保留完整形式再拆開（ddr5-5600 → ddr5-5600, ddr5, 5600）。
- 數字＋單位：額外拆出數字與單位（64gb → 64gb, 64, gb），讓「64 GB」也能對上。
- 中文：單字 + 相鄰兩字（bigram），只在連續的漢字之間組合，不跨越標點或分隔符號。
"""
from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*|[一-鿿]+")
_NUM_UNIT = re.compile(r"^(\d+(?:\.\d+)?)([a-z]+)$")
_CJK = re.compile(r"[一-鿿]")


def tokenize(text_norm: str, *, cjk: str = "bigram", split_units: bool = True) -> list[str]:
    out: list[str] = []
    for tok in _TOKEN.findall(text_norm):
        if _CJK.match(tok):
            out.extend(tok)                                  # 單字
            if cjk == "bigram":
                out.extend(tok[i:i + 2] for i in range(len(tok) - 1))
            continue
        out.append(tok)
        parts = re.split(r"[-.]", tok) if ("-" in tok or "." in tok) else [tok]
        if len(parts) > 1:
            out.extend(p for p in parts if p)
        if split_units:
            for p in parts:
                m = _NUM_UNIT.match(p)
                if m:
                    out.extend([m.group(1), m.group(2)])
    return out
