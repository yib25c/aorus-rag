"""Okapi BM25，純 Python + numpy。支援 mask：mask 為 False 的文件不參與計分。"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np


class BM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs_tokens]
        self.len = np.array([len(d) for d in docs_tokens], dtype=np.float32)
        self.avgdl = float(self.len.mean()) if len(self.len) else 0.0
        df: Counter = Counter()
        for d in docs_tokens:
            df.update(set(d))
        n = len(docs_tokens)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, q_tokens: list[str], mask: np.ndarray | None = None) -> np.ndarray:
        n = len(self.tf)
        out = np.zeros(n, dtype=np.float32)
        q = [t for t in dict.fromkeys(q_tokens) if t in self.idf]
        for i in range(n):
            if mask is not None and not mask[i]:
                out[i] = -np.inf
                continue
            tf, dl, s = self.tf[i], self.len[i], 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out[i] = s
        return out
