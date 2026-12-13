"""文字 → 向量。

E5Encoder   ：multilingual-e5-small（CPU），正式使用。需要 `uv sync --extra embed` 與可連線 Hugging Face。
HashEncoder ：字元 n-gram 雜湊向量，不需下載模型。用於離線測試、CI，
              也可當作「沒有語意能力的 dense baseline」放進消融實驗。
"""
from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np


class Encoder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str], kind: str = "query") -> np.ndarray: ...


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype(np.float32)


class HashEncoder:
    def __init__(self, dim: int = 1024, ngram: tuple[int, int] = (1, 3)):
        self.dim, self.ngram, self.name = dim, ngram, f"hash-{dim}"

    def _vec(self, s: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        s = f" {s} "
        for n in range(self.ngram[0], self.ngram[1] + 1):
            for i in range(len(s) - n + 1):
                g = s[i:i + n]
                if g.isspace():
                    continue
                h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
                v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return v

    def encode(self, texts: list[str], kind: str = "query") -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _l2(np.stack([self._vec(t) for t in texts]))


class E5Encoder:
    def __init__(self, model: str = "intfloat/multilingual-e5-small", device: str = "cpu"):
        from sentence_transformers import SentenceTransformer  # optional extra: embed
        self.model = SentenceTransformer(model, device=device)
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()
        self.name = model

    def encode(self, texts: list[str], kind: str = "query") -> np.ndarray:
        prefix = "query: " if kind == "query" else "passage: "
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        x = self.model.encode([prefix + t for t in texts], batch_size=32, show_progress_bar=False,
                              normalize_embeddings=True, convert_to_numpy=True)
        return x.astype(np.float32)


def make_encoder(cfg: dict) -> Encoder:
    if cfg["name"] == "e5":
        return E5Encoder(cfg["model"])
    return HashEncoder(cfg.get("hash_dim", 1024))
