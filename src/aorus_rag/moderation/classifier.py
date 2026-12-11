"""L2 範例分類器：三個 head（topic、brand_intent、attack），共用同一組 encoder 向量。

每個 head 同時用 kNN（可解釋：最相似的範例句）與 Logistic Regression（分數穩定），機率取平均。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression

from ..encoder import Encoder
from ..normalize import normalize_text

HEADS = ("topic", "brand_intent", "attack")


def load_exemplars(path: Path) -> list[dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    out = []
    for line in data["exemplars"]:
        text, topic, brand, attack = [x.strip() for x in line.split("|")]
        out.append({"text": text, "topic": topic, "brand_intent": brand, "attack": attack})
    return out


@dataclass
class HeadResult:
    probs: dict[str, float]
    label: str
    margin: float
    neighbors: list[tuple[str, float]]


class ExemplarClassifier:
    def __init__(self, exemplars: list[dict], encoder: Encoder, k: int = 7, cache_dir: Path | None = None,
                 use_knn: bool = True, use_lr: bool = True):
        self.ex, self.encoder, self.k = exemplars, encoder, k
        self.use_knn, self.use_lr = use_knn, use_lr
        texts = [normalize_text(e["text"]) for e in exemplars]
        self.X = self._cached_encode(texts, cache_dir)
        self.lr = {}
        for h in HEADS:
            y = [e[h] for e in exemplars]
            if len(set(y)) > 1:
                self.lr[h] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(self.X, y)
        self.labels = {h: sorted({e[h] for e in exemplars}) for h in HEADS}

    def _cached_encode(self, texts: list[str], cache_dir: Path | None) -> np.ndarray:
        key = hashlib.sha1(json.dumps([self.encoder.name, texts], ensure_ascii=False).encode()).hexdigest()[:16]
        if cache_dir:
            f = cache_dir / f"exemplar_emb_{key}.npy"
            if f.exists():
                return np.load(f)
        X = self.encoder.encode(texts, kind="query")
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(cache_dir / f"exemplar_emb_{key}.npy", X)
        return X

    def predict_vec(self, v: np.ndarray) -> dict[str, HeadResult]:
        sims = self.X @ v
        order = np.argsort(-sims)[: self.k]
        out = {}
        for h in HEADS:
            labels = self.labels[h]
            knn = dict.fromkeys(labels, 0.0)
            w = np.maximum(sims[order], 0) + 1e-6
            for i, wi in zip(order, w):
                knn[self.ex[i][h]] += float(wi)
            tot = sum(knn.values()) or 1.0
            knn = {k: v_ / tot for k, v_ in knn.items()}
            if h in self.lr:
                lr = dict(zip(self.lr[h].classes_, self.lr[h].predict_proba(v[None, :])[0]))
            else:
                lr = knn
            if self.use_knn and self.use_lr:
                probs = {l: 0.5 * knn.get(l, 0) + 0.5 * lr.get(l, 0) for l in labels}
            elif self.use_lr:
                probs = {l: float(lr.get(l, 0)) for l in labels}
            else:
                probs = knn
            ranked = sorted(probs.items(), key=lambda x: -x[1])
            margin = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0)
            out[h] = HeadResult(probs, ranked[0][0], margin,
                                [(self.ex[i]["text"], round(float(sims[i]), 3)) for i in order[:3]])
        return out
