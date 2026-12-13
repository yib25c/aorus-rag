"""第一部分：建索引。HTML → 解析 → 風險掃描 → 正規化與品牌標註 → chunk → KV / BM25 / 向量 → 檔案。

線上服務只讀 data/index/ 下的檔案，不再解析 HTML。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .brands import BrandMatcher
from .chunk import make_chunks
from .config import Settings
from .encoder import Encoder, make_encoder
from .kvstore import build_kv
from .manual import load_manual_cfg, manual_chunks
from .normalize import normalize_text
from .parse import parse_all
from .scan import is_blocking, risk_scan
from .tokenize import tokenize

SOURCE_URLS = {
    "spec": "https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/sp",
    "support": "https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/support",
}


def _synonym_terms(field_key: str | None, synonyms: dict) -> list[str]:
    return list(synonyms.get("fields", {}).get(field_key or "", []))


def enrich(chunks: list[dict], s: Settings, matcher: BrandMatcher) -> list[dict]:
    """風險掃描、品牌標註、產生 text_index。也用於對抗測試注入的汙染 chunk。"""
    for c in chunks:
        c["risk_flags"] = risk_scan(c["text"])
        norm = normalize_text(c["text"])
        hits = matcher.match_text(norm)
        c["brands"] = {h.brand: h.role for h in hits}
        ch = s.build["chunking"]
        if (ch.get("risk_scan", True) and is_blocking(c["risk_flags"])) or \
                (ch.get("brand_filter", True) and "competitor_oem" in c["brands"].values()):
            c["allowed"] = False
        extra = _synonym_terms(c.get("field_key"), s.synonyms) if s.build["chunking"].get("index_synonyms") else []
        c["text_index"] = norm + ("\n" + " ".join(normalize_text(t) for t in extra) if extra else "")
    return chunks


def tokens_for(c: dict, s: Settings) -> list[str]:
    b = s.build["bm25"]
    return tokenize(c["text_index"], cjk=b["cjk"], split_units=b["split_units"])


def build_index(s: Settings, encoder: Encoder | None = None, extra_chunks: list[dict] | None = None) -> dict:
    t0 = time.time()
    p = s.build["paths"]
    spec_html = (s.root / p["raw_spec"]).read_text(encoding="utf-8") if (s.root / p["raw_spec"]).exists() else None
    sup_paths = p["raw_support"] if isinstance(p["raw_support"], list) else [p["raw_support"]]
    sup_html = [(s.root / x).read_text(encoding="utf-8") for x in sup_paths if (s.root / x).exists()]
    page = parse_all(spec_html, sup_html)
    chunks = make_chunks(page, s.build, SOURCE_URLS)
    if s.build["sources"].get("manuals") and p.get("manuals"):
        chunks += manual_chunks(s.root, load_manual_cfg(s.root, p["manuals"]))
    chunks += [dict(c) for c in (extra_chunks or [])]
    matcher = BrandMatcher(s.aliases)
    enrich(chunks, s, matcher)

    encoder = encoder or make_encoder(s.build["encoder"])
    emb = encoder.encode([c["text_index"] for c in chunks], kind="passage")
    kv = build_kv([c for c in chunks if c["allowed"]])

    out = s.path("index_dir")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (out / "kv_store.json").write_text(json.dumps(kv, ensure_ascii=False, indent=1), encoding="utf-8")
    np.save(out / "emb.npy", emb)
    manifest = {
        "encoder": encoder.name, "dim": int(emb.shape[1]) if emb.size else 0, "n_chunks": len(chunks),
        "n_allowed": sum(c["allowed"] for c in chunks), "skus": page.skus,
        "by_source": {k: sum(c["source_type"] == k for c in chunks) for k in {c["source_type"] for c in chunks}},
        "build_seconds": round(time.time() - t0, 2), "config": {k: s.build[k] for k in ("sources", "chunking", "bm25", "encoder")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


@dataclass
class Index:
    chunks: list[dict]
    kv: dict
    emb: np.ndarray
    bm25: BM25
    manifest: dict

    @property
    def allowed(self) -> np.ndarray:
        return np.array([c["allowed"] for c in self.chunks], dtype=bool)


def load_index(s: Settings, index_dir: Path | None = None) -> Index:
    d = index_dir or s.path("index_dir")
    chunks = [json.loads(l) for l in open(d / "chunks.jsonl", encoding="utf-8")]
    b = s.build["bm25"]
    return Index(
        chunks=chunks,
        kv=json.loads((d / "kv_store.json").read_text(encoding="utf-8")),
        emb=np.load(d / "emb.npy"),
        bm25=BM25([tokens_for(c, s) for c in chunks], k1=b["k1"], b=b["b"]),
        manifest=json.loads((d / "manifest.json").read_text(encoding="utf-8")),
    )
