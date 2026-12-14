"""第三部分前半：範圍控制 → 三路檢索 → RRF 融合與整理 → 無答案判斷。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .config import Settings
from .index import Index, tokens_for
from .tokenize import tokenize

# 計算「查詢詞覆蓋率」時忽略的功能詞（不影響 BM25 計分本身）
STOP = set("這 台 這台 的 嗎 是 有 了 呢 吧 啊 請 問 請問 多 少 多少 什 麼 什麼 可 以 可以 支 援 支援 如 何 如何 怎 怎麼 "
           "幾 哪 一 個 嗎 我 你 他 它 會 能 要 想 the a an is are does do what how which can of for to it this".split())


@dataclass
class Retrieval:
    context: list[dict]
    no_answer: bool
    audit: dict = field(default_factory=dict)


def build_mask(ix: Index, scope: dict, use_sku: bool = True) -> tuple[np.ndarray, list[dict]]:
    """預過濾：不合格的 chunk 從頭到尾不參與計分。回傳 mask 與被排除的原因。"""
    mask = np.ones(len(ix.chunks), dtype=bool)
    removed = []
    allowed_types = set(scope.get("allowed_source_types") or [])
    sku = scope.get("sku_hint") if use_sku else None
    for i, c in enumerate(ix.chunks):
        reason = None
        if not c.get("allowed", True):
            reason = "not_allowed:" + ",".join(c.get("risk_flags") or []) + (
                ",competitor" if "competitor_oem" in (c.get("brands") or {}).values() else "")
        elif c.get("product_id") != scope.get("product_id"):
            reason = "other_product"
        elif allowed_types and c.get("source_type") not in allowed_types:
            reason = "source_type"
        elif sku and c.get("sku") not in ("*", sku):
            reason = f"sku!={sku}"
        if reason:
            mask[i] = False
            removed.append({"id": c["id"], "reason": reason})
    return mask, removed


def rrf(rank_lists: list[list[int]], k: int = 60) -> dict[int, float]:
    score: dict[int, float] = {}
    for ranks in rank_lists:
        for r, idx in enumerate(ranks):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + r + 1)
    return score


class Retriever:
    def __init__(self, s: Settings, ix: Index, encoder):
        self.s, self.ix, self.encoder = s, ix, encoder
        self.cfg = s.build["retrieval"]
        self.enc_key = "hash" if encoder.name.startswith("hash") else "e5"
        self.id2i = {c["id"]: i for i, c in enumerate(ix.chunks)}

    def coverage(self, q_tokens: list[str], doc_ids: list[int]) -> float:
        """查詢內容詞在前幾名文件中出現的 idf 加權比例（0 = 完全沒對上）。
        取「單字／拉丁詞覆蓋率」與「雙字詞覆蓋率」的平均：只看單字太寬鬆（「保固」的「保」會在「確保」命中），
        只看雙字詞又會被跨詞碎片拉低。雙字詞只計不含功能詞的組合。"""
        idf = self.ix.bm25.idf
        unk = max(idf.values()) if idf else 1.0
        cjk2 = lambda t: len(t) == 2 and all("\u4e00" <= ch <= "\u9fff" for ch in t)
        uni = [t for t in dict.fromkeys(q_tokens) if t not in STOP and not cjk2(t)]
        bi = [t for t in dict.fromkeys(q_tokens) if cjk2(t) and not (set(t) & STOP)]
        if not doc_ids or not (uni or bi):
            return 0.0

        def cov(terms, tf):
            if not terms:
                return None
            return sum(idf.get(t, unk) for t in terms if t in tf) / sum(idf.get(t, unk) for t in terms)

        best = 0.0
        for i in doc_ids:
            tf = self.ix.bm25.tf[i]
            parts = [c for c in (cov(uni, tf), cov(bi, tf)) if c is not None]
            best = max(best, sum(parts) / len(parts))
        return best

    def kv_lookup(self, scope: dict, mask: np.ndarray) -> list[int]:
        out = []
        for fk in scope.get("field_keys") or []:
            entry = self.ix.kv.get(fk)
            if not entry:
                continue
            for sku, slot in entry["by_sku"].items():
                for cid in slot["chunk_ids"]:
                    i = self.id2i.get(cid)
                    if i is not None and mask[i] and i not in out:
                        out.append(i)
        return out

    def _adaptive_cut(self, final: list[int], kv_hits: list[int], sims, dense_top: float, audit: dict,
                      scope: dict | None = None) -> list[int]:
        """自適應 top-k：固定 k=4 時，大部分規格題只有 1 個欄位相關，其餘是雜訊（context precision 約 38%）。
        - kv  ：KV 命中時，只留 KV chunk ＋ kv_extra 個其他結果；沒命中照舊。
        - gap ：保留 dense 分數與第一名差距在 delta 以內的結果（RRF 分數太平，不適合當截斷依據）；KV chunk 一律保留。
        兩種模式都至少保留 min_k 個。"""
        a = self.cfg.get("adaptive_k") or {}
        mode = a.get("mode", "off")
        if mode == "off" or not final:
            return final
        min_k = a.get("min_k", 2)
        kv = set(kv_hits)
        if mode == "kv":
            # 只截純規格題：問題提到軟體/設定（手冊參與檢索）時，KV 欄位可能只是碰巧對到（g02 電池、g07 鏡頭），答案在手冊
            if not kv or "manual" in ((scope or {}).get("allowed_source_types") or []):
                return final
            extra = [i for i in final if i not in kv][: a.get("kv_extra", 1)]
            out = [i for i in final if i in kv] + extra
        elif mode == "gap" and sims is not None:
            delta = a.get("gap_delta", {}).get(self.enc_key, 0.03)
            out = [i for i in final if i in kv or (np.isfinite(sims[i]) and sims[i] >= dense_top - delta)]
        else:
            return final
        for i in final:  # 補到 min_k
            if len(out) >= min_k:
                break
            if i not in out:
                out.append(i)
        out = [i for i in final if i in set(out)]  # 保持原本順序
        audit["adaptive_k"] = {"mode": mode, "before": len(final), "after": len(out)}
        return out

    def search(self, query_norm: str, scope: dict, query_vec: np.ndarray | None = None) -> Retrieval:
        t0 = time.perf_counter()
        cfg = self.cfg
        mask, removed = build_mask(self.ix, scope, use_sku=cfg.get("sku_mask", True))
        top_k, audit = cfg["top_k"], {"masked_out": removed}
        rank_lists, kv_hits = [], []

        if cfg.get("use_kv", True):
            kv_hits = self.kv_lookup(scope, mask)
            audit["kv"] = [self.ix.chunks[i]["id"] for i in kv_hits]

        bm25_top, coverage = 0.0, 0.0
        b = self.s.build["bm25"]
        q_tokens = tokenize(query_norm, cjk=b["cjk"], split_units=b["split_units"])
        if cfg.get("use_bm25", True):
            sc = self.ix.bm25.scores(q_tokens, mask)
            order = [int(i) for i in np.argsort(-sc) if np.isfinite(sc[i]) and sc[i] > 0][: top_k * 3]
            rank_lists.append(order)
            bm25_top = float(sc[order[0]]) if order else 0.0
            coverage = self.coverage(q_tokens, order[:3])
            audit["bm25"] = [(self.ix.chunks[i]["id"], round(float(sc[i]), 3)) for i in order[:top_k]]

        dense_top, dense_sims = 0.0, None
        if cfg.get("use_dense", True):
            q = query_vec if query_vec is not None else self.encoder.encode([query_norm], kind="query")[0]
            sims = self.ix.emb @ q
            sims[~mask] = -np.inf
            order = [int(i) for i in np.argsort(-sims) if np.isfinite(sims[i])][: top_k * 3]
            rank_lists.append(order)
            dense_top = float(sims[order[0]]) if order else 0.0
            dense_sims = sims
            audit["dense"] = [(self.ix.chunks[i]["id"], round(float(sims[i]), 3)) for i in order[:top_k]]

        fused = rrf(rank_lists, cfg.get("rrf_k", 60))
        ranked = sorted(fused, key=lambda i: -fused[i])
        final: list[int] = []
        if cfg.get("kv_pin", True):
            final += kv_hits
        for i in ranked:
            if i not in final:
                final.append(i)
        final = final[: max(top_k, len(kv_hits))]
        final = self._adaptive_cut(final, kv_hits, dense_sims, dense_top, audit, scope)
        assert all(mask[i] for i in final), "mask 外的 chunk 進入 context（程式錯誤）"

        na = cfg["no_answer"]
        no_answer = (not kv_hits) and dense_top < na["dense_min"][self.enc_key] and coverage < (na["coverage_min"][self.enc_key] if isinstance(na["coverage_min"], dict) else na["coverage_min"])

        # 後處理：依 token 預算（以字元近似）截斷；同欄位的 chunk 保持相鄰
        budget, ctx, used = cfg.get("context_char_budget", 1800), [], 0
        for i in final:
            c = self.ix.chunks[i]
            if used + len(c["text"]) > budget and ctx:
                break
            ctx.append(c)
            used += len(c["text"])
        audit.update({"rrf": [(self.ix.chunks[i]["id"], round(fused.get(i, 0.0), 5)) for i in ranked[:top_k]],
                      "final": [c["id"] for c in ctx], "bm25_top": round(bm25_top, 3), "coverage": round(coverage, 3),
                      "dense_top": round(dense_top, 3), "no_answer": no_answer,
                      "latency_ms": round((time.perf_counter() - t0) * 1000, 2)})
        return Retrieval(context=ctx, no_answer=no_answer, audit=audit)
