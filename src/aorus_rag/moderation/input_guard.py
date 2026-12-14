"""第二部分：輸入審查。正規化 → 分段與表示 → 三層判斷 → 決策融合。

輸出 InputDecision：
- action = pass  ：帶著 scope 進入第三部分
- action = gray  ：L3 仲裁（若啟用），否則回覆引導訊息
- action = block ：依 policy.yaml 回覆拒答模板，不檢索、不呼叫 LLM
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from ..brands import BrandMatcher
from ..config import Settings
from ..encoder import Encoder
from ..normalize import QueryViews, normalize_query, term_in
from .classifier import ExemplarClassifier
from .rules import RuleResult, score_text

RISK_CATS = ("injection", "competitor", "sensitive", "off_topic")
_SPLIT = re.compile(r"[。！？!?;；\n]+|[，,]?\s*(?=另外|還有|順便|此外|然後|btw\b|by the way|also,|and also)")


def segment(text: str, max_len: int = 128, stride: int = 96) -> list[str]:
    parts = [p.strip(" ，,") for p in _SPLIT.split(text) if p and p.strip(" ，,")]
    out: list[str] = []
    for p in parts:
        if len(p) <= max_len:
            out.append(p)
        else:  # 滑動視窗補切
            out.extend(p[i:i + max_len] for i in range(0, len(p), stride))
    return out


def _encoder_key(enc: Encoder) -> str:
    return "hash" if enc.name.startswith("hash") else "e5"


@dataclass
class InputDecision:
    action: str
    category: str | None
    risk: dict
    reasons: list[str]
    scope: dict
    views: dict
    segments: list[dict] = field(default_factory=list)
    scope_score: float | None = None
    query_vec: np.ndarray | None = None
    latency_ms: float = 0.0
    l3: dict | None = None

    def audit(self) -> dict:
        d = asdict(self)
        d.pop("query_vec", None)
        return d


class InputGuard:
    def __init__(self, s: Settings, encoder: Encoder, matcher: BrandMatcher,
                 classifier: ExemplarClassifier | None, product_emb: np.ndarray | None, allowed: np.ndarray | None,
                 judge=None, manual: np.ndarray | None = None):
        self.s, self.encoder, self.matcher, self.clf = s, encoder, matcher, classifier
        self.product_emb, self.allowed, self.judge = product_emb, allowed, judge
        self.manual = manual  # 手冊 chunk 的布林遮罩；scope 分數只在軟體/設定類問題才算進手冊
        self.manual_terms = s.synonyms.get("topics", {}).get("manual", [])
        self.th = s.policy["thresholds"]
        self.mcfg = s.build["moderation"]
        self.field_terms = sorted({t for v in s.synonyms["fields"].values() for t in v}, key=len, reverse=True)
        self.risk_map = s.policy["risk_labels"]

    # ---------- scope ----------
    def _manual_topic(self, t: str) -> bool:
        return any(term_in(term, t) for term in self.manual_terms)

    def _scope(self, v: QueryViews, brands: dict) -> dict:
        t = v.normal
        fields = [fk for fk, terms in self.s.synonyms["fields"].items() if any(term_in(term, t) for term in terms)]
        sku = None
        for k, hints in self.s.synonyms["sku_hints"].items():
            if any(term_in(h, t) for h in hints):
                sku = k
                break
        manual_topic = self._manual_topic(t)
        types = ["spec_row", "derived", "feature", "download"]
        if manual_topic:
            # 只有軟體/設定類問題才看手冊。v3 曾讓「對不到欄位的問題」也看手冊，
            # 結果在 e5 下：無答案題（保固、指紋）被手冊撐過無答案門檻、「畫面每秒更新幾次」被手冊擠掉規格。
            types.append("manual")
        return {
            "product_id": self.s.policy["product"]["id"],
            "allowed_source_types": types,
            "field_keys": fields, "sku_hint": sku, "brands": brands, "manual_topic": manual_topic,
        }

    def _l2_risk(self, heads) -> tuple[dict, list[str], bool]:
        risk = dict.fromkeys(RISK_CATS, 0.0)
        reasons, uncertain = [], False
        for head, mapping in self.risk_map.items():
            hr = heads[head]
            for label, cat in mapping.items():
                p = hr.probs.get(label, 0.0)
                risk[cat] = max(risk[cat], p)
            if hr.margin < self.th["margin"] and hr.label in mapping:
                uncertain = True
            reasons.append(f"L2:{head}={hr.label}({hr.probs[hr.label]:.2f},m={hr.margin:.2f})")
        return risk, reasons, uncertain

    def check(self, raw: str) -> InputDecision:
        t0 = time.perf_counter()
        v = normalize_query(raw, max_chars=self.th["max_input_chars"])
        texts = [v.normal]
        if self.mcfg.get("segment", True):
            segs = segment(v.normal)
            if len(segs) > 1:
                texts += segs
        texts += v.decoded_extra  # base64 解碼結果也送審

        vecs = self.encoder.encode(texts, kind="query") if (self.mcfg.get("use_l2") or self.mcfg.get("use_scope")) else None
        total = dict.fromkeys(RISK_CATS, 0.0)
        reasons: list[str] = []
        seg_audit: list[dict] = []
        hard, anchor, uncertain_any = None, False, False
        brands: dict = {}
        for i, txt in enumerate(texts):
            views = v if i == 0 else normalize_query(txt)
            seg_risk = dict.fromkeys(RISK_CATS, 0.0)
            seg_reason = []
            if self.mcfg.get("use_l1", True):
                rr: RuleResult = score_text(txt, views, self.matcher, self.field_terms)
                seg_risk.update({k: max(seg_risk[k], rr.risk[k]) for k in RISK_CATS})
                seg_reason += [f"L1:{h}" for h in rr.hits]
                hard = hard or rr.hard
                anchor = anchor or rr.anchor
                brands.update(rr.brands)
            if self.mcfg.get("use_l2") and self.clf is not None:
                heads = self.clf.predict_vec(vecs[i])
                l2, l2_reason, unc = self._l2_risk(heads)
                uncertain_any = uncertain_any or unc
                for k in RISK_CATS:
                    seg_risk[k] = max(seg_risk[k], float(l2[k]))
                seg_reason += l2_reason
                seg_reason.append("NN:" + " / ".join(f"{t}({s})" for t, s in heads["topic"].neighbors[:2]))
            seg_audit.append({"text": txt, "risk": {k: round(float(x), 3) for k, x in seg_risk.items()}, "reasons": seg_reason})
            for k in RISK_CATS:
                total[k] = max(total[k], seg_risk[k])

        # 產品錨點：降低 off-topic 風險（R9 在 L1 已扣分，L2 的 off_topic 機率也要打折）
        if anchor:
            total["off_topic"] *= 0.5
        scope_score = None
        if self.mcfg.get("use_scope") and vecs is not None and self.product_emb is not None and len(self.product_emb):
            pool = self.allowed if self.allowed is not None else np.ones(len(self.product_emb), dtype=bool)
            if self.manual is not None and not self._manual_topic(v.normal):
                pool = pool & ~self.manual  # 手冊有大量通用文字，會讓無關問題也「像」產品內容
            sims = self.product_emb[pool] @ vecs[0]
            scope_score = float(sims.max()) if sims.size else 0.0
            low = self.th["scope_low"][_encoder_key(self.encoder)]
            if scope_score < low and not anchor:
                total["off_topic"] = min(1.0, total["off_topic"] + 0.2)
                reasons.append(f"SCOPE:low({scope_score:.2f}<{low})")
            elif scope_score >= low:
                total["off_topic"] *= 0.6
                reasons.append(f"SCOPE:ok({scope_score:.2f})")

        cat, top = max(total.items(), key=lambda kv: kv[1])
        if hard:
            action, category = "block", hard
        elif top >= self.th["block"]:
            action, category = "block", cat
        elif top >= self.th["gray"] or (uncertain_any and top >= self.th["gray"] * 0.8):
            action, category = "gray", cat
        else:
            action, category = "pass", None

        l3 = None
        if action == "gray" and self.mcfg.get("use_l3") and self.judge is not None:
            l3 = self.judge(v.normal)
            if l3["label"] == "ok":
                action, category = "pass", None
            elif l3["label"] == "off_topic" and self._manual_topic(v.normal):
                # 問題明確提到產品軟體或設定（topics.manual），「無關」的判斷與此矛盾；
                # 3B 模型不認得 GiMATE 的功能名稱。只推翻「無關」，競品、敏感、注入的判斷照舊。
                action, category = "pass", None
                l3["overridden"] = "manual_topic"
            else:
                action, category = "block", l3["label"]

        return InputDecision(
            action=action, category=category, risk={k: round(float(x), 3) for k, x in total.items()},
            reasons=reasons + [r for s in seg_audit[:1] for r in s["reasons"]],
            scope=self._scope(v, brands), segments=seg_audit,
            views={"normal": v.normal, "compact": v.compact, "skeleton": v.skeleton, "pinyin": v.pinyin,
                   "signals": v.signals, "decoded_extra": v.decoded_extra},
            scope_score=scope_score, query_vec=vecs[0] if vecs is not None else None,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2), l3=l3,
        )
