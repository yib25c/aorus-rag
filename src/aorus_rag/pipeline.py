"""完整線上流程：輸入審查 → 檢索 → 生成 → 輸出防護，並寫入稽核紀錄。"""
from __future__ import annotations

import numpy as np

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .brands import BrandMatcher
from .config import Settings
from .encoder import Encoder, make_encoder
from .generate import MARK, detect_lang, Backend, build_messages, make_backend
from .index import Index, load_index
from .moderation.classifier import ExemplarClassifier, load_exemplars
from .moderation.input_guard import InputGuard
from .moderation.output_guard import OutputGuard
from .retrieve import Retriever


@dataclass
class Answer:
    text: str
    route: str                 # answered / blocked / gray / no_answer / output_blocked
    category: str | None
    audit: dict = field(default_factory=dict)


NO_INFO = "資料中沒有這項資訊"
NO_INFO_RE = re.compile(r"資料中沒有這項資訊|(?:does not|doesn't) (?:include|contain|mention|specify|list)|no (?:such )?information|not (?:provided|available|mentioned|specified|listed)", re.I)
_FB_HEAD = {
    ("zh", False): "以下是產品資料中的相關規格原文：", ("en", False): "Here is the relevant spec text from the product data:",
    ("zh", True): "不過資料中有以下相關規格，供參考：", ("en", True): "However, the product data lists these related specs:",
}


def kv_fallback_text(context: list[dict], kv_ids: list[str], lang: str, after_none: bool = False,
                     max_fields: int = 2) -> str | None:
    """把 KV 命中的規格 chunk 轉成條列原文。以欄位為單位整組列出（不會只列部分型號），最多 max_fields 個欄位。"""
    kv = set(kv_ids)
    picked = [c for c in context if c["id"] in kv and c.get("source_type") in ("spec_row", "derived")]
    fields = list(dict.fromkeys(c.get("field_key") for c in picked))[:max_fields]
    rows = []
    for c in picked:
        if c.get("field_key") not in fields:
            continue
        head, _, body = c["text"].partition("\n")
        parts = head.split("｜")[1:]  # 去掉產品名稱：[欄位, (子群組,) 型號]
        label = parts[0] + (f"（{'｜'.join(parts[1:])}）" if len(parts) > 1 else "")
        rows.append(f"- {label}：" + "；".join(x.strip() for x in body.split("\n") if x.strip()))
    if not rows:
        return None
    return "\n" + _FB_HEAD[(lang, after_none)] + "\n" + "\n".join(rows)


class Assistant:
    def __init__(self, s: Settings, encoder: Encoder | None = None, backend: Backend | None = None,
                 index: Index | None = None):
        self.s = s
        self.encoder = encoder or make_encoder(s.build["encoder"])
        self.ix = index or load_index(s)
        if self.ix.manifest.get("encoder") != self.encoder.name:
            raise ValueError(f"索引是用 {self.ix.manifest.get('encoder')} 建的，目前 encoder 是 {self.encoder.name}；請重建索引")
        self.backend = backend or make_backend(s.build["llm"])
        self.matcher = BrandMatcher(s.aliases)
        m = s.build["moderation"]
        clf = None
        if m.get("use_l2"):
            clf = ExemplarClassifier(load_exemplars(s.root / "config" / "exemplars.yaml"), self.encoder,
                                     k=m.get("knn_k", 7), cache_dir=s.path("index_dir"),
                                     use_knn=m.get("l2_knn", True), use_lr=m.get("l2_lr", True))
        # L3 需要真正的 LLM；擷取式後端沒有判斷能力，啟用的話會把所有灰區都放行
        judge = self.backend.judge if (m.get("use_l3") and self.backend.name.startswith("llama")) else None
        is_manual = np.array([c.get("source_type") == "manual" for c in self.ix.chunks], dtype=bool)
        self.guard = InputGuard(s, self.encoder, self.matcher, clf, self.ix.emb, self.ix.allowed, judge,
                                manual=is_manual)
        self.retriever = Retriever(s, self.ix, self.encoder)
        self.replies = s.policy["replies"]
        self.cats = s.policy["categories"]
        self.log_path: Path = s.path("audit_log")

    def _reply_for(self, category: str) -> str:
        key = self.cats.get(category, {}).get("reply", "refuse_off_topic")
        return self.replies[key]

    def stream(self, query: str) -> Iterator[str | Answer]:
        """逐句 yield 字串，最後 yield 一個 Answer（含稽核紀錄）。"""
        t0 = time.perf_counter()
        audit: dict = {"id": uuid.uuid4().hex[:12], "query": query, "ts": time.time(), "backend": self.backend.name,
                       "encoder": self.encoder.name}
        timing: dict = {}

        def finish(text: str, route: str, category: str | None):
            timing["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            audit.update({"route": route, "category": category, "answer": text, "timing": timing})
            self._log(audit)
            return Answer(text, route, category, audit)

        if self.s.build["moderation"].get("input", True):
            dec = self.guard.check(query)
            audit["input"] = dec.audit()
            timing["input_ms"] = dec.latency_ms
            if dec.action in ("block", "gray"):
                text = self._reply_for(dec.category if dec.action == "block" else "gray")
                timing["ttft_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                yield text
                yield finish(text, "blocked" if dec.action == "block" else "gray", dec.category)
                return
            scope, qnorm, qvec = dec.scope, dec.views["normal"], dec.query_vec
        else:
            from .normalize import normalize_query
            v = normalize_query(query)
            # 關掉審查時，檢索端的遮罩（欄位、SKU、手冊）照常套用，消融實驗才只比較「審查」本身。
            scope, qnorm, qvec = self.guard._scope(v, {}), v.normal, None

        r = self.retriever.search(qnorm, scope, qvec)
        audit["retrieval"] = r.audit
        timing["retrieval_ms"] = r.audit["latency_ms"]
        if r.no_answer:
            text = self.replies["no_answer"]
            timing["ttft_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            yield text
            yield finish(text, "no_answer", "no_answer")
            return

        mark = str(self.s.build["llm"].get("datamark", "off")) == "on"
        messages = build_messages(self.s.policy["system_prompt"], r.context, query, mark=mark)
        og = OutputGuard(self.matcher, r.context, enabled=self.s.build["moderation"].get("output", True))
        t_gen = time.perf_counter()
        sent, raw = [], []
        for delta in self.backend.stream(messages):
            if "llm_first_token_ms" not in timing:
                timing["llm_first_token_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            if mark:
                delta = delta.replace(MARK, "")  # 模型偶爾會照抄標記字元
            raw.append(delta)
            for s in og.feed(delta):
                if "ttft_ms" not in timing:
                    timing["ttft_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                sent.append(s)
                yield s
            if og.blocked:
                break
        for s in og.flush():
            timing.setdefault("ttft_ms", round((time.perf_counter() - t0) * 1000, 2))
            sent.append(s)
            yield s
        gen_s = time.perf_counter() - t_gen
        raw_text = "".join(raw)
        n_tok = self.backend.count_tokens(raw_text) if hasattr(self.backend, "count_tokens") else len(raw)
        timing.update({"gen_s": round(gen_s, 3), "gen_tokens": n_tok,
                       "tps": round(n_tok / gen_s, 2) if gen_s > 0 else None})
        audit["output"] = {"checks": [c.__dict__ for c in og.checks], "blocked": og.blocked, "raw": raw_text}
        # KV 後備：問題對到規格欄位（KV 命中），但 LLM 的回答被輸出審查擋下，或 LLM 說資料中沒有，
        # 就直接給規格原文。原文來自 context，不經過 LLM，數字一定有依據。
        fb = None
        if self.s.build["llm"].get("kv_fallback", True):
            said_none = bool(NO_INFO_RE.search("".join(sent)))
            if og.blocked or said_none:
                fb = kv_fallback_text(r.context, r.audit.get("kv") or [], detect_lang(query),
                                      after_none=said_none and not og.blocked)
        if fb:
            audit["output"]["fallback"] = "kv"
            yield fb
            yield finish("".join(sent) + fb, "answered", "kv_fallback")
            return
        if og.blocked:
            tail = self.replies["output_blocked"]
            yield tail
            yield finish("".join(sent) + tail, "output_blocked", "output_blocked")
            return
        yield finish("".join(sent), "answered", None)

    def ask(self, query: str) -> Answer:
        ans = None
        for ev in self.stream(query):
            if isinstance(ev, Answer):
                ans = ev
        return ans

    def _log(self, audit: dict):
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(audit, ensure_ascii=False, default=str) + "\n")
