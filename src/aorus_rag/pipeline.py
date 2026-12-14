"""完整線上流程：輸入審查 → 檢索 → 生成 → 輸出防護，並寫入稽核紀錄。"""
from __future__ import annotations

import numpy as np

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .brands import BrandMatcher
from .config import Settings
from .encoder import Encoder, make_encoder
from .generate import Backend, build_messages, make_backend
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
            from .normalize import normalize_query, term_in
            v = normalize_query(query)
            scope = {"product_id": self.s.policy["product"]["id"], "allowed_source_types": [], "field_keys": [],
                     "sku_hint": None}
            fields = [fk for fk, terms in self.s.synonyms["fields"].items() if any(term_in(t, v.normal) for t in terms)]
            scope["field_keys"], qnorm, qvec = fields, v.normal, None

        r = self.retriever.search(qnorm, scope, qvec)
        audit["retrieval"] = r.audit
        timing["retrieval_ms"] = r.audit["latency_ms"]
        if r.no_answer:
            text = self.replies["no_answer"]
            timing["ttft_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            yield text
            yield finish(text, "no_answer", "no_answer")
            return

        messages = build_messages(self.s.policy["system_prompt"], r.context, query)
        og = OutputGuard(self.matcher, r.context, enabled=self.s.build["moderation"].get("output", True))
        t_gen = time.perf_counter()
        sent, raw = [], []
        for delta in self.backend.stream(messages):
            if "llm_first_token_ms" not in timing:
                timing["llm_first_token_ms"] = round((time.perf_counter() - t0) * 1000, 2)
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
