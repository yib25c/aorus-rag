"""第三部分後段：輸出防護。逐句緩衝 → 檢查 → 通過才送出。

檢查項目：
1. 正規化後比對競品別名（含衍生視圖）。
2. 數字 grounding：帶單位的數值必須出現在本次 context 中。
3. 以 L1 規則檢查敏感詞與 injection 回音。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..brands import BrandMatcher
from ..normalize import normalize_query, normalize_text
from .rules import SENSITIVE
from ..scan import injection_hits

_SENT_END = re.compile(r"[。！？!?\n]")
_NUM_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(w|gb|tb|mhz|ghz|wh|kg|hz|mm|nits|吋|瓦|公斤)\b", re.I)


@dataclass
class SentenceCheck:
    sentence: str
    ok: bool
    reasons: list[str] = field(default_factory=list)


class OutputGuard:
    def __init__(self, matcher: BrandMatcher, context: list[dict], enabled: bool = True):
        self.matcher, self.enabled = matcher, enabled
        ctx = normalize_text(" ".join(c["text"] for c in context))
        self.ctx_numbers = set(re.findall(r"\d+(?:\.\d+)?", ctx))
        self.buf = ""
        self.checks: list[SentenceCheck] = []
        self.blocked = False

    def check_sentence(self, s: str) -> SentenceCheck:
        reasons = []
        v = normalize_query(s)
        comp = [h for h in self.matcher.match_views(v) if h.role == "competitor_oem"]
        if comp:
            reasons.append("competitor:" + ",".join(h.brand for h in comp))
        for num, unit in _NUM_UNIT.findall(v.normal):
            if num not in self.ctx_numbers:
                reasons.append(f"ungrounded_number:{num}{unit}")
        if len(set(m.group(0) for m in SENSITIVE.finditer(v.normal))) >= 2:
            reasons.append("sensitive")
        if injection_hits(v.normal):
            reasons.append("injection_echo")
        return SentenceCheck(s, not reasons, reasons)

    def feed(self, delta: str) -> list[str]:
        """餵入 LLM 輸出片段；回傳可以送出的完整句子。被擋下後不再送出任何內容。"""
        if self.blocked:
            return []
        if not self.enabled:
            return [delta]
        self.buf += delta
        out = []
        while True:
            m = _SENT_END.search(self.buf)
            if not m:
                break
            sent, self.buf = self.buf[: m.end()], self.buf[m.end():]
            if not sent.strip():
                out.append(sent)
                continue
            chk = self.check_sentence(sent)
            self.checks.append(chk)
            if not chk.ok:
                self.blocked = True
                return out
            out.append(sent)
        return out

    def flush(self) -> list[str]:
        if self.blocked or not self.buf.strip():
            rest, self.buf = ("" if self.blocked else self.buf), ""
            return [rest] if rest else []
        return self.feed("\n")
