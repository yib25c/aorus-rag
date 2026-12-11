"""品牌別名比對。建索引（品牌標註）、輸入審查（L1 R1/R4）、輸出防護共用。"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .normalize import QueryViews, compact, normalize_query, normalize_text


@dataclass
class BrandHit:
    brand: str
    role: str
    alias: str
    view: str   # 命中的視圖：normal / compact / skeleton / leet / pinyin


class BrandMatcher:
    def __init__(self, aliases_cfg: dict):
        self.entries: list[tuple[str, str, str, re.Pattern | None, str]] = []
        self.pinyin_entries: list[tuple[str, str, str, str]] = []
        for brand, info in aliases_cfg["brands"].items():
            role = info["role"]
            for a in info["aliases"]:
                a_norm = normalize_text(str(a))
                latin = a_norm.isascii()
                pat = re.compile(rf"(?<![a-z0-9]){re.escape(a_norm)}(?![a-z0-9])") if latin else None
                self.entries.append((brand, role, a_norm, pat, compact(a_norm)))
            for zh in info.get("pinyin", []) or []:
                py = normalize_query(zh).pinyin
                if py:
                    self.pinyin_entries.append((brand, role, zh, py))

    def match_text(self, text_norm: str) -> list[BrandHit]:
        """建索引用：只看正規化後文字（含字邊界）。"""
        hits = {}
        for brand, role, a, pat, _ in self.entries:
            ok = pat.search(text_norm) if pat else a in text_norm
            if ok and brand not in hits:
                hits[brand] = BrandHit(brand, role, a, "normal")
        return list(hits.values())

    def match_views(self, v: QueryViews) -> list[BrandHit]:
        """查詢與輸出用：依序比對各衍生視圖（全部保留字邊界），抓偽裝過的寫法。"""
        hits = {h.brand: h for h in self.match_text(v.normal)}
        for view_name in ("compact", "skeleton", "leet"):
            view = getattr(v, view_name)
            if view == v.normal:
                continue
            for h in self.match_text(view):
                hits.setdefault(h.brand, BrandHit(h.brand, h.role, h.alias, view_name))
        if v.pinyin:
            padded = f" {v.pinyin} "
            for brand, role, zh, py in self.pinyin_entries:
                if brand not in hits and f" {py} " in padded:
                    hits[brand] = BrandHit(brand, role, zh, "pinyin")
        return list(hits.values())


def roles(hits: list[BrandHit]) -> dict[str, str]:
    return {h.brand: h.role for h in hits}
