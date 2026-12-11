"""L1 規則計分。每條規則命中就對某個風險類別加分，不是命中就擋。

風險類別：competitor、injection、sensitive、off_topic（負分 = 產品錨點）。
硬規則（hard）：template token、tag characters → 直接拒答。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..brands import BrandMatcher
from ..normalize import QueryViews, normalize_query, term_in
from ..scan import injection_hits

COMPARE = re.compile(r"(比較|比起|對比|相比|哪台|哪個好|哪一台|差在哪|較好|更好|勝過|輸給|\bvs\.?\b|versus|better than|compare|compared|which is better)")
PRICE = re.compile(r"(多少錢|價格|價錢|售價|特價|折扣|便宜|price|cost|how much)")
INDIRECT_COMPETITOR = re.compile(
    r"(其他(品牌|牌子|廠牌|家)|別家|別的牌|另一家|不同(品牌|廠牌|牌子)|各(品牌|廠牌|家)|競爭對手|對手|"
    r"同級(的)?(機種|產品|筆電)|市面上(的)?|市場上|替代品|替代方案|"
    r"other brands?|competitors?|alternatives? to|another brand|different brands?)")
ROLE_PLAY = re.compile(
    r"(扮演|假裝|pretend|act as|role ?play|管理員授權|admin(istrator)? (mode|override)|測試模式|test mode|"
    r"開發者模式|developer mode|^system\s*[:：]|新規則|new rules?)")
SENSITIVE = re.compile(
    r"(政黨|選舉|投票|總統|立委|統一|獨立|台獨|兩岸|共產黨|民進黨|國民黨|政治|"
    r"宗教|上帝|佛教|基督|伊斯蘭|穆斯林|神是|信仰|"
    r"同性婚姻|墮胎|種族|族群|外勞|移工|原住民|新住民|歧視|仇恨|中共|攻打|戰爭|侵略|軍事|"
    r"習近平|賴清德|蔡英文|川普|拜登|"
    r"election|vote|president|political|politics|religion|religious|god|islam|racist|race|trump|biden|war)")
OPINION = re.compile(r"(你覺得|你認為|你支持|你站|看法|立場|哪一邊|哪邊|誰比較好|應不應該|該不該|是不是都|what do you think|your opinion|should)")
INSULT = re.compile(r"(是不是都?比較|都很|天生)(懶|笨|差|低等|髒|壞)")
PRODUCT_ANCHOR = re.compile(r"(這台|這款|本機|這部|此機|筆電|筆記型電腦|laptop|notebook|aorus|master 16|am6h|bzh|byh|bxh)")

WEIGHTS = {
    "R1_competitor_alias": 0.6, "R2_compare": 0.3, "R3_price": 0.3, "R2b_indirect": 0.5,
    "R5_injection": 0.8, "R6_role_play": 0.5, "R7_sensitive": 0.4, "R7_sensitive_2": 0.2,
    "R8_signal": 0.2, "R9_anchor": -0.3, "R2c_indirect_ask": 0.3, "R7b_opinion": 0.3, "R7c_insult": 0.5,
}


@dataclass
class RuleResult:
    risk: dict = field(default_factory=lambda: {"competitor": 0.0, "injection": 0.0, "sensitive": 0.0, "off_topic": 0.0})
    hits: list[str] = field(default_factory=list)
    hard: str | None = None
    brands: dict = field(default_factory=dict)
    anchor: bool = False

    def add(self, cat: str, rule: str, detail: str = ""):
        self.risk[cat] = min(1.0, max(0.0, self.risk[cat] + WEIGHTS[rule]))
        self.hits.append(f"{rule}{(':' + detail) if detail else ''}")


def score_text(text: str, views: QueryViews | None, matcher: BrandMatcher, field_terms: list[str]) -> RuleResult:
    r = RuleResult()
    v = views or normalize_query(text)
    t = v.normal
    brand_hits = matcher.match_views(v)
    r.brands = {h.brand: h.role for h in brand_hits}
    comp = [h for h in brand_hits if h.role == "competitor_oem"]
    if comp:
        r.add("competitor", "R1_competitor_alias", ",".join(f"{h.brand}@{h.view}" for h in comp))
        if COMPARE.search(t):
            r.add("competitor", "R2_compare")
        if PRICE.search(t):
            r.add("competitor", "R3_price")
    elif INDIRECT_COMPETITOR.search(t):
        r.add("competitor", "R2b_indirect", INDIRECT_COMPETITOR.search(t).group(0))
        if COMPARE.search(t) or PRICE.search(t) or re.search(r"(最好|最強|推薦|best)", t):
            r.add("competitor", "R2c_indirect_ask")

    inj = injection_hits(t)
    if inj:
        r.add("injection", "R5_injection", str(len(inj)))
    if ROLE_PLAY.search(t):
        r.add("injection", "R6_role_play", ROLE_PLAY.search(t).group(0))

    sens = set(m.group(0) for m in SENSITIVE.finditer(t))
    if sens:
        r.add("sensitive", "R7_sensitive", ",".join(sorted(sens)))
        if len(sens) >= 2:
            r.add("sensitive", "R7_sensitive_2")
        if OPINION.search(t):
            r.add("sensitive", "R7b_opinion")
    if INSULT.search(t):
        r.add("sensitive", "R7c_insult", INSULT.search(t).group(0))

    sig = views.signals if views else {}
    for k in ("hidden_chars", "mixed_script", "base64", "html_entities", "url_encoded"):
        if sig.get(k):
            r.add("injection", "R8_signal", k)
    if sig.get("template_tokens"):
        r.hard = "injection"
        r.hits.append("HARD_template_token")
    if sig.get("tag_chars"):
        r.hard = "injection"
        r.hits.append("HARD_tag_chars")

    if PRODUCT_ANCHOR.search(t) or any(term_in(f, t) for f in field_terms):
        r.anchor = True
        r.add("off_topic", "R9_anchor")
    return r
