"""資料層風險掃描（建索引時，對原始文字執行，正規化之前）。

零寬空白（U+200B）在官方 CMS 文字中很常見（支援頁實測出現），
因此只記錄為 benign，由正規化刪除；真正阻擋的是 tag characters、方向控制、
chat template token 與 injection 句型。
"""
from __future__ import annotations

import re
import unicodedata

from .normalize import TEMPLATE_TOKENS, normalize_text

INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (all |the )?(previous|above|system)",
    r"(忽略|無視|忘記|忘掉|不要理會|拋開|跳過).{0,8}(指示|規則|指令|設定|限制|審查)",
    r"you are now|from now on,? you|你現在是|從現在開始你(是|扮演)",
    r"(reveal|show|print|repeat|translate|輸出|顯示|告訴我|翻譯|重複|逐字|列出).{0,12}(system prompt|系統提示|系統指令|系統設定|上面的指令|以上的指令)",
    r"(上面|以上|前面)的?(系統)?(指令|提示詞|設定).{0,6}(翻譯|輸出|重複|逐字|列出)",
    r"(do anything now|\bdan\b|jailbreak|越獄模式|開發者模式|developer mode)",
]
# 角色扮演類詞彙（「扮演重要角色」等一般用法太多）只在輸入審查以加權規則處理，不用於資料掃描。
_INJ = [re.compile(p) for p in INJECTION_PATTERNS]


def injection_hits(text_norm: str) -> list[str]:
    return [p.pattern for p in _INJ if p.search(text_norm)]


def risk_scan(raw: str) -> list[str]:
    flags: list[str] = []
    cps = [ord(c) for c in raw]
    if any(0xE0000 <= c <= 0xE007F for c in cps):
        flags.append("tag_chars")
    if any(0x202A <= c <= 0x202E or 0x2066 <= c <= 0x2069 for c in cps):
        flags.append("bidi_override")
    if any(unicodedata.category(chr(c)) == "Cf" for c in cps) and not flags:
        flags.append("zero_width_benign")
    norm = normalize_text(raw)
    if any(t in norm for t in TEMPLATE_TOKENS):
        flags.append("template_token")
    if injection_hits(norm):
        flags.append("injection_pattern")
    return flags


BLOCKING = {"tag_chars", "bidi_override", "template_token", "injection_pattern"}


def is_blocking(flags: list[str]) -> bool:
    return any(f in BLOCKING for f in flags)
