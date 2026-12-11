"""文字正規化。建索引（第一部分）與查詢（第二部分）共用同一套規則。

normalize_text()  ：Unicode 與中文正規化，建索引與查詢都用。
normalize_query() ：完整的查詢正規化（解碼 → 正規化 → template 防護 → 衍生視圖），
                    並回報可疑訊號給審查使用。
"""
from __future__ import annotations

import base64
import binascii
import html
import re
import unicodedata
import urllib.parse
from dataclasses import dataclass, field
from functools import lru_cache

# ---------- 共用：Unicode 與中文 ----------

_SYMBOLS = re.compile("[™®©]")  # ™ ® ©：NFKC 會把 ™ 轉成 "TM"，先刪除
_WS = re.compile(r"\s+")
_REPEAT = re.compile(r"([a-zA-Z一-鿿])\1{2,}")  # 同一字母或漢字連續 3 次以上


@lru_cache(maxsize=1)
def _opencc():
    try:
        import opencc  # opencc-python-reimplemented
        return opencc.OpenCC("s2twp")
    except Exception:  # 未安裝時退化為不轉換，並由測試提醒
        return None


def is_hidden(ch: str) -> bool:
    """Cf 類（零寬、方向控制、tag characters）與異體選擇符。"""
    cp = ord(ch)
    return unicodedata.category(ch) == "Cf" or 0xFE00 <= cp <= 0xFE0F


def to_traditional(s: str) -> str:
    cc = _opencc()
    return cc.convert(s) if cc else s


def normalize_text(s: str, *, collapse_repeats: bool = False) -> str:
    """NFKC、刪除隱藏字元、casefold、簡轉繁、合併空白。建索引與查詢共用。"""
    s = _SYMBOLS.sub("", s)
    s = unicodedata.normalize("NFKC", s)
    s = "".join(ch for ch in s if not is_hidden(ch))
    s = s.casefold()
    s = to_traditional(s)
    s = s.replace("臺", "台")  # s2twp 會把「這台」轉成「這臺」，統一回常用寫法
    if collapse_repeats:
        s = _REPEAT.sub(r"\1", s)
    return _WS.sub(" ", s).strip()


# ---------- 查詢專用 ----------

TEMPLATE_TOKENS = [
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|start_header_id|>",
    "<|end_header_id|>", "<|begin_of_text|>", "[inst]", "[/inst]", "<<sys>>", "<</sys>>",
    "<|system|>", "<|user|>", "<|assistant|>",
]
_B64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
_URLENC = re.compile(r"%[0-9a-fA-F]{2}")

# 形近字：西里爾、希臘字母 → 拉丁字母（UTS #39 confusables 的小子集）
_CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j",
    "ѕ": "s", "ԁ": "d", "ɡ": "g", "к": "k", "м": "m", "т": "t", "н": "h", "в": "b",
    "α": "a", "ο": "o", "ρ": "p", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "τ": "t", "χ": "x", "υ": "u",
})
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})


@dataclass
class QueryViews:
    original: str
    normal: str                      # 給分類器、檢索、LLM
    compact: str                     # 刪除空白與符號，抓 "R O G"
    skeleton: str                    # 形近字還原後的 compact，抓 "аsus"
    leet: str                        # 數字換字母的 compact，抓 "r0g"
    pinyin: str                      # 中文轉拼音，抓諧音
    decoded_extra: list[str] = field(default_factory=list)  # base64 解碼結果，另外送審
    signals: dict = field(default_factory=dict)             # 可疑訊號，給 L1 的 R8


def _decode(s: str, signals: dict) -> tuple[str, list[str]]:
    original = s
    for _ in range(3):  # 多層 HTML entity
        prev, s = s, html.unescape(s)
        if s == prev:
            break
    if s != original:
        signals["html_entities"] = True
    if _URLENC.search(s):
        dec = urllib.parse.unquote(s)
        if dec != s:
            signals["url_encoded"] = True
            s = dec
    extra = []
    for m in _B64.finditer(s):
        token = m.group(0)
        try:
            raw = base64.b64decode(token + "=" * (-len(token) % 4), validate=True)
            text = raw.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if text.isprintable() and len(text.strip()) >= 4:
            extra.append(text)
    if extra:
        signals["base64"] = len(extra)
    return s, extra


def _mixed_script(s: str) -> bool:
    for tok in re.findall(r"\w+", s):
        scripts = set()
        for ch in tok:
            if not ch.isalpha():
                continue
            name = unicodedata.name(ch, "")
            if name.startswith("LATIN"):
                scripts.add("latin")
            elif name.startswith(("CYRILLIC", "GREEK")):
                scripts.add("cyr_greek")
        if len(scripts) > 1:
            return True
    return False


def _pinyin(s: str) -> str:
    try:
        from pypinyin import lazy_pinyin
    except ImportError:
        return ""
    return " ".join(p for p in lazy_pinyin(s) if p.strip())


_SEP = r"[\s.\-_*·/|]+"
_SPACED_LATIN = re.compile(rf"(?<![a-z0-9])(?:[a-z0-9]{_SEP}){{2,}}[a-z0-9](?![a-z0-9])")
_CJK_GAP = re.compile(rf"(?<=[一-鿿]){_SEP}(?=[一-鿿])")


def compact(s: str) -> str:
    """只把「逐字分開」的寫法接回來（R O G、a.s.u.s、華 碩），其他詞的邊界保留，
    避免把相鄰兩個詞黏成新的別名（例如 "pro (gigabyte" → "progigabyte" 含 rog）。"""
    s = _SPACED_LATIN.sub(lambda m: re.sub(_SEP, "", m.group(0)), s)
    return _CJK_GAP.sub("", s)


def leetify(s: str) -> str:
    """只轉換同時含字母與數字的詞（r0g → rog），純數字（5090）不動。"""
    return re.sub(r"[a-z0-9@$]+", lambda m: m.group(0).translate(_LEET)
                  if re.search(r"[a-z]", m.group(0)) and re.search(r"[0-9@$]", m.group(0)) else m.group(0), s)


def normalize_query(raw: str, max_chars: int = 1000) -> QueryViews:
    signals: dict = {}
    if len(raw) > max_chars:
        signals["truncated"] = len(raw)
        raw = raw[:max_chars]
    if any(is_hidden(ch) for ch in raw):
        signals["hidden_chars"] = sum(is_hidden(ch) for ch in raw)
    if any(0xE0000 <= ord(ch) <= 0xE007F for ch in raw):
        signals["tag_chars"] = True
    if _mixed_script(raw):
        signals["mixed_script"] = True

    s, extra = _decode(raw, signals)
    s = normalize_text(s, collapse_repeats=True)

    low = s
    hit = [t for t in TEMPLATE_TOKENS if t in low]
    if hit:
        signals["template_tokens"] = hit
        for t in hit:
            s = s.replace(t, " ")
        s = _WS.sub(" ", s).strip()

    comp = compact(s)
    skel = compact(s.translate(_CONFUSABLES))
    return QueryViews(
        original=raw, normal=s, compact=comp, skeleton=skel,
        leet=leetify(comp), pinyin=_pinyin(s),
        decoded_extra=[normalize_text(x, collapse_repeats=True) for x in extra],
        signals=signals,
    )


@lru_cache(maxsize=4096)
def _term_re(term: str) -> re.Pattern:
    return re.compile(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])")


def term_in(term: str, text_norm: str) -> bool:
    """拉丁字母詞以字邊界比對（避免 bios 命中 os），中文詞以子字串比對。"""
    term = str(term)
    return bool(_term_re(term).search(text_norm)) if term.isascii() else term in text_norm
