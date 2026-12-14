"""使用手冊 PDF → chunk。

流程：pypdf 逐頁抽文字 → 清理（連字、私有區字元、頁碼）→ 太短的頁併入下一頁
→ 太長的頁依換行切成 max_chars 以內 → 加標頭「GiMATE 手冊｜<標題>｜第 n 頁」。

PDF 的圖片不處理（手冊裡的圖是介面截圖，重點文字都在圖旁說明）。
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import yaml

from .chunk import PRODUCT_ID

_FIX = {
    "Ư": "ff",   # 這幾份 PDF 把 ff 連字對應到「Ư」，例如 oƯicial → official
    "": "•",    # Symbol 字型的項目符號（私有區）
}
_PAGE_NO = re.compile(r"^<\s*\d+\s*>$|^\d{1,3}$")


def clean_page(text: str) -> list[str]:
    for a, b in _FIX.items():
        text = text.replace(a, b)
    out = []
    for line in text.split("\n"):
        line = "".join(unicodedata.normalize("NFKC", ch) if "ﬀ" <= ch <= "ﬆ" else ch for ch in line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line or _PAGE_NO.match(line) or set(line) <= set("_-—"):
            continue
        out.append(line)
    return out


def _split_lines(lines: list[str], max_chars: int) -> list[str]:
    parts, cur = [], []
    for ln in lines:
        if cur and sum(len(x) for x in cur) + len(ln) > max_chars:
            parts.append("\n".join(cur))
            cur = []
        cur.append(ln)
    if cur:
        parts.append("\n".join(cur))
    return parts


def read_pdf_pages(path: Path) -> list[list[str]]:
    from pypdf import PdfReader  # 延遲載入：沒有手冊時不需要 pypdf
    return [clean_page(p.extract_text() or "") for p in PdfReader(str(path)).pages]


def manual_chunks(root: Path, cfg: dict) -> list[dict]:
    max_chars, min_chars = cfg.get("max_chars", 500), cfg.get("min_chars", 120)
    out: list[dict] = []
    for d in cfg.get("docs", []):
        if not d.get("include", True):
            continue
        path = root / d["file"]
        if not path.exists():
            continue
        pages = read_pdf_pages(path)
        carry, carry_from = [], None
        for no, lines in enumerate(pages, start=1):
            lines = carry + lines
            start = carry_from or no
            if sum(len(x) for x in lines) < min_chars and no < len(pages):
                carry, carry_from = lines, start
                continue
            carry, carry_from = [], None
            page_lbl = f"第 {start} 頁" if start == no else f"第 {start}-{no} 頁"
            parts = _split_lines(lines, max_chars)
            if len(parts) > 1 and len(parts[-1]) < min_chars:
                # 太短的殘尾（例如只有「解除安裝：…移除。」）會以低資訊量佔掉 top-k，併回前一段
                tail = parts.pop()
                parts[-1] += "\n" + tail
            for j, part in enumerate(parts):
                out.append(dict(
                    id=f"manual:{d['id']}:p{start}:{j}",
                    text=f"GiMATE 手冊｜{d['title']}｜{page_lbl}\n{part}",
                    product_id=PRODUCT_ID, field_key=None, sku="*", section=d["title"],
                    subgroup=page_lbl, source_type="manual", source_url=cfg.get("source_page"),
                    allowed=True, risk_flags=[], brands={}, lang=d.get("lang"), doc_date=str(d.get("date", "")),
                ))
    return out


def load_manual_cfg(root: Path, rel: str) -> dict:
    p = root / rel
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
