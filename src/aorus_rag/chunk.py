"""結構化記錄 → chunk。

規則：
- 規格：一個欄位一個 chunk；有子群組（以冒號結尾的行，如 Left Side:）再拆開。
- 第一行標頭：產品｜欄位｜子群組｜SKU（SKU 同時寫代號與 GPU）。
- 註腳附在最後，寫成「註：…」。
- 另外產生「型號差異總覽」（source_type=derived），完全由解析結果組成。
- 特色：依標題分段，過短的段落併入下一段，過長的依句號再切。
- 下載：每個類別（使用手冊、BIOS）一個 chunk。
"""
from __future__ import annotations

import re

from .parse import ParsedPage

PRODUCT = "AORUS MASTER 16 AM6H"
PRODUCT_ID = "aorus-master-16-am6h"


def _gpu_label(rec_lines: list[str]) -> str:
    m = re.search(r"RTX\S*\s*(\d{4}(?:\s*Ti)?)", " ".join(rec_lines))
    return f"RTX {m.group(1)}" if m else ""


def _split_groups(lines: list[str]) -> list[tuple[str | None, list[str]]]:
    groups, cur, head = [], [], None
    for l in lines:
        if l.endswith(":") and len(l) < 30:
            if cur:
                groups.append((head, cur))
            head, cur = l[:-1].strip(), []
        else:
            cur.append(l)
    if cur:
        groups.append((head, cur))
    return groups


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts = re.split(r"(?<=[。！？!?])\s*", text)
    out, cur = [], ""
    for p in parts:
        if cur and len(cur) + len(p) > max_chars:
            out.append(cur)
            cur = ""
        cur += p
    if cur:
        out.append(cur)
    return out


def _chunk(cid, text, **meta) -> dict:
    base = dict(id=cid, text=text, product_id=PRODUCT_ID, field_key=None, sku="*", section=None,
                subgroup=None, source_type=None, source_url=None, allowed=True, risk_flags=[], brands={})
    base.update(meta)
    return base


def make_chunks(page: ParsedPage, cfg: dict, urls: dict | None = None) -> list[dict]:
    urls = urls or {}
    ch_cfg = cfg["chunking"]
    out: list[dict] = []
    gpu_by_sku = {r.sku: _gpu_label(r.lines) for r in page.spec if r.field_key == "gpu"}

    if cfg["sources"].get("spec"):
        for r in page.spec:
            for head, lines in _split_groups(r.lines):
                sku_lbl = "全部型號" if r.sku == "*" else f"{r.sku}（{gpu_by_sku.get(r.sku, '')}）"
                path = [PRODUCT, r.section] + ([head] if head else []) + [sku_lbl]
                body = "\n".join(lines)
                if r.footnotes and ch_cfg.get("footnotes") == "append":
                    body += "\n註：" + "；".join(f.lstrip("* ").strip() for f in r.footnotes)
                text = ("｜".join(path) + "\n" + body) if ch_cfg.get("header", True) else body
                sub = f":{head.lower().replace(' ', '_')}" if head else ""
                out.append(_chunk(f"spec:{r.field_key}{sub}:{r.sku}", text, field_key=r.field_key, sku=r.sku,
                                  section=r.section, subgroup=head, source_type="spec_row",
                                  source_url=urls.get("spec")))
        if ch_cfg.get("sku_overview") and len(gpu_by_sku) > 1:
            gpu = [r for r in page.spec if r.field_key == "gpu"]
            lines = [f"{r.sku}（{gpu_by_sku[r.sku]}）：" + "、".join(l.rstrip("*") for l in r.lines[:3]) for r in gpu]
            text = f"{PRODUCT}｜型號差異總覽\n共有 {len(gpu)} 個型號，只有顯示晶片不同，其餘規格相同。\n" + "\n".join(lines)
            out.append(_chunk("derived:sku_overview", text, field_key="sku_overview", section="型號",
                              source_type="derived", source_url=urls.get("spec")))

    if cfg["sources"].get("features"):
        max_chars = ch_cfg.get("feature_max_chars", 450)
        pending = ""
        for i, b in enumerate(page.features):
            body = " ".join(b.lines)
            if len(body) < 40 and not b.heading:  # 過短（例如只有區段名稱）→ 併入下一段
                pending = (pending + " " + body).strip()
                continue
            title = " ".join(x for x in [pending, b.heading] if x).strip() or b.section_id
            pending = ""
            for j, part in enumerate(_split_long(body, max_chars)):
                text = f"{PRODUCT}｜特色｜{title}\n{part}" if ch_cfg.get("header", True) else part
                out.append(_chunk(f"feature:{b.section_id}:{i}:{j}", text, section=title,
                                  source_type="feature", source_url=urls.get("support")))

    if cfg["sources"].get("downloads"):
        cats: dict[str, list[str]] = {}
        for row in page.downloads:
            cats.setdefault(row.category, []).append("；".join(f"{k}：{v}" for k, v in row.cells.items()))
        fk = {"BIOS": "bios", "使用手冊": "manual", "公用程式": "utility"}
        for cat, rows in cats.items():
            text = f"{PRODUCT}｜支援與下載｜{cat}（依日期由新到舊）\n" + "\n".join(rows)
            out.append(_chunk(f"download:{fk.get(cat, cat)}", text, field_key=fk.get(cat), section=cat,
                              source_type="download", source_url=urls.get("support")))
    return out
