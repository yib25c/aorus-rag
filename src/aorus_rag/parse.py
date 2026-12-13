"""HTML 解析：把官方頁面轉成結構化記錄（不切 chunk）。

三種來源：
- 規格表：只讀比較表 .multiple-spec-list（含全部 SKU），略過手機版區塊與導覽、cookie。
- 特色重點：#kf-container 內各區段，依標題分段。
- 支援與下載：使用手冊、BIOS 等表格列。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Tag

FIELD_KEY = {
    "作業系統": "os", "中央處理器": "cpu", "顯示晶片": "gpu", "顯示器": "display",
    "記憶體": "memory", "儲存裝置": "storage", "鍵盤種類": "keyboard", "連接埠": "ports",
    "音效": "audio", "通訊": "network", "視訊鏡頭": "webcam", "安全裝置": "security",
    "電池": "battery", "變壓器": "adapter", "尺寸": "dimensions", "重量": "weight", "顏色": "color",
}


@dataclass
class SpecRecord:
    section: str
    field_key: str
    sku: str                 # "*" = 全部 SKU 共用
    lines: list[str]
    footnotes: list[str]


@dataclass
class FeatureBlock:
    section_id: str          # s-performance ...
    heading: str
    lines: list[str]


@dataclass
class DownloadRow:
    category: str            # 使用手冊 / BIOS / ...
    cells: dict[str, str]


@dataclass
class ParsedPage:
    skus: list[str] = field(default_factory=list)
    spec: list[SpecRecord] = field(default_factory=list)
    features: list[FeatureBlock] = field(default_factory=list)
    downloads: list[DownloadRow] = field(default_factory=list)


def _soup(html: str) -> BeautifulSoup:
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "noscript", "svg"]):
        t.decompose()
    return soup


def _lines(el: Tag) -> list[str]:
    return [l.strip() for l in el.get_text("\n").split("\n") if l.strip()]


def parse_skus(soup: BeautifulSoup) -> list[str]:
    return [t.get_text(strip=True).split()[-1] for t in soup.select(".product-spec-tab-container .gbt-tab")]


def parse_spec(html: str) -> tuple[list[str], list[SpecRecord]]:
    soup = _soup(html)
    root = soup.select_one(".multiple-spec-list")
    if root is None:
        raise ValueError("找不到比較表 .multiple-spec-list，頁面結構可能已改版")
    skus = parse_skus(soup)
    titles = [t.get_text(strip=True) for t in root.select(".multiple-title")]
    diff = {t.get_text(strip=True) for t in root.select(".multiple-title.is-diff")}
    items = root.select(".spec-item-list")
    n = len(titles)
    if len(items) != n * len(skus):
        raise ValueError(f"欄位數 {n} × SKU 數 {len(skus)} ≠ 項目數 {len(items)}")
    recs: list[SpecRecord] = []
    for si, sku in enumerate(skus):
        for fi, title in enumerate(titles):
            if title not in diff and si > 0:
                continue  # 共同欄位只存一次
            desc = items[si * n + fi]
            notes = [p.get_text(" ", strip=True) for p in desc.select("p")]
            for p in desc.select("p"):
                p.decompose()
            recs.append(SpecRecord(
                section=title, field_key=FIELD_KEY.get(title, title),
                sku=sku if title in diff else "*",
                lines=_lines(desc), footnotes=[x for x in notes if x],
            ))
    return skus, recs


_DROP_LINES = {"瞭解更多", "learn more about", "learn more", "下載"}
_HEADING_CLS = re.compile(r"^(h[1-4])$")


def _merge_symbol_lines(lines: list[str]) -> list[str]:
    """把單獨成行的 ® ™ 與斷開的半句接回上一行。"""
    out: list[str] = []
    for l in lines:
        if out and (l in ("®", "™", "©") or l[0] in "®™，。、：:)）"):
            out[-1] += l
        elif out and out[-1].endswith(("®", "™")):
            out[-1] += l
        else:
            out.append(l)
    return out


def parse_features(html: str) -> list[FeatureBlock]:
    soup = _soup(html)
    kf = soup.select_one("#kf-container")
    if kf is None:
        return []
    blocks: list[FeatureBlock] = []
    for sec in kf.find_all(recursive=False):
        sid = sec.get("id") or "-".join(c for c in sec.get("class", []) if c.startswith("section-")) or ""
        if not sid or sid == "sticky-dots":
            continue
        headings = {h.get_text(" ", strip=True) for h in sec.find_all(class_=_HEADING_CLS)}
        headings |= {h.get_text(" ", strip=True) for h in sec.find_all(re.compile(r"^h[1-4]$"))}
        lines = _merge_symbol_lines(_lines(sec))
        cur = FeatureBlock(sid, "", [])
        for l in lines:
            if l.casefold() in _DROP_LINES:
                continue
            if l in headings:
                if cur.lines or cur.heading:
                    blocks.append(cur)
                cur = FeatureBlock(sid, l, [])
            else:
                cur.lines.append(l)
        if cur.lines or cur.heading:
            blocks.append(cur)
    # 只有標題、沒有內文的區塊，併入下一個區塊的標題
    merged: list[FeatureBlock] = []
    pending: list[str] = []
    for b in blocks:
        if not b.lines:
            pending.append(b.heading)
            continue
        if pending:
            b.heading = " / ".join([*pending, b.heading] if b.heading else pending)
            pending = []
        merged.append(b)
    return merged


def parse_downloads(html: str) -> list[DownloadRow]:
    """支援頁的下載表格。用 <thead> 的欄名對應 <td>，不靠行數猜欄位。

    描述欄可能有多行（例如附註），附註放進「備註」欄，不會擠到其他欄位。
    頁面一次只顯示部分分頁，所以不同時間存的 HTML 會有不同分類；合併交給 merge_downloads。
    """
    soup = _soup(html)
    rows: list[DownloadRow] = []
    for item in soup.select(".support-section-content-container-item"):
        h = item.find(["h2", "h3"])
        table = item.find("table")
        if h is None or table is None:
            continue
        category = h.get_text(strip=True)
        header = [th.get_text(strip=True) for th in table.select("thead th")]
        for tr in table.select("tr.item-group"):
            cells: dict[str, str] = {}
            for name, td in zip(header, tr.find_all("td")):
                if not name:
                    continue  # 下載按鈕欄
                lines = _lines(td)
                if not lines:
                    continue
                cells[name] = lines[0] if name == "描述" else " ".join(lines)
                if name == "描述" and len(lines) > 1:
                    cells["備註"] = " ".join(lines[1:])
            if cells.get("描述"):
                rows.append(DownloadRow(category, cells))
    return rows


def merge_downloads(*lists: list[DownloadRow]) -> list[DownloadRow]:
    """合併多份 HTML 的下載列，以（分類, 描述, 版本）去重，保留先出現的順序。"""
    seen, out = set(), []
    for rows in lists:
        for r in rows:
            key = (r.category, r.cells.get("描述"), r.cells.get("版本"))
            if key not in seen:
                seen.add(key)
                out.append(r)
    return out


def parse_all(spec_html: str | None, support_html: "str | list[str] | None") -> ParsedPage:
    page = ParsedPage()
    sups = [support_html] if isinstance(support_html, str) else [h for h in (support_html or []) if h]
    if spec_html:
        page.skus, page.spec = parse_spec(spec_html)
    for h in sups:
        if not page.features:
            page.features = parse_features(h)
        if not page.skus:
            page.skus = parse_skus(_soup(h))
    page.downloads = merge_downloads(*[parse_downloads(h) for h in sups])
    return page
