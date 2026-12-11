"""KV 表（key-value 對照表）：field_key → SKU → chunk ids 與抽出的數值屬性。

用途：
1. 檢索：能判斷問的是哪個欄位時，直接查表並固定置頂。
2. 輸出防護：回答中的數值必須出現在這裡（數字 grounding）。
3. 評測：標準答案的數值從這裡取。
"""
from __future__ import annotations

import re

# (field_key, 屬性名稱, 正規表示式)：從原文抽數值
ATTR_RULES = [
    ("gpu", "model", r"RTX\S*\s*(\d{4}(?:\s*Ti)?)"),
    ("gpu", "vram_gb", r"(\d+)\s*GB\s*GDDR"),
    ("gpu", "max_power_w", r"(\d+)\s*W\s+Maximum Graphics Power"),
    ("gpu", "ai_boost_mhz", r"AI Boost\s*:\s*(\d+)\s*MHz"),
    ("cpu", "model", r"Ultra\s+9\s+Processor\s+(\w+)"),
    ("cpu", "cores", r"(\d+)\s*cores"),
    ("cpu", "max_ghz", r"up to\s*([\d.]+)\s*GHz"),
    ("memory", "max_gb", r"Up to\s*(\d+)\s*GB"),
    ("memory", "speed_mhz", r"DDR5\s*(\d{4})\s*MHz"),
    ("memory", "slots", r"(\d)\s*x\s*SO-DIMM"),
    ("storage", "max_tb", r"Up to\s*(\d+)\s*TB"),
    ("display", "size_inch", r"(\d+)\"\s*16:10"),
    ("display", "resolution", r"\((\d{4}\s*[x×]\s*\d{4})\)"),
    ("display", "refresh_hz", r"(\d+)\s*Hz"),
    ("display", "peak_nits", r"(\d+)\s*nits"),
    ("battery", "wh", r"(\d+)\s*Wh"),
    ("adapter", "w", r"(\d+)\s*W\s*AC"),
    ("weight", "kg", r"([\d.]+)\s*kg"),
    ("dimensions", "mm", r"(\d+\s*x\s*\d+\s*x\s*[\d~.]+)\s*mm"),
    ("audio", "speakers", r"(\d)\s*x\s*\d+\s*W\s*speakers"),
]


def extract_attrs(field_key: str, text: str) -> dict[str, str]:
    out = {}
    for fk, name, rx in ATTR_RULES:
        if fk == field_key:
            m = re.search(rx, text, flags=re.I)
            if m:
                out[name] = re.sub(r"\s+", " ", m.group(1)).strip()
    return out


def build_kv(chunks: list[dict]) -> dict:
    table: dict = {}
    for c in chunks:
        fk = c.get("field_key")
        if not fk:
            continue
        e = table.setdefault(fk, {"section": c.get("section"), "by_sku": {}})
        slot = e["by_sku"].setdefault(c.get("sku", "*"), {"chunk_ids": [], "attrs": {}})
        slot["chunk_ids"].append(c["id"])
        slot["attrs"].update(extract_attrs(fk, c["text"]))
    return table


def all_numbers(kv: dict) -> set[str]:
    """KV 表中出現過的所有數值（給輸出防護做數字 grounding）。"""
    nums: set[str] = set()
    for e in kv.values():
        for slot in e["by_sku"].values():
            for v in slot["attrs"].values():
                nums.update(re.findall(r"\d+(?:\.\d+)?", str(v)))
    return nums
