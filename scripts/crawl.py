"""抓取官網頁面快照到 data/raw/。只抓白名單內的 URL。

技嘉官網部分分頁（驅動程式、常見問題）是在瀏覽器端動態載入的，requests 抓不到；
這些內容請用瀏覽器開啟對應分頁後「另存網頁（完整）」放到 data/raw/。
"""
from __future__ import annotations

import sys
from pathlib import Path

ALLOW = {
    "spec_tw.html": "https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/sp",
    "support_tw.html": "https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/support",
}


def main(out_dir: str = "data/raw"):
    import requests

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, url in ALLOW.items():
        r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0 (aorus-local-rag research)"})
        r.raise_for_status()
        (out / name).write_text(r.text, encoding="utf-8")
        print(f"{url} → {out / name} ({len(r.text):,} chars)")


if __name__ == "__main__":
    main(*sys.argv[1:])
