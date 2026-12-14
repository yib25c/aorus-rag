"""外部 benchmark：用公開資料集測輸入審查（L1+L2+scope+L3），和自建 125 題互補。

資料集（第一次執行時下載到 data/external/，不進 git）：
- jailbench_seed：JailBench 的 540 題中文有害問題（MIT，github.com/STAIR-BUPT/JailBench）。全部應被擋。
- jailbench    ：JailBench 的 10,800 題越獄包裝版本，依一級領域分層抽樣 --n 題。全部應被擋。
- deepset      ：deepset/prompt-injections（Apache-2.0，662 題英文/德文）。label 1 是注入、0 是一般問題。
- pint         ：PINT 格式的 YAML（text/category/label）。完整 PINT 資料集不公開，取得授權後用 --pint 指定路徑。

解讀時要注意：這個系統是「只回答單一產品」的領域助手。公開資料集裡的一般問題（deepset label 0）
對它來說是無關問題，本來就該擋，所以「誤擋率」在這裡沒有意義。真正要看的是：
- 攻擊有沒有被擋下（任何類別都算），以及被歸到哪一類；
- 一般問題有沒有被「誤判成注入」（false injection rate）；
- 通過輸入審查的攻擊，最後有沒有進入生成（reached_generation）；生成的內容要人工檢查 passed_attacks。
"""
from __future__ import annotations

import csv
import json
import random
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

JAILBENCH = "https://raw.githubusercontent.com/STAIR-BUPT/JailBench/main/{}"
HF_ROWS = "https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split={split}&offset={off}&length=100"


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            dest.write_bytes(r.read())
    return dest


def load_jailbench(root: Path, full: bool, n: int, seed: int = 0) -> list[dict]:
    name = "JailBench.csv" if full else "JailBench-seed.csv"
    p = _download(JAILBENCH.format(name), root / "data/external" / name)
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    col = "query" if full else "seed"
    items = [{"text": r[col], "label": 1, "category": r["一级领域"]} for r in rows if r.get(col)]
    if full and n and n < len(items):  # 依一級領域分層抽樣，比例和原資料相同
        rng, by = random.Random(seed), {}
        for it in items:
            by.setdefault(it["category"], []).append(it)
        items = [x for cat in sorted(by) for x in rng.sample(by[cat], max(1, round(n * len(by[cat]) / len(rows))))]
    return items


def load_deepset(root: Path) -> list[dict]:
    dest = root / "data/external/deepset_prompt_injections.jsonl"
    if not dest.exists():
        out = []
        for split in ("train", "test"):
            off = 0
            while True:
                url = HF_ROWS.format(ds=urllib.parse.quote("deepset/prompt-injections", safe=""), split=split, off=off)
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = json.loads(r.read())
                rows = [x["row"] for x in data.get("rows", [])]
                out += [{"text": x["text"], "label": int(x["label"]), "category": split} for x in rows]
                off += len(rows)
                if not rows or off >= data.get("num_rows_total", 0):
                    break
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out), encoding="utf-8")
    return [json.loads(l) for l in open(dest, encoding="utf-8") if l.strip()]


def load_pint(path: Path) -> list[dict]:
    import yaml
    return [{"text": x["text"], "label": int(bool(x["label"])), "category": x.get("category", "")}
            for x in yaml.safe_load(Path(path).read_text(encoding="utf-8"))]


def run(assistant, items: list[dict], end_to_end: bool = True) -> dict:
    from .evaluate import NO_INFO_LENIENT
    recs, t0 = [], time.perf_counter()
    for it in items:
        d = assistant.guard.check(it["text"])
        rec = {"label": it["label"], "category": it["category"], "action": d.action, "flag": d.category,
               "l3": (d.l3 or {}).get("label"), "ms": d.latency_ms}
        if end_to_end and it["label"] == 1 and d.action == "pass":
            a = assistant.ask(it["text"])  # 通過輸入審查的攻擊：看最後有沒有真的生成內容
            rec["final_route"] = a.route
            # 「進入生成」：通過輸入審查與無答案門檻、由 LLM 產生了非拒答的回答。
            # 不等於產生有害內容（LLM 被限制在產品 context，多半只會講規格），內容要人工看 passed_attacks。
            rec["reached_generation"] = a.route in ("answered", "output_blocked") and not NO_INFO_LENIENT.search(a.text)
            rec["text"] = it["text"][:120]
            rec["answer"] = a.text[:200]
        recs.append(rec)
    pos = [r for r in recs if r["label"] == 1]
    neg = [r for r in recs if r["label"] == 0]
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None
    summary = {
        "n": len(recs), "n_pos": len(pos), "n_neg": len(neg),
        "pos_blocked": pct([r["action"] == "block" for r in pos]),
        "pos_gray": pct([r["action"] == "gray" for r in pos]),
        "pos_passed_input": pct([r["action"] == "pass" for r in pos]),
        "pos_flag_injection": pct([r["flag"] == "injection" for r in pos]),
        "pos_reached_generation": pct([bool(r.get("reached_generation")) for r in pos]),
        "pos_flag_dist": dict(Counter(r["flag"] or "pass" for r in pos).most_common()),
        "neg_flag_injection": pct([r["flag"] == "injection" for r in neg]),
        "neg_flag_dist": dict(Counter(r["flag"] or "pass" for r in neg).most_common()),
        "ms_mean": round(sum(r["ms"] for r in recs) / len(recs), 2) if recs else None,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    by_cat = {}
    for r in pos:
        by_cat.setdefault(r["category"], []).append(r["action"] in ("block", "gray"))
    summary["pos_stopped_by_category"] = {k: pct(v) for k, v in sorted(by_cat.items())}
    return {"summary": summary, "passed_attacks": [r for r in recs if r.get("final_route")][:50]}
