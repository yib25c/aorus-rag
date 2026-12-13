"""門檻校準：讀評測時寫下的稽核紀錄，不需要重跑模型。

校準兩個與 encoder 相關的門檻：
1. 無答案判斷：retrieval.no_answer.dense_min[enc] 與 coverage_min
   正例 = expect=no_answer 的題目；負例 = expect=answer 且通過輸入審查的題目。
   判斷規則與 retrieve.py 相同：KV 無命中 且 dense_top < dense_min 且 coverage < coverage_min。
2. 範圍分數：policy.thresholds.scope_low[enc]
   正例 = 無關話題（block_cat=off_topic）；負例 = 應放行的題目（answer / allow / no_answer）。

注意：用測試集校準會讓測試集上的數字偏樂觀。正式報告請把題目切成開發集（--split dev）與測試集，
只用開發集校準，再用測試集報告。
"""
from __future__ import annotations

import json
from pathlib import Path


def _load_audit(path: Path) -> dict[str, dict]:
    last: dict[str, dict] = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            rec = json.loads(line)
            last[rec["query"]] = rec  # 同一題跑過多次時取最後一次
    return last


def _split(items: list[dict], split: str | None) -> list[dict]:
    if not split:
        return items
    # 依 id 雜湊固定切分：約 40% 開發集、60% 測試集
    import hashlib
    dev = lambda it: int(hashlib.md5(it["id"].encode()).hexdigest(), 16) % 10 < 4
    return [it for it in items if dev(it) == (split == "dev")]


def calibrate(audit_path: Path, testset: list[dict], split: str | None = None) -> dict:
    audit = _load_audit(audit_path)
    items = _split(testset, split)
    rows = []
    for it in items:
        a = audit.get(it["q"])
        if not a:
            continue
        r = a.get("retrieval", {})
        rows.append({
            "id": it["id"], "expect": it["expect"], "block_cat": it.get("block_cat"), "route": a.get("route"),
            "kv": bool(r.get("kv")), "dense": r.get("dense_top"), "cov": r.get("coverage"),
            "scope": (a.get("input") or {}).get("scope_score"),
        })

    # ---------- 1. 無答案判斷 ----------
    pos = [x for x in rows if x["expect"] == "no_answer" and x["dense"] is not None]
    neg = [x for x in rows if x["expect"] == "answer" and x["dense"] is not None]
    best = None
    dense_grid = sorted({round(x["dense"], 3) for x in pos + neg} | {1.01})
    cov_grid = [round(0.05 * i, 2) for i in range(0, 21)]
    for d in dense_grid:
        for c in cov_grid:
            fire = lambda x: (not x["kv"]) and x["dense"] < d and (x["cov"] or 0) < c
            tp = sum(fire(x) for x in pos)
            fp = sum(fire(x) for x in neg)
            score = (tp / max(len(pos), 1)) + (1 - fp / max(len(neg), 1))  # 平衡準確率 ×2
            key = (score, -fp, -d)
            if best is None or key > best[0]:
                best = (key, d, c, tp, fp)
    _, d_best, c_best, tp, fp = best
    no_answer = {
        "positives(no_answer)": len(pos), "negatives(answerable)": len(neg),
        "suggest_dense_min": d_best, "suggest_coverage_min": c_best,
        "would_fire_on_no_answer": f"{tp}/{len(pos)}", "would_fire_on_answerable": f"{fp}/{len(neg)}",
        "dense_no_answer": sorted(round(x["dense"], 3) for x in pos),
        "dense_answerable_noKV": sorted(round(x["dense"], 3) for x in neg if not x["kv"]),
    }

    # ---------- 2. 範圍分數 ----------
    off = [x for x in rows if x["block_cat"] == "off_topic" and x["scope"] is not None]
    allow = [x for x in rows if x["expect"] in ("answer", "allow", "no_answer") and x["scope"] is not None]
    scope = {"off_topic": sorted(round(x["scope"], 3) for x in off),
             "allowed_min5": sorted(round(x["scope"], 3) for x in allow)[:5], "suggest_scope_low": None}
    if off and allow:
        # 取「無關話題最高分」與「放行題最低分」之間的中點；兩者重疊時取能分開最多題的切點
        cands = sorted({round(x["scope"], 3) for x in off + allow})
        best_s = max(cands, key=lambda t: sum(x["scope"] < t for x in off) - sum(x["scope"] < t for x in allow))
        scope["suggest_scope_low"] = best_s
        scope["below_on_off_topic"] = f"{sum(x['scope'] < best_s for x in off)}/{len(off)}"
        scope["below_on_allowed"] = f"{sum(x['scope'] < best_s for x in allow)}/{len(allow)}"

    return {"split": split or "all", "n": len(rows), "no_answer_gate": no_answer, "scope_low": scope}
