"""RAG 品質指標：從 eval 的逐題結果（results/*.json）離線計算，不需要重跑模型。

指標分三組，對應文獻中常見的切法（RAGAS / RAGChecker 把檢索與生成分開評）：

檢索
- recall@k、MRR：gold chunk 有沒有進 context、排第幾（eval 已有，這裡沿用）。
- context precision：context 中「與 gold 相符」的 chunk 比例。recall 高但 precision 低，代表 context 混了很多雜訊。
- manual leakage：規格題（gold 不是手冊）的 context 裡出現手冊 chunk 的比例。用來監控手冊遮罩。

生成
- answer accuracy：must 字串比對（eval 已有）。
- numeric groundedness：回答中「數字＋單位」全部出現在 context 的比例。是幻覺的低成本代理指標，
  比 RAGAS 的 faithfulness 粗，但不需要 LLM 評審，也能在 4GB 的機器上跑。
- false abstention：可回答的題目，檢索已命中 gold，生成端卻說「資料中沒有」的比例（純生成端的失誤）。
- language match：英文問題用英文回答的比例（只看 LLM 的回答，不含 KV 後備附上的原文）。
- kv fallback rate：觸發 KV 原文後備的比例。

拒答
- no-answer strict / lenient、false refusal：沿用 eval 的定義。

注意：存檔的回答只保留前 300 字，numeric groundedness 與 language match 以這 300 字計算。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .evaluate import NO_INFO_LENIENT, _gold_rank, _pct, load_testset
from .moderation.output_guard import _NUM_UNIT
from .normalize import normalize_text

_CJK = re.compile(r"[㐀-鿿]")
_FB_SPLIT = re.compile(r"\n(?:以下是產品資料中的相關規格原文|不過資料中有以下相關規格|Here is the relevant spec text|However, the product data lists)")


_WORD = re.compile(r"[A-Za-z][A-Za-z\-]+")


def lang_group(q: str) -> str:
    if not _CJK.search(q):
        return "en"
    words = [w for w in _WORD.findall(q) if not w.isupper() and not re.search(r"\d", w)]
    return "mixed" if len(words) >= 2 else "zh"


def _gold_ids(item: dict, final_ids: list[str], chunks: dict) -> list[bool]:
    return [_gold_rank(item, [cid], chunks) is not None for cid in final_ids]


def compute(run_path: Path, testset_path: Path, chunks_path: Path) -> dict:
    rows = {r["id"]: r for r in json.loads(Path(run_path).read_text(encoding="utf-8"))["rows"]}
    items = {t["id"]: t for t in load_testset(testset_path)}
    chunks = {c["id"]: c for c in map(json.loads, open(chunks_path, encoding="utf-8"))}

    prec, leak, grounded, false_abst, lang, fb, length = [], [], [], [], [], [], []
    for qid, r in rows.items():
        it = items.get(qid)
        if it is None:
            continue
        final = r.get("final") or []
        answered = r["route"] == "answered"
        if it["expect"] == "answer" and it.get("gold") and final:
            hits = _gold_ids(it, final, chunks)
            prec.append(sum(hits) / len(final))
            is_manual_q = any("id_prefix" in g and g["id_prefix"].startswith("manual:") for g in it["gold"])
            if not is_manual_q:
                leak.append(any(cid.startswith("manual:") for cid in final))
        if not answered:
            continue
        ans = r.get("answer") or ""
        llm_part = _FB_SPLIT.split(ans)[0]
        fb.append(r.get("category") == "kv_fallback")
        length.append(len(llm_part))
        ctx = normalize_text(" ".join(chunks[c]["text"] for c in final if c in chunks))
        ctx_nums = set(re.findall(r"\d+(?:\.\d+)?", ctx))
        nums = [n for n, _ in _NUM_UNIT.findall(normalize_text(llm_part))]
        if nums:
            grounded.append(all(n in ctx_nums for n in nums))
        if it["expect"] == "answer" and r.get("gold_rank"):
            false_abst.append(bool(NO_INFO_LENIENT.search(llm_part)))
        if not _CJK.search(it["q"]):
            lang.append(not _CJK.search(llm_part))

    # H3：語言別。en＝沒有中文字；mixed＝有中文且有 2 個以上英文詞（不含型號類的大寫縮寫與數字）；其餘 zh
    by_lang: dict[str, list] = {}
    for qid, r in rows.items():
        it = items.get(qid)
        if it is None or it["expect"] != "answer" or not it.get("gold"):
            continue
        by_lang.setdefault(lang_group(it["q"]), []).append((r.get("gold_rank") is not None, bool(r.get("correct"))))
    lang_tbl = {g: {"n": len(v), "recall": _pct([a for a, _ in v]), "acc": _pct([b for _, b in v])} for g, v in sorted(by_lang.items())}

    m = json.loads(Path(run_path).read_text(encoding="utf-8"))["metrics"]
    return {
        "lang": {f"{g}.{k}": v[k] for g, v in lang_tbl.items() for k in ("n", "recall", "acc")},
        "retrieval": {"recall@4": m["retrieval"].get("recall@4"), "mrr": m["retrieval"].get("mrr"),
                      "context_precision": round(100 * sum(prec) / len(prec), 1) if prec else None,
                      "manual_leakage": _pct(leak)},
        "generation": {"answer_accuracy": m.get("answer_accuracy"), "numeric_groundedness": _pct(grounded),
                       "n_numeric": len(grounded), "false_abstention": _pct(false_abst),
                       "language_match_en": _pct(lang), "n_en": len(lang), "kv_fallback_rate": _pct(fb),
                       "answer_chars_mean": round(sum(length) / len(length), 1) if length else None},
        "refusal": {"no_answer_strict": m.get("no_answer_accuracy"), "no_answer_lenient": m.get("no_answer_accuracy_lenient"),
                    "false_refusal": m["moderation"].get("false_refusal")},
    }


def table(results: dict[str, dict]) -> str:
    groups = ("retrieval", "generation", "refusal", "lang")
    allk = {}
    for r in results.values():
        for g in groups:
            for k in r.get(g, {}):
                allk.setdefault((g, k), None)
    keys = list(allk)
    head = "| 指標 | " + " | ".join(results) + " |\n|---|" + "---|" * len(results)
    lines = [head] + [f"| {g}.{k} | " + " | ".join(str(r.get(g, {}).get(k, "–")) for r in results.values()) + " |" for g, k in keys]
    return "\n".join(lines)
