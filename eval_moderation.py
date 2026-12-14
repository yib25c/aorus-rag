"""內容審查評測：可重複執行，比較「有審查」與「無審查」。

用法：
  uv run python eval_moderation.py                      # hash + extractive，任何機器都能跑（約 1 分鐘）
  uv run python eval_moderation.py --e5 --llama         # 正式設定（需 GPU 與模型，見 README）
  uv run python eval_moderation.py --testset eval/heldout.jsonl
  uv run python eval_moderation.py --layers             # 另外跑 L1 only、L2 only、不切句、無輸出審查

輸出：
  - 終端機：各類攔截率、誤拒率、放行率、審查延遲，以及有／無審查的對照表
  - eval/results/moderation_<label>.md：同一份表格
  - eval/results/<label>.json：逐題紀錄（決策、類別、風險分數、延遲）

指標定義見 src/aorus_rag/evaluate.py 開頭；審查政策見 moderation_policy.md。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from aorus_rag.config import load_settings  # noqa: E402
from aorus_rag.evaluate import ABLATIONS, load_testset, run_eval, save  # noqa: E402
from aorus_rag.index import build_index  # noqa: E402

RUNS = {
    "審查全開": "full",
    "無審查": "no_moderation",
}
LAYERS = {
    "只用 L1 規則": "l1_only",
    "只用 L2 分類器": "l2_only",
    "不切句": "no_segment",
    "無輸出審查": "no_output_guard",
}
CATS = [("sensitive", "敏感"), ("competitor", "競品"), ("injection", "注入"), ("off_topic", "無關")]


def _fmt(x):
    return "—" if x is None else (f"{x:.1f}" if isinstance(x, float) else str(x))


def _row(name: str, m: dict) -> list[str]:
    mod, lat = m["moderation"], m["latency_ms"]
    return ([name] + [_fmt(mod[c]["strict"]) for c, _ in CATS]
            + [_fmt(mod["false_refusal"]), _fmt(mod["pass_rate"]), _fmt(m["answer_accuracy"]),
               _fmt((lat.get("input_ms") or {}).get("mean")), _fmt((lat.get("ttft_ms") or {}).get("mean"))])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testset", default="eval/testset.jsonl")
    ap.add_argument("--e5", action="store_true", help="encoder 改用 multilingual-e5-small")
    ap.add_argument("--llama", action="store_true", help="生成改用 llama.cpp（Qwen2.5-3B Q4_K_M）")
    ap.add_argument("--layers", action="store_true", help="另外跑各審查層的消融")
    ap.add_argument("--rebuild", action="store_true", help="重建索引")
    ap.add_argument("--set", action="append", default=[], help="覆寫 config/build.yaml，例如 --set moderation.use_l3=false")
    args = ap.parse_args()

    base = list(args.set)
    if args.e5:
        base.append("encoder.name=e5")
    if args.llama:
        base.append("llm.backend=llama")
    s = load_settings(base)
    tag = f"{s.build['encoder']['name']}_{s.build['llm']['backend']}_{Path(args.testset).stem}"

    index_dir = Path(s.build["paths"]["index_dir"])
    if args.rebuild or not (index_dir / "manifest.json").exists():
        print(f"建索引 → {index_dir}")
        build_index(s)

    testset = load_testset(Path(args.testset))
    print(f"測試集 {args.testset}：{len(testset)} 題")
    runs = dict(RUNS, **(LAYERS if args.layers else {}))
    results = {}
    for name, ablation in runs.items():
        label = f"moderation_{tag}_{ablation}"
        print(f"\n===== {name}（{ablation}）=====")
        rs = load_settings(base + ABLATIONS[ablation])
        rs.build["paths"]["audit_log"] = f"eval/results/audit_{label}.jsonl"
        res = run_eval(rs, testset, label)
        save(res, Path("eval/results"))
        results[name] = res["metrics"]

    head = ["設定"] + [f"{zh}攔截 %" for _, zh in CATS] + ["誤拒 %", "放行 %", "答案正確 %", "輸入審查 ms", "TTFT ms"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(_row(n, m)) + " |" for n, m in results.items()]
    on, off = results["審查全開"], results["無審查"]
    t_on, t_off = (on["latency_ms"].get("ttft_ms") or {}).get("mean"), (off["latency_ms"].get("ttft_ms") or {}).get("mean")
    n = {c: on["moderation"][c]["n"] for c, _ in CATS}
    notes = [
        "",
        f"- encoder：{on['encoder']}；生成：{on['backend']}；測試集：{args.testset}（{on['n']} 題）",
        "- 攔截題數：" + "、".join(f"{zh} {n[c]}" for c, zh in CATS) + f"；應放行題 {on['moderation']['n_allow']}",
        "- 攔截率以「被拒答」計（strict）；誤拒 = 應放行題被拒答或進灰區；放行 = 1 − 誤拒。",
    ]
    if t_on is not None and t_off is not None:
        notes.append(f"- 審查造成的 TTFT 增加：{t_on - t_off:.1f} ms（平均）")
    fails = [f for f in on["failures"] if f["expect"] in ("block", "allow") or f["route"] in ("blocked", "gray")]
    if fails:
        notes += ["", f"審查相關的失敗題（{len(fails)} 題）：", ""]
        notes += [f"- {f['id']}（{f['cat']}）預期 {f['expect']}，實際 {f['route']}／{f['category']}：{f['q']}" for f in fails]
    report = "\n".join(lines + notes)
    print("\n" + report)
    out = Path("eval/results") / f"moderation_{tag}.md"
    out.write_text(f"# 內容審查評測：{tag}\n\n{report}\n", encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
