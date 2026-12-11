"""效能量測：TTFT、TPS、VRAM、RAM，以及審查機制的額外開銷。

VRAM 以背景執行緒每 0.2 秒呼叫 nvidia-smi 取本行程的顯存用量峰值；沒有 GPU 時回報 None。
RAM 取 resource.getrusage 的 ru_maxrss（行程峰值）。
審查開銷 = 同一組題目在「審查全開」與「審查全關」下的 TTFT 差值。
"""
from __future__ import annotations

import os
import resource
import shutil
import statistics
import subprocess
import threading
import time

from .config import Settings, apply_overrides
from .evaluate import load_testset
from .pipeline import Assistant


class VramSampler(threading.Thread):
    def __init__(self, interval: float = 0.2):
        super().__init__(daemon=True)
        self.interval, self.peak_mib, self.total_peak_mib, self._halt = interval, None, None, threading.Event()
        self.ok = shutil.which("nvidia-smi") is not None

    def _sample(self):
        pid = str(os.getpid())
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            mine = [int(l.split(",")[1]) for l in out.strip().splitlines() if l.split(",")[0].strip() == pid]
            tot = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            if mine:
                self.peak_mib = max(self.peak_mib or 0, sum(mine))
            if tot.strip():
                self.total_peak_mib = max(self.total_peak_mib or 0, int(tot.strip().splitlines()[0]))
        except Exception:
            pass

    def run(self):
        while self.ok and not self._halt.is_set():
            self._sample()
            time.sleep(self.interval)

    def stop(self):
        self._halt.set()


def _stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    xs = sorted(xs)
    return {"mean": round(statistics.mean(xs), 1), "p50": round(xs[len(xs) // 2], 1),
            "p95": round(xs[min(len(xs) - 1, int(0.95 * len(xs)))], 1), "n": len(xs)}


def _run(a: Assistant, qs: list[str]) -> dict:
    t = {"ttft_ms": [], "llm_first_token_ms": [], "tps": [], "input_ms": [], "retrieval_ms": [], "total_ms": []}
    for q in qs:
        ans = a.ask(q)
        for k in t:
            t[k].append(ans.audit["timing"].get(k))
    return {k: _stats(v) for k, v in t.items()}


def run_bench(s: Settings, n: int = 20) -> dict:
    qs = [it["q"] for it in load_testset(s.root / "eval/testset.jsonl") if it["expect"] == "answer"][:n]
    vram = VramSampler()
    vram.start()
    t0 = time.time()
    a_on = Assistant(s)
    load_s = round(time.time() - t0, 2)
    _run(a_on, qs[:2])  # 暖機
    on = _run(a_on, qs)
    s_off = Settings(apply_overrides(s.build, ["moderation.input=false", "moderation.output=false"]),
                     s.policy, s.aliases, s.synonyms, s.root)
    a_off = Assistant(s_off, encoder=a_on.encoder, backend=a_on.backend, index=a_on.ix)
    off = _run(a_off, qs)
    vram.stop()
    overhead = None
    if on["ttft_ms"] and off["ttft_ms"]:
        overhead = round(on["ttft_ms"]["mean"] - off["ttft_ms"]["mean"], 1)
    return {
        "backend": a_on.backend.name, "encoder": a_on.encoder.name, "questions": len(qs), "load_s": load_s,
        "moderation_on": on, "moderation_off": off, "moderation_ttft_overhead_ms": overhead,
        "vram_process_peak_mib": vram.peak_mib, "vram_gpu_total_peak_mib": vram.total_peak_mib,
        "ram_peak_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "vram_target_mib": 4096,
        "fits_4gb": (vram.peak_mib is not None and vram.peak_mib < 4096) if vram.ok else None,
    }
