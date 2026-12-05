"""Instrumentation legere des temps par etape (agents, retrieval, LLM). Aucune dependance, desactivable.

Les etapes sont INCLUSIVES : `retrieval.search_multi` contient `retrieval.dense`, `retrieval.bm25`, `retrieval.rerank`.
Les appels LLM sont ventiles par etiquette (`llm.planner`, `llm.extractor`, `llm.grader`, `llm.writer`).
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager


class Profiler:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.enabled = os.environ.get("FINRESEARCH_PROFILE", "1") != "0"
        self._d: dict[str, dict[str, float]] = {}

    def reset(self) -> None:
        with self._lock:
            self._d = {}

    def add(self, stage: str, seconds: float, **counters: float) -> None:
        if not self.enabled:
            return
        with self._lock:
            e = self._d.setdefault(stage, {"calls": 0, "seconds": 0.0})
            e["calls"] += 1
            e["seconds"] += seconds
            for k, v in counters.items():
                e[k] = e.get(k, 0) + v

    @contextmanager
    def stage(self, name: str, **counters: float):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - t0, **counters)

    def snapshot(self) -> dict:
        with self._lock:
            return {k: {kk: (round(vv, 3) if kk == "seconds" else vv) for kk, vv in v.items()} for k, v in self._d.items()}

    def summary(self, total: float | None = None) -> str:
        snap = self.snapshot()
        if not snap:
            return "(aucune mesure)"
        lines = []
        for k, v in sorted(snap.items(), key=lambda kv: -kv[1]["seconds"]):
            pct = f" ({100 * v['seconds'] / total:.0f}%)" if total else ""
            extra = "".join(f" {n}={int(v[n])}" for n in ("prompt_tokens", "completion_tokens") if n in v)
            lines.append(f"  {k:<26} {v['seconds']:>8.2f}s  x{int(v['calls'])}{pct}{extra}")
        return "\n".join(lines)


PROFILE = Profiler()
