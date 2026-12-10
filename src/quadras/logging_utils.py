"""Log estruturado em JSON Lines, um arquivo por execução."""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


class RunLogger:
    def __init__(self, log_dir: str | Path, step: str):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{step}_{datetime.now():%Y%m%d_%H%M%S}.jsonl"

    def log(self, stage: str, **fields) -> None:
        ev = {"ts": datetime.now().isoformat(timespec="seconds"), "stage": stage, **fields}
        with self.path.open("a") as f:
            f.write(json.dumps(ev, default=str) + "\n")
        print(f"[{stage}] " + ", ".join(f"{k}={v}" for k, v in fields.items()))

    @contextmanager
    def timed(self, stage: str, **fields):
        t0 = time.perf_counter()
        yield
        self.log(stage, seconds=round(time.perf_counter() - t0, 3), **fields)
