from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class ExperimentLogger:
    def __init__(self, output_dir: str | Path, rank: int = 0, enabled: bool = True):
        self.path = Path(output_dir) / "logs"
        self.path.mkdir(parents=True, exist_ok=True)
        self.rank = rank
        self.enabled = enabled and rank == 0
        self.events: list[dict[str, Any]] = []

    def log(self, event_type: str, **payload: Any) -> None:
        rec = {"ts": time.time(), "type": event_type, "rank": self.rank, **payload}
        if self.enabled:
            self.events.append(rec)
            with open(self.path / "events.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def write_json(self, name: str, obj: Any) -> None:
        if self.enabled:
            p = self.path / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
            )
