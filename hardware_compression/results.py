import csv
import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


def create_run_dir(root: str | Path = "results") -> Path:
    path = Path(root) / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path: str | Path, value: Any) -> None:
    if is_dataclass(value):
        value = asdict(value)
    Path(path).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def write_benchmark_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = sorted({key for row in rows for key in row})
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)