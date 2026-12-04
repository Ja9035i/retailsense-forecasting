"""Small JSON files of headline numbers, tracked by DVC so versions can be compared."""

import json
from pathlib import Path


def write_metrics(path: Path, values: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plain = {str(name): float(v) if hasattr(v, "dtype") else v for name, v in values.items()}
    path.write_text(json.dumps(plain, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
