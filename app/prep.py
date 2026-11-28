from __future__ import annotations

import json
from pathlib import Path

SYSTEM = "You are a helpful AI engineer assistant."


def load(path: str | Path = "data/sample.jsonl") -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def to_chat(rows: list[dict], system: str = SYSTEM) -> list[dict]:
    return [
        {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": r["instruction"]},
                {"role": "assistant", "content": r["output"]},
            ]
        }
        for r in rows
    ]


def split(rows: list[dict], ratio: float = 0.8) -> tuple[list[dict], list[dict]]:
    n = max(1, int(len(rows) * ratio))
    return rows[:n], rows[n:]


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    Path(path).write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
