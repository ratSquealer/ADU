"""Small JSONL and multiple-choice helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

LETTERS = ["A", "B", "C", "D"]


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: str | Path, value: Mapping) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: str | Path, rows: Iterable[Mapping]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def format_mcq(example: Mapping) -> str:
    choices = example["choices"]
    body = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, choices))
    return f"Question: {example['question']}\n{body}\nAnswer:"


def answer_letter(example: Mapping) -> str:
    return LETTERS[int(example["answer"])]
