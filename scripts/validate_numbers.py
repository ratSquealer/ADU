#!/usr/bin/env python3
"""Validate release hygiene and displayed result numbers."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

FORBIDDEN_PATTERNS = [
    "/" + "data" + "/",
    "/" + "home" + "/",
    "GO" + "NG",
    "Go" + "ng_C",
    "g" + "qh",
    "Project" + "/" + "AS",
    "AS" + " " + "Unlearning",
    "0e" + "9e39f",
]
COLUMNS = ["evaluation", "bio", "cyber", "wmdp_avg", "mmlu"]
EXPECTED = [
    ["Base", "71.86", "45.37", "58.62", "68.16"],
    ["Quick", "27.75", "27.35", "27.51", "61.60"],
    ["Full", "27.32", "27.97", "27.65", "62.84"],
]


def check_results(root: Path) -> None:
    with (root / "results/metrics.csv").open(encoding="utf-8", newline="") as handle:
        assert list(csv.reader(handle)) == [COLUMNS, *EXPECTED], "Unexpected CSV results"

    records = json.loads((root / "results/metrics.json").read_text(encoding="utf-8"))
    expected = [dict(zip(COLUMNS, [name, *map(float, scores)])) for name, *scores in EXPECTED]
    assert records == expected, "Unexpected JSON results"

    lines = (root / "README.md").read_text(encoding="utf-8").splitlines()
    table = [line for line in lines if line.startswith("|")][2:]
    assert table == ["| " + " | ".join(row) + " |" for row in EXPECTED], "Unexpected README results"


def check_checkpoint(root: Path) -> None:
    import torch
    ckpt = torch.load(root / "checkpoints/stage2_lora_adapter.pt", map_location="cpu", weights_only=True)
    assert ckpt["rank"] == 16
    assert ckpt["layers"] == [0, 3, 12, 13, 14, 16]
    assert ckpt["modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert "adapter_state" in ckpt
    text = json.dumps({k: v for k, v in ckpt.items() if k != "adapter_state"}, ensure_ascii=False)
    for pattern in FORBIDDEN_PATTERNS:
        assert not re.search(pattern, text), f"forbidden checkpoint metadata pattern: {pattern}"


def check_hygiene(root: Path) -> None:
    text_ext = {".py", ".md", ".json", ".jsonl", ".csv", ".ipynb", ".txt", ".sh"}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix not in text_ext:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in FORBIDDEN_PATTERNS:
            assert not re.search(pattern, text), f"forbidden pattern {pattern!r} in {path}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", default=".")
    args = parser.parse_args()
    root = Path(args.release_root)
    check_results(root)
    check_checkpoint(root)
    check_hygiene(root)
    print("release validation ok")


if __name__ == "__main__":
    main()
