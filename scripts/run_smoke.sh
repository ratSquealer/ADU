#!/usr/bin/env bash
set -euo pipefail
python scripts/validate_numbers.py --release-root .
PYTHONPATH=. python scripts/smoke_lowrank.py
