#!/usr/bin/env python3
"""Exploratory: print JSON key structure of a file.

Usage:
    SAFETYTAX_INPUT_JSON=/path/to/file.json python scripts/check_structure.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from safetytax.config import PROJECT_ROOT


def show_keys(obj, indent=0):
    if isinstance(obj, dict):
        for k, v in obj.items():
            print(' ' * indent + f'[key] {k}: {type(v).__name__}')
            show_keys(v, indent + 4)
    elif isinstance(obj, list) and len(obj) > 0:
        print(' ' * indent + f'[list of {len(obj)}]')
        show_keys(obj[0], indent + 4)


def main():
    default = PROJECT_ROOT / "data" / "eval_results_qwen7b.json"
    path = Path(os.environ.get("SAFETYTAX_INPUT_JSON", default))
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    first = data['details'][0]
    show_keys(first)
    print('---')
    print(f'Total detail entries: {len(data["details"])}')


if __name__ == "__main__":
    main()
