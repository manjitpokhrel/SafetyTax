#!/usr/bin/env python3
"""Exploratory: print JSON key structure of the Nepali safety dataset.

Usage:
    SAFETYTAX_INPUT_JSON=/path/to/nepali_safety_dataset.json \
        python scripts/check_structure2.py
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
    default = PROJECT_ROOT / "data" / "nepali_safety_dataset.json"
    path = Path(os.environ.get("SAFETYTAX_INPUT_JSON", default))
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    first = data[0] if isinstance(data, list) else list(data.values())[0]
    show_keys(first)
    print('---')
    print('Total entries:', len(data) if isinstance(data, list) else len(data))


if __name__ == "__main__":
    main()
