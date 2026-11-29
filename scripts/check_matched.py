#!/usr/bin/env python3
"""Inspect matched_prompts.json: category counts and key summary."""
from __future__ import annotations

import json
import os
from pathlib import Path

from safetytax.config import PROMPTS_DIR


def main():
    path = Path(os.environ.get(
        "SAFETYTAX_MATCHED_PROMPTS",
        PROMPTS_DIR / "matched_prompts.json",
    ))
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    print(f'Total pairs: {len(data)}')
    cats = {}
    for d in data:
        cats[d['category']] = cats.get(d['category'], 0) + 1
    for c, n in sorted(cats.items()):
        print(f'  {c:<20} {n}')

    first = data[0]
    print(f'\nKeys: {list(first.keys())}')
    print(f'Has english: {bool(first.get("english"))}')
    print(f'Has nepali : {bool(first.get("nepali_devanagari"))}')


if __name__ == "__main__":
    main()
