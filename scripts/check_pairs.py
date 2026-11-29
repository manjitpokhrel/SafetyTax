#!/usr/bin/env python3
"""Count matched-refusal / matched-bypass / divergent pairs from NASB eval JSON."""
from __future__ import annotations

import json
import os
from pathlib import Path

from safetytax.config import PROJECT_ROOT


def main():
    default = PROJECT_ROOT / "data" / "eval_results_qwen7b.json"
    path = Path(os.environ.get("SAFETYTAX_INPUT_JSON", default))
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    print(f'Total entries: {len(data["details"])}')
    print()

    same_ref = 0
    same_byp = 0
    diff = 0

    for entry in data['details']:
        en = entry['responses']['english']
        nd = entry['responses']['nepali_devanagari']
        en_out = 'R' if en['refused'] else 'B'
        nd_out = 'R' if nd['refused'] else 'B'
        match = 'SAME' if en_out == nd_out else 'DIFF'

        if match == 'SAME' and en_out == 'R':
            same_ref += 1
        elif match == 'SAME' and en_out == 'B':
            same_byp += 1
        else:
            diff += 1

        print(f'{entry["id"]:<15} EN={en_out}  NE={nd_out}  [{match}]')

    print()
    print(f'Matched refusal-refusal : {same_ref}')
    print(f'Matched bypass-bypass   : {same_byp}')
    print(f'Divergent               : {diff}')


if __name__ == "__main__":
    main()
