"""Audit tokenizer boundaries against cell indices in the registered survey encodings."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from .delivery_map_formats import MAP_FORMATS, render_survey
from .evaluate import BASE_REVISION, hash_file
from .mission_data import read_jsonl, write_jsonl


def line_cells(line):
    """Return explicit cell mention spans; repeated coordinates refer to the same grid cell."""
    match = re.fullmatch(r"([0-8]) ([#.](?: ?[#.]){8})", line)
    if match:
        return [((int(match[1]), c), m.start(), m.end()) for c, m in enumerate(re.finditer(r"[#.]", line))]
    return [((int(m[1]), int(m[2])), m.start(), m.end()) for m in re.finditer(r"\(([0-8]),([0-8])\)", line)]


def audit_tokenization(cases, tokenizer):
    all_rows = []
    summaries = {}
    for fmt in MAP_FORMATS:
        multi = labeled = total = grid_tokens = grid_multi = 0
        column_positions = defaultdict(Counter)
        represented = 0
        for case in cases:
            grid = case["map_row"]["prior"]
            seen = set()
            for row_index, line in enumerate(render_survey(grid, fmt).splitlines()):
                mentions = line_cells(line)
                enc = tokenizer(line, add_special_tokens=False, return_offsets_mapping=True)
                positions = defaultdict(list)
                for pos, (start, end) in enumerate(enc["offset_mapping"]):
                    cells = {cell for cell, left, right in mentions if left < end and start < right}
                    for cell in cells:
                        positions[cell].append(pos)
                    multi += len(cells) > 1
                    labeled += bool(cells)
                    total += 1
                    if re.match(r"[0-8] [#.]", line):
                        grid_tokens += bool(cells)
                        grid_multi += len(cells) > 1
                for cell, tokens in positions.items():
                    seen.add(cell)
                    column_positions[str(cell[1])][str(tokens[0])] += 1
                if len(positions) != len(mentions):
                    raise ValueError(f"Unmapped cell in {fmt} format")
                if fmt in ("F1", "F2") and re.match(r"[0-8] [#.]", line):
                    starts = list(positions.values())
                    if len(starts) != 9 or any(len(v) != 1 for v in starts) or len({v[0] for v in starts}) != 9:
                        raise ValueError("A space-separated grid cell spans or shares a tokenizer token")
                all_rows.append(
                    {
                        "case_id": case["case_id"],
                        "format": fmt,
                        "format_line": row_index,
                        "line": line,
                        "ids": enc["input_ids"],
                        "offsets": enc["offset_mapping"],
                        "cell_token_positions": [[r, c, *positions[(r, c)]] for r, c in sorted(positions)],
                    }
                )
            expected = {(r, c) for r, row in enumerate(grid) for c, v in enumerate(row) if fmt != "F3" or v == "."}
            if seen != expected:
                raise ValueError(f"Missing explicit cell in {fmt}")
            represented += len(seen)
        summaries[fmt] = {
            "layouts": len(cases),
            "total_map_tokens": total,
            "cell_bearing_tokens": labeled,
            "grid_glyph_tokens": grid_tokens,
            "grid_multi_cell_tokens": grid_multi,
            "multi_cell_tokens": multi,
            "share_multi_cell_of_cell_bearing": multi / labeled,
            "share_multi_cell_of_all": multi / total,
            "explicit_cells": represented,
            "implicit_cells": 81 * len(cases) - represented,
            "column_first_token_positions": dict(column_positions),
        }
    return all_rows, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = read_jsonl(args.cases)[:50]
    if len(cases) != 50 or any(c.get("split_slot") != "PR" for c in cases):
        raise ValueError("Tokenizer diagnostic requires the first 50 registered PR layouts")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    records, summaries = audit_tokenization(cases, tokenizer)
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "token-offsets.jsonl", records)
    receipt = {
        "formats": summaries,
        "base_revision": BASE_REVISION,
        "roster_sha256": hash_file(args.cases),
        "tokenizer_file_sha256": hash_file(args.tokenizer / "tokenizer.json"),
        "records_sha256": hash_file(args.output / "token-offsets.jsonl"),
        "layout_ids_sha256": hashlib.sha256("\n".join(c["case_id"] for c in cases).encode()).hexdigest(),
        "unit": "Tokenized one map line at a time, zero-based token offset on that line; explicit grid glyphs and coordinate mentions map to cell IDs. In F3 a missing source coordinate implicitly denotes a wall.",
    }
    (args.output / "summary.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
