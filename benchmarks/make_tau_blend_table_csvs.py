"""Export the rendered tau-blend README tables as deterministic CSVs."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks" / "results"


def _cells(line: str) -> list[str]:
    return [s.strip().replace(r"\|", "|") for s in re.split(r"(?<!\\)\|", line[1:-1])]


def tables(text: str):
    """Yield the heading and cells of each Markdown table, preserving display precision."""
    lines = text.splitlines()
    heading, i = "", 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            heading = line.lstrip("# ").rstrip()
        if (
            i + 1 < len(lines)
            and line.startswith("|")
            and lines[i + 1].startswith("|")
            and all(re.fullmatch(r":?-{3,}:?", cell) for cell in _cells(lines[i + 1]))
        ):
            header = _cells(line)
            i += 2
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                row = _cells(lines[i])
                if len(row) != len(header):
                    raise ValueError(f"{heading}: expected {len(header)} cells, got {len(row)}")
                rows.append(row)
                i += 1
            yield heading, [header, *rows]
        else:
            i += 1


def write_csvs(readme: Path, output: Path) -> int:
    output.mkdir(parents=True, exist_ok=True)
    index = [["File", "README heading", "Rows"]]
    for i, (heading, cells) in enumerate(tables(readme.read_text(encoding="utf-8")), 1):
        slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
        name = f"{i:02}-{slug}.csv"
        with (output / name).open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle, lineterminator="\n").writerows(cells)
        index.append([name, heading, len(cells) - 1])
    with (output / "index.csv").open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, lineterminator="\n").writerows(index)
    return len(index) - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", type=Path, default=RESULTS / "TAU_BLEND_README.md")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "tau_blend_tables")
    args = parser.parse_args()
    print(f"Exported {write_csvs(args.readme, args.output_dir)} README tables")


if __name__ == "__main__":
    main()
