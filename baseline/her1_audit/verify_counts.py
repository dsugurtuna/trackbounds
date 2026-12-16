"""Check the aggregate counterexamples without using the optimization libraries."""

import csv
from pathlib import Path
import sys
import re

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"


def read(path):
    with open(root / path, newline="") as f:
        return list(csv.DictReader(f))


def returns(row):
    # A gap must contain at least three observed zeroes with no interruption.
    return bool(re.search("1.*000.*1", "".join("?" if x < 0 else str(x) for x in row)))


counts = read("marginal_counts.csv")
for panel, expected, num, frames in [
    ("all101", 0, 101, 179),
    ("complete45", 3, 45, 90),
]:
    frame = [r for r in counts if r["panel"] == panel and r["group"] == "0"]
    assert len(frame) == frames
    names = ["scan_" + r["scan"] for r in frame]
    tables = []
    for typ in ["partial", "complete"]:
        d = read(f"constructed_{panel}_{typ}.csv")
        assert len(d) == num and list(d[0].keys()) == names
        arr = [[int(row[k]) for k in names] for row in d]
        assert all(
            x in ((0, 1, -1) if typ == "partial" else (0, 1))
            for row in arr
            for x in row
        )
        assert sum(returns(row) for row in arr) == expected
        tables.append(arr)
    masked, complete = tables
    assert all(
        a == -1 or a == b for u, v in zip(masked, complete) for a, b in zip(u, v)
    )
    for r, col in zip(frame, zip(*masked)):
        assert [int(r[k]) for k in ["on", "off", "unknown"]] == [
            col.count(v) for v in (1, 0, -1)
        ]
    print(
        f"{panel}: all {frames} anonymous count triples agree, {expected} three-frame returns"
    )
