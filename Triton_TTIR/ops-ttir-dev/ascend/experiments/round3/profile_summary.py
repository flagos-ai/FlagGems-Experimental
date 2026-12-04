"""Summarize only matched kernels from exported Ascend Profiler Level1 tables."""

import csv
import glob
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METRICS = [
    "Duration(us)",
    "aiv_vec_time(us)",
    "aiv_mte2_time(us)",
    "aiv_mte3_time(us)",
    "aic_mac_time(us)",
]


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["variant", "op", "index", "version", "name", "samples", *METRICS, "source"]
    )
    profiles = ROOT / "profiles"
    for relative in sorted(glob.iglob("**/kernel_details.csv", root_dir=profiles, recursive=True)):
        path = profiles / relative
        variant, op, index, label = path.relative_to(ROOT / "profiles").parts[:4]
        manifest = (
            ROOT / "results" / variant / ("profile_" + label) / op / f"{index}.json"
        )
        assert json.loads(manifest.read_text())["status"] == "PROFILED", path
        with path.open() as file:
            rows = list(csv.DictReader(file))
        for name in dict.fromkeys(row["Name"] for row in rows):
            samples = [row for row in rows if row["Name"] == name]
            assert len(samples) >= 5 and len(samples) % 5 == 0, (
                path,
                name,
                len(samples),
            )
            stats = []
            for metric in METRICS:
                values = [
                    float(r[metric])
                    for r in samples
                    if r.get(metric) not in (None, "", "N/A")
                ]
                stats.append(statistics.median(values) if values else None)
            writer.writerow(
                [
                    variant,
                    op,
                    index,
                    label,
                    name,
                    len(samples),
                    *stats,
                    path.relative_to(ROOT),
                ]
            )


if __name__ == "__main__":
    main()
