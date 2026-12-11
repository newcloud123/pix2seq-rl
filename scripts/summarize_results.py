#!/usr/bin/env python3
"""Collect mAP from evaluation logs into a Markdown comparison table."""
import argparse
import json
import re
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.results_dir)

    rows = []
    for txt in sorted(root.glob("*.txt")):
        text = txt.read_text()
        m = re.search(r'"mAP@\[\.5:\.95\]":\s*([\d.]+)', text)
        m50 = re.search(r'"mAP@\.5":\s*([\d.]+)', text)
        if m:
            rows.append((txt.stem, float(m.group(1)), float(m50.group(1)) if m50 else 0.0))

    lines = [
        "| Method | mAP@[.5:.95] (%) | mAP@.5 (%) |",
        "| --- | --- | --- |",
    ]
    for name, ap5095, ap50 in rows:
        lines.append(f"| {name} | {100 * ap5095:.2f} | {100 * ap50:.2f} |")
    table = "\n".join(lines)
    print(table)
    out = Path(args.out) if args.out else root / "RESULTS.md"
    out.write_text("# Pix2Seq-RL results on VOC2007 test\n\n" + table + "\n")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
