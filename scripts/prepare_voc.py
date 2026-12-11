#!/usr/bin/env python3
"""Download PASCAL VOC 2007/2012 and convert to Pix2Seq-ready format.

Usage:
    python scripts/prepare_voc.py --data-dir ./data

Downloads ~2GB (VOC2007 trainval+test, VOC2012 trainval) from the official
host, extracts, and writes COCO-format JSON for mAP evaluation.
"""
import argparse
import tarfile
import urllib.request
from pathlib import Path

URLS = {
    "VOC2007": "https://data.brainchip.com/dataset-mirror/voc/VOCtrainval_06-Nov-2007.tar",
    "VOC2012": "https://data.brainchip.com/dataset-mirror/voc/VOCtrainval_11-May-2012.tar",
}


def download(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[skip] {dest}")
        return
    print(f"[download] {url}")
    urllib.request.urlretrieve(url, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    root = Path(args.data_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    for name, url in URLS.items():
        tar_path = root / f"{name}.tar"
        if not args.skip_download:
            download(url, tar_path)
        print(f"[extract] {tar_path}")
        with tarfile.open(tar_path) as tf:
            tf.extractall(root)

    from pix2seq_rl.data.voc import build_coco_json_from_voc
    voc07 = root / "VOCdevkit" / "VOC2007"
    voc12 = root / "VOCdevkit" / "VOC2012"
    out = root / "annotations"
    build_coco_json_from_voc(voc07, ("trainval",), out / "voc07_trainval.json")
    build_coco_json_from_voc(voc07, ("test",), out / "voc07_test.json")
    if voc12.exists():
        build_coco_json_from_voc(voc12, ("trainval",), out / "voc12_trainval.json")
    print(f"[done] data ready at {root}")


if __name__ == "__main__":
    main()
