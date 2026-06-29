# -*- coding: utf-8 -*-

"""Prepare DS3500/ShipsEar WAV files for the local training pipeline."""

import argparse
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


NUMERIC_TO_CLASS = {
    "0": "A",
    "1": "B",
    "2": "C",
    "3": "D",
    "4": "E",
}


@dataclass(frozen=True)
class AudioItem:
    path: Path
    label: str


def infer_label(path, prefix="DS3500"):
    stem = Path(path).stem
    token = stem.split("_", 1)[0].upper()
    class_name = NUMERIC_TO_CLASS.get(token, token)
    if class_name not in set(NUMERIC_TO_CLASS.values()):
        raise ValueError(f"Cannot infer DS3500 class from filename: {path}")
    return f"{prefix}_{class_name}"


def discover_wavs(raw_root, prefix="DS3500"):
    raw_root = Path(raw_root)
    items = []
    for path in sorted(raw_root.rglob("*.wav")):
        if path.name.startswith("._"):
            continue
        try:
            label = infer_label(path, prefix=prefix)
        except ValueError:
            continue
        items.append(AudioItem(path=path, label=label))
    return items


def copy_dataset(items, output_root, limit_per_class=None, list_only=False):
    output_root = Path(output_root)
    copied = Counter()
    selected_by_label = defaultdict(list)

    for item in items:
        if limit_per_class is not None and copied[item.label] >= limit_per_class:
            continue
        copied[item.label] += 1
        selected_by_label[item.label].append(item)

    if list_only:
        return dict(sorted(copied.items()))

    for label, selected_items in selected_by_label.items():
        target_dir = output_root / label
        target_dir.mkdir(parents=True, exist_ok=True)
        for item in selected_items:
            shutil.copy2(item.path, target_dir / item.path.name)

    return dict(sorted(copied.items()))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare DS3500 WAV files for training."
    )
    parser.add_argument("--raw-root", required=True,
                        help="Directory containing DS3500/ShipsEar wav files.")
    parser.add_argument("--output-root", default="datasets",
                        help="Training dataset root to write class folders.")
    parser.add_argument("--prefix", default="DS3500",
                        help="Output label prefix, e.g. DS3500.")
    parser.add_argument("--limit-per-class", type=int, default=None,
                        help="Optional maximum number of files per class.")
    parser.add_argument("--list-only", action="store_true",
                        help="Only print discovered labels without copying.")
    return parser.parse_args()


def main():
    args = parse_args()
    items = discover_wavs(args.raw_root, prefix=args.prefix)
    summary = copy_dataset(
        items,
        output_root=args.output_root,
        limit_per_class=args.limit_per_class,
        list_only=args.list_only,
    )

    print("DS3500 preparation summary:")
    if not summary:
        print("  No wav files found.")
    for label, count in summary.items():
        action = "found" if args.list_only else "copied"
        print(f"  {label}: {count} files {action}")


if __name__ == "__main__":
    main()
