# -*- coding: utf-8 -*-

"""Prepare QiandaoEar22 WAV files for the local training pipeline."""

import argparse
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


RAW_NAME_TO_LABEL = {
    "uuv": "Qiandao_UUV",
    "speedboat": "Qiandao_SpeedBoat",
    "kaiyuan": "Qiandao_KaiYuan",
    "noise": "Qiandao_Noise",
    "noise_target": "Qiandao_Noise",
    "background": "Qiandao_Noise",
}


@dataclass(frozen=True)
class AudioItem:
    path: Path
    label: str


def normalize_name(value):
    return str(value).strip().replace("-", "_").replace(" ", "_").lower()


def infer_label(path):
    path = Path(path)
    for part in reversed(path.parts[:-1]):
        normalized = normalize_name(part)
        if normalized in RAW_NAME_TO_LABEL:
            return RAW_NAME_TO_LABEL[normalized]
    raise ValueError(f"Cannot infer QiandaoEar22 class from path: {path}")


def discover_wavs(raw_root, include_labels=None):
    raw_root = Path(raw_root)
    allowed = set(include_labels) if include_labels else None
    items = []

    for path in sorted(raw_root.rglob("*.wav")):
        if path.name.startswith("._"):
            continue
        try:
            label = infer_label(path)
        except ValueError:
            continue
        if allowed is not None and label not in allowed:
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
        description="Prepare QiandaoEar22 WAV files for training."
    )
    parser.add_argument("--raw-root", required=True,
                        help="Directory containing extracted QiandaoEar22 wav files.")
    parser.add_argument("--output-root", default="datasets",
                        help="Training dataset root to write class folders.")
    parser.add_argument("--include-label", action="append", default=None,
                        help="Optional output label to include, e.g. Qiandao_UUV. Repeat for multiple labels.")
    parser.add_argument("--limit-per-class", type=int, default=None,
                        help="Optional maximum number of files per class.")
    parser.add_argument("--list-only", action="store_true",
                        help="Only print discovered labels without copying.")
    return parser.parse_args()


def main():
    args = parse_args()
    items = discover_wavs(args.raw_root, include_labels=args.include_label)
    summary = copy_dataset(
        items,
        output_root=args.output_root,
        limit_per_class=args.limit_per_class,
        list_only=args.list_only,
    )

    print("QiandaoEar22 preparation summary:")
    if not summary:
        print("  No wav files found.")
    for label, count in summary.items():
        action = "found" if args.list_only else "copied"
        print(f"  {label}: {count} files {action}")


if __name__ == "__main__":
    main()
