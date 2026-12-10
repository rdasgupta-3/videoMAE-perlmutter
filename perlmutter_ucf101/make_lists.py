#!/usr/bin/env python3
"""Create VideoMAE annotation lists from the official UCF-101 Split 1 files."""

import argparse
import os
from pathlib import Path


def parse_class_index(path: Path) -> dict[str, int]:
    classes = {}
    with path.open(encoding="utf-8") as class_file:
        for line in class_file:
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"Malformed class index line in {path}: {line.rstrip()}")
            class_number = int(parts[0])
            classes[parts[1].strip()] = class_number - 1
    if len(classes) != 101:
        raise ValueError(f"Expected 101 class labels in {path}, found {len(classes)}")
    return classes


def find_video_root(data_root: Path) -> Path:
    candidates = (data_root / "UCF-101", data_root)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"UCF-101 video directory not found under {data_root}")


def resolve_entries(
    list_path: Path, video_root: Path, classes: dict[str, int], has_label: bool
) -> list[str]:
    entries = []
    with list_path.open(encoding="utf-8") as list_file:
        for line in list_file:
            parts = line.split()
            if not parts:
                continue
            relative_path = Path(parts[0])
            if relative_path.suffix.lower() != ".avi":
                raise ValueError(f"Expected an .avi entry in {list_path}: {line.rstrip()}")

            if has_label:
                if len(parts) != 2:
                    raise ValueError(
                        f"Expected video path and class index in {list_path}: {line.rstrip()}"
                    )
                label = int(parts[1]) - 1
            else:
                if len(parts) != 1:
                    raise ValueError(f"Unexpected fields in {list_path}: {line.rstrip()}")
                try:
                    label = classes[relative_path.parts[0]]
                except (IndexError, KeyError) as error:
                    raise ValueError(
                        f"Unknown class in {list_path}: {relative_path}"
                    ) from error

            video_path = video_root / relative_path
            assert video_path.is_file(), f"Missing UCF-101 video: {video_path}"
            if not 0 <= label < 101:
                raise ValueError(f"Invalid zero-based class label {label}: {line.rstrip()}")
            entries.append(f"{video_path.resolve()} {label}")
    if not entries:
        raise ValueError(f"No videos found in {list_path}")
    return entries


def write_list(path: Path, entries: list[str]) -> None:
    path.write_text("".join(f"{entry}\n" for entry in entries), encoding="utf-8")


def main() -> None:
    scratch = os.environ.get("SCRATCH")
    if not scratch:
        raise EnvironmentError("Set SCRATCH to your Perlmutter scratch directory.")
    default_data_root = Path(scratch) / "data" / "UCF101"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=default_data_root)
    parser.add_argument(
        "--split-dir", type=Path, default=default_data_root / "ucfTrainTestlist"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(scratch) / "data" / "list_ucf"
    )
    args = parser.parse_args()

    classes = parse_class_index(args.split_dir / "classInd.txt")
    video_root = find_video_root(args.data_root)
    train_entries = resolve_entries(
        args.split_dir / "trainlist01.txt", video_root, classes, has_label=True
    )
    test_entries = resolve_entries(
        args.split_dir / "testlist01.txt", video_root, classes, has_label=False
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_list(args.output_dir / "train.csv", train_entries)
    write_list(args.output_dir / "val.csv", test_entries)
    write_list(args.output_dir / "test.csv", test_entries)
    print(
        f"Wrote {len(train_entries)} training and {len(test_entries)} "
        f"validation/test entries to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
