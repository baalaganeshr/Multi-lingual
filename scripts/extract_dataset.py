from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZipFile


KNOWN_TARGETS = {
    "train_ps05": "train",
    "mock_data": "mock",
}


def target_name_for(zip_path: Path) -> str:
    stem_lower = zip_path.stem.lower()
    return KNOWN_TARGETS.get(stem_lower, zip_path.stem)


def extract_zip(zip_path: Path, output_root: Path) -> Path:
    if not zip_path.is_file():
        raise FileNotFoundError(f"ZIP file {zip_path} not found")

    target_dir = output_root / target_name_for(zip_path)
    target_dir.mkdir(parents=True, exist_ok=True)

    with ZipFile(zip_path) as archive:
        archive.extractall(target_dir)
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract PS-05 challenge datasets")
    parser.add_argument(
        "zip_paths",
        nargs="+",
        help="One or more ZIP files to extract (e.g. train_PS05.zip MOCK_DATA.zip)",
    )
    parser.add_argument(
        "--output-root",
        default="data",
        help="Directory where extracted folders will be placed (default: data)",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    for zip_arg in args.zip_paths:
        zip_path = Path(zip_arg)
        target_dir = extract_zip(zip_path, output_root)
        print(f"Extracted {zip_path.name} -> {target_dir}")


if __name__ == "__main__":
    main()
