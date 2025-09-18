from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

REQUIRED_KEYS = {"file_name", "annotations"}


def validate_json(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = REQUIRED_KEYS - data.keys()
    if missing:
        raise ValueError(f"{path} missing keys: {missing}")
    if not isinstance(data["annotations"], list):
        raise ValueError(f"{path} annotations must be a list")
    for idx, ann in enumerate(data["annotations"]):
        if "bbox" not in ann or "category_id" not in ann:
            raise ValueError(f"{path} annotation {idx} missing bbox or category_id")
        if len(ann["bbox"]) != 4:
            raise ValueError(f"{path} annotation {idx} bbox must have 4 values")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create PS-05 submission ZIP")
    parser.add_argument("predictions_dir", help="Directory containing JSON prediction files")
    parser.add_argument("zip_path", help="Path to output ZIP file")
    args = parser.parse_args()

    predictions_dir = Path(args.predictions_dir)
    if not predictions_dir.is_dir():
        raise FileNotFoundError(f"Predictions directory {predictions_dir} not found")

    json_files = sorted(predictions_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {predictions_dir}")

    with ZipFile(args.zip_path, "w", compression=ZIP_DEFLATED) as zip_file:
        for json_file in json_files:
            validate_json(json_file)
            zip_file.write(json_file, arcname=json_file.name)
    print(f"Created submission archive at {args.zip_path}")


if __name__ == "__main__":
    main()
