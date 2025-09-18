from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import process_image


def _create_mock_document(path: Path) -> None:
    image = np.full((842, 595, 3), 255, dtype=np.uint8)
    cv2.putText(image, "Quarterly Report", (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    cv2.putText(image, "1. Executive Summary", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(image, "- Revenue increased by 15%", (80, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.putText(image, "- New product launches successful", (80, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

    cv2.putText(image, "??????? ???????", (60, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    cv2.putText(image, "??????? ???", (60, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    cv2.rectangle(image, (60, 420), (535, 640), (0, 0, 0), 2)
    for i in range(1, 4):
        y = 420 + i * 55
        cv2.line(image, (60, y), (535, y), (0, 0, 0), 1)
    for i in range(1, 4):
        x = 60 + i * 118
        cv2.line(image, (x, 420), (x, 640), (0, 0, 0), 1)

    cv2.rectangle(image, (60, 680), (320, 820), (0, 0, 0), 2)
    cv2.line(image, (80, 800), (160, 700), (0, 0, 0), 2)
    cv2.line(image, (160, 700), (260, 780), (0, 0, 0), 2)

    cv2.imwrite(str(path), image)


def run_validation() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        image_path = tmp_dir_path / "mock_doc.png"
        _create_mock_document(image_path)
        result = process_image(str(image_path))
        assert "file_name" in result and result["file_name"] == image_path.name
        assert isinstance(result.get("annotations"), list)
        for annotation in result["annotations"]:
            assert "bbox" in annotation and len(annotation["bbox"]) == 4
            assert "category_id" in annotation
        output_path = tmp_dir_path / "mock_doc.json"
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Validation succeeded. Sample output at {output_path}")


if __name__ == "__main__":
    run_validation()
