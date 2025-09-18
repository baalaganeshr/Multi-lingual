from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    from paddleocr import PaddleOCR
except ImportError as exc:  # pragma: no cover
    raise ImportError("PaddleOCR is required to build LayoutLM training data") from exc


@dataclass
class SampleRecord:
    image_path: str
    words: List[str]
    boxes: List[List[int]]
    labels: List[int]


LABELS = {
    0: "background",
    1: "text",
    2: "title",
    3: "list",
    4: "table",
    5: "figure",
}


def load_annotations(json_path: Path) -> List[Tuple[List[float], int]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    annotations = []
    for ann in data.get("annotations", []):
        bbox = [float(v) for v in ann["bbox"]]
        category_id = int(ann["category_id"])
        annotations.append((bbox, category_id))
    return annotations


def box_xyxy(bbox: List[float]) -> Tuple[float, float, float, float]:
    x, y, w, h = bbox
    return x, y, x + w, y + h


def compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def process_image(
    image_path: Path,
    annotations: List[Tuple[List[float], int]],
    ocr: PaddleOCR,
    min_score: float,
    iou_threshold: float,
) -> SampleRecord | None:
    result = ocr.predict(str(image_path))
    if not result:
        return None

    words: List[str] = []
    boxes: List[List[int]] = []
    labels: List[int] = []

    page = result[0]
    rec_texts = page.get("rec_texts", [])
    rec_scores = page.get("rec_scores", [])
    rec_boxes = page.get("rec_boxes")
    if rec_boxes is None:
        polys = page.get("rec_polys") or page.get("dt_polys") or []
        rec_boxes = []
        for poly in polys:
            poly = np.array(poly)
            x1 = float(poly[:, 0].min())
            y1 = float(poly[:, 1].min())
            x2 = float(poly[:, 0].max())
            y2 = float(poly[:, 1].max())
            rec_boxes.append([x1, y1, x2, y2])

    ann_xyxy = [(box_xyxy(bbox), cat) for bbox, cat in annotations]

    for text, score, box in zip(rec_texts, rec_scores, rec_boxes):
        if score is not None and score < min_score:
            continue
        x1, y1, x2, y2 = map(float, box)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        best_label = 0
        best_iou = 0.0
        for ann_box, cat in ann_xyxy:
            iou = compute_iou((x1, y1, x2, y2), ann_box)
            if iou > best_iou:
                best_iou = iou
                best_label = cat
        if best_label == 0 or best_iou < iou_threshold:
            continue
        words.append(text.strip() or "[UNK]")
        boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
        labels.append(best_label)
    if not words:
        return None
    return SampleRecord(str(image_path), words, boxes, labels)


def build_dataset(
    image_dir: Path,
    output_path: Path,
    *,
    eval_ratio: float,
    min_score: float,
    iou_threshold: float,
    lang: str,
    use_gpu: bool,
) -> None:
    device = 'gpu' if use_gpu else 'cpu'
    ocr = PaddleOCR(lang=lang, use_textline_orientation=True, device=device)

    records: List[SampleRecord] = []
    json_files = sorted(image_dir.glob("*.json"))
    for json_file in json_files:
        image_file = json_file.with_suffix(".png")
        if not image_file.exists():
            image_file = json_file.with_suffix(".jpg")
        if not image_file.exists():
            continue
        annotations = load_annotations(json_file)
        sample = process_image(image_file, annotations, ocr, min_score, iou_threshold)
        if sample:
            records.append(sample)

    if not records:
        raise RuntimeError("No samples collected; check OCR installation and thresholds")

    random.shuffle(records)
    split_idx = int(len(records) * (1 - eval_ratio))
    train_records = records[:split_idx]
    eval_records = records[split_idx:]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "train": [record.__dict__ for record in train_records],
        "validation": [record.__dict__ for record in eval_records],
        "labels": LABELS,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(train_records)} train and {len(eval_records)} validation samples to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build LayoutLM training dataset from PS-05 annotations")
    parser.add_argument("image_dir", help="Directory containing paired .png and .json files")
    parser.add_argument("output", help="Output JSON file for LayoutLM training")
    parser.add_argument("--eval-ratio", type=float, default=0.1, help="Fraction of samples for validation split")
    parser.add_argument("--min-score", type=float, default=0.5, help="Minimum OCR confidence to keep tokens")
    parser.add_argument("--iou-threshold", type=float, default=0.3, help="IoU threshold to assign labels")
    parser.add_argument("--lang", default="en", help="OCR language code")
    parser.add_argument("--cpu", action="store_true", help="Force OCR to run on CPU")
    args = parser.parse_args()

    build_dataset(
        Path(args.image_dir),
        Path(args.output),
        eval_ratio=args.eval_ratio,
        min_score=args.min_score,
        iou_threshold=args.iou_threshold,
        lang=args.lang,
        use_gpu=not args.cpu,
    )


if __name__ == "__main__":
    main()






