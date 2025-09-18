"""LayoutLMv3-based document layout engine."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:  # pragma: no cover - optional dependency
    import torch
    from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    LayoutLMv3ForTokenClassification = None  # type: ignore
    LayoutLMv3Processor = None  # type: ignore

try:  # pragma: no cover - optional dependency
    from paddleocr import PaddleOCR
except ImportError:  # pragma: no cover
    PaddleOCR = None  # type: ignore


@dataclass
class LayoutLMConfig:
    model_name: str = "microsoft/layoutlmv3-base"
    device: str = "auto"
    ocr_lang: str = "en"
    use_gpu_ocr: bool = True
    confidence_threshold: float = 0.5


class LayoutLMEngine:
    """Hybrid OCR + LayoutLM pipeline that outputs PS-05 annotations."""

    BASE_LABEL_MAPPING = {
        "O": None,
        "PAGE-HEADER": 2,
        "HEADER": 2,
        "TITLE": 2,
        "SUBTITLE": 2,
        "QUESTION": 1,
        "ANSWER": 1,
        "TEXT": 1,
        "PARAGRAPH": 1,
        "LIST": 3,
        "LIST-ITEM": 3,
        "TABLE": 4,
        "TABLE-CELL": 4,
        "FIGURE": 5,
        "PICTURE": 5,
        "CHART": 5,
        "CAPTION": 5,
        "FOOTNOTE": 1,
        "FOOTER": 1,
    }

    def __init__(self, config: Optional[LayoutLMConfig] = None) -> None:
        if LayoutLMv3Processor is None or LayoutLMv3ForTokenClassification is None or torch is None:
            raise ImportError(
                "LayoutLMv3 dependencies not installed. Install optional requirements from requirements-layoutlm.txt."
            )
        if PaddleOCR is None:
            raise ImportError(
                "PaddleOCR is required as the OCR backend for LayoutLM. Install requirements-paddle.txt."
            )

        self.config = config or LayoutLMConfig()
        self.device = self._resolve_device(self.config.device)

        self.processor = LayoutLMv3Processor.from_pretrained(self.config.model_name)
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(self.config.model_name)
        self.model.to(self.device)
        self.model.eval()

        self.id2label = self.model.config.id2label
        self.label_mapping = self._build_label_mapping(self.id2label)

        self.ocr = PaddleOCR(use_angle_cls=True, lang=self.config.ocr_lang, use_gpu=self.config.use_gpu_ocr)

    # ------------------------------------------------------------------
    def detect(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Return PS-05 annotations using LayoutLMv3 classification."""
        ocr_words, ocr_boxes = self._run_ocr(image)
        if not ocr_words:
            return []

        encoded = self.processor(
            image,
            words=ocr_words,
            boxes=self._scale_boxes_to_1000(ocr_boxes, image.shape[1], image.shape[0]),
            return_tensors="pt",
            padding="max_length",
            truncation=True,
        )
        tensors = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**tensors)
        predictions = outputs.logits.argmax(-1).squeeze(0).tolist()

        token_word_mapping = encoded.word_ids(batch_index=0)

        word_labels = self._aggregate_word_labels(predictions, token_word_mapping)
        annotations = self._merge_words_to_regions(word_labels, ocr_words, ocr_boxes)
        return annotations

    # ------------------------------------------------------------------
    def _run_ocr(self, image: np.ndarray) -> Tuple[List[str], List[Tuple[float, float, float, float]]]:
        result = self.ocr.ocr(image, cls=True)
        words: List[str] = []
        boxes: List[Tuple[float, float, float, float]] = []

        if not result:
            return words, boxes

        for line in result:
            for entry in line:
                bbox = entry[0]
                text = entry[1][0]
                score = entry[1][1]
                if score is not None and score < self.config.confidence_threshold:
                    continue
                x_coords = [pt[0] for pt in bbox]
                y_coords = [pt[1] for pt in bbox]
                x1, x2 = float(min(x_coords)), float(max(x_coords))
                y1, y2 = float(min(y_coords)), float(max(y_coords))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                clean_text = text.strip() or "[UNK]"
                words.append(clean_text)
                boxes.append((x1, y1, x2, y2))
        return words, boxes

    # ------------------------------------------------------------------
    @staticmethod
    def _scale_boxes_to_1000(
        boxes: List[Tuple[float, float, float, float]],
        width: int,
        height: int,
    ) -> List[List[int]]:
        scaled: List[List[int]] = []
        for x1, y1, x2, y2 in boxes:
            scaled.append(
                [
                    int(1000 * x1 / max(width, 1)),
                    int(1000 * y1 / max(height, 1)),
                    int(1000 * x2 / max(width, 1)),
                    int(1000 * y2 / max(height, 1)),
                ]
            )
        return scaled

    # ------------------------------------------------------------------
    def _aggregate_word_labels(
        self,
        predictions: List[int],
        token_word_mapping: Optional[List[Optional[int]]],
    ) -> List[Optional[int]]:
        if token_word_mapping is None:
            raise RuntimeError("Token to word mapping is unavailable for LayoutLM processor")

        word_labels: Dict[int, List[int]] = {}
        for token_idx, word_idx in enumerate(token_word_mapping):
            if word_idx is None:
                continue
            label_id = predictions[token_idx]
            word_labels.setdefault(word_idx, []).append(label_id)

        final_labels: List[Optional[int]] = []
        max_word_index = max(word_labels.keys(), default=-1)
        for i in range(max_word_index + 1):
            label_ids = word_labels.get(i)
            if not label_ids:
                final_labels.append(None)
                continue
            # Majority vote per word
            label_id = max(set(label_ids), key=label_ids.count)
            final_labels.append(label_id)
        return final_labels

    # ------------------------------------------------------------------
    def _merge_words_to_regions(
        self,
        word_labels: List[Optional[int]],
        words: List[str],
        boxes: List[Tuple[float, float, float, float]],
    ) -> List[Dict[str, Any]]:
        grouped: Dict[int, List[Tuple[float, float, float, float]]] = {}
        for idx, label_id in enumerate(word_labels):
            if label_id is None or idx >= len(words) or idx >= len(boxes):
                continue
            category_id = self.label_mapping.get(label_id)
            label_name = self.id2label.get(label_id, "O")
            if category_id is None:
                category_id = self._label_to_category(label_name)
            if category_id is None:
                continue
            grouped.setdefault(category_id, []).append(boxes[idx])

        annotations: List[Dict[str, Any]] = []
        for category_id, bbox_list in grouped.items():
            merged_boxes = self._merge_contiguous_boxes(bbox_list)
            for x1, y1, x2, y2 in merged_boxes:
                annotations.append(
                    {
                        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                        "category_id": category_id,
                    }
                )
        return annotations

    # ------------------------------------------------------------------
    def _merge_contiguous_boxes(
        self,
        boxes: List[Tuple[float, float, float, float]],
        overlap_threshold: float = 0.3,
    ) -> List[Tuple[float, float, float, float]]:
        if not boxes:
            return []
        boxes_sorted = sorted(boxes, key=lambda b: (b[1], b[0]))
        merged: List[Tuple[float, float, float, float]] = []
        current = list(boxes_sorted[0])
        for box in boxes_sorted[1:]:
            iou = self._iou(current, box)
            if iou > overlap_threshold:
                current[0] = min(current[0], box[0])
                current[1] = min(current[1], box[1])
                current[2] = max(current[2], box[2])
                current[3] = max(current[3], box[3])
            else:
                merged.append(tuple(current))
                current = list(box)
        merged.append(tuple(current))
        return merged

    # ------------------------------------------------------------------
    @staticmethod
    def _iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
        xa1, ya1, xa2, ya2 = box_a
        xb1, yb1, xb2, yb2 = box_b
        inter_x1 = max(xa1, xb1)
        inter_y1 = max(ya1, yb1)
        inter_x2 = min(xa2, xb2)
        inter_y2 = min(ya2, yb2)
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        area_a = max(0.0, (xa2 - xa1)) * max(0.0, (ya2 - ya1))
        area_b = max(0.0, (xb2 - xb1)) * max(0.0, (yb2 - yb1))
        union = area_a + area_b - inter_area
        if union <= 0:
            return 0.0
        return inter_area / union

    # ------------------------------------------------------------------
    def _label_to_category(self, label: str) -> Optional[int]:
        label_upper = label.replace("B-", "").replace("I-", "").replace("S-", "").replace("E-", "").upper()
        return self.BASE_LABEL_MAPPING.get(label_upper)

    # ------------------------------------------------------------------
    def _resolve_device(self, device_preference: str) -> Any:
        if device_preference == "auto":
            if torch.backends.mps.is_available():  # pragma: no cover - macOS
                return torch.device("mps")
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        if device_preference.lower() == "cpu":
            return torch.device("cpu")
        if device_preference.lower().startswith("cuda"):
            return torch.device(device_preference)
        return torch.device(device_preference)

    # ------------------------------------------------------------------
    def _build_label_mapping(self, id2label: Dict[int, str]) -> Dict[int, Optional[int]]:
        mapping: Dict[int, Optional[int]] = {}
        for idx, label in id2label.items():
            mapping[idx] = self._label_to_category(label)
        return mapping


__all__ = ["LayoutLMEngine", "LayoutLMConfig"]



