"""Detection pipeline for PS-05 document layout challenge."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .nms import nms_by_class

BBox = Tuple[float, float, float, float]


@dataclass
class Detection:
    bbox: BBox
    category_id: int
    score: float = 1.0

    def to_dict(self) -> dict:
        return {"bbox": [float(v) for v in self.bbox], "category_id": self.category_id, "score": float(self.score)}


class DocumentLayoutDetector:
    """Layout detector combining MSER, morphology, and contour analysis."""

    def __init__(self, nms_threshold: float = 0.45) -> None:
        self.mser = cv2.MSER_create(5, 60, 8000)
        self.nms_threshold = nms_threshold
        self.min_text_area_ratio = 0.0003
        self.min_table_area_ratio = 0.01
        self.min_figure_area_ratio = 0.01

    def detect(self, image: np.ndarray) -> List[dict]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            15,
        )

        text_detections, text_mask = self._detect_text_title_list(image, gray, binary)
        table_detections, table_mask = self._detect_tables(gray, binary)
        figure_detections = self._detect_figures(image, text_mask, table_mask)

        detections = [det.to_dict() for det in text_detections + table_detections + figure_detections]
        detections = nms_by_class(detections, threshold=self.nms_threshold)
        for det in detections:
            det.pop("score", None)
        return detections

    # ------------------------------------------------------------------
    # Text, title, and list detection
    # ------------------------------------------------------------------
    def _detect_text_title_list(
        self,
        image: np.ndarray,
        gray: np.ndarray,
        binary: np.ndarray,
    ) -> Tuple[List[Detection], np.ndarray]:
        h, w = gray.shape
        regions, _ = self.mser.detectRegions(gray)
        seed_mask = np.zeros_like(gray)
        for region in regions:
            hull = cv2.convexHull(region.reshape(-1, 1, 2))
            cv2.drawContours(seed_mask, [hull], -1, 255, -1)

        if len(regions) == 0 or cv2.countNonZero(seed_mask) < 25:
            seed_mask = self._fallback_text_mask(binary)
        else:
            seed_mask = cv2.bitwise_and(seed_mask, binary)

        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        text_mask = cv2.dilate(seed_mask, dilate_kernel, iterations=1)

        if cv2.countNonZero(text_mask) < 25:
            text_mask = self._fallback_text_mask(binary)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(text_mask, connectivity=8)

        detections: List[Detection] = []
        image_area = float(h * w)
        for idx in range(1, num_labels):
            x = stats[idx, cv2.CC_STAT_LEFT]
            y = stats[idx, cv2.CC_STAT_TOP]
            w_box = stats[idx, cv2.CC_STAT_WIDTH]
            h_box = stats[idx, cv2.CC_STAT_HEIGHT]
            area = stats[idx, cv2.CC_STAT_AREA]

            if w_box < 8 or h_box < 8:
                continue
            if area / image_area < self.min_text_area_ratio:
                continue

            roi = binary[y : y + h_box, x : x + w_box]
            category = self._classify_text_component(x, y, w_box, h_box, roi, image.shape)
            density = float(np.count_nonzero(roi) / (roi.size + 1e-6))
            score = 0.5 + min(0.5, density)
            detections.append(Detection((x, y, w_box, h_box), category, score))

        if not detections:
            # Fallback to connected components without MSER guidance.
            detections = self._fallback_text_components(binary, image.shape)
            text_mask = self._fallback_text_mask(binary)

        return detections, text_mask

    def _fallback_text_mask(self, binary: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.dilate(binary, kernel, iterations=2)
        return mask

    def _fallback_text_components(self, binary: np.ndarray, image_shape: Tuple[int, int, int]) -> List[Detection]:
        h, w = image_shape[:2]
        image_area = float(h * w)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(binary, kernel, iterations=1)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=8)
        detections: List[Detection] = []
        for idx in range(1, num_labels):
            x = stats[idx, cv2.CC_STAT_LEFT]
            y = stats[idx, cv2.CC_STAT_TOP]
            w_box = stats[idx, cv2.CC_STAT_WIDTH]
            h_box = stats[idx, cv2.CC_STAT_HEIGHT]
            area = stats[idx, cv2.CC_STAT_AREA]
            if area / image_area < self.min_text_area_ratio:
                continue
            category = self._classify_text_component(x, y, w_box, h_box, binary[y : y + h_box, x : x + w_box], image_shape)
            detections.append(Detection((x, y, w_box, h_box), category, 0.4))
        return detections

    def _classify_text_component(
        self,
        x: int,
        y: int,
        w_box: int,
        h_box: int,
        roi: np.ndarray,
        image_shape: Tuple[int, int, int],
    ) -> int:
        height, width = image_shape[:2]
        area = w_box * h_box
        roi_resized = cv2.resize(roi, (min(w_box, 256), min(h_box, 256)), interpolation=cv2.INTER_NEAREST)
        rows = np.sum(roi_resized > 0, axis=1)
        non_zero_rows = np.where(rows > 0)[0]

        is_title = False
        if y < 0.2 * height and h_box > 0.045 * height and w_box > 0.4 * width:
            is_title = True
        elif h_box > 0.12 * height:
            is_title = True

        if is_title:
            return 2

        if len(non_zero_rows) >= 3:
            first_cols = []
            for row_idx in non_zero_rows:
                cols = np.where(roi_resized[row_idx] > 0)[0]
                if cols.size:
                    first_cols.append(cols[0])
            if first_cols:
                variance = np.std(first_cols)
                left_density = np.mean(first_cols) / (roi_resized.shape[1] + 1e-6)
                if variance > 5 and left_density < 0.5:
                    return 3  # Likely a bullet/numbered list.

        # Dense compact blocks are treated as body text.
        if area < 0.02 * width * height:
            return 1

        return 1

    # ------------------------------------------------------------------
    # Table detection
    # ------------------------------------------------------------------
    def _detect_tables(self, gray: np.ndarray, binary: np.ndarray) -> Tuple[List[Detection], np.ndarray]:
        h, w = gray.shape
        image_area = float(h * w)

        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, w // 20), 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, h // 20)))

        horizontal = cv2.erode(binary, horizontal_kernel, iterations=1)
        horizontal = cv2.dilate(horizontal, horizontal_kernel, iterations=1)

        vertical = cv2.erode(binary, vertical_kernel, iterations=1)
        vertical = cv2.dilate(vertical, vertical_kernel, iterations=1)

        table_mask = cv2.addWeighted(horizontal, 0.5, vertical, 0.5, 0.0)
        table_mask = cv2.erode(table_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
        table_mask = cv2.dilate(table_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=2)

        contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[Detection] = []
        mask = np.zeros_like(binary)

        for contour in contours:
            x, y, w_box, h_box = cv2.boundingRect(contour)
            area = w_box * h_box
            if area / image_area < self.min_table_area_ratio:
                continue
            if w_box < 40 or h_box < 30:
                continue
            fill_ratio = float(cv2.countNonZero(table_mask[y : y + h_box, x : x + w_box])) / (area + 1e-6)
            if fill_ratio < 0.15:
                continue
            cv2.rectangle(mask, (x, y), (x + w_box, y + h_box), 255, -1)
            score = min(1.0, fill_ratio + area / image_area)
            detections.append(Detection((x, y, w_box, h_box), 4, score))

        if not detections:
            # Fallback: search for large rectangular blocks with strong line presence.
            fallback = self._fallback_table_detection(gray)
            detections.extend(fallback)
            for det in fallback:
                x, y, w_box, h_box = map(int, det.bbox)
                cv2.rectangle(mask, (x, y), (x + w_box, y + h_box), 255, -1)

        return detections, mask

    def _fallback_table_detection(self, gray: np.ndarray) -> List[Detection]:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape
        image_area = float(h * w)
        detections: List[Detection] = []
        for contour in contours:
            x, y, w_box, h_box = cv2.boundingRect(contour)
            area = w_box * h_box
            if area / image_area < self.min_table_area_ratio:
                continue
            aspect = w_box / (h_box + 1e-6)
            if aspect < 0.5:
                continue
            detections.append(Detection((x, y, w_box, h_box), 4, 0.5))
        return detections

    # ------------------------------------------------------------------
    # Figure detection
    # ------------------------------------------------------------------
    def _detect_figures(
        self,
        image: np.ndarray,
        text_mask: np.ndarray,
        table_mask: np.ndarray,
    ) -> List[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 150)
        dilated = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=2)

        suppress_mask = np.zeros_like(dilated)
        if text_mask is not None:
            suppress_mask = cv2.bitwise_or(suppress_mask, text_mask)
        if table_mask is not None:
            suppress_mask = cv2.bitwise_or(suppress_mask, table_mask)

        if cv2.countNonZero(suppress_mask) > 0:
            dilated = cv2.bitwise_and(dilated, cv2.bitwise_not(suppress_mask))

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape
        image_area = float(h * w)

        detections: List[Detection] = []
        for contour in contours:
            x, y, w_box, h_box = cv2.boundingRect(contour)
            area = w_box * h_box
            if area / image_area < self.min_figure_area_ratio:
                continue
            if w_box < 40 or h_box < 40:
                continue
            roi = gray[y : y + h_box, x : x + w_box]
            variance = float(np.var(roi) / 255.0)
            if variance < 5:
                continue
            detections.append(Detection((x, y, w_box, h_box), 5, min(1.0, variance / 50.0)))

        if not detections:
            detections = self._fallback_figure_detection(image, suppress_mask)
        return detections

    def _fallback_figure_detection(self, image: np.ndarray, suppress_mask: np.ndarray) -> List[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if cv2.countNonZero(suppress_mask) > 0:
            thresh = cv2.bitwise_and(thresh, cv2.bitwise_not(suppress_mask))
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape
        image_area = float(h * w)
        detections: List[Detection] = []
        for contour in contours:
            x, y, w_box, h_box = cv2.boundingRect(contour)
            area = w_box * h_box
            if area / image_area < self.min_figure_area_ratio:
                continue
            detections.append(Detection((x, y, w_box, h_box), 5, 0.35))
        return detections


__all__ = ["DocumentLayoutDetector"]
