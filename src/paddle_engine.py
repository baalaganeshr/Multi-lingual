"""Integration with PaddleOCR PP-Structure for document layout."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Type

import numpy as np

from .language import detect_language

try:  # pragma: no cover - optional dependency
    import paddle
except ImportError:  # pragma: no cover - optional dependency
    paddle = None  # type: ignore

try:  # pragma: no cover - optional dependency
    import paddleocr
except ImportError:  # pragma: no cover - optional dependency
    paddleocr = None  # type: ignore


@dataclass
class PaddleConfig:
    lang: str = "en"
    use_gpu: bool = True
    show_log: bool = False
    include_layout: bool = True
    include_table: bool = True


class PaddleLayoutEngine:
    """Wrapper around PaddleOCR PP-Structure (v2/v3) for layout + OCR."""

    TYPE_TO_CATEGORY = {
        "text": 1,
        "paragraph": 1,
        "title": 2,
        "heading": 2,
        "list": 3,
        "table": 4,
        "figure": 5,
        "chart": 5,
        "image": 5,
        "seal": 5,
    }

    def __init__(self, config: Optional[PaddleConfig] = None) -> None:
        if paddleocr is None:
            raise ImportError(
                "paddleocr is not installed. Install the optional dependencies from requirements-paddle.txt."
            )

        self.config = config or PaddleConfig()

        if paddle is not None:
            try:
                if self.config.use_gpu and paddle.device.is_compiled_with_cuda():
                    paddle.set_device("gpu")
                else:
                    paddle.set_device("cpu")
            except Exception:
                pass

        self.backend_cls = self._resolve_backend()
        init_params = {}
        try:
            from inspect import signature

            params = signature(self.backend_cls.__init__).parameters
        except Exception:
            params = {}
        if "lang" in params:
            init_params["lang"] = self.config.lang
        if "show_log" in params:
            init_params["show_log"] = self.config.show_log
        self.engine = self.backend_cls(**init_params)

    @staticmethod
    def _resolve_backend() -> Type[Any]:
        if paddleocr is None:
            raise ImportError("paddleocr is not installed")

        backend = getattr(paddleocr, "PPStructureV3", None)
        if backend is not None:
            return backend

        backend = getattr(paddleocr, "PPStructure", None)
        if backend is not None:
            return backend

        raise ImportError("PPStructure backend not found in paddleocr installation")

    # ------------------------------------------------------------------
    def analyse(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Run PP-Structure and return raw results."""
        if hasattr(self.engine, "predict"):
            output = self.engine.predict(image)
        else:
            output = self.engine(image)
        # Some versions wrap output in dict under "layout" key.
        if isinstance(output, dict) and "layout" in output:
            return output["layout"] or []
        return output or []

    # ------------------------------------------------------------------
    def detect(self, image: np.ndarray, include_content: bool = False) -> List[Dict[str, Any]]:
        raw_results = self.analyse(image)
        annotations: List[Dict[str, Any]] = []

        for region in raw_results:
            region_type = (region.get("type") or region.get("label") or "").lower()
            category_id = self.TYPE_TO_CATEGORY.get(region_type)
            if category_id is None:
                continue

            bbox = region.get("bbox") or region.get("poly")
            if isinstance(bbox, list) and len(bbox) >= 4 and not isinstance(bbox[0], list):
                x1, y1, x2, y2 = bbox[:4]
            elif isinstance(bbox, list) and bbox and isinstance(bbox[0], (list, tuple)):
                xs = [pt[0] for pt in bbox]
                ys = [pt[1] for pt in bbox]
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
            else:
                continue

            x, y = float(x1), float(y1)
            w = float(x2 - x1)
            h = float(y2 - y1)
            if w <= 1 or h <= 1:
                continue

            annotation: Dict[str, Any] = {
                "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                "category_id": category_id,
            }

            if include_content:
                content = self._extract_content(region, category_id)
                annotation.update(content)

            annotations.append(annotation)

        return annotations

    # ------------------------------------------------------------------
    def _extract_content(self, region: Dict[str, Any], category_id: int) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        region_res = region.get("res")

        if category_id in (1, 2, 3):
            if isinstance(region_res, list):
                lines = [entry.get("text", "") for entry in region_res if isinstance(entry, dict)]
                lines = [line for line in lines if line]
                if lines:
                    payload["text_lines"] = lines
                    detected_lang = detect_language(" ".join(lines))
                    if detected_lang:
                        payload["language"] = detected_lang
        elif category_id == 4:
            if isinstance(region_res, dict):
                html = region_res.get("html") or region_res.get("structure")
                if html:
                    payload["table_html"] = html
                    summary = summarise_table_html(html)
                    if summary:
                        payload["table_summary"] = summary
        elif category_id == 5:
            if isinstance(region_res, str) and region_res.strip():
                payload["description"] = region_res.strip()
        return {k: v for k, v in payload.items() if v}


def summarise_table_html(html: str) -> Optional[str]:
    """Generate a lightweight summary from table HTML."""
    if not html:
        return None
    try:
        rows = html.count("<tr")
        cols = html.split("<tr", 1)[1].count("<td") if "<tr" in html else 0
    except Exception:
        return None
    if rows <= 0 or cols <= 0:
        return None
    return f"Table with approximately {rows} rows and {max(1, cols)} columns."


__all__ = ["PaddleLayoutEngine", "PaddleConfig"]






