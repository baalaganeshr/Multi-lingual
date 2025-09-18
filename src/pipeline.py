"""End-to-end pipeline entry points."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from .detection import DocumentLayoutDetector
from .preprocessing import preprocess_image

try:
    from .paddle_engine import PaddleConfig, PaddleLayoutEngine
except ImportError:  # pragma: no cover - optional dependency
    PaddleLayoutEngine = None  # type: ignore
    PaddleConfig = None  # type: ignore


ENGINE_CLASSICAL = "classical"
ENGINE_PADDLE = "paddle"
SUPPORTED_ENGINES: Sequence[str] = (ENGINE_CLASSICAL, ENGINE_PADDLE)
SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def process_image(
    image_path: str,
    detector: DocumentLayoutDetector | PaddleLayoutEngine | None = None,
    *,
    engine: str = ENGINE_CLASSICAL,
    include_content: bool = False,
    language_hint: Optional[str] = None,
    allow_gpu: bool = True,
) -> dict:
    """Process a single image and return PS-05 compliant JSON structure."""

    engine = engine.lower()
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"Unsupported engine '{engine}'. Choose from {SUPPORTED_ENGINES}.")

    image, _ = preprocess_image(image_path)

    if engine == ENGINE_PADDLE:
        if PaddleLayoutEngine is None:
            raise ImportError(
                "paddleocr is not installed. Install optional dependencies (requirements-paddle.txt)."
            )
        if detector is None or not isinstance(detector, PaddleLayoutEngine):
            config = PaddleConfig(
                lang=language_hint or "en",
                use_gpu=allow_gpu,
            )
            detector = PaddleLayoutEngine(config)
        detections = detector.detect(image, include_content=include_content)
    else:
        if detector is None or not isinstance(detector, DocumentLayoutDetector):
            detector = DocumentLayoutDetector()
        raw_detections = detector.detect(image)
        detections = []
        for det in raw_detections:
            bbox = [round(float(v), 2) for v in det["bbox"]]
            detections.append({"bbox": bbox, "category_id": int(det["category_id"])})

    return {"file_name": Path(image_path).name, "annotations": detections}


def process_images(
    image_paths: Iterable[str],
    output_dir: str,
    *,
    engine: str = ENGINE_CLASSICAL,
    include_content: bool = False,
    language_hint: Optional[str] = None,
    allow_gpu: bool = True,
) -> List[Path]:
    detector: DocumentLayoutDetector | PaddleLayoutEngine | None = None

    if engine == ENGINE_PADDLE:
        if PaddleLayoutEngine is None:
            raise ImportError(
                "paddleocr is not installed. Install optional dependencies (requirements-paddle.txt)."
            )
        config = PaddleConfig(lang=language_hint or "en", use_gpu=allow_gpu)
        detector = PaddleLayoutEngine(config)
    else:
        detector = DocumentLayoutDetector()

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    written_files: List[Path] = []
    for image_path in image_paths:
        result = process_image(
            str(image_path),
            detector,
            engine=engine,
            include_content=include_content,
            language_hint=language_hint,
            allow_gpu=allow_gpu,
        )
        output_path = output_dir_path / (Path(image_path).stem + ".json")
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        written_files.append(output_path)
    return written_files


def _collect_images(directory: Path) -> List[str]:
    paths: List[str] = []
    for ext in SUPPORTED_EXTENSIONS:
        paths.extend(str(p) for p in directory.rglob(f"*{ext}"))
    return paths


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="PS-05 document layout detection pipeline")
    parser.add_argument("input", help="Path to input image or directory containing images")
    parser.add_argument("output", help="Path to output JSON file or directory for batch mode")
    parser.add_argument(
        "--engine",
        default=ENGINE_CLASSICAL,
        choices=SUPPORTED_ENGINES,
        help="Detection engine to use (default: classical)",
    )
    parser.add_argument(
        "--include-content",
        action="store_true",
        help="Include OCR text/metadata when supported (Paddle engine).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Primary language hint for Paddle engine (default: en).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference even if GPU is available (Paddle engine).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    allow_gpu = not args.cpu

    if input_path.is_dir():
        image_paths = _collect_images(input_path)
        if not image_paths:
            raise FileNotFoundError(f"No images found in {input_path}")
        written = process_images(
            image_paths,
            str(output_path),
            engine=args.engine,
            include_content=args.include_content,
            language_hint=args.language,
            allow_gpu=allow_gpu,
        )
        print(f"Wrote {len(written)} JSON files to {output_path}")
    else:
        result = process_image(
            str(input_path),
            engine=args.engine,
            include_content=args.include_content,
            language_hint=args.language,
            allow_gpu=allow_gpu,
        )
        if output_path.is_dir():
            output_path = output_path / (input_path.stem + ".json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
