"""End-to-end pipeline entry points."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .detection import DocumentLayoutDetector
from .preprocessing import preprocess_image

try:  # pragma: no cover - optional dependency
    from .paddle_engine import PaddleConfig, PaddleLayoutEngine
except ImportError:  # pragma: no cover
    PaddleLayoutEngine = None  # type: ignore
    PaddleConfig = None  # type: ignore

try:  # pragma: no cover - optional dependency
    from .layoutlm_engine import LayoutLMConfig, LayoutLMEngine
except ImportError:  # pragma: no cover
    LayoutLMEngine = None  # type: ignore
    LayoutLMConfig = None  # type: ignore

try:  # pragma: no cover - optional dependency
    from .qwen_engine import QwenConfig, QwenVLEngine
except ImportError:  # pragma: no cover
    QwenVLEngine = None  # type: ignore
    QwenConfig = None  # type: ignore

try:  # pragma: no cover - optional dependency
    from .ensemble import DominantEnsemble, EnsembleConfig, create_winning_ensemble
except ImportError:  # pragma: no cover
    DominantEnsemble = None  # type: ignore
    EnsembleConfig = None  # type: ignore
    create_winning_ensemble = None  # type: ignore

DetectorType = Union[DocumentLayoutDetector, "PaddleLayoutEngine", "LayoutLMEngine"]

ENGINE_CLASSICAL = "classical"
ENGINE_PADDLE = "paddle"
ENGINE_LAYOUTLM = "layoutlm" 
ENGINE_QWEN = "qwen"
ENGINE_ENSEMBLE = "ensemble"
SUPPORTED_ENGINES: Sequence[str] = (ENGINE_CLASSICAL, ENGINE_PADDLE, ENGINE_LAYOUTLM, ENGINE_QWEN, ENGINE_ENSEMBLE)
SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def _init_detector(
    engine: str,
    language_hint: Optional[str],
    allow_gpu: bool,
    layoutlm_device: str,
    layoutlm_ocr_lang: str,
    layoutlm_ocr_use_gpu: bool,
    layoutlm_threshold: float,
) -> DetectorType:
    engine = engine.lower()
    
    if engine == ENGINE_ENSEMBLE:
        if DominantEnsemble is None or create_winning_ensemble is None:
            raise ImportError(
                "Ensemble system not available. Please run setup_dominant_system.py first."
            )
        return create_winning_ensemble()
    
    if engine == ENGINE_QWEN:
        if QwenVLEngine is None or QwenConfig is None:
            raise ImportError(
                "Qwen2.5-VL not available. Please install Ollama and run: ollama pull qwen2.5-vl:7b"
            )
        config = QwenConfig(
            confidence_threshold=layoutlm_threshold
        )
        return QwenVLEngine(config)
    
    if engine == ENGINE_PADDLE:
        if PaddleLayoutEngine is None or PaddleConfig is None:
            raise ImportError(
                "paddleocr is not installed. Install optional dependencies (requirements-paddle.txt)."
            )
        config = PaddleConfig(
            lang=language_hint or "en",
            use_gpu=allow_gpu,
        )
        return PaddleLayoutEngine(config)

    if engine == ENGINE_LAYOUTLM:
        if LayoutLMEngine is None or LayoutLMConfig is None:
            raise ImportError(
                "LayoutLMv3 optional dependencies missing. Install requirements-layoutlm.txt and paddleocr."
            )
        config = LayoutLMConfig(
            lang=language_hint or layoutlm_ocr_lang,
            device=layoutlm_device,
            ocr_lang=layoutlm_ocr_lang,
            use_gpu_ocr=layoutlm_ocr_use_gpu,
            confidence_threshold=layoutlm_threshold,
        )
        return LayoutLMEngine(config)

    return DocumentLayoutDetector()


def process_image(
    image_path: str,
    detector: DetectorType | None = None,
    *,
    engine: str = ENGINE_CLASSICAL,
    include_content: bool = False,
    language_hint: Optional[str] = None,
    allow_gpu: bool = True,
    layoutlm_device: str = "auto",
    layoutlm_ocr_lang: str = "en",
    layoutlm_ocr_use_gpu: bool = True,
    layoutlm_threshold: float = 0.5,
) -> dict:
    """Process a single image and return PS-05 compliant JSON structure."""

    engine = engine.lower()
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"Unsupported engine '{engine}'. Choose from {SUPPORTED_ENGINES}.")

    image, _ = preprocess_image(image_path)

    if detector is None:
        detector = _init_detector(
            engine,
            language_hint,
            allow_gpu,
            layoutlm_device,
            layoutlm_ocr_lang,
            layoutlm_ocr_use_gpu,
            layoutlm_threshold,
        )

    annotations: List[Dict[str, object]]
    if engine == ENGINE_CLASSICAL:
        assert isinstance(detector, DocumentLayoutDetector)
        raw_detections = detector.detect(image)
        annotations = [
            {"bbox": [round(float(v), 2) for v in det["bbox"]], "category_id": int(det["category_id"])}
            for det in raw_detections
        ]
    elif engine == ENGINE_PADDLE:
        assert PaddleLayoutEngine is not None
        assert isinstance(detector, PaddleLayoutEngine)
        annotations = detector.detect(image, include_content=include_content)
    else:  # LayoutLM
        assert LayoutLMEngine is not None
        assert isinstance(detector, LayoutLMEngine)
        annotations = detector.detect(image)

    return {"file_name": Path(image_path).name, "annotations": annotations}


def process_images(
    image_paths: Iterable[str],
    output_dir: str,
    *,
    engine: str = ENGINE_CLASSICAL,
    include_content: bool = False,
    language_hint: Optional[str] = None,
    allow_gpu: bool = True,
    layoutlm_device: str = "auto",
    layoutlm_ocr_lang: str = "en",
    layoutlm_ocr_use_gpu: bool = True,
    layoutlm_threshold: float = 0.5,
) -> List[Path]:
    detector = _init_detector(
        engine,
        language_hint,
        allow_gpu,
        layoutlm_device,
        layoutlm_ocr_lang,
        layoutlm_ocr_use_gpu,
        layoutlm_threshold,
    )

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
            layoutlm_device=layoutlm_device,
            layoutlm_ocr_lang=layoutlm_ocr_lang,
            layoutlm_ocr_use_gpu=layoutlm_ocr_use_gpu,
            layoutlm_threshold=layoutlm_threshold,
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
        help="Primary language hint for Paddle/LayoutLM OCR (default: en).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference even if GPU is available (Paddle engine).",
    )
    parser.add_argument(
        "--layoutlm-device",
        default="auto",
        help="Device identifier for LayoutLM engine (auto/cpu/cuda:0/etc).",
    )
    parser.add_argument(
        "--layoutlm-ocr-lang",
        default="en",
        help="Language code for LayoutLM OCR backend (default: en).",
    )
    parser.add_argument(
        "--layoutlm-ocr-cpu",
        action="store_true",
        help="Force LayoutLM OCR backend to run on CPU even if GPU is available.",
    )
    parser.add_argument(
        "--layoutlm-threshold",
        type=float,
        default=0.5,
        help="Minimum OCR confidence to keep tokens for LayoutLM (default: 0.5).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    allow_gpu = not args.cpu

    image_kwargs = dict(
        engine=args.engine,
        include_content=args.include_content,
        language_hint=args.language,
        allow_gpu=allow_gpu,
        layoutlm_device=args.layoutlm_device,
        layoutlm_ocr_lang=args.layoutlm_ocr_lang,
        layoutlm_ocr_use_gpu=not args.layoutlm_ocr_cpu,
        layoutlm_threshold=args.layoutlm_threshold,
    )

    if input_path.is_dir():
        image_paths = _collect_images(input_path)
        if not image_paths:
            raise FileNotFoundError(f"No images found in {input_path}")
        written = process_images(image_paths, str(output_path), **image_kwargs)
        print(f"Wrote {len(written)} JSON files to {output_path}")
    else:
        result = process_image(str(input_path), **image_kwargs)
        output_file = output_path
        if output_path.is_dir():
            output_file = output_path / (input_path.stem + ".json")
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote {output_file}")


if __name__ == "__main__":
    main()
