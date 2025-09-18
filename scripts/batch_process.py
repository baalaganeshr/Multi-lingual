from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import SUPPORTED_ENGINES, process_images

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def discover_images(root: Path, recursive: bool = True) -> list[str]:
    if recursive:
        iterator = root.rglob("*")
    else:
        iterator = root.iterdir()
    return [str(p) for p in iterator if p.suffix.lower() in SUPPORTED_EXTENSIONS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch process document images for PS-05")
    parser.add_argument("input_dir", help="Directory containing input images")
    parser.add_argument("output_dir", help="Directory to store JSON outputs")
    parser.add_argument(
        "--engine",
        default="ensemble",
        choices=SUPPORTED_ENGINES,
        help="Detection engine to use (default: ensemble for dominant performance)",
    )
    parser.add_argument(
        "--include-content",
        action="store_true",
        help="Include OCR text/metadata when supported (Paddle engine)",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Primary language hint for Paddle engine",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference even if GPU is available (Paddle engine)",
    )
    parser.add_argument(
        "--non-recursive",
        action="store_true",
        help="Process only the top-level of input_dir",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory {input_dir} does not exist")

    image_paths = discover_images(input_dir, recursive=not args.non_recursive)

    if not image_paths:
        raise FileNotFoundError(f"No supported images found in {input_dir}")

    process_images(
        image_paths,
        args.output_dir,
        engine=args.engine,
        include_content=args.include_content,
        language_hint=args.language,
        allow_gpu=not args.cpu,
    )


if __name__ == "__main__":
    main()
