# PS-05 Document Layout Detection

Hybrid solution pairing a classical OpenCV baseline with an optional PaddleOCR PP-Structure pipeline for richer OCR, language identification, and table summaries. The Docker image now bundles all dependencies (torch CPU, paddlepaddle 3.1.1, paddleocr 3.2.0) so you can run the heavy model even if your host Python setup has conflicts.

## Project Structure
```
AI-MULTI/
+-- Dockerfile
+-- data/
+-- outputs/
+-- requirements.txt
+-- requirements-paddle.txt
+-- setup_env.ps1
+-- setup_env.sh
+-- src/
¦   +-- __init__.py
¦   +-- detection.py
¦   +-- init.py
¦   +-- language.py
¦   +-- nms.py
¦   +-- paddle_engine.py
¦   +-- pipeline.py
¦   +-- preprocessing.py
+-- scripts/
¦   +-- batch_process.py
¦   +-- create_submission_zip.py
¦   +-- extract_dataset.py
+-- tests/
¦   +-- validate_outputs.py
+-- README.md
```

## Environment Setup (Native)
1. Create and activate a virtual environment:
   - Linux/macOS: `bash setup_env.sh .venv`
   - Windows PowerShell: `powershell -ExecutionPolicy Bypass -File setup_env.ps1`
2. Activate it (`source .venv/bin/activate` or `.\\.venv\\Scripts\\Activate.ps1`).
3. Install baseline dependencies: `pip install -r requirements.txt`.
4. **Optional (Paddle pipeline on host)**:
   - `pip install paddlepaddle==3.1.1` (or matching GPU wheel, e.g. `paddlepaddle-gpu==3.1.1.post118`).
   - `pip install -r requirements-paddle.txt`.
   - If `paddleocr` pulls `modelscope` and complains about PyTorch, install the CPU wheel: `pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu`.

## Core Commands
1. `python scripts/extract_dataset.py train_PS05.zip MOCK_DATA.zip`
   - Extracts archives into `data/train/` and `data/mock/`.
2. Classical layout baseline:
   ```bash
   python scripts/batch_process.py data/mock outputs/mock_json
   ```
3. PaddleOCR-enhanced layout + OCR (requires optional deps or Docker image):
   ```bash
   python scripts/batch_process.py data/mock outputs/mock_json_paddle \
       --engine paddle --include-content --language en
   # add --cpu to force CPU inference if no GPU pass-through is available
   ```
4. Package predictions: `python scripts/create_submission_zip.py outputs/mock_json submission.zip`
5. Smoke test: `python tests/validate_outputs.py`

## Docker Workflow
1. Build the image (installs classical + Paddle stacks):
   ```bash
   docker build -t ps05-layout .
   ```
2. Run commands inside the container while mounting your workspace:
   ```bash
   # Extract archives once
   docker run --rm -v $PWD:/workspace -w /workspace ps05-layout \
       python scripts/extract_dataset.py train_PS05.zip MOCK_DATA.zip

   # Classical engine
   docker run --rm -v $PWD:/workspace -w /workspace ps05-layout \
       python scripts/batch_process.py data/mock outputs/mock_json

   # Paddle engine with OCR content (CPU by default inside container)
   docker run --rm -v $PWD:/workspace -w /workspace ps05-layout \
       python scripts/batch_process.py data/mock outputs/mock_json_paddle \
           --engine paddle --include-content --language en --cpu

   # Package + validation
   docker run --rm -v $PWD:/workspace -w /workspace ps05-layout \
       python scripts/create_submission_zip.py outputs/mock_json submission.zip
   docker run --rm -v $PWD:/workspace -w /workspace ps05-layout \
       python tests/validate_outputs.py
   ```
   *(Use `${PWD}` on PowerShell.)*

To leverage GPU acceleration inside Docker, run with `--gpus all` and omit `--cpu` in the Paddle command.

## Pipeline Highlights
- **Preprocessing**: denoising + deskew with Pillow fallback.
- **Classical Layout**: MSER-driven text, morphological tables, contour figures, per-class NMS.
- **Paddle Layout**: wraps PP-StructureV3 to output PS-05 categories, text lines, language guesses, and table HTML with light summaries.
- **Pipeline CLI**: engine selector, recursive discovery, CPU/GPU toggles, and optional content capture.

## Reliability & Tooling
- `tests/validate_outputs.py` still exercises the classical path to ensure schema compliance.
- `scripts/create_submission_zip.py` validates JSON before zipping.
- `scripts/extract_dataset.py` handles multiple archives in one go.

## Suggested Next Steps
- Benchmark classical vs Paddle outputs on a validation slice.
- Feed Paddle table or figure crops into your chosen LLM (Ollama/HuggingFace) for Stage-2 narrative tasks.
- Cache Paddle model weights (`~/.paddleocr/`) to speed up repeated Docker runs.
- Extend JSON schema with natural-language descriptions when organisers publish Stage-2 specs.
