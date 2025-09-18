"""Preprocessing utilities for document layout detection."""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
from PIL import Image


def load_image(path: str) -> np.ndarray:
    """Load an image from disk using OpenCV with Pillow fallback."""
    image = cv2.imread(path)
    if image is not None:
        return image

    # Fallback using Pillow to better handle exotic encodings.
    pil_image = Image.open(path).convert("RGB")
    image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    return image


def denoise_image(image: np.ndarray) -> np.ndarray:
    """Apply denoising tailored for document images."""
    denoised = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
    denoised = cv2.medianBlur(denoised, 3)
    return denoised


def estimate_skew_angle(image: np.ndarray) -> float:
    """Estimate document skew angle in degrees using minimum area rectangle."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = cv2.bitwise_not(thresh)

    coords = cv2.findNonZero(thresh)
    if coords is None or len(coords) < 5:
        return 0.0

    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle < -45:
        angle = 90 + angle
    return angle


def deskew_image(image: np.ndarray, angle: float | None = None) -> Tuple[np.ndarray, float]:
    """Deskew the image based on the detected angle."""
    if angle is None:
        angle = estimate_skew_angle(image)

    if abs(angle) < 0.5:
        return image, angle

    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, angle


def preprocess_image(path: str) -> Tuple[np.ndarray, float]:
    """Load and preprocess an image returning the processed image and skew angle."""
    image = load_image(path)
    denoised = denoise_image(image)
    deskewed, angle = deskew_image(denoised)
    return deskewed, angle


__all__ = [
    "preprocess_image",
    "deskew_image",
    "estimate_skew_angle",
    "denoise_image",
    "load_image",
]
