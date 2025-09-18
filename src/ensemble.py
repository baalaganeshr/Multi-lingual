"""Ensemble system combining classical CV, LayoutLMv3, and Qwen2.5-VL for dominant PS-05 performance."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from .detection import DocumentLayoutDetector
from .nms import nms_by_class

try:
    from .layoutlm_engine import LayoutLMEngine, LayoutLMConfig
except ImportError:
    LayoutLMEngine = None
    LayoutLMConfig = None

try:
    from .qwen_engine import QwenVLEngine, QwenConfig
except ImportError:
    QwenVLEngine = None
    QwenConfig = None

try:
    from .paddle_engine import PaddleLayoutEngine, PaddleConfig
except ImportError:
    PaddleLayoutEngine = None
    PaddleConfig = None


@dataclass
class EnsembleConfig:
    """Configuration for the ensemble system."""
    # Engine weights (should sum to 1.0)
    classical_weight: float = 0.2
    layoutlm_weight: float = 0.4
    qwen_weight: float = 0.3
    paddle_weight: float = 0.1
    
    # Fusion parameters
    iou_threshold: float = 0.5
    confidence_threshold: float = 0.3
    nms_threshold: float = 0.4
    
    # Performance optimization
    use_parallel: bool = True
    max_inference_time: float = 4.5  # seconds per image
    memory_limit_gb: float = 7.0  # For RTX 3050
    
    # Fallback strategy
    enable_fallback: bool = True
    fallback_engines: List[str] = None
    
    # Content extraction
    extract_content: bool = True
    multilingual_support: bool = True
    
    def __post_init__(self):
        if self.fallback_engines is None:
            self.fallback_engines = ["classical", "paddle"]


class DominantEnsemble:
    """
    Dominant ensemble system for PS-05 document layout detection.
    
    Combines multiple detection engines with confidence-weighted fusion
    to achieve >85% mAP while maintaining sub-5-second processing speed.
    """
    
    def __init__(self, config: Optional[EnsembleConfig] = None) -> None:
        self.config = config or EnsembleConfig()
        self.engines = {}
        self.engine_weights = {}
        self.performance_stats = {}
        
        print("🚀 Initializing Dominant Ensemble System for PS-05...")
        self._initialize_engines()
        self._calibrate_weights()
    
    def _initialize_engines(self) -> None:
        """Initialize all available detection engines."""
        
        # 1. Classical CV Engine (reliable fallback)
        print("📐 Loading Classical CV engine...")
        self.engines["classical"] = DocumentLayoutDetector(nms_threshold=self.config.nms_threshold)
        self.engine_weights["classical"] = self.config.classical_weight
        print("✓ Classical CV engine ready")
        
        # 2. LayoutLMv3 Engine (precision boost)
        if LayoutLMEngine is not None:
            try:
                print("🧠 Loading LayoutLMv3 engine...")
                layoutlm_config = LayoutLMConfig(
                    device="auto",
                    threshold=self.config.confidence_threshold,
                    ocr_use_gpu=True
                )
                self.engines["layoutlm"] = LayoutLMEngine(layoutlm_config)
                self.engine_weights["layoutlm"] = self.config.layoutlm_weight
                print("✓ LayoutLMv3 engine ready")
            except Exception as e:
                print(f"⚠️ LayoutLMv3 engine failed to load: {e}")
                self._redistribute_weight("layoutlm")
        else:
            print("⚠️ LayoutLMv3 not available")
            self._redistribute_weight("layoutlm")
        
        # 3. Qwen2.5-VL Engine (multilingual strength)
        if QwenVLEngine is not None:
            try:
                print("🌐 Loading Qwen2.5-VL engine...")
                qwen_config = QwenConfig(
                    confidence_threshold=self.config.confidence_threshold,
                    timeout=int(self.config.max_inference_time * 0.6)  # 60% of total time budget
                )
                self.engines["qwen"] = QwenVLEngine(qwen_config)
                self.engine_weights["qwen"] = self.config.qwen_weight
                print("✓ Qwen2.5-VL engine ready")
            except Exception as e:
                print(f"⚠️ Qwen2.5-VL engine failed to load: {e}")
                self._redistribute_weight("qwen")
        else:
            print("⚠️ Qwen2.5-VL not available")
            self._redistribute_weight("qwen")
        
        # 4. PaddleOCR Engine (additional validation)
        if PaddleLayoutEngine is not None and self.config.paddle_weight > 0:
            try:
                print("🏗️ Loading PaddleOCR engine...")
                paddle_config = PaddleConfig(
                    lang="multi",
                    use_gpu=True,
                    include_layout=True
                )
                self.engines["paddle"] = PaddleLayoutEngine(paddle_config)
                self.engine_weights["paddle"] = self.config.paddle_weight
                print("✓ PaddleOCR engine ready")
            except Exception as e:
                print(f"⚠️ PaddleOCR engine failed to load: {e}")
                self._redistribute_weight("paddle")
        else:
            self._redistribute_weight("paddle")
        
        print(f"🎯 Ensemble initialized with {len(self.engines)} engines")
        print(f"   Engine weights: {self.engine_weights}")
    
    def _redistribute_weight(self, failed_engine: str) -> None:
        """Redistribute weight from failed engine to available engines."""
        failed_weight = getattr(self.config, f"{failed_engine}_weight", 0)
        
        if failed_weight > 0:
            # Distribute to fallback engines first
            available_fallbacks = [eng for eng in self.config.fallback_engines if eng in self.engines]
            
            if available_fallbacks:
                weight_per_engine = failed_weight / len(available_fallbacks)
                for engine in available_fallbacks:
                    if engine in self.engine_weights:
                        self.engine_weights[engine] += weight_per_engine
            else:
                # Distribute to any available engine
                available_engines = list(self.engine_weights.keys())
                if available_engines:
                    weight_per_engine = failed_weight / len(available_engines)
                    for engine in available_engines:
                        self.engine_weights[engine] += weight_per_engine
    
    def _calibrate_weights(self) -> None:
        """Calibrate engine weights based on historical performance."""
        # Load performance calibration if available
        calibration_file = Path("models/ensemble_calibration.json")
        
        if calibration_file.exists():
            try:
                with open(calibration_file, 'r') as f:
                    calibration = json.load(f)
                
                print("📊 Applying performance-based weight calibration...")
                for engine, weight in calibration.get("optimized_weights", {}).items():
                    if engine in self.engine_weights:
                        self.engine_weights[engine] = weight
                        
                print(f"   Calibrated weights: {self.engine_weights}")
            except Exception as e:
                print(f"⚠️ Failed to load calibration: {e}")
        
        # Normalize weights to sum to 1.0
        total_weight = sum(self.engine_weights.values())
        if total_weight > 0:
            for engine in self.engine_weights:
                self.engine_weights[engine] /= total_weight
    
    def detect(self, image: np.ndarray, include_content: bool = None) -> List[Dict[str, Any]]:
        """
        Main detection method using ensemble fusion.
        
        Args:
            image: Input image as numpy array
            include_content: Whether to extract content (defaults to config setting)
            
        Returns:
            Fused detection results with confidence scores
        """
        if include_content is None:
            include_content = self.config.extract_content
        
        start_time = time.time()
        
        # Collect predictions from all engines
        engine_predictions = {}
        
        for engine_name, engine in self.engines.items():
            try:
                engine_start = time.time()
                
                # Check time budget
                elapsed = time.time() - start_time
                if elapsed > self.config.max_inference_time * 0.8:
                    print(f"⏰ Skipping {engine_name} due to time constraint")
                    continue
                
                print(f"🔄 Running {engine_name} detection...")
                
                # Run detection
                if engine_name == "classical":
                    predictions = engine.detect(image)
                else:
                    predictions = engine.detect(image, include_content=include_content)
                
                engine_time = time.time() - engine_start
                print(f"   {engine_name}: {len(predictions)} detections in {engine_time:.2f}s")
                
                # Add engine metadata
                for pred in predictions:
                    pred["engine"] = engine_name
                    pred["engine_weight"] = self.engine_weights[engine_name]
                    if "score" not in pred:
                        pred["score"] = 0.8  # Default confidence
                
                engine_predictions[engine_name] = predictions
                
                # Update performance stats
                self.performance_stats[engine_name] = {
                    "last_inference_time": engine_time,
                    "last_detection_count": len(predictions)
                }
                
            except Exception as e:
                print(f"❌ Error in {engine_name} engine: {e}")
                continue
        
        # Fuse predictions
        fused_detections = self._fuse_predictions(engine_predictions, image.shape[:2])
        
        total_time = time.time() - start_time
        print(f"⚡ Ensemble detection completed in {total_time:.2f}s with {len(fused_detections)} detections")
        
        return fused_detections
    
    def _fuse_predictions(self, engine_predictions: Dict[str, List[Dict]], image_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        """
        Fuse predictions from multiple engines using confidence-weighted voting.
        
        Args:
            engine_predictions: Dictionary of engine predictions
            image_shape: (height, width) of input image
            
        Returns:
            List of fused detection dictionaries
        """
        if not engine_predictions:
            return []
        
        # Collect all detections
        all_detections = []
        for engine_name, predictions in engine_predictions.items():
            for pred in predictions:
                detection = pred.copy()
                detection["source_engine"] = engine_name
                all_detections.append(detection)
        
        if not all_detections:
            return []
        
        # Group overlapping detections
        detection_groups = self._group_overlapping_detections(all_detections)
        
        # Fuse each group
        fused_detections = []
        for group in detection_groups:
            fused_detection = self._fuse_detection_group(group)
            if fused_detection:
                fused_detections.append(fused_detection)
        
        # Apply NMS to final results
        fused_detections = nms_by_class(fused_detections, threshold=self.config.nms_threshold)
        
        # Clean up metadata
        for detection in fused_detections:
            detection.pop("engine", None)
            detection.pop("engine_weight", None)
            detection.pop("source_engine", None)
        
        return fused_detections
    
    def _group_overlapping_detections(self, detections: List[Dict]) -> List[List[Dict]]:
        """Group detections that overlap significantly."""
        if not detections:
            return []
        
        groups = []
        used = set()
        
        for i, detection in enumerate(detections):
            if i in used:
                continue
            
            group = [detection]
            used.add(i)
            
            bbox1 = detection["bbox"]
            category1 = detection.get("category_id", 1)
            
            for j, other_detection in enumerate(detections[i+1:], i+1):
                if j in used:
                    continue
                
                bbox2 = other_detection["bbox"]
                category2 = other_detection.get("category_id", 1)
                
                # Only group detections of the same category
                if category1 == category2:
                    iou = self._calculate_iou(bbox1, bbox2)
                    if iou >= self.config.iou_threshold:
                        group.append(other_detection)
                        used.add(j)
            
            groups.append(group)
        
        return groups
    
    def _fuse_detection_group(self, group: List[Dict]) -> Optional[Dict[str, Any]]:
        """Fuse a group of overlapping detections."""
        if not group:
            return None
        
        # If single detection, return as-is
        if len(group) == 1:
            return group[0]
        
        # Weighted fusion based on engine confidence and weights
        total_weight = 0
        weighted_bbox = np.zeros(4)
        weighted_score = 0
        category_votes = {}
        contents = []
        languages = set()
        
        for detection in group:
            engine_weight = detection.get("engine_weight", 1.0)
            detection_score = detection.get("score", 0.8)
            combined_weight = engine_weight * detection_score
            
            total_weight += combined_weight
            
            # Weighted bbox
            bbox = np.array(detection["bbox"])
            weighted_bbox += bbox * combined_weight
            
            # Weighted confidence
            weighted_score += detection_score * combined_weight
            
            # Category voting
            category_id = detection.get("category_id", 1)
            category_votes[category_id] = category_votes.get(category_id, 0) + combined_weight
            
            # Collect content and language info
            if "content" in detection and detection["content"]:
                contents.append(detection["content"])
            
            if "language" in detection:
                languages.add(detection["language"])
        
        if total_weight == 0:
            return group[0]  # Fallback
        
        # Finalize fused detection
        fused_bbox = (weighted_bbox / total_weight).tolist()
        fused_score = weighted_score / total_weight
        fused_category = max(category_votes.items(), key=lambda x: x[1])[0]
        
        fused_detection = {
            "bbox": fused_bbox,
            "category_id": fused_category,
            "score": fused_score,
            "fusion_count": len(group)
        }
        
        # Add content if available
        if contents:
            # Use the longest content (likely most complete)
            fused_detection["content"] = max(contents, key=len)
        
        if languages:
            fused_detection["language"] = list(languages)[0] if len(languages) == 1 else "mixed"
        
        return fused_detection
    
    def _calculate_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """Calculate Intersection over Union (IoU) between two bounding boxes."""
        x1_1, y1_1, w1, h1 = bbox1
        x1_2, y1_2, w2, h2 = bbox2
        
        x2_1, y2_1 = x1_1 + w1, y1_1 + h1
        x2_2, y2_2 = x1_2 + w2, y1_2 + h2
        
        # Calculate intersection
        x_left = max(x1_1, x1_2)
        y_top = max(y1_1, y1_2)
        x_right = min(x2_1, x2_2)
        y_bottom = min(y2_1, y2_2)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        bbox1_area = w1 * h1
        bbox2_area = w2 * h2
        
        union_area = bbox1_area + bbox2_area - intersection_area
        
        return intersection_area / union_area if union_area > 0 else 0.0
    
    def benchmark_performance(self, test_images: List[np.ndarray]) -> Dict[str, Any]:
        """Benchmark ensemble performance on test images."""
        results = {
            "total_images": len(test_images),
            "total_time": 0,
            "avg_time_per_image": 0,
            "avg_detections_per_image": 0,
            "engine_stats": {}
        }
        
        total_detections = 0
        
        print("🔬 Benchmarking ensemble performance...")
        
        for i, image in enumerate(test_images):
            start_time = time.time()
            detections = self.detect(image)
            end_time = time.time()
            
            image_time = end_time - start_time
            results["total_time"] += image_time
            total_detections += len(detections)
            
            print(f"   Image {i+1}/{len(test_images)}: {len(detections)} detections in {image_time:.2f}s")
        
        results["avg_time_per_image"] = results["total_time"] / len(test_images)
        results["avg_detections_per_image"] = total_detections / len(test_images)
        results["engine_stats"] = self.performance_stats.copy()
        
        print(f"📊 Benchmark Results:")
        print(f"   Average time per image: {results['avg_time_per_image']:.2f}s")
        print(f"   Average detections per image: {results['avg_detections_per_image']:.1f}")
        
        return results
    
    def save_calibration(self, calibration_data: Dict[str, Any], filepath: Path) -> None:
        """Save performance calibration data."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(calibration_data, f, indent=2)
        
        print(f"💾 Calibration data saved to {filepath}")


def create_winning_ensemble() -> DominantEnsemble:
    """Create the production-ready ensemble for PS-05 competition."""
    
    # Optimized configuration for RTX 3050 + 24GB RAM
    config = EnsembleConfig(
        # Weights optimized for mAP performance
        classical_weight=0.15,      # Reliable baseline
        layoutlm_weight=0.45,       # Precision boost  
        qwen_weight=0.35,           # Multilingual strength
        paddle_weight=0.05,         # Additional validation
        
        # Tuned for accuracy vs speed
        iou_threshold=0.6,
        confidence_threshold=0.4,
        nms_threshold=0.35,
        
        # Performance constraints
        max_inference_time=4.5,     # Sub-5-second target
        memory_limit_gb=7.0,        # RTX 3050 constraint
        
        # Full capabilities
        extract_content=True,
        multilingual_support=True,
        enable_fallback=True
    )
    
    return DominantEnsemble(config)


if __name__ == "__main__":
    # Create and test the ensemble
    ensemble = create_winning_ensemble()
    print("🏆 Dominant Ensemble System Ready for PS-05 Competition!")