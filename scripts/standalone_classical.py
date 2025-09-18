#!/usr/bin/env python3
"""
Standalone Classical CV Engine Processor
Processes document images using only OpenCV-based classical computer vision
Bypasses deep learning dependencies to provide immediate functionality
"""

import cv2
import numpy as np
import json
from pathlib import Path
import argparse
import time
from typing import List, Dict, Tuple, Optional

class StandaloneClassicalEngine:
    """Standalone classical computer vision engine for document layout detection."""
    
    def __init__(self):
        """Initialize the classical CV detectors."""
        self.mser = cv2.MSER_create()
        self.categories = {
            0: "Background",
            1: "Text", 
            2: "Title",
            3: "List",
            4: "Table", 
            5: "Figure"
        }
        
    def detect_text_regions(self, image: np.ndarray) -> List[Dict]:
        """Detect text regions using MSER."""
        detections = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # MSER text detection
        regions, bboxes = self.mser.detectRegions(gray)
        
        for i, bbox in enumerate(bboxes):
            x, y, w, h = bbox
            
            # Filter by size
            if w < 10 or h < 5 or w > image.shape[1] * 0.8:
                continue
                
            # Calculate confidence based on region properties
            region = gray[y:y+h, x:x+w]
            if region.size == 0:
                continue
                
            # Simple confidence scoring
            confidence = min(0.9, 0.3 + (w * h) / (image.shape[0] * image.shape[1]) * 10)
            
            # Determine if it's title (larger height) or regular text
            category = 2 if h > 30 else 1  # Title if tall, otherwise Text
            
            detection = {
                "category_id": int(category),
                "category": self.categories[category],
                "bbox": [int(x), int(y), int(w), int(h)],
                "confidence": float(confidence),
                "area": int(w * h)
            }
            detections.append(detection)
            
        return detections
    
    def detect_table_regions(self, image: np.ndarray) -> List[Dict]:
        """Detect table regions using morphological operations."""
        detections = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect horizontal and vertical lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        
        # Detect lines
        horizontal_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, horizontal_kernel)
        vertical_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, vertical_kernel)
        
        # Combine lines
        table_mask = cv2.addWeighted(horizontal_lines, 0.5, vertical_lines, 0.5, 0.0)
        
        # Find contours
        contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter table candidates
            if w < 100 or h < 50 or w * h < 5000:
                continue
                
            area = cv2.contourArea(contour)
            bbox_area = w * h
            
            # Tables should have good fill ratio
            fill_ratio = area / bbox_area if bbox_area > 0 else 0
            if fill_ratio < 0.1:
                continue
                
            confidence = min(0.85, 0.4 + fill_ratio * 0.5)
            
            detection = {
                "category_id": 4,
                "category": "Table",
                "bbox": [int(x), int(y), int(w), int(h)], 
                "confidence": float(confidence),
                "area": int(area)
            }
            detections.append(detection)
            
        return detections
    
    def detect_figure_regions(self, image: np.ndarray) -> List[Dict]:
        """Detect figure regions using edge detection and contours."""
        detections = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Morphological operations to close gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter figure candidates (larger regions)
            if w < 80 or h < 80 or w * h < 6400:
                continue
                
            area = cv2.contourArea(contour)
            
            # Figures tend to be more rectangular
            aspect_ratio = w / h if h > 0 else 0
            if aspect_ratio > 5 or aspect_ratio < 0.2:
                continue
                
            confidence = min(0.8, 0.3 + (area / (image.shape[0] * image.shape[1])) * 5)
            
            detection = {
                "category_id": 5,
                "category": "Figure", 
                "bbox": [int(x), int(y), int(w), int(h)],
                "confidence": float(confidence),
                "area": int(area)
            }
            detections.append(detection)
            
        return detections
    
    def process_image(self, image_path: str) -> Dict:
        """Process a single image and return detection results."""
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                return {"error": f"Could not load image: {image_path}"}
                
            start_time = time.time()
            
            # Run detections
            text_detections = self.detect_text_regions(image)
            table_detections = self.detect_table_regions(image)
            figure_detections = self.detect_figure_regions(image)
            
            # Combine all detections
            all_detections = text_detections + table_detections + figure_detections
            
            # Apply non-maximum suppression
            filtered_detections = self.apply_nms(all_detections)
            
            processing_time = time.time() - start_time
            
            result = {
                "image_path": image_path,
                "image_shape": [int(x) for x in image.shape],
                "detections": filtered_detections,
                "detection_count": len(filtered_detections),
                "processing_time": float(processing_time),
                "engine": "classical_cv"
            }
            
            return result
            
        except Exception as e:
            return {"error": str(e), "image_path": image_path}
    
    def apply_nms(self, detections: List[Dict], iou_threshold: float = 0.3) -> List[Dict]:
        """Apply non-maximum suppression to remove overlapping detections."""
        if not detections:
            return []
            
        # Sort by confidence
        detections.sort(key=lambda x: x["confidence"], reverse=True)
        
        filtered = []
        
        for current in detections:
            keep = True
            current_bbox = current["bbox"]
            
            for kept in filtered:
                kept_bbox = kept["bbox"]
                
                # Calculate IoU
                iou = self.calculate_iou(current_bbox, kept_bbox)
                
                if iou > iou_threshold:
                    keep = False
                    break
                    
            if keep:
                filtered.append(current)
                
        return filtered
    
    def calculate_iou(self, bbox1: List[int], bbox2: List[int]) -> float:
        """Calculate Intersection over Union (IoU) of two bounding boxes."""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        # Calculate intersection
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0
            
        intersection = (xi2 - xi1) * (yi2 - yi1)
        
        # Calculate union
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0

def main():
    """Main function for standalone processing."""
    parser = argparse.ArgumentParser(description="Standalone Classical CV Document Layout Detection")
    parser.add_argument("input_dir", help="Directory containing input images")
    parser.add_argument("output_dir", help="Directory to save results")
    parser.add_argument("--max-files", type=int, default=10, help="Maximum files to process")
    
    args = parser.parse_args()
    
    # Initialize engine
    print("🏆 PS-05 CLASSICAL CV ENGINE")
    print("=" * 50)
    engine = StandaloneClassicalEngine()
    
    # Find images
    input_path = Path(args.input_dir)
    if not input_path.exists():
        print(f"❌ Input directory not found: {input_path}")
        return
        
    image_files = []
    for ext in ["*.png", "*.jpg", "*.jpeg", "*.tiff", "*.bmp"]:
        image_files.extend(input_path.glob(ext))
        image_files.extend(input_path.glob(ext.upper()))
        
    if not image_files:
        print(f"❌ No images found in {input_path}")
        return
        
    # Process images
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"📸 Processing {min(len(image_files), args.max_files)} images...")
    
    results = []
    total_time = 0
    
    for i, image_file in enumerate(image_files[:args.max_files]):
        print(f"   🔍 Processing {image_file.name}...")
        
        result = engine.process_image(str(image_file))
        results.append(result)
        
        if "error" not in result:
            total_time += result["processing_time"]
            print(f"      ✅ {result['detection_count']} detections in {result['processing_time']:.2f}s")
        else:
            print(f"      ❌ {result['error']}")
            
        # Save individual result
        output_file = output_path / f"{image_file.stem}_classical.json"
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
    
    # Summary
    successful = len([r for r in results if "error" not in r])
    avg_time = total_time / successful if successful > 0 else 0
    
    print("\n" + "=" * 50)
    print(f"✅ Processed {successful}/{len(results)} images successfully")
    print(f"⚡ Average processing time: {avg_time:.2f}s")
    print(f"📁 Results saved to: {output_path}")
    
    # Save summary
    summary = {
        "engine": "classical_cv",
        "total_images": len(results),
        "successful": successful,
        "average_processing_time": avg_time,
        "total_processing_time": total_time,
        "results": results
    }
    
    summary_file = output_path / "processing_summary.json" 
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
        
    print("🏆 Classical CV processing complete!")

if __name__ == "__main__":
    main()