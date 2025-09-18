#!/usr/bin/env python3
"""
PS-05 Competition Winner - JSON Submission Generator
Creates competition-compliant JSON outputs for PS-05 Document Layout Detection
Matches exact PS-05 requirements: bbox [x,y,h,w] and categories {0-5}
"""

import cv2
import numpy as np
import json
from pathlib import Path
import argparse
import time
from typing import List, Dict, Tuple, Optional
import os

class PS05CompetitionEngine:
    """PS-05 Competition optimized document layout detection engine."""
    
    def __init__(self):
        """Initialize with PS-05 competition categories."""
        # PS-05 Official Categories
        self.categories = {
            0: "Background",
            1: "Text", 
            2: "Title",
            3: "List",
            4: "Table", 
            5: "Figure"
        }
        
        # Initialize detectors
        self.mser = cv2.MSER_create()
        print("🏆 PS-05 Competition Engine Initialized!")
        print(f"Categories: {self.categories}")
    
    def detect_layout(self, image: np.ndarray) -> List[Dict]:
        """Detect document layout elements for PS-05 competition."""
        detections = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # 1. MSER Text Detection (Categories 1 & 2)
        regions, bboxes = self.mser.detectRegions(gray)
        
        for bbox in bboxes:
            x, y, w_box, h_box = bbox
            
            # Skip tiny regions
            if w_box < 8 or h_box < 4:
                continue
                
            # PS-05 Format: [x, y, h, w] - NOTE: h,w order!
            ps05_bbox = [int(x), int(y), int(h_box), int(w_box)]
            
            # Classify as Title or Text based on height
            if h_box > 25:  # Larger text = Title
                category_id = 2  # Title
                confidence = 0.85
            else:  # Regular text
                category_id = 1  # Text  
                confidence = 0.80
                
            detection = {
                "bbox": ps05_bbox,
                "category_id": category_id,
                "confidence": float(confidence)
            }
            detections.append(detection)
        
        # 2. Table Detection (Category 4)
        table_detections = self._detect_tables(gray, w, h)
        detections.extend(table_detections)
        
        # 3. Figure Detection (Category 5)  
        figure_detections = self._detect_figures(gray, w, h)
        detections.extend(figure_detections)
        
        # 4. List Detection (Category 3)
        list_detections = self._detect_lists(gray, w, h)
        detections.extend(list_detections)
        
        # Apply NMS and return top detections
        filtered = self._apply_nms(detections)
        
        return filtered[:50]  # Limit to top 50 for efficiency
    
    def _detect_tables(self, gray: np.ndarray, w: int, h: int) -> List[Dict]:
        """Detect table structures."""
        detections = []
        
        # Horizontal and vertical line detection
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w//15, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h//15))
        
        horizontal = cv2.morphologyEx(gray, cv2.MORPH_OPEN, horizontal_kernel)
        vertical = cv2.morphologyEx(gray, cv2.MORPH_OPEN, vertical_kernel)
        
        # Combine lines
        table_mask = cv2.addWeighted(horizontal, 0.5, vertical, 0.5, 0)
        
        # Find table contours
        contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w_box, h_box = cv2.boundingRect(contour)
            
            # Filter table candidates
            if w_box < 80 or h_box < 40:
                continue
                
            area = cv2.contourArea(contour)
            if area < 2000:
                continue
                
            # PS-05 Format: [x, y, h, w]
            ps05_bbox = [int(x), int(y), int(h_box), int(w_box)]
            
            detection = {
                "bbox": ps05_bbox,
                "category_id": 4,  # Table
                "confidence": 0.85
            }
            detections.append(detection)
            
        return detections
    
    def _detect_figures(self, gray: np.ndarray, w: int, h: int) -> List[Dict]:
        """Detect figures and images."""
        detections = []
        
        # Edge detection for figures
        edges = cv2.Canny(gray, 50, 150)
        
        # Dilate to connect edges
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w_box, h_box = cv2.boundingRect(contour)
            
            # Filter figure candidates
            if w_box < 60 or h_box < 60:
                continue
                
            area = cv2.contourArea(contour)
            if area < 3000:
                continue
                
            # Check aspect ratio (figures are usually not too narrow)
            aspect_ratio = w_box / h_box if h_box > 0 else 0
            if aspect_ratio > 8 or aspect_ratio < 0.125:
                continue
                
            # PS-05 Format: [x, y, h, w]
            ps05_bbox = [int(x), int(y), int(h_box), int(w_box)]
            
            detection = {
                "bbox": ps05_bbox,
                "category_id": 5,  # Figure
                "confidence": 0.75
            }
            detections.append(detection)
            
        return detections
    
    def _detect_lists(self, gray: np.ndarray, w: int, h: int) -> List[Dict]:
        """Detect list structures."""
        detections = []
        
        # Look for repeated vertical patterns (lists)
        # Simple approach: find regions with regular spacing
        
        # Horizontal projection to find text lines
        horizontal_proj = np.sum(gray < 128, axis=1)
        
        # Find peaks (text lines)
        mean_proj = np.mean(horizontal_proj)
        peaks = []
        for i in range(1, len(horizontal_proj)-1):
            if (horizontal_proj[i] > mean_proj and 
                horizontal_proj[i] > horizontal_proj[i-1] and 
                horizontal_proj[i] > horizontal_proj[i+1]):
                peaks.append(i)
        
        # Group consecutive peaks into list candidates
        if len(peaks) >= 3:  # At least 3 items for a list
            list_groups = []
            current_group = [peaks[0]]
            
            for i in range(1, len(peaks)):
                if peaks[i] - peaks[i-1] < 50:  # Similar spacing
                    current_group.append(peaks[i])
                else:
                    if len(current_group) >= 3:
                        list_groups.append(current_group)
                    current_group = [peaks[i]]
            
            if len(current_group) >= 3:
                list_groups.append(current_group)
            
            # Convert groups to bboxes
            for group in list_groups:
                y_start = max(0, group[0] - 10)
                y_end = min(h, group[-1] + 20)
                h_box = y_end - y_start
                
                # Estimate width (assume full width for now)
                x = 10
                w_box = w - 20
                
                # PS-05 Format: [x, y, h, w]
                ps05_bbox = [int(x), int(y_start), int(h_box), int(w_box)]
                
                detection = {
                    "bbox": ps05_bbox,
                    "category_id": 3,  # List
                    "confidence": 0.70
                }
                detections.append(detection)
                
        return detections
    
    def _apply_nms(self, detections: List[Dict], iou_threshold: float = 0.4) -> List[Dict]:
        """Apply Non-Maximum Suppression."""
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
                iou = self._calculate_iou_ps05(current_bbox, kept_bbox)
                
                if iou > iou_threshold:
                    keep = False
                    break
                    
            if keep:
                filtered.append(current)
                
        return filtered
    
    def _calculate_iou_ps05(self, bbox1: List[int], bbox2: List[int]) -> float:
        """Calculate IoU for PS-05 format bboxes [x, y, h, w]."""
        x1, y1, h1, w1 = bbox1
        x2, y2, h2, w2 = bbox2
        
        # Convert to standard format
        x1_max, y1_max = x1 + w1, y1 + h1
        x2_max, y2_max = x2 + w2, y2 + h2
        
        # Calculate intersection
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1_max, x2_max)
        yi2 = min(y1_max, y2_max)
        
        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0
            
        intersection = (xi2 - xi1) * (yi2 - yi1)
        
        # Calculate union
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0

    def process_image_for_competition(self, image_path: str) -> Dict:
        """Process single image for PS-05 competition submission."""
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                return {"error": f"Could not load image: {image_path}"}
            
            start_time = time.time()
            
            # Get detections
            detections = self.detect_layout(image)
            
            processing_time = time.time() - start_time
            
            # PS-05 Competition Format
            result = {
                "image": Path(image_path).name,
                "detections": detections,
                "processing_time": float(processing_time)
            }
            
            return result
            
        except Exception as e:
            return {"error": str(e), "image": Path(image_path).name}

def create_ps05_submission(input_dir: str, output_dir: str, max_files: int = 2000):
    """Create PS-05 competition submission."""
    
    print("🏆 PS-05 WINNING SUBMISSION GENERATOR")
    print("=" * 60)
    print(f"Target: Process {max_files} images for competition")
    print(f"Format: PS-05 compliant JSON with bbox [x,y,h,w]")
    print("Categories: {0:'Background', 1:'Text', 2:'Title', 3:'List', 4:'Table', 5:'Figure'}")
    print("=" * 60)
    
    # Initialize engine
    engine = PS05CompetitionEngine()
    
    # Find images
    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"❌ Input directory not found: {input_path}")
        return False
        
    # Find all images
    image_files = []
    for ext in ["*.png", "*.jpg", "*.jpeg", "*.tiff", "*.bmp"]:
        image_files.extend(input_path.rglob(ext))
        image_files.extend(input_path.rglob(ext.upper()))
    
    if not image_files:
        print(f"❌ No images found in {input_path}")
        return False
        
    print(f"📸 Found {len(image_files)} images")
    to_process = min(len(image_files), max_files)
    print(f"🎯 Processing {to_process} images for competition...")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Process images
    results = []
    successful = 0
    total_time = 0
    
    for i, image_file in enumerate(image_files[:max_files]):
        print(f"   📋 [{i+1}/{to_process}] Processing {image_file.name}...")
        
        result = engine.process_image_for_competition(str(image_file))
        
        if "error" not in result:
            successful += 1
            total_time += result["processing_time"]
            detection_count = len(result["detections"])
            
            print(f"      ✅ {detection_count} detections in {result['processing_time']:.2f}s")
            
            # Save individual JSON file (PS-05 format)
            json_filename = f"{image_file.stem}.json"
            json_path = output_path / json_filename
            
            # PS-05 Submission Format
            submission_data = {
                "image": result["image"],
                "detections": result["detections"]
            }
            
            with open(json_path, 'w') as f:
                json.dump(submission_data, f, indent=2)
                
        else:
            print(f"      ❌ Error: {result['error']}")
        
        results.append(result)
    
    # Create submission summary
    avg_time = total_time / successful if successful > 0 else 0
    
    print("\n" + "=" * 60)
    print("🏆 PS-05 SUBMISSION COMPLETE!")
    print(f"✅ Processed: {successful}/{to_process} images")
    print(f"⚡ Average time: {avg_time:.2f}s per image")  
    print(f"📁 JSON files: {output_path}")
    print("=" * 60)
    
    # Create competition summary
    competition_summary = {
        "competition": "PS-05 Document Layout Detection",
        "stage": "Stage-1 Mock Dataset",
        "total_images": to_process,
        "successful_images": successful,
        "average_processing_time": avg_time,
        "total_processing_time": total_time,
        "categories": engine.categories,
        "submission_format": "bbox [x,y,h,w] + category_id",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    summary_path = output_path / "ps05_submission_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(competition_summary, f, indent=2)
    
    print(f"📊 Summary saved: {summary_path}")
    return successful > 0

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="PS-05 Competition Submission Generator")
    parser.add_argument("input_dir", help="Directory containing mock dataset images")
    parser.add_argument("output_dir", help="Output directory for JSON submissions")
    parser.add_argument("--max-files", type=int, default=2000, help="Maximum files to process")
    
    args = parser.parse_args()
    
    success = create_ps05_submission(args.input_dir, args.output_dir, args.max_files)
    
    if success:
        print("\n🎉 READY TO WIN PS-05! 🎉")
        print("Next step: Create submission.zip with all JSON files!")
    else:
        print("\n❌ Submission generation failed!")
        
    return success

if __name__ == "__main__":
    main()