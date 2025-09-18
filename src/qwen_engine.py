"""Qwen2.5-VL integration via Ollama for multilingual document understanding."""
from __future__ import annotations

import json
import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import requests
from PIL import Image

from .language import detect_language


@dataclass
class QwenConfig:
    """Configuration for Qwen2.5-VL via Ollama."""
    model_name: str = "qwen2.5-vl:7b"
    ollama_url: str = "http://localhost:11434"
    temperature: float = 0.1
    max_tokens: int = 2048
    timeout: int = 30
    confidence_threshold: float = 0.7


class QwenVLEngine:
    """Qwen2.5-VL engine for document layout analysis and content extraction."""
    
    def __init__(self, config: Optional[QwenConfig] = None) -> None:
        self.config = config or QwenConfig()
        self._check_ollama_connection()
    
    def _check_ollama_connection(self) -> None:
        """Check if Ollama is running and model is available."""
        try:
            response = requests.get(f"{self.config.ollama_url}/api/tags", timeout=5)
            response.raise_for_status()
            
            models = response.json()
            model_names = [model["name"] for model in models.get("models", [])]
            
            if self.config.model_name not in model_names:
                print(f"Warning: {self.config.model_name} not found in Ollama. Available models: {model_names}")
                print(f"Please run: ollama pull {self.config.model_name}")
            else:
                print(f"✓ Qwen2.5-VL model {self.config.model_name} is available")
                
        except requests.RequestException as e:
            print(f"Warning: Cannot connect to Ollama at {self.config.ollama_url}: {e}")
            print("Please ensure Ollama is running: ollama serve")
    
    def _encode_image(self, image: np.ndarray) -> str:
        """Encode image to base64 for API."""
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        
        pil_image = Image.fromarray(image_rgb)
        
        # Convert to JPEG
        buffer = io.BytesIO()
        pil_image.save(buffer, format="JPEG", quality=95)
        buffer.seek(0)
        
        # Encode to base64
        encoded_string = base64.b64encode(buffer.getvalue()).decode()
        return encoded_string
    
    def detect(self, image: np.ndarray, include_content: bool = False) -> List[Dict[str, Any]]:
        """
        Detect document layout using Qwen2.5-VL.
        
        Args:
            image: Input image as numpy array
            include_content: Whether to extract text content
            
        Returns:
            List of detection dictionaries
        """
        try:
            # Encode image
            encoded_image = self._encode_image(image)
            
            # Create layout detection prompt
            layout_prompt = self._create_layout_detection_prompt()
            
            # Call Ollama API
            response = self._call_ollama_api(layout_prompt, encoded_image)
            
            if not response:
                return []
            
            # Parse response to extract detections
            detections = self._parse_layout_response(response, image.shape[:2])
            
            # Add content if requested
            if include_content and detections:
                detections = self._add_content_to_detections(detections, image)
            
            return detections
            
        except Exception as e:
            print(f"Error in Qwen2.5-VL detection: {e}")
            return []
    
    def _create_layout_detection_prompt(self) -> str:
        """Create prompt for layout detection."""
        return """Analyze this document image and identify all layout elements. For each element, provide:
1. Element type (Text, Title, List, Table, Figure)
2. Bounding box coordinates as [x, y, width, height] in pixels
3. Confidence score (0-1)

Categories:
- Text (1): Regular paragraphs and body text
- Title (2): Headings, titles, headers
- List (3): Bullet points, numbered lists, itemized content
- Table (4): Tabular data with rows and columns
- Figure (5): Images, charts, diagrams, graphs

Respond in JSON format:
{
  "detections": [
    {
      "category_id": 1,
      "bbox": [x, y, width, height],
      "confidence": 0.95,
      "category_name": "Text"
    }
  ]
}

Be precise with bounding boxes and confident in categorization. Include all visible elements."""
    
    def _create_content_extraction_prompt(self, element_type: str) -> str:
        """Create prompt for content extraction."""
        if element_type == "Table":
            return """Extract the table content from this region and convert to structured format. Provide:
1. Column headers
2. Row data
3. Table structure

Respond in JSON format with 'content' field containing the structured data."""
        
        elif element_type == "Figure":
            return """Describe this figure/image in detail. Include:
1. Type of visualization (chart, graph, photo, etc.)
2. Key elements visible
3. Any text or labels present

Respond in JSON format with 'content' field containing the description."""
        
        else:
            return """Extract all text content from this region. Maintain formatting and structure.
Respond in JSON format with 'content' field containing the extracted text."""
    
    def _call_ollama_api(self, prompt: str, encoded_image: str) -> Optional[str]:
        """Call Ollama API with image and prompt."""
        try:
            payload = {
                "model": self.config.model_name,
                "prompt": prompt,
                "images": [encoded_image],
                "stream": False,
                "options": {
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens
                }
            }
            
            response = requests.post(
                f"{self.config.ollama_url}/api/generate",
                json=payload,
                timeout=self.config.timeout
            )
            response.raise_for_status()
            
            result = response.json()
            return result.get("response", "")
            
        except requests.RequestException as e:
            print(f"Ollama API error: {e}")
            return None
    
    def _parse_layout_response(self, response: str, image_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        """Parse Qwen2.5-VL response to extract layout detections."""
        detections = []
        height, width = image_shape
        
        try:
            # Try to extract JSON from response
            if "{" in response and "}" in response:
                json_start = response.find("{")
                json_end = response.rfind("}") + 1
                json_str = response[json_start:json_end]
                
                result = json.loads(json_str)
                
                for detection in result.get("detections", []):
                    bbox = detection.get("bbox", [])
                    category_id = detection.get("category_id", 1)
                    confidence = detection.get("confidence", 0.8)
                    
                    if len(bbox) == 4 and confidence >= self.config.confidence_threshold:
                        # Validate bbox coordinates
                        x, y, w, h = bbox
                        if (0 <= x < width and 0 <= y < height and 
                            w > 0 and h > 0 and x + w <= width and y + h <= height):
                            
                            detections.append({
                                "bbox": [float(x), float(y), float(w), float(h)],
                                "category_id": int(category_id),
                                "score": float(confidence)
                            })
            
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            print(f"Error parsing Qwen response: {e}")
            # Fallback: create a full-document detection
            detections = [{
                "bbox": [0.0, 0.0, float(width), float(height)],
                "category_id": 1,
                "score": 0.5
            }]
        
        return detections
    
    def _add_content_to_detections(self, detections: List[Dict[str, Any]], image: np.ndarray) -> List[Dict[str, Any]]:
        """Add text content to detections."""
        category_names = {1: "Text", 2: "Title", 3: "List", 4: "Table", 5: "Figure"}
        
        for detection in detections:
            try:
                # Extract region from image
                bbox = detection["bbox"]
                x, y, w, h = [int(v) for v in bbox]
                
                region = image[y:y+h, x:x+w]
                if region.size == 0:
                    continue
                
                # Encode region
                encoded_region = self._encode_image(region)
                
                # Get category name
                category_id = detection.get("category_id", 1)
                category_name = category_names.get(category_id, "Text")
                
                # Create content extraction prompt
                content_prompt = self._create_content_extraction_prompt(category_name)
                
                # Extract content
                response = self._call_ollama_api(content_prompt, encoded_region)
                
                if response:
                    try:
                        # Try to parse JSON response
                        if "{" in response and "}" in response:
                            json_start = response.find("{")
                            json_end = response.rfind("}") + 1
                            json_str = response[json_start:json_end]
                            result = json.loads(json_str)
                            detection["content"] = result.get("content", response.strip())
                        else:
                            detection["content"] = response.strip()
                    except json.JSONDecodeError:
                        detection["content"] = response.strip()
                
                # Detect language for multilingual content
                if "content" in detection and detection["content"]:
                    detection["language"] = detect_language(detection["content"])
                    
            except Exception as e:
                print(f"Error extracting content for detection: {e}")
                continue
        
        return detections
    
    def analyze_document_structure(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze overall document structure and metadata."""
        try:
            encoded_image = self._encode_image(image)
            
            structure_prompt = """Analyze this document's overall structure and provide metadata:

1. Document type (article, form, report, etc.)
2. Layout orientation (portrait/landscape)
3. Number of columns
4. Primary language
5. Content density (sparse/medium/dense)
6. Overall quality assessment

Respond in JSON format:
{
  "document_type": "article",
  "orientation": "portrait", 
  "columns": 2,
  "primary_language": "english",
  "content_density": "medium",
  "quality": "high",
  "summary": "Brief description of document content"
}"""
            
            response = self._call_ollama_api(structure_prompt, encoded_image)
            
            if response:
                try:
                    json_start = response.find("{")
                    json_end = response.rfind("}") + 1
                    json_str = response[json_start:json_end]
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    pass
            
            return {"document_type": "unknown", "quality": "medium"}
            
        except Exception as e:
            print(f"Error in document structure analysis: {e}")
            return {"document_type": "unknown", "quality": "medium"}


def setup_ollama_qwen() -> bool:
    """Setup script to install and run Qwen2.5-VL with Ollama."""
    try:
        # Check if Ollama is installed
        import subprocess
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
        
        if result.returncode != 0:
            print("Ollama not found. Please install Ollama from https://ollama.ai")
            return False
        
        # Check if Qwen2.5-VL is available
        if "qwen2.5-vl" not in result.stdout:
            print("Installing Qwen2.5-VL 7B model...")
            install_result = subprocess.run(["ollama", "pull", "qwen2.5-vl:7b"], capture_output=True, text=True)
            
            if install_result.returncode == 0:
                print("✓ Qwen2.5-VL 7B model installed successfully")
                return True
            else:
                print(f"Error installing Qwen2.5-VL: {install_result.stderr}")
                return False
        else:
            print("✓ Qwen2.5-VL is already available")
            return True
            
    except Exception as e:
        print(f"Error setting up Ollama/Qwen: {e}")
        return False


if __name__ == "__main__":
    # Setup check
    if setup_ollama_qwen():
        print("Qwen2.5-VL is ready for use!")
    else:
        print("Please set up Ollama and Qwen2.5-VL manually")