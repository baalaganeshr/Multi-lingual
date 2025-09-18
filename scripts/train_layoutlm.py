"""LayoutLMv3 fine-tuning pipeline optimized for PS-05 categories and RTX 3050."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import (
    LayoutLMv3ForTokenClassification,
    LayoutLMv3ImageProcessor,
    LayoutLMv3TokenizerFast,
    Trainer,
    TrainingArguments,
    DataCollatorForTokenClassification
)
from sklearn.model_selection import train_test_split

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PS05TrainingConfig:
    """Configuration for PS-05 LayoutLMv3 training."""
    
    # Model configuration
    model_name: str = "microsoft/layoutlmv3-base"
    max_seq_length: int = 512
    
    # Training parameters optimized for RTX 3050
    batch_size: int = 2              # Conservative for 8GB VRAM
    gradient_accumulation_steps: int = 8  # Effective batch size = 16
    learning_rate: float = 3e-5
    num_epochs: int = 10
    warmup_steps: int = 500
    
    # Memory optimization
    fp16: bool = True                # Mixed precision
    dataloader_num_workers: int = 2  # Conservative for RAM
    save_steps: int = 500
    eval_steps: int = 250
    
    # Paths
    train_data_dir: str = "data/train/train"
    output_dir: str = "models/layoutlmv3_ps05_finetuned"
    cache_dir: str = "cache/layoutlm"
    
    # PS-05 specific
    categories: Dict[int, str] = field(default_factory=lambda: {
        0: "Background",
        1: "Text", 
        2: "Title",
        3: "List",
        4: "Table",
        5: "Figure"
    })
    
    # Label mapping for BIO tagging
    label_list: List[str] = field(default_factory=lambda: [
        "O",           # Outside/Background
        "B-TEXT",      # Beginning of Text
        "I-TEXT",      # Inside Text  
        "B-TITLE",     # Beginning of Title
        "I-TITLE",     # Inside Title
        "B-LIST",      # Beginning of List
        "I-LIST",      # Inside List
        "B-TABLE",     # Beginning of Table
        "I-TABLE",     # Inside Table
        "B-FIGURE",    # Beginning of Figure
        "I-FIGURE"     # Inside Figure
    ])


class PS05Dataset(Dataset):
    """Dataset class for PS-05 document layout data."""
    
    def __init__(
        self, 
        data_dir: Path,
        tokenizer: LayoutLMv3TokenizerFast,
        image_processor: LayoutLMv3ImageProcessor,
        config: PS05TrainingConfig,
        split: str = "train"
    ):
        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.config = config
        self.split = split
        
        # Create label mappings
        self.label2id = {label: i for i, label in enumerate(config.label_list)}
        self.id2label = {i: label for label, i in self.label2id.items()}
        
        # Load and process data
        self.examples = self._load_examples()
        logger.info(f"Loaded {len(self.examples)} examples for {split}")
    
    def _load_examples(self) -> List[Dict[str, Any]]:
        """Load training examples from PS-05 format."""
        examples = []
        
        # Get all JSON annotation files
        json_files = list(self.data_dir.glob("*.json"))
        
        for json_file in json_files:
            image_file = self.data_dir / json_file.name.replace(".json", ".png")
            
            if not image_file.exists():
                continue
            
            try:
                # Load annotation
                with open(json_file, 'r') as f:
                    annotation = json.load(f)
                
                # Load image
                image = cv2.imread(str(image_file))
                if image is None:
                    continue
                
                # Convert to PIL
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(image_rgb)
                
                # Extract OCR-style data from annotations
                words, boxes, labels = self._extract_words_boxes_labels(annotation, pil_image.size)
                
                if words and boxes and labels:
                    examples.append({
                        "image": pil_image,
                        "words": words,
                        "boxes": boxes,
                        "labels": labels,
                        "image_path": str(image_file)
                    })
                    
            except Exception as e:
                logger.warning(f"Error processing {json_file}: {e}")
                continue
        
        return examples
    
    def _extract_words_boxes_labels(
        self, 
        annotation: Dict[str, Any], 
        image_size: Tuple[int, int]
    ) -> Tuple[List[str], List[List[int]], List[str]]:
        """Extract words, boxes, and labels from PS-05 annotation."""
        
        width, height = image_size
        words = []
        boxes = []
        labels = []
        
        for ann in annotation.get("annotations", []):
            bbox = ann["bbox"]  # [x, y, width, height]
            category_id = ann["category_id"]
            
            # Convert bbox to normalized coordinates [0-1000]
            x, y, w, h = bbox
            x1, y1, x2, y2 = x, y, x + w, y + h
            
            # Normalize to 1000x1000 scale (LayoutLM standard)
            norm_bbox = [
                int((x1 / width) * 1000),
                int((y1 / height) * 1000),
                int((x2 / width) * 1000), 
                int((y2 / height) * 1000)
            ]
            
            # Clamp coordinates
            norm_bbox = [max(0, min(1000, coord)) for coord in norm_bbox]
            
            # Generate synthetic words for each region
            # In real implementation, you'd use OCR here
            if category_id == 1:      # Text
                synthetic_words = ["text", "content", "paragraph"]
                label_prefix = "B-TEXT"
                label_continuation = "I-TEXT"
            elif category_id == 2:    # Title  
                synthetic_words = ["title", "heading"]
                label_prefix = "B-TITLE"
                label_continuation = "I-TITLE"
            elif category_id == 3:    # List
                synthetic_words = ["list", "item", "bullet"]
                label_prefix = "B-LIST"
                label_continuation = "I-LIST"
            elif category_id == 4:    # Table
                synthetic_words = ["table", "row", "column"]
                label_prefix = "B-TABLE" 
                label_continuation = "I-TABLE"
            elif category_id == 5:    # Figure
                synthetic_words = ["figure", "image", "chart"]
                label_prefix = "B-FIGURE"
                label_continuation = "I-FIGURE"
            else:
                continue
            
            # Add words with BIO tagging
            for i, word in enumerate(synthetic_words):
                words.append(word)
                boxes.append(norm_bbox.copy())
                
                if i == 0:
                    labels.append(label_prefix)
                else:
                    labels.append(label_continuation)
        
        return words, boxes, labels
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        example = self.examples[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            example["words"],
            boxes=example["boxes"],
            word_labels=example["labels"],
            truncation=True,
            padding="max_length",
            max_length=self.config.max_seq_length,
            return_tensors="pt"
        )
        
        # Process image
        image_encoding = self.image_processor(example["image"], return_tensors="pt")
        
        # Combine encodings
        item = {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "bbox": encoding["bbox"].flatten().reshape(-1, 4),
            "labels": encoding["labels"].flatten(),
            "pixel_values": image_encoding["pixel_values"].squeeze(0)
        }
        
        return item


class LayoutLMTrainer:
    """Custom trainer for LayoutLMv3 on PS-05 data."""
    
    def __init__(self, config: PS05TrainingConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Create output directories
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        Path(config.cache_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Training on device: {self.device}")
        logger.info(f"Using mixed precision: {config.fp16}")
    
    def prepare_model_and_tokenizer(self) -> Tuple[Any, Any, Any]:
        """Initialize model, tokenizer, and image processor."""
        
        # Load tokenizer and image processor
        tokenizer = LayoutLMv3TokenizerFast.from_pretrained(
            self.config.model_name,
            cache_dir=self.config.cache_dir
        )
        
        image_processor = LayoutLMv3ImageProcessor.from_pretrained(
            self.config.model_name,
            cache_dir=self.config.cache_dir
        )
        
        # Load model for token classification
        model = LayoutLMv3ForTokenClassification.from_pretrained(
            self.config.model_name,
            num_labels=len(self.config.label_list),
            cache_dir=self.config.cache_dir
        )
        
        # Update label mappings
        model.config.id2label = {i: label for i, label in enumerate(self.config.label_list)}
        model.config.label2id = {label: i for i, label in enumerate(self.config.label_list)}
        
        return model, tokenizer, image_processor
    
    def prepare_datasets(
        self, 
        tokenizer: LayoutLMv3TokenizerFast, 
        image_processor: LayoutLMv3ImageProcessor
    ) -> Tuple[Dataset, Dataset]:
        """Prepare train and validation datasets."""
        
        # Load all data
        full_dataset = PS05Dataset(
            data_dir=self.config.train_data_dir,
            tokenizer=tokenizer,
            image_processor=image_processor,
            config=self.config
        )
        
        # Split into train/validation
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )
        
        logger.info(f"Train dataset size: {len(train_dataset)}")
        logger.info(f"Validation dataset size: {len(val_dataset)}")
        
        return train_dataset, val_dataset
    
    def train(self) -> None:
        """Run the complete training pipeline."""
        
        logger.info("🚀 Starting LayoutLMv3 fine-tuning for PS-05...")
        
        # Prepare model and tokenizer
        model, tokenizer, image_processor = self.prepare_model_and_tokenizer()
        
        # Prepare datasets
        train_dataset, val_dataset = self.prepare_datasets(tokenizer, image_processor)
        
        # Training arguments optimized for RTX 3050
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            num_train_epochs=self.config.num_epochs,
            warmup_steps=self.config.warmup_steps,
            logging_steps=50,
            save_steps=self.config.save_steps,
            eval_steps=self.config.eval_steps,
            evaluation_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            fp16=self.config.fp16,
            dataloader_num_workers=self.config.dataloader_num_workers,
            remove_unused_columns=False,
            push_to_hub=False,
            report_to=None  # Disable wandb/tensorboard
        )
        
        # Data collator
        data_collator = DataCollatorForTokenClassification(
            tokenizer=tokenizer,
            padding=True,
            max_length=self.config.max_seq_length
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=tokenizer,
            data_collator=data_collator
        )
        
        # Start training
        logger.info("🎯 Starting training...")
        trainer.train()
        
        # Save final model
        logger.info("💾 Saving model...")
        trainer.save_model()
        tokenizer.save_pretrained(self.config.output_dir)
        image_processor.save_pretrained(self.config.output_dir)
        
        # Save training config
        config_path = Path(self.config.output_dir) / "training_config.json"
        with open(config_path, 'w') as f:
            json.dump(self.config.__dict__, f, indent=2)
        
        logger.info(f"✅ Training complete! Model saved to {self.config.output_dir}")


def setup_ocr_extraction(data_dir: Path, output_dir: Path) -> None:
    """Extract real OCR data from training images to improve synthetic data."""
    
    try:
        import easyocr
        reader = easyocr.Reader(['en'], gpu=True)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("📖 Extracting OCR data from training images...")
        
        json_files = list(data_dir.glob("*.json"))
        ocr_data = {}
        
        for json_file in json_files[:100]:  # Limit for demo
            image_file = data_dir / json_file.name.replace(".json", ".png")
            
            if image_file.exists():
                try:
                    # Run OCR
                    image = cv2.imread(str(image_file))
                    results = reader.readtext(image)
                    
                    # Store OCR results
                    ocr_data[json_file.stem] = [
                        {
                            "bbox": bbox,
                            "text": text,
                            "confidence": conf
                        }
                        for bbox, text, conf in results if conf > 0.5
                    ]
                    
                    if len(ocr_data) % 10 == 0:
                        logger.info(f"   Processed {len(ocr_data)} images...")
                        
                except Exception as e:
                    logger.warning(f"OCR failed for {image_file}: {e}")
        
        # Save OCR data
        ocr_file = output_dir / "ocr_extractions.json"
        with open(ocr_file, 'w') as f:
            json.dump(ocr_data, f, indent=2)
        
        logger.info(f"💾 OCR data saved to {ocr_file}")
        
    except ImportError:
        logger.warning("EasyOCR not available. Install with: pip install easyocr")


def main():
    """Main training script."""
    
    # Configuration optimized for RTX 3050
    config = PS05TrainingConfig(
        batch_size=2,                # Conservative for 8GB VRAM
        gradient_accumulation_steps=8,  # Effective batch size = 16
        num_epochs=8,                # Enough for fine-tuning
        learning_rate=2e-5,          # Conservative LR
        fp16=True,                   # Memory optimization
        save_steps=250,              # More frequent saves
        eval_steps=125
    )
    
    # Check if training data exists
    train_dir = Path(config.train_data_dir)
    if not train_dir.exists():
        logger.error(f"Training data directory not found: {train_dir}")
        logger.info("Please run: python scripts/extract_dataset.py train_PS05.zip")
        return
    
    # Extract OCR data first (optional but recommended)
    ocr_dir = Path("training_data/ocr")
    if not (ocr_dir / "ocr_extractions.json").exists():
        setup_ocr_extraction(train_dir, ocr_dir)
    
    # Run training
    trainer = LayoutLMTrainer(config)
    trainer.train()
    
    logger.info("🏆 LayoutLMv3 fine-tuning complete!")
    logger.info("   Model ready for ensemble integration")


if __name__ == "__main__":
    main()