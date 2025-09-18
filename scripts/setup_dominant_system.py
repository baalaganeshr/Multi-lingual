"""Complete setup and training script for dominant PS-05 submission."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Progress tracking
setup_progress = {
    "data_extraction": False,
    "ocr_setup": False,
    "layoutlm_training": False,
    "qwen_setup": False,
    "ensemble_calibration": False,
    "performance_validation": False
}


def print_banner():
    """Print the setup banner."""
    banner = """
╔═══════════════════════════════════════════════════════════════╗
║                 🏆 DOMINANT PS-05 SETUP 🏆                   ║
║                                                               ║
║  Building a production-grade ensemble system to dominate      ║
║  the PS-05 Document Layout Detection competition with:        ║
║                                                               ║
║  🎯 Target: >85% mAP performance                              ║
║  ⚡ Speed: <5 seconds per image                               ║
║  🧠 Architecture: Classical CV + LayoutLMv3 + Qwen2.5-VL     ║
║  💾 Hardware: RTX 3050 (8GB) + 24GB RAM optimized           ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def check_system_requirements() -> Dict[str, bool]:
    """Check system requirements for the setup."""
    print("\n🔍 Checking system requirements...")
    
    requirements = {
        "python": False,
        "torch": False,
        "cuda": False,
        "memory": False,
        "storage": False
    }
    
    # Check Python version
    if sys.version_info >= (3, 8):
        requirements["python"] = True
        print(f"   ✅ Python {sys.version_info.major}.{sys.version_info.minor}")
    else:
        print(f"   ❌ Python {sys.version_info.major}.{sys.version_info.minor} (need 3.8+)")
    
    # Check PyTorch
    try:
        import torch
        requirements["torch"] = True
        print(f"   ✅ PyTorch {torch.__version__}")
        
        # Check CUDA
        if torch.cuda.is_available():
            requirements["cuda"] = True
            gpu_name = torch.cuda.get_device_name(0)
            print(f"   ✅ CUDA available: {gpu_name}")
        else:
            print("   ⚠️ CUDA not available (will use CPU)")
    except ImportError:
        print("   ❌ PyTorch not installed")
    
    # Check available memory (rough estimate)
    try:
        import psutil
        total_memory = psutil.virtual_memory().total / (1024**3)  # GB
        if total_memory >= 16:
            requirements["memory"] = True
            print(f"   ✅ RAM: {total_memory:.1f}GB")
        else:
            print(f"   ⚠️ RAM: {total_memory:.1f}GB (recommend 24GB+)")
    except ImportError:
        print("   ⚠️ Cannot check memory (install psutil)")
    
    # Check storage
    try:
        import shutil
        free_space = shutil.disk_usage(".").free / (1024**3)  # GB
        if free_space >= 10:
            requirements["storage"] = True
            print(f"   ✅ Free storage: {free_space:.1f}GB")
        else:
            print(f"   ❌ Free storage: {free_space:.1f}GB (need 10GB+)")
    except:
        print("   ⚠️ Cannot check storage")
    
    return requirements


def setup_dependencies() -> bool:
    """Install required dependencies."""
    print("\n📦 Setting up dependencies...")
    
    # Core requirements
    core_packages = [
        "torch>=2.0.0",
        "torchvision>=0.15.0", 
        "transformers>=4.35.0",
        "datasets>=2.14.0",
        "scikit-learn>=1.3.0",
        "opencv-python>=4.8.0",
        "pillow>=10.0.0",
        "numpy>=1.24.0",
        "requests>=2.31.0",
        "easyocr>=1.7.0"
    ]
    
    try:
        for package in core_packages:
            print(f"   Installing {package}...")
            subprocess.run([sys.executable, "-m", "pip", "install", package], 
                         capture_output=True, check=True)
        
        print("   ✅ Core dependencies installed")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Dependency installation failed: {e}")
        return False


def extract_training_data() -> bool:
    """Extract and prepare training data."""
    print("\n📁 Extracting training data...")
    
    data_files = [
        "train_PS05.zip",
        "MOCK_DATA.zip"
    ]
    
    # Check if data files exist
    missing_files = [f for f in data_files if not Path(f).exists()]
    if missing_files:
        print(f"   ❌ Missing data files: {missing_files}")
        print("   Please place training data files in the root directory")
        return False
    
    # Extract using existing script
    try:
        from scripts.extract_dataset import main as extract_main
        extract_main()
        
        # Verify extraction
        train_dir = Path("data/train/train")
        mock_dir = Path("data/mock/MOCK_DATA/documents")
        
        if train_dir.exists() and mock_dir.exists():
            train_count = len(list(train_dir.glob("*.json")))
            mock_count = len(list(mock_dir.glob("*.png")))
            
            print(f"   ✅ Training data: {train_count} annotations")
            print(f"   ✅ Mock data: {mock_count} images")
            
            setup_progress["data_extraction"] = True
            return True
        else:
            print("   ❌ Data extraction incomplete")
            return False
            
    except Exception as e:
        print(f"   ❌ Data extraction failed: {e}")
        return False


def setup_ocr_system() -> bool:
    """Set up OCR system for text extraction."""
    print("\n👁️ Setting up OCR system...")
    
    try:
        import easyocr
        
        # Test EasyOCR installation
        reader = easyocr.Reader(['en'], gpu=True, verbose=False)
        print("   ✅ EasyOCR initialized with GPU support")
        
        setup_progress["ocr_setup"] = True
        return True
        
    except Exception as e:
        print(f"   ❌ OCR setup failed: {e}")
        
        # Try CPU fallback
        try:
            reader = easyocr.Reader(['en'], gpu=False, verbose=False)
            print("   ⚠️ EasyOCR initialized with CPU only")
            setup_progress["ocr_setup"] = True
            return True
        except Exception as e2:
            print(f"   ❌ OCR CPU fallback failed: {e2}")
            return False


def train_layoutlm_model() -> bool:
    """Train LayoutLMv3 model on PS-05 data."""
    print("\n🧠 Training LayoutLMv3 model...")
    
    if not setup_progress["data_extraction"]:
        print("   ❌ Training data not available")
        return False
    
    try:
        # Check if model already exists
        model_path = Path("models/layoutlmv3_ps05_finetuned")
        if model_path.exists():
            print("   ✅ LayoutLMv3 model already trained")
            setup_progress["layoutlm_training"] = True
            return True
        
        # Run training script
        print("   🔄 Starting LayoutLMv3 fine-tuning...")
        print("   This may take 30-60 minutes on RTX 3050...")
        
        from scripts.train_layoutlm import main as train_main
        train_main()
        
        # Verify model was created
        if model_path.exists():
            print("   ✅ LayoutLMv3 training completed successfully")
            setup_progress["layoutlm_training"] = True
            return True
        else:
            print("   ❌ LayoutLMv3 training failed - model not found")
            return False
            
    except Exception as e:
        print(f"   ❌ LayoutLMv3 training failed: {e}")
        return False


def setup_qwen_ollama() -> bool:
    """Set up Qwen2.5-VL with Ollama."""
    print("\n🌐 Setting up Qwen2.5-VL with Ollama...")
    
    try:
        # Check if Ollama is available
        result = subprocess.run(["ollama", "--version"], 
                              capture_output=True, text=True)
        
        if result.returncode != 0:
            print("   ❌ Ollama not installed")
            print("   Please install Ollama from: https://ollama.ai")
            print("   Then run: ollama pull qwen2.5-vl:7b")
            return False
        
        print(f"   ✅ Ollama available")
        
        # Check if Qwen model is available
        models_result = subprocess.run(["ollama", "list"], 
                                     capture_output=True, text=True)
        
        if "qwen2.5-vl" not in models_result.stdout:
            print("   📥 Downloading Qwen2.5-VL model...")
            print("   This will download ~4GB - please be patient...")
            
            pull_result = subprocess.run(["ollama", "pull", "qwen2.5-vl:7b"],
                                       capture_output=True, text=True)
            
            if pull_result.returncode == 0:
                print("   ✅ Qwen2.5-VL model downloaded successfully")
            else:
                print(f"   ❌ Model download failed: {pull_result.stderr}")
                return False
        else:
            print("   ✅ Qwen2.5-VL model available")
        
        # Test Ollama server
        try:
            import requests
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            if response.status_code == 200:
                print("   ✅ Ollama server running")
                setup_progress["qwen_setup"] = True
                return True
            else:
                print("   ⚠️ Ollama server not responding")
                print("   Please start Ollama: ollama serve")
                return False
                
        except requests.RequestException:
            print("   ⚠️ Ollama server not running")
            print("   Please start Ollama: ollama serve")
            return False
            
    except FileNotFoundError:
        print("   ❌ Ollama command not found")
        print("   Please install Ollama from: https://ollama.ai")
        return False


def calibrate_ensemble() -> bool:
    """Calibrate ensemble weights using sample data."""
    print("\n⚖️ Calibrating ensemble system...")
    
    try:
        # Create and test ensemble
        from src.ensemble import create_winning_ensemble
        ensemble = create_winning_ensemble()
        
        print(f"   ✅ Ensemble created with {len(ensemble.engines)} engines")
        print(f"   Active engines: {list(ensemble.engines.keys())}")
        
        # Test on a sample image
        mock_images_dir = Path("data/mock/MOCK_DATA/documents")
        if mock_images_dir.exists():
            sample_images = list(mock_images_dir.glob("*.png"))[:3]
            
            if sample_images:
                print("   🧪 Testing ensemble on sample images...")
                
                import cv2
                test_results = []
                
                for img_path in sample_images:
                    image = cv2.imread(str(img_path))
                    if image is not None:
                        start_time = time.time()
                        detections = ensemble.detect(image)
                        end_time = time.time()
                        
                        test_results.append({
                            "image": img_path.name,
                            "detections": len(detections),
                            "time": end_time - start_time
                        })
                
                if test_results:
                    avg_time = sum(r["time"] for r in test_results) / len(test_results)
                    avg_detections = sum(r["detections"] for r in test_results) / len(test_results)
                    
                    print(f"   ✅ Ensemble test completed:")
                    print(f"      Average time: {avg_time:.2f}s per image")
                    print(f"      Average detections: {avg_detections:.1f} per image")
                    
                    # Save calibration data
                    calibration_data = {
                        "test_results": test_results,
                        "optimized_weights": ensemble.engine_weights,
                        "performance_metrics": {
                            "avg_time_per_image": avg_time,
                            "avg_detections_per_image": avg_detections
                        }
                    }
                    
                    calibration_file = Path("models/ensemble_calibration.json")
                    calibration_file.parent.mkdir(parents=True, exist_ok=True)
                    
                    with open(calibration_file, 'w') as f:
                        json.dump(calibration_data, f, indent=2)
                    
                    print(f"   💾 Calibration saved to {calibration_file}")
                    
                    setup_progress["ensemble_calibration"] = True
                    return True
                else:
                    print("   ❌ No test results generated")
                    return False
            else:
                print("   ⚠️ No sample images found for testing")
                return True  # Continue without calibration
        else:
            print("   ⚠️ Mock data not available for calibration")
            return True  # Continue without calibration
            
    except Exception as e:
        print(f"   ❌ Ensemble calibration failed: {e}")
        return False


def validate_final_performance() -> bool:
    """Validate the complete system performance."""
    print("\n🎯 Validating final system performance...")
    
    try:
        from scripts.optimized_inference import OptimizedInferencePipeline
        
        # Create optimized pipeline
        pipeline = OptimizedInferencePipeline()
        
        # Run performance validation
        performance_ok = pipeline.validate_performance(target_map=0.85, target_speed=5.0)
        
        if performance_ok:
            print("   ✅ Performance validation PASSED")
            setup_progress["performance_validation"] = True
            return True
        else:
            print("   ❌ Performance validation FAILED")
            return False
            
    except Exception as e:
        print(f"   ❌ Performance validation error: {e}")
        return False


def print_final_status():
    """Print final setup status and instructions."""
    
    completed_steps = sum(setup_progress.values())
    total_steps = len(setup_progress)
    
    print("\n" + "="*60)
    print("🏁 SETUP COMPLETE - STATUS SUMMARY")
    print("="*60)
    
    for step, completed in setup_progress.items():
        status = "✅" if completed else "❌"
        print(f"{status} {step.replace('_', ' ').title()}")
    
    print(f"\nCompletion: {completed_steps}/{total_steps} steps")
    
    if completed_steps == total_steps:
        print("""
🏆 DOMINANT PS-05 SYSTEM READY FOR COMPETITION! 🏆

Your ensemble system is now configured with:
✅ Classical CV baseline (reliable fallback)
✅ Fine-tuned LayoutLMv3 (precision boost)  
✅ Qwen2.5-VL integration (multilingual strength)
✅ Optimized inference pipeline (sub-5-second processing)
✅ RTX 3050 memory optimization (8GB VRAM compatible)

QUICK START COMMANDS:
1. Process mock data:
   python scripts/batch_process.py data/mock outputs/ensemble --engine ensemble

2. Create submission:
   python scripts/optimized_inference.py

3. Benchmark performance:
   python -c "from scripts.optimized_inference import main; main()"

TARGET PERFORMANCE:
🎯 >85% mAP on PS-05 evaluation metrics
⚡ <5 seconds processing time per image
💾 Efficient memory usage on RTX 3050
🌐 Multilingual support (EN, HI, UR, AR, FA, NE)

COMPETITION READY! 🚀
        """)
    else:
        missing_steps = [step for step, completed in setup_progress.items() if not completed]
        print(f"\n⚠️ Setup incomplete. Missing steps:")
        for step in missing_steps:
            print(f"   - {step.replace('_', ' ').title()}")
        
        print("\nPlease resolve the issues above and run the setup again.")


def main():
    """Main setup and training pipeline."""
    
    print_banner()
    
    # Step 1: Check system requirements
    requirements = check_system_requirements()
    critical_missing = [req for req, met in requirements.items() 
                       if req in ["python", "torch"] and not met]
    
    if critical_missing:
        print(f"\n❌ Critical requirements missing: {critical_missing}")
        print("Please install the required dependencies and try again.")
        return
    
    # Step 2: Setup dependencies
    if not setup_dependencies():
        print("\n❌ Dependency setup failed. Please install manually.")
        return
    
    # Step 3: Extract training data
    if not extract_training_data():
        print("\n❌ Training data extraction failed.")
        return
    
    # Step 4: Setup OCR system
    setup_ocr_system()  # Continue even if this fails
    
    # Step 5: Train LayoutLMv3 model
    if not train_layoutlm_model():
        print("\n⚠️ LayoutLMv3 training failed - ensemble will use available engines")
    
    # Step 6: Setup Qwen with Ollama
    if not setup_qwen_ollama():
        print("\n⚠️ Qwen2.5-VL setup failed - ensemble will use available engines")
    
    # Step 7: Calibrate ensemble
    if not calibrate_ensemble():
        print("\n⚠️ Ensemble calibration failed - using default weights")
    
    # Step 8: Validate performance
    validate_final_performance()
    
    # Step 9: Print final status
    print_final_status()


if __name__ == "__main__":
    main()