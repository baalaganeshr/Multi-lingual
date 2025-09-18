#!/usr/bin/env python3
"""
🏆 PS-05 DOMINANT DOCKER BUILDER 🏆
Builds and launches the complete winning ensemble system in Docker
"""

import subprocess
import sys
import os
import time
from pathlib import Path

def run_command(cmd, description, check=True):
    """Run a command with description."""
    print(f"\n🔧 {description}...")
    print(f"Command: {cmd}")
    
    if isinstance(cmd, str):
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    else:
        result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"✅ {description} completed successfully!")
        if result.stdout:
            print("Output:", result.stdout[:500])
    else:
        print(f"❌ {description} failed!")
        print("Error:", result.stderr[:500])
        if check:
            sys.exit(1)
    
    return result

def check_docker():
    """Check if Docker is available and running."""
    print("🐳 Checking Docker availability...")
    
    # Check Docker installation
    result = run_command("docker --version", "Checking Docker installation", check=False)
    if result.returncode != 0:
        print("❌ Docker not installed! Please install Docker Desktop first.")
        sys.exit(1)
    
    # Check Docker daemon
    result = run_command("docker info", "Checking Docker daemon", check=False)
    if result.returncode != 0:
        print("❌ Docker daemon not running! Please start Docker Desktop.")
        sys.exit(1)
        
    # Check NVIDIA Docker (for GPU support)
    result = run_command("docker run --rm --gpus all nvidia/cuda:11.8-base-ubuntu22.04 nvidia-smi", "Checking GPU support", check=False)
    if result.returncode == 0:
        print("✅ GPU support available!")
    else:
        print("⚠️ GPU support not available - will run in CPU mode")

def build_winning_container():
    """Build the PS-05 winning Docker container."""
    print("\n🏗️ BUILDING PS-05 DOMINANT CONTAINER")
    print("=" * 50)
    
    # Clean previous builds
    run_command("docker system prune -f", "Cleaning Docker cache", check=False)
    
    # Build the container
    build_cmd = [
        "docker", "build",
        "-t", "ps05-dominant:latest",
        "-t", "ps05-dominant:winning",
        "--build-arg", "BUILDKIT_INLINE_CACHE=1",
        "."
    ]
    
    run_command(build_cmd, "Building PS-05 Dominant Container")
    
    # Verify build
    run_command("docker images ps05-dominant", "Verifying container build")

def launch_winning_system():
    """Launch the complete winning system."""
    print("\n🚀 LAUNCHING PS-05 WINNING SYSTEM")
    print("=" * 50)
    
    # Stop any existing containers
    run_command("docker-compose down", "Stopping existing containers", check=False)
    
    # Launch the system
    launch_cmd = [
        "docker-compose", "up", "-d", "--remove-orphans"
    ]
    
    run_command(launch_cmd, "Launching winning system")
    
    # Wait for system to start
    print("⏳ Waiting for system initialization...")
    time.sleep(10)
    
    # Check container status
    run_command("docker-compose ps", "Checking container status")
    
    # Show logs
    print("\n📊 SYSTEM LOGS:")
    run_command("docker-compose logs --tail=20", "Fetching system logs", check=False)

def validate_system():
    """Validate the system is working correctly."""
    print("\n🧪 VALIDATING WINNING SYSTEM")
    print("=" * 50)
    
    # Run validation
    validate_cmd = [
        "docker-compose", "exec", "-T", "ps05-dominant",
        "python", "validate_system.py"
    ]
    
    run_command(validate_cmd, "Running system validation")
    
    # Test classical engine
    test_cmd = [
        "docker-compose", "exec", "-T", "ps05-dominant",
        "python", "scripts/test_core_engine.py"
    ]
    
    run_command(test_cmd, "Testing classical engine")

def show_usage_guide():
    """Show usage guide for the Docker system."""
    print("""
🏆 PS-05 DOCKER SYSTEM - USAGE GUIDE 🏆
==================================================

✅ System is running! Here's how to use it:

📸 Process images with ensemble:
docker-compose exec ps05-dominant python scripts/batch_process.py data/mock/MOCK_DATA/documents outputs/ensemble --engine ensemble

🧠 Train LayoutLMv3:
docker-compose exec ps05-dominant python scripts/train_layoutlm.py

🌐 Use Qwen2.5-VL:
docker-compose exec ps05-dominant python scripts/batch_process.py data/mock/MOCK_DATA/documents outputs/qwen --engine qwen

🔍 Monitor system:
docker-compose logs -f ps05-dominant

📊 Check GPU usage:
docker-compose exec ps05-dominant nvidia-smi

🛑 Stop system:
docker-compose down

💻 Enter container:
docker-compose exec ps05-dominant bash

🏃 Quick processing test:
docker-compose exec ps05-dominant python scripts/standalone_classical.py data/mock/MOCK_DATA/documents outputs/docker_test --max-files 5

==================================================
🎯 Your PS-05 Dominant System is READY TO WIN! 🎯
    """)

def main():
    """Main function to build and launch the winning system."""
    print("🏆 PS-05 DOMINANT DOCKER BUILDER")
    print("Building the ultimate competition-winning system!")
    print("=" * 60)
    
    try:
        # Check requirements
        check_docker()
        
        # Build container
        build_winning_container()
        
        # Launch system
        launch_winning_system()
        
        # Validate system
        validate_system()
        
        # Show usage guide
        show_usage_guide()
        
        print("\n🎉 PS-05 DOMINANT SYSTEM READY FOR WINNING! 🎉")
        
    except KeyboardInterrupt:
        print("\n⚠️ Build interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Build failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()