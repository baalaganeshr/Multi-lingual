#!/usr/bin/env python3
"""
PS-05 Submission Zip Creator
Creates the final submission.zip file for PS-05 competition
"""

import zipfile
import json
from pathlib import Path
import argparse
import time

def create_submission_zip(json_dir: str, output_zip: str):
    """Create PS-05 competition submission zip file."""
    
    print("📦 PS-05 SUBMISSION ZIP CREATOR")
    print("=" * 50)
    
    json_path = Path(json_dir)
    if not json_path.exists():
        print(f"❌ JSON directory not found: {json_path}")
        return False
    
    # Find all JSON files
    json_files = list(json_path.glob("*.json"))
    
    # Exclude summary files
    json_files = [f for f in json_files if not f.name.endswith("_summary.json")]
    
    if not json_files:
        print(f"❌ No JSON files found in {json_path}")
        return False
    
    print(f"📄 Found {len(json_files)} JSON submission files")
    
    # Create zip file
    zip_path = Path(output_zip)
    
    try:
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            
            print("🗂️  Adding files to zip...")
            
            for i, json_file in enumerate(json_files):
                # Add to zip with just filename (no directory structure)
                arcname = json_file.name
                zipf.write(json_file, arcname)
                
                if (i + 1) % 100 == 0:
                    print(f"   📋 Added {i+1}/{len(json_files)} files...")
            
            print(f"✅ Added all {len(json_files)} files to zip")
    
    except Exception as e:
        print(f"❌ Error creating zip: {e}")
        return False
    
    # Verify zip file
    try:
        with zipfile.ZipFile(zip_path, 'r') as zipf:
            file_count = len(zipf.namelist())
            print(f"🔍 Verification: {file_count} files in zip")
            
            if file_count != len(json_files):
                print("⚠️ File count mismatch!")
                return False
                
    except Exception as e:
        print(f"❌ Zip verification failed: {e}")
        return False
    
    # Final stats
    zip_size = zip_path.stat().st_size
    zip_size_mb = zip_size / (1024 * 1024)
    
    print("=" * 50)
    print("🏆 PS-05 SUBMISSION ZIP READY!")
    print(f"📦 File: {zip_path}")
    print(f"📊 Size: {zip_size_mb:.1f} MB ({file_count} JSON files)")
    print(f"🎯 Format: PS-05 Competition Standard")
    print("=" * 50)
    
    return True

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Create PS-05 submission zip")
    parser.add_argument("json_dir", help="Directory containing JSON submission files")
    parser.add_argument("output_zip", help="Output zip filename")
    
    args = parser.parse_args()
    
    success = create_submission_zip(args.json_dir, args.output_zip)
    
    if success:
        print("\n🎉 SUBMISSION ZIP READY FOR PS-05! 🎉")
        print("Upload this file to the competition platform!")
    else:
        print("\n❌ Failed to create submission zip")
        
    return success

if __name__ == "__main__":
    main()