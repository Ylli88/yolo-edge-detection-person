"""
Automate All Dataset Conversions
=================================
This script runs all dataset conversion scripts in the correct order
to generate all 10 YOLO dataset variants from the original VOC format.

Dataset Pipeline:
1. VOC XML → YOLO RGB (base dataset)
2. YOLO RGB → YOLO Grayscale
3. Generate all edge detection variants:
   - RGB: diag1, diag2, enh_diag1, enh_diag2
   - Gray: diag1, diag2, enh_diag1, enh_diag2

All datasets maintain consistent 614/288 train/val splits.
"""

import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime

# Configuration
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# Define all conversion scripts in execution order
CONVERSION_PIPELINE = [
    {
        "name": "VOC XML → YOLO RGB",
        "script": "xml_2_yolo_rgb.py",
        "output": "dataset_versions/dataset_yolo_rgb",
        "description": "Convert VOC XML annotations to YOLO format with RGB images"
    },
    {
        "name": "RGB → Grayscale",
        "script": "rgb_2_gray.py",
        "output": "dataset_versions/dataset_yolo_gray",
        "description": "Convert RGB images to grayscale (3-channel)"
    },
    {
        "name": "Gray Diagonal 1 (\\)",
        "script": "gray_diag1_dataset.py",
        "output": "dataset_versions/dataset_yolo_gray_diag1_delta1",
        "description": "Apply \\ diagonal edge detection on grayscale"
    },
    {
        "name": "Gray Diagonal 2 (/)",
        "script": "gray_diag2_dataset.py",
        "output": "dataset_versions/dataset_yolo_gray_diag2_delta1",
        "description": "Apply / diagonal edge detection on grayscale"
    },
    {
        "name": "Gray Enhanced Diagonal 1",
        "script": "gray_enh_diag1_dataset.py",
        "output": "dataset_versions/dataset_yolo_gray_enh_diag1_delta1",
        "description": "Enhanced grayscale with \\ diagonal edges"
    },
    {
        "name": "Gray Enhanced Diagonal 2",
        "script": "gray_enh_diag2_dataset.py",
        "output": "dataset_versions/dataset_yolo_gray_enh_diag2_delta1",
        "description": "Enhanced grayscale with both diagonal edges"
    },
    {
        "name": "RGB Diagonal 1 (\\)",
        "script": "rgb_diag1_dataset.py",
        "output": "dataset_versions/dataset_yolo_rgb_diag1_delta1",
        "description": "Apply \\ diagonal edge detection on RGB"
    },
    {
        "name": "RGB Diagonal 2 (/)",
        "script": "rgb_diag2_dataset.py",
        "output": "dataset_versions/dataset_yolo_rgb_diag2_delta1",
        "description": "Apply / diagonal edge detection on RGB"
    },
    {
        "name": "RGB Enhanced Diagonal 1",
        "script": "rgb_enh_diag1_dataset.py",
        "output": "dataset_versions/dataset_yolo_rgb_enh_diag1_delta1",
        "description": "Enhanced RGB with \\ diagonal edges"
    },
    {
        "name": "RGB Enhanced Diagonal 2",
        "script": "rgb_enh_diag2_dataset.py",
        "output": "dataset_versions/dataset_yolo_rgb_enh_diag2_delta1",
        "description": "Enhanced RGB with both diagonal edges"
    }
]


def print_header(text, char="="):
    """Print a formatted header"""
    line = char * 70
    print(f"\n{line}")
    print(f"{text.center(70)}")
    print(f"{line}\n")


def print_step(step_num, total_steps, name):
    """Print step information"""
    print(f"\n{'─' * 70}")
    print(f"[{step_num}/{total_steps}] {name}")
    print(f"{'─' * 70}")


def run_script(script_path):
    """
    Run a Python script and return success status
    
    Args:
        script_path: Path to the script to run
        
    Returns:
        tuple: (success: bool, elapsed_time: float)
    """
    start_time = time.time()
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout per script
        )
        
        elapsed_time = time.time() - start_time
        
        if result.returncode == 0:
            # Print script output if successful
            if result.stdout:
                print(result.stdout)
            return True, elapsed_time
        else:
            print(f"[ERROR] Script failed with return code {result.returncode}")
            if result.stderr:
                print(f"Error output:\n{result.stderr}")
            if result.stdout:
                print(f"Standard output:\n{result.stdout}")
            return False, elapsed_time
            
    except subprocess.TimeoutExpired:
        elapsed_time = time.time() - start_time
        print(f"[ERROR] Script timed out after {elapsed_time:.1f} seconds")
        return False, elapsed_time
        
    except Exception as e:
        elapsed_time = time.time() - start_time
        print(f"[ERROR] Exception occurred: {str(e)}")
        return False, elapsed_time


def verify_dataset(dataset_path, expected_train=614, expected_val=288):
    """
    Verify that a dataset has the correct structure and counts
    
    Args:
        dataset_path: Path to the dataset directory
        expected_train: Expected number of training samples
        expected_val: Expected number of validation samples
        
    Returns:
        bool: True if dataset is valid
    """
    dataset_path = Path(dataset_path)
    
    if not dataset_path.exists():
        return False
    
    try:
        train_img_dir = dataset_path / "images" / "train"
        val_img_dir = dataset_path / "images" / "val"
        train_lbl_dir = dataset_path / "labels" / "train"
        val_lbl_dir = dataset_path / "labels" / "val"
        
        # Count files
        train_imgs = len(list(train_img_dir.glob("*.*"))) if train_img_dir.exists() else 0
        val_imgs = len(list(val_img_dir.glob("*.*"))) if val_img_dir.exists() else 0
        train_lbls = len(list(train_lbl_dir.glob("*.txt"))) if train_lbl_dir.exists() else 0
        val_lbls = len(list(val_lbl_dir.glob("*.txt"))) if val_lbl_dir.exists() else 0
        
        # Check if counts match expected
        if (train_imgs == expected_train and val_imgs == expected_val and 
            train_lbls == expected_train and val_lbls == expected_val):
            return True
        else:
            print(f"   [WARNING] Count mismatch: Train={train_imgs}/{train_lbls}, Val={val_imgs}/{val_lbls}")
            return False
            
    except Exception as e:
        print(f"   [WARNING] Verification error: {str(e)}")
        return False


def main():
    """Main execution function"""
    print_header("AUTOMATED DATASET CONVERSION PIPELINE")
    
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Total datasets to generate: {len(CONVERSION_PIPELINE)}")
    
    # Track results
    results = []
    total_start_time = time.time()
    
    # Execute each script in order
    for idx, step in enumerate(CONVERSION_PIPELINE, 1):
        print_step(idx, len(CONVERSION_PIPELINE), step["name"])
        print(f"Description: {step['description']}")
        print(f"Output: {step['output']}")
        
        script_path = SCRIPT_DIR / step["script"]
        
        if not script_path.exists():
            print(f"[ERROR] Script not found: {script_path}")
            results.append({
                "step": step["name"],
                "success": False,
                "time": 0,
                "verified": False
            })
            continue
        
        print(f"\nRunning: {step['script']}")
        success, elapsed_time = run_script(script_path)
        
        if success:
            print(f"[OK] Completed in {elapsed_time:.1f} seconds")
            
            # Verify output
            print(f"Verifying output...")
            verified = verify_dataset(PROJECT_ROOT / step["output"])
            if verified:
                print("[OK] Dataset verified: 614 train / 288 val")
            else:
                print("[WARNING] Dataset verification failed")
                
            results.append({
                "step": step["name"],
                "success": True,
                "time": elapsed_time,
                "verified": verified
            })
        else:
            print(f"[FAILED] Failed after {elapsed_time:.1f} seconds")
            results.append({
                "step": step["name"],
                "success": False,
                "time": elapsed_time,
                "verified": False
            })
            
            # Ask if we should continue or stop
            user_input = input("\nContinue with remaining steps? (y/n): ")
            if user_input.lower() != 'y':
                print("\n[WARNING] Pipeline execution stopped by user")
                break
    
    # Summary
    total_elapsed = time.time() - total_start_time
    print_header("EXECUTION SUMMARY")
    
    successful = sum(1 for r in results if r["success"])
    verified = sum(1 for r in results if r["verified"])
    
    print(f"{'Step':<35} {'Status':<12} {'Time':<10} {'Verified'}")
    print("─" * 70)
    
    for result in results:
        status = "[OK] Success" if result["success"] else "[FAILED]     "
        verify_status = "[OK]" if result["verified"] else "[NO]"
        time_str = f"{result['time']:.1f}s"
        print(f"{result['step']:<35} {status:<12} {time_str:<10} {verify_status}")
    
    print("─" * 70)
    print(f"\nTotal execution time: {total_elapsed:.1f} seconds ({total_elapsed/60:.1f} minutes)")
    print(f"Successful: {successful}/{len(results)}")
    print(f"Verified: {verified}/{len(results)}")
    
    if successful == len(results) and verified == len(results):
        print("\n[SUCCESS] All datasets generated and verified successfully!")
        return 0
    elif successful == len(results):
        print("\n[WARNING] All datasets generated but some verification failed")
        return 1
    else:
        print("\n[FAILED] Some datasets failed to generate")
        return 2


if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n[WARNING] Pipeline interrupted by user (Ctrl+C)")
        sys.exit(130)
    except Exception as e:
        print(f"\n\n[ERROR] Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
