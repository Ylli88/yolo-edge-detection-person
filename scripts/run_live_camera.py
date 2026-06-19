"""
Live Camera Person Detection with YOLO
======================================
Real-time person detection using trained YOLO models.
Supports all trained model variants (RGB, grayscale, edge-detected).

Controls:
- 'q' or ESC: Quit
- 'p': Pause/Resume
- 's': Save screenshot
- '+'/'-': Adjust confidence threshold
- '1'-'9': Quick switch between models (if configured)
"""

import cv2
import time
from pathlib import Path
from ultralytics import YOLO
import numpy as np


# ========================================
# CONFIGURATION
# ========================================

# Model to use (path to trained weights)
# Change this to test different trained models
MODEL_WEIGHTS = "runs/detect/yolo_training/rgb/weights/best.pt"

# Camera settings
CAMERA_INDEX = 0  # 0 for default webcam, 1 for external camera
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

# Detection settings
CONFIDENCE_THRESHOLD = 0.5  # Min confidence for detections
IOU_THRESHOLD = 0.45  # Non-maximum suppression threshold
MAX_DETECTIONS = 100  # Maximum number of detections per frame

# Display settings
SHOW_FPS = True
SHOW_CONFIDENCE = True
SHOW_CLASS_LABELS = True
BOX_THICKNESS = 2
FONT_SCALE = 0.6
FONT_THICKNESS = 2

# Colors (BGR format)
BOX_COLOR = (0, 255, 0)  # Green
TEXT_COLOR = (255, 255, 255)  # White
TEXT_BG_COLOR = (0, 128, 0)  # Dark green

# Screenshot directory
SCREENSHOT_DIR = Path("screenshots")
SCREENSHOT_DIR.mkdir(exist_ok=True)

# Quick model switching (optional)
# Uncomment and configure to enable number key model switching
QUICK_MODELS = {
    # '1': "runs/detect/yolo_training/rgb/weights/best.pt",
    # '2': "runs/detect/yolo_training/gray/weights/best.pt",
    # '3': "runs/detect/yolo_training/rgb_enh_diag2/weights/best.pt",
}


# ========================================
# HELPER FUNCTIONS
# ========================================

def load_model(weights_path: str) -> YOLO:
    """Load YOLO model from weights file"""
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")
    
    print(f"Loading model from: {weights_path}")
    model = YOLO(str(weights_path))
    print(f"Model loaded successfully!")
    return model


def initialize_camera(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    """Initialize camera with specified settings"""
    cap = cv2.VideoCapture(index)
    
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {index}")
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"Camera initialized: {actual_width}x{actual_height} @ {actual_fps} FPS")
    return cap


def draw_detections(frame: np.ndarray, results, conf_threshold: float,
                    show_conf: bool = True, show_labels: bool = True) -> tuple:
    """
    Draw bounding boxes and labels on frame
    Returns (annotated_frame, detection_count)
    """
    annotated_frame = frame.copy()
    detection_count = 0
    
    if results[0].boxes is not None:
        boxes = results[0].boxes
        
        for box in boxes:
            # Get box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            # Filter by confidence
            if conf < conf_threshold:
                continue
            
            detection_count += 1
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), 
                         BOX_COLOR, BOX_THICKNESS)
            
            # Prepare label text
            label_parts = []
            if show_labels:
                class_name = results[0].names[cls]
                label_parts.append(class_name)
            if show_conf:
                label_parts.append(f"{conf:.2f}")
            
            if label_parts:
                label = " ".join(label_parts)
                
                # Calculate text size for background
                (text_width, text_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS
                )
                
                # Draw text background
                cv2.rectangle(annotated_frame, 
                            (x1, y1 - text_height - baseline - 5),
                            (x1 + text_width, y1),
                            TEXT_BG_COLOR, -1)
                
                # Draw text
                cv2.putText(annotated_frame, label,
                          (x1, y1 - baseline - 2),
                          cv2.FONT_HERSHEY_SIMPLEX,
                          FONT_SCALE, TEXT_COLOR, FONT_THICKNESS)
    
    return annotated_frame, detection_count


def draw_info_overlay(frame: np.ndarray, fps: float, detection_count: int,
                     conf_threshold: float, paused: bool = False) -> np.ndarray:
    """Draw information overlay on frame"""
    overlay = frame.copy()
    height, width = frame.shape[:2]
    
    # Info panel background
    panel_height = 120
    cv2.rectangle(overlay, (0, 0), (width, panel_height), (0, 0, 0), -1)
    
    # Apply transparency
    alpha = 0.6
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    
    # FPS
    if SHOW_FPS:
        cv2.putText(frame, f"FPS: {fps:.1f}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                   0.7, (0, 255, 0), 2)
    
    # Detection count
    cv2.putText(frame, f"Detections: {detection_count}",
               (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
               0.7, (0, 255, 255), 2)
    
    # Confidence threshold
    cv2.putText(frame, f"Confidence: {conf_threshold:.2f}",
               (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
               0.7, (255, 255, 0), 2)
    
    # Paused indicator
    if paused:
        cv2.putText(frame, "PAUSED",
                   (width - 150, 30), cv2.FONT_HERSHEY_SIMPLEX,
                   0.8, (0, 0, 255), 2)
    
    return frame


def save_screenshot(frame: np.ndarray, directory: Path) -> str:
    """Save frame as screenshot"""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = directory / f"screenshot_{timestamp}.jpg"
    cv2.imwrite(str(filename), frame)
    return str(filename)


def print_controls():
    """Print keyboard controls"""
    print("\n" + "="*60)
    print("LIVE CAMERA DETECTION - CONTROLS")
    print("="*60)
    print("  'q' or ESC  : Quit")
    print("  'p'         : Pause/Resume")
    print("  's'         : Save screenshot")
    print("  '+'         : Increase confidence threshold")
    print("  '-'         : Decrease confidence threshold")
    if QUICK_MODELS:
        print("\n  Model switching:")
        for key, path in QUICK_MODELS.items():
            model_name = Path(path).parent.parent.name
            print(f"  '{key}'         : Switch to {model_name}")
    print("="*60 + "\n")


# ========================================
# MAIN FUNCTION
# ========================================

def main():
    """Main execution function"""
    print("\n" + "="*60)
    print("YOLO LIVE CAMERA PERSON DETECTION")
    print("="*60)
    
    # Load model
    try:
        model = load_model(MODEL_WEIGHTS)
        current_model_path = MODEL_WEIGHTS
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Initialize camera
    try:
        cap = initialize_camera(CAMERA_INDEX, CAMERA_WIDTH, 
                              CAMERA_HEIGHT, CAMERA_FPS)
    except Exception as e:
        print(f"Error initializing camera: {e}")
        return
    
    print_controls()
    
    # State variables
    conf_threshold = CONFIDENCE_THRESHOLD
    paused = False
    fps_history = []
    frame_count = 0
    
    print("Starting detection... (press 'q' to quit)\n")
    
    try:
        while True:
            # Handle pause
            if paused:
                key = cv2.waitKey(100) & 0xFF
                if key == ord('p'):
                    paused = False
                    print("Resumed")
                elif key == ord('q') or key == 27:  # ESC
                    break
                continue
            
            # Capture frame
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            frame_count += 1
            start_time = time.time()
            
            # Run detection
            results = model(frame, conf=conf_threshold, iou=IOU_THRESHOLD,
                          max_det=MAX_DETECTIONS, verbose=False)
            
            # Draw detections
            annotated_frame, detection_count = draw_detections(
                frame, results, conf_threshold,
                show_conf=SHOW_CONFIDENCE,
                show_labels=SHOW_CLASS_LABELS
            )
            
            # Calculate FPS
            inference_time = time.time() - start_time
            current_fps = 1.0 / inference_time if inference_time > 0 else 0
            fps_history.append(current_fps)
            if len(fps_history) > 30:
                fps_history.pop(0)
            avg_fps = sum(fps_history) / len(fps_history)
            
            # Draw info overlay
            annotated_frame = draw_info_overlay(
                annotated_frame, avg_fps, detection_count,
                conf_threshold, paused
            )
            
            # Display frame
            cv2.imshow("YOLO Live Detection", annotated_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # q or ESC
                break
            elif key == ord('p'):
                paused = True
                print("Paused (press 'p' to resume)")
            elif key == ord('s'):
                filename = save_screenshot(annotated_frame, SCREENSHOT_DIR)
                print(f"Screenshot saved: {filename}")
            elif key == ord('+') or key == ord('='):
                conf_threshold = min(0.95, conf_threshold + 0.05)
                print(f"Confidence threshold: {conf_threshold:.2f}")
            elif key == ord('-') or key == ord('_'):
                conf_threshold = max(0.05, conf_threshold - 0.05)
                print(f"Confidence threshold: {conf_threshold:.2f}")
            elif chr(key) in QUICK_MODELS:
                # Quick model switching
                new_model_path = QUICK_MODELS[chr(key)]
                if new_model_path != current_model_path:
                    try:
                        print(f"\nSwitching to model: {new_model_path}")
                        model = load_model(new_model_path)
                        current_model_path = new_model_path
                        fps_history.clear()  # Reset FPS calculation
                    except Exception as e:
                        print(f"Error loading model: {e}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Print statistics
        print("\n" + "="*60)
        print("SESSION STATISTICS")
        print("="*60)
        print(f"Total frames processed: {frame_count}")
        if fps_history:
            print(f"Average FPS: {sum(fps_history)/len(fps_history):.2f}")
        print("="*60 + "\n")


if __name__ == "__main__":
    main()
