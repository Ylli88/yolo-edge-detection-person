"""
Visualization script to compare XML (PASCAL VOC) and YOLO format annotations.
This script creates side-by-side visualizations for paper documentation.
"""

import cv2
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

# Configuration
ORIGINAL_DATASET_DIR = Path("dataset/Train")
YOLO_DATASET_DIR = Path("dataset_versions/dataset_yolo_rgb")  # Change this to visualize different versions

# Colors for different classes
COLORS = {
    'person': (255, 0, 0),      # Red
    'bicycle': (0, 255, 0),     # Green
    'default': (255, 255, 0)    # Yellow
}

CLASS_NAMES = {
    0: 'person',
    1: 'bicycle'
}


def parse_xml_annotation(xml_path):
    """Parse PASCAL VOC XML annotation file."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Get image dimensions
    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)
    
    # Get all objects
    objects = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        bndbox = obj.find('bndbox')
        xmin = int(bndbox.find('xmin').text)
        ymin = int(bndbox.find('ymin').text)
        xmax = int(bndbox.find('xmax').text)
        ymax = int(bndbox.find('ymax').text)
        
        objects.append({
            'class': name,
            'bbox': [xmin, ymin, xmax, ymax]
        })
    
    return width, height, objects


def parse_yolo_annotation(txt_path, img_width, img_height):
    """Parse YOLO format annotation file."""
    objects = []
    
    if not txt_path.exists():
        return objects
    
    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width_norm = float(parts[3])
            height_norm = float(parts[4])
            
            # Convert YOLO format to absolute coordinates
            x_center_abs = x_center * img_width
            y_center_abs = y_center * img_height
            width_abs = width_norm * img_width
            height_abs = height_norm * img_height
            
            xmin = int(x_center_abs - width_abs / 2)
            ymin = int(y_center_abs - height_abs / 2)
            xmax = int(x_center_abs + width_abs / 2)
            ymax = int(y_center_abs + height_abs / 2)
            
            objects.append({
                'class': CLASS_NAMES.get(class_id, 'unknown'),
                'bbox': [xmin, ymin, xmax, ymax]
            })
    
    return objects


def draw_boxes_opencv(image, objects, title="Image", color_dict=COLORS):
    """Draw bounding boxes on image using OpenCV."""
    img_copy = image.copy()
    
    for obj in objects:
        bbox = obj['bbox']
        class_name = obj['class']
        color = color_dict.get(class_name, color_dict['default'])
        
        # Draw rectangle
        cv2.rectangle(img_copy, 
                     (bbox[0], bbox[1]), 
                     (bbox[2], bbox[3]), 
                     color, 3)
        
        # Draw label background
        label = f"{class_name}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        
        cv2.rectangle(img_copy, 
                     (bbox[0], bbox[1] - text_height - baseline - 5),
                     (bbox[0] + text_width, bbox[1]),
                     color, -1)
        
        # Draw text
        cv2.putText(img_copy, label, 
                   (bbox[0], bbox[1] - 5), 
                   font, font_scale, (255, 255, 255), thickness)
    
    return img_copy


def visualize_comparison(image_name, save_output=True, output_dir="visualizations"):
    """
    Create side-by-side visualization of XML and YOLO annotations.
    
    Args:
        image_name: Name of the image file (without extension)
        save_output: Whether to save the output image
        output_dir: Directory to save outputs
    """
    # Construct paths
    img_path = ORIGINAL_DATASET_DIR / "JPEGImages" / f"{image_name}.png"
    xml_path = ORIGINAL_DATASET_DIR / "Annotations" / f"{image_name}.xml"
    yolo_label_path = YOLO_DATASET_DIR / "labels" / "train" / f"{image_name}.txt"
    
    # Check if files exist
    if not img_path.exists():
        # Try .jpg extension
        img_path = ORIGINAL_DATASET_DIR / "JPEGImages" / f"{image_name}.jpg"
        if not img_path.exists():
            print(f"Error: Image not found: {image_name}")
            return
    
    if not xml_path.exists():
        print(f"Error: XML annotation not found: {xml_path}")
        return
    
    # Load image
    image = cv2.imread(str(img_path))
    if image is None:
        print(f"Error: Could not load image: {img_path}")
        return
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    
    # Parse annotations
    xml_width, xml_height, xml_objects = parse_xml_annotation(xml_path)
    yolo_objects = parse_yolo_annotation(yolo_label_path, width, height)
    
    print(f"\nProcessing: {image_name}")
    print(f"Image size: {width}x{height}")
    print(f"XML objects: {len(xml_objects)}")
    print(f"YOLO objects: {len(yolo_objects)}")
    
    # Draw bounding boxes
    img_xml = draw_boxes_opencv(image_rgb, xml_objects, "XML (PASCAL VOC)")
    img_yolo = draw_boxes_opencv(image_rgb, yolo_objects, "YOLO Format")
    
    # Create side-by-side visualization
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    # XML visualization
    axes[0].imshow(img_xml)
    axes[0].set_title(f'Original XML Annotation\n{len(xml_objects)} objects', fontsize=16, fontweight='bold')
    axes[0].axis('off')
    
    # Add class counts
    xml_class_counts = {}
    for obj in xml_objects:
        cls = obj['class']
        xml_class_counts[cls] = xml_class_counts.get(cls, 0) + 1
    xml_text = '\n'.join([f"{k}: {v}" for k, v in xml_class_counts.items()])
    axes[0].text(0.02, 0.98, xml_text, transform=axes[0].transAxes,
                fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # YOLO visualization
    axes[1].imshow(img_yolo)
    axes[1].set_title(f'YOLO Format Annotation\n{len(yolo_objects)} objects', fontsize=16, fontweight='bold')
    axes[1].axis('off')
    
    # Add class counts
    yolo_class_counts = {}
    for obj in yolo_objects:
        cls = obj['class']
        yolo_class_counts[cls] = yolo_class_counts.get(cls, 0) + 1
    yolo_text = '\n'.join([f"{k}: {v}" for k, v in yolo_class_counts.items()])
    axes[1].text(0.02, 0.98, yolo_text, transform=axes[1].transAxes,
                fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.suptitle(f'Annotation Format Comparison: {image_name}', fontsize=18, fontweight='bold')
    plt.tight_layout()
    
    # Save output
    if save_output:
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        output_file = output_path / f"{image_name}_comparison.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to: {output_file}")
    
    plt.show()
    
    return fig


def visualize_single_format(image_name, format_type="xml", save_output=True, output_dir="visualizations"):
    """
    Visualize a single format (XML or YOLO) for paper figures.
    
    Args:
        image_name: Name of the image file (without extension)
        format_type: "xml" or "yolo"
        save_output: Whether to save the output image
        output_dir: Directory to save outputs
    """
    # Construct paths
    img_path = ORIGINAL_DATASET_DIR / "JPEGImages" / f"{image_name}.png"
    if not img_path.exists():
        img_path = ORIGINAL_DATASET_DIR / "JPEGImages" / f"{image_name}.jpg"
    
    xml_path = ORIGINAL_DATASET_DIR / "Annotations" / f"{image_name}.xml"
    yolo_label_path = YOLO_DATASET_DIR / "labels" / "train" / f"{image_name}.txt"
    
    # Load image
    image = cv2.imread(str(img_path))
    if image is None:
        print(f"Error: Could not load image: {img_path}")
        return
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    
    # Parse and draw based on format
    if format_type.lower() == "xml":
        xml_width, xml_height, objects = parse_xml_annotation(xml_path)
        title = "XML (PASCAL VOC) Format"
        output_suffix = "xml"
    else:
        objects = parse_yolo_annotation(yolo_label_path, width, height)
        title = "YOLO Format"
        output_suffix = "yolo"
    
    img_with_boxes = draw_boxes_opencv(image_rgb, objects)
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    ax.imshow(img_with_boxes)
    ax.set_title(f'{title}\n{image_name} - {len(objects)} objects', fontsize=16, fontweight='bold')
    ax.axis('off')
    
    # Add class counts
    class_counts = {}
    for obj in objects:
        cls = obj['class']
        class_counts[cls] = class_counts.get(cls, 0) + 1
    text = '\n'.join([f"{k}: {v}" for k, v in class_counts.items()])
    ax.text(0.02, 0.98, text, transform=ax.transAxes,
           fontsize=12, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    
    # Save output
    if save_output:
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        output_file = output_path / f"{image_name}_{output_suffix}.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to: {output_file}")
    
    plt.show()
    
    return fig


def list_available_images(limit=10):
    """List available images in the dataset."""
    img_dir = ORIGINAL_DATASET_DIR / "JPEGImages"
    images = list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg"))
    
    print(f"\nFound {len(images)} images in dataset")
    print(f"\nFirst {limit} images:")
    for i, img in enumerate(images[:limit]):
        print(f"  {i+1}. {img.stem}")
    
    return [img.stem for img in images]


if __name__ == "__main__":
    # Example usage
    print("="*60)
    print("Annotation Visualization Tool")
    print("="*60)
    
    # List available images
    available_images = list_available_images(limit=15)
    
    # Example 1: Visualize comparison (side-by-side)
    print("\n" + "="*60)
    print("Example 1: Side-by-side comparison")
    print("="*60)
    visualize_comparison("crop001001", save_output=True)
    
    # Example 2: Visualize XML only
    print("\n" + "="*60)
    print("Example 2: XML format only")
    print("="*60)
    visualize_single_format("crop001001", format_type="xml", save_output=True)
    
    # Example 3: Visualize YOLO only
    print("\n" + "="*60)
    print("Example 3: YOLO format only")
    print("="*60)
    visualize_single_format("crop001001", format_type="yolo", save_output=True)
    
    # Interactive mode
    print("\n" + "="*60)
    print("Interactive Mode")
    print("="*60)
    print("\nYou can now use these functions to visualize any image:")
    print("  visualize_comparison('image_name')")
    print("  visualize_single_format('image_name', format_type='xml')")
    print("  visualize_single_format('image_name', format_type='yolo')")
    print("\nExamples:")
    print("  visualize_comparison('person_044')")
    print("  visualize_comparison('person_and_bike_002')")
