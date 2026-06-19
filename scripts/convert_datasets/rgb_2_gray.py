import shutil
from pathlib import Path

import cv2

# ---- CONFIG ----
SRC_ROOT = Path("dataset_versions/dataset_yolo_rgb")  # source YOLO dataset (RGB)
OUT_ROOT = Path("dataset_versions/dataset_yolo_gray")  # output YOLO dataset (grayscale)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def convert_split(split_name: str):
    # split_name: "train" or "val"
    src_img_dir = SRC_ROOT / "images" / split_name
    src_lbl_dir = SRC_ROOT / "labels" / split_name

    out_img_dir = OUT_ROOT / "images" / split_name
    out_lbl_dir = OUT_ROOT / "labels" / split_name
    ensure_dir(out_img_dir)
    ensure_dir(out_lbl_dir)

    # Get all images
    image_files = list(src_img_dir.glob("*.png")) + list(src_img_dir.glob("*.jpg")) + list(src_img_dir.glob("*.jpeg"))
    
    if not image_files:
        print(f"No images found in {src_img_dir}")
        return

    for src_img_path in image_files:
        # Read RGB image
        img = cv2.imread(str(src_img_path))
        if img is None:
            print(f"Could not read: {src_img_path}")
            continue

        # Convert to grayscale but keep 3 channels (YOLO-friendly)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # Save grayscale image
        out_img_path = out_img_dir / src_img_path.name
        cv2.imwrite(str(out_img_path), gray3)

        # Copy corresponding label file
        src_lbl_path = src_lbl_dir / (src_img_path.stem + ".txt")
        if src_lbl_path.exists():
            out_lbl_path = out_lbl_dir / (src_img_path.stem + ".txt")
            shutil.copy2(src_lbl_path, out_lbl_path)

    print(f"Converted {len(image_files)} images in {split_name}")

def main():
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)

    print(f"Converting RGB YOLO dataset to grayscale...")
    print(f"Source: {SRC_ROOT.resolve()}")
    print(f"Output: {OUT_ROOT.resolve()}")

    convert_split("train")
    convert_split("val")

    # Copy data.yaml if exists, or create new one
    src_yaml = SRC_ROOT / "data.yaml"
    if src_yaml.exists():
        # Read and update path in data.yaml
        yaml_content = src_yaml.read_text(encoding="utf-8")
        yaml_content = yaml_content.replace(str(SRC_ROOT.resolve()), str(OUT_ROOT.resolve()))
        (OUT_ROOT / "data.yaml").write_text(yaml_content, encoding="utf-8")
    else:
        # Create new data.yaml
        data_yaml = f"""path: {OUT_ROOT.resolve()}
train: images/train
val: images/val

names:
  0: person
"""
        (OUT_ROOT / "data.yaml").write_text(data_yaml, encoding="utf-8")
    
    print("\nDone! Grayscale YOLO dataset at:", OUT_ROOT.resolve())
    print("Data YAML:", (OUT_ROOT / "data.yaml").resolve())

if __name__ == "__main__":
    main()
