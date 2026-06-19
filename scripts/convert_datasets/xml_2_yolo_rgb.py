import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

# ---- CONFIG ----
SRC_ROOT = Path("dataset")  # your current folder
OUT_ROOT = Path("dataset_versions/dataset_yolo_rgb")  # output folder

CLASS_MAP = {"person": 0}  # only one class

def voc_xml_to_yolo_txt(xml_path: Path, img_w: int, img_h: int):
    """
    Returns list of YOLO label lines: 'cls xc yc w h' normalized (0..1)
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    labels = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name not in CLASS_MAP:
            continue

        b = obj.find("bndbox")
        xmin = float(b.findtext("xmin"))
        ymin = float(b.findtext("ymin"))
        xmax = float(b.findtext("xmax"))
        ymax = float(b.findtext("ymax"))

        # Clamp (safety)
        xmin = max(0.0, min(xmin, img_w - 1))
        xmax = max(0.0, min(xmax, img_w - 1))
        ymin = max(0.0, min(ymin, img_h - 1))
        ymax = max(0.0, min(ymax, img_h - 1))

        bw = xmax - xmin
        bh = ymax - ymin
        xc = xmin + bw / 2.0
        yc = ymin + bh / 2.0

        # Normalize
        xc /= img_w
        yc /= img_h
        bw /= img_w
        bh /= img_h

        cls = CLASS_MAP[name]
        labels.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    return labels

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def convert_split(split_name: str):
    # split_name: "Train" or "Test"
    img_dir = SRC_ROOT / split_name / "JPEGImages"
    ann_dir = SRC_ROOT / split_name / "Annotations"

    out_img_dir = OUT_ROOT / "images" / ("train" if split_name == "Train" else "val")
    out_lbl_dir = OUT_ROOT / "labels" / ("train" if split_name == "Train" else "val")
    ensure_dir(out_img_dir)
    ensure_dir(out_lbl_dir)

    # iterate over xml files
    xml_files = sorted(ann_dir.glob("*.xml"))
    if not xml_files:
        raise RuntimeError(f"No XML files found in {ann_dir}")

    for xml_path in xml_files:
        # image filename from xml
        tree = ET.parse(xml_path)
        root = tree.getroot()
        fname = root.findtext("filename")
        if fname is None:
            continue

        src_img_path = img_dir / fname
        if not src_img_path.exists():
            # sometimes extensions differ; try common ones
            stem = Path(fname).stem
            for ext in [".png", ".jpg", ".jpeg"]:
                cand = img_dir / (stem + ext)
                if cand.exists():
                    src_img_path = cand
                    break

        if not src_img_path.exists():
            print("Missing image for:", xml_path.name)
            continue

        img = cv2.imread(str(src_img_path))
        if img is None:
            print("Could not read:", src_img_path)
            continue

        h, w = img.shape[:2]

        # --- Keep RGB color image ---
        # save image
        out_img_path = out_img_dir / src_img_path.name
        cv2.imwrite(str(out_img_path), img)

        # labels
        yolo_lines = voc_xml_to_yolo_txt(xml_path, img_w=w, img_h=h)
        out_lbl_path = out_lbl_dir / (Path(src_img_path.name).stem + ".txt")
        out_lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

def main():
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)

    convert_split("Train")
    convert_split("Test")

    # Write data.yaml
    data_yaml = f"""path: {OUT_ROOT.resolve()}
train: images/train
val: images/val

names:
  0: person
"""
    (OUT_ROOT / "data.yaml").write_text(data_yaml, encoding="utf-8")
    print("Done. YOLO RGB dataset at:", OUT_ROOT.resolve())
    print("Data YAML:", (OUT_ROOT / "data.yaml").resolve())

if __name__ == "__main__":
    main()
