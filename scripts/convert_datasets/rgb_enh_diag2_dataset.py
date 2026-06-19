import cv2
import numpy as np
from pathlib import Path
import shutil

delta = 3  # try also 2 or 3 later

src = Path("dataset_versions/dataset_yolo_rgb")  # source YOLO RGB dataset
dst = Path(f"dataset_versions/dataset_yolo_rgb_enh_diag2_delta{delta}")  # output YOLO RGB enhanced diagonal edge dataset

def diag1_edge_rgb(img_rgb, delta):
    """"\\" diagonal edge detection on RGB"""
    h, w = img_rgb.shape[:2]
    edge = np.zeros_like(img_rgb)
    
    for c in range(3):
        channel = img_rgb[:, :, c]
        A = channel[0:h-delta, 0:w-delta]
        B = channel[delta:h, delta:w]
        diff = cv2.absdiff(A, B)
        edge[0:h-delta, 0:w-delta, c] = diff
    
    return edge

def diag2_edge_rgb(img_rgb, delta):
    """\"/" diagonal edge detection on RGB"""
    h, w = img_rgb.shape[:2]
    edge = np.zeros_like(img_rgb)
    
    for c in range(3):
        channel = img_rgb[:, :, c]
        A = channel[0:h-delta, delta:w]
        B = channel[delta:h, 0:w-delta]
        diff = cv2.absdiff(A, B)
        edge[0:h-delta, delta:w, c] = diff
    
    return edge

# reset output
if dst.exists():
    shutil.rmtree(dst)

# copy labels
shutil.copytree(src / "labels", dst / "labels")

# process images
for split in ["train", "val"]:
    in_dir = src / "images" / split
    out_dir = dst / "images" / split
    out_dir.mkdir(parents=True, exist_ok=True)

    for img_path in in_dir.glob("*.*"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        e1 = diag1_edge_rgb(img, delta)
        e2 = diag2_edge_rgb(img, delta)

        # Combine both diagonals
        edge_combined = np.clip(
            e1.astype(np.int16) + e2.astype(np.int16),
            0, 255
        ).astype(np.uint8)

        # ENHANCED IMAGE: original RGB + combined edges
        enhanced = np.clip(
            img.astype(np.int16) + edge_combined.astype(np.int16),
            0, 255
        ).astype(np.uint8)

        cv2.imwrite(str(out_dir / img_path.name), enhanced)

# write data.yaml
(dst / "data.yaml").write_text(
f"""path: {dst.resolve()}
train: images/train
val: images/val

names:
  0: person
""",
encoding="utf-8"
)

print("Done:", dst)
