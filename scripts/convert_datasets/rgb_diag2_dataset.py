import cv2
import numpy as np
from pathlib import Path
import shutil

delta = 3  # try 1,2,3 later
src = Path("dataset_versions/dataset_yolo_rgb")  # source YOLO RGB dataset

dst = Path(f"dataset_versions/dataset_yolo_rgb_diag2_delta{delta}")  # output YOLO RGB diagonal edge dataset



def diag1_sub_rgb(img_rgb, delta):
    """
    "\\" diagonal: compare (x,y) with (x+delta, y+delta)
    """
    h, w = img_rgb.shape[:2]
    edge = np.zeros_like(img_rgb)
    
    for c in range(3):
        channel = img_rgb[:, :, c]
        A = channel[0:h-delta, 0:w-delta]
        B = channel[delta:h, delta:w]
        diff = cv2.absdiff(A, B)
        edge[0:h-delta, 0:w-delta, c] = diff
    
    return edge

def diag2_sub_rgb(img_rgb, delta=1):
    """
    "/" diagonal: compare (x,y) with (x+delta, y-delta)
    """
    h, w = img_rgb.shape[:2]
    edge = np.zeros_like(img_rgb)
    
    for c in range(3):
        channel = img_rgb[:, :, c]
        A = channel[0:h-delta, delta:w]      # top-right region
        B = channel[delta:h, 0:w-delta]      # bottom-left region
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

        e1 = diag1_sub_rgb(img, delta)
        e2 = diag2_sub_rgb(img, delta)

        # combine (sum, clipped) for each channel
        edge = np.clip(e1.astype(np.int16) + e2.astype(np.int16), 0, 255).astype(np.uint8)

        cv2.imwrite(str(out_dir / img_path.name), edge)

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
