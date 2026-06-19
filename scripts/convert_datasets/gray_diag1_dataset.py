import cv2
import numpy as np
from pathlib import Path
import shutil

delta = 3  # try 1,2,3 later

src = Path("dataset_versions/dataset_yolo_gray")  # source YOLO grayscale dataset
dst = Path(f"dataset_versions/dataset_yolo_gray_diag1_delta{delta}")  # output YOLO grayscale diagonal edge dataset


def diag1_sub(gray, delta):
    # E(x,y) = |I(x,y) - I(x+delta, y+delta)|
    A = gray[0:gray.shape[0]-delta, 0:gray.shape[1]-delta]
    B = gray[delta:gray.shape[0],      delta:gray.shape[1]]
    diff = cv2.absdiff(A, B)

    edge = np.zeros_like(gray)
    edge[0:gray.shape[0]-delta, 0:gray.shape[1]-delta] = diff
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
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        edge = diag1_sub(img, delta)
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