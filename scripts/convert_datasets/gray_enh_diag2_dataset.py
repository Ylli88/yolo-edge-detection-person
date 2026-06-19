import cv2
import numpy as np
from pathlib import Path
import shutil

delta = 3  # try also 2 or 3 later

src = Path("dataset_versions/dataset_yolo_gray")
dst = Path(f"dataset_versions/dataset_yolo_gray_enh_diag2_delta{delta}")


def diag1_edge(gray, delta):
    A = gray[0:gray.shape[0]-delta, 0:gray.shape[1]-delta]
    B = gray[delta:gray.shape[0],    delta:gray.shape[1]]
    diff = cv2.absdiff(A, B)

    edge = np.zeros_like(gray)
    edge[0:gray.shape[0]-delta, 0:gray.shape[1]-delta] = diff
    return edge

def diag2_edge(gray, delta=1):
    A = gray[0:gray.shape[0]-delta, delta:gray.shape[1]]
    B = gray[delta:gray.shape[0],   0:gray.shape[1]-delta]
    diff = cv2.absdiff(A, B)

    edge = np.zeros_like(gray)
    edge[0:gray.shape[0]-delta, delta:gray.shape[1]] = diff
    return edge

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

        e1 = diag1_edge(img, delta)
        e2 = diag2_edge(img, delta)

        edge = np.clip(
            e1.astype(np.int16) + e2.astype(np.int16),
            0, 255
        ).astype(np.uint8)

        enhanced = np.clip(
            img.astype(np.int16) + edge.astype(np.int16),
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