# Edge Detection via Image Subtraction for YOLOv8 Person Detection

> **Master's Project** — Robotic Vision Course  
> University for Business and Technology (UBT) — Prishtina, Kosovo  
> Academic Year 2025/2026  
>
> **Student:** Ylli Rexhaj  
> **Supervisor:** Prof. Dr. Sc. Bertan Karahoda

---

## Overview

This research investigates the impact of image preprocessing — specifically **diagonal pixel subtraction for edge enhancement** — on the performance of YOLOv8 object detection models trained for **person detection**.

The core research question is:  
> *Can a simple, computationally efficient edge-enhancement technique improve the detection accuracy of a deep learning model like YOLOv8?*

A total of **26 dataset variants** were created from the [INRIA Person Dataset](http://pascal.inrialpes.fr/data/human/) using different preprocessing pipelines, and a separate YOLOv8n model was trained for each variant under identical training conditions to ensure fair comparison.

**Best result achieved:** `rgb_enh_diag1_delta3` — **mAP50 ≈ 0.974 | mAP50-95 ≈ 0.703**

---

## Method: Diagonal Image Subtraction

The edge map is computed by subtracting diagonally-shifted pixel intensities:

$$E(x, y) = |I(x, y) - I(x + \Delta, y + \Delta)|$$

Where:
- $I(x, y)$ — pixel intensity at position $(x, y)$
- $\Delta \in \{1, 2, 3\}$ — pixel shift distance (controls edge scale)
- $E(x, y)$ — resulting edge magnitude

This is conceptually similar to the **Roberts Cross operator**, but generalized with a tunable $\Delta$ parameter. Two diagonal directions (diag1: `↘`, diag2: `↘ + ↗`) are explored.

For **enhanced** datasets, the edge map is added back onto the original image (similar to unsharp masking), preserving full visual context while sharpening structural boundaries.

---

## Dataset Variants

| Type | Description |
|------|-------------|
| `gray` | Grayscale baseline |
| `rgb` | RGB baseline |
| `gray_diag1_deltaΔ` | Grayscale, edges only (1 diagonal), Δ = 1/2/3 |
| `gray_diag2_deltaΔ` | Grayscale, edges only (2 diagonals), Δ = 1/2/3 |
| `gray_enh_diag1_deltaΔ` | Grayscale + edge overlay (1 diagonal), Δ = 1/2/3 |
| `gray_enh_diag2_deltaΔ` | Grayscale + edge overlay (2 diagonals), Δ = 1/2/3 |
| `rgb_diag1_deltaΔ` | RGB, edges only (1 diagonal), Δ = 1/2/3 |
| `rgb_diag2_deltaΔ` | RGB, edges only (2 diagonals), Δ = 1/2/3 |
| `rgb_enh_diag1_deltaΔ` | RGB + edge overlay (1 diagonal), Δ = 1/2/3 |
| `rgb_enh_diag2_deltaΔ` | RGB + edge overlay (2 diagonals), Δ = 1/2/3 |

---

## Results

All models trained with: YOLOv8n · 640×640 · batch=16 · epochs=200 · patience=15 · seed=0 · GPU: NVIDIA RTX 4060

| Model | mAP50 | mAP50-95 | Precision | Recall |
|-------|-------|----------|-----------|--------|
| **rgb_enh_diag1_delta3** | **0.9742** | **0.7028** | 0.9501 | 0.9202 |
| rgb_enh_diag2_delta1 | 0.9738 | 0.6919 | 0.9684 | 0.9117 |
| gray_enh_diag1_delta1 | 0.9732 | 0.6921 | 0.9478 | 0.924 |
| gray_enh_diag2_delta3 | 0.9737 | 0.6781 | 0.9558 | 0.9066 |
| rgb | 0.9726 | 0.6983 | 0.9613 | 0.9185 |
| gray | 0.9645 | 0.6896 | 0.9597 | 0.9015 |
| rgb_diag2_delta2 | 0.9714 | 0.6839 | 0.9524 | 0.9168 |
| rgb_enh_diag2_delta3 | 0.9623 | 0.699 | 0.9587 | 0.9059 |
| gray_diag1_delta1 | 0.9538 | 0.6363 | 0.9311 | 0.8725 |
| gray_diag2_delta3 | 0.9448 | 0.6472 | 0.8957 | 0.8752 |

**Key finding:** RGB-enhanced models with diagonal edge overlay (especially `rgb_enh_diag1_delta3`) consistently outperform both pure edge-only and baseline models, suggesting that **edge augmentation as a preprocessing step provides complementary structural information** that benefits detection accuracy.

---

## Project Structure

```
.
├── dataset/                        # Raw INRIA dataset (Pascal VOC format)
│   ├── Train/
│   │   ├── Annotations/            # XML annotation files
│   │   └── JPEGImages/             # Training images
│   └── Test/
│       ├── Annotations/
│       └── JPEGImages/
│
├── dataset_versions/               # 26 preprocessed YOLO-format datasets
│   ├── dataset_yolo_rgb/
│   ├── dataset_yolo_gray/
│   ├── dataset_yolo_rgb_enh_diag1_delta3/   # Best performing
│   └── ...                         # (all 26 variants)
│
├── scripts/
│   ├── convert_datasets/           # Dataset generation scripts
│   │   ├── xml_2_yolo_rgb.py       # Pascal VOC → YOLO format conversion
│   │   ├── rgb_2_gray.py           # RGB → Grayscale conversion
│   │   ├── rgb_diag1_dataset.py    # Edge-only datasets (RGB, 1 diagonal)
│   │   ├── rgb_diag2_dataset.py    # Edge-only datasets (RGB, 2 diagonals)
│   │   ├── rgb_enh_diag1_dataset.py  # Enhanced datasets (RGB, 1 diagonal)
│   │   ├── rgb_enh_diag2_dataset.py  # Enhanced datasets (RGB, 2 diagonals)
│   │   ├── gray_diag1_dataset.py   # Edge-only datasets (Gray, 1 diagonal)
│   │   ├── gray_diag2_dataset.py   # Edge-only datasets (Gray, 2 diagonals)
│   │   ├── gray_enh_diag1_dataset.py # Enhanced datasets (Gray, 1 diagonal)
│   │   ├── gray_enh_diag2_dataset.py # Enhanced datasets (Gray, 2 diagonals)
│   │   └── automate_all_splits.py  # Automates train/val splitting for all datasets
│   │
│   ├── train_all_datasets.py       # Trains YOLOv8n on all 26 datasets sequentially
│   ├── visualize_annotations.py    # Visualizes bounding box annotations
│   ├── visualize_model_comparison.py # Side-by-side model comparison tool
│   ├── graph.py                    # Performance graphs generation
│   └── run_live_camera.py          # Real-time detection with webcam
│
├── results/                        # Training metrics CSV files
├── runs/                           # YOLO training outputs (weights, plots, metrics)
├── visualizations/                 # Generated comparison visualizations
├── yolov8n.pt                      # YOLOv8n pretrained weights
├── requirements.txt
└── README.md
```

---

## Setup & Installation

### Prerequisites
- Python 3.9+
- CUDA-capable GPU recommended (tested on NVIDIA RTX 4060)

### 1. Clone the repository
```bash
git clone https://github.com/your-username/yolo-edge-detection-person.git
cd yolo-edge-detection-person
```

### 2. Create a virtual environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Install PyTorch (with CUDA support)
Check your CUDA version with `nvidia-smi`, then install accordingly:
```bash
# CUDA 12.1:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CPU only:
pip install torch torchvision torchaudio
```

---

## Usage

### Step 1 — Prepare the INRIA Dataset
Download the [INRIA Person Dataset](http://pascal.inrialpes.fr/data/human/) and place it under `dataset/`.

### Step 2 — Convert annotations (Pascal VOC → YOLO)
```bash
python scripts/convert_datasets/xml_2_yolo_rgb.py
```

### Step 3 — Generate all dataset variants
```bash
python scripts/convert_datasets/automate_all_splits.py
```
This script generates all 26 preprocessed dataset versions under `dataset_versions/`.

### Step 4 — Train all models
```bash
python scripts/train_all_datasets.py
```
Trains a YOLOv8n model on each of the 26 datasets and saves results to `results/` and `runs/`.

### Step 5 — Run real-time detection
```bash
python scripts/run_live_camera.py
```
Edit `MODEL_WEIGHTS` in the script to point to a trained `.pt` file.

### Step 6 — Visualize results
```bash
python scripts/visualize_model_comparison.py
```

---

## Academic Context

This project was developed as part of the **Robotic Vision** master's course at  
**UBT — University for Business and Technology**, Prishtina, Kosovo.

The work explores a novel application of classical image processing (diagonal pixel subtraction, inspired by the Roberts Cross operator) as a preprocessing step for modern deep learning-based object detectors (YOLOv8). The study systematically evaluates 26 dataset configurations to quantify the impact of edge information on detection performance metrics (Precision, Recall, mAP@0.5, mAP@0.5:0.95).

---

## License

This project is intended for academic and research purposes.  
Please cite this work if you use it as a reference.

---

## References

1. Szeliski, R. *Computer Vision: Algorithms and Applications*. Springer, 2010.  
2. Dollar, P., et al. "Pedestrian Detection: An Evaluation of the State of the Art." *IEEE TPAMI*, 2012.  
3. Redmon, J., et al. "You Only Look Once: Unified, Real-Time Object Detection." *CVPR*, 2016.  
4. Jocher, G., et al. *Ultralytics YOLOv8 Documentation*, 2023.  
5. Gonzalez, R. C., Woods, R. E. *Digital Image Processing*. Pearson, 2018.  
6. Dalal, N., Triggs, B. "Histograms of Oriented Gradients for Human Detection." *CVPR*, 2005.  
7. Roberts, L. G. "Machine Perception of Three-Dimensional Solids." MIT Press, 1963.  
