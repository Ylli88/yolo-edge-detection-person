from ultralytics import YOLO
import csv
from datetime import datetime, timedelta
from pathlib import Path
import time

# -----------------------------
# CONFIG: datasets (data.yaml)
# -----------------------------
DATASETS = {
    # Grayscale datasets - baseline
    "gray": "dataset_versions/dataset_yolo_gray/data.yaml",
    
    # Grayscale diag1 - all deltas
    "gray_diag1_delta1": "dataset_versions/dataset_yolo_gray_diag1_delta1/data.yaml",
    "gray_diag1_delta2": "dataset_versions/dataset_yolo_gray_diag1_delta2/data.yaml",
    "gray_diag1_delta3": "dataset_versions/dataset_yolo_gray_diag1_delta3/data.yaml",
    
    # Grayscale diag2 - all deltas
    "gray_diag2_delta1": "dataset_versions/dataset_yolo_gray_diag2_delta1/data.yaml",
    "gray_diag2_delta2": "dataset_versions/dataset_yolo_gray_diag2_delta2/data.yaml",
    "gray_diag2_delta3": "dataset_versions/dataset_yolo_gray_diag2_delta3/data.yaml",
    
    # Grayscale enhanced diag1 - all deltas
    "gray_enh_diag1_delta1": "dataset_versions/dataset_yolo_gray_enh_diag1_delta1/data.yaml",
    "gray_enh_diag1_delta2": "dataset_versions/dataset_yolo_gray_enh_diag1_delta2/data.yaml",
    "gray_enh_diag1_delta3": "dataset_versions/dataset_yolo_gray_enh_diag1_delta3/data.yaml",
    
    # Grayscale enhanced diag2 - all deltas
    "gray_enh_diag2_delta1": "dataset_versions/dataset_yolo_gray_enh_diag2_delta1/data.yaml",
    "gray_enh_diag2_delta2": "dataset_versions/dataset_yolo_gray_enh_diag2_delta2/data.yaml",
    "gray_enh_diag2_delta3": "dataset_versions/dataset_yolo_gray_enh_diag2_delta3/data.yaml",
    
    # RGB datasets - baseline
    "rgb": "dataset_versions/dataset_yolo_rgb/data.yaml",
    
    # RGB diag1 - all deltas
    "rgb_diag1_delta1": "dataset_versions/dataset_yolo_rgb_diag1_delta1/data.yaml",
    "rgb_diag1_delta2": "dataset_versions/dataset_yolo_rgb_diag1_delta2/data.yaml",
    "rgb_diag1_delta3": "dataset_versions/dataset_yolo_rgb_diag1_delta3/data.yaml",
    
    # RGB diag2 - all deltas
    "rgb_diag2_delta1": "dataset_versions/dataset_yolo_rgb_diag2_delta1/data.yaml",
    "rgb_diag2_delta2": "dataset_versions/dataset_yolo_rgb_diag2_delta2/data.yaml",
    "rgb_diag2_delta3": "dataset_versions/dataset_yolo_rgb_diag2_delta3/data.yaml",
    
    # RGB enhanced diag1 - all deltas
    "rgb_enh_diag1_delta1": "dataset_versions/dataset_yolo_rgb_enh_diag1_delta1/data.yaml",
    "rgb_enh_diag1_delta2": "dataset_versions/dataset_yolo_rgb_enh_diag1_delta2/data.yaml",
    "rgb_enh_diag1_delta3": "dataset_versions/dataset_yolo_rgb_enh_diag1_delta3/data.yaml",
    
    # RGB enhanced diag2 - all deltas
    "rgb_enh_diag2_delta1": "dataset_versions/dataset_yolo_rgb_enh_diag2_delta1/data.yaml",
    "rgb_enh_diag2_delta2": "dataset_versions/dataset_yolo_rgb_enh_diag2_delta2/data.yaml",
    "rgb_enh_diag2_delta3": "dataset_versions/dataset_yolo_rgb_enh_diag2_delta3/data.yaml",
}

# Each model will be evaluated on its own validation set

# -----------------------------
# TRAINING SETTINGS
# -----------------------------
MODEL_CKPT = "yolov8n.pt"
PROJECT = "yolo_training"
EPOCHS = 200
IMGSZ = 640
BATCH = 16
DEVICE = "0" # "0" for GPU0, or "cpu"
WORKERS=0  
SEED = 0
PATIENCE = 15  # Early stopping patience (set to None to disable)

# -----------------------------
# Helpers
# -----------------------------
def train_model(run_name: str, data_yaml: str) -> str:
    """Train and return path to best.pt"""
    model = YOLO(MODEL_CKPT)
    model.train(
        data=data_yaml,
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        seed=SEED,
        project=PROJECT,
        name=run_name,
        workers=WORKERS,
    )
    # Get actual save directory (handles auto-incremented names like diag1 -> diag15)
    save_dir = model.trainer.save_dir
    return f"{save_dir}/weights/best.pt"

def eval_model(weights_path: str, data_yaml: str) -> dict:
    """Evaluate and return metrics dict"""
    model = YOLO(weights_path)
    metrics = model.val(data=data_yaml, split='val', device=DEVICE)
    return {
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "Precision": float(metrics.box.mp),
        "Recall": float(metrics.box.mr),
    }

def main():
    results = {}
    training_times = {}
    
    total_datasets = len(DATASETS)
    completed = 0
    total_time_so_far = 0
    
    start_time_overall = time.time()
    
    print(f"\n{'='*60}")
    print(f"Starting training on {total_datasets} datasets")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    # Train + Eval each experiment
    for name, data_yaml in DATASETS.items():
        completed += 1
        
        print(f"\n{'='*60}")
        print(f"EXPERIMENT [{completed}/{total_datasets}]: {name}")
        print(f"Train data: {data_yaml}")
        print(f"{'='*60}\n")
        
        # Train
        train_start = time.time()
        best_weights = train_model(name, data_yaml)
        train_end = time.time()
        train_duration = train_end - train_start
        
        print(f"\nBest weights: {best_weights}")
        print(f"Training time: {timedelta(seconds=int(train_duration))}")
        
        # Evaluate
        print(f"\nEvaluating on validation set: {data_yaml}")
        eval_start = time.time()
        results[name] = eval_model(best_weights, data_yaml)
        eval_end = time.time()
        eval_duration = eval_end - eval_start
        
        total_duration = train_duration + eval_duration
        training_times[name] = {
            "train_time": train_duration,
            "eval_time": eval_duration,
            "total_time": total_duration
        }
        
        print(f"Evaluation time: {timedelta(seconds=int(eval_duration))}")
        print(f"Total time for {name}: {timedelta(seconds=int(total_duration))}")
        
        # Calculate and display time estimates
        total_time_so_far += total_duration
        avg_time_per_dataset = total_time_so_far / completed
        remaining_datasets = total_datasets - completed
        estimated_remaining = avg_time_per_dataset * remaining_datasets
        estimated_completion = datetime.now() + timedelta(seconds=estimated_remaining)
        
        print(f"\n--- Progress Summary ---")
        print(f"Completed: {completed}/{total_datasets} datasets")
        print(f"Average time per dataset: {timedelta(seconds=int(avg_time_per_dataset))}")
        print(f"Elapsed time: {timedelta(seconds=int(total_time_so_far))}")
        if remaining_datasets > 0:
            print(f"Estimated remaining time: {timedelta(seconds=int(estimated_remaining))}")
            print(f"Estimated completion: {estimated_completion.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}\n")

    end_time_overall = time.time()
    total_time_overall = end_time_overall - start_time_overall

    # Print comparison table
    print("\n\n" + "="*80)
    print("FINAL COMPARISON (evaluated on validation set)")
    print("="*80)
    header = f"{'Model':<25} {'mAP50':>10} {'mAP50-95':>12} {'Prec':>10} {'Recall':>10} {'Time':>12}"
    print(header)
    print("-" * 80)
    for name in DATASETS.keys():
        r = results[name]
        t = training_times[name]
        time_str = str(timedelta(seconds=int(t['total_time'])))
        print(f"{name:<25} {r['mAP50']:10.4f} {r['mAP50-95']:12.4f} {r['Precision']:10.4f} {r['Recall']:10.4f} {time_str:>12}")
    
    print("="*80)
    print(f"Total training time: {timedelta(seconds=int(total_time_overall))}")
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

    # Save results to CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"results/training_comparison_{timestamp}.csv"
    
    # Create results directory if it doesn't exist
    Path("results").mkdir(exist_ok=True)
    
    with open(csv_filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # Write header
        writer.writerow(['Model', 'mAP50', 'mAP50-95', 'Precision', 'Recall', 
                        'Train Time (s)', 'Eval Time (s)', 'Total Time (s)', 'Data YAML Path'])
        
        # Write data rows
        for name in DATASETS.keys():
            r = results[name]
            t = training_times[name]
            writer.writerow([
                name,
                f"{r['mAP50']:.4f}",
                f"{r['mAP50-95']:.4f}",
                f"{r['Precision']:.4f}",
                f"{r['Recall']:.4f}",
                f"{t['train_time']:.2f}",
                f"{t['eval_time']:.2f}",
                f"{t['total_time']:.2f}",
                DATASETS[name]
            ])
        
        # Add summary row
        writer.writerow([])
        writer.writerow(['TOTAL', '', '', '', '', 
                        f"{sum(t['train_time'] for t in training_times.values()):.2f}",
                        f"{sum(t['eval_time'] for t in training_times.values()):.2f}",
                        f"{total_time_overall:.2f}",
                        ''])
    
    print(f"\n\nResults saved to: {csv_filename}")

if __name__ == "__main__":
    main()