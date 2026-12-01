from pathlib import Path
from ultralytics import YOLO

# 1. Ścieżki do modelu i danych
# MODEL_PATH = "/home/karolak/MGR/Modified_SAHI/runs/detect/yolo26s_VisDrone_1408px/weights/best.pt"
# SOURCE_DIR = "/home/karolak/MGR/Modified_SAHI/datasets/VisDrone/VisDrone.yaml"
# OUTPUT_PROJECT = "/home/karolak/MGR/Modified_SAHI/runs/predictions"
# DATA_YAML = "/home/karolak/MGR/Modified_SAHI/datasets/VisDrone/VisDrone.yaml"
# EXPERIMENT_NAME = "yolo26s_VisDrone_1408px_predictions_val_conf_0_001"

# SODA_A
MODEL_PATH = "/home/karolak/MGR/Modified_SAHI/models/yolo26s_obb_SODA_A_640/best.pt"
SOURCE_DIR = "/home/karolak/MGR/Modified_SAHI/datasets/SODA-A/images/val"
OUTPUT_PROJECT = "/home/karolak/MGR/Modified_SAHI/runs/predictions"
DATA_YAML = "/home/karolak/MGR/Modified_SAHI/datasets/SODA-A/soda_a.yaml"
EXPERIMENT_NAME = "yolo26s_obb_SODA_A_640px_predictions_val_conf_0_001"

# 2. Załadowanie wytrenowanego modelu
model = YOLO(MODEL_PATH)

# 3. Uruchomienie predykcji

metrics = model.val(
    data=DATA_YAML,
    split="val",          
    imgsz=640,
    conf=0.001,
    batch=8,
    device=1,
    max_det=5000,
    save_json=True,       
    project=OUTPUT_PROJECT,
    name=EXPERIMENT_NAME
)