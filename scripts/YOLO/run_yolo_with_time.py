import datetime
import glob
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm
from ultralytics import YOLO
import pandas as pd

# ==============================================================================
# --- KONFIGURACJA ---
# ==============================================================================
MODEL_PATH = "/home/karolak/MGR/Modified_SAHI/models/yolo26s_VisDrone_640/best.pt"
DATASET_DIR = "/home/karolak/MGR/Modified_SAHI/datasets/VisDrone/images/test"
OUTPUT_JSON_PATH = "/home/karolak/MGR/Modified_SAHI/runs/yolo/results_test/VisDrone_yolo26s_640/results.json"

# Ścieżka do docelowego pliku .ods z wynikami czasowymi
ODS_FILE_PATH = "/home/karolak/MGR/Modified_SAHI/time_benchmark_results_yolo.ods"

MODEL_TYPE = "HBB"  # "HBB" lub "OBB"
IMGSZ = 640        # Rozmiar wejściowy zdjęcia dla YOLO
CONF_THRESH = 0.001 # Wartość 0.001 rekomendowana do ewaluacji COCO mAP
SAVE_PRED = True

WARMUP_IMAGES = 5   # Liczba pierwszych obrazów pomijanych w pomiarach czasu

DEVICE = "cuda:1" if torch.cuda.is_available() else "cpu"

# --- FUNKCJA ZAPISUJĄCA DO ARKUSZA .ODS ---
def append_yolo_benchmark_to_ods(ods_path: str, row_dict: dict) -> None:
    """Zapisuje lub dopisuje wiersz z wynikami benchmarku czasowego YOLO do pliku .ods,
    automatycznie przydzielając kolejne ID numeryczne (1, 2, 3...).
    """
    ods_file = Path(ods_path)
    next_id = 1
    existing_df = None

    if ods_file.exists():
        try:
            existing_df = pd.read_excel(ods_file, engine="odf")
            if "ID" in existing_df.columns and not existing_df["ID"].empty:
                max_id = pd.to_numeric(existing_df["ID"], errors="coerce").max()
                if not pd.isna(max_id):
                    next_id = int(max_id) + 1
        except Exception as e:
            print(f"Ostrzeżenie: Nie udało się odczytać istniejącego ID z {ods_path} ({e}). Zaczynamy od ID = 1.")

    row_dict["ID"] = next_id

    ordered_cols = [
        "ID",
        "Data i Czas",
        "MODEL_PATH",
        "DATASET_DIR",
        "OUTPUT_JSON_PATH",
        "IMGSZ",
        "CONF_THRESH",
        "MODEL_TYPE",
        "SAVE_PRED",
        "Liczba Zdjęć",
        "Średni Czas Potoku (ms)",
        "Std Czas Potoku (ms)",
        "FPS",
        "Preprocess (ms)",
        "Inference (ms)",
        "Postprocess (ms)"
    ]

    new_df = pd.DataFrame([row_dict])
    cols_in_df = [c for c in ordered_cols if c in new_df.columns]
    new_df = new_df[cols_in_df]

    if existing_df is not None:
        updated_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        updated_df = new_df

    ods_file.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(ods_file, engine="odf") as writer:
        updated_df.to_excel(writer, index=False, sheet_name="YOLO Times Benchmark")

    print(f"\n[SUKCES] Pomyślnie zapisano wyniki benchmarku YOLO (ID: {next_id}) w arkuszu: {ods_path}")

# --- INICJALIZACJA MODELU I DANYCH ---
print(f"Ładowanie modelu YOLO ({MODEL_TYPE}) z: {MODEL_PATH}...")
model = YOLO(MODEL_PATH)

extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
image_paths = []
for ext in extensions:
    image_paths.extend(glob.glob(os.path.join(DATASET_DIR, ext)))

image_paths = sorted(image_paths)
total_images = len(image_paths)

if total_images == 0:
    raise FileNotFoundError(f"Nie znaleziono zdjęć w katalogu: {DATASET_DIR}")

print(f"Znaleziono {total_images} obrazów do przetworzenia.")

execution_times_pipeline = []
execution_times_preprocess = []
execution_times_inference = []
execution_times_postprocess = []

coco_predictions = []

# ==============================================================================
# --- GPU WARMUP ---
# ==============================================================================
print("GPU warmup...")

warmup_image = Image.open(image_paths[0])

for _ in range(WARMUP_IMAGES):
    _ = model.predict(
        source=warmup_image,
        imgsz=IMGSZ,
        conf=CONF_THRESH,
        device=DEVICE,
        verbose=False
    )

if torch.cuda.is_available():
    torch.cuda.synchronize()

print("GPU gotowe. Rozpoczynanie właściwego benchmarku YOLO dla wszystkich zdjęć...")

# ==============================================================================
# --- PĘTLA BENCHMARKUJĄCA ---
# ==============================================================================
for idx, img_path in enumerate(tqdm(image_paths, desc="Przetwarzanie YOLO")):

    # POCZĄTEK POMIARU CAŁKOWITEGO CZASU POTOKU

    # 1. Wczytanie obrazu wejściowego
    image = Image.open(img_path)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    # 2. Wywołanie detekcji na obiekcie obrazu
    results = model.predict(
        source=image,
        imgsz=IMGSZ,
        conf=CONF_THRESH,
        device=DEVICE,
        verbose=False
    )

    # KONIEC POMIARU CAŁKOWITEGO CZASU POTOKU
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    end_time = time.perf_counter()

    # Wyliczenie czasu całkowitego w milisekundach (ms)
    pipeline_time_ms = (end_time - start_time) * 1000.0
    execution_times_pipeline.append(pipeline_time_ms)

    # Odczyt czasów ze słownika result.speed dla YOLO
    result = results[0]
    if hasattr(result, "speed") and result.speed:
        execution_times_preprocess.append(result.speed.get("preprocess", 0.0))
        execution_times_inference.append(result.speed.get("inference", 0.0))
        execution_times_postprocess.append(result.speed.get("postprocess", 0.0))

# --- PODSUMOWANIE CZASÓW ---
mean_pipeline_ms = np.mean(execution_times_pipeline)
std_pipeline_ms = np.std(execution_times_pipeline)
median_pipeline_ms = np.median(execution_times_pipeline)
fps = 1000.0 / mean_pipeline_ms

mean_pre_ms = np.mean(execution_times_preprocess) if execution_times_preprocess else 0.0
mean_inf_ms = np.mean(execution_times_inference) if execution_times_inference else 0.0
mean_post_ms = np.mean(execution_times_postprocess) if execution_times_postprocess else 0.0

print("\n" + "=" * 65)
print(f" PODSUMOWANIE BENCHMARKU YOLO ({len(execution_times_pipeline)} zdjęć)")
print("=" * 65)
print(" CZAS POTOKU YOLO (I/O + Preprocess + Inference + NMS):")
print(f"  • Średni czas na obraz:         {mean_pipeline_ms:.2f} ms (± {std_pipeline_ms:.2f} ms)")
print(f"  • Mediana czasu:                {median_pipeline_ms:.2f} ms")
print(f"  • Średnia wydajność:            {fps:.2f} FPS")
print("-" * 65)
print(" SZCZEGÓŁOWE CZASY Z RESULT.SPEED:")
print(f"  • Preprocess (ms):             {mean_pre_ms:.2f} ms")
print(f"  • Inference (ms):              {mean_inf_ms:.2f} ms")
print(f"  • Postprocess (ms):            {mean_post_ms:.2f} ms")
print("=" * 65)

# --- ZAPIS WYNIKÓW DO ARKUSZA .ODS ---
now = datetime.datetime.now()

ods_row = {
    "ID": None,
    "Data i Czas": now.strftime("%Y-%m-%d %H:%M:%S"),
    "MODEL_PATH": MODEL_PATH,
    "DATASET_DIR": DATASET_DIR,
    "OUTPUT_JSON_PATH": OUTPUT_JSON_PATH,
    "IMGSZ": IMGSZ,
    "CONF_THRESH": CONF_THRESH,
    "MODEL_TYPE": MODEL_TYPE,
    "SAVE_PRED": SAVE_PRED,
    "Liczba Zdjęć": len(execution_times_pipeline),
    "Średni Czas Potoku (ms)": round(float(mean_pipeline_ms), 2),
    "Std Czas Potoku (ms)": round(float(std_pipeline_ms), 2),
    "FPS": round(float(fps), 2),
    "Preprocess (ms)": round(float(mean_pre_ms), 2),
    "Inference (ms)": round(float(mean_inf_ms), 2),
    "Postprocess (ms)": round(float(mean_post_ms), 2),
}

append_yolo_benchmark_to_ods(ODS_FILE_PATH, ods_row)