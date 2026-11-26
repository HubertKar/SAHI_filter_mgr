import datetime
import glob
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm
import pandas as pd


# Wybranie lokalnej wersji SAHI
project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import sahi
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

import common_uttils

print(f"[INFO] Załadowano moduł SAHI ze ścieżki: {sahi.__file__}")

# --- KONFIGURACJA ---
DATASET = "VisDrone"

VISDRONE_MODEL = "models/yolo26s_VisDrone_sliced_640/best.pt"
SODA_A_MODEL = "models/yolo26s_obb_SODA_A_sliced_640/best.pt"

VISDRONE_DATASET_VAL = "datasets/VisDrone/images/val"
SODA_A_DATASET_VAL = "datasets/SODA-A/images/val"


if DATASET == "SODA-A":
    MODEL_PATH = SODA_A_MODEL
else:
    MODEL_PATH = VISDRONE_MODEL

# DATASET_DIR = f"datasets/{DATASET}/images/val"
# OUTPUT_DIR_JSON = f"runs/sahi/filtr_tests/{DATASET}"
DATASET_DIR = f"datasets/{DATASET}/images/test"
OUTPUT_DIR_JSON = f"runs/sahi/final_test/{DATASET}"

# Ścieżka do pliku .ods
ODS_FILE_PATH = "sahi_evaluation_results_final.ods"

if DATASET == "SODA-A":
    MODEL_TYPE = "OBB"
else:
    MODEL_TYPE = "HBB"

CONF_THRESH = 0.001
SLICE_HEIGHT = 640
SLICE_WIDTH = 640
OVERLAP_HEIGHT_RATIO = 0.2
OVERLAP_WIDTH_RATIO = 0.2
SAVE_PRED = True

WARMUP_IMAGES = 5  # Liczba  obraz dla rozgrzewki

device = "cuda:1" if torch.cuda.is_available() else "cpu"


# --- FUNKCJA ZAPISUJĄCA DO ARKUSZA .ODS ---
def append_benchmark_to_ods(ods_path: str, row_dict: dict) -> None:
    """Zapisuje lub dopisuje wiersz z wynikami benchmarku oraz parametrami do pliku .ods,
    automatycznie wyznaczając kolejne numeryczne ID (1, 2, 3...) i zachowując wszystkie zakładki.
    """
    ods_file = Path(ods_path)
    next_id = 1
    existing_df = None

    existing_sheets = {}
    try:
        excel_file = pd.ExcelFile(ods_path, engine="odf")
        for sheet in excel_file.sheet_names:
            existing_sheets[sheet] = pd.read_excel(excel_file, sheet_name=sheet)
    except Exception as e:
        print(f"Błąd odczytu pliku .ods: {e}")
        return

    if DATASET not in existing_sheets:
        print(f"BŁĄD: Zakładka '{DATASET}' nie istnieje w pliku.")
        return

    existing_df = existing_sheets[DATASET]

    if ods_file.exists():
        try:
            if "ID" in existing_df.columns and not existing_df["ID"].empty:
                max_id = pd.to_numeric(existing_df["ID"], errors="coerce").max()
                if not pd.isna(max_id):
                    next_id = int(max_id) + 1
        except Exception as e:
            print(f"Ostrzeżenie: Nie udało się odczytać istniejącego ID z {ods_path} ({e}). Zaczynamy od ID = 1.")

    row_dict["ID"] = next_id

    # Definicja kolejności kolumn
    ordered_cols = [
        "ID",
        "Data i Czas",
        "MODEL_PATH",
        "DATASET_DIR",
        "OUTPUT_JSON_PATH",
        "SAVE_PRED",
        "CONF_THRESH",
        "filtr_type",
        "canny_th1",
        "canny_th2",
        "apertureSize",
        "ksize",
        "sobel_threshold",
        "laplacian_threshold",
        "entropy_threshold",
        "edges_threshold",
        "variance_threshold",
        "Liczba Zdjęć",
        "Średni Czas Potoku (ms)",
        "Std Czas Potoku (ms)",
        "FPS",
        "Średni Czas Slice (ms)",
        "Średni Czas Prediction (ms)",
        "Średni Czas Postprocess (ms)",
        "Średnia Liczba Kafelków/Obraz",
        "Średnia Liczba Przetworzonych/Obraz",
        "Procent Odrzuconych Kafelków (%)"
    ]

    new_df = pd.DataFrame([row_dict])
    
    # Zachowanie spójnej kolejności istniejących kolumn oraz dodanie ewentualnych brakujących
    cols_to_use = [c for c in ordered_cols if c in new_df.columns]
    extra_cols = [c for c in new_df.columns if c not in ordered_cols]
    new_df = new_df[cols_to_use + extra_cols]

    if existing_df is not None:
        updated_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        updated_df = new_df

    # Aktualizacja właściwej zakładki w słowniku wszystkich arkuszy
    existing_sheets[DATASET] = updated_df

    ods_file.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(ods_file, engine="odf") as writer:
        for sheet_name, sheet_df in existing_sheets.items():
            sheet_df.to_excel(writer, index=False, sheet_name=sheet_name)

    print(f"\n[SUKCES] Pomyślnie zapisano wyniki benchmarku (ID: {next_id}) w pliku: {ods_path} (zakładka: '{DATASET}')")


def generate_json_filename(case: dict) -> str:
    """Generuje unikalną nazwę pliku JSON na podstawie parametrów z danego przypadku."""
    filtr = case.get("filtr_type", "none")
    if filtr == "canny":
        name = f"results_canny_th1_{case['canny_th1']}_th2_{case['canny_th2']}_ap_{case['apertureSize']}_eth_{case['edges_threshold']}.json"
    elif filtr == "sobel":
        name = f"results_sobel_th_{case['sobel_threshold']}_ks_{case.get('ksize', 3)}_eth_{case['edges_threshold']}.json"
    elif filtr == "laplacian":
        name = f"results_laplacian_th_{case['laplacian_threshold']}_ks_{case.get('ksize', 3)}_eth_{case['edges_threshold']}.json"
    elif filtr == "entropy":
        name = f"results_entropy_th_{case['entropy_threshold']}.json"
    elif filtr == "variance":
        name = f"results_variance_th_{case['variance_threshold']}.json"
    else:
        name = "results_none.json"
    return os.path.join(OUTPUT_DIR_JSON, name)


def run_SAHI(output_json_path: str, case_params: dict):
    # --- INICJALIZACJA MODELU I DANYCH ---
    print(f"\nŁadowanie modelu SAHI dla pliku docelowego: {output_json_path}...")
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=MODEL_PATH,
        confidence_threshold=CONF_THRESH,
        device=device,
    )

    extensions = ("*.jpg", "*.jpeg", "*.png",)
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(DATASET_DIR, ext)))

    image_paths = sorted(image_paths)
    total_images = len(image_paths)

    if total_images == 0:
        raise FileNotFoundError(f"Nie znaleziono zdjęć w katalogu: {DATASET_DIR}")

    print(f"Znaleziono {total_images} obrazów do przetworzenia.")

    # Tablice do zbierania pomiarów czasowych i statystyk
    execution_times_pipeline = []  # time.perf_counter()
    execution_times_slice = []     # SAHI internal: slice
    execution_times_pred = []      # SAHI internal: prediction (GPU)
    execution_times_post = []      # SAHI internal: postprocess

    processed_slices_per_image = []
    total_slices_per_image = []

    coco_predictions = []

    # --- WARMUP GPU ---
    print("GPU warmup...")

    warmup_image = Image.open(image_paths[0])

    warmup_sahi_kwargs = dict(
        image=warmup_image,
        detection_model=detection_model,
        slice_height=SLICE_HEIGHT,
        slice_width=SLICE_WIDTH,
        overlap_height_ratio=OVERLAP_HEIGHT_RATIO,
        overlap_width_ratio=OVERLAP_WIDTH_RATIO,
        postprocess_type="NMS",
        verbose=0,
    )

    for _ in range(WARMUP_IMAGES):
        _ = get_sliced_prediction(**warmup_sahi_kwargs)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Resetowanie liczników po rozgrzewce
    common_uttils.all_slices = 0
    common_uttils.processed_slices = 0
    common_uttils.avg_filtr_time_per_slice = 0
    common_uttils.total_filtr_time = 0

    print("GPU gotowe. Rozpoczynanie właściwego benchmarku dla wszystkich zdjęć...")

    # --- PĘTLA BENCHMARKUJĄCA ---
    for idx, img_path in enumerate(tqdm(image_paths, desc="Przetwarzanie")):

        slices_before_all = common_uttils.all_slices
        slices_before_processed = common_uttils.processed_slices

        image = Image.open(img_path)

        # 2. Przygotowanie parametrów SAHI
        sahi_kwargs = dict(
            image=image,
            detection_model=detection_model,
            slice_height=SLICE_HEIGHT,
            slice_width=SLICE_WIDTH,
            overlap_height_ratio=OVERLAP_HEIGHT_RATIO,
            overlap_width_ratio=OVERLAP_WIDTH_RATIO,
            postprocess_type="NMS",
            verbose=0,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        result = get_sliced_prediction(**sahi_kwargs)

        # KONIEC POMIARU CAŁKOWITEGO CZASU POTOKU

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end_time = time.perf_counter()

        # Całkowity czas potoku
        pipeline_time_ms = (end_time - start_time) * 1000.0
        execution_times_pipeline.append(pipeline_time_ms)

        # Pobranie szczegółowych czasów z profilera wewnętrznego SAHI (s na ms)
        durations = result.durations_in_seconds
        execution_times_slice.append(durations.get("slice", 0.0) * 1000.0)
        execution_times_pred.append(durations.get("prediction", 0.0) * 1000.0)
        execution_times_post.append(durations.get("postprocess", 0.0) * 1000.0)

        # Zliczanie kafelków wygenerowanych i przetworzonych dla pojedynczego zdjęcia
        img_processed_slices = common_uttils.processed_slices - slices_before_processed
        img_total_slices = common_uttils.all_slices - slices_before_all

        processed_slices_per_image.append(img_processed_slices)
        total_slices_per_image.append(img_total_slices)

        # ZAPIS PREDYKCJI DO FORMATU COCO
        file_name = os.path.basename(img_path)
        image_id = os.path.splitext(file_name)[0]

        for obj in result.object_prediction_list:
            bbox_coco = [
                float(obj.bbox.minx),
                float(obj.bbox.miny),
                float(obj.bbox.maxx - obj.bbox.minx),
                float(obj.bbox.maxy - obj.bbox.miny),
            ]

            if MODEL_TYPE == "OBB":
                pred_item = {
                    "image_id": image_id,
                    "file_name": file_name,
                    "category_id": int(obj.category.id),
                    "bbox": bbox_coco,
                    "score": round(float(obj.score.value), 5),
                    "segmentation": obj.mask.segmentation,
                }
            else:
                pred_item = {
                    "image_id": image_id,
                    "file_name": file_name,
                    "category_id": int(obj.category.id),
                    "bbox": bbox_coco,
                    "score": round(float(obj.score.value), 5),
                }
            coco_predictions.append(pred_item)

    # --- ZAPIS DO PLIKU JSON ---
    if SAVE_PRED:
        os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(coco_predictions, f, indent=2)

        print(f"\n[Sukces] Zapisano {len(coco_predictions)} predykcji do pliku: {output_json_path}")

    # --- PODSUMOWANIE CZASÓW I KAFELKÓW ---
    mean_pipeline_ms = np.mean(execution_times_pipeline)
    std_pipeline_ms = np.std(execution_times_pipeline)
    median_pipeline_ms = np.median(execution_times_pipeline)
    fps = 1000.0 / mean_pipeline_ms

    mean_slice_ms = np.mean(execution_times_slice)
    mean_pred_ms = np.mean(execution_times_pred)
    mean_post_ms = np.mean(execution_times_post)

    mean_proc_slices = np.mean(processed_slices_per_image)
    mean_tot_slices = np.mean(total_slices_per_image)
    filtered_ratio = (
        (1.0 - (common_uttils.processed_slices / common_uttils.all_slices)) * 100.0
        if common_uttils.all_slices > 0
        else 0.0
    )

    print("\n" + "=" * 65)
    print(f" PODSUMOWANIE BENCHMARKU ({len(execution_times_pipeline)} zdjęć)")
    print("=" * 65)
    print(" CAŁKOWITY CZAS POTOKU (End-to-End):")
    print(f"  • Średni czas na obraz:         {mean_pipeline_ms:.2f} ms (± {std_pipeline_ms:.2f} ms)")
    print(f"  • Mediana czasu:                {median_pipeline_ms:.2f} ms")
    print(f"  • Średnia wydajność:            {fps:.2f} FPS")
    print("-" * 65)
    print(" CZASY WEWNĘTRZNE SAHI (durations_in_seconds):")
    print(f"  • Slicing (CPU):                {mean_slice_ms:.2f} ms")
    print(f"  • Prediction (GPU inference):   {mean_pred_ms:.2f} ms")
    print(f"  • Postprocessing (NMS/Merge):   {mean_post_ms:.2f} ms")
    print("-" * 65)
    print(" STATYSTYKI KAFELKOWANIA I FILTRACJI:")
    print(f"  • Metoda filtracji (filtr_type): {common_uttils.filtr_type}")
    print(f"  • Średnia liczba wygenerowanych: {mean_tot_slices:.2f} kafelków/obraz")
    print(f"  • Średnia liczba przetworzonych: {mean_proc_slices:.2f} kafelków/obraz")
    print(f"  • Procent odrzuconych kafelków: {filtered_ratio:.2f}%")
    print("=" * 65)

    # --- ZAPIS WYNIKÓW DO ARKUSZA .ODS ---
    now = datetime.datetime.now()

    ods_row = {
        "ID": None,
        "Data i Czas": now.strftime("%Y-%m-%d %H:%M:%S"),
        "MODEL_PATH": MODEL_PATH,
        "DATASET_DIR": DATASET_DIR,
        "OUTPUT_JSON_PATH": output_json_path,
        "SAVE_PRED": SAVE_PRED,
        "CONF_THRESH": CONF_THRESH,
        "filtr_type": common_uttils.filtr_type,
        "canny_th1": case_params.get("canny_th1", None),
        "canny_th2": case_params.get("canny_th2", None),
        "apertureSize": case_params.get("apertureSize", None),
        "ksize": case_params.get("ksize", None),
        "sobel_threshold": case_params.get("sobel_threshold", None),
        "laplacian_threshold": case_params.get("laplacian_threshold", None),
        "variance_threshold": case_params.get("variance_threshold", None),
        "entropy_threshold": case_params.get("entropy_threshold", None),
        "edges_threshold": case_params.get("edges_threshold", None),
        "Liczba Zdjęć": len(execution_times_pipeline),
        "Średni Czas Potoku (ms)": round(float(mean_pipeline_ms), 2),
        "Std Czas Potoku (ms)": round(float(std_pipeline_ms), 2),
        "FPS": round(float(fps), 2),
        "Średni Czas Slice (ms)": round(float(mean_slice_ms), 2),
        "Średni Czas Prediction (ms)": round(float(mean_pred_ms), 2),
        "Średni Czas Postprocess (ms)": round(float(mean_post_ms), 2),
        "Sredni Czas filtrowania/obraz": round(float(common_uttils.total_filtr_time*1000/len(execution_times_pipeline)), 3),
        "Sredni Czas filtrowania/kafelek": round(float(common_uttils.avg_filtr_time_per_slice*1000), 3),
        "Średnia Liczba Kafelków/Obraz": round(float(mean_tot_slices), 2),
        "Średnia Liczba Przetworzonych/Obraz": round(float(mean_proc_slices), 2),
        "Całkowita liczba Kafelków": common_uttils.all_slices,
        "Liczba Przetworzonych Kafelków": common_uttils.processed_slices,
        "Procent Odrzuconych Kafelków (%)": round(float(filtered_ratio), 2),
    }

    append_benchmark_to_ods(ODS_FILE_PATH, ods_row)


if __name__ == "__main__":

    for i, case in enumerate(common_uttils.cases, 1):
        print("\n" + "=" * 80)
        print(f"URUCHAMIANIE TESTU {i}/{len(common_uttils.cases)}")
        print(", ".join(f"{key}: {value}" for key, value in case.items()))
        print("=" * 80)

        # Ustawienie parametrów w module common_uttils dla aktualnego przypadku
        common_uttils.filtr_type = case["filtr_type"]

        if case["filtr_type"] == "canny":
            common_uttils.canny_th1 = case["canny_th1"]
            common_uttils.canny_th2 = case["canny_th2"]
            common_uttils.apertureSize = case["apertureSize"]
            common_uttils.edges_threshold = case["edges_threshold"]

        elif case["filtr_type"] == "sobel":
            common_uttils.ksize = case.get("ksize", 3)
            common_uttils.sobel_threshold = case["sobel_threshold"]
            common_uttils.edges_threshold = case["edges_threshold"]

        elif case["filtr_type"] == "laplacian":
            common_uttils.ksize = case.get("ksize", 3)
            common_uttils.laplacian_threshold = case["laplacian_threshold"]
            common_uttils.edges_threshold = case["edges_threshold"]

        elif case["filtr_type"] == "entropy":
            common_uttils.entropy_threshold = case["entropy_threshold"]
            
        elif case["filtr_type"] == "variance":
            common_uttils.variance_threshold = case["variance_threshold"]

        # Generowanie dynamicznej nazwy JSON
        json_path = generate_json_filename(case)

        # Wywołanie funkcji benchmarkującej dla danego przypadku
        run_SAHI(output_json_path=json_path, case_params=case)