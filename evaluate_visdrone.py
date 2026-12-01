import datetime
import json
import os
import os.path as osp
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from viseval.eval_det import eval_det

# --- KONFIGURACJA METADANYCH I ŚCIEŻEK ---

SUBSET = "test"

VISDRONE_DATASET_DIR = "datasets/VisDrone"
GT_JSON = f"datasets/VisDrone/coco_annotations/{SUBSET}.json"


# Ścieżka do adnotacji tekstowych GT oraz listy obrazów dla ewaluatora VisDrone
GT_TXT_DIR = osp.join(VISDRONE_DATASET_DIR, f"original_annotations/original_annotations_{SUBSET}")
IMG_DIR = osp.join(VISDRONE_DATASET_DIR, f"images/{SUBSET}")
DATA_LIST_PATH = osp.join(VISDRONE_DATASET_DIR, f"{SUBSET}_list.txt")

# Ścieżka do docelowego pliku .ods z wynikami
ODS_FILE_PATH = "sahi_evaluation_results_final.ods"
SHEET_NAME = "VisDrone"

# Flagi sterujące skryptem
# TARGET_IDS = [77]        # np. [1, 2, 3] - ewaluacja tylko dla wybranych ID. Jeśli None, ewaluuje wszystkie.

TARGET_IDS = range(3, 8)
SAVE_TO_FILE = True      # True: zapisuje metryki w pliku .ods. False: tylko wyświetla w konsoli.
ALLIGN_NAMES = True
ALLIGN_CATEGORIES = 1    # SAHI/YOLO (0-9) -> VisDrone (1-10) => +1


def open_label_file(path, dtype=np.float32):
    """Wczytuje plik adnotacji VisDrone GT (.txt)."""
    if not osp.exists(path):
        return np.zeros((0, 8), dtype=dtype)
    label = np.loadtxt(path, delimiter=',', dtype=dtype, ndmin=2, usecols=range(8))
    if not len(label):
        label = label.reshape(0, 8)
    return label


def visdrone_official_evaluation(pred_json_path: str, allign_categories: int) -> dict:
    """Wykonuje ewaluację za pomocą oficjalnego ewaluatora VisDrone (viseval) w pamięci RAM."""
    print("\n[VisDrone Eval] Wczytywanie predykcji JSON i przygotowywanie danych...")
    
    with open(pred_json_path, "r", encoding="utf-8") as f:
        predictions = json.load(f)

    # 1. Grupowanie predykcji po nazwie zdjęcia (stem bez rozszerzenia)
    preds_by_image = {}
    for pred in predictions:
        file_ref = pred.get("file_name") or str(pred.get("image_id"))
        stem = Path(file_ref).stem

        x_min, y_min, w, h = pred["bbox"]
        score = float(pred["score"])
        cat_id = int(pred["category_id"]) + allign_categories  # Przesunięcie kategorii

        det_row = [x_min, y_min, w, h, score, cat_id]

        if stem not in preds_by_image:
            preds_by_image[stem] = []
        preds_by_image[stem].append(det_row)

    # 2. Odczyt listy plików z val_list.txt lub katalogu obrazów
    if osp.exists(DATA_LIST_PATH):
        with open(DATA_LIST_PATH, "r", encoding="utf-8") as f:
            image_stems = [line.strip() for line in f.readlines() if line.strip()]
    else:
        image_stems = [Path(f).stem for f in sorted(os.listdir(IMG_DIR)) if f.endswith(('.jpg', '.png'))]

    all_gt = []
    all_det = []
    allheight = []
    allwidth = []

    # 3. Przygotowanie tablic dla każdego obrazu w zbiorze walidacyjnym
    for stem in image_stems:
        img_path = osp.join(IMG_DIR, f"{stem}.jpg")
        if not osp.exists(img_path):
            img_path = osp.join(IMG_DIR, f"{stem}.png")

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Nie można wczytać obrazu: {img_path}")
        
        height, width = img.shape[:2]
        allheight.append(height)
        allwidth.append(width)

        # Wczytanie ramki prawdy obiektywnej (GT)
        gt_path = osp.join(GT_TXT_DIR, f"{stem}.txt")
        gt_label = open_label_file(gt_path, dtype=np.int32)
        all_gt.append(gt_label)

        # Przygotowanie macierzy predykcji
        if stem in preds_by_image:
            det_arr = np.array(preds_by_image[stem], dtype=np.float32)
        else:
            det_arr = np.zeros((0, 6), dtype=np.float32)
        all_det.append(det_arr)

    # 4. Uruchomienie oficjalnego ewaluatora VisDrone
    print("[VisDrone Eval] Obliczanie oficjalnych metryk VisDrone...")
    ap_all, ap_50, ap_75, ar_1, ar_10, ar_100, ar_500, _ = eval_det(
        all_gt, all_det, allheight, allwidth, per_class=True
    )

    # Dzielenie przez 100.0, ponieważ viseval zwraca wartości procentowe (0-100)
    visdrone_metrics = {
        "mAP50-95 (all)": round(float(ap_all / 100.0), 3),
        "mAP50 (all)": round(float(ap_50 / 100.0), 3),
        "mAP75 (all)": round(float(ap_75 / 100.0), 3),
        "AR (maxD=1)": round(float(ar_1 / 100.0), 3),
        "AR (maxD=10)": round(float(ar_10 / 100.0), 3),
        "AR (maxD=100)": round(float(ar_100 / 100.0), 3),
        "AR (maxD=500)": round(float(ar_500 / 100.0), 3),
    }

    return visdrone_metrics


def coco_size_evaluation(pred_json_path: str, allign_categories: int, gt_json=GT_JSON) -> dict:
    """Wykonuje ewaluację COCOeval WYŁĄCZNIE do wyznaczenia metryk dla rozmiarów (small, medium, large)."""
    print("[COCO Eval] Obliczanie metryk rozmiarowych (small, medium, large)...")
    coco_gt = COCO(gt_json)

    with open(pred_json_path, "r", encoding="utf-8") as f:
        predictions = json.load(f)

    filename_to_gt_id = {}
    for img in coco_gt.dataset["images"]:
        clean_name = Path(img["file_name"]).name
        stem_name = Path(img["file_name"]).stem
        filename_to_gt_id[clean_name] = img["id"]
        filename_to_gt_id[stem_name] = img["id"]

    aligned_predictions = []
    for pred in predictions:
        file_ref = pred.get("file_name")
        target_img_id = None

        if file_ref:
            target_img_id = filename_to_gt_id.get(Path(file_ref).name) or filename_to_gt_id.get(Path(file_ref).stem)
        if target_img_id is None and pred.get("image_id") in coco_gt.imgs:
            target_img_id = pred["image_id"]

        if target_img_id is None:
            continue

        pred_copy = dict(pred)
        pred_copy["image_id"] = target_img_id

        if allign_categories != 0:
            pred_copy["category_id"] = int(pred["category_id"]) + allign_categories

        x_min, y_min, w, h = pred_copy["bbox"]
        if "area" not in pred_copy:
            pred_copy["area"] = float(w * h)

        aligned_predictions.append(pred_copy)

    coco_dt = coco_gt.loadRes(aligned_predictions)

    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats

    # Pobieramy wyłącznie metryki rozmiarowe ze słownika COCO
    size_metrics = {
        "mAP50-95 (small)": round(float(stats[3]), 3),
        "mAP50-95 (medium)": round(float(stats[4]), 3),
        "mAP50-95 (large)": round(float(stats[5]), 3),
    }

    return size_metrics


def evaluate_predictions(pred_json_path: str, allign_categories: int) -> dict:
    """Łączy oficjalne metryki VisDrone z metrykami rozmiarowymi z COCOeval."""
    # 1. Oficjalne metryki VisDrone (AP50-95, AP50, AP75, AR1, AR10, AR100, AR500)
    visdrone_metrics = visdrone_official_evaluation(pred_json_path, allign_categories)

    # 2. Metryki podziału na rozmiary z COCOeval (small, medium, large)
    coco_metrics = coco_size_evaluation(pred_json_path, allign_categories)

    # Łączenie w jeden słownik wyników
    combined_metrics = {**visdrone_metrics, **coco_metrics}
    
    print("\n" + "=" * 65)
    print("                 PODSUMOWANIE POŁĄCZONYCH METRYK")
    print("=" * 65)
    for k, v in combined_metrics.items():
        print(f"  • {k:<20} = {v}")
    print("=" * 65)

    return combined_metrics


def main():
    ods_path = Path(ODS_FILE_PATH)
    
    if not ods_path.exists():
        print(f"BŁĄD: Plik {ODS_FILE_PATH} nie istnieje.")
        return

    print(f"Wczytywanie pliku: {ODS_FILE_PATH} ...")
    existing_sheets = {}
    try:
        excel_file = pd.ExcelFile(ods_path, engine="odf")
        for sheet in excel_file.sheet_names:
            existing_sheets[sheet] = pd.read_excel(excel_file, sheet_name=sheet)
    except Exception as e:
        print(f"Błąd odczytu pliku .ods: {e}")
        return

    if SHEET_NAME not in existing_sheets:
        print(f"BŁĄD: Zakładka '{SHEET_NAME}' nie istnieje w pliku.")
        return

    df = existing_sheets[SHEET_NAME]

    if "ID" not in df.columns or "OUTPUT_JSON_PATH" not in df.columns:
        print(f"BŁĄD: Zakładka '{SHEET_NAME}' musi zawierać kolumny 'ID' oraz 'OUTPUT_JSON_PATH'.")
        return

    for idx, row in df.iterrows():
        row_id = row["ID"]
        
        if pd.isna(row_id):
            continue
            
        row_id = int(row_id)

        if TARGET_IDS is not None and row_id not in TARGET_IDS:
            continue

        json_path = row["OUTPUT_JSON_PATH"]
        if pd.isna(json_path) or not Path(json_path).exists():
            print(f"Pominięto ID {row_id} - plik JSON nie istnieje: {json_path}")
            continue

        print(f"\nUruchamianie ewaluacji dla ID: {row_id} | Plik: {json_path}")
        
        # Wywołanie nowej połączonej ewaluacji
        metrics = evaluate_predictions(pred_json_path=json_path, allign_categories=ALLIGN_CATEGORIES)

        # Zapisanie wyników do ramki danych
        for metric_name, metric_value in metrics.items():
            if metric_name not in df.columns:
                df[metric_name] = pd.NA
            df.at[idx, metric_name] = metric_value
            
    existing_sheets[SHEET_NAME] = df

    if SAVE_TO_FILE:
        print(f"\nZapisywanie zaktualizowanych wyników do pliku: {ODS_FILE_PATH}...")
        with pd.ExcelWriter(ods_path, engine="odf") as writer:
            for s_name, s_df in existing_sheets.items():
                s_df.to_excel(writer, index=False, sheet_name=s_name)
        print("Zapis zakończony pomyślnie.")
    else:
        print("\nZapis pominięty (SAVE_TO_FILE = False). Wyniki zostały wyświetlone w konsoli.")


if __name__ == "__main__":
    main()