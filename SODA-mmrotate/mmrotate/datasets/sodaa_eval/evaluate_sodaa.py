import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sodaa_eval import SODAAeval
from ultralytics.utils import ops

# ==============================================================================
# --- KONFIGURACJA ŚCIEŻEK I FLAG ---
# ==============================================================================
GT_JSON_PATH = "/home/karolak/MGR/Modified_SAHI/datasets/SODA-A/coco_labels/test.json"

# Ścieżka do zbiorczego pliku .ods z wynikami
# ODS_FILE_PATH = "/home/karolak/MGR/Modified_SAHI/sahi_evaluation_results.ods"
ODS_FILE_PATH = "/home/karolak/MGR/Modified_SAHI/sahi_evaluation_results_final.ods"
SHEET_NAME = "SODA-A"

# Flagi sterujące skryptem
# TARGET_IDS = [43, 44, 45 , 46, 47, 48, 49, 50, 51, 52, 53 ,54, 55, 56 ,57 ,58 ,59, 60, 61, 62]        # np. [1, 2, 3] - ewaluacja tylko dla wybranych ID. Jeśli None, ewaluuje wszystkie.
SAVE_TO_FILE = True      # True: zapisuje metryki w pliku .ods. False: tylko wyświetla w konsoli.
TARGET_IDS = range(3, 8)

def clean_img_id(img_id):
    """Konwertuje identyfikator obrazu do postaci int (np. "00012" -> 12, "12" -> 12, 12 -> 12)."""
    if isinstance(img_id, int):
        return img_id
    if isinstance(img_id, str):
        img_id_str = img_id.split(".")[0]
        if img_id_str.isdigit():
            return int(img_id_str)
    return img_id


def poly8_to_xywhr(poly_list):
    """Konwertuje listę wielokątów do formatu [xc, yc, w, h, theta_rad]."""
    cleaned = []
    for p in poly_list:
        if len(p) == 8:
            cleaned.append(p)
        elif len(p) >= 10:
            cleaned.append(p[:8])

    if len(cleaned) == 0:
        return np.empty((0, 5), dtype=np.float32)

    poly_tensor = torch.tensor(cleaned, dtype=torch.float32).view(-1, 4, 2)
    obb_tensor = ops.xyxyxyxy2xywhr(poly_tensor)
    return obb_tensor.cpu().numpy()


def evaluate_sodaa(pred_json_path: str, gt_json_path: str = GT_JSON_PATH) -> dict:
    """Wykonuje ewaluację SODA-A i zwraca słownik z oficjalnymi policzonymi metrykami."""
    # 1. Wczytanie Ground Truth
    with open(gt_json_path, "r", encoding="utf-8") as f:
        gt_raw = json.load(f)

    images = gt_raw["images"]
    img_id_to_idx = {clean_img_id(img["id"]): idx for idx, img in enumerate(images)}
    num_images = len(images)
    num_cats = 9

    annotations = [{"bboxes": [], "labels": []} for _ in range(num_images)]

    for ann in gt_raw["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue

        ann_img_id = clean_img_id(ann["image_id"])
        img_idx = img_id_to_idx.get(ann_img_id)
        if img_idx is None:
            continue

        if "poly" in ann and len(ann["poly"]) >= 8:
            poly = ann["poly"][:8]
        else:
            seg = (
                ann["segmentation"][0]
                if isinstance(ann["segmentation"][0], list)
                else ann["segmentation"]
            )
            if len(seg) < 8:
                continue
            poly = seg[:8]

        cat_id = int(ann["category_id"])
        annotations[img_idx]["bboxes"].append(poly)
        annotations[img_idx]["labels"].append(cat_id)

    # Konwersja GT do [xc, yc, w, h, theta]
    for ann in annotations:
        if len(ann["bboxes"]) > 0:
            ann["bboxes"] = poly8_to_xywhr(ann["bboxes"])
            ann["labels"] = np.array(ann["labels"], dtype=np.int64)
        else:
            ann["bboxes"] = np.empty((0, 5), dtype=np.float32)
            ann["labels"] = np.empty((0,), dtype=np.int64)

    # 2. Wczytanie predykcji z pliku JSON
    with open(pred_json_path, "r", encoding="utf-8") as f:
        preds_raw = json.load(f)

    total_pred_count = len(preds_raw)
    results_dict = defaultdict(lambda: defaultdict(list))
    skipped = 0

    for pred in preds_raw:
        pred_img_id = clean_img_id(pred["image_id"])
        img_idx = img_id_to_idx.get(pred_img_id)
        if img_idx is None:
            skipped += 1
            continue

        cat_id = int(pred["category_id"])
        score = float(pred.get("score", 1.0))
        seg = pred.get("poly") or pred.get("segmentation")
        if not seg:
            skipped += 1
            continue
        poly = (seg[0] if isinstance(seg[0], list) else seg)[:8]

        results_dict[img_idx][cat_id].append((poly, score))

    print(f"Pomyślnie przetworzono {total_pred_count - skipped} predykcji. Pominięto {skipped} predykcji z pliku: {pred_json_path}")

    results = [[[] for _ in range(num_cats)] for _ in range(num_images)]
    for img_idx in range(num_images):
        for cat_id in range(num_cats):
            entries = results_dict[img_idx][cat_id]
            if len(entries) > 0:
                polys = [e[0] for e in entries]
                scores = np.array([e[1] for e in entries], dtype=np.float32)[:, None]
                obbs = poly8_to_xywhr(polys)
                results[img_idx][cat_id] = np.hstack([obbs, scores])
            else:
                results[img_idx][cat_id] = np.empty((0, 6), dtype=np.float32)

    # 3. Uruchomienie oficjalnego ewaluatora SODAAeval
    evaluator = SODAAeval(
        annotations=annotations,
        results=results,
        numCats=num_cats,
        iouType="mAP",
        nproc=4,
    )

    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    # Zamiast własnych przeliczeń, pobieramy gotowe oficjalne statystyki z SODAAeval:
    stats = evaluator.stats

    metrics_dict = {
        "small (50-95)": round(float(stats[0]), 3),
        "small (50)":    round(float(stats[1]), 3),
        "small (75)":    round(float(stats[2]), 3),
        "eS":            round(float(stats[3]), 3),
        "rS":            round(float(stats[4]), 3),
        "gS":            round(float(stats[5]), 3),
        "normal":        round(float(stats[6]), 3),
        "AR_small":      round(float(stats[7]), 3),
        "AR_eS":         round(float(stats[8]), 3),
        "AR_rS":         round(float(stats[9]), 3),
        "AR_gS":         round(float(stats[10]), 3),
        "AR_normal":     round(float(stats[11]), 3),
    }

    print("\n" + "=" * 50)
    print(" ZESTAWIENIE METRYK DLA BIEŻĄCEJ EWALUACJI:")
    for k, v in metrics_dict.items():
        print(f"  • {k:<15}: {v}")
    print("=" * 50 + "\n")

    return metrics_dict


def main():
    ods_path = Path(ODS_FILE_PATH)
    
    if not ods_path.exists():
        print(f"BŁĄD: Plik {ODS_FILE_PATH} nie istnieje.")
        return

    # Wczytanie wszystkich zakładek z pliku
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

    # Weryfikacja niezbędnych kolumn
    if "ID" not in df.columns or "OUTPUT_JSON_PATH" not in df.columns:
        print(f"BŁĄD: Zakładka '{SHEET_NAME}' musi zawierać kolumny 'ID' oraz 'OUTPUT_JSON_PATH'.")
        return

    # Iteracja po wierszach i wywoływanie ewaluacji
    for idx, row in df.iterrows():
        row_id = row["ID"]
        
        if pd.isna(row_id):
            continue
            
        row_id = int(row_id)

        # Filtrowanie po ID
        if TARGET_IDS is not None and row_id not in TARGET_IDS:
            continue

        json_path = row["OUTPUT_JSON_PATH"]
        if pd.isna(json_path) or not Path(json_path).exists():
            print(f"Pominięto ID {row_id} - plik JSON nie istnieje: {json_path}")
            continue

        print(f"\nUruchamianie ewaluacji SODA-A dla ID: {row_id} | Plik: {json_path}")
        
        # Wywołanie ewaluacji i pobranie wyników
        metrics = evaluate_sodaa(pred_json_path=json_path)

        # Zapisanie wyników do dataframe'u
        for metric_name, metric_value in metrics.items():
            if metric_name not in df.columns:
                df[metric_name] = pd.NA  # Utworzenie nowej kolumny
            df.at[idx, metric_name] = metric_value
            
    # Aktualizacja przetworzonej zakładki w słowniku
    existing_sheets[SHEET_NAME] = df

    # Zapis wyników do pliku, jeśli flaga SAVE_TO_FILE jest aktywna
    if SAVE_TO_FILE:
        print(f"\nZapisywanie zaktualizowanych wyników do pliku: {ODS_FILE_PATH}...")
        with pd.ExcelWriter(ods_path, engine="odf") as writer:
            for s_name, s_df in existing_sheets.items():
                s_df.to_excel(writer, index=False, sheet_name=s_name)
        print("Zapis zakończony pomyślnie.")
    else:
        print("\nZapis pominięty (SAVE_TO_FILE = False). Wyniki zostały wyświetlone tylko w konsoli.")


if __name__ == "__main__":
    main()