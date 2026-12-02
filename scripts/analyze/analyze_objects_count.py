import json
import re
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import shapely
from shapely import STRtree
from shapely.geometry import Polygon


# ==============================================================================
# KONFIGURACJA
# ==============================================================================
DATASET_NAME = "soda_a"  # "visdrone" lub "soda_a"

# Dla VisDrone: ścieżka do folderu z oficjalnymi plikami .txt (np. .../original_annotations_test)
# Dla SODA-A: ścieżka do folderu z pojedynczymi plikami .json dla obrazów (lub zbiorczego pliku .json)
GT_PATH = "/home/karolak/MGR/Modified_SAHI/datasets/SODA-A/original_labels/test"

# Lista predykcji do sprawdzenia w pętli.
PRED_CONFIGS = [
    {
        "name": "SODA-A_filtr_1",
        "path": "/home/karolak/MGR/Modified_SAHI/runs/sahi/filtr_tests_final_rerun/SODA-A/results_local_variance_block_32_th_500.json",
    },
]

# Ustawienia zapisu do pliku .ods
SAVE_TO_ODS = True
OUTPUT_ODS_PATH = f"/home/karolak/MGR/Modified_SAHI/objects_count_analysis.ods"

CONF_THRESHOLD = 0.25        # Próg pewności predykcji
IOU_THRESHOLD = 0.50         # Próg IoU dla dopasowania TP
IGNORE_IOP_THRESHOLD = 0.50  # Próg pokrycia predykcji z obszarem ignore (Intersection over Prediction)

# Przesunięcie ID klas w predykcjach względem ocenianych klas GT:
PRED_CATEGORY_ID_OFFSET = 0

VISDRONE_CLASSES = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}

SODA_A_CLASSES = {
    0: "airplane",
    1: "helicopter",
    2: "small-vehicle",
    3: "large-vehicle",
    4: "ship",
    5: "container",
    6: "storage-tank",
    7: "swimming-pool",
    8: "windmill",
}


# FUNKCJE GEOMETRYCZNE (HBB / OBB)
def hbb_to_polygon(box):
    """Konwertuje ramkę [x, y, w, h] na obiekt Polygon."""
    x, y, w, h = box
    return Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


def coords_to_polygon(coords):
    """Tworzy obiekt Polygon ze współrzędnych wielokąta OBB (8 współrzędnych)."""
    pts = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = shapely.make_valid(poly)
    return poly


def extract_obb_coords(item_dict):
    """Wyciąga współrzędne wielokąta OBB z obiektu JSON (obsługuje 'poly', 'segmentation' i 'bbox')."""
    poly = item_dict.get("poly", [])
    if isinstance(poly, list) and len(poly) >= 6 and len(poly) % 2 == 0:
        return poly

    seg = item_dict.get("segmentation", [])
    if isinstance(seg, list) and len(seg) > 0 and isinstance(seg[0], list):
        if len(seg[0]) >= 6 and len(seg[0]) % 2 == 0:
            return seg[0]

    bbox = item_dict.get("bbox", [])
    if isinstance(bbox, list) and len(bbox) >= 8 and len(bbox) % 2 == 0:
        return bbox

    raise ValueError(f"Obiekt nie zawiera poprawnych współrzędnych OBB: {item_dict}")


# WCZYTYWANIE OFICJALNYCH ADNOTACJI GROUND TRUTH 
def load_gt_visdrone_txt(gt_dir_path: str):
    """
    Wczytuje oficjalne pliki .txt zbioru VisDrone.
    Format wiersza: x, y, w, h, score, category_id, truncation, occlusion
    - category_id == 0 -> region ignore (zapisywany do ignore_polys)
    - category_id == 11 -> klasa 'others' (pomijana zgodnie z protokołem VisDrone)
    - score == 0 -> obiekt nieoceniany (traktowany jako region ignore)
    - category_id in 1..10 oraz score == 1 -> oceniany obiekt GT
    """
    gt_dir = Path(gt_dir_path)
    if not gt_dir.is_dir():
        raise ValueError(f"Dla VisDrone GT_PATH musi wskazywać katalog z plikami .txt: {gt_dir_path}")

    gt_by_image = {}
    txt_files = sorted(gt_dir.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"Nie znaleziono plików .txt w katalogu: {gt_dir_path}")

    for txt_file in txt_files:
        img_key = txt_file.stem
        gt_by_image[img_key] = {"polys": [], "cat_ids": [], "ignore_polys": []}

        with open(txt_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = [float(v) for v in line.split(",")[:8]]
                if len(parts) < 6:
                    continue

                x, y, w, h, score, cat_id = parts[:6]
                cat_id = int(cat_id)
                score = int(score)

                if w <= 0 or h <= 0:
                    continue
                poly = hbb_to_polygon([x, y, w, h])
                if poly.is_empty or poly.area == 0:
                    continue

                if cat_id == 0 or (score == 0 and cat_id != 11):
                    gt_by_image[img_key]["ignore_polys"].append(poly)
                elif cat_id == 11:
                    continue
                elif cat_id in VISDRONE_CLASSES:
                    gt_by_image[img_key]["polys"].append(poly)
                    gt_by_image[img_key]["cat_ids"].append(cat_id)

    return gt_by_image, {}, VISDRONE_CLASSES


def load_gt_sodaa_json(gt_path: str):
    """
    Wczytuje oficjalne pliki .json zbioru SODA-A (katalog pojedynczych plików JSON
    lub pojedynczy zbiorczy plik JSON).
    - category_id == 9 (lub nazwa 'ignore') oraz iscrowd == 1 -> region ignore
    - category_id in 0..8 -> oceniany obiekt GT
    """
    path_obj = Path(gt_path)
    if path_obj.is_dir():
        json_files = sorted(path_obj.glob("*.json"))
        if not json_files:
            raise FileNotFoundError(f"Nie znaleziono plików .json w katalogu: {gt_path}")
    elif path_obj.is_file() and path_obj.suffix.lower() == ".json":
        json_files = [path_obj]
    else:
        raise ValueError(f"Nieprawidłowa ścieżka GT_PATH dla SODA-A: {gt_path}")

    gt_by_image = {}
    id_to_filename = {}

    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)

        images_field = data.get("images", {})
        images_list = [images_field] if isinstance(images_field, dict) else images_field

        local_id_to_stem = {}
        for img_info in images_list:
            stem = Path(img_info["file_name"]).stem
            img_id = img_info["id"]
            id_to_filename[img_id] = stem
            id_to_filename[str(img_id)] = stem
            local_id_to_stem[img_id] = stem
            if stem not in gt_by_image:
                gt_by_image[stem] = {"polys": [], "cat_ids": [], "ignore_polys": []}

        ignore_cat_ids = {9}
        for cat in data.get("categories", []):
            if cat.get("name", "").lower() == "ignore":
                ignore_cat_ids.add(int(cat["id"]))

        for ann in data.get("annotations", []):
            ann_img_id = ann.get("image_id")
            img_key = local_id_to_stem.get(ann_img_id) or id_to_filename.get(ann_img_id) or jf.stem
            if img_key not in gt_by_image:
                gt_by_image[img_key] = {"polys": [], "cat_ids": [], "ignore_polys": []}

            poly = coords_to_polygon(extract_obb_coords(ann))
            if poly.is_empty or poly.area == 0:
                continue

            cat_id = int(ann["category_id"])
            is_ignore = (
                cat_id in ignore_cat_ids
                or ann.get("iscrowd", 0) == 1
                or ann.get("ignore", 0) == 1
            )

            if is_ignore:
                gt_by_image[img_key]["ignore_polys"].append(poly)
            elif cat_id in SODA_A_CLASSES:
                gt_by_image[img_key]["polys"].append(poly)
                gt_by_image[img_key]["cat_ids"].append(cat_id)

    return gt_by_image, id_to_filename, SODA_A_CLASSES


# FILTROWANIE PREDYKCJI WPADAJĄCYCH W OBSZARY IGNORE
def filter_predictions_in_ignore(pred_polys, pred_cats, pred_scores, ignore_polys):
    """
    Usuwa predykcje modelu, które pokrywają się z obszarami 'ignore'
    (współczynnik Intersection over Prediction: area(pred ∩ ignore) / area(pred) >= IGNORE_IOP_THRESHOLD).
    """
    if len(pred_polys) == 0 or len(ignore_polys) == 0:
        return pred_polys, pred_cats, pred_scores, 0

    ig_arr = np.array(ignore_polys, dtype=object)
    ig_tree = STRtree(ig_arr)
    p_idx, ig_idx = ig_tree.query(pred_polys, predicate="intersects")

    if len(p_idx) == 0:
        return pred_polys, pred_cats, pred_scores, 0

    pred_areas = shapely.area(pred_polys[p_idx])
    inter_areas = shapely.area(shapely.intersection(pred_polys[p_idx], ig_arr[ig_idx]))
    iops = np.where(pred_areas > 0, inter_areas / pred_areas, 0.0)

    ignored_pred_indices = set(p_idx[iops >= IGNORE_IOP_THRESHOLD].tolist())
    if not ignored_pred_indices:
        return pred_polys, pred_cats, pred_scores, 0

    keep_mask = np.array([i not in ignored_pred_indices for i in range(len(pred_polys))], dtype=bool)
    return (
        pred_polys[keep_mask],
        pred_cats[keep_mask],
        pred_scores[keep_mask],
        len(ignored_pred_indices),
    )


# EWALUACJA POJEDYNCZEGO PLIKU PREDYKCJI
def evaluate_single_prediction(
    run_name: str,
    pred_path: str,
    gt_by_image: dict,
    id_to_filename: dict,
    cat_id_to_name: dict,
    is_obb: bool,
):
    t_run = time.time()
    valid_cat_ids = sorted(cat_id_to_name.keys())

    with open(pred_path, "r", encoding="utf-8") as f:
        predictions = json.load(f)

    preds_by_image = defaultdict(lambda: {"polys": [], "cat_ids": [], "scores": []})
    for p in predictions:
        if p["score"] < CONF_THRESHOLD:
            continue

        file_ref = p.get("file_name")
        raw_img_id = p.get("image_id")

        if file_ref:
            img_key = Path(str(file_ref)).stem
        elif raw_img_id in id_to_filename:
            img_key = id_to_filename[raw_img_id]
        else:
            img_key = Path(str(raw_img_id)).stem

        mapped_cat_id = int(p["category_id"]) + PRED_CATEGORY_ID_OFFSET
        if mapped_cat_id not in cat_id_to_name:
            continue

        poly = coords_to_polygon(extract_obb_coords(p)) if is_obb else hbb_to_polygon(p["bbox"])
        if poly.is_empty or poly.area == 0:
            continue

        preds_by_image[img_key]["polys"].append(poly)
        preds_by_image[img_key]["cat_ids"].append(mapped_cat_id)
        preds_by_image[img_key]["scores"].append(float(p["score"]))

    stats_per_class = {cid: {"gt": 0, "tp": 0, "fp": 0} for cid in valid_cat_ids}
    per_class_errors = {cid: [] for cid in valid_cat_ids}
    overall_image_errors = []
    total_ignored_preds = 0

    all_image_keys = sorted(set(gt_by_image.keys()) | set(preds_by_image.keys()))
    num_images = len(all_image_keys)

    for img_key in all_image_keys:
        gt_data = gt_by_image.get(img_key, {"polys": [], "cat_ids": [], "ignore_polys": []})
        pred_data = preds_by_image.get(img_key, {"polys": [], "cat_ids": [], "scores": []})

        gt_cats_list = gt_data["cat_ids"]
        for cid in gt_cats_list:
            stats_per_class[cid]["gt"] += 1

        pred_polys = np.array(pred_data["polys"], dtype=object)
        pred_cats = np.array(pred_data["cat_ids"], dtype=np.int32)
        pred_scores = np.array(pred_data["scores"], dtype=np.float32)

        # Wykluczenie predykcji wpadających w obszary ignore (przed zliczaniem błędów i FP)
        if len(pred_polys) > 0 and len(gt_data["ignore_polys"]) > 0:
            pred_polys, pred_cats, pred_scores, ignored_cnt = filter_predictions_in_ignore(
                pred_polys, pred_cats, pred_scores, gt_data["ignore_polys"]
            )
            total_ignored_preds += ignored_cnt

        # Zliczanie błędów liczby obiektów na obrazie (po odfiltrowaniu obszarów ignore)
        gt_counts_img = defaultdict(int)
        for cid in gt_cats_list:
            gt_counts_img[int(cid)] += 1

        pred_counts_img = defaultdict(int)
        for cid in pred_cats:
            pred_counts_img[int(cid)] += 1

        for cid in valid_cat_ids:
            per_class_errors[cid].append(pred_counts_img[cid] - gt_counts_img[cid])

        overall_image_errors.append(len(pred_cats) - len(gt_cats_list))

        if len(pred_polys) == 0:
            continue

        # Sortowanie predykcji malejąco według pewności (score)
        order = np.argsort(-pred_scores)
        pred_polys = pred_polys[order]
        pred_cats = pred_cats[order]

        # Jeśli brak obiektów GT na obrazie -> wszystkie pozostałe predykcje to FP
        if len(gt_data["polys"]) == 0:
            for cid in pred_cats:
                stats_per_class[int(cid)]["fp"] += 1
            continue

        gt_polys = np.array(gt_data["polys"], dtype=object)
        gt_cats = np.array(gt_data["cat_ids"], dtype=np.int32)
        gt_areas = shapely.area(gt_polys)
        pred_areas = shapely.area(pred_polys)

        tree = STRtree(gt_polys)
        p_idx, g_idx = tree.query(pred_polys, predicate="intersects")

        gt_matched = np.zeros(len(gt_polys), dtype=bool)
        candidate_map = defaultdict(list)

        if len(p_idx) > 0:
            same_class_mask = (pred_cats[p_idx] == gt_cats[g_idx])
            p_idx = p_idx[same_class_mask]
            g_idx = g_idx[same_class_mask]

            if len(p_idx) > 0:
                inter_areas = shapely.area(shapely.intersection(pred_polys[p_idx], gt_polys[g_idx]))
                union_areas = pred_areas[p_idx] + gt_areas[g_idx] - inter_areas
                ious = np.where(union_areas > 0, inter_areas / union_areas, 0.0)

                valid_mask = ious >= IOU_THRESHOLD
                for pi, gi, iou_val in zip(p_idx[valid_mask], g_idx[valid_mask], ious[valid_mask]):
                    candidate_map[int(pi)].append((int(gi), float(iou_val)))

        for pi in range(len(pred_polys)):
            cid = int(pred_cats[pi])
            candidates = candidate_map.get(pi)
            if not candidates:
                stats_per_class[cid]["fp"] += 1
                continue

            best_iou = -1.0
            best_gi = -1
            for gi, iou_val in candidates:
                if not gt_matched[gi] and iou_val > best_iou:
                    best_iou = iou_val
                    best_gi = gi

            if best_gi != -1:
                gt_matched[best_gi] = True
                stats_per_class[cid]["tp"] += 1
            else:
                stats_per_class[cid]["fp"] += 1

    # Obliczenie metryk końcowych
    total_gt = sum(s["gt"] for s in stats_per_class.values())
    total_tp = sum(s["tp"] for s in stats_per_class.values())
    total_fn = total_gt - total_tp
    total_fp = sum(s["fp"] for s in stats_per_class.values())

    mae_per_class = {cid: float(np.mean(np.abs(per_class_errors[cid]))) for cid in valid_cat_ids}
    me_per_class = {cid: float(np.mean(per_class_errors[cid])) for cid in valid_cat_ids}

    mean_mae_classes = float(np.mean(list(mae_per_class.values())))
    mean_me_classes = float(np.mean(list(me_per_class.values())))
    overall_mae = float(np.mean(np.abs(overall_image_errors)))
    overall_me = float(np.mean(overall_image_errors))
    mean_recall_classes = float(
        np.mean([stats_per_class[c]["tp"] / stats_per_class[c]["gt"] * 100.0 for c in valid_cat_ids if stats_per_class[c]["gt"] > 0])
    )
    elapsed = time.time() - t_run

    # Wypisanie wyników w konsoli
    print(f"\n=== WYNIKI: {run_name} ({DATASET_NAME.upper()} | conf >= {CONF_THRESHOLD}, IoU >= {IOU_THRESHOLD}) ===")
    print(f"Czas wykonania:                       {elapsed:.2f} s")
    print(f"Liczba ocenianych obrazów:            {num_images}")
    print(f"Odrzucone predykcje w strefie ignore: {total_ignored_preds}")
    print(f"Wszystkie obiekty GT:                 {total_gt}")
    print(f"Poprawnie wykryte (TP):               {total_tp} ({total_tp / total_gt * 100:.2f}%)" if total_gt else "TP: 0")
    print(f"Pominięte obiekty (FN):               {total_fn} ({total_fn / total_gt * 100:.2f}%)" if total_gt else "FN: 0")
    print(f"Fałszywe detekcje (FP):               {total_fp}")
    print(f"Średnia po klasach (mMAE / mME):      MAE = {mean_mae_classes:.3f} | ME = {mean_me_classes:+.3f}")
    print(f"Łącznie na obraz (class-agnostic):    MAE = {overall_mae:.3f} | ME = {overall_me:+.3f}")

    header = (
        f"{'Klasa':<18} | {'GT':>6} | {'TP':>6} | {'FP':>6} | {'FN':>6} | "
        f"{'Recall':>7} | {'MAE':>7} | {'ME':>8}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    class_rows = []
    for cid in valid_cat_ids:
        s = stats_per_class[cid]
        fn = s["gt"] - s["tp"]
        recall = (s["tp"] / s["gt"] * 100.0) if s["gt"] > 0 else 0.0
        name = cat_id_to_name[cid]
        print(
            f"{name:<18} | {s['gt']:>6} | {s['tp']:>6} | {s['fp']:>6} | {fn:>6} | "
            f"{recall:>6.1f}% | {mae_per_class[cid]:>7.3f} | {me_per_class[cid]:>+8.3f}"
        )
        class_rows.append({
            "Klasa": name,
            "GT": s["gt"],
            "TP": s["tp"],
            "FP": s["fp"],
            "FN": fn,
            "Recall [%]": round(recall, 2),
            "MAE": round(mae_per_class[cid], 4),
            "ME": round(me_per_class[cid], 4),
        })

    print("-" * len(header))
    print(
        f"{'ŚREDNIA PO KLASACH':<18} | {total_gt / len(valid_cat_ids):>6.1f} | "
        f"{total_tp / len(valid_cat_ids):>6.1f} | {total_fp / len(valid_cat_ids):>6.1f} | "
        f"{total_fn / len(valid_cat_ids):>6.1f} | "
        f"{mean_recall_classes:>6.1f}% | "
        f"{mean_mae_classes:>7.3f} | {mean_me_classes:>+8.3f}"
    )
    print("-" * len(header))

    # Dodanie wierszy podsumowujących do tabeli szczegółowej dla arkusza ODS
    class_rows.append({
        "Klasa": "ŚREDNIA PO KLASACH",
        "GT": round(total_gt / len(valid_cat_ids), 2),
        "TP": round(total_tp / len(valid_cat_ids), 2),
        "FP": round(total_fp / len(valid_cat_ids), 2),
        "FN": round(total_fn / len(valid_cat_ids), 2),
        "Recall [%]": round(mean_recall_classes, 2),
        "MAE": round(mean_mae_classes, 4),
        "ME": round(mean_me_classes, 4),
    })
    class_rows.append({
        "Klasa": "SUMA / ŁĄCZNIE NA OBRAZ",
        "GT": total_gt,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "Recall [%]": round((total_tp / total_gt * 100.0) if total_gt > 0 else 0.0, 2),
        "MAE": round(overall_mae, 4),
        "ME": round(overall_me, 4),
    })

    summary_row = {
        "Wariant": run_name,
        "Plik": Path(pred_path).name,
        "Obrazy": num_images,
        "Ignorowane_pred": total_ignored_preds,
        "GT": total_gt,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "Recall_total [%]": round((total_tp / total_gt * 100.0) if total_gt > 0 else 0.0, 2),
        "mRecall [%]": round(mean_recall_classes, 2),
        "mMAE (po klasach)": round(mean_mae_classes, 4),
        "mME (po klasach)": round(mean_me_classes, 4),
        "MAE_obraz (łącznie)": round(overall_mae, 4),
        "ME_obraz (łącznie)": round(overall_me, 4),
    }

    return summary_row, pd.DataFrame(class_rows)


# ZAPIS DO PLIKU .ODS
def sanitize_sheet_name(name: str, used_names: set) -> str:
    """Tworzy poprawną, unikalną nazwę arkusza dla pliku ODS (maks. 31 znaków, bez znaków specjalnych)."""
    clean = re.sub(r'[\[\]\*\?/\\:]', '_', name).strip()
    clean = clean[:31] if clean else "Arkusz"
    base = clean
    counter = 1
    while clean in used_names:
        suffix = f"_{counter}"
        clean = f"{base[:31 - len(suffix)]}{suffix}"
        counter += 1
    used_names.add(clean)
    return clean


def save_results_to_ods(output_path: str, summary_rows: list, per_run_dfs: list):
    """Zapisuje zbiorcze podsumowanie oraz szczegółowe tabele dla każdego wariantu do pliku .ods."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    used_sheet_names = {"Podsumowanie"}
    summary_df = pd.DataFrame(summary_rows)

    with pd.ExcelWriter(out_file, engine="odf") as writer:
        summary_df.to_excel(writer, sheet_name="Podsumowanie", index=False)
        for run_name, df_details in per_run_dfs:
            sheet_name = sanitize_sheet_name(run_name, used_sheet_names)
            df_details.to_excel(writer, sheet_name=sheet_name, index=False)

    print(f"\n[ZAPISANO] Wyniki wyeksportowano do pliku ODS: {out_file}")


def main():
    t0 = time.time()
    is_obb = (DATASET_NAME.lower() == "soda_a")

    print(f"Wczytywanie oficjalnych adnotacji GT ({DATASET_NAME.upper()})...")
    if DATASET_NAME.lower() == "visdrone":
        gt_by_image, id_to_filename, cat_id_to_name = load_gt_visdrone_txt(GT_PATH)
    elif DATASET_NAME.lower() == "soda_a":
        gt_by_image, id_to_filename, cat_id_to_name = load_gt_sodaa_json(GT_PATH)
    else:
        raise ValueError(f"Nieobsługiwany DATASET_NAME: {DATASET_NAME}. Użyj 'visdrone' lub 'soda_a'.")

    print(f"GT wczytane w {time.time() - t0:.2f} s. Rozpoczynam ewaluację {len(PRED_CONFIGS)} plików predykcji...")

    summary_rows = []
    per_run_dfs = []

    for cfg in PRED_CONFIGS:
        run_name = cfg.get("name") or Path(cfg["path"]).stem
        pred_path = cfg["path"]

        if not Path(pred_path).is_file():
            print(f"\n[OSTRZEŻENIE] Pominięto brakujący plik predykcji: {pred_path}")
            continue

        summary_row, details_df = evaluate_single_prediction(
            run_name=run_name,
            pred_path=pred_path,
            gt_by_image=gt_by_image,
            id_to_filename=id_to_filename,
            cat_id_to_name=cat_id_to_name,
            is_obb=is_obb,
        )
        summary_rows.append(summary_row)
        per_run_dfs.append((run_name, details_df))

    if SAVE_TO_ODS and summary_rows:
        save_results_to_ods(OUTPUT_ODS_PATH, summary_rows, per_run_dfs)

    print(f"\nZakończono całość w {time.time() - t0:.2f} s.")


if __name__ == "__main__":
    main()