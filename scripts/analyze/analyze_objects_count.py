import json
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import Polygon


# KONFIGURACJA
DATASET_NAME = "soda_a"          # "visdrone" (HBB) lub "soda_a" (OBB)
GT_PATH = "/home/karolak/MGR/Modified_SAHI/datasets/SODA-A/coco_labels/test.json"
PRED_PATH = "/home/karolak/MGR/Modified_SAHI/runs/sahi/filtr_tests_final/SODA-A/results_laplacian_th_100_ks_3_eth_15000.json"

CONF_THRESHOLD = 0.25            # Próg pewności
IOU_THRESHOLD = 0.50             # Próg IoU

# Przesunięcie ID klas z predykcji SAHI względem GT
# Jeśli GT w test.json ma klasy 1..9, a SAHI 0..8 -> ustaw 1
# Jeśli GT i SAHI mają klasy 0..8 -> ustaw 0
PRED_CATEGORY_ID_OFFSET = 0    

SODA_A_CLASS_TO_ID = {
    "airplane": 0,
    "helicopter": 1,
    "small-vehicle": 2,
    "large-vehicle": 3,
    "ship": 4,
    "container": 5,
    "storage-tank": 6,
    "swimming-pool": 7,
    "windmill": 8,
}


# FUNKCJE POMOCNICZE (OBB / HBB)
def hbb_to_polygon(box):
    """Konwertuje ramkę [x, y, w, h] na obiekt Polygon dla spójnego użycia z STRtree."""
    x, y, w, h = box
    return Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


def coords_to_polygon(coords):
    """Tworzy obiekt Polygon ze współrzędnych OBB; waliduje tylko uszkodzone geometrie."""
    pts = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = shapely.make_valid(poly)
    return poly


def extract_obb_coords(item_dict):
    """Wyciąga współrzędne wielokąta OBB z obiektu COCO (obsługuje 'poly', 'segmentation' i 'bbox')."""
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

    raise ValueError(f"Obiekt nie zawiera poprawnych współrzędnych wielokąta OBB: {item_dict}")


# WCZYTYWANIE GROUND TRUTH
def load_gt_from_coco_json(gt_json_path, is_obb=False):
    """Wczytuje etykiety z pliku COCO JSON i buduje tablice geometrii dla każdego obrazu."""
    with open(gt_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    id_to_filename = {
        img["id"]: Path(img["file_name"]).stem for img in data.get("images", [])
    }
    cat_id_to_name = {
        cat["id"]: cat["name"] for cat in data.get("categories", [])
    }

    gt_by_image = defaultdict(lambda: {"polys": [], "cat_ids": []})
    for ann in data.get("annotations", []):
        if ann.get("iscrowd", 0) == 1:
            continue
        img_key = id_to_filename.get(ann["image_id"], str(ann["image_id"]))
        poly = coords_to_polygon(extract_obb_coords(ann)) if is_obb else hbb_to_polygon(ann["bbox"])

        if poly.is_empty or poly.area == 0:
            continue

        gt_by_image[img_key]["polys"].append(poly)
        gt_by_image[img_key]["cat_ids"].append(ann["category_id"])

    return gt_by_image, id_to_filename, cat_id_to_name


def load_gt_from_soda_a_txt(gt_dir_path):
    """Wczytuje etykiety zbioru SODA-A z plików tekstowych."""
    gt_by_image = defaultdict(lambda: {"polys": [], "cat_ids": []})
    gt_dir = Path(gt_dir_path)

    for txt_file in gt_dir.glob("*.txt"):
        img_key = txt_file.stem
        with open(txt_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 9:
                    continue
                coords = [float(x) for x in parts[:8]]
                cat_name = parts[8]
                if cat_name not in SODA_A_CLASS_TO_ID:
                    continue
                poly = coords_to_polygon(coords)
                if poly.is_empty or poly.area == 0:
                    continue
                gt_by_image[img_key]["polys"].append(poly)
                gt_by_image[img_key]["cat_ids"].append(SODA_A_CLASS_TO_ID[cat_name])

    cat_id_to_name = {v: k for k, v in SODA_A_CLASS_TO_ID.items()}
    return gt_by_image, {}, cat_id_to_name


# EWALUACJA Z WYKORZYSTANIEM STRtree
def evaluate_detections():
    t0 = time.time()
    gt_path_obj = Path(GT_PATH)
    is_obb = (DATASET_NAME == "soda_a")

    print("1/3 Wczytywanie GT...")
    if gt_path_obj.is_file() and gt_path_obj.suffix == ".json":
        gt_by_image, id_to_filename, cat_id_to_name = load_gt_from_coco_json(GT_PATH, is_obb=is_obb)
    elif gt_path_obj.is_dir():
        gt_by_image, id_to_filename, cat_id_to_name = load_gt_from_soda_a_txt(GT_PATH)
    else:
        raise ValueError(f"Nieprawidłowa ścieżka GT_PATH: {GT_PATH}")

    print(f"2/3 Wczytywanie i filtrowanie predykcji (conf >= {CONF_THRESHOLD})...")
    with open(PRED_PATH, "r", encoding="utf-8") as f:
        predictions = json.load(f)

    preds_by_image = defaultdict(lambda: {"polys": [], "cat_ids": [], "scores": []})
    for p in predictions:
        if p["score"] < CONF_THRESHOLD:
            continue

        raw_img_id = p["image_id"]
        if isinstance(raw_img_id, int) and raw_img_id in id_to_filename:
            img_key = id_to_filename[raw_img_id]
        else:
            img_key = Path(str(raw_img_id)).stem

        poly = coords_to_polygon(extract_obb_coords(p)) if is_obb else hbb_to_polygon(p["bbox"])
        if poly.is_empty or poly.area == 0:
            continue

        preds_by_image[img_key]["polys"].append(poly)
        preds_by_image[img_key]["cat_ids"].append(p["category_id"] + PRED_CATEGORY_ID_OFFSET)
        preds_by_image[img_key]["scores"].append(p["score"])

    print(f"    Gotowe w {time.time() - t0:.2f} s. Dopasowywanie obiektów za pomocą STRtree...")

    stats_per_class = defaultdict(lambda: {"gt": 0, "tp": 0, "fp": 0})
    for img_key, gt_data in gt_by_image.items():
        for cid in gt_data["cat_ids"]:
            stats_per_class[cid]["gt"] += 1

    all_image_keys = set(gt_by_image.keys()) | set(preds_by_image.keys())

    for img_key in all_image_keys:
        gt_data = gt_by_image.get(img_key)
        pred_data = preds_by_image.get(img_key)

        if not pred_data or len(pred_data["polys"]) == 0:
            continue

        pred_polys = np.array(pred_data["polys"], dtype=object)
        pred_cats = np.array(pred_data["cat_ids"], dtype=np.int32)
        pred_scores = np.array(pred_data["scores"], dtype=np.float32)

        # Sortowanie predykcji malejąco według pewności (score)
        order = np.argsort(-pred_scores)
        pred_polys = pred_polys[order]
        pred_cats = pred_cats[order]

        # Jeśli brak obiektów GT na obrazie -> wszystkie predykcje to FP
        if not gt_data or len(gt_data["polys"]) == 0:
            for cid in pred_cats:
                stats_per_class[int(cid)]["fp"] += 1
            continue

        gt_polys = np.array(gt_data["polys"], dtype=object)
        gt_cats = np.array(gt_data["cat_ids"], dtype=np.int32)
        gt_areas = shapely.area(gt_polys)
        pred_areas = shapely.area(pred_polys)

        # Budowa indeksu przestrzennego R-tree i zapytanie o wszystkie przecięcia naraz
        tree = STRtree(gt_polys)
        p_idx, g_idx = tree.query(pred_polys, predicate="intersects")

        # Dopasowanie predykcji do GT (w kolejności malejącego score)
        gt_matched = np.zeros(len(gt_polys), dtype=bool)
        candidate_map = defaultdict(list)

        if len(p_idx) > 0:
            # Filtrujemy od razu pary o niezgodnej klasie
            same_class_mask = (pred_cats[p_idx] == gt_cats[g_idx])
            p_idx = p_idx[same_class_mask]
            g_idx = g_idx[same_class_mask]

            if len(p_idx) > 0:
                # Wektoryzowane obliczanie pola przecięcia oraz IoU w C dla wszystkich kolidujących par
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

    total_gt = sum(s["gt"] for s in stats_per_class.values())
    total_tp = sum(s["tp"] for s in stats_per_class.values())
    total_fn = total_gt - total_tp
    total_fp = sum(s["fp"] for s in stats_per_class.values())

    print(f"\n=== WYNIKI ({DATASET_NAME.upper()} | conf >= {CONF_THRESHOLD}, IoU >= {IOU_THRESHOLD}, offset = {PRED_CATEGORY_ID_OFFSET}) ===")
    print(f"Czas wykonania:              {time.time() - t0:.2f} s")
    print(f"Wszystkie obiekty GT:        {total_gt}")
    print(f"Poprawnie wykryte (TP):      {total_tp} ({total_tp / total_gt * 100:.2f}%)" if total_gt else "TP: 0")
    print(f"Pominięte obiekty (FN):      {total_fn} ({total_fn / total_gt * 100:.2f}%)" if total_gt else "FN: 0")
    print(f"Fałszywe detekcje (FP):      {total_fp}")
    print("-" * 68)
    print(f"{'Klasa':<20} | {'GT':>6} | {'Wykryte (TP)':>12} | {'Pominięte (FN)':>14} | {'Recall':>7}")
    print("-" * 68)

    for cat_id in sorted(stats_per_class.keys()):
        s = stats_per_class[cat_id]
        fn = s["gt"] - s["tp"]
        recall = (s["tp"] / s["gt"] * 100) if s["gt"] > 0 else 0.0
        name = cat_id_to_name.get(cat_id, f"ID_{cat_id}")
        print(f"{name:<20} | {s['gt']:>6} | {s['tp']:>12} | {fn:>14} | {recall:>6.1f}%")


if __name__ == "__main__":
    evaluate_detections()