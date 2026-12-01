import os
import json
import csv
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from tqdm import tqdm
from shapely.geometry import Polygon, box
from sahi.utils.cv import read_image_as_pil

# ==============================================================================
# 1. KONFIGURACJA EKSPERYMENTU
# ==============================================================================
COCO_JSON_PATH = "/home/karolak/MGR/Modified_SAHI/datasets/VisDrone/coco_annotations/val_starting_1.json"   # Ścieżka do pliku COCO JSON
IMAGES_DIR = "/home/karolak/MGR/Modified_SAHI/datasets/VisDrone/images/val"                 # Folder ze zdjęciami
OUTPUT_DIR = "scripts/analiza_kafelkow_wyniki_VisDrone"        # Folder wyjściowy

# Parametry cięcia SAHI (identyczne jak w slicing.py)
SLICE_HEIGHT = 640
SLICE_WIDTH = 640
OVERLAP_HEIGHT_RATIO = 0.2
OVERLAP_WIDTH_RATIO = 0.2

# Nazwy klas ignorowanych przy ewaluacji
IGNORED_CLASS_NAMES = {"ignore", "others"}
# Opcjonalnie: jawna lista ID ocenianych klas (ustaw None, aby użyć wszystkich poza IGNORED_CLASS_NAMES)
EVALUATED_CATEGORY_IDS = None

# Konfiguracja 3 filtrów do przetestowania (parametry identyczne jak w common_uttils)
FILTERS_CONFIG = {
    # "variance": {
    #     "filtr_type": "variance",
    #     "variance_threshold": 200,
    # },
    # "sobel": {
    #     "filtr_type": "sobel",
    #     "ksize": 3,
    #     "sobel_threshold": 150,
    #     "edges_threshold": 10000,
    # },
    # "laplacian": {
    #     "filtr_type": "laplacian",
    #     "ksize": 3,
    #     "laplacian_threshold": 100,
    #     "edges_threshold": 15000,
    # },

    "laplacian": {
        "filtr_type": "laplacian",
        "ksize": 3,
        "laplacian_threshold": 50,
        "edges_threshold": 30000,
    },

    "sobel": {
        "filtr_type": "sobel",
        "ksize": 3,
        "sobel_threshold": 150,
        "edges_threshold": 20000,
    },

    "variance": {
        "filtr_type": "variance",
        "variance_threshold": 1000,
    },
}

# Limit zapisywanych obrazów błędnych per kategoria (ustaw None, aby zapisać wszystkie)
MAX_SAVED_ERROR_IMAGES = 500


# ==============================================================================
# 2. FUNKCJE ODWZOROWANE 1:1 Z SLICING.PY
# ==============================================================================
def get_slice_bboxes(
    image_height: int,
    image_width: int,
    slice_height: int = 640,
    slice_width: int = 640,
    overlap_height_ratio: float = 0.2,
    overlap_width_ratio: float = 0.2,
):
    """Dokładna kopia funkcji get_slice_bboxes z slicing.py."""
    slice_bboxes = []
    y_max = y_min = 0

    y_overlap = int(overlap_height_ratio * slice_height)
    x_overlap = int(overlap_width_ratio * slice_width)

    while y_max < image_height:
        x_min = x_max = 0
        y_max = y_min + slice_height
        while x_max < image_width:
            x_max = x_min + slice_width
            if y_max > image_height or x_max > image_width:
                xmax = min(image_width, x_max)
                ymax = min(image_height, y_max)
                xmin = max(0, xmax - slice_width)
                ymin = max(0, ymax - slice_height)
                slice_bboxes.append([xmin, ymin, xmax, ymax])
            else:
                slice_bboxes.append([x_min, y_min, x_max, y_max])
            x_min = x_max - x_overlap
        y_min = y_max - y_overlap
    return slice_bboxes


def evaluate_filter(image_pil_slice: np.ndarray, cfg: dict):
    """Dokładne odwzorowanie logiki filtrowania z slice_image() w slicing.py."""
    if isinstance(image_pil_slice, np.ndarray):
        gray = (
            cv2.cvtColor(image_pil_slice, cv2.COLOR_BGR2GRAY)
            if len(image_pil_slice.shape) == 3
            else image_pil_slice
        )
    else:
        gray = np.array(image_pil_slice.convert("L"))

    ftype = cfg["filtr_type"]
    keep_slice = True

    if ftype == "sobel":
        ksize = cfg.get("ksize", 3)
        sobel_threshold = cfg["sobel_threshold"]
        edges_threshold = cfg["edges_threshold"]

        sobel_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=ksize)
        sobel_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=ksize)

        abs_sobel_x = cv2.convertScaleAbs(sobel_x)
        abs_sobel_y = cv2.convertScaleAbs(sobel_y)
        magnitude = cv2.add(abs_sobel_x, abs_sobel_y)

        _, edges = cv2.threshold(magnitude, sobel_threshold, 255, cv2.THRESH_BINARY)
        metric_val = int(cv2.countNonZero(edges))
        threshold_val = edges_threshold
        if metric_val < threshold_val:
            keep_slice = False

    elif ftype == "laplacian":
        ksize = cfg.get("ksize", 3)
        laplacian_threshold = cfg["laplacian_threshold"]
        edges_threshold = cfg["edges_threshold"]

        laplacian = cv2.Laplacian(gray, cv2.CV_16S, ksize=ksize)
        abs_laplacian = cv2.convertScaleAbs(laplacian)

        _, edges = cv2.threshold(abs_laplacian, laplacian_threshold, 255, cv2.THRESH_BINARY)
        metric_val = int(cv2.countNonZero(edges))
        threshold_val = edges_threshold
        if metric_val < threshold_val:
            keep_slice = False

    elif ftype == "variance":
        variance_threshold = cfg["variance_threshold"]
        _, stddev = cv2.meanStdDev(gray)
        metric_val = round(float(stddev[0][0]) ** 2, 4)
        threshold_val = variance_threshold
        if metric_val < threshold_val:
            keep_slice = False

    else:
        raise ValueError(f"Nieznany typ filtra: {ftype}")

    return keep_slice, metric_val, threshold_val


# ==============================================================================
# 3. ANALIZA POKRYCIA OBIEKTÓW GROUND TRUTH (OBB / HBB) W KAFELKU
# ==============================================================================
CAT_EMPTY = "Puste (0% pokrycia)"
CAT_ALMOST_EMPTY = "Prawie puste (tylko skrawki < 10%)"
CAT_PARTIAL = "Istotne fragmenty (10% - 50%)"
CAT_FULL = "Pełne obiekty (>= 50% obiektu)"

ORDERED_CATEGORIES = [CAT_EMPTY, CAT_ALMOST_EMPTY, CAT_PARTIAL, CAT_FULL]


def annotation_to_polygon(ann: dict):
    """
    Konwertuje adnotację COCO do wielokąta shapely (OBB jeśli dostępne 'poly' lub 'segmentation',
    w przeciwnym razie HBB z 'bbox') — zgodne z analyze_tile_coverage.py.
    """
    coords = ann.get("poly", [])
    if not coords:
        seg = ann.get("segmentation", [])
        if isinstance(seg, list) and len(seg) > 0 and isinstance(seg[0], list) and len(seg[0]) == 8:
            coords = seg[0]

    if len(coords) == 8:
        pts = [
            (float(coords[0]), float(coords[1])),
            (float(coords[2]), float(coords[3])),
            (float(coords[4]), float(coords[5])),
            (float(coords[6]), float(coords[7])),
        ]
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty and poly.area > 0:
            return poly

    bbox = ann.get("bbox", [])
    if bbox and len(bbox) == 4:
        x, y, w, h = bbox
        if w > 0 and h > 0:
            return box(float(x), float(y), float(x + w), float(y + h))

    return None


def analyze_slice_gt(eval_objects: list, slice_bbox: list):
    """
    Oblicza dokładne pokrycie obiektów (OBB lub HBB) w obrębie kafelka — 1:1 jak w analyze_tile_coverage.py.
    """
    sx1, sy1, sx2, sy2 = slice_bbox
    slice_poly = box(sx1, sy1, sx2, sy2)

    max_ratio = 0.0
    local_objects = []

    for obj in eval_objects:
        obj_poly = obj["poly"]
        ox1, oy1, ox2, oy2 = obj_poly.bounds

        # Szybkie odrzucenie po obwiedni (identyczne jak w analyze_tile_coverage.py)
        if min(ox2, sx2) <= max(ox1, sx1) or min(oy2, sy2) <= max(oy1, sy1):
            continue

        inter = slice_poly.intersection(obj_poly)
        if inter.is_empty or inter.area <= 0.0:
            continue

        ratio = inter.area / obj_poly.area
        if ratio > max_ratio:
            max_ratio = ratio

        # Współrzędne lokalne przyciętego wielokąta do wizualizacji
        if inter.geom_type == "Polygon":
            ext_coords = list(inter.exterior.coords)
        else:
            # W przypadku MultiPolygon bierzemy największy fragment
            largest = max(inter.geoms, key=lambda g: g.area)
            ext_coords = list(largest.exterior.coords)

        local_pts = [[int(round(px - sx1)), int(round(py - sy1))] for px, py in ext_coords]
        local_objects.append({
            "pts_local": local_pts,
            "ratio": ratio,
            "category_id": obj["category_id"],
        })

    if len(local_objects) == 0 or max_ratio == 0.0:
        category = CAT_EMPTY
    elif max_ratio < 0.10:
        category = CAT_ALMOST_EMPTY
    elif max_ratio < 0.50:
        category = CAT_PARTIAL
    else:
        category = CAT_FULL

    return category, max_ratio, local_objects


def save_error_tile(
    slice_rgb: np.ndarray,
    local_objects: list,
    out_path: Path,
    draw_gt: bool = True,
):
    """Zapisuje kafelek z opcjonalnie naniesionymi dokładnymi wielokątami OBB/HBB."""
    img_bgr = cv2.cvtColor(slice_rgb, cv2.COLOR_RGB2BGR)
    if draw_gt and local_objects:
        for obj in local_objects:
            pts = np.array(obj["pts_local"], dtype=np.int32).reshape((-1, 1, 2))
            ratio = obj["ratio"]
            if ratio >= 0.50:
                color = (0, 255, 0)      # zielony >= 50%
            elif ratio >= 0.10:
                color = (0, 165, 255)    # pomarańczowy 10-50%
            else:
                color = (0, 255, 255)    # żółty < 10%
            cv2.polylines(img_bgr, [pts], isClosed=True, color=color, thickness=2)
            tx, ty = obj["pts_local"][0]
            cv2.putText(
                img_bgr,
                f"{ratio*100:.0f}%",
                (max(0, tx), max(12, ty - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
            )
    cv2.imwrite(str(out_path), img_bgr)


def _write_csv(path: Path, rows: list):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


# ==============================================================================
# 4. GŁÓWNA PĘTLA ANALITYCZNA
# ==============================================================================
def main():
    out_root = Path(OUTPUT_DIR)
    out_root.mkdir(parents=True, exist_ok=True)

    with open(COCO_JSON_PATH, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    # Automatyczne wykrycie klas ignorowanych po nazwie (zgodne z analyze_tile_coverage.py)
    ignore_cat_ids = {
        int(cat["id"])
        for cat in coco_data.get("categories", [])
        if str(cat.get("name", "")).lower() in IGNORED_CLASS_NAMES
    }

    objs_by_img = defaultdict(list)
    for ann in coco_data.get("annotations", []):
        if ann.get("iscrowd", 0) == 1:
            continue
        cat_id = int(ann.get("category_id", -1))
        if cat_id in ignore_cat_ids:
            continue
        if EVALUATED_CATEGORY_IDS is not None and cat_id not in EVALUATED_CATEGORY_IDS:
            continue

        poly = annotation_to_polygon(ann)
        if poly is not None:
            objs_by_img[ann["image_id"]].append({"poly": poly, "category_id": cat_id})

    images_info = coco_data.get("images", [])

    stats = {
        fname: {cat: {"total": 0, "kept": 0, "rejected": 0} for cat in ORDERED_CATEGORIES}
        for fname in FILTERS_CONFIG
    }
    error_logs = {
        fname: {"blednie_odrzucone": [], "blednie_pozostawione": []}
        for fname in FILTERS_CONFIG
    }
    all_records = {fname: [] for fname in FILTERS_CONFIG}

    for fname in FILTERS_CONFIG:
        (out_root / fname / "blednie_odrzucone").mkdir(parents=True, exist_ok=True)
        (out_root / fname / "blednie_pozostawione").mkdir(parents=True, exist_ok=True)

    print(f"Rozpoczynam analizę {len(images_info)} obrazów dla filtrów: {list(FILTERS_CONFIG.keys())}...")
    if ignore_cat_ids:
        print(f"Ignorowane ID klas (na podstawie nazwy): {ignore_cat_ids}")

    for img_meta in tqdm(images_info):
        img_id = img_meta["id"]
        file_name = img_meta["file_name"]
        img_path = os.path.join(IMAGES_DIR, file_name)

        if not os.path.exists(img_path):
            print(f"[UWAGA] Brak pliku obrazu: {img_path}")
            continue

        image_pil = read_image_as_pil(img_path)
        image_width, image_height = image_pil.size
        image_arr = np.asarray(image_pil)

        slice_bboxes = get_slice_bboxes(
            image_height=image_height,
            image_width=image_width,
            slice_height=SLICE_HEIGHT,
            slice_width=SLICE_WIDTH,
            overlap_height_ratio=OVERLAP_HEIGHT_RATIO,
            overlap_width_ratio=OVERLAP_WIDTH_RATIO,
        )

        img_objs = objs_by_img[img_id]
        stem = Path(file_name).stem

        for slice_bbox in slice_bboxes:
            tlx, tly, brx, bry = slice_bbox
            slice_arr = image_arr[tly:bry, tlx:brx]
            slice_tag = f"{stem}_{tlx}_{tly}_{brx}_{bry}"

            category, max_ratio, local_objects = analyze_slice_gt(img_objs, slice_bbox)

            for fname, fcfg in FILTERS_CONFIG.items():
                keep_slice, metric_val, threshold_val = evaluate_filter(slice_arr, fcfg)

                stats[fname][category]["total"] += 1
                if keep_slice:
                    stats[fname][category]["kept"] += 1
                else:
                    stats[fname][category]["rejected"] += 1

                record = {
                    "slice_name": f"{slice_tag}.png",
                    "source_image": file_name,
                    "bbox": f"{tlx}_{tly}_{brx}_{bry}",
                    "category": category,
                    "max_obj_coverage": round(max_ratio, 4),
                    "num_objects": len(local_objects),
                    "decision": "ZACHOWANY" if keep_slice else "ODRZUCONY",
                    "metric_value": metric_val,
                    "threshold": threshold_val,
                }
                all_records[fname].append(record)

                # 1. Błędnie odrzucone: filtr odrzucił kafelek z pełnym obiektem (>=50%) lub istotnym fragmentem (10-50%)
                if not keep_slice and category in (CAT_FULL, CAT_PARTIAL):
                    err_list = error_logs[fname]["blednie_odrzucone"]
                    err_list.append(record)
                    if MAX_SAVED_ERROR_IMAGES is None or len(err_list) <= MAX_SAVED_ERROR_IMAGES:
                        out_img = out_root / fname / "blednie_odrzucone" / f"{slice_tag}_val_{metric_val}.png"
                        save_error_tile(slice_arr, local_objects, out_img, draw_gt=True)

                # 2. Błędnie pozostawione: filtr przepuścił pusty kafelek (0% pokrycia)
                elif keep_slice and category == CAT_EMPTY:
                    err_list = error_logs[fname]["blednie_pozostawione"]
                    err_list.append(record)
                    if MAX_SAVED_ERROR_IMAGES is None or len(err_list) <= MAX_SAVED_ERROR_IMAGES:
                        out_img = out_root / fname / "blednie_pozostawione" / f"{slice_tag}_val_{metric_val}.png"
                        save_error_tile(slice_arr, [], out_img, draw_gt=False)

    # ==========================================================================
    # 5. ZAPIS RAPORTÓW CSV I WYŚWIETLENIE PODSUMOWANIA W KONSOLI
    # ==========================================================================
    for fname in FILTERS_CONFIG:
        f_dir = out_root / fname

        _write_csv(f_dir / "wszystkie_kafelki.csv", all_records[fname])
        _write_csv(f_dir / "blednie_odrzucone" / "metryki_blednie_odrzuconych.csv", error_logs[fname]["blednie_odrzucone"])
        _write_csv(f_dir / "blednie_pozostawione" / "metryki_blednie_pozostawionych.csv", error_logs[fname]["blednie_pozostawione"])

        total_all = sum(stats[fname][c]["total"] for c in ORDERED_CATEGORIES)
        rej_all = sum(stats[fname][c]["rejected"] for c in ORDERED_CATEGORIES)
        kept_all = sum(stats[fname][c]["kept"] for c in ORDERED_CATEGORIES)
        pct_rej_all = (rej_all / total_all * 100) if total_all else 0.0

        empty_tot = stats[fname][CAT_EMPTY]["total"]
        empty_rej = stats[fname][CAT_EMPTY]["rejected"]
        empty_kept = stats[fname][CAT_EMPTY]["kept"]
        pct_empty_rej = (empty_rej / empty_tot * 100) if empty_tot else 0.0
        pct_empty_kept = (empty_kept / empty_tot * 100) if empty_tot else 0.0

        print("\n" + "=" * 82)
        print(f"PODSUMOWANIE DLA FILTRA: {fname.upper()}")
        print(f"Wszystkie kafelki: {total_all} | Odrzucone: {rej_all} ({pct_rej_all:.2f}%) | Zachowane: {kept_all}")
        print(f"Puste kafelki (0%): {empty_tot} | Odrzucone: {empty_rej} ({pct_empty_rej:.2f}%) | Pozostałe: {empty_kept} ({pct_empty_kept:.2f}%)")
        print("-" * 82)
        print(f"{'Kategoria kafelka':<38} | {'Razem':>8} | {'Zachowane':>10} | {'Odrzucone':>10} | {'% odrz.':>8}")
        print("-" * 82)
        for cat in ORDERED_CATEGORIES:
            tot = stats[fname][cat]["total"]
            kept = stats[fname][cat]["kept"]
            rej = stats[fname][cat]["rejected"]
            pct = (rej / tot * 100) if tot > 0 else 0.0
            print(f"{cat:<38} | {tot:>8} | {kept:>10} | {rej:>10} | {pct:>7.2f}%")
        print("=" * 82)


if __name__ == "__main__":
    main()