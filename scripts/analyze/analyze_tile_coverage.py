import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_slice_bboxes(
    image_height: int,
    image_width: int,
    slice_height: int = 640,
    slice_width: int = 640,
    overlap_height_ratio: float = 0.2,
    overlap_width_ratio: float = 0.2,
) -> List[List[int]]:
    """Dokładny algorytm generowania współrzędnych kafelków z slicing.py (SAHI)."""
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


def load_visdrone_eval_polygons(txt_path: Path) -> List[Polygon]:
    """Wczytuje oceniane klasy (1..10) ze zbioru VisDrone jako wielokąty shapely."""
    polys = []
    if not txt_path.exists():
        raise FileNotFoundError(f"Brak pliku adnotacji: {txt_path}")

    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rstrip(",").split(",")
            if len(parts) < 6:
                continue

            left = float(parts[0])
            top = float(parts[1])
            width = float(parts[2])
            height = float(parts[3])
            cat_id = int(parts[5])

            if width <= 0 or height <= 0 or not (1 <= cat_id <= 10):
                continue

            polys.append(box(left, top, left + width, top + height))
    return polys


def load_soda_eval_polygons(json_path: Path) -> List[Polygon]:
    """Wczytuje oceniane klasy (z pominięciem 'ignore') ze zbioru SODA-A jako wielokąty OBB."""
    polys = []
    if not json_path.exists():
        raise FileNotFoundError(f"Brak pliku adnotacji: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ignore_cat_ids = {
        cat["id"]
        for cat in data.get("categories", [])
        if str(cat.get("name", "")).lower() in ("ignore", "others")
    }
    if not ignore_cat_ids:
        ignore_cat_ids = {9}

    for ann in data.get("annotations", []):
        cat_id = int(ann.get("category_id", -1))
        if cat_id in ignore_cat_ids:
            continue

        coords = ann.get("poly", [])
        if len(coords) != 8:
            continue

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
            polys.append(poly)

    return polys


def analyze_coverage_and_truncation(
    images_dir: str,
    annotations_dir: str,
    dataset_type: str,
    slice_size: int = 640,
    overlap_ratio: float = 0.2,
    full_obj_threshold: float = 0.50,
    min_fragment_threshold: float = 0.10,
) -> Dict:
    dataset_type = dataset_type.lower().strip()
    img_dir = Path(images_dir)
    ann_dir = Path(annotations_dir)

    image_files = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_files:
        raise RuntimeError(f"Brak obrazów w katalogu: {images_dir}")

    total_slices = 0
    empty_slices = 0

    tile_coverages: List[float] = []
    tile_max_retentions: List[float] = []

    tiles_with_intact_obj = 0
    tiles_only_medium_frag = 0
    tiles_only_tiny_sliver = 0

    all_object_retentions: List[float] = []

    for img_path in image_files:
        with Image.open(img_path) as img:
            w, h = img.size

        slice_bboxes = get_slice_bboxes(
            image_height=h,
            image_width=w,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap_ratio,
            overlap_width_ratio=overlap_ratio,
        )
        total_slices += len(slice_bboxes)

        if dataset_type == "visdrone":
            eval_polys = load_visdrone_eval_polygons(ann_dir / f"{img_path.stem}.txt")
        else:
            eval_polys = load_soda_eval_polygons(ann_dir / f"{img_path.stem}.json")

        for sb in slice_bboxes:
            sx1, sy1, sx2, sy2 = sb
            slice_poly = box(sx1, sy1, sx2, sy2)
            slice_area = slice_poly.area  # 409600.0

            clipped_polys: List[Polygon] = []
            retentions_in_slice: List[float] = []

            for obj_poly in eval_polys:
                ox1, oy1, ox2, oy2 = obj_poly.bounds
                if min(ox2, sx2) <= max(ox1, sx1) or min(oy2, sy2) <= max(oy1, sy1):
                    continue

                inter = slice_poly.intersection(obj_poly)
                if inter.is_empty or inter.area <= 0.0:
                    continue

                clipped_polys.append(inter)
                retention = inter.area / obj_poly.area
                retentions_in_slice.append(retention)
                all_object_retentions.append(retention)

            if not clipped_polys:
                empty_slices += 1
                continue

            merged_gt = unary_union(clipped_polys)
            coverage_ratio = merged_gt.area / slice_area
            max_retention = max(retentions_in_slice)

            tile_coverages.append(coverage_ratio)
            tile_max_retentions.append(max_retention)

            if max_retention >= full_obj_threshold:
                tiles_with_intact_obj += 1
            elif max_retention >= min_fragment_threshold:
                tiles_only_medium_frag += 1
            else:
                tiles_only_tiny_sliver += 1

    non_empty_slices = len(tile_coverages)
    cov_arr = np.array(tile_coverages) * 100.0
    max_ret_arr = np.array(tile_max_retentions)
    ret_arr = np.array(all_object_retentions) * 100.0

    # Zagęszczone podzakresy w dolnej części skali (0,0% - 0,5%)
    bins = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.01]
    bin_labels = [
        "(0,00%; 0,01%)",
        "[0,01%; 0,05%)",
        "[0,05%; 0,10%)",
        "[0,10%; 0,25%)",
        "[0,25%; 0,50%)",
        "[0,50%; 1,00%)",
        "[1,00%; 2,00%)",
        "[2,00%; 5,00%)",
        "[5,00%; 10,00%)",
        "[10,00%; 25,00%)",
        "[25,00%; 50,00%)",
        "[50,00%; 100,00%]",
    ]

    print(f"=========================================================================================")
    print(f"ANALIZA POKRYCIA KAFELKÓW I UCIĘĆ OBIEKTÓW: {dataset_type.upper()}")
    print(f"=========================================================================================")
    print(f"Liczba wszystkich kafelków:              {total_slices}")
    print(f"Kafelki puste (0% pokrycia):             {empty_slices} ({empty_slices / total_slices * 100:.2f}%)")
    print(f"Kafelki niepuste (>0% pokrycia):         {non_empty_slices} ({non_empty_slices / total_slices * 100:.2f}%)")
    print()

    print("--- 1. Statystyki pokrycia powierzchni dla kafelków niepustych ---")
    print(f"Średnie pokrycie kafelka:                {np.mean(cov_arr):.2f}%")
    print(f"Mediana pokrycia kafelka:                {np.median(cov_arr):.2f}%")
    print(f"Percentyle (P10 / P25 / P75 / P90):      "
          f"{np.percentile(cov_arr, 10):.3f}% / {np.percentile(cov_arr, 25):.3f}% / "
          f"{np.percentile(cov_arr, 75):.2f}% / {np.percentile(cov_arr, 90):.2f}%")
    print()

    print("--- 2. Rozkład udziału powierzchni kafelka pokrytej obiektami GT (z podziałem na strukturę) ---")
    print(f"{'Przedział pokrycia':<19} | {'Liczba':>6} | {'% niepustych':>12} | {'% całości':>9} | "
          f"{'Pełne (>=50%)':>13} | {'Fragm. (10-50%)':>15} | {'Skrawki (<10%)':>14}")
    print("-" * 102)

    for i in range(len(bin_labels)):
        low, high = bins[i], bins[i + 1]
        if i == 0:
            mask = (cov_arr > low) & (cov_arr < high)
        elif i == len(bin_labels) - 1:
            mask = (cov_arr >= low) & (cov_arr <= high)
        else:
            mask = (cov_arr >= low) & (cov_arr < high)

        count = int(np.sum(mask))
        pct_non_empty = (count / non_empty_slices) * 100.0
        pct_all = (count / total_slices) * 100.0

        sub_ret = max_ret_arr[mask]
        n_intact = int(np.sum(sub_ret >= full_obj_threshold))
        n_frag = int(np.sum((sub_ret >= min_fragment_threshold) & (sub_ret < full_obj_threshold)))
        n_sliver = int(np.sum(sub_ret < min_fragment_threshold))

        print(f"{bin_labels[i]:<19} | {count:>6} | {pct_non_empty:>11.2f}% | {pct_all:>8.2f}% | "
              f"{n_intact:>13} | {n_frag:>15} | {n_sliver:>14}")
    print()

    print("--- 3. Podsumowanie kafelków niepustych wg zachowania obiektów wewnątrz ---")
    print(f"  A) Zawiera pełny/zachowany obiekt (>=50% obiektu):  "
          f"{tiles_with_intact_obj:>6} ({tiles_with_intact_obj / non_empty_slices * 100:.2f}% niepustych)")
    print(f"  B) Tylko istotne fragmenty (10%–50% obiektu):       "
          f"{tiles_only_medium_frag:>6} ({tiles_only_medium_frag / non_empty_slices * 100:.2f}% niepustych)")
    print(f"  C) Tylko śladowe skrawki (<10% obiektu):            "
          f"{tiles_only_tiny_sliver:>6} ({tiles_only_tiny_sliver / non_empty_slices * 100:.2f}% niepustych | "
          f"{tiles_only_tiny_sliver / total_slices * 100:.2f}% wszystkich)")
    print()

    print("--- 4. Statystyki pojedynczych wystąpień obiektów w kafelkach ---")
    intact_instances = int(np.sum(ret_arr == 100.0))
    ge50_instances = int(np.sum(ret_arr >= 50.0))
    lt10_instances = int(np.sum(ret_arr < 10.0))
    total_instances = len(ret_arr)
    print(f"  Łączna liczba przecięć obiekt-kafelek: {total_instances}")
    print(f"  Obiekty w 100% wewnątrz kafelka:       {intact_instances} ({intact_instances / total_instances * 100:.2f}%)")
    print(f"  Obiekty zachowane w >= 50%:            {ge50_instances} ({ge50_instances / total_instances * 100:.2f}%)")
    print(f"  Śladowe skrawki (< 10% obiektu):       {lt10_instances} ({lt10_instances / total_instances * 100:.2f}%)")
    print()

if __name__ == "__main__":
    analyze_coverage_and_truncation(
        images_dir="/home/karolak/MGR/Modified_SAHI/datasets/SODA-A/images/val",
        annotations_dir="/home/karolak/MGR/Modified_SAHI/datasets/SODA-A/original_labels/val",
        dataset_type="soda",
    )