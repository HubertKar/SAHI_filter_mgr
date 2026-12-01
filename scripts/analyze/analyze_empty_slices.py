import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image
from shapely.geometry import Polygon, box


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_slice_bboxes(
    image_height: int,
    image_width: int,
    slice_height: int = 640,
    slice_width: int = 640,
    overlap_height_ratio: float = 0.2,
    overlap_width_ratio: float = 0.2,
) -> List[List[int]]:
    """
    Implementacja podziału na kafelki z pliku slicing.py (SAHI)
    dla zadanych wymiarów slice_height x slice_width oraz współczynnika nakładania.
    Zwraca listę [xmin, ymin, xmax, ymax].
    """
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


def hbb_intersects_positive_area(
    obj_bbox: Tuple[float, float, float, float],
    slice_bbox: List[int],
) -> bool:
    """
    Sprawdza, czy prostokąt HBB (xmin, ymin, xmax, ymax) ma przecięcie
    o dodatnim polu (> 0) z prostokątem kafelka [s_xmin, s_ymin, s_xmax, s_ymax].
    Samo zetknięcie granic daje szerokość lub wysokość <= 0 i zwraca False.
    """
    ox1, oy1, ox2, oy2 = obj_bbox
    sx1, sy1, sx2, sy2 = slice_bbox

    inter_w = min(ox2, sx2) - max(ox1, sx1)
    inter_h = min(oy2, sy2) - max(oy1, sy1)
    return (inter_w > 0.0) and (inter_h > 0.0)


def load_visdrone_annotations(
    txt_path: Path,
) -> Tuple[List[Tuple[float, float, float, float]], List[Tuple[float, float, float, float]]]:
    """
    Wczytuje adnotacje VisDrone (.txt).
    Zwraca dwie listy ramek (xmin, ymin, xmax, ymax):
      1. oceniane obiekty (category_id in 1..10)
      2. obszary ignore (0) oraz others (11)
    """
    eval_boxes = []
    ignore_other_boxes = []

    if not txt_path.exists():
        raise FileNotFoundError(f"Brak pliku adnotacji VisDrone: {txt_path}")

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
            category_id = int(parts[5])

            if width <= 0 or height <= 0:
                continue

            bbox = (left, top, left + width, top + height)

            # W VisDrone: 0 = ignored regions, 1..10 = klasy oceniane, 11 = others
            if category_id in (0, 11):
                ignore_other_boxes.append(bbox)
            elif 1 <= category_id <= 10:
                eval_boxes.append(bbox)

    return eval_boxes, ignore_other_boxes


def load_soda_annotations(json_path: Path) -> Tuple[List[Polygon], List[Polygon]]:
    """
    Wczytuje adnotacje SODA-A (.json) w formacie OBB ('poly': [x1,y1,...,x4,y4]).
    Zwraca dwie listy wielokątów shapely:
      1. oceniane obiekty (category_id != 9)
      2. obszary ignore (category_id == 9)
    """
    eval_polys = []
    ignore_polys = []

    if not json_path.exists():
        raise FileNotFoundError(f"Brak pliku adnotacji SODA-A: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Ustalenie id klasy 'ignore' z sekcji categories (domyślnie 9)
    ignore_cat_ids = {
        cat["id"]
        for cat in data.get("categories", [])
        if str(cat.get("name", "")).lower() in ("ignore", "others")
    }
    if not ignore_cat_ids:
        ignore_cat_ids = {9}

    for ann in data.get("annotations", []):
        poly_coords = ann.get("poly", [])
        if len(poly_coords) != 8:
            continue

        pts = [
            (float(poly_coords[0]), float(poly_coords[1])),
            (float(poly_coords[2]), float(poly_coords[3])),
            (float(poly_coords[4]), float(poly_coords[5])),
            (float(poly_coords[6]), float(poly_coords[7])),
        ]
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.area <= 0:
            continue

        cat_id = int(ann.get("category_id", -1))
        if cat_id in ignore_cat_ids:
            ignore_polys.append(poly)
        else:
            eval_polys.append(poly)

    return eval_polys, ignore_polys


def analyze_dataset(
    images_dir: str,
    annotations_dir: str,
    dataset_type: str,
    slice_size: int = 640,
    overlap_ratio: float = 0.2,
) -> Dict[str, float]:
    """
    Analizuje zbiór zdjęć i adnotacji pod kątem liczby pustych kafelków w SAHI.

    Args:
        images_dir: Ścieżka do folderu ze zdjęciami.
        annotations_dir: Ścieżka do folderu z plikami adnotacji (.txt lub .json).
        dataset_type: 'visdrone' lub 'soda'.
        slice_size: Rozmiar kafelka (domyślnie 640).
        overlap_ratio: Współczynnik nakładania (domyślnie 0.2).
    """
    dataset_type = dataset_type.lower().strip()
    if dataset_type not in ("visdrone", "soda", "soda-a"):
        raise ValueError("Parametr dataset_type musi mieć wartość 'visdrone' lub 'soda'.")

    img_dir_path = Path(images_dir)
    ann_dir_path = Path(annotations_dir)

    image_files = sorted(
        p for p in img_dir_path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_files:
        raise RuntimeError(f"Nie znaleziono żadnych obrazów w folderze: {images_dir}")

    total_images = len(image_files)
    total_slices = 0

    # Kafelki bez ocenianych obiektów (wszystkie puste wg głównej definicji)
    empty_eval_slices = 0
    # Podział pustych kafelków na:
    strictly_empty_slices = 0       # brak jakichkolwiek ramek (ani ocenianych, ani ignore/others)
    only_ignore_other_slices = 0    # brak ocenianych obiektów, ale obecny obszar ignore/others
    # Dodatkowo: kafelki z ocenianymi obiektami, które zawierają też ignore/others
    eval_with_ignore_slices = 0

    for img_path in image_files:
        with Image.open(img_path) as img:
            img_width, img_height = img.size

        slice_bboxes = get_slice_bboxes(
            image_height=img_height,
            image_width=img_width,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap_ratio,
            overlap_width_ratio=overlap_ratio,
        )
        total_slices += len(slice_bboxes)

        if dataset_type == "visdrone":
            ann_path = ann_dir_path / f"{img_path.stem}.txt"
            eval_objs, ignore_objs = load_visdrone_annotations(ann_path)

            for sb in slice_bboxes:
                has_eval = any(hbb_intersects_positive_area(ob, sb) for ob in eval_objs)
                has_ign = any(hbb_intersects_positive_area(ig, sb) for ig in ignore_objs)

                if not has_eval:
                    empty_eval_slices += 1
                    if has_ign:
                        only_ignore_other_slices += 1
                    else:
                        strictly_empty_slices += 1
                elif has_ign:
                    eval_with_ignore_slices += 1

        else:  # SODA-A (OBB w JSON)
            ann_path = ann_dir_path / f"{img_path.stem}.json"
            eval_polys, ignore_polys = load_soda_annotations(ann_path)

            for sb in slice_bboxes:
                slice_poly = box(sb[0], sb[1], sb[2], sb[3])

                # Szybki pre-filtr po obwiedni (bounds) + dokładne pole przecięcia > 0
                has_eval = False
                for ep in eval_polys:
                    if hbb_intersects_positive_area(ep.bounds, sb):
                        if slice_poly.intersection(ep).area > 0.0:
                            has_eval = True
                            break

                has_ign = False
                for ip in ignore_polys:
                    if hbb_intersects_positive_area(ip.bounds, sb):
                        if slice_poly.intersection(ip).area > 0.0:
                            has_ign = True
                            break

                if not has_eval:
                    empty_eval_slices += 1
                    if has_ign:
                        only_ignore_other_slices += 1
                    else:
                        strictly_empty_slices += 1
                elif has_ign:
                    eval_with_ignore_slices += 1

    avg_slices_per_image = total_slices / total_images
    empty_eval_pct = (empty_eval_slices / total_slices) * 100.0
    strictly_empty_pct = (strictly_empty_slices / total_slices) * 100.0
    only_ignore_pct = (only_ignore_other_slices / total_slices) * 100.0

    print(f"=== Wyniki analizy ({dataset_type.upper()}) ===")
    print(f"Liczba zdjęć:                                      {total_images}")
    print(f"Całkowita liczba kafelków (640x640, overlap 0.2):  {total_slices}")
    print(f"Średnia liczba kafelków na zdjęcie:                {avg_slices_per_image:.2f}")
    print("-" * 65)
    print(f"Puste kafelki (brak ocenianych klas):              {empty_eval_slices} ({empty_eval_pct:.2f}%)")
    print(f"  ├─ Czyste tło (brak jakichkolwiek ramek GT):     {strictly_empty_slices} ({strictly_empty_pct:.2f}%)")
    print(f"  └─ Tylko obszary ignore / others:                {only_ignore_other_slices} ({only_ignore_pct:.2f}%)")
    print(f"Kafelki z ocenianymi klasami + ignore / others:    {eval_with_ignore_slices}")
    print()

    return {
        "total_images": total_images,
        "total_slices": total_slices,
        "avg_slices_per_image": avg_slices_per_image,
        "empty_eval_slices": empty_eval_slices,
        "empty_eval_pct": empty_eval_pct,
        "strictly_empty_slices": strictly_empty_slices,
        "strictly_empty_pct": strictly_empty_pct,
        "only_ignore_other_slices": only_ignore_other_slices,
        "only_ignore_pct": only_ignore_pct,
    }


if __name__ == "__main__":
    analyze_dataset(
        images_dir="/home/karolak/MGR/Modified_SAHI/datasets/SODA-A/images/val",
        annotations_dir="/home/karolak/MGR/Modified_SAHI/datasets/SODA-A/original_labels/val",
        dataset_type="soda",
    )