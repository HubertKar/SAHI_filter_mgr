import json
import os
from pathlib import Path

# Ścieżka bazowa do folderu z rozproszonymi adnotacjami SODA-A
# Powinna zawierać podkatalogi: train, val, test
BASE_DIR = Path("/home/karolak/MGR/Modified_SAHI/datasets/SODA-A")
ANNOTATIONS_DIR = BASE_DIR / "original_labels"
OUTPUT_DIR = BASE_DIR / "coco_labels"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]


def poly_to_bbox(poly):
    """Konwertuje punkty wielokąta OBB [x1, y1, ...] na COCO AABB [xmin, ymin, w, h]."""
    xs = poly[0::2]
    ys = poly[1::2]
    xmin = min(xs)
    ymin = min(ys)
    xmax = max(xs)
    ymax = max(ys)
    return [round(xmin, 2), round(ymin, 2), round(xmax - xmin, 2), round(ymax - ymin, 2)]


def merge_split_annotations(split_name):
    split_dir = ANNOTATIONS_DIR / split_name
    if not split_dir.exists():
        print(f"Pominięto {split_name}: folder {split_dir} nie istnieje.")
        return

    merged_data = {
        "images": [],
        "annotations": [],
        "categories": []
    }

    global_ann_id = 1
    seen_image_ids = set()
    categories_captured = False

    json_files = sorted(list(split_dir.glob("*.json")))
    print(f"Przetwarzanie {split_name}: znaleziono {len(json_files)} plików JSON...")

    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 1. Pobranie i walidacja kategorii (raz na cały split)
        if not categories_captured and "categories" in data:
            # Zachowujemy tylko rzeczywiste klasy obiektów (0..8) i pomijamy 'ignore'
            merged_data["categories"] = [
                c for c in data["categories"] 
                if c["id"] != 9 and c["name"].lower() != "ignore"
            ]
            categories_captured = True

        # 2. Pobranie informacji o obrazie
        img_info = data.get("images")
        if not img_info:
            continue

        image_id = img_info["id"]

        # Zabezpieczenie przed duplikatami id obrazów w ramach jednego splitu
        if image_id not in seen_image_ids:
            merged_data["images"].append({
                "id": image_id,
                "file_name": img_info.get("file_name", f"{image_id}.jpg"),
                "width": img_info.get("width"),
                "height": img_info.get("height")
            })
            seen_image_ids.add(image_id)

        # 3. Przetworzenie adnotacji
        for ann in data.get("annotations", []):
            category_id = ann.get("category_id")

            # Pomijamy adnotacje ignore (ID 9) oraz adnotacje z flagą ignore
            if category_id == 9 or ann.get("ignore", 0) != 0:
                continue

            poly = ann.get("poly", [])
            if not poly or len(poly) < 8:
                continue

            seg = [poly]
            bbox = poly_to_bbox(poly)

            # Bezpieczne wyznaczenie powierzchni (nawet jeśli ann["area"] to None)
            ann_area = ann.get("area")
            area_val = float(ann_area) if ann_area is not None else float(bbox[2] * bbox[3])

            new_ann = {
                "id": global_ann_id,
                "image_id": image_id,
                "category_id": category_id,
                "segmentation": seg,
                "poly": poly,
                "bbox": bbox,
                "area": area_val,
                "iscrowd": 0
            }

            merged_data["annotations"].append(new_ann)
            global_ann_id += 1

    out_file = OUTPUT_DIR / f"{split_name}.json"
    with open(out_file, "w", encoding="utf-8") as f_out:
        json.dump(merged_data, f_out)

    print(f"Zapisano {out_file}: {len(merged_data['images'])} obrazów, {len(merged_data['annotations'])} adnotacji.")


if __name__ == "__main__":
    for split in SPLITS:
        merge_split_annotations(split)