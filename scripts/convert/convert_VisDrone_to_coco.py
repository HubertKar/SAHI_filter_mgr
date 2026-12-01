import json
import os
from pathlib import Path
from PIL import Image

# Definicja 10 głównych klas VisDrone (od 1 do 10)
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

# Klasy ignorowane w oficjalnym formacie VisDrone
IGNORE_CLASSES = {0, 11}


def convert_raw_visdrone_to_coco(
    images_dir: str,
    labels_dir: str,
    output_json_path: str,
    use_iscrowd_for_ignore: bool = True,
):
    """Konwertuje surowe pliki adnotacji VisDrone (8 kolumn: x, y, w, h, score,

    cat, trunc, occ) do formatu COCO JSON.

    :param images_dir: Ścieżka do katalogu ze zdjęciami (.jpg, .png)
    :param labels_dir: Ścieżka do katalogu z surowymi plikami VisDrone (.txt)
    :param output_json_path: Ścieżka wyjściowa dla pliku COCO JSON
    :param use_iscrowd_for_ignore: Jeśli True, klasy 0 i 11 są dodawane z
    iscrowd=1 dla każdej z 10 klas. Jeśli False, są całkowicie pomijane.
    """
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)

    coco_data = {
        "info": {
            "description": "VisDrone Raw Annotations converted to COCO format",
            "version": "1.0",
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": cat_id, "name": name, "supercategory": "object"}
            for cat_id, name in VISDRONE_CLASSES.items()
        ],
    }

    annotation_id = 1
    image_id = 1

    label_files = sorted(list(labels_path.glob("*.txt")))
    print(
        f"Znaleziono {len(label_files)} surowych plików adnotacji VisDrone TXT."
    )

    for label_file in label_files:
        # Odnajdywanie odpowiadającego pliku obrazu (.jpg lub .png)
        img_name = label_file.stem + ".jpg"
        img_file = images_path / img_name

        if not img_file.exists():
            img_name = label_file.stem + ".png"
            img_file = images_path / img_name

        if not img_file.exists():
            print(f"Ostrzeżenie: Brak pliku obrazu dla {label_file.name}")
            continue

        # Pobranie wymiarów zdjęcia
        with Image.open(img_file) as img:
            img_w, img_h = img.size

        coco_data["images"].append(
            {
                "id": image_id,
                "file_name": img_name,
                "width": img_w,
                "height": img_h,
            }
        )

        with open(label_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue

            parts = [p.strip() for p in line.split(",") if p.strip()]
            # Obsługa separatora spacji lub przecinka
            if len(parts) < 8:
                parts = [p.strip() for p in line.split() if p.strip()]

            if len(parts) < 8:
                continue

            # Odczyt wartości bezwzględnych z surowego pliku VisDrone
            x = float(parts[0])
            y = float(parts[1])
            w = float(parts[2])
            h = float(parts[3])
            category_id = int(parts[5])

            if w <= 0 or h <= 0:
                continue

            # 1. Obsługa klas ignorowanych (0: ignored regions, 11: others)
            if category_id in IGNORE_CLASSES:
                if use_iscrowd_for_ignore:
                    # Powielenie obszaru dla każdej z 10 kategorii ocenianych z flaga iscrowd=1
                    for target_cat_id in VISDRONE_CLASSES.keys():
                        coco_data["annotations"].append(
                            {
                                "id": annotation_id,
                                "image_id": image_id,
                                "category_id": target_cat_id,
                                "bbox": [
                                    round(x, 2),
                                    round(y, 2),
                                    round(w, 2),
                                    round(h, 2),
                                ],
                                "area": round(w * h, 2),
                                "segmentation": [],
                                "iscrowd": 1,
                            }
                        )
                        annotation_id += 1

            # 2. Obsługa klas właściwych (1 do 10)
            elif category_id in VISDRONE_CLASSES:
                coco_data["annotations"].append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": category_id,
                        "bbox": [
                            round(x, 2),
                            round(y, 2),
                            round(w, 2),
                            round(h, 2),
                        ],
                        "area": round(w * h, 2),
                        "segmentation": [],
                        "iscrowd": 0,
                    }
                )
                annotation_id += 1

        image_id += 1

    # Zapis wyniku do pliku JSON
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(coco_data, f, indent=2)

    print(f"\n[Sukces] Zapisano plik COCO JSON w ścieżce: {output_json_path}")
    print(
        f"Liczba przeanalizowanych obrazów: {len(coco_data['images'])}, Łączna liczba wpisów adnotacji: {len(coco_data['annotations'])}"
    )


if __name__ == "__main__":
    IMAGES_DIR = (
        "/home/karolak/MGR/Modified_SAHI/datasets/VisDrone/images/train"
    )
    LABELS_DIR = (
        "/home/karolak/MGR/Modified_SAHI/datasets/VisDrone/original_annotations/original_annotations_train"
    )
    OUTPUT_JSON = "/home/karolak/MGR/Modified_SAHI/datasets/VisDrone/coco_annotations/train.json"

    USE_ISCROWD_FLAG = False

    convert_raw_visdrone_to_coco(
        images_dir=IMAGES_DIR,
        labels_dir=LABELS_DIR,
        output_json_path=OUTPUT_JSON,
        use_iscrowd_for_ignore=USE_ISCROWD_FLAG,
    )