import json
import shutil
import tempfile
from pathlib import Path
from ultralytics.data.converter import convert_coco

# Ścieżka do katalogu ze scalonymi plikami COCO JSON (train.json, val.json, test.json)
JSON_DIR = Path("/home/karolak/MGR/Modified_SAHI/datasets/SODA-A_sliced_640_0_2/coco_labels")

# Katalog, w którym mają zostać zapisane wynikowe etykiety YOLO (.txt)
OUTPUT_BASE_DIR = Path("/home/karolak/MGR/Modified_SAHI/datasets/SODA-A_sliced_640_0_2/labels")
OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val"]

def convert_split_with_shifted_categories(split_name: str):
    json_path = JSON_DIR / f"{split_name}.json"
    if not json_path.exists():
        print(f"Pominięto {split_name}: plik {json_path} nie istnieje.")
        return

    print(f"\n--- Przetwarzanie splitu: {split_name} ---")

    # 1. Otwieramy oryginalny plik JSON
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 2. Tworzymy tymczasowy katalog roboczy
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir_path = Path(temp_dir)
        temp_json_path = temp_dir_path / f"{split_name}.json"

        # Zwiększamy indeksy w 'categories' o 1
        if "categories" in data:
            for cat in data["categories"]:
                cat["id"] = int(cat["id"]) + 1

        # Zwiększamy category_id w 'annotations' o 1
        for ann in data.get("annotations", []):
            if "category_id" in ann:
                ann["category_id"] = int(ann["category_id"]) + 1

        # Zapisujemy tymczasowy plik JSON
        with open(temp_json_path, "w", encoding="utf-8") as f_out:
            json.dump(data, f_out)

        print(f"Utworzono tymczasowy JSON z przesuniętymi kategoriami (+1)")

        # 3. Wywołanie wbudowanej funkcji convert_coco
        convert_coco(
            labels_dir=str(temp_dir_path),
            save_dir=str(OUTPUT_BASE_DIR),
            use_segments=True,
            cls91to80=False,
        )

    # 4. Folder tymczasowy i plik w nim zawarty są automatycznie usuwane
    print(f"Zakończono konwersję {split_name} i usunięto pliki tymczasowe.")


def convert_without_shift(split_name: str):
    convert_coco(
        labels_dir=f"{JSON_DIR}/{split_name}.json",
        save_dir=str(OUTPUT_BASE_DIR),
        use_segments=True,   
        cls91to80=False       
    )

if __name__ == "__main__":

    shift_categories = True

    for split in SPLITS:
        if shift_categories:
            convert_split_with_shifted_categories(split)
        else:
            convert_without_shift(split)

    print(f"\nKonwersja zakończona. Wyniki zapisane w: {OUTPUT_BASE_DIR}")





