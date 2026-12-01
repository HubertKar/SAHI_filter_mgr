import time
import json
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# -------------------  ŚCIEŻKI I KONFIGURACJA --------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Ścieżka do modelu wytrenowanego na VisDrone
MODEL_PATH = "/home/karolak/MGR/Modified_SAHI/models/yolo26s_VisDrone_sliced_640/best.pt"
model = YOLO(MODEL_PATH).to(device)

# Ścieżka do katalogu ze zdjęciami val oraz pliku wynikowego JSON
VAL_IMAGES_DIR = ("/home/karolak/MGR/Modified_SAHI/datasets/VisDrone/images/val")
OUTPUT_JSON_PATH = ("/home/karolak/MGR/Modified_SAHI/runs/predictions/GOIS/new_gois_results.json")
VAL_ANNOTATIONS_JSON = "/home/karolak/MGR/Modified_SAHI/datasets/VisDrone/coco_annotations/val_with_iscrowd.json"  # Plik GT COCO

# Kategorie VisDrone (0-indexed dla YOLO)
VISDRONE_CLASSES = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motorcycle",
}
VALID_CLASS_IDS = set(VISDRONE_CLASSES.keys())


def slice_image(img, slice_size, overlap):
    """
    Splits the image into patches with a given slice_size and overlap ratio.
    Overlap helps mitigate boundary artifacts (objects on edges).
    """
    h, w, _ = img.shape
    step = int(slice_size * (1 - overlap))
    patch_list = []
    for y in range(0, h, step):
        for x in range(0, w, step):
            x2 = min(x + slice_size, w)
            y2 = min(y + slice_size, h)
            patch_img = img[y:y2, x:x2]
            patch_list.append(((x, y, x2, y2), patch_img))
    return patch_list


def filter_and_append(boxes_out, boxes_in, offset=(0,0)):
    """
    - Filters out classes not in COCO_TO_VISDRONE.
    - Maps slice coords => global coords if offset is given.
    - Appends to boxes_out:  [x1,y1,x2,y2,conf,cls_id].
    """
    ox, oy = offset
    for box in boxes_in.boxes:
        cls_id = int(box.cls[0].item())
        if cls_id not in VALID_CLASS_IDS:
            continue
        xyxy = box.xyxy[0].cpu().numpy()
        conf  = float(box.conf[0].item())
        # shift coords if needed
        xyxy[0] += ox
        xyxy[1] += oy
        xyxy[2] += ox
        xyxy[3] += oy
        boxes_out.append([xyxy[0], xyxy[1], xyxy[2], xyxy[3], conf, cls_id])


def nms_merge(all_boxes, iou_thres=0.4):
    """Converts [x1,y1,x2,y2,conf,cls] => CV2 format => runs NMSBoxes => merges duplicates."""
    if not all_boxes:
        return []
    arr = np.array(all_boxes)  # Nx6
    xyxy = arr[:, :4]
    scores=arr[:, 4]

    # Convert to [x,y,w,h]
    wh = xyxy[:, 2:4] - xyxy[:, 0:2]
    x  = xyxy[:, 0]
    y  = xyxy[:, 1]
    w  = wh[:, 0]
    h  = wh[:, 1]

    bboxes = np.stack([x, y, w, h], axis=-1).astype(float).tolist()
    scores_list = scores.tolist()
    idxs = cv2.dnn.NMSBoxes(
        bboxes=bboxes, scores=scores_list,
        score_threshold=0.0,
        nms_threshold=iou_thres
    )
    final = []
    if len(idxs) > 0:
        idxs = idxs.flatten()
        for i in idxs:
            final.append(all_boxes[i])
    return final


# -------------- TWO-STAGE GOIS (COARSE + FINE) ---------------------------
def gois_coarse_fine_detection(full_img):
    """1) COARSE DETECTION

    - Large slices => quickly find broad ROIs => gather bounding boxes
    - Confidence: lower => we don't miss objects

    2) FINE DETECTION
    - For each bounding box from Coarse, expand region + do smaller slicing
    - Confidence: possibly higher => fewer false positives
    - Overlap more aggressive => reduces boundary misses

    3) Merge all boxes => final NMS => final output
    """
    # Stage 1 (Coarse)
    coarse_slice_size = 640
    coarse_overlap = 0.25
    coarse_conf = 0.2  

    coarse_slices = slice_image(full_img, coarse_slice_size, coarse_overlap)
    coarse_boxes = []
    for (x1, y1, x2, y2), patch in coarse_slices:
        results = model.predict(patch, conf=coarse_conf, verbose=False)[0]
        filter_and_append(coarse_boxes, results, offset=(x1, y1))

    # Stage 1.5 => NMS on coarse boxes
    coarse_nms = nms_merge(coarse_boxes, iou_thres=0.5)

    # Stage 2 (Fine Slicing)
    fine_boxes_all = []
    fine_slice_size = 256
    fine_overlap = 0.5
    fine_conf = 0.4  

    expansion = 20  # expand each side
    H, W, _ = full_img.shape

    for x1, y1, x2, y2, conf, ccls in coarse_nms:
        xx1 = max(0, int(x1 - expansion))
        yy1 = max(0, int(y1 - expansion))
        xx2 = min(W - 1, int(x2 + expansion))
        yy2 = min(H - 1, int(y2 + expansion))

        roi_img = full_img[yy1:yy2, xx1:xx2]
        fine_slices = slice_image(roi_img, fine_slice_size, fine_overlap)
        for (fx1, fy1, fx2, fy2), fpatch in fine_slices:
            fresults = model.predict(fpatch, conf=fine_conf, verbose=False)[0]
            offset_x, offset_y = xx1 + fx1, yy1 + fy1
            filter_and_append(
                fine_boxes_all, fresults, offset=(offset_x, offset_y)
            )

    # Combine coarse & fine boxes => final merge with NMS
    combined = coarse_nms + fine_boxes_all
    final_out = nms_merge(combined, iou_thres=0.3)
    return final_out


# --------------  Ewaluacja -------------------
def main():
    # Mapowanie nazwy pliku na image_id z oryginalnego pliku walidacyjnego GT
    filename_to_id = {}
    if os.path.exists(VAL_ANNOTATIONS_JSON):
        with open(VAL_ANNOTATIONS_JSON, "r", encoding="utf-8") as f:
            gt_coco = json.load(f)
        for img_info in gt_coco["images"]:
            filename_to_id[Path(img_info["file_name"]).name] = img_info["id"]
        print(f"Załadowano mapowanie dla {len(filename_to_id)} obrazów z GT.")

    coco_predictions = []
    image_paths = sorted(
        list(Path(VAL_IMAGES_DIR).glob("*.jpg"))
        + list(Path(VAL_IMAGES_DIR).glob("*.png"))
    )
    print(f"Rozpoczynanie predykcji GOIS dla {len(image_paths)} obrazów...")

    detection_times = []

    warmup_runs = 5
    if len(image_paths) > 0:
        print(f"GPU Warm up on {warmup_runs}")
        warmup_img = cv2.cvtColor(cv2.imread(str(image_paths[0])), cv2.COLOR_BGR2RGB)
        for _ in range(warmup_runs):
            _ = gois_coarse_fine_detection(warmup_img)
        torch.cuda.synchronize()
        print("GPU Warm up completed")

    for idx, img_path in enumerate(image_paths, 1):
        file_name = img_path.name
        image_id = filename_to_id.get(file_name, idx)

        torch.cuda.synchronize()
        start_time = time.perf_counter()

        bgr_img = cv2.imread(str(img_path))
        if bgr_img is None:
            continue
        image = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

        # Uruchomienie dwuetapowego GOIS
        boxes = gois_coarse_fine_detection(image)

        torch.cuda.synchronize()
        end_time = time.perf_counter()

        elapsed_time = (end_time - start_time) * 1000.0
        detection_times.append(elapsed_time)

        # Konwersja do formatu COCO JSON
        for x1, y1, x2, y2, conf, cls_id in boxes:
            w = float(x2 - x1)
            h = float(y2 - y1)

            coco_pred = {
                "image_id": image_id,
                "file_name": file_name,
                "category_id": int(cls_id) + 1,  # 1-indexed dla COCO/VisDrone
                "bbox": [
                    round(float(x1), 2),
                    round(float(y1), 2),
                    round(w, 2),
                    round(h, 2),
                ],
                "score": round(float(conf), 4),
            }
            coco_predictions.append(coco_pred)

        if idx % 10 == 0 or idx == len(image_paths):
            print(f"Przetworzono [{idx}/{len(image_paths)}] obrazów.")

        print(f"Obraz [{idx}/{len(image_paths)}] {file_name} Czas detekcji: {elapsed_time:.2f} ms | Detekcji: {len(boxes)}")

    # Zapis do pliku JSON
    out_file = Path(OUTPUT_JSON_PATH)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(coco_predictions, f, indent=4)


    if detection_times:
        avg_time = sum(detection_times) / len(detection_times)
        print(f"Sredni czas detekcji na jedno zdjęcie: {avg_time}")

    print(f"\n[SUCCESS] Zapisano {len(coco_predictions)} predykcji do:")
    print(f" -> {out_file.resolve()}")


if __name__ == "__main__":
    main()