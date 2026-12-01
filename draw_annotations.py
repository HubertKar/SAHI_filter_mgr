import json
import os
from collections import defaultdict

import cv2
import numpy as np

# Paths
# IMAGE_DIR = "/home/karolak/MGR/Modified_SAHI/datasets/VisDrone/images/val"
# JSON_PATH = "/home/karolak/MGR/Modified_SAHI/datasets/VisDrone/Annotations/val.json"

IMAGE_DIR = "/home/karolak/MGR/Modified_SAHI/datasets/VisDrone_sliced_640/val/val_images_640_0"
JSON_PATH = "/home/karolak/MGR/Modified_SAHI/datasets/VisDrone_sliced_640/val/val_640_0.json"

OUTPUT_DIR = "VisDrone_640_annotated_images_test"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load COCO annotations
with open(JSON_PATH, "r") as f:
    coco = json.load(f)

# Build lookup tables
images = {img["id"]: img for img in coco["images"]}

categories = {
    cat["id"]: cat["name"]
    for cat in coco.get("categories", [])
}

annotations_by_image = defaultdict(list)
for ann in coco["annotations"]:
    annotations_by_image[ann["image_id"]].append(ann)


def extract_obb_pts(ann):
    """
    Extracts polygon / OBB points from various annotation formats:
    - ann['segmentation'] (e.g. [[x1, y1, x2, y2, ...]])
    - ann['poly'] / ann['polygon']
    Returns a numpy array of shape (N, 1, 2) of type np.int32, or None.
    """
    poly = None
    if "segmentation" in ann and ann["segmentation"]:
        seg = ann["segmentation"]
        poly = seg[0] if isinstance(seg, list) and isinstance(seg[0], list) else seg
    elif "poly" in ann and ann["poly"]:
        poly = ann["poly"]
    elif "polygon" in ann and ann["polygon"]:
        poly = ann["polygon"]

    if poly is not None and len(poly) >= 6:
        # Check if stored as [[x1, y1], [x2, y2], ...] or flat [x1, y1, x2, y2, ...]
        if isinstance(poly[0], (list, tuple)):
            pts = np.array(poly, dtype=np.int32)
        else:
            pts = np.array(poly, dtype=np.float32).reshape((-1, 2)).astype(np.int32)
        return pts.reshape((-1, 1, 2))

    return None


# Iterate through all images
for image_id, image_info in images.items():
    image_path = os.path.join(IMAGE_DIR, image_info["file_name"])

    img = cv2.imread(image_path)
    if img is None:
        print(f"Could not load: {image_path}")
        continue

    # Draw all annotations for this image
    for ann in annotations_by_image.get(image_id, []):
        ignore = ann.get("ignore", 0)
        if ignore != 0:
            continue

        category_id = ann["category_id"]
        label = categories.get(category_id, str(category_id))

        # Check for OBB / polygon
        obb_pts = extract_obb_pts(ann)

        if obb_pts is not None:
            # 1. Draw Oriented Bounding Box / Polygon
            cv2.polylines(img, [obb_pts], isClosed=True, color=(0, 0, 255), thickness=2)

            # Anchor text at the top-leftmost vertex
            text_x = int(np.min(obb_pts[:, 0, 0]))
            text_y = int(np.min(obb_pts[:, 0, 1]))
            box_color = (0, 0, 255)
        else:
            # 2. Fallback to standard axis-aligned COCO bbox [x, y, w, h]
            x, y, w, h = ann["bbox"]
            x1, y1 = int(x), int(y)
            x2, y2 = int(x + w), int(y + h)

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text_x, text_y = x1, y1
            box_color = (0, 255, 0)

        # Draw label badge
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        
        # Prevent label from being clipped at top/left image borders
        badge_y1 = max(text_y, th + baseline + 4)
        badge_x1 = max(text_x, 0)

        cv2.rectangle(
            img,
            (badge_x1, badge_y1 - th - baseline - 4),
            (badge_x1 + tw + 4, badge_y1),
            box_color,
            -1
        )

        cv2.putText(
            img,
            label,
            (badge_x1 + 2, badge_y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255) if box_color == (0, 0, 255) else (0, 0, 0),
            2,
            cv2.LINE_AA
        )

    out_path = os.path.join(OUTPUT_DIR, image_info["file_name"])
    cv2.imwrite(out_path, img)
    print(f"Saved: {out_path}")