import os
from collections import Counter
from pathlib import Path
from PIL import Image


def analyze_visdrone_resolutions(folder_path):
    valid_extensions = {".jpg", ".jpeg", ".png"}
    folder = Path(folder_path)

    if not folder.exists():
        print(f"Error: The folder path '{folder_path}' does not exist.")
        return

    widths = []
    heights = []
    resolutions = []

    print("Scanning images, please wait...")

    # Loop through all files in the folder
    for file in folder.iterdir():
        if file.suffix.lower() in valid_extensions:
            try:
                with Image.open(file) as img:
                    w, h = img.size
                    widths.append(w)
                    heights.append(h)
                    resolutions.append((w, h))
            except Exception as e:
                print(f"Skipping corrupt image {file.name}: {e}")

    if not resolutions:
        print("No valid images found in the specified directory.")
        return

    total_images = len(resolutions)

    # Calculate statistics
    max_w, max_h = max(widths), max(heights)
    min_w, min_h = min(widths), min(heights)
    avg_w = sum(widths) // total_images
    avg_h = sum(heights) // total_images

    # Find the most common resolution
    most_common_res, most_common_count = Counter(resolutions).most_common(1)[0]

    # Calculate recommended imgsz (Must be a multiple of 32)
    target_dim = max(most_common_res)
    recommended_imgsz = ((target_dim + 31) // 32) * 32

    # Print Report
    print("\n" + "=" * 40)
    print("      DATASET RESOLUTION REPORT      ")
    print("=" * 40)
    print(f"Total Images Analyzed : {total_images}")
    print(f"Minimum Resolution    : {min_w}x{min_h}")
    print(f"Average Resolution    : {avg_w}x{avg_h}")
    print(f"Maximum Resolution    : {max_w}x{max_h}")
    print(
        f"Most Common Res       : {most_common_res[0]}x{most_common_res[1]} ({most_common_count} images)"
    )
    print("-" * 40)
    print(f"RECOMMENDED 'imgsz' : {recommended_imgsz}")


# --- CONFIGURATION ---
dataset_folder = (
    "/home/karolak/MGR/Modified_SAHI/datasets/SODA-A/images/train"
)

analyze_visdrone_resolutions(dataset_folder)