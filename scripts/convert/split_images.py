import os
import sys


import importlib.util
from pathlib import Path
from sahi.utils.file import Path, save_json

# załaduj sahi z wskazanego miesjca
module_path = Path("/home/karolak/MGR/Modified_SAHI/sahi/slicing.py")
spec = importlib.util.spec_from_file_location("local_sahi_slicing", module_path)
local_slicing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local_slicing)

slice_coco = local_slicing.slice_coco

print("Successfully loaded slicing from:", module_path)

def slicer(image_dir: str,
    dataset_json_path: str,
    slice_size: int = 512,
    overlap_ratio: float = 0.2,
    ignore_negative_samples: bool = False,
    output_dir: str = "runs/slice_coco",
    min_area_ratio: float = 0.1,
) -> None:
    """Slice COCO dataset into smaller images.
    Args:
        image_dir: Directory containing COCO images.
        dataset_json_path: Path to COCO dataset JSON file.
        slice_size: Size of each slice in pixels.
        overlap_ratio: Overlap ratio between slices.
        ignore_negative_samples: Skip images without annotations.
        output_dir: Output directory for sliced results.
        min_area_ratio: Minimum area ratio for cropped annotations. If the
            annotation ratio is smaller than this value, the annotation
            is filtered out. Default 0.1.
    """
    # assure slice_size is list
    slice_size_list = slice_size
    if isinstance(slice_size_list, (int, float)):
        slice_size_list = [slice_size_list]

    # slice coco dataset images and annotations
    print("Slicing step is starting...")
    for slice_size in slice_size_list:
        output_images_folder_name = (
            Path(dataset_json_path).stem + f"_images_{slice_size!s}_{str(overlap_ratio).replace('.', '')}"
        )
        output_images_dir = str(Path(output_dir) / output_images_folder_name)
        sliced_coco_name = Path(dataset_json_path).name.replace(
            ".json", f"_{slice_size!s}_{str(overlap_ratio).replace('.', '')}"
        )
        coco_dict, _ = slice_coco(
            coco_annotation_file_path=dataset_json_path,
            image_dir=image_dir,
            output_coco_annotation_file_name="",
            output_dir=output_images_dir,
            ignore_negative_samples=ignore_negative_samples,
            slice_height=slice_size,
            slice_width=slice_size,
            min_area_ratio=min_area_ratio,
            overlap_height_ratio=overlap_ratio,
            overlap_width_ratio=overlap_ratio,
            out_ext=".jpg",
            verbose=False,
        )
        output_coco_annotation_file_path = os.path.join(output_dir, sliced_coco_name + ".json")
        save_json(coco_dict, output_coco_annotation_file_path)
        print(f"Sliced dataset for 'slice_size: {slice_size}' is exported to {output_dir}")

def main():
    sets = ["train", "val"]

    for set_type in sets:
        slicer(
                image_dir=f"/home/karolak/MGR/Modified_SAHI/datasets/SODA-A/images/{set_type}",
                dataset_json_path=f"/home/karolak/MGR/Modified_SAHI/datasets/SODA-A/coco_labels/{set_type}.json",
                slice_size=640,
                overlap_ratio=0.2,
                ignore_negative_samples=True,
                output_dir=f"/home/karolak/MGR/Modified_SAHI/datasets/SODA-A_640_0_2/{set_type}",
                min_area_ratio=0.1,
            )

if __name__ == "__main__":
    main()
