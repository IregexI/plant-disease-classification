"""Optional helper to unpack dataset ZIP parts into data/raw/PlantVillage.

Place ZIP files such as 1.zip, 2.zip, 3.zip, 5.zip, ... in data/raw/parts/
and run:
    python scripts/prepare_dataset_from_parts.py
"""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unpack PlantVillage zip parts")
    parser.add_argument("--parts_dir", default="data/raw/parts", help="Directory containing zip files")
    parser.add_argument("--output_dir", default="data/raw/PlantVillage", help="Merged dataset directory")
    return parser.parse_args()


def copy_images_by_class(source_root: Path, output_dir: Path) -> int:
    copied = 0
    for image_path in source_root.rglob("*"):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS or image_path.name.startswith("._"):
            continue
        class_name = image_path.parent.name
        target_dir = output_dir / class_name
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / image_path.name
        if target.exists():
            target = target_dir / f"{image_path.stem}_{copied}{image_path.suffix}"
        shutil.copy2(image_path, target)
        copied += 1
    return copied


def main() -> None:
    args = parse_args()
    parts_dir = Path(args.parts_dir)
    output_dir = Path(args.output_dir)
    temp_dir = output_dir.parent / "_unpacked_parts_temp"

    if not parts_dir.exists():
        raise FileNotFoundError(f"ZIP parts directory not found: {parts_dir}")
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    total_copied = 0
    for zip_path in sorted(parts_dir.glob("*.zip")):
        extract_to = temp_dir / zip_path.stem
        extract_to.mkdir(parents=True, exist_ok=True)
        print(f"Unpacking {zip_path}...")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(extract_to)
        total_copied += copy_images_by_class(extract_to, output_dir)

    shutil.rmtree(temp_dir)
    print(f"Done. Copied {total_copied} images into {output_dir}")


if __name__ == "__main__":
    main()
