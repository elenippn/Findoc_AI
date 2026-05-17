import os
import shutil
import kagglehub
from pathlib import Path

def main():
    print("Starting download from Kaggle...")
    # Download latest version
    cache_path = kagglehub.dataset_download("osamahosamabdellatif/high-quality-invoice-images-for-ocr")
    print(f"Dataset downloaded to cache: {cache_path}")

    # Target directory is the one where this script resides
    target_dir = Path(__file__).parent
    print(f"Moving photos to: {target_dir}")

    # Iterate through the downloaded files and move images
    image_extensions = {'.jpg', '.jpeg', '.png', '.tiff', '.bmp', '.webp'}
    count = 0

    for root, dirs, files in os.walk(cache_path):
        for file in files:
            file_path = Path(root) / file
            if file_path.suffix.lower() in image_extensions:
                # To avoid overwriting if filenames are identical in subfolders
                dest_path = target_dir / file
                if dest_path.exists():
                    dest_path = target_dir / f"{count}_{file}"
                
                shutil.copy2(file_path, dest_path)
                count += 1

    print(f"Successfully copied {count} images to {target_dir}")

if __name__ == "__main__":
    main()
