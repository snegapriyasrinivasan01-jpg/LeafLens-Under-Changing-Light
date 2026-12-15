from pathlib import Path
from PIL import Image

# Project folder
BASE_DIR = Path(__file__).parent

# Processed dataset folder
DATASET_DIR = BASE_DIR / "dataset" / "processed"

# Image size
IMAGE_SIZE = (224, 224)

# Categories
CATEGORIES = [
    "Healthy_Leaf",
    "Blight_Infected_Leaf",
    "Powdery_Mildew_Leaf"
]

# Dataset splits
SPLITS = ["train", "validation", "test"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():

    print("=" * 50)
    print("LEAFLENS - IMAGE PREPROCESSING")
    print("=" * 50)

    total_processed = 0
    total_errors = 0

    for split in SPLITS:

        for category in CATEGORIES:

            folder = DATASET_DIR / split / category

            if not folder.exists():
                print(f"\nFolder not found: {folder}")
                continue

            images = [
                file for file in folder.iterdir()
                if file.is_file()
                and file.suffix.lower() in IMAGE_EXTENSIONS
            ]

            print(f"\n{category} - {split}")

            for image_path in images:

                try:
                    with Image.open(image_path) as img:

                        img = img.convert("RGB")
                        img = img.resize(IMAGE_SIZE)

                        img.save(image_path)

                    total_processed += 1
                    print(f"Processed: {image_path.name}")

                except Exception as error:
                    total_errors += 1
                    print(f"Error: {image_path.name} - {error}")

    print("\n" + "=" * 50)
    print("PREPROCESSING SUMMARY")
    print("=" * 50)
    print(f"Images processed: {total_processed}")
    print(f"Errors: {total_errors}")
    print("Image size: 224 x 224")
    print("Preprocessing completed!")
    print("=" * 50)


if __name__ == "__main__":
    main()