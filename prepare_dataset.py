from pathlib import Path
import random
import shutil

# Project folder
BASE_DIR = Path(__file__).parent

# Dataset folders
RAW_DIR = BASE_DIR / "dataset" / "raw"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed"

# Three categories
CATEGORIES = {
    "Apple leaf": "Healthy_Leaf",
    "Tomato Early blight leaf": "Blight_Infected_Leaf",
    "Squash Powdery mildew leaf": "Powdery_Mildew_Leaf"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(42)

def main():

    print("=" * 50)
    print("LEAFLENS - DATASET PREPARATION")
    print("=" * 50)

    for source_folder, category in CATEGORIES.items():

        source_path = RAW_DIR / source_folder

        if not source_path.exists():
            print(f"\nFolder not found: {source_folder}")
            continue

        images = [
            file for file in source_path.rglob("*")
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        random.shuffle(images)

        total = len(images)

        if total == 0:
            print(f"\nNo images found in {source_folder}")
            continue

        train_end = int(total * 0.70)
        validation_end = int(total * 0.85)

        split_data = {
            "train": images[:train_end],
            "validation": images[train_end:validation_end],
            "test": images[validation_end:]
        }

        print(f"\nCategory: {category}")

        for split_name, split_images in split_data.items():

            destination = OUTPUT_DIR / split_name / category
            destination.mkdir(parents=True, exist_ok=True)

            for image_path in split_images:
                new_name = source_folder.replace(" ", "_") + "_" + image_path.name
                shutil.copy2(
                    image_path,
                    destination / new_name
                )

            print(f"{split_name}: {len(split_images)} images")

    print("\nDataset preparation completed!")
    print("=" * 50)


if __name__ == "__main__":
    main()