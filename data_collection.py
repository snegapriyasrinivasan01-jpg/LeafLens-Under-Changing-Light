from pathlib import Path
import csv
import hashlib
import cv2

# ==========================================
# LEAFLENS - DATA COLLECTION (3 CATEGORIES)
# ==========================================

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset" / "raw"
REPORT_DIR = BASE_DIR / "reports"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BLUR_THRESHOLD = 100

CATEGORIES = {
    "Apple leaf": "Healthy_Leaf",
    "Tomato Early blight leaf": "Blight_Infected_Leaf",
    "Squash Powdery mildew leaf": "Powdery_Mildew_Leaf"
}


def calculate_hash(image_path):
    hasher = hashlib.md5()

    with open(image_path, "rb") as image_file:
        for chunk in iter(lambda: image_file.read(4096), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def check_blur(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return None, None, "Unreadable"

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    status = "Blurry" if blur_score < BLUR_THRESHOLD else "Clear"

    return width, height, status


def main():
    print("=" * 50)
    print("LEAFLENS - DATA COLLECTION")
    print("=" * 50)

    total_images = 0
    duplicate_count = 0
    blurry_count = 0

    seen_hashes = set()
    report_rows = []

    print("\nDATASET CATEGORY DETAILS")
    print("-" * 50)

    for source_folder, target_category in CATEGORIES.items():

        folder = DATASET_DIR / source_folder

        if not folder.exists():
            print(f"{source_folder}: Folder not found!")
            continue

        images = sorted(
            file for file in folder.rglob("*")
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(f"{target_category}: {len(images)} images")

        for image_path in images:
            total_images += 1

            try:
                image_hash = calculate_hash(image_path)

                if image_hash in seen_hashes:
                    duplicate_status = "Duplicate"
                    duplicate_count += 1
                else:
                    duplicate_status = "Original"
                    seen_hashes.add(image_hash)

                width, height, blur_status = check_blur(image_path)

                if blur_status == "Blurry":
                    blurry_count += 1

                report_rows.append([
                    str(image_path.relative_to(BASE_DIR)),
                    target_category,
                    image_path.suffix.lower(),
                    width,
                    height,
                    duplicate_status,
                    blur_status,
                    image_hash
                ])

            except Exception as error:
                print(f"Error: {image_path.name} - {error}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_file = REPORT_DIR / "dataset_manifest.csv"

    with open(report_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Image Path",
            "Category",
            "Format",
            "Width",
            "Height",
            "Duplicate Status",
            "Image Quality",
            "Image Hash"
        ])

        writer.writerows(report_rows)

    print("\nDATA COLLECTION SUMMARY")
    print("-" * 50)
    print(f"Total categories: {len(CATEGORIES)}")
    print(f"Total images: {total_images}")
    print(f"Duplicate images: {duplicate_count}")
    print(f"Blurry images: {blurry_count}")
    print(f"Manifest saved: {report_file}")
    print("=" * 50)


if __name__ == "__main__":
    main()