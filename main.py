"""
AI People Count Image Classifier
--------------------------------
1. Reads images from input_images.
2. Detects people using YOLO.
3. Copies each image into the matching output folder:
   0_people, 1_people, 2_people, etc.
4. Remembers processed images so unchanged images are not processed again.
5. Re-processes an image only if its file has changed.
"""

import json
import shutil
from pathlib import Path

from ultralytics import YOLO


# ============================================================
# 1. SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "input_images"
OUTPUT_DIR = BASE_DIR / "output_images"
HISTORY_FILE = BASE_DIR / "processed_images.json"

MODEL_NAME = "yolo26n.pt"
CONFIDENCE_THRESHOLD = 0.25
PERSON_CLASS_ID = 0

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png"}


# ============================================================
# 2. FOLDER SETUP
# ============================================================

def create_folders():
    """Create the input and output folders if they do not exist."""
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. PROCESSING HISTORY
# ============================================================

def load_history():
    """Load information about images processed in earlier runs."""
    if not HISTORY_FILE.exists():
        return {}

    try:
        with HISTORY_FILE.open("r", encoding="utf-8") as file:
            history = json.load(file)

        if not isinstance(history, dict):
            raise ValueError("The history file must contain a JSON object.")

        return history

    except (json.JSONDecodeError, OSError, ValueError) as error:
        raise RuntimeError(
            f"Could not read {HISTORY_FILE.name}: {error}\n"
            "Fix or restore this file before running the program."
        ) from error


def save_history(history):
    """Save history safely by writing to a temporary file first."""
    temporary_file = HISTORY_FILE.with_suffix(".tmp")

    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    temporary_file.replace(HISTORY_FILE)


def get_image_signature(image_path):
    """
    Return file details used to identify whether an image has changed.
    A change in file size or modification time triggers re-processing.
    """
    file_info = image_path.stat()

    return {
        "size": file_info.st_size,
        "modified": file_info.st_mtime_ns,
    }


def get_previous_destination(image_path, history):
    """Find the output path recorded for an image, if one exists."""
    image_key = str(image_path.resolve())
    record = history.get(image_key)

    if not record:
        return None

    destination = record.get("destination")

    if not destination:
        return None

    return BASE_DIR / destination


def is_already_processed(image_path, history):
    """
    Return True only when:
    - the image is recorded in the history,
    - the image has not changed, and
    - its output copy still exists.
    """
    image_key = str(image_path.resolve())
    record = history.get(image_key)

    if not record:
        return False

    old_signature = record.get("signature")
    current_signature = get_image_signature(image_path)
    previous_destination = get_previous_destination(image_path, history)

    return (
        old_signature == current_signature
        and previous_destination is not None
        and previous_destination.is_file()
    )


# ============================================================
# 4. FIND IMAGES TO PROCESS
# ============================================================

def get_image_files():
    """Return all supported image files directly inside input_images."""
    return sorted(
        file_path
        for file_path in INPUT_DIR.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() in SUPPORTED_FORMATS
    )


def get_new_or_changed_images(image_files, history):
    """Return only images that are new, changed, or missing their output."""
    return [
        image_path
        for image_path in image_files
        if not is_already_processed(image_path, history)
    ]


# ============================================================
# 5. LOAD YOLO AND DETECT PEOPLE
# ============================================================

def load_model():
    """Load the YOLO model once for this run."""
    print("\nLoading YOLO model...")
    model = YOLO(MODEL_NAME)
    print("Model loaded successfully!")

    return model


def detect_people(model, image_path):
    """Detect people in one image and return the number detected."""
    results = model.predict(
        source=str(image_path),
        classes=[PERSON_CLASS_ID],
        conf=CONFIDENCE_THRESHOLD,
        imgsz=640,
        verbose=False,
    )

    result = results[0]

    if result.boxes is None:
        return 0

    return len(result.boxes)


# ============================================================
# 6. ORGANIZE IMAGES
# ============================================================

def organize_image(image_path, people_count, previous_destination):
    """
    Copy an image into its people-count folder.

    The destination filename is based on the input filename. Since the
    program reads from one input folder, each input filename is unique.
    If an image changes, its existing output is replaced instead of
    creating another copy with a _1, _2, etc. suffix.
    """
    folder_name = f"{people_count}_people"
    destination_folder = OUTPUT_DIR / folder_name
    destination_folder.mkdir(parents=True, exist_ok=True)

    destination = destination_folder / image_path.name
    temporary_destination = destination.with_name(
        destination.name + ".temporary"
    )

    try:
        # Copy first, then replace the destination to avoid a partial file.
        shutil.copy2(image_path, temporary_destination)
        temporary_destination.replace(destination)
    finally:
        # Remove an incomplete temporary copy if copying failed.
        if temporary_destination.exists():
            temporary_destination.unlink()

    # If the image's people count changed, remove its old categorized copy.
    if (
        previous_destination is not None
        and previous_destination != destination
        and previous_destination.is_file()
    ):
        previous_destination.unlink()

    return destination


# ============================================================
# 7. PROCESS NEW OR CHANGED IMAGES
# ============================================================

def process_images(model, image_files, history):
    """Detect, organize, and record each new or changed image."""
    count_summary = {}
    total_processed = 0
    total_skipped = 0
    total_errors = 0

    print("\n========================================")
    print("          PROCESSING IMAGES")
    print("========================================\n")

    for index, image_path in enumerate(image_files, start=1):
        print(f"[{index}/{len(image_files)}] {image_path.name}")

        try:
            # Double-check before processing.
            if is_already_processed(image_path, history):
                print("  Already processed. Skipping.\n")
                total_skipped += 1
                continue

            image_key = str(image_path.resolve())
            previous_destination = get_previous_destination(
                image_path, history
            )

            people_count = detect_people(model, image_path)

            destination = organize_image(
                image_path,
                people_count,
                previous_destination,
            )

            # Record the latest file details and output location.
            history[image_key] = {
                "signature": get_image_signature(image_path),
                "people_count": people_count,
                "destination": str(destination.relative_to(BASE_DIR)),
            }

            # Save after each successful image.
            save_history(history)

            count_summary[people_count] = (
                count_summary.get(people_count, 0) + 1
            )
            total_processed += 1

            person_word = "person" if people_count == 1 else "people"

            print(f"  Detected: {people_count} {person_word}")
            print(f"  Saved to: {destination.parent.name}\n")

        except Exception as error:
            total_errors += 1
            print(f"  ERROR: {error}\n")

    return count_summary, total_processed, total_skipped, total_errors


# ============================================================
# 8. DISPLAY RESULTS
# ============================================================

def display_summary(summary, processed, skipped, errors):
    """Display the results of the current run."""
    print("\n========================================")
    print("          PROCESSING COMPLETED")
    print("========================================")

    print(f"\nNew or changed images processed: {processed}")
    print(f"Images skipped: {skipped}")
    print(f"Errors: {errors}")

    print("\nIMAGE COUNT SUMMARY")
    print("----------------------------------------")

    if not summary:
        print("No new images were processed.")
    else:
        for people_count in sorted(summary):
            image_count = summary[people_count]

            person_word = "person" if people_count == 1 else "people"
            image_word = "image" if image_count == 1 else "images"

            print(
                f"{people_count} {person_word}: "
                f"{image_count} {image_word}"
            )

    print("\nOriginal images remain unchanged.")
    print("========================================")


# ============================================================
# 9. MAIN PROGRAM
# ============================================================

def main():
    print("\n========================================")
    print("      AI PEOPLE COUNT IMAGE CLASSIFIER")
    print("========================================")

    create_folders()

    history = load_history()
    image_files = get_image_files()

    if not image_files:
        print("\nNo supported images found in input_images.")
        return

    new_images = get_new_or_changed_images(image_files, history)

    print(f"\nTotal images in input folder: {len(image_files)}")
    print(f"New or changed images: {len(new_images)}")

    if not new_images:
        print("\nAll images have already been processed.")
        print("No new images to process.")
        return

    model = load_model()

    results = process_images(model, new_images, history)

    display_summary(*results)


# ============================================================
# 10. START THE PROGRAM
# ============================================================

if __name__ == "__main__":
    main()
