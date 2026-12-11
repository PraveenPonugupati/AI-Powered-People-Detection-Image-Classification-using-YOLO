
import streamlit as st
from pathlib import Path
from ultralytics import YOLO
import hashlib
import json
import os
import platform
import subprocess

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "input_images"
OUTPUT_DIR = BASE_DIR / "output_images"
HISTORY_FILE = BASE_DIR / "streamlit_history.json"

MODEL_NAME = "yolo26n.pt"
CONFIDENCE_THRESHOLD = 0.25
PERSON_CLASS_ID = 0

SUPPORTED_FORMATS = ["jpg", "jpeg", "png"]

INPUT_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PEOPLE COUNT",
    page_icon="◼",
    layout="wide"
)


# --------------------------------------------------
# 3. BRUTALIST CSS
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

.stApp {
    background-color: #f2f0e9;
    color: #111111;
}

.block-container {
    max-width: 1150px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #111111 !important;
    font-weight: 800 !important;
}

.hero {
    background: #111111;
    color: #f2f0e9;
    padding: 35px;
    border: 3px solid #111111;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 42px;
    font-weight: 800;
    line-height: 1.05;
    letter-spacing: -2px;
    color: #f2f0e9;
}

.hero-subtitle {
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    margin-top: 15px;
    color: #d5d5d5;
}

.yellow {
    color: #f4e500;
}

.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    font-weight: bold;
    border-bottom: 2px solid #111111;
    padding-bottom: 10px;
    margin-top: 25px;
    margin-bottom: 15px;
}

div[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 2px dashed #111111;
    padding: 15px;
}

.stButton > button {
    background: #f4e500;
    color: #111111;
    border: 2px solid #111111;
    border-radius: 0px;
    font-weight: 800;
    min-height: 48px;
    width: 100%;
    box-shadow: 4px 4px 0px #111111;
    transition: 0.1s;
}

.stButton > button:hover {
    background: #111111;
    color: #f4e500;
    border: 2px solid #111111;
}

.stButton > button:active {
    box-shadow: 1px 1px 0px #111111;
    transform: translate(3px, 3px);
}

div[data-testid="stMetric"] {
    background: #ffffff;
    border: 2px solid #111111;
    padding: 18px;
    box-shadow: 4px 4px 0px #111111;
}

div[data-testid="stMetricLabel"] {
    font-family: 'Space Mono', monospace;
    color: #555555;
}

div[data-testid="stMetricValue"] {
    font-weight: 800;
    color: #111111;
}

div[data-testid="stImage"] {
    border: 2px solid #111111;
}

.stProgress > div > div > div {
    background-color: #f4e500;
}

hr {
    border-color: #111111;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 4. LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return YOLO(MODEL_NAME)


# --------------------------------------------------
# 5. HISTORY MANAGEMENT
# --------------------------------------------------

def load_history():

    if not HISTORY_FILE.exists():
        return {}

    try:
        with open(HISTORY_FILE, "r") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        st.error(
            "Could not read processing history. "
            "Check streamlit_history.json before continuing."
        )
        st.stop()


def save_history(history):

    temporary_file = BASE_DIR / "streamlit_history.tmp"

    with open(temporary_file, "w") as file:
        json.dump(history, file, indent=4)

    temporary_file.replace(HISTORY_FILE)


# --------------------------------------------------
# 6. FILE HANDLING
# --------------------------------------------------

def get_file_hash(file_bytes):
    return hashlib.sha256(file_bytes).hexdigest()


def save_uploaded_image(uploaded_file):

    file_bytes = uploaded_file.getvalue()

    file_hash = get_file_hash(file_bytes)

    original_name = Path(uploaded_file.name).name
    extension = Path(original_name).suffix.lower()

    safe_name = Path(original_name).stem
    safe_name = "".join(
        char if char.isalnum() or char in "-_" else "_"
        for char in safe_name
    )

    filename = f"{safe_name}_{file_hash[:12]}{extension}"

    image_path = INPUT_DIR / filename

    if not image_path.exists():
        image_path.write_bytes(file_bytes)

    return image_path, file_hash


# --------------------------------------------------
# 7. PEOPLE DETECTION
# --------------------------------------------------

def detect_people(model, image_path):

    results = model.predict(
        source=str(image_path),
        classes=[PERSON_CLASS_ID],
        conf=CONFIDENCE_THRESHOLD,
        imgsz=640,
        verbose=False
    )

    result = results[0]

    if result.boxes is None:
        return 0

    return len(result.boxes)


# --------------------------------------------------
# 8. IMAGE PROCESSING
# --------------------------------------------------

def process_uploaded_images(uploaded_files):

    history = load_history()

    model = load_model()

    processed = 0
    skipped = 0
    errors = 0

    results_summary = []

    progress = st.progress(0)
    status = st.empty()

    total = len(uploaded_files)

    for index, uploaded_file in enumerate(uploaded_files):

        status.write(
            f"PROCESSING {index + 1} / {total}: "
            f"{uploaded_file.name}"
        )

        try:

            image_path, file_hash = save_uploaded_image(
                uploaded_file
            )

            # Skip identical images already processed
            old_record = history.get(file_hash)

            if old_record:

                old_destination = (
                    BASE_DIR / old_record["destination"]
                )

                if old_destination.is_file():

                    skipped += 1

                    results_summary.append({
                        "name": uploaded_file.name,
                        "count": old_record["people_count"],
                        "status": "Already processed"
                    })

                    progress.progress((index + 1) / total)
                    continue

            # Detect people
            people_count = detect_people(
                model,
                image_path
            )

            # Create output folder
            destination_folder = (
                OUTPUT_DIR / f"{people_count}_people"
            )

            destination_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            # Copy image into output folder
            destination_path = (
                destination_folder / image_path.name
            )

            destination_path.write_bytes(
                image_path.read_bytes()
            )

            # Save processing history
            history[file_hash] = {
                "original_name": uploaded_file.name,
                "people_count": people_count,
                "destination": str(
                    destination_path.relative_to(BASE_DIR)
                )
            }

            save_history(history)

            processed += 1

            results_summary.append({
                "name": uploaded_file.name,
                "count": people_count,
                "status": "Processed"
            })

        except Exception as error:

            errors += 1

            results_summary.append({
                "name": uploaded_file.name,
                "count": "-",
                "status": f"Error: {error}"
            })

        progress.progress((index + 1) / total)

    status.success("PROCESSING COMPLETED")

    return processed, skipped, errors, results_summary


# --------------------------------------------------
# 9. OPEN OUTPUT FOLDER
# --------------------------------------------------

def open_output_folder():

    try:

        if platform.system() == "Windows":
            os.startfile(str(OUTPUT_DIR))

        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(OUTPUT_DIR)])

        else:
            subprocess.Popen(["xdg-open", str(OUTPUT_DIR)])

    except Exception as error:
        st.error(f"Could not open folder: {error}")


# --------------------------------------------------
# 10. DISPLAY OUTPUT IMAGES
# --------------------------------------------------

def show_output_images():

    image_files = []

    for folder in OUTPUT_DIR.iterdir():

        if folder.is_dir():

            for image_path in folder.iterdir():

                if image_path.suffix.lower() in [
                    ".jpg", ".jpeg", ".png"
                ]:
                    image_files.append(image_path)

    image_files.sort(
        key=lambda path: (
            path.parent.name,
            path.name
        )
    )

    if not image_files:
        st.info("No processed images available yet.")
        return

    st.markdown(
        '<div class="section-label">SORTED IMAGES</div>',
        unsafe_allow_html=True
    )

    folders = sorted(
        [folder for folder in OUTPUT_DIR.iterdir()
         if folder.is_dir()],
        key=lambda folder: folder.name
    )

    for folder in folders:

        images = [
            path for path in folder.iterdir()
            if path.suffix.lower() in [
                ".jpg", ".jpeg", ".png"
            ]
        ]

        if not images:
            continue

        st.markdown(f"### {folder.name.upper()}")

        columns = st.columns(3)

        for index, image_path in enumerate(sorted(images)):

            with columns[index % 3]:

                st.image(
                    str(image_path),
                    use_container_width=True
                )

                st.caption(image_path.name)


# --------------------------------------------------
# 11. MAIN APPLICATION UI
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-title">
        PEOPLE<br>
        <span class="yellow">COUNT.</span>
    </div>
    <div class="hero-subtitle">
        AI IMAGE ANALYSIS / AUTOMATIC IMAGE CLASSIFICATION
    </div>
</div>
""", unsafe_allow_html=True)


# Upload section
st.markdown(
    '<div class="section-label">01 / ADD IMAGES</div>',
    unsafe_allow_html=True
)

upload_mode = st.radio(
    "SELECT UPLOAD MODE",
    ["Single Image", "Multiple Images"],
    horizontal=True
)

uploaded_files = st.file_uploader(
    "UPLOAD IMAGE FILES",
    type=SUPPORTED_FORMATS,
    accept_multiple_files=(upload_mode == "Multiple Images"),
    label_visibility="collapsed"
)

if uploaded_files:

    if upload_mode == "Single Image":
        st.success(f"Selected: {uploaded_files.name}")
        selected_files = [uploaded_files]

    else:
        st.success(
            f"{len(uploaded_files)} image(s) selected"
        )
        selected_files = uploaded_files

else:
    selected_files = []


# Processing section
st.markdown(
    '<div class="section-label">02 / PROCESS IMAGES</div>',
    unsafe_allow_html=True
)

if st.button("RUN PEOPLE DETECTION →"):

    if not selected_files:

        st.warning("Add at least one image first.")

    else:

        with st.spinner("Loading AI model and analysing images..."):

            processed, skipped, errors, summary = (
                process_uploaded_images(selected_files)
            )

        st.markdown("### PROCESSING REPORT")

        col1, col2, col3 = st.columns(3)

        col1.metric("PROCESSED", processed)
        col2.metric("SKIPPED", skipped)
        col3.metric("ERRORS", errors)

        st.markdown("#### IMAGE DETAILS")

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )


# Output section
st.markdown(
    '<div class="section-label">03 / VIEW OUTPUT</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    if st.button("VIEW SORTED IMAGES"):

        st.session_state["show_gallery"] = True

with col2:

    if st.button("OPEN OUTPUT FOLDER ↗"):

        open_output_folder()


if st.session_state.get("show_gallery", False):

    show_output_images()


# Footer
st.markdown("---")

st.markdown("""
<div style="
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    text-align: center;
    font-weight: bold;
">
    PEOPLE COUNT PROJECT / YOLO OBJECT DETECTION / 2026
</div>
""", unsafe_allow_html=True)
