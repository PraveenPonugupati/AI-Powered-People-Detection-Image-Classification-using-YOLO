# ◼ AI People Count – Image Classifier

An AI-powered image classification application that detects the number of people in an image using **YOLO** and automatically organizes images into folders based on the detected count.

Built with Python, Ultralytics YOLO, and Streamlit, featuring automatic image processing, duplicate detection, and a minimal Brutalist-themed web interface.

## ✨ Features

- **People Detection:** Detects people in images using YOLO object detection.
- **Automatic Classification:** Organizes images into folders such as `0_people`, `1_people`, `2_people`, etc.
- **Multiple Upload Modes:** Supports single-image and bulk image uploads.
- **Duplicate Prevention:** Uses SHA-256 hashing to identify previously processed images.
- **Smart Processing:** Re-processes images only when necessary.
- **Processing History:** Maintains a JSON history of processed images.
- **Output Gallery:** View categorized images directly through the Streamlit interface.
- **Minimal UI:** Custom Brutalist-inspired design with a clean interface.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| YOLO (Ultralytics) | Person detection |
| Streamlit | Web application |
| OpenCV / Image Processing | Image analysis |
| JSON | Processing history |
| SHA-256 | Duplicate identification |

## 📁 Project Structure

```text
AI-People-Count/
│
├── input_images/
├── output_images/
│   ├── 0_people/
│   ├── 1_people/
│   └── 2_people/
│
├── app.py
├── main.py
├── streamlit_history.json
├── processed_images.json
├── requirements.txt
└── README.md
```

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/your-username/AI-People-Count.git
```

**2. Navigate to the project**

```bash
cd AI-People-Count
```

**3. Install dependencies**

```bash
pip install ultralytics streamlit
```

**4. Run the Python script**

```bash
python main.py
```

**5. Launch the Streamlit application**

```bash
streamlit run app.py
```

The YOLO model will be downloaded automatically when required.

## 🚀 How It Works

1. Upload one or multiple images.
2. YOLO detects people in each image.
3. The application counts the detected people.
4. Images are automatically copied into their respective count-based folders.
5. Processing history prevents identical images from being processed repeatedly.
6. View the organized images through the Streamlit gallery.

## 🎯 Output Example

```text
output_images/
│
├── 0_people/
│   ├── image1.jpg
│
├── 1_people/
│   ├── image2.jpg
│
├── 2_people/
│   ├── image3.jpg
│   └── image4.jpg
```

## 🔮 Future Improvements

- Real-time people detection through webcam.
- Display bounding boxes and detection confidence.
- Download categorized images as ZIP files.
- Add detection statistics and visual analytics.

---

**Developed using Python, YOLO & Streamlit.**

⭐ If you find this project interesting, consider giving it a star!
