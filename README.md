# 🩻 X-Ray Analyzer — AI-Powered X-Ray Detection with YOLOv8 & Flask

X-Ray Analyzer is an intelligent, AI-driven web application designed to
detect abnormalities in X-ray images using a custom-trained YOLOv8
object detection model. The system processes uploaded X-ray scans in
real-time and returns a fully annotated result — complete with bounding
boxes, detection labels, and a total detection count — all delivered
through a clean, modern browser interface.

Built on a well-structured three-layer architecture, the project
combines the power of deep learning inference, a lightweight REST API
backend, and a polished single-file frontend to deliver a seamless,
end-to-end diagnostic experience — with no additional frameworks or
installations required on the client side.

---

## ✨ Key Features

- **Real-Time Detection** — Analyzes X-ray images instantly using a
  custom-trained YOLOv8 model and returns annotated results in seconds
- **Intuitive Upload Interface** — Supports both drag-and-drop and
  Click-to-upload for a smooth user experience
- **Visual Annotations** — Outputs bounding boxes with confidence
  scores drawn directly on the analyzed image
- **Detection Summary** — Displays the total number of detected
  findings after every analysis
- **One-Click Download** — Allows users to save the annotated result
  image with a single click
- **Animated Scan Overlay** — A scan-line animation provides visual
  Feedback during the inference process
- **Lightweight & Portable** — The entire frontend is a single HTML
  file requiring no build tools or package managers

---

## 🛠️ Technology Stack

| Layer             | Technology                          |
|-------------------|-------------------------------------|
| Machine Learning  | YOLOv8 — Ultralytics                |
| Backend Server    | Python, Flask, Flask-CORS           |
| Frontend          | HTML5, CSS3, Vanilla JavaScript     |
| Image Processing  | Pillow, NumPy                       |

---

## 🚀 Getting Started

Follow the steps below to run the project locally on your machine.

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

**Step 1 — Clone the repository**
```bash
git clone https://github.com/syedalihussainnaqvi/-X-Ray-Analyzer-AI-Powered-X-Ray-Detection-with-YOLOv8-Flask-.git
cd x_ray_model_test
```

**Step 2 — Install the required dependencies**
```bash
pip install flask flask-cors ultralytics pillow numpy
```

**Step 3 — Start the Flask server**
```bash
python app.py
```

**Step 4 — Launch the application**

Open your browser and navigate to:
```
http://localhost:5000
```
The frontend interface will load automatically and is ready to use.

---

## 📁 Project Structure

```
x_ray_model_test/
│
├── app.py                  # Flask REST API — handles inference requests
├── xray-analyzer.html      # Frontend GUI — fully self-contained
├── test_model.py           # Batch testing script for offline inference
│
├── best.pt                 # Trained YOLOv8 model weights
│
└── images/                 # Sample X-ray dataset (85 images)
```

---

## 🔄 Application Workflow

```
User Uploads X-Ray Image
        │
        ▼
Frontend sends image → POST /predict (Flask API)
        │
        ▼
Flask validates and temporarily saves the image
        │
        ▼
YOLOv8 model runs inference on the image
        │
        ▼
Annotated result converted to Base64 PNG
        │
        ▼
JSON response returned → { output_image, detections, status }
        │
        ▼
Frontend renders annotated image + detection count
        │
        ▼
User downloads the result (optional)
```

---

## 🖼️ Supported Image Formats

The application accepts the following input formats:

**JPG · JPEG · PNG · BMP · TIFF**

---

## 📌 Additional Notes

- The YOLOv8 model (best.pt) is loaded once at server startup,
  ensuring fast and consistent inference across repeated requests
  without reloading overhead.
- CORS is fully enabled, allowing the frontend and backend to operate
  independently on different origins if required.
- The batch testing script (test_model.py) can be used to run
  predictions across all images in the /images/ directory without
  launching the web interface — useful for offline evaluation.

---

## ⚠️ Disclaimer

This project has been developed strictly for **educational and research
purposes**. It is not certified, validated, or intended for use as a
clinical diagnostic tool. Any medical decisions should always be made
in consultation with a qualified and licensed healthcare professional.

---

*Built with precision. Powered by artificial intelligence.*
