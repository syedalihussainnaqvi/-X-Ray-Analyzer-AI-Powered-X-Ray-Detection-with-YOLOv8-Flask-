"""
X-Ray Analyzer — Flask API Server
Connects the HTML frontend to the YOLO model (best.pt).

Endpoint:  POST /predict
Body:      multipart/form-data  →  field name: "image"
Response:  { "output_image": "<base64-encoded PNG>" }
"""

import io
import base64
import tempfile
import os
from pathlib import Path

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import numpy as np

# ─── App setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # Allow requests from the HTML file (file:// origin)

# ─── Model loading ────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
MODEL_PATH = BASE_DIR / "x_ray_model_test" / "best.pt"

print(f"[INFO] Loading model from: {MODEL_PATH}")
model = YOLO(str(MODEL_PATH))
print("[INFO] Model loaded successfully ✅")

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    """Serve the HTML frontend directly from Flask."""
    html_path = BASE_DIR / "xray-analyzer.html"
    return send_file(str(html_path))


@app.route("/predict", methods=["POST"])
def predict():
    # ── 1. Validate upload ────────────────────────────────────────────────────
    if "image" not in request.files:
        return jsonify({"error": "No image field found in the request."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename — no file was selected."}), 400

    allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_extensions:
        return jsonify({"error": f"Unsupported file type: {ext}"}), 400

    # ── 2. Save to a temp file so YOLO can read it ────────────────────────────
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp_path = tmp.name
        file.save(tmp_path)

    try:
        # ── 3. Run YOLO inference ─────────────────────────────────────────────
        results = model(tmp_path)          # list of Results objects
        result  = results[0]               # first (and only) result

        # ── 4. Render annotated image ─────────────────────────────────────────
        # result.plot() returns a numpy array (BGR)
        annotated_bgr = result.plot()

        # Convert BGR → RGB, then to PIL Image, then to base64 PNG
        annotated_rgb = annotated_bgr[..., ::-1]          # flip channel order
        pil_img       = Image.fromarray(annotated_rgb.astype(np.uint8))

        buffer = io.BytesIO()
        pil_img.save(buffer, format="PNG")
        b64_string = base64.b64encode(buffer.getvalue()).decode("utf-8")

        # ── 5. Return ─────────────────────────────────────────────────────────
        return jsonify({
            "output_image": b64_string,          # HTML reads this field
            "detections":   len(result.boxes) if result.boxes is not None else 0,
            "status":       "success"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        # Always clean up the temp file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("[INFO] Starting server at http://localhost:5000")
    print("[INFO] Press Ctrl+C to stop")
    app.run(host="0.0.0.0", port=5000, debug=False)
