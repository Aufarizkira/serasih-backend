from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
import json

# =============================
# INIT APP
# =============================
app = Flask(__name__)
CORS(app)

# =============================
# LOAD CATEGORY INFO FROM JSON
# =============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "data", "categories.json")

with open(JSON_PATH, 'r') as f:
    CATEGORY_INFO = json.load(f)

# =============================
# LOAD MODEL
# =============================
MODEL_PATH = os.path.join(BASE_DIR, "model", "waste_model.h5")
model = tf.keras.models.load_model(MODEL_PATH)

# =============================
# CLASS NAMES (HARUS SESUAI DATASET)
# =============================
CLASS_NAMES = [
    "botol",
    "elektronik",
    "kaca",
    "kardus",
    "kertas",
    "logam",
    "organik",
    "plastik"
]

# =============================
# IMAGE PREPROCESS
# =============================
def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# =============================
# ROUTES
# =============================
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "SERASIH API is running"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        image_bytes = file.read()
        processed_image = preprocess_image(image_bytes)

        predictions = model.predict(processed_image)[0]
        predicted_index = np.argmax(predictions)

        label = CLASS_NAMES[predicted_index]
        confidence = float(predictions[predicted_index]) * 100

        info = CATEGORY_INFO.get(label, {})

        return jsonify({
            "label": info.get("name", label.capitalize()),
            "confidence": round(confidence, 2),
            "description": info.get("description", "-"),
            "recycling": info.get("recycling", "-"),
            "decomposition_time": info.get("decomposition_time", "-"),
            "environment_contribution": info.get("environment_contribution", "-"),
            "environmental_impact": info.get("environmental_impact", "-")
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# =============================
# RUN SERVER
# =============================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)