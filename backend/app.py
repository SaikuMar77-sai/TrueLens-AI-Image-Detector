from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import json
import os

from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D, Input
)

app = Flask(__name__)
CORS(app)

# ── Paths ─────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "vgg16_compatible.h5")
STATS_PATH = os.path.join(BASE_DIR, "model_stats.json")

# ── Startup ───────────────────────────────────────────────
print("=" * 50)
print("  AI Image Detector — Starting...")
print("=" * 50)

if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model not found: {MODEL_PATH}")
    exit(1)

if not os.path.exists(STATS_PATH):
    print(f"ERROR: Stats not found: {STATS_PATH}")
    exit(1)

# ── Build model architecture ──────────────────────────────
print("Building model architecture...")
inputs     = Input(shape=(224, 224, 3), name='input_1')
base_model = VGG16(weights=None, include_top=False, input_tensor=inputs)

x      = base_model.output
x      = GlobalAveragePooling2D()(x)
x      = Dense(512, activation='relu')(x)
x      = Dropout(0.4)(x)
x      = Dense(256, activation='relu')(x)
x      = Dropout(0.3)(x)
output = Dense(2, activation='softmax')(x)

model = Model(inputs=inputs, outputs=output)

# ── Load weights ──────────────────────────────────────────
print("Loading weights... please wait...")
model.load_weights(MODEL_PATH)
print("✅ Model loaded successfully!")

# ── Load stats ────────────────────────────────────────────
with open(STATS_PATH, "r") as f:
    model_stats = json.load(f)

print(f"✅ Accuracy : {model_stats['overall_accuracy']}%")
print("=" * 50)
print("🚀 Server running at http://localhost:5000")
print("=" * 50)

CLASS_NAMES = model_stats.get("classes", ["ai", "real"])
IMG_SIZE    = (224, 224)


# ── Routes ────────────────────────────────────────────────
@app.route('/', methods=['GET'])
def home():
    return jsonify({
        "status"  : "running",
        "message" : "AI Image Detector is live!",
        "accuracy": f"{model_stats['overall_accuracy']}%"
    })


@app.route('/model-stats', methods=['GET'])
def get_model_stats():
    return jsonify(model_stats)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({
                "error" : "No file uploaded",
                "status": "failed"
            }), 400

        file = request.files['file']

        if file.filename == '':
            return jsonify({
                "error" : "No file selected",
                "status": "failed"
            }), 400

        # Read and preprocess image
        img_bytes = file.read()
        img       = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img       = img.resize(IMG_SIZE)

        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        predictions = model.predict(img_array, verbose=0)
        class_idx   = int(np.argmax(predictions[0]))
        confidence  = float(predictions[0][class_idx]) * 100
        ai_prob     = float(predictions[0][0]) * 100
        real_prob   = float(predictions[0][1]) * 100

        label = CLASS_NAMES[class_idx]
        is_ai = (label.lower() == 'ai')

        result = {
            "prediction"   : "AI Generated" if is_ai else "Real Image",
            "confidence"   : round(confidence, 2),
            "is_ai"        : is_ai,
            "probabilities": {
                "AI Generated": round(ai_prob, 2),
                "Real"        : round(real_prob, 2)
            },
            "status": "success"
        }

        print(f"[Predict] {result['prediction']} | "
              f"Confidence: {result['confidence']}%")
        return jsonify(result)

    except Exception as e:
        print(f"[Error] {str(e)}")
        return jsonify({
            "error" : str(e),
            "status": "failed"
        }), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
