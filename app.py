from flask import Flask, render_template, jsonify, request
import json
import os
import joblib
import numpy as np

app = Flask(__name__)

MODEL_PATH = "model/har_model.pkl"
SAMPLES_PATH = "model/samples.json"
METRICS_PATH = "model/metrics.json"

# Load files created by train_model.py
if not all(os.path.exists(p) for p in [MODEL_PATH, SAMPLES_PATH, METRICS_PATH]):
    raise FileNotFoundError(
        "ML files are missing. Run 'python train_model.py' before starting app.py."
    )

model = joblib.load(MODEL_PATH)

with open(SAMPLES_PATH, encoding="utf-8") as f:
    samples = json.load(f)

with open(METRICS_PATH, encoding="utf-8") as f:
    metrics = json.load(f)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/metrics")
def get_metrics():
    return jsonify(metrics)


@app.route("/api/samples")
def get_samples():
    # Do not send the full 561-feature vectors to the browser.
    # The browser only needs labels for its dropdown.
    return jsonify([
        {"id": i, "label": f"Test sample {i + 1}"}
        for i in range(len(samples))
    ])


@app.route("/api/predict", methods=["POST"])
def predict():
    body = request.get_json(silent=True) or {}
    sample_id = body.get("sample_id")

    try:
        sample_id = int(sample_id)
        if sample_id < 0 or sample_id >= len(samples):
            return jsonify({"error": "Please select a valid sample."}), 400

        item = samples[sample_id]
        features = np.array(item["features"], dtype=float).reshape(1, -1)

        prediction = str(model.predict(features)[0])
        result = {
            "prediction": prediction,
            "actual": item["actual"],
            "correct": prediction == item["actual"]
        }

        # Random Forest supports class probability estimates.
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            best_index = int(np.argmax(probabilities))
            result["confidence"] = round(float(probabilities[best_index]) * 100, 2)

        return jsonify(result)

    except (TypeError, ValueError):
        return jsonify({"error": "Sample ID must be a number."}), 400


if __name__ == "__main__":
    app.run(debug=True)
