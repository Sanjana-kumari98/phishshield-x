"""PhishShield-X Flask backend. Run: python app.py"""
import os, json, time
from flask import Flask, request, jsonify, render_template
import numpy as np
from features import (normalize, encode_chars, extract_features,
                      get_signals, heuristic_score)

app = Flask(__name__)
MODEL = SCALER = None
if os.path.exists("model.keras") and os.path.exists("scaler.pkl"):
    import joblib, tensorflow as tf
    MODEL = tf.keras.models.load_model("model.keras")
    SCALER = joblib.load("scaler.pkl")
METRICS = json.load(open("metrics.json")) if os.path.exists("metrics.json") else None


def risk_level(p):
    return "SAFE" if p < 0.30 else "SUSPICIOUS" if p < 0.70 else "PHISHING"


def predict(url):
    url = normalize(url)
    if MODEL is None:
        return heuristic_score(url)
    c = np.array([encode_chars(url)], dtype="int32")
    f = SCALER.transform([extract_features(url)]).astype("float32")
    return float(MODEL([c, f], training=False).numpy()[0][0])


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/predict")
def api_predict():
    url = ((request.get_json(silent=True) or {}).get("url") or "").strip()
    if len(url) < 4 or len(url) > 2000:
        return jsonify(error="Enter a URL between 4 and 2000 characters."), 400
    t = time.perf_counter()
    p = predict(url)
    return jsonify(
        url=normalize(url), probability=round(p, 4), risk=risk_level(p),
        signals=get_signals(url), mode="model" if MODEL else "demo",
        latency_ms=round((time.perf_counter() - t) * 1000, 2),
    )


@app.get("/api/info")
def info():
    return jsonify(mode="model" if MODEL else "demo", metrics=METRICS)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
