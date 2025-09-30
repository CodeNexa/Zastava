
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

clf_model = joblib.load("../models/rf_model.joblib")
reg_model = joblib.load("../models/rf_regressor.joblib")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    X = np.array([[data["temperature"], data["vibration"], data["pressure"]]])
    clf_pred = clf_model.predict(X)[0]
    reg_pred = reg_model.predict(X)[0]
    return jsonify({
        "failure_prediction": int(clf_pred),
        "temperature_forecast": float(reg_pred)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
