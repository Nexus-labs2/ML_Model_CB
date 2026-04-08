from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = [[
        data["board1_power"],
        data["board2_power"],
        data["board3_power"],
        data["board4_power"],
        data["temperature"],
        data["gas"]
    ]]

    prediction = model.predict(features)[0]

    return jsonify({
        "risk": prediction,
        "message": "ML Prediction Active"
    })

# Run server
import os
port = int(os.environ.get("PORT", 5000))
app.run(host="0.0.0.0", port=port)