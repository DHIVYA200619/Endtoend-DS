from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/")
def home():
    return "Diabetes Prediction API"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    values = np.array(list(data.values())).reshape(1, -1)
    values = scaler.transform(values)
    prediction = model.predict(values)

    return jsonify({"Prediction": int(prediction[0])})

if __name__ == "__main__":
    app.run(debug=True)
