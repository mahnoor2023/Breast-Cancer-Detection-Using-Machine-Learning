from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pk1", "rb"))
scaler = pickle.load(open("scaler.pk1", "rb"))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    raw_features = request.form["feature"]

    features_list = [float(x.strip()) for x in raw_features.split(",")]

    np_features = np.array(features_list).reshape(1, -1)

    np_features = scaler.transform(np_features)

    pred = model.predict(np_features)

    result = "Cancer" if pred[0] == 1 else "Not Cancer"

    return render_template("index.html", message=result)

if __name__ == "__main__":
    app.run(debug=True)
