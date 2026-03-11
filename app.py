from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/", methods=["GET","POST"])
def home():

    prediction = None

    if request.method == "POST":
        values = request.form["features"]
        values = list(map(int, values.split(",")))

        result = model.predict([values])[0]

        if result == 1:
            prediction = "⚠️ Phishing Website Detected"
        else:
            prediction = "✅ Legitimate Website"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
