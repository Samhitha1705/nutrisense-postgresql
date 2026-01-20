from flask import Flask, request, jsonify, render_template
from predict import predict_and_store

app = Flask(__name__)

# -----------------------------
# 1️⃣ Home page route
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------
# 2️⃣ Predict route
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    try:
        bmi, category = predict_and_store(
            age=int(data["age"]),
            gender=data["gender"],
            height=float(data["height"]),
            weight=float(data["weight"]),
            activity=data["activity"]
        )

        return jsonify({
            "bmi": round(bmi, 2),
            "category": category,
            "predicted_target": category  # send recommendation to match JS
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
