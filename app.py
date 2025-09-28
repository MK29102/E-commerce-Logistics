from flask import Flask, request, jsonify
import joblib
import pandas as pd

# Load the full pipeline (preprocessing + model)
pipeline = joblib.load("Models/best_xgb_pipeline.pkl")
app = Flask(__name__)

@app.route("/")
def home():
    return "Flask XGBoost Pipeline API Running!"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get JSON data with feature values from request body
        data = request.get_json(force=True)

        # Convert input to DataFrame — expects dict of column:value pairs for one row
        df = pd.DataFrame([data])

        # Make prediction and prediction probabilities
        pred = pipeline.predict(df)[0]
        proba = pipeline.predict_proba(df)[0].tolist()

        return jsonify({
            "prediction": int(pred),
            "probabilities": proba
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)
