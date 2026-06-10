import os
import sys
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib

app = Flask(__name__)
CORS(app)

# Load the model
model = None
scaler = None
try:
    model_path = os.path.join(os.path.dirname(__file__), "news_model.pkl")
    encoder_path = os.path.join(os.path.dirname(__file__), "label_encoder.pkl")
    model = joblib.load(model_path)
    encoder = joblib.load(encoder_path)
    print("-> Model loaded successfully!", flush=True)
except Exception as e:
    print(f"Error loading model: {e}", flush=True)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/predict/news_classification", methods=["POST"])
def predict():
    try:
        data = request.json
        news_title = data.get("news_title", "").strip()

        if not news_title:
            return jsonify({"success": False, "error": "News title cannot be empty"}), 400

        prediction_idx = int(model.predict([news_title])[0])
        probabilities = model.predict_proba([news_title])[0]

        category_label = str(encoder.classes_[prediction_idx])
        confidence = float(probabilities[prediction_idx]) * 100

        all_probs = {}
        for idx, cat in enumerate(encoder.classes_):
            all_probs[cat] = f"{probabilities[idx] * 100:.1f}%"

        explanation_map = {
            "BUSINESS": "finance, stocks, markets, company mergers, and economics.",
            "ENTERTAINMENT": "movies, celebrity news, music, pop culture, and television.",
            "HEALTH": "medical breakthroughs, wellness, diet, disease research, and public health.",
            "NATION": "domestic politics, local news, and national government policies.",
            "SCIENCE": "space exploration, physics, environment, archeology, and scientific studies.",
            "SPORTS": "competitions, matches, tournaments, athletes, and league results.",
            "TECHNOLOGY": "software, gadgets, AI, cybersecurity, and tech industry updates.",
            "WORLD": "international events, foreign relations, and global current affairs."
        }

        category_desc = explanation_map.get(category_label, "this subject matter.")
        explanation = (
            f"The news article has been classified as **{category_label}** with a confidence of **{confidence:.1f}%**. "
            f"The AI model parsed the wording in your title and detected phrases, vocabulary, and concepts highly specific to **{category_desc}**"
        )

        return jsonify({
            "success": True,
            "prediction": prediction_idx,
            "prediction_label": category_label,
            "confidence": f"{confidence:.1f}%",
            "explanation": explanation,
            "all_probabilities": all_probs,
            "raw_output": {
                "category": category_label,
                "confidence": confidence
            }
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(sys.exc_info()[1])}), 400

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
