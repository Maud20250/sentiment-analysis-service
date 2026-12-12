
from flask import Flask, request, jsonify
from model import SentimentAnalyzer

app = Flask(__name__)

analyzer = SentimentAnalyzer()


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Sentiment Analysis API",
        "status": "running"
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy"
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not data or "text" not in data:
        return jsonify({"error": "Please provide a text field"}), 400

    texts = data["text"]

    if isinstance(texts, str):
        texts = [texts]
    elif not isinstance(texts, list) or not all(
        isinstance(text, str) for text in texts
    ):
        return jsonify({"error": "Text must be a string or a list of strings"}), 400

    if not texts:
        return jsonify({"error": "Text list cannot be empty"}), 400

    results = [analyzer.predict(text) for text in texts]

    return jsonify({"predictions": results})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
