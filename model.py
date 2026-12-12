
from transformers import pipeline

class SentimentAnalyzer:
    def __init__(self):
        self.classifier = pipeline(
            "sentiment-analysis",
            model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
        )

    def predict(self, text):
        results = self.classifier(text)
        label = results[0]["label"].lower()
        confidence = results[0]["score"]

        if confidence < 0.60:
            sentiment = "neutral"
        else:
            sentiment = label

        return {
            "text": text,
            "sentiment": sentiment,
            "confidence": round(confidence, 4)
        }
