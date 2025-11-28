#Preprocessing class
import re
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

class TextPreprocessor:

    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()

    def clean_text(self, text: str) -> str:
        text = re.sub(r"<.*?>", "", text)
        text = re.sub(r"[^A-Za-z0-9\s.,!?']", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def get_stylistic_features(self, text: str) -> dict:
        words = text.split()
        sentences = re.split(r"[.!?]", text)
        caps = sum(1 for w in words if w.isupper())
        avg_sentence_len = sum(len(s.split()) for s in sentences if s) / max(1, len(sentences))

        return {
            "avg_sentence_length": avg_sentence_len,
            "caps_ratio": caps / max(1, len(words)),
            "word_count": len(words)
        }

    def get_prelexical_sentiment(self, text: str) -> dict:
        vader_score = self.vader.polarity_scores(text)["compound"]
        tb = TextBlob(text)
        return {
            "vader": vader_score,
            "polarity": tb.sentiment.polarity,
            "subjectivity": tb.sentiment.subjectivity
        }

    def run(self, raw_text: str) -> dict:
        cleaned = self.clean_text(raw_text)
        return {
            "cleaned_text": cleaned,
            "features": {
                **self.get_stylistic_features(cleaned),
                **self.get_prelexical_sentiment(cleaned)
            }
        }
