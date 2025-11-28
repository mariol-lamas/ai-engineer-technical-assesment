from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters  import RecursiveCharacterTextSplitter
from transformers import pipeline
from transformers import AutoTokenizer
import nltk
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')


class EnrichmentEngine:

    def __init__(self):
        self.emotion_model = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", top_k=None)
        self.tokenizer = AutoTokenizer.from_pretrained("j-hartmann/emotion-english-distilroberta-base")
        self.max_len = self.tokenizer.model_max_length
    
    def _chunk_text_overlap(self, text:str, overlap: int = 50) -> list:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.max_len - overlap,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_text(text)
        return chunks

    def _calculate_mean_emotions(self, text_chunks: list) -> dict:
        emotion_sums = {}
        for chunk in text_chunks:
            results = self.emotion_model(chunk)[0]
            for item in results:
                label = 'emotion_' + item["label"]
                emotion_sums[label] = emotion_sums.get(label, 0) + item["score"]

        mean_emotions = {k: v / len(text_chunks) for k, v in emotion_sums.items()}
        return mean_emotions

    def extract_emotions(self, text: str) -> dict:
        chunks = self._chunk_text_overlap(text)
        emotions = self._calculate_mean_emotions(chunks)
        return emotions
    
    def count_adjectives_nltk(self, text: str) -> int:
        tokens = nltk.word_tokenize(text)
        tagged = nltk.pos_tag(tokens)
        return {
            'adjetivos': sum(1 for word, pos in tagged if pos in ["JJ", "JJR", "JJS"]),
            'adjetivos_comparativos': sum(1 for word, pos in tagged if pos == "JJR"),
            'adjetivos_superlativos': sum(1 for word, pos in tagged if pos == "JJS"),
        }

    def run(self, text: str) -> dict:
        return {
            **self.extract_emotions(text),
            **self.count_adjectives_nltk(text)
        }
