import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from sklearn.base import BaseEstimator
import joblib

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers, models, Input
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Concatenate, BatchNormalization, SpatialDropout1D
from tensorflow.keras.models import Model
import tensorflow as tf
from sklearn.preprocessing import StandardScaler




class ModelTrainer:
    """
    Clase para entrenar modelos de clasificación para sentimiento.
    Diseñada para trabajar con datos enriquecidos (embeddings + features externas).
    """

    def __init__(
        self,
        df: pd.DataFrame =None,
        target_col: str= 'label',
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42,
        df_test: Optional[pd.DataFrame] = None,
    ):
        self.df = df
        self.target_col = target_col
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.df_test = df_test
        self.scaler = StandardScaler()
        self.max_len = 200
        self.max_words = 10000
        self.tokenizer = Tokenizer(num_words=self.max_words)

        self.best_model: Optional[BaseEstimator] = None
        self.metrics: Dict[str, Any] = {}
        self.tabular_cols = [
            "emotion_disgust", "emotion_anger", "emotion_neutral",
            "emotion_sadness", "emotion_surprise", "emotion_joy", "emotion_fear",
            "adjetivos", "adjetivos_comparativos", "adjetivos_superlativos",
            "vader", "polarity", "subjectivity", "caps_ratio"
        ]

    def _save_scaler(self, path: str="scaler.joblib"):
        joblib.dump(self.scaler, path)

    def _load_scaler(self, path: str="scaler.joblib"):
        self.scaler = joblib.load(path)

    def _save_tokenizer(self, path: str="tokenizer.joblib"):
        joblib.dump(self.tokenizer, path)
    
    def _load_tokenizer(self, path: str="tokenizer.joblib"):
        self.tokenizer = joblib.load(path)

    def process_train_data(self):
        self.y_train = self.df["label"].astype(int).values
        X = self.df['text'].astype(str)

        self.tokenizer.fit_on_texts(X)
        self._save_tokenizer()
        X_seq = self.tokenizer.texts_to_sequences(X)
        X_pad = pad_sequences(X_seq, maxlen=self.max_len)

        X_tab = self.df[self.tabular_cols].values
        X_tab_scaled = self.scaler.fit_transform(X_tab)
        self._save_scaler()

        return X_pad, X_tab_scaled, len(self.tabular_cols)

    def build_lstm_hybrid_model(self, tabular_dim, max_words=10000, max_len=200):
        text_input = Input(shape=(max_len,), name="text_input")
        x = Embedding(input_dim=max_words, output_dim=128, input_length=max_len)(text_input)
        x = SpatialDropout1D(0.4)(x)
        x = LSTM(64, dropout=0.35, recurrent_dropout=0.35, return_sequences=False, kernel_regularizer=tf.keras.regularizers.l2(1e-4)
                 )(x)
        # x = Dense(64, activation="relu")(x)
        x = Dropout(0.35)(x)
        x = BatchNormalization()(x)

        # ----------- TABULAR BRANCH -----------
        tab_input = Input(shape=(tabular_dim,), name="tabular_input")
        t = Dense(32, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(tab_input)
        t = Dropout(0.3)(t)
        t = BatchNormalization()(t)

        # ----------- CONCATENATE -----------
        combined = Concatenate()([x, t])
        z = Dense(32, activation="relu")(combined)
        z = Dropout(0.35)(z)

        output = Dense(1, activation="sigmoid", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(z)

        model = Model(inputs=[text_input, tab_input], outputs=output)

        model.compile(
            loss="binary_crossentropy",
            optimizer="adam",
            metrics=["accuracy"],

        )

        return model

    # -------------------------------------------------
    #                  2. ENTRENAMIENTO
    # -------------------------------------------------
    def train(self, epochs=10, batch_size=32):
        X_pad, tabular_data, tabular_dim = self.process_train_data()
        X_train, X_test, tabular_train, tabular_test, y_train, y_test = train_test_split(X_pad, tabular_data,  self.y_train, test_size=0.2, random_state=42)

        model = self.build_lstm_hybrid_model(tabular_dim=tabular_dim, max_words=self.max_words, max_len=self.max_len)
        model.fit(
            {"text_input": X_train, "tabular_input": tabular_train}
            , y_train, epochs=epochs, batch_size=batch_size, validation_split=0.1)
        loss, acc = model.evaluate({"text_input": X_test, "tabular_input": tabular_test}, y_test)

        accuracy = accuracy_score(y_test, model.predict({"text_input": X_test, "tabular_input": tabular_test}) > 0.5)
        f1 = f1_score(y_test, model.predict({"text_input": X_test, "tabular_input": tabular_test}) > 0.5)
        roc_auc = roc_auc_score(y_test, model.predict({"text_input": X_test, "tabular_input": tabular_test}))

        self.best_model = model

        return model, {
            "accuracy": accuracy,
            "f1_score": f1,
            "roc_auc": roc_auc
        }

    # -------------------------------------------------
    #                  3. VALIDACIÓN
    # -------------------------------------------------
    def evaluate(self, test_data: pd.DataFrame):
        self._load_tokenizer()
        self._load_scaler()
        model = self.load_model("lstm_hybrid_model.joblib")
        y_test = test_data["label"].astype(int).values
        X = test_data['text'].astype(str)
        X_seq = self.tokenizer.texts_to_sequences(X)
        X_pad = pad_sequences(X_seq, maxlen=self.max_len)

        X_tab = test_data[self.tabular_cols].values
        X_tab_scaled = self.scaler.transform(X_tab)
        y_pred_prob = self.model.predict({"text_input": X_pad, "tabular_input": X_tab_scaled})
        y_pred = (y_pred_prob > 0.5).astype(int)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_prob)
        report = classification_report(y_test, y_pred, output_dict=True)
        self.metrics = {
            "accuracy": accuracy,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "classification_report": report
        }

        return self.metrics

    def predict(self, processed_query: Dict[str, Any], model):
        self._load_tokenizer()
        self._load_scaler()
        X_seq = self.tokenizer.texts_to_sequences([processed_query['text']])
        X_pad = pad_sequences(X_seq, maxlen=self.max_len)

        X_tab = np.array([[processed_query[col] for col in self.tabular_cols]])
        X_tab_scaled = self.scaler.transform(X_tab)
        prediction = model.predict({"text_input": X_pad, "tabular_input": X_tab_scaled})
        return 'positive' if prediction[0][0] > 0.5 else 'negative', prediction[0][0]


    # -------------------------------------------------
    #                  4. GUARDAR MODELO
    # -------------------------------------------------
    def save_model(self, path: str):
        if self.best_model is None:
            raise RuntimeError("No hay modelo entrenado para guardar.")

        joblib.dump(self.best_model, path)

    # -------------------------------------------------
    #       5. CARGAR MODELO (por si quieres reusar)
    # -------------------------------------------------
    @staticmethod
    def load_model(path: str):
        return joblib.load(path)
