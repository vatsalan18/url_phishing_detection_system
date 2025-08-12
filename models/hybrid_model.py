import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, MaxPooling1D, LSTM, Dropout, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import os

class HybridPhishingDetector:
    """
    Hybrid CNN + LSTM model for phishing URL classification.
    """

    def __init__(self, max_len=200, vocab_size=5000, embedding_dim=64):
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.tokenizer = Tokenizer(num_words=vocab_size, char_level=True, oov_token='UNK')
        self.model = None

    def fit_tokenizer(self, texts):
        """
        Fits tokenizer on the dataset.

        Parameters:
            texts (list): List of raw URL strings
        """
        self.tokenizer.fit_on_texts(texts)

    def preprocess(self, texts):
        """
        Tokenizes and pads sequences.

        Parameters:
            texts (list): List of raw URL strings

        Returns:
            np.array: Padded sequences
        """
        sequences = self.tokenizer.texts_to_sequences(texts)
        return pad_sequences(sequences, maxlen=self.max_len)

    def build_model(self):
        """
        Builds and compiles the hybrid CNN + LSTM model.
        """
        model = Sequential([
            Embedding(input_dim=self.vocab_size, output_dim=self.embedding_dim),
            Conv1D(64, kernel_size=5, activation='relu'),
            MaxPooling1D(pool_size=2),
            LSTM(64),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        self.model = model

    def train(self, X_train, y_train, X_val, y_val, epochs=5, batch_size=128):
        """
        Trains the hybrid model with class weighting.

        Parameters:
            X_train (np.array): Training sequences
            y_train (array): Training labels
            X_val (np.array): Validation sequences
            y_val (array): Validation labels
        """
        class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
        weight_dict = dict(enumerate(class_weights))

        self.model.fit(X_train, y_train, validation_data=(X_val, y_val),
                       epochs=epochs, batch_size=batch_size, verbose=2,
                       class_weight=weight_dict)

    def evaluate(self, X_test, y_test):
        """
        Evaluates the hybrid model.

        Parameters:
            X_test (np.array): Test sequences
            y_test (array): Test labels

        Returns:
            dict: Classification metrics
        """
        preds = self.model.predict(X_test)
        preds = (preds > 0.4).astype(int)  # lowered threshold
        report = classification_report(y_test, preds, output_dict=True)
        print("Hybrid Model Classification Report:\n", classification_report(y_test, preds))
        return report

    def predict(self, url_list, return_confidence=False):
        """
        Predicts phishing or legitimate status of URLs.

        Parameters:
            url_list (list): List of URL strings
            return_confidence (bool): If True, return prediction confidence

        Returns:
            list: Predictions (0 = legitimate, 1 = phishing)
        """
        X_input = self.preprocess(url_list)
        preds = self.model.predict(X_input)
        if return_confidence:
            return (preds > 0.4).astype(int), preds
        return (preds > 0.4).astype(int)

    def save_model(self, model_path):
        """
        Saves the hybrid model.

        Parameters:
            model_path (str): Destination path
        """
        self.model.save(model_path)

    def load_model(self, model_path):
        """
        Loads a saved hybrid model.

        Parameters:
            model_path (str): Source path
        """
        if os.path.exists(model_path):
            self.model = tf.keras.models.load_model(model_path)
        else:
            raise FileNotFoundError(f"No model found at {model_path}")
