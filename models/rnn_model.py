import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import os

class RNNPhishingDetector:
    """
    Recurrent Neural Network (LSTM) for phishing URL classification.
    """

    def __init__(self, max_len=200, vocab_size=5000, embedding_dim=64):
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.tokenizer = Tokenizer(num_words=vocab_size, char_level=True, oov_token='UNK')
        self.model = None

    def fit_tokenizer(self, texts):
        """
        Fits tokenizer on given text data.

        Parameters:
            texts (list): List of URL strings
        """
        self.tokenizer.fit_on_texts(texts)

    def preprocess(self, texts):
        """
        Tokenizes and pads the URL data.

        Parameters:
            texts (list): List of URL strings

        Returns:
            np.array: Padded sequences
        """
        sequences = self.tokenizer.texts_to_sequences(texts)
        return pad_sequences(sequences, maxlen=self.max_len)

    def build_model(self):
        """
        Builds and compiles the RNN model.
        """
        model = Sequential([
            Embedding(input_dim=self.vocab_size, output_dim=self.embedding_dim),
            LSTM(128, return_sequences=False),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        self.model = model

    def train(self, X_train, y_train, X_val, y_val, epochs=5, batch_size=128):
        """
        Trains the RNN model with class weighting.

        Parameters:
            X_train (np.array): Training data
            y_train (array): Training labels
            X_val (np.array): Validation data
            y_val (array): Validation labels
        """
        class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
        weight_dict = dict(enumerate(class_weights))

        self.model.fit(X_train, y_train, validation_data=(X_val, y_val),
                       epochs=epochs, batch_size=batch_size, verbose=2,
                       class_weight=weight_dict)

    def evaluate(self, X_test, y_test):
        """
        Evaluates the model on test data.

        Parameters:
            X_test (np.array): Test data
            y_test (array): Test labels

        Returns:
            dict: Classification metrics
        """
        preds = self.model.predict(X_test)
        preds = (preds > 0.4).astype(int)  # lowered threshold
        report = classification_report(y_test, preds, output_dict=True)
        print("RNN Classification Report:\n", classification_report(y_test, preds))
        return report

    def predict(self, url_list, return_confidence=False):
        """
        Predicts phishing or legitimate labels for URLs.

        Parameters:
            url_list (list): List of URL strings
            return_confidence (bool): If True, returns raw prediction score too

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
        Saves the RNN model to disk.

        Parameters:
            model_path (str): File path for model
        """
        self.model.save(model_path)

    def load_model(self, model_path):
        """
        Loads a saved RNN model.

        Parameters:
            model_path (str): File path of saved model
        """
        if os.path.exists(model_path):
            self.model = tf.keras.models.load_model(model_path)
        else:
            raise FileNotFoundError(f"No model found at {model_path}")
