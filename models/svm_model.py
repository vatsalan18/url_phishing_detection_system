import os
import joblib
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score

class SVMPhishingDetector:
    """
    Trains and evaluates a Linear SVM for phishing URL classification.
    """

    def __init__(self):
        self.model = LinearSVC(dual='auto')

    def train(self, X_train, y_train):
        """
        Trains the SVM model.

        Parameters:
            X_train (sparse matrix): Feature matrix
            y_train (array): Labels
        """
        self.model.fit(X_train, y_train)

    def evaluate(self, X_test, y_test):
        """
        Evaluates the model on the test data.

        Parameters:
            X_test (sparse matrix): Feature matrix
            y_test (array): Labels

        Returns:
            dict: Classification metrics
        """
        predictions = self.model.predict(X_test)
        report = classification_report(y_test, predictions, output_dict=True)
        accuracy = accuracy_score(y_test, predictions)
        print("SVM Classification Report:\n", classification_report(y_test, predictions))
        print("SVM Accuracy:", accuracy)
        return report

    def predict(self, url_features):
        """
        Predicts the class of a URL based on its feature vector.

        Parameters:
            url_features (sparse matrix): Transformed feature vector of a single URL

        Returns:
            int: Predicted label (0 = legitimate, 1 = phishing)
        """
        return self.model.predict(url_features)

    def save_model(self, filepath):
        """
        Saves the trained SVM model.

        Parameters:
            filepath (str): Path to save the model
        """
        joblib.dump(self.model, filepath)

    def load_model(self, filepath):
        """
        Loads a pre-trained SVM model.

        Parameters:
            filepath (str): Path to the model file
        """
        if os.path.exists(filepath):
            self.model = joblib.load(filepath)
        else:
            raise FileNotFoundError(f"Model file not found: {filepath}")
