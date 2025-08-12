from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

class URLFeatureExtractor:
    """
    Extracts numerical features from URL text using TF-IDF vectorization.
    Suitable for traditional ML models like SVM.
    """

    def __init__(self, max_features=1000):
        self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=max_features)

    def fit_transform(self, X_train):
        """
        Fits the TF-IDF vectorizer and transforms the training data.

        Parameters:
            X_train (pd.Series or list): List of URLs

        Returns:
            sparse matrix: Transformed features
        """
        return self.vectorizer.fit_transform(X_train)

    def transform(self, X_test):
        """
        Transforms the test data using an already fitted vectorizer.

        Parameters:
            X_test (pd.Series or list): List of URLs

        Returns:
            sparse matrix: Transformed features
        """
        return self.vectorizer.transform(X_test)

    def save_vectorizer(self, filepath):
        """
        Saves the TF-IDF vectorizer to disk.

        Parameters:
            filepath (str): File path to save the vectorizer
        """
        with open(filepath, 'wb') as f:
            pickle.dump(self.vectorizer, f)

    def load_vectorizer(self, filepath):
        """
        Loads a saved TF-IDF vectorizer.

        Parameters:
            filepath (str): File path from where to load the vectorizer
        """
        with open(filepath, 'rb') as f:
            self.vectorizer = pickle.load(f)
