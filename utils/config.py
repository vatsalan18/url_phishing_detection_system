# === Dataset Path ===
DATA_PATH = "data/phishing_url_dataset.csv"

# === Model Save Paths ===
MODEL_DIR = "trained_models/"
SVM_MODEL_PATH = MODEL_DIR + "svm_model.pkl"
CNN_MODEL_PATH = MODEL_DIR + "cnn_model.keras"
RNN_MODEL_PATH = MODEL_DIR + "rnn_model.keras"
HYBRID_MODEL_PATH = MODEL_DIR + "hybrid_model.keras"
VECTORIZER_PATH = MODEL_DIR + "tfidf_vectorizer.pkl"

# === TF-IDF Vectorizer Settings ===
TFIDF_MAX_FEATURES = 1000

# === Neural Network Settings ===
VOCAB_SIZE = 5000
MAX_LEN = 200
EMBEDDING_DIM = 64

# === Training Parameters ===
EPOCHS = 5
BATCH_SIZE = 128
TEST_SPLIT = 0.2
RANDOM_STATE = 42

# === Prediction Threshold for Neural Models ===
THRESHOLD = 0.4  # Adjusted to improve phishing recall

# === Result Paths ===
RESULT_DIR = "results/"
METRICS_CSV_PATH = RESULT_DIR + "model_metrics.csv"
COMPARISON_PLOT_PATH = RESULT_DIR + "comparison_plot.png"
