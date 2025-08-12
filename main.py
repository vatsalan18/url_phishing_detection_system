import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from preprocessing.clean_data import load_and_clean_data
from preprocessing.feature_extraction import URLFeatureExtractor
from utils.helper import split_data
from utils import config as cfg

from models.svm_model import SVMPhishingDetector
from models.cnn_model import CNNPhishingDetector
from models.rnn_model import RNNPhishingDetector
from models.hybrid_model import HybridPhishingDetector

from evaluation.evaluate_models import summarize_model_reports, plot_model_comparison

# === Create directories ===
os.makedirs(cfg.MODEL_DIR, exist_ok=True)
os.makedirs(cfg.RESULT_DIR, exist_ok=True)

# === Helper functions ===
def save_classification_report(report_dict, model_name):
    path = f"{cfg.RESULT_DIR}/classification_report_{model_name.lower()}.txt"
    with open(path, "w") as f:
        for label in ["0", "1"]:
            f.write(f"Class {label}: Precision={report_dict[label]['precision']:.4f}, Recall={report_dict[label]['recall']:.4f}, F1={report_dict[label]['f1-score']:.4f}\n")
        f.write(f"\nAccuracy: {report_dict['accuracy']:.4f}\n")

def save_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Legit", "Phish"], yticklabels=["Legit", "Phish"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"{cfg.RESULT_DIR}/confusion_matrix_{model_name.lower()}.png")
    plt.close()

# === Load and preprocess data (with optional augmentation) ===
X_raw, y = load_and_clean_data(cfg.DATA_PATH, augment=True)
X_train_raw, X_test_raw, y_train, y_test = split_data(X_raw, y, test_size=cfg.TEST_SPLIT, random_state=cfg.RANDOM_STATE)

model_reports = {}

# === SVM Model ===
print("\n=== Training SVM Model ===")
vec = URLFeatureExtractor(max_features=cfg.TFIDF_MAX_FEATURES)
X_train_vec = vec.fit_transform(X_train_raw)
X_test_vec = vec.transform(X_test_raw)

svm = SVMPhishingDetector()
svm.train(X_train_vec, y_train)
report_svm = svm.evaluate(X_test_vec, y_test)
y_pred_svm = svm.model.predict(X_test_vec)

svm.save_model(cfg.SVM_MODEL_PATH)
vec.save_vectorizer(cfg.VECTORIZER_PATH)
model_reports["SVM"] = report_svm
save_classification_report(report_svm, "SVM")
save_confusion_matrix(y_test, y_pred_svm, "SVM")

# === CNN Model ===
print("\n=== Training CNN Model ===")
cnn = CNNPhishingDetector(max_len=cfg.MAX_LEN, vocab_size=cfg.VOCAB_SIZE, embedding_dim=cfg.EMBEDDING_DIM)
cnn.fit_tokenizer(X_train_raw)
cnn.build_model()
X_train_seq = cnn.preprocess(X_train_raw)
X_test_seq = cnn.preprocess(X_test_raw)
cnn.train(X_train_seq, y_train, X_test_seq, y_test, epochs=cfg.EPOCHS, batch_size=cfg.BATCH_SIZE)
report_cnn = cnn.evaluate(X_test_seq, y_test)
y_pred_cnn = cnn.model.predict(X_test_seq)
y_pred_cnn = (y_pred_cnn >= cfg.THRESHOLD).astype(int)

cnn.save_model(cfg.CNN_MODEL_PATH)
model_reports["CNN"] = report_cnn
save_classification_report(report_cnn, "CNN")
save_confusion_matrix(y_test, y_pred_cnn, "CNN")

# === RNN Model ===
print("\n=== Training RNN Model ===")
rnn = RNNPhishingDetector(max_len=cfg.MAX_LEN, vocab_size=cfg.VOCAB_SIZE, embedding_dim=cfg.EMBEDDING_DIM)
rnn.fit_tokenizer(X_train_raw)
rnn.build_model()
X_train_seq_rnn = rnn.preprocess(X_train_raw)
X_test_seq_rnn = rnn.preprocess(X_test_raw)
rnn.train(X_train_seq_rnn, y_train, X_test_seq_rnn, y_test, epochs=cfg.EPOCHS, batch_size=cfg.BATCH_SIZE)
report_rnn = rnn.evaluate(X_test_seq_rnn, y_test)
y_pred_rnn = rnn.model.predict(X_test_seq_rnn)
y_pred_rnn = (y_pred_rnn >= cfg.THRESHOLD).astype(int)

rnn.save_model(cfg.RNN_MODEL_PATH)
model_reports["RNN"] = report_rnn
save_classification_report(report_rnn, "RNN")
save_confusion_matrix(y_test, y_pred_rnn, "RNN")

# === Hybrid Model ===
print("\n=== Training Hybrid Model ===")
hybrid = HybridPhishingDetector(max_len=cfg.MAX_LEN, vocab_size=cfg.VOCAB_SIZE, embedding_dim=cfg.EMBEDDING_DIM)
hybrid.fit_tokenizer(X_train_raw)
hybrid.build_model()
X_train_seq_hybrid = hybrid.preprocess(X_train_raw)
X_test_seq_hybrid = hybrid.preprocess(X_test_raw)
hybrid.train(X_train_seq_hybrid, y_train, X_test_seq_hybrid, y_test, epochs=cfg.EPOCHS, batch_size=cfg.BATCH_SIZE)
report_hybrid = hybrid.evaluate(X_test_seq_hybrid, y_test)
y_pred_hybrid = hybrid.model.predict(X_test_seq_hybrid)
y_pred_hybrid = (y_pred_hybrid >= cfg.THRESHOLD).astype(int)

hybrid.save_model(cfg.HYBRID_MODEL_PATH)
model_reports["Hybrid"] = report_hybrid
save_classification_report(report_hybrid, "Hybrid")
save_confusion_matrix(y_test, y_pred_hybrid, "Hybrid")

# === Summary & Visualization ===
df_summary = summarize_model_reports(model_reports, output_csv_path=cfg.METRICS_CSV_PATH)
plot_model_comparison(df_summary, metric='F1-Score (Phishing)', save_path=cfg.COMPARISON_PLOT_PATH)

print("\n✅ All models trained and evaluated. Results saved in /results/")
