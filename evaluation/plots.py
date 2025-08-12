import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    """
    Plots the confusion matrix using seaborn.

    Parameters:
        y_true (array): Actual labels
        y_pred (array): Predicted labels
        title (str): Title of the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Legitimate", "Phishing"], yticklabels=["Legitimate", "Phishing"])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(title)
    plt.tight_layout()
    plt.show()

def plot_url_distribution(y_data):
    """
    Plots the distribution of legitimate and phishing URLs.

    Parameters:
        y_data (array): Labels
    """
    labels = ['Legitimate', 'Phishing']
    values = [sum(y_data == 0), sum(y_data == 1)]
    plt.bar(labels, values, color=['green', 'red'])
    plt.title('URL Distribution')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()
