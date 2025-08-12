import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def split_data(X, y, test_size=0.2, random_state=42):
    """
    Splits the dataset into training and testing sets.

    Parameters:
        X (array-like): Features
        y (array-like): Labels
        test_size (float): Proportion of data to be used as test set
        random_state (int): Random seed

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

def evaluate_binary_classification(y_true, y_pred):
    """
    Evaluates a binary classification model and prints standard metrics.

    Parameters:
        y_true (array): Ground truth labels
        y_pred (array): Predicted labels

    Returns:
        dict: Accuracy, Precision, Recall, and F1-score
    """
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1-Score': f1_score(y_true, y_pred)
    }
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    return metrics
