import pandas as pd
import numpy as np
import os
import re
from sklearn.utils import shuffle
from sklearn.preprocessing import LabelEncoder

def load_and_clean_data(data_path, augment=False):
    """
    Loads and cleans the phishing URL dataset.

    Parameters:
        data_path (str): Path to the phishing_url_dataset.csv
        augment (bool): If True, synthetic phishing URLs will be added

    Returns:
        X (pd.Series): Cleaned URLs
        y (pd.Series): Encoded labels (0 = legitimate, 1 = phishing)
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    df.columns = [col.lower().strip() for col in df.columns]

    if 'url' not in df.columns or 'label' not in df.columns:
        raise ValueError("Dataset must have 'url' and 'label' columns")

    df.dropna(subset=['url', 'label'], inplace=True)
    df['url'] = df['url'].apply(clean_url)

    # Normalize labels to lowercase string
    df['label'] = df['label'].astype(str).str.lower()
    df['label'] = df['label'].replace({'0': 'legitimate', '1': 'phishing'})  # optional safety

    # Optional augmentation
    if augment:
        synthetic_urls = [
            'login-recovery-info.repl.co', 'secure-pay-verification.xyz',
            'account-confirm.microsoft.rrr.cn', 'verify-id2025.github.io',
            'security-google-login-now.tk'
        ]
        synthetic_df = pd.DataFrame({
            'url': [clean_url(u) for u in synthetic_urls],
            'label': ['phishing'] * len(synthetic_urls)
        })
        df = pd.concat([df, synthetic_df], ignore_index=True)

    label_encoder = LabelEncoder()
    df['label'] = label_encoder.fit_transform(df['label'])

    # Ensure 'phishing' == 1
    if label_encoder.classes_[1] != 'phishing':
        df['label'] = 1 - df['label']

    df = shuffle(df, random_state=42)
    X = df['url']
    y = df['label']

    return X, y

def clean_url(url):
    """
    Cleans a URL string by removing common unwanted characters and patterns.

    Parameters:
        url (str): Raw URL

    Returns:
        str: Cleaned URL
    """
    url = url.lower()
    url = re.sub(r'https?://', '', url)
    url = re.sub(r'www\.', '', url)
    url = re.sub(r'[^\w./-]', '', url)
    url = re.sub(r'\.+', '.', url)
    return url.strip()
