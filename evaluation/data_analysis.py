import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# === CONFIGURATION ===
DATA_PATH = "data/phishing_url_dataset.csv"
OUTPUT_DIR = "results/data_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === LOAD DATA ===
df = pd.read_csv(DATA_PATH)
df.columns = [col.lower().strip() for col in df.columns]

# === 1. Class Distribution Plot ===
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='label', palette='Set2')
plt.title("Class Distribution")
plt.xlabel("Label (0 = Legitimate, 1 = Phishing)")
plt.ylabel("Count")
plt.savefig(f"{OUTPUT_DIR}/class_distribution.png")
plt.close()

# === 2. URL Length Distribution ===
df['url_length'] = df['url'].apply(lambda x: len(str(x)))
plt.figure(figsize=(6, 4))
sns.histplot(data=df, x='url_length', bins=50, kde=True)
plt.title("URL Length Distribution")
plt.xlabel("URL Length")
plt.ylabel("Frequency")
plt.savefig(f"{OUTPUT_DIR}/url_length_distribution.png")
plt.close()

# === 3. URL Length by Class ===
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x='label', y='url_length', palette='coolwarm')
plt.title("URL Length by Class")
plt.xlabel("Label")
plt.ylabel("URL Length")
plt.savefig(f"{OUTPUT_DIR}/url_length_by_class.png")
plt.close()

# === 4. Top 10 Domains ===
df['domain'] = df['url'].str.extract(r'://(www\.)?([^/]+)')[1].fillna('unknown')
top_domains = df['domain'].value_counts().head(10)
plt.figure(figsize=(6, 4))
sns.barplot(x=top_domains.values, y=top_domains.index, palette='mako')
plt.title("Top 10 Domains in Dataset")
plt.xlabel("Frequency")
plt.ylabel("Domain")
plt.savefig(f"{OUTPUT_DIR}/top_domains.png")
plt.close()

# === 5. Dot Count Distribution ===
df['dot_count'] = df['url'].apply(lambda x: str(x).count('.'))
plt.figure(figsize=(6, 4))
sns.histplot(df['dot_count'], bins=20, kde=False)
plt.title("Dot Count in URLs")
plt.xlabel("Number of Dots")
plt.ylabel("Frequency")
plt.savefig(f"{OUTPUT_DIR}/dot_count_distribution.png")
plt.close()

print(f"✅ Data analysis complete. Plots saved in: {OUTPUT_DIR}")
