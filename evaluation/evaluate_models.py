import pandas as pd
import matplotlib.pyplot as plt

def summarize_model_reports(model_reports, output_csv_path="results/model_metrics.csv"):
    """
    Summarizes evaluation reports of multiple models and writes to CSV.

    Parameters:
        model_reports (dict): Dictionary containing model names as keys and sklearn classification reports (dict) as values
        output_csv_path (str): Path to save the CSV summary
    """
    summary = []

    for model_name, report in model_reports.items():
        row = {
            'Model': model_name,
            'Accuracy': report.get('accuracy', 0),
            'Precision (Phishing)': report['1']['precision'],
            'Recall (Phishing)': report['1']['recall'],
            'F1-Score (Phishing)': report['1']['f1-score'],
            'Precision (Legitimate)': report['0']['precision'],
            'Recall (Legitimate)': report['0']['recall'],
            'F1-Score (Legitimate)': report['0']['f1-score']
        }
        summary.append(row)

    df = pd.DataFrame(summary)
    df.to_csv(output_csv_path, index=False)
    print(f"Saved model comparison summary to {output_csv_path}")
    return df

def plot_model_comparison(df, metric='F1-Score (Phishing)', save_path="results/comparison_plot.png"):
    """
    Plots a bar chart comparing a specific metric across models.

    Parameters:
        df (DataFrame): DataFrame of model metrics
        metric (str): Column name of the metric to plot
        save_path (str): Path to save the plot
    """
    plt.figure(figsize=(8, 5))
    plt.bar(df['Model'], df[metric], color='skyblue')
    plt.title(f'Model Comparison - {metric}')
    plt.ylabel(metric)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved comparison plot to {save_path}")
    plt.close()
