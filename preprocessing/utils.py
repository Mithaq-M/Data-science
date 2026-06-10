import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_missing_values(df, figsize=(12, 6)):
    """Plot missing values in dataset."""
    missing_data = df.isnull().sum() / len(df) * 100
    missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
    
    if len(missing_data) > 0:
        plt.figure(figsize=figsize)
        missing_data.plot(kind='barh')
        plt.xlabel('Percentage of Missing Values (%)')
        plt.title('Missing Values in Dataset')
        plt.tight_layout()
        plt.savefig('plots/missing_values.png')
        plt.close()

def plot_distributions(df, numeric_columns=None, figsize=(15, 10)):
    """Plot distributions of numeric columns."""
    if numeric_columns is None:
        numeric_columns = df.select_dtypes(include=[np.number]).columns
    
    n_cols = min(len(numeric_columns), 4)
    n_rows = (len(numeric_columns) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()
    
    for idx, col in enumerate(numeric_columns):
        axes[idx].hist(df[col].dropna(), bins=30, edgecolor='black')
        axes[idx].set_title(f'Distribution of {col}')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('plots/distributions.png')
    plt.close()

def plot_correlation(df, figsize=(10, 8)):
    """Plot correlation heatmap."""
    numeric_df = df.select_dtypes(include=[np.number])
    correlation = numeric_df.corr()
    
    plt.figure(figsize=figsize)
    sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', center=0)
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('plots/correlation.png')
    plt.close()

def get_data_profile(df):
    """Generate data profile summary."""
    profile = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
        'categorical_columns': len(df.select_dtypes(include=['object']).columns),
        'missing_values': df.isnull().sum().sum(),
        'duplicate_rows': df.duplicated().sum(),
        'memory_usage': df.memory_usage(deep=True).sum() / 1024**2  # in MB
    }
    return profile
