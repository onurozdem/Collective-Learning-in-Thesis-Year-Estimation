import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_regression_results(df, work_directory):
    # Görselleştirme ihtiyacını tekrar kullanımı için fonksiyon olarak yapıldı
    sns.set_style("whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    plt.suptitle('Performans Karşılaştırması (Yıl Tahmini)',
                 fontsize=16,
                 fontweight='bold')

    sns.barplot(
        x='Çalışma Adı',
        y='Test R2',
        data=df,
        hue='Çalışma Adı',
        palette='viridis',
        ax=axes[0],
        dodge=False
    )
    axes[0].set_title('$R^2$ Skoru', fontsize=14)
    axes[0].set_ylabel('Test $R^2$ Skoru', fontsize=12)
    axes[0].set_xlabel('Çalışma Adı', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45, labelsize=10)
    axes[0].axhline(df['Test R2'].max(), color='red', linestyle='--', linewidth=1, label='En İyi Skor')

    for p in axes[0].patches:
        axes[0].annotate(f"{p.get_height():.3f}",
                         (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha='center', va='center',
                         xytext=(0, 10),
                         textcoords='offset points',
                         fontsize=9,
                         fontweight='bold')

    axes[0].legend()

    sns.barplot(
        x='Çalışma Adı',
        y='Test RMSE',
        data=df,
        hue='Çalışma Adı',
        palette='viridis',
        ax=axes[1],
        dodge=False
    )
    axes[1].set_title('RMSE Skoru', fontsize=14)
    axes[1].set_ylabel('Test RMSE', fontsize=12)
    axes[1].set_xlabel('Çalışma Adı', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45, labelsize=10)
    axes[1].axhline(df['Test RMSE'].min(), color='red', linestyle='--', linewidth=1, label='En İyi Skor')

    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_height():.2f}",
                         (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha='center', va='center',
                         xytext=(0, 10),
                         textcoords='offset points',
                         fontsize=9,
                         fontweight='bold')

    axes[1].legend().remove()

    # Grafikleri kaydet ve göster
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])  # Suptitle için yer aç
    plt.savefig(work_directory + "/results/result_graph.png")
    plt.show()

