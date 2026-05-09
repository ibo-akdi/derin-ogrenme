"""
visualization.py — Görselleştirme Modülü
==========================================

Grafik ve görselleştirmeler:
- Fiyat grafiği & teknik göstergeler
- Feature korelasyon matrisi
- Sınıf dağılımı
- Loss & Accuracy eğrileri
- Confusion Matrix heatmap
- ROC Curve
- Model karşılaştırma
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
import os

# Stil ayarları
plt.style.use("seaborn-v0_8-darkgrid")
plt.rcParams.update({
    "figure.figsize": (14, 7),
    "figure.dpi": 100,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor": "#16213e",
    "text.color": "#e0e0e0",
    "axes.labelcolor": "#e0e0e0",
    "xtick.color": "#e0e0e0",
    "ytick.color": "#e0e0e0",
})

# Renk paleti
COLORS = {
    "primary": "#00d2ff",
    "secondary": "#7928ca",
    "success": "#00f260",
    "danger": "#ff416c",
    "warning": "#ffc107",
    "up": "#00f260",
    "down": "#ff416c",
    "bg_dark": "#1a1a2e",
    "bg_card": "#16213e",
    "accent1": "#0f3460",
    "accent2": "#533483",
    "grid": "#2a2a4a",
}

SAVE_DIR = None


def set_save_dir(path: str):
    """Grafiklerin kaydedileceği dizini ayarlar."""
    global SAVE_DIR
    SAVE_DIR = path
    os.makedirs(path, exist_ok=True)


def _save_or_show(fig, filename: str = None):
    """Grafiği kaydeder veya gösterir."""
    if filename and SAVE_DIR:
        filepath = os.path.join(SAVE_DIR, filename)
        fig.savefig(filepath, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"[*] Grafik kaydedildi: {filepath}")
    plt.show()


# ================================================================
# 1. FİYAT GRAFİĞİ
# ================================================================
def plot_price_chart(
    df: pd.DataFrame,
    ticker: str = "THYAO",
    show_ma: bool = True,
    filename: str = "01_price_chart.png"
):
    """
    Hisse fiyat grafiği ve hareketli ortalamalar.
    """
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={"height_ratios": [3, 1]})
    fig.patch.set_facecolor(COLORS["bg_dark"])
    
    # Fiyat grafiği
    ax1 = axes[0]
    ax1.set_facecolor(COLORS["bg_card"])
    ax1.plot(df.index, df["Close"], color=COLORS["primary"], linewidth=1.5, label="Close", alpha=0.9)
    
    if show_ma and "MA20" in df.columns:
        ax1.plot(df.index, df["MA5"], color="#ff6b6b", linewidth=0.8, alpha=0.7, label="MA5")
        ax1.plot(df.index, df["MA20"], color=COLORS["warning"], linewidth=0.8, alpha=0.7, label="MA20")
    
    if "BB_Upper" in df.columns:
        ax1.fill_between(
            df.index, df["BB_Upper"], df["BB_Lower"],
            alpha=0.1, color=COLORS["secondary"], label="Bollinger Bands"
        )
    
    ax1.set_title(f"[*] {ticker} — Fiyat Grafiği", fontsize=16, fontweight="bold", color=COLORS["primary"])
    ax1.set_ylabel("Fiyat (TRY)")
    ax1.legend(loc="upper left", fontsize=9, facecolor=COLORS["bg_card"], edgecolor=COLORS["grid"])
    ax1.grid(True, alpha=0.2, color=COLORS["grid"])
    
    # Hacim grafiği
    ax2 = axes[1]
    ax2.set_facecolor(COLORS["bg_card"])
    colors = [COLORS["up"] if df["Close"].iloc[i] >= df["Open"].iloc[i] else COLORS["down"]
              for i in range(len(df))]
    ax2.bar(df.index, df["Volume"], color=colors, alpha=0.6, width=1)
    ax2.set_ylabel("Hacim")
    ax2.set_xlabel("Tarih")
    ax2.grid(True, alpha=0.2, color=COLORS["grid"])
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x/1e6:.0f}M"))
    
    plt.tight_layout()
    _save_or_show(fig, filename)


# ================================================================
# 2. KORELASYON MATRİSİ
# ================================================================
def plot_correlation_matrix(
    df: pd.DataFrame,
    columns: list = None,
    filename: str = "02_correlation_matrix.png"
):
    """
    Feature korelasyon matrisi heatmap.
    """
    if columns:
        corr = df[columns].corr()
    else:
        corr = df.select_dtypes(include=[np.number]).corr()
    
    fig, ax = plt.subplots(figsize=(16, 14))
    fig.patch.set_facecolor(COLORS["bg_dark"])
    ax.set_facecolor(COLORS["bg_card"])
    
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(250, 10, as_cmap=True)
    
    sns.heatmap(
        corr, mask=mask, cmap=cmap, center=0,
        square=True, linewidths=0.5, linecolor=COLORS["grid"],
        annot=True, fmt=".2f", annot_kws={"size": 8},
        ax=ax, cbar_kws={"shrink": 0.8}
    )
    
    ax.set_title("[*] Feature Korelasyon Matrisi", fontsize=16, fontweight="bold", color=COLORS["primary"])
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    _save_or_show(fig, filename)


# ================================================================
# 3. SINIF DAĞILIMI
# ================================================================
def plot_class_distribution(
    y_train: np.ndarray,
    y_test: np.ndarray,
    filename: str = "03_class_distribution.png"
):
    """
    Target sınıf dağılımı (UP vs DOWN).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor(COLORS["bg_dark"])
    
    for ax, data, title in zip(axes, [y_train, y_test], ["Train", "Test"]):
        ax.set_facecolor(COLORS["bg_card"])
        
        unique, counts = np.unique(data, return_counts=True)
        colors_bar = [COLORS["down"], COLORS["up"]]
        labels = ["DOWN (0)", "UP (1)"]
        
        bars = ax.bar(labels, counts, color=colors_bar, alpha=0.85, edgecolor="white", linewidth=0.5)
        
        for bar, count in zip(bars, counts):
            pct = count / len(data) * 100
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                    f"{count}\n({pct:.1f}%)", ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color=COLORS["primary"])
        
        ax.set_title(f"[*] {title} Set Dağılımı", fontsize=14, fontweight="bold", color=COLORS["primary"])
        ax.set_ylabel("Sayı")
        ax.grid(True, alpha=0.2, color=COLORS["grid"], axis="y")
    
    fig.suptitle("Sınıf Dağılımı (UP vs DOWN)", fontsize=16, fontweight="bold",
                 color=COLORS["primary"], y=1.02)
    plt.tight_layout()
    _save_or_show(fig, filename)


# ================================================================
# 4. LOSS & ACCURACY EĞRİLERİ
# ================================================================
def plot_training_history(
    history,
    filename: str = "04_training_history.png"
):
    """
    LSTM eğitim geçmişi — Loss & Accuracy eğrileri.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor(COLORS["bg_dark"])
    
    epochs = range(1, len(history.history["loss"]) + 1)
    
    # Loss
    ax1 = axes[0]
    ax1.set_facecolor(COLORS["bg_card"])
    ax1.plot(epochs, history.history["loss"], color=COLORS["primary"], linewidth=2, label="Train Loss")
    if "val_loss" in history.history:
        ax1.plot(epochs, history.history["val_loss"], color=COLORS["danger"], linewidth=2,
                 linestyle="--", label="Val Loss")
    ax1.set_title("[*] Loss Eğrisi", fontsize=14, fontweight="bold", color=COLORS["primary"])
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(facecolor=COLORS["bg_card"], edgecolor=COLORS["grid"])
    ax1.grid(True, alpha=0.2, color=COLORS["grid"])
    
    # Accuracy
    ax2 = axes[1]
    ax2.set_facecolor(COLORS["bg_card"])
    ax2.plot(epochs, history.history["accuracy"], color=COLORS["success"], linewidth=2, label="Train Accuracy")
    if "val_accuracy" in history.history:
        ax2.plot(epochs, history.history["val_accuracy"], color=COLORS["warning"], linewidth=2,
                 linestyle="--", label="Val Accuracy")
    ax2.set_title("[*] Accuracy Eğrisi", fontsize=14, fontweight="bold", color=COLORS["primary"])
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend(facecolor=COLORS["bg_card"], edgecolor=COLORS["grid"])
    ax2.grid(True, alpha=0.2, color=COLORS["grid"])
    
    plt.tight_layout()
    _save_or_show(fig, filename)


# ================================================================
# 5. CONFUSION MATRIX HEATMAP
# ================================================================
def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    filename: str = "05_confusion_matrix.png"
):
    """
    Confusion matrix heatmap.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor(COLORS["bg_dark"])
    ax.set_facecolor(COLORS["bg_card"])
    
    # Heatmap
    cmap = sns.color_palette([COLORS["accent1"], COLORS["accent2"], COLORS["secondary"]], as_cmap=True)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="YlOrRd",
        xticklabels=["DOWN (0)", "UP (1)"],
        yticklabels=["DOWN (0)", "UP (1)"],
        ax=ax, linewidths=2, linecolor=COLORS["bg_dark"],
        annot_kws={"size": 20, "fontweight": "bold"}
    )
    
    ax.set_title(f"[*] {model_name} — Confusion Matrix", fontsize=14, fontweight="bold", color=COLORS["primary"])
    ax.set_xlabel("Tahmin (Predicted)", fontsize=12)
    ax.set_ylabel("Gerçek (Actual)", fontsize=12)
    
    plt.tight_layout()
    _save_or_show(fig, filename)


# ================================================================
# 6. ROC CURVE
# ================================================================
def plot_roc_curve(
    results: dict,
    filename: str = "06_roc_curve.png"
):
    """
    ROC eğrisi — birden fazla model karşılaştırmalı.
    
    Parameters
    ----------
    results : dict
        {model_name: {"y_true": ..., "y_prob": ...}}
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor(COLORS["bg_dark"])
    ax.set_facecolor(COLORS["bg_card"])
    
    line_colors = [COLORS["primary"], COLORS["success"], COLORS["warning"], COLORS["danger"]]
    
    for i, (name, data) in enumerate(results.items()):
        if data.get("y_prob") is not None:
            fpr, tpr, _ = roc_curve(data["y_true"], data["y_prob"])
            auc = roc_auc_score(data["y_true"], data["y_prob"])
            color = line_colors[i % len(line_colors)]
            ax.plot(fpr, tpr, color=color, linewidth=2.5,
                    label=f"{name} (AUC = {auc:.4f})")
    
    # Diagonal (random)
    ax.plot([0, 1], [0, 1], color="#555", linewidth=1.5, linestyle="--", label="Random (AUC = 0.5)")
    
    ax.set_title("[*] ROC Curve — Model Karşılaştırma", fontsize=14, fontweight="bold", color=COLORS["primary"])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=11, facecolor=COLORS["bg_card"], edgecolor=COLORS["grid"])
    ax.grid(True, alpha=0.2, color=COLORS["grid"])
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    
    plt.tight_layout()
    _save_or_show(fig, filename)


# ================================================================
# 7. MODEL KARŞILAŞTIRMA TABLOSU
# ================================================================
def plot_model_comparison(
    comparison_df: pd.DataFrame,
    filename: str = "07_model_comparison.png"
):
    """
    Model karşılaştırma bar grafiği.
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor(COLORS["bg_dark"])
    ax.set_facecolor(COLORS["bg_card"])
    
    metrics_to_plot = [col for col in comparison_df.columns if col != "ROC-AUC"]
    x = np.arange(len(metrics_to_plot))
    width = 0.2
    
    bar_colors = [COLORS["primary"], COLORS["success"], COLORS["warning"], COLORS["danger"]]
    
    for i, (model_name, row) in enumerate(comparison_df.iterrows()):
        values = [row[m] for m in metrics_to_plot]
        offset = (i - len(comparison_df) / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=model_name,
                      color=bar_colors[i % len(bar_colors)], alpha=0.85,
                      edgecolor="white", linewidth=0.5)
        
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9,
                    fontweight="bold", color=COLORS["primary"])
    
    ax.set_title("[*] Model Karşılaştırma", fontsize=16, fontweight="bold", color=COLORS["primary"])
    ax.set_xlabel("Metrik")
    ax.set_ylabel("Skor")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_to_plot, fontsize=11)
    ax.legend(fontsize=11, facecolor=COLORS["bg_card"], edgecolor=COLORS["grid"])
    ax.grid(True, alpha=0.2, color=COLORS["grid"], axis="y")
    ax.set_ylim([0, 1.1])
    
    # 0.5 referans çizgisi
    ax.axhline(y=0.5, color=COLORS["danger"], linestyle="--", alpha=0.5, label="Random (0.50)")
    
    plt.tight_layout()
    _save_or_show(fig, filename)


# ================================================================
# 8. TEKNİK GÖSTERGE GRAFİKLERİ
# ================================================================
def plot_technical_indicators(
    df: pd.DataFrame,
    ticker: str = "THYAO",
    last_n: int = 200,
    filename: str = "08_technical_indicators.png"
):
    """
    RSI, MACD, Stochastic gösterge grafikleri.
    """
    data = df.tail(last_n)
    
    fig, axes = plt.subplots(4, 1, figsize=(16, 16), gridspec_kw={"height_ratios": [3, 1, 1, 1]})
    fig.patch.set_facecolor(COLORS["bg_dark"])
    
    # Fiyat
    ax1 = axes[0]
    ax1.set_facecolor(COLORS["bg_card"])
    ax1.plot(data.index, data["Close"], color=COLORS["primary"], linewidth=1.5, label="Close")
    if "EMA12" in data.columns:
        ax1.plot(data.index, data["EMA12"], color=COLORS["success"], linewidth=0.8, alpha=0.7, label="EMA12")
        ax1.plot(data.index, data["EMA26"], color=COLORS["danger"], linewidth=0.8, alpha=0.7, label="EMA26")
    ax1.set_title(f"[*] {ticker} — Teknik Göstergeler (Son {last_n} Gün)", fontsize=16,
                  fontweight="bold", color=COLORS["primary"])
    ax1.legend(loc="upper left", fontsize=9, facecolor=COLORS["bg_card"], edgecolor=COLORS["grid"])
    ax1.grid(True, alpha=0.2, color=COLORS["grid"])
    
    # RSI
    ax2 = axes[1]
    ax2.set_facecolor(COLORS["bg_card"])
    ax2.plot(data.index, data["RSI"], color=COLORS["warning"], linewidth=1.2)
    ax2.axhline(y=70, color=COLORS["danger"], linestyle="--", alpha=0.7)
    ax2.axhline(y=30, color=COLORS["success"], linestyle="--", alpha=0.7)
    ax2.fill_between(data.index, 70, 100, alpha=0.1, color=COLORS["danger"])
    ax2.fill_between(data.index, 0, 30, alpha=0.1, color=COLORS["success"])
    ax2.set_title("RSI (14)", fontsize=12, color=COLORS["primary"])
    ax2.set_ylim([0, 100])
    ax2.grid(True, alpha=0.2, color=COLORS["grid"])
    
    # MACD
    ax3 = axes[2]
    ax3.set_facecolor(COLORS["bg_card"])
    ax3.plot(data.index, data["MACD"], color=COLORS["primary"], linewidth=1.2, label="MACD")
    ax3.plot(data.index, data["MACD_Signal"], color=COLORS["danger"], linewidth=1.0,
             linestyle="--", label="Signal")
    macd_hist = data["MACD_Hist"]
    colors_hist = [COLORS["up"] if v >= 0 else COLORS["down"] for v in macd_hist]
    ax3.bar(data.index, macd_hist, color=colors_hist, alpha=0.5, width=1)
    ax3.axhline(y=0, color="#555", linewidth=0.5)
    ax3.set_title("MACD", fontsize=12, color=COLORS["primary"])
    ax3.legend(loc="upper left", fontsize=9, facecolor=COLORS["bg_card"], edgecolor=COLORS["grid"])
    ax3.grid(True, alpha=0.2, color=COLORS["grid"])
    
    # Stochastic
    ax4 = axes[3]
    ax4.set_facecolor(COLORS["bg_card"])
    ax4.plot(data.index, data["Stoch_K"], color=COLORS["primary"], linewidth=1.2, label="%K")
    ax4.plot(data.index, data["Stoch_D"], color=COLORS["danger"], linewidth=1.0,
             linestyle="--", label="%D")
    ax4.axhline(y=80, color=COLORS["danger"], linestyle="--", alpha=0.7)
    ax4.axhline(y=20, color=COLORS["success"], linestyle="--", alpha=0.7)
    ax4.set_title("Stochastic Oscillator", fontsize=12, color=COLORS["primary"])
    ax4.set_ylim([0, 100])
    ax4.legend(loc="upper left", fontsize=9, facecolor=COLORS["bg_card"], edgecolor=COLORS["grid"])
    ax4.grid(True, alpha=0.2, color=COLORS["grid"])
    ax4.set_xlabel("Tarih")
    
    plt.tight_layout()
    _save_or_show(fig, filename)


# ================================================================
# 9. TAHMİN SONUÇLARI
# ================================================================
def plot_predictions(
    dates,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "LSTM",
    last_n: int = 100,
    filename: str = "09_predictions.png"
):
    """
    Gerçek vs tahmin karşılaştırması.
    """
    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor(COLORS["bg_dark"])
    ax.set_facecolor(COLORS["bg_card"])
    
    n = min(last_n, len(y_true))
    y_true_plot = y_true[-n:]
    y_pred_plot = y_pred[-n:]
    
    if dates is not None:
        x = dates[-n:]
    else:
        x = range(n)
    
    correct = y_true_plot == y_pred_plot
    
    ax.scatter(
        np.array(x)[correct], np.array(y_true_plot)[correct],
        color=COLORS["success"], s=30, alpha=0.8, label="Doğru Tahmin", zorder=5
    )
    ax.scatter(
        np.array(x)[~correct], np.array(y_true_plot)[~correct],
        color=COLORS["danger"], s=30, alpha=0.8, label="Yanlış Tahmin", marker="x", zorder=5
    )
    
    accuracy = correct.sum() / len(correct) * 100
    ax.set_title(f"[*] {model_name} — Tahmin Sonuçları (Son {n} Gün, Accuracy: {accuracy:.1f}%)",
                 fontsize=14, fontweight="bold", color=COLORS["primary"])
    ax.set_xlabel("Tarih")
    ax.set_ylabel("Sınıf (0=DOWN, 1=UP)")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["DOWN", "UP"])
    ax.legend(facecolor=COLORS["bg_card"], edgecolor=COLORS["grid"])
    ax.grid(True, alpha=0.2, color=COLORS["grid"])
    
    plt.tight_layout()
    _save_or_show(fig, filename)
