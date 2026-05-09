"""
evaluation.py — Model Değerlendirme Modülü
============================================

Metrikler:
- Accuracy, Precision, Recall, F1 Score
- Confusion Matrix
- ROC-AUC
- Classification Report
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> dict:
    """
    Tüm değerlendirme metriklerini hesaplar.
    
    Parameters
    ----------
    y_true : np.ndarray
        Gerçek değerler
    y_pred : np.ndarray
        Tahmin edilen sınıflar (0/1)
    y_prob : np.ndarray
        Tahmin olasılıkları (ROC-AUC için)
        
    Returns
    -------
    dict
        Tüm metrikler
    """
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="binary", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="binary", zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, average="binary", zero_division=0),
    }
    
    if y_prob is not None:
        try:
            metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["ROC-AUC"] = 0.0
    
    return metrics


def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Confusion matrix döndürür.
    
    [[TN, FP],
     [FN, TP]]
    """
    return confusion_matrix(y_true, y_pred)


def get_roc_curve(y_true: np.ndarray, y_prob: np.ndarray) -> tuple:
    """
    ROC eğrisi verileri.
    
    Returns
    -------
    fpr, tpr, thresholds
    """
    return roc_curve(y_true, y_prob)


def get_classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """
    Detaylı sınıflandırma raporu.
    """
    target_names = ["DOWN (0)", "UP (1)"]
    return classification_report(y_true, y_pred, target_names=target_names)


def print_evaluation(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray = None
):
    """
    Model değerlendirme sonuçlarını ekrana yazdırır.
    """
    print(f"\n{'='*60}")
    print(f"[*] {model_name} — Değerlendirme Sonuçları")
    print(f"{'='*60}")
    
    # Metrikler
    metrics = calculate_metrics(y_true, y_pred, y_prob)
    for name, value in metrics.items():
        emoji = "[OK]" if (name == "Accuracy" and value > 0.55) else "[*]"
        print(f"  {emoji} {name}: {value:.4f}")
    
    # Classification Report
    print(f"\n[*] Classification Report:")
    print(get_classification_report(y_true, y_pred))
    
    # Confusion Matrix
    cm = get_confusion_matrix(y_true, y_pred)
    print(f"[*] Confusion Matrix:")
    print(f"              Predicted")
    print(f"              DOWN   UP")
    print(f"  Actual DOWN  {cm[0][0]:5d}  {cm[0][1]:5d}")
    print(f"  Actual UP    {cm[1][0]:5d}  {cm[1][1]:5d}")
    
    return metrics


def compare_models(results: dict) -> pd.DataFrame:
    """
    Birden fazla modeli karşılaştırır.
    
    Parameters
    ----------
    results : dict
        {model_name: metrics_dict}
        
    Returns
    -------
    pd.DataFrame
        Karşılaştırma tablosu
    """
    comparison = pd.DataFrame(results).T
    comparison = comparison.round(4)
    
    print("\n" + "=" * 60)
    print("[*] MODEL KARŞILAŞTIRMASI")
    print("=" * 60)
    print(comparison.to_string())
    
    # En iyi model
    best_model = comparison["F1 Score"].idxmax()
    print(f"\n[*] En İyi Model (F1 Score): {best_model}")
    
    return comparison


if __name__ == "__main__":
    # Test
    np.random.seed(42)
    y_true = np.random.randint(0, 2, 100)
    y_pred = np.random.randint(0, 2, 100)
    y_prob = np.random.rand(100)
    
    print_evaluation("Test Model", y_true, y_pred, y_prob)
