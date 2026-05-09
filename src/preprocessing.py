"""
preprocessing.py — Veri Ön İşleme ve Normalizasyon Modülü
==========================================================

- Eksik veri analizi
- Outlier tespiti ve temizleme
- Kronolojik train/test split
- MinMaxScaler normalizasyon (leakage-free)
- LSTM için sliding window oluşturma
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import Tuple


def analyze_missing_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Eksik veri analizi yapar.
    
    Returns
    -------
    pd.DataFrame
        Her sütun için eksik veri sayısı ve oranı
    """
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    
    analysis = pd.DataFrame({
        "Eksik Sayı": missing,
        "Eksik Oran (%)": missing_pct.round(2)
    })
    
    analysis = analysis[analysis["Eksik Sayı"] > 0].sort_values(
        "Eksik Oran (%)", ascending=False
    )
    
    if len(analysis) == 0:
        print("[OK] Eksik veri yok!")
    else:
        print(f"[WARN] {len(analysis)} sütunda eksik veri bulundu:")
        print(analysis)
    
    return analysis


def handle_missing_data(df: pd.DataFrame, method: str = "ffill") -> pd.DataFrame:
    """
    Eksik verileri ve sonsuz (inf) degerleri doldurur/kaldirir.

    Parameters
    ----------
    method : str
        'ffill' (forward fill), 'bfill' (backward fill), 'drop'
    """
    df = df.copy()

    # inf / -inf degerlerini NaN ile degistir
    import numpy as np
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_count = np.isinf(df[numeric_cols]).sum().sum()
    if inf_count > 0:
        print(f"  [WARN] {inf_count} adet sonsuz (inf) deger NaN'a cevirildi")
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    if method == "ffill":
        df = df.ffill()
    elif method == "bfill":
        df = df.bfill()
    elif method == "drop":
        df = df.dropna()

    # Hala NaN varsa dus
    remaining = df.isnull().sum().sum()
    if remaining > 0:
        df = df.dropna()
        print(f"  [INFO] Kalan {remaining} NaN iceren satir dusuruldu")

    return df


def detect_outliers(df: pd.DataFrame, columns: list = None, threshold: float = 3.0) -> pd.DataFrame:
    """
    Outlier tespiti yapar (±threshold standart sapma).
    
    Parameters
    ----------
    columns : list
        Kontrol edilecek sütunlar (None ise sayısal tümü)
    threshold : float
        Z-score eşik değeri
        
    Returns
    -------
    pd.DataFrame
        Outlier analizi sonuçları
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    outlier_info = []
    
    for col in columns:
        if col == "Target":
            continue
            
        mean = df[col].mean()
        std = df[col].std()
        
        if std == 0:
            continue
        
        z_scores = np.abs((df[col] - mean) / std)
        n_outliers = (z_scores > threshold).sum()
        pct = (n_outliers / len(df)) * 100
        
        if n_outliers > 0:
            outlier_info.append({
                "Sütun": col,
                "Outlier Sayısı": n_outliers,
                "Oran (%)": round(pct, 2)
            })
    
    if outlier_info:
        result = pd.DataFrame(outlier_info)
        print(f"[WARN] Outlier tespiti (±{threshold} std):")
        print(result.to_string(index=False))
        return result
    else:
        print(f"[OK] ±{threshold} std eşiğinde outlier bulunamadı.")
        return pd.DataFrame()


def clip_outliers(df: pd.DataFrame, columns: list = None, threshold: float = 3.0) -> pd.DataFrame:
    """
    Outlier'ları kırpar (clip).
    """
    df = df.copy()
    
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
        columns = [c for c in columns if c != "Target"]
    
    for col in columns:
        mean = df[col].mean()
        std = df[col].std()
        if std == 0:
            continue
        lower = mean - threshold * std
        upper = mean + threshold * std
        df[col] = df[col].clip(lower=lower, upper=upper)
    
    return df


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    target_col: str = "Target"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Kronolojik train/test bölme (shuffle YOK).
    
    Parameters
    ----------
    df : pd.DataFrame
        Feature'lar ve hedef değişken içeren veri
    train_ratio : float
        Eğitim verisi oranı
    target_col : str
        Hedef değişken sütun adı
        
    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    split_idx = int(len(df) * train_ratio)
    
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]
    
    print(f"[*] Veri bölme (kronolojik):")
    print(f"   Train: {len(X_train)} satır ({train_ratio*100:.0f}%)")
    print(f"   Test:  {len(X_test)} satır ({(1-train_ratio)*100:.0f}%)")
    print(f"   Train tarihleri: {train_df.index[0].strftime('%Y-%m-%d')} --> {train_df.index[-1].strftime('%Y-%m-%d')}")
    print(f"   Test tarihleri:  {test_df.index[0].strftime('%Y-%m-%d')} --> {test_df.index[-1].strftime('%Y-%m-%d')}")
    print(f"   Train target dağılımı: UP={y_train.sum()}, DOWN={len(y_train)-y_train.sum()}")
    print(f"   Test target dağılımı:  UP={y_test.sum()}, DOWN={len(y_test)-y_test.sum()}")
    
    return X_train, X_test, y_train, y_test


def normalize_data(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    method: str = "minmax"
) -> Tuple[np.ndarray, np.ndarray, object]:
    """
    Veriyi normalize eder.
    
    [WARN] LEAKAGE-FREE: Scaler sadece train verisi ile fit edilir!
    
    Parameters
    ----------
    method : str
        'minmax' veya 'standard'
        
    Returns
    -------
    X_train_scaled, X_test_scaled, scaler
    """
    if method == "minmax":
        scaler = MinMaxScaler(feature_range=(0, 1))
    elif method == "standard":
        scaler = StandardScaler()
    else:
        raise ValueError(f"Geçersiz method: {method}")
    
    # [WARN] SADECE train ile fit!
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"[OK] Normalizasyon tamamlandı ({method})")
    print(f"   Scaler sadece train verisi ile fit edildi ")
    
    return X_train_scaled, X_test_scaled, scaler


def create_sliding_windows(
    X: np.ndarray,
    y: np.ndarray,
    window_size: int = 30
) -> Tuple[np.ndarray, np.ndarray]:
    """
    LSTM için sliding window oluşturur.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrisi (samples, features)
    y : np.ndarray
        Hedef değişken
    window_size : int
        Pencere boyutu (gün)
        
    Returns
    -------
    X_windows : np.ndarray (samples, window_size, features)
    y_windows : np.ndarray (samples,)
    """
    X_windows, y_windows = [], []
    
    for i in range(window_size, len(X)):
        X_windows.append(X[i - window_size:i])
        y_windows.append(y[i])
    
    X_windows = np.array(X_windows)
    y_windows = np.array(y_windows)
    
    print(f"[OK] Sliding window oluşturuldu:")
    print(f"   Window boyutu: {window_size} gün")
    print(f"   Toplam örnek: {len(X_windows)}")
    print(f"   Shape: {X_windows.shape}")
    
    return X_windows, y_windows


def full_preprocessing_pipeline(
    df: pd.DataFrame,
    feature_columns: list,
    target_col: str = "Target",
    train_ratio: float = 0.80,
    normalize_method: str = "minmax",
    window_size: int = 30,
    clip_outliers_flag: bool = True
) -> dict:
    """
    Tam ön işleme pipeline'ı çalıştırır.
    
    Returns
    -------
    dict
        Tüm işlenmiş verileri içeren sözlük
    """
    print("=" * 60)
    print("[*] VERİ ON ISLEME PIPELINE'I")
    print("=" * 60)

    # Guvenlik: feature_columns icinde Target varsa cikar
    feature_columns = [c for c in feature_columns if c != target_col]

    # Guvenlik: df'te olmayan feature'lari cikar
    missing_in_df = [c for c in feature_columns if c not in df.columns]
    if missing_in_df:
        print(f"[WARN] Su feature'lar df'te bulunamadi, atlanıyor: {missing_in_df}")
        feature_columns = [c for c in feature_columns if c in df.columns]

    # Target sutunu df'te var mi?
    if target_col not in df.columns:
        raise ValueError(f"[ERROR] Hedef sutun '{target_col}' df'te bulunamadi! Mevcut sutunlar: {df.columns.tolist()}")

    print(f"[OK] {len(feature_columns)} feature kullanilacak")

    # 1. Eksik veri analizi
    print("\n[*] 1. Eksik Veri Analizi")
    analyze_missing_data(df)
    df = handle_missing_data(df)

    # 2. Outlier analizi
    print("\n[*] 2. Outlier Analizi")
    detect_outliers(df, columns=feature_columns)
    if clip_outliers_flag:
        df = clip_outliers(df, columns=feature_columns)
        print("   Outlier'lar kirpildi")

    # 3. Feature secimi
    print(f"\n[*] 3. Feature Secimi: {len(feature_columns)} feature")
    cols_to_use = feature_columns + [target_col]
    df_selected = df[cols_to_use].copy()
    
    # 4. Kronolojik split
    print("\n[*] 4. Kronolojik Split")
    X_train, X_test, y_train, y_test = chronological_split(
        df_selected, train_ratio, target_col
    )
    
    # 5. Normalizasyon
    print("\n[*] 5. Normalizasyon")
    X_train_scaled, X_test_scaled, scaler = normalize_data(
        X_train, X_test, method=normalize_method
    )
    
    # 6. Baseline modeller için düz veri
    baseline_data = {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train.values,
        "y_test": y_test.values,
    }
    
    # 7. LSTM için sliding windows
    print("\n[*] 6. LSTM Sliding Windows")
    X_train_lstm, y_train_lstm = create_sliding_windows(
        X_train_scaled, y_train.values, window_size
    )
    X_test_lstm, y_test_lstm = create_sliding_windows(
        X_test_scaled, y_test.values, window_size
    )
    
    lstm_data = {
        "X_train": X_train_lstm,
        "X_test": X_test_lstm,
        "y_train": y_train_lstm,
        "y_test": y_test_lstm,
    }
    
    print("\n" + "=" * 60)
    print("[OK] ÖN İŞLEME TAMAMLANDI")
    print("=" * 60)
    
    return {
        "baseline": baseline_data,
        "lstm": lstm_data,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "df_processed": df,
        "train_df": X_train,
        "test_df": X_test,
        "window_size": window_size,
    }
