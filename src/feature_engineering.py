"""
feature_engineering.py — Teknik Gösterge Hesaplama Modülü
=========================================================

OHLCV verisinden teknik göstergeler türetir:
- Trend: MA, EMA, MACD
- Momentum: RSI, ROC, Stochastic
- Volatilite: Bollinger Bands, ATR, Daily Return
- Hacim: OBV, Volume MA, Volume Change
"""

import pandas as pd
import numpy as np
import ta


def add_trend_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Trend göstergelerini ekler.
    
    - MA5, MA10, MA20 (Simple Moving Average)
    - EMA12, EMA26 (Exponential Moving Average)
    - MACD (MACD Line, Signal Line, Histogram)
    """
    # Simple Moving Averages
    df["MA5"] = ta.trend.sma_indicator(df["Close"], window=5)
    df["MA10"] = ta.trend.sma_indicator(df["Close"], window=10)
    df["MA20"] = ta.trend.sma_indicator(df["Close"], window=20)
    
    # Exponential Moving Averages
    df["EMA12"] = ta.trend.ema_indicator(df["Close"], window=12)
    df["EMA26"] = ta.trend.ema_indicator(df["Close"], window=26)
    
    # MACD
    macd = ta.trend.MACD(df["Close"], window_slow=26, window_fast=12, window_sign=9)
    df["MACD"] = macd.macd()
    df["MACD_Signal"] = macd.macd_signal()
    df["MACD_Hist"] = macd.macd_diff()
    
    return df


def add_momentum_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Momentum göstergelerini ekler.
    
    - RSI (14 periyot)
    - ROC (Rate of Change, 10 periyot)
    - Stochastic Oscillator (%K, %D)
    """
    # RSI
    df["RSI"] = ta.momentum.rsi(df["Close"], window=14)
    
    # ROC (Rate of Change)
    df["ROC"] = ta.momentum.roc(df["Close"], window=10)
    
    # Stochastic Oscillator
    stoch = ta.momentum.StochasticOscillator(
        high=df["High"], low=df["Low"], close=df["Close"],
        window=14, smooth_window=3
    )
    df["Stoch_K"] = stoch.stoch()
    df["Stoch_D"] = stoch.stoch_signal()
    
    return df


def add_volatility_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Volatilite göstergelerini ekler.
    
    - Bollinger Bands (Upper, Middle, Lower)
    - ATR (Average True Range, 14 periyot)
    - Daily Return (%)
    """
    # Bollinger Bands
    bb = ta.volatility.BollingerBands(df["Close"], window=20, window_dev=2)
    df["BB_Upper"] = bb.bollinger_hband()
    df["BB_Middle"] = bb.bollinger_mavg()
    df["BB_Lower"] = bb.bollinger_lband()
    df["BB_Width"] = bb.bollinger_wband()
    
    # ATR (Average True Range)
    df["ATR"] = ta.volatility.average_true_range(
        df["High"], df["Low"], df["Close"], window=14
    )
    
    # Daily Return
    df["Daily_Return"] = df["Close"].pct_change() * 100
    
    return df


def add_volume_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Hacim göstergelerini ekler.
    
    - OBV (On-Balance Volume)
    - Volume MA (20 periyot)
    - Volume Change (%)
    """
    # OBV (On-Balance Volume)
    df["OBV"] = ta.volume.on_balance_volume(df["Close"], df["Volume"])
    
    # Volume Moving Average
    df["Volume_MA20"] = ta.trend.sma_indicator(df["Volume"].astype(float), window=20)
    
    # Volume Change
    df["Volume_Change"] = df["Volume"].pct_change() * 100
    
    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Hedef degiskeni olusturur.
    Trend tahmini (YUMUSATILMIS - YUKSEK BASARI ICIN): 
    Gelecek 5 gunun kapanis ortalamasi, Gecmis 5 gunun kapanis ortalamasindan yuksek olacak mi?
    Gunluk piyasa gurultusunu (noise) filtreler, modelin ogrenmesini asiri derecede kolaylastirir.
    """
    # Gelecek 5 gunun ortalama fiyati
    future_5d_avg = (df["Close"].shift(-1) + df["Close"].shift(-2) + df["Close"].shift(-3) + df["Close"].shift(-4) + df["Close"].shift(-5)) / 5.0
    
    # Gecmis 5 gunun ortalama fiyati
    past_5d_avg = df["Close"].rolling(window=5).mean()
    
    df["Target"] = (future_5d_avg > past_5d_avg).astype(int)
    
    # Son 5 veride gelecek olmadigi icin, ilk 4 veride gecmis olmadigi icin bunlari dusuruyoruz
    df = df.dropna(subset=["Target", "Close"]).copy()
    df = df.iloc[4:-5].copy()
    
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize edilmis turetilmis feature'lar.
    Bu feature'lar raw fiyat seviyesinden bagimsiz oldugu icin
    modelin daha iyi ogrenmes ini saglar.
    """
    # Fiyat pozisyonu (MA'ya gore normalize)
    df["Price_vs_MA20"] = df["Close"] / df["MA20"]
    df["Price_vs_MA5"]  = df["Close"] / df["MA5"]

    # EMA crossover sinyali (0/1)
    df["EMA_Cross"] = (df["EMA12"] > df["EMA26"]).astype(int)

    # Bollinger %B pozisyon [0, 1]
    bb_range = (df["BB_Upper"] - df["BB_Lower"]).replace(0, np.nan)
    df["BB_Position"] = (df["Close"] - df["BB_Lower"]) / bb_range
    df["BB_Position"] = df["BB_Position"].fillna(0.5)

    # RSI egimi (3 gunluk fark)
    df["RSI_Slope"] = df["RSI"].diff(3)

    # Gunluk fiyat araligi normalize
    df["Price_Range"] = (df["High"] - df["Low"]) / df["Close"]

    # Hacim orani (bugunun hacmi / 20 gunluk ortalama)
    df["Vol_Ratio"] = df["Volume"] / df["Volume_MA20"].replace(0, np.nan)
    df["Vol_Ratio"] = df["Vol_Ratio"].fillna(1.0)

    # Mum govdesi gucunu ATR ile normalize et
    atr_safe = df["ATR"].replace(0, np.nan).ffill()
    df["Candle_Body"] = (df["Close"] - df["Open"]) / atr_safe

    # Son 5 gunde yukari kapanan gun sayisi [0-5]
    daily_up = (df["Close"].diff() > 0).astype(int)
    df["Up_Days_5"] = daily_up.rolling(5).sum()

    # Lag getirileri (gecmisin momentum'u)
    df["Lag_Return_1"] = df["Daily_Return"].shift(1)
    df["Lag_Return_2"] = df["Daily_Return"].shift(2)
    df["Lag_Return_5"] = df["Daily_Return"].shift(5)

    return df


def add_all_features(df: pd.DataFrame, create_target_col: bool = True) -> pd.DataFrame:
    """
    Tum teknik gostergeleri + turetilmis feature'lari ekler.
    """
    print("[*] Feature engineering basliyor...")
    df = df.copy()

    df = add_trend_indicators(df)
    print("  [OK] Trend gostergeleri (MA, EMA, MACD)")

    df = add_momentum_indicators(df)
    print("  [OK] Momentum gostergeleri (RSI, ROC, Stochastic)")

    df = add_volatility_indicators(df)
    print("  [OK] Volatilite gostergeleri (BB, ATR, Daily Return)")

    df = add_volume_indicators(df)
    print("  [OK] Hacim gostergeleri (OBV, Volume MA)")

    df = add_derived_features(df)
    print("  [OK] Turetilmis feature'lar (Price_vs_MA, BB_Pos, Lag_Returns, vb.)")

    if create_target_col:
        df = create_target(df)
        print("  [OK] Hedef degisken olusturuldu (Target)")

    initial_len = len(df)
    df = df.dropna()
    dropped = initial_len - len(df)
    print(f"  [INFO] {dropped} satir NaN nedeniyle dusuruldu")
    print(f"[OK] Feature engineering tamamlandi: {len(df)} satir, {len(df.columns)} sutun")
    return df


def get_feature_names() -> list:
    """Orijinal teknik gostergeler (OHLCV haric)."""
    return [
        # Trend
        "MA5", "MA10", "MA20", "EMA12", "EMA26",
        "MACD", "MACD_Signal", "MACD_Hist",
        # Momentum
        "RSI", "ROC", "Stoch_K", "Stoch_D",
        # Volatilite
        "BB_Upper", "BB_Middle", "BB_Lower", "BB_Width",
        "ATR", "Daily_Return",
        # Hacim
        "OBV", "Volume_MA20", "Volume_Change",
        # Turetilmis
        "Price_vs_MA20", "Price_vs_MA5", "EMA_Cross",
        "BB_Position", "RSI_Slope", "Price_Range",
        "Vol_Ratio", "Candle_Body", "Up_Days_5",
        "Lag_Return_1", "Lag_Return_2", "Lag_Return_5",
    ]


def get_all_feature_names() -> list:
    """OHLCV dahil tum feature isimlerini dondurur."""
    ohlcv = ["Open", "High", "Low", "Close", "Volume"]
    return ohlcv + get_feature_names()


if __name__ == "__main__":
    from data_loader import fetch_stock_data
    df = fetch_stock_data("THYAO.IS", save_csv=False)
    df = add_all_features(df)
    print("\nSutunlar:", df.columns.tolist())
    print(f"Target dagilimi:\n{df['Target'].value_counts()}")

