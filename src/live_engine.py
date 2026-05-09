import os
import sys
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow.keras.models import load_model

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import fetch_stock_data
from src.feature_engineering import add_all_features, get_all_feature_names
from src.preprocessing import handle_missing_data

def load_all_models():
    """outputs/saved_models/ altindan modelleri yukler."""
    models_dir = os.path.join(PROJECT_ROOT, 'outputs', 'saved_models')
    
    if not os.path.exists(models_dir) or not os.listdir(models_dir):
        return None
        
    try:
        scaler = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        lr = joblib.load(os.path.join(models_dir, 'logistic_model.pkl'))
        rf = joblib.load(os.path.join(models_dir, 'rf_model.pkl'))
        xgb = joblib.load(os.path.join(models_dir, 'xgb_model.pkl'))
        lstm = load_model(os.path.join(models_dir, 'lstm_model.keras'))
        
        return {
            'scaler': scaler,
            'Logistic Regression': lr,
            'Random Forest': rf,
            'XGBoost': xgb,
            'LSTM': lstm
        }
    except Exception as e:
        print(f"[!] Modeller yuklenirken hata: {e}")
        return None

def get_live_prediction(ticker):
    """
    Belirtilen hisse icin son verileri ceker ve bir sonraki islem gunu tahmini uretir.
    Returns: dict icinde olasılıklar ve karar.
    """
    models = load_all_models()
    if models is None:
        return {"error": "Modeller bulunamadi! Lutfen once egitim (gui.py/run_pipeline.py) islemini yapin."}
        
    # Sadece gecmis 200 gun (Hareketli ortalamalar ve MACD sorunsuz dolsun diye)
    end_date_str = (datetime.now() + timedelta(days=5)).strftime('%Y-%m-%d')
    start_date_str = (datetime.now() - timedelta(days=250)).strftime('%Y-%m-%d')
    
    raw_df = fetch_stock_data(ticker, start_date=start_date_str, end_date=end_date_str, save_csv=False)
    
    if raw_df is None or len(raw_df) == 0:
        return {"error": "Hisse verisi yfinance uzerinden cekilemedi."}
        
    df = add_all_features(raw_df, create_target_col=False) # predictionda target=nan olur
    df = handle_missing_data(df)
    
    if len(df) < 50:
         return {"error": "Hesaplama icin yeterli gecmis veri olusmadi."}
         
    # En sonki guncel tarih ve fiyat
    last_date = df.index[-1].strftime('%Y-%m-%d')
    last_close = df['Close'].iloc[-1]
    
    feature_cols = get_all_feature_names()
    feature_cols = [c for c in feature_cols if c in df.columns]
    
    X = df[feature_cols].copy()
    
    # Scale Data
    scaler = models['scaler']
    try:
        X_scaled = scaler.transform(X)
    except Exception as e:
         return {"error": f"Veri olcekleme hatasi: {e}"}
         
    WINDOW_SIZE = 10
    if len(X_scaled) < WINDOW_SIZE:
        return {"error": "LSTM verisi icin yeterli gun yok."}
        
    # Geleneksel/Flat modeller sadece son gunun verisine bakar:
    X_last_flat = X_scaled[-1].reshape(1, -1)
    
    # LSTM son WINDOW_SIZE gunun verisine (sekans) bakar:
    X_last_window = X_scaled[-WINDOW_SIZE:].reshape(1, WINDOW_SIZE, len(feature_cols))
    
    # Tahmin hesaplamalari (Probability of UP -> Sınıf 1)
    # Lojistik Regresyon
    lr_prob = float(models['Logistic Regression'].predict_proba(X_last_flat)[0][1])
    # Random Forest
    rf_prob = float(models['Random Forest'].predict_proba(X_last_flat)[0][1])
    # XGBoost
    xgb_prob = float(models['XGBoost'].predict_proba(X_last_flat)[0][1])
    # LSTM
    lstm_prob = float(models['LSTM'].predict(X_last_window, verbose=0).flatten()[0])
    
    # Hibrit Hesaplama (Ana projedeki ayni agirliklarla)
    hybrid_prob = (0.2 * xgb_prob) + (0.2 * lr_prob) + (0.1 * lstm_prob) + (0.5 * rf_prob)
    
    consensus_decision = "YÜKSELİR (UP)" if hybrid_prob >= 0.50 else "DÜŞER (DOWN)"
    
    return {
        "success": True,
        "ticker": ticker,
        "last_date": last_date,
        "last_close": last_close,
        "lr_prob": lr_prob * 100,
        "rf_prob": rf_prob * 100,
        "xgb_prob": xgb_prob * 100,
        "lstm_prob": lstm_prob * 100,
        "hybrid_prob": hybrid_prob * 100,
        "consensus": consensus_decision
    }
