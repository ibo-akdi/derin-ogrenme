import os
import sys
import joblib
import pandas as pd
import numpy as np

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
from src.preprocessing import create_sliding_windows, handle_missing_data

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

def run_backtest(ticker, initial_capital=100000.0, start_date='2020-01-01', end_date='2025-12-31', model_name='Hybrid Ensemble', commission=0.0):
    models = load_all_models()
    if models is None:
        return {"error": "Modeller bulunamadi! Lutfen once ana egitimden modelleri basariyla kaydedin."}
        
    print(f"[*] Backtest icin veri cekiliyor: {ticker} ({start_date} - {end_date})")
    
    # Biz tarih olarak 'start_date' den backtest baslatacagiz,
    # ama gostergelerin/pencerelerin sifir cikmamasi icin 2 yil gecmisten veri cekiyoruz.
    fetch_start = pd.to_datetime(start_date) - pd.Timedelta(days=700)
    fetch_start_str = fetch_start.strftime("%Y-%m-%d")
    
    raw_df = fetch_stock_data(ticker, fetch_start_str, end_date, save_csv=False)
    if raw_df is None or len(raw_df) == 0:
        return {"error": "Veri çekilemedi. Bağlantıyı veya hisse kodunu kontrol edin."}
        
    df = add_all_features(raw_df, create_target_col=True)
    df = handle_missing_data(df)
    
    # Simdi gercek analiz araligini keselim
    eval_mask = df.index >= pd.to_datetime(start_date)
    # Eger eval oncesi 10 window gidemezsek hata verir, biraz margin birakalim
    margin_mask = df.index >= (pd.to_datetime(start_date) - pd.Timedelta(days=30))
    work_df = df[margin_mask].copy()
    
    if len(work_df) < 50:
        return {"error": "Seçilen tarih aralığında yeterince işlenebilir veri yok."}
        
    feature_cols = get_all_feature_names()
    feature_cols = [c for c in feature_cols if c in work_df.columns]
    
    X = work_df[feature_cols].copy()
    y = work_df['Target'].values
    
    # Scale Data
    scaler = models['scaler']
    try:
        X_scaled = scaler.transform(X)
    except Exception as e:
        return {"error": f"Veri scale hatasi (Scaler uyusmuyor olabilir): {e}"}
        
    WINDOW_SIZE = 10
    X_windows, _ = create_sliding_windows(X_scaled, y, WINDOW_SIZE)
    
    # LSTM'nin aldigi verinin boyutuna gore diger modelleri de ayarlari (ilk n satir siliniyor cunku)
    X_flat = X_scaled[WINDOW_SIZE:]
    mapped_dates = work_df.index[WINDOW_SIZE:]
    closes = work_df['Close'].values[WINDOW_SIZE:]
    
    # Tahmin Olasiliklari
    lr_prob = models['Logistic Regression'].predict_proba(X_flat)[:, 1]
    rf_prob = models['Random Forest'].predict_proba(X_flat)[:, 1]
    xgb_prob = models['XGBoost'].predict_proba(X_flat)[:, 1]
    lstm_prob = models['LSTM'].predict(X_windows, verbose=0).flatten()
    
    if model_name == 'Logistic Regression':
        pred = (lr_prob >= 0.5).astype(int)
    elif model_name == 'Random Forest':
        pred = (rf_prob >= 0.5).astype(int)
    elif model_name == 'XGBoost':
        pred = (xgb_prob >= 0.5).astype(int)
    elif model_name == 'LSTM':
        pred = (lstm_prob >= 0.5).astype(int)
    elif model_name == 'Hybrid Ensemble':
        # Ana kodun agirliklari
        hybrid_prob = (0.2 * xgb_prob) + (0.2 * lr_prob) + (0.1 * lstm_prob) + (0.5 * rf_prob)
        pred = (hybrid_prob >= 0.5).astype(int)
    else:
        return {"error": "Bilinmeyen model tipi."}
        
    # --- PnL HESAPLAMASI (BACKTEST LOOP) ---
    capital = float(initial_capital)
    bh_capital = float(initial_capital)
    
    # Baslangic degerleri
    equity_curve = []
    bh_curve = []
    valid_dates = []
    
    trade_count = 0
    win_count = 0
    
    # Sirayla gun gun ilerle. 
    # [i]'nci gundeki prediction, YARIN (i+1) yukselecek mi demektir.
    # Eger pred[i] == 1 ise, i kapanisinda al, i+1 kapanisinda sat.
    for i in range(len(pred) - 1):
        # Eger su anki tarih, asil "start_date" mizden kucukse kayit islemine baslama
        if mapped_dates[i] < pd.to_datetime(start_date):
            continue
            
        trade_ret = (closes[i+1] - closes[i]) / closes[i]
        
        # Buy & Hold mantigi her zaman market_return kadar artar
        bh_capital = bh_capital * (1 + trade_ret)
        
        # Algoritma
        if pred[i] == 1:
            trade_count += 1
            # Komisyonu kaba bir modelle hem alista hem satista duseriz
            net_ret = trade_ret - (commission * 2)
            capital = capital * (1 + net_ret)
            
            if net_ret > 0:
                win_count += 1
                
        equity_curve.append(capital)
        bh_curve.append(bh_capital)
        valid_dates.append(mapped_dates[i+1])
        
    if len(equity_curve) == 0:
        return {"error": f"{start_date} ve sonrasina ait fiyat hareketi hesaplanamadi."}

    roi = ((capital - initial_capital) / initial_capital) * 100
    bh_roi = ((bh_capital - initial_capital) / initial_capital) * 100
    win_rate = (win_count / trade_count * 100) if trade_count > 0 else 0
    
    return {
        "success": True,
        "ticker": ticker,
        "initial_capital": initial_capital,
        "final_capital": capital,
        "roi_pct": roi,
        "bh_final_capital": bh_capital,
        "bh_roi_pct": bh_roi,
        "trade_count": trade_count,
        "win_rate": win_rate,
        "dates": valid_dates,
        "equity_curve": equity_curve,
        "bh_curve": bh_curve
    }
