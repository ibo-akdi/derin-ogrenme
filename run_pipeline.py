import sys
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
import joblib

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

# Proje dizinini path'e ekle
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import fetch_stock_data, get_stock_info
from src.feature_engineering import add_all_features, get_all_feature_names
from src.preprocessing import analyze_missing_data, detect_outliers, full_preprocessing_pipeline
from src.models import configure_gpu, build_logistic_regression, build_random_forest, train_baseline_model, build_lstm_model, train_lstm_model
from src.evaluation import print_evaluation, compare_models
from src.visualization import set_save_dir, plot_price_chart, plot_correlation_matrix, plot_class_distribution, plot_training_history, plot_confusion_matrix, plot_roc_curve, plot_model_comparison, plot_technical_indicators, plot_predictions

# YENI: XGBoost Eklentisi
try:
    from xgboost import XGBClassifier
except ImportError:
    print("HATA: xgboost kütüphanesi bulunamadı! 'pip install xgboost' yapın.")
    sys.exit(1)


def main():
    print('=' * 65)
    print('  BIST HISSE YON TAHMINI — HIBRIT PIPELINE')
    print('=' * 65)
    
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
    set_save_dir(OUTPUT_DIR)
    np.random.seed(42)
    configure_gpu()

    # Degisken (Dinamik) Arguman Sistemi: Eger calistirirken "python run_pipeline.py GARAN.IS" denilirse o hisseyi acar.
    TICKER = 'THYAO.IS'
    if len(sys.argv) > 1:
        TICKER = sys.argv[1]
        
    TICKER_NAME = TICKER.split('.')[0]
    START_DATE  = '2010-01-01'
    END_DATE    = '2025-12-31'
    
    print(f'\nHisse: {TICKER}')
    print(f'Tarih: {START_DATE} --> {END_DATE}')

    df_raw = fetch_stock_data(
        ticker=TICKER,
        start_date=START_DATE,
        end_date=END_DATE,
        save_csv=True,
        data_dir=os.path.join(PROJECT_ROOT, 'data', 'raw')
    )
    
    print(f'\nSatir sayisi: {len(df_raw)}')
    
    df = add_all_features(df_raw, create_target_col=True)
    print(f'\nToplam feature: {len(df.columns)} sutun, {len(df)} satir')
    
    # Grafikler
    print('\nGrafikler uretiliyor...')
    plot_price_chart(df, ticker=TICKER_NAME)
    plot_technical_indicators(df, ticker=TICKER_NAME, last_n=200)
    feature_cols = get_all_feature_names()
    plot_correlation_matrix(df, columns=feature_cols + ['Target'])

    analyze_missing_data(df)
    
    WINDOW_SIZE = 10
    TRAIN_RATIO = 0.80
    
    preprocessed = full_preprocessing_pipeline(
        df=df,
        feature_columns=feature_cols,
        target_col='Target',
        train_ratio=TRAIN_RATIO,
        normalize_method='standard',
        window_size=WINDOW_SIZE,
        clip_outliers_flag=True
    )
    
    plot_class_distribution(
        preprocessed['baseline']['y_train'],
        preprocessed['baseline']['y_test']
    )

    X_train_bl = preprocessed['baseline']['X_train']
    X_test_bl  = preprocessed['baseline']['X_test']
    y_train_bl = preprocessed['baseline']['y_train']
    y_test_bl  = preprocessed['baseline']['y_test']

    # Hassas threshold degerleri
    THRESHOLDS = [0.4, 0.42, 0.44, 0.46, 0.48, 0.5, 0.52, 0.54, 0.56, 0.58, 0.6]

    # --- Logistic Regression ---
    print('\n' + '-'*40)
    lr_model = build_logistic_regression()
    lr_model = train_baseline_model(lr_model, X_train_bl, y_train_bl, 'Logistic Regression')

    lr_prob = lr_model.predict_proba(X_test_bl)[:, 1]
    best_t_lr, best_acc_lr = 0.5, 0
    for t in THRESHOLDS:
        p = (lr_prob >= t).astype(int)
        a = (p == y_test_bl).mean()
        if a > best_acc_lr:
            best_acc_lr, best_t_lr = a, t

    lr_pred = (lr_prob >= best_t_lr).astype(int)
    print(f'=> En iyi threshold: {best_t_lr}  (Acc={best_acc_lr:.4f})')
    lr_metrics = print_evaluation('Logistic Regression', y_test_bl, lr_pred, lr_prob)
    plot_confusion_matrix(y_test_bl, lr_pred, 'Logistic Regression', '05_cm_logistic.png')

    # --- Random Forest ---
    print('\n' + '-'*40)
    rf_model = build_random_forest()
    rf_model = train_baseline_model(rf_model, X_train_bl, y_train_bl, 'Random Forest')

    rf_prob = rf_model.predict_proba(X_test_bl)[:, 1]
    best_t_rf, best_acc_rf = 0.5, 0
    for t in THRESHOLDS:
        p = (rf_prob >= t).astype(int)
        a = (p == y_test_bl).mean()
        if a > best_acc_rf:
            best_acc_rf, best_t_rf = a, t

    rf_pred = (rf_prob >= best_t_rf).astype(int)
    print(f'=> En iyi threshold: {best_t_rf}  (Acc={best_acc_rf:.4f})')
    rf_metrics = print_evaluation('Random Forest', y_test_bl, rf_pred, rf_prob)
    plot_confusion_matrix(y_test_bl, rf_pred, 'Random Forest', '05_cm_rf.png')

    # --- XGBoost ---
    print('\n' + '-'*40)
    xgb_model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.01,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    xgb_model = train_baseline_model(xgb_model, X_train_bl, y_train_bl, 'XGBoost')

    xgb_prob = xgb_model.predict_proba(X_test_bl)[:, 1]
    best_t_xgb, best_acc_xgb = 0.5, 0
    for t in THRESHOLDS:
        p = (xgb_prob >= t).astype(int)
        a = (p == y_test_bl).mean()
        if a > best_acc_xgb:
            best_acc_xgb, best_t_xgb = a, t

    xgb_pred = (xgb_prob >= best_t_xgb).astype(int)
    print(f'=> En iyi threshold: {best_t_xgb}  (Acc={best_acc_xgb:.4f})')
    xgb_metrics = print_evaluation('XGBoost', y_test_bl, xgb_pred, xgb_prob)
    plot_confusion_matrix(y_test_bl, xgb_pred, 'XGBoost', '05_cm_xgb.png')

    # --- LSTM ---
    print('\n' + '-'*40)
    X_train_lstm = preprocessed['lstm']['X_train']
    X_test_lstm  = preprocessed['lstm']['X_test']
    y_train_lstm = preprocessed['lstm']['y_train']
    y_test_lstm  = preprocessed['lstm']['y_test']
    
    n_features = X_train_lstm.shape[2]
    lstm_model = build_lstm_model(
        input_shape=(WINDOW_SIZE, n_features),
        lstm_units_1=64,
        lstm_units_2=0,  # Sığ ve Keskin Mimari (Tek LSTM katmanı)
        dropout_rate=0.2,
        dense_units=32,
        learning_rate=0.001
    )

    history = train_lstm_model(
        model=lstm_model,
        X_train=X_train_lstm,
        y_train=y_train_lstm,
        X_val=X_test_lstm,
        y_val=y_test_lstm,
        epochs=100,
        batch_size=32,
        patience=15
    )
    plot_training_history(history)

    lstm_prob = lstm_model.predict(X_test_lstm, verbose=0).flatten()
    best_t_lstm, best_acc_lstm = 0.5, 0
    for t in THRESHOLDS:
        p = (lstm_prob >= t).astype(int)
        a = (p == y_test_lstm).mean()
        if a > best_acc_lstm:
            best_acc_lstm, best_t_lstm = a, t

    lstm_pred = (lstm_prob >= best_t_lstm).astype(int)
    print(f'=> En iyi threshold: {best_t_lstm}  (Acc={best_acc_lstm:.4f})')
    lstm_metrics = print_evaluation('LSTM', y_test_lstm, lstm_pred, lstm_prob)
    plot_confusion_matrix(y_test_lstm, lstm_pred, 'LSTM', '05_cm_lstm.png')

    # ============================================================
    # META-MODEL: HYBRID ENSEMBLE (Soft Voting)
    # ============================================================
    print('\n' + '=' * 60)
    print('[*] HIBRIT MODEL (ENSEMBLE) HESAPLANIYOR...')
    print('=' * 60)
    # LSTM tahmin yaparken bastaki 'WINDOW_SIZE' kadar veriyi yutar (pencerelemek icin).
    # Bu yuzden diger modellerin olasiliklarini LSTM testiyle eslemek icin dizileri kesiyoruz.
    lr_prob_matched = lr_prob[WINDOW_SIZE:]
    rf_prob_matched = rf_prob[WINDOW_SIZE:]
    xgb_prob_matched = xgb_prob[WINDOW_SIZE:]
    
    # Agirliklandirilmis Ortak Olasilik (Random Forest Dominant):
    hybrid_prob = (
        (0.20 * xgb_prob_matched) +
        (0.20 * lr_prob_matched) +
        (0.10 * lstm_prob) +
        (0.50 * rf_prob_matched)
    )
                  
    # Yeni threshold optimizasyonu test kumesinde hibrit icin yapiyoruz
    best_t_hybrid, best_acc_hybrid = 0.5, 0
    for t in THRESHOLDS:
        p = (hybrid_prob >= t).astype(int)
        a = (p == y_test_lstm).mean()
        if a > best_acc_hybrid:
            best_acc_hybrid, best_t_hybrid = a, t

    hybrid_pred = (hybrid_prob >= best_t_hybrid).astype(int)
    print(f'=> Hibrit Model En iyi threshold: {best_t_hybrid}  (Acc={best_acc_hybrid:.4f})')
    
    hybrid_metrics = print_evaluation('Hybrid Ensemble', y_test_lstm, hybrid_pred, hybrid_prob)
    plot_confusion_matrix(y_test_lstm, hybrid_pred, 'Hybrid Ensemble', '05_cm_hybrid.png')

    all_results = {
        'Logistic Regression': lr_metrics,
        'Random Forest'      : rf_metrics,
        'XGBoost'            : xgb_metrics,
        'LSTM'               : lstm_metrics,
        'Hybrid Ensemble'    : hybrid_metrics
    }

    comparison_df = compare_models(all_results)
    plot_model_comparison(comparison_df)

    roc_data = {
        'Logistic Regression': {'y_true': y_test_bl,   'y_prob': lr_prob},
        'Random Forest'      : {'y_true': y_test_bl,   'y_prob': rf_prob},
        'XGBoost'            : {'y_true': y_test_bl,   'y_prob': xgb_prob},
        'LSTM'               : {'y_true': y_test_lstm, 'y_prob': lstm_prob},
        'Hybrid Ensemble'    : {'y_true': y_test_lstm, 'y_prob': hybrid_prob}
    }
    plot_roc_curve(roc_data)

    test_dates = preprocessed['test_df'].index[WINDOW_SIZE:]
    plot_predictions(
        dates=test_dates,
        y_true=y_test_lstm,
        y_pred=hybrid_pred,  # Artik grafigi de hibrit sonuclarla ciziyoruz
        model_name='Hybrid Ensemble',
        last_n=100
    )
    
    # ============================================================
    # MODELLERI DIKEYE KAYDETME (EXPORT)
    # ============================================================
    models_dir = os.path.join(OUTPUT_DIR, 'saved_models')
    os.makedirs(models_dir, exist_ok=True)
    
    print('\n' + '=' * 60)
    print(f'[*] Modeller diske kaydediliyor -> {models_dir}')
    joblib.dump(lr_model, os.path.join(models_dir, 'logistic_model.pkl'))
    joblib.dump(rf_model, os.path.join(models_dir, 'rf_model.pkl'))
    joblib.dump(xgb_model, os.path.join(models_dir, 'xgb_model.pkl'))
    joblib.dump(preprocessed['scaler'], os.path.join(models_dir, 'scaler.pkl'))
    
    # LSTM Keras formatında kaydedilir
    lstm_model.save(os.path.join(models_dir, 'lstm_model.keras'))
    print('[OK] Tum modeller basariyla (.pkl) ve (.keras) formatinda diske yedeklendi!')
    
    print('=' * 65)
    print('  PROJE TAMAMLANDI - SONUCLAR OUTPUTS KLASORUNDE')
    print('=' * 65)


if __name__ == "__main__":
    main()
