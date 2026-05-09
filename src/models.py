"""
models.py -- Model Tanimlari
=============================

Baseline modeller:
- Logistic Regression
- Random Forest

Deep Learning:
- LSTM (Keras/TensorFlow)
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # TF uyarilari sustur

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Input, Conv1D, MaxPooling1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam


# ================================================================
# GPU Ayarları
# ================================================================
def configure_gpu():
    """GPU bellek yönetimi."""
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"[OK] GPU bulundu: {len(gpus)} adet")
            for gpu in gpus:
                print(f"     {gpu.name}")
        except RuntimeError as e:
            print(f"[WARN] GPU ayari hatasi: {e}")
    else:
        print("[INFO] GPU bulunamadi, CPU kullanilacak.")


# ================================================================
# BASELINE MODELLER
# ================================================================
def build_logistic_regression(C: float = 0.1, max_iter: int = 2000) -> LogisticRegression:
    """
    Logistic Regression modeli.
    C=0.1 -> daha guclu L2 regularization (overfitting azaltir)
    """
    model = LogisticRegression(
        C=C,
        max_iter=max_iter,
        random_state=42,
        solver="saga",
        penalty="l2",
        class_weight="balanced"
    )
    print("[OK] Logistic Regression modeli olusturuldu (C=%.2f, solver=saga)" % C)
    return model


def build_random_forest():
    """
    Random Forest modeli olusturur.
    Genisletilmis Veri Icin Guncellenmis Hiperparametreler.
    """
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=12,
        min_samples_leaf=10,
        max_features='sqrt',
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    )
    print("[OK] Gelistirilmis Random Forest modeli olusturuldu (n=500, depth=12)")
    return model


def train_baseline_model(model, X_train, y_train, model_name: str = "Baseline"):
    """
    Baseline modeli eğitir.
    """
    print(f"\n[*] {model_name} eğitiliyor...")
    model.fit(X_train, y_train)
    
    train_accuracy = model.score(X_train, y_train)
    print(f"   Train Accuracy: {train_accuracy:.4f}")
    
    return model


# ================================================================
# LSTM MODELİ
# ================================================================
def build_lstm_model(
    input_shape: tuple,
    lstm_units_1: int = 32,
    lstm_units_2: int = 16,
    dropout_rate: float = 0.4,
    dense_units: int = 16,
    learning_rate: float = 0.001
) -> Sequential:
    """
    LSTM modeli (Kucultulmus, Overfitting'e karsi L2 Regulasyonlu)
    """
    from tensorflow.keras.regularizers import l2
    
    model = Sequential()
    
    if lstm_units_2 > 0:
        model.add(LSTM(lstm_units_1, return_sequences=True, input_shape=input_shape, kernel_regularizer=l2(0.001)))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))
        model.add(LSTM(lstm_units_2, return_sequences=False, kernel_regularizer=l2(0.001)))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))
    else:
        model.add(LSTM(lstm_units_1, return_sequences=False, input_shape=input_shape, kernel_regularizer=l2(0.001)))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))
        
    model.add(Dense(dense_units, activation="relu", kernel_regularizer=l2(0.001)))
    model.add(Dropout(dropout_rate * 0.5))
    model.add(Dense(1, activation="sigmoid"))
    
    # Compile
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    
    print("[OK] Kucultulmus L2-Regularized LSTM modeli olusturuldu.")
    return model


def get_callbacks(patience: int = 10, min_lr: float = 1e-6) -> list:
    """
    Eğitim callback'lerini döndürür.
    
    - EarlyStopping: Overfitting'i önler
    - ReduceLROnPlateau: Öğrenme hızını dinamik ayarlar
    """
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=min_lr,
            verbose=1
        )
    ]
    return callbacks


def train_lstm_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray = None,
    y_val: np.ndarray = None,
    epochs: int = 100,
    batch_size: int = 32,
    validation_split: float = 0.1,
    patience: int = 10
):
    """
    LSTM modelini eğitir.
    
    Parameters
    ----------
    model : Sequential
        Keras LSTM modeli
    X_train, y_train : np.ndarray
        Eğitim verisi
    X_val, y_val : np.ndarray
        Doğrulama verisi (None ise validation_split kullanılır)
    epochs : int
        Maksimum epoch sayısı
    batch_size : int
        Batch boyutu
    validation_split : float
        X_val yoksa kullanılacak doğrulama oranı
    patience : int
        EarlyStopping patience
        
    Returns
    -------
    history
        Eğitim geçmişi
    """
    print(f"\n[*] LSTM eğitimi başlıyor...")
    print(f"   Epochs: {epochs}")
    print(f"   Batch Size: {batch_size}")
    print(f"   Patience: {patience}")
    
    callbacks = get_callbacks(patience=patience)
    
    if X_val is not None and y_val is not None:
        validation_data = (X_val, y_val)
        val_split = None
    else:
        validation_data = None
        val_split = validation_split
        
    # Class weights hesapla
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y_train)
    c_weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    class_weight_dict = {classes[i]: c_weights[i] for i in range(len(classes))}
    print(f"   Class Weights: {class_weight_dict}")
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=validation_data,
        validation_split=val_split if validation_data is None else None,
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    print(f"\n[OK] LSTM eğitimi tamamlandı!")
    print(f"   Toplam epoch: {len(history.history['loss'])}")
    print(f"   Son train loss: {history.history['loss'][-1]:.4f}")
    print(f"   Son train accuracy: {history.history['accuracy'][-1]:.4f}")
    
    if "val_loss" in history.history:
        print(f"   Son val loss: {history.history['val_loss'][-1]:.4f}")
        print(f"   Son val accuracy: {history.history['val_accuracy'][-1]:.4f}")
    
    return history


if __name__ == "__main__":
    configure_gpu()
    
    # Test LSTM model build
    test_model = build_lstm_model(input_shape=(30, 26))
    print(f"\nModel parametreleri: {test_model.count_params():,}")
