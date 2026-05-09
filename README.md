# 📈 BIST Hisse Yön Tahmini ve Backtest Simülatörü — Deep Learning & Ensemble

## 🎯 Proje Amacı

Bu proje, BIST'te (Borsa İstanbul) işlem gören hisse senetleri için teknik analiz göstergelerini ve geçmiş fiyat hareketlerini kullanarak **yarınki kapanış fiyatının bugüne göre yukarı mı (1) yoksa aşağı mı (0) olacağını** tahmin etmeyi sağlayan bir **ikili sınıflandırma (binary classification)** sistemidir.

Ayrıca sisteme dahil edilen **Backtest Motoru** sayesinde, model algoritmalarının % doğruluk oranlarıyla yetinmeyip; *"100.000 TL başlangıç sermayesi ile bu yapay zekaya işlem yaptırsaydım geçmişte ne kadar para kazanırdım?"* sorusunun gerçekçi bir finansal simülasyonunu yapmanıza olanak tanır.

## 🏗️ Proje Yapısı

```
derin/
├── data/raw/                      # Ham veriler (CSV)
├── notebooks/
│   └── bist_yon_tahmini.ipynb     # Taslak/Ar-ge notebookları
├── src/
│   ├── data_loader.py             # Veri çekme (yfinance)
│   ├── feature_engineering.py     # Teknik göstergelerin hesaplanması
│   ├── preprocessing.py           # Veri temizleme, ölçeklendirme, pencereleme
│   ├── models.py                  # Keras ve Sklearn model tanımları
│   ├── evaluation.py              # Model ölçüm metrikleri
│   ├── visualization.py           # Grafik çizim fonksiyonları
│   └── backtest_engine.py         # Kâr/Zarar yatırım simülasyon mantığı (YENİ)
├── outputs/                       
│   ├── saved_models/              # Eğitilmiş modellerin (.pkl, .keras) diske kaydedildiği yer
│   └── *.png                      # Görsel çıktılar (Confusion matrix, ROC curve vb.)
├── gui.py                         # Ana Model Eğitim (Pipeline) Masaüstü Arayüzü (YENİ)
├── backtest_gui.py                # Backtest (Geriye Dönük Cüzdan) Masaüstü Arayüzü (YENİ)
├── run_pipeline.py                # Tüm eğitim ve test sürecini çalıştıran CLI Otomasyonu
├── requirements.txt
└── README.md
```

## 📊 Kullanılan Teknik Göstergeler

| Kategori | Göstergeler |
|----------|-------------|
| **Trend** | MA5, MA10, MA20, EMA12, EMA26, MACD |
| **Momentum** | RSI, ROC, Stochastic (%K, %D) |
| **Volatilite** | Bollinger Bands, ATR, Daily Return |
| **Hacim** | OBV, Volume MA, Volume Change |

## 🤖 Kullanılan Yapay Zeka Modelleri

Sistem başarısını artırmak için birden çok modeli yarıştırır ve harmanlar:
1. **Logistic Regression** (Baseline / Temel Model)
2. **Random Forest** (Tree-based Baseline)
3. **XGBoost** (Advanced Gradient Boosting)
4. **LSTM** (Deep Learning — Geriye dönük 'window' dizilimleriyle zaman serisi algısı)
5. **Hybrid Ensemble** (Model-Birleştirici — Meta Model): Yukarıdaki tüm olasılıkları kendi belirlediği ağırlıklarla birleştirerek (Soft Voting) işlem onayı veren en son ve en güvenilir yapı.

---

## 🚀 Kurulum

Ortamı hazırlamak için gerekli bağımlılıkları terminalinizden kurun:
```bash
pip install -r requirements.txt
```

---

## 📋 Kullanım

Kullanım süreciniz genelde 2 temel aşamadan oluşur: Eğitim ve Test.

### 1. Eğitim (Sisteme Hisseyi Öğretmek)

Öncelikle üzerinde analiz yapmak istediğiniz hisseyi modellere öğretmeniz / ağırlıkları diske kaydettirmeniz gerekir. Bunu iki yolla yapabilirsiniz:

**Seçenek A (Masaüstü Arayüzü ile):**
```bash
python gui.py
```
Açılan pencereden bir hisse seçip "Tetikle" diyerek tüm sürecin (Veri indirme -> Özellik Çıkarma -> LSTM, XGBoost Eğitimleri -> Diske Kayıt) terminal benzeri hoş bir arayüzde tamamlanmasını izleyebilirsiniz.

**Seçenek B (Komut Satırından Hızlıca):**
```bash
python run_pipeline.py EREGL.IS
```
*(Dosya içerisinden START_DATE gibi tarih değişkenlerini manuel güncelleyebilirsiniz.)*

### 2. Backtest & Simülasyon (Modellerin Kârlılığını Ölçmek)

Eğitilen modellerden çıkan tahminlerle sanal bir yatırım gerçekleştirip, pürüzsüz bir arayüzde getiri hesaplamak (Sermaye vs. Buy&Hold karşılaştırması) için kullanılır.

```bash
python backtest_gui.py
```

Açılan simülasyon ekranında:
* Eğitimini yaptığınız **Hisse Kodunu** (Örn: THYAO.IS) seçin.
* Kullanmak istediğiniz **Yapay Zeka Modelini** seçin (Genellikle *Hybrid Ensemble* önerilir).
* Başlangıç bütçesini, aralığı ve komisyon (%0.04 gibi ondalıklı hesaplar için) oranını girerek **"Simülasyonu Başlat"** deyin.

Eğriler, piyasanın doğal getirisini yenip yenemediğinizi net bir şekilde size gösterecektir.

---

## ⚠️ Önemli Notlar ve Mimari Kararlar

*   **Piyasa Rejimi (Market Regime):** BIST'te pandemi veya yüksek enflasyon dönemlerindeki "sürekli ralli" dönemleri veride anomali yaratabilir. Doğru ve güncel kalibrasyon için eğitim başlangıç tarihi (`START_DATE`) `run_pipeline.py` içerisinden `2019-01-01` veya `2022-01-01` gibi periyotlara alınarak testler daraltılmalıdır.
*   **Transfer Learning Niteliği:** Backtest yaparken eğitmediğiniz *yeni bir* hisseyi sorsaydınız bile sistem çalışırdı! Fakat mevcut model (`saved_models/`) son işlettiğiniz hissede ezberlendiğinden, yapacağı işlemler aslında bir çeşit *(Transfer Learning / Genelleme)* olacaktır. Sağlıklı "Hisseye Özgü" tahmin için *önce `gui.py` -> sonra `backtest_gui.py`* sırası bozulmamalıdır.
*   **Leakage-Free (Kaçaksız) Normalizasyon**: Gelecekten istatistik kaçmaması (Veri sızıntısı) için `MinMaxScaler` dahil tüm nesneler **yalnızca Eğitim (Train)** setine göre kalibre edilmiş ve Test setine o kalibrasyon standart olarak sunulmuştur.
