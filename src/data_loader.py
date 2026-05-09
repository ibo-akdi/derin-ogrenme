"""
data_loader.py — BIST Hisse Verisi Çekme Modülü
================================================

yfinance kütüphanesi ile BIST hisselerinin geçmiş fiyat verilerini çeker.
Günlük OHLCV (Open, High, Low, Close, Volume) verisi sağlar.
"""

import os
import pandas as pd
import yfinance as yf
from datetime import datetime


# BIST 30 hisseleri (gerekirse genişletilebilir)
BIST30_TICKERS = [
    "THYAO.IS", "ASELS.IS", "GARAN.IS", "AKBNK.IS", "YKBNK.IS",
    "SISE.IS", "EREGL.IS", "KCHOL.IS", "SAHOL.IS", "TUPRS.IS",
    "BIMAS.IS", "TCELL.IS", "PGSUS.IS", "TAVHL.IS", "SASA.IS",
    "KOZAL.IS", "KOZAA.IS", "HEKTS.IS", "FROTO.IS", "TOASO.IS",
    "PETKM.IS", "ENKAI.IS", "ARCLK.IS", "TTKOM.IS", "GUBRF.IS",
    "EKGYO.IS", "ISCTR.IS", "MGROS.IS", "KONTR.IS", "ODAS.IS"
]

# Varsayılan tarih aralığı
DEFAULT_START = "2010-01-01"
DEFAULT_END = datetime.now().strftime("%Y-%m-%d")


def fetch_stock_data(
    ticker: str = "THYAO.IS",
    start_date: str = DEFAULT_START,
    end_date: str = DEFAULT_END,
    save_csv: bool = True,
    data_dir: str = None
) -> pd.DataFrame:
    """
    Belirtilen hisse senedinin geçmiş fiyat verilerini çeker.
    
    Parameters
    ----------
    ticker : str
        Hisse senedi sembolü (örn: "THYAO.IS")
    start_date : str
        Başlangıç tarihi (YYYY-MM-DD)
    end_date : str
        Bitiş tarihi (YYYY-MM-DD)
    save_csv : bool
        CSV olarak kaydetme
    data_dir : str
        Veri kayıt dizini
        
    Returns
    -------
    pd.DataFrame
        OHLCV verisi
    """
    print(f"[*] {ticker} verisi çekiliyor... ({start_date} --> {end_date})")
    
    stock = yf.Ticker(ticker)
    df = stock.history(start=start_date, end=end_date, auto_adjust=True)
    
    if df.empty:
        raise ValueError(f"[ERROR] {ticker} için veri bulunamadı!")
    
    # Gereksiz sütunları kaldır
    cols_to_drop = ["Dividends", "Stock Splits"]
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    # Index'i datetime olarak ayarla
    df.index = pd.to_datetime(df.index)
    df.index = df.index.tz_localize(None)  # timezone bilgisini kaldır
    df.index.name = "Date"
    
    # Sütun isimlerini standartlaştır
    df.columns = ["Open", "High", "Low", "Close", "Volume"]
    
    print(f"[OK] {len(df)} günlük veri çekildi.")
    print(f"   [*] İlk tarih: {df.index[0].strftime('%Y-%m-%d')}")
    print(f"   [*] Son tarih: {df.index[-1].strftime('%Y-%m-%d')}")
    
    # CSV olarak kaydet
    if save_csv:
        if data_dir is None:
            data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw")
        os.makedirs(data_dir, exist_ok=True)
        
        filename = f"{ticker.replace('.IS', '')}_daily.csv"
        filepath = os.path.join(data_dir, filename)
        df.to_csv(filepath)
        print(f"[*] Veri kaydedildi: {filepath}")
    
    return df


def load_stock_data(ticker: str = "THYAO", data_dir: str = None) -> pd.DataFrame:
    """
    Daha önce kaydedilmiş CSV verisini yükler.
    
    Parameters
    ----------
    ticker : str
        Hisse senedi sembolü (IS uzantısız)
    data_dir : str
        Veri dizini
        
    Returns
    -------
    pd.DataFrame
        OHLCV verisi
    """
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw")
    
    filepath = os.path.join(data_dir, f"{ticker}_daily.csv")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"[ERROR] Dosya bulunamadı: {filepath}")
    
    df = pd.read_csv(filepath, index_col="Date", parse_dates=True)
    print(f"[OK] {ticker} verisi yüklendi: {len(df)} satır")
    
    return df


def get_stock_info(ticker: str = "THYAO.IS") -> dict:
    """
    Hisse senedi hakkında temel bilgileri döndürür.
    
    Parameters
    ----------
    ticker : str
        Hisse senedi sembolü
        
    Returns
    -------
    dict
        Hisse bilgileri
    """
    stock = yf.Ticker(ticker)
    info = stock.info
    
    summary = {
        "Şirket": info.get("longName", "N/A"),
        "Sektör": info.get("sector", "N/A"),
        "Piyasa Değeri": info.get("marketCap", "N/A"),
        "52 Hafta En Yüksek": info.get("fiftyTwoWeekHigh", "N/A"),
        "52 Hafta En Düşük": info.get("fiftyTwoWeekLow", "N/A"),
        "Ortalama Hacim": info.get("averageVolume", "N/A"),
    }
    
    return summary


if __name__ == "__main__":
    # Test
    df = fetch_stock_data("THYAO.IS")
    print(df.head())
    print(df.describe())
