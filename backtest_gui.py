import tkinter as tk
from tkinter import ttk, messagebox
import threading
import sys
import os

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.backtest_engine import run_backtest

BIST_STOCKS = [
    "THYAO.IS", "ASELS.IS", "GARAN.IS", "EREGL.IS", 
    "TUPRS.IS", "SISE.IS", "AKBNK.IS", "KCHOL.IS", "BIMAS.IS",
    "SAHOL.IS", "ENKAI.IS", "TCELL.IS", "ISCTR.IS"
]

MODELS = [
    "Hybrid Ensemble", "LSTM", "XGBoost", 
    "Random Forest", "Logistic Regression"
]

class BacktestGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("BIST Yapay Zeka Backtest Simülasyonu")
        self.geometry("1100x800")
        self.configure(bg="#1E1E1E")
        self.style = ttk.Style(self)
        self.style.theme_use('clam')
        
        self.style.configure("TFrame", background="#1E1E1E")
        self.style.configure("TLabel", background="#1E1E1E", foreground="#E0E0E0", font=("Segoe UI", 11))
        self.style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"), foreground="#FFCA28")
        self.style.configure("Result.TLabel", font=("Segoe UI", 13, "bold"), foreground="#00E676")
        self.style.configure("TButton", font=("Segoe UI", 11, "bold"), background="#FFCA28", foreground="#1E1E1E", padding=5)
        self.style.map("TButton", background=[('active', '#FFB300'), ('disabled', '#555555')])
        
        self.figure = Figure(figsize=(10, 5), dpi=100)
        self.figure.patch.set_facecolor('#1E1E1E')
        self.ax = self.figure.add_subplot(111)
        self.ax.set_facecolor('#2A2A2A')
        self.ax.tick_params(colors='white')
        for spine in self.ax.spines.values():
            spine.set_color('#888888')
            
        self._create_widgets()
        
    def _create_widgets(self):
        main_frame = ttk.Frame(self, padding="15")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(main_frame, text="📊 Yapay Zeka Backtest (Geriye Dönük Test) Simülatörü", style="Header.TLabel").pack(pady=(0, 15))
        
        # Kontrol Paneli
        controls_frame = ttk.Frame(main_frame)
        controls_frame.pack(fill=tk.X, pady=(0, 15))
        
        # Row 1
        row1 = ttk.Frame(controls_frame)
        row1.pack(fill=tk.X, pady=5)
        
        ttk.Label(row1, text="Hisse Kodu:").pack(side=tk.LEFT, padx=(0, 5))
        self.var_ticker = tk.StringVar(value=BIST_STOCKS[0])
        ttk.Combobox(row1, textvariable=self.var_ticker, values=BIST_STOCKS, state="readonly", width=12).pack(side=tk.LEFT, padx=(0, 20))
        
        ttk.Label(row1, text="Yapay Zeka Modeli:").pack(side=tk.LEFT, padx=(0, 5))
        self.var_model = tk.StringVar(value=MODELS[0])
        ttk.Combobox(row1, textvariable=self.var_model, values=MODELS, state="readonly", width=18).pack(side=tk.LEFT, padx=(0, 20))
        
        ttk.Label(row1, text="Sermaye (TL):").pack(side=tk.LEFT, padx=(0, 5))
        self.var_capital = tk.StringVar(value="100000")
        ttk.Entry(row1, textvariable=self.var_capital, width=12).pack(side=tk.LEFT, padx=(0, 20))
        
        # Row 2
        row2 = ttk.Frame(controls_frame)
        row2.pack(fill=tk.X, pady=5)
        
        ttk.Label(row2, text="Başlangıç Tarihi:").pack(side=tk.LEFT, padx=(0, 5))
        self.var_start = tk.StringVar(value="2020-01-01")
        ttk.Entry(row2, textvariable=self.var_start, width=12).pack(side=tk.LEFT, padx=(0, 20))
        
        ttk.Label(row2, text="Bitiş Tarihi:").pack(side=tk.LEFT, padx=(0, 5))
        self.var_end = tk.StringVar(value="2024-12-31")
        ttk.Entry(row2, textvariable=self.var_end, width=12).pack(side=tk.LEFT, padx=(0, 20))
        
        ttk.Label(row2, text="Komisyon (Örn: 0.0004):").pack(side=tk.LEFT, padx=(0, 5))
        self.var_comm = tk.StringVar(value="0")
        ttk.Entry(row2, textvariable=self.var_comm, width=10).pack(side=tk.LEFT, padx=(0, 20))
        
        self.btn_run = ttk.Button(row2, text="Simülasyonu Başlat", command=self.start_backtest)
        self.btn_run.pack(side=tk.LEFT, padx=(20, 0))
        
        # Sonuclar
        self.result_frame = ttk.Frame(main_frame)
        self.result_frame.pack(fill=tk.X, pady=10)
        
        self.lbl_status = ttk.Label(self.result_frame, text="Durum: Bekliyor...", foreground="#AAAAAA")
        self.lbl_status.pack(anchor=tk.W)
        
        self.lbl_ai_res = ttk.Label(self.result_frame, text="Yapay Zeka Sonuçları: -", style="Result.TLabel")
        self.lbl_ai_res.pack(anchor=tk.W, pady=2)
        
        self.lbl_bh_res = ttk.Label(self.result_frame, text="Sadece Bekleme Sonuçları (Buy&Hold): -", font=("Segoe UI", 11, "italic"), foreground="#FF8A65")
        self.lbl_bh_res.pack(anchor=tk.W, pady=2)
        
        self.lbl_trade_res = ttk.Label(self.result_frame, text="İşlem Sayısı: - | Başarı Oranı: -")
        self.lbl_trade_res.pack(anchor=tk.W, pady=2)
        
        # Grafik
        self.canvas = FigureCanvasTkAgg(self.figure, master=main_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, pady=10)
        self.canvas.draw()
        
    def start_backtest(self):
        ticker = self.var_ticker.get()
        model_name = self.var_model.get()
        start = self.var_start.get()
        end = self.var_end.get()
        
        try:
            capital = float(self.var_capital.get())
            comm = float(self.var_comm.get())
        except:
            messagebox.showerror("Hata", "Sermaye ve komisyon rakam olmalıdır.")
            return

        self.btn_run.config(state=tk.DISABLED)
        self.lbl_status.config(text="Durum: Simülasyon hesaplanıyor... Lütfen bekleyin.", foreground="#FFCA28")
        
        def run_thread():
            res = run_backtest(
                ticker=ticker,
                initial_capital=capital,
                start_date=start,
                end_date=end,
                model_name=model_name,
                commission=comm
            )
            self.after(0, self.finish_backtest, res)
            
        threading.Thread(target=run_thread, daemon=True).start()
        
    def finish_backtest(self, result):
        self.btn_run.config(state=tk.NORMAL)
        
        if "error" in result:
            self.lbl_status.config(text=f"Durum: {result['error']}", foreground="#FF5252")
            messagebox.showerror("Hata", result["error"])
            return
            
        self.lbl_status.config(text="Durum: Simülasyon Başarıyla Tamamlandı!", foreground="#00E676")
        
        ai_cap = result['final_capital']
        ai_roi = result['roi_pct']
        bh_cap = result['bh_final_capital']
        bh_roi = result['bh_roi_pct']
        trades = result['trade_count']
        win_rate = result['win_rate']
        
        self.lbl_ai_res.config(text=f"{self.var_model.get()} Modeli: {ai_cap:,.2f} TL (Getiri: %{ai_roi:.2f})")
        self.lbl_bh_res.config(text=f"Sadece Bekleseydiniz (Buy&Hold): {bh_cap:,.2f} TL (Getiri: %{bh_roi:.2f})")
        self.lbl_trade_res.config(text=f"Toplam Al-Sat İşlemi: {trades} | Kârlı İşlem Oranı: %{win_rate:.1f}")
        
        # Grafigi Ciz
        self.ax.clear()
        
        self.ax.set_title(f"{result['ticker']} - Sermaye Büyümesi Simulasyonu", color="white")
        self.ax.plot(result['dates'], result['bh_curve'], label="Sadece Bekleme (Buy&Hold)", color="#FF8A65", linestyle="--", linewidth=1.5)
        self.ax.plot(result['dates'], result['equity_curve'], label=f"Yapay Zeka ({self.var_model.get()})", color="#00E676", linewidth=2.5)
        
        self.ax.set_ylabel("Sermaye (TL)", color="white")
        self.ax.legend(facecolor="#1E1E1E", labelcolor="white")
        self.ax.grid(True, linestyle=":", alpha=0.3)
        self.figure.autofmt_xdate()
        self.canvas.draw()

if __name__ == "__main__":
    app = BacktestGUI()
    app.mainloop()
