import tkinter as tk
from tkinter import ttk, messagebox
import threading
import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.live_engine import get_live_prediction

BIST_STOCKS = [
    "THYAO.IS", "ASELS.IS", "GARAN.IS", "EREGL.IS", 
    "TUPRS.IS", "SISE.IS", "AKBNK.IS", "KCHOL.IS", "BIMAS.IS",
    "SAHOL.IS", "ENKAI.IS", "TCELL.IS", "ISCTR.IS"
]

class LivePredictGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("BIST Canlı Yapay Zeka Tahmin Merkezi")
        self.geometry("600x650")
        self.configure(bg="#121212")
        self.style = ttk.Style(self)
        self.style.theme_use('clam')
        
        # Temel Stiller
        self.style.configure("TFrame", background="#121212")
        self.style.configure("TLabel", background="#121212", foreground="#E0E0E0", font=("Segoe UI", 11))
        self.style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"), foreground="#00E676")
        self.style.configure("Model.TLabel", font=("Segoe UI", 11, "bold"), foreground="#FFCA28")
        
        self.style.configure("Action.TButton", font=("Segoe UI", 12, "bold"), background="#00E676", foreground="#121212", padding=8)
        self.style.map("Action.TButton", background=[('active', '#00C853'), ('disabled', '#333333')])
        
        # Progressbar Stilleri (Olasilik gostergeleri)
        self.style.configure("Green.Horizontal.TProgressbar", background="#00E676", troughcolor="#333333")
        self.style.configure("Red.Horizontal.TProgressbar", background="#FF5252", troughcolor="#333333")
        
        self._create_widgets()
        
    def _create_widgets(self):
        main = ttk.Frame(self, padding="20")
        main.pack(fill=tk.BOTH, expand=True)
        
        # Header
        ttk.Label(main, text="🔮 Bir Sonraki Gün Sinyali (Canlı)", style="Header.TLabel").pack(pady=(0, 5))
        ttk.Label(main, text="Seçilen hissenin güncel verisini çeker, bir sonraki \nişlem gününün kapanış tahmini sunar.", justify=tk.CENTER, foreground="#888888").pack(pady=(0, 20))
        
        # Secim Alani
        sel_frame = ttk.Frame(main)
        sel_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(sel_frame, text="Hisse Senedi Seçin:").pack(side=tk.LEFT, padx=(0, 10))
        self.var_ticker = tk.StringVar(value=BIST_STOCKS[0])
        ttk.Combobox(sel_frame, textvariable=self.var_ticker, values=BIST_STOCKS, state="readonly", width=15, font=("Segoe UI", 12)).pack(side=tk.LEFT)
        
        self.btn_predict = ttk.Button(sel_frame, text="Yapay Zekaya Danış", style="Action.TButton", command=self.run_prediction)
        self.btn_predict.pack(side=tk.RIGHT)
        
        self.status_lbl = ttk.Label(main, text="Hazır. Bekleniyor...", foreground="#FFCA28")
        self.status_lbl.pack(pady=5)
        
        ttk.Separator(main, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=15)
        
        # Sonuclar Alani
        res_frame = ttk.Frame(main)
        res_frame.pack(fill=tk.BOTH, expand=True)
        
        self.lbl_date = ttk.Label(res_frame, text="Son Kapanış Verisi: -", font=("Segoe UI", 12, "italic"))
        self.lbl_date.pack(anchor=tk.W, pady=2)
        
        self.lbl_close = ttk.Label(res_frame, text="Kapanış Fiyatı: - TL", font=("Segoe UI", 12, "bold"), foreground="#29B6F6")
        self.lbl_close.pack(anchor=tk.W, pady=(0, 15))
        
        # Modeller listesi
        self.pbars = {}
        models_order = [
            ("Lojistik Regresyon", "lr_prob"),
            ("Random Forest", "rf_prob"),
            ("XGBoost", "xgb_prob"),
            ("Yapay Sinir Ağı (LSTM)", "lstm_prob")
        ]
        
        for disp_name, key in models_order:
            row = ttk.Frame(res_frame)
            row.pack(fill=tk.X, pady=5)
            lbl = ttk.Label(row, text=disp_name, width=22)
            lbl.pack(side=tk.LEFT)
            
            pb = ttk.Progressbar(row, orient=tk.HORIZONTAL, length=200, mode='determinate', style="Green.Horizontal.TProgressbar")
            pb.pack(side=tk.LEFT, padx=10)
            
            val_lbl = ttk.Label(row, text="%0", width=8)
            val_lbl.pack(side=tk.LEFT)
            
            self.pbars[key] = (pb, val_lbl)
            
        ttk.Separator(res_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=20)
        
        # ANA KARAR ALANI
        ttk.Label(res_frame, text="HİBRİT ANA KARAR", style="Model.TLabel").pack()
        
        self.lbl_decision = tk.Label(res_frame, text="BEKLENİYOR", font=("Segoe UI", 26, "bold"), bg="#121212", fg="#555555")
        self.lbl_decision.pack(pady=5)
        
        self.lbl_hybrid_prob = ttk.Label(res_frame, text="Olasılık: -", font=("Segoe UI", 12))
        self.lbl_hybrid_prob.pack()

    def run_prediction(self):
        ticker = self.var_ticker.get()
        self.btn_predict.config(state=tk.DISABLED)
        self.status_lbl.config(text=f"Durum: {ticker} verisi çekiliyor & analiz ediliyor...", foreground="#FFCA28")
        
        # Reset ekran
        self.lbl_date.config(text="Son Kapanış Verisi: -")
        self.lbl_close.config(text="Kapanış Fiyatı: - TL")
        self.lbl_decision.config(text="Hesaplanıyor...", fg="#FFCA28")
        self.lbl_hybrid_prob.config(text="Olasılık: -")
        
        for k in self.pbars:
            self.pbars[k][0].config(value=0)
            self.pbars[k][1].config(text="%0")
            
        def thread_task():
            res = get_live_prediction(ticker)
            self.after(0, self.update_gui, res)
            
        threading.Thread(target=thread_task, daemon=True).start()
        
    def update_gui(self, res):
        self.btn_predict.config(state=tk.NORMAL)
        
        if "error" in res:
            self.status_lbl.config(text="Durum: Hata oluştu!", foreground="#FF5252")
            messagebox.showerror("Hata", res["error"])
            return
            
        self.status_lbl.config(text="Durum: Tahmin başarıyla tamamlandı.", foreground="#00E676")
        
        self.lbl_date.config(text=f"Son İşlem Günü: {res['last_date']}")
        self.lbl_close.config(text=f"{res['ticker']} Kapanış: {res['last_close']:.2f} ₺")
        
        # Bireysel Modeller
        def set_bar(key, prob):
             # Eger 50'den kucukse DUSMEDEN (Red) emin demektir. Ama bar boyutu hep "Yukselis" ihtimalidir.
             style_name = "Green.Horizontal.TProgressbar" if prob >= 50 else "Red.Horizontal.TProgressbar"
             self.pbars[key][0].configure(style=style_name)
             self.pbars[key][0].config(value=prob)
             durum = "⬆" if prob >= 50 else "⬇"
             self.pbars[key][1].config(text=f"%{prob:.1f} {durum}")
             
        set_bar("lr_prob", res["lr_prob"])
        set_bar("rf_prob", res["rf_prob"])
        set_bar("xgb_prob", res["xgb_prob"])
        set_bar("lstm_prob", res["lstm_prob"])
        
        # Konsensus
        is_up = res["hybrid_prob"] >= 50
        
        if is_up:
             color = "#00E676"  # Yesil
             txt = f"📈 YÜKSELİR"
        else:
             color = "#FF5252"  # Kirmizi
             txt = f"📉 DÜŞER"
             
        self.lbl_decision.config(text=txt, fg=color)
        self.lbl_hybrid_prob.config(text=f"Güven Skoru: %{res['hybrid_prob']:.2f}")
        

if __name__ == "__main__":
    app = LivePredictGUI()
    app.mainloop()
