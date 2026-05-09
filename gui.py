import tkinter as tk
from tkinter import ttk, scrolledtext
import subprocess
import threading
import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

BIST_STOCKS = [
    "THYAO.IS", "ASELS.IS", "GARAN.IS", "EREGL.IS", 
    "TUPRS.IS", "SISE.IS", "AKBNK.IS", "KCHOL.IS", "BIMAS.IS",
    "SAHOL.IS", "ENKAI.IS", "TCELL.IS", "ISCTR.IS"
]

class MLTraderGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("BIST Yapay Zeka Model Yöneticisi")
        self.geometry("900x700")
        self.configure(bg="#1E1E1E")
        self.style = ttk.Style(self)
        self.style.theme_use('clam')
        
        # Siyah / Koyu tema ayarlari
        self.style.configure("TFrame", background="#1E1E1E")
        self.style.configure("TLabel", background="#1E1E1E", foreground="#E0E0E0", font=("Segoe UI", 12))
        self.style.configure("Header.TLabel", font=("Segoe UI", 20, "bold"), foreground="#4CAF50")
        self.style.configure("TButton", font=("Segoe UI", 12, "bold"), background="#4CAF50", foreground="white", padding=8)
        self.style.map("TButton", background=[('active', '#45a049'), ('disabled', '#333333')])
        
        self.process = None # Arkaplan islemini tutar
        self._create_widgets()
        
    def _create_widgets(self):
        main_frame = ttk.Frame(self, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Header (Baslik)
        header_label = ttk.Label(main_frame, text="🚀 Derin Öğrenme Borsa Tahmin Botu", style="Header.TLabel")
        header_label.pack(pady=(0, 20))
        
        # Seçim ve Buton Paneli (Top Bar)
        select_frame = ttk.Frame(main_frame)
        select_frame.pack(fill=tk.X, pady=(0, 20))
        
        ttk.Label(select_frame, text="Analiz Edilecek Hisse Seçin:").pack(side=tk.LEFT, padx=(0, 15))
        
        self.ticker_var = tk.StringVar(value=BIST_STOCKS[0])
        self.combo = ttk.Combobox(
            select_frame, 
            textvariable=self.ticker_var, 
            values=BIST_STOCKS, 
            font=("Segoe UI", 13), 
            width=15, 
            state="readonly"
        )
        self.combo.pack(side=tk.LEFT, padx=(0, 20))
        
        self.start_btn = ttk.Button(select_frame, text="▶ Model Eğitimini Başlat", command=self.start_pipeline)
        self.start_btn.pack(side=tk.LEFT)
        
        # Terminal Konsolu (Goruntu)
        ttk.Label(main_frame, text="Sistem Kayıtları ve Çıktılar (Terminal):", font=("Segoe UI", 11, "italic")).pack(anchor=tk.W, pady=(0, 5))
        
        self.terminal = scrolledtext.ScrolledText(
            main_frame, 
            bg="#0C0C0C", 
            fg="#00FF41",  # Matrix yesili renk
            font=("Consolas", 11), 
            wrap=tk.WORD,
            padx=10, pady=10
        )
        self.terminal.pack(fill=tk.BOTH, expand=True)
        self.terminal.insert(tk.END, ">>> SISTEM HAZIR.\n>>> Yapay Zeka altyapisi yuklendi.\n>>> Lutfen hisse secip baslatin...\n\n")
        self.terminal.config(state=tk.DISABLED)
        
    def append_text(self, text):
        """Terminale yazi ekler otomatik kaydirir."""
        self.terminal.config(state=tk.NORMAL)
        self.terminal.insert(tk.END, text)
        self.terminal.see(tk.END)
        self.terminal.config(state=tk.DISABLED)
        
    def stream_output(self, process):
        """Arkaplan represents the python CLI script stdout logging."""
        while True:
            output = process.stdout.readline()
            if output == '' and process.poll() is not None:
                break
            if output:
                # Arayuzu tetikleyip cizdirebilmek icin self.after sarttir.
                self.after(0, self.append_text, output)
                
        self.after(0, self.training_finished)
        
    def start_pipeline(self):
        ticker = self.ticker_var.get().strip()
        if not ticker: return
        
        # Modeller yeniden egitilecegi icin gecici kilit koy
        self.start_btn.config(state=tk.DISABLED)
        self.combo.config(state=tk.DISABLED)
        
        # Terminali Temizle
        self.terminal.config(state=tk.NORMAL)
        self.terminal.delete('1.0', tk.END)
        self.terminal.config(state=tk.DISABLED)
        
        self.append_text(f"==============================================================\n")
        self.append_text(f"[*] {ticker} İÇİN YAPAY ZEKA MODELLERİ VE PIPELINE TETİKLENDİ  \n")
        self.append_text(f"[*] Lütfen süreç bitene kadar uygulamayı kapatmayın...\n")
        self.append_text(f"==============================================================\n\n")
        
        # Calistirilacak dosya
        script_path = os.path.join(PROJECT_ROOT, "run_pipeline.py")
        
        def run_script():
            # Komut satirini cagirma: "python run_pipeline.py EREGL.IS"
            self.process = subprocess.Popen(
                [sys.executable, script_path, ticker],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,            # Satir satir tamponla
                universal_newlines=True,
                errors='replace'      # Turkce veya sistem karakterlerini sorunsuz cevirir
            )
            self.stream_output(self.process)
            
        # Islem uzun surecegi icin baska bir Thread (is parcaciginda) acmaliyiz. Aksi taktirde GUI "Yanit Vermiyor" diyip donar!
        threading.Thread(target=run_script, daemon=True).start()
        
    def training_finished(self):
        self.start_btn.config(state=tk.NORMAL)
        self.combo.config(state="readonly")
        
        #self.append_text("\n\n")
        #self.append_text("==============================================================\n")
        #self.append_text("[✓] EĞİTİM BİTTİ! SONUÇ DEĞERLENDİRMESİ OLUŞTURULDU.\n")
        #self.append_text("-> Grafikler: 'outputs/' klasörüne kaydedildi.\n")
        #self.append_text("-> Modeller (.pkl/keras): 'outputs/saved_models/' klasörüne kaydedildi.\n")
        #self.append_text("==============================================================\n")

if __name__ == "__main__":
    app = MLTraderGUI()
    app.mainloop()
