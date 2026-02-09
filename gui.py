# -*- coding: utf-8 -*-
# ============================================
# DOĞAL DİL İŞLEME - ARAYÜZ DOSYASI
# ============================================

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import threading

from islemler import (
    veri_oku,
    metinleri_temizle,
    cumlelere_ayir,
    metin_kategorisi_belirle,
    bow_hesapla,
    tfidf_hesapla,
    ngram_hesapla,
    word2vec_hesapla,
    glove_hesapla,
    fasttext_hesapla,
    bert_hesapla,
    gpt_hesapla
)

# Renkler
RENKLER = {
    "arka_plan": "#f5f7fa",
    "kart": "#ffffff",
    "baslik": "#1a1a2e",
    "metin": "#4a5568",
    "vurgu": "#667eea",
    "vurgu2": "#5a67d8",
    "border": "#e2e8f0",
    "text_bg": "#f8fafc"
}


class NLPApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Doğal Dil İşleme - Metin Temsili")
        self.root.geometry("1150x800")
        self.root.configure(bg=RENKLER["arka_plan"])
        
        self.ham_metinler = veri_oku('turkce_veri_seti.txt')
        self.temiz_metinler = metinleri_temizle(self.ham_metinler)
        
        self.yuklendi = {
            "bow": False, "tfidf": False, "ngram": False,
            "word2vec": False, "glove": False, "fasttext": False,
            "bert": False, "gpt": False
        }
        
        self.baslik_alani()
        self.ana_icerik()
        self.alt_bilgi()
    
    def baslik_alani(self):
        header = tk.Frame(self.root, bg=RENKLER["kart"], height=90)
        header.pack(fill="x", padx=25, pady=(20, 15))
        header.pack_propagate(False)
        
        tk.Frame(header, height=4, bg=RENKLER["vurgu"]).pack(fill="x", side="top")
        
        content = tk.Frame(header, bg=RENKLER["kart"])
        content.pack(fill="both", expand=True, padx=20, pady=10)
        
        sol = tk.Frame(content, bg=RENKLER["kart"])
        sol.pack(side="left")
        tk.Label(sol, text="Metin Temsili Yöntemleri", font=("Segoe UI", 24, "bold"),
                bg=RENKLER["kart"], fg=RENKLER["baslik"]).pack(anchor="w")
        tk.Label(sol, text="5 Farklı Yöntemle Metin Analizi", font=("Segoe UI", 12),
                bg=RENKLER["kart"], fg=RENKLER["metin"]).pack(anchor="w")
        
        sag = tk.Frame(content, bg=RENKLER["kart"])
        sag.pack(side="right")
        stat_box = tk.Frame(sag, bg=RENKLER["vurgu"], padx=20, pady=10)
        stat_box.pack()
        self.stat_sayi_label = tk.Label(
            stat_box,
            text=f"{len(self.temiz_metinler)}",
            font=("Segoe UI", 20, "bold"),
            bg=RENKLER["vurgu"],
            fg="white"
        )
        self.stat_sayi_label.pack()
        tk.Label(stat_box, text="Cümle", font=("Segoe UI", 9),
                bg=RENKLER["vurgu"], fg="white").pack()
    
    def girdi_alani(self, parent):
        """Kullanıcının kendi metnini girebileceği alan ve Analiz Et butonu (ayrı sekme)."""
        kart = tk.Frame(parent, bg=RENKLER["kart"])
        kart.pack(fill="both", expand=True, padx=15, pady=15)

        header = tk.Frame(kart, bg=RENKLER["kart"])
        header.pack(fill="x", padx=20, pady=(10, 5))

        tk.Label(
            header,
            text="Metin Girişi",
            font=("Segoe UI", 12, "bold"),
            bg=RENKLER["kart"],
            fg=RENKLER["baslik"]
        ).pack(anchor="w")

        tk.Label(
            header,
            text="Metni aşağıya yazın veya yapıştırın, ardından 'Analiz Et' butonuna basın.",
            font=("Segoe UI", 9),
            bg=RENKLER["kart"],
            fg=RENKLER["metin"]
        ).pack(anchor="w", pady=(2, 0))

        alt = tk.Frame(kart, bg=RENKLER["kart"])
        alt.pack(fill="both", expand=True, padx=20, pady=(5, 10))

        self.girdi_text = scrolledtext.ScrolledText(
            alt,
            height=6,
            font=("Consolas", 10),
            bg=RENKLER["text_bg"],
            fg=RENKLER["baslik"],
            relief="flat",
            padx=10,
            pady=8,
            highlightthickness=1,
            highlightbackground=RENKLER["border"]
        )
        self.girdi_text.pack(side="left", fill="both", expand=True)

        analiz_buton = tk.Button(
            alt,
            text="Analiz Et",
            font=("Segoe UI", 10, "bold"),
            bg=RENKLER["vurgu"],
            fg="white",
            activebackground=RENKLER["vurgu2"],
            activeforeground="white",
            relief="flat",
            padx=16,
            pady=8,
            command=self.yeni_metin_analiz
        )
        analiz_buton.pack(side="left", padx=(10, 0), anchor="n", pady=(0, 0))

        # Kategori sonucu alanı
        sonuc_frame = tk.Frame(kart, bg=RENKLER["kart"])
        sonuc_frame.pack(fill="x", padx=20, pady=(0, 5))

        self.kategori_sonuc_label = tk.Label(
            sonuc_frame,
            text="Kategori Tahmini: (henüz analiz edilmedi)",
            font=("Segoe UI", 10, "bold"),
            bg=RENKLER["kart"],
            fg=RENKLER["baslik"]
        )
        self.kategori_sonuc_label.pack(anchor="w")
    
    def ana_icerik(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("Custom.TNotebook", background=RENKLER["arka_plan"], borderwidth=0)
        style.configure("Custom.TNotebook.Tab", font=("Segoe UI", 11, "bold"),
                       padding=[20, 12], background=RENKLER["kart"], foreground=RENKLER["metin"])
        style.map("Custom.TNotebook.Tab",
                 background=[("selected", RENKLER["vurgu"])], foreground=[("selected", "white")])
        
        # Alt sekme stili
        style.configure("Sub.TNotebook", background=RENKLER["kart"], borderwidth=0)
        style.configure("Sub.TNotebook.Tab", font=("Segoe UI", 10, "bold"),
                       padding=[15, 8], background="#edf2f7", foreground=RENKLER["metin"])
        style.map("Sub.TNotebook.Tab",
                 background=[("selected", RENKLER["vurgu2"])], foreground=[("selected", "white")])
        
        self.notebook = ttk.Notebook(self.root, style="Custom.TNotebook")
        self.notebook.pack(fill="both", expand=True, padx=25, pady=10)
        
        # Girdi sekmesi
        self.girdi_frame = tk.Frame(self.notebook, bg=RENKLER["arka_plan"])
        self.notebook.add(self.girdi_frame, text="  Metin Girişi  ")
        self.girdi_alani(self.girdi_frame)
        
        # Ana Sekmeler
        self.bow_frame, self.bow_text = self.basit_sekme("BoW", "Bag of Words - Kelime sayıları")
        self.tfidf_frame, self.tfidf_text = self.basit_sekme("TF-IDF", "Kelime önem değerleri")
        self.ngram_frame, self.ngram_text = self.basit_sekme("N-Gram", "Ardışık kelime grupları")
        self.embed_frame = self.alt_sekmeli_frame("Word Embeddings", "Word2Vec, GloVe, FastText")
        self.trans_frame = self.alt_sekmeli_frame("Transformers", "BERT, GPT")
        
        self.notebook.add(self.bow_frame, text="  BoW  ")
        self.notebook.add(self.tfidf_frame, text="  TF-IDF  ")
        self.notebook.add(self.ngram_frame, text="  N-Gram  ")
        self.notebook.add(self.embed_frame, text="  Word Embeddings  ")
        self.notebook.add(self.trans_frame, text="  Transformers  ")
        
        # Word Embeddings alt sekmeleri
        self.embed_notebook = ttk.Notebook(self.embed_frame, style="Sub.TNotebook")
        self.embed_notebook.pack(fill="both", expand=True, padx=15, pady=10)
        
        self.w2v_frame, self.w2v_text = self.alt_sekme("Word2Vec", "Google - Kelimeleri vektörlere dönüştürür")
        self.glove_frame, self.glove_text = self.alt_sekme("GloVe", "Stanford - Kelime ortaklıklarını yakalar")
        self.fast_frame, self.fast_text = self.alt_sekme("FastText", "Facebook - Kelime alt-birimlerini kullanır")
        
        self.embed_notebook.add(self.w2v_frame, text="  Word2Vec  ")
        self.embed_notebook.add(self.glove_frame, text="  GloVe  ")
        self.embed_notebook.add(self.fast_frame, text="  FastText  ")
        
        self.embed_notebook.bind("<<NotebookTabChanged>>", self.embed_sekme_degisti)
        
        # Transformers alt sekmeleri
        self.trans_notebook = ttk.Notebook(self.trans_frame, style="Sub.TNotebook")
        self.trans_notebook.pack(fill="both", expand=True, padx=15, pady=10)
        
        self.bert_frame, self.bert_text = self.alt_sekme("BERT", "Google - Çift yönlü bağlam modeli")
        self.gpt_frame, self.gpt_text = self.alt_sekme("GPT", "OpenAI - Metin üretme modeli")
        
        self.trans_notebook.add(self.bert_frame, text="  BERT  ")
        self.trans_notebook.add(self.gpt_frame, text="  GPT  ")
        
        self.trans_notebook.bind("<<NotebookTabChanged>>", self.trans_sekme_degisti)
        
        self.notebook.bind("<<NotebookTabChanged>>", self.ana_sekme_degisti)
    
    def alt_bilgi(self):
        footer = tk.Frame(self.root, bg=RENKLER["arka_plan"])
        footer.pack(fill="x", padx=25, pady=(5, 15))
        tk.Label(footer, text="Doğal Dil İşleme Projesi", font=("Segoe UI", 9),
                bg=RENKLER["arka_plan"], fg="#a0aec0").pack()
    
    def basit_sekme(self, baslik, aciklama):
        frame = tk.Frame(self.notebook, bg=RENKLER["arka_plan"])
        
        kart = tk.Frame(frame, bg=RENKLER["kart"])
        kart.pack(fill="x", padx=15, pady=(15, 10))
        
        header = tk.Frame(kart, bg=RENKLER["kart"])
        header.pack(fill="x", padx=20, pady=15)
        
        mark = tk.Frame(header, bg=RENKLER["vurgu"], width=5, height=40)
        mark.pack(side="left", padx=(0, 15))
        mark.pack_propagate(False)
        
        text_frame = tk.Frame(header, bg=RENKLER["kart"])
        text_frame.pack(side="left")
        tk.Label(text_frame, text=baslik, font=("Segoe UI", 16, "bold"),
                bg=RENKLER["kart"], fg=RENKLER["baslik"]).pack(anchor="w")
        tk.Label(text_frame, text=aciklama, font=("Segoe UI", 10),
                bg=RENKLER["kart"], fg=RENKLER["metin"]).pack(anchor="w")
        
        container = tk.Frame(frame, bg=RENKLER["kart"])
        container.pack(fill="both", expand=True, padx=15, pady=(0, 15))
        
        text = scrolledtext.ScrolledText(container, font=("Consolas", 10),
                                         bg=RENKLER["text_bg"], fg=RENKLER["baslik"],
                                         relief="flat", padx=20, pady=15,
                                         highlightthickness=1, highlightbackground=RENKLER["border"])
        text.pack(fill="both", expand=True, padx=15, pady=15)
        text.insert(tk.END, "Yükleniyor...")
        
        return frame, text
    
    def alt_sekmeli_frame(self, baslik, aciklama):
        frame = tk.Frame(self.notebook, bg=RENKLER["arka_plan"])
        
        kart = tk.Frame(frame, bg=RENKLER["kart"])
        kart.pack(fill="x", padx=15, pady=(15, 5))
        
        header = tk.Frame(kart, bg=RENKLER["kart"])
        header.pack(fill="x", padx=20, pady=12)
        
        mark = tk.Frame(header, bg=RENKLER["vurgu"], width=5, height=35)
        mark.pack(side="left", padx=(0, 15))
        mark.pack_propagate(False)
        
        text_frame = tk.Frame(header, bg=RENKLER["kart"])
        text_frame.pack(side="left")
        tk.Label(text_frame, text=baslik, font=("Segoe UI", 14, "bold"),
                bg=RENKLER["kart"], fg=RENKLER["baslik"]).pack(anchor="w")
        tk.Label(text_frame, text=aciklama, font=("Segoe UI", 9),
                bg=RENKLER["kart"], fg=RENKLER["metin"]).pack(anchor="w")
        
        return frame
    
    def alt_sekme(self, baslik, aciklama):
        frame = tk.Frame(self.embed_notebook if "Word" in baslik or "GloVe" in baslik or "Fast" in baslik else self.trans_notebook, bg=RENKLER["kart"])
        
        # Başlık
        header = tk.Frame(frame, bg=RENKLER["kart"])
        header.pack(fill="x", padx=15, pady=10)
        
        tk.Label(header, text=baslik, font=("Segoe UI", 13, "bold"),
                bg=RENKLER["kart"], fg=RENKLER["baslik"]).pack(side="left")
        tk.Label(header, text=f"  -  {aciklama}", font=("Segoe UI", 10),
                bg=RENKLER["kart"], fg=RENKLER["metin"]).pack(side="left")
        
        # Text alanı
        text = scrolledtext.ScrolledText(frame, font=("Consolas", 10),
                                         bg=RENKLER["text_bg"], fg=RENKLER["baslik"],
                                         relief="flat", padx=20, pady=15,
                                         highlightthickness=1, highlightbackground=RENKLER["border"])
        text.pack(fill="both", expand=True, padx=15, pady=(0, 15))
        text.insert(tk.END, "Yükleniyor...")
        
        return frame, text
    
    def yeni_metin_analiz(self):
        """Kullanıcının girdiği metni analiz etmek için tüm yöntemleri yeniden çalıştır."""
        metin = self.girdi_text.get("1.0", tk.END).strip()
        if not metin:
            messagebox.showwarning("Uyarı", "Lütfen analiz etmek için bir metin girin.")
            return

        # Kategori tahmini yap
        kategori, skorlar = metin_kategorisi_belirle(metin)
        kategori_etiketleri = {
            "din": "Din",
            "spor": "Spor",
            "emlak": "Emlak / Konut",
            "belirsiz": "Belirsiz / Diğer"
        }
        gorunen = kategori_etiketleri.get(kategori, "Belirsiz / Diğer")
        if hasattr(self, "kategori_sonuc_label"):
            self.kategori_sonuc_label.config(text=f"Kategori Tahmini: {gorunen}")

        # Cümle bazlı ham metin listesi oluştur
        ham_cumleler = [c.strip() for c in cumlelere_ayir(metin) if c.strip()]
        if not ham_cumleler:
            messagebox.showwarning("Uyarı", "Geçerli cümle bulunamadı. Lütfen metni kontrol edin.")
            return

        self.ham_metinler = ham_cumleler
        self.temiz_metinler = metinleri_temizle(self.ham_metinler)

        # Üstteki cümle sayısı etiketini güncelle
        if hasattr(self, "stat_sayi_label"):
            self.stat_sayi_label.config(text=str(len(self.temiz_metinler)))

        # Tüm yöntemler için "yüklendi" bayraklarını sıfırla
        for k in self.yuklendi:
            self.yuklendi[k] = False

        # Aktif ana sekmeye göre ilgili analizleri yeniden başlat
        self.ana_sekme_degisti(None)
    
    def ana_sekme_degisti(self, event):
        idx = self.notebook.index(self.notebook.select())
        # 0: Metin Girişi sekmesi, analiz çalıştırmaz
        if idx == 1 and not self.yuklendi["bow"]:
            self.bow_yukle()
        elif idx == 2 and not self.yuklendi["tfidf"]:
            self.tfidf_yukle()
        elif idx == 3 and not self.yuklendi["ngram"]:
            self.ngram_yukle()
        elif idx == 4:
            self.embed_sekme_degisti(None)
        elif idx == 5:
            self.trans_sekme_degisti(None)
    
    def embed_sekme_degisti(self, event):
        idx = self.embed_notebook.index(self.embed_notebook.select())
        if idx == 0 and not self.yuklendi["word2vec"]: self.word2vec_yukle()
        elif idx == 1 and not self.yuklendi["glove"]: self.glove_yukle()
        elif idx == 2 and not self.yuklendi["fasttext"]: self.fasttext_yukle()
    
    def trans_sekme_degisti(self, event):
        idx = self.trans_notebook.index(self.trans_notebook.select())
        if idx == 0 and not self.yuklendi["bert"]: self.bert_yukle()
        elif idx == 1 and not self.yuklendi["gpt"]: self.gpt_yukle()
    
    # BOW
    def bow_yukle(self):
        self.yuklendi["bow"] = True
        self.bow_text.config(state="normal")
        self.bow_text.delete(1.0, tk.END)
        
        sonuc, kelimeler = bow_hesapla(self.temiz_metinler)
        
        self.bow_text.insert(tk.END, f"Toplam Benzersiz Kelime: {len(kelimeler)}\n")
        self.bow_text.insert(tk.END, "=" * 60 + "\n\n")
        
        for item in sonuc:
            self.bow_text.insert(tk.END, f"Cümle {item['metin_no']}:\n\"{item['metin']}\"\n\n")
            self.bow_text.insert(tk.END, "Kelime Sayıları:\n")
            for k, s in item['kelimeler'].items():
                self.bow_text.insert(tk.END, f"   {k}: {s} kez\n")
            self.bow_text.insert(tk.END, "\n" + "-" * 60 + "\n\n")
        
        self.bow_text.config(state="disabled")
    
    # TF-IDF
    def tfidf_yukle(self):
        self.yuklendi["tfidf"] = True
        self.tfidf_text.config(state="normal")
        self.tfidf_text.delete(1.0, tk.END)
        
        sonuc, kelimeler = tfidf_hesapla(self.temiz_metinler)
        
        self.tfidf_text.insert(tk.END, f"Toplam Benzersiz Kelime: {len(kelimeler)}\n")
        self.tfidf_text.insert(tk.END, "=" * 60 + "\n\n")
        
        for item in sonuc:
            self.tfidf_text.insert(tk.END, f"Cümle {item['metin_no']}:\n\"{item['metin']}\"\n\n")
            self.tfidf_text.insert(tk.END, "TF-IDF Değerleri:\n")
            for k, d in item['tfidf_degerleri'].items():
                self.tfidf_text.insert(tk.END, f"   {k}: {d}\n")
            self.tfidf_text.insert(tk.END, "\n" + "-" * 60 + "\n\n")
        
        self.tfidf_text.config(state="disabled")
    
    # N-Gram
    def ngram_yukle(self):
        self.yuklendi["ngram"] = True
        self.ngram_text.config(state="normal")
        self.ngram_text.delete(1.0, tk.END)
        
        sonuc, bigramlar, trigramlar = ngram_hesapla(self.temiz_metinler)
        
        self.ngram_text.insert(tk.END, f"Toplam Bigram: {len(bigramlar)} | Trigram: {len(trigramlar)}\n")
        self.ngram_text.insert(tk.END, "=" * 60 + "\n\n")
        
        for item in sonuc:
            self.ngram_text.insert(tk.END, f"Cümle {item['metin_no']}:\n\"{item['metin']}\"\n\n")
            self.ngram_text.insert(tk.END, "Bigramlar:\n")
            for b in item['bigramlar']:
                self.ngram_text.insert(tk.END, f"   {b}\n")
            self.ngram_text.insert(tk.END, "\nTrigramlar:\n")
            for t in item['trigramlar']:
                self.ngram_text.insert(tk.END, f"   {t}\n")
            self.ngram_text.insert(tk.END, "\n" + "-" * 60 + "\n\n")
        
        self.ngram_text.config(state="disabled")
    
    # Word2Vec
    def word2vec_yukle(self):
        self.yuklendi["word2vec"] = True
        self.w2v_text.config(state="normal")
        self.w2v_text.delete(1.0, tk.END)
        self.w2v_text.insert(tk.END, "Word2Vec modeli hesaplanıyor...\n")
        self.root.update()
        
        def yukle():
            try:
                sonuc = word2vec_hesapla(self.temiz_metinler)
                self.root.after(0, lambda: self.model_goster(self.w2v_text, sonuc, "Word2Vec"))
            except Exception as e:
                self.root.after(0, lambda: self.hata_goster(self.w2v_text, str(e)))
        
        threading.Thread(target=yukle, daemon=True).start()
    
    # GloVe
    def glove_yukle(self):
        self.yuklendi["glove"] = True
        self.glove_text.config(state="normal")
        self.glove_text.delete(1.0, tk.END)
        self.glove_text.insert(tk.END, "GloVe modeli hesaplanıyor...\n")
        self.root.update()
        
        def yukle():
            try:
                sonuc = glove_hesapla(self.temiz_metinler)
                self.root.after(0, lambda: self.model_goster(self.glove_text, sonuc, "GloVe"))
            except Exception as e:
                self.root.after(0, lambda: self.hata_goster(self.glove_text, str(e)))
        
        threading.Thread(target=yukle, daemon=True).start()
    
    # FastText
    def fasttext_yukle(self):
        self.yuklendi["fasttext"] = True
        self.fast_text.config(state="normal")
        self.fast_text.delete(1.0, tk.END)
        self.fast_text.insert(tk.END, "FastText modeli hesaplanıyor...\n")
        self.root.update()
        
        def yukle():
            try:
                sonuc = fasttext_hesapla(self.temiz_metinler)
                self.root.after(0, lambda: self.model_goster(self.fast_text, sonuc, "FastText"))
            except Exception as e:
                self.root.after(0, lambda: self.hata_goster(self.fast_text, str(e)))
        
        threading.Thread(target=yukle, daemon=True).start()
    
    # BERT
    def bert_yukle(self):
        self.yuklendi["bert"] = True
        self.bert_text.config(state="normal")
        self.bert_text.delete(1.0, tk.END)
        self.bert_text.insert(tk.END, "BERT modeli hesaplanıyor...\n")
        self.root.update()
        
        def yukle():
            try:
                sonuc = bert_hesapla(self.temiz_metinler)
                self.root.after(0, lambda: self.bert_goster(sonuc))
            except Exception as e:
                self.root.after(0, lambda: self.hata_goster(self.bert_text, str(e)))
        
        threading.Thread(target=yukle, daemon=True).start()
    
    # GPT
    def gpt_yukle(self):
        self.yuklendi["gpt"] = True
        self.gpt_text.config(state="normal")
        self.gpt_text.delete(1.0, tk.END)
        self.gpt_text.insert(tk.END, "GPT modeli hesaplanıyor...\n")
        self.root.update()
        
        def yukle():
            try:
                sonuc = gpt_hesapla(self.temiz_metinler)
                self.root.after(0, lambda: self.gpt_goster(sonuc))
            except Exception as e:
                self.root.after(0, lambda: self.hata_goster(self.gpt_text, str(e)))
        
        threading.Thread(target=yukle, daemon=True).start()
    
    def model_goster(self, text_widget, sonuc, model_adi):
        text_widget.config(state="normal")
        text_widget.delete(1.0, tk.END)
        
        text_widget.insert(tk.END, f"{model_adi} Sonuçları\n")
        text_widget.insert(tk.END, "=" * 60 + "\n\n")
        
        for item in sonuc:
            text_widget.insert(tk.END, f"Cümle {item['metin_no']}:\n\"{item['metin']}\"\n\n")
            text_widget.insert(tk.END, "Kelime Vektörleri (ilk 5 değer):\n")
            for k, v in item['vektorler'].items():
                text_widget.insert(tk.END, f"   {k}: {v}\n")
            text_widget.insert(tk.END, "\n" + "-" * 60 + "\n\n")
        
        text_widget.config(state="disabled")
    
    def bert_goster(self, sonuc):
        self.bert_text.config(state="normal")
        self.bert_text.delete(1.0, tk.END)
        
        self.bert_text.insert(tk.END, "BERT - Bidirectional Encoder Representations from Transformers\n")
        self.bert_text.insert(tk.END, "Google tarafından geliştirilen, çift yönlü bağlam modeli\n")
        self.bert_text.insert(tk.END, "=" * 60 + "\n\n")
        
        for item in sonuc:
            self.bert_text.insert(tk.END, f"Cümle {item['metin_no']}:\n\"{item['metin']}\"\n\n")
            self.bert_text.insert(tk.END, f"Vektör Boyutu: {item['vektor_boyutu']}\n")
            self.bert_text.insert(tk.END, f"Vektör (ilk 10 değer): {item['vektor_ornegi']}\n")
            self.bert_text.insert(tk.END, "Özellikler:\n")
            for k, v in item['ozellikler'].items():
                self.bert_text.insert(tk.END, f"   {k}: {v}\n")
            self.bert_text.insert(tk.END, "\n" + "-" * 60 + "\n\n")
        
        self.bert_text.config(state="disabled")
    
    def gpt_goster(self, sonuc):
        self.gpt_text.config(state="normal")
        self.gpt_text.delete(1.0, tk.END)
        
        self.gpt_text.insert(tk.END, "GPT - Generative Pre-trained Transformer\n")
        self.gpt_text.insert(tk.END, "OpenAI tarafından geliştirilen, metin üretme modeli\n")
        self.gpt_text.insert(tk.END, "=" * 60 + "\n\n")
        
        for item in sonuc:
            self.gpt_text.insert(tk.END, f"Cümle {item['metin_no']}:\n\"{item['metin']}\"\n\n")
            self.gpt_text.insert(tk.END, f"Vektör Boyutu: {item['vektor_boyutu']}\n")
            self.gpt_text.insert(tk.END, f"Metin Vektörü (ilk 10 değer): {item['vektor_ornegi']}\n")
            self.gpt_text.insert(tk.END, "\n" + "-" * 60 + "\n\n")
        
        self.gpt_text.config(state="disabled")
    
    def hata_goster(self, text_widget, hata):
        text_widget.config(state="normal")
        text_widget.delete(1.0, tk.END)
        text_widget.insert(tk.END, f"Hata: {hata}\n")
        text_widget.config(state="disabled")


if __name__ == "__main__":
    root = tk.Tk()
    app = NLPApp(root)
    root.mainloop()
