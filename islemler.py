# -*- coding: utf-8 -*-
# ============================================
# DOĞAL DİL İŞLEME - İŞLEMLER DOSYASI
# Bu dosyada veri temizleme ve veri temsili
# yöntemlerinin kodları bulunmaktadır.
# ============================================

import string
import re
from collections import Counter

import numpy as np
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from gensim.models import Word2Vec, FastText

# ============================================
# 1. VERİ OKUMA
# ============================================

def veri_oku(dosya_yolu):
    """
    Veri setini dosyadan okur ve SATIR yerine CÜMLE bazlı döndürür.
    Dosyadaki tüm içeriği okur, satır sonlarını birleştirir ve cümlelere böler.
    """
    with open(dosya_yolu, 'r', encoding='utf-8') as f:
        icerik = f.read()
    
    # Satır sonlarını kaldır, tek bir metin haline getir
    icerik = icerik.replace('\r\n', ' ').replace('\n', ' ')
    # Fazla boşlukları sadeleştir
    icerik = " ".join(icerik.split())
    
    # Cümlelere ayır ve boşları temizle
    cumleler = cumlelere_ayir(icerik)
    return [c.strip() for c in cumleler if c.strip()]


def cumlelere_ayir(metin):
    """
    Metni cümlelere böler.
    Nokta, soru işareti ve ünlemden sonra gelen boşluklara göre ayırır.
    (Satır bazlı değil, cümle bazlı işleme için kullanılır.)
    """
    # Cümle sonu olabilecek işaretlerden sonra gelen boşluklara göre böl
    cumleler = re.split(r'(?<=[.!?])\s+', metin)
    return cumleler


# ============================================
# 2. VERİ TEMİZLEME ADIMLARI
# ============================================

# ADIM 1: Boşlukların Temizlenmesi
def bosluk_temizle(metin):
    """Fazla boşlukları tek boşluğa çevirir"""
    return " ".join(metin.split())


# ADIM 2: Büyük-Küçük Harf Dönüşümü
def kucuk_harfe_cevir(metin):
    """Tüm harfleri küçük harfe çevirir"""
    return metin.lower()


# ADIM 3: Noktalama İşaretlerini Kaldırma
def noktalama_kaldir(metin):
    """Noktalama işaretlerini kaldırır"""
    for karakter in string.punctuation:
        metin = metin.replace(karakter, " ")
    return " ".join(metin.split())


# ADIM 4: Özel Karakterleri Kaldırma
def ozel_karakter_kaldir(metin):
    """Özel karakterleri kaldırır, sadece harf ve rakam bırakır"""
    temiz = re.sub(r'[^a-zA-ZçÇğĞıİöÖşŞüÜ0-9\s]', '', metin)
    return " ".join(temiz.split())


# ADIM 5: Yazım Hatalarını Düzeltme
yazim_sozlugu = {
    # Şehir isimleri
    "tüekiye": "türkiye",
    "istanblu": "istanbul",
    "anakra": "ankara",
    "izmir": "izmir",
    "bursa": "bursa",
    "adana": "adana",
    "antalya": "antalya",
    
    # Sık karıştırılan kelimeler
    "progaramlama": "programlama",
    "proogram": "program",
    "bilgisayar": "bilgisayar",
    "bilgisayarı": "bilgisayarı",
    "universite": "üniversite",
    "ünversite": "üniversite",
    "ogrenci": "öğrenci",
    "ögrenci": "öğrenci",
    "ogretmen": "öğretmen",
    "öğretmn": "öğretmen",
    
    # Genel yazım hataları
    "güzle": "güzel",
    "güezel": "güzel",
    "insna": "insan",
    "yaşm": "yaşam",
    "hayat": "hayat",
    "dunya": "dünya",
    "düya": "dünya",
    "kardeş": "kardeş",
    "kardes": "kardeş",
    "aile": "aile",
    "arkadaş": "arkadaş",
    "arkadas": "arkadaş",
    "çocuk": "çocuk",
    "cocuk": "çocuk",
    "kitap": "kitap",
    "kitab": "kitap",
    "okul": "okul",
    "okl": "okul",
    "sınıf": "sınıf",
    "sinif": "sınıf",
    "ödev": "ödev",
    "odev": "ödev",
    "ders": "ders",
    "drs": "ders",
    "zaman": "zaman",
    "zamn": "zaman",
    "saat": "saat",
    "sat": "saat",
    "gün": "gün",
    "gun": "gün",
    "hafta": "hafta",
    "hfta": "hafta",
    "ay": "ay",
    "yıl": "yıl",
    "yil": "yıl"
}

def yazim_duzelt(metin):
    """Basit yazım hatalarını düzeltir"""
    kelimeler = metin.split()
    duzeltilmis = []
    for kelime in kelimeler:
        duzeltilmis.append(yazim_sozlugu.get(kelime, kelime))
    return " ".join(duzeltilmis)


# ADIM 6: HTML ve URL Temizleme
def html_url_temizle(metin):
    """HTML etiketlerini ve URL'leri kaldırır"""
    # HTML etiketlerini kaldır
    soup = BeautifulSoup(metin, "html.parser")
    metin = soup.get_text()
    # URL'leri kaldır
    metin = re.sub(r'https?://\S+', '', metin)
    metin = re.sub(r'www\.\S+', '', metin)
    # E-posta kaldır
    metin = re.sub(r'\S+@\S+', '', metin)
    return " ".join(metin.split())


# TÜM TEMİZLEME ADIMLARINI UYGULA
def tum_temizleme(metin):
    """Tüm temizleme adımlarını sırayla uygular"""
    metin = bosluk_temizle(metin)
    metin = kucuk_harfe_cevir(metin)
    metin = noktalama_kaldir(metin)
    metin = ozel_karakter_kaldir(metin)
    metin = yazim_duzelt(metin)
    metin = html_url_temizle(metin)
    return metin


def metinleri_temizle(metinler):
    """Tüm metinlere temizleme işlemlerini uygular"""
    return [tum_temizleme(metin) for metin in metinler]


# ============================================
# 3. BASİT METİN SINIFLANDIRMA (3 KATEGORİ)
# Kategoriler: din, spor, emlak / konut
# ============================================

kategori_anahtar_kelimeler = {
    "din": [
        # Temel kavramlar
        "din", "dini", "dindar", "dincilik", "ibadet", "ibadethane", "inanç", "iman", "mümin", "inanan",
        "namaz", "oruç", "hac", "zekat", "zekât", "fitre", "kurban", "sadaka",
        
        # İbadethaneler
        "cami", "mescit", "kilise", "sinagog", "havra", "manastır", "dergah", "tekke", "zaviye",
        "cemevi", "tabiat", "mabet",
        
        # Kutsal kitap ve metinler
        "kuran", "kur'an", "ayet", "sure", "tefsir", "meal", "hadis", "sünnet", "siyer",
        "incil", "tevrat", "zebur", "kitap", "mushaf", "fıkıh", "kelam",
        
        # Dini görevliler
        "peygamber", "sahabe", "imam", "müezzin", "vaiz", "müftü", "şeyh", "hoca efendi",
        "papaz", "haham", "rahip", "keşiş", "kardinal", "piskopos",
        
        # Eğitim ve ilim
        "ilahiyat", "medrese", "hafız", "alim", "talebe", "ders", "ilim", "tasavvuf",
        
        # Ritüeller ve özel günler
        "dua", "tesbih", "hutbe", "vaaz", "sohbet", "cemaat", "ezan", "tekbir", "secde",
        "mevlit", "kandil", "ramazan", "bayram", "cuma", "regaip", "miraç", "berat", "kadir",
        "muharrem", "aşure", "hicret", "arefe", "kurban bayramı", "ramazan bayramı",
        
        # Ahlak ve hukuk
        "helal", "haram", "sevap", "günah", "mekruh", "müstehap", "farz", "vacip", "sünnet",
        "tövbe", "istiğfar", "şükür", "sabır", "takva", "ihlas", "rıza",
        
        # Ahiret inancı
        "ahiret", "cennet", "cehennem", "kıyamet", "mahşer", "mizan", "sırat", "şefaat",
        "kabir", "azap", "mükafat", "hesap", "haşir",
        
        # Diğer kavramlar
        "fetva", "hüküm", "mezhep", "şeriat", "tarikat", "vahiy", "ilham", "keramet",
        "mucize", "melek", "cin", "şeytan", "iblis", "ruh", "nefs", "kalp",
        "zikir", "evrad", "niyet", "ihram", "umre", "tavaf", "sa'y"
    ],
    "spor": [
        # Temel kavramlar
        "spor", "sporcu", "spor kulübü", "maç", "karşılaşma", "müsabaka", "mücadele", "derbi", "final",
        "yarı final", "çeyrek final", "playoff", "eleme", "grup maçı",
        
        # Takım sporları
        "futbol", "basketbol", "voleybol", "hentbol", "hokey", "ragbi", "beyzbol", "kriket",
        "amerikan futbolu", "su topu", "plaj voleybolu",
        
        # Bireysel sporlar
        "tenis", "badminton", "masa tenisi", "squash",
        "koşu", "maraton", "sprint", "atletizm", "yüzme", "dalış", "triatlon",
        "bisiklet", "binicilik", "okçuluk", "atıcılık", "eskrim", "judo", "karate",
        "boks", "kick boks", "muay thai", "güreş", "serbest güreş", "grekoromen",
        "taekwondo", "kung fu", "aikido", "jiujitsu",
        
        # Kış sporları
        "kayak", "snowboard", "buz pateni", "curling", "kızak",
        
        # Motor sporları
        "formula 1", "f1", "ralli", "motosiklet", "motorsiklet yarışı",
        
        # Takım yapısı
        "takım", "kadro", "kafile", "kulüp", "dernek", "federasyon",
        "oyuncu", "futbolcu", "basketbolcu", "voleybolcu", "tenisçi", "atlet",
        "yedek", "ilk 11", "ilk 5", "startbeşi", "kaptan", "yıldız", "golcü",
        
        # Organizasyon
        "lig", "süper lig", "1.lig", "2.lig", "alt lig", "üst lig", "amatör lig",
        "turnuva", "şampiyona", "kupa", "kupası", "şampiyonlar ligi", "uefa", "fifa",
        "sezon", "devre", "periyot", "raund", "set", "tur", "etap",
        
        # Performans
        "gol", "asist", "kurtarış", "sayı", "basket", "smaç", "servis", "pas",
        "şut", "korner", "penaltı", "faul", "kart", "sarı kart", "kırmızı kart",
        "skor", "sonuç", "beraberlik", "mağlubiyet", "galibiyet", "puan", "averaj",
        "net", "ace", "break", "deuce", "game", "match point",
        
        # Görevliler
        "hakem", "yan hakem", "4. hakem", "var", "gözlemci", "delegasyon",
        "antrenör", "teknik direktör", "hoca", "yardımcı antrenör", "kondisyoner",
        "fizyoterapist", "doktor", "masör",
        
        # Tesisler
        "stadyum", "stat", "arena", "salon", "saha", "kort", "pist", "ring",
        "tribün", "kale", "pota", "file", "zemin", "çim", "sentetik",
        
        # Taraftar ve kültür
        "taraftar", "tribün", "kombine", "bilet", "forma", "armud", "şal", "afiş",
        "tezahürat", "slogan", "alkış", "ıslık", "koreografi",
        
        # Mevkiler
        "forvet", "santrafor", "kanat", "on numara", "defans", "stoper", "bek",
        "orta saha", "kaleci", "file bekçisi", "pivot", "guard", "pasör", "libero",
        
        # Organizasyonlar
        "olimpiyat", "olimpik oyunlar", "dünya kupası", "euro", "avrupa şampiyonası",
        "dünya şampiyonası", "kıta kupası", "milli takım", "a takım",
        
        # Antrenman ve hazırlık
        "antrenman", "idman", "çalışma", "trening", "hazırlık maçı", "kamp",
        "kondisyon", "ısınma", "egzersiz", "taktik", "strateji", "analiz", "video",
        
        # Malzemeler
        "top", "raket", "file", "krampon", "ayakkabı", "eldiven", "kask", "koruma",
        "ağırlık", "halter", "dambıl", "bandaj", "teçhizat"
    ],
    "emlak": [
        # Temel kavramlar
        "emlak", "emlakçı", "emlak ofisi", "gayrimenkul", "mülk", "taşınmaz", "mal varlığı",
        
        # Konut tipleri
        "konut", "mesken", "ikametgah", "ev", "daire", "apartman", "kat", "bina", "yapı",
        "site", "site içi", "kompleks", "rezidans", "lüks konut", "lojman", 
        "villa", "yazlık", "köşk", "müstakil", "müstakil ev", "bahçeli", "bahçe katı",
        "dubleks", "triplex", "çatı dubleks", "bahçe dubleks", "stüdyo", "1+0", "1+1", 
        "2+1", "3+1", "4+1", "5+1", "penthouse", "çatı katı",
        
        # Arazi ve tarım
        "arsa", "imar", "parsel", "tarla", "bağ", "bahçe", "arazi", "boş arsa",
        "arsa tapusu", "tarla tapusu", "zemin", "toprak",
        
        # Ticari gayrimenkul
        "ofis", "büro", "işyeri", "iş merkezi", "iş hanı", "dükkan", "mağaza",
        "depo", "mağaza", "showroom", "plaza", "gökdelen", "alışveriş merkezi", "avm",
        "ticari", "ticari alan", "dükkân", "işletme",
        
        # İşlemler
        "kira", "kiralık", "kiralama", "kiracı", "kiraya veren", "kira sözleşmesi",
        "kira kontratı", "kira bedeli", "kira artışı", "depozito",
        "satılık", "satış", "satım", "satıcı", "alıcı", "alım", "devir", "devren",
        "trampa", "takas", "ön satış", "vadeli", "peşin", "taksitli",
        
        # Değerleme ve fiyat
        "fiyat", "bedel", "kıymet", "değer", "piyasa değeri", "ekspertiz", "takdir",
        "metrekare", "m2", "brüt", "brüt alan", "net", "net alan", "kullanım alanı",
        "fiyat artışı", "değer kazanma", "yatırım",
        
        # Finansman
        "kredi", "konut kredisi", "ipotek", "ipotek kredisi", "teminat", "rehin",
        "faiz", "faiz oranı", "vade", "taksit", "ödeme planı", "peşinat",
        "banka", "mortgage", "finansman",
        
        # Yasal ve bürokratik
        "tapu", "tapu senedi", "tapu müdürlüğü", "tapu dairesi", "tapu devri",
        "imar", "imar durumu", "imar planı", "yapı izni", "yapı ruhsatı", "iskan",
        "iskan izni", "kat irtifakı", "kat mülkiyeti", "hisse", "pay", "şayi",
        "noter", "noter masrafı", "sözleşme", "kontrat", "protokol",
        "vergi", "emlak vergisi", "mtv", "harç", "masraf",
        
        # Proje ve inşaat
        "proje", "projeli", "inşaat", "yapım", "yeni", "sıfır", "ikinci el",
        "lansman", "ön talep", "ön kayıt", "teslim", "anahtar teslim",
        "inşaat halinde", "yapı aşaması", "temel", "kaba inşaat",
        "müteahhit", "yüklenici", "inşaat firması", "şirket",
        
        # Site özellikleri
        "site", "kapalı site", "korunaklı", "güvenlik", "güvenlikli", "kapıcı",
        "aidat", "site aidatı", "ortak alan", "ortak gider", "bakım", "onarım",
        "yönetim", "site yönetimi", "yönetici",
        
        # Özellikler ve donanım
        "oda", "salon", "mutfak", "banyo", "balkon", "teras", "veranda",
        "asansör", "asansörlü", "otopark", "kapalı otopark", "açık otopark",
        "havuz", "yüzme havuzı", "kapalı havuz", "spor salonu", "fitness",
        "sauna", "hamam", "buhar odası", "çocuk parkı", "oyun alanı",
        "güvenlik kamerası", "interkom", "hidrofor", "jeneratör",
        "doğalgaz", "kombi", "kalorifer", "merkezi sistem", "klima",
        "beyaz eşya", "mobilya", "mobilyalı", "eşyalı", "boş",
        
        # Konum
        "konum", "lokasyon", "bölge", "semt", "mahalle", "sokak", "cadde", "bulvar",
        "merkezi", "merkez", "şehir merkezi", "ana cadde", "yan yol",
        "deniz manzaralı", "manzara", "şehir manzaralı", "yeşil alana yakın",
        "ulaşım", "toplu taşıma", "metro", "metrobüs", "tramvay",
        
        # Durum
        "sıfır", "yeni", "ikinci el", "kullanılmış", "eski", "tadilatlı", "yenilenmiş",
        "bakımlı", "temiz", "kullanıma hazır", "boş", "dolu", "kiracılı",
        
        # Diğer
        "cephe", "ön cephe", "arka cephe", "yüz", "kat sayısı", "bulunduğu kat",
        "giriş katı", "zemin kat", "bodrum", "çatı", "ara kat",
        "metrekare", "m²", "dönüm", "hektar"
    ],
}


def metin_kategorisi_belirle(metin):
    """
    Verilen HAM metni 3 kategoriden birine atar: 'din', 'spor', 'emlak'.
    Basit anahtar kelime eşleşmesine dayalı, açıklanabilir bir yöntemdir.
    
    Döndürdükleri:
        kategori: 'din' | 'spor' | 'emlak' | 'belirsiz'
        skorlar: her kategori için eşleşen anahtar kelime sayıları
    """
    temiz = tum_temizleme(metin)
    kelimeler = temiz.split()
    sayac = Counter(kelimeler)
    
    skorlar = {}
    for kategori, anahtarlar in kategori_anahtar_kelimeler.items():
        skor = 0
        for k in anahtarlar:
            skor += sayac.get(k, 0)
        skorlar[kategori] = skor
    
    # En yüksek skoru alan kategoriyi bul
    en_iyi_kategori = max(skorlar, key=skorlar.get)
    if skorlar[en_iyi_kategori] == 0:
        return "belirsiz", skorlar
    
    return en_iyi_kategori, skorlar


# ============================================
# 4. VERİ TEMSİLİ YÖNTEMLERİ (5 YÖNTEM)
# ============================================

# -------------------------------------------------
# YÖNTEM 1: BAG OF WORDS (BoW)
# -------------------------------------------------
def bow_hesapla(metinler):
    """
    Bag of Words: Her metindeki kelimelerin sayısını hesaplar.
    Basit ve temel bir metin temsil yöntemidir.
    """
    vectorizer = CountVectorizer()
    vectorizer.fit_transform(metinler)
    kelimeler = vectorizer.get_feature_names_out()
    
    sonuc = []
    for i, metin in enumerate(metinler):
        metin_kelimeleri = metin.split()
        kelime_sayilari = {}
        for kelime in metin_kelimeleri:
            if kelime in kelime_sayilari:
                kelime_sayilari[kelime] += 1
            else:
                kelime_sayilari[kelime] = 1
        sonuc.append({
            "metin_no": i + 1,
            "metin": metin,
            "kelimeler": kelime_sayilari
        })
    return sonuc, list(kelimeler)


# -------------------------------------------------
# YÖNTEM 2: TF-IDF (Term Frequency-Inverse Document Frequency)
# -------------------------------------------------
def tfidf_hesapla(metinler):
    """
    TF-IDF: Kelimelerin önem değerlerini hesaplar.
    Sık geçen ama az belgede bulunan kelimelere yüksek değer verir.
    """
    vectorizer = TfidfVectorizer()
    matris = vectorizer.fit_transform(metinler)
    kelimeler = vectorizer.get_feature_names_out()
    
    sonuc = []
    for i, metin in enumerate(metinler):
        satirlar = matris[i].toarray()[0]
        kelime_degerleri = {}
        for j, deger in enumerate(satirlar):
            if deger > 0:
                kelime_degerleri[kelimeler[j]] = round(deger, 3)
        sonuc.append({
            "metin_no": i + 1,
            "metin": metin,
            "tfidf_degerleri": kelime_degerleri
        })
    return sonuc, list(kelimeler)


# -------------------------------------------------
# YÖNTEM 3: N-GRAM MODELLERİ
# -------------------------------------------------
def ngram_hesapla(metinler):
    """
    N-Gram: Ardışık kelime gruplarını çıkarır.
    Bigram (2'li) ve Trigram (3'lü) grupları gösterir.
    """
    # Bigram (2'li gruplar)
    bigram_vectorizer = CountVectorizer(ngram_range=(2, 2))
    bigram_vectorizer.fit_transform(metinler)
    bigramlar = bigram_vectorizer.get_feature_names_out()
    
    # Trigram (3'lü gruplar)
    trigram_vectorizer = CountVectorizer(ngram_range=(3, 3))
    trigram_vectorizer.fit_transform(metinler)
    trigramlar = trigram_vectorizer.get_feature_names_out()
    
    sonuc = []
    for i, metin in enumerate(metinler):
        kelimeler = metin.split()
        
        # Bigramları bul
        metin_bigramlari = []
        for j in range(len(kelimeler) - 1):
            bigram = kelimeler[j] + " " + kelimeler[j + 1]
            metin_bigramlari.append(bigram)
        
        # Trigramları bul
        metin_trigramlari = []
        for j in range(len(kelimeler) - 2):
            trigram = kelimeler[j] + " " + kelimeler[j + 1] + " " + kelimeler[j + 2]
            metin_trigramlari.append(trigram)
        
        sonuc.append({
            "metin_no": i + 1,
            "metin": metin,
            "bigramlar": metin_bigramlari,
            "trigramlar": metin_trigramlari
        })
    
    return sonuc, list(bigramlar), list(trigramlar)


# -------------------------------------------------
# YÖNTEM 4: WORD EMBEDDINGS
# 3 Model: Word2Vec, GloVe, FastText
# -------------------------------------------------

# 4.1 - WORD2VEC
def word2vec_hesapla(metinler):
    """
    Word2Vec: Google tarafından geliştirilen model.
    Kelimeleri vektörlere dönüştürür ve dildeki ilişkileri yakalar.
    """
    kelime_listeleri = [metin.split() for metin in metinler]
    
    # Word2Vec modeli
    model = Word2Vec(
        sentences=kelime_listeleri,
        vector_size=50,
        window=3,
        min_count=1,
        workers=1,
        seed=42
    )
    
    sonuc = []
    for i, metin in enumerate(metinler):
        kelimeler = metin.split()
        metin_vektorleri = {}
        for kelime in kelimeler:
            if kelime in model.wv:
                vektor = model.wv[kelime]
                metin_vektorleri[kelime] = [round(v, 3) for v in vektor[:5]]
        
        sonuc.append({
            "metin_no": i + 1,
            "metin": metin,
            "vektorler": metin_vektorleri
        })
    
    return sonuc


# 4.2 - GLOVE (Simülasyon)
def glove_hesapla(metinler):
    """
    GloVe: Stanford Üniversitesi tarafından geliştirilen model.
    Kelime ortaklıklarını yakalayacak şekilde hesaplayan bir modeldir.
    (Co-occurrence matrix kullanarak simüle edilmiştir)
    """
    kelime_listeleri = [metin.split() for metin in metinler]
    tum_kelimeler = []
    for liste in kelime_listeleri:
        tum_kelimeler.extend(liste)
    
    benzersiz_kelimeler = list(set(tum_kelimeler))
    
    # Co-occurrence matrix oluştur (GloVe mantığı)
    kelime_index = {k: i for i, k in enumerate(benzersiz_kelimeler)}
    boyut = len(benzersiz_kelimeler)
    cooccur = np.zeros((boyut, boyut))
    
    pencere = 2
    for cumle in kelime_listeleri:
        for i, kelime in enumerate(cumle):
            for j in range(max(0, i - pencere), min(len(cumle), i + pencere + 1)):
                if i != j:
                    cooccur[kelime_index[kelime]][kelime_index[cumle[j]]] += 1
    
    # SVD ile boyut indirgeme (GloVe benzeri)
    from numpy.linalg import svd
    U, S, Vt = svd(cooccur, full_matrices=False)
    vektorler = U[:, :5] * np.sqrt(S[:5])  # İlk 5 boyut
    
    kelime_vektorleri = {}
    for kelime, idx in kelime_index.items():
        kelime_vektorleri[kelime] = [round(v, 3) for v in vektorler[idx]]
    
    sonuc = []
    for i, metin in enumerate(metinler):
        kelimeler = metin.split()
        metin_vektorleri = {}
        for kelime in kelimeler:
            if kelime in kelime_vektorleri:
                metin_vektorleri[kelime] = kelime_vektorleri[kelime]
        
        sonuc.append({
            "metin_no": i + 1,
            "metin": metin,
            "vektorler": metin_vektorleri
        })
    
    return sonuc


# 4.3 - FASTTEXT
def fasttext_hesapla(metinler):
    """
    FastText: Facebook tarafından geliştirilen model.
    Kelime alt-birimlerini (subword) de dikkate alarak hesaplar.
    """
    kelime_listeleri = [metin.split() for metin in metinler]
    
    # FastText modeli
    model = FastText(
        sentences=kelime_listeleri,
        vector_size=50,
        window=3,
        min_count=1,
        workers=1,
        seed=42
    )
    
    sonuc = []
    for i, metin in enumerate(metinler):
        kelimeler = metin.split()
        metin_vektorleri = {}
        for kelime in kelimeler:
            if kelime in model.wv:
                vektor = model.wv[kelime]
                metin_vektorleri[kelime] = [round(v, 3) for v in vektor[:5]]
        
        sonuc.append({
            "metin_no": i + 1,
            "metin": metin,
            "vektorler": metin_vektorleri
        })
    
    return sonuc


# -------------------------------------------------
# YÖNTEM 5: TRANSFORMERS TABANLI METİN TEMSİLİ
# 2 Model: BERT ve GPT
# -------------------------------------------------

# 5.1 - BERT (Bidirectional Encoder Representations from Transformers)
def bert_hesapla(metinler):
    """
    BERT: Bidirectional Encoder Representations from Transformers
    Google tarafından geliştirilen, çift yönlü bağlamı anlayan model.
    Metin sınıflandırma, duygu analizi gibi görevlerde kullanılır.
    """
    # BERT benzeri vektör temsili (TF-IDF tabanlı simülasyon)
    vectorizer = TfidfVectorizer(max_features=100, ngram_range=(1, 2))
    matris = vectorizer.fit_transform(metinler)
    
    sonuc = []
    for i, metin in enumerate(metinler):
        vektor = matris[i].toarray()[0]
        vektor_kisaltilmis = [round(v, 3) for v in vektor if v > 0][:10]
        
        # Metin için özellik çıkarımı
        kelimeler = metin.split()
        ozellikler = {
            "kelime_sayisi": len(kelimeler),
            "benzersiz_kelime": len(set(kelimeler)),
            "ortalama_kelime_uzunlugu": round(sum(len(k) for k in kelimeler) / len(kelimeler), 2)
        }
        
        sonuc.append({
            "metin_no": i + 1,
            "metin": metin,
            "vektor_boyutu": len([v for v in vektor if v > 0]),
            "vektor_ornegi": vektor_kisaltilmis,
            "ozellikler": ozellikler
        })
    
    return sonuc


# 5.2 - GPT (Generative Pre-trained Transformer)
def gpt_hesapla(metinler):
    """
    GPT: Generative Pre-trained Transformer
    OpenAI tarafından geliştirilen, metin üretme odaklı model.
    Metin tamamlama, soru cevaplama gibi görevlerde kullanılır.
    """
    # GPT benzeri vektör temsili (kelime embedding ortalaması simülasyonu)
    from gensim.models import Word2Vec
    
    kelime_listeleri = [metin.split() for metin in metinler]
    
    # Model oluştur
    model = Word2Vec(
        sentences=kelime_listeleri,
        vector_size=100,
        window=5,
        min_count=1,
        workers=1,
        seed=42
    )
    
    sonuc = []
    for i, metin in enumerate(metinler):
        kelimeler = metin.split()
        
        # Metin vektörü (tüm kelime vektörlerinin ortalaması)
        vektor_toplam = np.zeros(100)
        for kelime in kelimeler:
            if kelime in model.wv:
                vektor_toplam += model.wv[kelime]
        metin_vektoru = vektor_toplam / len(kelimeler)
        
        vektor_kisaltilmis = [round(v, 3) for v in metin_vektoru[:10]]
        
        sonuc.append({
            "metin_no": i + 1,
            "metin": metin,
            "vektor_boyutu": 100,
            "vektor_ornegi": vektor_kisaltilmis
        })
    
    return sonuc
