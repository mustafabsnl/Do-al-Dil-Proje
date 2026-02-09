# 🤖 Doğal Dil İşleme (NLP) Projesi

Türkçe metinler üzerinde çeşitli doğal dil işleme tekniklerini uygulayan ve görselleştiren kapsamlı bir Python uygulaması.

## 📋 İçindekiler
- [Özellikler](#-özellikler)
- [Kurulum](#-kurulum)
- [Kullanım](#-kullanım)
- [Proje Yapısı](#-proje-yapısı)
- [Veri Temizleme Adımları](#-veri-temizleme-adımları)
- [Veri Temsil Yöntemleri](#-veri-temsil-yöntemleri)
- [Ekran Görüntüleri](#-ekran-görüntüleri)
- [Katkıda Bulunma](#-katkıda-bulunma)
- [Lisans](#-lisans)

## ✨ Özellikler

### 🧹 Veri Temizleme
- Gereksiz boşlukların temizlenmesi
- Büyük/küçük harf dönüşümü
- Noktalama işaretlerinin kaldırılması
- Özel karakterlerin temizlenmesi
- Yazım hatalarının düzeltilmesi (kapsamlı Türkçe sözlük ile)
- HTML etiketleri ve URL'lerin temizlenmesi

### 📊 Veri Temsili Yöntemleri

#### Geleneksel Yöntemler
1. **Bag of Words (BoW)** - Kelime frekansı tabanlı temsil
2. **TF-IDF** - Terim önem değerleri ile ağırlıklandırma
3. **N-Gram Modelleri** - Ardışık kelime grupları (Bigram & Trigram)

#### Word Embeddings
4. **Word2Vec** - Google'ın kelime vektör modeli
5. **GloVe** - Global kelime vektörleri (simülasyon)
6. **FastText** - Alt-kelime (subword) tabanlı embedding

#### Transformer Modelleri
7. **BERT** - Çift yönlü context-aware temsiller
8. **GPT** - Generative metin temsilleri

### 🎯 Metin Sınıflandırma
- **3 Kategori:** Din, Spor, Emlak
- Anahtar kelime tabanlı kategorizasyon
- Açıklanabilir sınıflandırma skorları

### 🖥️ Kullanıcı Arayüzü
- Modern ve sezgisel Tkinter GUI
- Sekmeli yapı ile organize edilmiş görünüm
- Gerçek zamanlı metin analizi
- Detaylı sonuç görselleştirmeleri

## 🚀 Kurulum

### Gereksinimler
- Python 3.7 veya üzeri
- pip paket yöneticisi

### Adım 1: Projeyi İndirin
```bash
git clone https://github.com/mustafabsnl/DogalDilProje.git
cd DogalDilProje
```

### Adım 2: Gerekli Kütüphaneleri Yükleyin
```bash
pip install -r requirements.txt
```

Gerekli kütüphaneler:
- `pandas` - Veri işleme
- `numpy` - Sayısal hesaplamalar
- `scikit-learn` - Machine Learning algoritmaları
- `beautifulsoup4` - HTML temizleme
- `gensim` - Word2Vec ve FastText modelleri

## 💻 Kullanım

### GUI Uygulamasını Başlatma
```bash
python gui.py
```

### Komut Satırı Kullanımı
```python
from islemler import *

# Veri okuma
metinler = veri_oku("turkce_veri_seti.txt")

# Veri temizleme
temiz_metinler = metinleri_temizle(metinler)

# Bag of Words hesaplama
bow_sonuc = bow_hesapla(temiz_metinler)

# TF-IDF hesaplama
tfidf_sonuc = tfidf_hesapla(temiz_metinler)

# Word2Vec modeli
w2v_sonuc = word2vec_hesapla(temiz_metinler)
```

### Kendi Metninizi Analiz Etme
1. Uygulamayı başlatın: `python gui.py`
2. "Yeni Metin Analizi" sekmesine gidin
3. Metin kutusuna analiz etmek istediğiniz Türkçe metni yazın
4. "Analiz Et" butonuna tıklayın
5. Farklı sekmelerde sonuçları inceleyin

## 📁 Proje Yapısı

```
DogalDilProje/
│
├── gui.py                    # Tkinter tabanlı kullanıcı arayüzü
├── islemler.py              # NLP işlemlerinin tümü
├── turkce_veri_seti.txt     # Örnek Türkçe veri seti (Din, Spor, Emlak)
├── requirements.txt         # Bağımlılıklar
└── README.md               # Proje dokümantasyonu
```

## 🧹 Veri Temizleme Adımları

Proje, metinleri işlemeden önce 6 adımlı bir temizleme süreci uygular:

1. **Boşluk Temizleme** → Fazla boşluklar tek boşluğa indirilir
2. **Harf Dönüşümü** → Tüm karakterler küçük harfe çevrilir
3. **Noktalama Kaldırma** → Noktalama işaretleri temizlenir
4. **Özel Karakter Kaldırma** → Sadece harf ve rakamlar kalır
5. **Yazım Düzeltme** → 60+ yaygın Türkçe yazım hatası düzeltilir
6. **HTML/URL Temizleme** → Web içerikleri temizlenir

## 📊 Veri Temsil Yöntemleri

### 1. Bag of Words (BoW)
Her kelimenin metinde kaç kez geçtiğini sayar. En basit temsil yöntemidir.

**Kullanım Alanları:**
- Metin sınıflandırma
- Spam tespiti
- Duygu analizi

### 2. TF-IDF
Kelimelerin önem değerlerini hesaplar. Nadir kelimeler daha yüksek değer alır.

**Formül:** TF-IDF = (Kelime Frekansı) × log(Toplam Doküman / Kelimeyi İçeren Doküman)

### 3. N-Gram Modelleri
Ardışık kelime gruplarını analiz eder.
- **Bigram:** 2'li kelime grupları
- **Trigram:** 3'lü kelime grupları

### 4. Word2Vec
Google tarafından geliştirilen kelime vektör modeli. Kelimelerin anlamsal ilişkilerini öğrenir.

**Parametreler:**
- Vector Size: 100
- Window: 5
- Min Count: 1

### 5. GloVe (Simülasyon)
Global kelime vektörleri. Kelime birlikte oluşum istatistiklerini kullanır.

### 6. FastText
Facebook tarafından geliştirilen model. Alt-kelime bilgisini kullanarak nadir kelimeler için de iyi sonuç verir.

### 7. BERT
Transformers tabanlı çift yönlü model. Context-aware temsiller üretir.

### 8. GPT
Generative Pre-trained Transformer. Metin üretimi ve temsili için kullanılır.

## 🎯 Metin Kategorileri

Proje, metinleri otomatik olarak 3 kategoriye ayırır:

### 📿 Din Kategorisi
**Anahtar Kelimeler:** cami, namaz, oruç, kuran, hac, zekat, mevlit, bayram, ilahiyat, ezan, vb.

### ⚽ Spor Kategorisi
**Anahtar Kelimeler:** futbol, maç, gol, antrenör, basketbol, voleybol, kaleci, stadyum, olimpiyat, hakem, vb.

### 🏠 Emlak Kategorisi
**Anahtar Kelimeler:** satılık, daire, emlak, kiralık, villa, konut, tapu, rezidans, metrekare, dubleks, vb.

## 🖼️ Ekran Görüntüleri

*(Uygulamanızın ekran görüntülerini buraya ekleyebilirsiniz)*

## 🧪 Test Etme

Veri setindeki örnek metinlerle uygulamayı test edebilirsiniz:

```python
# Veri setini yükle
metinler = veri_oku("turkce_veri_seti.txt")

# Her metin için kategori belirle
for i, metin in enumerate(metinler, 1):
    kategori, skorlar = metin_kategorisi_belirle(metin)
    print(f"Metin {i}: {kategori}")
    print(f"Skorlar: {skorlar}\n")
```

## 🤝 Katkıda Bulunma

Katkılarınızı memnuniyetle karşılıyoruz! Katkıda bulunmak için:

1. Bu depoyu fork edin
2. Yeni bir branch oluşturun (`git checkout -b feature/YeniOzellik`)
3. Değişikliklerinizi commit edin (`git commit -m 'Yeni özellik eklendi'`)
4. Branch'inizi push edin (`git push origin feature/YeniOzellik`)
5. Pull Request oluşturun

## 📝 Geliştirme Fikirleri

- [ ] Daha fazla kategori ekleme (Teknoloji, Sağlık, vb.)
- [ ] Makine öğrenmesi tabanlı sınıflandırma
- [ ] Gerçek BERT ve GPT modellerinin entegrasyonu
- [ ] Web arayüzü (Flask/Django)
- [ ] API geliştirme
- [ ] Daha büyük Türkçe veri setleri
- [ ] Kelime bulutu görselleştirmesi
- [ ] İstatistiksel grafikler ve analizler

## 📄 Lisans

Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.

## 👨‍💻 Geliştirici

**Mustafa Bosnalı**
- 🔗 [GitHub](https://github.com/mustafabsnl)
- 💼 [LinkedIn](https://www.linkedin.com/in/mustafa-bosnali/)
- 🌐 [CV & Portfolio](https://mustafabsnl.github.io/cv-portfolio/)

## 🙏 Teşekkürler

Bu proje, doğal dil işleme alanındaki çeşitli açık kaynak kütüphaneleri kullanmaktadır:
- scikit-learn ekibi
- Gensim geliştiricileri
- NLTK ve spaCy topluluğu

---

⭐ Bu projeyi beğendiyseniz yıldız vermeyi unutmayın!

## 📧 İletişim

Sorularınız veya önerileriniz için:
- GitHub Issues üzerinden iletişime geçebilirsiniz
- 📧 E-posta: mustafabosnali03@gmail.com
- 💼 LinkedIn: [Mustafa Bosnalı](https://www.linkedin.com/in/mustafa-bosnali/)

---

**Not:** Bu proje eğitim amaçlıdır ve Türkçe doğal dil işleme tekniklerini göstermek için geliştirilmiştir.
