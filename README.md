# Uyku Sağlığı Tahmin Projesi

Bu proje, kişilerin yaşam tarzı ve sağlık verilerine dayanarak potansiyel uyku bozukluklarını (Uyku Apnesi, Uykusuzluk) veya sağlıklı uyku durumunu tahmin eden bir makine öğrenmesi web uygulamasıdır.



## ✨ Proje Özellikleri

- **Anlık Tahmin:** Kullanıcı verilerine dayalı olarak uyku bozukluğu olasılıklarını (`Insomnia`, `Sleep Apnea`, `Uyku Bozukluğu Yok`) anlık olarak hesaplar.
- **İnteraktif Kontrol Paneli:** Modellerin F1 skoruna göre performansını karşılaştıran ve veri setinin temel özelliklerini (yaş, stres, BMI dağılımı vb.) görselleştiren dinamik bir dashboard içerir.
- **Detaylı Proje Açıklaması:** Projenin amacını, uygulanan metodolojiyi ve kullanılan teknolojileri açıklayan kapsamlı bir "Hakkında" sayfası sunar.
- **Gelişmiş Model Eğitimi:** Sınıf dengesizliği problemini çözmek için hibrit bir yaklaşım (Kural Tabanlı Veri Artırımı + SMOTE) kullanır ve en iyi modeli bulmak için `GridSearchCV` ile hiperparametre optimizasyonu yapar.

## ⚙️ Uygulanan Metodoloji

Proje, baştan sona bir makine öğrenmesi pipeline'ı takip edilerek geliştirilmiştir:

1.  **Veri Keşfi ve Ön İşleme:**
    -   **Eksik Veri Yönetimi:** `Sleep Disorder` sütunundaki boş değerler, "uyku bozukluğu olmayan" durumu temsil etmesi için "Uyku Bozukluğu Yok" kategorisi ile doldurulmuştur.
    -   **Hibrit Sınıf Dengesizliği Yönetimi:** Modelin hem genel sınıf dağılımını öğrenmesi hem de mantıksal olarak tutarlı tahminler yapması için hibrit bir yaklaşım benimsenmiştir:
        -   **Kural Tabanlı Veri Artırımı:** Modelin, 1 saat uyku gibi aşırı durumları doğru tahmin edebilmesi için, bu tür uç senaryoları temsil eden birkaç adet mantıksal sentetik veri eğitim setine manuel olarak eklenmiştir.
        -   **SMOTE (Synthetic Minority Over-sampling Technique):** Genel sınıf dengesizliğini gidermek amacıyla, azınlık sınıflarına ait sentetik yeni veriler üretilerek veri seti dengelenmiştir.
    -   **Özellik Mühendisliği:** `Blood Pressure` metni `Systolic` ve `Diastolic` olarak iki sayısal özelliğe ayrılmış, `Age` özelliğinden ise `Age Group` kategorisi oluşturulmuştur.
    -   **Veri Dönüşümü:** Sayısal özellikler `StandardScaler` ile, kategorik özellikler ise `OneHotEncoder` ve `OrdinalEncoder` ile makine öğrenmesi modellerinin işleyebileceği formata getirilmiştir.

2.  **Model Geliştirme ve Optimizasyon:**
    -   **Model Çeşitliliği:** Random Forest, XGBoost, LightGBM gibi çeşitli sınıflandırma algoritmaları eğitilmiştir.
    -   **Hiperparametre Optimizasyonu:** Her modelin performansını en üst düzeye çıkarmak için `GridSearchCV` tekniği ile en iyi hiperparametre setleri aranmıştır.
    -   **Performans Değerlendirme:** Modeller, özellikle dengesiz veri setleri için güvenilir bir metrik olan `F1 Skoru`'na göre karşılaştırılmış ve en yüksek F1 skorunu elde eden model, projenin nihai "en iyi modeli" olarak seçilmiştir.

3.  **Web Uygulaması ve Sunum:**
    -   Eğitilen modelin pratik bir şekilde kullanılabilmesi için **Flask** ile interaktif bir web uygulaması geliştirilmiştir.
    -   Kullanıcı arayüzü **Bootstrap** ile tasarlanmış, veri görselleştirmeleri ise **Chart.js** ile oluşturulmuştur.

## 🚀 Kullanılan Teknolojiler

<p align="center">
  <a href="https://www.python.org" target="_blank"> <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/> </a>
  <a href="https://flask.palletsprojects.com/" target="_blank"> <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask"/> </a>
  <a href="https://scikit-learn.org/" target="_blank"> <img src="https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn"/> </a>
  <a href="https://pandas.pydata.org/" target="_blank"> <img src="https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas"/> </a>
  <a href="https://numpy.org/" target="_blank"> <img src="https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white" alt="numpy"/> </a>
  <a href="https://imbalanced-learn.org/" target="_blank"> <img src="https://img.shields.io/badge/imbalanced--learn-1b9b90?style=for-the-badge" alt="imbalanced-learn"/> </a>
  <a href="https://xgboost.ai/" target="_blank"> <img src="https://img.shields.io/badge/XGBoost-2060A8?style=for-the-badge&logo=xgboost&logoColor=white" alt="XGBoost"/> </a>
  <a href="https://lightgbm.readthedocs.io/" target="_blank"> <img src="https://img.shields.io/badge/LightGBM-800080?style=for-the-badge" alt="LightGBM"/> </a>
  <a href="https://getbootstrap.com" target="_blank"> <img src="https://img.shields.io/badge/Bootstrap-563D7C?style=for-the-badge&logo=bootstrap&logoColor=white" alt="Bootstrap"/> </a>
  <a href="https://www.chartjs.org" target="_blank"> <img src="https://img.shields.io/badge/Chart.js-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white" alt="Chart.js"/> </a>
</p>

## 📂 Proje Yapısı

```
SleepHealthProject/
│
├── data/
│   └── Sleep_health_and_lifestyle_dataset.csv  # Ham veri seti
│
├── models/
│   ├── best_model.pkl                          # En iyi performans gösteren model
│   ├── preprocessor.pkl                        # Veri ön işleme pipeline'ı
│   ├── model_results.csv                       # Tüm modellerin performans metrikleri
│   └── evaluation_metrics.json                 # En iyi modelin karmaşıklık matrisi
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py                          # Veri yükleme sınıfı
│   ├── model_engine.py                         # Model eğitimi ve yönetimi sınıfı
│   └── preprocessor.py                         # Veri ön işleme sınıfı
│
├── templates/
│   ├── index.html                              # Ana tahmin sayfası
│   ├── dashboard.html                          # Kontrol paneli sayfası
│   └── about.html                              # Proje hakkında sayfası
│
├── app.py                                      # Flask web uygulaması
├── main.py                                     # Ana eğitim betiği
├── README.md                                   # Proje açıklama dosyası
└── requirements.txt                            # Gerekli Python kütüphaneleri
```

## 🛠️ Kurulum ve Çalıştırma

Projeyi yerel makinenizde çalıştırmak için aşağıdaki adımları izleyin:

1.  **Depoyu klonlayın:**
    ```bash
    git clone https://github.com/kullanici-adi/SleepHealthProject.git
    cd SleepHealthProject
    ```

2.  **Sanal ortam oluşturun ve aktif edin (Önerilir):**
    ```bash
    # Windows
    python -m venv venv
    .\venv\Scripts\activate

    # macOS / Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Gerekli kütüphaneleri yükleyin:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Modeli eğitin:**
    Uygulamayı çalıştırmadan önce, modelleri eğitmek ve gerekli dosyaları (`.pkl`, `.csv` vb.) oluşturmak için `main.py` betiğini çalıştırın.
    ```bash
    python main.py
    ```
    Bu işlem, `models` klasörü içinde `best_model.pkl`, `preprocessor.pkl` ve diğer gerekli dosyaları oluşturacaktır.

5.  **Web uygulamasını başlatın:**
    ```bash
    flask run
    # veya
    python app.py
    ```

6.  **Uygulamaya erişin:**
    Tarayıcınızda `http://127.0.0.1:5000` adresini açın.

## 📖 Kullanım

-   **Tahmin Yapma:** Ana sayfadaki formu doldurarak anlık uyku bozukluğu tahmini alabilirsiniz.
-   **Dashboard'u İnceleme:** `/dashboard` adresine giderek model performanslarını ve veri seti analizlerini inceleyebilirsiniz.
-   **Proje Detayları:** `/about` adresine giderek projenin metodolojisi ve kullanılan teknolojiler hakkında bilgi alabilirsiniz.

