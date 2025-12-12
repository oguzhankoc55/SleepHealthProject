from src.data_loader import DataLoader
from src.preprocessor import DataPreprocessor
from src.model_engine import ModelTrainer
import os

def main():
    """
    Ana eğitim ve değerlendirme pipeline'ını çalıştırır.
    """
    print("✨ Pipeline Başlatılıyor...")

    # Gerekli dizinlerin var olduğundan emin olun
    if not os.path.exists('models'):
        os.makedirs('models')
        print("📁 'models' dizini oluşturuldu.")

    # 1. Adım: Veri Yükleme
    print("\n[1/4] 🚚 Veri Yükleniyor...")
    loader = DataLoader('data/Sleep_health_and_lifestyle_dataset.csv')
    raw_df = loader.get_data()
    print("✅ Veri başarıyla yüklendi.")

    # 2. Adım: Veri Ön İşleme
    print("\n[2/4] ⚙️ Veri Ön İşleniyor...")
    processor = DataPreprocessor(raw_df)
    X_train, X_test, y_train, y_test = processor.clean_and_split()
    processor.save("models/preprocessor.pkl")
    print("✅ Veri ön işlendi ve 'preprocessor.pkl' kaydedildi.")

    # 3. Adım: Model Eğitimi ve Değerlendirme
    print("\n[3/4] 🧠 Modeller Eğitiliyor ve Değerlendiriliyor...")
    trainer = ModelTrainer()
    trainer.train_all(X_train, y_train, X_test, y_test)
    print("✅ Tüm modeller eğitildi ve değerlendirildi.")

    # 4. Adım: Modelleri Kaydetme
    print("\n[4/4] 💾 Modeller Kaydediliyor...")
    trainer.save_models()
    print("✅ En iyi model ve diğer tüm modeller kaydedildi.")

    print("\n🎉 Pipeline başarıyla tamamlandı!")

if __name__ == "__main__":
    main()