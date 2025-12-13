from src.data_loader import DataLoader
from src.preprocessor import DataPreprocessor
from src.model_engine import ModelTrainer
import os
import json
import pandas as pd
from sklearn.metrics import confusion_matrix

def main():
    """Veri yükleme, ön işleme, model eğitimi ve kaydetme adımlarını yönetir."""
    print("✨ Pipeline Başlatılıyor...")

    if not os.path.exists('models'):
        os.makedirs('models')
        print("📁 'models' dizini oluşturuldu.")

    print("\n[1/4] 🚚 Veri Yükleniyor ve Zenginleştiriliyor...")
    loader = DataLoader('data/Sleep_health_and_lifestyle_dataset.csv')
    raw_df = loader.get_data()
    print("✅ Veri başarıyla yüklendi.")

    print("... Mantıksal veri artırımı uygulanıyor (aşırı durumlar için)...")
    new_data = [
        {'Gender': 'Female', 'Age': 40, 'Occupation': 'Lawyer', 'Sleep Duration': 1.0, 'Quality of Sleep': 1, 'Physical Activity Level': 20, 'Stress Level': 9, 'BMI Category': 'Normal', 'Blood Pressure': '130/85', 'Heart Rate': 80, 'Daily Steps': 1000, 'Sleep Disorder': 'Insomnia'},
        {'Gender': 'Male', 'Age': 55, 'Occupation': 'Engineer', 'Sleep Duration': 6.0, 'Quality of Sleep': 4, 'Physical Activity Level': 30, 'Stress Level': 7, 'BMI Category': 'Obese', 'Blood Pressure': '145/95', 'Heart Rate': 88, 'Daily Steps': 3200, 'Sleep Disorder': 'Sleep Apnea'},
        {'Gender': 'Male', 'Age': 30, 'Occupation': 'Software Engineer', 'Sleep Duration': 0.5, 'Quality of Sleep': 1, 'Physical Activity Level': 0, 'Stress Level': 10, 'BMI Category': 'Normal', 'Blood Pressure': '120/80', 'Heart Rate': 70, 'Daily Steps': 0, 'Sleep Disorder': 'Insomnia'}
    ]
    new_df = pd.DataFrame(new_data)
    if 'Person ID' in raw_df.columns:
        new_df['Person ID'] = range(raw_df['Person ID'].max() + 1, raw_df['Person ID'].max() + 1 + len(new_df))
    raw_df = pd.concat([raw_df, new_df], ignore_index=True)
    print(f"✅ {len(new_data)} adet sentetik mantıksal veri eklendi.")

    print("\n[2/4] ⚙️ Veri Ön İşleniyor...")
    processor = DataPreprocessor(raw_df)
    X_train, X_test, y_train, y_test = processor.clean_and_split()
    processor.save("models/preprocessor.pkl")
    print("✅ Veri ön işlendi ve 'preprocessor.pkl' kaydedildi.")

    print("\n[3/4] 🧠 Modeller Eğitiliyor ve Değerlendiriliyor...")
    trainer = ModelTrainer(processor)
    trainer.train_all(X_train, y_train, X_test, y_test)
    print("✅ Tüm modeller eğitildi ve değerlendirildi.")

    print("\n[4/4] 💾 Modeller ve Metrikler Kaydediliyor...")
    trainer.save_models()

    best_model = trainer.get_best_model()['model']
    y_pred = best_model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    cm_labels = processor.target_encoder.classes_.tolist()

    evaluation_metrics = {
        "confusion_matrix": cm.tolist(),
        "cm_labels": cm_labels
    }

    with open('models/evaluation_metrics.json', 'w') as f:
        json.dump(evaluation_metrics, f, indent=4)
    print("✅ Karmaşıklık matrisi 'models/evaluation_metrics.json' olarak kaydedildi.")

    print("\n🎉 Pipeline başarıyla tamamlandı!")

if __name__ == "__main__":
    main()
