from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib
import os
import pandas as pd

class ModelTrainer:
    def __init__(self):
        # Strateji Deseni: Farklı algoritmalar bir arada
        self.models = {
            "RandomForest": RandomForestClassifier(random_state=42),
            "LogisticReg": LogisticRegression(max_iter=1000, random_state=42),
            "GradientBoosting": GradientBoostingClassifier(random_state=42),
            "DecisionTree": DecisionTreeClassifier(random_state=42),
            "SVM": SVC(probability=True, random_state=42),
            "XGBoost": XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss'),
            "LightGBM": LGBMClassifier(random_state=42)
        }
        self.param_grids = {
            "RandomForest": {
                'n_estimators': [100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5]
            },
            "GradientBoosting": {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.1],
                'max_depth': [3, 5]
            }
        }
        self.results = {}

    def train_all(self, X_train, y_train, X_test, y_test):
        """Tüm modelleri eğitir, değerlendirir ve sonuçları saklar."""
        print("🚀 Tüm Modellerin Eğitimi ve Değerlendirmesi Başlıyor...")

        # Label encode the target variable for XGBoost and LightGBM
        le = LabelEncoder()
        y_train_encoded = le.fit_transform(y_train)
        y_test_encoded = le.transform(y_test)

        for name, model in self.models.items():
            print(f"🔄 Model: {name} eğitiliyor...")
            if name in self.param_grids:
                grid_search = GridSearchCV(model, self.param_grids[name], cv=3, n_jobs=-1, scoring='f1_weighted')
                grid_search.fit(X_train, y_train_encoded)
                best_model = grid_search.best_estimator_
                self.models[name] = best_model
                print(f"tuned hyperparameters for {name}: {grid_search.best_params_}")
            else:
                if name in ["XGBoost", "LightGBM"]:
                    model.fit(X_train, y_train_encoded)
                else:
                    model.fit(X_train, y_train)

            if name in ["XGBoost", "LightGBM"]:
                y_pred = self.models[name].predict(X_test)
                y_test_eval = y_test_encoded
            else:
                y_pred = self.models[name].predict(X_test)
                y_test_eval = y_test

            # Değerlendirme metrikleri
            accuracy = accuracy_score(y_test_eval, y_pred)
            precision = precision_score(y_test_eval, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test_eval, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test_eval, y_pred, average='weighted', zero_division=0)
            
            self.results[name] = {
                "model": self.models[name],
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1
            }
            print(f"✅ Model: {name} | Accuracy: {accuracy:.4f} | F1-Score: {f1:.4f}")
        
        # Sonuçları DataFrame olarak kaydet
        self.save_results_to_csv()
        return self.results

    def save_results_to_csv(self, path="models/model_results.csv"):
        """Değerlendirme sonuçlarını bir CSV dosyasına kaydeder."""
        results_df = pd.DataFrame([
            {
                "Model": name,
                "Accuracy": res["accuracy"],
                "Precision": res["precision"],
                "Recall": res["recall"],
                "F1 Score": res["f1_score"]
            }
            for name, res in self.results.items()
        ])
        results_df_sorted = results_df.sort_values(by="F1 Score", ascending=False)
        
        if not os.path.exists(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path))
            
        results_df_sorted.to_csv(path, index=False)
        print(f"📊 Model karşılaştırma sonuçları '{path}' dosyasına kaydedildi.")

    def save_models(self, path="models"):
        """Tüm eğitilmiş modelleri ve en iyi modeli diske kaydeder."""
        if not os.path.exists(path):
            os.makedirs(path)
            
        best_model_name = None
        best_f1_score = -1

        for name, result_data in self.results.items():
            model = result_data["model"]
            # Her bir modeli kendi adıyla kaydet
            joblib.dump(model, f"{path}/{name}.pkl")
            
            # En iyi modeli F1 skoruna göre belirle
            if result_data["f1_score"] > best_f1_score:
                best_f1_score = result_data["f1_score"]
                best_model_name = name

        # En iyi modeli 'best_model.pkl' olarak ayrıca kaydet
        if best_model_name:
            best_model = self.results[best_model_name]["model"]
            joblib.dump(best_model, f"{path}/best_model.pkl")
            print(f"🏆 En iyi model '{best_model_name}' (F1 Score: {best_f1_score:.4f}), 'best_model.pkl' olarak kaydedildi.")
            
        print(f"💾 {len(self.models)} adet model '{path}' dizinine kaydedildi.")