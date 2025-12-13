from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier # Added KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB # Added GaussianNB
from sklearn.ensemble import AdaBoostClassifier # Added AdaBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline # Use alias to avoid confusion
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.preprocessor import DataPreprocessor # Added DataPreprocessor import

import joblib
import os
import pandas as pd

class ModelTrainer:
    def __init__(self, preprocessor: DataPreprocessor):
        """ModelTrainer sınıfını, kullanılacak ön işlemci ile başlatır."""
        self.preprocessor = preprocessor
        self.models = {
            "RandomForest": RandomForestClassifier(random_state=42),
            "LogisticReg": LogisticRegression(max_iter=1000, random_state=42),
            "GradientBoosting": GradientBoostingClassifier(random_state=42),
            "DecisionTree": DecisionTreeClassifier(random_state=42),
            "SVM": SVC(probability=True, random_state=42),
            "XGBoost": XGBClassifier(random_state=42, eval_metric='mlogloss'),
            "LightGBM": LGBMClassifier(random_state=42, verbose=-1),
            "KNearestNeighbors": KNeighborsClassifier(),
            "GaussianNB": GaussianNB(),
            "AdaBoost": AdaBoostClassifier(random_state=42, algorithm='SAMME')
        }
        self.param_grids = {
            "RandomForest": {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            "GradientBoosting": {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.1],
                'max_depth': [3, 5]
            },
            "XGBoost": {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.05, 0.1, 0.2],
                'max_depth': [3, 5, 7, 9],
                'gamma': [0, 0.1, 0.5],
                'subsample': [0.8, 1.0]
            },
            "LightGBM": {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.05, 0.1, 0.2],
                'num_leaves': [20, 31, 40, 50],
                'max_depth': [-1, 10, 20],
                'reg_alpha': [0, 0.1, 0.5]
            },
            "KNearestNeighbors": {
                'n_neighbors': [3, 5, 7]
            },
            "AdaBoost": {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.5, 1.0]
            }
        }
        self.results = {}

    def build_model_pipeline(self, classifier):
        """Verilen sınıflandırıcı için SMOTE ve model adımlarını içeren bir pipeline oluşturur."""
        return ImbPipeline(steps=[
            ('smote', SMOTE(random_state=42)),
            ('classifier', classifier)
        ])

    def train_all(self, X_train, y_train, X_test, y_test):
        """Tanımlanmış tüm modelleri eğitir, hiperparametre optimizasyonu yapar ve değerlendirir."""
        print("🚀 Tüm Modellerin Eğitimi ve Değerlendirmesi Başlıyor...")

        y_train_encoded = y_train
        y_test_encoded = y_test

        for name, classifier in self.models.items():
            print(f"🔄 Model: {name} eğitiliyor...")
            
            pipeline = self.build_model_pipeline(classifier)

            if name in self.param_grids:
                pipeline_param_grid = {f'classifier__{key}': value for key, value in self.param_grids[name].items()}
                
                grid_search = GridSearchCV(pipeline, pipeline_param_grid, cv=3, n_jobs=-1, scoring='f1_weighted')
                grid_search.fit(X_train, y_train_encoded)
                trained_pipeline = grid_search.best_estimator_
                self.models[name] = trained_pipeline
                print(f"tuned hyperparameters for {name}: {grid_search.best_params_}")
            else:
                pipeline.fit(X_train, y_train_encoded)
                self.models[name] = pipeline

            y_pred = self.models[name].predict(X_test)
            y_test_eval = y_test_encoded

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
        
        self.save_results_to_csv()
        return self.results

    def save_results_to_csv(self, path="models/model_results.csv"):
        """Tüm modellerin değerlendirme sonuçlarını bir CSV dosyasına kaydeder."""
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

    def get_best_model(self):
        """F1 skoruna göre en iyi performans gösteren modeli döndürür."""
        if not self.results:
            return None

        best_model_name = None
        best_f1_score = -1

        for name, result_data in self.results.items():
            if result_data["f1_score"] > best_f1_score:
                best_f1_score = result_data["f1_score"]
                best_model_name = name

        if best_model_name:
            return {
                "name": best_model_name,
                "model": self.results[best_model_name]["model"],
                "f1_score": best_f1_score
            }
        return None

    def save_models(self, path="models"):
        """Tüm eğitilmiş modelleri ve en iyi modeli ayrı dosyalara kaydeder."""
        if not os.path.exists(path):
            os.makedirs(path)
            
        best_model_name = None
        best_f1_score = -1

        for name, result_data in self.results.items():
            model = result_data["model"]
            joblib.dump(model, f"{path}/{name}.pkl")
            
            if result_data["f1_score"] > best_f1_score:
                best_f1_score = result_data["f1_score"]
                best_model_name = name

        if best_model_name:
            best_model = self.results[best_model_name]["model"]
            joblib.dump(best_model, f"{path}/best_model.pkl")
            print(f"🏆 En iyi model '{best_model_name}' (F1 Score: {best_f1_score:.4f}), 'best_model.pkl' olarak kaydedildi.")
            
        print(f"💾 {len(self.models)} adet model '{path}' dizinine kaydedildi.")