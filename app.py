import pandas as pd
from flask import Flask, request, render_template, abort
import joblib
from src.preprocessor import DataPreprocessor
import numpy as np
import os
import json

app = Flask(__name__)

MODEL_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")
RESULTS_PATH = os.path.join(MODEL_DIR, "model_results.csv")

try:
    model = joblib.load(BEST_MODEL_PATH)
    preprocessor = DataPreprocessor.load(PREPROCESSOR_PATH)
except FileNotFoundError as e:
    raise RuntimeError(f"Could not load model/preprocessor. Have you run the training script (`main.py`) first? Error: {e}")

try:
    model_info = {
        'model_file': os.path.basename(BEST_MODEL_PATH),
        'preprocessor_file': os.path.basename(PREPROCESSOR_PATH),
        'model_type': type(model.named_steps['classifier']).__name__ if hasattr(model, 'named_steps') else type(model).__name__,
        'model_steps': " -> ".join(model.named_steps.keys()) if hasattr(model, 'named_steps') else 'N/A'
    }
except Exception as e:
    model_info = {'error': f"Could not inspect model details: {e}"}

def load_dashboard_data():
    """Uygulama başlangıcında kontrol paneli için gerekli tüm verileri yükler ve işler."""
    try:
        results_df = pd.read_csv(RESULTS_PATH)
        model_names = results_df['Model'].tolist()
        model_scores = results_df['F1 Score'].tolist()

        dataset_df = pd.read_csv('data/Sleep_health_and_lifestyle_dataset.csv')
        dataset_columns = dataset_df.columns.tolist()
        dataset_sample = dataset_df.values.tolist()

        sleep_disorder_series = dataset_df['Sleep Disorder'].fillna('Uyku Bozukluğu Yok')
        sleep_disorder_counts = sleep_disorder_series.value_counts()
        sleep_disorder_labels = sleep_disorder_counts.index.tolist()
        sleep_disorder_values = sleep_disorder_counts.values.tolist()

        bins = np.arange(20, 70, 10)
        labels = [f'{i}-{i+9}' for i in bins[:-1]]
        age_binned = pd.cut(dataset_df['Age'], bins=bins, labels=labels, right=False)
        age_counts = age_binned.value_counts().sort_index()
        age_bins = age_counts.index.tolist()
        age_bin_counts = age_counts.values.tolist()

        stress_level_counts = dataset_df['Stress Level'].value_counts().sort_index()
        stress_level_labels = stress_level_counts.index.tolist()
        stress_level_values = stress_level_counts.values.tolist()

        bmi_counts = dataset_df['BMI Category'].value_counts()
        bmi_labels = bmi_counts.index.tolist()
        bmi_values = bmi_counts.values.tolist()

        scatter_data = [{'x': sd, 'y': qs} for sd, qs in zip(dataset_df['Sleep Duration'], dataset_df['Quality of Sleep'])]

        model_descriptions = {
            "RandomForest": "Birçok karar ağacını bir araya getirerek daha doğru ve stabil tahminler yapar. Aşırı öğrenmeye (overfitting) eğilimli olabilir.",
            "LogisticReg": "Basit, hızlı ve yorumlanması kolay bir sınıflandırma algoritmasıdır. Doğrusal olarak ayrılabilen verilerde iyi performans gösterir.",
            "GradientBoosting": "Zayıf öğrenicileri (genellikle karar ağaçları) bir araya getirerek güçlü bir model oluşturur. Genellikle yüksek performans gösterir ancak ayarlanması zor olabilir.",
            "DecisionTree": "Veriyi özelliklere göre bölerek karar kuralları oluşturur. Anlaşılması ve yorumlanması kolaydır ancak aşırı öğrenmeye eğilimlidir.",
            "SVM": "Veri noktalarını en iyi ayıran bir hiper düzlem bularak sınıflandırma yapar. Yüksek boyutlu uzaylarda etkilidir.",
            "XGBoost": "Gradient Boosting'in optimize edilmiş bir versiyonudur. Hız ve performans açısından genellikle en iyi sonuçları verir.",
            "LightGBM": "XGBoost gibi bir diğer hızlı ve verimli gradient boosting kütüphanesidir. Özellikle büyük veri setlerinde çok hızlı çalışır."
        }

        return {
            "model_names": model_names, "model_scores": model_scores, "dataset_columns": dataset_columns,
            "dataset_sample": dataset_sample, "sleep_disorder_labels": sleep_disorder_labels,
            "sleep_disorder_values": sleep_disorder_values, "age_bins": age_bins, "age_bin_counts": age_bin_counts,
            "stress_level_labels": stress_level_labels, "stress_level_values": stress_level_values,
            "bmi_labels": bmi_labels, "bmi_values": bmi_values, "scatter_data": scatter_data,
            "model_descriptions": model_descriptions
        }
    except (FileNotFoundError, KeyError, IndexError) as e:
        return f"Could not load dashboard data. Have you run the training script (`main.py`) first? Error: {e}"

dashboard_context = load_dashboard_data()

@app.route("/")
def home():
    """Tahmin formunu içeren ana sayfayı oluşturur."""
    return render_template("index.html", model_info=model_info, form_data={})


@app.route("/dashboard")
def dashboard():
    """Model performansını ve veri seti analizlerini gösteren kontrol panelini oluşturur."""
    if isinstance(dashboard_context, str):
        abort(500, description=dashboard_context)
    
    return render_template("dashboard.html", **dashboard_context)

@app.route("/about")
def about():
    """Proje ve model açıklamalarını içeren 'Hakkında' sayfasını oluşturur."""
    if isinstance(dashboard_context, str):
        abort(500, description=dashboard_context)
    
    about_context = {
        "model_descriptions": dashboard_context.get("model_descriptions", {}),
        "model_info": model_info
    }
    return render_template("about.html", **about_context)

@app.route("/predict", methods=["POST"])
def predict():
    """Formdan gelen veriyi alarak uyku bozukluğu tahmini yapar."""
    form_data = request.form.to_dict()
    try:
        systolic = form_data.get('Systolic')
        diastolic = form_data.get('Diastolic')
        if systolic and diastolic:
            form_data['Blood Pressure'] = f"{systolic}/{diastolic}"

        input_df = pd.DataFrame([form_data])

        processed_data = preprocessor.transform(input_df)
        
        prediction_probabilities = model.predict_proba(processed_data)
        
        sleep_disorder_encoder = preprocessor.target_encoder
        
        probabilities = sorted([
            {
                'class_name': class_name,
                'probability': prob * 100
            }
            for class_name, prob in zip(sleep_disorder_encoder.classes_, prediction_probabilities[0])
        ], key=lambda x: x['probability'], reverse=True)
        
        return render_template("index.html", predictions=probabilities, model_info=model_info, form_data=form_data)

    except (ValueError, KeyError, TypeError) as e:
        error_message = f"An error occurred with the input data: {e}. Please check the form and try again."
        return render_template("index.html", prediction_error=error_message, model_info=model_info, form_data=form_data), 400
    except Exception as e:
        error_message = f"An unexpected error occurred: {e}"
        return render_template("index.html", prediction_error=error_message, model_info=model_info, form_data=form_data), 500


if __name__ == "__main__":
    app.run(debug=True)
