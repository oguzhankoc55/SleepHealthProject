import pandas as pd
from flask import Flask, request, render_template, abort
import joblib
from src.preprocessor import DataPreprocessor
from sklearn.metrics import confusion_matrix
import numpy as np
import os

# Create flask app
app = Flask(__name__)

# --- Global Variables & Model Loading ---
MODEL_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")
RESULTS_PATH = os.path.join(MODEL_DIR, "model_results.csv")

# Load the model and preprocessor safely
try:
    model = joblib.load(BEST_MODEL_PATH)
    preprocessor = DataPreprocessor.load(PREPROCESSOR_PATH)
except FileNotFoundError as e:
    # If models don't exist, we can't run the app.
    # It's better to fail fast than to run into errors later.
    raise RuntimeError(f"Could not load model/preprocessor. Have you run the training script (`main.py`) first? Error: {e}")

# Prepare model information for display
try:
    model_info = {
        'model_file': os.path.basename(BEST_MODEL_PATH),
        'preprocessor_file': os.path.basename(PREPROCESSOR_PATH),
        'model_type': type(model.named_steps['classifier']).__name__ if hasattr(model, 'named_steps') else type(model).__name__,
        'model_steps': " -> ".join(model.named_steps.keys()) if hasattr(model, 'named_steps') else 'N/A'
    }
except Exception as e:
    model_info = {'error': f"Could not inspect model details: {e}"}

# --- Flask Routes ---

@app.route("/")
def home():
    """Renders the main page with the prediction form."""
    return render_template("index.html", model_info=model_info)

@app.route("/results")
def results():
    """Displays the model comparison results page."""
    try:
        results_df = pd.read_csv(RESULTS_PATH)
        # Convert dataframe to a list of dictionaries for easier rendering
        results_data = results_df.to_dict(orient='records')
        return render_template("results.html", results=results_data, columns=results_df.columns.tolist())
    except FileNotFoundError:
        # If the results file doesn't exist, show a clean error page.
        abort(404, description=f"The model results file was not found at '{RESULTS_PATH}'. Please run the training script.")
    except Exception as e:
        abort(500, description=f"An error occurred while reading the results file: {e}")


@app.route("/dashboard")
def dashboard():
    """Displays the dashboard with model performance, dataset, and recommendations."""
    try:
        # Load model results
        results_df = pd.read_csv(RESULTS_PATH)
        model_names = results_df['Model'].tolist()
        model_scores = results_df['F1 Score'].tolist()

        # Load dataset
        dataset_df = pd.read_csv('data/Sleep_health_and_lifestyle_dataset.csv')
        dataset_columns = dataset_df.columns.tolist()
        # Take a sample to avoid overwhelming the page
        dataset_sample = dataset_df.head(100).values.tolist()

        # Prepare data for new charts
        sleep_disorder_counts = dataset_df['Sleep Disorder'].value_counts()
        sleep_disorder_labels = sleep_disorder_counts.index.tolist()
        sleep_disorder_values = sleep_disorder_counts.values.tolist()

        bins = np.arange(20, 70, 10)
        labels = [f'{i}-{i+9}' for i in bins[:-1]]
        age_binned = pd.cut(dataset_df['Age'], bins=bins, labels=labels, right=False)
        age_counts = age_binned.value_counts().sort_index()
        age_bins = age_counts.index.tolist()
        age_bin_counts = age_counts.values.tolist()

        sleep_duration = dataset_df['Sleep Duration'].tolist()
        quality_of_sleep = dataset_df['Quality of Sleep'].tolist()

        # Load best model to get feature importances
        best_model = joblib.load(BEST_MODEL_PATH)

        # Get feature importances if the model supports it
        feature_importance_available = False
        if hasattr(best_model, 'feature_importances_'):
            feature_importances = best_model.feature_importances_
            feature_names = preprocessor.X_columns
            importances = sorted(zip(feature_names, feature_importances), key=lambda x: x[1], reverse=True)
            feature_names, feature_scores = zip(*importances)
            feature_importance_available = True
        elif hasattr(best_model, 'coef_'):
            feature_importances = best_model.coef_[0]
            feature_names = preprocessor.X_columns
            importances = sorted(zip(feature_names, feature_importances), key=lambda x: x[1], reverse=True)
            feature_names, feature_scores = zip(*importances)
            feature_importance_available = True
        else:
            feature_names, feature_scores = None, None

        # Calculate confusion matrix
        X = preprocessor.transform(dataset_df.drop('Sleep Disorder', axis=1))
        y_true_raw = dataset_df['Sleep Disorder'].fillna('None')
        sleep_disorder_encoder = preprocessor.encoders['Sleep Disorder']
        y_true = sleep_disorder_encoder.transform(y_true_raw)
        y_pred = best_model.predict(X)
        cm = confusion_matrix(y_true, y_pred)
        cm_labels = sleep_disorder_encoder.classes_.tolist()

        # Model descriptions
        model_descriptions = {
            "RandomForest": "Birçok karar ağacını bir araya getirerek daha doğru ve stabil tahminler yapar. Aşırı öğrenmeye (overfitting) eğilimli olabilir.",
            "LogisticReg": "Basit, hızlı ve yorumlanması kolay bir sınıflandırma algoritmasıdır. Doğrusal olarak ayrılabilen verilerde iyi performans gösterir.",
            "GradientBoosting": "Zayıf öğrenicileri (genellikle karar ağaçları) bir araya getirerek güçlü bir model oluşturur. Genellikle yüksek performans gösterir ancak ayarlanması zor olabilir.",
            "DecisionTree": "Veriyi özelliklere göre bölerek karar kuralları oluşturur. Anlaşılması ve yorumlanması kolaydır ancak aşırı öğrenmeye eğilimlidir.",
            "SVM": "Veri noktalarını en iyi ayıran bir hiper düzlem bularak sınıflandırma yapar. Yüksek boyutlu uzaylarda etkilidir.",
            "XGBoost": "Gradient Boosting'in optimize edilmiş bir versiyonudur. Hız ve performans açısından genellikle en iyi sonuçları verir.",
            "LightGBM": "XGBoost gibi bir diğer hızlı ve verimli gradient boosting kütüphanesidir. Özellikle büyük veri setlerinde çok hızlı çalışır."
        }

        return render_template("dashboard.html",
                               model_names=model_names,
                               model_scores=model_scores,
                               dataset_columns=dataset_columns,
                               dataset_sample=dataset_sample,
                               sleep_disorder_labels=sleep_disorder_labels,
                               sleep_disorder_values=sleep_disorder_values,
                               age_bins=age_bins,
                               age_bin_counts=age_bin_counts,
                               sleep_duration=sleep_duration,
                               quality_of_sleep=quality_of_sleep,
                               feature_names=feature_names,
                               feature_scores=feature_scores,
                               confusion_matrix=cm.tolist(),
                               cm_labels=cm_labels,
                               model_descriptions=model_descriptions,
                               feature_importance_available=feature_importance_available
                               )
    except FileNotFoundError as e:
        abort(404, description=f"A required file was not found: {e}. Please ensure the training script has been run and the dataset exists.")
    except Exception as e:
        abort(500, description=f"An error occurred while creating the dashboard: {e}")

@app.route("/predict", methods=["POST"])

def predict():
    """Handles the prediction request from the form."""
    try:
        form_data = request.form.to_dict()
        
        # Create a DataFrame from the form data
        input_df = pd.DataFrame([form_data])

        # Data validation and transformation
        # The preprocessor now handles all of this, so we just pass the DataFrame
        processed_data = preprocessor.transform(input_df)
        
        # Make prediction
        prediction_probabilities = model.predict_proba(processed_data)
        
        # Get the encoder for the target variable to decode predictions
        sleep_disorder_encoder = preprocessor.encoders['Sleep Disorder']
        
        # Create a sorted list of prediction results
        probabilities = sorted([
            {
                'class_name': class_name,
                'probability': prob * 100
            }
            for class_name, prob in zip(sleep_disorder_encoder.classes_, prediction_probabilities[0])
        ], key=lambda x: x['probability'], reverse=True)
        
        return render_template("index.html", predictions=probabilities, model_info=model_info, form_data=form_data)

    except (ValueError, KeyError, TypeError) as e:
        # Handle cases where form data is missing or in the wrong format
        error_message = f"An error occurred with the input data: {e}. Please check the form and try again."
        return render_template("index.html", prediction_error=error_message, model_info=model_info), 400
    except Exception as e:
        # Generic error handler for unexpected issues
        error_message = f"An unexpected error occurred: {e}"
        return render_template("index.html", prediction_error=error_message, model_info=model_info), 500


if __name__ == "__main__":
    app.run(debug=True)
