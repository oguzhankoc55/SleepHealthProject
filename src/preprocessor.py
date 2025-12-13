import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline # Added Pipeline import
import joblib
import numpy as np

class DataPreprocessor:
    numerical_features = ['Age', 'Sleep Duration', 'Physical Activity Level', 'Heart Rate', 'Daily Steps', 'Quality of Sleep', 'Stress Level', 'Systolic', 'Diastolic']
    ordinal_features = ['Age Group', 'BMI Category']
    nominal_features = ['Gender', 'Occupation']

    def __init__(self, df: pd.DataFrame = None):
        """DataPreprocessor sınıfını başlatır."""
        if df is not None:
            self.raw_data = df
        else:
            self.raw_data = None
        self.X_columns = None
        
        self.age_group_order = ['20-30', '31-40', '41-50', '51-60', '61-70']
        self.bmi_category_order = ['Normal', 'Overweight', 'Obese'] 

        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        ordinal_transformer = Pipeline(steps=[
            ('ordinal_encoder', OrdinalEncoder(
                categories=[self.age_group_order, self.bmi_category_order],
                handle_unknown='use_encoded_value', unknown_value=-1
            ))
        ])
        
        nominal_transformer = Pipeline(steps=[
            ('onehot_encoder', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        self.preprocessor_pipeline = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.numerical_features),
                ('ord', ordinal_transformer, self.ordinal_features),
                ('nom', nominal_transformer, self.nominal_features)
            ],
            remainder='drop'
        )


    def clean_and_split(self):
        """Ham veriyi temizler, yeni özellikler türetir, hedef değişkeni kodlar ve eğitim/test setlerine ayırır."""
        df = self.raw_data.copy()

        original_numerical_cols = ['Age', 'Sleep Duration', 'Physical Activity Level', 'Heart Rate', 'Daily Steps', 'Quality of Sleep', 'Stress Level']
        for col in original_numerical_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        df['Sleep Disorder'] = df['Sleep Disorder'].fillna('Uyku Bozukluğu Yok')
        df[['Systolic', 'Diastolic']] = df['Blood Pressure'].str.split('/', expand=True).astype(int)
        df['BMI Category'] = df['BMI Category'].replace('Normal Weight', 'Normal')
        df = df.drop(['Blood Pressure', 'Person ID'], axis=1, errors='ignore')

        bins = [20, 30, 40, 50, 60, 70]
        labels = ['20-30', '31-40', '41-50', '51-60', '61-70']
        df['Age Group'] = pd.cut(df['Age'], bins=bins, labels=labels, right=False)
        df['Age Group'] = df['Age Group'].astype(str)

        target_encoder = LabelEncoder()
        df['Sleep Disorder'] = target_encoder.fit_transform(df['Sleep Disorder'])
        self.target_encoder = target_encoder

        X = df.drop('Sleep Disorder', axis=1)
        y = df['Sleep Disorder']

        X_train_df, X_test_df, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_train_processed_np = self.preprocessor_pipeline.fit_transform(X_train_df)
        X_test_processed_np = self.preprocessor_pipeline.transform(X_test_df)

        self.X_columns = self.preprocessor_pipeline.get_feature_names_out()

        X_train_processed = pd.DataFrame(X_train_processed_np, columns=self.X_columns, index=X_train_df.index)
        X_test_processed = pd.DataFrame(X_test_processed_np, columns=self.X_columns, index=X_test_df.index)

        return X_train_processed, X_test_processed, y_train, y_test
    def transform(self, df_input: pd.DataFrame):
        """Tahmin için gelen yeni veriyi, eğitilmiş pipeline'ı kullanarak dönüştürür."""
        df = df_input.copy()
        
        original_numerical_cols = ['Age', 'Sleep Duration', 'Physical Activity Level', 'Heart Rate', 'Daily Steps', 'Quality of Sleep', 'Stress Level']
        for col in original_numerical_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        bins = [20, 30, 40, 50, 60, 70]
        labels = ['20-30', '31-40', '41-50', '51-60', '61-70']
        df['Age Group'] = pd.cut(df['Age'], bins=bins, labels=labels, right=False)
        df['Age Group'] = df['Age Group'].astype(str)

        df[['Systolic', 'Diastolic']] = df['Blood Pressure'].str.split('/', expand=True).astype(int)
        df['BMI Category'] = df['BMI Category'].replace('Normal Weight', 'Normal')
        df = df.drop(['Blood Pressure'], axis=1, errors='ignore')
        
        processed_data_np = self.preprocessor_pipeline.transform(df)
        
        processed_data = pd.DataFrame(processed_data_np, columns=self.X_columns)

        return processed_data

    def save(self, filepath):
        """Eğitilmiş ön işlemci nesnesini dosyaya kaydeder."""
        joblib.dump(self, filepath)

    @staticmethod
    def load(filepath):
        """Kaydedilmiş bir ön işlemci nesnesini dosyadan yükler."""
        return joblib.load(filepath)