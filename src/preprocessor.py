import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import numpy as np

class DataPreprocessor:
    def __init__(self, df: pd.DataFrame = None):
        if df is not None:
            self.raw_data = df
        else:
            self.raw_data = None
        self.encoders = {} # Encoderları saklar
        self.scaler = StandardScaler()
        self.X_columns = None


    def clean_and_split(self):
        """Tansiyonu ayırır, boşlukları doldurur, encode eder."""
        df = self.raw_data.copy()

        # 1. Clean
        df['Sleep Disorder'] = df['Sleep Disorder'].fillna('None')
        df[['Systolic', 'Diastolic']] = df['Blood Pressure'].str.split('/', expand=True).astype(int)
        df = df.drop(['Blood Pressure', 'Person ID'], axis=1, errors='ignore')

        # 2. Encode (Mapping)
        target_encoder = LabelEncoder()
        df['Sleep Disorder'] = target_encoder.fit_transform(df['Sleep Disorder'])
        self.encoders['Sleep Disorder'] = target_encoder


        cat_cols = df.select_dtypes(include=['object']).columns
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.encoders[col] = le

        # 3. Split
        X = df.drop('Sleep Disorder', axis=1)
        y = df['Sleep Disorder']
        self.X_columns = X.columns

        # Train/Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # 4. Scale
        self.scaler.fit(X_train)
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        return X_train_scaled, X_test_scaled, y_train, y_test

    def transform(self, df_input: pd.DataFrame):
        """Transforms a single row or a dataframe for prediction."""
        df = df_input.copy()

        # Apply the same transformations as in clean_and_split
        df[['Systolic', 'Diastolic']] = df['Blood Pressure'].str.split('/', expand=True).astype(int)
        df = df.drop(['Blood Pressure'], axis=1, errors='ignore')

        # Encode categorical columns
        for col, encoder in self.encoders.items():
            if col in df.columns and col != 'Sleep Disorder':
                # Handle unseen labels by mapping them to a new 'Unknown' category
                known_classes = list(encoder.classes_)
                df[col] = df[col].apply(lambda x: x if x in known_classes else 'Unknown')
                if 'Unknown' not in encoder.classes_:
                    encoder.classes_ = np.append(encoder.classes_, 'Unknown')
                
                df[col] = encoder.transform(df[col])

        # Reorder columns to match training data
        df = df.reindex(columns=self.X_columns, fill_value=0)

        # Scale the data
        scaled_data = self.scaler.transform(df)

        return scaled_data

    def save(self, filepath):
        """Saves the preprocessor object."""
        joblib.dump(self, filepath)

    @staticmethod
    def load(filepath):
        """Loads a preprocessor object."""
        return joblib.load(filepath)