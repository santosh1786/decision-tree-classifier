"""Data preprocessing for UCI dataset classification."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


class DataPreprocessor:
    """Handles data loading, cleaning, and feature preparation."""

    def __init__(self, target_col: str = "class"):
        self.target_col = target_col
        self.scaler = StandardScaler()
        self.label_encoders = {}

    def load_and_clean(self, filepath: str) -> pd.DataFrame:
        df = pd.read_csv(filepath)
        df = df.drop_duplicates().dropna(thresh=len(df) * 0.5, axis=1)
        return df

    def encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        cat_cols = df.select_dtypes(include=["object"]).columns
        cat_cols = [c for c in cat_cols if c != self.target_col]
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
        return df

    def prepare_features(self, df: pd.DataFrame, test_size=0.2):
        df = self.encode_categoricals(df)
        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        X_train = pd.DataFrame(
            self.scaler.fit_transform(X_train), columns=X.columns
        )
        X_test = pd.DataFrame(
            self.scaler.transform(X_test), columns=X.columns
        )
        return X_train, X_test, y_train, y_test
