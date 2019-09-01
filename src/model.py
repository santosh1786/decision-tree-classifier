"""Model training and evaluation for UCI dataset classification."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import joblib


MODELS = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "DecisionTreeClassifier": DecisionTreeClassifier(random_state=42),
    "RandomForestClassifier": RandomForestClassifier(n_estimators=100, random_state=42),
    "GradientBoostingClassifier": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "SVC": SVC(kernel="rbf", probability=True, random_state=42),
}


class ModelTrainer:
    """Train and evaluate classification models."""

    def __init__(self, model_name: str = "DecisionTreeClassifier"):
        if model_name in MODELS:
            self.model = MODELS[model_name]
        else:
            self.model = MODELS["RandomForestClassifier"]
        self.model_name = model_name

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self

    def evaluate(self, X_test, y_test) -> dict:
        y_pred = self.model.predict(X_test)
        results = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted"),
            "recall": recall_score(y_test, y_pred, average="weighted"),
            "f1": f1_score(y_test, y_pred, average="weighted"),
            "report": classification_report(y_test, y_pred),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
        }
        return results

    def save_model(self, filepath: str):
        joblib.dump(self.model, filepath)

    def load_model(self, filepath: str):
        self.model = joblib.load(filepath)
        return self
