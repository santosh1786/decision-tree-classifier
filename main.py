"""Main script for UCI dataset classification pipeline."""

from src.preprocess import DataPreprocessor
from src.model import ModelTrainer
from src.evaluate import plot_confusion_matrix, plot_feature_importance


def main(data_path: str = "data/dataset.csv"):
    print("=== Decision Tree Classifier ===")

    preprocessor = DataPreprocessor(target_col="class")
    df = preprocessor.load_and_clean(data_path)
    print(f"Dataset shape: {df.shape}")

    X_train, X_test, y_train, y_test = preprocessor.prepare_features(df)
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

    trainer = ModelTrainer("DecisionTreeClassifier")
    trainer.train(X_train, y_train)
    results = trainer.evaluate(X_test, y_test)

    print(f"\nAccuracy: {results['accuracy']:.4f}")
    print(f"F1 Score: {results['f1']:.4f}")
    print(f"\n{results['report']}")

    plot_confusion_matrix(results["confusion_matrix"], save_path="output/confusion_matrix.png")
    plot_feature_importance(trainer.model, X_train.columns.tolist(), save_path="output/feature_importance.png")
    trainer.save_model("output/model.joblib")
    print("\nModel and visualizations saved to output/")


if __name__ == "__main__":
    main()
