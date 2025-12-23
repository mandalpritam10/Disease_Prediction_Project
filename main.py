# ===============================
# Disease Prediction - Main File
# ===============================

import yaml
import pandas as pd
from joblib import dump
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ML Models
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

import seaborn as sn
import matplotlib.pyplot as plt


class DiseasePrediction:

    def __init__(self, model_name):
        # Load configuration
        with open("config.yaml", "r") as file:
            self.config = yaml.safe_load(file)

        self.verbose = self.config["verbose"]
        self.model_name = model_name
        self.model_save_path = self.config["model_save_path"]

        # Load datasets
        self.train_features, self.train_labels, self.train_df = self.load_train_data()
        self.test_features, self.test_labels, self.test_df = self.load_test_data()

        # Feature correlation (saved as image)
        self.feature_correlation(self.train_df)

    def load_train_data(self):
        df = pd.read_csv(self.config["dataset"]["training_data_path"])
        X = df.iloc[:, :-2]
        y = df["prognosis"]

        if self.verbose:
            print("Training data shape:", df.shape)

        return X, y, df

    def load_test_data(self):
        df = pd.read_csv(self.config["dataset"]["test_data_path"])
        X = df.iloc[:, :-1]
        y = df["prognosis"]

        if self.verbose:
            print("Test data shape:", df.shape)

        return X, y, df

    def feature_correlation(self, df):
        # Remove target column (prognosis) before correlation
        symptom_df = df.drop("prognosis", axis=1)

        corr = symptom_df.corr()
        sn.heatmap(corr, cmap="YlGnBu")
        plt.title("Feature Correlation")
        plt.tight_layout()
        plt.savefig("feature_correlation.png")


    def select_model(self):
        if self.model_name == "naive_bayes":
            return MultinomialNB()

        elif self.model_name == "decision_tree":
            return DecisionTreeClassifier(
                criterion=self.config["model"]["decision_tree"]["criterion"]
            )

        elif self.model_name == "random_forest":
            return RandomForestClassifier(
                n_estimators=self.config["model"]["random_forest"]["n_estimators"]
            )

        elif self.model_name == "gradient_boost":
            return GradientBoostingClassifier(
                n_estimators=self.config["model"]["gradient_boost"]["n_estimators"]
            )

    def train(self):
        X_train, X_val, y_train, y_val = train_test_split(
            self.train_features,
            self.train_labels,
            test_size=self.config["dataset"]["validation_size"],
            random_state=self.config["random_state"]
        )

        model = self.select_model()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)

        print("\nValidation Accuracy:", accuracy_score(y_val, y_pred))
        print("\nConfusion Matrix:\n", confusion_matrix(y_val, y_pred))
        print("\nClassification Report:\n", classification_report(y_val, y_pred))

        # Cross-validation
        scores = cross_val_score(model, X_val, y_val, cv=3)
        print("Cross Validation Scores:", scores)

        # Save model
        dump(model, self.model_save_path + self.model_name + ".joblib")
        print(f"\nModel saved at {self.model_save_path}{self.model_name}.joblib")


if __name__ == "__main__":
    # Choose model
    MODEL_NAME = "random_forest"

    dp = DiseasePrediction(MODEL_NAME)
    dp.train()
