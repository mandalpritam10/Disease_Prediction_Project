# ===============================
# Disease Prediction - Inference
# ===============================

import pandas as pd
import numpy as np
from joblib import load


# Load column names directly from training data
def load_symptom_columns():
    df = pd.read_csv("./dataset/training_data.csv")
    # Drop last two columns (prognosis & unnamed)
    symptom_columns = df.columns[:-2]
    return list(symptom_columns)


SYMPTOMS = load_symptom_columns()


def predict_disease(selected_symptoms):
    # Create empty input with all zeros
    input_data = np.zeros(len(SYMPTOMS))

    # Set selected symptoms to 1
    for symptom in selected_symptoms:
        if symptom in SYMPTOMS:
            input_data[SYMPTOMS.index(symptom)] = 1

    # Create dataframe with EXACT same columns
    input_df = pd.DataFrame([input_data], columns=SYMPTOMS)

    # Load trained model
    model = load("./saved_model/random_forest.joblib")

    # Predict disease
    prediction = model.predict(input_df)
    return prediction[0]


if __name__ == "__main__":
    user_symptoms = [
        "chills",
        "high_fever",
        "sweating",
        "headache",
        "nausea"
]

disease = predict_disease(user_symptoms)
print("\nPredicted Disease:", disease)