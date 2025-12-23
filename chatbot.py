import gradio as gr
import pandas as pd
import numpy as np
from joblib import load

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ----------------------------------
# Load symptoms
# ----------------------------------
def load_symptom_columns():
    df = pd.read_csv("./dataset/training_data.csv")
    return list(df.columns[:-2])


SYMPTOMS = load_symptom_columns()
SYMPTOM_PHRASES = [s.replace("_", " ") for s in SYMPTOMS]


# ----------------------------------
# NLP Vectorizer
# ----------------------------------
vectorizer = TfidfVectorizer(ngram_range=(1, 3))
symptom_vectors = vectorizer.fit_transform(SYMPTOM_PHRASES)


def extract_symptoms_nlp(user_text, top_k=3, min_score=0.35):
    """
    Conservative symptom extraction:
    - strong semantic matches only
    - limited to top_k
    """
    user_text = user_text.lower()

    user_vec = vectorizer.transform([user_text])
    similarities = cosine_similarity(user_vec, symptom_vectors)[0]

    scored = list(zip(SYMPTOMS, similarities))
    scored.sort(key=lambda x: x[1], reverse=True)

    detected = [
        symptom for symptom, score in scored[:top_k]
        if score >= min_score
    ]

    # Strong exact phrase fallback (safe)
    for symptom in SYMPTOMS:
        phrase = symptom.replace("_", " ").lower()
        if phrase in user_text and symptom not in detected:
            detected.append(symptom)

    return detected[:top_k]


# ----------------------------------
# Load model
# ----------------------------------
model = load("./saved_model/random_forest.joblib")


# ----------------------------------
# Chatbot logic
# ----------------------------------
def chatbot_response(user_message, history):
    detected_symptoms = extract_symptoms_nlp(user_message)

    # -------- Normalize mutually exclusive symptoms --------
    if "high_fever" in detected_symptoms and "mild_fever" in detected_symptoms:
        detected_symptoms.remove("mild_fever")

    # -------- Final sanity pruning --------
    # Limit max symptoms to avoid noise
    if len(detected_symptoms) > 3:
        detected_symptoms = detected_symptoms[:3]

    # Information sufficiency
    if len(detected_symptoms) < 2:
        return (
            f"🩺 **Detected Symptoms:** {', '.join(detected_symptoms) if detected_symptoms else 'None'}\n\n"
            "ℹ️ I need more symptoms to make a reliable prediction.\n"
            "Please mention at least 2–3 symptoms."
        )

    # Prepare input for model
    input_data = np.zeros(len(SYMPTOMS))
    for s in detected_symptoms:
        input_data[SYMPTOMS.index(s)] = 1

    input_df = pd.DataFrame([input_data], columns=SYMPTOMS)

    # Prediction + confidence
    probs = model.predict_proba(input_df)[0]
    idx = np.argmax(probs)
    prediction = model.classes_[idx]
    confidence = probs[idx]

    warning = ""
    if confidence < 0.50:
        warning = "\n⚠️ **Low confidence prediction**. Consider providing more symptoms."

    return (
        f"🩺 **Detected Symptoms:** {', '.join(detected_symptoms)}\n\n"
        f"🧠 **Predicted Disease:** {prediction}\n"
        f"📊 **Confidence:** {confidence * 100:.1f}%"
        f"{warning}\n\n"
        "⚠️ This is an educational prediction. Please consult a doctor."
    )


# ----------------------------------
# Gradio UI
# ----------------------------------
demo = gr.ChatInterface(
    chatbot_response,
    title="AI-Based Disease Prediction Chatbot 🧠🩺",
    description="Describe your symptoms in natural language.",
)

if __name__ == "__main__":
    demo.launch()
