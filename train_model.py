import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

# --- Load the knowledge base (symptoms & disease info) ---
with open("mdd_gmc_kb.json") as f:
    store = json.load(f)

kb = store["kb"]
all_symptoms = store["all_symptoms"]

# --- Synthetic patient generator ---
rng = np.random.default_rng(42)

def sample_patient(disease, kb, all_symptoms,
                   p_core=0.8, p_overlap=0.6, p_noise=0.05):
    """
    Simulate a patient given a disease profile.
    p_core = probability of including specific (non-overlap) symptoms
    p_overlap = probability of including overlapping symptoms
    p_noise = probability of adding unrelated symptoms
    """
    x = {s: 0 for s in all_symptoms}

    # Core + overlapping symptoms
    for s in kb[disease]["symptoms"]:
        if s["overlaps_mdd"]:
            if rng.random() < p_overlap:
                x[s["name"]] = 1
        else:
            if rng.random() < p_core:
                x[s["name"]] = 1

    # Random unrelated noise symptoms
    for other in all_symptoms:
        if other not in {s["name"] for s in kb[disease]["symptoms"]}:
            if rng.random() < p_noise:
                x[other] = 1

    return x

def make_dataset(kb, all_symptoms, n_per_disease=300):
    """Generate a full synthetic dataset for all diseases."""
    rows, labels = [], []
    for disease in kb:
        for _ in range(n_per_disease):
            rows.append(sample_patient(disease, kb, all_symptoms))
            labels.append(disease)
    X = pd.DataFrame(rows)[all_symptoms]
    y = pd.Series(labels, name="diagnosis")
    return X, y

# --- Create dataset ---
X, y = make_dataset(kb, all_symptoms, n_per_disease=300)

# --- Split into train/test ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)

# --- Train the model ---
clf = LogisticRegression(max_iter=200, multi_class="multinomial")
clf.fit(X_train, y_train)

# --- Evaluate ---
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# --- Save trained model bundle ---
bundle = {
    "model": clf,
    "symptoms": all_symptoms,
    "labels": sorted(y.unique())
}
joblib.dump(bundle, "dx_model.pkl")

print("\nModel saved as dx_model.pkl")
