from flask import Flask, request, jsonify
import joblib
import numpy as np
import json

# -----------------------------
# 1. Load model + knowledge base
# -----------------------------

# Trained model bundle
bundle = joblib.load("dx_model.pkl")
clf = bundle["model"]
model_symptoms = bundle["symptoms"]      # ordered list of feature names
labels = bundle["labels"]                # disease classes (not strictly needed but kept)

# Knowledge base with illness -> symptoms
with open("mdd_gmc_kb.json", "r") as f:
    kb = json.load(f)

# kb has structure: {"kb": { illness: {"symptoms": [ { "name": ..., "overlaps_mdd": ... }, ... ] } }, "all_symptoms": [...]}
kb_core = kb["kb"]

# Build: illness_symptom_map = { "Hypothyroidism": ["fatigue", "weight gain", ...], ... }
illness_symptom_map = {
    illness: [entry["name"] for entry in data["symptoms"]]
    for illness, data in kb_core.items()
}

app = Flask(__name__)

# -----------------------------
# 2. Helper functions
# -----------------------------

def clean_key(key: str) -> str:
    """
    Frontend keys look like: 'Endocrine & Metabolic (Thyroid / Diabetes)-fatigue'
    We just want the symptom part: 'fatigue'
    """
    return key.split("-")[-1].strip()

def get_positive_symptoms(answers: dict):
    """
    Given the answers dict from the frontend:
    {
      "Section-symptom": true/false,
      ...
    }
    return:
      - positive_raw: list of keys with True
      - positive_clean: list of cleaned symptom names
    """
    positive_raw = [k for k, v in answers.items() if v]
    positive_clean = [clean_key(k) for k in positive_raw]
    return positive_raw, positive_clean

def resolve_illness_name(predicted_label: str) -> str:
    """
    The model's predicted label should match a key in the KB.
    If there's any casing difference, handle it here.
    """
    for illness in illness_symptom_map.keys():
        if illness.lower() == predicted_label.lower():
            return illness
    # Fallback: return the raw predicted label
    return predicted_label

# -----------------------------
# 3. Main endpoint
# -----------------------------

@app.route("/ros", methods=["POST"])
def receive_ros():
    data = request.get_json() or {}

    email = data.get("email")
    answers = data.get("answers", {})  # dict of { "Section-symptom": bool }

    # 1️⃣ Extract positive symptoms from user answers
    positive_raw, positive_symptoms = get_positive_symptoms(answers)

    # 2️⃣ Build model input vector X from positive symptoms
    #     For each feature in model_symptoms, put 1 if the user has it, else 0
    x = np.array([[1 if s in positive_symptoms else 0 for s in model_symptoms]])

    # 3️⃣ Run model prediction
    probs = clf.predict_proba(x)[0]
    predicted_label = clf.classes_[probs.argmax()]
    #print(dict(zip(labels, probs.tolist())))
    for label, prob in zip(labels, probs.tolist()):
        print(f"{label}: {prob}")

    #print("probs", probs.tolist())
    #print("probs not list:", probs)
    # Map model label to KB illness name (handles minor casing differences)
    resolved_illness = resolve_illness_name(predicted_label)

    # 4️⃣ Retrieve symptoms that correspond to the diagnosed illness
    kb_symptoms_for_illness = illness_symptom_map.get(resolved_illness, [])

    # Intersection: user positive symptoms ∩ illness symptom list
    illness_specific_symptoms = [
        s for s in positive_symptoms if s in kb_symptoms_for_illness
    ]

    # 5️⃣ Build response
    response = {
        "predicted": predicted_label,                 # raw model label
        "resolved_illness": resolved_illness,         # matched to KB key
        "positive_symptoms": positive_symptoms,       # all user "yes" symptoms (cleaned)
        "illness_specific_symptoms": illness_specific_symptoms,  # user "yes" ∩ illness symptom list
        # Optional debug fields (uncomment if you want them):
        # "positive_raw_keys": positive_raw,          # original Section-symptom keys
        # "kb_symptoms_for_illness": kb_symptoms_for_illness,
        # "probs": probs.tolist(),
    }

    return jsonify(response)


# -----------------------------
# 4. Run server
# -----------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
