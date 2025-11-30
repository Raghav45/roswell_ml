from flask import Flask, request, jsonify
import json

# -----------------------------
# 1. Load knowledge base
# -----------------------------

with open("mdd_gmc_kb.json", "r") as f:
    data = json.load(f)

kb = data["kb"]  # illnesses + symptoms
ALL_SYMPTOMS = data["all_symptoms"]

# Precompute: illness → list of symptom names
illness_symptom_map = {
    illness: [entry["name"].lower() for entry in illness_data["symptoms"]]
    for illness, illness_data in kb.items()
}

app = Flask(__name__)

# -----------------------------
# 2. Helper Functions
# -----------------------------

def clean_key(key: str) -> str:
    """
    Frontend keys look like:
      'Endocrine & Metabolic (Thyroid / Diabetes)-fatigue'
    We only want the last part: 'fatigue'
    """
    return key.split("-")[-1].strip().lower()


def get_positive_symptoms(answers: dict):
    """
    Given:
      answers = { "Section-symptom": true/false }
    Return:
      - list of cleaned symptom names
    """
    positive_clean = [
        clean_key(k) for k, v in answers.items() if v
    ]
    return positive_clean


# -----------------------------
# 3. Diagnosis Engine (NEW)
# -----------------------------
def diagnose(positive_symptoms):
    """
    Rule-based diagnosis using precise symptom filtering.
    Score = number of matched symptoms for each illness.
    Returns illnesses ranked by score.
    """

    results = {}

    for illness, symptoms in illness_symptom_map.items():

        # TRUE FIX: filter by illness-specific symptom list
        matches = [s for s in positive_symptoms if s in symptoms]

        results[illness] = {
            "score": len(matches),
            "matches": matches,
            "illness_symptoms": symptoms
        }

    # Sort descending by score
    ranked = sorted(
        results.items(),
        key=lambda x: x[1]["score"],
        reverse=True
    )

    return ranked  # list of (illness, info)


# -----------------------------
# 4. Main Endpoint
# -----------------------------

@app.route("/ros", methods=["POST"])
def receive_ros():
    data = request.get_json() or {}

    answers = data.get("answers", {})

    # 1. Extract symptoms
    positive_symptoms = get_positive_symptoms(answers)

    # 2. Run new diagnosis engine
    ranked = diagnose(positive_symptoms)

    print("\n===== FINAL SCORES =====")
    for illness, info in ranked:
        print(f"{illness}: {info['score']/5}")
    print("========================\n")

    # Pick the top diagnosis
    best_illness, info = ranked[0]
    response = {
        "predicted": best_illness,
        "positive_symptoms": positive_symptoms,
        "illness_specific_symptoms": info["matches"],
        "ranking": [
            {
                "illness": illness,
                "score": info["score"],
                "matched_symptoms": info["matches"]
            }
            for illness, info in ranked
        ]
    }

    return jsonify(response)


# -----------------------------
# 5. Run server
# -----------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
