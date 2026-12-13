
import sys
import joblib
from pathlib import Path

from flask import Flask, render_template, request, jsonify

# --------------------------------------------------
# 1. PROJECT PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
MODEL_PATH = BASE_DIR / "models" / "best_message_classifier.pkl"

# Add src folder to Python import path
sys.path.insert(0, str(SRC_DIR))

from rag_assistant import RAGAssistant


# --------------------------------------------------
# 2. INITIALIZE FLASK APPLICATION
# --------------------------------------------------

app = Flask(__name__)

print("\n====================================")
print("       AI/ML INTERN PROJECT")
print("====================================")

# Initialize RAG assistant
print("\nInitializing RAG Assistant...")
rag_assistant = RAGAssistant()

# Load trained ML classifier using joblib
print("\nLoading ML Classifier...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Classifier model not found: {MODEL_PATH}"
    )

classifier_bundle = joblib.load(MODEL_PATH)

classifier = classifier_bundle["model"]
label_encoder = classifier_bundle["label_encoder"]

print("ML Classifier loaded successfully!")
print("Selected Model:", classifier_bundle.get("model_name", "Unknown"))

print("\nAll components initialized successfully!")


# --------------------------------------------------
# 3. HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# 4. RAG ASSISTANT PAGE
# --------------------------------------------------

@app.route("/assistant")
def assistant_page():
    return render_template("assistant.html")


# --------------------------------------------------
# 5. RAG QUESTION-ANSWERING API
# --------------------------------------------------

@app.route("/ask", methods=["POST"])
def ask_question():

    try:
        data = request.get_json(silent=True) or {}

        question = data.get("question", "").strip()

        if not question:
            return jsonify({
                "error": "Please enter a question."
            }), 400

        # Get answer and source documents
        answer, sources = rag_assistant.ask(question)

        return jsonify({
            "answer": answer,
            "sources": sources
        })

    except Exception as error:

        app.logger.exception("RAG request failed")

        return jsonify({
            "error": str(error)
        }), 500


# --------------------------------------------------
# 6. CLASSIFIER PAGE
# --------------------------------------------------

@app.route("/classifier")
def classifier_page():
    return render_template("classifier.html")


# --------------------------------------------------
# 7. MESSAGE CLASSIFICATION API
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict_message():

    try:
        data = request.get_json(silent=True) or {}

        message = data.get("message", "").strip()

        if not message:
            return jsonify({
                "error": "Please enter a message."
            }), 400

        # Predict encoded category
        prediction = classifier.predict([message])

        # Convert encoded category into original team label
        predicted_team = label_encoder.inverse_transform(
            prediction
        )[0]

        return jsonify({
            "message": message,
            "predicted_team": predicted_team
        })

    except Exception as error:

        app.logger.exception("Classification request failed")

        return jsonify({
            "error": str(error)
        }), 500


# --------------------------------------------------
# 8. HEALTH CHECK API
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health_check():

    return jsonify({
        "status": "success",
        "application": "AI/ML Intern Assignment",
        "rag_assistant": "ready",
        "classifier": "ready"
    })


# --------------------------------------------------
# 9. RUN FLASK SERVER
# --------------------------------------------------

if __name__ == "__main__":

    print("\nStarting Flask Server...")
    print("Open: http://127.0.0.1:5000")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
