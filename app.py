from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

NEXT_TOPIC_MAP = {
    "OOP": "Functions",
    "Functions": "Loops",
    "Loops": "File Handling",
    "File Handling": None,

    "Queue": "Stack",
    "Stack": "Arrays",
    "Arrays": "Linked List",
    "Linked List": None,

    "Processes": "Scheduling",
    "Scheduling": "Threads",
    "Threads": None,

    "SQL": "Joins",
    "Joins": "Normalization",
    "Normalization": None,

    "Routing": "OSI Model",
    "OSI Model": "TCP/IP",
    "TCP/IP": None
}

# -------------------------------
# LOAD MODELS
# -------------------------------
kmeans = joblib.load("models/kmeans.pkl")
rf_model = joblib.load("models/random_forest.pkl")
topic_encoder = joblib.load("models/topic_encoder.pkl")

# -------------------------------
# API ROUTE
# -------------------------------
@app.route("/get_learning_path", methods=["POST"])
def get_learning_path():
    data = request.json

    score = data["score"]
    time_spent = data["time_spent"]
    attempts = data["attempts"]
    topic = data["topic"]
    subject = data["subject"]

    
    # -------------------------------
    # 1️⃣ K-MEANS → LEVEL
    # -------------------------------
    X_input = pd.DataFrame([{
        "score": score,
        "time_spent": time_spent,
        "attempts": attempts
    }])
    cluster = kmeans.predict(X_input)[0]

    # IMPORTANT: adjust mapping after testing
    level_map = {0: "Beginner", 1: "Intermediate", 2: "Advanced"}
    level = level_map.get(cluster, "Beginner")

    # -------------------------------
    # 2️⃣ RANDOM FOREST → NEXT TOPIC
    # -------------------------------
    rf_input = pd.DataFrame([{
        "score": score,
        "time_spent": time_spent,
        "attempts": attempts,
        
    }])
    pred = rf_model.predict(rf_input)[0]
    predicted_topic = topic_encoder.inverse_transform([pred])[0]

    # fallback (important)
    next_topic = NEXT_TOPIC_MAP.get(topic, predicted_topic)

    # -------------------------------
    # 3️⃣ RULE + ML COMBINED LOGIC
    # -------------------------------
    if level == "Beginner":
        action = f"""
        • Study {topic} from beginner level  
        • Revise fundamentals  
        • Practice basic questions  
        • Spend more time on this topic  
        """

        difficulty = "Easy"

    elif level == "Intermediate":
        action = f"""
        • Practice more questions on {topic}  
        • Solve medium-level problems  
        • Strengthen concepts  
        """

        difficulty = "Medium"

    else:
        if topic in ["OOP", "Functions", "Loops", "Arrays", "Linked List"]:
            action = f"""
            • Build a project using {topic}  
            • Apply concepts practically  
            """
        else:
            action = f"""
            • Study advanced concepts of {topic}  
            """

        difficulty = "Hard"

    return jsonify({
        "level": level,
        "next_topic": next_topic if next_topic else "No further topics",
        "recommended_action": action,
        "difficulty": difficulty,
        "explanation": f"Student classified as {level} using K-Means and next topic predicted using Random Forest.",
        "plan": [
            f"Day 1: Learn basics of {topic}",
            f"Day 2: Practice questions",
            f"Day 3: Revise mistakes",
            f"Day 4: Work on {NEXT_TOPIC_MAP.get(topic, 'next topic')}",
            "Day 5: Take a quiz",
            "Day 6: Analyze weak areas",
            "Day 7: Revision"
        ]
        
    })

# -------------------------------
# RUN SERVER
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5001)