import json
import os
import uuid
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, session

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-me")

MODEL_PATH = os.path.join("model", "model.pkl")
METRICS_PATH = os.path.join("model", "metrics.json")

model = joblib.load(MODEL_PATH)

with open(METRICS_PATH) as f:
    METRICS = json.load(f)

FEATURE_ORDER = ["Study_Hours", "Attendance", "Previous_Marks", "Assignment_Score"]

FEATURE_LIMITS = {
    "Study_Hours": (0, 12),
    "Attendance": (0, 100),
    "Previous_Marks": (0, 100),
    "Assignment_Score": (0, 10),
}


def grade_for(marks: float) -> dict:
    bands = [
        (90, "A+", "#16a34a", "Outstanding"),
        (80, "A", "#22c55e", "Excellent"),
        (70, "B", "#3b82f6", "Good"),
        (60, "C", "#eab308", "Satisfactory"),
        (50, "D", "#f97316", "Needs Improvement"),
        (0, "Fail", "#dc2626", "At Risk"),
    ]
    for threshold, label, color, remark in bands:
        if marks >= threshold:
            return {"grade": label, "color": color, "remark": remark}
    return {"grade": "Fail", "color": "#dc2626", "remark": "At Risk"}


def build_insights(values: dict, prediction: float) -> list:
    """Rule-based coaching tips derived from the model's own coefficients,
    so advice is consistent with what actually moves the prediction."""
    coefs = METRICS["coefficients"]
    insights = []

    if values["Study_Hours"] < 3:
        gain = round(coefs["Study_Hours"] * 2, 1)
        insights.append({
            "icon": "clock",
            "text": f"Adding ~2 more study hours/day could raise your predicted "
                    f"marks by roughly {gain} points."
        })
    if values["Attendance"] < 75:
        gain = round(coefs["Attendance"] * 10, 1)
        insights.append({
            "icon": "calendar",
            "text": f"Attendance is below 75%. Raising it by 10 points could add "
                    f"about {gain} points to your score."
        })
    if values["Assignment_Score"] < 6:
        gain = round(coefs["Assignment_Score"] * 2, 1)
        insights.append({
            "icon": "pencil",
            "text": f"Improving assignment quality by 2 points is worth roughly "
                    f"{gain} points on your final prediction."
        })
    if values["Previous_Marks"] < 50:
        insights.append({
            "icon": "book",
            "text": "Past performance is a strong driver here — revisiting "
                    "fundamentals could compound with other improvements."
        })
    if not insights:
        insights.append({
            "icon": "star",
            "text": "Your inputs are strong across the board. Stay consistent "
                    "to protect this trajectory."
        })
    return insights


def predict_from_values(values: dict) -> dict:
    student = pd.DataFrame([{k: values[k] for k in FEATURE_ORDER}])
    raw_pred = float(model.predict(student)[0])
    prediction = round(max(0, min(100, raw_pred)), 2)
    g = grade_for(prediction)

    # Normalized 0-1 values for the radar chart
    radar = {
        k: round((values[k] - FEATURE_LIMITS[k][0]) /
                  (FEATURE_LIMITS[k][1] - FEATURE_LIMITS[k][0]), 3)
        for k in FEATURE_ORDER
    }

    return {
        "prediction": prediction,
        "grade": g["grade"],
        "grade_color": g["color"],
        "remark": g["remark"],
        "radar": radar,
        "insights": build_insights(values, prediction),
        "inputs": values,
        "timestamp": datetime.now().strftime("%b %d, %I:%M %p"),
        "id": uuid.uuid4().hex[:8],
    }


def parse_and_validate(form) -> tuple[dict, list]:
    errors = []
    values = {}
    field_map = {
        "study_hours": "Study_Hours",
        "attendance": "Attendance",
        "previous_marks": "Previous_Marks",
        "assignment_score": "Assignment_Score",
    }
    for form_key, feature in field_map.items():
        raw = form.get(form_key, "")
        try:
            val = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{feature.replace('_', ' ')} must be a number.")
            continue
        lo, hi = FEATURE_LIMITS[feature]
        if val < lo or val > hi:
            errors.append(f"{feature.replace('_', ' ')} must be between {lo} and {hi}.")
            continue
        values[feature] = val
    return values, errors


@app.route('/')
def home():
    return render_template('index.html', metrics=METRICS)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    payload = request.get_json(silent=True) or request.form
    values, errors = parse_and_validate(payload)
    if errors:
        return jsonify({"ok": False, "errors": errors}), 400

    result = predict_from_values(values)

    history = session.get("history", [])
    history.insert(0, result)
    session["history"] = history[:8]

    return jsonify({"ok": True, **result})


@app.route('/api/history', methods=['GET'])
def api_history():
    return jsonify({"ok": True, "history": session.get("history", [])})


@app.route('/api/history/clear', methods=['POST'])
def api_history_clear():
    session["history"] = []
    return jsonify({"ok": True})


@app.route('/api/model-info', methods=['GET'])
def api_model_info():
    return jsonify({"ok": True, **METRICS})


# Kept for no-JS fallback (progressive enhancement)
@app.route('/predict', methods=['POST'])
def predict():
    values, errors = parse_and_validate(request.form)
    if errors:
        return render_template('index.html', metrics=METRICS, errors=errors)

    result = predict_from_values(values)
    history = session.get("history", [])
    history.insert(0, result)
    session["history"] = history[:8]

    return render_template('index.html', metrics=METRICS, result=result,
                            history=session["history"])


if __name__ == "__main__":
    app.run(debug=True)