"""
train_model.py
Generates a synthetic-but-realistic student performance dataset and trains
a Linear Regression model to predict final marks. Saves:
  - model/model.pkl      -> trained sklearn Pipeline (scaler + LinearRegression)
  - model/metrics.json   -> R2 / MAE + feature coefficients for the dashboard
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RNG = np.random.default_rng(42)
N = 1200

study_hours = np.clip(RNG.normal(4.5, 2.2, N), 0, 12)
attendance = np.clip(RNG.normal(78, 14, N), 30, 100)
previous_marks = np.clip(RNG.normal(65, 15, N), 20, 100)
assignment_score = np.clip(RNG.normal(6.5, 2.0, N), 0, 10)

noise = RNG.normal(0, 4.5, N)

final_marks = (
    2.6 * study_hours
    + 0.32 * attendance
    + 0.38 * previous_marks
    + 3.1 * assignment_score
    + noise
    - 15
)
final_marks = np.clip(final_marks, 0, 100)

df = pd.DataFrame({
    "Study_Hours": study_hours,
    "Attendance": attendance,
    "Previous_Marks": previous_marks,
    "Assignment_Score": assignment_score,
    "Final_Marks": final_marks,
})

X = df[["Study_Hours", "Attendance", "Previous_Marks", "Assignment_Score"]]
y = df["Final_Marks"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression()),
])
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
r2 = round(r2_score(y_test, y_pred), 4)
mae = round(mean_absolute_error(y_test, y_pred), 2)

# Feature "impact" for the UI: standardized coefficients so they're comparable
lr = pipeline.named_steps["model"]
coefs = dict(zip(X.columns, lr.coef_))

os.makedirs("model", exist_ok=True)
joblib.dump(pipeline, "model/model.pkl")

with open("model/metrics.json", "w") as f:
    json.dump({
        "r2_score": r2,
        "mae": mae,
        "n_samples": N,
        "coefficients": {k: round(v, 3) for k, v in coefs.items()},
        "intercept": round(float(lr.intercept_), 3),
    }, f, indent=2)

print(f"Model trained. R2={r2}  MAE={mae}")
print("Saved model/model.pkl and model/metrics.json")