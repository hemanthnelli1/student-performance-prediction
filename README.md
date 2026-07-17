# The Performance Ledger — Student Performance Prediction

An upgraded version of the original Flask + Linear Regression mini-project, with
a real prediction API, a coaching layer, and a redesigned "academic ledger"
themed UI.

## Setup

```bash
pip install -r requirements.txt
python train_model.py     # generates model/model.pkl + model/metrics.json
python app.py              # runs on http://127.0.0.1:5000
```

## What's new vs. the original

**Backend (`app.py`)**
- `POST /api/predict` — JSON API used by the page via `fetch`, so predicting
  doesn't reload the page.
- Server-side validation with clear per-field range errors (no more crashes
  on bad input).
- **Insight engine** — coaching tips derived directly from the trained
  model's own coefficients, so "add 2 study hours → +X marks" style advice is
  mathematically consistent with the prediction, not made up.
- **Session-based history** — the last 8 predictions in a session are stored
  and exposed via `GET /api/history` / `POST /api/history/clear`.
- `GET /api/model-info` — exposes R², MAE, and standardized coefficients so
  the UI (or any other client) can show model transparency info.
- `train_model.py` — generates a realistic synthetic dataset and trains a
  `StandardScaler + LinearRegression` pipeline, so the project runs
  out-of-the-box without you needing your own dataset.

**Frontend (`templates/index.html`)**
- Full redesign: an "academic ledger" visual identity (serif display type,
  ledger gold accents, ink/parchment palette) instead of the generic
  purple-gradient card.
- Light/dark mode toggle (persisted).
- Inputs are sliders synced to editable numeric fields, so you can drag or
  type.
- Animated circular gauge for predicted marks + a radar chart (Chart.js)
  showing the shape of the four inputs.
- "Margin notes" panel showing the generated coaching insights.
- A ledger-style history list of past predictions in the session.
- All calls go through `fetch`, with a loading state on the submit button
  and inline error handling — no full-page reloads.

## Project structure

```
app.py                 Flask app + JSON API + insight engine
train_model.py          Generates model/model.pkl and model/metrics.json
templates/index.html    Single-page dashboard UI
model/model.pkl          Trained sklearn pipeline (created by train_model.py)
model/metrics.json       R², MAE, coefficients (created by train_model.py)
requirements.txt
```

## Notes

- The dataset in `train_model.py` is synthetic, built to have plausible
  relationships between study hours, attendance, previous marks, assignment
  score, and final marks. Swap in your own CSV and retrain if you have real
  data — just keep the same four feature names.
- `app.secret_key` is a dev placeholder; set a real `SECRET_KEY` environment
  variable before deploying anywhere public, since it signs the session
  cookie that holds prediction history.