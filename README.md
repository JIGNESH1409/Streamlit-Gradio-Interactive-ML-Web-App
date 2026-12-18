# Project 05: Streamlit Interactive ML Web App

An interactive **Streamlit** web application that loads a trained Titanic survival `DecisionTreeClassifier` using `joblib` and displays live survival probability predictions.

## Requirements Covered
- **Streamlit Interface:** Clean input widgets (`selectbox`, `radio`, and `slider`) with sensible min, max, and default values.
- **Model Caching & Loading:** Uses `@st.cache_resource` to load `model.joblib` once instead of on every button click.
- **Interactive Prediction Display:** Builds a one-row DataFrame in the exact training feature order (`pclass`, `sex`, `age`, `fare`), runs `predict_proba`, and displays the result using `st.metric` with an educational disclaimer caption.
- **Error Handling:** Shows friendly messages if `model.joblib` is missing or if an input/prediction error occurs.

## Project Files
- `app.py` — Streamlit web application
- `train_model.py` — Trains the Decision Tree model on the Titanic dataset and saves `model.joblib`
- `requirements.txt` — Python dependencies for local execution and Streamlit Community Cloud deployment

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
