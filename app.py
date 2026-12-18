import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered",
)


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


st.title("Would This Passenger Have Survived?")
st.write(
    "An interactive educational model trained on the historical Titanic passenger dataset."
)

st.subheader("Passenger Details")
pclass = st.selectbox("Ticket class", [1, 2, 3], help="1 = First Class, 2 = Second Class, 3 = Third Class")
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age (years)", min_value=1, max_value=80, value=30)
fare = st.slider("Fare paid (USD)", min_value=0, max_value=500, value=30)

if st.button("Predict", type="primary"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error(
            "The model file (`model.joblib`) is missing. "
            "Run `python train_model.py` first to train and save the model."
        )
        st.stop()
    except Exception as exc:
        st.error(f"Could not load the model: {exc}")
        st.stop()

    try:
        sex_encoded = 1 if sex == "female" else 0
        row = pd.DataFrame([[pclass, sex_encoded, age, fare]], columns=FEATURES)
        chance = float(model.predict_proba(row)[0][1])
        prediction = "Likely Survived" if chance >= 0.5 else "Likely Did Not Survive"

        st.divider()
        st.metric("Estimated chance of survival", f"{chance:.0%}", delta=prediction)
        st.caption(
            "Model: DecisionTreeClassifier (max_depth=4) trained on the Titanic dataset "
            "using pclass, sex, age, and fare. This is an educational exercise describing "
            "historical data and is not advice."
        )
    except Exception as exc:
        st.error(f"Invalid input or prediction error: {exc}")
