#%%
import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# PAGE CONFIG
# -----------------------------

st.set_page_config(
    page_title="Insurance Stakeholder Value Prediction",
    page_icon="💰",
    layout="wide"
)

# -----------------------------
# LOAD MODEL
# -----------------------------

model = joblib.load("finance_model.pkl")

# -----------------------------
# HEADER
# -----------------------------

st.title("💰 Insurance Stakeholder Value Prediction")
st.markdown(
    "Predict the expected **Value Created** based on stakeholder information."
)

st.divider()

# -----------------------------
# INPUT SECTION
# -----------------------------

col1, col2, col3 = st.columns(3)

with col1:

    stakeholder = st.selectbox(
        "Stakeholder",
        [
            "Investors",
            "Customers",
            "Distributors",
            "People",
            "Environment",
            "Community",
            "Premium"
        ]
    )

    insurer = st.number_input(
        "Insurer Code",
        min_value=0,
        value=1
    )

with col2:

    city = st.selectbox(
        "City",
        [
            "Pune",
            "Mumbai",
            "Goa",
            "Bangalore",
            "Ahmedabad",
            "Jhalna",
            "Mysore"
        ]
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

with col3:

    age = st.slider(
        "Age",
        18,
        80,
        30
    )

# -----------------------------
# MANUAL ENCODING
# -----------------------------

stakeholder_map = {
    "Investors": 0,
    "Customers": 1,
    "Distributors": 2,
    "People": 3,
    "Environment": 4,
    "Community": 5,
    "Premium": 6
}

gender_map = {
    "Male": 1,
    "Female": 0
}

city_map = {
    "Pune": 0,
    "Mumbai": 1,
    "Goa": 2,
    "Bangalore": 3,
    "Ahmedabad": 4,
    "Jhalna": 5,
    "Mysore": 6
}

# -----------------------------
# PREDICTION BUTTON
# -----------------------------

if st.button("🚀 Predict Value"):

    input_data = pd.DataFrame({

        "Stakeholder": [stakeholder_map[stakeholder]],
        "Insurer": [insurer],
        "Sahreholding pattern": [0],
        "City": [city_map[city]],
        "Brokers": [0],
        "Premium": [0],
        "Premium.1": [0],
        "Profitability": [0],
        "Cost ratio": [0],
        "Assets under management": [0],
        "Educational qualifications": [0],
        "People": [0],
        "Policy tenuer ": [0],
        "Gender": [gender_map[gender]],
        "Age ": [age],
        "day": [1],
        "month": [1],
        "year": [2024],
        "day_of_week": [1]

    })

    prediction = model.predict(input_data)[0]

    st.success(
        f"Predicted Value Created = ₹ {prediction:,.0f}"
    )

    st.divider()

    # KPI CARDS

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Predicted Value",
            f"₹ {prediction:,.0f}"
        )

    with c2:
        st.metric(
            "Age",
            age
        )

    with c3:

        if prediction > 30000000:
            risk = "High Value"

        elif prediction > 15000000:
            risk = "Medium Value"

        else:
            risk = "Low Value"

        st.metric(
            "Customer Category",
            risk
        )

    # BUSINESS INSIGHT

    st.subheader("📊 Business Insight")

    if prediction > 30000000:

        st.success(
            "This stakeholder is expected to generate very high business value."
        )

    elif prediction > 15000000:

        st.info(
            "This stakeholder has moderate growth potential."
        )

    else:

        st.warning(
            "This stakeholder may require additional engagement."
        )

# -----------------------------
# FOOTER
# -----------------------------

st.divider()

st.caption(
    "Machine Learning Project | Random Forest / XGBoost | Streamlit Deployment"
)
# %%
