import streamlit as st
import pandas as pd
import joblib
import time

st.set_page_config(page_title="Restaurant Rating Predictor", layout="wide")
st.title("🍴 Restaurant Rating Predictor")
st.subheader("Predict the quality of a restaurant based on cost & facilities")
st.divider()

col1, col2 = st.columns(2)

with col1:
    averageCost = st.number_input(
        "Average estimated cost for two",
        min_value=50, max_value=999999, value=1000, step=200
    )
    priceRange = st.selectbox(
        "Price Range (1 = Cheapest, 4 = Most Expensive)", [1, 2, 3, 4]
    )

with col2:
    hasTableBook = st.selectbox("Table Booking Available?", ["Yes", "No"])
    hasOnlineBook = st.selectbox("Online Delivery Available?", ["Yes", "No"])

predictButton = st.button("Predict Rating")
st.divider()


model = joblib.load("mlmodel.pkl")
scaler = joblib.load("Scaler.pkl")

bookStatus = 1 if hasTableBook == 'Yes' else 0
delivStatus = 1 if hasOnlineBook == 'Yes' else 0

feature_names = ['Average Cost for two', 'Has Table booking', 'Has Online delivery', 'Price range']
input_data = pd.DataFrame(
    [[averageCost, bookStatus, delivStatus, priceRange]],
    columns=feature_names
)

X = scaler.transform(input_data)


if predictButton:
    with st.spinner("Analyzing restaurant features..."):
        progress = st.progress(0)
        for percent in range(100):
            time.sleep(0.01)
            progress.progress(percent + 1)
        time.sleep(0.3)

        prediction = model.predict(X)
        rating = prediction[0]

    if rating <= 2.4:
        category = "Poor"
    elif 2.5 <= rating <= 3.4:
        category = "Average"
    elif 3.5 <= rating <= 3.9:
        category = "Good"
    elif 4.0 <= rating <= 4.4:
        category = "Very Good"
    elif 4.5 <= rating <= 5.0:
        category = "Excellent"
    else:
        category = "Unknown"

    st.success(f"Predicted Rating: {rating:.2f}")
    st.header(f"Category: {category}")
    st.divider()

    st.subheader("Rating Categories")
    legend_data = {
        "Rating Range": ["(0 - 2.4]", "[2.5 - 3.4]", "[3.5 - 3.9]", "[4.0 - 4.4]", "[4.5 - 5.0]"],
        "Category": [ "Poor", "Average", "Good", "Very Good", "Excellent"]
    }
    st.table(pd.DataFrame(legend_data))
