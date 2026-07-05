import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.set_page_config(page_title="Electricity Bill Predictor", page_icon="⚡")

st.title("⚡ Electricity Bill Predictor")
st.markdown("### Enter appliance usage details")

st.sidebar.header("User Input")

# Inputs (must match dataset features)
fan = st.sidebar.number_input("Fan Usage", min_value=0)
refrigerator = st.sidebar.number_input("Refrigerator Usage", min_value=0)
air_conditioner = st.sidebar.number_input("Air Conditioner Usage", min_value=0)

monthly_hours = st.sidebar.number_input("Monthly Hours", min_value=0)
tariff_rate = st.sidebar.number_input("Tariff Rate", min_value=0.0)

st.write("### Entered Values")
st.write(f"Fan: {fan}")
st.write(f"Refrigerator: {refrigerator}")
st.write(f"AC: {air_conditioner}")
st.write(f"Hours: {monthly_hours}")
st.write(f"Tariff: {tariff_rate}")

if st.button("🔮 Predict Bill"):

    # IMPORTANT: order must match training data columns
    input_data = np.array([[fan, refrigerator, air_conditioner, monthly_hours, tariff_rate]])

    prediction = model.predict(input_data)

    st.success(f"💰 Estimated Electricity Bill: ₹{prediction[0]:.2f}")

st.markdown("---")
st.markdown("Built with ❤️ using Streamlit")