import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the saved model and feature names
@st.cache_resource
def load_data():
    data = joblib.load('models/best_model.pkl')
    return data['model'], data['feature_names']

try:
    model, feature_names = load_data()
except FileNotFoundError:
    st.error("Model not found! Please run `python main.py` first to train and save the model.")
    st.stop()

st.title("🏡 House Price Predictor")
st.write("Enter the details of the house below to get an estimated price based on our machine learning model.")

# Load dataset for visualizations
@st.cache_data
def load_dataset():
    return pd.read_csv("data/kc_house_data.csv")

df = load_dataset()

with st.expander("📊 Dataset Visualizations"):
    
    st.subheader("House Price Distribution")
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    ax1.hist(df['price'], bins=30)
    ax1.set_xlabel("Price")
    ax1.set_ylabel("Count")
    ax1.set_title("Distribution of House Prices")
    st.pyplot(fig1)

    st.subheader("Feature Correlation Heatmap")
    corr_cols = [
        'price', 'bedrooms', 'bathrooms',
        'sqft_living', 'sqft_lot',
        'floors', 'grade', 'condition'
    ]

    fig2, ax2 = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        df[corr_cols].corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax2
    )
    st.pyplot(fig2)

    st.subheader("Living Area vs Price")
    fig3, ax3 = plt.subplots(figsize=(8, 4))
    ax3.scatter(df['sqft_living'], df['price'], alpha=0.4)
    ax3.set_xlabel("Square Feet Living")
    ax3.set_ylabel("Price")
    ax3.set_title("Living Area vs House Price")
    st.pyplot(fig3)
# Create columns for better UI layout
col1, col2 = st.columns(2)

with col1:
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=1.0, max_value=8.0, value=2.0, step=0.25)
    sqft_living = st.number_input("Square Feet (Living)", min_value=500, max_value=10000, value=1500)
    floors = st.selectbox("Floors", options=[1.0, 1.5, 2.0, 2.5, 3.0])
    grade = st.slider("House Grade (1-13)", min_value=1, max_value=13, value=7)

with col2:
    yr_built = st.number_input("Year Built", min_value=1900, max_value=2026, value=1990)
    sqft_lot = st.number_input("Square Feet (Lot)", min_value=500, max_value=50000, value=5000)
    waterfront = st.selectbox(
    "Waterfront",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
    )
    condition = st.slider("Condition (1-5)", min_value=1, max_value=5, value=3)
    zipcode = st.number_input("Zipcode", min_value=98000, max_value=99000, value=98000)

# Prediction Button
if st.button("Predict Price", type="primary"):
    # Create a dictionary with all features initialized to median/safe default values
    # This prevents errors for features we didn't include in the UI
    input_dict = {feat: 0 for feat in feature_names}
    
    # Overwrite the features we do have from the UI
    input_dict['bedrooms'] = bedrooms
    input_dict['bathrooms'] = bathrooms
    input_dict['sqft_living'] = sqft_living
    input_dict['sqft_lot'] = sqft_lot
    input_dict['floors'] = floors
    input_dict['waterfront'] = waterfront
    input_dict['condition'] = condition
    input_dict['grade'] = grade
    input_dict['yr_built'] = yr_built
    input_dict['zipcode'] = zipcode
    input_dict['year_sold'] = 2026 # Default to current year
    input_dict['month_sold'] = 6
    
    # Convert to DataFrame to match training data structure
    input_df = pd.DataFrame([input_dict])
    
    # Predict
    prediction = model.predict(input_df)[0]

    st.success(f"### Estimated Price: ${prediction:,.2f}")