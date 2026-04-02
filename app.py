import numpy as np
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="Flat Price Predictor", page_icon="🏠", layout="centered")

# =========================================================
# LOAD ARTIFACTS
# =========================================================
artifacts = joblib.load("model_artifacts.pkl")

model = artifacts["model"]
preprocessor = artifacts["preprocessor"]
low_sectors = artifacts["low_sectors"]

sector_mean_map = artifacts["sector_mean_map"]
sector_median_map = artifacts["sector_median_map"]
sector_std_map = artifacts["sector_std_map"]

global_mean = artifacts["global_mean"]
global_median = artifacts["global_median"]
global_std = artifacts["global_std"]


# =========================================================
# UI
# =========================================================
st.title("🏠 Gurgaon Flat Price Prediction")
st.write("Enter flat details to estimate the predicted price.")

# You can edit these sector options based on your dataset
sector_options = sorted(list(set(list(sector_mean_map.keys()) + ["other"])))

bedroom = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
bathroom = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
built_up_area = st.number_input("Built-up Area (sq ft)", min_value=200, max_value=10000, value=1500)

servant_room = st.selectbox("Servant Room", [0, 1])
store_room = st.selectbox("Store Room", [0, 1])

sector = st.selectbox("Sector", sector_options)
balcony = st.selectbox("Balcony", ['0', '1', '2', '3', '3+'])
age_possession = st.selectbox(
    "Age / Possession",
    ['Under Construction', 'New Property', 'Relatively New', 'Moderately Old', 'Old Property']
)
luxury_category = st.selectbox("Luxury Category", ['Low', 'Medium', 'High'])
floor_category = st.selectbox("Floor Category", ['Low Floor', 'Mid Floor', 'High Floor'])
furnishing_type = st.selectbox("Furnishing Type", ['unfurnished', 'semi-furnished', 'furnished'])


# =========================================================
# PREDICTION
# =========================================================
if st.button("Predict Price"):
    user_sector = sector
    if user_sector in low_sectors:
        user_sector = "other"

    input_df = pd.DataFrame([{
        "sector": user_sector,
        "bedRoom": bedroom,
        "bathroom": bathroom,
        "built_up_area": np.log1p(built_up_area),
        "servant room": servant_room,
        "store room": store_room,
        "balcony": balcony,
        "agePossession": age_possession,
        "luxury_category": luxury_category,
        "floor_category": floor_category,
        "furnishing_type": furnishing_type
    }])

    input_df["sector_mean"] = input_df["sector"].map(sector_mean_map).fillna(global_mean)
    input_df["sector_median"] = input_df["sector"].map(sector_median_map).fillna(global_median)
    input_df["sector_std"] = input_df["sector"].map(sector_std_map).fillna(global_std)

    input_processed = preprocessor.transform(input_df)
    pred_log = model.predict(input_processed)[0]
    pred_price_cr = np.expm1(pred_log)

    st.success(f"Predicted Price: ₹ {pred_price_cr:.2f} Cr")
    st.info(f"Approximate Price in Lakhs: ₹ {pred_price_cr * 100:.2f} Lakhs")
