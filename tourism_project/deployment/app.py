
# Define the Streamlit app content
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="Wellness Tourism Package Purchase Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("✈ Wellness Tourism Package Purchase Predictor")
st.write("This interactive app predicts whether a customer will purchase the newly introduced Wellness Tourism Package based on customer demographics and interaction history.")

# Path to the serialized model
model_path = os.path.join(os.path.dirname(__file__), 'best_model.joblib')

@st.cache_resource
def load_model():
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None
    else:
        st.warning(f"Model not found at '{model_path}'. Please ensure the pipeline has run and committed the model.")
        return None

model = load_model()

st.sidebar.header("Customer Attributes Input")

# Categorical options
type_of_contact_options = ["Self Inquiry", "Company Invited"]
city_tier_options = [1, 2, 3]
occupation_options = ["Salaried", "Small Business", "Large Business", "Free Lancer"]
gender_options = ["Male", "Female"]
marital_status_options = ["Single", "Married", "Divorced", "Unmarried"]
designation_options = ["Executive", "Manager", "Senior Manager", "AVP", "VP"]
product_pitched_options = ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"]

# Widgets
age = st.sidebar.number_input("Age", min_value=18, max_value=100, value=35, step=1)
type_of_contact = st.sidebar.selectbox("Type of Contact", type_of_contact_options)
city_tier = st.sidebar.selectbox("City Tier (1 > 2 > 3)", city_tier_options, index=0)
occupation = st.sidebar.selectbox("Occupation", occupation_options)
gender = st.sidebar.selectbox("Gender", gender_options)
num_person_visiting = st.sidebar.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=3, step=1)
pref_property_star = st.sidebar.number_input("Preferred Property Star Rating", min_value=1, max_value=5, value=3, step=1)
marital_status = st.sidebar.selectbox("Marital Status", marital_status_options)
num_trips = st.sidebar.number_input("Average Annual Trips", min_value=0, max_value=30, value=3, step=1)
passport = st.sidebar.selectbox("Passport (0: No, 1: Yes)", [0, 1])
own_car = st.sidebar.selectbox("Own Car (0: No, 1: Yes)", [0, 1])
num_children_visiting = st.sidebar.number_input("Number of Children Visiting (Age < 5)", min_value=0, max_value=5, value=1, step=1)
designation = st.sidebar.selectbox("Designation", designation_options)
monthly_income = st.sidebar.number_input("Monthly Income (Gross)", min_value=0, max_value=1000000, value=25000, step=100)

st.sidebar.header("Interaction Data")
pitch_sat_score = st.sidebar.slider("Pitch Satisfaction Score (1-5)", min_value=1, max_value=5, value=3, step=1)
product_pitched = st.sidebar.selectbox("Product Pitched", product_pitched_options)
num_followups = st.sidebar.number_input("Number of Follow-ups", min_value=0, max_value=20, value=4, step=1)
duration_of_pitch = st.sidebar.number_input("Duration of Pitch (Minutes)", min_value=0, max_value=120, value=15, step=1)

# Collect user input
input_data = {
    'Age': age,
    'TypeofContact': type_of_contact,
    'CityTier': city_tier,
    'Occupation': occupation,
    'Gender': gender,
    'NumberOfPersonVisiting': num_person_visiting,
    'PreferredPropertyStar': pref_property_star,
    'MaritalStatus': marital_status,
    'NumberOfTrips': num_trips,
    'Passport': passport,
    'OwnCar': own_car,
    'NumberOfChildrenVisiting': num_children_visiting,
    'Designation': designation,
    'MonthlyIncome': monthly_income,
    'PitchSatisfactionScore': pitch_sat_score,
    'ProductPitched': product_pitched,
    'NumberOfFollowups': num_followups,
    'DurationOfPitch': duration_of_pitch
}

input_df = pd.DataFrame([input_data])

st.subheader("User Input Features Summary")
st.dataframe(input_df)

if st.button("Predict Purchase"):
    if model is not None:
        try:
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0][1]

            st.subheader("Prediction Result:")
            if prediction == 1:
                st.success(f"✅ **Yes!** The customer is predicted to BUY the Wellness Tourism Package (Confidence: {probability * 100:.2f}%)")
            else:
                st.warning(f"❌ **No.** The customer is predicted to NOT buy the Wellness Tourism Package (Confidence: {(1 - probability) * 100:.2f}%)")
        except Exception as e:
            st.error(f"Error performing prediction: {e}")
    else:
        st.error("Model is not loaded. Cannot perform prediction.")
