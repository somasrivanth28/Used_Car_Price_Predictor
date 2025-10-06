import streamlit as st
import pickle
import pandas as pd

# -------------------
# Load models
# -------------------
models = {
    "Random Forest": pickle.load(open("RandomForest.pkl", "rb")),
    "Decision Tree": pickle.load(open("DecisionTree.pkl", "rb")),
    "KNN": pickle.load(open("KNN.pkl", "rb")),
    "AdaBoost": pickle.load(open("AdaBoost.pkl", "rb")),
    "Gradient Boost": pickle.load(open("GradientBoost.pkl", "rb"))
}

# -------------------
# Load dataset to fetch brands & models
# -------------------
car_data = pd.read_csv("Cleaned_Car_Dheko.csv")

# Unique brand–model pairs
brand_models = {}
for brand in sorted(car_data["Manufactured_By"].unique()):
    models_list = sorted(car_data[car_data["Manufactured_By"] == brand]["Car_Model"].unique())
    brand_models[brand] = models_list

st.title("🚗 CarDekho Used Car Price Prediction")
st.write("Fill in car details below and predict the price")

# -------------------
# Input fields
# -------------------
fuel_type = st.selectbox("Fuel Type", sorted(car_data["Fuel_Type"].unique()))
transmission = st.selectbox("Transmission", sorted(car_data["Transmission_Type"].unique()))
location = st.selectbox("Location", sorted(car_data["Location"].unique()))

brand = st.selectbox("Car Brand", list(brand_models.keys()))
car_model = st.selectbox("Car Model", brand_models[brand])

car_year = st.number_input("Car Produced Year", 1990, 2025, 2015)
registration_year = st.number_input("Registration Year", 1990, 2025, 2015)
km_driven = st.number_input("Kilometers Driven", 0, 500000, 30000)
owners = st.number_input("No of Owners", 1, 5, 1)
seats = st.number_input("No of Seats", 2, 10, 5)
engine_cc = st.number_input("Engine CC", 600, 5000, 1200)
mileage = st.number_input("Mileage (kmpl)", 5.0, 50.0, 18.0)
car_age = 2025 - car_year  # Derived feature

# -------------------
# Encode categorical values
# -------------------
fuel_map = {val: i for i, val in enumerate(sorted(car_data["Fuel_Type"].unique()))}
trans_map = {val: i for i, val in enumerate(sorted(car_data["Transmission_Type"].unique()))}
loc_map = {val: i for i, val in enumerate(sorted(car_data["Location"].unique()))}
brand_map = {val: i for i, val in enumerate(sorted(car_data["Manufactured_By"].unique()))}
model_map = {val: i for i, val in enumerate(sorted(car_data["Car_Model"].unique()))}

# Apply encoding
fuel_val = fuel_map[fuel_type]
trans_val = trans_map[transmission]
loc_val = loc_map[location]
brand_val = brand_map[brand]
model_val = model_map[car_model]

# -------------------
# Prepare input data
# -------------------
input_data = pd.DataFrame([[
    fuel_val, km_driven, trans_val, owners, brand_val, model_val,
    car_year, seats, engine_cc, mileage, loc_val
]], columns=[
    "Fuel_Type","Kilometers_Driven","Transmission_Type","No_of_Owners","Manufactured_By","Car_Model",
    "Car_Produced_Year","No_of_Seats","Engine_CC","Mileage(kmpl)","Location"
])

# -------------------
# Select model
# -------------------
selected_model_name = st.selectbox("Select Model", list(models.keys()))
selected_model = models[selected_model_name]

# -------------------
# Predict button
# -------------------
if st.button("Predict Price"):
    prediction = selected_model.predict(input_data)[0]
    st.success(f"Predicted Car Price by {selected_model_name}: ₹ {prediction:,.2f}")
