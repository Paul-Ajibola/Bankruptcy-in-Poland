import streamlit as st
import requests
import pandas as pd

# 1. Page Configuration
st.set_page_config(page_title="Bankruptcy Predictor", layout="wide")
st.title("Poland Company Bankruptcy Predictor")

# 2. Define the API URL (FastAPI must be running on this port)
API_URL = "http://127.0.0.1:8000/predict"

# 3. Create Sidebar for Inputs
st.sidebar.header("Company Financial Metrics")

def get_user_input():
    # Start with company_id
    user_data = {
        "company_id": st.sidebar.number_input("Company ID", min_value=1, value=101)
    }
    
    # Loop to create inputs for all 64 features automatically
    # This matches your BankruptcyInput schema
    for i in range(1, 65):
        feature_name = f"feat_{i}"
        user_data[feature_name] = st.sidebar.number_input(
            f"Input {feature_name}", 
            format="%.4f", 
            value=0.0
        )
    return user_data

# Collect the data
input_payload = get_user_input()

# 4. Main Display Area
st.subheader("Model Inference")
st.write("Adjust the financial ratios in the sidebar and click the button below.")

if st.button("Run Prediction"):
    with st.spinner("Analyzing financial health..."):
        try:
            # Send POST request to FastAPI
            response = requests.post(API_URL, json=input_payload)
            response.raise_for_status() # Check for errors
            
            result = response.json()
            
            # 5. Display Results
            col1, col2 = st.columns(2)
            
            with col1:
                status = "BANKRUPT" if result["bankrupt"] else "HEALTHY"
                st.metric("Prediction", status)
                
            with col2:
                prob = result["probability"] * 100
                st.metric("Probability of Bankruptcy", f"{prob:.2f}%")
                
            if result["bankrupt"]:
                st.error("Warning: High risk of bankruptcy detected.")
            else:
                st.success("The company appears to be financially stable.")
                
        except Exception as e:
            st.error(f"Could not connect to the API. Make sure FastAPI is running. Error: {e}")