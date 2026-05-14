from fastapi import FastAPI, Path, HTTPException, Query
import pandas as pd
from typing import List
import joblib
from pydantic import BaseModel, Field
from schema import PredictionResponse, BankruptcyInput


# Instantiate the FastAPI
app = FastAPI()


# load the model
model = joblib.load("model/model.pkl")


if model is None:
    raise HTTPException(status_code=503, detail="Model not loaded")


# The Homepage [GET]
@app.get("/")
def home():
    return {"status": "Online", "model_loaded": model is not None}


# The prediction endpoint [POST]
@app.post("/predict", response_model=PredictionResponse)
async def make_prediction(data: BankruptcyInput): # type: ignore
    input_data = data.model_dump()

    # extract compnay_id from the incoming data
    company_id = input_data.pop("company_id")

    # Create df for scikit-learn models
    df = pd.DataFrame([input_data])

    # Make Prediction
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    # Return results
    return {
        "company_id": company_id,
        "bankrupt": bool(prediction),
        "probability": float(probability),
        "model_version": "v1.0-decision-tree"
    }

