from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# ----------------------------
# Step 1: Load model
# ----------------------------
MODEL_PATH = "churn_model_pipeline.pkl"
model = joblib.load(MODEL_PATH)

# ----------------------------
# Step 2: Define input schema
# ----------------------------
class PlayerData(BaseModel):
    sessions_last_7: float
    sessions_last_30: float
    avg_session_length: float
    days_since_last_session: float
    purchases_last_30: float
    play_time_last_30: float
    in_game_currency_spent: float
    level: float

# ----------------------------
# Step 3: Initialize FastAPI app
# ----------------------------
app = FastAPI(title="EA Sports FC Churn Prediction API")

# ----------------------------
# Step 4: Prediction endpoint
# ----------------------------
@app.post("/predict")
def predict_churn(data: PlayerData):
    # Convert Pydantic model to 2D array for sklearn
    input_array = np.array([[
        data.sessions_last_7,
        data.sessions_last_30,
        data.avg_session_length,
        data.days_since_last_session,
        data.purchases_last_30,
        data.play_time_last_30,
        data.in_game_currency_spent,
        data.level
    ]])
    
    # Make prediction
    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)[0][1]  # probability of churn
    
    return {
        "churn_prediction": int(prediction),
        "churn_probability": float(probability)
    }

# ----------------------------
# Step 5: Serve static index.html
# ----------------------------
app.mount("/static", StaticFiles(directory="app/static"), name="static")

@app.get("/", response_class=FileResponse)
def read_index():
    return FileResponse("app/static/index.html")