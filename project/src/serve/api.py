# src/serve/api.py
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
import uvicorn
import os

app = FastAPI(title="QuantumAI NeuroDetection API")

# Load models if present
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
RF_PATH = os.path.join(MODEL_DIR, 'rf_bonn.joblib')
SVM_PATH = os.path.join(MODEL_DIR, 'svm_bonn.joblib')

rf_model = joblib.load(RF_PATH) if os.path.exists(RF_PATH) else None
svm_model = joblib.load(SVM_PATH) if os.path.exists(SVM_PATH) else None

class PredictRequest(BaseModel):
    features: list  # list of numeric features

@app.post("/predict")
def predict(req: PredictRequest):
    X = np.array(req.features).reshape(1, -1)
    if rf_model:
        proba = rf_model.predict_proba(X)[0,1]
        pred = int(rf_model.predict(X)[0])
        return {"model": "rf", "prediction": pred, "probability": float(proba)}
    return {"error":"No model available"}

@app.post("/predict_file")
async def predict_file(file: UploadFile = File(...)):
    # Accept a small CSV with one row of features
    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    X = df.values
    if rf_model:
        preds = rf_model.predict(X).tolist()
        probs = rf_model.predict_proba(X)[:,1].tolist()
        return {"model":"rf", "predictions": preds, "probabilities": probs}
    return {"error":"No model loaded"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
