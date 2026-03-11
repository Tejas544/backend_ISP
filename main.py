from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import math
import os

# --- 1. APP INITIALIZATION & CORS ---
app = FastAPI(title="NeuroSleep AI Inference API")

# Allow Next.js frontend to communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. LOAD ARTIFACTS INTO MEMORY ---
# Get the absolute path of the directory where main.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "sleep_model.keras")
ENCODER_PATH = os.path.join(BASE_DIR, "sleep_label_encoder.pkl")
ORIG_WINDOW_SIZE = 1920

print("Initializing AI Engine...")
print(f"Looking for model at: {MODEL_PATH}")

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    print("✅ Model and Encoder loaded successfully.")
except Exception as e:
    print(f"❌ FATAL ERROR: Could not load artifacts. {e}")

# --- 3. STRICT DATA SCHEMA ---
class SleepDataInput(BaseModel):
    heart_rate: list[float]

# --- 4. INFERENCE ENDPOINT ---
@app.post("/predict")
async def predict_stages(payload: SleepDataInput):
    try:
        hr_data = np.array(payload.heart_rate, dtype=np.float32).reshape(-1, 1)
        total_samples = len(hr_data)

        if total_samples == 0:
            raise HTTPException(status_code=400, detail="Empty heart_rate array provided.")

        scaler = StandardScaler()
        hr_scaled = scaler.fit_transform(hr_data)

        num_windows = math.ceil(total_samples / ORIG_WINDOW_SIZE)
        windows = []

        for i in range(num_windows):
            start = i * ORIG_WINDOW_SIZE
            end = start + ORIG_WINDOW_SIZE
            chunk = hr_scaled[start:end]

            downsampled = chunk[::3]

            if len(downsampled) < 640:
                pad_width = 640 - len(downsampled)
                downsampled = np.pad(downsampled, ((0, pad_width), (0, 0)), mode='edge')

            windows.append(downsampled)

        X_batch = np.array(windows)

        predictions = model.predict(X_batch, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        text_labels = encoder.inverse_transform(predicted_classes)

        final_stages = []
        for i, label in enumerate(text_labels):
            start = i * ORIG_WINDOW_SIZE
            end = min(start + ORIG_WINDOW_SIZE, total_samples)
            chunk_size = end - start
            final_stages.extend([label] * chunk_size)

        assert len(final_stages) == total_samples, "Length mismatch in expansion."

        return {"stages": final_stages}

    except Exception as e:
        print(f"Inference Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"AI Engine Failure: {str(e)}")