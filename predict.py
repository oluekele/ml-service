# from fastapi import FastAPI
# from pydantic import BaseModel
# import pandas as pd
# import joblib

# app = FastAPI()

# model = joblib.load("fraud_model.pkl")

# class FeatureVector(BaseModel):
#     duration_seconds: float
#     mouse_moves: int
#     mouse_clicks: int
#     scroll_events: int
#     keyboard_events: int
#     avg_mouse_speed: float
#     max_mouse_speed: float
#     avg_scroll_speed: float
#     scroll_depth: float
#     scroll_direction_changes: int
#     idle_time_seconds: float
#     keystrokes_per_second: float
#     click_rate: float
#     event_rate: float

# @app.post("/predict")
# def predict(features: FeatureVector):

#     df = pd.DataFrame([features.dict()])

#     prediction = model.predict(df)[0]

#     confidence = max(model.predict_proba(df)[0])

#     return {
#         "prediction": prediction,
#         "confidence": float(confidence)
#     }


from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

model = joblib.load("fraud_model.pkl")

class FeatureVector(BaseModel):
    duration_seconds: float
    mouse_moves: int
    mouse_clicks: int
    scroll_events: int
    keyboard_events: int
    avg_mouse_speed: float
    max_mouse_speed: float
    avg_scroll_speed: float
    scroll_depth: float
    scroll_direction_changes: int
    idle_time_seconds: float
    keystrokes_per_second: float
    click_rate: float
    event_rate: float


@app.post("/predict")
def predict(features: FeatureVector):

    df = pd.DataFrame([features.dict()])

    prediction = model.predict(df)[0]

    probabilities = model.predict_proba(df)[0]

    confidence = float(max(probabilities))

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": {
            cls: float(prob)
            for cls, prob in zip(model.classes_, probabilities)
        }
    }