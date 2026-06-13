import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

df = pd.read_csv("training-data.csv")

print(df)

# remove unknown labels
df = df[df["risk_label"] != "unknown"]

# remove session id
df = df.drop(columns=["session_id"])

# remove label column if it exists
if "label" in df.columns:
    df = df.drop(columns=["label"])

print(df)

X = df.drop("risk_label", axis=1)
y = df["risk_label"]

print(X.columns.tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X.columns.tolist())

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

# print(model)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(classification_report(y_test, predictions))

joblib.dump(model, "fraud_model.pkl")

print("Model saved.")


import joblib
import pandas as pd

model = joblib.load("fraud_model.pkl")

sample = pd.DataFrame([{
    "duration_seconds": 180,
    "mouse_moves": 50,
    "mouse_clicks": 3,
    "scroll_events": 20,
    "keyboard_events": 30,
    "avg_mouse_speed": 200,
    "max_mouse_speed": 900,
    "avg_scroll_speed": 150,
    "scroll_depth": 1200,
    "scroll_direction_changes": 4,
    "idle_time_seconds": 15,
    "keystrokes_per_second": 0.2,
    "click_rate": 0.02,
    "event_rate": 0.5
}])

sample = sample[X.columns]

sample = sample[X.columns]

prediction = model.predict(sample)

print(prediction)