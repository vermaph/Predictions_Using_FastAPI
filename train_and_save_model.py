import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


DATA_PATH = "player_sessions.csv"  
df = pd.read_csv(DATA_PATH)

feature_columns = [
    "sessions_last_7",
    "sessions_last_30",
    "avg_session_length",
    "days_since_last_session",
    "purchases_last_30",
    "play_time_last_30",
    "in_game_currency_spent",
    "level"
]

target_column = "churn_flag"

X = df[feature_columns]
y = df[target_column]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# pipeline = Pipeline([
#     ("imputer", SimpleImputer(strategy="mean")),  # fill missing numeric values with mean
#     ("classifier", DecisionTreeClassifier(random_state=42))
# ])

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression())
])

pipeline.fit(X_train, y_train)


accuracy = pipeline.score(X_test, y_test)
print(f"Test accuracy: {accuracy:.4f}")


MODEL_FILENAME = "churn_model_pipeline.pkl"
joblib.dump(pipeline, MODEL_FILENAME)
print(f"Model saved to {MODEL_FILENAME}")