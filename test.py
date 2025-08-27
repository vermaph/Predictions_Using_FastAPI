import joblib
import numpy as np

model = joblib.load("churn_model_pipeline.pkl")

X_test = np.array([[2,5,30.5,3,0,152.5,0,24]])
print("Prediction:", model.predict(X_test))
print("Predict_proba:", model.predict_proba(X_test))
print("Classes:", model.classes_)

print(model.predict_proba(X_test)[0][1])