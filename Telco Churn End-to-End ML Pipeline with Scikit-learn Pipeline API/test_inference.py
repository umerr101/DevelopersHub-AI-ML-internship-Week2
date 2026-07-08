import joblib
import pandas as pd

# Load the saved pipeline
print("Loading the exported churn prediction model...")
loaded_pipeline = joblib.load("churn_pipeline.pkl")

# Create a mock dictionary representing a single customer
new_customer = pd.DataFrame([{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.35,
    "TotalCharges": 840.0
}])

print("\n--- New Customer Profile ---")
for col in new_customer.columns:
    print(f"{col}: {new_customer[col].iloc[0]}")

# Run inference
prediction = loaded_pipeline.predict(new_customer)
probability = loaded_pipeline.predict_proba(new_customer)[:, 1]

print("\n--- Prediction Results ---")
print(f"Customer will churn: {'YES' if prediction[0] == 1 else 'NO'}")
print(f"Probability of churn: {probability[0]:.2%}")
