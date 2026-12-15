import pandas as pd
import joblib

# Load saved model
model = joblib.load("models/tourist_visit_mode_model.pkl")

# Load classification dataset
df = pd.read_csv("outputs/tourist_visit_mode_dataset.csv")

X = df.drop("VisitMode", axis=1)
y = df["VisitMode"]

# Use first 10 records for testing
X_test = X.head(10)
y_actual = y.head(10)

# Make predictions
y_predicted = model.predict(X_test)

# Display results
results = pd.DataFrame({
    "Actual Visit Mode": y_actual.values,
    "Predicted Visit Mode": y_predicted
})

print("\nCLASSIFICATION MODEL PREDICTIONS")
print(results)

print("\nModel loaded and predictions completed successfully!")