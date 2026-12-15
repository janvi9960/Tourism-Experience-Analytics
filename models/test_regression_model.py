import pandas as pd
import joblib

# Load saved model
model = joblib.load("models/tourist_rating_model.pkl")

# Load dataset
df = pd.read_csv("outputs/tourist_rating_ml_dataset.csv")

# Select sample records
X_test = df.drop("Rating", axis=1).head(10)
actual_ratings = df["Rating"].head(10)

# Predict ratings
predictions = model.predict(X_test)

# Display results
results = pd.DataFrame({
    "Actual Rating": actual_ratings.values,
    "Predicted Rating": predictions.round(2)
})

print("\nREGRESSION MODEL TEST RESULTS")
print(results.to_string(index=False))

print("\nModel loaded and predictions generated successfully!")