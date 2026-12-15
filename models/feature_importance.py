
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("outputs/tourist_rating_ml_dataset.csv")

# Separate features and target
X = df.drop("Rating", axis=1)
y = df["Rating"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Train Random Forest
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Calculate feature importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance", ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

# Save results
importance.to_csv(
    "outputs/regression_feature_importance.csv",
    index=False
)

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.barh(importance["Feature"], importance["Importance"])
plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Random Forest Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig("outputs/regression_feature_importance.png")
plt.show()

print("\nFeature importance saved successfully!")
