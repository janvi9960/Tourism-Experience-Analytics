import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("outputs/tourist_rating_ml_dataset.csv")

# Features and target
X = df.drop("Rating", axis=1)
y = df["Rating"]

# Feature types
categorical_features = [
    "ContinentId",
    "RegionId",
    "CountryId",
    "CityId",
    "AttractionCityId",
    "AttractionTypeId",
    "VisitMode"
]

numerical_features = [
    "VisitYear",
    "VisitMonth"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            SimpleImputer(strategy="median"),
            numerical_features
        )
    ]
)

# Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

# Complete pipeline
pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", model)
])

# Train using the complete dataset
pipeline.fit(X, y)

# Save model
joblib.dump(
    pipeline,
    "models/tourist_rating_model.pkl"
)

print("Regression model saved successfully!")
print("File: models/tourist_rating_model.pkl")