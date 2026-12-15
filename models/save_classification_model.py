
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# =====================================
# 1. LOAD DATASET
# =====================================

df = pd.read_csv("outputs/tourist_visit_mode_dataset.csv")

X = df.drop("VisitMode", axis=1)
y = df["VisitMode"]

# =====================================
# 2. DEFINE FEATURES
# =====================================

categorical_features = [
    "ContinentId",
    "RegionId",
    "CountryId",
    "CityId",
    "AttractionCityId",
    "AttractionTypeId"
]

numerical_features = [
    "VisitYear",
    "VisitMonth"
]

# =====================================
# 3. PREPROCESSING
# =====================================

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
    ],
    sparse_threshold=0
)

# =====================================
# 4. TRAIN-TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =====================================
# 5. CREATE MODEL
# =====================================

model = HistGradientBoostingClassifier(
    max_iter=150,
    max_leaf_nodes=20,
    learning_rate=0.1,
    random_state=42
)

pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", model)
])

# =====================================
# 6. TRAIN AND EVALUATE
# =====================================

print("Training Gradient Boosting Classifier...")

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test, predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test, predictions,
    average="weighted",
    zero_division=0
)

print("\nHELD-OUT CLASSIFICATION RESULTS")
print("=" * 50)

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("Weighted F1 Score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# =====================================
# 7. SAVE EVALUATION RESULTS
# =====================================

results = pd.DataFrame([{
    "Model": "HistGradientBoosting",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "Weighted_F1": f1
}])

results.to_csv(
    "outputs/final_classification_results.csv",
    index=False
)

# =====================================
# 8. RETRAIN ON FULL DATASET
# =====================================

print("\nTraining final model on full dataset...")

final_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", HistGradientBoostingClassifier(
        max_iter=150,
        max_leaf_nodes=20,
        learning_rate=0.1,
        random_state=42
    ))
])

final_pipeline.fit(X, y)

# =====================================
# 9. SAVE FINAL MODEL
# =====================================

joblib.dump(
    final_pipeline,
    "models/tourist_visit_mode_model.pkl"
)

print("\nFinal Gradient Boosting model saved successfully!")
print("Model: models/tourist_visit_mode_model.pkl")
