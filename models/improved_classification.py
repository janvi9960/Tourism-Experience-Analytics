import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# =====================================
# 1. Load dataset
# =====================================

df = pd.read_csv("outputs/tourist_visit_mode_dataset.csv")

X = df.drop("VisitMode", axis=1)
y = df["VisitMode"]

# =====================================
# 2. Define feature types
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
# 3. Preprocessing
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
    ]
)

# =====================================
# 4. Split dataset
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =====================================
# 5. Improved Decision Tree
# =====================================

model = DecisionTreeClassifier(
    max_depth=20,
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42
)

pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", model)
])

# =====================================
# 6. Train model
# =====================================

print("Training Improved Decision Tree...")

pipeline.fit(X_train, y_train)

# =====================================
# 7. Predictions
# =====================================

predictions = pipeline.predict(X_test)

# =====================================
# 8. Evaluation
# =====================================

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0
)

print("\nIMPROVED CLASSIFICATION RESULTS")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# =====================================
# 9. Save results
# =====================================

results = pd.DataFrame([{
    "Model": "Improved Decision Tree",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1
}])

results.to_csv(
    "outputs/improved_classification_results.csv",
    index=False
)

print("\nImproved classification results saved!")