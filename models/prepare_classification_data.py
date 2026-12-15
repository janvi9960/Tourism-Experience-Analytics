import pandas as pd

# =====================================
# 1. Load datasets
# =====================================

transaction = pd.read_excel("Dataset/Transaction.xlsx")
user = pd.read_excel("Dataset/User.xlsx")
item = pd.read_excel("Dataset/Item.xlsx")

print("Original datasets loaded successfully!")

# =====================================
# 2. Merge datasets
# =====================================

df = transaction.merge(
    user,
    on="UserId",
    how="left"
)

df = df.merge(
    item,
    on="AttractionId",
    how="left"
)

print("Datasets merged successfully!")

# =====================================
# 3. Select features and target
# =====================================

ml_data = df[
    [
        "VisitYear",
        "VisitMonth",
        "ContinentId",
        "RegionId",
        "CountryId",
        "CityId",
        "AttractionCityId",
        "AttractionTypeId",
        "VisitMode"
    ]
].copy()

# =====================================
# 4. Handle missing values
# =====================================

ml_data["CityId"] = ml_data["CityId"].fillna(
    ml_data["CityId"].mode()[0]
)

# =====================================
# 5. Check dataset
# =====================================

print("\nClassification dataset shape:", ml_data.shape)

print("\nMissing values:")
print(ml_data.isnull().sum())

print("\nVisit Mode distribution:")
print(ml_data["VisitMode"].value_counts())

# =====================================
# 6. Save dataset
# =====================================

ml_data.to_csv(
    "outputs/tourist_visit_mode_dataset.csv",
    index=False
)

print("\nClassification dataset saved successfully!")
print("File: outputs/tourist_visit_mode_dataset.csv")