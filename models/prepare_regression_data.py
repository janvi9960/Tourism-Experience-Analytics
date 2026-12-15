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

# Merge user information
df = transaction.merge(
    user,
    on="UserId",
    how="left"
)

# Merge attraction information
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
        "VisitMode",
        "Rating"
    ]
].copy()

# =====================================
# 4. Handle missing values
# =====================================

# Fill missing CityId with its most frequent value
ml_data["CityId"] = ml_data["CityId"].fillna(
    ml_data["CityId"].mode()[0]
)

# =====================================
# 5. Check dataset quality
# =====================================

print("\nML dataset shape:", ml_data.shape)

print("\nFirst five records:")
print(ml_data.head())

print("\nMissing values after handling:")
print(ml_data.isnull().sum())

# =====================================
# 6. Save ML dataset
# =====================================

ml_data.to_csv(
    "outputs/tourist_rating_ml_dataset.csv",
    index=False
)

print("\nML dataset saved successfully!")
print("File: outputs/tourist_rating_ml_dataset.csv")


