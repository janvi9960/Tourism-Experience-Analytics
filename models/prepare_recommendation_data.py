
import pandas as pd

# ==========================================
# 1. LOAD DATASETS
# ==========================================

items = pd.read_excel(
    "Dataset/Additional_Data_for_Attraction_Sites/Additional_Data_for_Attraction_Sites/Updated_Item.xlsx"
)

transactions = pd.read_excel("Dataset/Transaction.xlsx")
types = pd.read_excel("Dataset/Type.xlsx")
cities = pd.read_excel("Dataset/City.xlsx")

print("Datasets loaded successfully!")

# ==========================================
# 2. CLEAN ATTRACTION TYPE IDs
# ==========================================

items["AttractionTypeId"] = (
    items["AttractionTypeId"].astype(str).str.strip()
)

types["AttractionTypeId"] = (
    types["AttractionTypeId"].astype(str).str.strip()
)

# ==========================================
# 3. MERGE ATTRACTION TYPE NAMES
# ==========================================

items = items.merge(
    types,
    on="AttractionTypeId",
    how="left"
)

# Fill missing category names with original text values
items["AttractionType"] = items["AttractionType"].fillna(
    items["AttractionTypeId"]
)

# ==========================================
# 4. MERGE CITY NAMES
# ==========================================

items["AttractionCityId"] = pd.to_numeric(
    items["AttractionCityId"],
    errors="coerce"
)

cities["CityId"] = pd.to_numeric(
    cities["CityId"],
    errors="coerce"
)

items = items.merge(
    cities[["CityId", "CityName"]],
    left_on="AttractionCityId",
    right_on="CityId",
    how="left"
)

# ==========================================
# 5. CALCULATE VISIT COUNTS AND RATINGS
# ==========================================

ratings = transactions.groupby("AttractionId").agg(
    VisitCount=("TransactionId", "count"),
    AverageRating=("Rating", "mean")
).reset_index()

# ==========================================
# 6. MERGE RATINGS WITH ATTRACTIONS
# ==========================================

recommendation_data = items.merge(
    ratings,
    on="AttractionId",
    how="left"
)

# Fill missing visit counts with zero
recommendation_data["VisitCount"] = (
    recommendation_data["VisitCount"]
    .fillna(0)
    .astype(int)
)

# Do not fill missing ratings:
# attractions without history should remain unrated.

# ==========================================
# 7. SAVE RECOMMENDATION DATASET
# ==========================================

recommendation_data.to_csv(
    "outputs/tourism_recommendation_dataset.csv",
    index=False
)

# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\nRECOMMENDATION DATASET CREATED SUCCESSFULLY!")

print("\nDataset shape:", recommendation_data.shape)

print("\nColumns:")
print(recommendation_data.columns.tolist())

print("\nAttractions with ratings:",
      recommendation_data["AverageRating"].notna().sum())

print("Attractions without ratings:",
      recommendation_data["AverageRating"].isna().sum())

print("\nMissing attraction categories:",
      recommendation_data["AttractionType"].isna().sum())

print("Unique attraction categories:",
      recommendation_data["AttractionType"].nunique())

print("\nCategory counts:")
print(recommendation_data["AttractionType"].value_counts())

print("\nFirst 5 rows:")
print(recommendation_data.head())

print("\nSaved: outputs/tourism_recommendation_dataset.csv")
