
import pandas as pd

item = pd.read_excel("Dataset/Item.xlsx")

updated = pd.read_excel(
    "Dataset/Additional_Data_for_Attraction_Sites/"
    "Additional_Data_for_Attraction_Sites/Updated_Item.xlsx"
)

# Select records with numeric attraction type IDs
numeric_ids = pd.to_numeric(
    updated["AttractionTypeId"], errors="coerce"
)

numeric_records = updated[numeric_ids.notna()].copy()

# Display numeric records
print("NUMERIC ATTRACTION TYPE RECORDS")
print("=" * 60)

print(numeric_records.to_string(index=False))

# Compare with original Item dataset
print("\nCOMPARISON WITH ORIGINAL ITEM DATASET")
print("=" * 60)

comparison = item.merge(
    numeric_records,
    on="AttractionId",
    how="outer",
    suffixes=("_original", "_updated"),
    indicator=True
)

print(comparison["_merge"].value_counts())

print("\nAttraction type comparison:")
print(
    comparison[
        [
            "AttractionId",
            "AttractionTypeId_original",
            "AttractionTypeId_updated",
            "_merge"
        ]
    ].to_string(index=False)
)

