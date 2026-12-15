
import pandas as pd

# Load both attraction datasets
item = pd.read_excel("Dataset/Item.xlsx")

updated_item = pd.read_excel(
    "Dataset/Additional_Data_for_Attraction_Sites/"
    "Additional_Data_for_Attraction_Sites/Updated_Item.xlsx"
)

print("=" * 60)
print("ATTRACTION DATASET COMPARISON")
print("=" * 60)

# Compare dataset sizes
print("\n1. Dataset Shapes")
print("Item:", item.shape)
print("Updated Item:", updated_item.shape)

# Compare attraction IDs
item_ids = set(item["AttractionId"])
updated_ids = set(updated_item["AttractionId"])

print("\n2. Attraction ID Comparison")
print("Common Attraction IDs:", len(item_ids & updated_ids))
print("Only in Item:", len(item_ids - updated_ids))
print("Only in Updated Item:", len(updated_ids - item_ids))

# Check duplicate attraction IDs
print("\n3. Duplicate Attraction IDs")
print("Item:", item["AttractionId"].duplicated().sum())
print("Updated Item:", updated_item["AttractionId"].duplicated().sum())

# Check data types
print("\n4. Updated Item Data Types")
print(updated_item.dtypes)

# Check attraction type values
print("\n5. AttractionTypeId Sample Values")
print(updated_item["AttractionTypeId"].head(15).tolist())

# Check missing values
print("\n6. Missing Values in Updated Item")
print(updated_item.isnull().sum())

print("\nComparison completed.")
