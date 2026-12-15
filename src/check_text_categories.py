
import pandas as pd

file_path = (
    "Dataset/Additional_Data_for_Attraction_Sites/"
    "Additional_Data_for_Attraction_Sites/Updated_Item.xlsx"
)

df = pd.read_excel(file_path)

# Identify records containing text categories
numeric_values = pd.to_numeric(
    df["AttractionTypeId"], errors="coerce"
)

text_records = df[numeric_values.isna()].copy()

print("=" * 55)
print("TEXT-BASED ATTRACTION CATEGORY ANALYSIS")
print("=" * 55)

print("\nTotal text-based records:")
print(len(text_records))

print("\nUnique text categories:")
print(text_records["AttractionTypeId"].nunique())

print("\nCategory counts:")
print(text_records["AttractionTypeId"].value_counts())

print("\nUnique category names:")
print(sorted(text_records["AttractionTypeId"].unique()))
