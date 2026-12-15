
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset paths
transaction_path = BASE_DIR / "Dataset" / "Transaction.xlsx"
item_path = BASE_DIR / "Dataset" / "Item.xlsx"
type_path = BASE_DIR / "Dataset" / "Type.xlsx"

# Output directory
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load datasets
transactions = pd.read_excel(transaction_path)
items = pd.read_excel(item_path)
types = pd.read_excel(type_path)

# Merge datasets
df = transactions.merge(items, on="AttractionId")
df = df.merge(types, on="AttractionTypeId")

# Category analysis
result = (
    df.groupby("AttractionType")
    .agg(
        Total_Visits=("TransactionId", "count"),
        Average_Rating=("Rating", "mean"),
        Unique_Visitors=("UserId", "nunique")
    )
    .reset_index()
    .sort_values("Total_Visits", ascending=False)
)

# Save analysis results
result.to_csv(
    OUTPUT_DIR / "attraction_category_popularity.csv",
    index=False
)

# Display results
print("\nATTRACTION CATEGORY POPULARITY")
print("=" * 60)
print(result.to_string(index=False))

# Create visualization
plt.figure(figsize=(14, 8))

plt.barh(
    result["AttractionType"],
    result["Total_Visits"]
)

plt.xlabel("Total Visits")
plt.ylabel("Attraction Category")
plt.title("Tourism Attraction Category Popularity")

plt.gca().invert_yaxis()
plt.tight_layout()

# Save chart
plt.savefig(
    OUTPUT_DIR / "attraction_category_popularity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nAnalysis completed successfully!")
print("CSV saved in outputs folder.")
print("Chart saved in outputs folder.")
