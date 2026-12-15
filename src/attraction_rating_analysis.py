
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset paths
transaction_path = BASE_DIR / "Dataset" / "Transaction.xlsx"
item_path = BASE_DIR / "Dataset" / "Item.xlsx"

# Output directory
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load datasets
transactions = pd.read_excel(transaction_path)
items = pd.read_excel(item_path)

# Merge datasets
df = transactions.merge(items, on="AttractionId")

# Calculate attraction ratings
result = (
    df.groupby("Attraction")
    .agg(
        Total_Visits=("TransactionId", "count"),
        Average_Rating=("Rating", "mean"),
        Unique_Visitors=("UserId", "nunique")
    )
    .reset_index()
    .sort_values("Average_Rating", ascending=False)
)

# Save results
result.to_csv(
    OUTPUT_DIR / "attraction_rating_analysis.csv",
    index=False
)

# Display results
print("\nATTRACTION RATING ANALYSIS")
print("=" * 65)
print(result.to_string(index=False))

print("\nHighest Rated Attraction:")
print(result.iloc[0]["Attraction"])
print("Average Rating:", round(result.iloc[0]["Average_Rating"], 2))

print("\nLowest Rated Attraction:")
print(result.iloc[-1]["Attraction"])
print("Average Rating:", round(result.iloc[-1]["Average_Rating"], 2))

# Create chart
plt.figure(figsize=(12, 8))

plt.barh(
    result["Attraction"],
    result["Average_Rating"]
)

plt.xlabel("Average Rating")
plt.ylabel("Attraction")
plt.title("Average Ratings of Tourist Attractions")
plt.xlim(0, 5)

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "attraction_rating_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nAnalysis completed successfully!")
print("CSV and chart saved in outputs folder.")
