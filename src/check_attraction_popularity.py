import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

transaction_path = BASE_DIR / "Dataset" / "Transaction.xlsx"

attraction_path = (
    BASE_DIR / "Dataset"
    / "Additional_Data_for_Attraction_Sites"
    / "Additional_Data_for_Attraction_Sites"
    / "Updated_Item.xlsx"
)

transactions = pd.read_excel(transaction_path)
attractions = pd.read_excel(attraction_path)

print("=" * 60)
print("ATTRACTION POPULARITY ANALYSIS")
print("=" * 60)

# Count visits for each attraction
visit_counts = (
    transactions.groupby("AttractionId")
    .size()
    .reset_index(name="TotalVisits")
)

# Merge attraction names with visit counts
popularity = visit_counts.merge(
    attractions[["AttractionId", "Attraction"]],
    on="AttractionId",
    how="left"
)

# Sort by popularity
popularity = popularity.sort_values(
    "TotalVisits",
    ascending=False
)

print("\nTOP 10 MOST VISITED ATTRACTIONS")
print(
    popularity.head(10)[
        ["Attraction", "TotalVisits"]
    ].to_string(index=False)
)

print("\nLEAST VISITED ATTRACTIONS")
print(
    popularity.tail(10)[
        ["Attraction", "TotalVisits"]
    ].to_string(index=False)
)

print("\nSUMMARY")
print("Total transactions:", len(transactions))
print("Unique attractions visited:", visit_counts["AttractionId"].nunique())
print("Attraction IDs without matching names:", popularity["Attraction"].isna().sum())

print("\nMost visited attraction:")
print(popularity.iloc[0]["Attraction"])
print("Total visits:", popularity.iloc[0]["TotalVisits"])