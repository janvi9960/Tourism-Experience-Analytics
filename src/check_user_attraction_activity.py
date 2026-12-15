import pandas as pd

transactions = pd.read_excel("Dataset/Transaction.xlsx")

item_path = (
    "Dataset/Additional_Data_for_Attraction_Sites/"
    "Additional_Data_for_Attraction_Sites/Updated_Item.xlsx"
)

items = pd.read_excel(item_path)

# Count transactions for each attraction
activity = (
    transactions.groupby("AttractionId")
    .size()
    .reset_index(name="TotalTransactions")
)

# Join attraction names
result = activity.merge(
    items[["AttractionId", "Attraction"]],
    on="AttractionId",
    how="left"
)

# Display top 10 attractions
result = result.sort_values(
    "TotalTransactions",
    ascending=False
)

print("=" * 65)
print("TOP 10 MOST VISITED ATTRACTIONS")
print("=" * 65)

print(
    result.head(10)[
        ["AttractionId", "Attraction", "TotalTransactions"]
    ].to_string(index=False)
)