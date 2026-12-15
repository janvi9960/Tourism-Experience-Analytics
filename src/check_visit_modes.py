import pandas as pd

transactions = pd.read_excel("Dataset/Transaction.xlsx")
modes = pd.read_excel("Dataset/Mode.xlsx")

# Count transactions by visit mode ID
mode_activity = (
    transactions["VisitMode"]
    .value_counts()
    .reset_index()
)

mode_activity.columns = [
    "VisitModeId",
    "TotalTransactions"
]

# Add visit mode names
result = mode_activity.merge(
    modes,
    on="VisitModeId",
    how="left"
)

result = result.sort_values(
    "TotalTransactions",
    ascending=False
)

print("=" * 60)
print("VISIT MODE ANALYSIS")
print("=" * 60)

print("\nVisit mode transaction counts:")

print(
    result[
        ["VisitMode", "TotalTransactions"]
    ].to_string(index=False)
)

print("\nMost popular visit mode:")
print(result.iloc[0]["VisitMode"])

print("\nTotal transactions:", len(transactions))