
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
transaction_path = BASE_DIR / "Dataset" / "Transaction.xlsx"

# Output directory
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_excel(transaction_path)

# Month names
month_names = {
    1: "January", 2: "February", 3: "March",
    4: "April", 5: "May", 6: "June",
    7: "July", 8: "August", 9: "September",
    10: "October", 11: "November", 12: "December"
}

# Monthly tourism analysis
result = (
    df.groupby("VisitMonth")
    .agg(
        Total_Visits=("TransactionId", "count"),
        Unique_Visitors=("UserId", "nunique")
    )
    .reset_index()
)

result["Month"] = result["VisitMonth"].map(month_names)
result = result.sort_values("VisitMonth")

# Save results
result.to_csv(
    OUTPUT_DIR / "monthly_tourism_trends.csv",
    index=False
)

# Display results
print("\nMONTHLY TOURISM TRENDS")
print("=" * 55)
print(result[["Month", "Total_Visits", "Unique_Visitors"]].to_string(index=False))

# Highest and lowest months
highest = result.loc[result["Total_Visits"].idxmax()]
lowest = result.loc[result["Total_Visits"].idxmin()]

print("\nMonth with highest visits:", highest["Month"])
print("Total visits:", highest["Total_Visits"])

print("\nMonth with lowest visits:", lowest["Month"])
print("Total visits:", lowest["Total_Visits"])

# Create chart
plt.figure(figsize=(12, 6))

plt.plot(
    result["Month"],
    result["Total_Visits"],
    marker="o",
    linewidth=2
)

plt.xlabel("Month")
plt.ylabel("Total Visits")
plt.title("Monthly Tourism Visit Trends")
plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

# Save chart
plt.savefig(
    OUTPUT_DIR / "monthly_tourism_trends.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nAnalysis completed successfully!")
print("CSV and chart saved in outputs folder.")
