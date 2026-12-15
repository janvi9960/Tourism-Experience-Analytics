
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

# Year-wise analysis
result = (
    df.groupby("VisitYear")
    .agg(
        Total_Visits=("TransactionId", "count"),
        Unique_Visitors=("UserId", "nunique"),
        Average_Rating=("Rating", "mean")
    )
    .reset_index()
    .sort_values("VisitYear")
)

# Save results
result.to_csv(
    OUTPUT_DIR / "yearly_tourism_trends.csv",
    index=False
)

# Display results
print("\nYEAR-WISE TOURISM TRENDS")
print("=" * 60)
print(result.to_string(index=False))

# Highest and lowest years
highest = result.loc[result["Total_Visits"].idxmax()]
lowest = result.loc[result["Total_Visits"].idxmin()]

print("\nYear with highest visits:", int(highest["VisitYear"]))
print("Total visits:", highest["Total_Visits"])

print("\nYear with lowest visits:", int(lowest["VisitYear"]))
print("Total visits:", lowest["Total_Visits"])

# Create chart
plt.figure(figsize=(12, 6))

plt.bar(
    result["VisitYear"].astype(str),
    result["Total_Visits"]
)

plt.xlabel("Year")
plt.ylabel("Total Visits")
plt.title("Year-wise Tourism Visit Trends")
plt.xticks(rotation=45)
plt.tight_layout()

# Save chart
plt.savefig(
    OUTPUT_DIR / "yearly_tourism_trends.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nAnalysis completed successfully!")
print("CSV and chart saved in outputs folder.")
