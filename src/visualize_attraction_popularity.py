import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

transaction_path = BASE_DIR / "Dataset" / "Transaction.xlsx"

attraction_path = (
    BASE_DIR / "Dataset"
    / "Additional_Data_for_Attraction_Sites"
    / "Additional_Data_for_Attraction_Sites"
    / "Updated_Item.xlsx"
)

# Load datasets
transactions = pd.read_excel(transaction_path)
attractions = pd.read_excel(attraction_path)

# Count attraction visits
visit_counts = (
    transactions.groupby("AttractionId")
    .size()
    .reset_index(name="TotalVisits")
)

# Merge attraction names
popularity = visit_counts.merge(
    attractions[["AttractionId", "Attraction"]],
    on="AttractionId",
    how="left"
)

# Select top 10
top_10 = popularity.nlargest(10, "TotalVisits").sort_values(
    "TotalVisits",
    ascending=True
)

# Create horizontal bar chart
plt.figure(figsize=(13, 8))

bars = plt.barh(
    top_10["Attraction"],
    top_10["TotalVisits"],
    edgecolor="black",
    linewidth=0.7
)

# Add data labels
for bar in bars:
    width = bar.get_width()
    plt.text(
        width + 50,
        bar.get_y() + bar.get_height() / 2,
        f"{int(width):,}",
        va="center",
        fontsize=9
    )

plt.title(
    "Top 10 Most Visited Tourism Attractions",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Number of Visits", fontsize=12)
plt.ylabel("Tourism Attraction", fontsize=12)

plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()

# Save chart
output_path = BASE_DIR / "outputs" / "top_10_attractions.png"

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()

print("\nAttraction popularity chart saved successfully!")
print("Location:", output_path)

print("\nMost visited attraction:")
print(top_10.iloc[-1]["Attraction"])
print("Visits:", top_10.iloc[-1]["TotalVisits"])