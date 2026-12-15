import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
file_path = BASE_DIR / "Dataset" / "Transaction.xlsx"
df = pd.read_excel(file_path)

# Rating distribution
rating_counts = (
    df["Rating"]
    .value_counts()
    .sort_index()
    .reindex(range(1, 6), fill_value=0)
)

# Create chart
plt.figure(figsize=(12, 7))

bars = plt.bar(
    rating_counts.index.astype(str),
    rating_counts.values,
    edgecolor="black",
    linewidth=0.7
)

# Add data labels
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{int(height):,}",
        ha="center",
        va="bottom",
        fontsize=10
    )

plt.title(
    "Tourism Attraction Rating Distribution",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Rating (Stars)", fontsize=12)
plt.ylabel("Number of Transactions", fontsize=12)

plt.xticks([0, 1, 2, 3, 4], ["1 Star", "2 Stars", "3 Stars", "4 Stars", "5 Stars"])
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

# Save chart
output_path = BASE_DIR / "outputs" / "rating_distribution.png"

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()

print("\nRating distribution chart saved successfully!")
print("Location:", output_path)
print("\nAverage rating:", round(df["Rating"].mean(), 2))