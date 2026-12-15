import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
file_path = BASE_DIR / "Dataset" / "Transaction.xlsx"
df = pd.read_excel(file_path)

# Calculate yearly transactions
yearly = (
    df.groupby("VisitYear")
    .size()
    .sort_index()
)

# Create chart
plt.figure(figsize=(12, 7))

bars = plt.bar(
    yearly.index.astype(str),
    yearly.values,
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
        fontsize=9
    )

plt.title("Yearly Tourism Transaction Trends", fontsize=16, fontweight="bold")
plt.xlabel("Year", fontsize=12)
plt.ylabel("Number of Transactions", fontsize=12)

plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

# Save chart
output_path = BASE_DIR / "outputs" / "yearly_transaction_trends.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")

plt.show()

print("\nYearly transaction chart saved successfully!")
print("Location:", output_path)