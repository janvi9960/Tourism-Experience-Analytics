import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
file_path = BASE_DIR / "Dataset" / "Transaction.xlsx"
df = pd.read_excel(file_path)

# Monthly transaction analysis
monthly = (
    df.groupby("VisitMonth")
    .size()
    .reindex(range(1, 13), fill_value=0)
)

month_names = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
]

# Create chart
plt.figure(figsize=(12, 7))

bars = plt.bar(
    month_names,
    monthly.values,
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

plt.title("Monthly Tourism Transaction Distribution",
          fontsize=16, fontweight="bold")
plt.xlabel("Month", fontsize=12)
plt.ylabel("Number of Transactions", fontsize=12)

plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()

# Save chart
output_path = BASE_DIR / "outputs" / "monthly_transaction_trends.png"

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()

print("\nMonthly transaction chart saved successfully!")
print("Location:", output_path)

print("\nMost popular month:", month_names[monthly.values.argmax()])
print("Transactions:", monthly.max())