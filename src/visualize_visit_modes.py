import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

transactions = pd.read_excel("Dataset/Transaction.xlsx")
modes = pd.read_excel("Dataset/Mode.xlsx")

mode_counts = (
    transactions["VisitMode"]
    .value_counts()
    .reset_index()
)

mode_counts.columns = ["VisitModeId", "TotalTransactions"]

mode_data = mode_counts.merge(
    modes,
    on="VisitModeId",
    how="left"
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=mode_data,
    x="VisitMode",
    y="TotalTransactions"
)

plt.title("Distribution of Transactions by Visit Mode")
plt.xlabel("Visit Mode")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    "outputs/visit_mode_distribution.png",
    dpi=300
)

plt.show()

print("Visit mode chart saved successfully.")