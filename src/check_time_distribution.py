import pandas as pd

transactions = pd.read_excel("Dataset/Transaction.xlsx")

print("=" * 60)
print("TRANSACTION TIME DISTRIBUTION")
print("=" * 60)

# Transactions by year
print("\n1. Transactions by Year")

year_count = (
    transactions.groupby("VisitYear")
    .size()
    .reset_index(name="TotalTransactions")
)

print(year_count.to_string(index=False))

# Transactions by month
print("\n2. Transactions by Month")

month_count = (
    transactions.groupby("VisitMonth")
    .size()
    .reset_index(name="TotalTransactions")
)

print(month_count.to_string(index=False))

# Year and month combination
print("\n3. Transactions by Year and Month")

year_month = pd.crosstab(
    transactions["VisitYear"],
    transactions["VisitMonth"]
)

print(year_month.to_string())