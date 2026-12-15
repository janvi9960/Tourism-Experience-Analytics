import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
file_path = BASE_DIR / "Dataset" / "Transaction.xlsx"

df = pd.read_excel(file_path)

print("=" * 60)
print("TOURISM TRANSACTION TIME TREND ANALYSIS")
print("=" * 60)

# Yearly transaction analysis
print("\nYEARLY TRANSACTIONS")

yearly = (
    df.groupby("VisitYear")
    .size()
    .sort_index()
)

print(yearly.to_string())

# Monthly transaction analysis
print("\nMONTHLY TRANSACTIONS")

monthly = (
    df.groupby("VisitMonth")
    .size()
    .sort_index()
)

print(monthly.to_string())

# Year-wise and month-wise analysis
print("\nYEAR-MONTH TRANSACTION TREND")

year_month = (
    df.groupby(["VisitYear", "VisitMonth"])
    .size()
    .reset_index(name="TotalTransactions")
    .sort_values(["VisitYear", "VisitMonth"])
)

print(year_month.to_string(index=False))

# Highest transaction year
print("\nHIGHEST TRANSACTION YEAR")
print(yearly.idxmax(), "-", yearly.max(), "transactions")

# Most popular month
print("\nMOST POPULAR MONTH")
print(monthly.idxmax(), "-", monthly.max(), "transactions")

print("\nTotal transactions:", len(df))