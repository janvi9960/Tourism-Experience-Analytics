import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
file_path = BASE_DIR / "Dataset" / "Transaction.xlsx"
df = pd.read_excel(file_path)

print("=" * 60)
print("ATTRACTION RATING ANALYSIS")
print("=" * 60)

# Basic rating statistics
print("\nRATING SUMMARY")
print(df["Rating"].describe())

# Rating frequency
print("\nRATING DISTRIBUTION")
rating_counts = df["Rating"].value_counts().sort_index()
print(rating_counts.to_string())

# Average rating
print("\nAVERAGE RATING")
print(round(df["Rating"].mean(), 2))

# Highest and lowest ratings
print("\nHIGHEST RATING")
print(df["Rating"].max())

print("\nLOWEST RATING")
print(df["Rating"].min())

# Missing ratings
print("\nMISSING RATINGS")
print(df["Rating"].isna().sum())

# Most common rating
print("\nMOST COMMON RATING")
print(rating_counts.idxmax(), "-", rating_counts.max(), "transactions")

print("\nTotal records:", len(df))