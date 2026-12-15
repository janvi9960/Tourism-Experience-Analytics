import pandas as pd

transactions = pd.read_excel("Dataset/Transaction.xlsx")

print("=" * 65)
print("TRANSACTION VALUE VALIDATION")
print("=" * 65)

# Check rating
print("\n1. Rating")
print("Minimum rating:", transactions["Rating"].min())
print("Maximum rating:", transactions["Rating"].max())
print("Invalid ratings:",
      len(transactions[
          ~transactions["Rating"].between(1, 5)
      ]))

# Check visit year
print("\n2. VisitYear")
print("Minimum year:", transactions["VisitYear"].min())
print("Maximum year:", transactions["VisitYear"].max())
print("Invalid years:",
      len(transactions[
          ~transactions["VisitYear"].between(2000, 2030)
      ]))

# Check visit month
print("\n3. VisitMonth")
print("Minimum month:", transactions["VisitMonth"].min())
print("Maximum month:", transactions["VisitMonth"].max())
print("Invalid months:",
      len(transactions[
          ~transactions["VisitMonth"].between(1, 12)
      ]))

# Check visit mode
print("\n4. VisitMode")
print("Unique visit mode IDs:",
      sorted(transactions["VisitMode"].unique()))

print("\nVisit mode frequency:")
print(transactions["VisitMode"].value_counts().sort_index())

# Check rating distribution
print("\n5. Rating distribution")
print(transactions["Rating"].value_counts().sort_index())