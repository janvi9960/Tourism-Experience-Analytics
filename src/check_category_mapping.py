import pandas as pd

item_path = (
    "Dataset/Additional_Data_for_Attraction_Sites/"
    "Additional_Data_for_Attraction_Sites/Updated_Item.xlsx"
)

transaction_path = "Dataset/Transaction.xlsx"

items = pd.read_excel(item_path)
transactions = pd.read_excel(transaction_path)

item_ids = set(items["AttractionId"])
transaction_ids = set(transactions["AttractionId"])

missing_ids = transaction_ids - item_ids

print("=" * 60)
print("ATTRACTION ID REFERENTIAL INTEGRITY CHECK")
print("=" * 60)

print("Unique attraction IDs in Updated_Item:", len(item_ids))
print("Unique attraction IDs in Transaction:", len(transaction_ids))
print("Transaction IDs missing from Updated_Item:", len(missing_ids))

if missing_ids:
    print("\nMissing IDs:", sorted(missing_ids))
else:
    print("\nAll transaction attraction IDs exist in Updated_Item.")