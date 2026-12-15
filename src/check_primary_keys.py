import pandas as pd

datasets = {
    "City": ("Dataset/City.xlsx", "CityId"),
    "Continent": ("Dataset/Continent.xlsx", "ContinentId"),
    "Country": ("Dataset/Country.xlsx", "CountryId"),
    "Mode": ("Dataset/Mode.xlsx", "VisitModeId"),
    "Region": ("Dataset/Region.xlsx", "RegionId"),
    "Type": ("Dataset/Type.xlsx", "AttractionTypeId"),
    "User": ("Dataset/User.xlsx", "UserId"),
    "Transaction": ("Dataset/Transaction.xlsx", "TransactionId"),
}

print("=" * 65)
print("PRIMARY KEY UNIQUENESS CHECK")
print("=" * 65)

for name, (path, key) in datasets.items():
    df = pd.read_excel(path)

    total = len(df)
    unique = df[key].nunique()
    duplicates = df[key].duplicated().sum()

    print(f"\nDataset: {name}")
    print(f"Total records: {total}")
    print(f"Unique {key}: {unique}")
    print(f"Duplicate IDs: {duplicates}")