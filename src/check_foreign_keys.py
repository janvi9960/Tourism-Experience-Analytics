import pandas as pd

# Load datasets
city = pd.read_excel("Dataset/City.xlsx")
continent = pd.read_excel("Dataset/Continent.xlsx")
country = pd.read_excel("Dataset/Country.xlsx")
region = pd.read_excel("Dataset/Region.xlsx")
mode = pd.read_excel("Dataset/Mode.xlsx")
user = pd.read_excel("Dataset/User.xlsx")
transaction = pd.read_excel("Dataset/Transaction.xlsx")

# Define foreign-key relationships
checks = [
    ("City", city, "CountryId", country, "CountryId"),
    ("Country", country, "RegionId", region, "RegionId"),
    ("Region", region, "ContinentId", continent, "ContinentId"),
    ("User", user, "ContinentId", continent, "ContinentId"),
    ("User", user, "RegionId", region, "RegionId"),
    ("User", user, "CountryId", country, "CountryId"),
    ("User", user, "CityId", city, "CityId"),
    ("Transaction", transaction, "UserId", user, "UserId"),
    ("Transaction", transaction, "AttractionId",
     pd.read_excel(
         "Dataset/Additional_Data_for_Attraction_Sites/"
         "Additional_Data_for_Attraction_Sites/Updated_Item.xlsx"
     ), "AttractionId"),
    ("Transaction", transaction, "VisitMode", mode, "VisitModeId"),
]

print("=" * 65)
print("FOREIGN KEY VALIDATION")
print("=" * 65)

for child_name, child_df, child_col, parent_df, parent_col in checks:
    parent_ids = set(parent_df[parent_col].dropna())
    child_ids = set(child_df[child_col].dropna())

    missing = child_ids - parent_ids

    print(f"\n{child_name}.{child_col} -> {parent_col}")
    print("Missing references:", len(missing))

    if missing:
        print("Missing ID examples:", list(missing)[:10])
    else:
        print("All references are valid.")