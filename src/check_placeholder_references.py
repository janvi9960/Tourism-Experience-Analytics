import pandas as pd

# Load datasets
city = pd.read_excel("Dataset/City.xlsx")
continent = pd.read_excel("Dataset/Continent.xlsx")
country = pd.read_excel("Dataset/Country.xlsx")
region = pd.read_excel("Dataset/Region.xlsx")
mode = pd.read_excel("Dataset/Mode.xlsx")
user = pd.read_excel("Dataset/User.xlsx")
transaction = pd.read_excel("Dataset/Transaction.xlsx")

print("=" * 65)
print("PLACEHOLDER ID REFERENCE ANALYSIS")
print("=" * 65)

# City ID 0
print("\n1. CityId 0")
print("Users referencing CityId 0:",
      (user["CityId"] == 0).sum())

# Continent ID 0
print("\n2. ContinentId 0")
print("Countries referencing ContinentId 0:",
      (region["ContinentId"] == 0).sum())
print("Users referencing ContinentId 0:",
      (user["ContinentId"] == 0).sum())

# Country ID 0
print("\n3. CountryId 0")
print("Cities referencing CountryId 0:",
      (city["CountryId"] == 0).sum())
print("Users referencing CountryId 0:",
      (user["CountryId"] == 0).sum())

# Region ID 0
print("\n4. RegionId 0")
print("Countries referencing RegionId 0:",
      (country["RegionId"] == 0).sum())
print("Users referencing RegionId 0:",
      (user["RegionId"] == 0).sum())

# VisitMode ID 0
print("\n5. VisitModeId 0")
print("Transactions referencing VisitModeId 0:",
      (transaction["VisitMode"] == 0).sum())