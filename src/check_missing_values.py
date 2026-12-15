import pandas as pd

city = pd.read_excel("Dataset/City.xlsx")
user = pd.read_excel("Dataset/User.xlsx")

print("=" * 60)
print("RECORDS WITH MISSING VALUES")
print("=" * 60)

print("\n1. CITY DATASET")
missing_city = city[city["CityName"].isnull()]
print(missing_city.to_string(index=False))

print("\n2. USER DATASET")
missing_user = user[user["CityId"].isnull()]
print(missing_user.to_string(index=False))