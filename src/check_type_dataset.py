
import pandas as pd

df = pd.read_excel("Dataset/Type.xlsx")

print("TYPE DATASET")
print("=" * 50)

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nAll records:")
print(df.to_string(index=False))

print("\nData types:")
print(df.dtypes)
