
import pandas as pd
from pathlib import Path

# Dataset folder path
DATASET_PATH = Path("Dataset")

# Excel dataset files
files = {
    "City": DATASET_PATH / "City.xlsx",
    "Continent": DATASET_PATH / "Continent.xlsx",
    "Country": DATASET_PATH / "Country.xlsx",
    "Item": DATASET_PATH / "Item.xlsx",
    "Mode": DATASET_PATH / "Mode.xlsx",
    "Region": DATASET_PATH / "Region.xlsx",
    "Transaction": DATASET_PATH / "Transaction.xlsx",
    "Type": DATASET_PATH / "Type.xlsx",
    "User": DATASET_PATH / "User.xlsx",
    "Updated_Item": DATASET_PATH / "Additional_Data_for_Attraction_Sites" / "Additional_Data_for_Attraction_Sites" / "Updated_Item.xlsx"
}

# Inspect every dataset
for name, file_path in files.items():
    print("\n" + "=" * 60)
    print(f"DATASET: {name}")
    print("=" * 60)

    if not file_path.exists():
        print("File not found:", file_path)
        continue

    df = pd.read_excel(file_path)

    print("\nShape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nData types:")
    print(df.dtypes)
