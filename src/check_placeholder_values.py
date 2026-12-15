import pandas as pd

datasets = {
    "City": ("Dataset/City.xlsx", ["CityName"]),
    "Continent": ("Dataset/Continent.xlsx", ["Continent"]),
    "Country": ("Dataset/Country.xlsx", ["Country"]),
    "Mode": ("Dataset/Mode.xlsx", ["VisitMode"]),
    "Region": ("Dataset/Region.xlsx", ["Region"]),
}

print("=" * 65)
print("PLACEHOLDER VALUE ANALYSIS")
print("=" * 65)

for name, (path, columns) in datasets.items():
    df = pd.read_excel(path)

    print(f"\nDataset: {name}")

    for column in columns:
        placeholders = df[
            df[column].astype(str).str.strip() == "-"
        ]

        print(f"\nColumn: {column}")
        print("Placeholder records:", len(placeholders))

        if not placeholders.empty:
            print(placeholders.to_string(index=False))