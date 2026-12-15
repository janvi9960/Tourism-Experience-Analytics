import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

attraction_path = (
    BASE_DIR / "Dataset"
    / "Additional_Data_for_Attraction_Sites"
    / "Additional_Data_for_Attraction_Sites"
    / "Updated_Item.xlsx"
)

attractions = pd.read_excel(attraction_path)

print("=" * 60)
print("TEXT CATEGORY VALIDATION")
print("=" * 60)

text_categories = attractions[
    attractions["AttractionTypeId"].apply(lambda x: isinstance(x, str))
]

for category in sorted(text_categories["AttractionTypeId"].unique()):
    print(f"\nCATEGORY: {category}")

    records = text_categories[
        text_categories["AttractionTypeId"] == category
    ]

    print("Total records:", len(records))

    print(
        records[["Attraction", "AttractionTypeId"]]
        .head(10)
        .to_string(index=False)
    )

print("\nTotal text category records:", len(text_categories))