
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "outputs" / "tourism_recommendation_dataset.csv"


def normalize_category(category):
    category = str(category).lower().strip()

    if category in ["beach", "beaches"]:
        return "beach"

    return category


def load_recommendation_data():
    df = pd.read_csv(DATA_PATH)

    for column in ["Attraction", "AttractionType", "CityName"]:
        df[column] = (
            df[column].fillna("").astype(str).str.strip()
        )

    df["NormalizedType"] = df["AttractionType"].apply(
        normalize_category
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    name_matrix = vectorizer.fit_transform(df["Attraction"])

    similarity_matrix = cosine_similarity(name_matrix)

    return df, similarity_matrix


def recommend_attractions(
    df,
    similarity_matrix,
    attraction_name,
    top_n=5
):
    matches = df[
        df["Attraction"].str.lower() == attraction_name.lower()
    ]

    if matches.empty:
        return pd.DataFrame(), "Attraction not found"

    index = matches.index[0]

    selected_type = df.loc[index, "NormalizedType"]
    selected_city = df.loc[index, "CityName"].lower()

    results = df.drop(index=index).copy()

    # Category similarity
    results["CategoryScore"] = (
        results["NormalizedType"] == selected_type
    ).astype(float)

    # Attraction name similarity
    results["NameScore"] = similarity_matrix[index][
        results.index
    ]

    # City similarity
    results["CityScore"] = (
        results["CityName"].str.lower() == selected_city
    ).astype(float)

    # Combined similarity score
    results["SimilarityScore"] = (
        0.70 * results["CategoryScore"]
        + 0.25 * results["NameScore"]
        + 0.05 * results["CityScore"]
    )

    # Same-category recommendations
    same_category = results[
        results["CategoryScore"] == 1
    ].copy()

    if not same_category.empty:

        recommendation_type = "Same-category recommendations"

        final_results = same_category.sort_values(
            by="SimilarityScore",
            ascending=False
        ).head(top_n)

    else:

        recommendation_type = (
            "Alternative recommendations "
            "(no same-category attractions available)"
        )

        # Filter weak name-based matches
        alternatives = results[
            results["NameScore"] >= 0.10
        ].copy()

        # Prioritize name similarity and then city similarity
        final_results = alternatives.sort_values(
            by=["NameScore", "CityScore"],
            ascending=[False, False]
        ).head(top_n)

    # Select final display columns
    final_results = final_results[
        [
            "Attraction",
            "AttractionType",
            "CityName",
            "SimilarityScore"
        ]
    ].copy()

    final_results["RecommendationType"] = recommendation_type

    return final_results, recommendation_type
