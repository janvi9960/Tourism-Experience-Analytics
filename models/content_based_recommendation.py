
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("outputs/tourism_recommendation_dataset.csv")

for column in ["Attraction", "AttractionType", "CityName"]:
    df[column] = df[column].fillna("").astype(str).str.strip()


# ==========================================
# 2. NORMALIZE CATEGORIES
# ==========================================

def normalize_category(category):
    category = category.lower().strip()

    category_mapping = {
        "beach": "beach",
        "beaches": "beach"
    }

    return category_mapping.get(category, category)


df["NormalizedType"] = df["AttractionType"].apply(normalize_category)


# ==========================================
# 3. TF-IDF NAME SIMILARITY
# ==========================================

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

name_matrix = vectorizer.fit_transform(df["Attraction"])

name_similarity = cosine_similarity(name_matrix)


# ==========================================
# 4. RECOMMENDATION FUNCTION
# ==========================================

def recommend_attractions(attraction_name, top_n=5):

    matches = df[
        df["Attraction"].str.lower() == attraction_name.lower()
    ]

    if matches.empty:
        print("Attraction not found!")
        return pd.DataFrame()

    index = matches.index[0]

    selected_type = df.loc[index, "NormalizedType"]
    selected_city = df.loc[index, "CityName"].lower()

    results = df.drop(index=index).copy()

    # Category similarity
    results["CategoryScore"] = (
        results["NormalizedType"] == selected_type
    ).astype(float)

    # Name similarity
    results["NameScore"] = name_similarity[index][results.index]

    # City similarity
    results["CityScore"] = (
        results["CityName"].str.lower() == selected_city
    ).astype(float)

    # Weighted score
    results["SimilarityScore"] = (
        0.70 * results["CategoryScore"]
        + 0.25 * results["NameScore"]
        + 0.05 * results["CityScore"]
    )

    # Separate same-category recommendations
    same_category = results[
        results["CategoryScore"] == 1
    ].copy()

    if len(same_category) > 0:

        recommendation_type = "Same-category recommendations"

        final_results = same_category.sort_values(
            by="SimilarityScore",
            ascending=False
        ).head(top_n)

    else:

        recommendation_type = "Alternative recommendations (no same-category attractions available)"

        final_results = results.sort_values(
            by="NameScore",
            ascending=False
        ).head(top_n)

    final_results = final_results[
        [
            "Attraction",
            "AttractionType",
            "CityName",
            "SimilarityScore"
        ]
    ].copy()

    final_results["RecommendationType"] = recommendation_type

    return final_results


# ==========================================
# 5. TEST RECOMMENDATION SYSTEM
# ==========================================

print("\nCONTENT-BASED TOURISM RECOMMENDATION SYSTEM")
print("=" * 70)

# Change this name to test another attraction
test_attraction = "Kuta Beach - Bali"

print("\nSelected Attraction:", test_attraction)

recommendations = recommend_attractions(
    test_attraction,
    top_n=5
)

print("\nRecommended Attractions:")

if not recommendations.empty:
    print(recommendations.to_string(index=False))
else:
    print("No recommendations available.")


# ==========================================
# 6. SAVE RESULTS
# ==========================================

df.to_csv(
    "outputs/content_based_attractions.csv",
    index=False
)

recommendations.to_csv(
    "outputs/content_based_recommendations.csv",
    index=False
)

print("\nAttractions processed:", len(df))
print("TF-IDF features:", name_matrix.shape[1])

print("\nRecommendation system completed!")

