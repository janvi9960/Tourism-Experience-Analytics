
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("outputs/tourism_recommendation_dataset.csv")

# Fill missing text fields
text_columns = [
    "Attraction",
    "AttractionType",
    "CityName",
    "AttractionAddress"
]

for column in text_columns:
    df[column] = df[column].fillna("").astype(str)

# ==========================================
# 2. CREATE COMBINED CONTENT
# ==========================================

df["CombinedFeatures"] = (
    df["Attraction"] + " " +
    df["AttractionType"] + " " +
    df["CityName"] + " " +
    df["AttractionAddress"]
)

# ==========================================
# 3. TF-IDF VECTORIZATION
# ==========================================

tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(df["CombinedFeatures"])

# ==========================================
# 4. CALCULATE SIMILARITY
# ==========================================

similarity_matrix = cosine_similarity(tfidf_matrix)

# ==========================================
# 5. RECOMMENDATION FUNCTION
# ==========================================

def recommend_attractions(attraction_name, top_n=5):

    matches = df[
        df["Attraction"].str.lower() == attraction_name.lower()
    ]

    if matches.empty:
        print("Attraction not found!")
        return

    index = matches.index[0]

    similarity_scores = list(enumerate(similarity_matrix[index]))

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = [
        item for item in similarity_scores if item[0] != index
    ]

    top_indices = [item[0] for item in similarity_scores[:top_n]]

    results = df.iloc[top_indices][
        [
            "Attraction",
            "AttractionType",
            "CityName"
        ]
    ]

    return results

# ==========================================
# 6. TEST RECOMMENDATION SYSTEM
# ==========================================

print("\nCONTENT-BASED ATTRACTION RECOMMENDATIONS")
print("=" * 60)

test_attraction = df.iloc[0]["Attraction"]

print("\nSelected Attraction:", test_attraction)

recommendations = recommend_attractions(
    test_attraction,
    top_n=5
)

print("\nRecommended Attractions:")
print(recommendations.to_string(index=False))

# ==========================================
# 7. SAVE SIMILARITY RESULTS
# ==========================================

df.to_csv(
    "outputs/content_based_attractions.csv",
    index=False
)

print("\nContent-based recommendation system created!")
print("Attractions processed:", len(df))
print("TF-IDF features:", tfidf_matrix.shape[1])
print("Saved: outputs/content_based_attractions.csv")
