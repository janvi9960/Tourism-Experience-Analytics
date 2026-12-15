
import pandas as pd

# ==========================================
# 1. LOAD RECOMMENDATION DATASET
# ==========================================

df = pd.read_csv("outputs/tourism_recommendation_dataset.csv")

# Keep attractions with historical ratings
rated = df.dropna(subset=["AverageRating"]).copy()

# ==========================================
# 2. CALCULATE WEIGHTED POPULARITY SCORE
# ==========================================

# Average rating across rated attractions
C = rated["AverageRating"].mean()

# Minimum visit threshold (60th percentile)
m = rated["VisitCount"].quantile(0.60)

# Weighted rating formula
rated["PopularityScore"] = (
    (rated["VisitCount"] / (rated["VisitCount"] + m))
    * rated["AverageRating"]
    +
    (m / (rated["VisitCount"] + m)) * C
)

# ==========================================
# 3. SORT RECOMMENDATIONS
# ==========================================

recommendations = rated.sort_values(
    by="PopularityScore",
    ascending=False
)

# ==========================================
# 4. SELECT TOP 10 ATTRACTIONS
# ==========================================

top_10 = recommendations[
    [
        "AttractionId",
        "Attraction",
        "AttractionType",
        "CityName",
        "VisitCount",
        "AverageRating",
        "PopularityScore"
    ]
].head(10)

# ==========================================
# 5. SAVE RESULTS
# ==========================================

top_10.to_csv(
    "outputs/top_10_popular_attractions.csv",
    index=False
)

recommendations.to_csv(
    "outputs/popularity_recommendation_results.csv",
    index=False
)

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\nPOPULARITY-BASED RECOMMENDATION SYSTEM")
print("=" * 60)

print("\nTotal attractions with historical ratings:",
      len(rated))

print("\nOverall average rating:", round(C, 2))
print("Minimum visit threshold:", round(m, 2))

print("\nTOP 10 POPULAR ATTRACTIONS")
print("=" * 60)

print(top_10.to_string(index=False))

print("\nRecommendation results saved successfully!")
