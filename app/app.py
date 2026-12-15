
import streamlit as st
import pandas as pd
import joblib
import sys
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

sys.path.insert(0, str(BASE_DIR / "app"))

from recommendation import (
    load_recommendation_data,
    recommend_attractions
)

# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide"
)

# ==========================================
# 3. LOAD MACHINE LEARNING MODELS
# ==========================================

@st.cache_resource
def load_models():

    rating_model = joblib.load(
        MODEL_DIR / "tourist_rating_model.pkl"
    )

    mode_model = joblib.load(
        MODEL_DIR / "tourist_visit_mode_model.pkl"
    )

    return rating_model, mode_model


@st.cache_resource
def load_recommendations():

    return load_recommendation_data()


rating_model, mode_model = load_models()

recommendation_df, similarity_matrix = load_recommendations()

# ==========================================
# 4. APPLICATION HEADER
# ==========================================

st.title("🌍 Tourism Experience Analytics")

st.subheader(
    "Machine Learning Prediction & Recommendation System"
)

st.write(
    "Explore tourist rating predictions, visit mode predictions "
    "and personalized attraction recommendations."
)

st.divider()

# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Navigation")

section = st.sidebar.selectbox(
    "Select Module",
    [
        "Home",
        "Tourist Rating Prediction",
        "Visit Mode Prediction",
        "Attraction Recommendation"
    ]
)

# ==========================================
# 6. INPUT FEATURE FUNCTION
# ==========================================

def get_features(include_mode=False):

    data = {
        "VisitYear": st.number_input(
            "Visit Year",
            min_value=2000,
            max_value=2035,
            value=2025
        ),

        "VisitMonth": st.selectbox(
            "Visit Month",
            list(range(1, 13))
        ),

        "ContinentId": st.number_input(
            "Continent ID",
            min_value=1,
            value=1
        ),

        "RegionId": st.number_input(
            "Region ID",
            min_value=1,
            value=1
        ),

        "CountryId": st.number_input(
            "Country ID",
            min_value=1,
            value=1
        ),

        "CityId": st.number_input(
            "City ID",
            min_value=1,
            value=1
        ),

        "AttractionCityId": st.number_input(
            "Attraction City ID",
            min_value=1,
            value=1
        ),

        "AttractionTypeId": st.number_input(
            "Attraction Type ID",
            min_value=1,
            value=1
        )
    }

    if include_mode:

        data["VisitMode"] = st.number_input(
            "Visit Mode ID",
            min_value=1,
            value=2
        )

    return pd.DataFrame([data])


# ==========================================
# 7. HOME PAGE
# ==========================================

if section == "Home":

    st.header("Welcome to Tourism Experience Analytics")

    st.write(
        "This application demonstrates machine learning "
        "techniques developed using tourism datasets."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("ML Modules", "3")
    col2.metric("Prediction Models", "2")
    col3.metric("Recommendation Methods", "2")

    st.divider()

    st.subheader("Project Modules")

    st.markdown("""
    **1. Tourist Rating Prediction**

    Predicts tourist attraction ratings using a trained
    Random Forest Regression model.

    **2. Visit Mode Prediction**

    Predicts the tourist visit mode using a trained
    Gradient Boosting Classification model.

    **3. Attraction Recommendation**

    Recommends popular and similar tourist attractions
    using popularity-based and content-based methods.
    """)

    st.info(
        "Select a module from the sidebar to get started."
    )


# ==========================================
# 8. TOURIST RATING PREDICTION
# ==========================================

elif section == "Tourist Rating Prediction":

    st.header("⭐ Tourist Rating Prediction")

    st.write(
        "Enter tourism details to predict the expected "
        "tourist rating."
    )

    features = get_features(include_mode=True)

    if st.button("Predict Tourist Rating"):

        prediction = rating_model.predict(features)[0]

        prediction = max(1, min(5, prediction))

        st.success(
            f"Predicted Tourist Rating: {prediction:.2f} / 5"
        )


# ==========================================
# 9. VISIT MODE PREDICTION
# ==========================================

elif section == "Visit Mode Prediction":

    st.header("🚶 Visit Mode Prediction")

    st.write(
        "Enter tourist and attraction details to predict "
        "the visit mode."
    )

    features = get_features(include_mode=False)

    if st.button("Predict Visit Mode"):

        prediction = mode_model.predict(features)[0]

        st.success(
            f"Predicted Visit Mode ID: {int(prediction)}"
        )


# ==========================================
# 10. ATTRACTION RECOMMENDATION
# ==========================================

elif section == "Attraction Recommendation":

    st.header("📍 Attraction Recommendation")

    recommendation_type = st.radio(
        "Choose Recommendation Method",
        [
            "Popular Attractions",
            "Similar Attractions"
        ]
    )

    # --------------------------------------
    # POPULARITY-BASED RECOMMENDATIONS
    # --------------------------------------

    if recommendation_type == "Popular Attractions":

        st.subheader("Top Popular Tourist Attractions")

        file_path = (
            OUTPUT_DIR / "popularity_recommendation_results.csv"
        )

        if file_path.exists():

            df = pd.read_csv(file_path)

            if st.button("Show Popular Attractions"):

                st.dataframe(
                    df.head(10),
                    use_container_width=True
                )

        else:

            st.error(
                "Popularity recommendation file not found."
            )

    # --------------------------------------
    # CONTENT-BASED RECOMMENDATIONS
    # --------------------------------------

    else:

        st.subheader("Find Similar Tourist Attractions")

        attractions = sorted(
            recommendation_df["Attraction"]
            .dropna()
            .unique()
            .tolist()
        )

        selected_attraction = st.selectbox(
            "Select an Attraction",
            attractions
        )

        top_n = st.selectbox(
            "Number of Recommendations",
            [5, 10]
        )

        if st.button("Find Similar Attractions"):

            recommendations, message = recommend_attractions(
                recommendation_df,
                similarity_matrix,
                selected_attraction,
                top_n=top_n
            )

            if not recommendations.empty:

                st.success(message)

                st.dataframe(
                    recommendations,
                    use_container_width=True
                )

            else:

                st.warning(message)


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "Tourism Experience Analytics | "
    "Power BI & Machine Learning Project"
)

