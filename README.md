# Tourism Experience Analytics

## Project Overview

Tourism Experience Analytics is a data analytics and machine learning project designed to explore tourism patterns, understand tourist preferences, analyze attraction performance, and provide data-driven recommendations.

The project combines **Power BI** for interactive business intelligence dashboards with **Python and Streamlit** for machine learning predictions and attraction recommendations.

## Project Objectives

- Analyze tourism trends and visitor behaviour.
- Understand popular tourist attractions and attraction categories.
- Predict tourist ratings using regression.
- Predict tourist visit modes using classification.
- Recommend popular and similar tourist attractions.
- Present meaningful insights through interactive dashboards.

## Technologies Used

- **Programming:** Python, SQL
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Power BI, Matplotlib, Seaborn, Plotly
- **Web Application:** Streamlit
- **Development Tools:** VS Code, Jupyter Notebook

## Project Components

### 1. Power BI Dashboard

The Power BI dashboard contains four analytical pages:

1. **Tourism Overview** – Overall tourism performance and key indicators.
2. **Attraction Analysis** – Analysis of tourist attractions and their performance.
3. **Tourism Trends Analysis** – Exploration of tourism patterns over time.
4. **Tourism Insights & Recommendations** – Key findings and actionable insights.

The dashboard includes KPI cards, charts, and interactive visualizations.

### 2. Machine Learning Models

**Regression – Tourist Rating Prediction**

Predicts tourist ratings based on available tourism-related features.

Best-performing model: Random Forest Regressor.

| Metric | Result |
|---|---:|
| MAE | 0.7158 |
| MSE | 0.8442 |
| RMSE | 0.9188 |
| R² Score | 0.1036 |

The model demonstrates limited predictive power, indicating that additional features may improve rating predictions.

**Classification – Visit Mode Prediction**

Predicts the tourist visit mode using tourism-related information.

Best-performing model: HistGradientBoosting Classifier.

| Metric | Result |
|---|---:|
| Accuracy | 48.87% |
| Weighted F1 Score | 0.4391 |
| Macro F1 Score | 0.28 |

The dataset contains imbalanced visit-mode classes, and prediction performance varies across categories.

**Recommendation System**

Two recommendation approaches are implemented:

- **Popularity-Based Recommendation:** Ranks attractions using historical visit counts and average ratings.
- **Content-Based Recommendation:** Uses TF-IDF and cosine similarity to recommend attractions with similar names and categories.

Recommendations are based on available attraction information and historical transaction data.

### 3. Streamlit Application

The Streamlit application provides an interactive interface with the following features:

- Home
- Tourist Rating Prediction
- Visit Mode Prediction
- Popular Attractions
- Similar Attractions

The application integrates the trained machine learning models and recommendation system.

## Dataset Description

The project uses tourism-related datasets containing information about:

- Transactions
- Tourists
- Attractions
- Cities
- Countries
- Continents
- Regions
- Attraction types
- Visit modes

The prepared machine learning dataset contains 52,930 records. The recommendation dataset contains 1,698 attractions.

Historical transaction ratings and visit information are available for only a subset of attractions. Therefore, popularity rankings should be interpreted using the available historical data.

## Project Structure

```text
Tourism_Experience_Analytics/
│
├── app/
│   ├── app.py
│   └── recommendation.py
│
├── Dataset/
│   └── Source datasets
│
├── models/
│   ├── tourist_rating_model.pkl
│   ├── tourist_visit_mode_model.pkl
│   └── Model training and testing scripts
│
├── notebooks/
│   └── Tourism_Experience_EDA.ipynb
│
├── outputs/
│   ├── Prepared datasets
│   ├── Model evaluation results
│   └── Recommendation results
│
├── reports/
│
├── src/
│   ├── Data analysis scripts
│   ├── Data validation scripts
│   └── Visualization scripts
│
├── requirements.txt
└── README.md
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone <your-github-repository-url>
```

**2. Navigate to the project folder**

```bash
cd Tourism_Experience_Analytics
```

**3. Create a virtual environment**

```bash
python -m venv .venv
```

**4. Activate the environment on Windows**

```powershell
.venv\Scripts\Activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the Streamlit application**

```bash
streamlit run app/app.py
```

## Key Learnings

- Data cleaning and preprocessing
- Exploratory data analysis
- Data visualization and dashboard development
- Data modelling and feature preparation
- Regression and classification techniques
- Recommendation system development
- Model evaluation
- Streamlit application development
- Integrating machine learning with business intelligence

## Limitations and Future Scope

- Improve prediction accuracy through feature engineering and model tuning.
- Address class imbalance in visit-mode classification.
- Incorporate additional tourist preferences and attraction information.
- Expand historical ratings and visit data for more attractions.
- Deploy the Streamlit application for online access.
- Enhance recommendation quality with user feedback and collaborative filtering.

## Conclusion

Tourism Experience Analytics combines business intelligence, data analysis, and machine learning to explore tourism behaviour and generate useful insights. Power BI presents tourism information through interactive dashboards, while the Streamlit application provides access to prediction and recommendation features.

This project demonstrates the practical application of data analytics and machine learning in the tourism domain.
