# Real Estate Buyer Segmentation and Investment Profiling

## Project Overview
This project uses machine learning to segment real estate buyers and analyse their investment behaviour. It explores buyer characteristics, property purchasing patterns, investment levels, financing behaviour and geographic preferences.

The goal is to support real estate market intelligence by identifying buyer groups with similar profiles.

## Live Dashboard
[Open the Streamlit Dashboard](https://real-estate-buyer-segmentation-aezubvw94vk36zwakr6din.streamlit.app/)

## Objectives
- Analyse buyer demographics and purchasing behaviour.
- Examine property investment and financing patterns.
- Apply clustering techniques to identify buyer segments.
- Compare K-Means and Hierarchical Clustering.
- Present the findings through an interactive dashboard.

## Dataset
The project uses two datasets:
- `clients.csv` — buyer details and profile information.
- `properties.csv` — property transaction and listing information.

The buyer profile was created by combining client information with sold-property records.

## Methodology
1. Data cleaning and preparation
2. Buyer profile construction and feature engineering
3. Exploratory data analysis
4. Feature scaling and categorical encoding
5. K-Means clustering
6. Hierarchical clustering for comparison
7. Cluster profiling and interpretation
8. Interactive dashboard development using Streamlit

## Machine Learning
K-Means was selected as the primary clustering method after comparing silhouette scores:

| Model | Silhouette Score |
|---|---:|
| K-Means | 0.1661 |
| Hierarchical Clustering | 0.1221 |

The scores indicate that buyer groups overlap. The resulting segments should therefore be interpreted as exploratory buyer profiles rather than sharply separated categories.

## Buyer Segments
The three K-Means clusters were interpreted as:

- **High-Value Multi-Property Buyers** — a smaller group with the highest average total investment and number of properties purchased.
- **Premium Property Buyers** — buyers with the highest average property price and floor area.
- **Moderate-Investment Buyers** — the largest group, with lower average property price and floor area.

These labels summarize observed cluster characteristics and are not predictions of future buyer behaviour.

## Dashboard Features
- Buyer and investment KPIs
- Investor behaviour analysis
- Geographic buyer analysis
- Buyer segment summaries
- Clustering model comparison
- Sidebar filters for buyer characteristics

## Tools and Technologies
- Python
- Pandas and NumPy
- Scikit-learn
- Plotly
- Streamlit
- Jupyter Notebook

## Project Structure
```text
Real Estate Buyer Segmentation/
├── data/
│   ├── clients.csv
│   └── properties.csv
├── notebooks/
│   └── Real_Estate_Buyer_Segmentation.ipynb
├── outputs/
│   ├── real_estate_buyer_segments.csv
│   └── buyer_segment_summary.csv
├── app.py
└── requirements.txt
```

## Running the App Locally
Install the required packages:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

## Note
The clustering results are exploratory. The silhouette scores are relatively low, so the segments should be used as a starting point for understanding buyer patterns rather than as definitive classifications.
