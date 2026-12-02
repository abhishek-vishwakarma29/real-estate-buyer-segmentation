import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Page Configuration
st.set_page_config(
    page_title="Real Estate Buyer Intelligence",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Dataset
@st.cache_data
def load_data():
    df = pd.read_csv("outputs/real_estate_buyer_segments.csv")
    return df

buyer_data = load_data()

# Dashboard Title
st.title("🏢 Real Estate Buyer Segmentation")
st.markdown(
    """
    Explore real estate buyer behaviour, investment patterns,
    geographic preferences and machine learning-based buyer segments.
    Use the filters in the sidebar to analyse different buyer groups.
    """
)
st.divider()
st.markdown(
    "### Machine Learning Based Investment Intelligence Dashboard"
)

st.markdown(
    "Explore buyer behaviour, investment patterns and geographic distribution."
)

st.divider()

# Sidebar
st.sidebar.title("Dashboard Filters")

# Country Filter
countries = ["All"] + sorted(
    buyer_data["country"].dropna().unique().tolist()
)

selected_country = st.sidebar.selectbox(
    "Select Country",
    countries
)

# Region Filter
regions = ["All"] + sorted(
    buyer_data["region"].dropna().unique().tolist()
)

selected_region = st.sidebar.selectbox(
    "Select Region",
    regions
)

# Client Type Filter
client_types = ["All"] + sorted(
    buyer_data["client_type"].dropna().unique().tolist()
)

selected_client = st.sidebar.selectbox(
    "Select Client Type",
    client_types
)

# Acquisition Purpose Filter
purposes = ["All"] + sorted(
    buyer_data["acquisition_purpose"].dropna().unique().tolist()
)

selected_purpose = st.sidebar.selectbox(
    "Acquisition Purpose",
    purposes
)

# Apply Filters
filtered_data = buyer_data.copy()

if selected_country != "All":
    filtered_data = filtered_data[
        filtered_data["country"] == selected_country
    ]

if selected_region != "All":
    filtered_data = filtered_data[
        filtered_data["region"] == selected_region
    ]

if selected_client != "All":
    filtered_data = filtered_data[
        filtered_data["client_type"] == selected_client
    ]

if selected_purpose != "All":
    filtered_data = filtered_data[
        filtered_data["acquisition_purpose"] == selected_purpose
    ]

# KPI Metrics
st.subheader("Buyer Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Buyers",
        f"{len(filtered_data):,}"
    )

with col2:
    st.metric(
        "Total Investment",
        f"${filtered_data['total_investment'].sum():,.0f}"
    )

with col3:
    st.metric(
        "Average Property Price",
        f"${filtered_data['average_property_price'].mean():,.0f}"
    )

with col4:
    st.metric(
        "Average Satisfaction",
        f"{filtered_data['satisfaction_score'].mean():.2f}/5"
    )

st.divider()

# Cluster Distribution
st.subheader("Buyer Segmentation Overview")

cluster_counts = (
    filtered_data["KMeans_Cluster"]
    .value_counts()
    .sort_index()
    .reset_index()
)

cluster_counts.columns = ["Cluster", "Buyers"]

fig_cluster = px.pie(
    cluster_counts,
    names="Cluster",
    values="Buyers",
    hole=0.45,
    title="Distribution of Buyers Across Clusters"
)

st.plotly_chart(fig_cluster, use_container_width=True)
st.divider()

st.header("💰 Investor Behaviour Analysis")

col1, col2 = st.columns(2)

# Investment Purpose Distribution
with col1:

    purpose_data = (
        filtered_data.groupby(
            "acquisition_purpose"
        ).size().reset_index(name="Buyers")
    )

    fig_purpose = px.pie(
        purpose_data,
        names="acquisition_purpose",
        values="Buyers",
        hole=0.4,
        title="Buyer Acquisition Purpose"
    )

    st.plotly_chart(fig_purpose, use_container_width=True)


# Average Investment by Cluster
with col2:

    investment_data = (
        filtered_data.groupby("KMeans_Cluster")[
            "total_investment"
        ].mean().reset_index()
    )

    fig_investment = px.bar(
        investment_data,
        x="KMeans_Cluster",
        y="total_investment",
        title="Average Investment by Buyer Segment",
        labels={
            "KMeans_Cluster": "Buyer Cluster",
            "total_investment": "Average Investment ($)"
        }
    )

    st.plotly_chart(fig_investment, use_container_width=True)


# Property Price Analysis

price_data = (
    filtered_data.groupby("KMeans_Cluster")[
        "average_property_price"
    ].mean().reset_index()
)

fig_price = px.bar(
    price_data,
    x="KMeans_Cluster",
    y="average_property_price",
    color="KMeans_Cluster",
    title="Average Property Price Across Buyer Segments",
    labels={
        "KMeans_Cluster": "Buyer Cluster",
        "average_property_price": "Average Property Price ($)"
    }
)

st.plotly_chart(fig_price, use_container_width=True)


# Loan Application Behaviour

loan_data = (
    filtered_data.groupby(
        ["KMeans_Cluster", "loan_applied"]
    ).size().reset_index(name="Buyers")
)

fig_loan = px.bar(
    loan_data,
    x="KMeans_Cluster",
    y="Buyers",
    color="loan_applied",
    barmode="group",
    title="Loan Application Behaviour by Buyer Segment"
)

st.plotly_chart(fig_loan, use_container_width=True)
# ---------------- GEOGRAPHIC BUYER ANALYSIS ----------------

st.header("🌍 Geographic Buyer Analysis")

col1, col2 = st.columns(2)

with col1:
    country_buyers = (
        buyer_data["country"]
        .value_counts()
        .reset_index()
    )
    country_buyers.columns = ["Country", "Buyers"]

    fig_country = px.bar(
        country_buyers,
        x="Country",
        y="Buyers",
        title="Number of Buyers by Country",
        text="Buyers"
    )
    st.plotly_chart(fig_country, use_container_width=True)

with col2:
    country_investment = (
        buyer_data.groupby("country")["total_investment"]
        .mean()
        .reset_index()
    )

    fig_investment = px.bar(
        country_investment,
        x="country",
        y="total_investment",
        title="Average Investment by Country",
        labels={
            "country": "Country",
            "total_investment": "Average Investment"
        }
    )
    st.plotly_chart(fig_investment, use_container_width=True)
    # ---------------- BUYER SEGMENT ANALYSIS ----------------

st.header("👥 Buyer Segment Analysis")

segment_analysis = (
    buyer_data.groupby("KMeans_Cluster")
    .agg(
        Total_Buyers=("client_id", "count"),
        Average_Age=("average_age", "mean"),
        Average_Investment=("total_investment", "mean"),
        Average_Properties=("total_properties", "mean"),
        Average_Satisfaction=("satisfaction_score", "mean")
    )
    .reset_index()
)

st.dataframe(segment_analysis, use_container_width=True)

fig_segment = px.bar(
    segment_analysis,
    x="KMeans_Cluster",
    y="Total_Buyers",
    color="KMeans_Cluster",
    title="Buyer Distribution Across Segments",
    text="Total_Buyers"
)

st.plotly_chart(fig_segment, use_container_width=True)
# ---------------- MODEL PERFORMANCE ----------------

st.header("🤖 Clustering Model Performance")

model_comparison = pd.DataFrame({
    "Model": ["K-Means", "Hierarchical Clustering"],
    "Silhouette Score": [0.1661, 0.1221]
})

fig_model = px.bar(
    model_comparison,
    x="Model",
    y="Silhouette Score",
    color="Model",
    title="Clustering Model Comparison",
    text="Silhouette Score"
)

st.plotly_chart(fig_model, use_container_width=True)

st.info(
    "K-Means achieved a higher silhouette score than "
    "Hierarchical Clustering. However, both scores indicate "
    "overlapping buyer segments, so the clusters should be "
    "interpreted as exploratory profiles rather than sharply "
    "separated groups."
)