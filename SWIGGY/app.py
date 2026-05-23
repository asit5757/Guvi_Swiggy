# ============================================================
#  Swiggy Restaurant Recommendation System
#  Built with: Streamlit, Pandas, Scikit-learn
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import OneHotEncoder
from sklearn.cluster import KMeans


# ------------------------------------------------------------
# STEP 1: Load and Clean the Data
# We use @st.cache_data so this only runs ONCE (faster app)
# ------------------------------------------------------------
@st.cache_data
def load_data():
    # Load the CSV file
    df = pd.read_csv("swiggy.csv")

    # Take a sample of 10,000 rows so it runs faster
    df = df.sample(10000, random_state=42)

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Clean the 'rating' column — convert text to number
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    # Clean the 'rating_count' column
    df["rating_count"] = df["rating_count"].replace("Too Few Ratings", "0")
    df["rating_count"] = df["rating_count"].str.replace("+", "", regex=False)
    df["rating_count"] = pd.to_numeric(df["rating_count"], errors="coerce")

    # Clean the 'cost' column — extract just the number (e.g. "₹200" → 200)
    df["cost"] = df["cost"].str.extract(r"(\d+)")
    df["cost"] = pd.to_numeric(df["cost"], errors="coerce")

    # Drop rows where important columns are missing
    df = df.dropna(subset=["city", "cuisine", "rating", "cost"])

    # Reset index so rows are numbered 0, 1, 2, 3 ...
    df = df.reset_index(drop=True)

    # Save the cleaned data to a CSV file
    df.to_csv("cleaned_data.csv", index=False)

    return df


# ------------------------------------------------------------
# STEP 2: Encode the Data and Apply K-Means Clustering
# Encoding = converting text columns into numbers
# K-Means = grouping similar restaurants into clusters
# ------------------------------------------------------------
@st.cache_resource
def encode_and_cluster(df):
    # One-Hot Encoding turns city & cuisine text into 0s and 1s
    # Example: city "Mumbai" → [1, 0, 0], city "Delhi" → [0, 1, 0]
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded_cats = encoder.fit_transform(df[["city", "cuisine"]])

    # Normalize rating & cost to 0–1 range so they don't overpower other features
    num = df[["rating", "cost"]].values.astype(float)
    num_normalized = (num - num.min(axis=0)) / (num.max(axis=0) - num.min(axis=0) + 1e-9)

    # Combine normalized numbers + encoded categories into one big table
    X = np.hstack([num_normalized, encoded_cats])

    # Save the encoder to a file (so we can reuse it later)
    with open("encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)

    # Save the encoded data to a CSV file
    pd.DataFrame(X).to_csv("encoded_data.csv", index=False)

    # K-Means Clustering: group restaurants into 50 similar clusters
    # n_clusters=50 means we want 50 groups
    kmeans = KMeans(n_clusters=50, random_state=42, n_init=10)

    # Add a new column "cluster" to our dataframe — each restaurant gets a cluster number
    df = df.copy()
    df["cluster"] = kmeans.fit_predict(X)

    return df


# ------------------------------------------------------------
# STEP 3A: Recommend by User Preferences
# Just filter the dataframe based on what the user wants
# ------------------------------------------------------------
def recommend_by_preferences(df, city, cuisines, min_rating, min_cost, max_cost, top_n):
    result = df.copy()

    # Filter by city (skip if user chose "Any")
    if city != "Any":
        result = result[result["city"] == city]

    # Filter by cuisine (skip if user didn't pick any)
    if cuisines:
        result = result[result["cuisine"].apply(
            lambda c: any(cu.lower() in str(c).lower() for cu in cuisines)
        )]

    # Filter by minimum rating
    result = result[result["rating"] >= min_rating]

    # Filter by cost range
    result = result[(result["cost"] >= min_cost) & (result["cost"] <= max_cost)]

    # Sort by highest rating and return top N results
    result = result.sort_values("rating", ascending=False)
    return result.head(top_n)


# ------------------------------------------------------------
# STEP 3B: Recommend Similar Restaurants (using K-Means)
# Find the cluster of the selected restaurant,
# then return other restaurants in the same cluster
# ------------------------------------------------------------
def recommend_similar(df, restaurant_name, top_n):
    # Find the row of the selected restaurant
    match = df[df["name"] == restaurant_name]
    if match.empty:
        return pd.DataFrame()  # Return empty if not found

    # Get the cluster number of that restaurant
    cluster_id = match.iloc[0]["cluster"]

    # Get all restaurants in the same cluster (excluding the selected one)
    similar = df[(df["cluster"] == cluster_id) & (df["name"] != restaurant_name)]

    # Sort by rating and return top N
    return similar.sort_values("rating", ascending=False).head(top_n)


# ------------------------------------------------------------
# STEP 4: Build the Streamlit App UI
# ------------------------------------------------------------

st.set_page_config(page_title="Swiggy Recommender", page_icon="🍽️", layout="wide")

st.title("🍽️ Swiggy Restaurant Recommendation System")
st.write("Find great restaurants by your preferences, or discover places similar to one you love!")

# Load and prepare the data (runs only once thanks to caching)
with st.spinner("Loading data, please wait..."):
    df_clean = load_data()
    df = encode_and_cluster(df_clean)

# Show a quick summary at the top
col1, col2, col3 = st.columns(3)
col1.metric("Total Restaurants", len(df))
col2.metric("Cities", df["city"].nunique())
col3.metric("Cuisines", df["cuisine"].nunique())

st.divider()

# ------------------------------------------------------------
# SIDEBAR — where the user picks their options
# ------------------------------------------------------------
st.sidebar.title("🔎 What are you looking for?")

# Let user choose which mode they want
mode = st.sidebar.radio(
    "Choose recommendation type:",
    ["🎯 By My Preferences", "🔗 Similar to a Restaurant"]
)

st.sidebar.divider()

# ============================================================
# MODE 1: Filter by preferences
# ============================================================
if mode == "🎯 By My Preferences":

    st.sidebar.subheader("Your Preferences")

    # City dropdown
    city_options = ["Any"] + sorted(df["city"].dropna().unique().tolist())
    city = st.sidebar.selectbox("📍 Select City", city_options)

    # Cuisine multi-select (build a flat list of all unique cuisines)
    all_cuisines = sorted({
        part.strip()
        for c in df["cuisine"].dropna()
        for part in str(c).split(",")
        if part.strip()
    })
    cuisines = st.sidebar.multiselect("🍽️ Select Cuisine(s)", all_cuisines)

    # Minimum rating slider
    min_rating = st.sidebar.slider("⭐ Minimum Rating", 0.0, 5.0, 3.5, step=0.1)

    # Cost range slider
    max_possible_cost = int(df["cost"].max())
    cost_range = st.sidebar.slider("💰 Cost per person (₹)", 0, max_possible_cost, (0, 500))

    # How many results to show
    top_n = st.sidebar.slider("🔢 Number of results", 5, 30, 10)

    # Button to trigger recommendations
    if st.sidebar.button("Find Restaurants 🚀"):
        results = recommend_by_preferences(
            df,
            city=city,
            cuisines=cuisines,
            min_rating=min_rating,
            min_cost=cost_range[0],
            max_cost=cost_range[1],
            top_n=top_n
        )

        st.subheader(f"🎯 Top Restaurants Matching Your Preferences")

        if results.empty:
            st.warning("No restaurants found. Try changing your filters.")
        else:
            st.success(f"Found {len(results)} restaurants!")
            # Show results as a clean table
            st.dataframe(
                results[["name", "city", "cuisine", "rating", "cost"]].reset_index(drop=True),
                use_container_width=True
            )
    else:
        st.info("👈 Set your preferences in the sidebar and click **Find Restaurants**.")


# ============================================================
# MODE 2: Similar restaurants using K-Means
# ============================================================
else:

    st.sidebar.subheader("Pick a Restaurant")

    # Dropdown with all restaurant names
    restaurant_list = sorted(df["name"].dropna().unique().tolist())
    selected = st.sidebar.selectbox("🍴 Select a Restaurant", restaurant_list)

    # How many similar restaurants to show
    top_n = st.sidebar.slider("🔢 Number of results", 5, 20, 8)

    if st.sidebar.button("Find Similar Restaurants 🔗"):
        st.subheader(f"🔗 Restaurants Similar to: {selected}")

        # Show the selected restaurant's details
        selected_info = df[df["name"] == selected].iloc[0]
        st.write("**You selected:**")
        st.dataframe(
            pd.DataFrame([selected_info[["name", "city", "cuisine", "rating", "cost"]]]),
            use_container_width=True
        )

        # Get similar restaurants from the same K-Means cluster
        results = recommend_similar(df, selected, top_n)

        if results.empty:
            st.warning("No similar restaurants found.")
        else:
            st.write("**Similar restaurants (same cluster, sorted by rating):**")
            st.success(f"Found {len(results)} similar restaurants!")
            st.dataframe(
                results[["name", "city", "cuisine", "rating", "cost"]].reset_index(drop=True),
                use_container_width=True
            )
    else:
        st.info("👈 Pick a restaurant in the sidebar and click **Find Similar Restaurants**.")


# Footer
st.divider()
st.caption("Built with Streamlit · K-Means Clustering · Swiggy Dataset")
