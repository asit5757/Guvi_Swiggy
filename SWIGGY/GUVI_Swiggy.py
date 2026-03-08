import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity


df = pd.read_csv("swiggy.csv")

df = df.sample(10000, random_state=42)

df = df.drop_duplicates()

df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

df["rating_count"] = df["rating_count"].replace("Too Few Ratings", "0")
df["rating_count"] = df["rating_count"].str.replace("+", "", regex=False)
df["rating_count"] = pd.to_numeric(df["rating_count"], errors="coerce")

df["cost"] = df["cost"].str.extract("(\d+)")
df["cost"] = pd.to_numeric(df["cost"], errors="coerce")

df = df.dropna(subset=["city", "cuisine", "rating", "cost"])

df = df.reset_index(drop=True)


features = df[["city", "cuisine", "rating", "cost"]]
# One Hot Encoding


encoder = OneHotEncoder()

encoded = encoder.fit_transform(features[["city", "cuisine"]]).toarray()

encoded_df = pd.DataFrame(encoded)

# combine numerical + encoded features
final_data = pd.concat([df[["rating", "cost"]], encoded_df], axis=1)


similarity = cosine_similarity(final_data)


def recommend(restaurant_name):

    index = df[df["name"] == restaurant_name].index[0]

    distances = list(enumerate(similarity[index]))

    distances = sorted(distances, key=lambda x: x[1], reverse=True)

    recommended_restaurants = []

    for i in distances[1:6]:

        recommended_restaurants.append(df.iloc[i[0]]["name"])

    return recommended_restaurants


st.title("🍽 Swiggy Restaurant Recommendation System")

restaurant_list = df["name"].unique()

selected_restaurant = st.selectbox(
    "Select a Restaurant",
    restaurant_list
)

if st.button("Recommend"):

    results = recommend(selected_restaurant)

    st.subheader("Recommended Restaurants")

    for r in results:
        st.write(r)