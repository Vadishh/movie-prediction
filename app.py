import os
import pickle

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Movie Recommendation Engine",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Movie Recommendation Engine")
st.write("Personalized movie recommendations using collaborative filtering and scikit-surprise.")


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SVD_MODEL_PATH = os.path.join(BASE_DIR, "movie_recommendation_model_svd.pkl")
KNN_MODEL_PATH = os.path.join(BASE_DIR, "movie_recommendation_model_KNN.pkl")
RATINGS_PATH = os.path.join(BASE_DIR, "ratings_df.csv")


def load_ratings_data(path):
    ratings_df = pd.read_csv(path)

    ratings_df.columns = ratings_df.columns.str.strip()

    if "user_id" not in ratings_df.columns:
        ratings_df = pd.read_csv(path, header=None)

        if ratings_df.shape[1] == 1:
            ratings_df = ratings_df[0].astype(str).str.split(",", expand=True)

        ratings_df = ratings_df.iloc[:, :3]
        ratings_df.columns = ["user_id", "movie_id", "rating"]

        if ratings_df.iloc[0]["user_id"] == "user_id":
            ratings_df = ratings_df.iloc[1:]

    ratings_df["user_id"] = ratings_df["user_id"].astype(str).str.strip()
    ratings_df["movie_id"] = ratings_df["movie_id"].astype(str).str.strip()
    ratings_df["rating"] = ratings_df["rating"].astype(float)

    return ratings_df


@st.cache_resource
def load_model(model_path):
    with open(model_path, "rb") as file:
        model = pickle.load(file)
    return model


@st.cache_data
def load_data(path):
    return load_ratings_data(path)


def recommend_movies(model, ratings_df, user_id, top_n=10):
    user_id = str(user_id)

    all_movies = ratings_df["movie_id"].unique()
    watched_movies = ratings_df[ratings_df["user_id"] == user_id]["movie_id"].unique()

    unwatched_movies = [
        movie for movie in all_movies
        if movie not in watched_movies
    ]

    predictions = []

    for movie_id in unwatched_movies:
        prediction = model.predict(user_id, movie_id)
        predictions.append((movie_id, prediction.est))

    recommendations = sorted(
        predictions,
        key=lambda x: x[1],
        reverse=True
    )

    recommendation_df = pd.DataFrame(
        recommendations[:top_n],
        columns=["movie_id", "predicted_rating"]
    )

    recommendation_df["predicted_rating"] = recommendation_df["predicted_rating"].round(2)

    return recommendation_df


if not os.path.exists(RATINGS_PATH):
    st.error("ratings_df.csv not found. Put ratings_df.csv in the same folder as app.py.")
    st.stop()

ratings_df = load_data(RATINGS_PATH)

model_choice = st.selectbox(
    "Choose Recommendation Model",
    ["SVD", "KNN User-Based"]
)

if model_choice == "SVD":
    model_path = SVD_MODEL_PATH
else:
    model_path = KNN_MODEL_PATH

if not os.path.exists(model_path):
    st.error(f"Model file not found: {os.path.basename(model_path)}")
    st.stop()

model = load_model(model_path)

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Users", ratings_df["user_id"].nunique())

with col2:
    st.metric("Movies", ratings_df["movie_id"].nunique())

with col3:
    st.metric("Ratings", len(ratings_df))


st.divider()

st.subheader("Generate Personalized Recommendations")

available_users = sorted(
    ratings_df["user_id"].unique(),
    key=lambda x: int(x) if str(x).isdigit() else str(x)
)

selected_user = st.selectbox(
    "Select User ID",
    available_users
)

top_n = st.slider(
    "Number of recommendations",
    min_value=5,
    max_value=20,
    value=10
)

if st.button("Recommend Movies"):
    recommendation_df = recommend_movies(
        model,
        ratings_df,
        selected_user,
        top_n
    )

    st.success(f"Top {top_n} recommendations generated for User {selected_user}")
    st.dataframe(recommendation_df, use_container_width=True)


st.divider()

st.subheader("Predict Rating for a Specific Movie")

pred_user_id = st.selectbox(
    "Select User ID for Prediction",
    available_users,
    key="prediction_user"
)

movie_id = st.text_input("Enter Movie ID", value="50")

if st.button("Predict Rating"):
    prediction = model.predict(str(pred_user_id), str(movie_id))

    st.success(
        f"Predicted rating for User {pred_user_id} and Movie {movie_id}: {prediction.est:.2f}"
    )


st.divider()

with st.expander("Show sample ratings data"):
    st.dataframe(ratings_df.head(20), use_container_width=True)