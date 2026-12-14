
import streamlit as st
import plotly.express as px

from database import load_data
from recommender import MovieRecommender
from analysis import (
    dataset_summary,
    popular_movies,
    highest_rated_movies,
    genre_distribution
)
from evaluation import evaluate


st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0d1117;
    color: #f1f5f9;
}
[data-testid="stSidebar"] {
    background-color: #161b22;
}
[data-testid="stMetric"] {
    background-color: #161b22;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #30363d;
}
.stButton > button {
    background-color: #7c3aed;
    color: white;
    border: none;
    border-radius: 8px;
}
h1, h2, h3 {
    color: #f1f5f9;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    movies, ratings = load_data()
    model = MovieRecommender(movies, ratings)
    return movies, ratings, model


movies, ratings, model = get_model()


def display_movies(data):
    if data.empty:
        st.warning("No recommendations found.")
        return

    for start in range(0, len(data), 3):
        cols = st.columns(3)

        for col, (_, movie) in zip(
            cols, data.iloc[start:start + 3].iterrows()
        ):
            with col:
                with st.container(border=True):
                    st.subheader(movie["title"])

                    st.caption(
                        movie.get(
                            "genres", ""
                        ).replace("|", " • ")
                    )

                    if "average_rating" in movie:
                        st.write(
                            f"⭐ Rating: "
                            f"{movie['average_rating']:.2f}/5"
                        )

                    if "predicted_rating" in movie:
                        st.write(
                            f"Predicted rating: "
                            f"{movie['predicted_rating']:.2f}/5"
                        )

                    if "similarity" in movie:
                        st.progress(
                            float(movie["similarity"])
                        )

                        st.caption(
                            f"Genre match: "
                            f"{movie['similarity']:.0%}"
                        )


st.sidebar.title("🎬 CineMatch")
st.sidebar.caption("Movie Intelligence Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Discover Movies",
        "Similar Movies",
        "For You",
        "Analytics",
        "Model Evaluation"
    ]
)

st.sidebar.divider()
st.sidebar.caption(
    "Powered by Machine Learning and MovieLens"
)


if page == "Home":

    st.title("🎬 Find Your Next Favorite Movie")

    st.write(
        "Discover movies, explore rating trends "
        "and receive personalized recommendations."
    )

    summary = dataset_summary(movies, ratings)

    cols = st.columns(4)

    for col, (key, value) in zip(
        cols, summary.items()
    ):
        col.metric(key, f"{value:,}")

    st.subheader("🔥 Trending Movies")

    display_movies(
        popular_movies(movies, ratings, n=9)
    )

    st.subheader("⭐ Top Rated Movies")

    display_movies(
        highest_rated_movies(movies, ratings, n=6)
    )


elif page == "Discover Movies":

    st.title("Discover Movies")

    search = st.text_input(
        "Search by movie title",
        placeholder="Enter a movie name..."
    )

    genres = sorted(
        movies["genres"].str.split("|").explode().unique()
    )

    genre = st.selectbox(
        "Choose genre", ["All"] + genres
    )

    min_rating = st.slider(
        "Minimum average rating",
        0.0, 5.0, 3.0, 0.5
    )

    results = model.stats.copy()

    if search:
        results = results[
            results["title"].str.contains(
                search, case=False, regex=False
            )
        ]

    if genre != "All":
        results = results[
            results["genres"].str.split("|").apply(
                lambda values: genre in values
            )
        ]

    results = results[
        results["average_rating"] >= min_rating
    ]

    results = results.sort_values(
        "rating_count", ascending=False
    )

    st.write(f"Found {len(results)} movies")

    display_movies(results.head(30))

elif page == "Similar Movies":

    st.title("Find Similar Movies")

    st.write(
        "Choose a movie you enjoy and discover "
        "other movies with similar genres."
    )

    movie_lookup = movies.set_index(
        "movieId"
    )["title"].to_dict()

    movie_ids = list(movie_lookup.keys())

    movie_id = st.selectbox(
        "Search and select a movie",
        options=movie_ids,
        format_func=lambda mid: movie_lookup[mid],
        key="similar_movie_select"
    )

    n = st.slider(
        "Number of recommendations",
        min_value=3,
        max_value=30,
        value=9,
        key="similar_movie_count"
    )

    if st.button(
        "Recommend Similar Movies",
        type="primary",
        use_container_width=True,
        key="similar_movie_button"
    ):

        with st.spinner("Finding similar movies..."):

            try:
                results = model.content_based(
                    movie_id, n
                )

                st.session_state["similar_results"] = results
                st.session_state["selected_movie"] = movie_lookup[movie_id]

            except Exception as error:
                st.error(f"Recommendation failed: {error}")

    if "similar_results" in st.session_state:

        results = st.session_state["similar_results"]

        selected = st.session_state["selected_movie"]

        if results.empty:
            st.warning("No similar movies found.")

        else:
            st.success(
                f"Found {len(results)} movies similar to {selected}"
            )

            st.subheader("Recommended Movies")

            display_movies(results)

            st.divider()

            st.subheader("Recommendation Details")

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )


elif page == "For You":

    st.title("Personalized Recommendations")

    st.write(
        "Recommendations based on the preferences "
        "of users with similar rating patterns."
    )

    user_id = st.selectbox(
        "Select MovieLens User ID",
        sorted(ratings["userId"].unique())
    )

    n = st.slider(
        "Number of recommendations", 3, 30, 9
    )

    history = ratings[
        ratings["userId"] == user_id
    ].merge(movies, on="movieId")

    st.metric("Movies Rated", len(history))

    with st.expander("View Rating History"):
        st.dataframe(
            history[["title", "genres", "rating"]],
            use_container_width=True
        )

    if st.button("Generate Recommendations"):
        with st.spinner("Finding movies for you..."):
            results = model.collaborative(
                user_id, n
            )

        display_movies(results)


elif page == "Analytics":

    st.title("Movie Analytics Dashboard")

    col1, col2 = st.columns(2)

    with col1:
        genre_data = genre_distribution(movies)

        fig = px.bar(
            genre_data,
            x="count",
            y="genre",
            orientation="h",
            title="Movies by Genre",
            template="plotly_dark",
            color="count"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    with col2:
        fig = px.histogram(
            ratings,
            x="rating",
            title="Rating Distribution",
            template="plotly_dark",
            nbins=10
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    top = popular_movies(movies, ratings)

    fig = px.bar(
        top,
        x="title",
        y="rating_count",
        color="average_rating",
        title="Most Popular Movies",
        template="plotly_dark"
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

    activity = ratings.groupby(
        "userId"
    ).size().reset_index(name="ratings_count")

    fig = px.histogram(
        activity,
        x="ratings_count",
        title="User Rating Activity",
        template="plotly_dark"
    )

    st.plotly_chart(
        fig, use_container_width=True
    )


elif page == "Model Evaluation":

    st.title("Recommendation Model Evaluation")

    st.write(
        "Evaluate the collaborative filtering model "
        "using an 80:20 training and testing split."
    )

    k = st.slider("Top K recommendations", 5, 20, 10)

    if st.button("Run Evaluation"):
        with st.spinner("Evaluating model performance..."):
            st.session_state["evaluation"] = evaluate(k=k)

    if "evaluation" in st.session_state:
        results = st.session_state["evaluation"]

        cols = st.columns(2)

        for i, (key, value) in enumerate(
            results.items()
        ):
            cols[i % 2].metric(key, value)

        st.success("Evaluation completed.")

    st.info(
        "Lower MAE and RMSE indicate better rating "
        "predictions. Higher precision and recall "
        "indicate better recommendation relevance."
    )
