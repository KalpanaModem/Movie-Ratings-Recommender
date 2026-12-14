
import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

from database import load_data
from analysis import movie_statistics


class MovieRecommender:

    def __init__(self, movies, ratings):

        self.movies = movies.reset_index(drop=True)
        self.ratings = ratings.copy()

        self.stats = movie_statistics(
            self.movies, self.ratings
        )

        self.global_mean = ratings["rating"].mean()

        self.movie_means = ratings.groupby(
            "movieId"
        )["rating"].mean()

        self.user_movie = ratings.pivot_table(
            index="userId",
            columns="movieId",
            values="rating"
        )

        self.user_means = self.user_movie.mean(axis=1)

        self.centered = self.user_movie.sub(
            self.user_means, axis=0
        ).fillna(0)

        similarity = cosine_similarity(self.centered)

        self.user_similarity = pd.DataFrame(
            similarity,
            index=self.user_movie.index,
            columns=self.user_movie.index
        )

        self.vectorizer = TfidfVectorizer(
            token_pattern=r"[^|\s]+"
        )

        self.genre_matrix = self.vectorizer.fit_transform(
            self.movies["genres"].fillna("")
        )

    def popular(self, n=10):

        return self.stats.sort_values(
            ["rating_count", "average_rating"],
            ascending=False
        ).head(n)

    def content_based(self, movie_id, n=10):

        matches = self.movies.index[
            self.movies["movieId"] == movie_id
        ]

        if len(matches) == 0:
            return pd.DataFrame()

        index = matches[0]

        scores = cosine_similarity(
            self.genre_matrix[index],
            self.genre_matrix
        ).flatten()

        results = self.movies.copy()

        results["similarity"] = np.clip(
            scores, 0, 1
        )

        results = results[
            results["movieId"] != movie_id
        ]

        results = results.merge(
            self.stats[
                ["movieId", "average_rating", "rating_count"]
            ],
            on="movieId",
            how="left"
        )

        results["rating_count"] = (
            results["rating_count"].fillna(0)
        )

        return results.sort_values(
            ["similarity", "rating_count"],
            ascending=False
        ).head(n)

    def predict_rating(self, user_id, movie_id, k=30):

        fallback = self.movie_means.get(
            movie_id, self.global_mean
        )

        if user_id not in self.user_movie.index:
            return float(fallback)

        if movie_id not in self.user_movie.columns:
            return float(fallback)

        similarities = self.user_similarity.loc[
            user_id
        ].drop(user_id)

        valid_users = self.user_movie[
            movie_id
        ].dropna().index

        similarities = similarities[
            similarities.index.isin(valid_users)
        ]

        similarities = similarities[
            similarities > 0
        ].nlargest(k)

        if similarities.empty:
            return float(fallback)

        deviations = self.centered.loc[
            similarities.index, movie_id
        ]

        denominator = similarities.abs().sum()

        if denominator == 0:
            return float(fallback)

        prediction = (
            self.user_means.loc[user_id]
            + np.dot(similarities, deviations)
            / denominator
        )

        return float(np.clip(prediction, 0.5, 5.0))

    def collaborative(self, user_id, n=10, k=30):

        if user_id not in self.user_movie.index:
            return self.popular(n)

        seen = self.user_movie.loc[
            user_id
        ].dropna().index

        similarities = self.user_similarity.loc[
            user_id
        ].drop(user_id)

        similarities = similarities[
            similarities > 0
        ].nlargest(k)

        if similarities.empty:

            return self.stats[
                ~self.stats["movieId"].isin(seen)
            ].sort_values(
                "rating_count",
                ascending=False
            ).head(n)

        neighbor_ratings = self.user_movie.loc[
            similarities.index
        ]

        deviations = self.centered.loc[
            similarities.index
        ]

        numerator = deviations.mul(
            similarities, axis=0
        ).sum(axis=0)

        denominator = neighbor_ratings.notna().mul(
            similarities.abs(), axis=0
        ).sum(axis=0)

        predictions = (
            self.user_means.loc[user_id]
            + numerator / denominator.replace(0, np.nan)
        )

        predictions = predictions.clip(0.5, 5.0)

        predictions = predictions.drop(
            seen, errors="ignore"
        ).dropna()

        results = predictions.nlargest(n).reset_index()

        results.columns = [
            "movieId", "predicted_rating"
        ]

        results = results.merge(
            self.movies,
            on="movieId",
            how="left"
        )

        return results


if __name__ == "__main__":

    movies, ratings = load_data()

    print("Loading recommendation model...")

    model = MovieRecommender(movies, ratings)

    print("Recommendation model created successfully!")

    print("\nTOP 10 POPULAR MOVIES")
    print("-" * 50)

    print(
        model.popular(10)[
            ["title", "average_rating", "rating_count"]
        ].to_string(index=False)
    )

    print("\nCONTENT-BASED RECOMMENDATIONS")
    print("-" * 50)

    movie_id = movies.iloc[0]["movieId"]

    print(
        model.content_based(movie_id, 10)[
            ["title", "similarity"]
        ].to_string(index=False)
    )

    print("\nCOLLABORATIVE FILTERING")
    print("-" * 50)

    user_id = ratings["userId"].iloc[0]

    print(
        model.collaborative(user_id, 10).to_string(
            index=False
        )
    )

    print("\nRecommendation system working successfully!")
