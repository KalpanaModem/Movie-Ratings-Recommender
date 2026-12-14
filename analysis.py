
import pandas as pd
from database import load_data


def dataset_summary(movies, ratings):
    return {
        "Total Movies": len(movies),
        "Total Ratings": len(ratings),
        "Total Users": ratings["userId"].nunique(),
        "Average Rating": round(ratings["rating"].mean(), 2)
    }


def movie_statistics(movies, ratings):
    stats = ratings.groupby("movieId").agg(
        average_rating=("rating", "mean"),
        rating_count=("rating", "count")
    ).reset_index()

    return movies.merge(stats, on="movieId")


def popular_movies(movies, ratings, n=10):
    stats = movie_statistics(movies, ratings)

    return stats.sort_values(
        "rating_count", ascending=False
    ).head(n)


def highest_rated_movies(movies, ratings, n=10, min_ratings=50):
    stats = movie_statistics(movies, ratings)

    stats = stats[stats["rating_count"] >= min_ratings]

    return stats.sort_values(
        ["average_rating", "rating_count"],
        ascending=False
    ).head(n)


def genre_distribution(movies):
    genres = movies["genres"].str.split("|").explode()

    return genres.value_counts().rename_axis(
        "genre"
    ).reset_index(name="count")


def rating_distribution(ratings):
    return ratings["rating"].value_counts().sort_index()


if __name__ == "__main__":
    movies, ratings = load_data()

    print("\nDATASET SUMMARY")
    print(dataset_summary(movies, ratings))

    print("\nPOPULAR MOVIES")
    print(popular_movies(movies, ratings))

    print("\nHIGHEST RATED MOVIES")
    print(highest_rated_movies(movies, ratings))

    print("\nGENRE DISTRIBUTION")
    print(genre_distribution(movies))

    print("\nRATING DISTRIBUTION")
    print(rating_distribution(ratings))
