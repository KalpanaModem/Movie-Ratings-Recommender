
from pathlib import Path
import sqlite3
import pandas as pd
import urllib.request
import zipfile

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "movies.db"


def download_dataset():

    DATA_DIR.mkdir(exist_ok=True)

    url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

    zip_path = DATA_DIR / "dataset.zip"

    print("Downloading MovieLens dataset...")

    urllib.request.urlretrieve(url, zip_path)

    with zipfile.ZipFile(zip_path, "r") as file:
        file.extractall(DATA_DIR)

    zip_path.unlink()

    print("Dataset downloaded successfully!")


def clean_ratings(ratings):

    ratings = ratings.copy()

    original_count = len(ratings)

    ratings["rating"] = pd.to_numeric(
        ratings["rating"], errors="coerce"
    )

    ratings = ratings.dropna(
        subset=["userId", "movieId", "rating"]
    )

    valid_ratings = [
        0.5, 1.0, 1.5, 2.0, 2.5,
        3.0, 3.5, 4.0, 4.5, 5.0
    ]

    ratings = ratings[
        ratings["rating"].isin(valid_ratings)
    ].copy()

    invalid_count = original_count - len(ratings)

    before_duplicates = len(ratings)

    if "timestamp" in ratings.columns:
        ratings = ratings.sort_values("timestamp")

    ratings = ratings.drop_duplicates(
        subset=["userId", "movieId"],
        keep="last"
    )

    duplicate_count = before_duplicates - len(ratings)

    print("\nDATA CLEANING REPORT")
    print("-" * 40)
    print("Original ratings:", original_count)
    print("Invalid or missing records removed:", invalid_count)
    print("Duplicate ratings removed:", duplicate_count)
    print("Valid ratings remaining:", len(ratings))
    print("Minimum rating:", ratings["rating"].min())
    print("Maximum rating:", ratings["rating"].max())

    return ratings


def initialize_database():

    movies_path = next(
        (
            path for path in BASE_DIR.rglob("movies.csv")
            if (path.parent / "ratings.csv").exists()
        ),
        None
    )

    if movies_path is None:

        download_dataset()

        movies_path = (
            DATA_DIR / "ml-latest-small" / "movies.csv"
        )

    ratings_path = movies_path.parent / "ratings.csv"

    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)

    movies = movies.dropna(
        subset=["movieId", "title"]
    )

    movies = movies.drop_duplicates(
        subset=["movieId"]
    )

    movies["genres"] = movies["genres"].fillna(
        "(no genres listed)"
    )

    ratings = clean_ratings(ratings)

    ratings = ratings[
        ratings["movieId"].isin(movies["movieId"])
    ].copy()

    if ratings.empty:
        raise ValueError("No valid ratings remain after cleaning.")

    with sqlite3.connect(DB_PATH) as conn:

        movies.to_sql(
            "movies",
            conn,
            if_exists="replace",
            index=False
        )

        ratings.to_sql(
            "ratings",
            conn,
            if_exists="replace",
            index=False
        )

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_movie "
            "ON ratings(movieId)"
        )

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_user "
            "ON ratings(userId)"
        )

    return movies, ratings


def load_data():

    if not DB_PATH.exists():
        return initialize_database()

    with sqlite3.connect(DB_PATH) as conn:

        movies = pd.read_sql_query(
            "SELECT * FROM movies", conn
        )

        ratings = pd.read_sql_query(
            "SELECT * FROM ratings", conn
        )

    valid_ratings = [
        0.5, 1.0, 1.5, 2.0, 2.5,
        3.0, 3.5, 4.0, 4.5, 5.0
    ]

    if not ratings["rating"].isin(valid_ratings).all():
        return initialize_database()

    return movies, ratings


if __name__ == "__main__":

    movies, ratings = initialize_database()

    print("\nDATABASE SUMMARY")
    print("-" * 40)

    print("Database created successfully!")
    print("Total movies:", len(movies))
    print("Total ratings:", len(ratings))
    print("Total users:", ratings["userId"].nunique())

    print(
        "Average rating:",
        round(ratings["rating"].mean(), 2)
    )

    print("Minimum rating:", ratings["rating"].min())
    print("Maximum rating:", ratings["rating"].max())

    print("\nDatabase is ready for recommendations!")
