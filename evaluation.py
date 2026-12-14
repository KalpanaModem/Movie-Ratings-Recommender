
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

from database import load_data
from recommender import MovieRecommender


def evaluate(k=10, sample_size=2000, max_users=100):
    start_time = time.time()

    movies, ratings = load_data()

    train, test = train_test_split(
        ratings,
        test_size=0.2,
        random_state=42
    )

    model = MovieRecommender(movies, train)

    sample = test.sample(
        n=min(sample_size, len(test)),
        random_state=42
    )

    actual = []
    predicted = []

    for row in sample.itertuples():
        prediction = model.predict_rating(
            row.userId, row.movieId
        )

        actual.append(row.rating)
        predicted.append(prediction)

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    precision_scores = []
    recall_scores = []
    f1_scores = []

    eligible_users = test[
        test["rating"] >= 4
    ]["userId"].unique()

    eligible_users = [
        user for user in eligible_users
        if user in model.user_movie.index
    ]

    rng = np.random.default_rng(42)

    users = rng.choice(
        eligible_users,
        size=min(max_users, len(eligible_users)),
        replace=False
    )

    for user_id in users:

        relevant = set(
            test[
                (test["userId"] == user_id)
                & (test["rating"] >= 4)
            ]["movieId"]
        )

        recommendations = model.collaborative(
            user_id, n=k
        )

        recommended = set(
            recommendations["movieId"]
        )

        hits = len(relevant & recommended)

        precision = hits / k

        recall = (
            hits / len(relevant)
            if relevant else 0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0 else 0
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

    results = {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        f"Precision@{k}": round(
            float(np.mean(precision_scores)), 4
        ) if precision_scores else 0,
        f"Recall@{k}": round(
            float(np.mean(recall_scores)), 4
        ) if recall_scores else 0,
        f"F1@{k}": round(
            float(np.mean(f1_scores)), 4
        ) if f1_scores else 0,
        "Test Predictions": len(sample),
        "Evaluated Users": len(users),
        "Execution Time (seconds)": round(
            time.time() - start_time, 2
        )
    }

    return results


if __name__ == "__main__":
    print("Evaluating recommendation system...")

    results = evaluate()

    print("\nMODEL EVALUATION RESULTS")
    print("-" * 40)

    for metric, value in results.items():
        print(f"{metric}: {value}")

    pd.DataFrame(
        list(results.items()),
        columns=["Metric", "Value"]
    ).to_csv(
        "evaluation_results.csv", index=False
    )

    print("\nEvaluation results saved successfully!")
