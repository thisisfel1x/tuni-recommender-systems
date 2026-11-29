
"""Final Part 3 evaluation on the held-out test set."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from part1.run_all import (
    K,
    REL_THRESHOLD,
    catalogue_coverage,
    index_data,
    item_knn,
    load_ratings,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    temporal_split,
)
from part3.genre_features import build_genre_vectors
from part3.metrics import (
    calibration_error,
    gini_index,
    intra_list_diversity,
)
from part3.mmr import (
    base_candidates,
    genre_distance_matrix,
    mmr_rerank,
)
from part3.run_experiments import build_history_genre_counts


def evaluate_test(data_dir: Path, out_dir: Path, lam: float):
    """Evaluate one previously selected MMR setting on test."""

    if not 0 <= lam <= 1:
        raise ValueError("lambda must be between 0 and 1")

    out_dir.mkdir(parents=True, exist_ok=True)

    ratings = load_ratings(data_dir)

    movies = pd.read_csv(
        data_dir / "movies.dat",
        sep="::",
        engine="python",
        names=["item", "title", "genres"],
        encoding="latin-1",
    )

    train, validation, test = temporal_split(
        ratings, 0.05, 0.05
    )

    # Refit on training and validation interactions.
    train_full = pd.concat(
        [train, validation], ignore_index=True
    )

    data = index_data(
        train_full, movies["item"].to_numpy()
    )

    vectors = build_genre_vectors(movies)

    genre_matrix = np.stack([
        vectors[int(item)]
        for item in data.item_ids
    ]).astype(np.float64)

    distance = genre_distance_matrix(
        vectors, data.item_ids
    )

    # Eligible test users with relevant test items.
    relevant = (
        test[test["rating"] >= REL_THRESHOLD]
        .groupby("user")["item"]
        .agg(set)
    )

    users = relevant.index[
        np.isin(relevant.index, data.user_ids)
    ].to_numpy()

    rows = np.searchsorted(data.user_ids, users)

    history_genres = build_history_genre_counts(
        train_full, users, data.item_ids, genre_matrix
    )

    # Hyperparameters selected before test evaluation.
    scorer = item_knn(
        data, k=500, similarity="cosine"
    )

    candidates, scores = base_candidates(
        scorer, data, rows
    )

    index_lists = [
        mmr_rerank(c, s, distance, lam, k=K)
        for c, s in zip(candidates, scores)
    ]

    lists = [
        data.item_ids[idx]
        for idx in index_lists
    ]

    list_genres = np.stack([
        genre_matrix[idx].sum(axis=0)
        for idx in index_lists
    ])

    precision = np.mean([
        precision_at_k(ranked, relevant[user])
        for ranked, user in zip(lists, users)
    ])

    recall = np.mean([
        recall_at_k(ranked, relevant[user])
        for ranked, user in zip(lists, users)
    ])

    ndcg = np.mean([
        ndcg_at_k(ranked, relevant[user])
        for ranked, user in zip(lists, users)
    ])

    coverage = catalogue_coverage(
        lists, len(data.item_ids)
    )

    diversity = intra_list_diversity(
        index_lists, distance
    )

    gini = gini_index(
        index_lists, len(data.item_ids)
    )

    calibration = calibration_error(
        history_genres, list_genres
    )

    summary = pd.DataFrame([{
        "Trade-off parameter": lam,
        f"Precision@{K}": float(precision),
        f"Recall@{K}": float(recall),
        f"NDCG@{K}": float(ndcg),
        "Intra-list diversity": diversity,
        "Catalogue coverage": float(coverage),
        "Gini": gini,
        "Calibration error": calibration,
        "n_users": len(users),
    }])

    summary.to_csv(
        out_dir / "test_summary.csv",
        index=False,
    )

    recommendation_rows = []

    for user, ranked in zip(users, lists):
        for rank, item in enumerate(ranked, start=1):
            recommendation_rows.append({
                "lambda": lam,
                "user": int(user),
                "rank": rank,
                "item": int(item),
            })

    pd.DataFrame(recommendation_rows).to_csv(
        out_dir / "test_recommendations.csv",
        index=False,
    )

    print("\nFinal test results:")
    print(summary.to_string(index=False))
    print(f"\nResults saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/part3"),
    )

    parser.add_argument(
        "--lambda-value",
        type=float,
        required=True,
        help="MMR lambda selected on validation",
    )

    args = parser.parse_args()

    evaluate_test(
        args.data_dir,
        args.out_dir,
        args.lambda_value,
    )


if __name__ == "__main__":
    main()