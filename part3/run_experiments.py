
"""Run Part 3 MMR experiments on the validation set."""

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
    plot_results,
)
from part3.mmr import (
    base_candidates,
    genre_distance_matrix,
    mmr_rerank,
)

LAMBDAS = [1.0, 0.9, 0.7, 0.5, 0.3]


def build_history_genre_counts(train, users, item_ids, genre_matrix):
    """Count positive training-history genres for each user."""

    positive = train.loc[
        (train["rating"] >= REL_THRESHOLD)
        & train["user"].isin(users),
        ["user", "item"],
    ]

    user_rows = pd.Index(users).get_indexer(positive["user"])
    item_cols = pd.Index(item_ids).get_indexer(positive["item"])

    valid = (user_rows >= 0) & (item_cols >= 0)

    counts = np.zeros(
        (len(users), genre_matrix.shape[1]),
        dtype=np.float64,
    )

    np.add.at(
        counts,
        user_rows[valid],
        genre_matrix[item_cols[valid]],
    )

    return counts


def run_experiments(data_dir: Path, out_dir: Path, fig_dir: Path):
    """Evaluate the MMR trade-off on validation data."""

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ratings = load_ratings(data_dir)

    movies = pd.read_csv(
        data_dir / "movies.dat",
        sep="::",
        engine="python",
        names=["item", "title", "genres"],
        encoding="latin-1",
    )

    # Never use the test set for parameter selection.
    train, validation, _ = temporal_split(ratings, 0.05, 0.05)

    data = index_data(train, movies["item"].to_numpy())

    genre_vectors = build_genre_vectors(movies)

    # Genre rows follow the internal item-index order.
    genre_matrix = np.stack([
        genre_vectors[int(item)]
        for item in data.item_ids
    ]).astype(np.float64)

    distance = genre_distance_matrix(
        genre_vectors, data.item_ids
    )

    # Select eligible validation users.
    relevant = (
        validation[validation["rating"] >= REL_THRESHOLD]
        .groupby("user")["item"]
        .agg(set)
    )

    users = relevant.index[
        np.isin(relevant.index, data.user_ids)
    ].to_numpy()

    rows = np.searchsorted(data.user_ids, users)

    # User genre preferences based only on positive training ratings.
    history_genres = build_history_genre_counts(
        train, users, data.item_ids, genre_matrix
    )

    # Validation-selected ItemKNN configuration.
    scorer = item_knn(
        data,
        k=500,
        similarity="cosine",
    )

    candidates, scores = base_candidates(
        scorer, data, rows
    )

    metric_results = []
    recommendation_results = []

    for lam in LAMBDAS:
        index_lists = [
            mmr_rerank(
                candidate_ids,
                relevance,
                distance,
                lam,
                k=K,
            )
            for candidate_ids, relevance in zip(candidates, scores)
        ]

        # Convert internal indices to original movie IDs.
        lists = [
            data.item_ids[index_list]
            for index_list in index_lists
        ]

        # Count genres in each recommendation list.
        list_genres = np.stack([
            genre_matrix[index_list].sum(axis=0)
            for index_list in index_lists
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

        metric_results.append({
            "Trade-off parameter": lam,
            f"Precision@{K}": float(precision),
            f"Recall@{K}": float(recall),
            f"NDCG@{K}": float(ndcg),
            "Intra-list diversity": diversity,
            "Catalogue coverage": float(coverage),
            "Gini": gini,
            "Calibration error": calibration,
            "n_users": len(users),
        })

        for user, movie_ids in zip(users, lists):
            for rank, movie_id in enumerate(movie_ids, start=1):
                recommendation_results.append({
                    "lambda": lam,
                    "user": int(user),
                    "rank": rank,
                    "item": int(movie_id),
                })

        print(
            f"lambda={lam:.1f} | "
            f"NDCG@{K}={ndcg:.4f} | "
            f"ILD={diversity:.4f} | "
            f"Coverage={coverage:.4f} | "
            f"Gini={gini:.4f} | "
            f"Calibration={calibration:.4f}"
        )

    results = pd.DataFrame(metric_results)

    # Save the metric summary.
    results.to_csv(
        out_dir / "validation_sweep.csv",
        index=False,
    )

    # Save recommendations for reproducibility.
    pd.DataFrame(recommendation_results).to_csv(
        out_dir / "validation_recommendations.csv",
        index=False,
    )

    # Use Vini's plotting function.
    plot_results(results, fig_dir)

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
        "--fig-dir",
        type=Path,
        default=Path("figures/part3"),
    )

    args = parser.parse_args()

    run_experiments(args.data_dir, args.out_dir, args.fig_dir)


if __name__ == "__main__":
    main()