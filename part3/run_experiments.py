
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
    temporal_split,
)
from part3.genre_features import build_genre_vectors
from part3.mmr import (
    base_candidates,
    genre_distance_matrix,
    mmr_rerank,
)

LAMBDAS = [1.0, 0.9, 0.7, 0.5, 0.3]


def run_experiments(data_dir: Path, out_dir: Path):
    """Evaluate different MMR settings using validation data."""

    out_dir.mkdir(parents=True, exist_ok=True)

    # Load MovieLens data.
    ratings = load_ratings(data_dir)

    movies = pd.read_csv(
        data_dir / "movies.dat",
        sep="::",
        engine="python",
        names=["item", "title", "genres"],
        encoding="latin-1",
    )

    # Keep the test set unused during parameter selection.
    train, validation, _ = temporal_split(
        ratings, 0.05, 0.05
    )

    data = index_data(
        train, movies["item"].to_numpy()
    )

    # Prepare genre distances.
    genre_vectors = build_genre_vectors(movies)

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

    # Use the validation-selected ItemKNN configuration.
    scorer = item_knn(
        data, k=500, similarity="cosine"
    )

    candidates, scores = base_candidates(
        scorer, data, rows
    )

    metric_results = []
    recommendation_results = []

    for lam in LAMBDAS:
        lists = []

        for user, candidate_ids, relevance in zip(
            users, candidates, scores
        ):
            reranked = mmr_rerank(
                candidate_ids,
                relevance,
                distance,
                lam,
                k=K,
            )

            movie_ids = data.item_ids[reranked]
            lists.append(movie_ids)

            # Save each recommended movie and its position.
            for rank, movie_id in enumerate(movie_ids, start=1):
                recommendation_results.append({
                    "lambda": lam,
                    "user": int(user),
                    "rank": rank,
                    "item": int(movie_id),
                })

        # Evaluate recommendation accuracy.
        ndcg = np.mean([
            ndcg_at_k(ranked, relevant[user])
            for ranked, user in zip(lists, users)
        ])

        coverage = catalogue_coverage(
            lists, len(data.item_ids)
        )

        metric_results.append({
            "lambda": lam,
            "ndcg_at_10": float(ndcg),
            "catalogue_coverage": float(coverage),
            "n_users": len(users),
        })

        print(
            f"lambda={lam:.1f} | "
            f"NDCG@10={ndcg:.4f} | "
            f"Coverage={coverage:.4f}"
        )

    # Save both summary metrics and recommendation lists.
    pd.DataFrame(metric_results).to_csv(
        out_dir / "validation_sweep.csv",
        index=False,
    )

    pd.DataFrame(recommendation_results).to_csv(
        out_dir / "validation_recommendations.csv",
        index=False,
    )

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

    args = parser.parse_args()
    run_experiments(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()