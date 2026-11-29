
"""Run Part 3 MMR experiments on the validation set."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from part1.run_all import (
    K,
    precision_at_k,
    recall_at_k,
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
from part3.metrics import (
    calibration_error,
    gini_index,
    intra_list_diversity,
    plot_results,
)

LAMBDAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]

BASE_MODEL = "ItemKNN (k=500, cosine)"
ITEM_DISTANCE = "Jaccard"

def run_experiments(data_dir: Path, out_dir: Path, fig_dir: Path):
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

    item_genres = np.array(
        [genre_vectors[int(item)] for item in data.item_ids],
        dtype=np.float32,
    )

    rows = np.searchsorted(data.user_ids, users)

    history_genres = np.asarray(data.seen[rows].astype(np.float32) @ item_genres)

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
        index_lists = []  # item indices
        lists = []  # movie ids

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
            index_lists.append(reranked)
            lists.append(movie_ids)

            # Save each recommended movie and its position.
            for rank, movie_id in enumerate(movie_ids, start=1):
                recommendation_results.append({
                    "lambda": lam,
                    "user": int(user),
                    "rank": rank,
                    "item": int(movie_id),
                })

        # Accuracy metrics.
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

        diversity = intra_list_diversity(index_lists, distance)

        coverage = catalogue_coverage(
            lists, len(data.item_ids)
        )

        gini = gini_index(index_lists, len(data.item_ids))

        list_genres = np.stack(
            [item_genres[idx].sum(axis=0) for idx in index_lists]
        )
        calibration = calibration_error(history_genres, list_genres)

        metric_results.append({
            "Base model": BASE_MODEL,
            "Re-ranking method": "None (base ranking)" if lam == 1.0 else "MMR",
            "Trade-off parameter": lam,
            "Item distance": ITEM_DISTANCE,
            f"Precision@{K}": float(precision),
            f"Recall@{K}": float(recall),
            f"NDCG@{K}": float(ndcg),
            "Intra-list diversity": diversity,
            "Catalogue coverage": float(coverage),
            "Gini": gini,
            "Calibration error": calibration,
            "Notes": (
                         "base ranking; "
                         if lam == 1.0
                         else ""
                     ) + f"validation set, {len(users)} users, top-{candidates.shape[1]} candidates",
        })

    results = pd.DataFrame(metric_results)

    #print the table without notes.
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(results.drop(columns="Notes").to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        ))

    #save both summary metrics and recommendation lists.
    results.to_csv(
        out_dir / "validation_sweep.csv",
        index=False,
    )

    pd.DataFrame(recommendation_results).to_csv(
        out_dir / "validation_recommendations.csv",
        index=False,
    )

    print(f"\nResults saved to {out_dir}")

    plot_results(results, fig_dir)

    print(f"\nPlots saved to {fig_dir}")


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
        default=Path("figures"),
    )

    args = parser.parse_args()
    run_experiments(args.data_dir, args.out_dir, args.fig_dir)


if __name__ == "__main__":
    main()