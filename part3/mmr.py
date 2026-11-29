import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from part1.run_all import (
    K, REL_THRESHOLD, catalogue_coverage, index_data, item_knn, load_ratings, ndcg_at_k, temporal_split,
)
from part3.genre_features import build_genre_vectors

N_CANDIDATES = 100  # MMR only re-orders the top 100 items of the base model


def genre_distance_matrix(vectors, item_ids):
    """Jaccard distance between all items, same definition as genre_distance"""
    genres = np.array([vectors[int(item)] for item in item_ids], dtype=np.float32)
    shared = genres @ genres.T
    sizes = genres.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - shared
    # no genres on both sides counts as distance 0, like genre_distance
    return np.where(union > 0, 1 - shared / np.maximum(union, 1), 0.0)


def base_candidates(scorer, data, rows, n_candidates=N_CANDIDATES, batch_size=128):
    """Top unseen items of the base model per user, returned as (item indices, scores)"""
    candidates, candidate_scores = [], []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        scores = np.asarray(scorer(batch), dtype=np.float64)
        scores[data.seen[batch].toarray()] = -np.inf
        top = np.argsort(-scores, axis=1, kind="stable")[:, :n_candidates]
        candidates.append(top)
        candidate_scores.append(np.take_along_axis(scores, top, axis=1))
    return np.vstack(candidates), np.vstack(candidate_scores)


def mmr_rerank(candidates, relevance, distance, lam, k=K):
    """Greedy MMR: repeatedly pick the item with the highest
    lam * relevance - (1 - lam) * (max similarity to the items picked so far)

    lam = 1 keeps the base ranking, smaller lam gives more diverse lists
    Returns the k picked item indices in order
    """
    if not 0 <= lam <= 1:
        raise ValueError("lam must be between 0 and 1")

    keep = np.isfinite(relevance)  # drops seen items if a user has fewer unseen items than candidates
    candidates, relevance = np.asarray(candidates)[keep], np.asarray(relevance)[keep]

    # min-max scaling so relevance is in [0, 1] like the similarity
    low, high = relevance.min(), relevance.max()
    relevance = (relevance - low) / (high - low) if high > low else np.zeros(len(relevance))
    similarity = 1 - distance[np.ix_(candidates, candidates)]

    picked = []
    max_similarity = np.zeros(len(candidates))  # similarity to the closest item picked so far
    available = np.ones(len(candidates), dtype=bool)
    for _ in range(min(k, len(candidates))):
        mmr = lam * relevance - (1 - lam) * max_similarity
        mmr[~available] = -np.inf
        best = int(np.argmax(mmr))  # ties go to the item ranked higher by the base model
        picked.append(best)
        available[best] = False
        max_similarity = np.maximum(max_similarity, similarity[best])
    return candidates[picked]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    args = p.parse_args()

    ratings = load_ratings(args.data_dir)
    movies = pd.read_csv(
        args.data_dir / "movies.dat", sep="::", engine="python", header=None,
        names=["item", "title", "genres"], encoding="latin-1",
    )
    train, validation, _ = temporal_split(ratings, 0.05, 0.05)
    data = index_data(train, movies["item"].to_numpy())
    distance = genre_distance_matrix(build_genre_vectors(movies), data.item_ids)

    # same evaluation users as Part 2: at least one relevant validation item and known in train
    relevant = validation[validation["rating"] >= REL_THRESHOLD].groupby("user")["item"].agg(set)
    users = relevant.index[np.isin(relevant.index, data.user_ids)].to_numpy()
    rows = np.searchsorted(data.user_ids, users)

    # ItemKNN was the best Part 2 model on validation, same settings as in Part 2
    candidates, scores = base_candidates(item_knn(data, k=500, similarity="cosine"), data, rows)

    for lam in [1.0, 0.9, 0.7, 0.5, 0.3]:
        lists = [data.item_ids[mmr_rerank(c, s, distance, lam)] for c, s in zip(candidates, scores)]
        ndcg = np.mean([ndcg_at_k(ranked, relevant[user]) for ranked, user in zip(lists, users)])
        coverage = catalogue_coverage(lists, len(data.item_ids))
        print(f"lambda={lam:.1f}  NDCG@{K}={ndcg:.4f}  coverage={coverage:.4f}")


if __name__ == "__main__":
    main()
