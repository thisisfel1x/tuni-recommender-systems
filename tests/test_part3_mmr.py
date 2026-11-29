import numpy as np
import pandas as pd
import pytest

from part1.run_all import index_data
from part3.genre_features import build_genre_vectors, genre_distance
from part3.mmr import base_candidates, genre_distance_matrix, mmr_rerank


def test_distance_matrix_matches_genre_distance():
    movies = pd.DataFrame({
        "item": [10, 20, 30, 40],
        "genres": ["Action|Sci-Fi", "Action|Comedy", "Drama", "Action|Sci-Fi"],
    })
    vectors = build_genre_vectors(movies)
    ids = np.array([10, 20, 30, 40])

    distance = genre_distance_matrix(vectors, ids)

    for a in range(4):
        for b in range(4):
            assert distance[a, b] == pytest.approx(genre_distance(vectors[ids[a]], vectors[ids[b]]))


def test_lambda_one_keeps_base_ranking():
    distance = np.zeros((4, 4))  # all items look the same
    candidates = np.array([2, 0, 3, 1])
    relevance = np.array([0.9, 0.8, 0.5, 0.1])

    assert mmr_rerank(candidates, relevance, distance, lam=1.0, k=3).tolist() == [2, 0, 3]


def test_low_lambda_prefers_other_genre():
    # items 0 and 1 have the same genres, item 2 is completely different
    distance = np.array([
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ])
    candidates = np.array([0, 1, 2])
    relevance = np.array([1.0, 0.9, 0.5])

    assert mmr_rerank(candidates, relevance, distance, lam=1.0, k=2).tolist() == [0, 1]
    assert mmr_rerank(candidates, relevance, distance, lam=0.3, k=2).tolist() == [0, 2]


def test_invalid_lambda():
    with pytest.raises(ValueError):
        mmr_rerank(np.array([0]), np.array([1.0]), np.zeros((1, 1)), lam=1.5)


def test_base_candidates_skip_seen_items():
    ratings = pd.DataFrame({"user": [1, 1], "item": [10, 30], "rating": [5, 5], "timestamp": [1, 2]})
    data = index_data(ratings, np.array([10, 20, 30, 40]))
    scorer = lambda rows: np.tile([4.0, 3.0, 2.0, 1.0], (len(rows), 1))

    candidates, scores = base_candidates(scorer, data, np.array([0]), n_candidates=2)

    assert data.item_ids[candidates[0]].tolist() == [20, 40]
    assert scores[0].tolist() == [3.0, 1.0]
