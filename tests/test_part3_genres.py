
import numpy as np
import pandas as pd
import pytest

from part3.genre_features import build_genre_vectors, genre_distance


def test_genre_vectors_use_shared_vocabulary():
    movies = pd.DataFrame({
        "item": [10, 20, 30],
        "genres": ["Action|Sci-Fi", "Action|Comedy", "Drama"],
    })

    vectors = build_genre_vectors(movies)

    assert set(vectors) == {10, 20, 30}
    assert len(vectors[10]) == len(vectors[20])
    assert np.count_nonzero(vectors[10]) == 2

    assert genre_distance(
        vectors[10], vectors[20]
    ) == pytest.approx(2 / 3)

    assert genre_distance(vectors[10], vectors[30]) == 1.0


def test_jaccard_distance_extremes():
    a = np.array([1, 0, 1])

    assert genre_distance(a, a) == 0.0
    assert genre_distance(a, np.array([0, 1, 0])) == 1.0
    assert genre_distance(np.zeros(3), np.zeros(3)) == 0.0


def test_genre_input_validation():
    with pytest.raises(ValueError):
        build_genre_vectors(pd.DataFrame({"item": [1]}))

    with pytest.raises(ValueError):
        genre_distance(np.array([1, 0]), np.array([1]))