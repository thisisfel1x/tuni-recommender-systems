
"""Genre representations and distances for Part 3 MMR re-ranking."""

import numpy as np
import pandas as pd


def build_genre_vectors(movies: pd.DataFrame) -> dict[int, np.ndarray]:
    """Create one binary genre vector per movie."""

    required = {"item", "genres"}
    if not required.issubset(movies.columns):
        raise ValueError("movies must have 'item' and 'genres' columns")

    metadata = movies.drop_duplicates(subset="item")

    # Extract the genre labels of every movie.
    genre_lists = metadata["genres"].fillna("").map(
        lambda value: [
            genre
            for genre in str(value).split("|")
            if genre and genre != "(no genres listed)"
        ]
    )

    # Use the same genre order for all movies.
    genre_names = sorted({
        genre
        for genres in genre_lists
        for genre in genres
    })

    genre_index = {
        genre: index
        for index, genre in enumerate(genre_names)
    }

    vectors = {}

    for movie_id, genres in zip(metadata["item"], genre_lists):
        vector = np.zeros(len(genre_names), dtype=np.uint8)

        for genre in genres:
            vector[genre_index[genre]] = 1

        vectors[int(movie_id)] = vector

    return vectors


def genre_distance(
    vector_a: np.ndarray,
    vector_b: np.ndarray,
) -> float:
    """Calculate Jaccard distance between two genre vectors."""

    a = np.asarray(vector_a, dtype=bool)
    b = np.asarray(vector_b, dtype=bool)

    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError(
            "Genre vectors must be 1D arrays of the same length"
        )

    union = np.count_nonzero(a | b)

    if union == 0:
        return 0.0

    shared = np.count_nonzero(a & b)

    return float(1.0 - shared / union)