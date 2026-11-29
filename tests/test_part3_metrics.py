
import numpy as np
import pytest

from part3.metrics import (
    intra_list_diversity,
    gini_index,
    calibration_error,
)


def test_intra_list_diversity():
    distance = np.array([
        [0.0, 0.4, 1.0],
        [0.4, 0.0, 0.8],
        [1.0, 0.8, 0.0],
    ])

    lists = [
        np.array([0, 2]),
        np.array([0, 1]),
    ]

    assert intra_list_diversity(
        lists, distance
    ) == pytest.approx(0.7)


def test_gini_equal_exposure():
    lists = [
        np.array([0, 1]),
        np.array([2, 3]),
    ]

    assert gini_index(lists, 4) == pytest.approx(0.0)


def test_gini_concentrated_exposure():
    lists = [
        np.array([0]),
        np.array([0]),
    ]

    assert gini_index(lists, 4) == pytest.approx(0.75)


def test_perfect_calibration():
    history = np.array([[3, 1], [1, 3]])
    recommendations = history.copy()

    assert calibration_error(
        history, recommendations
    ) == pytest.approx(0.0)


def test_imperfect_calibration():
    history = np.array([[3, 1]])
    recommendations = np.array([[1, 3]])

    assert calibration_error(
        history, recommendations
    ) > 0