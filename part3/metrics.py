"""Extra evaluation metrics for Part 3 (precision, recall, diversity, Gini, calibration)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed, we only save files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def intra_list_diversity(index_lists, distance):
    """Mean pairwise genre distance inside each list, averaged over users.

    index_lists: per-user arrays of item indices (rows/cols of distance).
    """
    values = []
    for idx in index_lists:
        n = len(idx)
        if n < 2:
            continue
        sub = distance[np.ix_(idx, idx)]
        values.append(sub.sum() / (n * (n - 1)))  # diagonal is 0
    return float(np.mean(values))


def gini_index(index_lists, n_items):
    """Gini of item exposure over the whole catalogue (0 = equal exposure, 1 = one item gets everything)."""
    counts = np.bincount(np.concatenate(index_lists), minlength=n_items).astype(np.float64)
    counts.sort()
    total = counts.sum()
    if total == 0:
        return 0.0
    ranks = np.arange(1, n_items + 1)
    return float((2 * ranks - n_items - 1) @ counts / (n_items * total))


def calibration_error(history_genres, list_genres, alpha=0.01):
    """Mean KL divergence between each user's training genre distribution p
    and the genre distribution q of their recommendations (Steck, 2018), with
    q~ = (1 - alpha) * q + alpha * p to avoid log(0)

    lower is better.

    history_genres, list_genres: (n_users, n_genres) genre counts.
    """
    history_genres = np.asarray(history_genres, dtype=np.float64)
    list_genres = np.asarray(list_genres, dtype=np.float64)

    keep = (history_genres.sum(axis=1) > 0) & (list_genres.sum(axis=1) > 0)
    p = history_genres[keep] / history_genres[keep].sum(axis=1, keepdims=True)
    q = list_genres[keep] / list_genres[keep].sum(axis=1, keepdims=True)
    q = (1 - alpha) * q + alpha * p

    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log(p / q), 0.0)
    return float(terms.sum(axis=1).mean())


LAMBDA_COL = "Trade-off parameter"
LAMBDA_LABEL = "MMR λ  (1 = base ranking, lower = more diverse)"


def _find(results: pd.DataFrame, prefix: str) -> str:
    """Find a column by prefix, e.g. 'NDCG@' -> 'NDCG@10'."""
    return next(c for c in results.columns if c.startswith(prefix))


def plot_results(results: pd.DataFrame, fig_dir: Path) -> None:
    """Save the metric plots for the MMR sweep (one row per lambda) to fig_dir."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    results = results.sort_values(LAMBDA_COL, ascending=False)
    lam = results[LAMBDA_COL]
    ndcg = _find(results, "NDCG@")

    # Accuracy vs beyond-accuracy trade-off curves, each point labelled with its lambda
    # Gini is left out because it stays at 0.974-0.975 for every lambda (see the results table)
    tradeoffs = [
        ("Intra-list diversity", "(a) Diversity vs accuracy"),
        ("Calibration error", "(b) Calibration error vs accuracy"),
        ("Catalogue coverage", "(c) Coverage vs accuracy"),
    ]
    fig, axes = plt.subplots(1, len(tradeoffs), figsize=(12, 3.4))
    for ax, (col, title) in zip(axes, tradeoffs):
        ax.plot(results[col], results[ndcg], marker="o", linewidth=1.5)
        for i, (x, y, l) in enumerate(zip(results[col], results[ndcg], lam)):
            # labels alternate above and below so neighbouring points do not overlap
            ax.annotate(f"λ={l:g}", (x, y), textcoords="offset points",
                        xytext=(4, 5 if i % 2 == 0 else -13), fontsize=9)
        ax.set_xlabel(col, fontsize=11)
        ax.set_ylabel(ndcg, fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "accuracy_tradeoffs.png", dpi=200)
    plt.close(fig)

    print(f"Figures saved to {fig_dir}")