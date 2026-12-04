# Recommender Systems Course Project, Group 15

Charleen Lang, Felix Weber, Vinicius Martins

## Setup

Python 3.11, dependencies pinned in `requirements.txt`

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Download MovieLens 1M from https://grouplens.org/datasets/movielens/1m/ and unzip it.
The data directory must contain `ratings.dat` and `movies.dat`

## Run
This command reproduces the Part 1 results and figures.

```bash
python -m part1.run_all --data-dir /path/to/ml-1m --out-dir results/part1
```

## Part 1

- `results/part1/results.csv`: final test results, same columns as the course results template
- `results/part1/tuning_val.csv`: all validation runs used for tuning
- `results/part1/split_report.csv`, `results/part1/data_summary.json`: split and dataset statistics
- `figures/part1/`: plots used in the report

The seed is fixed to 123 (`SEED` in `part1/run_all.py`, can be changed with `--seed`).
Tests: `python -m pytest`

## Part 2

Part 2 adds three recommendation models: Content-Based Filtering, Matrix Factorization, and User-based kNN. Their implementations are in `part2/models.py`.

For the following commands, place `ratings.dat` and `movies.dat` in the `data/` directory.

Run the experiments from the repository root:

```bash
python -m part2.tune_content_mf
python -m part2.tune_user_knn
python -m part2.evaluate_validation
python -m part2.analyze_groups
python -m part2.analyze_item_popularity
python -m part2.sparsity_ablation
python -m part2.evaluate_test
```

Hyperparameters are selected using validation data only. The final models are retrained on train + validation and evaluated on the held-out test set.

Part 2 uses the same temporal split, evaluation metrics, and random seed (123) as Part 1. Statistical comparisons use paired bootstrap confidence intervals, and the additional analyses cover user activity, item popularity, and training-data sparsity (100%, 50%, and 20%).

Results are saved in `results/part2/`, including tuning results, per-user evaluations, bootstrap comparisons, sparsity experiments, and final test results.


## Part 3 – Diversity and Popularity Bias (Track A)

Part 3 investigates whether recommendation diversity can be improved without substantially reducing ranking accuracy.

We use ItemKNN (cosine similarity, k=500), the best-performing model on the Part 2 validation set, as our base recommender. Maximal Marginal Relevance (MMR) reranks the top 100 unseen candidate movies into a final top-10 recommendation list.

### Method

- **Genre representation:** Each movie is represented by a binary vector covering the 18 MovieLens genres.
- **Genre distance:** Jaccard distance measures dissimilarity between the genre vectors.
- **Reranking:** MMR balances the original ItemKNN relevance scores against similarity to already selected movies.
- **Lambda sweep:** We evaluate λ = 1.0, 0.9, 0.7, 0.5 and 0.3 on the validation set.
- **Model selection:** λ = 0.7 is selected using validation results only.
- **Final evaluation:** The selected MMR setting is compared against the ItemKNN baseline on the held-out test set.

We evaluate ranking accuracy (Precision@10, Recall@10 and NDCG@10), intra-list diversity, catalogue coverage, exposure Gini and genre calibration error.

### Running Part 3

For the following commands, place `ratings.dat` and `movies.dat` in the `data/` directory.

Run the experiments from the repository root:

```bash
python -m part3.run_experiments
python -m part3.evaluate_test
```

The first command runs the validation experiments for the different lambda values. The second evaluates the selected setting (λ = 0.7) and the baseline on the held-out test set.

### Results

The final test results are:

| Metric | Baseline (λ = 1.0) | MMR (λ = 0.7) |
|---|---:|---:|
| Precision@10 | 0.1830 | 0.1835 |
| Recall@10 | 0.0740 | 0.0745 |
| NDCG@10 | 0.2079 | 0.2078 |
| Intra-list diversity | 0.7769 | 0.8443 |
| Catalogue coverage | 8.94% | 9.09% |
| Exposure Gini | 0.9750 | 0.9751 |
| Calibration error | 0.9136 | 0.7184 |

MMR improves genre diversity by approximately 8.7% on the test set while maintaining nearly the same average ranking accuracy. Calibration error also decreases substantially.

However, catalogue coverage and exposure Gini remain almost unchanged. This suggests that increasing genre diversity alone does not resolve popularity bias.

### Implementation and outputs

- `part3/genre_features.py`: Genre-vector construction and Jaccard distance.
- `part3/mmr.py`: MMR reranking implementation.
- `part3/metrics.py`: Beyond-accuracy metrics and visualizations.
- `part3/run_experiments.py`: Validation experiments and lambda sweep.
- `part3/evaluate_test.py`: Final held-out test evaluation.
- `results/part3/`: Validation and test results, including per-user recommendations.
- `figures/part3/`: Accuracy–diversity trade-off plots.

All experiments use the same temporal data split as the earlier project parts. The detailed analysis, limitations and subgroup comparisons are discussed in the final report.

Tests: `python -m pytest -v`