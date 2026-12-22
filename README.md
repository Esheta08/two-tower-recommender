# Two-Tower Movie Recommender

A retrieval model in PyTorch, trained on MovieLens-1M. One tower embeds a
user, the other embeds a movie, and the recommendations are the movies whose
vectors have the highest dot product with the user's vector.

```
            USER TOWER                                ITEM TOWER
 user id ─┐                               movie id ─┐  (dropped 10% of the time)
 gender  ─┤                               genres   ─┤  (mean of genre embeddings)
 age     ─┼─ concat → MLP → L2-norm → u   year     ─┴─ concat → MLP → L2-norm → v
 job     ─┤
 last 20 ─┘ (mean of item embeddings)
 movies
                        score(user, movie) = u · v / temperature
```

## Objectives

1. Pick the few hundred movies a user is most likely to watch next out of the whole catalogue, fast.
2. Learn from implicit feedback: which movies a user watched, and in what order.
3. Use content features (genres, year) so that movies with few ratings still get sensible vectors.
4. Keep the towers separate, so item vectors are computed once offline and stored in an index.
5. Beat a popularity baseline on held-out future interactions.

## Project layout

| File | What it does |
|---|---|
| `twotower/data.py` | Loads MovieLens, builds user and item feature tables, makes the time-based split |
| `twotower/model.py` | `UserTower`, `ItemTower`, `TwoTowerModel`, in-batch softmax loss with logQ correction |
| `twotower/train.py` | Training loop. Keeps the best epoch on validation Recall@50 and writes test metrics |
| `twotower/evaluate.py` | Recall@K, NDCG@K, MRR over the full catalogue, plus the popularity baseline |
| `twotower/index.py` | Nearest-neighbour search over item vectors (FAISS if installed, else NumPy) |
| `twotower/recommend.py` | Command line tool: recommendations for a user, or movies similar to a movie |
| `twotower/synthetic.py` | Writes a small synthetic dataset in MovieLens format, for tests |
| `scripts/download_movielens.py` | Downloads MovieLens-1M (about 6 MB) from GroupLens |
| `tests/test_pipeline.py` | End-to-end test: train, evaluate, recommend |

## How it works

**Split.** Each user's ratings are sorted by time. The last movie is the test
target and the second-to-last is the validation target. Every earlier position
becomes a training example: *(user, the 20 movies before it) → this movie*.
Every rating counts as a positive interaction, whatever the star value.

**Loss.** In each batch of 1024 examples, every other row's movie serves as a
negative (in-batch softmax). Popular movies appear as negatives far more often
than rare ones, so the log of each movie's frequency is subtracted from its
score (the logQ correction). If the same movie appears twice in a batch, it is
not counted as its own negative.

**Evaluation.** For each test user, every movie is scored, movies they have
already rated are removed, and we record where the true next movie lands. No
sampled negatives are used, so these numbers are harder to inflate than the
"1 positive vs 100 random" numbers some papers report.

**Serving.** After training, `train.py` runs every movie through the item tower
and saves `artifacts/item_vectors.npy`. At request time only the user tower
runs. Its vector is matched against the index, and seen movies are filtered out.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # synthetic data, ~3 s

python scripts/download_movielens.py           # MovieLens-1M → data/ml-1m/
python -m twotower.train                       # trains, prints val/test metrics
python -m twotower.recommend --user 42
python -m twotower.recommend --similar-to "Toy Story"
```

No download? `python -m twotower.train --synthetic` runs the whole pipeline on generated data.

Useful flags: `--epochs`, `--batch-size`, `--temperature`, `--max-hist`,
`--id-dropout`, and `--no-logq` (to measure what the correction is worth).

## Results

### Synthetic data (600 users, 500 movies; `--epochs 20 --batch-size 256`)

| Model | Recall@10 | Recall@50 | NDCG@10 | MRR |
|---|---|---|---|---|
| Popularity | 0.107 | 0.295 | 0.055 | 0.053 |
| Two-tower, no logQ | 0.088 | 0.350 | 0.042 | 0.044 |
| **Two-tower** | **0.135** | **0.415** | **0.070** | **0.068** |

### MovieLens-1M

6,040 users, 3,883 movies, 988k training examples. Test set = each user's last
movie, ranked against every movie they haven't rated. 20 epochs, about 15–25 s
per epoch on a laptop CPU.

| Model | Recall@10 | Recall@50 | Recall@100 | NDCG@10 | MRR |
|---|---|---|---|---|---|
| Popularity | 0.035 | 0.129 | 0.213 | 0.017 | 0.019 |
| Two-tower, no logQ (20 epochs) | 0.111 | 0.313 | 0.425 | 0.056 | 0.052 |
| Two-tower (8 epochs) | 0.169 | 0.398 | — | 0.088 | 0.078 |
| **Two-tower (20 epochs, default)** | **0.188** | **0.432** | **0.550** | **0.100** | **0.088** |

- Against popularity, the model finds the user's real next movie in its top 10 about **5.3× as often**.
- The logQ correction is worth a lot. Without it, popular movies are pushed down too hard, and Recall@10 drops from 0.188 to 0.111.
- Validation scores were still rising slowly at epoch 20, so longer training may help a little.

Sample output:

```
$ python -m twotower.recommend --user 1
Most recent: Pocahontas, Mulan, Hercules, A Bug's Life, Antz
Top 5: The Little Mermaid, The Lion King, The Rescuers Down Under,
       Alice in Wonderland, 101 Dalmatians

$ python -m twotower.recommend --similar-to "Alien ("
2001: A Space Odyssey, A Clockwork Orange, Aliens, The Terminator, Jaws, ...
```

Similar-movie results reflect who watches what together, not genre alone.
For example, The Godfather's nearest neighbours are other widely loved
classics (Star Wars, Casablanca, The Godfather Part II) rather than other crime films.

## Next steps

- **Ranking stage:** rerank the top 200 candidates with a heavier model that can cross user and item features.
- **Better history encoder:** replace the mean of history embeddings with a GRU or a small transformer, so order matters.
- **Title text:** add a sentence-embedding of the title or plot to the item tower.
- **Hard negatives:** add movies a user was shown but skipped, or high-scoring wrong movies.
- **Scale:** use `faiss.IndexHNSWFlat` and recompute item vectors on a schedule.
