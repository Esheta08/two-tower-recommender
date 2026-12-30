# Two-Tower Movie Recommender

A retrieval model in PyTorch, trained on MovieLens-1M. One tower embeds a
user, the other embeds a movie, and the recommendations are the movies whose
vectors have the highest dot product with the user's vector.

![The demo web app: user 42's recent 1980s comedies, and the model's recommendations of more 1980s comedies](docs/demo-user.png)

*The [demo web app](#demo): user 42 has been watching 1980s comedies, so the model recommends more of them.*

```
            USER TOWER                                ITEM TOWER
 user id ─┐                               movie id ─┐  (dropped 10% of the time)
 gender  ─┤                               genres   ─┤  (mean of genre embeddings)
 age     ─┼─ concat → MLP → L2-norm → u   year     ─┴─ concat → MLP → L2-norm → v
 job     ─┤
 last 20 ─┘ (transformer over item embeddings;
 movies     --history-encoder can also be gru or mean)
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
| `twotower/index.py` | Exact nearest-neighbour search over item vectors: NumPy (default) or FAISS |
| `twotower/recommend.py` | `Recommender` class and command line tool: recommendations for a user, a hand-made history, or similar movies |
| `twotower/app.py` | Demo web app and JSON API (standard library only) |
| `twotower/static/index.html` | The demo page: plain HTML, CSS and JavaScript, no outside libraries |
| `twotower/synthetic.py` | Writes a small synthetic dataset in MovieLens format, for tests |
| `scripts/download_movielens.py` | Downloads MovieLens-1M (about 6 MB) from GroupLens |
| `tests/test_pipeline.py` | Encoder unit tests and end-to-end tests: train, evaluate, recommend |
| `tests/test_app.py` | Demo API tests, including a real HTTP round trip |
| `tests/test_new_users.py` | New-user training (short histories, unknown user) and its evaluation |
| `tests/test_ties_and_options.py` | Same-second ratings don't leak their order; training options |
| `tests/test_index_coldstart.py` | FAISS vs NumPy, content-only vectors for unseen movies, hold-out split leakage checks |

## How it works

**Split.** Each user's ratings are sorted by time. The last movie is the test
target and the second-to-last is the validation target. Every earlier position
becomes a training example: *(user, the 20 movies before it) → this movie*.
Every rating counts as a positive interaction, whatever the star value.

**Same-second ratings.** 53% of ratings share a timestamp with the same user's
previous one, because people rate many movies in one sitting. Their true order
is unknown, so ties are put in a fixed random order. An earlier version sorted
them by movie id, which leaked information: within a tied group, the movie to
predict always had the highest id. For 42% of test users the target is tied
with the movie before it, so results also list Recall@10 on the other 58%,
whose target was rated strictly later. That is the harder and more realistic number.

**History encoder.** The user tower turns the last 20 movies into one vector.
Three options, set with `--history-encoder`:

- `mean`: average of the movies' embeddings. Fast, but order is lost.
- `gru`: reads the movies oldest to newest and keeps its final state.
- `transformer` (default): 2 layers of self-attention with recency position
  embeddings, read at the newest movie.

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

**Movies with no training data.** 179 of the 3,883 movies have no training
data (177 were never rated). Their id embeddings were never trained, so they
are left out: their vectors come from genres and year alone, the same input the
item tower sees during training when ID dropout hides a movie's id. That is
not reliable enough to rank them against rated movies, so they are left out of
recommendations. Search and similar movies still show them.

**Index: NumPy or FAISS.** Both are exact. Checked against each other for all
6,040 users and all 3,883 similar-movie lists, they return the same movies;
the only differences are the order of movies with exactly equal scores. At
this size NumPy is as fast (about 0.08 ms per query against FAISS's 0.10 ms),
so it is the default. On macOS the pip wheels of PyTorch and faiss-cpu each
bundle OpenMP and cannot load in one process ("OMP: Error #15"), so
`index.py` imports FAISS only when asked for and refuses it once PyTorch is
loaded. Run FAISS in a process without torch, fed with `item_vectors.npy`.

## Demo

```bash
python -m twotower.app        # then open http://localhost:8000
```

Needs a trained model in `artifacts/`. Three modes:

- **A MovieLens user:** pick a user (or a random one) and see their latest
  movies next to the model's recommendations.
- **Your own history:** search and add movies you like, in order, or load a
  preset (Disney animation, film noir, classic horror, sci-fi, '80s comedy).
  The two-tower model's list is shown next to a simple baseline that averages
  the picked movies' vectors.
- **Similar movies:** nearest neighbours of any movie in item-vector space.
  Clicking any movie title opens this view.

The same server answers JSON: `/api/user/42`, `/api/similar/1`,
`/api/search?q=matrix` and `POST /api/recommend {"items": [...]}`. See the
docstring in `twotower/app.py`.

![The 'Your own history' tab: eight film noir picks, with the two-tower model's recommendations next to the vector-average baseline](docs/demo-own-history.png)

*Eight film noir picks. Left: the two-tower model. Right: the vector-average baseline.*

**What the demo shows about the model.** The user tower gives personal results
even from a few picks: *The Exorcist* alone leads to *Jaws*, *The Shining* and
*Alien*; three noir films lead to *Notorious*, *Laura* and *Key Largo*.
Before the model was trained for new users (see [New users](#new-users-with-only-a-few-movies)),
those three noir films led to *Star Wars* and *Back to the Future*. A hand-made
history uses the trained "unknown user" slot with the most common demographics.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # synthetic data, under a minute

python scripts/download_movielens.py           # MovieLens-1M → data/ml-1m/
python -m twotower.train                       # transformer encoder, ~14 min on an M2 GPU
python -m twotower.train --history-encoder mean  # faster, lower scores
python -m twotower.recommend --user 42
python -m twotower.recommend --similar-to "Toy Story"
```

No download? `python -m twotower.train --synthetic` runs the whole pipeline on generated data.

Useful flags: `--epochs`, `--batch-size`, `--temperature`, `--max-hist`,
`--id-dropout`, `--history-encoder`, `--no-logq` (to measure what the correction is worth),
`--hold-out-frac` (cold-start test, see Results), `--user-dropout` and
`--short-hist-prob` (new-user training, on by default) and `--device`. By default training uses an NVIDIA GPU if there is one, then an
Apple-silicon GPU (`mps`), then the CPU.

## Results

### Synthetic data (600 users, 500 movies; `--epochs 20 --batch-size 256`)

| Model | Recall@10 | Recall@50 | NDCG@10 | MRR |
|---|---|---|---|---|
| Popularity | 0.107 | 0.295 | 0.055 | 0.053 |
| Two-tower, no logQ | 0.088 | 0.350 | 0.042 | 0.044 |
| **Two-tower** | **0.135** | **0.415** | **0.070** | **0.068** |

### MovieLens-1M

6,040 users, 3,883 movies, 988k training examples. Test set = each user's last
movie, ranked against every movie they haven't rated. 20 epochs each.

| Model | Recall@10 | Recall@10, strictly later | Recall@50 | Recall@100 | NDCG@10 | MRR |
|---|---|---|---|---|---|---|
| Popularity | 0.040 | 0.038 | 0.138 | 0.224 | 0.019 | 0.020 |
| Mean history | 0.188 | 0.122 | 0.434 | 0.552 | 0.101 | 0.090 |
| GRU history | 0.272 | 0.192 | 0.543 | 0.656 | 0.153 | 0.133 |
| **Transformer history (default)** | **0.290** | **0.204** | **0.549** | **0.658** | **0.163** | **0.139** |

All models use new-user training (below). Each row is one training run. With
6,040 test users, Recall@10 has a standard error of about 0.006, so smaller
differences mean little.

- **Order matters.** Reading the history as a sequence instead of an average
  raises Recall@10 by 45% (GRU) and 54% (transformer). The movies a user
  watched most recently say the most about what comes next.
- **GRU or transformer is close.** The transformer is ahead on the test set
  (0.290 vs 0.272), but they tie on validation (0.297 vs 0.298).
- The transformer finds the user's real next movie in its top 10 about **7× as often** as popularity.
- **Tried without a clear gain:** a cosine learning-rate schedule
  (`--schedule cosine`) and, on top of it, one movie-id table shared by both
  towers (`--share-item-emb`). Validation Recall@10 was 0.296 and 0.299,
  against 0.297 without them.

### Earlier experiments

Everything from here down to the sample output, except the "Current model"
column, was measured **before** the same-second fix. Each comparison was made on
the same data, so it still shows what a change did, but the values are not
directly comparable with the table above.

**logQ correction.** Without it, popular movies are pushed down too hard, and
the mean model's Recall@10 drops from 0.188 to 0.111.

**CPU vs Apple GPU (M2), transformer, 20 epochs:**

| Device | Time per epoch | Total | Test Recall@10 | Test Recall@50 |
|---|---|---|---|---|
| CPU (8 cores, two runs sharing it) | ~3–4 min | ~65 min | 0.296 | 0.551 |
| Apple GPU (`mps`) | ~40 s | **13.4 min** | 0.288 | 0.555 |

The GPU is about 5× faster, and the scores differ by no more than noise.

### New users with only a few movies

Every MovieLens user has 20 or more ratings. At first the user tower always had
a trained user id to lean on, and saw short histories only at the very start of
each user's timeline. Someone typing three movies into the demo has a short
history and no id, a combination it never saw in training. To measure this, each test user is turned
into a brand-new user: no id, typical demographics, and only their *n* most
recent movies. "Blockbusters" is the share of top-10 slots taken by the 100
most-rated movies.

| Movies known | Before: Recall@10 | Blockbusters | **After: Recall@10** | Blockbusters | Vector-average baseline | Current model |
|---|---|---|---|---|---|---|
| 1 | 0.011 | 92% | **0.152** | 31% | 0.102 | 0.137 |
| 2 | 0.014 | 92% | **0.209** | 31% | 0.115 | 0.191 |
| 3 | 0.024 | 93% | **0.227** | 32% | 0.120 | 0.207 |
| 5 | 0.108 | 75% | **0.238** | 32% | 0.098 | 0.223 |
| 10 | 0.219 | 42% | **0.250** | 30% | 0.075 | 0.241 |
| 20 | 0.242 | 33% | **0.260** | 29% | 0.046 | 0.249 |

The fix is two kinds of training-time augmentation (`augment_batch` in `train.py`):

- **Short histories** (`--short-hist-prob 0.3`): 30% of training rows keep only
  their last 1–5 movies.
- **Unknown user** (`--user-dropout 0.1`): 10% of rows replace the user with
  the "unknown user" slot (user index 0, typical demographics), the same slot
  the demo uses for typed-in picks. That slot is now trained instead of being
  an average of other users.

Results:

- With 1–3 movies, Recall@10 is **10–15× higher**, and blockbusters drop from
  92% of the list to about 30%. The model now beats the vector-average baseline
  at every history length; before, it lost below 5 movies.
- No measurable cost for normal users: test Recall@10 is 0.288, the same as a
  GPU run of the same model without augmentation (0.288).
- A stronger setting (20% unknown user, 50% short histories) gave the same
  results within noise, so the moderate one is the default.
- "Current model" is Recall@10 for the model retrained after the same-second
  fix. It also beats its own vector-average baseline (0.056–0.132) at every length.

**Movies the model has never seen.** To test whether the item tower can
place a movie with no ratings, `--hold-out-frac 0.1` hides 371 randomly chosen
rated movies (10%) from training entirely: from training, validation, test and
every user's history. For each of 20,000 interactions with those movies, the
user's vector (built from the movies they watched before it) ranks the held-out
movies, and we record where the movie they actually watched lands.

| Held-out movies, ranked among themselves | Recall@10 | Recall@50 | NDCG@10 |
|---|---|---|---|
| Random order | 0.028 | 0.142 | 0.013 |
| Untrained id embedding left in | 0.268 | 0.579 | 0.141 |
| **Content only: genres + year (default)** | **0.369** | **0.692** | **0.206** |
| Content only, trained without ID dropout | 0.344 | 0.684 | 0.191 |

- The item tower places unseen movies far better than chance: the right movie
  is in the top 10 about **13× as often** as with a random order.
- Dropping the untrained id embedding matters: Recall@10 rises from 0.268 to 0.369 (+38%).
- ID dropout during training helps a little more (0.344 to 0.369), with no
  measurable cost on normal recommendations (test Recall@10 0.285 vs 0.287,
  within run-to-run noise).
- These movies are ranked only against each other, so the numbers answer
  "which of these new movies will this user pick?", not whether they should
  beat established movies in the main list.
- Applying the fix to the main model moved its test Recall@10 from 0.296 to
  0.295, within noise.

Sample output:

```
$ python -m twotower.recommend --user 1
Most recent: Pocahontas, Hercules, Mulan, The Hunchback of Notre Dame, Antz
Top 5: Anastasia, The Prince of Egypt, The Lion King, Home Alone,
       Beavis and Butt-head Do America

$ python -m twotower.recommend --user 42
Most recent: Fletch, The Man with Two Brains, Gremlins, Sixteen Candles, Scrooged
Top 5: Crocodile Dundee, Mr. Mom, Little Shop of Horrors, Pretty in Pink,
       History of the World: Part I

$ python -m twotower.recommend --similar-to "Alien ("
Jaws, Star Wars: Episode IV, The Terminator, A Clockwork Orange, Blade Runner, ...
```

Similar-movie results reflect who watches what together, not genre alone.
For example, after The Godfather: Part II, The Godfather's nearest neighbours are other
widely loved classics (One Flew Over the Cuckoo's Nest, Schindler's List, Star Wars) rather than other crime films.

## Next steps

- **Demographics for new users:** the demo uses the most common age, gender
  and occupation; asking for them (or training an "unknown" category) could help.
- **Ranking stage:** rerank the top 200 candidates with a heavier model that can cross user and item features.
- **Longer history:** `--max-hist 50` is untested. One run was stopped at epoch 12 of 20, too early to judge,
  and it took about twice as long per epoch.
- **Title text:** add a sentence-embedding of the title or plot to the item tower.
- **Hard negatives:** add movies a user was shown but skipped, or high-scoring wrong movies.
- **Scale:** at millions of movies, use an approximate FAISS index (`IndexHNSWFlat`) in a separate search service, and recompute item vectors on a schedule.

## Data credit

This project uses the [MovieLens 1M dataset](https://grouplens.org/datasets/movielens/1m/)
from GroupLens Research at the University of Minnesota, who do not endorse this project:

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History
> and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4,
> Article 19 (December 2015), 19 pages. https://doi.org/10.1145/2827872

The data is not included in this repository. `scripts/download_movielens.py`
downloads it from GroupLens. Its [terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)
allow research use, but not redistribution or commercial use without permission.
