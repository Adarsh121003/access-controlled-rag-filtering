# Access-controlled RAG retrieval: post-filter vs pre-filter vs in-graph filter

In a company RAG system, each user may only see some of the documents. A common shortcut is to run a normal vector search for the top results and then drop the chunks the user is not allowed to see ("post-filter"). This repo measures what that shortcut costs:

> When each user may only see part of the corpus, how many answers does post-filtered vector search lose, and what does each fix cost in latency?

Published filtered-search benchmarks report vector recall. This repo measures the RAG outcome instead: is the answer still in the context the model gets, and how often does the user get a short or empty context?

## Short answer

- **Post-filtering loses more answers the less a user can see.** When a user may see 1% of the chunks, plain post-filter top-5 had the answer in context for 48.7% of questions. Searching only the chunks the user may see gave 85.0%. Post-filter lost 43% of the answers the user was allowed to get, and **half of the queries (49.7%) got an empty context**.
- **The loss is near zero at 50% visibility, but the context still gets thin.** Post-filter scored 48.7% vs 53.0%, but 97% of queries got fewer than 5 chunks.
- **Over-fetching helps but does not close the gap at low visibility.** Fetching 100 and filtering gave 71.3% at 1%; fetching 500 gave 83.0%, and 28% of queries still got fewer than 5 chunks. Part of the remaining loss is not about filtering at all: deep HNSW result lists are less exact (recall@100 vs exact search was 90%).
- **hnswlib's in-graph filter matched the exact result on every question, but it is the slowest option at 1%**: 10.5 ms median, vs 0.20 ms for exact search over only the permitted chunks. At 1% visibility it looked at half of all chunks per query to find 5 visible ones.
- **When permissions follow whole documents (clustered), the same pattern holds but the gap is smaller**: 48.7% vs 71.7% at about 1% visibility.
- **No method leaked a chunk the user may not see** (0 leaks in 36,000 searches, including 100 questions whose answer was deliberately hidden).

My practical takeaway: do not post-filter a small top-k. If users see a small share of the corpus, filter before or during the search. For very small permitted sets, exact search over just those chunks, or a separate index per permission group, was both the fastest and the most accurate option in this test.

## Setup

**Data.** SQuAD v1.1 train + validation (490 Wikipedia articles, 20,958 paragraphs). Each article is joined into one document and split into chunks of about 100 words, cut at sentence ends when possible: **28,227 chunks**. Details in [`eval/dataset.md`](eval/dataset.md).

**Embeddings and index.** `nomic-embed-text` through local Ollama (768 dimensions, cosine). One HNSW index over all chunks (`hnswlib` 0.8.0, M = 16, ef_construction = 200, seed 42). Main results use ef_search = 100.

**Permissions (simulated).** 100 groups. Two ways to assign them:

| ACL model | How chunks get a group | Real-world analogue |
|---|---|---|
| Scattered | Each chunk gets its own random group | Row-level or per-record permissions that cut across topics |
| Clustered | Each article gets a random group; its chunks inherit it | Folder, site or document-level permissions |

**Simulated users.** Each test question gets its own user, who holds the gold chunk's group plus random other groups until the user can see a target share of all chunks: **50%, 10% or 1%**. The same 300 questions are used for every method, level and ACL model, so all comparisons are paired. (In the clustered model the 1% level is noisy: actual visibility is 0.19% to 2.96%, mean 1.24%, because group sizes vary.)

**Test sets.** 300 questions (seed 42) whose answer string appears in exactly one chunk of the corpus, so "answer in context" equals "the gold chunk was retrieved". Plus 100 "forbidden" questions whose answer chunk is not visible to the user, to check that no method leaks it.

**Methods.** Every method returns at most 5 permitted chunks.

| ID | Method |
|---|---|
| A | Post-filter: HNSW top-5, then drop chunks the user may not see (can return fewer than 5) |
| B | Post-filter with over-fetch: HNSW top-N (N = 20, 100, 500), drop non-permitted, keep the first 5 |
| C | Pre-filter, exact: brute-force cosine over only the permitted chunks (the ceiling) |
| D | In-graph filter: `hnswlib` `knn_query(..., filter=...)`, which checks permissions while it walks the graph |
| E | One HNSW index per group: query each of the user's groups, merge the results |

**Metrics.**

- *Answer in context@5*: a gold answer appears in the returned chunks after SQuAD normalisation (lowercase, no punctuation, no articles).
- *Recall@5 vs C*: share of the exact pre-filter top-5 that the method also returned.
- *Short / empty*: share of queries that got fewer than 5 chunks / no chunks at all.
- *Latency*: the search call only, single thread, after a warm-up pass, with the method order shuffled per query. Query embedding and building the user's permission mask are not timed (they are the same for every method).
- *Leaks*: returned chunks the user may not see, checked by separate code from the permission groups.
- *Statistics*: 95% bootstrap intervals (1,000 resamples, seed 42); exact McNemar tests for paired comparisons, with Holm correction across all 24 tests.

**Hardware.** Intel i7-1185G7 laptop CPU, 30.7 GB RAM, Linux, Python 3.11, Ollama 0.18.2. No GPU, no paid APIs. Versions and model digest: [`results/environment.json`](results/environment.json).

## Results

![Answer in context vs visibility](results/answer_in_context.png)

### Scattered permissions (300 questions per row)

| Visible | Method | Answer in context@5 (95% CI) | Recall@5 vs C | Short (<5) | Empty | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| 50% | A post-filter top-5 | 48.7% (43.0-54.3) | 54.4% | 97.3% | 1.0% | 0.25 | 0.37 |
| 50% | B100 over-fetch 100 | 53.0% (47.3-58.7) | 97.6% | 0.0% | 0.0% | 0.28 | 0.39 |
| 50% | B500 over-fetch 500 | 53.0% (47.3-58.7) | 99.8% | 0.0% | 0.0% | 1.22 | 1.52 |
| 50% | C pre-filter exact | 53.0% (47.3-58.7) | 100% | 0.0% | 0.0% | 3.65 | 3.88 |
| 50% | D in-graph filter | 53.0% (47.3-58.7) | 99.5% | 0.0% | 0.0% | 0.54 | 0.76 |
| 50% | E index per group | 53.0% (47.3-58.7) | 100% | 0.0% | 0.0% | 3.77 | 4.01 |
| 10% | A | 48.7% (43.0-54.3) | 18.0% | 100% | 30.7% | 0.33 | 0.45 |
| 10% | B100 | 66.3% (61.0-71.7) | 93.2% | 3.0% | 0.0% | 0.35 | 0.49 |
| 10% | B500 | 67.3% (62.0-72.7) | 99.1% | 0.0% | 0.0% | 1.46 | 1.87 |
| 10% | C | 67.3% (62.0-72.3) | 100% | 0.0% | 0.0% | 1.43 | 1.57 |
| 10% | D | 67.3% (62.0-72.3) | 99.9% | 0.0% | 0.0% | 2.60 | 3.31 |
| 10% | E | 67.3% (62.0-72.3) | 100% | 0.0% | 0.0% | 0.94 | 1.06 |
| 1% | A | **48.7%** (43.0-54.3) | 10.5% | 100% | **49.7%** | 0.32 | 0.45 |
| 1% | B100 | 71.3% (66.0-76.3) | 31.6% | 100% | 10.3% | 0.33 | 0.46 |
| 1% | B500 | 83.0% (78.7-87.0) | 88.1% | 28.3% | 0.0% | 1.32 | 1.72 |
| 1% | C | **85.0%** (81.0-88.7) | 100% | 0.0% | 0.0% | **0.20** | 0.25 |
| 1% | D | 85.0% (81.0-88.7) | 100% | 0.0% | 0.0% | **10.51** | 13.52 |
| 1% | E | 85.0% (81.0-88.7) | 100% | 0.0% | 0.0% | 0.10 | 0.13 |

### Clustered permissions (whole articles)

| Visible (actual mean) | Method | Answer in context@5 (95% CI) | Recall@5 vs C | Short (<5) | Empty | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| 50% (50.0%) | A | 48.7% (43.0-54.3) | 64.6% | 77.3% | 2.0% | 0.24 | 0.36 |
| 50% | B100 | 51.7% (46.3-57.3) | 97.4% | 0.0% | 0.0% | 0.27 | 0.38 |
| 50% | C | 52.0% (46.3-57.7) | 100% | 0.0% | 0.0% | 3.59 | 3.85 |
| 50% | D | 52.0% (46.3-57.7) | 99.3% | 0.0% | 0.0% | 0.52 | 0.76 |
| 10% (10.0%) | A | 48.7% (43.0-54.3) | 37.0% | 88.7% | 22.3% | 0.28 | 0.38 |
| 10% | B100 | 61.7% (56.3-67.0) | 93.7% | 5.7% | 0.0% | 0.29 | 0.40 |
| 10% | C | 62.3% (57.0-67.7) | 100% | 0.0% | 0.0% | 1.14 | 1.24 |
| 10% | D | 62.3% (57.0-67.7) | 100% | 0.0% | 0.0% | 1.97 | 3.01 |
| 1% (1.24%) | A | 48.7% (43.0-54.3) | 31.0% | 89.3% | 35.3% | 0.29 | 0.39 |
| 1% | B100 | 64.3% (59.0-70.0) | 71.9% | 45.0% | 5.3% | 0.31 | 0.42 |
| 1% | B500 | 70.3% (65.3-75.3) | 95.9% | 6.3% | 0.3% | 1.25 | 1.50 |
| 1% | C | 71.7% (66.7-77.0) | 100% | 0.0% | 0.0% | 0.19 | 0.30 |
| 1% | D | 71.7% (66.7-77.0) | 100% | 0.0% | 0.0% | 7.56 | 12.48 |
| 1% | E | 71.3% (66.3-76.7) | 99.9% | 0.0% | 0.0% | 0.10 | 0.14 |

All methods, including B20 and B500 at every level: [`results/summary.md`](results/summary.md) and [`results/summary.csv`](results/summary.csv).

### Paired tests (McNemar, Holm-corrected)

| Comparison | Scattered 50% / 10% / 1% | Clustered 50% / 10% / 1% |
|---|---|---|
| A vs D (post-filter vs in-graph) | p = 0.003 / 6e-16 / 7e-32 | p = 0.023 / 2e-11 / 7e-20 |
| B100 vs D (over-fetch 100 vs in-graph) | p = 1 / 1 / 2e-11 | p = 1 / 1 / 7e-6 |
| D vs C (in-graph vs exact) | identical on every question | identical on every question |

Post-filter (A) never found an answer that the in-graph filter missed: every disagreement went D's way. B100 was ahead of D on 1 question at 10% visibility in each ACL model (HNSW skipped a closer permitted chunk, which moved the answer chunk up into the top 5), and behind on 3-4. Full table with the counts: [`results/stats.csv`](results/stats.csv).

### Latency vs quality at 1% visibility

![Latency vs quality](results/latency_vs_quality.png)

### Why the in-graph filter is slow at low visibility

hnswlib keeps walking the graph until it has collected ef permitted candidates. When few chunks are permitted, it has to look at many chunks to find them. Median number of chunks checked per query (ef = 100), from [`results/filter_calls.csv`](results/filter_calls.csv):

| Visible | Scattered | Clustered |
|---|---|---|
| 50% | 488 (1.7% of corpus) | 468 (1.7%) |
| 10% | 2,050 (7.3%) | 1,782 (6.3%) |
| 1% | 14,240 (50.5%) | 9,800 (34.7%) |

The filter in hnswlib's Python API is a Python callback. Its fixed cost is small here: a search with an always-true filter took 0.36 ms vs 0.31 ms without a filter. So most of the 10 ms is the graph walk, not Python. Brute force over the 1% of permitted chunks (about 280 vectors) is far cheaper than walking half of a graph.

Lowering ef does not fix it (scattered, 1% visible):

| ef_search | D answer in context | D p50 ms | A answer in context | A p50 ms |
|---|---|---|---|---|
| 20 | 85.0% | 3.83 | 45.3% | 0.11 |
| 50 | 85.0% | 7.11 | 46.7% | 0.18 |
| 100 | 85.0% | 10.51 | 48.7% | 0.32 |
| 200 | 85.0% | 14.61 | 48.7% | 0.57 |
| 400 | 85.0% | 17.04 | 48.7% | 1.04 |

A larger ef does not help post-filter either: its problem is that the answer chunk is not in the unfiltered top-5, not that the search is inexact.

## What surprised me

1. **The ceiling goes up as visibility goes down.** With fewer permitted chunks there are fewer distractors, so exact pre-filter finds more answers (53% at 50% visible, 85% at 1%). Post-filter cannot benefit from this: it ranks against the whole corpus first, so it stays at 48.7% at every level. The gap grows exactly where permissions are tight.
2. **Over-fetch fails for two reasons, not one.** At 10% visibility every question that over-fetch 100 or 500 lost was an HNSW miss: the answer chunk was within the exact top-N, but HNSW did not return it. Unfiltered HNSW recall vs exact search was 98.3% at k = 5 but 90.2% at k = 100 (ef = 100), and 95.9% at k = 500 (ef = 500). See [`results/hnsw_recall.csv`](results/hnsw_recall.csv).
3. **Scattered permissions hurt post-filter more than clustered ones.** When permissions follow whole articles, the chunks that rank just above the answer are often from the same article, so the user can see them too. When permissions are scattered, those same-article neighbours usually belong to someone else and are dropped.
4. **The "smart" option was the slowest at 1%.** The in-graph filter was always as good as exact search, but slower than exact search at 10% and 1%, and 50x slower at 1%.

## Failures (read by hand)

[`results/failures.md`](results/failures.md) walks through 7 lost cases. The patterns:

- **Other users' chunks from the same article push the answer out** (scattered, 1%): for "Where did the torch route start in Buenos Aires?", the unfiltered top-5 were all chunks of the same article, none visible to this user, so post-filter returned an empty context. The answer chunk was rank 1 among the visible chunks.
- **Weak queries are rescued by a pre-filter**: for "Where is the OTS in the US currently located?", the answer chunk was rank 380 in the full corpus (generic "X is located in Y" chunks ranked higher) but rank 2 among the chunks the user may see.
- **HNSW misses inside the over-fetch depth**: for a question about the Delhi Metro, the answer chunk was rank 41 by exact cosine, but HNSW with ef = 500 did not return it in its top 500.

## Limits of this test

- **Simulated permissions.** Groups are random. Real permission systems have structure (teams, projects, document types). The two ACL models are meant to bracket that, not to copy any real system.
- **One retriever, modest baseline.** Dense retrieval only (`nomic-embed-text`). Even without any filter, only about 49-53% of answers are in the top-5 at 28K chunks. A stronger retriever or reranker would lift all numbers; the comparison between filtering methods is the point here.
- **One corpus size and one machine.** 28,227 chunks on one laptop CPU, single thread. At millions of chunks, brute-force pre-filter (C) gets slower in proportion to the permitted set, and an in-graph filter or per-group index may win. The latency ranking here should not be read as general.
- **One ANN library.** In-graph filtering in other engines (e.g. ACORN-style indexes, or engines that switch to brute force for small permitted sets) can behave very differently from hnswlib's filter.
- **Clustered 1% is noisy.** Actual visibility ranged from 0.19% to 2.96% because article groups vary in size.
- **Answer in context, not answer quality.** No reader model is run; a context that contains the answer is necessary, not sufficient, for a correct answer.
- **Question filter.** Only questions whose answer string appears in exactly one chunk are kept, so short, common answers (years, numbers) are under-represented.

## Related work

- ACORN: predicate-agnostic search over vector embeddings with HNSW. Its HNSW post-filter baseline needed the most distance computations to reach 0.8 recall on SIFT 1M. <https://arxiv.org/pdf/2403.04871>
- FCVI (arXiv 2506.15987): reports post-filter HNSW recall around 85-87% vs 94-96% for pre-filter and FCVI. <https://arxiv.org/html/2506.15987>
- Revisiting Filtered ANN Benchmarks (arXiv 2606.14193): a hardness-controlled benchmark generator for filtered search. <https://arxiv.org/pdf/2606.14193>
- SIEVE (arXiv 2507.11907): filtered search with a collection of indexes, close in spirit to method E. <https://arxiv.org/pdf/2507.11907>
- MicroNN (arXiv 2504.05573): an optimizer that switches between pre- and post-filtering. <https://arxiv.org/pdf/2504.05573>
- pgvector filtered recall: shows pgvector HNSW recall collapsing under WHERE filters, including zero-row results by default. <https://github.com/OmkarPalika/pgvector-filtered-recall>
- "Metadata filtering in vector search: post-filter loses results, measured" (DEV): 19% recall at 1% selectivity with post-filter top-100 on 100k vectors. <https://dev.to/recallrundev/metadata-filtering-in-vector-search-post-filter-loses-results-measured-4gm2>

These all measure vector recall. This repo looks at the RAG outcome under per-user permissions: whether the answer reaches the context, and how often the context is short or empty.

## How to run

Needs Python 3.11 and [Ollama](https://ollama.com) running locally.

```bash
make setup   # .venv with pinned packages, pull nomic-embed-text
make data    # download SQuAD, chunk, embed (~90 min on a laptop CPU, resume-safe), build test sets
make run     # every method x question x visibility level (~2 min)
make eval    # scores, paired tests, filter cost, lost cases, charts -> results/
make test    # unit tests (filter logic, leak check, metrics)
```

## Files

| Path | What it is |
|---|---|
| `src/data.py` | Download SQuAD, build one document per article, chunk |
| `src/embed.py` | Embed chunks with Ollama, in resumable shards |
| `src/acl.py` | Group assignment, simulated users, test sets |
| `src/retrieval.py` | Methods A-E |
| `src/run.py` | Runs and times every method |
| `src/evaluate.py` | Metrics, bootstrap intervals, McNemar + Holm |
| `src/filter_cost.py` | Counts chunks checked by the in-graph filter |
| `src/failures.py` | Collects lost cases and HNSW recall vs exact |
| `src/charts.py` | Charts |
| `eval/` | Test questions, group assignment, users, dataset notes |
| `results/` | Summary tables, stats, charts, failures write-up, environment |

## Licence

Code: MIT (see [LICENSE](LICENSE)). Data: SQuAD v1.1 (Rajpurkar et al., 2016), CC BY-SA 4.0, from the Hugging Face dataset [`rajpurkar/squad`](https://huggingface.co/datasets/rajpurkar/squad). The dataset is downloaded by `make data` and not stored in this repo.
