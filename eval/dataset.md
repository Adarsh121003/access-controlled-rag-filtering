# Test set and simulated permissions

Built by `src/data.py` and `src/acl.py` (run `make data`). Files in this folder:

| File | What it holds |
|---|---|
| `questions.jsonl` | 400 questions: 300 in the `main` set, 100 in the `forbidden` set |
| `groups.json` | Group id (0-99) of every chunk, for both ACL models, plus the seed |
| `users.jsonl` | One simulated user per question, ACL model and selectivity level (2,400 rows) |

## Source

SQuAD v1.1 train and validation splits (Rajpurkar et al., 2016), CC BY-SA 4.0, downloaded from the Hugging Face dataset `rajpurkar/squad` (`plain_text/*.parquet`). 98,169 questions over 20,958 paragraphs from 490 Wikipedia articles (442 train, 48 validation; the splits share no article).

## Corpus

- One document per article: its paragraphs joined by a blank line, in original order.
- `data/chunks.jsonl`: 28,227 chunks (2,909 validation, 25,318 train), mean 87.1 words and 115.6 tokens (tiktoken `cl100k_base`).
- Chunking rule: close a chunk at 100 words, then cut back to the last sentence end if that keeps at least 60 words; otherwise cut mid-sentence. No overlap.
- Embeddings: `nomic-embed-text` through local Ollama, with the `search_document: ` / `search_query: ` prefixes, unit length. Validation chunk embeddings were reused from an earlier project that used the same chunker (chunk texts checked to be identical, row by row).

## Question filter

Questions are shuffled with seed 42 and taken in that order. A question is kept only if its normalised gold answers (SQuAD rule: lowercase, no punctuation, no articles) appear in exactly one chunk of the whole corpus, and that chunk is the one holding the answer start (the gold chunk). So a context holds the answer if and only if it holds the gold chunk. 400 of the first 837 questions passed; the first 300 kept form the `main` set and the next 100 the `forbidden` set.

- Main set: 300 questions (271 train, 29 validation) from 212 articles.
- Side effect of the filter: short, common answers (years, numbers) are removed more often. Mean first gold answer length is 4.95 words.

## Permissions (ACL models)

100 groups, seed 42 (`numpy.random.default_rng`).

- **clustered:** each article is assigned to one random group and its chunks inherit it. This is like folder or site permissions: what you can see is whole documents. Group sizes range from 0 to 837 chunks (median 279; one group is empty).
- **scattered:** each chunk gets its own random group. Permissions cut across topics. Group sizes range from 238 to 328 chunks.

## Simulated users

Each question gets its own user for each ACL model and selectivity target (50%, 10%, 1% of chunks):

- `main` set: the user always holds the gold chunk's group (the answer is visible). Other groups are added in a random order (seed 42) until the visible share reaches the target; the last group is kept only if that brings the share closer to the target.
- `forbidden` set: the gold chunk's group is never granted. This set checks that no method ever returns a chunk the user may not see; answer-in-context on it must be 0.

Actual visible share (mean, min-max over the 400 users):

| ACL | 50% target | 10% target | 1% target |
|---|---|---|---|
| clustered | 50.0% (48.6-51.4%) | 10.0% (8.6-11.4%) | 1.24% (0.19-2.96%) |
| scattered | 50.0% (49.5-50.5%) | 10.0% (9.5-10.4%) | 1.01% (0.84-1.16%) |

The clustered 1% level is noisy because one group is already about 1% of the corpus and group sizes vary; most users there hold only the gold group (mean 1.1 groups).

## Fields in `questions.jsonl`

| Field | Meaning |
|---|---|
| `id`, `question`, `answers`, `title`, `split` | From SQuAD |
| `article_id` | Article index in the corpus (validation articles 0-47, then train) |
| `answer_start` | Character offset of the first gold answer inside the article document |
| `gold_chunk`, `gold_row` | Chunk holding the answer, and its row in `data/chunks.jsonl` and the embedding matrix |
| `set` | `main` or `forbidden` |
