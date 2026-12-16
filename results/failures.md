# Lost cases, read by hand

A "lost case" is a question where exact pre-filter (method C) puts the answer chunk in the top-5 context but a post-filter method (A, B100 or B500) does not. All 300 main questions have their answer chunk visible to the user, so every lost case is an answer the user was allowed to get. Raw material: `data/lost_cases.jsonl` (built by `src/failures.py`), with the gold chunk's rank in the full corpus (exact cosine), its rank among the visible chunks, and the unfiltered top-5.

## Why answers are lost: two causes

| Cause | What happens | Fix |
|---|---|---|
| **Beyond N** | The gold chunk is ranked below N in the full corpus, so a top-N search never sees it. The chunks above it belong to other users. | Filter during or before the search, not after. |
| **ANN miss** | The gold chunk is within the exact top-N, but HNSW does not return it. Deep HNSW lists are less exact than shallow ones. | Larger ef, or exact search on the permitted set. |

Counts over all lost cases (300 questions per cell):

| ACL | Visible | Lost by | Beyond N | ANN miss |
|---|---|---|---|---|
| scattered | 1% | A (top-5) | 109 | 0 |
| scattered | 1% | B100 | 36 | 5 |
| scattered | 1% | B500 | 4 | 2 |
| scattered | 10% | A | 56 | 0 |
| scattered | 10% | B100 | 0 | 4 |
| scattered | 10% | B500 | 0 | 1 |
| scattered | 50% | A | 13 | 0 |
| clustered | 1% | A | 69 | 0 |
| clustered | 1% | B100 | 18 | 4 |
| clustered | 1% | B500 | 2 | 2 |
| clustered | 10% | A | 41 | 0 |
| clustered | 10% | B100 | 0 | 3 |
| clustered | 10% | B500 | 0 | 1 |
| clustered | 50% | A | 10 | 0 |
| clustered | 50% | B100 | 0 | 1 |

At 1% visibility in the scattered model, the gold chunk of an A-lost question sits at median rank 33 in the full corpus (range 6 to 985). For B100-lost questions the median rank is 215, and for B500-lost questions it is 586.

Unfiltered HNSW recall against exact search (main set, same index): recall@5 at ef=100 is 98.3%, recall@100 at ef=100 is 90.2%, and recall@500 at ef=500 is 95.9%. Over-fetching asks HNSW for a deep list, and deep lists are where it is least exact.

## Cases

### 1. Other users' chunks from the same article push the answer out (scattered, 1%, lost by A)

- Question: "Where did the torch route start in Buenos Aires?" Answer: "the Lola Mora amphitheatre". Article: 2008 Summer Olympics torch relay.
- The gold chunk is rank 15 in the full corpus and rank 1 among the chunks this user may see.
- The unfiltered top-5 are all chunks of the **same article** (the Olympia lighting, San Francisco, Oman, the end of the Buenos Aires leg). In the scattered model none of them is visible to this user. Post-filter drops all five and returns an **empty context**.
- This is the worst case for post-filtering: the closest chunks are about the right topic but belong to someone else.

### 2. Topical neighbours from other articles (scattered, 1%, lost by A)

- Question: "What is essential to the purity of both religion and civil government?" Answer: "practical distinction".
- The gold chunk is rank 15 overall, rank 1 among visible chunks. The top-5 are religion-and-state chunks from other articles (state religion, Tibetan Buddhism, Vestal virgins). None is visible; post-filter returns nothing. Pre-filter returns the gold chunk first.

### 3. A weak query that only a pre-filter can save (scattered, 1%, lost by A, B100)

- Question: "Where is the OTS in the US currently located?" Answer: "Maxwell Air Force Base in Montgomery, Alabama".
- The gold chunk is rank **380** in the full corpus: the embedding ranks generic "X is located in Y" chunks (UNAM campus, GE headquarters, Rajpath) above it. Among the 1% of chunks this user may see, it is rank 2.
- Even over-fetching 100 misses it. Restricting the search to the visible chunks makes a weak query workable, because most of the distractors are gone.

### 4. An HNSW miss, not a filtering miss (scattered, 1%, lost by B500)

- Question: "The Delhi Metro project was spearheaded by what Indian government figure?" Answer: "Padma Vibhushan E. Sreedharan".
- The gold chunk is rank **41** by exact cosine, well inside 500. HNSW with ef=500, k=500 does not return it; with ef=2000 it does. The top of the list is the lead chunks of biographies (Tito, Gaddafi, Eisenhower, Napoleon), which the question's "government figure" pulls in.
- So B500 loses this question for a reason that has nothing to do with permissions. Methods C (exact) and D (in-graph filter, which keeps walking until it has 5 visible chunks) both find it.

### 5. The answer text is in the gold chunk, but the chunk starts elsewhere (clustered 1% and scattered 10%, lost by B100)

- Question: "What is rubisco's flaw?" Answer: "it has trouble distinguishing between carbon dioxide and oxygen".
- The gold chunk opens with two sentences about cryptophyte pigments and only then gets to carbon fixation. It is rank 21 by exact cosine and HNSW at ef=100 misses it in its top-100 (found at ef=500). Above it: chunks about "flaws" in ACL systems, the Eurozone and economists. The word "flaw" pulls in the wrong topics.
- Chunk boundaries matter here as well as filtering: the answer sentence is near the end of a mixed chunk.

### 6. Even at 50% visibility, post-filter loses a few (clustered, 50%, lost by A)

- Question: "What division of Yale University is credited with nurturing the architectural component of New Haven's economy?" Answer: "The Yale School of Architecture".
- The gold chunk is rank 8 overall and rank 2 among visible chunks. Only 1 of the unfiltered top-5 is visible (an unrelated chunk from another article). Post-filter returns that one chunk; pre-filter returns the gold chunk second.
- At 50% visibility the loss is small (10 to 13 questions of 300) but post-filter still returns fewer than 5 chunks for 77-97% of questions, so the model gets a thinner context almost every time.

### 7. Hidden chunks that look like the answer (clustered, 50%, lost by A)

- Question: "What are cirri?" Answer: "fused bundles of cilia". Article: Annelid.
- The unfiltered top-3 are Ctenophora chunks, one of which says "fused bundles of several thousand large cilia". That article is not visible to this user. Post-filter returns nothing; pre-filter returns the annelid chunk at visible rank 4.
- This also shows why the test uses exact-match answers: the Ctenophora chunk contains a similar phrase but not the gold answer string, so it does not count as a hit.

## What these cases say

1. Post-filter top-k mostly fails for the "beyond N" reason: the nearest chunks belong to other users. When permissions are scattered, the nearest chunks are often from the same article as the answer (case 1), and post-filtering removes them all.
2. Over-fetching fixes most of that, but it adds a second failure: deep HNSW lists are less exact (cases 4 and 5). At 10% visibility every B100 and B500 loss was an ANN miss.
3. Searching only the permitted chunks also helps weak queries (case 3): fewer distractors, so the right chunk rises to the top. That is why the exact pre-filter score goes up as visibility goes down.
