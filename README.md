# RAG Evals

A small Retrieval-Augmented Generation (RAG) pipeline over course transcripts, with an automated evaluation suite that scores the retriever, the generator and the full pipeline.

## Pipeline
- **Load**: WebVTT transcripts are cleaned of timestamps and tagged with their session number.
- **Index**: 1000-character chunks with 150 overlap, embedded with OpenAI `text-embedding-3-small`, persisted in ChromaDB.
- **Retrieve**: plain similarity search, or an optional cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) that re-scores 20 candidates and keeps the best 5.
- **Generate**: `gpt-4o-mini` answers only from the retrieved context, or replies "I don't know based on the course material."

## Evals (`evals/`)
| Test | What it measures |
|------|------------------|
| `test_retriever_hit_rate.py` | Session hit rate, key-phrase hit rate, and rank of the first correct passage (15 goldens) |
| `test_generator.py` | Faithfulness and answer relevancy on given context, plus "I don't know" on unanswerable questions (20 goldens: 15 answerable, 5 unanswerable) |
| `test_pipeline.py` | The RAG triad end to end: context relevancy, faithfulness, answer relevancy |

Metrics come from [DeepEval](https://github.com/confident-ai/deepeval) with a `gpt-4o-mini` judge. Each pytest test fails if its pass rate drops below a threshold.

## Results (retriever, 15 goldens)
| Setting | Session hit | Key-phrase hit | Avg rank of first correct passage |
|---------|-------------|----------------|-----------------------------------|
| Plain similarity search, top 10 | 15/15 (100%) | 11/15 (73%) | 2.1 |
| Cross-encoder rerank, 20 candidates -> best 5 | 14/15 (93%) | 12/15 (80%) | 1.8 |

Reranking surfaces the exact passage more often and earlier while passing half as many chunks to the LLM.

## Results (generator and full pipeline)
Generator, 20 goldens with the correct context supplied: 14/15 answerable passed (threshold 0.7), average faithfulness 0.95, average answer relevancy 0.96, and 5/5 unanswerable questions returned "I don't know".

Full pipeline, 15 answerable + 5 unanswerable (judge: gpt-4o-mini):

| Retriever | Passed | Context relevancy | Faithfulness | Answer relevancy | Unanswerable correct |
|-----------|--------|-------------------|--------------|------------------|----------------------|
| Plain, top 10 | 6/15 | 0.41 | 0.98 | 0.88 | 5/5 |
| Rerank, 20 -> best 5 | 6/15 | 0.47 | 0.92 | 0.94 | 5/5 |

Reranking improves context and answer relevancy at a small cost in faithfulness. The pass count is low because the context-relevancy gate (0.50) is strict.

## Run
```bash
uv sync
echo "OPENAI_API_KEY=..." > .env
# put your .vtt transcripts in data/ (not included in this repo)
python evals/test_retriever_hit_rate.py
python evals/test_generator.py
python evals/test_pipeline.py rerank
```
