# Basic Multimodal RAG (Gemini + Financial Data)

A small, from-scratch Retrieval-Augmented Generation app for learning how RAG actually works,
before reaching for real vector databases, hybrid search, or frameworks like LangChain.

**What this is:** a single-machine app with an in-memory/JSON vector store, hand-written
cosine-similarity search, and Gemini for embeddings + generation, over a handful of synthetic
financial documents (text) and one chart image.

**What this isn't:** production-ready, scalable, or using any real vector database. That's
intentional — see "What to learn next" below.

## Setup

1. Get a free Gemini API key at https://aistudio.google.com/apikey.
2. Create a virtual environment and install dependencies:
   ```
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```
3. Copy the env template and add your key:
   ```
   cp .env.example .env
   # edit .env and set GEMINI_API_KEY
   ```

## Run it

Generate the sample chart image (only needed once, already committed but you can regenerate it):
```
.venv/bin/python scripts/make_sample_image.py
```

Build the vector store from `data/docs/` and `data/images/`:
```
.venv/bin/python -m rag.ingest
```

Ask questions:
```
.venv/bin/python -m rag.query
```

Try a text-answerable question ("What was net income in FY2025?") and a chart-answerable one
("What was Q3 revenue according to the chart?") to see both retrieval paths work.

## How it works

1. **Chunking** ([rag/chunking.py](rag/chunking.py)) — splits each `.txt` file on paragraph
   boundaries, falling back to fixed-size overlapping windows for long paragraphs.
2. **Image captioning** ([rag/gemini_client.py](rag/gemini_client.py)) — at ingest time, each
   chart image is captioned by Gemini (numbers, labels, trends) so it can be embedded and
   retrieved like any text chunk.
3. **Embedding** ([rag/gemini_client.py](rag/gemini_client.py)) — text chunks and image
   captions are embedded via `gemini-embedding-001`, using `RETRIEVAL_DOCUMENT` at ingest time
   and `RETRIEVAL_QUERY` at query time (Gemini embeds these asymmetrically).
4. **Storage** ([rag/store.py](rag/store.py)) — embeddings are kept in a plain JSON file
   (`data/vector_store.json`) so you can open it and see exactly what's in it.
5. **Retrieval** ([rag/store.py](rag/store.py)) — a hand-written brute-force cosine similarity
   search over all stored vectors using numpy. No index, no database — this is the entire
   "retrieval" step in RAG at small scale.
6. **Generation** ([rag/gemini_client.py](rag/gemini_client.py), [rag/query.py](rag/query.py)) —
   the retrieved text chunks are stuffed into a prompt, and if an image was retrieved, its raw
   bytes are passed alongside the text so Gemini reasons over the actual chart, not just its
   caption.

## What to learn next

- **Real vector databases** — FAISS, Chroma, pgvector, or a hosted service like Pinecone,
  once brute-force search stops scaling.
- **Hybrid search** — combining this embedding-based (semantic) search with keyword search
  (BM25) for queries where exact terms matter.
- **Reranking** — a second, more expensive model that re-scores the top candidates from a
  cheap first-pass retrieval.
- **Smarter chunking** — token-aware or semantic/recursive splitters instead of char-based
  paragraph splitting.
- **Retrieval evaluation** — measuring retrieval precision/recall and answer quality
  (e.g. RAGAS-style automated grading) instead of eyeballing results.
- **True multimodal embeddings** — this app captions images then embeds the caption text;
  `gemini-embedding-2` (newer, natively multimodal) can embed images directly into the same
  vector space as text, skipping the captioning step.
