# smarter-search-langchain

A RAG (Retrieval-Augmented Generation) project built with LangChain and Anthropic Claude that demonstrates three retrieval strategies: vector similarity search, multi-query expansion, and self-querying with metadata filters.

---

## About

Modern applications increasingly rely on the ability to search and reason over large bodies of text. A simple keyword search is no longer enough — users expect systems that understand meaning, context, and intent.

This project explores how LangChain and large language models can be combined with vector databases to build smarter search pipelines. Rather than returning exact keyword matches, the retrievers in this project embed documents and queries into a shared semantic space, enabling search by meaning rather than by word.

The project is structured as a hands-on learning resource, with three progressively more advanced retrieval strategies:

- **Vector similarity search** — the foundation of semantic search. Documents are split into chunks, embedded using a HuggingFace sentence-transformer model, and stored in a ChromaDB vector store. At query time, the most semantically similar chunks are returned.

- **Multi-query retrieval** — addresses the limitation that a single query phrasing may miss relevant documents. An LLM automatically generates several alternative formulations of the original question, runs each against the vector store, and merges the results to improve recall.

- **Self-querying retrieval** — goes a step further by allowing the LLM to extract structured metadata filters directly from natural language. For example, a query like *"highly rated science fiction films after 2000"* is automatically parsed into both a semantic search and a metadata filter (e.g. `rating > 8`, `genre = science fiction`, `year > 2000`).

All retrieval strategies share the same embedding model and vector store backend, making it easy to compare their behaviour on the same data.

---

## Project Structure

```
smarter-search-langchain/
├── resources/
│   └── data/                        # Auto-downloaded at runtime (gitignored)
│       ├── company_policies.txt
│       ├── langchain_paper.pdf
│       └── movies.json              # Mocked movie data for self-query demo
│
├── src/
│   ├── llm/
│   │   └── llm_loader.py            # Loads ChatAnthropic from .env config
│   │
│   ├── retriever/
│   │   ├── vector_store_backend_retriever.py   # Similarity, MMR and threshold search over a text document
│   │   ├── multi_query_retriever.py            # LLM-generated query variants over a PDF
│   │   └── self_query_retriever.py             # Metadata-filtered search over structured movie data
│   │
│   ├── utils/
│   │   └── helpers.py               # Shared utilities: document loading, splitting, embeddings
│   │
│   └── demos/
│       ├── vector_store_backend_retriever_demo.py
│       ├── multi_query_retriever_demo.py
│       └── self_query_retriever_demo.py
│
├── .env                             # Local secrets (gitignored)
├── .env.example                     # Template for required environment variables
└── requirements.txt
```

---

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd smarter-search-langchain
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
```

Activate it:

- **macOS / Linux**
  ```bash
  source .venv/bin/activate
  ```
- **Windows**
  ```bash
  .venv\Scripts\activate
  ```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your values:

```
ANTHROPIC_API_KEY=your-api-key-here
ANTHROPIC_MODEL=claude-haiku-4-5-20251001
```

---

## Running the Demos

Run any demo as a module from the project root:

```bash
# Vector similarity, MMR and threshold search over a company policy document
python -m src.demos.vector_store_backend_retriever_demo

# Multi-query retrieval over the LangChain paper PDF
python -m src.demos.multi_query_retriever_demo

# Self-querying with metadata filters over a movie dataset
python -m src.demos.self_query_retriever_demo
```

> Documents are downloaded automatically on first run and cached in `resources/data/`.

---

## Retrieval Strategies

| Strategy | File | Description |
|---|---|---|
| **Vector Similarity** | `vector_store_backend_retriever.py` | Finds the closest matching chunk using cosine similarity |
| **MMR** | `vector_store_backend_retriever.py` | Maximal Marginal Relevance — balances relevance and diversity |
| **Threshold** | `vector_store_backend_retriever.py` | Returns only chunks above a minimum similarity score |
| **Multi-Query** | `multi_query_retriever.py` | LLM generates multiple query variants to improve recall |
| **Self-Query** | `self_query_retriever.py` | LLM extracts metadata filters from natural language queries |

---

## License

MIT License

Copyright (c) 2026 Alexandru Danila

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
