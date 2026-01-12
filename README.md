# ⚖️ Lex-Retriever: High-Precision Legal RAG

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangChain](https://img.shields.io/badge/Orchestration-LangChain-green)
![ChromaDB](https://img.shields.io/badge/VectorDB-Chroma-orange)
![Ragas](https://img.shields.io/badge/Evaluation-Ragas-red)

**A production-grade Retrieval-Augmented Generation (RAG) pipeline designed for parsing and analyzing complex commercial contracts.**

Standard RAG implementations fail on legal documents because they arbitrarily split text (breaking clause context) and rely solely on semantic similarity (missing specific terms like "force majeure"). **Lex-Retriever** solves this by implementing **structure-aware semantic chunking**, **Hybrid Search (BM25 + Dense)**, and **automated evaluation pipelines**.

---

## 🏗️ Architecture

[Image of RAG architecture diagram showing ingestion, retrieval and generation steps]

1.  **Ingestion:** Custom Regex-based parser extracts "Articles" and "Sections" from the CUAD dataset to preserve legal context.
2.  **Storage:** Hybrid index using **ChromaDB** (Dense Vectors) and **BM25** (Sparse Keywords).
3.  **Retrieval:** Ensemble Retriever uses **Reciprocal Rank Fusion (RRF)** to combine semantic understanding with exact keyword matching.
4.  **Generation:** GPT-4o-mini with a strict "Citation Prompt" to prevent hallucinations.
5.  **Evaluation:** Continuous testing pipeline using **Ragas** to measure Faithfulness and Context Recall.

---

## 🚀 Key Engineering Features

| Feature | The Problem | My Solution |
| :--- | :--- | :--- |
| **Semantic Chunking** | Standard splitters cut clauses in half (e.g., splitting "Section 2.1" from its text). | Built a `LegalChunker` that respects regex patterns (`Article`, `Section`) to keep legal concepts atomic. |
| **Hybrid Search** | Vector search misses specific entities (e.g., "Clause 8.4"); Keyword search misses context. | Implemented an **EnsembleRetriever** (BM25 + OpenAI Embeddings) to capture both nuance and specifics. |
| **Citation Mode** | Legal hallucinations are fatal errors. | Engineered a system prompt that forces the model to cite metadata sources (`[Source: Contract_A.txt]`) for every claim. |
| **Automated Eval** | "Looking at it" isn't a valid test strategy. | Integrated **Ragas** to generate quantitative metrics (Precision/Recall) on a "Golden Test Set" of 50+ Q&A pairs. |

---

## 🛠️ Tech Stack

* **Language:** Python 3.12 (managed via `uv`)
* **Orchestration:** LangChain
* **Database:** ChromaDB (Local), BM25 (Memory)
* **LLM:** OpenAI GPT-4o-mini / text-embedding-3-small
* **Data:** CUAD (Contract Understanding Atticus Dataset)
* **Evaluation:** Ragas, Dataset

---

## ⚡ Quick Start

This project uses `uv` for blazing fast dependency management.

### 1. Clone & Install
```bash
git clone [https://github.com/yourusername/lex-retriever.git](https://github.com/yourusername/lex-retriever.git)
cd lex-retriever
uv sync