# Basic RAG Pipeline with LangChain & Qdrant

This repository contains a lightweight, educational **Retrieval-Augmented Generation (RAG)** pipeline built using modern LangChain (LCEL) and Qdrant as the vector database. It is designed to run locally, query a set of document policies, and generate contextual answers using Groq's Chat API.

---

## Architecture Flow

The project is split into two independent flows: **Ingestion** (offline) and **Retrieval/Querying** (online/real-time).


```text
[1] Ingestion Phase (Run Once)
    Option A: Raw Text Ingestion
        Raw Text (animals_milkyway_policies.txt) 
           └─> loading.py 
                 └─> chunking.py 
                       └─> indexing.py ──> Qdrant DB (./Qdrant_storage)

    Option B: Rich PDF Ingestion (Docling + Hybrid Chunker)
        PDF File (AtliqAI_HR_Policies.pdf)
           └─> pdf-load-chunk-index.py
                 ├─> DoclingLoader (using docling-langchain)
                 ├─> HybridChunker (layout & text-based chunking)
                 └─> Qdrant DB (./Qdrant_storage)

[2] Retrieval & Chat Phase (CLI Loop)
    User Question 
       └─> main.py 
             └─> retrieval.py 
                   └─> Qdrant DB (searches & fetches top-8 chunks)
                         └─> (returns chunks back to main.py)
                               └─> main.py (formats chunks + question into prompt)
                                     └─> LLM (Groq) 
                                           └─> AI Answer (prints to terminal)
```


---

## File Structure

*   [animals_milkyway_policies.txt](file:///Users/vijaykumar/git/basic-rag-langchain/animals_milkyway_policies.txt): The raw text data containing information about Cats, Dogs, Tigers, and the Milky Way.
*   [AtliqAI_HR_Policies.pdf](file:///Users/vijaykumar/git/basic-rag-langchain/AtliqAI_HR_Policies.pdf): The PDF file containing AtliqAI HR policies.
*   [pdf-load-chunk-index.py](file:///Users/vijaykumar/git/basic-rag-langchain/pdf-load-chunk-index.py): Loads the PDF document using `DoclingLoader`, chunks it using the layout-aware `HybridChunker` from `docling-langchain`, and indexes the chunks in the local Qdrant database.
*   [loading.py](file:///Users/vijaykumar/git/basic-rag-langchain/loading.py): Loads the raw text files. Uses modern standard Python I/O to avoid using deprecated compatibility layers like `langchain-community`.
*   [chunking.py](file:///Users/vijaykumar/git/basic-rag-langchain/chunking.py): Splits documents using `RecursiveCharacterTextSplitter` based on custom tokenization (word count) to keep chunk sizes consistent.
*   [indexing.py](file:///Users/vijaykumar/git/basic-rag-langchain/indexing.py): Generates embeddings using `sentence-transformers/all-MiniLM-L6-v2` via HuggingFace and indexes them in a local Qdrant database folder (`./Qdrant_storage`).
*   [retrieval.py](file:///Users/vijaykumar/git/basic-rag-langchain/retrieval.py): Re-opens the vector database on disk and exposes it as a standard LangChain retriever interface with `top_k` configured to `k=8`.
*   [main.py](file:///Users/vijaykumar/git/basic-rag-langchain/main.py): Builds the LCEL chain linking the retriever, prompt template, and Groq Chat LLM together, then starts an interactive chat terminal.
*   [pyproject.toml](file:///Users/vijaykumar/git/basic-rag-langchain/pyproject.toml): The project configuration file containing project metadata, package dependencies, and custom `uv` scripts.

---

## Key Concepts Learned

### 1. Vector Store vs. Retriever
*   **Vector Store (`QdrantVectorStore`):** The raw database holding the records and their mathematical vectors. Used for database operations (e.g. indexing, inserting, deleting, or direct similarity searches).
*   **Retriever (`VectorStoreRetriever`):** A wrapper around the Vector Store that follows LangChain's Runnable interface (`.invoke(query)`). It simplifies fetching document chunks using similarity algorithms. We construct it by running `vector_store.as_retriever()`.

### 2. Retrieval Parameters (`k`)
*   `k` represents the **`top_k`** closest document chunks to retrieve.
*   We set `search_kwargs={"k": 8}` to return the 8 most relevant text chunks to the LLM context.
*   This is different from `top_p` (Nucleus Sampling), which is a probabilistic decoding setting used during the LLM's text generation phase.

### 3. Asynchronous vs. On-the-fly Ingestion
*   **Production Standard:** Indexing is separate from querying. It runs asynchronously in the background (via cron jobs or file upload events) so that user queries do not suffer from the slow overhead of loading, chunking, and embedding.
*   **On-the-fly:** Only used for temporary context, such as a user uploading a single PDF during a session.

---

## Setup and Installation

### 1. Configuration
Create a `.env` file in the root directory and add your Groq API key and preferred model:
```env
GROQ_API_KEY=gsk_your_key_here
GROQ_MODEL=llama-3.1-8b-instant
```

### 2. Sync Dependencies
Ensure you have `uv` installed, then run the sync command to automatically build your virtual environment and install dependencies:
```bash
uv sync
```

---

## How to Execute

### 1. Build the Vector Index (Run Once)

**To load and index the raw text file (Option A):**
```bash
uv run python indexing.py
```

**To load and index the PDF using Docling and Hybrid Chunking (Option B):**
```bash
uv run python pdf-load-chunk-index.py
```

### 2. Run the RAG Chatbot
Start the interactive terminal session using the custom registered script shortcut:
```bash
uv run askme
```
To exit the chat loop, type `q`, `quit`, or `exit`.
