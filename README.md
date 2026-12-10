# RepoLens

**Codebase intelligence for developer onboarding, powered by retrieval-augmented generation.**

RepoLens is an evolving system designed to help developers understand unfamiliar software repositories through context-aware, source-grounded conversations. Its goal is to turn a codebase into an explorable knowledge source, connecting implementation details with the broader architecture and helping developers find where to begin, how components interact, and where to make changes.

**Development status:** Iteration 1 complete — foundational RAG engine implemented. Repository-aware capabilities are planned, not yet available.

## Product vision

Joining a project often means navigating unfamiliar directory structures, reading scattered documentation, tracing calls across files and reconstructing architectural decisions from source code. RepoLens aims to reduce that initial discovery effort by combining repository-aware indexing with retrieval and conversational explanations.

The intended product will allow a developer to provide a repository, build a searchable representation of its source code and documentation, and ask questions about the project at both architectural and implementation levels. Answers should identify supporting files, symbols and line ranges so developers can inspect the evidence themselves rather than relying on generated explanations alone.

### Intended use cases

| Use case | Example question |
|---|---|
| Project onboarding | Where should I start reading this repository? |
| Architecture exploration | What are the main components and how do they interact? |
| Execution-flow tracing | What happens from an incoming API request to a database write? |
| Symbol discovery | Where is authentication implemented and which modules use it? |
| Dependency understanding | What other components depend on this service? |
| Implementation navigation | Which files should I inspect before modifying this feature? |

These are target workflows, not examples of functionality available in Iteration 1. RepoLens is intended to assist code exploration, not replace source inspection, tests or developer judgment.

### Target product workflow

```mermaid
flowchart TD
    A[Repository source and documentation] --> B[Repository ingestion and file filtering]
    B --> C[Code-aware parsing and chunking]
    C --> D[Symbol, path and line metadata]
    D --> E[(Searchable repository index)]
    D --> F[Code relationships and dependencies]
    Q[Developer question] --> R[Context-aware retrieval]
    E --> R
    F --> R
    R --> S[Reranking and context assembly]
    S --> G[Grounded explanation]
    G --> H[Source references and onboarding guidance]
```

*Conceptual target architecture; repository parsing, relationship extraction and source-linked answers are future capabilities. The initial repository-aware MVP will focus on Python repositories.*

## Current implementation — Iteration 1

The current iteration establishes the reusable RAG foundation behind RepoLens. It can load PDF, TXT and Markdown files, validate and chunk their content, store vectors and document units in PostgreSQL, and answer questions through a local CLI.

The active demonstration file is `app/data/lifecycle_test.pdf`, selected by `FILE_PATH` in `app/core/config.py`. The application is still a local CLI rather than a repository onboarding tool or web application.

### Implemented features

- PDF, TXT and Markdown loading through a reader registry.
- File validation for existence, regular-file type, readability, size, extension and content.
- Structure-aware chunking for PDF and Markdown documents.
- Metadata construction, normalization and relationship validation.
- Sentence-based chunking and local Ollama embeddings.
- PostgreSQL/PGVector storage for embeddings.
- PostgreSQL document-store persistence.
- SQLAlchemy persistence for conversation turns.
- SHA-256 document hashing and unchanged-document detection.
- Document lifecycle classification for inserted, modified, unchanged and removed units.
- LlamaIndex ingestion caching and upsert processing.
- Dense semantic retrieval and BM25 sparse retrieval.
- Reciprocal Rank Fusion for hybrid retrieval.
- Cross-encoder reranking.
- Conversational query rewriting and session memory.
- Context-grounded response generation with custom QA and refinement prompts.
- Offline response collection and LLM-based evaluation.
- Explicit dependency construction and focused error handling.
- Maintainable pytest coverage under `test_suites/`.
- Manual terminal investigation scripts under `scripts/`.

## Current architecture

```mermaid
flowchart TD
    C[Configuration] --> D[Dependency factory]
    D --> I[Ingestion pipeline]
    D --> R[Retrieval pipeline]
    P[PDF / TXT / Markdown] --> V[File and reader validation]
    V --> I
    I --> PG[(PostgreSQL PGVector)]
    I --> DS[(PostgreSQL document store)]
    I --> REG[(Document hash registry)]
    I --> CACHE[(Ingestion cache)]
    PG --> R
    U[User query] --> R
    R --> A[Generated answer]
    R <--> M[Session memory]
    M <--> DB[(Conversation SQL table)]
    E[Evaluation dataset] --> R
    R --> J[Evaluation results]
```

### Ingestion pipeline

```mermaid
flowchart TD
    A[Validate source file] --> B[Calculate SHA-256 hash]
    B --> C{Unchanged hash and existing nodes?}
    C -->|Yes| D[Reuse vector index]
    C -->|No| E[Load document units]
    E --> F[Clean text and assign metadata]
    F --> G[Structure-aware or sentence chunking]
    G --> H[Validate chunk metadata]
    H --> I[Generate embeddings]
    I --> J[Upsert PGVector nodes]
    J --> K[Upsert PostgreSQL document store]
    K --> L[Persist ingestion cache]
    L --> M[Save document hash]
    M --> N[Return vector index]
```

PDF documents are loaded page by page. TXT and Markdown documents are loaded as one text document. PDF pages receive stable identifiers based on the source filename and page number.

Common metadata includes:

- `logical_doc_id`
- `source`
- `document_type`
- `topic`

PDF units also include `page_number`. PDF and Markdown chunks may include normalized `section` and `header_path` metadata.

The document lifecycle identifies existing parent units and compares them with incoming document units. It distinguishes inserted, modified, unchanged and removed units. Stale removed units are deleted after ingestion, and the document registry stores the latest source hash.

### Retrieval and generation pipeline

```mermaid
flowchart TD
    Q[User query] --> W[Query rewriting]
    M[Conversation memory] --> W
    W --> D[Dense retrieval]
    W --> B[BM25 retrieval]
    D --> F[Reciprocal Rank Fusion]
    B --> F
    F --> R[Cross-encoder reranking]
    R --> C{Context available?}
    C -->|Yes| G[Response synthesizer]
    C -->|No| N[Insufficient-context response]
    Q --> G
    M --> G
    G --> A[Answer]
    N --> A
    A --> M
    A --> DB[(Conversation SQL table)]
```

The rewritten query is used for retrieval, while the original query, conversational history and reranked context are supplied to the response synthesizer. The application uses compact response mode with custom QA and refinement templates.

## Technology stack

| Component | Technology |
|---|---|
| Language | Python |
| RAG framework | LlamaIndex |
| PDF loading | PyMuPDF / PyMuPDF4LLM |
| TXT and Markdown loading | Built-in UTF-8 reader |
| Chunking | `DocumentChunker`, `MarkdownNodeParser`, `SentenceSplitter` |
| Embeddings | Ollama — `nomic-embed-text` |
| Generation and rewriting | Ollama — `qwen2.5:3b` |
| Vector database | PostgreSQL with PGVector |
| Document storage | PostgreSQL document store |
| Conversation persistence | SQLAlchemy and PostgreSQL |
| Sparse retrieval | BM25Retriever |
| Hybrid retrieval | QueryFusionRetriever (RRF) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Response generation | LlamaIndex ResponseSynthesizer |
| Conversation memory | LlamaIndex Memory |
| Evaluation | LlamaIndex evaluators |
| Automated tests | pytest |

## Current configuration

| Parameter | Value |
|---|---|
| Chunk size | 250 tokens |
| Chunk overlap | 50 tokens |
| Dense retrieval top-k | 5 |
| BM25 retrieval top-k | 5 |
| Fusion top-k | 5 |
| Fusion query count | 1 |
| Reranker top-n | 2 |
| Memory token limit | 1000 |
| LLM context window | 4096 |
| LLM request timeout | 120 seconds |
| Maximum source-file size | 50 MB |
| PostgreSQL host | `localhost` |
| PostgreSQL port | `5432` |
| PostgreSQL database | `repolens_db` |
| PostgreSQL schema | `public` |
| Vector table | `embeddings` |
| Document-store table | `docstore` |
| Embedding dimension | 768 |

These are baseline settings, not empirically optimized parameters. Fusion combines retrieval results without generating additional query variants.

## Project structure

```text
RepoLens/
├── app/
│   ├── main.py
│   ├── core/
│   │   ├── config.py
│   │   ├── db_config.py
│   │   ├── dependency.py
│   │   └── logging_config.py
│   ├── database/
│   │   ├── models/
|   │   │   ├── models.py
│   │   └── ops/
|   │   │   ├── conversations.py
|   │   │   ├── document_registry.py
│   ├── file_handling/
|   │   │   ├── document_lifecycle.py
|   │   │   ├── file_validation.py
|   │   │   ├── metadata.py
|   │   │   ├── parsing_errors.py
|   │   │   ├── readers_registry.py
│   ├── ingestion/
|   │   │   ├── chunking.py
|   │   │   ├── doc_loader.py
|   │   │   ├── ingestion_pipeline.py
│   ├── retriever/
|   │   │   ├── context_selector.py
|   │   │   ├── prompt_template.py
|   │   │   ├── retrieval_pipeline.py
│   |   └── schemas/
|   │   │   ├── chat.py
|   │   │   ├── document.py
│   └── storage/
├── data/
│   ├── 01_baseline/
│   ├── 02_modified/
│   ├── 03_removed/
│   └── 04_emptied/
├── evaluation/
├── evaluation_docs/
├── scripts/
├── test_suites/
├── misc/
├── pytest.ini
├── requirements.txt
└── README.md
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `app/main.py` | Application entry point |
| `app/core/config.py` | Database, source-path, cache and model configuration |
| `app/core/db_config.py` | SQLAlchemy PostgreSQL engine and session factory |
| `app/core/dependency.py` | Resource construction for PostgreSQL, Ollama, retrievers and indexes |
| `app/file_handling/` | File validation, reader selection, parsing errors, metadata and lifecycle operations |
| `app/ingestion/` | Document loading, structure-aware chunking and ingestion orchestration |
| `app/retriever/` | Query rewriting, hybrid retrieval, reranking, synthesis and memory |
| `app/database/` | Conversation persistence and document-hash registry |
| `evaluation/` | Chunking/ingestion diagnostics and response evaluation |
| `evaluation_docs/` | Evaluation dataset and generated response/result JSON files |
| `data/` | Source documents and document lifecycle test samples |
| `test_suites/` | Maintainable pytest unit and integration tests |
| `scripts/` | Manual terminal probes and development diagnostics |
| `misc/` | Historical quick tests, experiments and fixture assets |

The dependency factory avoids application resource initialization at import time. Pipelines explicitly construct the storage, models and indexes that they require.

## Getting started

### Prerequisites

- Python 3.10 or newer.
- PostgreSQL available at `localhost:5432`.
- Ollama installed and running locally: https://ollama.com/download
- Internet access for the initial model and reranker downloads.
- A `.env` file containing `DB_PASSWORD` for PostgreSQL.

### 1. Create a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download Ollama models

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
```

Ensure the Ollama service is running. The reranker is loaded through Sentence Transformers and may require an initial Hugging Face model download.

### 4. Configure PostgreSQL

Set `DB_PASSWORD` in `.env`. The default database configuration is:

```text
host=localhost
port=5432
database=repolens_db
user=postgres
schema=public
vector table=embeddings
document store table=docstore
```

PostgreSQL vector and document tables must be available to LlamaIndex at runtime. The conversation table uses the SQLAlchemy model in `app/database/models/conversation_model.py`.

### 5. Configure the source document

Place or update the demonstration file and set `FILE_PATH` in `app/core/config.py`.

```python
FILE_PATH = Path("app/data/lifecycle_test.pdf")
```

### 6. Run ingestion

```bash
python app/ingestion/ingestion_pipeline.py
```

Enter a document topic when prompted. The pipeline validates the source, calculates its hash, loads it, chunks it, generates embeddings and updates PostgreSQL storage.

Subsequent runs reuse the existing index when the source hash is unchanged and existing nodes remain in the vector store.

### 7. Start the chatbot

```bash
python app/retriever/retrieval_pipeline.py
```

Example queries:

```text
You: Tell me about Day 1.
You: How many sets of the first exercise should I do?
You: What exercises are included on Day 7?
You: exit
```

User and assistant turns are stored in PostgreSQL. The retrieval pipeline loads recent conversation history into LlamaIndex memory at startup.

## Evaluation

The evaluation workflow is currently split across two scripts:

1. Load query/reference pairs from `app/evaluation_docs/evaluation_dataset.json`.
2. Reset conversational memory before each sample.
3. Execute the retrieval pipeline and capture the query, rewritten query, contexts, answer and latency.
4. Save response collection output from `fetch_generation.py`.
5. Run `evaluate_generation.py` to calculate LLM-based metrics.

Example dataset format:

```json
[
  {
    "query": "What exercises are included on Day 1?",
    "reference": "A reference answer based on the source document."
  }
]
```

Run the scripts from the repository root:

```bash
python app/evaluation/fetch_generation.py
python app/evaluation/evaluate_generation.py
```

The response collection script currently writes `app/evaluation_docs/response_results.json`, while the generation evaluator reads `app/evaluation_docs/evaluation_results.json`. The evaluation file names should be aligned before treating evaluation output as a maintained automated workflow.

| Metric | Purpose |
|---|---|
| Faithfulness | Assess whether the answer is supported by retrieved context |
| Relevancy | Assess the relevance of the answer and context to the query |
| Answer relevancy | Assess how directly the answer addresses the query |
| Correctness | Compare the answer against a reference answer |
| Latency | Measure end-to-end query execution time |

Evaluation output is intended for investigation and baseline comparison, not as a validated production accuracy measure.

## Verification

Run deterministic pytest coverage:

```bash
python -m pytest test_suites -m "not integration" -q
```

Run the full suite when PostgreSQL and Ollama are available:

```bash
python -m pytest test_suites -q
```

The suite covers:

- Reader selection and reader instance behavior.
- File validation and invalid-file cases.
- Metadata normalization and metadata/relationship validation.
- Document chunking.
- Context selection and memory limits.
- Document lifecycle behavior.
- PostgreSQL vector/document storage.
- PostgreSQL retrieval.
- Document-hash registry operations.
- Conversation storage.

The `scripts/` directory contains manual terminal probes for parser behavior, ranking output, chunking samples, memory trimming, PostgreSQL configuration and framework behavior. These scripts are intentionally not pytest suites.

## Engineering decisions

- **Hybrid retrieval:** combines semantic similarity with exact keyword matching.
- **Reranking:** applies a cross-encoder to improve candidate ordering before generation.
- **Explicit orchestration:** retains control over rewriting, retrieval, reranking and synthesis.
- **PostgreSQL persistence:** stores vectors, document units, hashes and conversation turns.
- **Persistent ingestion state:** reuses unchanged documents and cached transformations.
- **Structure-aware chunking:** retains PDF page and Markdown section metadata where possible.
- **Document lifecycle tracking:** separates inserted, modified, unchanged and removed parent units.
- **Separate exception boundaries:** startup failures terminate cleanly; query failures do not necessarily terminate the chat loop.
- **Local models:** avoid hosted LLM APIs for development and evaluation.

## Known limitations

- The current implementation targets document RAG, not repository ingestion or code parsing.
- Only PDF, TXT and Markdown readers are implemented.
- Scanned PDFs, OCR, complex tables and layout-aware PDF parsing are not fully supported.
- PostgreSQL vector and document-store operations are not currently one transaction.
- File hashing does not detect changes to chunking or embedding configuration.
- BM25 retrieval is reconstructed from PostgreSQL nodes at startup.
- Top-k retrieval may miss information needed for document-wide summaries or multi-section questions.
- Query rewriting can drift from the original intent.
- Prompt grounding and domain restrictions do not guarantee factual correctness.
- Conversation memory is restored from PostgreSQL at startup but remains a bounded in-memory window.
- Evaluation response file names are currently inconsistent.
- Local model latency and evaluator reliability require further investigation.
- No production API, authentication, deployment or load testing is included.

## Development roadmap

| Iteration | Focus | Status |
|---|---|---|
| 1 | RAG fundamentals, framework integration, baseline evaluation and failure handling | Complete |
| 2 | Ingestion reliability, parsing, metadata, document lifecycle and PostgreSQL storage | In progress |
| 3 | Retrieval and generation quality, grounding, citations and reliable evaluation | Planned |
| 4 | Repository-aware RAG, code navigation and developer onboarding | Planned — target portfolio MVP |
| 5 | Performance and scalability | Planned |
| 6 | Application integration and deployment | Planned |
| 7 | Production hardening | Optional |

### Repository-aware MVP (Iteration 4)

The planned MVP will focus on ingesting Python repositories, excluding irrelevant files, parsing source code into meaningful function and class units, and retaining file paths, symbol names and line ranges. Hybrid retrieval will combine semantic search with exact identifier matching. Cross-file context and import relationships will support explanations of architecture and execution flows.

The intended onboarding experience includes a project overview, suggested reading order, explanations of important components, and conversational exploration with verifiable source references. Repository-specific evaluation questions will be used to assess whether answers retrieve and explain the appropriate code.

### Longer-term direction

After the repository-aware MVP, development will focus on incremental indexing, retrieval efficiency, latency, scalability and an application interface suitable for everyday developer use. Broader language support and production-grade access controls may be considered as the system matures. These are directions for future work, not commitments to a particular implementation or release.

---

RepoLens was originally developed under the name TestRAG. Its first iteration established the retrieval and generation foundation; subsequent iterations will build the repository intelligence and onboarding experience on top of that foundation.
