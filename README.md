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

*Conceptual target architecture; repository parsing, relationship extraction and source-linked answers are future capabilities.*

## Current implementation

The current project is a FastAPI document RAG service backed by PostgreSQL. It accepts PDF, TXT and Markdown uploads, stores each document and its chunks in user-isolated indexes, and generates context-grounded answers through Ollama.

The implementation currently provides:

- FastAPI application startup with SQLAlchemy table creation.
- User creation and deletion.
- PDF, TXT and Markdown document upload, listing, lookup and deletion.
- Per-user and per-document metadata isolation.
- File validation for size, extension, regular-file type, readability, magic bytes and UTF-8 content.
- PDF structure-aware parsing with page metadata.
- Markdown structure-aware chunking.
- Sentence-based fallback chunking.
- Metadata normalization and validation.
- SHA-256 document hashes and unchanged-document reuse.
- Inserted, modified, unchanged and removed parent-unit classification.
- LlamaIndex ingestion with PGVector and PostgreSQL document storage.
- Semantic retrieval scoped to the authenticated/user identifier.
- Cross-encoder reranking.
- Conversational query rewriting and bounded conversation memory.
- PostgreSQL conversation persistence.
- Grounded answer synthesis with compact response mode.
- pytest unit and integration coverage.
- Manual diagnostics and framework probes under `scripts/`.

Repository-aware source-code ingestion is not implemented yet.

## Current architecture

```mermaid
flowchart TD
    Client --> API[FastAPI API]
    API --> U[User service]
    API --> D[Document service]
    API --> C[Chat service]

    U --> SQL[(PostgreSQL SQL tables)]
    D --> IV[File validation and parsing]
    IV --> ING[Chunking and embedding]
    ING --> PG[(PGVector embeddings)]
    ING --> DS[(PostgreSQL document store)]
    ING --> SQL

    C --> MEM[Postgres conversation history]
    C --> RW[Ollama query rewriting]
    RW --> RET[User-filtered semantic retrieval]
    RET --> RR[Cross-encoder reranking]
    RR --> GEN[Ollama compact response synthesis]
    GEN --> MEM
    PG --> RET
```

### User, document and chat flow

`POST /users` creates a user and `DELETE /users/{user_id}` removes that user and its conversation/document records. The document and chat routers accept `user_id` as a query parameter.

| Endpoint | Purpose |
|---|---|
| `POST /users` | Create a user |
| `DELETE /users/{user_id}` | Delete a user and owned records |
| `GET /documents?user_id={uuid}` | List documents for a user |
| `GET /documents/{doc_id}?user_id={uuid}` | Get document details |
| `POST /documents?user_id={uuid}` | Upload and ingest a PDF, TXT or Markdown file |
| `DELETE /documents/{doc_id}?user_id={uuid}` | Delete a document and its indexed units |
| `POST /chat?user_id={uuid}` | Rewrite, retrieve, rerank and generate a response |

Uploaded files are streamed through a temporary file and deleted after processing.

### Ingestion pipeline

```mermaid
flowchart TD
    A[Upload file] --> B[Stream to temporary file]
    B --> C[Validate name, size, extension and content]
    C --> D[Calculate SHA-256 hash]
    D --> E{Existing document and nodes unchanged?}
    E -->|Yes| F[Reuse existing index]
    E -->|No| G[Load PDF or text]
    G --> H[Build common and page metadata]
    H --> I[Chunk PDF/Markdown structurally or split text]
    I --> J[Classify inserted, modified, unchanged and removed units]
    J --> K[Generate Ollama embeddings]
    K --> L[Upsert PGVector nodes and document-store units]
    L --> M[Remove stale parent units]
    M --> N[Persist document registry record]
```

PDF files are parsed page by page through PyMuPDF/PyMuPDF4LLM. TXT and Markdown files are read as UTF-8 text. Parent units receive IDs from the logical document UUID and page/unit number.

Metadata includes:

- `logical_doc_id`
- `user_id`
- `source`
- `document_type`
- `topic`
- `page_number` for PDF units
- normalized `section` and `header_path` values where available

The document registry identifies an existing document by user and filename. A matching SHA-256 hash plus existing vector nodes skips re-ingestion.

### Retrieval and generation pipeline

```mermaid
flowchart TD
    Q[User query] --> W[Load user conversation history]
    W --> R[Rewrite query with Ollama]
    R --> S[Semantic retrieval]
    S --> F[Filter by user_id]
    F --> K[Cross-encoder reranking]
    K --> C{Context available?}
    C -->|Yes| G[Compact response synthesis]
    C -->|No| N[Insufficient-context response]
    G --> A[Answer]
    N --> A
    A --> M[Save user and assistant turns]
```

The original query is used for final synthesis and persistence. The rewritten query is used for retrieval. Conversation history is restored from PostgreSQL on each request and bounded to a token-based memory window.

## Technology stack

| Component | Technology |
|---|---|
| API | FastAPI |
| Language | Python 3.10+ |
| RAG framework | LlamaIndex |
| PDF parsing | PyMuPDF and PyMuPDF4LLM |
| Text readers | UTF-8 TXT and Markdown reader |
| Chunking | `DocumentChunker`, `MarkdownNodeParser`, `SentenceSplitter` |
| Embeddings | Ollama `nomic-embed-text` |
| Generation | Ollama `qwen2.5:3b` |
| Query rewriting | Ollama `qwen2.5:3b` |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector storage | PostgreSQL with PGVector |
| Document storage | PostgreSQL document store |
| Conversation storage | SQLAlchemy 2.x with async PostgreSQL |
| Configuration | `python-dotenv` |
| Automated tests | pytest and pytest-asyncio |

## Configuration

PostgreSQL and model settings are centralized in `app/core/config.py`.

| Parameter | Default |
|---|---|
| PostgreSQL host | `localhost` |
| PostgreSQL port | `5432` |
| PostgreSQL database | `repolens_db` |
| PostgreSQL user | `postgres` |
| PostgreSQL schema | `public` |
| Vector table | `embeddings` |
| Document-store table | `docstore` |
| Embedding dimension | `768` |
| Embedding model | `nomic-embed-text` |
| Generation model | `qwen2.5:3b` |
| Rewriter model | `qwen2.5:3b` |
| Reranker model | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Chunk size | `250` tokens |
| Chunk overlap | `50` tokens |
| Semantic retrieval top-k | `5` |
| Reranker top-n | `2` |
| Conversation token limit | `1000` |
| LLM context window | `4096` |
| LLM request timeout | `120` seconds |
| Maximum upload size | `50 MB` |

Set `DB_PASSWORD` in a repository-root `.env` file.

```dotenv
DB_PASSWORD=your_postgresql_password
```

## Project structure

```text
RepoLens/
├── app/
│   ├── main.py                  # FastAPI application and lifespan
│   ├── core/
│   │   ├── config.py            # Database, model and file limits
│   │   ├── db_config.py         # Async SQLAlchemy engine and sessions
│   │   ├── dependency.py        # Shared resource construction
│   │   └── logging_config.py
│   ├── database/
│   │   ├── models/models.py     # User, document and conversation models
│   │   └── ops/
│   │       ├── conversation.py
│   │       └── document_registry.py
│   ├── file_handling/
│   │   ├── document_lifecycle.py
│   │   ├── file_validation.py
│   │   ├── metadata.py
│   │   ├── parsing_errors.py
│   │   └── readers_registry.py
│   ├── ingestion/
│   │   ├── chunking.py
│   │   ├── doc_loader.py
│   │   └── ingestion_pipeline.py
│   ├── retriever/
│   │   ├── context_selector.py
│   │   ├── prompt_templates.py
│   │   └── retrieval_pipeline.py
│   ├── routers/
│   │   ├── chat.py
│   │   ├── documents.py
│   │   └── users.py
│   └── schemas/
│       ├── chat.py
│       ├── document.py
│       └── user.py
├── data/
│   ├── 90DayGym.pdf
│   ├── OOPs_revision.pdf
│   ├── phase_2_2_test.pdf
│   ├── test.md
│   ├── test.txt
│   └── lifecycle versions/
├── evaluation/
│   ├── chunking_diagnostics.py
│   ├── evaluate_generation.py
│   ├── fetch_generation.py
│   ├── ingestion_diagnostics.py
│   └── retrieval_diagnostics.py
├── evaluation_docs/
│   ├── evaluated_results.json
│   ├── evaluation_dataset.json
│   └── response_results.json
├── logs/
├── misc/
├── scripts/
├── test_suites/
├── pytest.ini
├── requirements.txt
└── README.md
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `app/main.py` | Creates the FastAPI app, initializes resources and creates SQLAlchemy tables. |
| `app/core/` | Database configuration, application dependencies and logging. |
| `app/database/` | SQLAlchemy models and conversation/document registry operations. |
| `app/file_handling/` | Upload validation, reader selection, parsing errors, metadata and lifecycle handling. |
| `app/ingestion/` | Document loading, chunking, embedding and ingestion orchestration. |
| `app/retriever/` | Conversation-aware query rewriting, retrieval, reranking and synthesis. |
| `app/routers/` | HTTP endpoints for users, documents and chat. |
| `app/schemas/` | Pydantic request and response models. |
| `evaluation/` | Retrieval diagnostics and generation/evaluation helpers. |
| `evaluation_docs/` | Evaluation datasets and generated JSON results. |
| `test_suites/` | Deterministic unit tests and external-service integration tests. |
| `scripts/` | Manual probes for parsers, storage, retrieval and framework behavior. |
| `misc/` | Historical experiments and fixture files. |

## Getting started

### Prerequisites

- Python 3.10 or newer.
- PostgreSQL with async and PGVector support available.
- Ollama installed and running locally.
- Internet access for the initial reranker download.
- A PostgreSQL database named `repolens_db` (or an equivalent database configured in `app/core/config.py`).

### 1. Create a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
python -m pip install fastapi uvicorn asyncpg
```

`fastapi`, `uvicorn` and `asyncpg` are needed by the API and async database layer; the active requirements file currently focuses on RAG, database and testing packages.

### 3. Download Ollama models

```powershell
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
```

Keep Ollama running while using the API. The reranker model is downloaded by Sentence Transformers on first use.

### 4. Configure PostgreSQL

Create the configured database and set the password:

```dotenv
DB_PASSWORD=your_postgresql_password
```

Then start the API:

```powershell
python -m uvicorn app.main:app --reload
```

Interactive API documentation is available at:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

### 5. Create a user

```powershell
$body = '{"username":"demo"}'
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/users" -ContentType "application/json" -Body $body
```

Save the returned `user_id`.

### 6. Upload a document

```powershell
$userId = "replace-with-user-id"
$file = "C:\path\to\document.pdf"
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/documents?user_id=$userId" -Form @{ file = Get-Item $file }
```

Supported extensions are `.pdf`, `.txt` and `.md`.

### 7. Ask a question

```powershell
$body = '{"query":"What topics are covered in this document?"}'
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/chat?user_id=$userId" -ContentType "application/json" -Body $body
```

The response includes the original query, rewritten query, retrieved contexts, generated answer and latency.

## Testing

Run the unit tests without PostgreSQL or Ollama:

```powershell
python -m pytest -m "not integration" -q
```

Run only the integration tests:

```powershell
python -m pytest -m integration -q
```

Run the full suite (unit and integration tests):

```powershell
python -m pytest -q
```

Integration tests require PostgreSQL and Ollama; the rest cover authentication, chunking, metadata, file validation, lifecycle behavior, registries, conversation storage, memory and reader behavior.

## Evaluation

Evaluation artifacts and helpers are present under `evaluation/` and `evaluation_docs/`, but the current scripts are not yet a consistently integrated FastAPI workflow.

The evaluation files include:

- `evaluation_docs/evaluation_dataset.json`
- `evaluation_docs/response_results.json`
- `evaluation_docs/evaluated_results.json`
- `evaluation_docs/evaluation_results.json`, when generated

The generation and evaluation helpers can calculate faithfulness, relevancy, answer relevancy and correctness. The current helper scripts reference older pipeline entry points and file layouts, so inspect and align them before using them as an automated benchmark.

## Engineering decisions

- **FastAPI resource lifespan:** PostgreSQL, embedding, generation, rewriting and reranker resources are initialized once during application startup.
- **Per-user isolation:** vector retrieval and document operations filter or scope data by `user_id`.
- **PGVector and PostgreSQL docstore:** vectors and document units use dedicated PostgreSQL-backed LlamaIndex stores.
- **Explicit lifecycle handling:** inserted, modified, unchanged and removed parent units are classified before ingestion.
- **SHA-256 reuse:** unchanged files with existing nodes skip re-ingestion.
- **Dense retrieval with reranking:** semantic candidates are cross-encoder reranked before synthesis.
- **Conversational memory:** history is loaded from PostgreSQL and kept bounded before each query.
- **Metadata validation:** chunks and source documents are checked against a metadata contract.
- **Explicit error boundaries:** API-level upload, file and missing-resource errors are converted into HTTP responses.
- **Local models:** embeddings and generation run through local Ollama by default.

## Known limitations

- Repository ingestion, code parsing and source-line references are not implemented.
- The current prompts and intended examples are gym/domain-specific even though the project vision is repository onboarding.
- Only PDF, TXT and Markdown uploads are supported.
- Retrieval is semantic only; the BM25 and hybrid retriever code is not currently active.
- Scanned PDFs, OCR, complex tables and layout-heavy documents require further work.
- No authentication or authorization middleware is implemented; the API relies on a caller-provided `user_id`.
- Document deletion removes the vector/docstore units and SQL document record, but storage operations are not a single database transaction.
- `file_hash` is also modeled as a unique document field, while registry lookup is scoped by user and filename.
- A chunking or embedding configuration change does not invalidate an unchanged document solely from its SHA-256 hash.
- Query rewriting can change or lose some of the original query intent.
- The response is grounded only by the retrieved context; it does not return source citations or line locations.
- Conversation history is restored on each request and retained in a bounded in-memory window.
- Evaluation scripts contain legacy entry points and inconsistent file-name references.
- No deployment configuration, rate limiting or production access controls are included.

## Development roadmap

| Iteration | Focus | Status |
|---|---|---|
| 1 | FastAPI RAG foundation, PDF/text ingestion and baseline retrieval | Implemented |
| 2 | Ingestion reliability, metadata, lifecycle handling and PostgreSQL storage | Implemented |
| 3 | Retrieval quality, grounding, citations and reliable evaluation | In progress |
| 4 | Repository-aware RAG, code navigation and developer onboarding | Planned |
| 5 | Performance and scalability | Planned |
| 6 | Application integration and deployment | Planned |
| 7 | Authentication and production hardening | Planned |

### Repository-aware MVP

The next major product step is to ingest Python repositories, exclude irrelevant files, parse source code into function, class and module units, and retain file paths, symbol names and line ranges. Retrieval will combine semantic matching with identifier and keyword matching.

The onboarding experience is expected to include repository summaries, suggested reading order, architecture explanations and conversational exploration with verifiable source references.

### Longer-term direction

Later work can add incremental indexing, cross-file relationship graphs, repository change detection, broader language support, retrieval efficiency and an application interface suitable for everyday use.

---

RepoLens was originally developed under the name TestRAG. Its first iteration established the document retrieval and generation foundation; subsequent iterations are intended to build repository intelligence and onboarding capabilities on top of it.
