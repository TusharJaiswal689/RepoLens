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

The first iteration establishes the reusable RAG foundation behind RepoLens. A PDF-based fitness document serves as a controlled demonstration corpus for developing and testing ingestion, retrieval, generation, memory and evaluation before introducing source-code-specific complexity.

The current application is a local CLI, not yet a repository onboarding tool. The following sections document the implemented system.

### Implemented features

- PDF ingestion, text cleaning and page-level metadata.
- Sentence-based chunking and local embedding generation.
- Persistent vector storage using ChromaDB.
- SHA-256 file hashing to skip unchanged documents.
- Persistent ingestion cache and document store with upsert-based processing.
- Hybrid semantic and BM25 keyword retrieval using Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking.
- Conversational query rewriting and session memory.
- Context-grounded response generation with custom QA and refinement prompts.
- Offline evaluation of generated responses and query latency.
- Explicit dependency initialization and basic failure handling.

## Current architecture

```mermaid
flowchart TD
    C[Configuration] --> D[Dependency factory]
    D --> I[Ingestion pipeline]
    D --> R[Retrieval pipeline]
    P[PDF document] --> I
    I --> V[(ChromaDB)]
    I --> S[(Document store, cache and hashes)]
    V --> R
    U[User query] --> R
    R --> A[Generated answer]
    R <--> M[Session memory]
    E[Evaluation dataset] --> R
    R --> J[Evaluation results]
```

### Ingestion pipeline

```mermaid
flowchart TD
    A[Validate source PDF] --> B[Calculate file hash]
    B --> C{Unchanged file and existing vectors?}
    C -->|Yes| D[Reuse vector index]
    C -->|No| E[Load PDF pages]
    E --> F[Clean text and assign metadata]
    F --> G[Sentence splitting]
    G --> H[Generate embeddings]
    H --> I[Upsert into ChromaDB]
    I --> J[Persist document store and cache]
    J --> K[Save file hash]
    K --> L[Return vector index]
```

Each PDF page receives a stable document identifier based on its filename and page number. Metadata includes the source filename, document type, topic and page number.

The file hash avoids unnecessary ingestion when a document has not changed. LlamaIndex's ingestion cache reuses cached transformations, while its document store supports document-level upserts. These mechanisms serve different purposes and do not provide transactional consistency across storage components.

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
```

The rewritten query is used for retrieval, while the original query, conversational history and reranked context are supplied to the response synthesizer. The synthesizer uses compact mode with custom QA and refinement templates. The prompts restrict the current demonstration to gym and fitness questions and instruct the model to ground its answers in document context.

## Technology stack

| Component | Technology |
|---|---|
| Language | Python |
| RAG framework | LlamaIndex |
| PDF loading | PDFReader |
| Chunking | SentenceSplitter |
| Embeddings | Ollama — `nomic-embed-text` |
| Generation and rewriting | Ollama — `qwen2.5:3b` |
| Vector database | ChromaDB |
| Sparse retrieval | BM25Retriever |
| Hybrid retrieval | QueryFusionRetriever (RRF) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Response generation | LlamaIndex ResponseSynthesizer |
| Conversation memory | LlamaIndex Memory |
| Evaluation | LlamaIndex evaluators |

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

These are baseline settings, not empirically optimized parameters. Fusion combines retrieval results without generating additional query variants.

## Project structure

The main application modules and runtime directories are:

```text
RepoLens/
├── app/
│   ├── config.py
│   ├── dependency.py
│   ├── evaluate_rag.py
│   ├── evaluation_generation.py
│   ├── ingestion_pipeline.py
│   ├── retrieval_pipeline.py
│   ├── prompt_templates.py
│   ├── data/
│   │   └── 90DayGym.pdf
│   ├── chromadb/
│   ├── storage/
│   │   ├── document_hashes.json
│   │   ├── docstore.json
│   │   └── ingestion_cache.json
│   └── evaluation_docs/
│       ├── evaluation_dataset.json
│       ├── evaluation_results.json
│       └── evaluated_results.json
└── README.md
```

The evaluation workflow is implemented in `evaluate_rag.py` and `evaluation_generation.py`. Runtime storage and evaluation output files are generated by the corresponding scripts.

### Module responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Source path, storage paths, collection and model configuration |
| `dependency.py` | Explicit construction of storage, models, indexes and retrievers |
| `ingestion_pipeline.py` | Document loading, cleaning, hashing, chunking and persistence |
| `retrieval_pipeline.py` | Query rewriting, retrieval, reranking, generation and memory |
| `prompt_templates.py` | Query rewriting, QA and refinement prompts |
| `evaluate_rag.py` | Execute evaluation queries and capture responses, contexts and latency |
| `evaluation_generation.py` | Evaluate captured responses and persist metric results |

The dependency factory avoids application resource initialization at import time. Each pipeline explicitly constructs the resources it requires.

## Getting started

### Prerequisites

- Python 3.10 or newer (use a version compatible with the installed dependencies).
- Ollama installed and running locally: https://ollama.com/download
- Internet access for initial model and package downloads.

### 1. Create a virtual environment

From the repository root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

On Linux or macOS, activate with `source venv/bin/activate`.

### 2. Install dependencies

If the repository includes a dependency manifest, install from it. Otherwise, the following packages cover the current implementation:

```bash
pip install llama-index-core llama-index-readers-file llama-index-embeddings-ollama llama-index-llms-ollama llama-index-vector-stores-chroma llama-index-retrievers-bm25 chromadb sentence-transformers pypdf
```

### 3. Download Ollama models

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
```

Ensure the Ollama service is running. The reranker is loaded through Sentence Transformers and may require an initial Hugging Face model download.

### 4. Configure the source document

Place the demonstration PDF at `app/data/90DayGym.pdf`, or update `FILE_PATH` in `app/config.py`. If using another domain, update the prompt templates accordingly.

### 5. Run ingestion

```bash
python app/ingestion_pipeline.py
```

Enter a document topic when prompted. The pipeline persists embeddings, document state, cached transformations and the source hash. Subsequent runs skip unchanged documents when corresponding indexed nodes exist.

### 6. Start the chatbot

```bash
python app/retrieval_pipeline.py
```

Example queries:

```text
You: Tell me about Day 1.
You: How many sets of the first exercise should I do?
You: What exercises are included on Day 7?
You: exit
```

Conversation history is maintained within the running pipeline instance. Restart retrieval after updating the indexed document so the BM25 snapshot is rebuilt.

## Evaluation

The evaluation workflow separates response collection from LLM-based assessment:

1. Load query/reference pairs from `app/evaluation_docs/evaluation_dataset.json`.
2. Reset conversational memory before each sample.
3. Execute the retrieval pipeline and capture the original query, rewritten query, source contexts, answer and latency.
4. Save the results to `app/evaluation_docs/evaluation_results.json`.
5. Run generation evaluation and save scores, pass indicators, feedback and invalid-result details to `app/evaluation_docs/evaluated_results.json`.

Example dataset format:

```json
[
  {
    "query": "What exercises are included on Day 1?",
    "reference": "A reference answer based on the source document."
  }
]
```

Run `evaluate_rag.py` followed by `evaluation_generation.py` from the repository root using the project's configured Python import paths.

| Metric | Purpose |
|---|---|
| Faithfulness | Assess whether the answer is supported by retrieved context |
| Relevancy | Assess the relevance of the answer and context to the query |
| Answer relevancy | Assess how directly the answer addresses the query |
| Correctness | Compare the answer against a reference answer |
| Latency | Measure end-to-end query execution time |

The initial evaluation uses 12 samples and a local `qwen2.5:3b` evaluator. Manual inspection identified evaluator misjudgments and output parsing failures. The evaluation infrastructure is operational, but its scores are not yet a validated measure of system accuracy.

## Verification

Manual smoke tests performed during Iteration 1:

| Scenario | Observed result |
|---|---|
| Unchanged source document | Ingestion skipped |
| Missing source PDF | Clear file error |
| Missing indexed documents | Clean initialization failure |
| Normal retrieval startup | Successful initialization |
| Empty or whitespace input | Ignored by CLI |
| Valid query | Answer generated |
| Ollama stopped during chat | Connection error reported; chat remains active |
| Ollama restarted | Subsequent query succeeds without restarting the chatbot |

Basic conversational follow-ups and session isolation were also exercised during development. These checks are manual smoke tests, not a comprehensive automated regression suite.

## Engineering decisions

- **Hybrid retrieval:** combines semantic similarity with exact keyword matching.
- **Reranking:** applies a cross-encoder to improve candidate ordering before generation.
- **Explicit orchestration:** retains control over rewriting, retrieval, reranking and synthesis rather than hiding the workflow inside a high-level chat engine.
- **Persistent ingestion state:** reduces repeated document processing across runs.
- **Dependency factory:** centralizes resource construction while keeping initialization selective.
- **Separate exception boundaries:** startup failures terminate cleanly; individual query failures do not terminate the chat loop.
- **Local models:** allow experimentation without relying on hosted LLM APIs.

## Known limitations

- The current demonstration targets one configured PDF and a fitness-specific domain.
- Scanned PDFs, OCR, complex tables and layout-aware parsing are not supported.
- Filename-based identifiers can collide; obsolete pages and document deletion need more robust lifecycle handling.
- File hashing does not account for changes to chunking or embedding configuration.
- Ingestion persistence is not atomic and has no automatic rollback.
- BM25 is reconstructed from stored nodes at startup rather than persisted independently.
- Top-k retrieval may miss information needed for document-wide summaries or multi-section questions.
- Query rewriting can drift from the original intent, and generated answers may incorrectly associate retrieved facts.
- Prompt-based grounding and domain restrictions do not guarantee correctness.
- Conversation memory is session-local; durable conversation storage is not implemented.
- Local model latency and evaluator reliability require further investigation.
- No production API, authentication, deployment or load testing is included in this iteration.

## Development roadmap

| Iteration | Focus | Status |
|---|---|---|
| 1 | RAG fundamentals, framework integration, baseline evaluation and failure handling | Complete |
| 2 | Ingestion reliability, parsing, metadata, document lifecycle and storage consistency | Planned |
| 3 | Retrieval and generation quality, grounding, citations and reliable evaluation | Planned |
| 4 | Repository-aware RAG, code navigation and developer onboarding | Planned — target portfolio MVP |
| 5 | Performance and scalability | Planned |
| 6 | Application integration and deployment | Planned |
| 7 | Production hardening | Optional |

### Repository-aware MVP (Iteration 4)

The planned MVP will focus on ingesting Python repositories, excluding irrelevant files, parsing source code into meaningful function and class units, and retaining file paths, symbol names and line ranges. Hybrid retrieval will combine semantic search with exact identifier matching. Cross-file context and import relationships will support explanations of architecture and execution flows.

The intended onboarding experience includes a project overview, suggested reading order, explanations of important components, and conversational exploration with verifiable source references. Repository-specific evaluation questions will be used to assess whether answers retrieve and explain the appropriate code.

### Longer-term direction

After the repository-aware MVP, development will focus on incremental indexing, retrieval efficiency, latency, scalability and an application interface suitable for everyday developer use. Broader language support and production-grade access controls may be considered as the system matures. These are directions for future work, not commitments to a particular implementation or release date.

---

RepoLens was originally developed under the name TestRAG. Its first iteration establishes the retrieval and generation foundation; subsequent iterations will build the repository intelligence and onboarding experience on top of that foundation.
