# IFC Annual Report RAG System
### Grid University — Practices 1–6

A multi-phase Retrieval-Augmented Generation (RAG) system built over  
`ifc-annual-report-2024-financials.pdf`, implementing every requirement  
from the Grid University rubric (`text.txt`).

---

## Technical Stack

| Requirement        | Implementation                                                |
|--------------------|---------------------------------------------------------------|
| **LLM**            | Gemini 2.0 Flash (streaming + function calling + JSON output) |
| **SDK**            | Google GenAI SDK · Vertex AI auth (no API keys)               |
| **UI**             | Streamlit (`phase1/app.py`) — all phases accessible           |
| **Vector DBs**     | FAISS (local) + Qdrant (in-memory / Docker persistent)        |
| **PDF Processing** | PyMuPDF (`fitz`) + Gemini Multimodal                          |
| **RAG Framework**  | LangChain (`RecursiveCharacterTextSplitter`)                  |
| **Observability**  | Langfuse (traces every query/response pair)                   |
| **Evaluation**     | RAGAS · Gemini-as-Judge                                       |
| **Infra**          | Docker + docker-compose (Qdrant + Streamlit app)              |

---

## Setup (Local)

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Authenticate with Vertex AI (no API keys)

```bash
gcloud auth application-default login
```

Set environment variables in `.env`:

```
GOOGLE_CLOUD_PROJECT=your-project-id
GOOGLE_CLOUD_LOCATION=us-central1
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 3. Place the PDF at repo root

```
ifc-annual-report-2024-financials.pdf
```

### 4. Run Phase 1 ingestion (once)

Extracts text + visuals, generates embeddings, builds FAISS index:

```bash
python phase1/run_ingestion.py
```

### 5. (Optional) Run Phase 6 ColPali ingestion

Splits page images into patches, describes each with Gemini, builds  
a patch-level Qdrant collection for MaxSim retrieval:

```bash
python phase6/run_ingestion.py --max-pages 60
```

### 6. Start the Streamlit UI

```bash
streamlit run phase1/app.py
```

All six phases are available from the sidebar selector.

---

## Docker (Persistent Qdrant + App)

```bash
docker compose up --build
```

Opens at `http://localhost:8501`.  
Qdrant runs as a persistent service; the app connects via `QDRANT_HOST=qdrant`.

---

## Phase Descriptions

### Phase 1 — Text-Based RAG (Naive)
- **Ingestion**: PyMuPDF extracts text + renders pages to images; Gemini describes visuals/tables.
- **Chunking**: `RecursiveCharacterTextSplitter` (1000 chars, 200 overlap) with text cleaning.
- **Embedding**: Google `text-embedding-005` via Vertex AI.
- **Indexes**: FAISS (L2, persisted to disk) + Qdrant (Cosine, rebuilt from saved embeddings).
- **Retrieval**: Vector similarity search over both stores; latency comparison shown in UI.
- **Generation**: Gemini 2.0 Flash with **streaming** + grounded system prompt.
- **Metadata**: page_number, source, chunk_index, type (text/image), image_path.
- **Observability**: Langfuse traces every query via `start_as_current_observation`.

### Phase 2 — RAG Evaluation (RAGAS)
Run the evaluation pipeline:

```bash
python phase2/evaluator.py
```

- Uses `data/eval_dataset.json` (25 Q&A pairs covering text, table, image, combination queries).
- Metrics: **Context Precision**, **Context Recall**, **Faithfulness**, **Answer Relevancy**.
- **Gemini-as-Judge**: `ChatVertexAI` + `VertexAIEmbeddings` via `langchain-google-vertexai`.
- Results saved to `data/eval_results.csv`; displayed as dashboard in Phase 2 UI tab.

### Phase 3 — Hybrid Search + Re-ranking
Enable in the sidebar toggles:

- **BM25 Sparse Retrieval** (`rank-bm25`) over all chunk texts.
- **Hybrid Fusion**: dense + sparse scores combined with configurable alpha (0.6 dense / 0.4 sparse).
- **Cross-Encoder Reranking**: `cross-encoder/ms-marco-MiniLM-L-6-v2` from `sentence-transformers`.
- **Metadata Filtering**: Enable "Filter by Page Range" in sidebar → restricts Qdrant results to a specific page window (e.g. pages 1–50). Implemented via `FieldCondition(Range(...))` in `qdrant_store.py`.

### Phase 4 — Advanced RAG (Semantic Cache + Multi-hop)
- **Semantic Cache** (`phase4/semantic_cache.py`): SQLite-backed cosine-similarity cache; queries with similarity ≥ 0.90 are served from cache without hitting the LLM.
- **Multi-hop ReAct Agent** (`phase4/agent.py`): Gemini **function calling** loop — iteratively calls `search_ifc_report()` to decompose complex multi-part questions into sub-queries.

### Phase 5 — Multimodal RAG (Tables + Images)
- **Table Extraction**: PyMuPDF `find_tables()` + Gemini Multimodal page render → JSON summaries in `data/multimodal_summaries.json`.
- **Image Extraction**: All pages rendered as PNG; Gemini describes charts/graphs/tables in detail.
- **Integrated Index**: Image/table descriptions embedded and stored in the same FAISS/Qdrant index as text chunks (`type=image` payload field).
- **Self-RAG Agent** (`phase5/agent.py`): Function calling loop with **relevance grading** (is the retrieved context relevant?) and **hallucination checking** (JSON structured output) before returning the answer.

### Phase 6 — ColPali-like Multimodal RAG
A patch-level late-interaction approach inspired by ColPali / ColBERT:

| Step | Description |
|------|-------------|
| **Patch Extraction** | Each page image split into a 2×3 grid = 6 patches (`phase6/patch_extractor.py`) |
| **Patch Description** | Gemini Multimodal describes each patch individually → keyword-rich text |
| **Patch Embedding** | `text-embedding-005` embeds each patch description |
| **MaxSim Retrieval** | Patches stored in Qdrant; query matched against all patches; pages scored by `max(cosine_sim)` across patches — the ColPali/ColBERT "late interaction" operator (`phase6/colpali_store.py`) |
| **Source Attribution** | Top matching patch crops + text labels (`get_patch_thumbnails`, no overlay on page) |
| **Pipeline Comparison** | Side-by-side output: Phase 5 full-page FAISS vs Phase 6 ColPali patch retrieval shown in UI |
| **Hallucination Check** | JSON structured output grounding check before final answer |

Run ingestion first:
```bash
python phase6/run_ingestion.py --max-pages 60
```

---

## Repo Map

```
phase1/         Text ingestion, chunking, FAISS, Qdrant, Streamlit UI, Langfuse
phase2/         RAGAS evaluation pipeline (evaluator.py)
phase3/         Hybrid BM25 + Cross-Encoder rerank (hybrid.py)
                Multimodal table/image ingestion (multimodal_ingestion.py, multimodal_indexing.py)
phase4/         Semantic cache (semantic_cache.py), Multi-hop ReAct agent (agent.py)
phase5/         Self-RAG agent with relevance + hallucination grading (agent.py)
phase6/         ColPali-like: patch_extractor.py, colpali_store.py, run_ingestion.py, agent.py
data/
  faiss_index/  FAISS binary index + metadata.json + embeddings.npy
  images/       Page renders (PNG) used for multimodal retrieval
  phase6_patches/ Patch metadata + embeddings (built by phase6/run_ingestion.py)
  eval_dataset.json  25 Q&A pairs for RAGAS evaluation
  eval_results.csv   RAGAS scores (generated by phase2/evaluator.py)
  multimodal_summaries.json  Gemini table/chart page summaries
```

---

## FAISS vs Qdrant Analysis

The Streamlit UI (Phases 1–3) runs **both** stores in parallel for each query and displays:
- Latency comparison (FAISS is consistently faster for small corpora).
- Top retrieved chunk from each store.

**Use-case analysis:**

| | FAISS | Qdrant |
|---|---|---|
| Setup | In-process, zero deps | Requires server (Docker) |
| Latency | Faster (brute-force L2) | Slightly slower (server round-trip) |
| Metadata filtering | Manual post-processing | Native (FieldCondition, Range) |
| Persistence | Binary file on disk | Persistent volumes in Docker |
| Production scale | Limited | Production-ready, distributed |
| Best for | Prototyping, offline | Production, filtered search |
