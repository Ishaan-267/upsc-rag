# UPSC RAG Assistant (100% Local, Zero Docker)

A production-grade, portfolio-ready **Retrieval-Augmented Generation (RAG) Assistant for UPSC Civil Services (CSE) aspirants** built with **FastAPI**, **React + TypeScript + Tailwind CSS**, **Qdrant Local On-Disk**, **FastEmbed (ONNX CPU)**, **Docling**, and **Google Gemini 3 Flash (`google-genai`)**.

Instead of a toy "chat-with-PDF" wrapper, this system solves four concrete failure modes of real-world UPSC study assistants:
1. **Static + Dynamic + PYQ Corpus Isolation:** Combines static **NCERT textbooks** (Class 11–12 Polity & Economy PDFs parsed with layout-aware **Docling**), official **PIB & PRS Legislative Research** current affairs releases (never paywalled newspapers), and **UPSC Previous Year Questions (PYQs)** tagged by GS Paper (`GS1`–`GS4`, `Prelims`).
2. **Split Static-to-Dynamic Retrieval:** Hybrid queries execute separate filtered Dense + BM25 RRF branches for `ncert`, `current_affairs` (with Unix-epoch `publish_timestamp` recency filtering), and `pyq` so breaking news never crowds out NCERT constitutional/economic foundations.
3. **Zero Silent Hallucinations:** A local ONNX cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`) scores `(query, title + chunk)` pairs against a calibrated grounding threshold (`RERANKER_THRESHOLD=0.25`). If zero chunks survive, the pipeline short-circuits *before* calling the LLM and returns `grounded=False` with `citations=[]`.
4. **Measurable Engineering Rigor:** Includes an automated ablation benchmark (`eval/run_eval.py`) comparing **Dense-Only → Hybrid RRF → Hybrid + Cross-Encoder Reranking** on Recall@5, MRR, Grounding Refusal Accuracy, p95 latency, and estimated cost/query, plus optional local OpenTelemetry tracing via **Arize Phoenix**.

---

## Architecture Overview

```mermaid
flowchart LR
    U["Aspirant Query + Mode / Subject / Recency"] --> R["Intent Router\n(static | current_affairs | hybrid | pyq_practice)"]
    R --> E["FastEmbed ONNX\nBGE-small (384d) + BM25"]
    E --> Q["Qdrant Local On-Disk\n(Hybrid Prefetch + RRF Fusion\n+ Split NCERT / CA / PYQ Branches)"]
    Q --> X["Cross-Encoder Reranker\n(ms-marco-MiniLM-L-6-v2\nThreshold >= 0.25 + Hybrid Balance)"]
    X -->|0 chunks pass| REF["Short-Circuit Refusal\n(grounded=False, cost=$0)"]
    X -->|>=1 chunks pass| G["Grounded Gemini 3 Flash Generator\n(Strict [1],[2] Citations + GS Tags)"]
    G --> UI["React + TypeScript 2-Column Workspace\n(Clickable [n] Pills -> Split SourcePanel)"]
```

### Non-Negotiable Local Architecture Guarantees
- **Zero Docker Required:** Runs 100% locally via `QdrantClient(path=str(settings.QDRANT_LOCAL_PATH))` with automatic **Qdrant Cloud** fallback whenever `QDRANT_URL` is configured in `.env`.
- **Absolute On-Disk Storage Path:** `QDRANT_LOCAL_PATH` resolves to `<repo_root>/qdrant_data` via `Path(__file__).resolve().parents[3] / "qdrant_data"`, preventing path drift between CLI scripts and FastAPI.
- **Single Source of Truth Contracts:** All backend modules import Pydantic models from `backend/app/core/schemas.py`, mirrored 1:1 in `frontend/src/types/api.ts`.

---

## ⚠️ Local Qdrant File-Lock Safety

Qdrant Local On-Disk mode (`qdrant_data/`) permits **only one active OS process** to hold the storage lock at a time:
- FastAPI opens Qdrant inside its `lifespan` context and calls `client.close()` on shutdown.
- All CLI scripts (`ingestion.seed_sample`, `ingestion.indexer`, `eval.run_eval`) close the client inside a `finally:` block.
- **Always stop `uvicorn` before running any ingestion or evaluation CLI command**, and restart `uvicorn` afterward. (When `QDRANT_URL` is set for Qdrant Cloud, concurrent access is supported automatically.)

---

## Quickstart (100% Local)

### Prerequisites
- **Python 3.11+**
- **Node.js 20+**

### 1. Configure Environment
```bash
cp .env.example .env
# Edit .env and add your Google Gemini API key:
# LLM_API_KEY=your_gemini_api_key
# LLM_MODEL=gemini-3.5-flash-lite
```
*(If `LLM_API_KEY` is left blank, the backend automatically uses a strictly grounded extractive synthesis fallback so local retrieval, reranking, citations, and refusal behavior work immediately with zero external API calls. Set `USE_MOCK_RAG=true` to test the UI without loading ONNX models.)*

### 2. Set Up Backend & Seed the Sample UPSC Corpus
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Seed 18 realistic NCERT + Official PIB/PRS + UPSC PYQ chunks (idempotent)
python -m ingestion.seed_sample
```

### 3. Start the FastAPI Backend
```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Verify live status: `curl http://127.0.0.1:8000/api/v1/health`

### 4. Start the React + TypeScript Frontend
In a second terminal:
```bash
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173** (Vite proxies `/api/*` to `http://127.0.0.1:8000`; set `VITE_API_PROXY_TARGET` if running `uvicorn` on another port).

---

## Ingesting Real NCERT PDFs, Live PIB/PRS Feeds & PYQs

> Remember to **stop `uvicorn`** first when running in Qdrant Local On-Disk mode.

### 1. Class 11–12 NCERT PDFs (Docling Layout-Aware Parser)
Drop NCERT textbook PDFs into `data/raw/ncert/` (e.g., `keec101.pdf`, `leec103.pdf`, `leps201.pdf`) and ingest either a single chapter or the full folder in parallel:
```bash
cd backend
source .venv/bin/activate

# Single chapter PDF
python -m ingestion.indexer \
  --ncert ../data/raw/ncert/leec103.pdf \
  --class-level 12 \
  --subject economy \
  --chapter "Chapter 3: Money and Banking"

# Batch ingest all downloaded Class 11-12 NCERT chapter PDFs (auto-mapped by NCERT code)
python -m ingestion.indexer --ncert-dir ../data/raw/ncert --workers 3
```
Docling's `DocumentConverter` + `HybridChunker` (`TableFormerMode.FAST`) preserves multi-column textbook layouts, tables, sidebars, section headings (`chunker.contextualize()`), and sorted page numbers.

### 2. Live Official Current Affairs (PIB & PRS Legislative Research RSS)
```bash
python -m ingestion.indexer --pib --limit 20
```
For scheduled cloud deployments against Qdrant Cloud, see `.github/workflows/ingest_pib.yml`.

### 3. Custom UPSC PYQs (JSON)
```bash
python -m ingestion.indexer --pyq ../data/raw/pyqs/upsc_pyqs.json
```
Re-running any ingestion command is **100% idempotent** via deterministic UUID5 point IDs derived from source metadata + chunk text.

---

## Evaluation & Ablation Results

Run the automated ablation benchmark (ensure `uvicorn` is stopped first):
```bash
cd backend
source .venv/bin/activate
python -m eval.run_eval
```

Measured locally on CPU against **1,964 indexed chunks** (10 complete Class 11–12 NCERT textbooks — 76 chapters / 1,163 pages parsed via Docling — plus seeded PIB/PRS current affairs & UPSC PYQs) on `golden_set.json` (**30 queries**: 24 UPSC Prelims/Mains + 6 Out-of-Scope):

| Pipeline Configuration | Recall@5 | MRR | Grounding Refusal Acc. | OOS Refusal Rate | p95 Latency (ms) | Est. Cost / Query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Baseline Dense-Only (BGE-small) | 95.8% | 0.948 | 80.0% | 0.0% | 275.2 ms | $0.00048 |
| 2. Hybrid (Dense + BM25 RRF) | **100.0%** | **0.979** | 80.0% | 0.0% | 641.7 ms | $0.00048 |
| 3. Hybrid + Cross-Encoder Rerank | 97.9% | **0.979** | **100.0%** | **100.0%** | 1308.9 ms | **$0.00034** |

### Key Engineering Takeaways
- **BM25 + Dense RRF boosts both Recall@5 (`95.8% → 100.0%`) and MRR (`0.948 → 0.979`) at scale (1,964 chunks):** Exact lexical matching elevates constitutional article numbers (`Article 356`, `Article 280`, `Article 368`), named theories (`Wegener`, `Rawls`, `Sanskritisation`), and statutes (`FRBM Act`, `LPG 1991`) to rank 1.
- **Why Dense-Only & RRF fail on out-of-scope queries at scale (`0.0%` OOS refusal):** Once ~2,000 real textbook chunks populate the vector space, unrelated queries (`"tiramisu recipe"`, `"RTX 4090 overclock"`, `"Bohemian Rhapsody chords"`) still match distant chunks above naive cosine/RRF cutoffs.
- **Cross-Encoder Reranking eliminates silent hallucinations AND cuts LLM cost by 29%:** Calibrated `ms-marco-MiniLM-L-6-v2` thresholding achieves **100% grounding & out-of-scope refusal accuracy** (6/6 refused at `$0.00` LLM cost) while pruning irrelevant textbook chunks before Gemini (`gemini-3.5-flash-lite`) generation (`$0.00048 → $0.00034` est./query).

### Optional Ragas / DeepEval & Arize Phoenix Tracing
- **LLM-as-a-Judge Evaluation:** Install optional eval dependencies (`pip install -e ".[eval]"`), set `LLM_API_KEY` in `.env`, and run `python -m eval.run_eval --llm-eval`.
- **Local OpenTelemetry Tracing:** Install optional tracing dependencies (`pip install -e ".[tracing]"`) and set `ENABLE_PHOENIX_TRACING=true` in `.env`.

---

## Running Tests & Build Checks

```bash
# Backend unit & integration tests (schemas, mock API, hybrid split retrieval, recency filter, OOS refusal)
cd backend && .venv/bin/pytest -v

# Frontend TypeScript & production bundle verification
cd frontend && npx tsc --noEmit && npm run build
```
