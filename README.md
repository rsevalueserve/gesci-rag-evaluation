# GESCI RAG Evaluation

A Retrieval-Augmented Generation (RAG) system over the **GESCI Human Resource Policies and
Procedures Manual** (open-source, 77 pages), with an evaluation pipeline that scores the RAG
answers using an **LLM as a judge**.

- **Vector DB:** Pinecone (serverless, AWS `us-east-1`, cosine)
- **Embeddings:** `gemini-embedding-001` (768 dimensions)
- **Generation:** Gemini
- **Evaluation set:** `Gesci_RAG_Evaluation.xlsx`, 57 questions with expected answers

## Repository layout

```
data/
  Gesci_Project.txt            manual as text, split by "--- Page N ---" markers (indexed)
  Gesci_Project.pdf            original manual (reference only)
  Gesci_RAG_Evaluation.xlsx    57 questions + expected answers
rag/
  config.py                    all settings, overridable via environment variables
  index_pdf.py                 chunk -> embed -> upsert to Pinecone
  ask_question.py              retrieve top-K chunks -> grounded answer with Gemini
results/                       evaluation outputs (one file per run)
tests/                         unit tests (mocked, no API calls)
```

## Setup

Requires Python 3.14.

```bash
# with uv
uv sync
# or with pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file from `.env.example`:

```
GOOGLE_API_KEY=...
PINECONE_API_KEY=...
```

## Usage

```bash
# 1. Index the manual into Pinecone (creates index "gesci-rag" if it does not exist)
python -m rag.index_pdf

# 2. Ask a single question
python -m rag.ask_question "How much notice must a staff member on probation give when resigning?"

# 3. Interactive mode (type 'exit' or 'quit' to finish)
python -m rag.ask_question
```

## Configuration

All RAG parameters live in `rag/config.py` and can be overridden with environment variables
(or in `.env`) without editing code:

| Variable | Default | Notes |
|---|---|---|
| `INDEX_NAME` | `gesci-rag` | A different `EMBED_DIM` needs a different index |
| `NAMESPACE` | `gesci-hr-manual` | Use one namespace per chunking variant |
| `EMBED_MODEL` / `EMBED_DIM` | `gemini-embedding-001` / `768` | |
| `CHUNK_WORDS` / `OVERLAP_WORDS` | `1000` / `200` | |
| `LLM_MODEL` | `gemini-3.8-flash` | Must be available for your Gemini account |
| `TOP_K` | `5` | Chunks retrieved per question |

```bash
CHUNK_WORDS=500 OVERLAP_WORDS=100 NAMESPACE=hr-500-100 python -m rag.index_pdf
TOP_K=8 NAMESPACE=hr-500-100 python -m rag.ask_question "..."
```

## Tests

```bash
python -m unittest discover -s tests -t .
```

## Evaluation (in progress)

Planned pipeline (`rag/evaluate.py`):

1. Load `Gesci_RAG_Evaluation.xlsx` into a pandas DataFrame.
2. Send each question to the RAG and write the answer to **`RAG Response`**.
3. Use an LLM judge to compare `Expected Answer` with `RAG Response` and write a 0-100 score
   to **`LLM Judge score`** and the reasoning to a new **`LLM Judge justification`** column.
4. Report the average score for that configuration, plus latency, to compare versions.

Rubric (100 points): factual accuracy (50), correct manual sections cited (30),
conciseness (≤ 50 words, 10), no hallucination (10).

### Experiments (planned)

Change one variable at a time against the baseline (1000/200 chunks, 768 dims, `TOP_K=5`):

| ID | Change |
|---|---|
| E1 | `TOP_K` 3 / 5 / 8 |
| E2 | Chunk size 500 words / 100 overlap |
| E3 | Section-based chunking with `section` metadata |

Results will be added here.

## Data privacy

Questions and retrieved passages are sent to Google (Gemini) and vectors to Pinecone.
Do not commit `.env` or API keys.
