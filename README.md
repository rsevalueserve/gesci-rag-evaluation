# GESCI RAG Evaluation

A Retrieval-Augmented Generation (RAG) system over the **GESCI Human Resource Policies and
Procedures Manual** (open-source, 77 pages), with an evaluation pipeline that scores the RAG
answers using an **LLM as a judge**.

- **Vector DB:** Pinecone (serverless, AWS `us-east-1`, cosine)
- **Embeddings:** `gemini-embedding-001` (768 dimensions)
- **Generation:** Gemini
- **Evaluation set:** `Gesci_RAG_Evaluation.xlsx`, 57 questions with expected answers

**Result:** baseline **90.70 / 100** → best version **93.11 / 100** (500-word chunks, 100 overlap,
`TOP_K=5`), which also sends about half as much context to the LLM. See [Results](#results).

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
  evaluate.py                  batch evaluation: RAG answers + LLM judge + summary
  judge.py                     LLM-as-judge prompt, rubric and output validation
results/
  <run-name>.xlsx              per-question results of each run
  summary.csv                  one row per run: config, scores, tokens, time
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
| `CHUNK_STRATEGY` | `words` | `words` (sliding window) or `sections` (manual headings) |
| `CHUNK_WORDS` / `OVERLAP_WORDS` | `1000` / `200` | Max chunk size for both strategies |
| `LLM_MODEL` | `gemini-3.8-flash` | Must be available for your Gemini account |
| `JUDGE_MODEL` | `gemini-3.8-flash` | Model used as the evaluator |
| `TOP_K` | `5` | Chunks retrieved per question |

```bash
CHUNK_WORDS=500 OVERLAP_WORDS=100 NAMESPACE=hr-500-100 python -m rag.index_pdf
TOP_K=8 NAMESPACE=hr-500-100 python -m rag.ask_question "..."
```

## Tests

```bash
python -m unittest discover -s tests -t .
```

## Evaluation

```bash
python -m rag.evaluate --run-name baseline                       # full run (57 questions)
python -m rag.evaluate --run-name smoke --limit 3                # quick partial check
python -m rag.evaluate --run-name k8 --top-k 8 --workers 4       # experiment
```

For each run, `rag/evaluate.py`:

1. Loads `data/Gesci_RAG_Evaluation.xlsx` with pandas (the original file is never modified).
2. Sends each question to the RAG and writes the answer to **column D `RAG Response`**, plus the
   retrieved pages, latency, word count and token usage.
3. Asks an LLM judge to compare `Expected Answer` with `RAG Response` and writes a 0-100 score to
   **column E `LLM Judge score`** and the reasoning to **column F `LLM Judge justification`**.
4. Saves `results/<run-name>.xlsx` and appends a row to `results/summary.csv` with the
   configuration, average score, per-criterion averages, tokens and run time.

Reliability rules: a failed API call is recorded as an error on that row, never as a score of 0;
the average only uses rows the judge scored and the counts show coverage; an interrupted run
resumes where it stopped; partial runs (`--limit`) are not added to the summary.

### RAG answer format

Following the expected answers (30-50 words, with section references), the generation prompt asks
for **at most 50 words** and to **end with the manual section(s) used**, e.g. `(Section 3.6.1)`.

### Judge rubric (100 points)

| Criterion | Points | What is checked |
|---|---:|---|
| Accuracy | 50 | Key facts of the expected answer present; deductions for missing conditions and contradictions |
| Sections | 30 | Same section numbers as the expected answer; deductions for each missing or extra section |
| Conciseness | 10 | At most 50 words, direct and conversational |
| Grounding | 10 | No invented facts, numbers or policies |

The judge runs at `temperature=0` with a JSON schema. The total is computed in code as the sum of
the criteria, and out-of-range values are rejected.

## Results

All runs: `gemini-embedding-001` at 768 dimensions, `gemini-3.8-flash` for generation and as the
judge, and the same 57 questions and rubric. **One variable is changed at a time.**

| Run | Chunking | Top-K | Avg score | Accuracy /50 | Sections /30 | Avg words | Context sent to the LLM |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 1000 words / 200 overlap | 5 | 90.70 | 44.05 | 26.72 | 36.5 | ~5000 words |
| `e1-k3` | 1000 / 200 | 3 | 87.75 | 42.49 | 25.40 | 36.8 | ~3000 words |
| `e1-k8` | 1000 / 200 | 8 | 91.91 | 44.82 | 27.23 | 37.8 | ~8000 words |
| **`e2-500-100`** | **500 / 100** | **5** | **93.11** | **45.44** | **27.79** | 37.1 | **~2500 words** |
| `e3-sections` | by manual section, max 500 / 100 | 5 | 91.30 | 44.37 | 27.02 | 36.5 | 1,543 input tokens (measured) |

All runs: 57/57 answered and judged, 0 errors. Conciseness (10/10) and grounding (~9.9/10) were
already near the maximum in every run, so the differences come from accuracy and sections.

### Findings

**Baseline: what fails and why.** Each low score was classified as a retrieval failure (the
correct passage was not in the top-K) or a generation failure (the passage was retrieved but the
answer was incomplete):

| # | Question (short) | Baseline | Cause |
|---|---|---:|---|
| 34 | Paid consultancy on weekends/leave? | 20 | Retrieval: answer on page 8, not retrieved |
| 56 | Contesting a political post? | 20 | Retrieval: answer on page 65, not retrieved |
| 55 | List every 7-day period in the manual | 33 | Retrieval: needs 9+ sections, impossible with top-5 |
| 50 | Equipment bought from "Gaskin"? | 60 | Generation: did not flag the drafting error in the manual |
| 5 | Carry forward annual leave | 75 | Generation: missed the general rule and Section 5.2.4 |

**E1 – Top-K.** Fewer chunks hurt (K=3: −3.0, with two questions dropping 75 points). More chunks
help only slightly (K=8: +1.2, mostly from question 34) and send 60% more context. **Not adopted:**
the gain is within judge variance and does not justify the cost.

**E2 – Smaller chunks (500/100). Adopted.** +2.4 points over the baseline, with 6 questions
improving and 1 getting worse. It fixes two retrieval failures (#56: 20 → 95, #34: 20 → 70) and
halves the context sent to the LLM. Smaller chunks are more focused, so their embeddings match
specific questions better.

**E3 – Chunking by manual section. Not adopted (91.30).** The splitter finds 148 numbered headings,
and each chunk is prefixed with its section number and title. However, the *Code of Conduct* annex
(pages 64-66) has no numbered heading, so it was merged into "9.3.6 Summary or Instant Dismissal".
With that misleading heading, question 56 was no longer retrieved (95 → 20). Lesson: structure-aware
chunking only helps if the structure is detected correctly; one wrong heading hurts more than
fixed-size windows.

**Still open.** Aggregation questions such as #55 need a different approach (higher K for that
question type, hybrid/BM25 search for "7 days", or an agentic loop with a retrieval limit).
Generation issues (#5, #50) point to the prompt: asking the model to state the general rule before
exceptions and to flag inconsistencies.

### Cost and latency

Token usage and run time are recorded from `e3-sections` onwards. For that run: ~1,540 input tokens
per question; generation took 2.7 min and the judge 12.5 min (57 questions, 4 workers). The judge
is the slowest step. Latency is not compared across runs because the earlier runs used different
parallelism.

### Next experiments

1. Detect the *Code of Conduct* annex as its own section and re-run E3 (E3b).
2. Hybrid search (BM25 + dense) for exact terms such as "7 days" or section numbers.
3. Embedding dimension 768 vs 3072 (requires a separate Pinecone index).
4. Repeat the best runs to measure judge variance before adopting small gains.

## Data privacy

Questions and retrieved passages are sent to Google (Gemini) and vectors to Pinecone.
Do not commit `.env` or API keys.
