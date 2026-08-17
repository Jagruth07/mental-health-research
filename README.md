# Mental Health Research Project — RAG Evaluation Pipeline

## Overview

This pipeline evaluates a **RAG-backed** AI mental health chatbot that generates therapeutic responses using Indian mythological stories (Ramayana, Mahabharata) retrieved from a vector database.

The pipeline embeds user questions, retrieves the most relevant mythological passages from Qdrant, injects them into a strict prompt that forces citation, and generates a culturally-grounded response via `qwen3:8b`.

## Workflow

**Phase 0 — Data Ingestion (one-time):** 291 Ramayana stories are embedded and loaded into Qdrant.

**Phase 1 — Generation:** For each question:
1. Embed the query with `sentence-transformers/all-mpnet-base-v2`
2. Retrieve top-3 passages from Qdrant
3. Inject full passages into a strict prompt that forces Story ID citation
4. Generate response via `ollama.chat()` with `qwen3:8b`

**Phase 2 — Evaluation:** Generated responses are compared against psychologist-approved references using:
- BERTScore (roberta-large, layer 17) — semantic similarity
- ROUGE-L — surface-level word overlap

Phase 2c correlates these metrics with human psychologist ratings.

## Directory Structure

```
mental_health_research/
|
|-- src/                          Source scripts
|   |-- generate_responses_rag.py          Phase 1: RAG-backed response generator
|   |-- build_references_from_psychologists.py  Phase 2a: Build reference table
|   |-- compute_metrics_rag.py             Phase 2b: Compute BERTScore + ROUGE-L
|   |-- correlation_analysis_rag.py        Phase 2c: Correlate metrics with ratings
|   |-- run_full_pipeline.py               Run all steps in sequence
|
|-- scripts/                      Utility scripts
|   |-- ingest_ramayana.py                 One-time: ingest dataset into Qdrant
|   |-- test_search.py                     Verify Qdrant retrieval
|
|-- data/                         Generated outputs (produced by pipeline)
|   |-- generated_responses_rag_full.csv   Full run output
|   |-- psychologist_references.csv       Reference table
|   |-- bertscore_rag.csv                 Per-subquestion BERTScore
|   |-- rouge_rag.csv                    Per-subquestion ROUGE-L
|   |-- metrics_summary_rag.csv          Aggregated metrics + ratings
|   |-- correlation_report_rag.md        Human-readable correlation report
|
|-- archive/                      Historical files
|   |-- test_questions_answers.csv        Original answer set
|
|-- test_questions.csv            Input: 28 questions with subquestions
|-- Final_human_evaluations_improved.csv  Input: 5 psychologist ratings per question
|-- requirements.txt              Python dependencies
|-- README.md                     This file
```

## Prerequisites

1. Python 3.11+ with `.venv/` (managed via `uv`)
2. Ollama installed and running locally
3. `qwen3:8b` model pulled in Ollama
4. Qdrant running in Docker (port 6333)

Verify:

```bash
ollama list                    # should show qwen3:8b
docker ps | grep qdrant        # should show Qdrant container
```

Pull model if missing:

```bash
ollama pull qwen3:8b
```

Start Qdrant if missing:

```bash
docker run -d -p 6333:6333 qdrant/qdrant
```

## Installation

```bash
cd /home/jd/Documents/mental_health_research
source .venv/bin/activate
```

Key dependencies:
- pandas, numpy, scipy
- bert-score, rouge-score
- sentence-transformers
- qdrant-client
- ollama
- tqdm

## One-Time Setup: Data Ingestion

Ingest the 291 Ramayana stories into Qdrant:

```bash
python scripts/ingest_ramayana.py
```

This creates a `ramayana_stories` collection with 768-dimensional embeddings.

## Running the Pipeline

### Option 1 — All steps at once

```bash
python src/run_full_pipeline.py
```

Steps executed:
1. `generate_responses_rag.py`
2. `build_references_from_psychologists.py`
3. `compute_metrics_rag.py`
4. `correlation_analysis_rag.py`

### Option 2 — Individual steps

```bash
# Step 1: Generate responses
python src/generate_responses_rag.py --output data/generated_responses_rag.csv

# Step 2: Build references
python src/build_references_from_psychologists.py

# Step 3: Compute metrics
python src/compute_metrics_rag.py

# Step 4: Correlation analysis
python src/correlation_analysis_rag.py
```

### Testing with a subset

```bash
python src/generate_responses_rag.py --limit 5 --output data/test_responses.csv
```

## Data Details

### Input Files

**`test_questions.csv`** — Source questions. Contains `question_id`, `subquestion_id`, and `question_text` for 28 questions (120 subquestions total).

**`Final_human_evaluations_improved.csv`** — Five psychologists rated each question on 6 criteria. Ratings are at question level (no `subquestion_id`).

**`archive/test_questions_answers.csv`** — Contains `response_c` for each `question_id` and `subquestion_id`. The `subquestion_id=1` response for each question was rated by psychologists.

### Reference Selection

Questions are marked as high-quality if the mean of the 5 psychologists' `overall_perceived_helpfulness` ratings is >= **3.5**.

The reference text for each question comes from `archive/test_questions_answers.csv`, specifically the row where `subquestion_id=1`.

Since `Final_human_evaluations_improved.csv` has no `subquestion_id` column, all subquestions within a question share the same reference text and quality label. The correlation analysis aggregates subquestion scores to question level before computing correlations.

### Output Files

**`data/generated_responses_rag_full.csv`** — Contains `question_id`, `subquestion_id`, retrieved Story IDs, retrieval scores, prompt, generated response, tokens used, and generation time.

**`data/psychologist_references.csv`** — Contains `question_id`, reference text, psychologist mean rating, and `is_high_quality` flag.

**`data/bertscore_rag.csv`** — Per-subquestion BERTScore precision/recall/f1.

**`data/rouge_rag.csv`** — Per-subquestion ROUGE-L precision/recall/f1.

**`data/metrics_summary_rag.csv`** — Per-question aggregated metrics merged with psychologist ratings.

**`data/correlation_report_rag.md`** — Human-readable correlation report.

## Metric Interpretation

### BERTScore (F1)

- 0.0 – 0.5: Low similarity
- 0.5 – 0.7: Moderate similarity
- 0.7 – 0.85: High similarity
- 0.85 – 1.0: Very high similarity (near-paraphrase)

Uses roberta-large model with layer 17. First run downloads ~500MB model.

### ROUGE-L (F1)

- 0.0 – 0.2: Low overlap
- 0.2 – 0.4: Moderate overlap
- 0.4 – 0.6: Good overlap
- 0.6 – 1.0: Very high overlap

ROUGE-L measures the longest common subsequence of words appearing in both reference and candidate in the same order.

### Correlation

Spearman correlation is reported (more appropriate for ordinal ratings than Pearson). It measures rank-order relationship between automated metric scores and human psychologist ratings.

## Regeneration

To regenerate responses:

```bash
python src/generate_responses_rag.py --output data/generated_responses_rag_strict.csv
```

Then re-run evaluation:

```bash
python src/build_references_from_psychologists.py
python src/compute_metrics_rag.py --candidates data/generated_responses_rag_strict.csv
python src/correlation_analysis_rag.py
```

Or simply:

```bash
python src/run_full_pipeline.py
```

## Extending

To modify the pipeline:

- **Prompt template:** `src/generate_responses_rag.py` — `build_rag_prompt()`
- **Reference threshold:** `src/build_references_from_psychologists.py` — `threshold = 4.0`
- **BERTScore model:** `src/compute_metrics_rag.py` — `model_type="roberta-large"`
- **Correlation output:** `src/correlation_analysis_rag.py`
- **Retrieval parameters:** `src/generate_responses_rag.py` — `--top-k` (default 3)

## Changelog

| Date | Change |
|------|--------|
| 2026-08-12 | Initial pipeline with loose prompt |
| 2026-08-13 | Strict prompt with negative prompting added; model now cites exact Story IDs from retrieved passages |
| 2026-08-13 | Column validation, model pre-flight check, and relocatable paths added |
