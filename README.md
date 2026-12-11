# RAG Assistant over a Scanned PDF (Image-to-Text Pipeline)

A question-answering assistant for a document whose text exists only inside images.
Input: `data/campus_handbook_scanned.pdf`, a 10-page scanned campus services handbook (every page is an image with a figure, header, footer and page number; there is no text layer).

## Pipeline

| Step | What it does | Method |
|---|---|---|
| 1 Load & Extract | Render each page at 300 dpi and read it, keeping the page number | PyMuPDF + **Tesseract OCR** (`pytesseract`) |
| 2 Clean | Whitespace, header & footer, page number, duplicate text, text normalization (Unicode NFKC, quotes/dashes, OCR noise from figures) | regex + repeated-line detection |
| 3 Chunk | Split where similarity between neighbouring sentences drops (threshold 0.35, 120–700 chars, never across pages) | **Semantic chunking** |
| 4 Embed | 384-dim sentence embeddings | **Sentence Transformers** `all-MiniLM-L6-v2` |
| 5 Vector store | Persistent collection, cosine distance | **ChromaDB** |
| 6 Retrieve | BM25 keyword + dense search, merged with Reciprocal Rank Fusion (k = 60), Top K = 3 | **Hybrid search** |
| 7 Answer | Answer only from the retrieved chunks, cite the page, refuse if not in the document | Extractive answer; a cross-encoder (`ms-marco-MiniLM-L-6-v2`) picks the best sentence and gates refusal (threshold −3.0) |
| 8 Evaluate | Naive RAG (plain dense top-3) vs Required (hybrid) on `golden_test_set.csv` | Hit Rate@3, MRR, Answer Correctness, Faithfulness, Refusal Rate |

No external LLM API is used, so the run is free, offline after the first model download, and repeatable.

### Metric definitions (K = 3)
- **Hit Rate@3**: a top-3 chunk comes from the gold page.
- **MRR**: mean of 1 / rank of the first chunk from the gold page.
- **Answer Correctness**: share of the reference answer's content words found in the generated answer.
- **Faithfulness**: share of answer sentences whose content words are (≥ 80%) present in the retrieved context.
- **Refusal Rate**: share of out-of-scope questions the system refuses (and how many in-scope questions were wrongly refused).

## Results (16 questions: 13 answerable + 3 to refuse)

| Pipeline | Hit@3 | MRR | Correctness | Faithfulness | Refusal rate |
|---|---|---|---|---|---|
| Naive RAG | 1.00 | 1.00 | 0.90 | 1.00 | 1.00 (3 of 3) |
| Required (Hybrid) | 1.00 | 1.00 | 0.90 | 1.00 | 1.00 (3 of 3) |

On this small, clean document both pipelines retrieve the right page every time. Hybrid search helps most on keyword-heavy questions (names, codes and numbers such as "NIT-Secure" or "extension 2200"). In those questions BM25 lifts the exact-match chunk, as the Step 6 tables show. Per-question results are in `results.csv`.

**Known limitation:** Tesseract misreads "5:30 pm" as "9:30 pm" on page 7 at every DPI tried. Answers can only be as accurate as the OCR.

## Run it

```bash
brew install tesseract            # or: sudo apt install tesseract-ocr
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python make_scanned_pdf.py        # (re)creates data/campus_handbook_scanned.pdf
STUDENT_NAME="Your Name (Roll No)" python rag_pipeline.py --ask "instructor question here"
python make_report.py             # terminal_output.txt -> terminal_output.docx
```

Each run starts fresh: the Chroma collection is rebuilt. It prints one block per step (0–8), writes `terminal_output.txt` and `results.csv`, and answers the 3 demo questions plus any `--ask` questions.

## Files
- `rag_pipeline.py`: the whole pipeline (steps 0–8)
- `make_scanned_pdf.py`: builds the scanned input PDF
- `golden_test_set.csv`: questions with reference answers and gold pages, plus questions to refuse
- `results.csv`: per-question evaluation for both pipelines
- `terminal_output.txt` / `terminal_output.docx`: output of the run, split into the 4 blocks the submission form asks for
