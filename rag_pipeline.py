"""RAG assistant over a scanned (image-only) PDF.

Steps
  0 Run info
  1 Load & Extract   : PDF page -> image -> text with Tesseract OCR, page number kept
  2 Clean            : whitespace, header/footer, page number, duplicate text, normalization
  3 Chunk            : semantic chunking (split where neighbouring-sentence similarity drops)
  4 Embed            : Sentence Transformers (SBERT) all-MiniLM-L6-v2
  5 Vector store     : ChromaDB (cosine)
  6 Retrieve         : Hybrid search = BM25 + dense, merged with Reciprocal Rank Fusion, top K = 3
  7 Answer           : answer only from retrieved context, cite the page, refuse if not in document
  8 Evaluate         : Naive RAG (dense top-3) vs Required (hybrid) on the golden test set
                       metrics: Hit Rate@3, MRR, Answer Correctness, Faithfulness, Refusal Rate

Usage
  python rag_pipeline.py                          # full run with the 3 demo questions
  python rag_pipeline.py --ask "your question"    # also answers an extra (instructor) question
"""
import argparse
import csv
import io
import os
import platform
import re
import sys
import time
import unicodedata
import warnings
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
warnings.filterwarnings("ignore")

import chromadb  # noqa: E402
import numpy as np  # noqa: E402
import pymupdf  # noqa: E402
import pytesseract  # noqa: E402
from PIL import Image  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402
from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: E402

ROOT = Path(__file__).parent
PDF_PATH = ROOT / "data" / "campus_handbook_scanned.pdf"
GOLDEN_PATH = ROOT / "golden_test_set.csv"
RESULTS_PATH = ROOT / "results.csv"
OUTPUT_PATH = ROOT / "terminal_output.txt"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "campus_handbook"

STUDENT = os.environ.get("STUDENT_NAME", "Your Name (Roll No)")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # relevance check for refusal + answer sentence
OCR_DPI = 300
TOP_K = 3
RRF_K = 60
SIM_THRESHOLD = 0.35          # semantic chunking: split when neighbour similarity drops below this
MIN_CHARS, MAX_CHARS = 120, 700
REFUSE_THRESHOLD = -3.0       # refuse when best cross-encoder relevance (question vs retrieved sentences) is below this
REFUSAL_TEXT = "I couldn't find this in the document."

DEMO_QUESTIONS = [
    "I returned two books 10 days late. How much fine do I have to pay?",
    "How many devices can I connect to the campus Wi-Fi?",
    "Who won the inter-college cricket tournament last year?",
]

STOPWORDS = set("""a an the is are was were be been am i me my we our you your he she it its they them
their this that these those of to in on at for from by with and or but not no do does did can could
should would will shall may might must have has had how what when where which who whom why there here
if then than so as into about up out over after before also just any all each per get got one""".split())


# ---------------------------------------------------------------- output helper
class Tee:
    """Print to the terminal and to terminal_output.txt at the same time."""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *args):
        line = " ".join(str(a) for a in args)
        print(line)
        self.f.write(line + "\n")
        self.f.flush()


out = Tee(OUTPUT_PATH)


def banner(title):
    out(f"\n========== {title} ==========")


def table(headers, rows):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    fmt = lambda r: " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(r)).rstrip()  # noqa: E731
    out(fmt(headers))
    for r in rows:
        out(fmt(r))


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


# ---------------------------------------------------------------- step 1
def load_and_extract(pdf_path):
    doc = pymupdf.open(pdf_path)
    pages, rows = [], []
    for i, page in enumerate(doc, start=1):
        text_layer = page.get_text().strip()
        n_images = len(page.get_images())
        if len(text_layer) > 50:                    # digital page: use the text layer
            text, method = text_layer, "Text layer"
        else:                                        # scanned page: OCR the rendered image
            pix = page.get_pixmap(dpi=OCR_DPI)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text, method = pytesseract.image_to_string(img), f"OCR (Tesseract, {OCR_DPI} dpi)"
        pages.append({"page": i, "text": text})
        rows.append((i, len(text_layer), n_images, len(text), method))
    return pages, rows


# ---------------------------------------------------------------- step 2
def clean(pages):
    counts = Counter({k: 0 for k in ["Whitespace Removal", "Header and Footer Removal", "Page Number Removal",
                                     "Duplicate Text Removal", "Text Normalization"]})
    # header/footer = a line that repeats on at least half of the pages
    line_freq = Counter()
    for p in pages:
        line_freq.update({ln.strip() for ln in p["text"].splitlines() if ln.strip()})
    repeated = {ln for ln, c in line_freq.items() if c >= len(pages) / 2 and not re.fullmatch(r"page \d+ of \d+", ln.lower())}

    seen_paragraphs, cleaned = set(), []
    for p in pages:
        kept_lines = []
        for ln in p["text"].splitlines():
            s = ln.strip()
            if s in repeated:
                counts["Header and Footer Removal"] += 1
                continue
            if re.fullmatch(r"(page\s*)?\d+(\s*(of|/)\s*\d+)?", s, flags=re.I):
                counts["Page Number Removal"] += 1
                continue
            kept_lines.append(ln)
        text = "\n".join(kept_lines)

        # normalization: unicode NFKC, curly quotes/dashes, OCR noise lines (no letters or digits)
        odd = sum(text.count(c) for c in "“”‘’–—")
        norm = unicodedata.normalize("NFKC", text)
        norm = norm.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"}))
        counts["Text Normalization"] += odd + (norm != unicodedata.normalize("NFC", text) and odd == 0)
        lines = []
        for ln in norm.splitlines():
            words = ln.split()
            junk = sum(1 for w in words if re.fullmatch(r"[A-Z]{1,12}|\W+", w))
            if ln.strip() and (not re.search(r"[A-Za-z0-9]{2,}", ln) or (len(words) >= 3 and junk / len(words) > 0.7)
                                or (len(words) <= 4 and not re.search(r"[a-z0-9]", ln))):
                counts["Text Normalization"] += 1          # stray OCR symbols read from the figures
                continue
            lines.append(ln)
        norm = "\n".join(lines)

        # whitespace: join wrapped lines inside a paragraph, collapse repeated spaces/blank lines
        paragraphs = []
        for block in re.split(r"\n\s*\n", norm):
            joined = re.sub(r"-\n(?=[a-z])", "", block)               # re-join hyphenated words
            joined = re.sub(r"\s*\n\s*", " ", joined)
            joined2 = re.sub(r"[ \t]{2,}", " ", joined).strip()
            counts["Whitespace Removal"] += block.count("\n") + (joined != joined2)
            if joined2:
                paragraphs.append(joined2)

        # duplicate text: drop a paragraph already seen on an earlier page
        unique = []
        for para in paragraphs:
            key = re.sub(r"\W+", " ", para.lower()).strip()
            if key in seen_paragraphs and len(key) > 40:
                counts["Duplicate Text Removal"] += 1
                continue
            seen_paragraphs.add(key)
            unique.append(para)
        cleaned.append({"page": p["page"], "text": "\n\n".join(unique)})
    return cleaned, counts


# ---------------------------------------------------------------- step 3
def semantic_chunk(pages, model):
    chunks = []
    for p in pages:
        sents = split_sentences(p["text"].replace("\n\n", " \n\n "))
        if not sents:
            continue
        emb = model.encode(sents, normalize_embeddings=True)
        groups, cur = [], [0]
        for i in range(1, len(sents)):
            sim = float(emb[i] @ emb[i - 1])
            cur_len = sum(len(sents[j]) for j in cur)
            if (sim < SIM_THRESHOLD and cur_len >= MIN_CHARS) or cur_len + len(sents[i]) > MAX_CHARS:
                groups.append(cur)
                cur = [i]
            else:
                cur.append(i)
        groups.append(cur)
        # merge a too-short last group into the previous one (never across pages)
        if len(groups) > 1 and sum(len(sents[j]) for j in groups[-1]) < MIN_CHARS:
            last = groups.pop()
            groups[-1] += last
        for g in groups:
            text = re.sub(r"\s+", " ", " ".join(sents[j] for j in g)).strip()
            chunks.append({"id": f"p{p['page']}_c{len(chunks):02d}", "page": p["page"], "text": text})
    return chunks


# ---------------------------------------------------------------- steps 4-5
def build_store(chunks, model):
    t0 = time.time()
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    embed_time = time.time() - t0
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)               # fresh start every run
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(ids=[c["id"] for c in chunks], embeddings=vectors.tolist(),
            documents=[c["text"] for c in chunks], metadatas=[{"page": c["page"]} for c in chunks])
    return col, vectors, embed_time


# ---------------------------------------------------------------- step 6
class Retriever:
    def __init__(self, chunks, collection, model):
        self.chunks = {c["id"]: c for c in chunks}
        self.ids = [c["id"] for c in chunks]
        self.col, self.model = collection, model
        self.bm25 = BM25Okapi([tokens(c["text"]) for c in chunks])

    def dense(self, question):
        q = self.model.encode([question], normalize_embeddings=True)[0]
        res = self.col.query(query_embeddings=[q.tolist()], n_results=len(self.ids))
        ids = res["ids"][0]
        sims = {i: 1 - d for i, d in zip(ids, res["distances"][0])}   # cosine similarity
        return ids, sims

    def bm25_rank(self, question):
        scores = self.bm25.get_scores(tokens(question))
        order = [self.ids[i] for i in np.argsort(-scores) if scores[i] > 0]
        return order

    def naive(self, question):
        ids, sims = self.dense(question)
        return [{"id": i, "dense_rank": r + 1, "bm25_rank": "-", "score": sims[i]} for r, i in enumerate(ids[:TOP_K])], sims

    def hybrid(self, question):
        dense_ids, sims = self.dense(question)
        bm25_ids = self.bm25_rank(question)
        d_rank = {i: r + 1 for r, i in enumerate(dense_ids)}
        b_rank = {i: r + 1 for r, i in enumerate(bm25_ids)}
        rrf = {i: 1 / (RRF_K + d_rank[i]) + (1 / (RRF_K + b_rank[i]) if i in b_rank else 0) for i in self.ids}
        top = sorted(rrf, key=lambda i: -rrf[i])[:TOP_K]
        return [{"id": i, "dense_rank": d_rank[i], "bm25_rank": b_rank.get(i, "-"), "score": rrf[i]} for i in top], sims


# ---------------------------------------------------------------- step 7
def answer(question, hits, retriever, reranker):
    """Answer only from the retrieved chunks, cite the page, refuse if not in the document.
    Extractive: every sentence of the top-3 chunks is scored against the question by a cross-encoder;
    the best one (plus the runner-up if it is almost as relevant) is the answer."""
    cands = []
    for h in hits:
        c = retriever.chunks[h["id"]]
        for s in split_sentences(strip_title(c["text"])):
            if len(s) > 20 and (s, c["page"]) not in cands:
                cands.append((s, c["page"]))
    scores = reranker.predict([(question, s) for s, _ in cands])
    order = np.argsort(-scores)
    top = float(scores[order[0]])
    if top < REFUSE_THRESHOLD:
        return REFUSAL_TEXT, True, top, []
    best = [order[0]] + [j for j in order[1:2] if scores[j] > max(top - 2.0, 0)]
    best.sort()
    pages = sorted({cands[j][1] for j in best})
    text = " ".join(cands[j][0] for j in best)
    return f"{text}  [page {', '.join(map(str, pages))}]", False, top, pages


def strip_title(text):
    """Drop the 'Section N: Title Figure N: Title' heading so answers start with real content."""
    return re.sub(r"^Section (\d+): (.+?) Figure \1: \2\s*", "", text)


# ---------------------------------------------------------------- step 8
def correctness(pred, reference):
    ref = set(tokens(reference))
    return len(ref & set(tokens(pred))) / len(ref) if ref else 0.0


def faithfulness(pred, context):
    """Share of answer sentences whose content words are (>= 80%) found in the retrieved context."""
    pred = re.sub(r"\s*\[page[^\]]*\]$", "", pred)
    ctx = set(tokens(context))
    sents = split_sentences(pred)
    ok = sum(1 for s in sents if tokens(s) and len(set(tokens(s)) & ctx) / len(set(tokens(s))) >= 0.8)
    return ok / len(sents) if sents else 0.0


def evaluate(name, fn, golden, retriever, reranker):
    rows, timings = [], []
    for g in golden:
        t0 = time.time()
        hits, _ = fn(g["question"])
        pred, refused, top, _ = answer(g["question"], hits, retriever, reranker)
        timings.append(time.time() - t0)
        context = " ".join(retriever.chunks[h["id"]]["text"] for h in hits)
        row = {"pipeline": name, "id": g["id"], "type": g["type"], "question": g["question"],
               "retrieved": ";".join(h["id"] for h in hits), "answer": pred, "refused": refused,
               "top_score": round(top, 3)}
        if g["type"] == "in_scope":
            gold = int(g["page"])
            ranks = [r + 1 for r, h in enumerate(hits) if retriever.chunks[h["id"]]["page"] == gold]
            row.update(hit=1 if ranks else 0, rr=1 / ranks[0] if ranks else 0.0,
                       correct=0.0 if refused else correctness(pred, g["reference_answer"]),
                       faithful=None if refused else faithfulness(pred, context))
        else:
            row.update(hit=None, rr=None, correct=None, faithful=None)
        rows.append(row)

    out(f"Pipeline: {name}")
    f2 = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
    table(["ID", "Hit@3", "RR", "Correctness", "Faithfulness", "Refused"],
          [(r["id"], "-" if r["hit"] is None else r["hit"], f2(r["rr"]), f2(r["correct"]), f2(r["faithful"]),
            "yes" if r["refused"] else "no") for r in rows])
    out("")
    ins = [r for r in rows if r["type"] == "in_scope"]
    oos = [r for r in rows if r["type"] == "out_of_scope"]
    faith = [r["faithful"] for r in ins if r["faithful"] is not None]
    summary = {
        "hit": np.mean([r["hit"] for r in ins]), "mrr": np.mean([r["rr"] for r in ins]),
        "correct": np.mean([r["correct"] for r in ins]), "faithful": np.mean(faith) if faith else 0.0,
        "refusal": sum(r["refused"] for r in oos) / len(oos), "refused_n": sum(r["refused"] for r in oos),
        "oos_n": len(oos), "wrong_refused": sum(r["refused"] for r in ins), "avg_time": np.mean(timings),
    }
    return rows, summary


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ask", action="append", default=[], help="extra question(s), e.g. from the instructor")
    args = ap.parse_args()
    t_start = time.time()

    banner("STEP 0: RUN INFO")
    libs = ["pymupdf", "pytesseract", "sentence-transformers", "chromadb", "rank-bm25"]
    out(f"Student / team : {STUDENT}")
    out(f"Document       : {PDF_PATH.name}")
    out(f"Python version : {platform.python_version()}")
    out(f"Libraries      : {', '.join(f'{l}=={version(l)}' for l in libs)}")
    out(f"OCR engine     : Tesseract {pytesseract.get_tesseract_version()}")
    out("LLM used       : none (extractive answer: best sentences of the top-3 chunks, chosen by a cross-encoder)")
    out(f"Relevance check: {RERANK_MODEL} (refuse below {REFUSE_THRESHOLD})")
    out(f"Run started    : {datetime.now():%Y-%m-%d %H:%M:%S}")

    banner("STEP 1: LOAD & EXTRACT (IMAGE TO TEXT)")
    raw_pages, rows = load_and_extract(PDF_PATH)
    out(f"File: {PDF_PATH.name}")
    out(f"Pages loaded: {len(raw_pages)}")
    table(["Page", "Text layer chars", "Images", "OCR chars", "Method"], rows)
    raw_total = sum(len(p["text"]) for p in raw_pages)
    out(f"Total characters: {raw_total}")

    banner("STEP 2: CLEAN")
    pages, counts = clean(raw_pages)
    out(f"Characters before cleaning: {raw_total}")
    out(f"Characters after cleaning : {sum(len(p['text']) for p in pages)}")
    table(["Method", "Count"], list(counts.items()))
    out("--- Sample BEFORE (page 1, first 300 characters) ---")
    out(raw_pages[0]["text"][:300])
    out("--- Sample AFTER (page 1, first 300 characters) ---")
    out(pages[0]["text"][:300])

    banner("STEP 3: CHUNK (SEMANTIC)")
    model = SentenceTransformer(MODEL_NAME)
    chunks = semantic_chunk(pages, model)
    lens = [len(c["text"]) for c in chunks]
    out("Method: Semantic Chunking (split where similarity between neighbouring sentences drops)")
    out(f"Parameters: model=all-MiniLM-L6-v2, similarity_threshold={SIM_THRESHOLD}, "
        f"min_chars={MIN_CHARS}, max_chars={MAX_CHARS}, never across pages")
    out(f"Number of chunks: {len(chunks)}")
    out(f"Chunk length (characters): min {min(lens)} | avg {round(np.mean(lens))} | max {max(lens)}")
    for n, c in enumerate(chunks[:2], start=1):
        out(f"--- Sample chunk {n} ---")
        out(f"id: {c['id']} | metadata: page {c['page']}")
        out(c["text"])

    banner("STEP 4: EMBED")
    col, vectors, embed_time = build_store(chunks, model)
    out(f"Model: {MODEL_NAME} (SBERT)")
    out(f"Embedding dimension: {vectors.shape[1]}")
    out(f"Vectors created: {vectors.shape[0]}")
    out(f"Time taken: {embed_time:.2f} s")

    banner("STEP 5: VECTOR STORE")
    out("Store: ChromaDB (persistent, ./chroma_db)")
    out(f"Collection / index name: {COLLECTION}")
    out(f"Vectors stored: {col.count()}")
    out("Distance metric: cosine")

    retriever = Retriever(chunks, col, model)
    reranker = CrossEncoder(RERANK_MODEL)
    questions = DEMO_QUESTIONS + args.ask

    banner("STEP 6: RETRIEVE (HYBRID SEARCH)")
    out(f"Method: BM25 keyword + dense (ChromaDB) merged with Reciprocal Rank Fusion (k={RRF_K}), Top K = {TOP_K}")
    results = []
    for q in questions:
        hits, sims = retriever.hybrid(q)
        results.append((q, hits, sims))
        out(f"Question: {q}")
        table(["Rank", "Chunk id", "Page", "Dense rank", "BM25 rank", "RRF score"],
              [(r + 1, h["id"], retriever.chunks[h["id"]]["page"], h["dense_rank"], h["bm25_rank"], f"{h['score']:.4f}")
               for r, h in enumerate(hits)])
        out("")

    banner("STEP 7: ANSWERS")
    for n, (q, hits, sims) in enumerate(results, start=1):
        pred, refused, top, _ = answer(q, hits, retriever, reranker)
        tag = " (instructor)" if n > len(DEMO_QUESTIONS) else ""
        out(f"Q{n}{tag}: {q}")
        out(f"A{n}: {pred}")
        out(f"Sources: {', '.join(h['id'] for h in hits)}")
        out(f"Refused: {'YES' if refused else 'NO'} (relevance score {top:.2f}, threshold {REFUSE_THRESHOLD})")
        out("----------")

    banner(f"STEP 8: EVALUATION (K = {TOP_K})")
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        golden = list(csv.DictReader(f))
    n_in = sum(g["type"] == "in_scope" for g in golden)
    out(f"Golden test set: {GOLDEN_PATH.name} ({n_in} answerable + {len(golden) - n_in} to refuse)")
    out("")
    naive_rows, naive = evaluate("Naive RAG", retriever.naive, golden, retriever, reranker)
    hyb_rows, hyb = evaluate("Required (Hybrid)", retriever.hybrid, golden, retriever, reranker)

    out("---------- SUMMARY ----------")
    table(["Pipeline", "Hit@3", "MRR", "Correctness", "Faithfulness", "Refusal rate"],
          [(n, f"{s['hit']:.2f}", f"{s['mrr']:.2f}", f"{s['correct']:.2f}", f"{s['faithful']:.2f}",
            f"{s['refusal']:.2f} ({s['refused_n']} of {s['oos_n']})")
           for n, s in [("Naive RAG", naive), ("Required (Hybrid)", hyb)]])
    out(f"Wrongly refused in-scope questions: Naive {naive['wrong_refused']} | Required {hyb['wrong_refused']}")
    out(f"Average time per question: Naive {naive['avg_time']:.2f} s | Required {hyb['avg_time']:.2f} s")

    fields = ["pipeline", "id", "type", "question", "retrieved", "answer", "refused", "top_score", "hit", "rr",
              "correct", "faithful"]
    with open(RESULTS_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in naive_rows + hyb_rows:
            w.writerow({k: ("" if r[k] is None else (round(r[k], 3) if isinstance(r[k], float) else r[k])) for k in fields})
    out(f"Saved per-question results to {RESULTS_PATH.name}")

    banner(f"RUN COMPLETE: {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    sys.exit(main())
