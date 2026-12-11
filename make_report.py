"""Turn terminal_output.txt into terminal_output.docx, split into the 4 blocks the submission form asks for."""
import re
from pathlib import Path

from docx import Document
from docx.shared import Pt

ROOT = Path(__file__).parent
text = (ROOT / "terminal_output.txt").read_text(encoding="utf-8").strip("\n")

SECTIONS = [
    ("Terminal output: STEP 0 to STEP 2 (Run info, Load & Extract, Clean)", "STEP 0", "STEP 3"),
    ("Terminal output: STEP 3 to STEP 5 (Chunk, Embed, Vector store)", "STEP 3", "STEP 6"),
    ("Terminal output: STEP 6 and STEP 7 (Retrieve, Answers)", "STEP 6", "STEP 8"),
    ("Terminal output: STEP 8 (Evaluation tables, Naive RAG vs Required) and the RUN COMPLETE line", "STEP 8", None),
]


def block(start, end):
    s = re.search(rf"^=+ {start}\b", text, re.M).start()
    e = re.search(rf"^=+ {end}\b", text, re.M).start() if end else len(text)
    return text[s:e].strip("\n")


doc = Document()
doc.add_heading("RAG Assignment: Image-to-Text Pipeline - Terminal Output", level=1)
doc.add_paragraph("Copied unedited from terminal_output.txt, written by rag_pipeline.py during the run. "
                  "Each block below matches one terminal-output question on the submission form.")
for title, start, end in SECTIONS:
    doc.add_heading(title, level=2)
    p = doc.add_paragraph()
    run = p.add_run(block(start, end))
    run.font.name = "Courier New"
    run.font.size = Pt(8)
out = ROOT / "terminal_output.docx"
doc.save(out)
print(f"Wrote {out.name}")
