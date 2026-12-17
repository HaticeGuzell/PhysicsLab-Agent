"""Copy the evaluation outputs into the paper and build an Overleaf-ready zip.

    python paper/sync_results.py            # after: python -m physicslab.evaluate --split test

Copies results/test/table_*.tex to paper/tables/ and the figures (PDF) to
paper/figures/, then writes dist/paper_overleaf.zip (upload it to Overleaf
with "New project -> Upload project" and compile main.tex).
"""
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
RES = ROOT / "results" / "test"

(PAPER / "tables").mkdir(exist_ok=True)
(PAPER / "figures").mkdir(exist_ok=True)
for f in sorted(RES.glob("table_*.tex")):
    shutil.copy2(f, PAPER / "tables" / f.name)
    print("table ", f.name)
for name in ("tradeoff", "rc_time_placement", "error_vs_measurements"):
    for ext in ("pdf", "png"):
        src = RES / "figures" / f"{name}.{ext}"
        if src.exists():
            shutil.copy2(src, PAPER / "figures" / src.name)
    print("figure", name)

out = ROOT / "dist" / "paper_overleaf.zip"
out.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(PAPER.rglob("*")):
        if p.is_file() and p.suffix in {".tex", ".bib", ".pdf", ".png", ".cls", ".bst"}:
            z.write(p, p.relative_to(PAPER))
print("wrote", out)
