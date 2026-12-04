"""Erzeugt kaggle/public_730/v26c_fork/ – V26b + Korrektur der zweiten Eingangsprüfung (Zelle 6).

V26b scheiterte im Bewertungslauf („unhandled error“): Zelle 6 prüft unter `if not FAST_COMMIT` noch einmal alle
Datensätze per Namen (`_SLUGS`, `assert not _miss`) und nannte weiter die geleerten jamesliebel-Mirrors.
Änderungen gegenüber V26b, sonst nichts:
- Zelle 6: die drei Mirror-Namen in `_SLUGS` durch die jinghengwu-Namen ersetzt (wie in Zelle 2/5 von V26b).
- Zelle 6 läuft auch im Commit (Guard `if not FAST_COMMIT:` → `if True:`), damit genau diese Prüfung vor der Abgabe
  getestet ist. Die Zelle liest nur Pfade und gibt sie aus.
Die übrigen Mirror-Namen stehen nur in Sortier-Maps (`key=lambda _p, _m={...}: next(..., _p)`), die unbekannte Pfade
unverändert lassen.

Aufruf (aus Name_That_LLM_2026/):
    .venv/bin/python kaggle/public_730/build_v26c.py
    .venv/bin/kaggle kernels push -p kaggle/public_730/v26c_fork
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "v26b_fork"
OUT = HERE / "v26c_fork"
REP = {'"glm53-iq3xxs-segs-a-mirror"': '"ntl-glm53-iq3xxs-segs-a"',
       '"glm53-iq3xxs-segs-b-mirror"': '"ntl-glm53-iq3xxs-segs-b"',
       '"glm53-flash-iq3xxs-segs-mirror"': '"ntl-flash-iq3xxs-segs"'}
GUARD = "if not FAST_COMMIT:\n    # ours: every attached input must be mounted"
NEW_GUARD = ("if True:  # V26c: also in the commit run (was: if not FAST_COMMIT), so this check is tested before scoring\n"
             "    # ours: every attached input must be mounted")
SORTMAP = re.compile(r"key=lambda _p, _m=\{[^}]*\}")

nb = json.loads((SRC / "v26b_fork.ipynb").read_text())
cells = nb["cells"]
s = "".join(cells[6]["source"])
assert s.startswith(GUARD) and "assert not _miss, _miss" in s
for a, b in REP.items():
    assert s.count(a) == 1, (a, s.count(a))
    s = s.replace(a, b)
cells[6]["source"] = s.replace(GUARD, NEW_GUARD, 1)

# nach dem Patch dürfen Mirror-Namen nur noch in Sortier-Maps und Markdown stehen
for i, c in enumerate(cells):
    if c["cell_type"] == "code":
        assert "mirror" not in SORTMAP.sub("", "".join(c["source"])), i

OUT.mkdir(exist_ok=True)
(OUT / "v26c_fork.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = json.loads((SRC / "kernel-metadata.json").read_text())
meta.update(id="linuszarse/ntl-730-fork-v26c", title="NTL 730 Fork v26c", code_file="v26c_fork.ipynb")
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("geschrieben:", OUT)
