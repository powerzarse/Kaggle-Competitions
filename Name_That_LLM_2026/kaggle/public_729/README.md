# Fork: 0.729 | The Model Lineup (areebbb)

Quelle: https://www.kaggle.com/code/areebbb/0-729-the-model-lineup (am 27.11. per `kaggle kernels pull -m` geholt,
`public_729.ipynb` + `original-kernel-metadata.json`; Credits im Notebook).

Laut Autor: lightningv08s 0.724-Konfiguration (V52) mit `--hybrid-alpha 0.45` (statt 0.25) und `--max-cover 0.40`
(statt 0.30), sonst unverändert. Seine Einzeltests: Abdeckung allein ±0 (nur ~22 % passen in die Zeit), Hybrid-Anteil
0.25 → 0.35 +0,004. Wiederholungen desselben Codes streuen 0.723–0.725. Gleiche Datenquellen wie V23, Docker-Image
wie V21 (fc720…).

## V25 (`v25_fork/`, Kaggle: `linuszarse/ntl-729-fork-v25`)
Unverändert (bytegleich mit `public_729.ipynb`), nur ID/Titel/privat in `kernel-metadata.json`. Push 27.11. ~14:35, Commit-Lauf OK
(„SUBMISSION VERIFIED … 3 preview“, keine Fehler). Abgabe 27.11., Ref 59004038.

**Public LB: 0.728** (Original 0.729, Rauschen).

Push: `.venv/bin/kaggle kernels push -p kaggle/public_729/v25_fork`
