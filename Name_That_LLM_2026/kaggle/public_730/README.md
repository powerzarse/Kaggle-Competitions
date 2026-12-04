# Fork: 0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote (lightningv08)

Quelle: https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote (am 30.11. per
`kaggle kernels pull -m` geholt, `public_730.ipynb` + `original-kernel-metadata.json`; Credits im Notebook).

Basis mathleteutd V8 (0.730: Queue-Ramp, PB115-Ramp 0.50–0.60), Qwen3.8-27B-GSQ3-Reader 3,25 %, 40 % Abdeckung,
geschützte GLM/Fable-Grenz-Queue + Schlichtung strittiger GLM-Geschwister-Wechsel durch das 54-Merkmal-Modell.

**Segmentquellen:** Die jamesliebel-Mirrors (`glm53-iq3xxs-segs-a/b-mirror`, `glm53-flash-iq3xxs-segs-mirror`) wurden
am 30.11. 00:22 vom Besitzer geleert („Files withdrawn“); im gezogenen Metadatensatz stehen dafür drei leere
Einträge. Die Originale von jinghengwu sind öffentlich (`ntl-glm53-iq3xxs-segs-a`, `-b`, `ntl-flash-iq3xxs-segs`;
Dateinamen und -größen identisch, jamesliebel = „unmodified byte copy“). Das Notebook findet Segmente per
rekursivem glob über den Dateinamen und prüft nur die Anzahl (19 / 6) → Tausch nur in den Metadaten.
Weitere vollständige Kopien: `tbn12321/glm53-*-mirror2` (25.11.).

## V26 (`v26_fork/`, Kaggle: `linuszarse/ntl-730-fork-v26`)
Notebook bytegleich mit `public_730.ipynb`; `kernel-metadata.json`: ID/Titel/privat + die drei leeren Quellen durch
die jinghengwu-Originale ersetzt. **Commit-Lauf gescheitert:** Zelle 2 (FAST_COMMIT) und Zelle 5 prüfen die
angehängten Datensätze per Namen (`_SLUGS`) → `AssertionError` für die drei Mirror-Namen. Nicht abgegeben.

## V26b (`v26b_fork/`, Kaggle: `linuszarse/ntl-730-fork-v26b`)
Wie V26, zusätzlich in Zelle 2 und 5 nur die drei Mirror-Namen in `_SLUGS` durch die jinghengwu-Namen ersetzt
(Sortier-Maps in Zelle 6/7/23/29 unverändert, sie prüfen nichts). Commit-Lauf 30.11. sauber: „inputs checked: 36
absent: [] | models missing: []“, keine Fehler, Platzhalter mit 3 Zeilen (`variant-proof.json`: joint). Der GPU-Smoke-
Test (Zelle 29) läuft nur ohne FAST_COMMIT, also prüft erst der Bewertungslauf, ob die Segmente laden. kozykappa (0.731
exp, `kaggle/public_731/`) tauscht dieselben drei Quellen auf dieselbe Weise; der V27-Commit zählt sie vollständig
(6 + 19). User-Go 01.12., abgegeben 15:47 (Ref 59211197).

**Bewertungslauf gescheitert** („Your notebook hit an unhandled error while rerunning your code“). Ursache: Zelle 6
prüft unter `if not FAST_COMMIT` ein zweites Mal alle Datensätze per Namen (`_SLUGS`, `assert not _miss`) und nannte
noch die drei Mirror-Namen. Diese Zelle hatte ich als Sortier-Map verbucht, ohne sie zu lesen. Lehre: Bei Notebooks mit
FAST_COMMIT alle Zellen unter `if not FAST_COMMIT` auf Namensprüfungen durchsuchen, nicht nur die Commit-Zellen.

## V26c (`v26c_fork/`, `build_v26c.py`, Kaggle: `linuszarse/ntl-730-fork-v26c`)
V26b + Zelle 6: die drei Mirror-Namen in `_SLUGS` ersetzt, Guard `if not FAST_COMMIT:` → `if True:`, damit diese
Prüfung schon im Commit läuft. Danach stehen Mirror-Namen nur noch in Sortier-Maps (fallen auf den Pfad zurück) und
Markdown (vom Build-Skript geprüft). Commit 01.12. 22:00 sauber: „inputs checked: 36 absent: []“ und „input roots
checked: 36 missing: []“, keine Fehler. User-Go 02.12., abgegeben ~9:40 (Ref 59248053).

**Public LB: 0.728** (gewertet 02.12. ~19:40). Der Bewertungslauf kommt damit durch, liegt aber nicht über V27
(0.729 / 0.728). Stand 02.12. 19:53: Platz 909 von 7.797 (bester Score 0.729 aus V27). Bronze bis Platz 779 (0.729),
Silber ab Platz 389 (0.730; 429 Teams bei 0.730 auf den Plätzen 113–541), 374 Teams bei 0.729 (Plätze 542–915).

**V26c Lauf 2:** User-Go 03.12., unverändert (Version 1) erneut abgegeben (Ref 59296337) → **0.728**.
Stand 04.12. 7:10: Platz 1.032 von 8.015 (bester 0.729 aus V27 Lauf 1). Bronze bis Platz 801 (0.729), Silber ab
Platz 400 (0.730; 502 Teams bei 0.730 auf den Plätzen 117–618), 423 Teams bei 0.729 (Plätze 619–1.041), Gold
Platz 26 = 0.771, Platz 1 0.825.
