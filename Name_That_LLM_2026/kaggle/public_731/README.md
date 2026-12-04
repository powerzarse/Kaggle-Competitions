# Fork: 0.731 (exp) | GLM Ramp + Train-Audited Quote Masks (kozykappa)

Quelle: https://www.kaggle.com/code/kozykappa/0-731-exp-glm-ramp-train-audited-quote-masks (am 01.12. per
`kaggle kernels pull -m` geholt, `public_731.ipynb` + `original-kernel-metadata.json`; Credits im Notebook).
`k3rn3l/ntl-0731-quote-mask-queue-ramp-fork` ist bytegleich.

Basis: mathleteutd „GLM Queue Ramp from Alpha 0.50“ V8 (0.730). Laut Beschreibung ist nur die Entscheidungsschicht
geändert: eine zweite Typografie-Masken-Stufe für Anführungszeichen, deren Zellen in train.csv exakt null sind
(z. B. gpt-5.6-sol nie ASCII-`'`/`"`, Gemini 3.1–3.7 nie geschwungene `“ ”`). Die Masken werden zur Laufzeit auf
train.csv neu geprüft. Die Stufe greift nicht, wenn sie mehr als 2 % der Antworten ändern würde. Erwartet laut Autor:
3–11 geänderte Antworten, etwa +0,0005, also innerhalb des Laufrauschens von ±0,002. **„0.731“ ist eine Erwartung,
kein gemessener LB-Score.**

Datenquellen: Die GLM-Segmente kommen schon von den jinghengwu-Originalen (`ntl-flash-iq3xxs-segs`,
`ntl-glm53-iq3xxs-segs-a/-b`). Die Eingangsprüfungen (Zellen 3–5) nennen die Originale, und Zelle 3 zählt im Commit
die Segmentdateien (6 + 19). Ein leerer Datensatz fällt damit schon im Commit auf. Keine leeren Einträge in den
Metadaten. Anderes Docker-Image als lightningv08 0.730 (`…9a6bcfda…`, aus dem Original übernommen).

## V27 (`v27_fork/`, Kaggle: `linuszarse/ntl-731-fork-v27`)
Notebook bytegleich mit `public_731.ipynb`, in `kernel-metadata.json` nur ID/Titel/privat geändert. Push 01.12.
~10:05, Commit-Lauf 10:11 sauber (Ausgabe `models/v27_commit/`): „47 Kaggle sources mounted | GLM segments 6 + 19 |
PB115 files present“, alle drei Quote-Masken auf train „-> ON“ (0 Verstöße), Replay-Prüfungen „quote masks commit
checks ok“, keine Fehler, 3-Zeilen-Platzhalter (`variant-proof.json`: v50-quote-masks). Die Segmentzählung bestätigt
damit auch die Quellen von V26b. User-Go 01.12., abgegeben 15:47 (Ref 59211204), zusammen mit V26b.

**Public LB: 0.729** (gewertet 02.12. ~00:45). Die Pipeline läuft mit den jinghengwu-Segmenten auch im Bewertungslauf
durch. Platz 843 von 7.680: Bronze reicht bis Platz 768 (0.729), Silber ab 0.730 (Platz 384). 353 Teams stehen bei
0.729 (Plätze 495–847), wir liegen am unteren Ende dieser Gruppe (Rangfolge nach ungerundetem Score).

## V28 (`v28_mb/`, `build_v28_mb.py`, Kaggle: `linuszarse/ntl-731-v28-mb`)
V27 + Zusatzleser aus Experiment 19 (`experiments/19_mb_reader/README.md`). Commit Version 2 sauber. Messplan V28 3× gegen
V27 3×. Lauf 1 abgegeben 02.12. 01:03 (Ref 59229293), zugleich V27 Lauf 2.

V28 Lauf 1 → **0.724**, V27 Lauf 2 → 0.728 (02.12. ~09:15). Zusatzleser verworfen, Messreihe abgebrochen
(`experiments/19_mb_reader/README.md`).

**Stand 02.12. 9:30:** Platz 864 von 7.735 (0.729). Bronze bis Platz 773 (0.729), Silber ab 0.730 (Platz 386; 399 Teams
bei 0.730 auf den Plätzen 110–508), Gold ~0.770, Platz 1 0.820. Kein öffentliches Notebook gemessen über 0.730.

**Stand 03.12. 9:40:** Platz 947 von 7.876 (0.729 aus V27). Bronze bis Platz 787 (0.729), Silber ab Platz 393 (0.730;
460 Teams bei 0.730 auf den Plätzen 115–574), 380 Teams bei 0.729 (Plätze 575–954), Gold Platz 25 = 0.771, Platz 1
0.825. Neu: 12 Teams bei 0.732 (Plätze 96–107), alle ohne öffentliches Notebook. Öffentliche „0.731+“-Notebooks
(amanatar, ozertuu v106, kouxiang/bill123987 v102) sind unbelegt: Die Autoren stehen selbst bei 0.730 bzw. 0.726.
Kein Fork.

**V27 Lauf 3:** User-Go 03.12., unverändert (Version 1) erneut abgegeben (Ref 59296316) → **0.728**.
V27 damit 0.729 / 0.728 / 0.728, V26c 0.728 / 0.728: Von fünf Läufen auf der 0.730-Linie kam keiner auf 0.730.
Stand 04.12. 7:10: Platz 1.032 von 8.015 (bester 0.729 aus V27 Lauf 1). Bronze bis Platz 801 (0.729), Silber ab
Platz 400 (0.730; 502 Teams bei 0.730 auf den Plätzen 117–618), 423 Teams bei 0.729 (Plätze 619–1.041), Gold
Platz 26 = 0.771, Platz 1 0.825.

**Check 04.12. 9:40:** Platz 1.038 von 8.028 (0.729). Bronze bis Platz 802 (0.729), Silber ab Platz 401 (0.730),
Gold Platz 26 = 0.771. Oben neu: 8 Teams bei 0.734, 5 bei 0.733. Kein öffentliches Notebook belegt über 0.730, kein Fork.
Forum: Qwen4-35B-A3B (MoE) erschienen, von nischaydnk als Kaggle-Modell hochgeladen (`nischaydnk/qwen4-35b-a3b`).

**Prüfung 04.12. (vor Lauf 4): Ist an unserem V27 etwas falsch?** Nein, soweit prüfbar:
- Der Kernel auf Kaggle (`kernels pull -m`) ist bytegleich mit kozykappas Original, gleiches Docker-Image (`…9a6bcfda…`),
  gleiche Maschine (`NvidiaTeslaT4`), gleiche 47 Quellen. Commit-Log: alle Quellen, Segmente 6 + 19, Masken ON.
- Die Pipeline hängt von der Laufzeit ab: `native_q8.py` lässt Folds aus, wenn die Deadline erreicht ist, und
  `prefix_variant_stage.py` verkleinert die GLM-Abdeckung (bis `fallback_s10`), wenn die Zeit nicht reicht. Ein
  langsamer Knoten im Bewertungslauf senkt also den Score. Das erklärt die Streuung bei identischem Code.
- Die „0.730“ der anderen ist meist das Maximum vieler Läufe: Teams bei 0.730 haben im Median 32 Abgaben, bei 0.729
  18, bei 0.728 14,5. Unsere fünf Läufe (1× 0.729, 4× 0.728) passen zu einem Mittel um 0.728–0.729.
- kozykappas „0.731 (exp)“ ist nicht mehr öffentlich (`kernels list --user kozykappa` zeigt es nicht mehr; die API
  meldet „Not found“). Die bytegleiche Kopie `k3rn3l/ntl-0731-quote-mask-queue-ramp-fork` ist noch da.

**V27 Lauf 4:** User-Go 04.12., unverändert (Version 1) abgegeben (Ref 59342089). Public LB: ausstehend.
