# 19 – Zusatzleser auf train.csv + host-ähnlichen markbarney-Texten (01.12.)

Anlass: Auf der öffentlichen 0.730-Linie landen alle Varianten im Rauschen (identischer Code 0.726–0.730,
goodpjw2008; areebbb ±0,002), die Bronze-Grenze liegt mitten darin. Nötig ist neues Signal in den Lesern (Konsens im
Forum). In Exp. 18 hatte markbarney svc4 als Einzelleser verbessert, aber der Neufit des vorab trainierten Kerns
kostete −1 Pp. Hier deshalb ein *zusätzlicher* Leser, der Kern bleibt unberührt.

## Ersatz-Blend (`sim.py`, `prior_check.py`)
Alles echt out-of-fold auf train.csv:
- svc4 ≈ unser svc4 mit Pool aus Exp. 18, log_softmax × 12
- q14v5/q8v5/ll8v5: ehrliche OOF der öffentlichen L24-Leser (`kaushikkaushik/ntl-honest-oof-l24-readers`,
  `data/external/honest_oof/`), × 3/2/1
- Entscheidung wie `decide_scores` in infer.py (Sinkhorn 0.30, Ziel 0.65 Rand + 0.35 Prior)
- Prompt-Bootstrap mit 300 Ziehungen, 90 %-Intervall

Ersatz-Blend ohne Zusatzleser: bal 0.637.

| Leser (TF-IDF-LR wie infer.py) | W | Δ Pp. [90 %] | geändert |
|---|---|---|---|
| nur train (Kontrolle) | 1.0 | +0,31 [−0,04; +0,71] | 2,0 % |
| nur train (Kontrolle) | 2.0 | +0,35 [−0,15; +0,89] | 4,6 % |
| + markbarney ohne GLM (mb4) w0.5 | 1.0 | +0,67 [+0,18; +1,15] | 3,7 % |
| + markbarney ohne GLM (mb4) w0.5 | 2.0 | +0,75 [+0,03; +1,44] | 7,7 % |
| mb4, prior-neutral | 2.0 | **+0,84 [+0,26; +1,34]** | 5,6 % |
| mb4, prior-neutral | 3.0 | +1,20 [+0,56; +1,97] | 8,1 % |
| + alle markbarney (mb6) w0.5 | 1.0 | +0,59 [+0,04; +1,11] | 4,8 % |
| mb6, prior-neutral | 2.0 | +0,84 [+0,15; +1,41] | 6,5 % |

Prior-neutral heißt: Die Log-Probs werden um log(Klassenanteil der eigenen Fit-Daten) bereinigt. Der Gewinn bleibt,
also steckt echtes Stil-Signal in den Texten, nicht nur eine Verschiebung zu Kimi/Qwen/Gemini-3.7. mb4 lässt die Zahl
der GLM-Vorhersagen gleich (mb6 verschiebt +50 bis +97 Texte zu GLM), damit bleibt die GLM-Queue möglichst unberührt.

**Vorab festgelegt für das LB:** mb4, prior-neutral, W 2.5. Das entspricht W 2.0 im Ersatz-Blend, hochgerechnet auf die
größere Lesersumme im echten Blend (22,85 statt 18).

Vorbehalt: Der Ersatz-Blend hat nur 4 der Leser. Es fehlen n14b, q25, deb, die Twin-Terme, Native-Q8 (40 % Anteil),
GSQ, die GLM-Stufe und die letzte Stufe. Ersatz-Simulationen für Nicht-GLM-Entscheidungen lagen bisher daneben (V15–V17:
Sim +0,7, LB −0,5 bis −1,0). Deshalb Messung nur über wiederholte Abgaben.

## Umsetzung (`kaggle/public_731/build_v28_mb.py`, Kernel `linuszarse/ntl-731-v28-mb`)
V27 + `mb_reader.py` (eigene Zelle) + Aufruf in infer.py nach den Kern-Stimmen. Der Leser wird auf `LP['tfidf']`
addiert, weil `blend` bei sk_div=1 durch die Zahl aktiver Einträge teilt und ein neuer Eintrag alle Gewichte um ~7 %
ändern würde. Dazu eine Prüfzelle im Commit. Lokal getestet: Das Modul liefert auf Fold 0 dieselben Werte wie der
Simulationsleser (argmax 100 %, max. Abweichung 5e-7).

## Messplan
V28 3× gegen V27 3×, jeweils derselbe Kernel-Stand neu eingereicht. Laufrauschen ~±0,002 je Abgabe, Mittelwert aus 3
→ etwa ±0,0012 je Mittelwert. Nur wenn V28 im Mittel klar vorn liegt (≥ +0,002), lohnt die Erzeugung eigener
host-ähnlicher Texte für alle 18 Modelle (OpenRouter, geschätzt 10–25 €).

## Commit-Läufe
- V28 Version 1 (01.12. 22:10): gescheitert an der eigenen Prüfzelle (Schwelle „> 4000 Texte“ falsch, es sind 3.584:
  gemini-3.7 1.148, qwen 1.148, kimi 1.138, gemini-3.8 150). Datensätze und Fit liefen fehlerfrei.
- V28 Version 2 (22:18, Schwelle 3000): sauber („V28 mb reader commit check ok“, Quote-Masken-Checks ok, Segmente
  6 + 19, keine Fehler). Abgabe als Version 2 (`-v 2`), sobald V27 gezeigt hat, dass die Basis im Bewertungslauf
  durchkommt.

## LB-Ergebnis (02.12.)
| Abgabe | Public LB |
|---|---|
| V27 Lauf 1 (Basis) | 0.729 |
| V27 Lauf 2 (Basis, identisch) | 0.728 |
| V28 Lauf 1 (Basis + Zusatzleser) | **0.724** |

V28 liegt −0,0045 unter dem Mittel der Basis (0,7285). Das ist mehr als die bisher gesehenen Abstände bei identischem
Code (bis 0,002–0,003). Für das vorab festgelegte Ziel (Mittel ≥ +0,002) müssten die Läufe 2 und 3 bei ~0,735 liegen.
Der Rest der Messreihe ist daher abgebrochen, die Abgaben sind gespart.

## Fazit
Verworfen. Die Ersatz-Simulation sagte +0,84 Pp., das LB zeigt etwa −0,45. Das ist die dritte Widerlegung von
Ersatz-Simulationen für Nicht-GLM-Entscheidungen (nach V15–V17 und Exp. 18). Host-ähnliche Texte helfen Einzellesern,
im vollen Ensemble aber nicht, auch nicht als zusätzlicher Leser. Die Erzeugung eigener Texte über OpenRouter für einen
solchen Leser lohnt sich damit nicht. Vermutlich überlagert der Zusatzleser Signal, das Native-Q8 (40 % Anteil), GSQ und
die GLM-Stufe schon liefern; keiner davon ist im Ersatz-Blend enthalten.
