# Enveda CASMI 2026 – Molecule ID From Mass Spectra (Kaggle)

Competition: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra

## Aufgabe
Aus MS/MS-Spektren die 2D-Struktur eines Moleküls vorhersagen. Je Molekül bis zu 25 SMILES-Kandidaten, bester zuerst.

- **Metrik:** MRR@25. Ein Treffer zählt, wenn der InChIKey14 (Atom-Konnektivität) übereinstimmt.
- **Test:** ~400 Moleküle mit ~1.500 Spektren (Bruker timsTOF), versteckt. Ein Molekül auf Rang 1 ist also 0,0025 Punkte wert.
- **Format:** Code-Competition, Notebook ≤ 9 h, kein Internet, öffentliche externe Daten und Modelle erlaubt.
- **Termine:** Beitritt und Team-Merge bis 07.12.2026, letzte Abgabe 14.12.2026 (23:59 UTC).

## Stand (12.11.2026)
- 5.183 Teams. Bronze-Grenze 0.487 (Rang 518), Gold 0.497 (Rang 20).
- 607 Teams stehen exakt auf 0.487, dem Score des besten öffentlichen Notebooks.
- Laut dessen Autoren schwankt derselbe Code von Lauf zu Lauf um etwa 0.002, und wortgleiche Kopien landen bis zu 0.01 auseinander. Das Public Leaderboard ist also stark verrauscht.

## Struktur
```
Enveda_CASMI_2026/
├── kaggle/
│   ├── baseline_public_0487/   öffentliches 0.487-Notebook (Stand 12.11.)
│   ├── network_0488/           öffentliches 0.488-Notebook, unverändert (Abgabe 1)
│   ├── network_0488_gnps/      0.488 + GNPS-CC0 als dritte Overlay-Bibliothek (Abgabe 2)
│   ├── heliosli_0495/          0.495-Demo von heliosli (nicht abgebbar, siehe unten)
│   ├── network_lam035_0492/    öffentliches 0.492-Notebook (mathleteutd, LAM 0.35), unverändert
│   ├── anchored_rank2_pin/     0.492 + Rang-2-Absicherung (flexonafft v7), unverändert
│   ├── network_fr_p5_0495/     0.495 von taeyangg4 (Netzwerk D-L1 + Fragment-Reranker + P5-Tail), unverändert
│   ├── build_variant_r1judge.py  erzeugt r1judge_gap150/ und r1judge_gap075/ (Baustein A)
│   ├── vt_0509/                öffentliche 0.509-Basis (ishankarnick, Virtual-NP-Tier), unverändert
│   ├── build_variant_frigid.py   erzeugt frigid_r2/ und frigid_r3/ (Baustein B)
│   ├── exp355_icegl_0514/      adityaraj0612 exp355 (0.511 + ICEBERG/GLACIER-Isomer-Fusion), unverändert
│   ├── v66ag_overlay_0520/     kozykappa v66ag-overlay-ice-gl (V66AG-Analog-Kanal + Formel-Overlay), unverändert
│   ├── isofusion_as355_0521/   kozykappa isomer-fusion-as355 (0.520 + GLACIER-Policy AS355), unverändert
│   ├── weakstrat_0524/         omerfarukmerey: schwache Gruppe bekommt die Liste vor Overlay/AN2/ICE+GL, unverändert
│   ├── r1swap_0531/            sanpier: e160 + Analog-N12 + neuronaler Rang-1-Tausch auf ICE-blinden Listen, unverändert
│   └── build_variant_gnps.py   erzeugt network_0488_gnps/ aus network_0488/
└── data/                       nicht im Git
```

## Analyse (14.11.2026)
- **Medaillengrenzen Public LB:** Bronze 0.488, Silber 0.489. Bei Gleichstand gewinnt die frühere Abgabe, und 0.487 bzw. 0.488 sind schon voll belegt.
- **Rauschen:** Das Public LB bewertet nur ~125–130 Moleküle. Ein Molekül von Rang 2 auf Rang 1 ist dort ~0.004 wert, also mehr als der Abstand zwischen Bronze und Silber.
- **Bestes öffentliches Notebook (heliosli, 0.489):** nicht reproduzierbar. Seine beiden Zusatzstufen (FRIGID-de-novo-Kandidaten auf Rang 2, rr3-Isomer-Reranker) laden Modelle aus nicht öffentlichen Datensätzen und werden ohne sie übersprungen.
- **Weitere Bibliotheken:** Gegenüber train.parquet und den bisherigen Overlay-Quellen (extlib, MassBank harmonized) bringt GNPS-CC0 nur 1.141 Strukturen, die nicht im Training stehen (37 auch in keiner Overlay-Quelle). Die neue MassBank-Version bringt keine. Erwartete Wirkung von Abgabe 2 daher klein.

## Baseline
`kaggle/baseline_public_0487/` ist eine unveränderte Kopie (Ausgaben entfernt) von
[CASMI26 LB 0.487 | Peaks to Structures + Scorer](https://www.kaggle.com/code/alexchilton/casmi26-lb-0-487-peaks-to-structures-scorer)
von alexchilton, das seinerseits auf den im Notebook genannten Autoren aufbaut.

## Kaggle-Zugriff in der Cloud-Session
`tools/kg` (im Repo-Root) ist ein Wrapper um die Kaggle-CLI, der über `www.kaggle.com` spricht.
Der Token liegt nur im Netzwerk-Proxy der Umgebung „Kaggle-Competitions“.

```bash
pip install kaggle
../tools/kg competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data
../tools/kg kernels push -p kaggle/baseline_public_0487
```

## Abgaben
| Datum | Notebook | Public LB |
|---|---|---|
| 14.11. | `network_0488` (unverändert) | 0.488 |
| 14.11. | `network_0488_gnps` | 0.488 |
| 17.11. | `heliosli_0495` | abgelehnt (nicht versionierte Datensätze) |
| 18.11. | `anchored_rank2_pin` | 0.492 |
| 18.11. | `network_lam035_0492` | 0.492 |
| 18.11. | `network_fr_p5_0495` | **0.495** (Rang 132 von 5.528, Silberbereich) |
| 19.11. | `r1judge_gap150` (Baustein A, streng) | 0.495 |
| 19.11. | `r1judge_gap075` (Baustein A, locker) | 0.495 |
| 26.11. | `vt_0509` (ishankarnick, unverändert) | 0.509 |
| 26.11. | `frigid_r2` v5 (Baustein B, Rang 2) | 0.509 |
| 26.11. | `frigid_r3` (Baustein B, Rang 3) | 0.509 |
| 27.11. | `frigid_focus_r1` (B2, schwache Gruppe, Rang 1 ab Sim 0.9) | 0.509 |
| 27.11. | `frigid_focus_r2` (B2, schwache Gruppe, Rang 2) | 0.509 |
| 01.12. | `exp355_icegl_0514` (adityaraj0612, ICEBERG+GLACIER, unverändert; Abgabe 59204771) | **0.514** |
| 03.12. | `v66ag_overlay_0520` (kozykappa V66AG + Formel-Overlay + ICE+GL, unverändert; Abgabe 59308294) | **0.520** |
| 04.12. | `isofusion_as355_0521` (kozykappa 0.520 mit GLACIER-Policy AS355, unverändert; Abgabe 59326066) | **0.521** |
| 05.12. | `weakstrat_0524` (omerfarukmerey rerank-only-where-it-helps, unverändert; Abgabe 59408096) | **0.524** |
| 07.12. | `r1swap_0531` (sanpier neural rank-1 swap, unverändert; Abgabe 59490811) | **0.531** |

## Stand 17.11.2026
- 5.448 Teams. Bronze-Grenze 0.492 (Rang 544), Silber 0.492 (Rang 272), Gold 0.504 (Rang 20).
- 513 Teams stehen genau auf 0.492. Wegen des Zeit-Tiebreaks braucht eine neue Abgabe mindestens 0.493 für Bronze.
- Mit 0.488 von Rang 412 (15.11.) auf Rang 767 gefallen.
- heliosli's 0.495-Notebook ist nicht nutzbar: Kaggle lehnt die Abgabe ab, weil seine sieben Datensätze nicht versioniert sind. Wichtiger noch: Laut deren Beschreibung enthalten sie statt der trainierten Gewichte nur zufällig initialisierte Demo-Gewichte und reproduzieren das Ergebnis nicht. Kopien hochzuladen lohnt sich daher nicht.
- Stattdessen zwei vollständig öffentliche Notebooks der 0.492-Linie: Testset-Netzwerk mit `LAM` 0.35 (Messreihe LAM 0/0.15/0.25/0.35/0.50 → 0.487/0.487/0.488/0.492/0.484) und dieselbe Basis plus Rang-2-Absicherung: Wird der Spitzenkandidat der letzten Stufe von einer späteren Stufe verdrängt, landet er auf Rang 2 statt auf Rang 3–5. Rang 1 ändert sich nie.

## Stand 18.11.2026
- 5.516 Teams, eigener Rang 905 (0.488). 644 Teams genau auf 0.492, nur 132 Teams ≥ 0.493.
- Silber-Grenze Rang 275 (0.492): Jede Abgabe ≥ 0.493 liegt damit im Silberbereich, 0.492 reicht für keine Medaille.
- GPU-Kontingent: 6 h pro Woche, aktuell 11,7 h verbraucht (Reset 21.11.). Fast-Commits liefen trotzdem durch.
- Bester reproduzierbarer Kandidat: taeyangg4 0.495. Beide eigenen Datensätze des Autors sind öffentlich und versioniert und enthalten echte Gewichte (Fragment-Reranker, 768k Parameter, Trainingsprotokoll). Jede Stufe einzeln belegt: 0.487 → 0.487 → 0.488 → 0.490 → 0.494 → 0.495.

## Stand 19.11.2026
- **Rang 132 von 5.528 mit 0.495** (taeyangg4-Notebook, reproduziert). Silber reicht bis Rang 276, Bronze bis 552, Gold ab 0.505 (Rang 21).
- Die Rang-2-Absicherung hat auf der 0.492-Basis nichts bewegt (beide 0.492).
- Vorläufig: Medaillen vergibt am 14.12. das private Leaderboard (~270 Moleküle).

## Gold-Plan (ab 19.11.2026)
Ziel: Gold, also ≥ 0.505 public bzw. Top 21 privat. Abstand zu 0.495: +0.010, auf dem Public LB 2–3 Moleküle.

**Was frühere Versuche anderer gezeigt haben** (flexonafft, 18 Versionen mit je einer Änderung): Änderungen, die kalibrierte
Teile in Ruhe lassen, enden unentschieden. Andere Eingaben für kalibrierte Teile (LightGBM-Ranker, PubChem-Kanal) und
zusätzliche Bibliotheken direkt auf Rang 1 verlieren (-0.009 bis -0.015). Gewinne kamen nur von **neuen Signalen**.

**Wo Punkte verloren gehen** und welcher Baustein ansetzt:

| Fehlerart | Baustein | Status |
|---|---|---|
| Richtiger Kandidat in der Liste, aber nicht auf Rang 1 | **A · Rang-1-Richter**: FR-Scores entscheiden eng begrenzt über Rang 1 ↔ 2 | beide Dosierungen 0.495 = Kontrolle, auf dem Public LB kein Effekt |
| Richtiger Kandidat fehlt ganz (neue Strukturen, Klasse 3) | **B · de-novo-Kandidaten**: öffentliche FRIGID-Checkpoints, bester Vorschlag auf Rang 2 nur bei hoher Fingerprint-Ähnlichkeit (≥ 0.7) | ab 21.11. (braucht GPU) |
| Richtiger Kandidat auf Rang 3–25 | FR 3-25 und P5 (taeyangg4) | vorhanden |

**Validierung:** Der Testdatensatz mit 250 Naturstoffen ist für Rang-1-Fragen ungeeignet, weil Pipeline und FR diese
Moleküle im Training gesehen haben (Rang 1 zu 92–95 % richtig). Deshalb wird auf dem Leaderboard gemessen: immer eine
Änderung pro Abgabe auf derselben Basis (0.495), Bausteine in zwei Dosierungen, damit die Richtung des Effekts sichtbar wird.

**Zeitplan:**
- 19.11.: Baustein A in zwei Dosierungen.
- 21.–27.11.: Baustein B. Erst lokal auf wenigen Molekülen testen, dann ein bis zwei Abgaben.
- bis 07.12.: beste Kombination, Entscheidung über einen Team-Merge (Merge-Frist).
- 07.–14.12.: Finale Auswahl: eine starke und eine robuste Abgabe.

**Grenzen:** 5 Abgaben pro Tag, GPU-Kontingent 6 h pro Woche (Name That LLM teilt es sich). Ein Molekül ist auf dem
Public LB ~0.004 wert, Einzelergebnisse sind deshalb verrauscht. Die Top-10-Teams nutzen nach Angaben aus der Community
keine öffentlichen Notebooks. Gold ist möglich, aber nicht wahrscheinlich, Silber ist der realistische Stand.

## Stand 19.11.2026 (abends)
- Baustein A: GAP 1.5 und GAP 0.75 beide 0.495, genau wie die Kontrolle. Auf den ~125 Public-Molekülen hat der Richter
  entweder kaum getauscht oder Gewinne und Verluste haben sich aufgehoben. Kein messbarer Gewinn; auf dem privaten Teil
  offen. Nicht weiter verfolgen, solange es kein besseres Rang-1-Signal gibt.
- 5.601 Teams, 476 Teams ≥ 0.495 (viele Kopien des taeyangg4-Notebooks). Silbergrenze Rang 280 bei 0.495, eigener
  Rang 175. Gold ab 0.506.

## Stand 26.11.2026
- 6.041 Teams. Eigener Rang 1.365 (0.495), keine Medaille mehr. Bronze und Silber liegen bei 0.509 (723 Teams genau
  dort), Gold bei 0.520. Eine neue Abgabe braucht ≥ 0.510 (nur 151 Teams), das wäre Silber.
- Neue öffentliche Basis: ishankarnick 0.509, Virtual-NP-Tier mit 47,7 Mio. einstufigen Derivaten des Kandidatenpools.
  Mehrfach reproduziert (alexchilton, goodpjw2008). Höhere Angaben (0.512+, 0.515+) sind nur Zielwerte.
- ishankarniks Proben: In der schwachen Gruppe (kein Bibliothekstreffer) steht die Antwort auf Rang 1 oder fehlt ganz.
  Umsortieren hilft dort nicht, auch der Virtual-NP-Tier findet dort nichts. Das erklärt, warum Baustein A nichts bewegte.

## Baustein B: FRIGID-de-novo-Kandidaten
- FRIGID (öffentliche Gewichte kvswim/frigidckpts-casmi26) erzeugt Strukturen aus MIST-Fingerprint und Summenformel und
  setzt genau dort an, wo die Antwort fehlt.
- **Fehler gefunden:** Der öffentliche Runner (gloriachen0816/frigidarm-runner-assets) installiert unter Python 3.13
  nicht, weil 18 Wheels für Python 3.12 gebaut sind (`aiohttp … cp312 is not a supported wheel`). Bei riochiang lief
  FRIGID damit vermutlich nie. Der Builder kopiert den Runner und filtert unpassende Wheels vor `pip install`; die
  aussortierten Pakete (aiohttp, pyarrow, pyyaml, regex …) bringt das Kaggle-Image selbst mit. Lokal geprüft.
- Ablauf: FRIGID läuft auf GPU 1 parallel zur Pipeline (niedrige CPU-Priorität, Stopp bei 7,5 h), Zusammenführung als
  letzte Zelle nach dem VT-Tier. Regel wie heliosli: library_max < 0.90, Ähnlichkeit ≥ 0.70, ≤ 30 schwere Atome.
  Rang 1 bleibt immer gleich. Varianten: Rang 2 (`frigid_r2`) und Rang 3 (`frigid_r3`).
- Funktionstest im Commit-Lauf: FRIGID auf 2 sichtbaren Molekülen; ohne Vorschläge schlägt der Commit absichtlich fehl.

### Baustein B: Weg zum lauffähigen FRIGID (26.11.)
Fünf Commit-Läufe, jeder Fehler aus dem Kaggle-Log bzw. dem Runner-Log im Status abgelesen:
1. `No module named rdkit`: RDKit wird von der Pipeline erst nach dem Start des Watchers installiert → Watcher wartet.
2. Runner-Exit 1: omegaconf/antlr4 liegen nur als entpackte Quellordner vor (Kaggle entpackt `.tar.gz`) → Ordner kopieren.
3. `No module named loguru` (safe/datamol) → kleines Ersatzmodul; statische Importanalyse über 759 Module ergab sonst nur `ot`.
4. `No module named selfies` (datamols Lazy-Import von convert.py) → Platzhalter, nur für ungenutzte Funktionen nötig.
5. Funktionstest bestanden: DLM lädt in 49 s, Generierung ~17 s pro Molekül (16 Versuche), Vorschläge für beide Testmoleküle.

Im Bewertungslauf startet FRIGID erst nach dem Export der Pipeline und hört bei 7,5 h auf. Mit 100 Versuchen pro Molekül
wird es vermutlich nicht alle ~400 Moleküle schaffen; die Zusammenführung nimmt, was fertig ist. GPU-Verbrauch für
Baustein B: rund 80 Minuten.

## Stand 26.11.2026 (abends)
- Baustein B: Rang 2 und Rang 3 beide 0.509, genau wie die Kontrolle. Auf den ~125 Public-Molekülen hat FRIGID kein
  Molekül sichtbar verbessert (oder Gewinne und Verluste heben sich auf). Ob die Zusammenführung im Bewertungslauf
  überhaupt Kandidaten eingefügt hat, ist von außen nicht sichtbar (Logs von Bewertungsläufen sind nicht abrufbar).
- 6.076 Teams, eigener Rang 938 (0.509). Silber/Bronze 0.509 (960 Teams dort), Gold 0.522. Neue Abgaben brauchen ≥ 0.510.

## Stand 27.11.2026
- Baustein B2 (FRIGID nur für die schwache Gruppe): Rang-1- und Rang-2-Variante beide 0.509, wie die Kontrolle. Auch die
  Rang-1-Regel hat auf den ~125 Public-Molekülen nichts sichtbar verändert: Entweder erreicht FRIGID dort selten eine
  Ähnlichkeit ≥ 0.9, oder die Treffer sind nicht die richtigen Strukturen. Von außen nicht unterscheidbar, weil die Logs
  der Bewertungsläufe nicht abrufbar sind.
- Fazit Bausteine A, B, B2: Alle technisch lauffähig, keiner bewegt den Public Score. Weitere GPU-Zeit in diese Richtung
  lohnt sich ohne eigene Validierungsmöglichkeit nicht.
- 6.129 Teams, eigener Rang 1.002 (0.509). Silber/Bronze 0.509 (1.082 Teams), ab 0.510 nur 191 Teams, Gold 0.522.

## Medaillen-Check 29.11.2026
- **Enveda:** 6.264 Teams, eigener Rang 1.253 (0.509). Silber/Bronze 0.511 (470 Teams genau dort), Gold 0.526.
  Höchster belegter öffentlicher Score: 0.511 (junlaii casmi26-v35-kmax1, von alexchilton als 59029061 reproduziert).
  Höhere Angaben (0.518–0.522, gengsr/rajrajak99/adityaraj0612-Ableger) sind nur Zielwerte. Eine Kopie mit 0.511 läge
  wegen des Zeit-Tiebreaks hinter den 470 Teams (etwa Rang 770) → keine Abgabe.
- **Name That LLM:** 7.397 Teams, eigener Rang 627 (0.728) → inzwischen Bronze statt Silber. Silbergrenze 0.729
  (Rang 369), Bronze 0.727 (Rang 739). Öffentlich mehrere 0.730-Notebooks (u. a. ozertuu 0-730-residual-sibling-gating).

## Medaillen-Check 01.12.2026
- **Enveda:** 6.417 Teams, eigener Rang 1.538 (0.509). Silber/Bronze 0.512 (Rang 320/641), Gold 0.529; nur 298 Teams
  liegen über 0.512. Neuer belegter Score: **0.514** (adityaraj0612 casmi26-exp355-0511-icegl-only: ozertuu 0.511 plus
  Vorwärts-MS/MS-Modelle ICEBERG 2.1 und GLACIER, die nur gleiche-Summenformel-Isomere umsortieren; von alexchilton
  als 59176352 reproduziert). Laut ihm halten 108 Teams 0.514 und 137 liegen darüber → eine neue 0.514-Abgabe käme
  etwa auf Rang 246, also Silber. Alle Datensätze öffentlich, ICEBERG/GLACIER mit echten MassSpecGym-Checkpoints.
  → unverändert übernommen (`kaggle/exp355_icegl_0514/`), Commit-Lauf 12:00 fertig, abgegeben als 59204771.
  **Ergebnis (21:00):** 0.514 reproduziert → Rang 444 von 6.458 = **Bronze** (Bronze bis Rang 645 bei 0.512). Silber
  endet bei Rang 322 mitten im 0.514-Block (301 Teams, Ränge 178–478); wegen des Zeit-Tiebreaks reicht 0.514 nicht.
  Für Silber braucht es **0.515** (54 Teams, Ränge 124–177), Gold liegt bei 0.531 (Rang 22).
- **Name That LLM:** 7.599 Teams, eigener Rang 859 (0.728) → **keine Medaille mehr**. Silber 0.730 (Rang 379),
  Bronze 0.729 (Rang 759). Öffentlich belegt 0.730 (lightningv08 0-730-qwen3-8-27b-pb115-54-feature-glm-vote,
  goodpjw2008 paired-lb-ablations-lb-0-730); 353 Teams stehen auf 0.730, nur 105 darüber.

## Medaillen-Check 03.12.2026
- **Enveda:** 6.633 Teams. Unser 0.514 ist auf Rang 912 abgerutscht → **keine Medaille mehr**. Grenzen: Gold 0.533
  (Rang 23), Silber 0.518 (Rang 331; 0.518-Block Ränge 319–345), Bronze 0.516 (Rang 663; Block 577–687).
  Verteilung: 0.520 = 184 Teams (Ränge 104–287), 0.519 = 31 (288–318), 0.517 = 231 (346–576).
  → Eine neue 0.520-Abgabe käme hinter den 0.520-Block, also etwa Rang 288 = **Silber** (Puffer ~40 Ränge).
- **Kandidat:** kozykappa `casmi26-lb-0-520-v66ag-overlay-ice-gl` (V66AG-Analog-Kanal mit LightGBM-Ranker von
  José Pedro Solano + Formel-Konsens-Overlay + bewachte ICE+GL-Isomer-Fusion). alexchilton hat genau diesen Code
  (alle 36 Code-Zellen bytegleich, gleiche Datensätze) als Abgabe **59278264 mit 0.520** gemessen. Seine Seite nennt
  zwar die NLC-Variante, sein Code enthält die NLC-Zelle aber nicht → die NLC-Variante ist nicht belegt.
  Alle 16 Datensätze und die Kernel-Quelle (popwenman scorer-train-v80) öffentlich. ICEBERG/GLACIER-Datensätze sind
  nicht eingebunden, der ICE+GL-Schritt wird also übersprungen – genauso wie in der gemessenen 0.520-Abgabe.
  → unverändert übernommen (`kaggle/v66ag_overlay_0520/`). Commit-Lauf stand wegen GPU-Kontingent ~4h in der
  Warteschlange, fertig 15:26 UTC, abgegeben als 59308294.
- **Name That LLM:** 7.896 Teams, eigener Rang 965 (0.729, eigene Abgabe vom 02.12.) → keine Medaille (Bronze 0.729
  endet bei Rang 789, wir sind wegen des Zeit-Tiebreaks dahinter). Silber 0.730 (Rang 394; 0.730-Block Ränge 115–582),
  0.731 = 7 Teams (Ränge 108–114). Eine neue 0.730 käme auf ~Rang 583 = Bronze, für Silber braucht es **0.731**.
  Öffentlich kein Notebook mit gemessenem Score ≥ 0.731; amanatar „0.731+“ nennt keine Abgabenummer, verweist aber
  auf einen 0.731-Fork von sultent/k3rn3l („NTL 0731 quote-mask queue ramp“).
- **Ergebnis 0.520-Abgabe (04.12. 00:30 UTC):** 0.520 reproduziert, aber über Nacht ist der 0.520-Block auf 431 Teams
  (Ränge 265–695) gewachsen → Rang **672** von 6.709, Bronze endet bei Rang 670 → **2 Ränge außerhalb**. Silber und
  Bronze liegen jetzt beide bei 0.520 (Rang 335/670); 0.521 = 164 Teams (Ränge 101–264), Gold 0.535 (Rang 23).
- **Nachgelegt:** kozykappa `casmi26-lb-0-521-isomer-fusion-as355` = das 0.520-Notebook mit einer Änderung
  (`ICEGL_GL_POLICY` 'H1N1' → 'AS355'). alexchilton hat genau diesen Code (36 Code-Zellen bytegleich, gleiche Datensätze)
  als Abgabe **59305127 mit 0.521** gemessen. → unverändert übernommen (`kaggle/isofusion_as355_0521/`), Commit-Lauf
  fertig 01:14 UTC, abgegeben als 59326066;
  erwartet etwa Rang 265 = Silber.
- **Ergebnis 0.521-Abgabe (04.12. 10:15 UTC):** 0.521 reproduziert → Rang **462** von 6.756 = **Bronze** (Bronze bis
  Rang 675 bei 0.520). Silber endet bei Rang 337 mitten im 0.521-Block (408 Teams, Ränge 146–553). Für Silber braucht es
  **0.522** (33 Teams, Ränge 113–145), Gold 0.536 (Rang 23).
  Öffentliche Notebooks mit 0.522+ im Titel (torrreeesss 0522-multice-fusion, panyizhouhahaha pub0525-nlc,
  mohitnehete2005 apex-525) nennen keinen gemessenen Score mit Abgabenummer → keine Abgabe.

## Medaillen-Check 05.12.2026
- **Enveda:** 6.861 Teams. Unser 0.521 ist auf Rang 799 abgerutscht → **keine Medaille**. Grenzen: Gold 0.538
  (Rang 23), Silber 0.522 (Rang 343; 0.522-Block 405 Teams, Ränge 190–594), Bronze 0.521 (Rang 686; Block 595–1021).
  0.523 = 51 Teams (Ränge 139–189), 0.524 = 28 Teams (Ränge 111–138).
  → Für Silber braucht es 0.523+; eine neue 0.522 käme nur auf ~Rang 595 (Bronze).
- **Kandidat:** omerfarukmerey `casmi26-lb-0-524-rerank-only-where-it-helps`: die beiden 0.521-Notebooks (koushikrudra
  Overlay+GLI mit AN2-Analog-Insert, kozykappa GLACIER-Policy AS355) zusammengeführt; in der schwachen Gruppe
  (library_max < 0.825, keine extlib-Änderung, nur positiv; 270 von 400 sichtbaren Molekülen) wird die Liste von vor
  Overlay, AN2 und ICE+GL genommen. Autor: „Public score 0.524. Version 1 made that submission“, mit Tabelle seiner
  Abgaben (Merge allein 0.521). Kaggle führt das Notebook bei „scoreDescending“ als bestbewertetes öffentliches Notebook.
  Alle 18 Datensätze öffentlich (jetzt mit ahmedberatozer casmi26-iceberg/glacier), Kernel-Quelle popwenman öffentlich.
  → unverändert übernommen (`kaggle/weakstrat_0524/`) und abgegeben. Erwartet hinter dem 0.524-Block ~Rang 139 = Silber.
  Commit-Lauf stand ~10 h in der Kaggle-Warteschlange (QUEUED 10:43–20:40 UTC), Abgabe 59408096 um 20:50 UTC.
  **Ergebnis 06.12.:** 0.524 reproduziert, aber Rang 384 von 6.949 = Bronze. Durch die Verzögerung kamen wir ans Ende
  des 0.524-Blocks (336 Teams, Ränge 136–471). Silber endet bei Rang 347 mitten in diesem Block, Bronze bei 694 (0.522),
  Gold 0.539. Silber braucht jetzt **0.525** (31 Teams). Öffentliche Kandidaten über 0.524: romantamrazov „Spectral Parallax“
  (Kopie: ozertuu „0.524+“) steht bei scoreDescending ganz oben, nennt aber keinen gemessenen Score → nicht abgegeben.
  Andere Kandidaten: alexchilton 0.522 (jiyuhao1213 v214, Abgabe 59344256) – reicht nicht mehr für Silber.
- **Name That LLM:** 8.167 Teams, eigener Rang 1.116 (0.729, Abgabe vom 04.12.) → keine Medaille. Silber 0.730
  (Rang 408; 0.730-Block 541 Teams, Ränge 123–663), Bronze 0.729 (Rang 816; Block 664–1129). Eine neue 0.730 käme
  auf ~Rang 664 = Bronze, Silber braucht **0.731** (12 Teams, Ränge 111–122). Bestes öffentliches Notebook laut Kaggle
  weiter 0.730 (lightningv08); kein belegtes 0.731.

## Medaillen-Check 07.12.2026

- **Enveda:** 7.039 Teams, eigener Rang **890** (0.524) → keine Medaille mehr. Gold 0.541 (Rang 24), Silber 0.527
  (Rang 351; 0.527-Block 261 Teams, Ränge 130–390), Bronze 0.526 (Rang 703; Block 391–705). Eine neue 0.527 käme auf
  ~Rang 391 = Bronze, Silber braucht **0.528**.
  Kandidat: sanpier „CASMI26 LB 0.531 | Neural Rank-1 Swap“ – Autor: „Verified public LB 0.531. Version 1 scored 0.531“,
  aktuelle Version nur Doku, Code identisch; Stufen e160 0.526 → Analog-N12 0.527 (von alexchilton mit Abgabe 59460879
  bestätigt) → Rang-1-Tausch 0.531. Bei Kaggle „scoreDescending“ ganz oben. Alle 23 Datensätze + Kernel-Quelle öffentlich.
  0.531-Block erst 7 Teams (Ränge 71–77) → unverändert übernommen (`kaggle/r1swap_0531/`) und abgegeben
  (Commit-Lauf 10:43–11:30 UTC, Abgabe 59490811).
  **Ergebnis 07.12. abends:** 0.531 reproduziert → Rang **194** von 7.072 = **Silber**. Silbergrenze Rang 353 (0.527),
  Bronze Rang 707 (0.527), Gold 0.542 (Rang 24). 0.531-Block jetzt 184 Teams (Ränge 84–267), Puffer bis Silber ~159 Ränge.
- **Name That LLM:** 8.466 Teams, eigener Rang 1.271 (0.729) → keine Medaille. Silber 0.730 (Rang 423; Block 632 Teams,
  Ränge 134–765), Bronze 0.729 (Rang 846; Block 766–1284). Eine neue 0.730 käme auf ~Rang 766 = **Bronze**, Silber braucht
  0.731 (15 Teams). Öffentlich weiter nur 0.730 (lightningv08, kozykappa, areebbb); kein belegtes 0.731.

## Medaillen-Check 09.12.2026

- **Enveda:** 7.188 Teams, eigener Rang **411** (0.531) → Bronze, Silber knapp verloren. Gold 0.546 (Rang 24), Silber
  0.531 (Rang 359), Bronze 0.531 (Rang 718): der 0.531-Block ist auf 1.148 Teams angewachsen (Ränge 260–1407), beide
  Grenzen liegen darin. Über 0.531: 0.532 (63 Teams, Ränge 197–259), 0.533 (31), 0.534 (18), 0.535 (38) …
  Eine neue 0.532 käme auf ~Rang 260 = Silber.
  Öffentlich: kein belegter Score über 0.531. mizeroluckygall „Six-Model Fusion + Neural Rank-1 Swap“ steht bei
  scoreDescending oben, nennt aber keinen Score; banany338 „0.531 explained“ testet Varianten des Rang-1-Tauschs
  (C2_CAP 20: 0.531, C2_LIB_GUARD 0.70: 0.531, C2_AGREE_A 3: ausstehend). alexchilton weiter bei 0.527.
  → keine Abgabe.
- **Name That LLM:** 8.771 Teams, eigener Rang 1.395 (0.729) → keine Medaille. Silber 0.730 (Rang 438; Block 714 Teams,
  Ränge 151–864), Bronze 0.729 (Rang 877). Eine neue 0.730 käme auf ~Rang 865 = knapp Bronze. Silber braucht 0.731
  (16 Teams). Öffentlich weiter nur 0.730; kein belegtes 0.731.

## Medaillen-Check 11.12.2026

- **Enveda:** 7.268 Teams, eigener Rang **1.073** (0.531) → keine Medaille. Gold 0.549 (Rang 24), Silber 0.532
  (Rang 363), Bronze 0.532 (Rang 726): der 0.532-Block hat 651 Teams (Ränge 326–976), beide Grenzen liegen darin.
  Eine neue 0.532 käme auf ~Rang 977 = keine Medaille; eine **0.533** käme auf ~Rang 326 = **Silber**.
  Öffentlich: cosmorin „0.532 Reproduction“ (Abgabe 59614013, 0.531-Stack + Rang-2–25-Fusion aus 12 Bewertern,
  KEEP1), Kopien von mizeroluckygall und banany338. banany338-Varianten des Rang-1-Tauschs: Cap 20, Lib-Guard 0.70,
  3-von-4 jeweils 0.531, Cap 40 0.527. Kein belegter Score über 0.532 → keine Abgabe (0.532 brächte nichts).
- **Name That LLM:** 9.039 Teams, eigener Rang 1.522 (0.729) → keine Medaille. Silber und Bronze 0.730 (Ränge 451/903;
  Block 770 Teams, Ränge 175–944): eine neue 0.730 käme auf ~Rang 945 = knapp keine Medaille; 0.731 käme auf ~Rang 175
  = Silber. Öffentlich weiter nur 0.730.

## Final-Auswahl 13.12.2026 (Ende 14.12. 23:59 UTC)

- Leaderboard: 7.321 Teams, eigener Rang **1.678** (0.531) → öffentlich keine Medaille. Gold 0.554 (Rang 24),
  Silber 0.534 (Rang 366; Block 61 Teams, Ränge 348–408), Bronze 0.532 (Rang 732; Block 1.130 Teams, Ränge 486–1615).
  Öffentlich weiter kein belegter Score über 0.532 (cosmorin 0.532, Abgabe 59614013).
- Unsere besten Abgaben: 59490811 (0.531, sanpier Rang-1-Tausch), 59408096 (0.524, omerfarukmerey STRAT ohne
  Rang-1-Tausch), 59326066 (0.521), 59308294 (0.520), 59204771 (0.514), 58949933 (0.509, FRIGID Rang 2).
- Empfehlung Final-Auswahl: **59490811** (bester Public Score) + **59408096** (gleiche Basis ohne den neuronalen
  Rang-1-Tausch – Absicherung, falls der Tausch nur auf dem Public-Teil hilft). FRIGID 58949933 (0.509) liegt 0.022
  zurück und dürfte privat nicht aufholen.
- Auswahl auf kaggle.com → Wettbewerb → „Submissions“ → bei bis zu 2 Abgaben „Select“ anhaken. Ohne Auswahl nimmt
  Kaggle automatisch die besten Public Scores (hier ebenfalls 59490811 + 59408096).

## Medaillen-Check 13.12.2026

- **Enveda:** Stand wie in der Final-Auswahl oben (Rang 1.678, 0.531; Silber 0.534, Bronze 0.532). Keine neuen
  öffentlichen Notebooks mit belegtem Score über 0.532 → keine Abgabe.
- **Name That LLM:** 9.334 Teams, eigener Rang 1.850 (0.729) → keine Medaille. Das Feld hat sich stark bewegt:
  Gold 0.785 (Rang 28), Silber 0.734 (Rang 466; Block 331 Teams, Ränge 271–601), Bronze 0.730 (Rang 933; Block 539
  Teams, Ränge 849–1387). Neue 0.734 → ~Rang 602 = Bronze; neue **0.735** → ~Rang 271 = **Silber**.
  Belegt öffentlich: areebbb „The Model Lineup“ **V66 = 0.735** (scriptVersionId 381670330; romanrozen-IceFire-v4-
  Einstellungen: GLM-Anteil 0.55, Class-LM-Gewicht 0.6). romanrozen „IceFire v4 Ember“ selbst ohne eigenen Score.
  kozykappa „0.737 baseline“: 0.737 nur als „reported“, Zusatzschritt noch ungewertet. Autoren selbst: gleicher Code
  streut um ±0.002. Nicht abgegeben (NTL gibt der Nutzer selbst ab).

## Medaillen-Check 15.12.2026 – Enveda beendet

- **Enveda (Ende 14.12. 23:59 UTC):** Private Scores sind sichtbar, die Leaderboard-Datei zeigt aber noch den Public-
  Stand (Rang 2.031 von 7.425 mit 0.531; Silber 0.535, Bronze 0.532) – die private Endwertung ist noch nicht
  veröffentlicht. Private Scores unserer Abgaben (Public → Private):
  59490811 0.531 → 0.364 · 59408096 0.524 → 0.364 · 59326066 0.521 → 0.363 · 59308294 0.520 → 0.363 ·
  59204771 0.514 → 0.366 · FRIGID 58949933 0.509 → 0.362 · 58564337 / 58520931 0.495 → **0.367** (bester privater).
  Public und Private korrelieren kaum: alle Pipelines landen privat bei 0.359–0.367.
- **Name That LLM:** 9.646 Teams, eigener Rang 2.242 (0.729) → keine Medaille. Gold 0.791 (Rang 29), Silber 0.738
  (Rang 482; Block 282 Teams, Ränge 303–584), Bronze 0.736 (Rang 964). Neue 0.739 → ~Rang 303 = Silber.
  Belegt öffentlich: lightningv08 „0.743 | Qwen3.8-27B + Kimi + Paired ATLAS“ **V65 = 0.743** (scriptVersionId
  382980027, von areebbb bestätigt) → ~Rang 141 = Silber; kozykappa V51 = 0.741 (scriptVersionId 382762375).
  Nicht abgegeben (NTL gibt der Nutzer selbst ab).

## Medaillen-Check 17.12.2026

- **Name That LLM:** Nutzer hat am 16.12. selbst vier Varianten abgegeben (lightningv08 V65 + ATLAS-Gewicht 0.44/0.48,
  aikhmelnytskyy 0.744): bester Public Score **0.744** → Rang **258** von 10.039 = **Silber** 🥈. Silbergrenze Rang 501
  (0.744; Block 776 Teams, Ränge 189–964), Bronze Rang 1.003 (0.743), Gold 0.793 (Rang 30). Puffer ~243 Ränge.
  Öffentlich kein belegter Score über 0.744 (alexchilton, areebbb, mizeroluckygall jeweils 0.744).
- **Enveda:** Die Leaderboard-Datei zeigt weiter Public-Scores (Rang 1.966 von 7.276 mit 0.531; Teamzahl von 7.425
  auf 7.276 gesunken – vermutlich Bereinigung vor der Endwertung). Private Endwertung noch nicht veröffentlicht.

## Medaillen-Check 19.12.2026

- **Name That LLM:** Nutzer hat am 18./19.12. kozykappa „[LB 0.754] Qwen3.8-27B NF4 Weight 2.20“ abgegeben (Lauf 1 über
  9 h, Lauf 2 = **0.754**; Gewicht 2.3 = 0.752). Rang **417** von 10.365 = **Silber** 🥈. Silbergrenze Rang 518 (0.752;
  Block 265 Teams, Ränge 459–723), Bronze Rang 1.036 (0.745), Gold 0.795. 0.754-Block 316 Teams (Ränge 120–435) → Puffer
  ~100 Ränge. Öffentlich kein belegter Score über 0.754.
- **Enveda:** unverändert, Leaderboard-Datei zeigt weiter Public-Stand (Rang 1.966, 0.531); private Endwertung offen.

## Medaillen-Check 21.12.2026

- **Name That LLM:** 10.701 Teams, eigener Rang **746** (0.754) → nur noch **Bronze**. Silber und Bronze liegen beide im
  0.754-Block (677 Teams, Ränge 507–1183; Silbergrenze Rang 535). Letzte eigene Abgabe 20.12.: kozykappa Adaptive
  Ensemble Refinement = 0.753. Darüber: 0.755 (148 Teams, Ränge 359–506), 0.756 (171, ab 188), 0.757 (40, ab 148).
  Neue 0.755 → ~Rang 507 = knapp Silber; neue **0.756** → ~Rang 359 = Silber mit Puffer.
  Belegt öffentlich: lightningv08 „0.756 | Qwen3.8-27B + Kimi + Cross-Family ATLAS“ (von maratsaratov als „public LB
  0.756“ bestätigt; Basis wellkilo V3 = 0.755, scriptVersionId 385281963). maratsaratov selbst: 0.756 + Flash Morphology
  Gate (evereschen 0.755) – kombiniert, noch ohne eigenen Score. Laufzeit knapp am 9-h-Limit (lightningv08 V17/V21
  scheiterten daran). Nicht abgegeben (NTL gibt der Nutzer selbst ab).
- **Enveda:** unverändert (Rang 1.966 im Public-Stand), private Endwertung weiter nicht veröffentlicht.

## Medaillen-Check 23.12.2026 (nach Kaggle-Rate-Limit um 10:41 und 13:02 UTC erst um 15:04 UTC)

- **Name That LLM:** 11.173 Teams, eigener Rang **1.348** (0.757, maratsaratov 0.756 + Flash Morphology Gate, 22.12.;
  lightningv08 0.758 vom selben Tag ohne Score) → **keine Medaille**. Das Feld ist in zwei Tagen um ~0.011 gestiegen:
  Gold 0.798 (Rang 32), Silber **0.765** (Rang 558; Block 143 Teams, Ränge 473–615), Bronze 0.758 (Rang 1.117;
  Block 251 Teams, Ränge 985–1235). 0.764-Block 276 Teams (616–891). Neue 0.765 → ~Rang 616 = Bronze; neue
  **0.766+** → ≤ Rang 473 = Silber.
  Belegt öffentlich: dennis6886 „GLM Review and Sibling Odds“ **V47 = 0.768** (scriptVersionId 386805974, von areebbb
  bestätigt); banany338 V40 = 0.767 (scriptVersionId 386666111); lightningv08 Bi-Cluster V4 = 0.766 (386503093).
  Nicht abgegeben (NTL gibt der Nutzer selbst ab).
- **Enveda:** unverändert (Rang 1.966 im Public-Stand); private Endwertung weiter nicht veröffentlicht.

## Medaillen-Check 25.12.2026

- **Name That LLM:** 11.447 Teams, eigener Rang **2.019** (0.757, keine neue Abgabe seit 22.12.) → keine Medaille.
  Gold 0.806 (Rang 32), Silber **0.769** (Rang 572; Block 290 Teams, Ränge 516–805), Bronze 0.767 (Rang 1.144;
  Block 184 Teams, Ränge 1105–1288). Neue 0.768 → ~Rang 1.105 = knapp Bronze; neue **0.770+** → ≤ Rang 516 = Silber.
  Belegt öffentlich: omerfarukmerey „0.773 | Four Bi-Cluster Readers + Gemma-4 31B NF4“ **V2 = 0.773** (scriptVersionId
  387163159, „code cells byte for byte the version that scored 0.773“, T4×2) und areebbb „0.773 | Who Wrote It?“
  **V73 = 0.773** (387631767). 0.773-Block 138 Teams (Ränge 231–368) → neue 0.773 ≈ Rang 369 = Silber.
  Nicht abgegeben (NTL gibt der Nutzer selbst ab).
- **Enveda:** unverändert (Rang 1.966 im Public-Stand); private Endwertung weiter nicht veröffentlicht.

## Medaillen-Check 27.12.2026

- **Name That LLM:** 11.745 Teams, eigener Rang **2.624** (0.757, keine neue Abgabe seit 22.12.) → keine Medaille.
  Gold 0.819 (Rang 33), Silber **0.776** (Rang 587; Block 322 Teams, Ränge 546–867), Bronze 0.775 (Rang 1.174;
  Block 323 Teams, Ränge 868–1190). Die 0.773 vom 25.12. reicht nicht mehr (→ ~Rang 1.551). Neue **0.777+** → ≤ Rang
  546 = Silber; 0.780 (84 Teams, ab Rang 154) → ~Rang 238.
  Belegt öffentlich: nomechka „0.769 to 0.780 · Four equal votes study“: eigener Lauf mit allen vier Bi-Cluster-Lesern
  gleich gewichtet (0.209075) = **0.780** (Kontrolle 0.769, Abgabe 60461543). Umsetzungen: maratsaratov „0.780 | Equal
  Bi-Cluster four readers“ (0.776-Code von lightningv08 + gleiche Gewichte, eine Zeile geändert), gatewood „How to Hit
  0.780“. Nicht abgegeben (NTL gibt der Nutzer selbst ab).
- **Enveda:** unverändert (Rang 1.966 im Public-Stand); private Endwertung weiter nicht veröffentlicht.

## Medaillen-Check 29.12.2026 – ausgefallen

Kaggle-API um 10:41 und 12:42 UTC rate-limited (429); kein Stand erhoben.

## Medaillen-Check 31.12.2026

- **Name That LLM:** 12.398 Teams, eigener Rang **3.569** (0.757, keine neue Abgabe seit 22.12.) → keine Medaille.
  Gold 0.835 (Rang 34). Silber (Rang 619) **und** Bronze (Rang 1.239) liegen beide im 0.785-Block (925 Teams,
  Ränge 397–1321): eine neue 0.785 landet auf ~Rang 1.322 = **keine Medaille**. Neue **0.786+** → ≤ Rang 397 = Silber.
  Belegt öffentlich: areebbb „0.796 | Six Replies, Four Readers“ **Version 47 = 0.796** (0.785-Pipeline + Writer-Modell
  Qwen3-14B-Base mit LoRA chelseathng/ntl-clm14-c1 als letzter Schritt; bestätigt von gatewood und mzishran; 0.796-Block
  86 Teams ab Rang 147 → neue 0.796 ≈ Rang 233 = Silber). T4, ohne Internet. Nicht abgegeben (NTL gibt der Nutzer selbst ab).
- **Enveda:** unverändert (Rang 1.966 im Public-Stand); private Endwertung weiter nicht veröffentlicht.

## Medaillen-Check 01.01.2027

- **Name That LLM:** 12.537 Teams, eigener Rang **3.785** (0.757, keine neue Abgabe seit 22.12.) → keine Medaille.
  Gold 0.835 (Rang 35), Silber **0.796** (Rang 626; Block 700 Teams, Ränge 303–1002), Bronze 0.790 (Rang 1.253).
  Die areebbb-0.796 vom 31.12. ist Allgemeingut geworden: neue 0.796 → ~Rang 1.003 = nur Bronze. Neue **0.797+**
  → ≤ Rang 303 = Silber (0.797-Block 46 Teams ab Rang 257).
  Belegt öffentlich: omerfarukmerey „0.797 | Retrained Readers and Close-Call Writer“ (01.01., **Public LB 0.797** laut
  Autor; Ablationstabelle 0.786 → 0.795 → 0.797; Phi-4 und Qwen3.8-27B nachtrainiert; T4×2, ohne Internet; 25
  öffentliche Datensätze). Noch ohne unabhängige Bestätigung. Nicht abgegeben (NTL gibt der Nutzer selbst ab).
- **Enveda:** unverändert (Rang 1.966 im Public-Stand); private Endwertung weiter nicht veröffentlicht.
