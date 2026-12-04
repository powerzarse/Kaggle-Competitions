# Architektur & Datenfluss

Lösung für die Kaggle-Competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm). Die Aufgabe: Für einen Text vorhersagen, welches von 18 LLMs ihn geschrieben hat. Bewertet wird mit **Balanced Accuracy**, also dem Mittelwert der Recalls über alle 18 Klassen.

## Überblick

Lokal (auf dem Mac) laufen schnelle Experimente mit gemeinsamer Validierung. Auf Kaggle laufen das große Training und die Abgabe. Dort gibt es kein Internet, das Modell muss also im Notebook trainiert werden oder als Input eingebunden sein.

```mermaid
flowchart LR
    subgraph Quellen
        T[train.csv<br/>2.699 Texte · 150 Prompts]
        P[Open Pool<br/>223.840 Texte<br/>crtproduction · CC BY-SA 4.0]
        X[test.csv<br/>~4.000 versteckte Texte]
    end

    subgraph Lokal["Lokal · src/ + experiments/"]
        F[features.py<br/>TF-IDF + Stilometrie]
        CV[cv.py<br/>GroupKFold nach prompt_id]
        E[Experimente 01–06]
        O[(models/*/oof_*.parquet)]
        F --> E
        CV --> E
        E --> O
    end

    subgraph Kaggle
        B[build_notebook_*.py<br/>bettet src/ ein]
        NB[Notebook<br/>CPU: SVM · GPU: Transformer]
        S[submission.parquet]
        LB[Public / Private LB]
        B --> NB --> S --> LB
    end

    T --> E
    P --> E
    T --> NB
    P --> NB
    X --> NB
    O -. Gewichte fürs Ensemble .-> B
```

## Validierung

Fast jeder Prompt wurde von allen 18 Modellen beantwortet. Wäre derselbe Prompt in Training und Validierung, würde das Modell am Thema statt am Stil lernen. Deshalb sind die Folds nach `prompt_id` gruppiert.

```mermaid
flowchart TB
    D[train.csv] --> G[GroupKFold · 5 Folds · Gruppe = prompt_id]
    G --> OOF[Out-of-Fold-Wahrscheinlichkeiten<br/>je Experiment gespeichert]
    OOF --> M[Balanced Accuracy · Family Accuracy · Log-Loss]
    OOF --> ENS[Ensemble-Gewichte]

    P[Open Pool] --> A[Protokoll A: nur Pool trainieren]
    A --> TA[Test auf der kompletten train.csv]
    TA --> M
```

- **Protokoll A** (nur Pool trainieren, auf der echten train.csv testen): misst, wie gut sich das Gelernte auf echte Wettbewerbstexte überträgt.
- **Protokoll B** (Pool + train.csv-Folds): misst, wie viel die echten Texte zusätzlich bringen und wie stark man sie gewichten sollte.

## Modell 1: LinearSVC auf TF-IDF (aktuelle Abgabe)

```mermaid
flowchart LR
    TXT[Text] --> W[Wort-TF-IDF<br/>1–2-Gramme · max. 300k]
    TXT --> C[Zeichen-TF-IDF<br/>1–5-Gramme · max. 500k<br/>lowercase=False]
    TXT --> ST[Stilometrie<br/>Satzlänge, TTR,<br/>Satzzeichen je 100 Wörter]
    ST --> SC[StandardScaler × 0.1]
    W --> H[hstack · float32 · sparse]
    C --> H
    SC --> H
    H --> SVM[LinearSVC<br/>C=0.1 · class_weight=balanced<br/>train.csv-Texte mit Gewicht 5]
    SVM --> PR[argmax → Modellname]
    SVM --> SM[softmax · T=5<br/>→ Pseudo-Wahrscheinlichkeiten fürs Ensemble]
```

Warum diese Merkmale:

- **Typografie trennt die Familien.** Claude, GLM und Kimi verwenden den Gedankenstrich „—“. GPT, Gemini, Qwen und Kimi verwenden das typografische Apostroph ’. Deshalb bleiben Groß-/Kleinschreibung und Sonderzeichen erhalten.
- **Die Stilometrie wird schwach gewichtet (× 0.1).** Die Genauigkeit bleibt gleich, aber der SVM konvergiert etwa 20-mal schneller als mit voller Gewichtung.
- Code: [`src/features.py`](src/features.py) und [`src/linear_large.py`](src/linear_large.py). Das Notebook baut [`kaggle/build_notebook_svm.py`](kaggle/build_notebook_svm.py).

## Modell 2: ModernBERT auf dem Pool (in Arbeit)

```mermaid
flowchart LR
    P[Open Pool] --> TK[Tokenizer · max. 384 Tokens]
    TK --> MB[ModernBERT-base<br/>Fine-Tuning auf Kaggle-GPU<br/>fp16 · gewichtete Cross-Entropy]
    MB --> W[(Gewichte als<br/>Notebook-Output)]
    MB --> TP[Wahrscheinlichkeiten<br/>auf train.csv]
    W --> INF[Abgabe-Notebook<br/>nur Inferenz]
```

Das Training läuft in einem eigenen Notebook mit Internet, weil es ModernBERT von Hugging Face lädt. Das Abgabe-Notebook bindet dessen Output als Input ein und läuft ohne Internet. Code: [`kaggle/build_notebook_bert.py`](kaggle/build_notebook_bert.py).

## Ensemble (geplant)

```mermaid
flowchart LR
    S[SVM-Wahrscheinlichkeiten] --> B[Gewichteter Mittelwert<br/>Gewichte aus den Ergebnissen auf train.csv]
    T[Transformer-Wahrscheinlichkeiten] --> B
    B --> A[argmax] --> SUB[submission.parquet]
```

TF-IDF erkennt Typografie und Wortwahl, der Transformer eher Stil und Struktur. Mit 3.000 Pool-Texten pro Modell, getestet auf train.csv:

- SVM allein: 0.449
- ModernBERT allein: 0.479
- Mischung: 0.508–0.509

Die Mischung ist robust: Der Wert gilt für viele Kombinationen, etwa Softmax-Temperatur 5 mit SVM-Gewicht 0.4–0.6 oder Temperatur 10 mit SVM-Gewicht 0.3–0.4.

Nach dem Mischen gleicht ein **Sinkhorn-Ausgleich** (Stärke 0.6) die vorhergesagten Klassenanteile an. In einer Simulation auf train.csv brachte er +1,3 Punkte bei ausgewogenem Test und +0,8 bei stark unausgewogenem. Bei einem Modell, das nach Stufe 2 auf der ausgewogenen train.csv trainiert ist, ist der Gewinn kleiner. Das Abgabe-Notebook baut [`kaggle/build_notebook_ensemble.py`](kaggle/build_notebook_ensemble.py).

## Ergebnisse

| Ansatz | Trainingsdaten | Balanced Accuracy | Public LB |
|---|---|---|---|
| TF-IDF + LogReg + Stilometrie | train.csv | 0.352 (CV) | 0.320 |
| Hierarchisch (Familie → Modell) | train.csv | 0.351 (CV) | – |
| ModernBERT-base | train.csv, Fold 0 | 0.357 | – |
| LinearSVC | Pool, 1.000 / Modell | 0.400 (Protokoll A) | – |
| LinearSVC | Pool, 3.000 / Modell | 0.449 (Protokoll A) | – |
| ModernBERT-base, 2 Epochen | Pool, 3.000 / Modell | 0.479 (Protokoll A) | – |
| Mischung SVM + ModernBERT (T=5, 50/50) | Pool, 3.000 / Modell | 0.508 (Protokoll A) | – |
| ModernBERT Stufe 1 + Stufe 2 (2 Epochen train.csv) | Pool 3.000 / Modell, dann train.csv | 0.518 (5-Fold-OOF) | – |
| Mischung SVM + ModernBERT Stufe 2 (T=5, 50/50) | wie oben | 0.530 (OOF) | – |
| LinearSVC | Pool, 6.000 / Modell | 0.489 (Protokoll A) | – |
| LinearSVC | kompletter Pool + train.csv | 0.502 (OOF) | 0.470 |
| ModernBERT Stufe 1 + 2 | kompletter Pool, dann train.csv (2 Ep.) | 0.583 (OOF) | – |
| Qwen3-4B-LoRA Stufe 1 + 2 | Pool-Tripel, dann train.csv | 0.525 (OOF) | – |
| **Mischung SVM 0.4 + ModernBERT 0.6 (T=5)** | wie oben | 0.596 (OOF, ehrlich) | **0.565** |
| Mischung SVM 0.4 + ModernBERT 0.4 + LoRA 0.2 (T=5) | wie oben | 0.603 (OOF, ehrlich) | ausstehend |

Klassen-Bias (`src/postprocess.py`) auf der Mischung: −1,0 bis −1,2 Pp. in der CV, wird nicht verwendet.
Abstand OOF → Public LB bisher etwa 3 Pp. Öffentliche Notebooks berichten, dass Sinkhorn, Zentrierung und Hungarian-Zuordnung
auf dem LB verlieren (vermutlich wenige Texte je Prompt im Test), daher Abgabe ohne Sinkhorn.

## Abgaben auf Basis öffentlicher Notebooks (ab 14.11.)

Statt die Community-Modelle nachzubauen, laufen die Abgaben seit dem 14.11. auf öffentlichen Notebooks (alle Bausteine
öffentlich, Credits im Notebook). Unser eigener Beitrag ist der **GLM-Likelihood-Klassifikator aus
[Experiment 08](experiments/08_glm_likelihood/README.md)**: Gradient Boosting auf train.csv + 5.670 selbst unter
GLM-5.3 / GLM-5.3-Flash bewerteten Open-Pool-Texten statt der LogReg nur auf train.csv.

| Abgabe | Basis | Änderung | Public LB |
|---|---|---|---|
| V1 | 0.694 (lightningv08) | GLM-Stufe: unsichere Texte auswählen (glm, glm-flash, fable), Abdeckung 0.30 | kein Score |
| V2 / V2b | 0.694 | GSQ-27B-Anteil 0.12 → 0.03 | kein Score |
| V3 / V3b | 0.694 | V1 + V2 | kein Score |
| V4 | 0.694 | GSQ-27B-Stufe aus, damit das 9-h-Limit hält | 0.685 |
| V5 | V4 | GLM-Klassifikator: HGB auf train + Pool (Pool-Gewicht 0.5, W = 1.0) | 0.695 (+1,0 ggü. V4) |
| **V6** | 0.701 (alexchilton, Linie lumibee Kiro v44) | wie V5, sonst unverändert | **0.707** |
| V7 | 0.702 (lightningv08 Soft Typography) | wie V5, sonst unverändert | 0.704 |
| V8 | V7 | Apex-Nachbearbeitung auf den Logits nach der GLM-Stufe ([Experiment 09](experiments/09_postprocess/README.md), +0,4 in der Simulation) | nicht abgegeben |
| V9 | V6 | wie V8: Apex auf den Logits nach der GLM-Stufe (GLM-Stufe von V6 deckt ~20 % statt 15 % ab) | 0.701 |
| V10 | V9 | Mischgewicht W 1.0 → 1.5, GLM-Abdeckung höchstens 25 % (Simulation +0,2 ggü. V9, [Experiment 09](experiments/09_postprocess/README.md)) | 0.696 |
| V11 | V6 | wie V10, aber ohne Apex-Korrektur (Absicherung) | 0.702 |
| V7 öffentlich | V7 | Code wie V7, englische Beschreibung (Kernel `glm-likelihood-classifier-on-open-pool`, privat) | 0.703 |
| V12 | V6 | Mischgewicht W 0.7 ([Experiment 10](experiments/10_v6_gentle/README.md)) | 0.704 |
| V13 | V6 | „GLM gegen den Rest“: Klassifikator gibt jeder Nicht-GLM-Klasse p(Rest)/16 | 0.705 |
| V14 | V6 | Pool-Gewicht 0.25 statt 0.5 | 0.707 |
| V6 Wdh. | V6 | identischer Code, Rauschmessung (18.11.) | 0.707 |
| V15 | V6 | Familien-Spezialist (TF-IDF + LR je Familie auf dem Open Pool) als Apex-Evidenz, t 1.0, Stärke 0.25 ([Experiment 12](experiments/12_family_specialist/README.md), Simulation +0,69) | 0.697 |
| V16 | V6 | wie V15, Stärke 0.15 (Simulation +0,37) | 0.702 |
| V17 | V6 | wie V15, t 1.5, Stärke 0.20 (Simulation +0,74) | 0.697 |
| V18 | V6 | GLM-Stufe liest 256 statt 160 Tokens, öffentlicher LR-256-Kopf (wie omerfarukmerey 0.706, [Experiment 14](experiments/14_glm_256/README.md), Simulation −0,5 bis −0,7) | nicht abgegeben |
| V19 | V6 | wie V18, Kopf = 0.5 × unser HGB-160 + 0.5 × LR-256 (Simulation −0,3 bis −0,6) | nicht abgegeben |
| V20 | V6 | Gegenprobe zu V15: gleicher Eingriff, Spezialist aber zur Laufzeit nur auf train.csv gefittet, t 1.0, Stärke 0.35 (gleich viele Änderungen wie V15, [Experiment 15](experiments/15_train_spec/README.md), Simulation −0,3) | gestrichen (alte Basis) |
| **V21** | 0.724 (lumibee v69, PB-115-Likelihood) | unverändert geforkt, neue Basis ([`kaggle/public_724/`](kaggle/public_724/README.md)) | **0.724** |
| V22 | V21 | PB-115-Kopf auf train + 4.734 Prefix-B-Pool-Texte, klassenweise ausgeglichen w0.5 ([Experiment 17](experiments/17_pb115_pool/README.md), Simulation auf echten Prefix-B-Daten −0,34) | nicht abgegeben |
| **V23** | 0.727 (lightningv08, Qwen-Reader 3,5 % + PB-115 0.40 + Sibling Odds) | unverändert geforkt, neue Basis ([`kaggle/public_727/`](kaggle/public_727/README.md)) | **0.727** |
| V24a / V24b | V23 | svc4 des Kerns neu gefittet (Pool v15 statt v13) ohne / mit markbarney-Texten ([Experiment 18](experiments/18_matched_readers/README.md)) | 0.717 / 0.718 |
| V25 | 0.729 (areebbb, lightningv08 V52 + hybrid-alpha 0.45 + max-cover 0.40) | unverändert geforkt ([`kaggle/public_729/`](kaggle/public_729/README.md)) | 0.728 |
| V26 / V26b | 0.730 (lightningv08, 54-Merkmal-GLM-Vote) | GLM-Segmentquellen auf jinghengwu umgestellt (jamesliebel-Mirrors am 30.11. geleert) ([`kaggle/public_730/`](kaggle/public_730/README.md)) | Commit gescheitert / Bewertungslauf gescheitert |
| V26c | wie V26b | zusätzlich die zweite Namensprüfung (Zelle 6, nur im Bewertungslauf) umgestellt | 0.728 / 0.728 (2 Läufe) |
| **V27** | 0.731 exp (kozykappa, mathleteutd-Ramp + Quote-Masken) | unverändert geforkt ([`kaggle/public_731/`](kaggle/public_731/README.md)) | **0.729** / 0.728 / 0.728 (3 Läufe) |
| V28 | V27 | Zusatzleser TF-IDF-LR auf train + markbarney ohne GLM, prior-neutral, W 2.5 ([Experiment 19](experiments/19_mb_reader/README.md), Ersatz-Sim +0,84) | 0.724 |

V15–V17: Der Spezialist schadet auf dem LB umso mehr, je stärker er wirkt (−0,5 bis −1,0), entgegen der Simulation (+0,4 bis +0,7). Zweite Widerlegung der Ersatz-Stack-Simulation für Nicht-GLM-Entscheidungen.

V18/V19: Der längere Schnitt hilft nur bei fester Abdeckung (+0,2 bis +0,3). V6 deckt nach Restzeit ab, bei 256 Tokens sinkt die Abdeckung von 20 % auf 16,7 %, und der Gewinn ist weg. Außerdem ist unser HGB mit Pool-Daten mehr wert als der längere Schnitt.

V1–V3b laufen auf Kaggle durch, bekommen aber keinen Score (vermutlich 9-h-Limit im Bewertungslauf, daher V4 ohne GSQ).
Code: [`kaggle/public_694/`](kaggle/public_694/README.md) (V1–V5), [`kaggle/public_701/`](kaggle/public_701/README.md) (V6, V9–V20) und [`kaggle/public_702/`](kaggle/public_702/README.md) (V7, V8).

**Stand 17.11.2026, abends:** Platz 119 von 6.212 Teams (Public, 0.707). Grenzen: Bronze (Top 10 %) 0.701, Silber (Top 5 %, Platz 310) 0.702,
Gold (Platz 22) 0.743, Platz 1 0.776. Für 0.72 bräuchte es Platz ~62.

**Stand 26.11.2026, abends:** V23 (lightningv08-Fork) 0.727 = Platz 111 von 7.175 (Silberzone). Bronze 0.720, Silber 0.724,
Gold ~0.760, Platz 1 0.813.

**Stand 02.12.2026:** V27 0.729 = Platz 843 von 7.680, knapp außerhalb Bronze (bis Platz 768, ebenfalls 0.729).
Silber 0.730, Gold ~0.769. Identischer Code streut auf dieser Linie um ±0,002; die Medaillengrenze liegt mitten darin.
Abends: V26c 0.728, damit Platz 909 von 7.797 (Bronze bis Platz 779 = 0.729, Silber ab Platz 389 = 0.730).

**Stand 04.12.2026:** Platz 1.032 von 8.015 (0.729). Bronze bis Platz 801 (0.729), Silber ab Platz 400 (0.730).
Wiederholte Abgaben V27 Lauf 3 und V26c Lauf 2: je 0.728. Von fünf Läufen auf der 0.730-Linie kam keiner auf 0.730.

## Ordnerstruktur

```
Name_That_LLM_2026/
├── src/                  gemeinsamer Code (Daten, Features, CV, Modelle)
├── experiments/          ein Ordner je Ansatz, mit README und Skripten
│   ├── 01_tfidf_linear/
│   ├── 02_stylometry/
│   ├── 03_hierarchical/
│   ├── 04_transformer/   ModernBERT lokal (MPS)
│   ├── 05_ensemble/
│   ├── 06_external_data/ Open Pool: Skalierung & Kombination
│   ├── 08_glm_likelihood/ GLM-Likelihood-Klassifikator mit Pool-Daten (V5/V6)
│   ├── 09_postprocess/   GLM-Stufe vs. Apex-Nachbearbeitung im 0.702-Notebook (V8)
│   ├── 10_v6_gentle/ … 13_prior_correction/   Varianten von V6 (V12–V17), alle verworfen
│   ├── 14_glm_256/       GLM-Stufe mit 256 Tokens, train-Token-Scores bei 512 (V18/V19, nicht abgegeben)
│   ├── 15_train_spec/    Familien-Spezialist nur auf train.csv, LB-Gegenprobe zu V15 (V20)
│   ├── 16_paired_tokens/ gepaarte Token-Merkmale GLM-5.3 gegen Flash für den V6-Kopf (verworfen)
│   ├── 17_pb115_pool/    Prefix-B-Pool-Daten für den PB-115-Kopf des 0.724-Notebooks (V22, verworfen)
│   ├── 18_matched_readers/ host-ähnliche markbarney-Texte für svc4 des 0.727-Kerns (V24a/b, verworfen)
│   └── 19_mb_reader/     Zusatzleser auf train + markbarney im 0.730-Blend (V28, verworfen)
├── kaggle/               Notebook-Generatoren (build_notebook_*.py) + Kaggle-Metadaten
│   ├── svm_pool/         Abgabe: LinearSVC (CPU, offline)
│   ├── svm_oof/          OOF der SVM auf train.csv (CPU) für Ensemble-Gewichte
│   ├── bert_pool/        Training Stufe 1: ModernBERT auf dem Pool (GPU)
│   ├── bert_stage2/      Training Stufe 2: Feintuning auf train.csv + CV (GPU)
│   ├── lora/             LoRA auf Qwen3 (4B/8B), zweistufig, eigene LoRA-Schicht ohne peft (GPU)
│   ├── ensemble/         Abgabe: SVM + ModernBERT Stufe 2 + Sinkhorn (GPU, offline)
│   ├── glm_pool/         Pool-Texte unter GLM-5.3 / GLM-5.3-Flash bewerten (GPU, Experiment 08)
│   ├── public_694/       Fork des 0.694-Notebooks, Varianten V1–V5
│   ├── public_701/       Fork des 0.701-Notebooks, V6 (aktuell beste Abgabe, 0.707)
│   └── public_702/       Fork des 0.702-Notebooks (Soft Typography), V7
├── notebooks/01_EDA.ipynb
├── data/                 nicht im Git (download_data.sh)
└── models/               OOF-Vorhersagen, nicht im Git
```
