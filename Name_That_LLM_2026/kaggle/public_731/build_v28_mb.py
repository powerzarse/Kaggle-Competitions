"""Erzeugt kaggle/public_731/v28_mb/ – V27 (kozykappa 0.731 exp, unverändert) + Zusatzleser aus Experiment 19.

Zusatzleser: TF-IDF-LR (Rezept wie der Laufzeit-tfidf in infer.py) auf train.csv (w1) + host-ähnlichen
markbarney-Texten ohne GLM-Klassen (gemini-3.7/3.8-flash, kimi-k3, qwen3.8-max; w0.5), prior-neutral (minus log
Klassenanteil der eigenen Fit-Daten), Gewicht 2.5 in der Lesersumme von Stufe 1. Ersatz-Blend auf train.csv (echte
OOF): prior-neutral W 2.0 +0,84 Pp. [+0,26; +1,34], Kontrolle ohne markbarney +0,35; W 2.5 entspricht W 2.0 bei
der größeren Lesersumme des echten Blends (22,85 statt 18).

Änderungen, sonst nichts:
- neue Zelle vor infer.py: `%%writefile mb_reader.py` (Leser als Modul, von infer.py und der Prüfzelle genutzt).
- infer.py: nach dem Laden der Kern-Stimmen `LP['tfidf'] += mb_votes(...)`. Bewusst auf einen bestehenden Eintrag
  addiert: `blend` teilt bei sk_div=1 durch die Zahl aktiver Einträge, ein neuer Eintrag würde alle Gewichte ändern.
- neue Prüfzelle nach den Quote-Masken-Prüfungen (nur FAST_COMMIT): Datensätze gefunden, Fit auf train + markbarney,
  Vorhersage auf der sichtbaren Stichprobe endlich.
- kernel-metadata.json: die zwei markbarney-Datensätze, neue ID/Titel, privat.

Aufruf (aus Name_That_LLM_2026/):
    .venv/bin/python kaggle/public_731/build_v28_mb.py
    .venv/bin/kaggle kernels push -p kaggle/public_731/v28_mb
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "v27_fork"
OUT = HERE / "v28_mb"
MB_SOURCES = ["markbarney/ntl-matched-passages-five-models-1k", "markbarney/ntl-matched-passages-four-models"]

MODULE = '''%%writefile mb_reader.py
"""Ours (V28, private fork; Exp. 19): an extra stage-1 reader trained on train.csv plus host-style passages.

TF-IDF + LR exactly like infer.py's runtime tfidf member, fitted on the 2,699 train passages (weight 1) and the
markbarney matched passages (weight 0.5) of the non-GLM classes they cover (gemini-3.7-flash, gemini-3.8-flash,
kimi-k3, qwen3.8-max). The passages were generated like the host's (one user turn with the prompt and the
single-paragraph instruction). Its log-probs are made prior-neutral (minus the log class share of its own fit data)
so it adds style evidence, not a class prior. GLM passages are left out to keep the GLM queue as it is.
"""
import glob
import re
import unicodedata

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

WEIGHT = 2.5
EXTRA_W = 0.5


def _key(t):
    return re.sub(r"\\s+", " ", unicodedata.normalize("NFKC", str(t or ""))).strip()


def load_passages(labels, seen):
    files = [f for f in sorted(glob.glob("/kaggle/input/**/passages.csv", recursive=True)) if "matched-passages" in f]
    assert len(files) == 2, f"markbarney matched passages not attached: {files}"
    mb = pd.concat([pd.read_csv(f)[["text", "model"]] for f in files], ignore_index=True)
    mb["text"] = mb.text.fillna("").astype(str)
    keep = []
    for t, m in zip(mb.text.values, mb.model.values):
        k = _key(t)
        ok = bool(k) and k not in seen and m in labels and not str(m).startswith("glm")
        keep.append(ok)
        if ok:
            seen.add(k)
    return mb.loc[keep].reset_index(drop=True)


def mb_votes(train_texts, train_labels, test_texts, labels, weight=WEIGHT):
    l2i = {l: i for i, l in enumerate(labels)}
    train_texts = [str(t) for t in train_texts]
    mb = load_passages(set(labels), {_key(t) for t in train_texts})
    ft = train_texts + mb.text.tolist()
    fy = np.array([l2i[l] for l in train_labels] + [l2i[l] for l in mb.model], dtype=int)
    fw = np.concatenate([np.ones(len(train_texts)), np.full(len(mb), EXTRA_W)])
    te = [str(t) for t in test_texts]
    A, B = [], []
    for kw in (dict(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=60000),
               dict(token_pattern=r"\\w+|[^\\w\\s]", ngram_range=(1, 2), min_df=3, max_features=30000)):
        v = TfidfVectorizer(sublinear_tf=True, lowercase=False, **kw).fit(ft)
        A.append(v.transform(ft)); B.append(v.transform(te))
    m = LogisticRegression(C=20, max_iter=3000).fit(sp.hstack(A).tocsr(), fy, sample_weight=fw)
    assert m.classes_.tolist() == list(range(len(labels)))
    share = np.bincount(fy, weights=fw, minlength=len(labels))
    z = m.predict_log_proba(sp.hstack(B).tocsr()) - np.log(share / share.sum())
    z = z - z.max(1, keepdims=True)
    z = z - np.log(np.exp(z).sum(1, keepdims=True))
    assert z.shape == (len(te), len(labels)) and np.isfinite(z).all()
    return weight * z, mb.model.value_counts().to_dict()
'''

INFER_MARK = "    log('prefit core votes loaded', {k: round(float(abs(v).max()), 2) for k, v in _pv.items()})\n"
INFER_ADD = '''# ours (V28, Exp. 19): extra reader on train + host-style markbarney passages (see mb_reader.py). Added to an
# existing entry on purpose: blend() divides by the number of active entries (sk_div), a new entry would rescale all.
from mb_reader import mb_votes
_mbz, _mbn = mb_votes(train.text.tolist(), train.model.tolist(), test.text.tolist(), LABELS)
LP['tfidf'] = LP['tfidf'] + _mbz
log('V28 mb reader added', _mbn, 'top-1 shares', np.bincount(_mbz.argmax(1), minlength=18).tolist())
'''

CHECK = '''# ours (V28): commit-time check of the extra reader (attachments, fit, finite votes on the visible sample).
if FAST_COMMIT:
    import numpy as np
    from mb_reader import mb_votes
    _mbz, _mbn = mb_votes(_official.text.fillna('').astype(str).tolist(), _official.model.astype(str).tolist(),
                          _sample.text.fillna('').astype(str).tolist(), sorted(_official.model.unique()))
    assert _mbz.shape == (len(_sample), 18) and np.isfinite(_mbz).all()
    assert set(_mbn) == {'gemini-3.7-flash', 'gemini-3.8-flash', 'kimi-k3', 'qwen3.8-max'} and sum(_mbn.values()) > 3000, _mbn
    print('V28 mb reader commit check ok', _mbn, flush=True)
'''

nb = json.loads((SRC / "v27_fork.ipynb").read_text())
cells = nb["cells"]
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
i_inf = [i for i, c in enumerate(cells) if "".join(c["source"]).startswith("%%writefile infer.py")]
i_q = [i for i, c in enumerate(cells) if "".join(c["source"]).startswith("# Commit-time checks of the quote masks")]
assert i_inf == [20] and i_q == [33], (i_inf, i_q)
s = "".join(cells[20]["source"])
assert s.count(INFER_MARK) == 1 and "from mb_reader" not in s
cells[20]["source"] = s.replace(INFER_MARK, INFER_MARK + INFER_ADD)
cells.insert(34, code(CHECK))     # after the quote-mask checks (needs _official, _sample)
cells.insert(20, code(MODULE))    # before infer.py
for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
                 "**V28 (private fork, experiment):** kozykappa's 0.731 (exp) notebook, unchanged except for one extra "
                 "stage-1 reader (`mb_reader.py`): TF-IDF + LR on train.csv plus the host-style matched passages of "
                 "markbarney (non-GLM classes), prior-neutral, weight 2.5 in the reader sum. All credit for the pipeline "
                 "goes to the authors below."})
OUT.mkdir(exist_ok=True)
(OUT / "v28_mb.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = json.loads((SRC / "kernel-metadata.json").read_text())
meta.update(id="linuszarse/ntl-731-v28-mb", title="NTL 731 v28 mb", code_file="v28_mb.ipynb", is_private=True)
for s_ in MB_SOURCES:
    if s_ not in meta["dataset_sources"]:
        meta["dataset_sources"].append(s_)
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("geschrieben:", OUT)
