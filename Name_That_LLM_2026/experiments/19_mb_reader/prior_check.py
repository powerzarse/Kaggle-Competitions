"""Exp. 19: Ist der Gewinn des mb4-Lesers nur eine Prior-Verschiebung? Leser-Log-Probs um log(Klassenanteil seiner
Trainingsdaten) bereinigen (prior-neutral) und den Ersatz-Blend aus sim.py erneut auswerten.
Aufruf (aus Name_That_LLM_2026/):  .venv/bin/python experiments/19_mb_reader/prior_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim  # noqa: E402

q = sim.q
tr = pd.read_csv(sim.ROOT / "data" / "train.csv")
labels = sorted(tr.model.unique())
yi = np.array([labels.index(c) for c in tr.model])
keys = set(tr.text.fillna("").astype(str).map(q.norm))
mb = pd.concat([pd.read_csv(q.EXT / "markbarney5" / "passages.csv")[["text", "model"]],
                pd.read_csv(q.EXT / "markbarney4" / "passages.csv")[["text", "model"]]], ignore_index=True)
mb["text"] = mb.text.fillna("").astype(str)
mb = mb[mb.model.isin(labels) & ~mb.text.map(q.norm).isin(keys)].drop_duplicates("text")
M = dict(np.load(sim.OUT / "oof_member.npz"))
svc = np.load(sim.ROOT / "models" / "18_matched_readers" / "oof_svc4_pool.npz")["ohne markbarney"]
base = 12 * sim.lsm(svc)
for name, w in (("q14v5", 3.0), ("q8v5", 2.0), ("ll8v5", 1.0)):
    base = base + w * sim.honest_oof(name, tr, labels, yi)
pred0 = sim.decide(base, yi)
groups = tr.prompt_id.to_numpy(); uniq = np.unique(groups); rng = np.random.default_rng(0)
boot = [np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(uniq, len(uniq))]) for _ in range(300)]
n_tr = np.bincount(yi, minlength=18) * 0.8
rows = []
for name, extra in (("train", None), ("mb4", mb[~mb.model.isin(sim.GLM)]), ("mb6", mb)):
    cnt = n_tr.copy()
    if extra is not None:
        cnt += 0.5 * extra.model.map(labels.index).value_counts().reindex(range(18), fill_value=0).to_numpy()
    logp = np.log(cnt / cnt.sum())
    for corr in (False, True):
        lp = sim.lsm(M[name] - logp) if corr else M[name]
        for w in (0.5, 1.0, 2.0, 3.0):
            pred = sim.decide(base + w * lp, yi)
            d = [balanced_accuracy_score(yi[b], pred[b]) - balanced_accuracy_score(yi[b], pred0[b]) for b in boot]
            rows.append(dict(member=name, prior_neutral=corr, W=w, delta_pp=round(100 * float(np.mean(d)), 2),
                             lo=round(100 * float(np.percentile(d, 5)), 2), hi=round(100 * float(np.percentile(d, 95)), 2),
                             changed=round(float((pred != pred0).mean()), 3)))
    if extra is not None:
        print(name, "member alone, prior-neutral OOF bal", round(balanced_accuracy_score(yi, (M[name] - logp).argmax(1)), 3))
print(pd.DataFrame(rows).to_string(index=False))
