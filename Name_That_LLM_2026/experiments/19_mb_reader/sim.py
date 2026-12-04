"""Experiment 19, Probe: Zusatzleser (TF-IDF-LR auf train + host-ähnlichen markbarney-Texten) im Blend der 0.730-Linie.

Nicht der vorab trainierte Kern wird neu gefittet (kostete in V24 −1 Pp.), sondern ein *zusätzlicher* Leser kommt in
die Summe der Leser-Log-Wahrscheinlichkeiten von `infer.py` (Stufe 1, vor Sinkhorn und GLM-Stufe).

Ersatz-Blend auf train.csv, alles echt out-of-fold:
- svc4 des Kerns ≈ unser svc4 mit Pool aus Exp. 18 (`oof_svc4_pool.npz`, „ohne markbarney“), log_softmax × 12
- q14v5 / q8v5 / ll8v5: ehrliche OOF der öffentlichen L24-Leser (kaushikkaushik/ntl-honest-oof-l24-readers), × 3/2/1
- Entscheidung wie `decide_scores` in infer.py: Sinkhorn 0.30 mit Ziel 0.65 × Randverteilung + 0.35 × Prior
Zusatzleser (Rezept wie der Laufzeit-tfidf in infer.py: char_wb 2–5 60k + Wort 1–2 30k, LR C 20), drei Varianten:
- `train`: nur train-Folds (Kontrolle: Effekt eines weiteren TF-IDF-Lesers ohne neue Daten)
- `mb4`: + markbarney ohne GLM-Klassen (gemini-3.7/3.8, kimi, qwen) w0.5 → GLM-Queue möglichst unberührt
- `mb6`: + alle markbarney-Texte w0.5
Ausgabe: bal. Acc. je Gewicht W, Δ gegen W 0 mit Prompt-Bootstrap, Anteil geänderter Entscheidungen.

Aufruf (aus Name_That_LLM_2026/):  .venv/bin/python experiments/19_mb_reader/sim.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "18_matched_readers"))
import quick_test as q  # noqa: E402

OUT = ROOT / "models" / "19_mb_reader"
HON = ROOT / "data" / "external" / "honest_oof"
GLM = ["glm-5.3", "glm-5.3-flash"]
WEIGHTS = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]


def lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def decide(lp_sum, y_prior, sinkhorn=0.30, rho=0.35):
    P = np.exp(lp_sum - lp_sum.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    Q = P.copy()
    marg = np.clip(P.mean(0), 1e-6, None); marg /= marg.sum()
    prior = np.bincount(y_prior, minlength=18) + 1.0; prior /= prior.sum()
    target = (1 - rho) * marg + rho * prior; target /= target.sum()
    for _ in range(100):
        Q *= (len(Q) * target[None, :]) / np.clip(Q.sum(0, keepdims=True), 1e-12, None)
        Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
    return ((1 - sinkhorn) * np.log(P + 1e-12) + sinkhorn * np.log(Q + 1e-12)).argmax(1)


def honest_oof(name, tr, labels, yi):
    z = np.load(HON / f"oof_dump_{name}.npz")
    assert list(z["labels"]) == labels and list(z["ids"]) == tr.id.astype(str).tolist()
    lp = z["lp"]                                     # (5, n, 18)
    true_lp = lp[:, np.arange(len(yi)), yi]          # (5, n)
    out = np.zeros(lp.shape[1:], dtype=np.float32)
    gaps = []
    for p, idx in tr.groupby("prompt_id").indices.items():
        m = true_lp[:, idx].mean(1)
        k = int(m.argmin()); s = np.sort(m)
        gaps.append(s[1] - s[0])
        out[idx] = lp[k, idx]
    print(f"  {name}: honest OOF bal {balanced_accuracy_score(yi, out.argmax(1)):.3f}, min fold gap {min(gaps):.2f}")
    return out


def main():
    tr = pd.read_csv(ROOT / "data" / "train.csv")
    tr["text"] = tr.text.fillna("").astype(str)
    labels = sorted(tr.model.unique())
    yi = np.array([labels.index(c) for c in tr.model])
    folds = q.get_folds(tr)
    keys = set(tr.text.map(q.norm))
    mb = pd.concat([pd.read_csv(q.EXT / "markbarney5" / "passages.csv")[["text", "model"]],
                    pd.read_csv(q.EXT / "markbarney4" / "passages.csv")[["text", "model"]]], ignore_index=True)
    mb["text"] = mb.text.fillna("").astype(str)
    mb = mb[mb.model.isin(labels) & ~mb.text.map(q.norm).isin(keys)].drop_duplicates("text")
    print("markbarney", len(mb), mb.model.value_counts().to_dict())

    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "oof_member.npz"
    M = dict(np.load(cache)) if cache.exists() else {}
    variants = {"train": None, "mb4": mb[~mb.model.isin(GLM)], "mb6": mb}
    for name, extra in variants.items():
        if name in M:
            continue
        lp = np.zeros((len(tr), 18), dtype=np.float32)
        for k in np.unique(folds):
            tri, vai = folds != k, folds == k
            ft, fy, fw = tr.text[tri].tolist(), tr.model[tri].tolist(), [1.0] * int(tri.sum())
            if extra is not None:
                ft += extra.text.tolist(); fy += extra.model.tolist(); fw += [0.5] * len(extra)
            p, cls = q.tfidf_lr(ft, fy, np.array(fw), tr.text[vai].tolist())
            assert list(cls) == labels
            lp[vai] = p
        M[name] = lp
        np.savez(cache, **M)
        print(f"  member {name}: OOF bal {balanced_accuracy_score(yi, lp.argmax(1)):.3f}")

    svc = np.load(ROOT / "models" / "18_matched_readers" / "oof_svc4_pool.npz")["ohne markbarney"]
    base = 12 * lsm(svc)
    for name, w in (("q14v5", 3.0), ("q8v5", 2.0), ("ll8v5", 1.0)):
        base = base + w * honest_oof(name, tr, labels, yi)

    groups = tr.prompt_id.to_numpy()
    uniq = np.unique(groups)
    rng = np.random.default_rng(0)
    boot = [np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(uniq, len(uniq))]) for _ in range(300)]
    pred0 = decide(base, yi)
    bal0 = balanced_accuracy_score(yi, pred0)
    rows = []
    for name in variants:
        for w in WEIGHTS:
            pred = decide(base + w * M[name], yi)
            d = [balanced_accuracy_score(yi[b], pred[b]) - balanced_accuracy_score(yi[b], pred0[b]) for b in boot]
            rec = {labels[c]: round(float((pred[yi == c] == c).mean() - (pred0[yi == c] == c).mean()), 3)
                   for c in range(18) if labels[c] in q.FOCUS}
            rows.append(dict(member=name, W=w, bal=round(balanced_accuracy_score(yi, pred), 4),
                             delta_pp=round(100 * float(np.mean(d)), 2), lo=round(100 * float(np.percentile(d, 5)), 2),
                             hi=round(100 * float(np.percentile(d, 95)), 2), changed=round(float((pred != pred0).mean()), 3),
                             to_glm=int(np.isin(pred, [labels.index(g) for g in GLM]).sum() -
                                        np.isin(pred0, [labels.index(g) for g in GLM]).sum()), **rec))
    res = pd.DataFrame(rows)
    print(f"Ersatz-Blend ohne Zusatzleser: bal {bal0:.4f}")
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))
    res.to_csv(OUT / "sim.csv", index=False)


if __name__ == "__main__":
    main()
