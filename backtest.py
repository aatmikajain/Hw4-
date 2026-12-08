import itertools
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import make_vectors as mv

QUARTERS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
LISTING_FOLDS = [("2025-08-14", "2025-07-01", "2025-09-30"), ("2025-11-14", "2025-10-01", "2025-12-31")]
HOLDING_FOLDS = [("2025-05-15", "2025-03-31", "2025-09-30"), ("2025-08-14", "2025-06-30", "2025-12-31")]


def cosines(M, V):
    return mv.unit(M.to_numpy()) @ mv.unit(V.to_numpy()).T


def listing_tests(C, mi, si, h, comp, fil, first, last):
    new = comp[(comp.listing_date >= first) & (comp.listing_date <= last)]
    scored = {}
    for r in new.itertuples():
        q = next(q for q in QUARTERS if q >= r.listing_date)
        filers = fil[fil.quarter_end == q].manager_id.tolist()
        owners = set(h[(h.quarter_end == q) & (h.stock_id == r.stock_id)].manager_id)
        if len(owners & set(filers)) >= 3:
            scored[r.stock_id] = (filers, owners)
    aucs = [roc_auc_score([m in o for m in f], C[[mi[m] for m in f], si[s]]) for s, (f, o) in scored.items()]
    pairs = []
    for a, b in itertools.combinations(scored, 2):
        (fa, oa), (fb, ob) = scored[a], scored[b]
        ia = [mi[m] for m in set(fa) & set(fb) if m in oa and m not in ob]
        jb = [mi[m] for m in set(fa) & set(fb) if m in ob and m not in oa]
        if ia and jb:
            d = (C[ia, si[a]] - C[ia, si[b]])[:, None] + (C[jb, si[b]] - C[jb, si[a]])[None, :]
            pairs.append(((d > 0) + 0.5 * (d == 0)).mean())
    return np.mean(aucs), np.mean(pairs) if pairs else np.nan, len(aucs)


def holding_test(C, mi, si, h, comp, fil, snap, outcome):
    before = set(zip(*h[h.quarter_end == snap][["manager_id", "stock_id"]].to_numpy().T))
    after = set(zip(*h[h.quarter_end == outcome][["manager_id", "stock_id"]].to_numpy().T))
    trading = comp[(comp.status == "established") | (comp.listing_date <= snap)].stock_id
    managers = list(mi)
    pop = pd.Series({s: sum((m, s) in before for m in managers) for s in trading})
    gain = pd.Series({s: sum((m, s) in after and (m, s) not in before for m in managers) for s in trading})
    cand = gain[gain >= 3].index
    group = pd.qcut(pop[cand].rank(method="first"), 4, labels=False)
    out = []
    for m in set(fil[fil.quarter_end == outcome].manager_id):
        g_auc = []
        for g in range(4):
            ss = [s for s in group.index[group == g] if (m, s) not in before]
            y = [(m, s) in after for s in ss]
            if len(ss) >= 3 and 0 < sum(y) < len(y):
                g_auc.append(roc_auc_score(y, C[mi[m], [si[s] for s in ss]]))
        if g_auc:
            out.append(np.mean(g_auc))
    return np.mean(out)


def evaluate(cfg, data, fil):
    h, comp, mgr, ext = data
    res = {}
    for k, (date, first, last) in enumerate(LISTING_FOLDS):
        M, V = mv.build(h, comp, mgr, ext, date, cfg)
        mi, si = {m: i for i, m in enumerate(M.index)}, {s: j for j, s in enumerate(V.index)}
        t1, t2, n = listing_tests(cosines(M, V), mi, si, h, comp, fil, first, last)
        res[f"t1_{k}"], res[f"t2_{k}"] = round(t1, 3), round(t2, 3)
    for k, (date, snap, outcome) in enumerate(HOLDING_FOLDS):
        M, V = mv.build(h, comp, mgr, ext, date, cfg)
        mi, si = {m: i for i, m in enumerate(M.index)}, {s: j for j, s in enumerate(V.index)}
        res[f"t3_{k}"] = round(holding_test(cosines(M, V), mi, si, h, comp, fil, snap, outcome), 3)
    return res


def same_vector(data, fil):
    h, comp, mgr, ext = data
    out = {}
    for k, (date, first, last) in enumerate(LISTING_FOLDS):
        M, V = mv.build(h, comp, mgr, ext, date)
        mi, si = {m: i for i, m in enumerate(M.index)}, {s: j for j, s in enumerate(V.index)}
        new = (comp.listing_date.fillna("") >= first).to_numpy()
        same = pd.DataFrame(np.tile(V.to_numpy()[new].mean(0), (len(V), 1)), index=V.index)
        t1, t2, _ = listing_tests(cosines(M, same), mi, si, h, comp, fil, first, last)
        out[f"t1_{k}"], out[f"t2_{k}"] = round(t1, 3), round(t2, 3)
    return out


VARIANTS = {
    "final": {},
    "no appetite dimension": {"appetite": 0.0},
    "no centering": {"center": False},
    "no filing text": {"emb": None},
    "plain SVD instead of ALS": {"method": "svd"},
    "recency weights 0.5 per quarter": {"decay": 0.5},
    "rank 4": {"rank": 3},
    "rank 8": {"rank": 7},
    "rank 12": {"rank": 11},
}


if __name__ == "__main__":
    data = mv.load()
    fil = pd.read_csv("data/filings.csv", dtype=str)
    for name, change in VARIANTS.items():
        print(name, evaluate({**mv.CFG, **change}, data, fil), flush=True)
    print("same vector for every stock", same_vector(data, fil))
