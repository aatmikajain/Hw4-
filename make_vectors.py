import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

K = 16
CUTOFF = "2026-03-02"
CFG = dict(method="als", rank=15, decay=1.0, alpha=1.0, reg=10.0, iters=15, appetite=1.0, emb="emb_mpnet", ridge=1.0, min_holders=3, center=True)


def load(data="data", ext="external.parquet"):
    h = pd.read_csv(f"{data}/holdings.csv", dtype=str)
    comp = pd.read_csv(f"{data}/companies.csv", dtype=str)
    mgr = pd.read_csv(f"{data}/manager_info.csv", dtype=str)
    return h, comp, mgr, pd.read_parquet(ext)


def holdings_matrix(h, managers, stocks, date, decay):
    h = h[h.filing_date <= date]
    R = np.zeros((len(managers), len(stocks)))
    mi = {m: i for i, m in enumerate(managers)}
    si = {s: j for j, s in enumerate(stocks)}
    for age, q in enumerate(sorted(h.quarter_end.unique(), reverse=True)):
        hq = h[h.quarter_end == q]
        np.add.at(R, (hq.manager_id.map(mi).to_numpy(), hq.stock_id.map(si).to_numpy()), decay ** age)
    return R


def svd_factors(R, k):
    U, S, Vt = np.linalg.svd(R, full_matrices=False)
    sign = np.sign(Vt[np.arange(k), np.abs(Vt[:k]).argmax(1)])
    return U[:, :k] * np.sqrt(S[:k]) * sign, Vt[:k].T * np.sqrt(S[:k]) * sign


def als_factors(R, k, alpha, reg, iters):
    P = (R > 0).astype(float)
    C = 1 + alpha * R
    X, Y = svd_factors(P, k)
    I = reg * np.eye(k)
    for _ in range(iters):
        X = np.stack([np.linalg.solve((Y * C[i][:, None]).T @ Y + I, (Y * C[i][:, None]).T @ P[i]) for i in range(len(X))])
        Y = np.stack([np.linalg.solve((X * C[:, j][:, None]).T @ X + I, (X * C[:, j][:, None]).T @ P[:, j]) for j in range(len(Y))])
    return X, Y


def unit(Z):
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / np.where(n > 0, n, 1)


def build(h, comp, mgr, ext, date=CUTOFF, cfg=CFG):
    managers, stocks = mgr.manager_id.tolist(), comp.stock_id.tolist()
    R = holdings_matrix(h, managers, stocks, date, cfg["decay"])
    k = cfg["rank"]
    X, Y = svd_factors(R, k) if cfg["method"] == "svd" else als_factors(R, k, cfg["alpha"], cfg["reg"], cfg["iters"])

    listed = (comp.status != "established").to_numpy() & (comp.listing_date.fillna("9999") < date).to_numpy()
    holders = (R > 0).sum(0)
    warm = holders >= cfg["min_holders"]
    T = np.vstack(ext.set_index("stock_id").loc[stocks, cfg["emb"]].to_numpy()) if cfg["emb"] else np.ones((len(stocks), 1))
    Y[~warm] = Ridge(alpha=cfg["ridge"]).fit(T[warm], Y[warm]).predict(T[~warm])
    if cfg["center"]:
        Y = Y - Y[warm].mean(0)

    a = np.log1p((R[:, listed] > 0).sum(1))
    scale = np.linalg.norm(X, axis=1).mean() * cfg["appetite"]
    X = np.hstack([X, scale * (a - a.mean())[:, None] / (a.std() + 1e-9)])
    is_new = (comp.status != "established").to_numpy().astype(float)
    Y = np.hstack([Y, np.linalg.norm(Y, axis=1).mean() * (is_new - is_new.mean())[:, None]])

    empty = ~(R > 0).any(1)
    X[empty] = X[~empty].mean(0)
    return pd.DataFrame(X, index=managers), pd.DataFrame(Y, index=stocks)


def write(df, path, id_col):
    df = df.copy()
    df.columns = [f"d{j}" for j in range(1, K + 1)]
    df.index.name = id_col
    df.round(8).to_csv(path)


if __name__ == "__main__":
    h, comp, mgr, ext = load()
    M, V = build(h, comp, mgr, ext)
    write(V, "stocks.csv", "stock_id")
    write(M, "managers.csv", "manager_id")
