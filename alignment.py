"""Map each language into the pivot space and measure retrieval fidelity."""
import numpy as np
from scipy.linalg import orthogonal_procrustes


def sinkhorn(C, reg, iters):
    K = np.clip(np.exp(-C / reg), 1e-12, None)
    n, m = C.shape
    u, v = np.ones(n) / n, np.ones(m) / m
    for _ in range(iters):
        u = (1 / n) / (K @ v + 1e-12)
        v = (1 / m) / (K.T @ u + 1e-12)
    return u[:, None] * K * v[None, :]


def fit_map(X, Y, method, cfg, history=None):
    if method == "none":
        return np.eye(X.shape[1])
    W = orthogonal_procrustes(X, Y)[0]
    if method == "procrustes":
        return W
    if method == "clspa":   # Sinkhorn-refined Procrustes
        for _ in range(cfg.clspa_rounds):
            P = sinkhorn(1 - (X @ W) @ Y.T, cfg.sinkhorn_reg, cfg.sinkhorn_iters)
            Wn = orthogonal_procrustes(X, (P / P.sum(1, keepdims=True)) @ Y)[0]
            delta = float(np.linalg.norm(Wn - W))
            if history is not None:
                history.append(delta)
            W = Wn
            if delta < 1e-4:
                break
        return W
    raise ValueError(method)


def split_pairs(S, P, seed, frac, n_train=None):
    shared = sorted(set(S["ids"]) & set(P["ids"]))
    perm = np.random.default_rng(seed).permutation(len(shared))
    shared = [shared[i] for i in perm]
    nt = int(frac * len(shared))
    train, test = shared[:nt], shared[nt:]
    return (train[:n_train] if n_train else train), test


def anchors(S, P, ids):
    return S["Z"][[S["idx"][p] for p in ids]], P["Z"][[P["idx"][p] for p in ids]]


def retrieval(S, P, test, W):
    """P@1, P@5, MRR when retrieving each test item's partner among ALL pivot items."""
    sims = (S["Z"][[S["idx"][p] for p in test]] @ W) @ P["Z"].T
    gold = np.array([P["idx"][p] for p in test])
    rank = (sims > sims[np.arange(len(test)), gold][:, None]).sum(1)
    return float(np.mean(rank == 0)), float(np.mean(rank < 5)), float(np.mean(1 / (rank + 1)))


def run_alignment(spaces, cfg, methods=("none", "procrustes", "clspa")):
    P = spaces[cfg.pivot]
    out = {}
    for lang in cfg.languages:
        if lang == cfg.pivot:
            continue
        S = spaces[lang]
        out[lang] = {}
        for m in methods:
            vals, hist = [], []
            for sd in cfg.seeds:
                tr, te = split_pairs(S, P, sd, cfg.train_frac)
                X, Y = anchors(S, P, tr)
                h = [] if (m == "clspa" and sd == cfg.seeds[0]) else None
                W = fit_map(X, Y, m, cfg, h)
                if h is not None:
                    hist = h
                vals.append(retrieval(S, P, te, W))
            v = np.array(vals)
            out[lang][m] = dict(p1=v[:, 0].mean(), p1_sd=v[:, 0].std(), p5=v[:, 1].mean(), p5_sd=v[:, 1].std(),
                                mrr=v[:, 2].mean(), mrr_sd=v[:, 2].std(), n_train=len(tr), n_test=len(te))
            if m == "clspa":
                out[lang][m]["history"] = hist
    return out


def budget_curve(spaces, cfg):
    P = spaces[cfg.pivot]
    out = {}
    for lang in cfg.languages:
        if lang == cfg.pivot:
            continue
        S, out[lang] = spaces[lang], {}
        for nb in cfg.budgets:
            vals = []
            for sd in cfg.seeds:
                tr, te = split_pairs(S, P, sd, cfg.train_frac, nb)
                if len(tr) < nb:
                    continue
                X, Y = anchors(S, P, tr)
                vals.append(retrieval(S, P, te, fit_map(X, Y, "procrustes", cfg))[0])
            if vals:
                out[lang][nb] = float(np.mean(vals))
    return out
