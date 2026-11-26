"""Kruskal-Wallis test of answer richness across languages, per category, with Holm correction."""
import numpy as np
from scipy.stats import kruskal
from .features import clean_text


def richness_tests(long, languages):
    long = long.assign(rich=long.answer.map(lambda t: (lambda w: len(w) * len(set(w)) / max(len(w), 1))(clean_text(t).split())))
    rows = []
    for cat, g in long.groupby("category"):
        groups = [g[g.language == l].rich.values for l in languages]
        H, p = kruskal(*groups)
        n = sum(len(x) for x in groups)
        eps2 = (H - len(groups) + 1) / (n - len(groups))   # epsilon-squared effect size
        rows.append(dict(category=cat, H=float(H), p=float(p), eps2=float(eps2), n=int(n)))
    order = np.argsort([r["p"] for r in rows])
    m = len(rows)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * rows[i]["p"]))
        rows[i]["p_holm"] = running
    return rows
